#!/usr/bin/env python3
"""Layer 3 — Mini-Meticulous Deterministic UI Replay for server/ui.html.

Zero external packages (stdlib Python + system Chrome/Chromium via raw CDP
WebSocket). Intercepts the network & mic boundary with deterministic recorded
fixtures, replays real user journeys in headless Chrome, checks DOM invariants,
console/exception zero-error gate, and computes keyframe PNG hashes for
base-vs-head visual diffing.
"""
import base64
import hashlib
import http.client
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UI_HTML = os.path.join(ROOT, "server", "ui.html")


def _find_chrome():
    for cand in (
        os.environ.get("HEXENGINE_CHROME"),
        shutil.which("google-chrome-stable"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        "/opt/google/chrome/chrome",
    ):
        if cand and os.path.isfile(cand):
            return cand
    return None


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MinimalWS:
    """Tiny RFC 6455 client for local Chrome DevTools Protocol (zero deps)."""

    def __init__(self, ws_url, timeout=15.0):
        assert ws_url.startswith("ws://")
        rest = ws_url[5:]
        host_port, path = rest.split("/", 1)
        path = "/" + path
        host, port_s = host_port.split(":")
        self.sock = socket.create_connection((host, int(port_s)), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP websocket handshake closed")
            buf += chunk
        if b" 101 " not in buf.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"CDP handshake failed: {buf[:200]!r}")
        self.extra = buf.split(b"\r\n\r\n", 1)[1]

    def _read_exact(self, n):
        while len(self.extra) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("CDP websocket EOF")
            self.extra += chunk
        out, self.extra = self.extra[:n], self.extra[n:]
        return out

    def send_text(self, text):
        data = text.encode("utf-8")
        mask = os.urandom(4)
        hdr = bytearray([0x81])
        ln = len(data)
        if ln < 126:
            hdr.append(0x80 | ln)
        elif ln < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", ln))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", ln))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        self.sock.sendall(bytes(hdr) + masked)

    def recv_text(self):
        chunks = []
        while True:
            b0, b1 = self._read_exact(2)
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            ln = b1 & 0x7F
            if ln == 126:
                (ln,) = struct.unpack("!H", self._read_exact(2))
            elif ln == 127:
                (ln,) = struct.unpack("!Q", self._read_exact(8))
            payload = self._read_exact(ln)
            if opcode == 0x8:
                raise RuntimeError("CDP websocket closed by peer")
            if opcode == 0x9:  # ping -> pong
                self.sock.sendall(bytes([0x8A, 0x80]) + b"\x00\x00\x00\x00")
                continue
            chunks.append(payload)
            if fin:
                return b"".join(chunks).decode("utf-8")

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class CDPClient:
    def __init__(self, ws_url):
        self.ws = MinimalWS(ws_url)
        self.seq = 0
        self.console_errors = []
        self.exceptions = []

    def call(self, method, params=None):
        self.seq += 1
        cid = self.seq
        self.ws.send_text(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv_text())
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})
            ev_m = msg.get("method")
            if ev_m == "Runtime.exceptionThrown":
                ex = msg.get("params", {}).get("exceptionDetails", {})
                self.exceptions.append(ex.get("text") or str(ex))
            elif ev_m == "Runtime.consoleAPICalled":
                p = msg.get("params", {})
                if p.get("type") == "error":
                    args = [a.get("value", a.get("description", "")) for a in p.get("args", [])]
                    self.console_errors.append(" ".join(str(x) for x in args))

    def eval_js(self, expr):
        r = self.call("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        if "exceptionDetails" in r:
            raise RuntimeError(f"JS exception: {r['exceptionDetails']}")
        return r.get("result", {}).get("value")

    def screenshot_png(self):
        r = self.call("Page.captureScreenshot", {"format": "png"})
        return base64.b64decode(r["data"])

    def close(self):
        self.ws.close()


# Deterministic fixture server (minimal cut at HTTP boundary of ui.html)
def _start_fixture_server():
    html_bytes = open(UI_HTML, "rb").read()
    state = {
        "power_mode": "burst",
        "loaded": {"Llama-3.2-1B-Instruct-Q4_0"},
        "power_calls": [],
        "unload_calls": [],
        "load_calls": [],
        "asr_calls": [],
    }
    lock = threading.Lock()

    class FixtureHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            pass

        def _send(self, code, data, ctype="application/json"):
            raw = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                return self._send(200, html_bytes, "text/html; charset=utf-8")
            if p == "/status":
                with lock:
                    loaded = sorted(state["loaded"])
                    pm = state["power_mode"]
                workers = {}
                for mid in loaded:
                    workers[mid] = {
                        "alive": True,
                        "pid": 4242,
                        "inflight": 0,
                        "requests": 3,
                        "completed": 3,
                        "idle_s": 1.2,
                        "max_batch": 8,
                        "agg_tok_s_10s": 166.3,
                        "engine": {"active": 0, "generated_tokens": 128, "hmx_decode_steps": 120, "decode_steps": 128},
                        "kv_cache": {"ram_used_mb": 14, "ram_cap_mb": 256, "ram_hit_blocks": 5, "ssd_hit_blocks": 2},
                    }
                return self._send(200, {
                    "server": "hexengine",
                    "uptime_s": 42.0,
                    "port": 8080,
                    "models": [
                        {"id": "Llama-3.2-1B-Instruct-Q4_0", "arch": "llama", "size_mb": 737, "servable": True,
                         "loaded": "Llama-3.2-1B-Instruct-Q4_0" in loaded, "pinned": False},
                        {"id": "ReaderLM-v2.Q8_0", "arch": "qwen2", "size_mb": 1820, "servable": True,
                         "loaded": "ReaderLM-v2.Q8_0" in loaded, "pinned": False},
                    ],
                    "default_model": "Llama-3.2-1B-Instruct-Q4_0",
                    "workers": workers,
                    "active_sequences": 0,
                    "aggregate_tok_s_10s": 166.3 if loaded else 0.0,
                    "swaps": 1,
                    "asr": {"available": True, "default": "cohere-transcribe-2.0-nano",
                            "models": ["cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"], "runs": len(state["asr_calls"])},
                    "thermal": {"max_c": 61.5, "zone": "cpu-prime"},
                    "power_mode": pm,
                })
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            p = self.path.split("?")[0]
            n = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(n) if n else b""

            if p == "/v1/power-mode":
                j = json.loads(body.decode("utf-8"))
                with lock:
                    state["power_mode"] = j["mode"]
                    state["power_calls"].append(j)
                return self._send(200, {"power_mode": j["mode"], "reloaded": []})

            if p == "/v1/models/unload":
                j = json.loads(body.decode("utf-8"))
                with lock:
                    state["loaded"].discard(j["model"])
                    state["unload_calls"].append(j["model"])
                return self._send(200, {"unloaded": j["model"]})

            if p == "/v1/models/load":
                j = json.loads(body.decode("utf-8"))
                with lock:
                    state["loaded"].add(j["model"])
                    state["load_calls"].append(j["model"])
                return self._send(200, {"loaded": j["model"]})

            if p == "/v1/audio/transcriptions":
                is_live = b'filename="live.wav"' in body
                is_ar = b'name="language"\r\n\r\nar' in body
                with lock:
                    state["asr_calls"].append({"live": is_live, "ar": is_ar, "bytes": len(body)})
                if is_live:
                    # Deliberately slower than final pass to test Opus #24 race condition!
                    time.sleep(0.35)
                    return self._send(200, {
                        "text": "STALE PARTIAL TICK",
                        "model": "cohere-transcribe-2.0-nano",
                        "language": "ar" if is_ar else "en",
                        "timings": {"asr_ms": 88.0, "total_ms": 95.0},
                    })
                txt = "لا تجعل القماش يصبح ساخنا أو أكثر من اللازم." if is_ar else "FINAL CLEAN TRANSCRIPT"
                return self._send(200, {
                    "text": txt,
                    "model": "cohere-transcribe-2.0-nano",
                    "language": "ar" if is_ar else "en",
                    "timings": {"asr_ms": 112.2, "total_ms": 124.0},
                })

            if p == "/v1/chat/completions":
                j = json.loads(body.decode("utf-8"))
                last_user = ""
                for m in reversed(j.get("messages", [])):
                    if m.get("role") == "user":
                        last_user = m.get("content", "")
                        break
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def send_sse(obj):
                    payload = "data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n"
                    self.wfile.write(payload.encode("utf-8"))
                    self.wfile.flush()

                if "SLOW_SWITCH_TEST" in last_user:
                    # Wait before emitting first token so client switches thread mid-flight
                    time.sleep(0.30)
                    try:
                        send_sse({"choices": [{"delta": {"content": "late token"}}]})
                        send_sse("[DONE]")
                    except OSError:
                        pass
                    return

                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "Check cache alignment."}}]},
                    {"choices": [{"delta": {"content": "### Result\n**Fast** zero-copy:\n- Oryon CPU\n- Hexagon HMX\n```c\nint x = 42;\n```\n"}}]},
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "timings": {"ttft_ms": 14.8, "decode_tok_s": 166.3, "cached_tokens": 24},
                        "usage": {"prompt_tokens": 32, "completion_tokens": 18, "prompt_tokens_details": {"cached_tokens": 24}},
                    },
                ]
                for c in chunks:
                    send_sse(c)
                    time.sleep(0.015)
                send_sse("[DONE]")
                return

            return self._send(404, {"error": "not found"})

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), FixtureHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port, state


# Deterministic mic + AudioContext stub injected before ui.html runs
# Deterministic mic + AudioContext + clock/animation freeze injected before ui.html runs
MIC_STUB_JS = r"""
(() => {
  let _perfNow = 1000.0;
  performance.now = () => (_perfNow += 5.0);
  document.addEventListener('DOMContentLoaded', () => {
    const st = document.createElement('style');
    st.textContent = '*,*::before,*::after{animation:none!important;transition:none!important}';
    document.head.appendChild(st);
  });
  const fakeTrack = { stop() {} };
  const fakeStream = { getTracks: () => [fakeTrack] };
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => fakeStream }
  });
  window.AudioContext = class FakeAudioContext {
    constructor() { this.sampleRate = 16000; this.destination = {}; }
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createScriptProcessor() {
      const node = {
        connect: () => {
          node._timer = setInterval(() => {
            if (node.onaudioprocess) {
              const arr = new Float32Array(4096);
              for (let i = 0; i < arr.length; i++) arr[i] = Math.sin(i * 0.05) * 0.25;
              node.onaudioprocess({ inputBuffer: { getChannelData: () => arr } });
            }
          }, 80);
        },
        disconnect: () => { clearInterval(node._timer); }
      };
      return node;
    }
    async close() { return; }
  };
  window.webkitAudioContext = window.AudioContext;
})();
"""


def run_layer3(save_shots_dir=None):
    chrome = _find_chrome()
    if not chrome:
        return {"layer": 3, "name": "ui.html Mini-Meticulous Replay", "ok": False, "error": "Chrome/Chromium not found", "results": []}

    srv, http_port, state = _start_fixture_server()
    user_dir = tempfile.mkdtemp(prefix="hexengine_l3_chrome_")
    cdp_port = _free_port()
    cproc = subprocess.Popen(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-extensions",
            "--hide-scrollbars",
            "--mute-audio",
            "--window-size=1280,860",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_dir}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    results = []
    shots = {}
    cdp = None
    try:
        # Wait for CDP HTTP /json endpoint
        ws_url = None
        deadline = time.time() + 12.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1.0) as r:
                    tabs = json.loads(r.read().decode("utf-8"))
                    page = next((t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl")), None)
                    if page:
                        ws_url = page["webSocketDebuggerUrl"]
                        break
            except Exception:
                time.sleep(0.1)
        if not ws_url:
            return {"layer": 3, "name": "ui.html Mini-Meticulous Replay", "ok": False, "error": "Chrome CDP did not start", "results": []}

        cdp = CDPClient(ws_url)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 860, "deviceScaleFactor": 1, "mobile": False})
        cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": MIC_STUB_JS})
        cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{http_port}/"})
        time.sleep(0.45)

        def snap(name):
            png = cdp.screenshot_png()
            h = hashlib.sha256(png).hexdigest()[:16]
            shots[name] = {"sha256_16": h, "bytes": len(png)}
            if save_shots_dir:
                os.makedirs(save_shots_dir, exist_ok=True)
                open(os.path.join(save_shots_dir, f"{name}.png"), "wb").write(png)

        # Flow 1: initial_boot_and_status
        f1 = cdp.eval_js("""(async () => {
          for (let i = 0; i < 20; i++) {
            if (document.querySelector('#chat-model').value) break;
            await new Promise(r => setTimeout(r, 50));
          }
          return {
            chatModel: document.querySelector('#chat-model').value,
            asrModel: document.querySelector('#asr-model').value,
            temp: document.querySelector('#p-temp').textContent,
            power: document.querySelector('#p-power').value,
            theme: document.documentElement.dataset.theme
          };
        })()""")
        ok1 = (
            f1["chatModel"] == "Llama-3.2-1B-Instruct-Q4_0"
            and f1["asrModel"] == "cohere-transcribe-2.0-nano"
            and f1["temp"] == "61.5"
            and f1["power"] == "burst"
        )
        results.append({"id": "initial_boot_and_status", "ok": ok1, "detail": f1})

        # Flow 2: chat_markdown_think_and_code_copy
        f2 = cdp.eval_js("""(async () => {
          document.querySelector('#chat-input').value = 'Test markdown & think';
          document.querySelector('#chat-send').click();
          for (let i = 0; i < 40; i++) {
            if (document.querySelector('#chat-stop').hidden && document.querySelectorAll('.msg.assistant').length) break;
            await new Promise(r => setTimeout(r, 40));
          }
          const a = document.querySelector('.msg.assistant');
          return {
            hasThink: !!a?.querySelector('details.think'),
            codeText: a?.querySelector('.md-code pre')?.textContent || '',
            hasCopyBtn: !!a?.querySelector('.md-code button'),
            boldText: a?.querySelector('strong')?.textContent || '',
            listCount: a?.querySelectorAll('ul li').length || 0,
            meta: a?.querySelector('.meta')?.textContent || ''
          };
        })()""")
        ok2 = (
            f2["hasThink"]
            and f2["codeText"] == "int x = 42;"
            and f2["hasCopyBtn"]
            and f2["boldText"] == "Fast"
            and f2["listCount"] == 2
            and "166.3 tok/s" in f2["meta"]
        )
        results.append({"id": "chat_markdown_think_and_code_copy", "ok": ok2, "detail": f2})
        snap("chat_dark")

        # Flow 3: thread_isolation_new_and_delete (Opus #22 & #23)
        f3 = cdp.eval_js("""(async () => {
          const sys = document.querySelector('#chat-sys');
          sys.value = 'SYSTEM_THREAD_ONE';
          sys.dispatchEvent(new Event('input'));
          const t1Id = document.querySelector('#chat-thread').value;
          const t1CountBefore = document.querySelectorAll('.msg').length;

          // Create Thread 2
          document.querySelector('#chat-new').click();
          const t2Id = document.querySelector('#chat-thread').value;
          const t2SysAfterNew = sys.value;
          const t2EmptyAfterNew = !!document.querySelector('#chat-empty');

          // Send message in Thread 2
          document.querySelector('#chat-input').value = 'Message in thread 2';
          document.querySelector('#chat-send').click();
          for (let i = 0; i < 40; i++) {
            if (document.querySelector('#chat-stop').hidden && document.querySelectorAll('.msg.assistant').length) break;
            await new Promise(r => setTimeout(r, 40));
          }

          // Delete Thread 2 -> must land back on Thread 1 with SYSTEM_THREAD_ONE intact
          document.querySelector('#chat-clear').click();
          return {
            distinctIds: t1Id !== t2Id,
            t2SysAfterNew,
            t2EmptyAfterNew,
            backToT1: document.querySelector('#chat-thread').value === t1Id,
            t1SysPreserved: sys.value === 'SYSTEM_THREAD_ONE',
            t1MsgCountPreserved: document.querySelectorAll('.msg').length === t1CountBefore
          };
        })()""")
        ok3 = (
            f3["distinctIds"]
            and f3["t2SysAfterNew"] == ""
            and f3["t2EmptyAfterNew"]
            and f3["backToT1"]
            and f3["t1SysPreserved"]
            and f3["t1MsgCountPreserved"]
        )
        results.append({"id": "thread_isolation_new_and_delete", "ok": ok3, "detail": f3})

        # Flow 4: mid_stream_thread_switch_no_dangle (Opus #25)
        f4 = cdp.eval_js("""(async () => {
          document.querySelector('#chat-new').click();
          const slowId = document.querySelector('#chat-thread').value;
          document.querySelector('#chat-input').value = 'SLOW_SWITCH_TEST';
          document.querySelector('#chat-send').click();
          await new Promise(r => setTimeout(r, 60));
          // Switch away mid-reply before first token
          document.querySelector('#chat-new').click();
          const busyAfterSwitch = !document.querySelector('#chat-stop').hidden;
          await new Promise(r => setTimeout(r, 380));
          // Switch back to slowId and confirm no dangling user message
          const sel = document.querySelector('#chat-thread');
          sel.value = slowId;
          sel.dispatchEvent(new Event('change'));
          return {
            busyAfterSwitch,
            danglingMsgs: document.querySelectorAll('.msg').length
          };
        })()""")
        ok4 = (not f4["busyAfterSwitch"]) and (f4["danglingMsgs"] == 0)
        results.append({"id": "mid_stream_thread_switch_no_dangle", "ok": ok4, "detail": f4})

        # Flow 5: theme_and_power_mode_controls
        f5 = cdp.eval_js("""(async () => {
          document.querySelector('#theme-btn').click();
          const themeAfter = document.documentElement.dataset.theme;
          const lblAfter = document.querySelector('#theme-lbl').textContent;
          const pwr = document.querySelector('#p-power');
          pwr.value = 'balanced';
          pwr.dispatchEvent(new Event('change'));
          await new Promise(r => setTimeout(r, 120));
          return { themeAfter, lblAfter, pwrValue: pwr.value };
        })()""")
        snap("chat_light")
        # Switch back to dark for remaining flows
        cdp.eval_js("document.querySelector('#theme-btn').click()")
        ok5 = (
            f5["themeAfter"] == "light"
            and f5["lblAfter"] == "DARK"
            and any(c.get("mode") == "balanced" for c in state["power_calls"])
        )
        results.append({"id": "theme_and_power_mode_controls", "ok": ok5, "detail": f5})

        # Flow 6: speech_arabic_rtl_and_send_to_chat
        f6 = cdp.eval_js("""(async () => {
          document.querySelector('[data-tab="speech"]').click();
          document.querySelector('#asr-lang').value = 'ar';
          // Create a tiny valid 16kHz WAV file via DataTransfer and fire onchange
          const pcm = new Float32Array(3200);
          const blob = encodeWav16k(pcm, 16000);
          const file = new File([blob], 'sample_ar.wav', { type: 'audio/wav' });
          const dt = new DataTransfer();
          dt.items.add(file);
          const inp = document.querySelector('#wav-file');
          inp.files = dt.files;
          inp.dispatchEvent(new Event('change'));
          for (let i = 0; i < 30; i++) {
            if (!document.querySelector('#asr-out').classList.contains('placeholder')) break;
            await new Promise(r => setTimeout(r, 40));
          }
          const out = document.querySelector('#asr-out');
          const res = {
            dir: out.dir,
            text: out.textContent,
            sendEnabled: !document.querySelector('#asr-to-chat').disabled
          };
          return res;
        })()""")
        snap("speech_rtl")
        f6b = cdp.eval_js("""(async () => {
          document.querySelector('#asr-to-chat').click();
          for (let i = 0; i < 40; i++) {
            if (document.querySelector('#view-chat').classList.contains('active') && document.querySelector('#chat-stop').hidden) break;
            await new Promise(r => setTimeout(r, 40));
          }
          const users = [...document.querySelectorAll('.msg.user .body')].map(n => n.textContent);
          return { chatActive: document.querySelector('#view-chat').classList.contains('active'), lastUser: users[users.length - 1] || '' };
        })()""")
        ok6 = f6["dir"] == "rtl" and "ساخنا" in f6["text"] and f6["sendEnabled"] and f6b["chatActive"] and "ساخنا" in f6b["lastUser"]
        results.append({"id": "speech_arabic_rtl_and_send_to_chat", "ok": ok6, "detail": {**f6, **f6b}})

        # Flow 7: speech_live_mic_late_tick_race (Opus #24)
        f7 = cdp.eval_js("""(async () => {
          document.querySelector('[data-tab="speech"]').click();
          document.querySelector('#asr-lang').value = 'en';
          document.querySelector('#asr-live').checked = true;
          document.querySelector('#rec-btn').click();
          // Let fake mic accumulate >0.5s of samples
          await new Promise(r => setTimeout(r, 260));
          // Fire liveTranscribeTick (server delays 350ms and returns 'STALE PARTIAL TICK')
          const pLive = liveTranscribeTick();
          await new Promise(r => setTimeout(r, 40));
          // Immediately click Stop while live tick is still in flight; final pass returns fast ('FINAL CLEAN TRANSCRIPT')
          document.querySelector('#rec-btn').click();
          await pLive;
          await new Promise(r => setTimeout(r, 250));
          return { finalOut: document.querySelector('#asr-out').textContent };
        })()""")
        ok7 = f7["finalOut"] == "FINAL CLEAN TRANSCRIPT"
        results.append({"id": "speech_live_mic_late_tick_race", "ok": ok7, "detail": f7})

        # Flow 8: telemetry_tables_sparklines_and_unload
        f8 = cdp.eval_js("""(async () => {
          document.querySelector('[data-tab="telemetry"]').click();
          await pollStatus();
          const wkRows = document.querySelectorAll('#wk-tbl tbody tr').length;
          const mdRows = document.querySelectorAll('#md-tbl tbody tr').length;
          const sparkPaths = document.querySelectorAll('#spark-tok polyline, #spark-temp polyline').length;
          const unloadBtn = [...document.querySelectorAll('#md-tbl button')].find(b => b.textContent === 'Unload');
          if (unloadBtn) unloadBtn.click();
          await new Promise(r => setTimeout(r, 150));
          return { wkRows, mdRows, sparkPaths, clickedUnload: !!unloadBtn };
        })()""")
        snap("telemetry")
        ok8 = f8["wkRows"] == 1 and f8["mdRows"] == 4 and f8["sparkPaths"] >= 2 and f8["clickedUnload"] and "Llama-3.2-1B-Instruct-Q4_0" in state["unload_calls"]
        results.append({"id": "telemetry_tables_sparklines_and_unload", "ok": ok8, "detail": f8})

    finally:
        if cdp:
            cdp.close()
        srv.shutdown()
        srv.server_close()
        if cproc.poll() is None:
            cproc.terminate()
            try:
                cproc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                cproc.kill()
        shutil.rmtree(user_dir, ignore_errors=True)

    zero_err = len(cdp.console_errors if cdp else []) == 0 and len(cdp.exceptions if cdp else []) == 0
    all_ok = all(r["ok"] for r in results) and zero_err
    return {
        "layer": 3,
        "name": "ui.html Mini-Meticulous Replay",
        "ok": all_ok,
        "passed": sum(1 for r in results if r["ok"]),
        "total": len(results),
        "console_errors": cdp.console_errors if cdp else [],
        "js_exceptions": cdp.exceptions if cdp else [],
        "screenshots": shots,
        "results": results,
    }


if __name__ == "__main__":
    rep = run_layer3()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    sys.exit(0 if rep["ok"] else 1)
