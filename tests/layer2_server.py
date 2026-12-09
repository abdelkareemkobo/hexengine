#!/usr/bin/env python3
"""Layer 2 — serve.py Protocol & Chaos Trace Replay (Minimal Cut).

Runs the real, unmodified server/serve.py over real TCP sockets, flock, SSE,
OutputParser, and LRU Pool against deterministic minimal-cut mock workers
(tests/mock_workers/). Zero multi-GB models needed; runs in ~2 seconds.
"""
import http.client
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SERVE_PY = os.path.join(ROOT, "server", "serve.py")
MOCK_DIR = os.path.join(os.path.dirname(__file__), "mock_workers")
DEFAULT_TRACES = os.path.join(os.path.dirname(__file__), "traces", "server_protocol.json")


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _write_mock_gguf(path, arch="llama"):
    def pstr(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, 1))
        f.write(pstr("general.architecture"))
        f.write(struct.pack("<I", 8))
        f.write(pstr(arch))


def _make_wav(tag=b""):
    pcm = b"\x00\x00" * 1600 + tag
    if len(pcm) & 1:
        pcm += b"\x00"
    hdr = (
        b"RIFF"
        + struct.pack("<I", 36 + len(pcm))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
        + b"data"
        + struct.pack("<I", len(pcm))
    )
    return hdr + pcm


def _http_req(port, method, path, body=None, headers=None, timeout=15.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = dict(headers or {})
    payload = None
    if body is not None:
        if isinstance(body, (dict, list)):
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        elif isinstance(body, str):
            payload = body.encode("utf-8")
        else:
            payload = body
    try:
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, dict(resp.getheaders()), raw
    finally:
        conn.close()


def _sse_req(port, path, body, timeout=15.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = json.dumps(body).encode("utf-8")
    events = []
    try:
        conn.request("POST", path, body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        status = resp.status
        cur_ev = None
        while True:
            line = resp.readline()
            if not line:
                break
            s = line.decode("utf-8", "replace").rstrip("\r\n")
            if s.startswith("event:"):
                cur_ev = s[6:].strip()
            elif s.startswith("data:"):
                events.append((cur_ev, s[5:].strip()))
                cur_ev = None
        return status, events
    finally:
        conn.close()


def _multipart_asr(port, fields, wav_bytes, filename="clip.wav"):
    boundary = "----HexEngineReplayBoundary7MA4YWxkTrZu0gW"
    parts = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
        + wav_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    return _http_req(
        port,
        "POST",
        "/v1/audio/transcriptions",
        body=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )


def _child_pids(pid):
    out = []
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                stat = open(f"/proc/{entry}/stat").read()
                rp = stat.rfind(")")
                fields = stat[rp + 2 :].split()
                ppid = int(fields[1])
                if ppid == pid:
                    out.append(int(entry))
            except OSError:
                pass
    except OSError:
        pass
    return out


def _open_fd_count(pid):
    try:
        return len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return -1


def run_trace(port, trace):
    tid = trace["id"]
    kind = trace["kind"]
    t0 = time.perf_counter()
    detail = {}

    if kind == "http":
        st, _, raw = _http_req(port, trace["method"], trace["path"], trace.get("body"), trace.get("headers"))
        detail["status"] = st
        if st != trace["expect_status"]:
            return False, f"status {st} != {trace['expect_status']} body={raw[:200]!r}", detail
        j = json.loads(raw.decode("utf-8")) if raw else {}
        for k, v in trace.get("expect_json_contains", {}).items():
            if j.get(k) != v:
                return False, f"json[{k!r}]={j.get(k)!r} != {v!r}", detail
        if "expect_model_ids" in trace:
            ids = {m["id"] for m in j.get("data", [])}
            missing = [m for m in trace["expect_model_ids"] if m not in ids]
            if missing:
                return False, f"missing models {missing} in {sorted(ids)}", detail
        if "expect_finish_reason" in trace:
            fr = j["choices"][0]["finish_reason"]
            if fr != trace["expect_finish_reason"]:
                return False, f"finish_reason {fr!r} != {trace['expect_finish_reason']!r}", detail
        if "expect_tool_name" in trace:
            tcs = j["choices"][0]["message"].get("tool_calls") or []
            if not tcs or tcs[0]["function"]["name"] != trace["expect_tool_name"]:
                return False, f"tool_calls={tcs!r}", detail
        if "expect_reasoning_contains" in trace:
            rc = j["choices"][0]["message"].get("reasoning_content") or ""
            if trace["expect_reasoning_contains"] not in rc:
                return False, f"reasoning_content={rc!r}", detail
        if "expect_anthropic_blocks" in trace:
            types = [b["type"] for b in j.get("content", [])]
            for bt in trace["expect_anthropic_blocks"]:
                if bt not in types:
                    return False, f"missing anthropic block {bt!r} in {types}", detail
        if "expect_model" in trace and j.get("model") != trace["expect_model"]:
            return False, f"model {j.get('model')!r} != {trace['expect_model']!r}", detail

    elif kind == "raw_http":
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
            s.sendall(trace["raw"].encode("ascii"))
            resp = s.recv(4096).decode("utf-8", "replace")
        first = resp.splitlines()[0] if resp else ""
        code = int(first.split()[1]) if len(first.split()) >= 2 else 0
        detail["status"] = code
        if code != trace["expect_status"]:
            return False, f"raw status {code} != {trace['expect_status']} ({first!r})", detail

    elif kind == "sse":
        st, evs = _sse_req(port, trace["path"], trace["body"])
        detail["status"] = st
        detail["n_events"] = len(evs)
        if st != trace["expect_status"]:
            return False, f"sse status {st} != {trace['expect_status']}", detail
        if trace.get("expect_done_marker"):
            if not evs or evs[-1][1] != "[DONE]":
                return False, f"missing [DONE] marker; tail={evs[-2:]!r}", detail
        if "expect_text_contains" in trace:
            txt = ""
            cached = 0
            for _, d in evs:
                if d == "[DONE]":
                    continue
                obj = json.loads(d)
                txt += (obj.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                cached = max(cached, obj.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0))
            detail["cached_tokens"] = cached
            if trace["expect_text_contains"] not in txt:
                return False, f"sse text {txt!r} missing {trace['expect_text_contains']!r}", detail
            if cached < trace.get("expect_cached_tokens_gte", 0):
                return False, f"cached_tokens {cached} < {trace['expect_cached_tokens_gte']}", detail
        if "expect_anthropic_events" in trace:
            names = [e for e, _ in evs]
            for req_ev in trace["expect_anthropic_events"]:
                if req_ev not in names:
                    return False, f"missing anthropic sse event {req_ev!r} in {names}", detail

    elif kind == "asr_multipart":
        fields = {"model": trace["model"], "language": trace["language"]}
        if trace.get("dec_q4"):
            fields["dec_q4"] = "true"
        if trace.get("low_mem"):
            fields["low_mem"] = "true"
        st, _, raw = _multipart_asr(port, fields, _make_wav())
        detail["status"] = st
        if st != trace["expect_status"]:
            return False, f"asr status {st} != {trace['expect_status']} body={raw[:200]!r}", detail
        j = json.loads(raw.decode("utf-8"))
        if trace["expect_text_contains"] not in j.get("text", ""):
            return False, f"asr text {j.get('text')!r} missing {trace['expect_text_contains']!r}", detail

    elif kind == "power_mode_switch":
        mode = trace["mode"]
        st, _, raw = _http_req(port, "POST", "/v1/power-mode", {"mode": mode, "reload": True})
        if st != 200:
            return False, f"power-mode status {st}: {raw!r}", detail
        st2, _, raw2 = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "Mock-Llama-1B", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 16, "stream": False},
        )
        if st2 != 200:
            return False, f"chat after power-mode failed: {st2} {raw2!r}", detail
        content = json.loads(raw2.decode("utf-8"))["choices"][0]["message"]["content"]
        if f"Echo({trace['expect_echo_mode']})" not in content:
            return False, f"worker did not pick up power mode {mode!r}: {content!r}", detail

    elif kind == "chaos_disconnect":
        # Open SSE stream on slow request, read 2 chunks, abruptly drop TCP socket,
        # then verify worker cancels slot and inflight drops back to 0 cleanly.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
        body = json.dumps({
            "model": trace["model"],
            "messages": [{"role": "user", "content": "__MOCK_SLOW_STREAM__"}],
            "max_tokens": 60,
            "stream": True,
        }).encode()
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            conn.close()
            return False, f"slow stream status {resp.status}", detail
        for _ in range(4):
            resp.readline()
        resp.close()
        conn.close()  # abrupt client hangup (close both response wrapper and underlying socket)
        # Wait briefly and check /status shows inflight == 0 and cancels_seen >= 1
        deadline = time.time() + 4.0
        inflight = -1
        cancels = 0
        while time.time() < deadline:
            st, _, raw = _http_req(port, "GET", "/status")
            if st == 200:
                sj = json.loads(raw.decode("utf-8"))
                w = sj.get("workers", {}).get(trace["model"], {})
                inflight = w.get("inflight", -1)
                cancels = w.get("engine", {}).get("cancels_seen", 0)
                if inflight == 0 and cancels >= 1:
                    break
            time.sleep(0.08)
        detail["inflight_after"] = inflight
        detail["cancels_seen"] = cancels
        if inflight != 0 or cancels < 1:
            return False, f"disconnect did not cleanly cancel slot (inflight={inflight}, cancels={cancels})", detail

    elif kind == "chaos_status_under_load":
        # Hammer /status concurrently while streaming tokens (Opus #3: deque mutated during iteration)
        errors = []
        done_ev = threading.Event()

        def poller():
            for _ in range(trace.get("n_polls", 25)):
                try:
                    st, _, _ = _http_req(port, "GET", "/status", timeout=5.0)
                    if st != 200:
                        errors.append(f"status {st}")
                except Exception as exc:
                    errors.append(str(exc))
                if done_ev.is_set():
                    break
                time.sleep(0.01)

        t = threading.Thread(target=poller, daemon=True)
        t.start()
        st, evs = _sse_req(
            port,
            "/v1/chat/completions",
            {"model": trace["model"], "messages": [{"role": "user", "content": "__MOCK_SLOW_STREAM__"}], "max_tokens": 25, "stream": True},
        )
        done_ev.set()
        t.join(timeout=5.0)
        detail["sse_events"] = len(evs)
        detail["poll_errors"] = errors
        if st != 200 or errors:
            return False, f"status under load failed: st={st}, errors={errors[:3]}", detail

    elif kind == "chaos_crash_respawn":
        # Kill worker mid-SSE stream -> server returns SSE error event cleanly (never hangs),
        # and the very next request automatically respawns a fresh worker and returns 200!
        st, evs = _sse_req(
            port,
            "/v1/chat/completions",
            {"model": trace["model"], "messages": [{"role": "user", "content": "__MOCK_CRASH__"}], "max_tokens": 32, "stream": True},
        )
        has_err = any("error" in d for _, d in evs)
        if st != 200 or not has_err:
            return False, f"expected SSE error after crash; st={st}, evs={evs!r}", detail
        st2, _, raw2 = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": trace["model"], "messages": [{"role": "user", "content": "alive after crash?"}], "max_tokens": 16, "stream": False},
        )
        if st2 != 200:
            return False, f"auto-respawn after crash failed: {st2} {raw2!r}", detail
        detail["respawned_ok"] = True

    elif kind == "chaos_chat_and_asr":
        # Fire Chat + ASR simultaneously to test POOL.npu_exclusive serialization & lock handoff
        res = {}

        def do_chat():
            st, _, raw = _http_req(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": trace["model"], "messages": [{"role": "user", "content": "concurrent chat"}], "max_tokens": 16, "stream": False},
            )
            res["chat"] = (st, raw[:120])

        def do_asr():
            st, _, raw = _multipart_asr(port, {"model": "nano", "language": "en"}, _make_wav(b"MOCK_SLEEP_ASR"))
            res["asr"] = (st, raw[:120])

        t1 = threading.Thread(target=do_chat)
        t2 = threading.Thread(target=do_asr)
        t1.start()
        t2.start()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)
        detail["chat_status"] = res.get("chat", (0,))[0]
        detail["asr_status"] = res.get("asr", (0,))[0]
        if detail["chat_status"] != 200 or detail["asr_status"] != 200:
            return False, f"concurrent chat+asr failed: {res!r}", detail

    elif kind == "load_unload":
        m = trace["model"]
        st1, _, r1 = _http_req(port, "POST", "/v1/models/unload", {"model": m})
        st2, _, r2 = _http_req(port, "POST", "/v1/models/load", {"model": m})
        st3, _, r3 = _http_req(port, "POST", "/v1/models/load", {"model": "does-not-exist"})
        if st1 != 200 or st2 != 200 or st3 != 404:
            return False, f"load/unload statuses {(st1, st2, st3)} bodies {(r1[:80], r2[:80], r3[:80])}", detail

    else:
        return False, f"unknown trace kind {kind!r}", detail

    detail["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return True, "ok", detail


def run_layer2(traces_path=DEFAULT_TRACES):
    traces = json.load(open(traces_path, encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="hexengine_l2_")
    port = _free_port()
    lock_file = os.path.join(tmp, "npu.lock")
    models_dir = os.path.join(tmp, "models")
    os.makedirs(os.path.join(models_dir, "cohere-transcribe-2.0-nano"), exist_ok=True)
    _write_mock_gguf(os.path.join(models_dir, "Mock-Llama-1B.gguf"), "llama")
    _write_mock_gguf(os.path.join(models_dir, "Mock-Qwen2-1B.gguf"), "qwen2")
    _write_mock_gguf(os.path.join(models_dir, "Mock-Qwen3-1B.gguf"), "qwen3")

    env = dict(
        os.environ,
        HEXENGINE_BUILD=MOCK_DIR,
        HEXENGINE_MODELS=models_dir,
        HEXENGINE_NPU_LOCK=lock_file,
    )
    proc = subprocess.Popen(
        [sys.executable, SERVE_PY, "--models-dir", models_dir, "--port", str(port), "--no-kv-ssd"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    results = []
    server_stderr = ""
    leaks = {}
    try:
        # Wait for /health
        deadline = time.time() + 10.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                st, _, _ = _http_req(port, "GET", "/health", timeout=1.0)
                if st == 200:
                    ready = True
                    break
            except OSError:
                time.sleep(0.05)
        if not ready:
            err = proc.stderr.read().decode("utf-8", "replace") if proc.poll() is not None else "timeout"
            return {"layer": 2, "ok": False, "error": f"serve.py failed to start: {err}", "results": []}

        fd_before = _open_fd_count(proc.pid)
        for tr in traces:
            ok, msg, detail = run_trace(port, tr)
            results.append({"id": tr["id"], "kind": tr["kind"], "ok": ok, "msg": msg, "detail": detail})
        fd_after = _open_fd_count(proc.pid)
        leaks["fd_before"] = fd_before
        leaks["fd_after"] = fd_after
        leaks["fd_delta"] = (fd_after - fd_before) if (fd_before >= 0 and fd_after >= 0) else None
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                _, err_b = proc.communicate(timeout=8.0)
                server_stderr = err_b.decode("utf-8", "replace")
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5.0)
        else:
            server_stderr = proc.stderr.read().decode("utf-8", "replace")
        # Check no orphan child processes remain after graceful SIGTERM
        orphans = _child_pids(proc.pid)
        leaks["orphans_after_exit"] = orphans
        shutil.rmtree(tmp, ignore_errors=True)

    # Check FD leak threshold & zero orphans
    leak_ok = (len(leaks.get("orphans_after_exit", [])) == 0) and (
        leaks.get("fd_delta") is None or leaks["fd_delta"] <= 12
    )
    all_ok = all(r["ok"] for r in results) and leak_ok
    return {
        "layer": 2,
        "name": "serve.py Protocol & Chaos Trace Replay",
        "ok": all_ok,
        "passed": sum(1 for r in results if r["ok"]),
        "total": len(results),
        "leaks": leaks,
        "results": results,
        "stderr_tail": server_stderr.splitlines()[-10:],
    }


if __name__ == "__main__":
    rep = run_layer2()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    sys.exit(0 if rep["ok"] else 1)
