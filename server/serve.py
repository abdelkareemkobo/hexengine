#!/usr/bin/env python3
"""HexEngine local inference server — stdlib only, binds 127.0.0.1.

  POST /v1/chat/completions   OpenAI: stream / non-stream, tools -> tool_calls, stop, <think> -> reasoning_content,
                              usage (+ prompt_tokens_details.cached_tokens) and timings
  POST /v1/messages           Anthropic Messages: system, text/tool_use/tool_result blocks, tools, stop_sequences,
                              full SSE event sequence or JSON; tool calls -> tool_use blocks, <think> -> thinking
  POST /v1/audio/transcriptions   Cohere Transcribe 2.0 WAV upload / raw WAV (or JSON {"path"} with --allow-local-paths)
  GET  /v1/models  /health  /status  /   (self-contained HTML dashboard, no external assets)

Every model runs in a resident `hex_llama_cli --stdio-server` worker (continuous batching up to --max-batch
sequences, block prefix KV cache in RAM + SSD). Workers are spawned under `flock /tmp/hexrt_npu.lock taskset -c CORES`,
so a resident worker owns the NPU; the LRU pool therefore keeps --max-loaded-models (default 1) workers and swaps
models on demand (drain in-flight requests -> clean quit -> spawn the requested model).

  python3 hexengine/serve.py [MODEL.gguf] [--models-dir DIR]... [--port 8080] [--ctx 2048] [--max-batch 8]
         [--hmx-batch-min 6] [--kv-ram-mb 256] [--kv-cache-dir DIR] [--no-kv-cache] [--max-loaded-models 1]
         [--idle-ttl SEC] [--pin MODEL]... [--spec ngram|eagle3] [--cores 6-17] [--threads N]
"""
import argparse, atexit, collections, contextlib, email.parser, email.policy, glob, json, os, queue, re, select, shutil, signal, struct
import subprocess, sys, tempfile, threading, time, urllib.parse, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
BUILD_DIR = os.environ.get("HEXENGINE_BUILD", os.path.join(ROOT, "build"))
RUNTIME = os.environ.get("HEXENGINE_RUNTIME", os.path.join(ROOT, "runtime"))
MODELS = os.environ.get("HEXENGINE_MODELS", os.path.join(ROOT, "models"))
EAGLE3 = f"{MODELS}/Llama-3.2-1B-Instruct-EAGLE3-Q4_0.gguf"
DSP = os.environ.get("ADSP_LIBRARY_PATH", os.path.join(RUNTIME, "dsp_out"))
NPU_LOCK = os.environ.get("HEXENGINE_NPU_LOCK", "/tmp/hexrt_npu.lock")
ASR_BIN = os.path.join(BUILD_DIR, "parakeet06b_cli")
ASR_MODEL = os.environ.get("HEXENGINE_PARAKEET_MODEL", os.path.join(MODELS, "parakeet-unified-en-0.6b-Q8_0.gguf"))
COHERE2_BIN = os.path.join(BUILD_DIR, "cohere2_cli")
COHERE2_NANO_DIR = os.path.join(MODELS, "cohere-transcribe-2.0-nano")
COHERE2_2B_DIR = os.path.join(MODELS, "cohere-transcribe-2.0")
SKIP_WORDS = ("mmproj", "eagle3", "dflash", "dspark", "vocab", "transcribe", "parakeet", "s1-mini")
SERVABLE_ARCH = ("llama", "qwen2", "qwen3", "olmoe", "qwen2moe", "qwen3moe", "mixtral")
POWER_MODES = ("low_power_saver", "power_saver", "high_power_saver", "low_balanced",
               "balanced", "high_performance", "sustained_high_performance", "burst")
ARGS = None
POOL = None
REGISTRY = None
T_START = time.time()


def log(msg):
    sys.stderr.write(f"[serve] {msg}\n")
    sys.stderr.flush()


def worker_env():
    e = dict(os.environ, ADSP_LIBRARY_PATH=os.environ.get("ADSP_LIBRARY_PATH", DSP))
    e["LD_LIBRARY_PATH"] = f"{BUILD_DIR}:{DSP}" + (":" + e["LD_LIBRARY_PATH"] if e.get("LD_LIBRARY_PATH") else "")
    return e


def soc_temp():
    """(max degC over all thermal zones, hottest zone name) — same sensors hex_llama_cli reports."""
    best, name = 0.0, ""
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            v = int(open(z + "/temp").read()) / 1000.0
            if best < v < 150:
                best, name = v, open(z + "/type").read().strip()
        except (OSError, ValueError):
            pass
    return round(best, 1), name


# ------------------------------------------------------------------------------------------------ model registry
def gguf_arch(path):
    """Architecture and historical Mixtral alias from GGUF metadata."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            f.read(4)
            _n_t, n_kv = struct.unpack("<QQ", f.read(16))
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

            def rd_str():
                (n,) = struct.unpack("<Q", f.read(8))
                return f.read(n).decode("utf-8", "replace")

            def skip(t):
                if t in sizes:
                    f.seek(sizes[t], 1)
                elif t == 8:
                    (n,) = struct.unpack("<Q", f.read(8)); f.seek(n, 1)
                elif t == 9:
                    et, = struct.unpack("<I", f.read(4)); (ln,) = struct.unpack("<Q", f.read(8))
                    if et in sizes:
                        f.seek(sizes[et] * ln, 1)
                    else:
                        for _ in range(ln):
                            skip(et)
            arch = None
            mixtral = False
            for _ in range(n_kv):
                key = rd_str()
                (t,) = struct.unpack("<I", f.read(4))
                if key == "general.architecture" and t == 8:
                    arch = rd_str()
                    if arch != "llama":
                        return arch
                elif key == "llama.expert_count" and t == 4:
                    mixtral = struct.unpack("<I", f.read(4))[0] > 0
                else:
                    skip(t)
                if arch == "llama" and mixtral:
                    return "mixtral"
            return arch
    except (OSError, struct.error):
        return None
    return None


class Registry:
    def __init__(self, files, dirs):
        self.models = collections.OrderedDict()
        for p in files:
            self.add(p, explicit=True)
        for d in dirs:
            for p in sorted(glob.glob(os.path.join(os.path.expanduser(d), "*.gguf"))):
                self.add(p)

    def add(self, path, explicit=False):
        path = os.path.abspath(path)
        mid = os.path.basename(path)[:-5] if path.endswith(".gguf") else os.path.basename(path)
        low = mid.lower()
        if not explicit and any(w in low for w in SKIP_WORDS):
            return
        if mid in self.models:
            return
        arch = gguf_arch(path)
        self.models[mid] = {"id": mid, "path": path, "arch": arch, "servable": arch in SERVABLE_ARCH,
                            "size_mb": round(os.path.getsize(path) / 1048576, 1) if os.path.exists(path) else 0}

    def servable(self):
        return [m for m in self.models.values() if m["servable"]]

    def resolve(self, name):
        """exact id / basename / case-insensitive substring; None -> caller falls back to the default model."""
        if not name:
            return None
        name = os.path.basename(str(name))
        name = name[:-5] if name.endswith(".gguf") else name
        if name in self.models and self.models[name]["servable"]:
            return name
        low = name.lower()
        for mid, m in self.models.items():
            if m["servable"] and mid.lower() == low:
                return mid
        for mid, m in self.models.items():
            if m["servable"] and low in mid.lower():
                return mid
        return None


# ------------------------------------------------------------------------------------------------ worker process
def _wrap_npu_cmd(cmd, cores=None):
    prefix = []
    if shutil.which("flock"):
        prefix += ["flock", NPU_LOCK]
    if cores and shutil.which("taskset"):
        prefix += ["taskset", "-c", cores]
    return prefix + cmd


class WorkerProc:
    """One resident `hex_llama_cli --stdio-server`: request lines in, id-tagged JSON events out (demultiplexed)."""

    def __init__(self, model_path, a, spec=None):
        self.model_path = model_path
        self.model_id = os.path.basename(model_path)[:-5]
        cmd = _wrap_npu_cmd([os.path.join(BUILD_DIR, "hex_llama_cli"), model_path,
               "--stdio-server", "--ctx", str(a.ctx)], getattr(a, "cores", None))
        if getattr(a, "power_mode", None):
            cmd += ["--power-mode", a.power_mode]
        if getattr(a, "threads", None):
            cmd += ["--threads", str(a.threads)]
        if getattr(a, "moe_hmx_min", None) is not None:
            cmd += ["--moe-hmx-min", str(a.moe_hmx_min)]
        spec = spec if spec is not None else getattr(a, "spec", None)
        if spec == "ngram":
            cmd += ["--spec-ngram", "6"]
        elif spec == "eagle3":
            cmd += ["--draft-eagle3", EAGLE3, "--spec-k", "4"]
        else:
            cmd += ["--max-batch", str(getattr(a, "max_batch", 8)), "--hmx-batch-min", str(getattr(a, "hmx_batch_min", 6)),
                    "--kv-ram-mb", str(getattr(a, "kv_ram_mb", 256)), "--prefill-chunk", str(getattr(a, "prefill_chunk", 512))]
            if getattr(a, "kv_cache_dir", None):
                cmd += ["--kv-cache-dir", a.kv_cache_dir]
            if getattr(a, "no_kv_cache", False):
                cmd += ["--no-kv-cache"]
            if getattr(a, "no_kv_ssd", False):
                cmd += ["--no-kv-ssd"]
        self.cmd = cmd
        t0 = time.time()
        self.p = subprocess.Popen(cmd, env=worker_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, start_new_session=True)
        self.err_tail = collections.deque(maxlen=12)
        self.queues = {}
        self.qlock = threading.Lock()
        self.wlock = threading.Lock()
        self.cv = threading.Condition()
        self.inflight = 0
        self.last_used = time.time()
        self.n_requests = 0
        self.n_done = 0
        self.tok_events = collections.deque(maxlen=20000)   # timestamps of delta events (aggregate tok/s window)
        self.last_done = None
        threading.Thread(target=self._drain_err, daemon=True).start()
        self.ready = self._wait_ready(getattr(a, "load_timeout", 180.0))
        self.spawn_s = round(time.time() - t0, 3)
        threading.Thread(target=self._reader, daemon=True).start()

    def _drain_err(self):
        for line in self.p.stderr:
            self.err_tail.append(line.decode("utf-8", "replace").rstrip())

    def _wait_ready(self, timeout):
        q = queue.Queue()
        def _pump():
            try:
                while True:
                    raw = self.p.stdout.readline()
                    q.put(raw)
                    if not raw:
                        return
                    try:
                        if json.loads(raw).get("ready"):
                            return
                    except ValueError:
                        pass
            except Exception:
                q.put(b"")
        t = threading.Thread(target=_pump, daemon=True)
        t.start()
        deadline = time.time() + timeout
        try:
            while True:
                rem = deadline - time.time()
                if rem <= 0:
                    raise RuntimeError("worker did not become ready in time")
                try:
                    raw = q.get(timeout=min(rem, 1.0))
                except queue.Empty:
                    if self.p.poll() is not None:
                        raise RuntimeError("worker exited during startup: " + " | ".join(self.err_tail))
                    continue
                if not raw:
                    try:
                        self.p.wait(timeout=5)
                    except Exception:
                        pass
                    raise RuntimeError("worker exited during startup: " + " | ".join(self.err_tail))
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                if ev.get("ready"):
                    return ev
        except BaseException:
            try:
                os.killpg(self.p.pid, signal.SIGTERM)
                self.p.wait(timeout=5)
            except Exception:
                pass
            raise

    def _reader(self):
        for raw in self.p.stdout:
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            t = ev.get("type")
            if t == "delta":
                ev["delta"] = ev.get("text", "")
                self.tok_events.append(time.time())
            elif t == "done":
                self.last_done = ev
                self.n_done += 1
            with self.qlock:
                q = self.queues.get(ev.get("id"))
                if t in ("done", "error", "stats", "kv_flushed", "config"):
                    self.queues.pop(ev.get("id"), None)
            if q is not None:
                q.put(ev)
        with self.qlock:   # EOF: worker died
            qs, self.queues = list(self.queues.values()), {}
        for q in qs:
            q.put({"type": "error", "error": "worker died: " + " | ".join(self.err_tail)})

    def alive(self):
        return self.p.poll() is None

    def _send(self, obj):
        with self.wlock:
            self.p.stdin.write((json.dumps(obj) + "\n").encode())
            self.p.stdin.flush()

    def submit(self, req):
        rid = req.get("id") or uuid.uuid4().hex
        req = dict(req, id=rid)
        q = queue.Queue()
        with self.qlock:
            self.queues[rid] = q
        try:
            self._send(req)
        except (BrokenPipeError, OSError, ValueError) as e:
            with self.qlock:
                self.queues.pop(rid, None)
            q.put({"type": "error", "error": f"worker pipe closed: {e}"})
        return rid, q

    def request(self, req, timeout=600.0):
        """Yield events ({"delta"}, optional {"type":"start"}, then {"done"} or {"error"}). Closing the generator
        early (client hang-up) cancels the sequence in the worker so its batch slot is freed."""
        rid, q = self.submit(req)
        self.n_requests += 1
        finished = False
        try:
            while True:
                try:
                    ev = q.get(timeout=timeout)
                except queue.Empty:
                    yield {"type": "error", "error": "worker timeout"}
                    return
                if ev.get("type") == "error" and "error" not in ev:
                    ev["error"] = "worker error"
                yield ev
                if ev.get("type") in ("done", "error") or ev.get("done") or (ev.get("error") and ev.get("type") is None):
                    finished = True
                    return
        finally:
            if not finished and self.alive():
                try:
                    self._send({"cancel": rid, "id": "cancel-" + rid})
                except (OSError, ValueError):
                    pass

    def control(self, obj, timeout=5.0):
        if not self.alive():
            return None
        rid, q = self.submit(dict(obj, id="ctl-" + uuid.uuid4().hex[:12]))
        try:
            return q.get(timeout=timeout)
        except queue.Empty:
            with self.qlock:
                self.queues.pop(rid, None)
            return None

    def tok_rate(self, window=10.0):
        now = time.time()
        evs = list(self.tok_events)
        n = sum(1 for t in reversed(evs) if now - t <= window)
        return round(n / window, 1)

    # lease bookkeeping (pool)
    def acquire(self):
        with self.cv:
            self.inflight += 1
            self.last_used = time.time()

    def release(self):
        with self.cv:
            self.inflight -= 1
            self.last_used = time.time()
            self.cv.notify_all()

    def wait_idle(self, timeout=None):
        with self.cv:
            return self.cv.wait_for(lambda: self.inflight == 0, timeout=timeout)

    def close(self):
        if self.p.poll() is None:
            try:
                self._send({"quit": True})
                self.p.stdin.close()
                self.p.wait(timeout=20)
            except Exception:  # noqa: BLE001
                pass
        try:
            os.killpg(self.p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception:  # noqa: BLE001
            pass
        if self.p.poll() is None:
            try:
                self.p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass


class Worker(WorkerProc):
    """Backward-compatible single-model handle used by `hexengine run` / `hexengine test`: Worker(args)."""

    def __init__(self, a):
        super().__init__(a.model, a, spec=getattr(a, "spec", None))


# ------------------------------------------------------------------------------------------------ LRU worker pool
class PoolFull(Exception):
    pass


class Pool:
    def __init__(self, a, registry):
        self.a = a
        self.reg = registry
        self.lock = threading.Lock()
        self.workers = collections.OrderedDict()      # model_id -> WorkerProc (LRU first)
        self.pins = set(a.pin_ids)
        self.swaps = 0
        self.swap_log = collections.deque(maxlen=20)
        self.asr_runs = 0
        if a.idle_ttl > 0:
            threading.Thread(target=self._reaper, daemon=True).start()

    def _spawn(self, mid):
        m = self.reg.models[mid]
        t0 = time.time()
        log(f"loading {mid} ...")
        w = WorkerProc(m["path"], self.a)
        log(f"{mid} resident in {time.time() - t0:.2f} s (worker load_ms {w.ready.get('load_ms')})")
        return w

    def _evict(self, mid, why):
        w = self.workers.pop(mid)
        t0 = time.time()
        w.wait_idle(timeout=15.0)
        w.close()
        self.swap_log.append({"t": round(time.time() - T_START, 1), "evicted": mid, "why": why,
                              "close_s": round(time.time() - t0, 2), "exit_code": w.p.returncode})
        log(f"evicted {mid} ({why}) in {time.time() - t0:.2f} s, exit {w.p.returncode}")

    @contextlib.contextmanager
    def lease(self, mid):
        with self.lock:
            w = self.workers.get(mid)
            if w is not None and not w.alive():
                log(f"worker for {mid} died: {' | '.join(w.err_tail)}")
                self.workers.pop(mid)
                w.close()
                w = None
            if w is None:
                while len(self.workers) >= self.a.max_loaded_models:
                    victim = next((m for m in self.workers if m not in self.pins), None)
                    if victim is None:
                        raise PoolFull("all resident workers are pinned (raise --max-loaded-models)")
                    self._evict(victim, f"LRU swap -> {mid}")
                    self.swaps += 1
                t0 = time.time()
                w = self._spawn(mid)
                self.swap_log.append({"t": round(time.time() - T_START, 1), "loaded": mid, "spawn_s": round(time.time() - t0, 2)})
                self.workers[mid] = w
            self.workers.move_to_end(mid)
            w.acquire()
        try:
            yield w
        finally:
            w.release()

    def _reaper(self):
        while True:
            time.sleep(2.0)
            with self.lock:
                for mid, w in list(self.workers.items()):
                    if mid in self.pins or w.inflight:
                        continue
                    if time.time() - w.last_used > self.a.idle_ttl:
                        self._evict(mid, f"idle > {self.a.idle_ttl:g} s")

    def npu_exclusive(self, fn):
        """Drain + stop every resident worker (they hold the NPU flock), run fn() under the NPU lock, re-pin."""
        with self.lock:
            for mid in list(self.workers):
                self._evict(mid, "NPU handoff to ASR")
            try:
                return fn()
            finally:
                self.asr_runs += 1
                for mid in self.pins:
                    if mid in self.reg.models and mid not in self.workers:
                        try:
                            self.workers[mid] = self._spawn(mid)
                        except Exception as e:  # noqa: BLE001
                            log(f"failed to respawn pinned model {mid} after ASR: {e}")

    def preload(self, mid):
        with self.lease(mid):
            pass

    def close(self):
        with self.lock:
            for mid in list(self.workers):
                self.workers.pop(mid).close()


# ------------------------------------------------------------------------------------------------ prompt rendering
def flatten_content(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    out = []
    for p in c:
        if isinstance(p, str):
            out.append(p)
        elif isinstance(p, dict):
            if p.get("type") in ("text", "input_text", "output_text", None) and "text" in p:
                out.append(p["text"])
            elif p.get("type") in ("image", "image_url", "input_image"):
                out.append("[image omitted]")
            elif p.get("type") == "tool_result":
                out.append(flatten_content(p.get("content")))
    return "".join(out)


def tool_specs_openai(tools):
    specs = []
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        if f.get("name"):
            specs.append({"name": f["name"], "description": f.get("description", ""), "parameters": f.get("parameters", {})})
    return specs


def tool_specs_anthropic(tools):
    return [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}
            for t in tools or [] if isinstance(t, dict) and t.get("name")]


def tool_system_text(specs):
    return ("You can call tools. Available tools (JSON schema):\n" + json.dumps(specs, ensure_ascii=False) +
            "\n\nWhen a tool is needed, reply ONLY with one line per call, exactly in this form:\n"
            '<tool_call>{"name": "<tool name>", "arguments": {<arguments as JSON>}}</tool_call>\n'
            "After you receive the tool result, answer the user normally. If no tool is needed, answer directly.")


def tool_call_text(name, args):
    return "<tool_call>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "</tool_call>"


def render(msgs, arch):
    """msgs: [{role: system|user|assistant|tool, content: str}]. A trailing assistant message is a prefill: it is
    rendered open (no end-of-turn) and the model continues it. Llama-3: BOS is added by the worker."""
    chatml = arch in ("qwen2", "qwen3", "qwen2moe", "qwen3moe")
    prefill = msgs and msgs[-1]["role"] == "assistant"
    if arch == "olmoe":
        out = ["<|endoftext|>"]
        for i, m in enumerate(msgs):
            role = m["role"]
            content = m["content"]
            if role == "tool":
                role = "user"
                content = f"<tool_response>\n{content}\n</tool_response>"
            out.append(f"<|{role}|>\n{content}")
            if not (prefill and i == len(msgs) - 1):
                out.append("<|endoftext|>\n" if role == "assistant" else "\n")
        if not prefill:
            out.append("<|assistant|>\n")
        return "".join(out), (msgs[-1]["content"] if prefill else "")
    if arch == "mixtral":
        out = []
        system = []
        for i, m in enumerate(msgs):
            role, content = m["role"], m["content"]
            if role == "system":
                system.append(content)
            elif role == "assistant":
                out.append(" " + content + ("" if i == len(msgs) - 1 else "</s>"))
            else:
                if system:
                    content = "\n\n".join([*system, content])
                    system.clear()
                out.append(f"[INST] {content} [/INST]")
        return "".join(out), (msgs[-1]["content"] if prefill else "")
    out = []
    if chatml and (not msgs or msgs[0]["role"] != "system"):
        out.append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n")
    for i, m in enumerate(msgs):
        role, c = m["role"], m["content"]
        last_open = prefill and i == len(msgs) - 1
        if chatml:
            if role == "tool":
                out.append(f"<|im_start|>user\n<tool_response>\n{c}\n</tool_response><|im_end|>\n")
            else:
                out.append(f"<|im_start|>{role}\n{c}" + ("" if last_open else "<|im_end|>\n"))
        else:
            r = "ipython" if role == "tool" else role
            out.append(f"<|start_header_id|>{r}<|end_header_id|>\n\n{c}" + ("" if last_open else "<|eot_id|>"))
    if not prefill:
        out.append("<|im_start|>assistant\n" if chatml else "<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(out), (msgs[-1]["content"] if prefill else "")


def openai_msgs(messages, specs):
    out = []
    for m in messages:
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role == "tool":
            out.append({"role": "tool", "content": flatten_content(m.get("content"))})
        elif role == "assistant":
            parts = [flatten_content(m.get("content"))]
            for tc in m.get("tool_calls") or []:
                f = tc.get("function", {})
                args = f.get("arguments", "{}")
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except ValueError:
                    pass
                parts.append(tool_call_text(f.get("name", ""), args))
            out.append({"role": "assistant", "content": "\n".join(p for p in parts if p)})
        elif role in ("system", "user"):
            out.append({"role": role, "content": flatten_content(m.get("content"))})
        else:
            raise ValueError(f"unsupported role {role!r}")
    return add_tool_system(out, specs)


def anthropic_msgs(system, messages, specs):
    out = []
    sys_text = flatten_content(system) if system else ""
    if sys_text:
        out.append({"role": "system", "content": sys_text})
    for m in messages:
        role, c = m.get("role"), m.get("content")
        if role not in ("user", "assistant"):
            raise ValueError(f"unsupported role {role!r}")
        if isinstance(c, str):
            out.append({"role": role, "content": c})
            continue
        text, tools_txt = [], []
        for b in c or []:
            t = b.get("type")
            if t == "text":
                text.append(b.get("text", ""))
            elif t == "tool_use":
                tools_txt.append(tool_call_text(b.get("name", ""), b.get("input", {})))
            elif t == "tool_result":
                if text:
                    out.append({"role": role, "content": "".join(text)}); text = []
                res = flatten_content(b.get("content"))
                out.append({"role": "tool", "content": ("ERROR: " if b.get("is_error") else "") + res})
            elif t in ("thinking", "redacted_thinking"):
                continue
            elif t in ("image", "document"):
                text.append("[" + t + " omitted]")
        body = "".join(text) + ("\n" if text and tools_txt else "") + "\n".join(tools_txt)
        if body or not out or out[-1]["role"] != "tool":
            if body or role == "assistant":
                out.append({"role": role, "content": body})
    return add_tool_system(out, specs)


def add_tool_system(msgs, specs):
    if not specs:
        return msgs
    if msgs and msgs[0]["role"] == "system":
        msgs[0] = {"role": "system", "content": msgs[0]["content"] + "\n\n" + tool_system_text(specs)}
    else:
        msgs.insert(0, {"role": "system", "content": tool_system_text(specs)})
    return msgs


# ------------------------------------------------------------------------------------------------ output parsing
TOOL_OPEN, TOOL_CLOSE, THINK_OPEN, THINK_CLOSE = "<tool_call>", "</tool_call>", "<think>", "</think>"


def _partial_suffix(s, tag):
    """length of the longest proper suffix of s that is a prefix of tag"""
    for k in range(min(len(tag) - 1, len(s)), 0, -1):
        if s.endswith(tag[:k]):
            return k
    return 0


class OutputParser:
    """Streaming split of model text into ('think', s) / ('text', s) pieces + tool calls at finish().
    <think>…</think> (at the start, or if the assistant prefill opened it) -> reasoning. With tools, everything from
    the first <tool_call> or ``` is held back and parsed at the end (non-tool remainder is released as text)."""

    def __init__(self, tool_names=(), prefill=""):
        self.tools = set(tool_names)
        self.buf = ""
        self.mode = "start"
        if prefill.rfind(THINK_OPEN) > prefill.rfind(THINK_CLOSE):
            self.mode = "think"
        self.held = None   # tool region text (when tools are present)
        self.text_all = []
        self.think_all = []

    def feed(self, s):
        self.buf += s
        out = []
        while True:
            if self.mode == "start":
                stripped = self.buf.lstrip()
                if stripped.startswith(THINK_OPEN):
                    self.buf = stripped[len(THINK_OPEN):]
                    self.mode = "think"
                    continue
                if THINK_OPEN.startswith(stripped) and stripped:
                    return out   # could still become <think>
                if not stripped and self.buf:
                    return out
                self.mode = "text"
                continue
            if self.mode == "think":
                i = self.buf.find(THINK_CLOSE)
                if i >= 0:
                    if i:
                        out.append(("think", self.buf[:i]))
                    self.buf = self.buf[i + len(THINK_CLOSE):].lstrip("\n")
                    self.mode = "text"
                    continue
                k = _partial_suffix(self.buf, THINK_CLOSE)
                emit, self.buf = self.buf[:len(self.buf) - k], self.buf[len(self.buf) - k:]
                if emit:
                    out.append(("think", emit))
                return self._log(out)
            if self.mode == "text":
                if self.held is not None:
                    self.held += self.buf
                    self.buf = ""
                    return self._log(out)
                if self.tools:
                    idx = [i for i in (self.buf.find(TOOL_OPEN), self.buf.find("```")) if i >= 0]
                    if idx:
                        i = min(idx)
                        if i:
                            out.append(("text", self.buf[:i]))
                        self.held, self.buf = self.buf[i:], ""
                        return self._log(out)
                    k = max(_partial_suffix(self.buf, TOOL_OPEN), _partial_suffix(self.buf, "```"))
                else:
                    k = 0
                emit, self.buf = self.buf[:len(self.buf) - k], self.buf[len(self.buf) - k:]
                if emit:
                    out.append(("text", emit))
                return self._log(out)

    def _log(self, out):
        for kind, s in out:
            (self.think_all if kind == "think" else self.text_all).append(s)
        return out

    def finish(self):
        """-> (final pieces, tool_calls[{name, arguments}])"""
        out = []
        rest = self.buf
        self.buf = ""
        if self.mode in ("start", "text") and self.held is None:
            # tools present + no explicit marker: whole answer may be a bare JSON call (Llama-3.2 native style)
            if rest:
                out.append(("text", rest))
            calls = []
            if self.tools:
                whole = "".join(self.text_all) + rest
                c = self._bare_json(whole)
                if c:
                    self.text_all, out = [], []
                    return self._log(out), [c]
            return self._log(out), calls
        if self.mode == "think":
            if rest:
                out.append(("think", rest))
            return self._log(out), []
        held = (self.held or "") + rest
        calls, remainder = self.extract_calls(held)
        if remainder.strip():
            out.append(("text", remainder if not calls else remainder.strip()))
        return self._log(out), calls

    def _bare_json(self, text):
        t = text.strip()
        if not (t.startswith("{") and t.endswith("}")):
            return None
        return self._as_call(t)

    def _as_call(self, js):
        try:
            o = json.loads(js)
        except ValueError:
            return None
        if not isinstance(o, dict):
            return None
        name = o.get("name") or (o.get("function") or {}).get("name")
        args = o.get("arguments", o.get("parameters", o.get("input", (o.get("function") or {}).get("arguments", {}))))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"input": args}
        if name in self.tools and isinstance(args, dict):
            return {"name": name, "arguments": args}
        return None

    def extract_calls(self, text):
        calls, spans = [], []
        for m in re.finditer(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", text, re.S):
            c = self._as_call(m.group(1).strip())
            if c is None:   # tolerate trailing junk after the JSON object
                body = m.group(1)
                j = body.rfind("}")
                c = self._as_call(body[:j + 1]) if j >= 0 else None
            if c:
                calls.append(c); spans.append(m.span())
        if not calls:
            for m in re.finditer(r"```(?:json|tool_call)?\s*(\{.*?\})\s*(?:```|$)", text, re.S):
                c = self._as_call(m.group(1))
                if c:
                    calls.append(c); spans.append(m.span())
        rem, last = [], 0
        for a, b in spans:
            rem.append(text[last:a]); last = b
        rem.append(text[last:])
        return calls, "".join(rem)


# ------------------------------------------------------------------------------------------------ HTTP layer
def worker_request(text, req, stops, extra_keys):
    w = {"prompt": text, "chat": False, "max_tokens": max(1, int(req.get("max_tokens") or req.get("max_completion_tokens") or ARGS.max_tokens))}
    t = req.get("temperature")
    w["temp"] = float(t) if t is not None else 0.0
    for k in ("top_p", "min_p", "top_k", "repeat_penalty", "presence_penalty", "repeat_last_n", "seed"):
        if req.get(k) is not None:
            w[k] = req[k]
    if stops:
        w["stop"] = [s for s in stops if isinstance(s, str) and s][:8]
    if req.get("cache") is False:
        w["cache"] = False
    for k in extra_keys:
        if k in req:
            w[k] = req[k]
    return w


def timings(d):
    return {k: d.get(k) for k in ("ttft_ms", "prefill_ms", "queue_ms", "decode_tok_s", "total_ms", "prefix_cached_tokens",
                                   "kv_tier", "batch_peak", "hmx_steps", "decode_steps", "nan_events")} | {
        "cached_tokens": d.get("prefix_cached_tokens", 0)}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120

    def _check_origin(self):
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        if ARGS.host in ("127.0.0.1", "localhost", "::1") and host and host not in ("127.0.0.1", "localhost", "[::1]"):
            self._err(403, f"disallowed Host header {host!r}")
            return False
        origin = self.headers.get("Origin")
        if origin:
            o_host = (urllib.parse.urlparse(origin).hostname or "").lower()
            if o_host not in ("127.0.0.1", "localhost", "::1"):
                self._err(403, f"disallowed Origin {origin!r}")
                return False
        return True

    def log_message(self, fmt, *a):
        if ARGS.verbose:
            sys.stderr.write("[http] " + fmt % a + "\n")

    def _send(self, code, obj, ctype="application/json", extra=None):
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _err(self, code, msg, anthropic=False):
        if anthropic:
            etype = {400: "invalid_request_error", 404: "not_found_error", 503: "overloaded_error"}.get(code, "api_error")
            return self._send(code, {"type": "error", "error": {"type": etype, "message": msg}})
        return self._send(code, {"error": {"message": msg, "type": "invalid_request_error" if code < 500 else "server_error"}})

    def _body(self, max_bytes=4 * 1024 * 1024):
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len == "":
            return b""
        try:
            n = int(raw_len)
        except ValueError as exc:
            raise ValueError("invalid Content-Length header") from exc
        if n < 0:
            raise ValueError("negative Content-Length")
        if n > max_bytes:
            raise OverflowError(f"request body exceeds {max_bytes} bytes")
        return self.rfile.read(n) if n else b""

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, data, event=None):
        try:
            payload = (f"event: {event}\n" if event else "") + "data: " + (data if isinstance(data, str) else json.dumps(data)) + "\n\n"
            self.wfile.write(payload.encode())
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    # ---------------------------------------------------------------- GET
    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/") or "/"
        if path == "/v1/models":
            data = [{"id": m["id"], "object": "model", "created": 0, "owned_by": "hexengine", "context_length": ARGS.ctx,
                     "arch": m["arch"], "loaded": m["id"] in POOL.workers} for m in REGISTRY.servable()]
            for aid in ASR_MODELS:
                data.append({"id": aid, "object": "model", "created": 0, "owned_by": "hexengine",
                             "arch": "asr", "loaded": False})
            return self._send(200, {"object": "list", "data": data})
        if path == "/health":
            return self._send(200, {"status": "ok", "loaded": list(POOL.workers), "uptime_s": round(time.time() - T_START, 1)})
        if path == "/status":
            return self._send(200, status_json())
        if path == "/":
            ui_path = os.path.join(HERE, "ui.html")
            html = open(ui_path, "rb").read() if os.path.isfile(ui_path) else DASHBOARD.encode()
            return self._send(200, html, "text/html; charset=utf-8")
        self._err(404, "not found")

    # ---------------------------------------------------------------- POST
    def do_POST(self):
        if not self._check_origin():
            return
        path = self.path.split("?")[0].rstrip("/")
        if path == "/v1/audio/transcriptions":
            return self.asr()
        if path == "/v1/power-mode":
            try:
                j = json.loads(self._body(65536) or b"{}")
                mode = str(j.get("mode", "")).strip()
            except Exception:
                return self._err(400, "invalid JSON body")
            if mode not in POWER_MODES:
                return self._err(400, f"invalid power mode {mode!r}; expected one of {POWER_MODES}")
            ARGS.power_mode = mode
            reloaded = []
            if j.get("reload", True):
                with POOL.lock:
                    for mid in list(POOL.workers):
                        POOL._evict(mid, f"power_mode -> {mode}")
                        reloaded.append(mid)
            return self._send(200, {"power_mode": mode, "reloaded": reloaded})
        if path == "/v1/models/load":
            try:
                j = json.loads(self._body(65536) or b"{}")
                mid = REGISTRY.resolve(j.get("model"))
            except Exception:
                return self._err(400, "invalid JSON body")
            if not mid:
                return self._err(404, f"unknown model {j.get('model')!r}")
            try:
                POOL.preload(mid)
            except PoolFull as e:
                return self._err(503, str(e))
            except RuntimeError as e:
                return self._err(500, f"worker failed to start: {e}")
            return self._send(200, {"loaded": mid})
        if path == "/v1/models/unload":
            try:
                j = json.loads(self._body(65536) or b"{}")
                mid = REGISTRY.resolve(j.get("model"))
            except Exception:
                return self._err(400, "invalid JSON body")
            if not mid:
                return self._err(404, f"unknown model {j.get('model')!r}")
            with POOL.lock:
                POOL.pins.discard(mid)
                if mid in POOL.workers:
                    POOL._evict(mid, "manual unload")
            return self._send(200, {"unloaded": mid})
        if path not in ("/v1/chat/completions", "/v1/messages"):
            self._body()
            return self._err(404, "not found")
        anth = path == "/v1/messages"
        try:
            req = json.loads(self._body() or b"{}")
            assert isinstance(req, dict)
            msgs_in = req["messages"]
            assert isinstance(msgs_in, list) and msgs_in
        except Exception:  # noqa: BLE001
            return self._err(400, "body must be JSON with a non-empty 'messages' list", anth)
        mid = REGISTRY.resolve(req.get("model")) or ARGS.default_model
        if mid is None:
            return self._err(503, "no servable model", anth)
        arch = REGISTRY.models[mid]["arch"]
        try:
            if anth:
                specs = tool_specs_anthropic(req.get("tools"))
                msgs = anthropic_msgs(req.get("system"), msgs_in, specs)
                stops = req.get("stop_sequences") or []
            else:
                specs = tool_specs_openai(req.get("tools")) if req.get("tool_choice") != "none" else []
                msgs = openai_msgs(msgs_in, specs)
                stops = req.get("stop") or []
                stops = [stops] if isinstance(stops, str) else stops
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return self._err(400, f"bad messages: {e}", anth)
        if not msgs:
            return self._err(400, "no renderable messages", anth)
        text, prefill = render(msgs, arch)
        try:
            w = worker_request(text, req, stops, ("return_tokens",))
        except (ValueError, TypeError) as e:
            return self._err(400, f"bad request parameter: {e}", anth)
        parser = OutputParser([s["name"] for s in specs], prefill)
        stream = bool(req.get("stream"))
        try:
            with POOL.lease(mid) as worker:
                if anth:
                    return self.anthropic(worker, w, mid, parser, stream)
                return self.openai(worker, w, mid, parser, stream, req)
        except PoolFull as e:
            return self._err(503, str(e), anth)
        except RuntimeError as e:
            return self._err(500, f"worker failed to start: {e}", anth)

    # ---------------------------------------------------------------- OpenAI
    def openai(self, worker, w, mid, parser, stream, req):
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        include_usage = True

        def chunk(delta, finish=None, extra=None):
            c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": mid,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if extra:
                c.update(extra)
            return c

        def pieces_to_delta(pcs):
            d = {}
            for kind, s in pcs:
                key = "reasoning_content" if kind == "think" else "content"
                d[key] = d.get(key, "") + s
            return d

        gen = worker.request(w)
        if stream:
            started, alive = False, True
            for ev in gen:
                t = ev.get("type")
                if t == "error":
                    if not started:
                        gen.close()
                        return self._err(400 if "prompt" in ev["error"] else 500, ev["error"])
                    self._sse({"error": {"message": ev["error"], "type": "server_error"}}); self._sse("[DONE]")
                    return
                if not started:
                    started = True
                    self._sse_start()
                    alive = self._sse(chunk({"role": "assistant", "content": ""}))
                if t == "delta":
                    d = pieces_to_delta(parser.feed(ev["text"]))
                    if d and alive:
                        alive = self._sse(chunk(d))
                    if not alive:
                        gen.close()   # client gone -> cancel in worker (frees the batch slot)
                        return
                elif t == "done":
                    pcs, calls = parser.finish()
                    d = pieces_to_delta(pcs)
                    if d:
                        self._sse(chunk(d))
                    finish = ev["finish_reason"] if ev["finish_reason"] in ("stop", "length") else "stop"
                    if calls:
                        tcs = [{"index": i, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                               for i, c in enumerate(calls)]
                        self._sse(chunk({"tool_calls": tcs}))
                        finish = "tool_calls"
                    n_p, n_c = ev["prompt_tokens"], ev["completion_tokens"]
                    extra = {"usage": {"prompt_tokens": n_p, "completion_tokens": n_c, "total_tokens": n_p + n_c,
                                       "prompt_tokens_details": {"cached_tokens": ev.get("prefix_cached_tokens", 0)}},
                             "timings": timings(ev)} if include_usage else None
                    self._sse(chunk({}, finish, extra))
                    self._sse("[DONE]")
            return
        done, err = None, None
        for ev in gen:
            t = ev.get("type")
            if t == "delta":
                parser.feed(ev["text"])
            elif t == "done":
                done = ev
            elif t == "error":
                err = ev["error"]
        if err or not done:
            return self._err(400 if err and "prompt" in err else 500, err or "no completion")
        _, calls = parser.finish()
        content = "".join(parser.text_all)
        msg = {"role": "assistant", "content": content if (content or not calls) else None}
        if parser.think_all:
            msg["reasoning_content"] = "".join(parser.think_all)
        finish = done["finish_reason"] if done["finish_reason"] in ("stop", "length") else "stop"
        if calls:
            msg["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                  "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                                 for c in calls]
            finish = "tool_calls"
        n_p, n_c = done["prompt_tokens"], done["completion_tokens"]
        body = {"id": cid, "object": "chat.completion", "created": created, "model": mid,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": n_p, "completion_tokens": n_c, "total_tokens": n_p + n_c,
                          "prompt_tokens_details": {"cached_tokens": done.get("prefix_cached_tokens", 0)}},
                "timings": timings(done)}
        if "tokens" in done:
            body["tokens"] = done["tokens"]
        self._send(200, body)

    # ---------------------------------------------------------------- Anthropic
    def anthropic(self, worker, w, mid, parser, stream):
        msg_id = "msg_" + uuid.uuid4().hex[:24]

        def stop_reason(done, calls):
            if calls:
                return "tool_use", None
            if done.get("finish_reason") == "length":
                return "max_tokens", None
            if done.get("stop_sequence"):
                return "stop_sequence", done["stop_sequence"]
            return "end_turn", None

        gen = worker.request(w)
        if not stream:
            done, err = None, None
            for ev in gen:
                t = ev.get("type")
                if t == "delta":
                    parser.feed(ev["text"])
                elif t == "done":
                    done = ev
                elif t == "error":
                    err = ev["error"]
            if err or not done:
                return self._err(400 if err and "prompt" in err else 500, err or "no completion", True)
            _, calls = parser.finish()
            content = []
            if parser.think_all:
                content.append({"type": "thinking", "thinking": "".join(parser.think_all), "signature": ""})
            text = "".join(parser.text_all)
            if text or not calls:
                content.append({"type": "text", "text": text})
            for c in calls:
                content.append({"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:24], "name": c["name"], "input": c["arguments"]})
            sr, ss = stop_reason(done, calls)
            return self._send(200, {"id": msg_id, "type": "message", "role": "assistant", "model": mid, "content": content,
                                    "stop_reason": sr, "stop_sequence": ss,
                                    "usage": {"input_tokens": done["prompt_tokens"], "output_tokens": done["completion_tokens"],
                                              "cache_read_input_tokens": done.get("prefix_cached_tokens", 0),
                                              "cache_creation_input_tokens": 0},
                                    "timings": timings(done)})
        # ---- streaming: message_start -> (content_block_start, *_delta, content_block_stop)* -> message_delta -> message_stop
        started, alive = False, True
        state = {"idx": -1, "kind": None}

        def open_block(kind):
            if state["kind"] == kind:
                return
            close_block()
            state["idx"] += 1
            state["kind"] = kind
            cb = {"type": "thinking", "thinking": "", "signature": ""} if kind == "think" else {"type": "text", "text": ""}
            self._sse({"type": "content_block_start", "index": state["idx"], "content_block": cb}, "content_block_start")

        def close_block():
            if state["kind"] is not None:
                self._sse({"type": "content_block_stop", "index": state["idx"]}, "content_block_stop")
                state["kind"] = None

        def emit(pcs):
            ok = True
            for kind, s in pcs:
                open_block(kind)
                delta = {"type": "thinking_delta", "thinking": s} if kind == "think" else {"type": "text_delta", "text": s}
                ok = self._sse({"type": "content_block_delta", "index": state["idx"], "delta": delta}, "content_block_delta")
            return ok

        def start(prompt_tokens, cached):
            self._sse_start()
            return self._sse({"type": "message_start", "message": {
                "id": msg_id, "type": "message", "role": "assistant", "model": mid, "content": [], "stop_reason": None,
                "stop_sequence": None, "usage": {"input_tokens": prompt_tokens, "output_tokens": 0,
                                                 "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}}},
                "message_start")

        for ev in gen:
            t = ev.get("type")
            if t == "error":
                if not started:
                    gen.close()
                    return self._err(400 if "prompt" in ev["error"] else 500, ev["error"], True)
                self._sse({"type": "error", "error": {"type": "api_error", "message": ev["error"]}}, "error")
                return
            if not started:
                started = True
                alive = start(ev.get("prompt_tokens", 0), ev.get("prefix_cached_tokens", 0))
                if alive:
                    self._sse({"type": "ping"}, "ping")
            if t == "delta":
                alive = emit(parser.feed(ev["text"])) and alive
                if not alive:
                    gen.close()
                    return
            elif t == "done":
                pcs, calls = parser.finish()
                emit(pcs)
                if not calls and state["idx"] < 0:
                    open_block("text")
                close_block()
                for c in calls:
                    state["idx"] += 1
                    tid = "toolu_" + uuid.uuid4().hex[:24]
                    self._sse({"type": "content_block_start", "index": state["idx"],
                               "content_block": {"type": "tool_use", "id": tid, "name": c["name"], "input": {}}}, "content_block_start")
                    self._sse({"type": "content_block_delta", "index": state["idx"],
                               "delta": {"type": "input_json_delta", "partial_json": json.dumps(c["arguments"], ensure_ascii=False)}},
                              "content_block_delta")
                    self._sse({"type": "content_block_stop", "index": state["idx"]}, "content_block_stop")
                sr, ss = stop_reason(ev, calls)
                self._sse({"type": "message_delta", "delta": {"stop_reason": sr, "stop_sequence": ss},
                           "usage": {"output_tokens": ev["completion_tokens"]}, "timings": timings(ev)}, "message_delta")
                self._sse({"type": "message_stop"}, "message_stop")

    # ---------------------------------------------------------------- ASR
    def asr(self):
        if not ASR_AVAILABLE:
            try:
                self._body(64 * 1024 * 1024)
            except Exception:
                pass
            return self._err(404, "ASR not available (cohere2_cli or model directory missing)")
        ctype = self.headers.get("Content-Type", "")
        try:
            body = self._body(64 * 1024 * 1024)
        except OverflowError as e:
            return self._err(413, str(e))
        except ValueError as e:
            return self._err(400, str(e))
        qs = {}
        if "?" in self.path:
            for k, vs in urllib.parse.parse_qs(self.path.split("?", 1)[1], keep_blank_values=True).items():
                if vs:
                    qs[k] = vs[0]
        req_model = qs.get("model")
        lang = qs.get("language") or qs.get("lang") or "en"
        dec_q4 = qs.get("dec_q4", "").lower() in ("1", "true", "yes")
        low_mem = qs.get("low_mem", "").lower() in ("1", "true", "yes")
        tmp = None
        try:
            if ctype.startswith("application/json"):
                if not getattr(ARGS, "allow_local_paths", False):
                    return self._err(403, "JSON 'path' mode is disabled (start server with --allow-local-paths, or upload WAV via multipart/form-data)")
                try:
                    j = json.loads(body or b"{}")
                    assert isinstance(j, dict)
                except Exception:
                    return self._err(400, "invalid JSON body")
                wav = j.get("path")
                req_model = j.get("model", req_model)
                lang = j.get("language") or j.get("lang") or lang
                dec_q4 = bool(j.get("dec_q4", dec_q4))
                low_mem = bool(j.get("low_mem", low_mem))
                if not wav or not os.path.isfile(wav):
                    return self._err(400, "JSON body needs an existing 'path'")
            else:
                data = body
                if ctype.startswith("multipart/form-data"):
                    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                        b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
                    data = None
                    for part in msg.iter_parts():
                        pname = part.get_param("name", header="content-disposition")
                        if pname == "file":
                            data = part.get_payload(decode=True)
                        elif pname == "model":
                            req_model = part.get_payload(decode=True).decode("utf-8", "replace").strip()
                        elif pname in ("language", "lang"):
                            lang = part.get_payload(decode=True).decode("utf-8", "replace").strip() or lang
                        elif pname == "dec_q4":
                            dec_q4 = part.get_payload(decode=True).decode("utf-8", "replace").strip().lower() in ("1", "true", "yes")
                        elif pname == "low_mem":
                            low_mem = part.get_payload(decode=True).decode("utf-8", "replace").strip().lower() in ("1", "true", "yes")
                    if data is None:
                        return self._err(400, "multipart body needs a 'file' field")
                if len(data) < 44 or data[:4] != b"RIFF":
                    return self._err(400, "only valid WAV (RIFF) audio is supported")
                fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="hexasr_")
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                wav = tmp

            if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", str(lang)) or str(lang).startswith("-"):
                return self._err(400, f"invalid language {lang!r}")
            model_id = resolve_asr_model(req_model)
            if not model_id:
                return self._err(404, f"unknown ASR model {req_model!r}; available: {list(ASR_MODELS)}")
            spec = ASR_MODELS[model_id]

            def run():
                t0 = time.time()
                if spec["kind"] == "cohere2":
                    base_cmd = [COHERE2_BIN, "--model", spec["path"], "--wav", wav, "--lang", lang]
                    if dec_q4:
                        base_cmd.append("--dec-q4")
                    if low_mem:
                        base_cmd.append("--low-mem")
                else:
                    base_cmd = [ASR_BIN, "--model", spec["path"], wav]
                cmd = _wrap_npu_cmd(base_cmd, getattr(ARGS, "cores", None))
                proc = subprocess.Popen(cmd, env=worker_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, start_new_session=True)
                try:
                    out, err = proc.communicate(timeout=600)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=5)
                    except Exception:
                        pass
                    raise
                return subprocess.CompletedProcess(cmd, proc.returncode, out, err), time.time() - t0

            t0 = time.time()
            try:
                p, run_s = POOL.npu_exclusive(run)
            except subprocess.TimeoutExpired:
                return self._err(504, f"{spec['kind']} timed out")
            if p.returncode != 0:
                return self._err(500, f"{spec['kind']} failed: " + (p.stderr or p.stdout)[-400:])
            if spec["kind"] == "cohere2":
                text = ""
                for line in p.stdout.splitlines():
                    if line.startswith("TEXT: "):
                        text = line[6:].strip()
                        break
                if not text:
                    text = p.stdout.strip()
            else:
                text = p.stdout.strip()
            self._send(200, {"text": text, "model": model_id, "language": lang,
                             "timings": {"asr_ms": round(run_s * 1000, 1), "total_ms": round((time.time() - t0) * 1000, 1)}})
        finally:
            if tmp:
                os.unlink(tmp)


def _discover_asr():
    found = {}
    if os.path.isfile(COHERE2_BIN):
        if os.path.isdir(COHERE2_NANO_DIR):
            found["cohere-transcribe-2.0-nano"] = {"kind": "cohere2", "path": COHERE2_NANO_DIR}
        if os.path.isdir(COHERE2_2B_DIR):
            found["cohere-transcribe-2.0"] = {"kind": "cohere2", "path": COHERE2_2B_DIR}
    if os.path.isfile(ASR_BIN) and os.path.isfile(ASR_MODEL):
        found["parakeet-unified-en-0.6b-Q8_0"] = {"kind": "parakeet", "path": ASR_MODEL}
    return found


ASR_MODELS = _discover_asr()
DEFAULT_ASR_MODEL = next(iter(ASR_MODELS), None)
ASR_AVAILABLE = bool(ASR_MODELS)


def resolve_asr_model(name):
    if not name:
        return DEFAULT_ASR_MODEL
    if name in ASR_MODELS:
        return name
    low = name.lower()
    aliases = {
        "nano": "cohere-transcribe-2.0-nano",
        "cohere2-nano": "cohere-transcribe-2.0-nano",
        "cohere-nano": "cohere-transcribe-2.0-nano",
        "2b": "cohere-transcribe-2.0",
        "cohere2": "cohere-transcribe-2.0",
        "cohere-2b": "cohere-transcribe-2.0",
        "parakeet": "parakeet-unified-en-0.6b-Q8_0",
    }
    target = aliases.get(low)
    if target and target in ASR_MODELS:
        return target
    for k in ASR_MODELS:
        if low in k.lower():
            return k
    return None


def status_json():
    temp, zone = soc_temp()
    workers = {}
    for mid, w in list(POOL.workers.items()):
        st = w.control({"stats": True}, timeout=3.0) if w.alive() else None
        workers[mid] = {"alive": w.alive(), "pid": w.p.pid, "inflight": w.inflight, "requests": w.n_requests,
                        "completed": w.n_done, "idle_s": round(time.time() - w.last_used, 1), "spawn_s": w.spawn_s,
                        "load_ms": w.ready.get("load_ms"), "batched": w.ready.get("batched", False),
                        "max_batch": w.ready.get("max_batch"), "hmx_batch_min": w.ready.get("hmx_batch_min"),
                        "ctx": w.ready.get("ctx"), "kv_dir": w.ready.get("kv_dir"),
                        "agg_tok_s_10s": w.tok_rate(10.0), "pinned": mid in POOL.pins,
                        "engine": {k: v for k, v in (st or {}).items() if k not in ("id", "type", "kv")},
                        "kv_cache": (st or {}).get("kv")}
    active = sum(v["engine"].get("active", 0) for v in workers.values())
    return {"server": "hexengine", "uptime_s": round(time.time() - T_START, 1), "port": ARGS.port,
            "models": [dict(m, loaded=m["id"] in POOL.workers, pinned=m["id"] in POOL.pins) for m in REGISTRY.models.values()],
            "default_model": ARGS.default_model, "max_loaded_models": ARGS.max_loaded_models, "idle_ttl_s": ARGS.idle_ttl,
            "workers": workers, "active_sequences": active,
            "aggregate_tok_s_10s": round(sum(v["agg_tok_s_10s"] for v in workers.values()), 1),
            "swaps": POOL.swaps, "swap_log": list(POOL.swap_log),
            "asr": {"available": ASR_AVAILABLE, "default": DEFAULT_ASR_MODEL, "models": list(ASR_MODELS), "runs": POOL.asr_runs},
            "thermal": {"max_c": temp, "zone": zone}, "power_mode": getattr(ARGS, "power_mode", "burst"),
            "power_modes": list(POWER_MODES), "npu_lock": NPU_LOCK}


DASHBOARD = """<!doctype html><html><head><meta charset="utf-8"><title>HexEngine</title>
<style>
body{font:14px/1.45 system-ui,sans-serif;margin:24px;background:#101418;color:#dde3ea}
h1{font-size:20px;margin:0 0 4px} .sub{color:#8a96a3;margin-bottom:18px}
.tiles{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:18px}
.tile{background:#182029;border:1px solid #26313c;border-radius:8px;padding:10px 14px;min-width:150px}
.tile b{display:block;font-size:22px;color:#fff} .tile span{color:#8a96a3;font-size:12px}
table{border-collapse:collapse;width:100%;margin-bottom:18px;background:#182029}
th,td{border-bottom:1px solid #26313c;padding:6px 8px;text-align:left;font-variant-numeric:tabular-nums}
th{color:#8a96a3;font-weight:600} .ok{color:#5fd38d} .no{color:#8a96a3} h2{font-size:15px;margin:14px 0 6px}
code{color:#9cc9ff}
</style></head><body>
<h1>HexEngine agent server</h1>
<div class="sub">Snapdragon X2 Elite &middot; Oryon CPU + Hexagon v81 HMX &middot; continuous batching + block prefix KV cache &middot; <span id="up"></span></div>
<div class="tiles">
 <div class="tile"><b id="agg">-</b><span>aggregate tok/s (10 s)</span></div>
 <div class="tile"><b id="act">-</b><span>active sequences</span></div>
 <div class="tile"><b id="temp">-</b><span>SoC max temp</span></div>
 <div class="tile"><b id="hits">-</b><span>KV blocks RAM / SSD hits</span></div>
 <div class="tile"><b id="swaps">-</b><span>model swaps</span></div>
</div>
<h2>Resident workers</h2><table id="wk"><thead><tr><th>model</th><th>pid</th><th>inflight</th><th>batch (max / HMX&ge;)</th>
<th>requests</th><th>tokens</th><th>HMX steps / steps</th><th>KV RAM</th><th>RAM / SSD hit blocks</th><th>SSD writes</th><th>idle s</th></tr></thead><tbody></tbody></table>
<h2>Models</h2><table id="md"><thead><tr><th>id</th><th>arch</th><th>size MB</th><th>servable</th><th>loaded</th><th>pinned</th></tr></thead><tbody></tbody></table>
<div class="sub">Endpoints: <code>POST /v1/chat/completions</code> <code>POST /v1/messages</code> <code>GET /v1/models</code> <code>GET /status</code> <code>GET /health</code> <span id="asr"></span></div>
<script>
function td(v){const e=document.createElement('td');e.textContent=(v===undefined||v===null)?'-':v;return e}
async function tick(){
 try{const s=await (await fetch('/status')).json();
  document.getElementById('up').textContent='up '+s.uptime_s+' s';
  document.getElementById('agg').textContent=s.aggregate_tok_s_10s;
  document.getElementById('act').textContent=s.active_sequences;
  document.getElementById('temp').textContent=s.thermal.max_c+' \\u00b0C';
  document.getElementById('swaps').textContent=s.swaps;
  document.getElementById('asr').textContent=s.asr.available?' POST /v1/audio/transcriptions':'';
  let rh=0,sh=0;const wb=document.querySelector('#wk tbody');wb.innerHTML='';
  for(const [m,w] of Object.entries(s.workers)){const e=w.engine||{},k=w.kv_cache||{};rh+=k.ram_hit_blocks||0;sh+=k.ssd_hit_blocks||0;
   const r=document.createElement('tr');
   [m,w.pid,w.inflight,(w.max_batch||1)+' / '+(w.hmx_batch_min||'-'),w.requests,e.generated_tokens,(e.hmx_decode_steps||0)+' / '+(e.decode_steps||0),
    k.ram_used_mb!==undefined?k.ram_used_mb+' / '+k.ram_cap_mb+' MB':'-',(k.ram_hit_blocks||0)+' / '+(k.ssd_hit_blocks||0),k.ssd_writes,w.idle_s].forEach(v=>r.appendChild(td(v)));
   wb.appendChild(r)}
  document.getElementById('hits').textContent=rh+' / '+sh;
  const mb=document.querySelector('#md tbody');mb.innerHTML='';
  for(const m of s.models){const r=document.createElement('tr');
   [m.id,m.arch,m.size_mb,m.servable?'yes':'no',m.loaded?'\\u25cf':'',m.pinned?'pin':''].forEach(v=>r.appendChild(td(v)));
   if(m.loaded)r.className='ok'; else if(!m.servable)r.className='no'; mb.appendChild(r)}
 }catch(e){document.getElementById('up').textContent='status error: '+e}
}
tick();setInterval(tick,2000);
</script></body></html>"""


def main():
    global ARGS, POOL, REGISTRY
    ap = argparse.ArgumentParser(description="HexEngine agent server (OpenAI + Anthropic APIs, LRU multi-model)")
    ap.add_argument("model", nargs="?", help="single model to serve and preload (backward compatible)")
    ap.add_argument("--models-dir", action="append", default=[], help=f"scan DIR for *.gguf (repeatable; default {MODELS} if no model)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ctx", type=int, default=2048, help="context tokens per sequence (<= 8192)")
    ap.add_argument("--spec", choices=["ngram", "eagle3"], help="speculative decoding (lossless, greedy; disables batching)")
    ap.add_argument("--cores", default=None, help="optional taskset CPU range (e.g. 6-17 on Snapdragon X2 Elite)")
    ap.add_argument("--power-mode", default="burst",
                    choices=["low_power_saver", "power_saver", "high_power_saver", "low_balanced",
                             "balanced", "high_performance", "sustained_high_performance", "burst"],
                    help="Hexagon NPU power/polling mode (default: burst)")
    ap.add_argument("--allow-local-paths", action="store_true", help="allow JSON {\"path\": ...} in /v1/audio/transcriptions (off by default)")
    ap.add_argument("--threads", type=int, help="worker threads (default: tuning plan / 12)")
    ap.add_argument("--max-tokens", type=int, default=256, help="default max_tokens when a request omits it")
    ap.add_argument("--load-timeout", type=float, default=180.0)
    ap.add_argument("--max-batch", type=int, default=8, help="concurrent sequences per worker (<= 16)")
    ap.add_argument("--hmx-batch-min", type=int, default=6, help="batched decode with M >= N rows runs on Hexagon HMX")
    ap.add_argument("--moe-hmx-min", type=int, default=8, help="minimum grouped rows for an HMX expert")
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--kv-ram-mb", type=int, default=256)
    ap.add_argument("--kv-cache-dir", help="SSD tier root (default ~/.cache/hexengine/kv_blocks)")
    ap.add_argument("--no-kv-cache", action="store_true")
    ap.add_argument("--no-kv-ssd", action="store_true")
    ap.add_argument("--max-loaded-models", type=int, default=1,
                    help="resident workers; each holds the NPU flock for its lifetime, so values > 1 only make sense "
                         "for distinct NPUs/lock files (default 1)")
    ap.add_argument("--idle-ttl", type=float, default=0.0, help="unload unpinned workers idle for SEC seconds (0 = never)")
    ap.add_argument("--pin", action="append", default=[], help="model id/path to keep resident (repeatable)")
    ap.add_argument("--no-preload", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ARGS = ap.parse_args()
    if ARGS.max_loaded_models > 1:
        log("WARNING: every worker holds the NPU flock while resident; a 2nd resident worker would block in flock "
            "until the 1st exits. Clamping --max-loaded-models to 1 (models still swap on demand, LRU).")
        ARGS.max_loaded_models = 1
    files = [ARGS.model] if ARGS.model else []
    dirs = ARGS.models_dir or ([] if ARGS.model else [MODELS])
    for f in files + [p for p in ARGS.pin if p.endswith(".gguf")]:
        if not os.path.isfile(f):
            sys.exit(f"model not found: {f}")
    REGISTRY = Registry(files + [p for p in ARGS.pin if p.endswith(".gguf")], dirs)
    if not REGISTRY.servable():
        sys.exit("no servable GGUF models found")
    ARGS.pin_ids = [REGISTRY.resolve(p) for p in ARGS.pin]
    if None in ARGS.pin_ids:
        sys.exit(f"--pin: unknown model in {ARGS.pin}")
    if ARGS.model:
        ARGS.default_model = REGISTRY.resolve(ARGS.model)
    elif ARGS.pin_ids:
        ARGS.default_model = ARGS.pin_ids[0]
    else:
        llama = [m["id"] for m in REGISTRY.servable() if m["id"] == "Llama-3.2-1B-Instruct-Q4_0"]
        ARGS.default_model = llama[0] if llama else REGISTRY.servable()[0]["id"]
    ARGS.model_id = ARGS.default_model
    POOL = Pool(ARGS, REGISTRY)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    atexit.register(POOL.close)
    if not ARGS.no_preload:
        try:
            POOL.preload(ARGS.default_model)
        except RuntimeError as e:
            sys.exit(f"Failed to preload {ARGS.default_model}: {e}\n"
                     f"Note: hex_llama_cli LLM inference requires Hexagon v81 FastRPC (build with FASTRPC_INC + runtime/dsp_out).")
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    srv.daemon_threads = True
    print(f"serving {len(REGISTRY.servable())} model(s) on http://{ARGS.host}:{ARGS.port} (default {ARGS.default_model}, "
          f"resident {list(POOL.workers)}, max_batch {ARGS.max_batch}, ctx {ARGS.ctx}, ASR {'on' if ASR_AVAILABLE else 'off'})",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        POOL.close()


if __name__ == "__main__":
    main()
