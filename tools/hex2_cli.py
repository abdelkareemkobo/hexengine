"""Run a GGUF/.hex2 model, chat interactively, transcribe audio, or serve OpenAI-compatible completions locally."""

import argparse
import itertools
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jinja2 import TemplateError

if __package__:
    from . import gguf_to_tokenizer as edge
else:
    import gguf_to_tokenizer as edge


V2 = Path(__file__).resolve().parents[1]
BACKENDS = ("npu", "gpu")
SPEC_MODES = ("none", "suffix", "eagle3")
SPEC_MAX_K = 15
DEFAULTS = {
    "max_tokens": 128,
    "temp": 0.7,
    "top_k": 40,
    "top_p": 0.9,
    "min_p": 0.05,
    "repeat_penalty": 1.1,
    "repeat_last_n": 64,
    "seed": 42,
}


def compile_model(gguf, out=None):
    dest = Path(out) if out else edge.cache_dir() / (edge.cache_stem(gguf) + ".hex2")
    if not out and dest.is_file():
        return dest
    if dest.resolve() == Path(gguf).resolve():
        raise ValueError("Output would overwrite input GGUF")
    with edge.atomic_output(dest) as tmp:
        subprocess.run(
            [sys.executable, V2 / "tools/hex2_compile.py", "--in", gguf, "--out", tmp],
            check=True,
            stdout=sys.stderr,
        )
        if not tmp.stat().st_size:
            raise RuntimeError("Compiler produced no output")
    return dest


class Hex2EngineClient:
    """Serialize each complete request/reply exchange on one warm worker."""

    def __init__(
        self,
        hex2,
        gguf,
        *,
        ctx=None,
        kv_type=None,
        backend=None,
        spec=None,
        spec_k=None,
        draft_model=None,
        warmup=None,
    ):
        env = os.environ.copy()
        env.setdefault("ADSP_LIBRARY_PATH", str(V2 / "dsp/out"))
        binary = env.get("HEX2_BIN", V2 / "host/hex2_main")
        self.lock = threading.RLock()
        self.ids = itertools.count(1)
        self.lines = queue.SimpleQueue()
        self.reader = threading.Thread(target=self._pump, daemon=True)
        command = [binary, hex2, gguf, "--stdio-server"]
        if backend is not None:
            command.extend(["--backend", str(backend)])
        if ctx is not None:
            command.extend(["--ctx", str(ctx)])
        if kv_type is not None:
            command.extend(["--kv-type", str(kv_type)])
        if spec is not None:
            command.extend(["--spec", str(spec)])
        if spec_k is not None:
            command.extend(["--spec-k", str(spec_k)])
        if draft_model is not None:
            command.extend(["--draft-model", str(draft_model)])
        self.proc = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            start_new_session=True,
        )
        try:
            self.reader.start()
            if warmup:
                warmup()
            self.ready = self._read()
            if self.ready.get("type") != "ready":
                raise RuntimeError(f"Worker failed to start: {self.ready}")
        except BaseException:
            self.close()
            raise

    def _pump(self):
        try:
            for line in self.proc.stdout:
                self.lines.put(line)
        finally:
            self.lines.put(None)

    def _read(self):
        line = self.lines.get()
        if line is None:
            self.lines.put(None)
            raise RuntimeError("Worker closed stdout")
        try:
            return json.loads(line)
        except ValueError as e:
            raise RuntimeError(f"Invalid worker output: {line[:160]}") from e

    def _send(self, cmd, **params):
        rid = next(self.ids)
        data = json.dumps(dict(id=rid, cmd=cmd, **params), separators=(",", ":"), allow_nan=False)
        self.proc.stdin.write(data + "\n")
        self.proc.stdin.flush()
        return rid

    def generate(self, prompt_ids, *, stream=True, stop_ids=(), **params):
        """Yield token events (including logits). The generator returns the done event."""
        with self.lock:
            try:
                rid = self._send(
                    "generate", prompt_ids=prompt_ids, stop_ids=stop_ids, stream=stream, **(DEFAULTS | params)
                )
            except BrokenPipeError as e:
                raise RuntimeError("Worker closed stdin") from e
            while True:
                event = self._read()
                if event.get("id") != rid:
                    raise RuntimeError(f"Unexpected worker response id {event.get('id')}")
                kind = event.get("type")
                if kind == "done":
                    return event
                if kind == "error":
                    raise RuntimeError(event["message"])
                if kind != "token":
                    raise RuntimeError(f"Unknown worker response {kind}")
                try:
                    yield event
                except GeneratorExit:
                    # A disconnected HTTP client must not leave stale events for the next one.
                    while self._read()["type"] == "token":
                        pass
                    raise

    def close(self):
        with self.lock:
            if self.proc.stdin.closed:
                return
            try:
                self._send("quit")
            except BrokenPipeError:
                pass
            finally:
                try:
                    self.proc.stdin.close()
                except BrokenPipeError:
                    pass
                self.proc.wait()
                if self.reader.ident is not None:
                    self.reader.join()
                self.proc.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def complete(engine, tokenizer, prompt_ids, params, stops=(), emit=None):
    """Keep possible stop-string prefixes out of the response, even across tokens."""
    chunks = []
    pending = ""
    stopped = False
    decoder = edge.StreamDecoder(tokenizer) if emit else None

    def accept(text, final=False):
        nonlocal pending, stopped
        if stopped:
            return
        pending += text
        cut = min((i for s in stops if (i := pending.find(s)) >= 0), default=None)
        if cut is not None:
            stopped = True
        elif final:
            cut = len(pending)
        else:
            # Only withhold the longest suffix that can still become a stop.
            keep = 0
            for stop in stops:
                for n in range(min(len(stop) - 1, len(pending)), keep, -1):
                    if pending.endswith(stop[:n]):
                        keep = n
                        break
            cut = len(pending) - keep
        if cut:
            chunks.append(pending[:cut])
            if emit:
                emit(chunks[-1])
            pending = pending[cut:]

    vocab_size = engine.ready.get("vocab_size", 0)
    stop_ids = [idx for idx in tokenizer.stop_ids if 0 <= idx < vocab_size]
    for field in ("eos_id", "eot_id"):
        idx = engine.ready.get(field, -1)
        if 0 <= idx < vocab_size and idx not in stop_ids:
            stop_ids.append(idx)
    for stop in stops:
        if len(stop) != 1:
            continue
        idx = tokenizer.tokenizer.token_to_id(stop)
        if idx is not None and 0 <= idx < vocab_size and tokenizer.decode([idx], False) == stop and idx not in stop_ids:
            stop_ids.append(idx)
    with closing(engine.generate(prompt_ids, stream=bool(emit), stop_ids=stop_ids, **params)) as events:
        while True:
            try:
                event = next(events)
            except StopIteration as end:
                stats = end.value
                break
            if emit and not stopped:
                accept(decoder.push(event["token_id"]))
    if emit:
        accept(decoder.flush(), final=True)
    else:
        accept(tokenizer.decode(stats["tokens"]).rstrip("\ufffd"), final=True)
    if stopped:
        stats["finish_reason"] = "stop"
    return "".join(chunks), stats


def _parameters(body, defaults):
    params = defaults.copy()
    for key, default in DEFAULTS.items():
        value = body.get("temperature" if key == "temp" else key)
        if value is None:
            continue
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Expected a finite number for {key}")
        if type(default) is int and type(value) is not int:
            raise ValueError(f"Expected an integer for {key}")
        if (
            key in ("top_p", "min_p")
            and not 0 <= value <= 1
            or key in ("max_tokens", "repeat_penalty")
            and value <= 0
            or key != "repeat_last_n"
            and value < 0
            or key in ("max_tokens", "top_k", "repeat_last_n")
            and not -(1 << 31) <= value <= (1 << 31) - 1
            or key == "seed"
            and value > (1 << 64) - 1
        ):
            raise ValueError(f"Invalid {key}")
        params[key] = value
    spec = body.get("spec")
    if spec is not None:
        if not isinstance(spec, str) or spec not in SPEC_MODES:
            raise ValueError(f"Invalid spec {spec!r} (expected one of {', '.join(SPEC_MODES)})")
        params["spec"] = spec
    spec_k = body.get("spec_k")
    if spec_k is not None:
        if type(spec_k) is not int or not 1 <= spec_k <= SPEC_MAX_K:
            raise ValueError(f"Invalid spec_k (expected integer 1..{SPEC_MAX_K})")
        params["spec_k"] = spec_k
    return params


def _encode(engine, tok, text):
    ids = tok.encode(text)
    limit = engine.ready["max_seq"]
    if not 0 < len(ids) < limit:
        raise ValueError(f"Prompt must contain between 1 and {limit - 1} tokens, got {len(ids)}")
    return ids


class _Handler(BaseHTTPRequestHandler):
    timeout = 300

    def _json(self, body, status=200):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _sse(self, body):
        data = json.dumps(body, ensure_ascii=False) if body is not None else "[DONE]"
        self.wfile.write(f"data: {data}\n\n".encode())
        self.wfile.flush()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        model = self.server.model
        if path == "/health":
            live = self.server.engine.proc.poll() is None
            self._json({"status": "ok" if live else "offline", "model": model}, 200 if live else 503)
        elif path == "/v1/models":
            item = {"id": model, "object": "model", "owned_by": "local", "created": self.server.created}
            self._json({"object": "list", "data": [item]})
        else:
            self._json({"error": {"message": "Unknown endpoint"}}, 404)

    def do_POST(self):
        streaming = False
        try:
            path = self.path.split("?", 1)[0]
            chat = path == "/v1/chat/completions"
            if not chat and path != "/v1/completions":
                self._json({"error": {"message": "Unknown endpoint"}}, 404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8 * 1024 * 1024:
                raise ValueError("Invalid Content-Length")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict) or not isinstance(body.get("stream", False), bool):
                raise TypeError("Expected a request object with an optional boolean stream")
            tok = self.server.tokenizer
            if chat:
                messages = body.get("messages")
                if (
                    not isinstance(messages, list)
                    or not messages
                    or not all(
                        isinstance(m, dict)
                        and isinstance(m.get("role"), str)
                        and isinstance(m.get("content"), str)
                        for m in messages
                    )
                ):
                    raise ValueError("Expected messages with text roles and content")
                prompt = tok.apply_chat_template(messages)
            else:
                prompt = body.get("prompt")
                if not isinstance(prompt, str):
                    raise ValueError("Expected a text prompt")
            stops = body.get("stop")
            if stops is None:
                stops = []
            if isinstance(stops, str):
                stops = [stops]
            if not isinstance(stops, list) or any(not isinstance(s, str) or not s for s in stops):
                raise ValueError("Expected stop string or list of non-empty strings")
            params = _parameters(body, self.server.defaults)
            ids = _encode(self.server.engine, tok, prompt)
            base = {
                "id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
                "model": self.server.model,
                "created": int(time.time()),
                "object": "chat.completion" if chat else "text_completion",
            }

            def send(text="", reason=None, role=False):
                choice = {"index": 0, "finish_reason": reason}
                if chat:
                    choice["delta"] = {"role": "assistant"} if role else ({} if reason else {"content": text})
                else:
                    choice["text"] = text
                self._sse(dict(base, choices=[choice]))

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                streaming = True
                if chat:
                    base["object"] += ".chunk"
                    send(role=True)
            text, stats = complete(self.server.engine, tok, ids, params, stops, send if streaming else None)
            reason = "length" if stats["finish_reason"] in ("length", "max_tokens", "max_seq") else "stop"
            if streaming:
                send(reason=reason)
                self._sse(None)
            else:
                choice = {"index": 0, "finish_reason": reason}
                if chat:
                    choice["message"] = {"role": "assistant", "content": text}
                else:
                    choice["text"] = text
                p, n = stats["prompt_tokens"], stats["generated_tokens"]
                usage = {"prompt_tokens": p, "completion_tokens": n, "total_tokens": p + n}
                self._json(dict(base, choices=[choice], usage=usage))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except (TypeError, ValueError, TemplateError, OverflowError, RuntimeError) as e:
            status = 500 if isinstance(e, RuntimeError) else 400
            error = {
                "error": {"message": str(e), "type": "server_error" if status == 500 else "invalid_request_error"}
            }
            if streaming:
                self._sse(error)
                self._sse(None)
            else:
                self._json(error, status)


class Hex2Server(ThreadingHTTPServer):
    def __init__(self, address, engine, tokenizer, model, defaults=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model = model
        self.created = int(time.time())
        self.defaults = DEFAULTS | (defaults or {})
        super().__init__(address, _Handler)


def _console(args, engine, tok, params):
    initial = [{"role": "system", "content": args.system}] if args.system else []
    history = initial.copy()
    stats = None
    while True:
        if args.cmd == "chat":
            try:
                text = input("> ")
            except EOFError:
                return
            if text == "/quit":
                return
            if text == "/reset":
                history = initial.copy()
                stats = None
                continue
            if text == "/stats":
                print(json.dumps(stats) if stats else "No generation yet", file=sys.stderr)
                continue
            if not text.strip():
                continue
        else:
            text = args.prompt if args.prompt is not None else args.prompt_file.read_text()
        history.append({"role": "user", "content": text})
        emit = None if args.no_stream else lambda delta: print(delta, end="", flush=True)
        try:
            if args.cmd == "chat" or args.chat or args.system:
                text = tok.apply_chat_template(history)
            answer, done = complete(engine, tok, _encode(engine, tok, text), params, emit=emit)
        except (ValueError, TemplateError, RuntimeError) as e:
            if args.cmd == "run" or engine.proc.poll() is not None:
                raise
            history.pop()
            print(f"hex2: {e}", file=sys.stderr)
            continue
        print("" if emit else answer)
        stats = {k: v for k, v in done.items() if k not in ("id", "type", "tokens")}
        if args.stats:
            print(json.dumps(stats), file=sys.stderr)
        if args.cmd == "run":
            return
        history.append({"role": "assistant", "content": answer})


def _resolve_model(model, hex2, backend):
    model = Path(model)
    hex2_path = Path(hex2) if hex2 is not None else None
    effective_backend = backend or os.environ.get("HEX2_BACKEND") or "npu"
    is_hex2 = model.suffix.lower() == ".hex2"
    is_dir = model.is_dir()
    is_json = model.suffix.lower() == ".json"
    if is_hex2 or is_dir or is_json:
        if effective_backend != "gpu":
            raise ValueError(
                "Direct .hex2, .json, or model directory input requires --backend gpu "
                "(for --backend npu, pass a .gguf model with optional --hex2)"
            )
        if (is_dir or is_json) and hex2_path is None:
            raise ValueError("Directory or tokenizer JSON model input requires --hex2 <model.hex2>")
        resolved_hex2 = hex2_path or model
        if not resolved_hex2.is_file():
            raise FileNotFoundError(f"HEX2 file not found: {resolved_hex2}")
        return resolved_hex2, "none"
    if hex2_path is not None:
        if not hex2_path.is_file():
            raise FileNotFoundError(f"HEX2 file not found: {hex2_path}")
        return hex2_path, model
    return compile_model(model), model


def run_asr(model, audio, *, lang="en", hex2=None, gguf=None, ctx=None, max_tokens=None):
    model_path = Path(model)
    audio_path = Path(audio)
    hex2_opt = Path(hex2) if hex2 is not None else None
    gguf_opt = Path(gguf) if gguf is not None else None
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if hex2_opt is not None and not hex2_opt.is_file():
        raise FileNotFoundError(f"HEX2 file not found: {hex2_opt}")
    if gguf_opt is not None and not gguf_opt.is_file():
        raise FileNotFoundError(f"GGUF file not found: {gguf_opt}")

    env = os.environ.copy()
    env.pop("HEX2_BACKEND", None)
    env.pop("HEX2_SPEC", None)
    env.pop("HEX2_DRAFT_MODEL", None)
    env.setdefault("ADSP_LIBRARY_PATH", str(V2 / "dsp/out"))
    binary = env.get("HEX2_BIN", V2 / "host/hex2_main")

    if model_path.suffix.lower() == ".hex2":
        hex2_path = hex2_opt or model_path
        adjacent_gguf = model_path.with_suffix(".gguf")
        gguf_path = gguf_opt or (adjacent_gguf if adjacent_gguf.is_file() else None)
        if gguf_path is None:
            raise ValueError(
                "ASR with a .hex2 model requires its companion .gguf (for Mel frontend and vocab); "
                "pass --gguf <model.gguf> or pass the .gguf directly"
            )
    else:
        gguf_path = gguf_opt or model_path
        hex2_path = hex2_opt or compile_model(model_path)

    command = [binary, hex2_path, gguf_path, "--backend", "npu", "--asr", audio_path, "--lang", lang]
    if ctx is not None:
        command.extend(["--ctx", str(ctx)])
    if max_tokens is not None:
        command.extend(["--max-tokens", str(max_tokens)])
    return subprocess.run(command, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("compile", "run", "chat", "serve"):
        p = sub.add_parser(cmd)
        p.add_argument("model", type=Path)
        if cmd == "compile":
            p.add_argument("--out", type=Path)
            continue
        p.add_argument("--hex2", type=Path)
        p.add_argument(
            "--backend",
            choices=BACKENDS,
            help="Execution backend (npu or gpu, default HEX2_BACKEND or npu)",
        )
        p.add_argument(
            "--ctx", type=int, help="Session context in tokens (128–49152, rounded up to 32, default HEX2_CTX or 4096)"
        )
        p.add_argument(
            "--kv-type",
            choices=("q8", "q4"),
            help="KV cache quantization format (q8 or q4, default HEX2_KV_TYPE or q8)",
        )
        p.add_argument(
            "--spec",
            choices=SPEC_MODES,
            help="Speculative decoding mode (none, suffix, or eagle3, default HEX2_SPEC or none)",
        )
        p.add_argument(
            "--spec-k",
            type=int,
            help=f"Speculative draft length (1–{SPEC_MAX_K}, default HEX2_SPEC_K or 7)",
        )
        p.add_argument(
            "--draft-model",
            type=Path,
            help="EAGLE-3 draft model GGUF path (required for --spec eagle3, default HEX2_DRAFT_MODEL)",
        )
        p.add_argument("--tokenizer", type=Path)
        for key, value in DEFAULTS.items():
            p.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
        if cmd == "serve":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8080)
            continue
        p.add_argument("--system")
        p.add_argument("--stats", action="store_true")
        p.add_argument("--no-stream", action="store_true")
        if cmd == "run":
            prompt = p.add_mutually_exclusive_group(required=True)
            prompt.add_argument("-p", "--prompt")
            prompt.add_argument("--prompt-file", type=Path)
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--chat", action="store_true", help="Apply the model chat template")
            mode.add_argument("--raw", action="store_true", help="Use the prompt as-is (default)")
    p_asr = sub.add_parser("asr", help="Transcribe a WAV file with an ASR model")
    p_asr.add_argument("model", type=Path, help="ASR .gguf or precompiled .hex2 model")
    p_asr.add_argument("audio", type=Path, help="Input WAV audio file")
    p_asr.add_argument("--lang", default="en", help="Language code (e.g. en, ar; default: en)")
    p_asr.add_argument("--hex2", type=Path, help="Precompiled .hex2 path (skips compilation)")
    p_asr.add_argument("--gguf", type=Path, help="Companion GGUF path when model is a .hex2")
    p_asr.add_argument("--ctx", type=int, help="Decoder context length in tokens")
    p_asr.add_argument("--max-tokens", type=int, help="Maximum transcript tokens to decode")

    args = parser.parse_args()
    if args.cmd == "compile":
        print(compile_model(args.model, args.out))
        return
    if args.cmd == "asr":
        if args.max_tokens is not None and args.max_tokens <= 0:
            parser.error("--max-tokens must be positive")
        run_asr(
            args.model,
            args.audio,
            lang=args.lang,
            hex2=args.hex2,
            gguf=args.gguf,
            ctx=args.ctx,
            max_tokens=args.max_tokens,
        )
        return
    if args.cmd == "run" and args.raw and args.system:
        parser.error("--system requires chat mode")
    effective_backend = args.backend or os.environ.get("HEX2_BACKEND") or "npu"
    effective_spec = args.spec or os.environ.get("HEX2_SPEC") or "none"
    draft_env = os.environ.get("HEX2_DRAFT_MODEL")
    effective_draft = args.draft_model or (Path(draft_env) if draft_env else None)
    if effective_draft is not None and not effective_draft.is_file():
        raise FileNotFoundError(f"Draft model file not found: {effective_draft}")
    if effective_spec == "eagle3":
        if effective_draft is None:
            raise ValueError("--spec eagle3 requires --draft-model <draft.gguf> (or HEX2_DRAFT_MODEL)")
        if effective_backend != "npu":
            raise ValueError("--spec eagle3 requires --backend npu")
    if effective_draft is not None and effective_backend != "npu":
        raise ValueError("--draft-model (EAGLE-3) requires --backend npu")
    params = _parameters(dict(vars(args), temperature=args.temp), DEFAULTS)
    tok = edge.EdgeTokenizer(args.model, args.tokenizer)
    hex2, gguf_arg = _resolve_model(args.model, args.hex2, args.backend)
    model_id = args.model.resolve().name if args.model.is_dir() else args.model.stem
    # Load the cached HF model while the worker initializes its weights.
    with Hex2EngineClient(
        hex2,
        gguf_arg,
        ctx=args.ctx,
        kv_type=args.kv_type,
        backend=args.backend,
        spec=args.spec,
        spec_k=args.spec_k,
        draft_model=args.draft_model,
        warmup=lambda: tok.tokenizer,
    ) as engine:
        if args.cmd == "serve":
            with Hex2Server((args.host, args.port), engine, tok, model_id, params) as server:
                print(f"Listening on http://{args.host}:{server.server_port}", file=sys.stderr, flush=True)
                server.serve_forever()
        else:
            _console(args, engine, tok, params)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, TemplateError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"hex2: {exc}")
