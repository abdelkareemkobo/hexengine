"""CPU tests. Run with uv run --with tokenizers --with jinja2 --with numpy python tools/test_edge_cli.py."""

import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import gguf_to_tokenizer as gguf
    from . import hex2_cli as cli
else:
    import gguf_to_tokenizer as gguf
    import hex2_cli as cli


MODELS = Path(os.getenv("HEXENGINE_MODELS", Path.home() / "hexagon" / "models"))
PPL = Path(os.getenv("HEX2_PPL_DIR", Path.home() / ".cache/hexengine/v2_ppl"))
REAL = [
    ("Llama-3.2-1B-Instruct-Q4_0.gguf", "prompt_llama.txt", "llama", "llama-bpe"),
    ("qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_qwen_chat.txt", "qwen2", "qwen2"),
    ("Qwen3-8B-Q4_K_M.gguf", "prompt_qwen3_chat.txt", "qwen3", "qwen2"),
]
TEXTS = [
    "Hello, It's WE'VE 12345678! ...   ??\n\n  Unicode ٤٢.",
    'def add(x, y):\n    return x + y\n\nint main() {\n\tprintf("hi");\n    return 0;\n}\n',
    "مرحبا! كيف يعمل معالج Hexagon NPU؟ 🚀🔥",
]


def fixture(path, kind="gpt2", pre="gpt-2", version=3):
    """A metadata-only GGUF with 256 single-byte pieces, forcing split UTF-8."""

    def string(s):
        data = s.encode()
        return struct.pack("<Q", len(data)) + data

    if kind == "gpt2":
        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        extra = iter(range(256, 512))
        tokens = [chr(i if i in visible else next(extra)) for i in range(256)]
    else:
        tokens = [f"<0x{i:02X}>" for i in range(256)]
    tokens += ["<bos>", "<eos>", "<think>"]
    if kind != "gpt2":
        tokens += ["<unk>", "▁", "a", "▁a"]
    n = len(tokens)
    values = {
        "model": (8, string(kind)),
        "pre": (8, string(pre)),
        "tokens": (9, struct.pack("<IQ", 8, n) + b"".join(map(string, tokens))),
        "token_type": (
            9,
            struct.pack("<IQ", 5, n) + struct.pack(f"<{n}i", *([1] * 256 + [3, 3, 4] + [1] * (n - 259))),
        ),
        "scores": (9, struct.pack("<IQ", 6, n) + struct.pack(f"<{n}f", *range(-n, 0))),
        "bos_token_id": (4, struct.pack("<I", 256)),
        "eos_token_id": (4, struct.pack("<I", 257)),
        "add_bos_token": (7, b"\0"),
    }
    path.write_bytes(
        struct.pack("<4sIQQ", b"GGUF", version, 100, len(values))
        + b"".join(string("tokenizer.ggml." + k) + struct.pack("<I", t) + v for k, (t, v) in values.items())
    )


class TokenizerTests(unittest.TestCase):
    def assert_stream(self, tok, ids, target):
        decoder = gguf.StreamDecoder(tok)
        chunks = [decoder.push(i) for i in ids] + [decoder.flush()]
        self.assertNotIn("\ufffd", "".join(chunks))
        self.assertEqual("".join(chunks), target)
        self.assertEqual(decoder.flush(), "")

    def test_real_models(self):
        for name, prompt, arch, pre in REAL:
            with self.subTest(model=name), tempfile.TemporaryDirectory() as cache:
                path = MODELS / name
                if not path.is_file():
                    self.skipTest(str(path))
                start = time.perf_counter()
                kv = gguf.read_gguf_metadata(path)
                elapsed = time.perf_counter() - start
                self.assertLess(elapsed, 0.5)
                self.assertEqual(kv["general.architecture"], arch)
                self.assertEqual(kv["tokenizer.ggml.pre"], pre)
                self.assertEqual(kv["tokenizer.ggml.model"], "gpt2")
                self.assertGreater(len(kv["tokenizer.ggml.merges"]), 100000)
                tok = gguf.EdgeTokenizer(path, cache=cache)
                start = time.perf_counter()
                cached = gguf.EdgeTokenizer(path, cache=cache)
                self.assertIs(cached.tokenizer, tok.tokenizer)
                warm = time.perf_counter() - start
                del cached
                print(f"\n{name} metadata {elapsed * 1000:.2f} ms, warm cache {warm * 1000:.2f} ms")
                self.assertLess(warm, 0.02)
                for text in TEXTS:
                    ids = tok.encode(text)
                    self.assertEqual(tok.decode(ids), text)
                    self.assert_stream(tok, ids, text)
                chat = tok.apply_chat_template([{"role": "user", "content": TEXTS[2]}])
                chat_ids = tok.encode(chat)
                self.assertEqual(tok.decode(chat_ids, False), chat)
                self.assertIn(TEXTS[2], chat)
                if arch == "llama":
                    markers = ["<|begin_of_text|>", "<|start_header_id|>", "<|eot_id|>"]
                    self.assertEqual(chat_ids.count(tok.bos_id), 1)
                else:
                    markers = ["<|im_start|>", "<|im_end|>"]
                for marker in markers:
                    self.assertIn(marker, chat)
                    self.assertIn(tok.tokenizer.token_to_id(marker), chat_ids)
                for i, kind in enumerate(kv["tokenizer.ggml.token_type"]):
                    if kind in (3, 4):
                        token = kv["tokenizer.ggml.tokens"][i]
                        self.assertEqual(tok.encode(token, add_bos=False), [i], token)
                self.assertIn(tok.eos_id, tok.stop_ids)
                self.assertIn(tok.eot_id, tok.stop_ids)
                self.assertEqual(set(tok.stop_ids), {128001, 128009} if arch == "llama" else {151643, 151645})

                # Optional independent oracle for digits, whitespace, Unicode and chat.
                if binary := os.getenv("LLAMA_TOKENIZE_CPU"):
                    for text in ("\n".join(TEXTS), chat):
                        ref = subprocess.check_output(
                            [binary, "-m", path, "--ids", "--no-escape", "--no-bos", "-p", text],
                            stderr=subprocess.DEVNULL,
                        )
                        self.assertEqual(tok.encode(text, add_bos=False), json.loads(ref))
                    print("CPU llama-tokenize matched raw and chat prompts")
                ref_path = PPL / prompt
                if not ref_path.is_file():
                    self.skipTest(str(ref_path))
                expected = json.loads(ref_path.read_text())
                bos = expected[0] == tok.bos_id
                text = tok.decode(expected[int(bos) :], skip_special_tokens=False)
                ids = tok.encode(text, add_bos=bos)
                self.assertEqual(ids, expected)
                print(f"{prompt} {len(ids)}/{len(expected)} IDs (100%)")
                gguf._load.cache_clear()
                with patch.object(gguf, "read_gguf_metadata", side_effect=AssertionError("metadata reread")):
                    start = time.perf_counter()
                    reopened = gguf.EdgeTokenizer(path, cache=cache)
                    loaded = time.perf_counter()
                    self.assertLess(loaded - start, 0.02)
                    self.assertEqual(reopened.encode(text, add_bos=bos), expected)
                    encoded = time.perf_counter()
                    print(
                        f"Disk reopen {(loaded - start) * 1000:.2f} ms, first encode incl. tokenizer load "
                        f"{(encoded - loaded) * 1000:.2f} ms"
                    )
                del reopened

    def test_metadata_types(self):
        fields = {}
        expected = {}
        for kind, fmt in enumerate("BbHhIif?xxQqd"):
            if fmt == "x":
                continue
            value = {"?": True, "f": 0.25, "d": -1.5}.get(fmt, 42 if fmt.isupper() else -3)
            fields[fmt] = struct.pack(">I" + fmt, kind, value)
            expected[fmt] = value
        fields["nested"] = struct.pack(">IIQIQhh", 9, 9, 1, 3, 2, -1, 2)
        expected["nested"] = [[-1, 2]]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "big-endian.gguf"
            path.write_bytes(
                struct.pack(">4sIQQ", b"GGUF", 3, 1, len(fields))
                + b"".join(struct.pack(">Q", len(k)) + k.encode() + v for k, v in fields.items())
            )
            self.assertEqual(gguf.read_gguf_metadata(path), expected)

    def test_byte_splits_and_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tiny.gguf"
            for pre in ("gpt-2", "llama3", "qwen2", "tekken", "tekken-num3", "smaug-bpe", "deepseek-llm"):
                with self.subTest(pre=pre):
                    fixture(path, pre=pre, version=2)
                    tok = gguf.EdgeTokenizer(path, cache=d)
                    text = TEXTS[2] + "€"
                    self.assertEqual(tok.encode(text), list(text.encode()))
                    self.assert_stream(tok, list(text.encode()), text)
                    decoder = gguf.StreamDecoder(tok)
                    self.assertEqual([decoder.push(i) for i in "🚀".encode()], ["", "", "", "🚀"])
                    self.assertEqual(decoder.push(0xF0) + decoder.flush(), "")
                    self.assertEqual(tok.encode("<think>", True), [256, 258])
                    # USER_DEFINED (type 4) tokens stay atomic AND survive skip_special_tokens=True.
                    self.assertEqual(tok.decode([256, 258], skip_special_tokens=True), "<think>")
                    self.assert_stream(tok, [256, 258], "<think>")
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                gguf.read_gguf_metadata(path)

    def test_sentencepiece(self):
        with tempfile.TemporaryDirectory() as d:
            for kind in ("llama", "gemma", "unigram"):
                with self.subTest(kind=kind):
                    path = Path(d) / f"{kind}.gguf"
                    fixture(path, kind)
                    tok = gguf.EdgeTokenizer(path, cache=d)
                    text = "a a  مرحبا 🚀"
                    ids = tok.encode(text)
                    self.assertIn(262, ids)
                    self.assertEqual(tok.decode(ids), text)
                    self.assert_stream(tok, ids, text)

    def test_external_priority(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tiny.gguf"
            fixture(path)
            extracted = gguf.EdgeTokenizer(path, cache=d).path
            fixture(path, pre="unsupported")
            config = path.with_name("tokenizer_config.json")
            config.write_text(json.dumps({"chat_template": "{{ bos_token }}{{ messages[0].content|tojson }}"}))
            adjacent = path.with_name("tokenizer.json")
            adjacent.write_bytes(extracted.read_bytes())
            tok = gguf.EdgeTokenizer(path, cache=d)
            self.assertEqual(tok.path, adjacent)
            self.assertEqual(tok.apply_chat_template([{"content": "ه"}]), '<bos>"ه"')
            adjacent.write_text("{}")
            self.assertEqual(gguf.EdgeTokenizer(path, extracted, cache=d).encode("abc"), [97, 98, 99])


MOCK = r"""
import json, os, sys
assert len(sys.argv) >= 4 and sys.argv[3] == "--stdio-server"
ctx = int(os.environ.get("HEX2_CTX", "4096"))
kv_type = os.environ.get("HEX2_KV_TYPE", "q8")
i = 4
while i < len(sys.argv):
    assert i + 1 < len(sys.argv)
    if sys.argv[i] == "--ctx":
        ctx = int(sys.argv[i + 1])
    elif sys.argv[i] == "--kv-type":
        kv_type = sys.argv[i + 1]
    else:
        raise AssertionError(f"unexpected flag {sys.argv[i]}")
    i += 2
assert kv_type in ("q8", "q4")
ctx = min(49152, max(128, (ctx + 31) // 32 * 32))
assert os.environ["ADSP_LIBRARY_PATH"]
def send(**event):
    print(json.dumps(event), flush=True)
send(type="ready", vocab_size=259, max_seq=ctx, kv_type=kv_type, eos_id=257, eot_id=-1, dim=2048, n_layers=16)
for n, line in enumerate(sys.stdin, 1):
    req = json.loads(line)
    assert req["id"] == n
    with open(os.environ["REQUEST_LOG"], "a") as f:
        f.write(line)
    if req["cmd"] == "quit":
        sys.exit(0)
    assert req["cmd"] == "generate"
    if req["seed"] == 666:
        send(id=n, type="error", message="mock error")
        continue
    room = ctx - len(req["prompt_ids"])
    ids = list("مرحباً 🚀STOPtail".encode())[:min(req["max_tokens"], room)]
    if req["stream"]:
        for token in ids:
            send(id=n, type="token", token_id=token, logit=14.25)
    send(id=n, type="done", tokens=ids, prompt_tokens=len(req["prompt_ids"]),
         generated_tokens=len(ids), prefill_ms=12.4, decode_ms=174.1, tok_s=258.5,
         finish_reason="length" if len(ids) == req["max_tokens"] else "max_seq" if len(ids) == room else "eos")
sys.exit("EOF without quit")
"""


class BridgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gguf = self.root / "mock.gguf"
        self.hex2 = self.root / "mock.hex2"
        self.hex2.write_bytes(b"mock")
        fixture(self.gguf)
        self.log = self.root / "requests"
        mock = self.root / "worker"
        mock.write_text(f"#!{sys.executable}\n" + MOCK)
        mock.chmod(0o700)
        env = patch.dict(os.environ, HEX2_BIN=str(mock), HEX2_CACHE_DIR=str(self.root), REQUEST_LOG=str(self.log))
        env.start()
        os.environ.pop("HEX2_CTX", None)
        os.environ.pop("HEX2_KV_TYPE", None)
        self.addCleanup(env.stop)
        self.tok = gguf.EdgeTokenizer(self.gguf)

    def requests(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_context(self):
        with patch.dict(os.environ, HEX2_CTX="16384"):
            for requested, effective in [(None, 16384), (1, 128), (4097, 4128), (49152, 49152), (50000, 49152)]:
                with cli.Hex2EngineClient(self.hex2, self.gguf, ctx=requested) as engine:
                    self.assertEqual(engine.ready["max_seq"], effective)
                    self.assertEqual(len(list(engine.generate([1] * (effective - 2)))), 2)
                    with self.assertRaisesRegex(ValueError, "Prompt must contain"):
                        cli._encode(engine, self.tok, "x" * effective)

    def test_serve_context(self):
        args = ["hex2", "serve", str(self.gguf), "--hex2", str(self.hex2), "--ctx", "32768"]
        with patch.object(sys, "argv", args), patch.object(cli, "Hex2Server") as server, patch.object(sys, "stderr"):
            cli.main()
            self.assertEqual(server.call_args.args[1].ready["max_seq"], 32768)

    def test_kv_type(self):
        with cli.Hex2EngineClient(self.hex2, self.gguf) as engine:
            self.assertEqual(engine.ready["kv_type"], "q8")
        with patch.dict(os.environ, HEX2_KV_TYPE="q4"):
            with cli.Hex2EngineClient(self.hex2, self.gguf) as engine:
                self.assertEqual(engine.ready["kv_type"], "q4")
            with cli.Hex2EngineClient(self.hex2, self.gguf, kv_type="q8") as engine:
                self.assertEqual(engine.ready["kv_type"], "q8")
        args = ["hex2", "serve", str(self.gguf), "--hex2", str(self.hex2), "--ctx", "32768", "--kv-type", "q4"]
        with patch.object(sys, "argv", args), patch.object(cli, "Hex2Server") as server, patch.object(sys, "stderr"):
            cli.main()
            self.assertEqual(server.call_args.args[1].ready["max_seq"], 32768)
            self.assertEqual(server.call_args.args[1].ready["kv_type"], "q4")

    def test_protocol(self):
        with cli.Hex2EngineClient(self.hex2, self.gguf) as engine:
            self.assertEqual(engine.ready["max_seq"], 4096)
            with self.assertRaisesRegex(RuntimeError, "mock error"):
                list(engine.generate([1], seed=666))
            early = engine.generate([1])
            self.assertEqual(next(early)["logit"], 14.25)
            early.close()
            events = engine.generate([1], max_tokens=2)
            self.assertEqual([next(events)["token_id"] for _ in range(2)], list("م".encode()))
            with self.assertRaises(StopIteration) as end:
                next(events)
            self.assertEqual(end.exception.value["tok_s"], 258.5)
        self.assertEqual(engine.proc.returncode, 0)
        self.assertEqual(self.requests()[-1], {"id": 4, "cmd": "quit"})

    def test_http(self):
        with (
            cli.Hex2EngineClient(self.hex2, self.gguf, ctx=1024) as engine,
            cli.Hex2Server(("127.0.0.1", 0), engine, self.tok, "tiny") as server,
        ):
            thread = threading.Thread(target=server.serve_forever, args=(0.02,))
            thread.start()
            try:
                self.check_endpoints(server.server_port)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(engine.proc.returncode, 0)

    def check_endpoints(self, port):
        def request(path, data=None, status=200):
            http = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                http.request("POST" if data else "GET", path, json.dumps(data) if data else None)
                response = http.getresponse()
                self.assertEqual(response.status, status)
                if response.getheader("Content-Type") == "text/event-stream":
                    chunks = []
                    while line := response.readline():
                        self.assertTrue(line.startswith(b"data: "))
                        self.assertEqual(response.readline(), b"\n")
                        if line == b"data: [DONE]\n":
                            return chunks
                        chunks.append(json.loads(line[6:]))
                    self.fail("Missing [DONE]")
                return json.load(response)
            finally:
                http.close()

        self.assertEqual(request("/health")["status"], "ok")
        self.assertEqual(request("/v1/models")["data"][0]["id"], "tiny")
        chat, raw = "/v1/chat/completions", "/v1/completions"
        body = {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.2,
            "seed": 13,
            "top_p": 0.8,
            "min_p": 0.1,
            "top_k": 12,
            "repeat_penalty": 1.3,
            "max_tokens": 99,
            "stop": ["STOP", "END"],
            "stream": False,
        }
        reply = request(chat, body)
        self.assertEqual(reply["choices"][0]["message"]["content"], "مرحباً 🚀")
        req = self.requests()[0]
        self.assertEqual(req["temp"], 0.2)
        for k in ("seed", "max_tokens", "top_p", "min_p", "top_k", "repeat_penalty", "stream"):
            self.assertEqual(req[k], body[k])
        self.assertEqual(req["stop_ids"], [257])
        self.assertEqual(self.tok.decode(req["prompt_ids"]), "user: hello\nassistant: ")
        self.assertEqual(reply["usage"]["prompt_tokens"], len(req["prompt_ids"]))
        for path, data in [(chat, body), (raw, {"prompt": "x", "stop": "STOP"})]:
            chunks = request(path, dict(data, stream=True))
            self.assertEqual(len({c["id"] for c in chunks}), 1)
            choices = [c["choices"][0] for c in chunks]
            self.assertEqual(choices[-1]["finish_reason"], "stop")
            if path == chat:
                self.assertEqual(choices[0]["delta"]["role"], "assistant")
                text = "".join(c["delta"].get("content", "") for c in choices)
            else:
                text = "".join(c["text"] for c in choices)
            self.assertEqual(text, "مرحباً 🚀")
        self.assertIn("error", request(chat, {"messages": []}, 400))
        self.assertIn("error", request(raw, {"prompt": "x" * 1024}, 400))
        self.assertIn("error", request(raw, {"prompt": "x", "seed": -1}, 400))
        self.assertIn("error", request(raw, {"prompt": "x", "max_tokens": 1 << 31}, 400))
        self.assertIn("error", request(raw, {"prompt": "x", "top_k": 1 << 31}, 400))
        self.assertIn("error", request(raw, {"prompt": "x", "seed": 1 << 64}, 400))
        self.assertEqual(request("/health?probe=1")["status"], "ok")
        limited = request(raw, {"prompt": "x" * 1022})["choices"][0]
        self.assertEqual((limited["text"], limited["finish_reason"]), ("م", "length"))
        partial = request(raw, {"prompt": "x", "stream": True, "stop": "tail!"})
        self.assertEqual("".join(c["choices"][0]["text"] for c in partial), "مرحباً 🚀STOPtail")
        self.assertIn("error", request(raw, {"prompt": "x", "seed": 666}, 500))
        self.assertIn("error", request(raw, {"prompt": "x", "seed": 666, "stream": True})[-1])
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(request, raw, {"prompt": "x", "max_tokens": n}) for n in (2, 4, 6)]
            for job, expected in zip(jobs, ("م", "مر", "مرح"), strict=True):
                choice = job.result()["choices"][0]
                self.assertEqual(choice["text"], expected)
                self.assertEqual(choice["finish_reason"], "length")

    def test_run_chat_and_sigint(self):
        def command(mode):
            return [sys.executable, cli.__file__, mode, self.gguf, "--hex2", self.hex2]

        run = subprocess.run(
            command("run") + ["-p", "hi" * 600, "--ctx", "4096", "--raw", "--stats", "--no-stream"],
            env=dict(os.environ, HEX2_CTX="1024"),
            check=True,
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(run.stdout.strip(), "مرحباً 🚀STOPtail")
        self.assertEqual(json.loads(run.stderr)["tok_s"], 258.5)
        chat = subprocess.run(
            command("chat") + ["--system", "rules", "--ctx", "16384"],
            input="a\nb\n/stats\n/reset\nc\n/quit\n",
            check=True,
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertIn("tok_s", chat.stderr)
        a, b, c, quit_req = self.requests()[2:]
        self.assertEqual([a["id"], b["id"], c["id"], quit_req["id"]], [1, 2, 3, 4])
        self.assertIn("user: a", self.tok.decode(b["prompt_ids"]))
        self.assertEqual(self.tok.decode(c["prompt_ids"]), "system: rules\nuser: c\nassistant: ")
        with subprocess.Popen(command("chat"), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            self.assertEqual(proc.stdout.read(2), b"> ")
            proc.send_signal(signal.SIGINT)
            self.assertEqual(proc.wait(timeout=5), 130)
        self.assertEqual(self.requests()[-1], {"id": 1, "cmd": "quit"})

    def test_auto_compile_run(self):
        # Minimal zero-layer test model exercises the actual CPU compiler, header and cache.
        def string(name):
            return struct.pack("<Q", len(name)) + name.encode()

        params = {
            "block_count": 0,
            "embedding_length": 64,
            "feed_forward_length": 128,
            "attention.head_count": 1,
            "attention.head_count_kv": 1,
        }
        model = self.gguf.read_bytes()
        n = struct.unpack_from("<Q", model, 16)[0]
        model = model[:8] + struct.pack("<QQ", 2, n + 1 + len(params)) + model[24:]
        model += string("general.architecture") + struct.pack("<I", 8) + string("llama")
        for key, value in params.items():
            model += string("llama." + key) + struct.pack("<II", 4, value)
        model += string("output_norm.weight") + struct.pack("<IQIQ", 1, 64, 0, 0)
        model += string("token_embd.weight") + struct.pack("<IQQIQ", 2, 64, 259, 0, 256)
        self.gguf.write_bytes(model + bytes(-len(model) % 32 + 256 * 260))
        prompt = self.root / "prompt"
        prompt.write_text("Hi")
        cmd = [
            sys.executable,
            cli.__file__,
            "run",
            self.gguf,
            "--prompt-file",
            prompt,
            "--chat",
            "--system",
            "rules",
        ]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.stdout.strip(), "مرحباً 🚀STOPtail")
        self.assertEqual(self.tok.decode(self.requests()[0]["prompt_ids"]), "system: rules\nuser: Hi\nassistant: ")
        cached = self.root / (gguf.cache_stem(self.gguf) + ".hex2")
        with cached.open("rb") as f:
            self.assertEqual(f.read(8), struct.pack("<4sI", b"HEX2", 3))
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_compile_cache(self):
        def compile_stub(cmd, **kwargs):
            self.assertEqual(cmd[2:5], ["--in", self.gguf, "--out"])
            self.assertEqual(cmd[-1].suffix, ".tmp")
            cmd[-1].write_bytes(b"compiled")

        with patch.object(cli.subprocess, "run", side_effect=compile_stub) as build:
            path = cli.compile_model(self.gguf)
            self.assertEqual(path.read_bytes(), b"compiled")
            self.assertEqual(path, cli.compile_model(self.gguf))
            self.assertEqual(build.call_count, 1)
            self.assertEqual(path.stem, gguf.cache_stem(self.gguf))
            build.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                cli.compile_model(self.gguf, path)
            self.assertEqual(path.read_bytes(), b"compiled")
            self.assertFalse(list(self.root.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
