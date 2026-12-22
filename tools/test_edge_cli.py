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
    from . import hex2_compile as h2c
else:
    import gguf_to_tokenizer as gguf
    import hex2_cli as cli
    import hex2_compile as h2c

import numpy as np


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

    def test_direct_hex2_and_directory_tokenizer(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src_gguf = root / "seed.gguf"
            fixture(src_gguf)
            raw_tok = json.loads(gguf.EdgeTokenizer(src_gguf, cache=root / "seed_cache").path.read_text())
            # Add <|eot|> and TemplateProcessing post-processor (mirrors HF models like Muse-Glimmer).
            raw_tok["model"]["vocab"]["<|eot|>"] = 259
            raw_tok["added_tokens"].append(
                {
                    "id": 259,
                    "content": "<|eot|>",
                    "normalized": False,
                    "special": True,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                }
            )
            raw_tok["post_processor"] = {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                ],
                "pair": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "<bos>", "type_id": 1}},
                    {"Sequence": {"id": "B", "type_id": 1}},
                ],
                "special_tokens": {"<bos>": {"id": "<bos>", "ids": [256], "tokens": ["<bos>"]}},
            }
            tok_dir = root / "hf-model-1.5"
            tok_dir.mkdir()
            tok_json = tok_dir / "tokenizer.json"
            tok_json.write_text(json.dumps(raw_tok), encoding="utf-8")
            (tok_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<bos>", "eos_token": "<eos>"}), encoding="utf-8"
            )
            (tok_dir / "chat_template.jinja").write_text(
                "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}"
                "{{- bos_token -}}effort={{ reasoning_effort }}|"
                "{%- for m in messages -%}"
                "{%- if m.role == 'assistant' -%}{%- generation %}A:{{ m.content }}<|eot|>{%- endgeneration %}"
                "{%- else -%}{{ m.role }}:{{ m.content }}<|eot|>{%- endif -%}"
                "{%- endfor -%}"
                "{%- if add_generation_prompt -%}A:{%- endif -%}",
                encoding="utf-8",
            )
            hex2 = root / "weights.hex2"
            hex2.write_bytes(b"HEX2fake")
            cache = root / "cache"

            with patch.object(gguf, "read_gguf_metadata", side_effect=AssertionError("must not parse GGUF")):
                # 1. Directory input (reads tokenizer.json + tokenizer_config.json + chat_template.jinja).
                tok = gguf.EdgeTokenizer(tok_dir, cache=cache)
                self.assertEqual(tok.path, tok_json)
                self.assertEqual(tok.bos_id, 256)
                self.assertEqual(tok.eos_id, 257)
                self.assertEqual(tok.eot_id, 259)
                self.assertEqual(tok.stop_ids, [257, 259])
                self.assertTrue(tok.meta["add_bos_token"])
                for text in TEXTS:
                    ids = tok.encode(text)
                    self.assertEqual(ids[0], 256)
                    self.assertEqual(tok.decode(ids), text)
                    self.assert_stream(tok, ids, text)
                msgs = [
                    {"role": "user", "content": "مرحبا"},
                    {"role": "assistant", "content": "أهلاً"},
                    {"role": "user", "content": "int x = 1;"},
                ]
                rendered = tok.apply_chat_template(msgs)
                self.assertEqual(rendered, "<bos>effort=xhigh|user:مرحبا<|eot|>A:أهلاً<|eot|>user:int x = 1;<|eot|>A:")
                self.assertIn("effort=low|", tok.apply_chat_template(msgs, reasoning_effort="low"))
                chat_ids = tok.encode(rendered)
                self.assertEqual(chat_ids.count(256), 1)
                self.assertEqual(tok.decode(chat_ids, skip_special_tokens=False), rendered)

                # 2. Warm disk cache hit without recomputing _sidecar or reloading GGUF.
                gguf._load.cache_clear()
                with patch.object(gguf, "_sidecar", side_effect=AssertionError("must serve meta from disk")):
                    cached = gguf.EdgeTokenizer(tok_dir, cache=cache)
                self.assertEqual(cached.meta, tok.meta)

                # 3. Direct .hex2 with --tokenizer <dir> and --tokenizer <tokenizer.json>.
                tok_from_dir = gguf.EdgeTokenizer(hex2, tok_dir, cache=cache)
                self.assertEqual(tok_from_dir.path, tok_json)
                self.assertEqual(tok_from_dir.stop_ids, [257, 259])
                tok_from_file = gguf.EdgeTokenizer(hex2, tok_json, cache=cache)
                self.assertEqual(tok_from_file.path, tok_json)

                # 4. Direct .hex2 without any tokenizer raises ValueError.
                with self.assertRaisesRegex(ValueError, "Tokenizer required"):
                    gguf.EdgeTokenizer(hex2, cache=cache)

                # 5. bos_token == eos_token with BOS-only TemplateProcessing must NOT set add_eos_token=True.
                same_dir = root / "same-bos-eos"
                same_dir.mkdir()
                (same_dir / "tokenizer.json").write_text(json.dumps(raw_tok), encoding="utf-8")
                (same_dir / "tokenizer_config.json").write_text(
                    json.dumps({"bos_token": "<bos>", "eos_token": "<bos>"}), encoding="utf-8"
                )
                tok_same = gguf.EdgeTokenizer(same_dir, cache=cache)
                self.assertEqual(tok_same.bos_id, 256)
                self.assertEqual(tok_same.eos_id, 256)
                self.assertTrue(tok_same.meta["add_bos_token"])
                self.assertFalse(tok_same.meta["add_eos_token"])
                self.assertEqual(tok_same.encode("hi"), [256, ord("h"), ord("i")])

                # 6. List-typed bos_token / eos_token (including dict without "content") must not leak BOS into stop_ids.
                list_dir = root / "list-tokens"
                list_dir.mkdir()
                (list_dir / "tokenizer.json").write_text(json.dumps(raw_tok), encoding="utf-8")
                (list_dir / "tokenizer_config.json").write_text(
                    json.dumps(
                        {
                            "bos_token": [{"missing_content": True}, "<bos>"],
                            "eos_token": [{"missing_content": True}, "<eos>", {"content": "<|eot|>"}],
                            "add_bos_token": False,
                        }
                    ),
                    encoding="utf-8",
                )
                tok_list = gguf.EdgeTokenizer(list_dir, cache=cache)
                self.assertEqual(tok_list.bos_id, 256)
                self.assertEqual(tok_list.eos_id, 257)
                self.assertNotIn(256, tok_list.stop_ids)
                self.assertEqual(tok_list.stop_ids, [257, 259])

                # 7. Explicit add_bos_token=false in tokenizer_config.json overrides TemplateProcessing.
                (tok_dir / "tokenizer_config.json").write_text(
                    json.dumps(
                        {
                            "bos_token": "<bos>",
                            "eos_token": "<eos>",
                            "add_bos_token": False,
                            "chat_template": "{{ messages[0].content }}",
                        }
                    ),
                    encoding="utf-8",
                )
                tok_nobos = gguf.EdgeTokenizer(tok_dir, cache=cache)
                self.assertFalse(tok_nobos.meta["add_bos_token"])
                self.assertEqual(tok_nobos.encode("hi"), list(b"hi"))
                self.assertEqual(tok_nobos.apply_chat_template([{"role": "user", "content": "hi"}]), "hi")

    def test_real_muse_glimmer_tokenizer(self):
        path = MODELS / "Muse-Glimmer-1.5-30B"
        if not (path / "tokenizer.json").is_file():
            self.skipTest(str(path))
        with tempfile.TemporaryDirectory() as cache:
            dummy_hex2 = Path(cache) / "muse.hex2"
            dummy_hex2.write_bytes(b"HEX2")
            with patch.object(gguf, "read_gguf_metadata", side_effect=AssertionError("must not parse GGUF")):
                start = time.perf_counter()
                tok = gguf.EdgeTokenizer(path, cache=cache)
                cold_ms = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                cached = gguf.EdgeTokenizer(dummy_hex2, path, cache=cache)
                warm_ms = (time.perf_counter() - start) * 1000
                self.assertIs(cached.tokenizer, tok.tokenizer)
                del cached
                print(f"\nMuse-Glimmer-1.5-30B cold {cold_ms:.2f} ms, warm {warm_ms:.2f} ms")
                self.assertLess(warm_ms, 20.0)
                self.assertEqual(tok.bos_id, 200000)
                self.assertEqual(tok.eos_id, 200001)
                self.assertEqual(tok.eot_id, 200008)
                self.assertTrue(tok.meta["add_bos_token"])
                self.assertIn(200001, tok.stop_ids)
                self.assertIn(200008, tok.stop_ids)
                # <|eom|> (200007) closes private reasoning before the user answer and must not stop generation.
                self.assertNotIn(200007, tok.stop_ids)
                for text in TEXTS:
                    ids = tok.encode(text)
                    self.assertEqual(ids[0], 200000)
                    self.assertEqual(tok.decode(ids), text)
                    self.assert_stream(tok, ids, text)
                msgs = [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": TEXTS[2]},
                    {"role": "assistant", "content": "Hexagon NPU uses HVX and HMX."},
                    {"role": "user", "content": TEXTS[1]},
                ]
                chat = tok.apply_chat_template(msgs)
                self.assertTrue(chat.startswith("<|begin_of_text|><|start|>system<|message|>"))
                self.assertTrue(chat.endswith("<|start|>assistant"))
                self.assertIn("Reasoning strength: 512.", chat)
                self.assertIn(TEXTS[2], chat)
                self.assertIn("Hexagon NPU uses HVX and HMX.<|eot|>", chat)
                low_chat = tok.apply_chat_template(msgs, reasoning_effort="low")
                self.assertIn("Reasoning strength: 8.", low_chat)
                chat_ids = tok.encode(chat)
                self.assertEqual(chat_ids.count(tok.bos_id), 1)
                self.assertEqual(tok.decode(chat_ids, skip_special_tokens=False), chat)


MOCK = r"""
import json, os, sys
assert os.environ["ADSP_LIBRARY_PATH"]
if os.environ.get("ARGV_LOG"):
    with open(os.environ["ARGV_LOG"], "a") as f:
        f.write(json.dumps(sys.argv[1:]) + "\n")
if "--asr" in sys.argv[3:]:
    assert len(sys.argv) >= 5 and sys.argv[2] not in ("none", "-")
    with open(os.environ["REQUEST_LOG"], "a") as f:
        f.write(
            json.dumps(
                {
                    "cmd": "asr",
                    "argv": sys.argv[1:],
                    "env_backend": os.environ.get("HEX2_BACKEND"),
                    "env_spec": os.environ.get("HEX2_SPEC"),
                    "env_draft_model": os.environ.get("HEX2_DRAFT_MODEL"),
                }
            )
            + "\n"
        )
    print("Transcript: mock transcription", flush=True)
    sys.exit(0)
assert len(sys.argv) >= 4 and sys.argv[3] == "--stdio-server"
ctx = int(os.environ.get("HEX2_CTX", "4096"))
kv_type = os.environ.get("HEX2_KV_TYPE", "q8")
backend = os.environ.get("HEX2_BACKEND", "npu")
spec = os.environ.get("HEX2_SPEC", "none")
spec_k = int(os.environ.get("HEX2_SPEC_K", "7"))
draft_model = os.environ.get("HEX2_DRAFT_MODEL")
i = 4
while i < len(sys.argv):
    assert i + 1 < len(sys.argv)
    if sys.argv[i] == "--ctx":
        ctx = int(sys.argv[i + 1])
    elif sys.argv[i] == "--kv-type":
        kv_type = sys.argv[i + 1]
    elif sys.argv[i] == "--backend":
        backend = sys.argv[i + 1]
    elif sys.argv[i] == "--spec":
        spec = sys.argv[i + 1]
    elif sys.argv[i] == "--spec-k":
        spec_k = int(sys.argv[i + 1])
    elif sys.argv[i] == "--draft-model":
        draft_model = sys.argv[i + 1]
    else:
        raise AssertionError(f"unexpected flag {sys.argv[i]}")
    i += 2
assert kv_type in ("q8", "q4")
assert backend in ("npu", "gpu")
assert spec in ("none", "suffix", "eagle3")
assert 1 <= spec_k <= 15
if spec == "eagle3":
    assert draft_model and backend == "npu"
ctx = min(49152, max(128, (ctx + 31) // 32 * 32))
def send(**event):
    print(json.dumps(event), flush=True)
send(
    type="ready",
    vocab_size=259,
    max_seq=ctx,
    kv_type=kv_type,
    backend=backend,
    spec=spec,
    spec_k=spec_k,
    draft_model=draft_model,
    hex2=sys.argv[1],
    gguf=sys.argv[2],
    eos_id=257,
    eot_id=-1,
    dim=2048,
    n_layers=16,
)
for n, line in enumerate(sys.stdin, 1):
    req = json.loads(line)
    assert req["id"] == n
    with open(os.environ["REQUEST_LOG"], "a") as f:
        f.write(line)
    if req["cmd"] == "quit":
        sys.exit(0)
    assert req["cmd"] == "generate"
    if "spec" in req:
        assert req["spec"] in ("none", "suffix", "eagle3")
        if req["spec"] == "eagle3" and not draft_model:
            send(id=n, type="error", message="eagle3 requested without --draft-model")
            continue
    if "spec_k" in req:
        assert type(req["spec_k"]) is int and 1 <= req["spec_k"] <= 15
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
        os.environ.pop("HEX2_BACKEND", None)
        os.environ.pop("HEX2_SPEC", None)
        os.environ.pop("HEX2_SPEC_K", None)
        os.environ.pop("HEX2_DRAFT_MODEL", None)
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
        self.assertIn("error", request(raw, {"prompt": "x", "spec": "invalid"}, 400))
        self.assertIn("error", request(raw, {"prompt": "x", "spec_k": 0}, 400))
        self.assertIn("error", request(raw, {"prompt": "x", "spec_k": 16}, 400))
        self.assertIn("error", request(raw, {"prompt": "x", "spec_k": True}, 400))
        self.assertIn("error", request(raw, {"prompt": "x", "spec_k": 2.5}, 400))
        spec_reply = request(chat, {"messages": [{"role": "user", "content": "hi"}], "spec": "suffix", "spec_k": 5})
        self.assertEqual(spec_reply["choices"][0]["message"]["content"], "مرحباً 🚀STOPtail")
        self.assertEqual(self.requests()[-1]["spec"], "suffix")
        self.assertEqual(self.requests()[-1]["spec_k"], 5)
        raw_spec = request(raw, {"prompt": "hi", "spec": "none", "spec_k": 3})
        self.assertEqual(raw_spec["choices"][0]["text"], "مرحباً 🚀STOPtail")
        self.assertEqual(self.requests()[-1]["spec"], "none")
        self.assertEqual(self.requests()[-1]["spec_k"], 3)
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

    def test_gpu_backend_spec_and_direct_hex2(self):
        tok_dir = self.root / "glimmer-dir"
        tok_dir.mkdir()
        (tok_dir / "tokenizer.json").write_bytes(self.tok.path.read_bytes())
        (tok_dir / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "bos_token": "<bos>",
                    "eos_token": "<eos>",
                    "add_bos_token": False,
                    "chat_template": "U:{{ messages[0].content }}|A:",
                }
            ),
            encoding="utf-8",
        )
        direct_hex2 = self.root / "standalone.hex2"
        direct_hex2.write_bytes(b"mock-hex2")
        argv_log = self.root / "argv.log"

        # 1. `run` with direct .hex2 + --backend gpu + --spec suffix + --spec-k 7 skips compile_model and passes "none".
        run = subprocess.run(
            [
                sys.executable,
                cli.__file__,
                "run",
                str(direct_hex2),
                "--backend",
                "gpu",
                "--tokenizer",
                str(tok_dir),
                "--spec",
                "suffix",
                "--spec-k",
                "7",
                "--kv-type",
                "q4",
                "--chat",
                "-p",
                "hello",
                "--no-stream",
            ],
            env=dict(os.environ, ARGV_LOG=str(argv_log)),
            check=True,
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(run.stdout.strip(), "مرحباً 🚀STOPtail")
        worker_argv = json.loads(argv_log.read_text().splitlines()[0])
        self.assertEqual(
            worker_argv,
            [
                str(direct_hex2),
                "none",
                "--stdio-server",
                "--backend",
                "gpu",
                "--kv-type",
                "q4",
                "--spec",
                "suffix",
                "--spec-k",
                "7",
            ],
        )
        reqs = self.requests()
        self.assertEqual(reqs[0]["spec"], "suffix")
        self.assertEqual(reqs[0]["spec_k"], 7)
        self.assertEqual(self.tok.decode(reqs[0]["prompt_ids"]), "U:hello|A:")

        # 2. `serve` with direct .hex2 + --backend gpu + --spec suffix + --spec-k 7 passes exact flags & "none" GGUF.
        args = [
            "hex2",
            "serve",
            str(direct_hex2),
            "--backend",
            "gpu",
            "--tokenizer",
            str(tok_dir),
            "--spec",
            "suffix",
            "--spec-k",
            "7",
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(cli, "compile_model", side_effect=AssertionError("must not compile .hex2")),
            patch.object(cli, "Hex2Server") as server,
            patch.object(sys, "stderr"),
        ):
            cli.main()
            engine = server.call_args.args[1]
            self.assertEqual(engine.ready["backend"], "gpu")
            self.assertEqual(engine.ready["spec"], "suffix")
            self.assertEqual(engine.ready["spec_k"], 7)
            self.assertEqual(engine.ready["hex2"], str(direct_hex2))
            self.assertEqual(engine.ready["gguf"], "none")
            self.assertEqual(server.call_args.args[3], "standalone")
            self.assertEqual(server.call_args.args[4]["spec"], "suffix")
            self.assertEqual(server.call_args.args[4]["spec_k"], 7)

        # 3. Directory positional model (including relative ".") + --hex2 + --backend gpu passes "none" GGUF.
        old_cwd = os.getcwd()
        try:
            os.chdir(tok_dir)
            dir_args = [
                "hex2",
                "serve",
                ".",
                "--hex2",
                str(direct_hex2),
                "--backend",
                "gpu",
            ]
            with (
                patch.object(sys, "argv", dir_args),
                patch.object(cli, "compile_model", side_effect=AssertionError("must not compile dir")),
                patch.object(cli, "Hex2Server") as server,
                patch.object(sys, "stderr"),
            ):
                cli.main()
                engine = server.call_args.args[1]
                self.assertEqual(engine.ready["backend"], "gpu")
                self.assertEqual(engine.ready["gguf"], "none")
                self.assertEqual(server.call_args.args[3], "glimmer-dir")
        finally:
            os.chdir(old_cwd)

        # 4. Tokenizer .json positional model + --hex2 + --backend gpu passes "none" GGUF.
        tok_json = tok_dir / "tokenizer.json"
        json_args = ["hex2", "serve", str(tok_json), "--hex2", str(direct_hex2), "--backend", "gpu"]
        with (
            patch.object(sys, "argv", json_args),
            patch.object(cli, "compile_model", side_effect=AssertionError("must not compile .json")),
            patch.object(cli, "Hex2Server") as server,
            patch.object(sys, "stderr"),
        ):
            cli.main()
            engine = server.call_args.args[1]
            self.assertEqual(engine.ready["backend"], "gpu")
            self.assertEqual(engine.ready["hex2"], str(direct_hex2))
            self.assertEqual(engine.ready["gguf"], "none")

        # 5. HEX2_BACKEND=gpu env var allows direct .hex2 without explicit --backend flag.
        with patch.dict(os.environ, HEX2_BACKEND="gpu"):
            self.assertEqual(cli._resolve_model(direct_hex2, None, None), (direct_hex2, "none"))

        # 6. Validation guards for direct .hex2 / dir / .json / missing --hex2.
        with self.assertRaisesRegex(ValueError, "--backend gpu"):
            cli._resolve_model(direct_hex2, None, None)
        with self.assertRaisesRegex(ValueError, "--backend gpu"):
            cli._resolve_model(tok_json, direct_hex2, None)
        with self.assertRaisesRegex(ValueError, "--hex2"):
            cli._resolve_model(tok_dir, None, "gpu")
        with self.assertRaisesRegex(ValueError, "--hex2"):
            cli._resolve_model(tok_json, None, "gpu")
        with self.assertRaises(FileNotFoundError):
            cli._resolve_model(tok_dir, self.root / "missing.hex2", "gpu")

    def test_asr_command(self):
        wav = self.root / "sample.wav"
        wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        compiled = self.root / "compiled_asr.hex2"
        compiled.write_bytes(b"mock-asr-hex2")

        # 1. GGUF input compiles when --hex2 is omitted, enforces NPU & strips spec/draft env vars, and passes --lang ar.
        with (
            patch.dict(os.environ, HEX2_BACKEND="gpu", HEX2_SPEC="eagle3", HEX2_DRAFT_MODEL=str(self.gguf)),
            patch.object(sys, "argv", ["hex2", "asr", str(self.gguf), str(wav), "--lang", "ar"]),
            patch.object(cli, "compile_model", return_value=compiled) as build,
        ):
            cli.main()
            build.assert_called_once_with(self.gguf)
        self.assertEqual(
            self.requests()[-1],
            {
                "cmd": "asr",
                "argv": [str(compiled), str(self.gguf), "--backend", "npu", "--asr", str(wav), "--lang", "ar"],
                "env_backend": None,
                "env_spec": None,
                "env_draft_model": None,
            },
        )

        # 2. Precompiled .hex2 input skips compile_model and discovers adjacent .gguf.
        with (
            patch.object(sys, "argv", ["hex2", "asr", str(self.hex2), str(wav), "--lang", "en"]),
            patch.object(cli, "compile_model", side_effect=AssertionError("must not compile .hex2")),
        ):
            cli.main()
        self.assertEqual(
            self.requests()[-1],
            {
                "cmd": "asr",
                "argv": [str(self.hex2), str(self.gguf), "--backend", "npu", "--asr", str(wav), "--lang", "en"],
                "env_backend": None,
                "env_spec": None,
                "env_draft_model": None,
            },
        )

        # 3. Standalone .hex2 + explicit --gguf + optional --ctx / --max-tokens works cleanly.
        solo_hex2 = self.root / "solo_asr.hex2"
        solo_hex2.write_bytes(b"mock-asr")
        res = subprocess.run(
            [
                sys.executable,
                cli.__file__,
                "asr",
                str(solo_hex2),
                str(wav),
                "--gguf",
                str(self.gguf),
                "--lang",
                "ar",
                "--ctx",
                "512",
                "--max-tokens",
                "128",
            ],
            env=dict(os.environ, HEX2_BACKEND="gpu"),
            check=True,
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertIn("Transcript: mock transcription", res.stdout)
        self.assertEqual(
            self.requests()[-1],
            {
                "cmd": "asr",
                "argv": [
                    str(solo_hex2),
                    str(self.gguf),
                    "--backend",
                    "npu",
                    "--asr",
                    str(wav),
                    "--lang",
                    "ar",
                    "--ctx",
                    "512",
                    "--max-tokens",
                    "128",
                ],
                "env_backend": None,
                "env_spec": None,
                "env_draft_model": None,
            },
        )

        # 4. Standalone .hex2 without companion GGUF raises ValueError instead of crashing in hex2_main.
        with self.assertRaisesRegex(ValueError, "companion .gguf"):
            cli.run_asr(solo_hex2, wav, lang="ar")

        # 5. Missing audio file fails fast BEFORE calling compile_model.
        with (
            patch.object(cli, "compile_model", side_effect=AssertionError("must not compile on missing audio")),
            self.assertRaises(FileNotFoundError),
        ):
            cli.run_asr(self.gguf, self.root / "missing.wav", lang="en")

    def test_eagle3_cli_and_http(self):
        draft_gguf = self.root / "draft-eagle3.gguf"
        draft_gguf.write_bytes(b"GGUFmock")
        argv_log = self.root / "eagle3_argv.log"

        # 1. `run` with --spec eagle3 + --draft-model + --spec-k 5 passes exact flags to hex2_main.
        run = subprocess.run(
            [
                sys.executable,
                cli.__file__,
                "run",
                str(self.gguf),
                "--hex2",
                str(self.hex2),
                "--spec",
                "eagle3",
                "--spec-k",
                "5",
                "--draft-model",
                str(draft_gguf),
                "-p",
                "hello",
                "--no-stream",
            ],
            env=dict(os.environ, ARGV_LOG=str(argv_log)),
            check=True,
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(run.stdout.strip(), "مرحباً 🚀STOPtail")
        worker_argv = json.loads(argv_log.read_text().splitlines()[0])
        self.assertEqual(
            worker_argv,
            [
                str(self.hex2),
                str(self.gguf),
                "--stdio-server",
                "--spec",
                "eagle3",
                "--spec-k",
                "5",
                "--draft-model",
                str(draft_gguf),
            ],
        )
        self.assertEqual(self.requests()[0]["spec"], "eagle3")
        self.assertEqual(self.requests()[0]["spec_k"], 5)

        # 2. `chat` with --spec eagle3 + --draft-model passes flags cleanly.
        chat = subprocess.run(
            [
                sys.executable,
                cli.__file__,
                "chat",
                str(self.gguf),
                "--hex2",
                str(self.hex2),
                "--spec",
                "eagle3",
                "--draft-model",
                str(draft_gguf),
            ],
            input="hi\n/quit\n",
            check=True,
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertIn("مرحباً 🚀STOPtail", chat.stdout)

        # 3. `serve` with --spec eagle3 + --draft-model starts worker with draft_model and sets defaults.
        serve_args = [
            "hex2",
            "serve",
            str(self.gguf),
            "--hex2",
            str(self.hex2),
            "--spec",
            "eagle3",
            "--spec-k",
            "6",
            "--draft-model",
            str(draft_gguf),
        ]
        with patch.object(sys, "argv", serve_args), patch.object(cli, "Hex2Server") as server, patch.object(sys, "stderr"):
            cli.main()
            engine = server.call_args.args[1]
            self.assertEqual(engine.ready["spec"], "eagle3")
            self.assertEqual(engine.ready["spec_k"], 6)
            self.assertEqual(engine.ready["draft_model"], str(draft_gguf))
            self.assertEqual(server.call_args.args[4]["spec"], "eagle3")
            self.assertEqual(server.call_args.args[4]["spec_k"], 6)

        # 4. HTTP server: "spec": "eagle3" succeeds when draft model loaded, returns 500 error when not loaded.
        def post_json(port, path, body):
            http = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                http.request("POST", path, json.dumps(body))
                resp = http.getresponse()
                return resp.status, json.load(resp)
            finally:
                http.close()

        with (
            cli.Hex2EngineClient(self.hex2, self.gguf, ctx=1024, draft_model=draft_gguf) as engine,
            cli.Hex2Server(("127.0.0.1", 0), engine, self.tok, "tiny") as server,
        ):
            thread = threading.Thread(target=server.serve_forever, args=(0.02,))
            thread.start()
            try:
                status, body = post_json(server.server_port, "/v1/completions", {"prompt": "hi", "spec": "eagle3", "spec_k": 4})
                self.assertEqual(status, 200)
                self.assertEqual(body["choices"][0]["text"], "مرحباً 🚀STOPtail")
                self.assertEqual(self.requests()[-1]["spec"], "eagle3")
                self.assertEqual(self.requests()[-1]["spec_k"], 4)
            finally:
                server.shutdown()
                thread.join()

        with (
            cli.Hex2EngineClient(self.hex2, self.gguf, ctx=1024) as engine,
            cli.Hex2Server(("127.0.0.1", 0), engine, self.tok, "tiny") as server,
        ):
            thread = threading.Thread(target=server.serve_forever, args=(0.02,))
            thread.start()
            try:
                status, body = post_json(server.server_port, "/v1/completions", {"prompt": "hi", "spec": "eagle3"})
                self.assertEqual(status, 500)
                self.assertIn("eagle3 requested without --draft-model", body["error"]["message"])
            finally:
                server.shutdown()
                thread.join()

        # 5. CLI validation guards: missing --draft-model, nonexistent file, and --backend gpu rejection.
        for bad_args, expected_err in [
            (["run", str(self.gguf), "--hex2", str(self.hex2), "--spec", "eagle3", "-p", "hi"], "--draft-model"),
            (
                [
                    "run",
                    str(self.gguf),
                    "--hex2",
                    str(self.hex2),
                    "--spec",
                    "eagle3",
                    "--draft-model",
                    str(self.root / "missing.gguf"),
                    "-p",
                    "hi",
                ],
                "Draft model file not found",
            ),
            (
                [
                    "run",
                    str(self.gguf),
                    "--hex2",
                    str(self.hex2),
                    "--backend",
                    "gpu",
                    "--spec",
                    "eagle3",
                    "--draft-model",
                    str(draft_gguf),
                    "-p",
                    "hi",
                ],
                "--backend npu",
            ),
            (
                [
                    "run",
                    str(self.gguf),
                    "--hex2",
                    str(self.hex2),
                    "--backend",
                    "gpu",
                    "--draft-model",
                    str(draft_gguf),
                    "-p",
                    "hi",
                ],
                "--backend npu",
            ),
        ]:
            res = subprocess.run(
                [sys.executable, cli.__file__, *bad_args],
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertNotEqual(res.returncode, 0, bad_args)
            self.assertIn(expected_err, res.stderr)


def _write_gguf(path: Path, kvs: list[bytes], tensors: list[tuple[str, tuple[int, ...], int, bytes]], align: int = 32):
    def pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    hdr = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
    for kv in kvs:
        hdr.extend(kv)
    data = bytearray()
    for name, dims, typ, payload in tensors:
        off = h2c.align_up(len(data), align)
        data.extend(b"\x00" * (off - len(data)))
        hdr.extend(pstr(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims))
        hdr.extend(struct.pack("<IQ", typ, off))
        data.extend(payload)
    pad = h2c.align_up(len(hdr), align) - len(hdr)
    path.write_bytes(bytes(hdr) + b"\x00" * pad + bytes(data))


def _ref_dequant_scalar(raw_blocks: np.ndarray, typ: int) -> np.ndarray:
    """Independent scalar translation of llama.cpp ggml-quants.c dequantize_row_* for exact verification."""
    N, nb, _ = raw_blocks.shape
    f16 = lambda b0, b1: float(np.frombuffer(bytes([b0, b1]), dtype="<f2")[0])
    kv = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
    bk = h2c.BLOCK[typ][0]
    out = np.zeros((N, nb * bk), dtype=np.float32)
    for r in range(N):
        for bi in range(nb):
            blk = bytes(raw_blocks[r, bi])
            base = bi * bk
            if typ == h2c.GGML_Q5_0:
                d = f16(blk[0], blk[1])
                (qh,) = struct.unpack_from("<I", blk, 2)
                for j in range(16):
                    xh0 = ((qh >> j) << 4) & 0x10
                    xh1 = (qh >> (j + 12)) & 0x10
                    out[r, base + j] = (((blk[6 + j] & 0x0F) | xh0) - 16) * d
                    out[r, base + j + 16] = (((blk[6 + j] >> 4) | xh1) - 16) * d
            elif typ == h2c.GGML_Q5_1:
                d = f16(blk[0], blk[1])
                m = f16(blk[2], blk[3])
                (qh,) = struct.unpack_from("<I", blk, 4)
                for j in range(16):
                    xh0 = ((qh >> j) << 4) & 0x10
                    xh1 = (qh >> (j + 12)) & 0x10
                    out[r, base + j] = ((blk[8 + j] & 0x0F) | xh0) * d + m
                    out[r, base + j + 16] = ((blk[8 + j] >> 4) | xh1) * d + m
            elif typ == h2c.GGML_Q5_K:
                d = f16(blk[0], blk[1])
                dmin = f16(blk[2], blk[3])
                sc12 = blk[4:16]
                qh = blk[16:48]
                qs = blk[48:176]

                def gsc(idx):
                    if idx < 4:
                        return sc12[idx] & 63, sc12[idx + 4] & 63
                    return (sc12[idx + 4] & 0xF) | ((sc12[idx - 4] >> 6) << 4), (sc12[idx + 4] >> 4) | ((sc12[idx] >> 6) << 4)

                u1, u2 = 1, 2
                pos = base
                for g in range(4):
                    s1, m1 = gsc(2 * g)
                    s2, m2 = gsc(2 * g + 1)
                    d1, mn1 = d * s1, dmin * m1
                    d2, mn2 = d * s2, dmin * m2
                    ql = qs[g * 32: (g + 1) * 32]
                    for l in range(32):
                        out[r, pos + l] = d1 * ((ql[l] & 0xF) + (16 if (qh[l] & u1) else 0)) - mn1
                    pos += 32
                    for l in range(32):
                        out[r, pos + l] = d2 * ((ql[l] >> 4) + (16 if (qh[l] & u2) else 0)) - mn2
                    pos += 32
                    u1 <<= 2
                    u2 <<= 2
            elif typ == h2c.GGML_Q3_K:
                hm = blk[0:32]
                qs = blk[32:96]
                a0, a1, tmp = struct.unpack_from("<3I", blk, 96)
                k1, k2 = 0x03030303, 0x0F0F0F0F
                aux = [
                    (a0 & k2) | (((tmp >> 0) & k1) << 4),
                    (a1 & k2) | (((tmp >> 2) & k1) << 4),
                    ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
                    ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
                ]
                scales = struct.unpack("<16b", struct.pack("<4I", *aux))
                d_all = f16(blk[108], blk[109])
                m = 1
                is_idx = 0
                pos = base
                for nh in range(2):
                    q = qs[nh * 32: (nh + 1) * 32]
                    shift = 0
                    for _ in range(4):
                        dl = d_all * (scales[is_idx] - 32)
                        is_idx += 1
                        for l in range(16):
                            out[r, pos + l] = dl * (((q[l] >> shift) & 3) - (0 if (hm[l] & m) else 4))
                        pos += 16
                        dl = d_all * (scales[is_idx] - 32)
                        is_idx += 1
                        for l in range(16):
                            out[r, pos + l] = dl * (((q[l + 16] >> shift) & 3) - (0 if (hm[l + 16] & m) else 4))
                        pos += 16
                        shift += 2
                        m <<= 1
            elif typ == h2c.GGML_Q2_K:
                sc16 = blk[0:16]
                qs = blk[16:80]
                d = f16(blk[80], blk[81])
                dmin = f16(blk[82], blk[83])
                is_idx = 0
                pos = base
                for nh in range(2):
                    q = qs[nh * 32: (nh + 1) * 32]
                    shift = 0
                    for _ in range(4):
                        sc = sc16[is_idx]
                        is_idx += 1
                        dl, ml = d * (sc & 0xF), dmin * (sc >> 4)
                        for l in range(16):
                            out[r, pos + l] = dl * ((q[l] >> shift) & 3) - ml
                        pos += 16
                        sc = sc16[is_idx]
                        is_idx += 1
                        dl, ml = d * (sc & 0xF), dmin * (sc >> 4)
                        for l in range(16):
                            out[r, pos + l] = dl * ((q[l + 16] >> shift) & 3) - ml
                        pos += 16
                        shift += 2
            elif typ == h2c.GGML_IQ4_NL:
                d = f16(blk[0], blk[1])
                qs = blk[2:18]
                for j in range(16):
                    out[r, base + j] = d * kv[qs[j] & 0xF]
                    out[r, base + j + 16] = d * kv[qs[j] >> 4]
            elif typ == h2c.GGML_IQ4_XS:
                d = f16(blk[0], blk[1])
                (sh,) = struct.unpack_from("<H", blk, 2)
                sl = blk[4:8]
                qs = blk[8:136]
                for ib in range(8):
                    ls = ((sl[ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)
                    dl = d * (ls - 32)
                    q = qs[ib * 16: (ib + 1) * 16]
                    for j in range(16):
                        out[r, base + ib * 32 + j] = dl * kv[q[j] & 0xF]
                        out[r, base + ib * 32 + j + 16] = dl * kv[q[j] >> 4]
            else:
                raise ValueError(typ)
    return out


def _unpack_hex2_tiles(fmt: int, data: bytes, N: int, K: int) -> np.ndarray:
    """Decode raw .hex2 SEG_TILES bytes for W8G32_Q8_0 (5) or W6G16_Q6_K (4) back to FP32 [N, K]."""
    T = N // 32
    raw = np.frombuffer(data, dtype=np.uint8)
    if fmt == 5:  # HEX2_W8G32_Q8_0: SB=64k -> 2*1024 B codes | 128 B f16 d[2][32]
        S = K // 64
        sb = raw.reshape(T, S, 2 * 1024 + 128)
        cv = sb[:, :, :2048].reshape(T, S * 2, 8, 32, 4)
        c = cv.transpose(0, 3, 1, 2, 4).reshape(N, K).astype(np.float32) - 128.0
        d = np.ascontiguousarray(sb[:, :, 2048:]).view("<f2").reshape(T, S * 2, 32).transpose(0, 2, 1).reshape(N, S * 2)
        return (c.reshape(N, S * 2, 32) * d.astype(np.float32)[..., None]).reshape(N, K)
    if fmt == 4:  # HEX2_W6G16_Q6_K: SB=256k -> 8*768 B codes | 128 B d | 512 B i8 sc[16][32]
        S = K // 256
        sb = raw.reshape(T, S, 8 * 768 + 128 + 512)
        cg = sb[:, :, :6144].reshape(T, S * 8, 6, 128)
        lo = cg[:, :, :4, :]
        hv = cg[:, :, 4:, :]  # [T, G, 2, 128]
        cv = np.empty((T, S * 8, 8, 128), dtype=np.uint8)
        cv[:, :, 0::2, :] = lo & 0x0F
        cv[:, :, 1::2, :] = lo >> 4
        for e in range(8):
            hbit = (hv[:, :, e >> 2, :] >> (2 * (e & 3))) & 3
            cv[:, :, e, :] |= hbit << 4
        c = cv.reshape(T, S * 8, 8, 32, 4).transpose(0, 3, 1, 2, 4).reshape(N, K).astype(np.float32) - 32.0
        d = np.ascontiguousarray(sb[:, :, 6144:6272]).view("<f2").reshape(T, S, 64)[:, :, :32]
        d = d.transpose(0, 2, 1).reshape(N, S).astype(np.float32)
        sc = sb[:, :, 6272:6784].view(np.int8).reshape(T, S, 16, 32).transpose(0, 3, 1, 2).reshape(N, S, 16).astype(np.float32)
        return (c.reshape(N, S, 16, 16) * (d[..., None] * sc)[..., None]).reshape(N, K)
    raise ValueError(f"unexpected fmt {fmt}")


def _synth_blocks(rng: np.random.Generator, typ: int, N: int, K: int) -> bytes:
    """Build valid synthetic GGUF payloads with well-conditioned finite FP16 scales for any supported type."""
    if typ == h2c.GGML_F32:
        return rng.standard_normal((N, K)).astype("<f4").tobytes()
    if typ == h2c.GGML_F16:
        return rng.standard_normal((N, K)).astype("<f2").tobytes()
    if typ == h2c.GGML_BF16:
        f32 = rng.standard_normal((N, K)).astype("<f4")
        u16 = (f32.view("<u4") >> 16).astype("<u2")
        return u16.tobytes()
    bk, bb = h2c.BLOCK[typ]
    nb = K // bk
    raw = rng.integers(0, 256, size=(N, nb, bb), dtype=np.uint8)
    scale_lo = lambda s: np.ascontiguousarray(rng.uniform(0.005, 0.05, size=(N, nb)).astype("<f2")).view(np.uint8).reshape(N, nb, 2)
    if typ in (h2c.GGML_Q4_0, h2c.GGML_Q5_0, h2c.GGML_Q8_0, h2c.GGML_IQ4_NL, h2c.GGML_IQ4_XS):
        raw[:, :, 0:2] = scale_lo(1)
    elif typ in (h2c.GGML_Q4_1, h2c.GGML_Q5_1, h2c.GGML_Q4_K, h2c.GGML_Q5_K):
        raw[:, :, 0:2] = scale_lo(1)
        raw[:, :, 2:4] = scale_lo(2)
    elif typ == h2c.GGML_Q3_K:
        raw[:, :, 108:110] = scale_lo(1)
    elif typ == h2c.GGML_Q2_K:
        raw[:, :, 80:82] = scale_lo(1)
        raw[:, :, 82:84] = scale_lo(2)
    elif typ == h2c.GGML_Q6_K:
        raw[:, :, 208:210] = scale_lo(1)
    else:
        raise ValueError(typ)
    return raw.tobytes()


class QuantUpNormTests(unittest.TestCase):
    def _cos(self, a: np.ndarray, b: np.ndarray) -> float:
        a64, b64 = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
        return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))

    def test_dequant_and_tile_roundtrip_all_unsupported_types(self):
        rng = np.random.default_rng(12345)
        all_types = [
            (h2c.GGML_F32, 256, 5),
            (h2c.GGML_F16, 256, 5),
            (h2c.GGML_BF16, 256, 5),
            (h2c.GGML_F32, 192, 5),
            (h2c.GGML_BF16, 192, 5),
            (h2c.GGML_Q5_0, 256, 4),
            (h2c.GGML_Q5_1, 256, 4),
            (h2c.GGML_Q5_K, 256, 4),
            (h2c.GGML_Q3_K, 256, 4),
            (h2c.GGML_Q2_K, 256, 4),
            (h2c.GGML_IQ4_NL, 256, 4),
            (h2c.GGML_IQ4_XS, 256, 4),
            # K % 256 != 0 and K % 64 == 0 must promote UP to Q8_0 (never down!)
            (h2c.GGML_Q5_0, 192, 5),
            (h2c.GGML_Q5_1, 192, 5),
            (h2c.GGML_IQ4_NL, 192, 5),
        ]
        # Native Q6_K and Q8_0 must round-trip bit-exactly (proves _unpack_hex2_tiles == native pack_tiles)
        native_types = [(h2c.GGML_Q6_K, 256, 4), (h2c.GGML_Q8_0, 256, 5)]
        N = 64
        tensors = []
        raw_map = {}
        for idx, (typ, K, _) in enumerate(all_types + native_types):
            name = f"w_{idx}_{h2c.GGML_TYPE_NAMES[typ]}_{K}"
            payload = _synth_blocks(rng, typ, N, K)
            tensors.append((name, (K, N), typ, payload))
            raw_map[name] = (typ, K, payload)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "upnorm_all.gguf"
            _write_gguf(path, [], tensors)
            g = h2c.GGUFReader(str(path))
            for idx, (typ, K, expected_fmt) in enumerate(native_types, start=len(all_types)):
                name = f"w_{idx}_{h2c.GGML_TYPE_NAMES[typ]}_{K}"
                W = g.load_f32(name)
                fmt, tb, tile_bytes = h2c.pack_tiles(g, name)
                self.assertEqual(fmt, expected_fmt)
                self.assertEqual(len(tile_bytes), (N // h2c.TILE_ROWS) * tb)
                W_rec = _unpack_hex2_tiles(fmt, tile_bytes, N, K)
                np.testing.assert_allclose(W_rec, W, rtol=0.0, atol=0.0)
            for idx, (typ, K, expected_fmt) in enumerate(all_types):
                name = f"w_{idx}_{h2c.GGML_TYPE_NAMES[typ]}_{K}"
                with self.subTest(tensor=name):
                    W = g.load_f32(name)
                    self.assertEqual(W.shape, (N, K))
                    self.assertTrue(np.all(np.isfinite(W)))
                    # 1. Exact bit-for-bit check against independent scalar llama.cpp C dequantizer
                    if typ in h2c.UPNORM_QUANT_TYPES:
                        b, _ = g.blocks(name)
                        ref = _ref_dequant_scalar(b, typ)
                        np.testing.assert_allclose(W, ref, rtol=0.0, atol=1e-6)
                    elif typ == h2c.GGML_BF16:
                        u16 = np.frombuffer(raw_map[name][2], dtype="<u2")
                        ref = (u16.astype(np.uint32) << 16).view("<f4").reshape(N, K)
                        np.testing.assert_array_equal(W, ref)
                    # Check row slicing matches full load
                    np.testing.assert_array_equal(g.load_f32(name, 16, 32), W[16:48])

                    # 2. Tile packing target format & numerical round-trip from packed .hex2 tile bytes
                    fmt, tb, tile_bytes = h2c.pack_tiles(g, name)
                    self.assertEqual(fmt, expected_fmt)
                    self.assertEqual(len(tile_bytes), (N // h2c.TILE_ROWS) * tb)
                    W_rec = _unpack_hex2_tiles(fmt, tile_bytes, N, K)
                    cos = self._cos(W, W_rec)
                    max_err = float(np.max(np.abs(W - W_rec)))
                    amax = float(np.max(np.abs(W)))
                    if expected_fmt == 5:  # Q8_0
                        self.assertGreater(cos, 0.9999)
                        self.assertLessEqual(max_err, amax / 127.0 * 1.05 + 1e-6)
                    else:  # Q6_K
                        self.assertGreater(cos, 0.999)
                        self.assertLessEqual(max_err, amax / 31.0 * 1.10 + 1e-6)

    def test_pack_edge_cases_zero_subnormal_and_mixed_scale(self):
        N, K = 32, 256
        W = np.zeros((N, K), dtype=np.float32)
        W[0, :] = 0.0  # all-zero row
        W[1, :16] = 1e-5  # tiny subnormal-scale row
        W[2, :16] = 10.0  # huge sub-block next to tiny sub-block in same 256-SB
        W[2, 16:32] = 0.1
        W[3, :16] = -5.0  # asymmetric negative peak
        for fn, fmt in ((h2c.pack_f32_as_q8_0_tiles, 5), (h2c.pack_f32_as_q6_k_tiles, 4)):
            got_fmt, tb, data = fn(W)
            self.assertEqual(got_fmt, fmt)
            W_rec = _unpack_hex2_tiles(fmt, data, N, K)
            self.assertTrue(np.all(np.isfinite(W_rec)))
            np.testing.assert_array_equal(W_rec[0], 0.0)
            self.assertGreater(self._cos(W, W_rec), 0.9995)
            # Small sub-block next to huge sub-block must not collapse to zero
            self.assertGreater(float(np.mean(W_rec[2, 16:32])), 0.05)

    def test_compile_mixed_upnorm_and_vocab_formats(self):
        rng = np.random.default_rng(7)
        dim, ffn, vocab = 256, 256, 64

        def kv_u32(k, v):
            kb = k.encode()
            return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)

        def kv_f32(k, v):
            kb = k.encode()
            return struct.pack("<Q", len(kb)) + kb + struct.pack("<If", 6, v)

        def kv_str(k, v):
            kb, vb = k.encode(), v.encode()
            return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb

        kvs = [
            kv_str("general.architecture", "llama"),
            kv_u32("llama.block_count", 2),
            kv_u32("llama.embedding_length", dim),
            kv_u32("llama.feed_forward_length", ffn),
            kv_u32("llama.attention.head_count", 4),
            kv_u32("llama.attention.head_count_kv", 4),
            kv_u32("llama.attention.key_length", 64),
            kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
            kv_f32("llama.rope.freq_base", 10000.0),
        ]
        # Exercise all 10 unsupported types across 2L matmuls + native Q4_0 untouched + Q5_K/IQ4_XS/BF16 in SEG_VOCAB & norms
        tensors = [
            ("token_embd.weight", (dim, vocab), h2c.GGML_Q5_K, _synth_blocks(rng, h2c.GGML_Q5_K, vocab, dim)),
            ("output.weight", (dim, vocab), h2c.GGML_IQ4_XS, _synth_blocks(rng, h2c.GGML_IQ4_XS, vocab, dim)),
            ("output_norm.weight", (dim,), h2c.GGML_BF16, _synth_blocks(rng, h2c.GGML_BF16, 1, dim)),
            ("blk.0.attn_norm.weight", (dim,), h2c.GGML_BF16, _synth_blocks(rng, h2c.GGML_BF16, 1, dim)),
            ("blk.0.attn_q.weight", (dim, dim), h2c.GGML_Q5_0, _synth_blocks(rng, h2c.GGML_Q5_0, dim, dim)),
            ("blk.0.attn_k.weight", (dim, dim), h2c.GGML_Q5_1, _synth_blocks(rng, h2c.GGML_Q5_1, dim, dim)),
            ("blk.0.attn_v.weight", (dim, dim), h2c.GGML_Q5_K, _synth_blocks(rng, h2c.GGML_Q5_K, dim, dim)),
            ("blk.0.attn_output.weight", (dim, dim), h2c.GGML_Q3_K, _synth_blocks(rng, h2c.GGML_Q3_K, dim, dim)),
            ("blk.0.ffn_norm.weight", (dim,), h2c.GGML_F32, _synth_blocks(rng, h2c.GGML_F32, 1, dim)),
            ("blk.0.ffn_gate.weight", (dim, ffn), h2c.GGML_Q2_K, _synth_blocks(rng, h2c.GGML_Q2_K, ffn, dim)),
            ("blk.0.ffn_up.weight", (dim, ffn), h2c.GGML_IQ4_NL, _synth_blocks(rng, h2c.GGML_IQ4_NL, ffn, dim)),
            ("blk.0.ffn_down.weight", (ffn, dim), h2c.GGML_IQ4_XS, _synth_blocks(rng, h2c.GGML_IQ4_XS, dim, ffn)),
            ("blk.1.attn_norm.weight", (dim,), h2c.GGML_F16, _synth_blocks(rng, h2c.GGML_F16, 1, dim)),
            ("blk.1.attn_q.weight", (dim, dim), h2c.GGML_F32, _synth_blocks(rng, h2c.GGML_F32, dim, dim)),
            ("blk.1.attn_k.weight", (dim, dim), h2c.GGML_F16, _synth_blocks(rng, h2c.GGML_F16, dim, dim)),
            ("blk.1.attn_v.weight", (dim, dim), h2c.GGML_BF16, _synth_blocks(rng, h2c.GGML_BF16, dim, dim)),
            ("blk.1.attn_output.weight", (dim, dim), h2c.GGML_Q4_0, _synth_blocks(rng, h2c.GGML_Q4_0, dim, dim)),
            ("blk.1.ffn_norm.weight", (dim,), h2c.GGML_F32, _synth_blocks(rng, h2c.GGML_F32, 1, dim)),
            ("blk.1.ffn_gate.weight", (dim, ffn), h2c.GGML_Q4_K, _synth_blocks(rng, h2c.GGML_Q4_K, ffn, dim)),
            ("blk.1.ffn_up.weight", (dim, ffn), h2c.GGML_Q6_K, _synth_blocks(rng, h2c.GGML_Q6_K, ffn, dim)),
            ("blk.1.ffn_down.weight", (ffn, dim), h2c.GGML_Q8_0, _synth_blocks(rng, h2c.GGML_Q8_0, dim, ffn)),
        ]
        with tempfile.TemporaryDirectory() as d:
            gguf_path = Path(d) / "mixed_upnorm.gguf"
            out_path = Path(d) / "mixed_upnorm.hex2"
            _write_gguf(gguf_path, kvs, tensors)
            res = subprocess.run(
                [sys.executable, h2c.__file__, "--in", str(gguf_path), "--out", str(out_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("Up-normalized 10 tensors:", res.stdout)
            for expected_tag in (
                "F32->W8G32_Q8_0", "F16->W8G32_Q8_0", "BF16->W8G32_Q8_0",
                "Q5_0->W6G16_Q6_K", "Q5_1->W6G16_Q6_K", "Q5_K->W6G16_Q6_K",
                "Q3_K->W6G16_Q6_K", "Q2_K->W6G16_Q6_K", "IQ4_NL->W6G16_Q6_K", "IQ4_XS->W6G16_Q6_K",
            ):
                self.assertIn(expected_tag, res.stdout)
            self.assertIn("MiB", res.stdout)

            # Verify header & VM instruction formats in compiled .hex2 (native Q4_0/Q4_K/Q6_K/Q8_0 untouched!)
            blob = out_path.read_bytes()
            magic, ver = struct.unpack_from("<II", blob, 0)
            self.assertEqual((magic, ver), (h2c.HEX2_MAGIC, h2c.HEX2_VERSION))
            manifest_off, manifest_bytes = struct.unpack_from("<QQ", blob, 48)
            fmts = []
            for off in range(manifest_off, manifest_off + manifest_bytes, 40):
                op, _, fmt = struct.unpack_from("<3H", blob, off)
                if op == h2c.OP_MATMUL:
                    fmts.append(fmt)
            self.assertEqual(fmts, [4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 1, 3, 4, 5])

            # Verify SEG_VOCAB supports all remaining unsupported types (Q5_0, Q3_K, Q2_K, IQ4_NL, BF16)
            for emb_typ in (h2c.GGML_Q5_0, h2c.GGML_Q3_K, h2c.GGML_Q2_K, h2c.GGML_IQ4_NL, h2c.GGML_BF16):
                vocab_gguf = Path(d) / f"vocab_{emb_typ}.gguf"
                vocab_hex2 = Path(d) / f"vocab_{emb_typ}.hex2"
                v_kvs = [kv_str("general.architecture", "llama"), kv_u32("llama.block_count", 0),
                         kv_u32("llama.embedding_length", dim), kv_u32("llama.feed_forward_length", ffn),
                         kv_u32("llama.attention.head_count", 4), kv_u32("llama.attention.head_count_kv", 4)]
                v_tensors = [
                    ("token_embd.weight", (dim, vocab), emb_typ, _synth_blocks(rng, emb_typ, vocab, dim)),
                    ("output_norm.weight", (dim,), h2c.GGML_F32, _synth_blocks(rng, h2c.GGML_F32, 1, dim)),
                ]
                _write_gguf(vocab_gguf, v_kvs, v_tensors)
                vres = subprocess.run(
                    [sys.executable, h2c.__file__, "--in", str(vocab_gguf), "--out", str(vocab_hex2)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertNotIn("Up-normalized", vres.stdout)

    def test_native_q4_0_zero_upnorm_and_real_llama_1l(self):
        rng = np.random.default_rng(99)
        dim, ffn, vocab = 256, 256, 64

        def kv_u32(k, v):
            kb = k.encode()
            return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)

        def kv_str(k, v):
            kb, vb = k.encode(), v.encode()
            return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb

        kvs = [
            kv_str("general.architecture", "llama"),
            kv_u32("llama.block_count", 1),
            kv_u32("llama.embedding_length", dim),
            kv_u32("llama.feed_forward_length", ffn),
            kv_u32("llama.attention.head_count", 4),
            kv_u32("llama.attention.head_count_kv", 4),
        ]
        tensors = [
            ("token_embd.weight", (dim, vocab), h2c.GGML_Q4_0, _synth_blocks(rng, h2c.GGML_Q4_0, vocab, dim)),
            ("output_norm.weight", (dim,), h2c.GGML_F32, _synth_blocks(rng, h2c.GGML_F32, 1, dim)),
            ("blk.0.attn_norm.weight", (dim,), h2c.GGML_F32, _synth_blocks(rng, h2c.GGML_F32, 1, dim)),
            ("blk.0.attn_q.weight", (dim, dim), h2c.GGML_Q4_0, _synth_blocks(rng, h2c.GGML_Q4_0, dim, dim)),
            ("blk.0.attn_k.weight", (dim, dim), h2c.GGML_Q4_0, _synth_blocks(rng, h2c.GGML_Q4_0, dim, dim)),
            ("blk.0.attn_v.weight", (dim, dim), h2c.GGML_Q4_0, _synth_blocks(rng, h2c.GGML_Q4_0, dim, dim)),
            ("blk.0.attn_output.weight", (dim, dim), h2c.GGML_Q4_0, _synth_blocks(rng, h2c.GGML_Q4_0, dim, dim)),
            ("blk.0.ffn_norm.weight", (dim,), h2c.GGML_F32, _synth_blocks(rng, h2c.GGML_F32, 1, dim)),
            ("blk.0.ffn_gate.weight", (dim, ffn), h2c.GGML_Q4_0, _synth_blocks(rng, h2c.GGML_Q4_0, ffn, dim)),
            ("blk.0.ffn_up.weight", (dim, ffn), h2c.GGML_Q4_0, _synth_blocks(rng, h2c.GGML_Q4_0, ffn, dim)),
            ("blk.0.ffn_down.weight", (ffn, dim), h2c.GGML_Q4_0, _synth_blocks(rng, h2c.GGML_Q4_0, dim, ffn)),
        ]
        with tempfile.TemporaryDirectory() as d:
            gguf_path = Path(d) / "native_q4_0.gguf"
            out_path = Path(d) / "native_q4_0.hex2"
            _write_gguf(gguf_path, kvs, tensors)
            res = subprocess.run(
                [sys.executable, h2c.__file__, "--in", str(gguf_path), "--out", str(out_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertNotIn("Up-normalized", res.stdout)
            self.assertNotIn("Up-normalized", res.stderr)
            self.assertIn("W4G32_Q4_0", res.stdout)
            blob = out_path.read_bytes()
            manifest_off, manifest_bytes = struct.unpack_from("<QQ", blob, 48)
            fmts = [
                struct.unpack_from("<3H", blob, off)[2]
                for off in range(manifest_off, manifest_off + manifest_bytes, 40)
                if struct.unpack_from("<H", blob, off)[0] == h2c.OP_MATMUL
            ]
            self.assertEqual(fmts, [1] * 7)

            real_llama = MODELS / "Llama-3.2-1B-Instruct-Q4_0.gguf"
            if real_llama.is_file():
                real_out = Path(d) / "llama_1l.hex2"
                rres = subprocess.run(
                    [sys.executable, h2c.__file__, "--in", str(real_llama), "--out", str(real_out), "--layers", "1"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertNotIn("Up-normalized", rres.stdout)
                self.assertNotIn("Up-normalized", rres.stderr)
                self.assertIn("W4G32_Q4_0", rres.stdout)
                self.assertNotIn("W6G16_Q6_K", rres.stdout)
                self.assertNotIn("W8G32_Q8_0", rres.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
