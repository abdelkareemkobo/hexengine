"""GGUF metadata, portable Hugging Face tokenizers and chat formatting for HexEngine v2."""

import argparse
import hashlib
import json
import mmap
import os
import struct
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime
from functools import cached_property, lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer, decoders


class _GenerationExtension(Extension):
    """No-op Jinja2 extension for Hugging Face {% generation %}...{% endgeneration %} blocks."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class _Strings(Sequence):
    """Index length-prefixed strings once. Only decode entries that callers use."""

    def __init__(self, buf, start, count, endian):
        length = struct.Struct(endian + "Q").unpack_from
        pos = start
        self.offsets = [start]
        for _ in range(count):
            pos += 8 + length(buf, pos)[0]
            self.offsets.append(pos)
        if pos > len(buf):
            raise ValueError("Truncated GGUF string array")
        self.data = buf[start:pos]

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        a, b = self.offsets[i], self.offsets[i + 1]
        start = self.offsets[0]
        return self.data[a + 8 - start : b - start].decode()


def read_gguf_metadata(path):
    """Read v2/v3 KVs, without walking tensor descriptors or reading weights."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        endian = ">" if buf[4:8] == b"\0\0\0\3" else "<"
        pos = 0

        def unpack(fmt):
            nonlocal pos
            s = struct.Struct(endian + fmt)
            values = s.unpack_from(buf, pos)
            pos += s.size
            return values

        def string():
            nonlocal pos
            (n,) = unpack("Q")
            pos += n
            if pos > len(buf):
                raise ValueError("Truncated GGUF string")
            return buf[pos - n : pos].decode()

        def value(kind, count=None):
            nonlocal pos
            if kind == 8 and count is not None:
                strings = _Strings(buf, pos, count, endian)
                pos += len(strings.data)
                return strings
            if kind == 9:
                if count is not None:
                    return [value(kind) for _ in range(count)]
                return value(*unpack("IQ"))
            if kind == 8:
                return string()
            if kind > 12:
                raise ValueError(f"Unknown GGUF type {kind}")
            fmt = "BbHhIif?xxQqd"[kind]
            if count is None:
                return unpack(fmt)[0]
            if count * struct.calcsize(fmt) > len(buf) - pos:
                raise ValueError("Truncated GGUF array")
            return list(unpack(f"{count}{fmt}"))

        try:
            magic, version, _, n = unpack("4sIQQ")
            if magic != b"GGUF" or version not in (2, 3):
                raise ValueError("Expected GGUF version 2 or 3")
            return {string(): value(*unpack("I")) for _ in range(n)}
        except (struct.error, OverflowError) as e:
            raise ValueError("Invalid GGUF metadata") from e


def cache_dir():
    return Path(os.environ.get("HEX2_CACHE_DIR", "~/.cache/hexengine/v2_models")).expanduser()


def cache_stem(path):
    path = Path(path)
    stat = path.stat()
    with path.open("rb") as f:
        first = f.read(65536)
        f.seek(max(0, stat.st_size - 65536))
        digest = hashlib.sha256(first + f.read(65536)).hexdigest()
    key = f"{stat.st_size}:{stat.st_mtime_ns}:{digest}:4"
    return path.stem + "-" + hashlib.sha256(key.encode()).hexdigest()[:12]


@contextmanager
def atomic_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# Original expressions in llama.cpp src/llama-vocab.cpp. The digit quantifier matters.
_LLAMA = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN = _LLAMA.replace("{1,3}", "")
_TEKKEN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}/]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_LLAMA_PRE = {"llama-bpe", "llama3", "llama-v3"}
_TEKKEN_PRE = {"tekken", "tekken-num3", "pixtral"}
_STOP = ("<|eot_id|>", "<|im_end|>", "<|eot|>", "<|endoftext|>", "<|end_of_text|>", "<end_of_turn>")


def _byte_bpe(meta, vocab):
    pre = meta.get("pre", "gpt-2")
    patterns = []
    if pre in _LLAMA_PRE | {"smaug-bpe", "dbrx"}:
        patterns = [_LLAMA]
    elif pre in ("qwen2", "qwen3"):
        patterns = [_QWEN]
    elif pre in _TEKKEN_PRE:
        patterns = [_TEKKEN]
        if pre == "tekken-num3":
            patterns = [_TEKKEN.replace(r"|\p{N}|", r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|")]
    elif pre == "deepseek-llm":
        patterns = [
            r"[\r\n]",
            r"\s?[\p{Lu}\p{Ll}\p{Lt}]+",
            r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
            r"\s+$",
            r"[ࠀ-龥가-퟿]+",
            r"\p{N}+",
        ]
    elif pre not in ("gpt-2", "gpt2", "default", ""):
        raise ValueError(f"Unknown pre-tokenizer {pre!r}, supply --tokenizer")
    splits = [
        {"type": "Split", "pattern": {"Regex": p}, "behavior": "Isolated", "invert": False} for p in patterns
    ]
    byte = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": not patterns}
    model = {
        "type": "BPE",
        "vocab": vocab,
        "merges": list(meta.get("merges", [])),
        "ignore_merges": pre in _LLAMA_PRE | _TEKKEN_PRE,
    }
    return {
        "model": model,
        "decoder": byte,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": splits + [byte]},
    }


def _sentencepiece(meta, vocab):
    raw_tokens = list(meta["tokens"])
    tokens = list(vocab)
    scores = meta.get("scores", [0.0] * len(raw_tokens))
    token_type = meta.get("token_type")
    unk = meta.get("unknown_token_id", vocab.get("<unk>"))
    prefix = meta.get("add_space_prefix", meta["model"] != "gemma")
    norms = [{"type": "Prepend", "prepend": "▁"}] if prefix else []
    norms.append({"type": "Replace", "pattern": {"String": " "}, "content": "▁"})
    decode = [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
    ]
    if prefix:
        decode.append({"type": "Strip", "content": " ", "start": 1, "stop": 0})
    if meta["model"] in ("t5", "unigram") or meta.get("pre") == "unigram":
        model = {
            "type": "Unigram",
            "vocab": list(zip(raw_tokens, scores, strict=True)),
            "unk_id": unk,
            "byte_fallback": True,
        }
    else:
        # SentencePiece BPE stores scores instead of explicit pairs. Rank every
        # valid decomposition of normal tokens by the resulting piece's score.
        merges = meta.get("merges")
        if merges is None:
            normal = (
                [s for s in tokens if token_type[vocab[s]] == 1]
                if token_type is not None
                else tokens
            )
            merges = [
                [s[:i], s[i:]]
                for s in sorted(normal, key=lambda s: -scores[vocab[s]])
                for i in range(1, len(s))
                if s[:i] in vocab and s[i:] in vocab
            ]
        model = {
            "type": "BPE",
            "vocab": vocab,
            "merges": list(merges),
            "byte_fallback": True,
            "unk_token": raw_tokens[unk] if unk is not None and 0 <= unk < len(raw_tokens) else None,
            "fuse_unk": True,
        }
    return {
        "model": model,
        "normalizer": {"type": "Sequence", "normalizers": norms},
        "decoder": {"type": "Sequence", "decoders": decode},
    }


def _synthesize(meta):
    # The portable v1 schema also loads on tokenizers 1.x, where ByteLevel
    # moved from the pre-tokenizer into the compiled BPE.
    vocab = {s: i for i, s in enumerate(meta["tokens"])}
    kind = meta["model"]
    if kind == "gpt2":
        spec = _byte_bpe(meta, vocab)
    elif kind in ("llama", "gemma", "t5", "unigram"):
        spec = _sentencepiece(meta, vocab)
    else:
        raise ValueError(f"Unknown tokenizer model {kind!r}, supply --tokenizer")
    # Control (3) and canonical special IDs are special=True; USER_DEFINED (4)
    # tokens (e.g. Qwen3 <think>/</think>/<tool_call>) stay atomic in added_tokens
    # with special=False so decode(skip_special_tokens=True) preserves them.
    special_ids = {meta.get(name + "_token_id") for name in ("bos", "eos", "eot", "padding", "unknown")}
    special_ids.update(i for i, t in enumerate(meta.get("token_type", ())) if t == 3)
    user_ids = {i for i, t in enumerate(meta.get("token_type", ())) if t == 4}
    added = [
        {
            "id": i,
            "content": s,
            "normalized": False,
            "special": (i in special_ids or s in _STOP),
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
        }
        for s, i in vocab.items()
        if i in special_ids or i in user_ids or s in _STOP
    ]
    return dict(version="1.0", added_tokens=added, **spec)


@lru_cache(maxsize=1)
def _load(path, mtime_ns):
    tok = Tokenizer.from_file(str(path))
    return tok.compile() if hasattr(tok, "compile") else tok


def _probe_special_affixes(tok):
    """Return (prefix_ids, suffix_ids) added by tokenizer post-processor, or (empty_ids, None) fallback."""
    plain = tok.encode("a", add_special_tokens=False).ids
    full = tok.encode("a", add_special_tokens=True).ids
    if plain:
        for i in range(len(full) - len(plain) + 1):
            if full[i : i + len(plain)] == plain:
                return full[:i], full[i + len(plain) :]
    return tok.encode("", add_special_tokens=True).ids, None


def _sidecar(kv, meta, config, tok, template_text=None):
    template = config.get("chat_template") or template_text or kv.get("tokenizer.chat_template")
    if isinstance(template, list):
        template = {t["name"]: t["template"] for t in template}
    if isinstance(template, dict):
        template = template.get("default")
    bos = meta.get("model") in ("llama", "gemma") or meta.get("pre") in _LLAMA_PRE | _TEKKEN_PRE
    result = {"chat_template": template, "architecture": kv.get("general.architecture")}
    affixes = None
    extra_stops = []
    for name in ("bos", "eos", "eot"):
        key = name + "_token"
        token = config.get(key)
        if isinstance(token, list):
            items = [
                s
                for item in token
                if isinstance((s := item.get("content") if isinstance(item, dict) else item), str) and s
            ]
            if name != "bos":
                extra_stops.extend(items)
            token = items[0] if items else None
        elif isinstance(token, dict):
            token = token.get("content")
        idx = tok.token_to_id(token) if token else config.get(key + "_id", meta.get(key + "_id"))
        if idx is None and name == "eot":
            idx = next((i for s in _STOP[:3] if (i := tok.token_to_id(s)) is not None), None)
        result[key + "_id"] = idx
        result[key] = (tok.id_to_token(idx) or "") if idx is not None else ""
        flag = "add_" + key
        if name != "eot":
            val = config.get(flag)
            if val is None:
                val = meta.get(flag)
            if val is None:
                if meta:
                    val = name == "bos" and bos
                else:
                    if affixes is None:
                        affixes = _probe_special_affixes(tok)
                    prefix, suffix = affixes
                    if name == "bos":
                        val = idx is not None and prefix[:1] == [idx]
                    elif suffix is not None:
                        val = idx is not None and suffix[-1:] == [idx]
                    else:
                        rest = prefix[int(result["add_bos_token"]) :]
                        val = idx is not None and rest[-1:] == [idx]
            result[flag] = bool(val)
    ids = [
        result["eos_token_id"],
        result["eot_token_id"],
        *(tok.token_to_id(s) for s in extra_stops if isinstance(s, str)),
        *(tok.token_to_id(s) for s in _STOP),
    ]
    result["stop_ids"] = list(dict.fromkeys(i for i in ids if i is not None))
    return result


def _raise(message):
    raise ValueError(message)


def _resolve_tokenizer_path(path):
    p = Path(path)
    return p / "tokenizer.json" if p.is_dir() else p


class EdgeTokenizer:
    def __init__(self, model_path, tokenizer=None, cache=None):
        path = Path(model_path)
        is_direct = path.is_dir() or path.suffix.lower() in (".hex2", ".json")
        if tokenizer is not None:
            source = _resolve_tokenizer_path(tokenizer)
            if not source.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {source}")
        elif path.is_dir():
            source = path / "tokenizer.json"
        elif path.suffix.lower() == ".json":
            source = path
        else:
            adjacent = (
                path.with_suffix(".tokenizer.json"),
                path.with_suffix(".json"),
                path.with_name("tokenizer.json"),
            )
            source = next((p for p in adjacent if p.is_file()), None)

        if is_direct:
            if source is None:
                raise ValueError(f"Tokenizer required for {path}; supply --tokenizer <dir_or_tokenizer.json>")
            if not source.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {source}")
            config = source.with_name("tokenizer_config.json")
            template_file = source.with_name("chat_template.jinja")
            directory = Path(cache or cache_dir()) / cache_stem(source)
            self.path = source
            key = [cache_stem(p) for p in (source, config, template_file) if p.is_file()]
            sidecar = directory / ("meta-" + hashlib.sha256(str(key).encode()).hexdigest()[:12] + ".json")
            if not sidecar.is_file():
                cfg = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
                tpl = template_file.read_text(encoding="utf-8") if template_file.is_file() else None
                self.meta = _sidecar({}, {}, cfg, self.tokenizer, template_text=tpl)
                with atomic_output(sidecar) as tmp:
                    tmp.write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")
            else:
                self.meta = json.loads(sidecar.read_text(encoding="utf-8"))
        else:
            config = (source or path).with_name("tokenizer_config.json")
            template_file = (source or path).with_name("chat_template.jinja")
            directory = Path(cache or cache_dir()) / cache_stem(path)
            self.path = source or directory / "tokenizer.json"
            sidecar = directory / "meta.json"
            if source or config.is_file() or template_file.is_file():
                key = [cache_stem(p) for p in (source, config, template_file) if p and p.is_file()]
                sidecar = directory / ("meta-" + hashlib.sha256(str(key).encode()).hexdigest()[:12] + ".json")
            if not sidecar.is_file() or not self.path.is_file():
                kv = read_gguf_metadata(path)
                meta = {k.removeprefix("tokenizer.ggml."): v for k, v in kv.items() if k.startswith("tokenizer.ggml.")}
                if not source and not self.path.is_file():
                    with atomic_output(self.path) as tmp:
                        tmp.write_text(
                            json.dumps(_synthesize(meta), ensure_ascii=False, separators=(",", ":")),
                            encoding="utf-8",
                        )
                cfg = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
                tpl = template_file.read_text(encoding="utf-8") if template_file.is_file() else None
                self.meta = _sidecar(kv, meta, cfg, self.tokenizer, template_text=tpl)
                with atomic_output(sidecar) as tmp:
                    tmp.write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")
            else:
                self.meta = json.loads(sidecar.read_text(encoding="utf-8"))
        self.bos_id = self.meta["bos_token_id"]
        self.eos_id = self.meta["eos_token_id"]
        self.eot_id = self.meta["eot_token_id"]
        self.stop_ids = self.meta["stop_ids"]

    @cached_property
    def tokenizer(self):
        return _load(self.path, self.path.stat().st_mtime_ns)

    def encode(self, text, add_bos=None):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if add_bos is None:
            add_bos = self.meta["add_bos_token"]
        if add_bos and self.bos_id is not None and ids[:1] != [self.bos_id]:
            ids.insert(0, self.bos_id)
        if self.meta["add_eos_token"] and self.eos_id is not None and ids[-1:] != [self.eos_id]:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @cached_property
    def _template(self):
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols", _GenerationExtension],
        )
        env.filters["tojson"] = lambda value, **kw: json.dumps(value, **{"ensure_ascii": False, **kw})
        env.globals.update(raise_exception=_raise, strftime_now=lambda fmt: datetime.now().strftime(fmt))
        return env.from_string(self.meta["chat_template"])

    def apply_chat_template(self, messages, add_generation_prompt=True, **kwargs):
        if not self.meta["chat_template"]:
            text = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
            return text + ("assistant: " if add_generation_prompt else "")
        context = {
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
            "bos_token": self.meta["bos_token"],
            "eos_token": self.meta["eos_token"],
        }
        context.update(kwargs)
        return self._template.render(**context)


class StreamDecoder:
    """Keep incomplete UTF-8 and decoder context between streamed tokens."""

    def __init__(self, tokenizer, skip_special_tokens=True):
        self.tokenizer = tokenizer
        self.skip = skip_special_tokens
        self.ids = []
        self.emitted = 0
        self.backend = tokenizer.tokenizer
        self.stream = (
            self.backend.decode_stream(skip_special_tokens=self.skip)
            if hasattr(self.backend, "decode_stream")
            else decoders.DecodeStream(skip_special_tokens=self.skip)
        )

    def push(self, token_id):
        self.ids.append(token_id)
        if hasattr(self.backend, "decode_stream"):
            delta = self.stream.step(token_id)
        else:
            delta = self.stream.step(self.backend, token_id)
        self.emitted += len(delta or "")
        return delta or ""

    def flush(self):
        text = self.tokenizer.decode(self.ids, self.skip)
        tail = text[self.emitted :].rstrip("\ufffd")
        self.emitted = len(text)
        return tail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Path to a .gguf, .hex2, tokenizer.json, or Hugging Face model directory")
    parser.add_argument("--tokenizer", help="Optional tokenizer.json or directory containing tokenizer.json")
    args = parser.parse_args()
    print(EdgeTokenizer(args.model, args.tokenizer).path)
