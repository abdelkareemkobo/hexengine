#!/usr/bin/env python3
"""
HexEngine v2 - Streaming BF16/FP16/FP32 safetensors -> .hex2 v3 compiler.

Streams sharded HuggingFace safetensors checkpoints tensor-by-tensor and row-chunk-by-row-chunk
so large models (e.g. 30B+ dense hybrid-SWA / sandwich-norm / gated-attention decoders) compile
with < 500 MiB peak RSS directly into exact .hex2 v3 format:
  - SEG_MANIFEST : generic layer-VM bytecode (hex2_vm_inst_t[])
  - SEG_SRAM     : 128-B aligned FP32 norms (1+w centered per-layer, plain final norm), QK-norm scales, RoPE inv_freq
  - SEG_TILES    : 32-row HVX tiles in exact HEX2_W4G32_Q4_0 format (SB=64 k, 1152 B/SB)
  - SEG_VOCAB    : host LM head INT8 [vocab_rows/16][K/4][16][4] + FP32 row scales
                   (with output_multiplier pre-folded) + RMS-normalized FP16 token embeddings [vocab_size x dim]

Usage:
  uv run --offline --with numpy python tools/hex2_compile_safetensors.py \\
      /path/to/model_dir -o /path/to/output.hex2 [--layers N] [--max-seq 4096]

Self-test:
  uv run --offline --with numpy python tools/hex2_compile_safetensors.py --self-test [model_dir]
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import struct
import sys
import time
from typing import BinaryIO

import numpy as np

# ---------------------------------------------------------------- .hex2 v3 constants

HEX2_MAGIC = 0x32584548       # "HEX2"
HEX2_EXT_MAGIC = 0x33584548   # "HEX3"
HEX2_VERSION = 3
HEX2_EXT_OFF_STD = 192
HEX2_SEG_ALIGN = 2 * 1024 * 1024
HEX2_TILE_ROWS = 32
HEX2_HDR_SRAM_STREAM = 1 << 5

# Weight format: HEX2_W4G32_Q4_0 (SB = 64 k: 1024 B PACK4 codes + 128 B f16 d[2][32])
HEX2_W4G32_Q4_0 = 1
Q4_0_SBK = 64
Q4_0_SBB = 2 * 512 + 128  # 1152 bytes per superblock per 32-row tile

# VM opcodes (include/hex2_format.h)
OP_HALT = 0
OP_RMSNORM = 1
OP_MATMUL = 2
OP_ATTENTION = 3
OP_SWIGLU = 4

# Activation slot IDs
SLOT_X = 0
SLOT_XNORM = 1
SLOT_Q = 2
SLOT_K = 3
SLOT_V = 4
SLOT_OUT = 5

# RMSNORM flags
NORM_INPLACE = 1 << 0
NORM_POST_EPS = 1 << 2
NORM_ADD_TO_X = 1 << 3

# ATTENTION flags
ATT_NEOX = 1 << 0
ATT_QK_NORM = 1 << 1
ATT_NO_ROPE = 1 << 2
ATT_SWA = 1 << 3

# SWIGLU flags
SWIGLU_SWIGLU = 0
SWIGLU_SIGMOID_MUL = 4

DTYPE_ITEMSIZE = {"BF16": 2, "F16": 2, "F32": 4}
F16_MIN_SUB = np.float32(np.finfo(np.float16).smallest_subnormal)
F16_MAX = np.float32(65504.0)


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def pack_inst(
    op: int,
    layer: int = 0,
    fmt: int = 0,
    flags: int = 0,
    n: int = 0,
    k: int = 0,
    w_off: int = 0,
    tile_bytes: int = 0,
    aux0: int = 0,
    aux1: int = 0,
) -> bytes:
    return struct.pack("<4H2IQ4I", op, layer, fmt, flags, n, k, w_off, tile_bytes, aux0, aux1, 0)


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _rss_mib() -> tuple[float, float]:
    """Return (current_rss_mib, peak_rss_mib) on Linux."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    cur = peak
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    cur = int(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    peak = max(peak, int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return cur, peak


# ---------------------------------------------------------------- raw decode & Q4_0 tile packing

def raw_to_f32(raw: bytes | memoryview, dtype: str, rows: int, cols: int) -> np.ndarray:
    """Decode raw safetensors bytes (BF16/F16/F32) into contiguous FP32 [rows, cols]."""
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view("<f4").reshape(rows, cols)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(rows, cols)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(rows, cols).copy()
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def rmsnorm_rows_unit(w_f32: np.ndarray, eps: float) -> np.ndarray:
    """Weightless per-row RMSNorm (NormedEmbedding): x / sqrt(mean(x^2) + eps)."""
    x64 = w_f32.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    return (x64 * inv).astype(np.float32)


def quantize_f32_q4_0(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize FP32 [N, K] per 32-element k-block to exact llama.cpp Q4_0 (codes u8 [N, K], scales f16 [N, K/32]).

    Convention: w ~= d * (q - 8) with signed FP16 d = signed_max / -8.0, q in [0, 15].
    Mapping the block's largest-magnitude element to the -8 end shrinks step size |d| by 7/8x
    and gains ~0.5-1.0 dB SQNR over unsigned max/7 scaling.
    """
    N, K = w_f32.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    G = K // 32
    w_g = w_f32.astype(np.float32, copy=False).reshape(N, G, 32)
    idx = np.argmax(np.abs(w_g), axis=2, keepdims=True)
    signed_max = np.take_along_axis(w_g, idx, axis=2)[..., 0]
    d_raw = signed_max * np.float32(-0.125)
    d_abs = np.abs(d_raw)
    d_clamped = np.where(
        d_abs > 0.0,
        np.copysign(np.minimum(np.maximum(d_abs, F16_MIN_SUB), F16_MAX), d_raw),
        np.float32(0.0),
    )
    d_f16 = d_clamped.astype("<f2")
    d_eff = d_f16.astype(np.float32)
    inv = np.divide(np.float32(1.0), d_eff, out=np.zeros_like(d_eff), where=d_eff != 0.0)
    c = np.clip(np.rint(w_g * inv[..., None]) + np.float32(8.0), np.float32(0.0), np.float32(15.0)).astype(np.uint8)
    return c.reshape(N, K), d_f16


def pack_q4_0_tiles_from_codes(c: np.ndarray, d_f16: np.ndarray) -> bytes:
    """Pack Q4_0 codes u8 [N, K] and scales f16 [N, K/32] into exact HEX2_W4G32_Q4_0 bytes.

    Layout per 32-row tile, per 64-k superblock (1152 bytes):
      [0..1024)   : PACK4 code vectors (2 groups x 4 vectors x 128 B)
                    vector c = low nibble cv[2c] | (high nibble cv[2c+1] << 4)
                    where cv[e] holds row r, k = 32*g + 4*e + j at byte 4*r + j
      [1024..1152): FP16 scales d[2][32] (rows innermost)
    """
    N, K = c.shape
    assert N % HEX2_TILE_ROWS == 0 and K % Q4_0_SBK == 0, (N, K)
    T, G, S = N // 32, K // 32, K // 64
    cv = c.reshape(T, 32, G, 8, 4).transpose(0, 2, 3, 1, 4).reshape(T, G, 8, 128)
    codes = (cv[:, :, 0::2] | (cv[:, :, 1::2] << 4)).astype(np.uint8).reshape(T, S, 1024)
    d_u16 = np.ascontiguousarray(d_f16, dtype="<f2").view("<u2")
    d_tile = np.ascontiguousarray(d_u16.reshape(T, 32, G).transpose(0, 2, 1)).view(np.uint8).reshape(T, S, 128)
    sb = np.empty((T, S, Q4_0_SBB), dtype=np.uint8)
    sb[:, :, :1024] = codes
    sb[:, :, 1024:] = d_tile
    return sb.tobytes()


def pack_q4_0_raw_chunk(raw: bytes, dtype: str, rows: int, K: int) -> bytes:
    w_f32 = raw_to_f32(raw, dtype, rows, K)
    c, d_f16 = quantize_f32_q4_0(w_f32)
    return pack_q4_0_tiles_from_codes(c, d_f16)


def unpack_q4_0_tiles(data: bytes, N: int, K: int) -> np.ndarray:
    """Decode raw HEX2_W4G32_Q4_0 tile bytes back to FP32 [N, K]."""
    T, G, S = N // 32, K // 32, K // 64
    sb = np.frombuffer(data, dtype=np.uint8).reshape(T, S, Q4_0_SBB)
    p4 = sb[:, :, :1024].reshape(T, G, 4, 128)
    cv = np.empty((T, G, 8, 128), dtype=np.uint8)
    cv[:, :, 0::2, :] = p4 & 0x0F
    cv[:, :, 1::2, :] = p4 >> 4
    c = cv.reshape(T, G, 8, 32, 4).transpose(0, 3, 1, 2, 4).reshape(N, K).astype(np.float32) - 8.0
    d = np.ascontiguousarray(sb[:, :, 1024:]).view("<f2").reshape(T, G, 32).transpose(0, 2, 1).reshape(N, G)
    return (c.reshape(N, G, 32) * d.astype(np.float32)[..., None]).reshape(N, K)


def pack_sme_i8_chunk(
    raw: bytes,
    dtype: str,
    rows: int,
    K: int,
    output_multiplier: float,
) -> tuple[bytes, np.ndarray]:
    """Quantize a row chunk of LM head [rows, K] to SME INT8 [rows_pad/16][K/4][16][4] + FP32 scales."""
    w_f32 = raw_to_f32(raw, dtype, rows, K)
    sc_raw = np.maximum(np.max(np.abs(w_f32), axis=1), np.float32(1e-8)) / np.float32(127.0)
    q = np.clip(np.rint(w_f32 / sc_raw[:, None]), -127.0, 127.0).astype(np.int8)
    rows_pad = align_up(rows, 16)
    if rows_pad > rows:
        q = np.pad(q, ((0, rows_pad - rows), (0, 0)))
    packed = np.ascontiguousarray(q.reshape(rows_pad // 16, 16, K // 4, 4).transpose(0, 2, 1, 3))
    sc_scaled = (sc_raw.astype(np.float64) * float(output_multiplier)).astype(np.float32)
    return packed.tobytes(), sc_scaled


# ---------------------------------------------------------------- streaming safetensors reader

class StreamingSafetensors:
    """Low-RSS reader for single or sharded safetensors directories (zero full-shard buffering)."""

    def __init__(self, model_dir: str | Path, max_open_shards: int = 2):
        self.model_dir = Path(model_dir)
        self.max_open_shards = max_open_shards
        self._handles: OrderedDict[Path, BinaryIO] = OrderedDict()
        # tensor_name -> (shard_path, dtype, tuple(shape), abs_data_start, byte_len)
        self.tensors: dict[str, tuple[Path, str, tuple[int, ...], int, int]] = {}

        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx["weight_map"].values()))
            shard_paths = [self.model_dir / s for s in shard_names]
        else:
            single = self.model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No model.safetensors[.index.json] in {self.model_dir}")
            shard_paths = [single]

        for sp in shard_paths:
            with open(sp, "rb") as f:
                (hlen,) = struct.unpack("<Q", f.read(8))
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                base = 8 + hlen
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                s0, s1 = meta["data_offsets"]
                self.tensors[name] = (sp, meta["dtype"], tuple(meta["shape"]), base + s0, s1 - s0)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def shape(self, name: str) -> tuple[int, ...]:
        return self.tensors[name][2]

    def dtype(self, name: str) -> str:
        return self.tensors[name][1]

    def _get_handle(self, path: Path) -> BinaryIO:
        if path in self._handles:
            self._handles.move_to_end(path)
            return self._handles[path]
        while len(self._handles) >= self.max_open_shards:
            _, old_f = self._handles.popitem(last=False)
            _fadvise_dontneed(old_f.fileno())
            old_f.close()
        f = open(path, "rb")
        self._handles[path] = f
        return f

    def close(self) -> None:
        while self._handles:
            _, f = self._handles.popitem(last=False)
            _fadvise_dontneed(f.fileno())
            f.close()

    def __enter__(self) -> "StreamingSafetensors":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def read_f32(self, name: str) -> np.ndarray:
        sp, dt, shape, abs_start, nbytes = self.tensors[name]
        f = self._get_handle(sp)
        f.seek(abs_start)
        raw = f.read(nbytes)
        if len(raw) != nbytes:
            raise EOFError(f"Short read on {name}: got {len(raw)} of {nbytes} bytes")
        if len(shape) == 1:
            return raw_to_f32(raw, dt, 1, shape[0]).ravel()
        rows = int(np.prod(shape[:-1]))
        cols = shape[-1]
        return raw_to_f32(raw, dt, rows, cols).reshape(shape)

    def read_rows_raw(self, name: str, row0: int, nrows: int) -> tuple[bytes, str]:
        sp, dt, shape, abs_start, _ = self.tensors[name]
        assert len(shape) == 2, f"{name}: expected 2D tensor, got {shape}"
        N, K = shape
        assert 0 <= row0 < N and row0 + nrows <= N, (name, row0, nrows, shape)
        itemsize = DTYPE_ITEMSIZE[dt]
        row_bytes = K * itemsize
        want = nrows * row_bytes
        f = self._get_handle(sp)
        f.seek(abs_start + row0 * row_bytes)
        raw = f.read(want)
        if len(raw) != want:
            raise EOFError(f"Short read on {name}[{row0}:{row0 + nrows}]: got {len(raw)} of {want} bytes")
        return raw, dt


# ---------------------------------------------------------------- compiler

def _stream_matmul_q4_0(
    st: StreamingSafetensors,
    name: str,
    out_f: BinaryIO,
    out_off: int,
    pool: ThreadPoolExecutor,
    chunk_rows: int = 256,
    max_inflight: int = 4,
) -> int:
    """Stream 2D tensor [N, K] from safetensors, quantize+pack to Q4_0 tiles, write at out_off."""
    N, K = st.shape(name)
    assert N % HEX2_TILE_ROWS == 0 and K % 128 == 0 and K % Q4_0_SBK == 0, (name, N, K)
    assert chunk_rows % HEX2_TILE_ROWS == 0
    out_f.seek(out_off)
    written = 0
    inflight: deque = deque()

    for r0 in range(0, N, chunk_rows):
        m = min(chunk_rows, N - r0)
        raw, dt = st.read_rows_raw(name, r0, m)
        inflight.append(pool.submit(pack_q4_0_raw_chunk, raw, dt, m, K))
        if len(inflight) >= max_inflight:
            data = inflight.popleft().result()
            out_f.write(data)
            written += len(data)

    while inflight:
        data = inflight.popleft().result()
        out_f.write(data)
        written += len(data)

    expected = (N // HEX2_TILE_ROWS) * (K // Q4_0_SBK) * Q4_0_SBB
    assert written == expected, (name, written, expected)
    return written


def compile_safetensors(
    model_dir: str | Path,
    out_path: str | Path,
    layers_limit: int = 0,
    max_seq: int = 4096,
    workers: int = 4,
    chunk_rows: int = 256,
) -> dict:
    t0 = time.perf_counter()
    model_dir = Path(os.path.expanduser(str(model_dir)))
    out_path = Path(os.path.expanduser(str(out_path)))

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)

    n_layers_total = int(tc["num_hidden_layers"])
    n_layers = min(n_layers_total, layers_limit) if layers_limit > 0 else n_layers_total
    dim = int(tc["hidden_size"])
    ffn_dim = int(tc["intermediate_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    vocab_size = int(tc["vocab_size"])
    vocab_rows = align_up(vocab_size, 64)

    bos_id = int(tc.get("bos_token_id", -1))
    eos_id = int(tc.get("eos_token_id", -1))
    eot_id = -1
    rms_eps = float(tc.get("rms_norm_eps", 1e-5))
    post_norm_eps = float(tc.get("post_norm_eps", 1e-8))
    rope_params = tc.get("rope_parameters", {})
    rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 500000.0)))
    sliding_window = int(tc.get("sliding_window", 2048))
    output_multiplier = float(tc.get("output_multiplier", 1.0))
    final_logit_softcap = float(tc.get("final_logit_softcapping", 0.0))
    qk_scale_factor = float(tc.get("qk_scale_factor", 1.0))

    layer_types = tc.get("layer_types")
    layer_rope_theta = tc.get("layer_rope_theta")
    if layer_types is None:
        layer_types = ["sliding_attention"] * n_layers_total
    if layer_rope_theta is None:
        layer_rope_theta = [rope_theta if lt == "sliding_attention" else 0.0 for lt in layer_types]

    assert head_dim in (64, 128), f"Unsupported head_dim={head_dim}"
    assert dim % 128 == 0 and ffn_dim % 128 == 0 and q_dim % 128 == 0 and kv_dim % 128 == 0
    assert n_heads % n_kv_heads == 0

    with StreamingSafetensors(model_dir) as st:
        prefix = "model.language_model." if "model.language_model.norm.weight" in st else "model."
        lm_head_name = "lm_head.weight" if "lm_head.weight" in st else f"{prefix}embed_tokens.weight"
        embed_name = f"{prefix}embed_tokens.weight"
        final_norm_name = f"{prefix}norm.weight"

        assert st.shape(embed_name) == (vocab_size, dim), (embed_name, st.shape(embed_name))
        assert st.shape(lm_head_name) == (vocab_size, dim), (lm_head_name, st.shape(lm_head_name))

        print(
            f"[hex2_compile_safetensors] {tc.get('model_type', cfg.get('model_type', 'unknown'))} "
            f"{n_layers}/{n_layers_total}L D={dim} FFN={ffn_dim} H={n_heads}/{n_kv_heads} hd={head_dim} "
            f"V={vocab_size} max_seq={max_seq} swa={sliding_window} qk_scale={qk_scale_factor:g} "
            f"out_mul={output_multiplier:.6g} softcap={final_logit_softcap:g}"
        )

        # ---- Build SEG_SRAM (128-B aligned FP32 vectors; reserve [0..128) as zeros)
        sram = bytearray(128)

        def sram_add(arr: np.ndarray) -> int:
            off = align_up(len(sram), 128)
            if off > len(sram):
                sram.extend(b"\x00" * (off - len(sram)))
            sram.extend(np.ascontiguousarray(arr, dtype="<f4").tobytes())
            return off

        def read_gemma_norm(name: str) -> np.ndarray:
            w = st.read_f32(name).astype(np.float64)
            assert w.shape == (dim,), (name, w.shape)
            return (1.0 + w).astype(np.float32)

        def read_plain_norm(name: str) -> np.ndarray:
            w = st.read_f32(name)
            assert w.shape == (dim,), (name, w.shape)
            return np.ascontiguousarray(w, dtype=np.float32)

        q_norm_off = sram_add(np.full(head_dim, qk_scale_factor, dtype=np.float32))
        k_norm_off = sram_add(np.ones(head_dim, dtype=np.float32))
        inv_freq = (1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))).astype(np.float32)
        sram_rope_freq_off = sram_add(inv_freq)

        # ---- Plan SEG_MANIFEST & SEG_TILES
        insts: list[bytes] = []
        tiles_plan: list[tuple[int, str, int]] = []  # (layer, tensor_name, seg_tiles_off)
        tiles_size = 0
        max_k = 0

        def emit_matmul(layer: int, name: str, src: int, dst: int, exp_n: int, exp_k: int) -> None:
            nonlocal tiles_size, max_k
            shape = st.shape(name)
            assert shape == (exp_n, exp_k), f"{name}: expected {(exp_n, exp_k)}, got {shape}"
            off = align_up(tiles_size, 1024)
            tb = (exp_k // Q4_0_SBK) * Q4_0_SBB
            nbytes = (exp_n // HEX2_TILE_ROWS) * tb
            tiles_size = off + nbytes
            max_k = max(max_k, exp_k)
            flags = src | (dst << 4)
            insts.append(pack_inst(OP_MATMUL, layer, HEX2_W4G32_Q4_0, flags, exp_n, exp_k, off, tb))
            tiles_plan.append((layer, name, off))

        swa_count = 0
        full_count = 0
        for l in range(n_layers):
            p = f"{prefix}layers.{l}."
            ltype = layer_types[l]
            ltheta = float(layer_rope_theta[l])
            if ltype == "sliding_attention":
                assert ltheta > 0.0, f"layer {l}: sliding_attention expects rope_theta > 0, got {ltheta}"
                att_flags = ATT_NEOX | ATT_QK_NORM | ATT_SWA
                swa_count += 1
            elif ltype == "full_attention":
                assert ltheta == 0.0, f"layer {l}: full_attention expects rope_theta == 0, got {ltheta}"
                att_flags = ATT_QK_NORM | ATT_NO_ROPE
                full_count += 1
            else:
                raise ValueError(f"Unsupported layer_types[{l}] = {ltype!r}")

            in_norm_off = sram_add(read_gemma_norm(p + "input_layernorm.weight"))
            post_attn_off = sram_add(read_gemma_norm(p + "post_attention_layernorm.weight"))
            pre_ffn_off = sram_add(read_gemma_norm(p + "pre_feedforward_layernorm.weight"))
            post_ffn_off = sram_add(read_gemma_norm(p + "post_feedforward_layernorm.weight"))

            # 1. Pre-attention RMSNorm: X -> XNORM
            insts.append(pack_inst(OP_RMSNORM, l, flags=0, n=dim, k=dim, aux0=in_norm_off))
            # 2-4. Q, K, V projections
            emit_matmul(l, p + "self_attn.q_proj.weight", SLOT_XNORM, SLOT_Q, q_dim, dim)
            emit_matmul(l, p + "self_attn.k_proj.weight", SLOT_XNORM, SLOT_K, kv_dim, dim)
            emit_matmul(l, p + "self_attn.v_proj.weight", SLOT_XNORM, SLOT_V, kv_dim, dim)
            # 5. Attention (QK-Norm + RoPE/NoPE + SWA/Full GQA -> SLOT_OUT)
            insts.append(pack_inst(OP_ATTENTION, l, flags=att_flags, n=q_dim, k=kv_dim,
                                   aux0=q_norm_off, aux1=k_norm_off))
            # 6-7. Attention output gate: SLOT_Q = gate_proj(SLOT_XNORM), SLOT_OUT *= sigmoid(SLOT_Q)
            emit_matmul(l, p + "self_attn.gate_proj.weight", SLOT_XNORM, SLOT_Q, q_dim, dim)
            insts.append(pack_inst(OP_SWIGLU, l, flags=SWIGLU_SIGMOID_MUL, n=q_dim, k=q_dim))
            # 8. O projection: SLOT_OUT -> SLOT_XNORM (no residual add; post-norm adds to X)
            emit_matmul(l, p + "self_attn.o_proj.weight", SLOT_OUT, SLOT_XNORM, dim, q_dim)
            # 9. Post-attention RMSNorm + residual add: X += RMSNorm(XNORM, 1+w, post_norm_eps)
            insts.append(pack_inst(
                OP_RMSNORM, l,
                flags=(SLOT_XNORM << 4) | NORM_POST_EPS | NORM_ADD_TO_X,
                n=dim, k=dim, aux0=post_attn_off,
            ))
            # 10. Pre-FFN RMSNorm: X -> XNORM
            insts.append(pack_inst(OP_RMSNORM, l, flags=0, n=dim, k=dim, aux0=pre_ffn_off))
            # 11-13. SwiGLU FFN: gate/up -> XNORM = SiLU(Q) * K
            emit_matmul(l, p + "mlp.gate_proj.weight", SLOT_XNORM, SLOT_Q, ffn_dim, dim)
            emit_matmul(l, p + "mlp.up_proj.weight", SLOT_XNORM, SLOT_K, ffn_dim, dim)
            insts.append(pack_inst(OP_SWIGLU, l, flags=SWIGLU_SWIGLU, n=ffn_dim, k=ffn_dim))
            # 14. Down projection: SLOT_XNORM -> SLOT_Q (no residual add; post-norm adds to X)
            emit_matmul(l, p + "mlp.down_proj.weight", SLOT_XNORM, SLOT_Q, dim, ffn_dim)
            # 15. Post-FFN RMSNorm + residual add: X += RMSNorm(Q, 1+w, post_norm_eps)
            insts.append(pack_inst(
                OP_RMSNORM, l,
                flags=(SLOT_Q << 4) | NORM_POST_EPS | NORM_ADD_TO_X,
                n=dim, k=dim, aux0=post_ffn_off,
            ))

        # Final model norm uses standard RMSNorm (w directly, NOT 1+w centered norm).
        final_norm_off = sram_add(read_plain_norm(final_norm_name))
        insts.append(pack_inst(OP_RMSNORM, n_layers, flags=NORM_INPLACE, n=dim, k=dim, aux0=final_norm_off))
        insts.append(pack_inst(OP_HALT))

        manifest = b"".join(insts)
        assert len(manifest) == len(insts) * 40

        # ---- Plan SEG_VOCAB offsets
        lm_packed_bytes = vocab_rows * dim
        vocab_scales_off = align_up(lm_packed_bytes, 128)
        assert vocab_scales_off < (1 << 32), f"vocab_scales_off overflow: {vocab_scales_off}"
        vocab_emb_off = align_up(vocab_scales_off + vocab_rows * 4, 4096)
        vocab_emb_bytes = vocab_size * dim * 2
        vocab_bytes = vocab_emb_off + vocab_emb_bytes

        # ---- Segment layout (2 MiB aligned)
        manifest_off = 4096
        sram_off = align_up(manifest_off + len(manifest), HEX2_SEG_ALIGN)
        tiles_off = align_up(sram_off + len(sram), HEX2_SEG_ALIGN)
        vocab_off = align_up(tiles_off + tiles_size, HEX2_SEG_ALIGN)
        total_file_bytes = vocab_off + vocab_bytes

        runtime_flags = HEX2_HDR_SRAM_STREAM if len(sram) > 1536 * 1024 else 0
        ext_off = HEX2_EXT_OFF_STD

        hdr = struct.pack(
            "<10I2f8Q4IQIiiiI3I",
            HEX2_MAGIC, HEX2_VERSION, n_layers, dim, ffn_dim, n_heads, n_kv_heads, head_dim,
            vocab_size, max_seq, rms_eps, rope_theta,
            manifest_off, len(manifest), sram_off, len(sram), tiles_off, tiles_size, vocab_off, vocab_bytes,
            len(insts), head_dim, sram_rope_freq_off, vocab_scales_off,
            vocab_emb_off, vocab_rows, bos_id, eos_id, eot_id, max_k, 0, runtime_flags, ext_off,
        )
        assert len(hdr) == 168

        # Note: output_multiplier is pre-folded into SEG_VOCAB LM-head FP32 row_scales so
        # hex2_sme_lmhead & sketch scan already emit scaled logits; ext_hdr.output_multiplier = 1.0f
        # avoids double-scaling while final_logit_softcap applies T * tanh(z / T).
        ext_hdr = struct.pack(
            "<16If5I3f7I",
            HEX2_EXT_MAGIC, 128,
            0, 0, 0, 0, 0, 0,                      # Track B: MoE (unused)
            0, 0, 0, 0, 0, 0, 0, 0, 0.0,           # Track C: ASR (unused)
            0, 0, 0, 0,                            # SEG_VOCAB ASR extensions (unused)
            sliding_window,
            post_norm_eps,
            1.0,                                   # pre-folded into SEG_VOCAB LM-head row_scales
            final_logit_softcap,
            0, 0, 0, 0, 0, 0, 0,
        )
        assert len(ext_hdr) == 128

        print(
            f"[hex2_compile_safetensors] Plan: {len(insts)} insts (SWA={swa_count}, Full={full_count}) | "
            f"SRAM {len(sram) / 2**20:.2f} MiB | TILES {tiles_size / 2**30:.3f} GiB | "
            f"VOCAB {vocab_bytes / 2**30:.3f} GiB | Total {total_file_bytes / 2**30:.3f} GiB"
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as out_f, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            out_f.write(hdr)
            out_f.seek(ext_off)
            out_f.write(ext_hdr)
            out_f.seek(manifest_off)
            out_f.write(manifest)
            out_f.seek(sram_off)
            out_f.write(sram)
            out_f.flush()

            # ---- Stream SEG_TILES layer-by-layer
            t_tiles0 = time.perf_counter()
            last_layer = -1
            bytes_since_advise = 0
            advise_base = tiles_off
            for layer, name, off in tiles_plan:
                nbytes = _stream_matmul_q4_0(
                    st, name, out_f, tiles_off + off, pool,
                    chunk_rows=chunk_rows, max_inflight=max(2, workers),
                )
                bytes_since_advise += nbytes
                if layer != last_layer:
                    last_layer = layer
                # Evict completed output pages periodically to keep page cache light
                if bytes_since_advise >= 512 * 1024 * 1024:
                    out_f.flush()
                    cur_pos = out_f.tell()
                    _fadvise_dontneed(out_f.fileno(), advise_base, cur_pos - advise_base)
                    advise_base = cur_pos
                    bytes_since_advise = 0
                if name.endswith("mlp.down_proj.weight") and (
                    layer == 0 or (layer + 1) % 4 == 0 or layer == n_layers - 1
                ):
                    cur_rss, peak_rss = _rss_mib()
                    dt_s = time.perf_counter() - t_tiles0
                    done_gib = (off + nbytes) / 2**30
                    print(
                        f"  layer {layer + 1:2d}/{n_layers} | {done_gib:6.3f}/{tiles_size / 2**30:.3f} GiB | "
                        f"{dt_s:6.1f}s | RSS {cur_rss:.0f} MiB (peak {peak_rss:.0f} MiB)",
                        flush=True,
                    )

            # ---- Stream SEG_VOCAB: LM head INT8 + FP32 row scales
            t_v0 = time.perf_counter()
            lm_chunk = 1024  # multiple of 16; 1024 x 6656 x 4 = 27.2 MiB FP32
            scales = np.zeros(vocab_rows, dtype="<f4")
            out_f.seek(vocab_off)
            inflight_lm: deque = deque()
            for r0 in range(0, vocab_size, lm_chunk):
                m = min(lm_chunk, vocab_size - r0)
                raw, dt = st.read_rows_raw(lm_head_name, r0, m)
                inflight_lm.append((r0, m, pool.submit(pack_sme_i8_chunk, raw, dt, m, dim, output_multiplier)))
                if len(inflight_lm) >= max(2, workers):
                    cr0, cm, fut = inflight_lm.popleft()
                    packed_b, sc_c = fut.result()
                    out_f.write(packed_b)
                    scales[cr0:cr0 + cm] = sc_c
            while inflight_lm:
                cr0, cm, fut = inflight_lm.popleft()
                packed_b, sc_c = fut.result()
                out_f.write(packed_b)
                scales[cr0:cr0 + cm] = sc_c

            padded_written = align_up(vocab_size, 16) * dim
            if lm_packed_bytes > padded_written:
                out_f.write(b"\x00" * (lm_packed_bytes - padded_written))

            out_f.seek(vocab_off + vocab_scales_off)
            out_f.write(scales.tobytes())
            out_f.flush()
            _fadvise_dontneed(out_f.fileno(), vocab_off, vocab_emb_off)

            # ---- Stream SEG_VOCAB: RMS-normalized FP16 token embeddings (NormedEmbedding)
            emb_chunk = 2048  # 2048 x 6656 x 4 = 54.5 MiB FP32
            out_f.seek(vocab_off + vocab_emb_off)
            for r0 in range(0, vocab_size, emb_chunk):
                m = min(emb_chunk, vocab_size - r0)
                raw, dt = st.read_rows_raw(embed_name, r0, m)
                w_f32 = rmsnorm_rows_unit(raw_to_f32(raw, dt, m, dim), rms_eps)
                w_f16 = np.clip(w_f32, -F16_MAX, F16_MAX).astype("<f2")
                out_f.write(w_f16.tobytes())
            out_f.flush()
            _fadvise_dontneed(out_f.fileno(), vocab_off + vocab_emb_off, vocab_emb_bytes)

            cur_rss, peak_rss = _rss_mib()
            print(
                f"  SEG_VOCAB streamed in {time.perf_counter() - t_v0:.1f}s | "
                f"RSS {cur_rss:.0f} MiB (peak {peak_rss:.0f} MiB)",
                flush=True,
            )

    actual_size = out_path.stat().st_size
    assert actual_size == total_file_bytes, f"File size mismatch: {actual_size} != {total_file_bytes}"
    elapsed = time.perf_counter() - t0
    cur_rss, peak_rss = _rss_mib()
    print(
        f"[hex2_compile_safetensors] Wrote {out_path} ({actual_size / 2**30:.3f} GiB, {actual_size:,} B) "
        f"in {elapsed:.1f}s | peak RSS {peak_rss:.0f} MiB"
    )
    return {
        "out_path": str(out_path),
        "bytes": actual_size,
        "elapsed_s": elapsed,
        "peak_rss_mib": peak_rss,
        "n_layers": n_layers,
        "n_instructions": len(insts),
        "sram_bytes": len(sram),
        "tiles_bytes": tiles_size,
        "vocab_bytes": vocab_bytes,
    }


# ---------------------------------------------------------------- built-in self-test & verifier

def _cos_sqnr(ref: np.ndarray, approx: np.ndarray) -> tuple[float, float]:
    a = ref.ravel().astype(np.float64)
    b = approx.ravel().astype(np.float64)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    err2 = float(np.sum((a - b) ** 2))
    sig2 = float(np.sum(a ** 2))
    sqnr = 10.0 * np.log10((sig2 + 1e-30) / (err2 + 1e-30))
    return cos, sqnr


def _rmsnorm_ref(x: np.ndarray, w_plus_1: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x64 * inv * w_plus_1.astype(np.float64)).astype(np.float32)


def _rope_neox_ref(x: np.ndarray, pos: np.ndarray, inv_freq: np.ndarray) -> np.ndarray:
    # x: [M, H, hd]
    M, H, hd = x.shape
    half = hd // 2
    angles = pos[:, None].astype(np.float64) * inv_freq[None, :].astype(np.float64)
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x0 = x[..., :half].astype(np.float64)
    x1 = x[..., half:].astype(np.float64)
    out = np.empty_like(x, dtype=np.float32)
    out[..., :half] = (x0 * cos - x1 * sin).astype(np.float32)
    out[..., half:] = (x0 * sin + x1 * cos).astype(np.float32)
    return out


def _layer0_forward_ref(
    x_in: np.ndarray,
    weights: dict[str, np.ndarray],
    norms: dict[str, np.ndarray],
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    post_norm_eps: float,
    qk_scale_factor: float,
    inv_freq: np.ndarray,
    use_rope: bool,
) -> np.ndarray:
    M, dim = x_in.shape
    x = x_in.astype(np.float32).copy()
    xn = _rmsnorm_ref(x, norms["input"], rms_eps)

    q = (xn @ weights["q"].T).reshape(M, n_heads, head_dim)
    k = (xn @ weights["k"].T).reshape(M, n_kv_heads, head_dim)
    v = (xn @ weights["v"].T).reshape(M, n_kv_heads, head_dim)

    q_gamma = np.full(head_dim, qk_scale_factor, dtype=np.float32)
    k_gamma = np.ones(head_dim, dtype=np.float32)
    q = _rmsnorm_ref(q, q_gamma, rms_eps)
    k = _rmsnorm_ref(k, k_gamma, rms_eps)
    if use_rope:
        pos = np.arange(M, dtype=np.int32)
        q = _rope_neox_ref(q, pos, inv_freq)
        k = _rope_neox_ref(k, pos, inv_freq)

    # Causal GQA attention
    rep = n_heads // n_kv_heads
    scale = 1.0 / np.sqrt(float(head_dim))
    out = np.zeros((M, n_heads, head_dim), dtype=np.float32)
    for h in range(n_heads):
        kh = h // rep
        scores = np.einsum("ik,jk->ij", q[:, h, :].astype(np.float64), k[:, kh, :].astype(np.float64)) * scale
        mask = np.triu(np.ones((M, M), dtype=bool), k=1)
        scores = np.where(mask, -1e30, scores)
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        out[:, h, :] = np.einsum("ij,jk->ik", probs, v[:, kh, :].astype(np.float64)).astype(np.float32)
    out = out.reshape(M, n_heads * head_dim)

    gate_attn = xn @ weights["attn_gate"].T
    out = out * (1.0 / (1.0 + np.exp(-gate_attn.astype(np.float64)))).astype(np.float32)
    o = out @ weights["o"].T
    x = x + _rmsnorm_ref(o, norms["post_attn"], post_norm_eps)

    xn2 = _rmsnorm_ref(x, norms["pre_ffn"], rms_eps)
    g = xn2 @ weights["mlp_gate"].T
    u = xn2 @ weights["mlp_up"].T
    silu_g = (g.astype(np.float64) / (1.0 + np.exp(-g.astype(np.float64)))).astype(np.float32)
    h_ffn = silu_g * u
    d = h_ffn @ weights["mlp_down"].T
    x = x + _rmsnorm_ref(d, norms["post_ffn"], post_norm_eps)
    return x


def verify_hex2_file(path: str | Path) -> None:
    """Validate .hex2 v3 header, ext_hdr, segment alignment, manifest opcodes, and file size."""
    p = Path(os.path.expanduser(str(path)))
    fsize = p.stat().st_size
    with open(p, "rb") as f:
        hdr_b = f.read(168)
        vals = struct.unpack("<10I2f8Q4IQIiiiI3I", hdr_b)
        (
            magic, ver, n_layers, dim, ffn_dim, n_heads, n_kv_heads, head_dim,
            vocab_size, max_seq, rms_eps, rope_theta,
            manifest_off, manifest_bytes, sram_off, sram_bytes,
            tiles_off, tiles_bytes, vocab_off, vocab_bytes,
            n_inst, rope_dim, rope_off, vsc_off,
            vemb_off, vocab_rows, bos_id, eos_id, eot_id, max_k, pf_n, rflags, ext_off,
        ) = vals
        assert magic == HEX2_MAGIC and ver == HEX2_VERSION
        assert ext_off == HEX2_EXT_OFF_STD
        assert sram_off % HEX2_SEG_ALIGN == 0
        assert tiles_off % HEX2_SEG_ALIGN == 0
        assert vocab_off % HEX2_SEG_ALIGN == 0
        assert vocab_off + vocab_bytes == fsize
        assert manifest_bytes == n_inst * 40
        assert n_inst == n_layers * 15 + 2
        if sram_bytes > 1536 * 1024:
            assert (rflags & HEX2_HDR_SRAM_STREAM) != 0

        f.seek(ext_off)
        ext_vals = struct.unpack("<16If5I3f7I", f.read(128))
        emagic, esize = ext_vals[0], ext_vals[1]
        swa, post_eps, out_mul, softcap = ext_vals[21], ext_vals[22], ext_vals[23], ext_vals[24]
        assert emagic == HEX2_EXT_MAGIC and esize == 128

        f.seek(manifest_off)
        mb = f.read(manifest_bytes)
        op_counts: dict[int, int] = {}
        max_tile_end = 0
        for i in range(n_inst):
            op, layer, fmt, flags, n, k, w_off, tb, aux0, aux1, arena = struct.unpack_from("<4H2IQ4I", mb, i * 40)
            op_counts[op] = op_counts.get(op, 0) + 1
            assert arena == 0
            if op == OP_MATMUL:
                assert fmt == HEX2_W4G32_Q4_0
                max_tile_end = max(max_tile_end, w_off + (n // HEX2_TILE_ROWS) * tb)
        assert max_tile_end == tiles_bytes
        assert struct.unpack_from("<H", mb, (n_inst - 1) * 40)[0] == OP_HALT

        # Spot-check RMS-normalized FP16 token embeddings (non-zero sample rows should have unit RMS)
        sample_ids = [tid for tid in (0, 1, 2, bos_id) if 0 <= tid < vocab_size]
        emb_rms_vals = []
        for tid in sample_ids:
            f.seek(vocab_off + vemb_off + tid * dim * 2)
            row = np.frombuffer(f.read(dim * 2), dtype="<f2").astype(np.float64)
            rms = float(np.sqrt(np.mean(row * row)))
            if rms > 1e-3:
                assert 0.95 <= rms <= 1.05, f"Embedding row {tid} RMS={rms:.4f} (expected ~1.0)"
                emb_rms_vals.append(rms)

    print(
        f"[verify] OK: {p} ({fsize / 2**30:.3f} GiB) | {n_layers}L D={dim} FFN={ffn_dim} "
        f"H={n_heads}/{n_kv_heads} hd={head_dim} V={vocab_size} | ext(swa={swa}, "
        f"post_eps={post_eps:g}, out_mul={out_mul:g}, softcap={softcap:g}) | "
        f"rflags=0x{rflags:x} | insts={n_inst} {op_counts} | emb_rms={emb_rms_vals[0]:.4f}"
    )


def run_self_test(model_dir: str | Path | None = None) -> None:
    print("[self-test] 1. Bit-for-bit HEX2_W4G32_Q4_0 packer check vs tools/hex2_compile.py ...")
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import hex2_compile as h2c

    rng = np.random.default_rng(42)
    N, K = 64, 256
    W = rng.standard_normal((N, K)).astype(np.float32) * 0.05
    W[0, :32] = 0.0  # all-zero block edge case
    c, d_f16 = quantize_f32_q4_0(W)
    ours_full = pack_q4_0_tiles_from_codes(c, d_f16)
    ours_chunked = (
        pack_q4_0_tiles_from_codes(c[:32], d_f16[:32])
        + pack_q4_0_tiles_from_codes(c[32:], d_f16[32:])
    )
    assert ours_full == ours_chunked, "Chunked Q4_0 packing diverged from full packing!"

    # Build reference packed bytes using hex2_compile.py primitives directly
    T, S = N // 32, K // 64
    cv_ref = h2c._code_vectors(c, N, K)
    codes_ref = h2c._pack4(cv_ref).reshape(T, S, -1)
    d_ref = h2c._u8(h2c._per_tile(d_f16.view("<u2"), N)).reshape(T, S, 128)
    sb_ref = np.concatenate(
        [np.ascontiguousarray(x).reshape(T, S, -1).view(np.uint8) for x in (codes_ref, d_ref)],
        axis=2,
    ).tobytes()
    assert ours_full == sb_ref, "Q4_0 tile layout differs from hex2_compile.py!"

    W_rec = unpack_q4_0_tiles(ours_full, N, K)
    W_exact = (d_f16.astype(np.float32)[..., None] * (c.reshape(N, K // 32, 32).astype(np.float32) - 8.0)).reshape(N, K)
    unpack_diff = float(np.max(np.abs(W_rec - W_exact)))
    cos, sqnr = _cos_sqnr(W, W_rec)
    assert unpack_diff == 0.0, f"Unpack diff {unpack_diff} != 0"
    assert cos > 0.996, f"Q4_0 cosine too low: {cos}"
    print(f"  PASS: 0 byte diff vs hex2_compile.py | unpack_diff={unpack_diff:.2e} | cos={cos:.6f} | SQNR={sqnr:.2f} dB")

    print("[self-test] 2. Streaming SME INT8 LM-head packer check vs tools/hex2_compile.py ...")
    V_test, V_rows, K_test = 96, 128, 256
    W_lm = rng.standard_normal((V_test, K_test)).astype(np.float32) * 0.03
    out_mul = 0.19611613513818404
    ref_b, ref_sc_b = h2c.pack_sme_i8(W_lm, V_rows)
    ref_sc = np.frombuffer(ref_sc_b, dtype="<f4") * out_mul

    stream_chunks = []
    stream_sc = np.zeros(V_rows, dtype="<f4")
    for r0 in range(0, V_test, 32):
        m = min(32, V_test - r0)
        b_c, sc_c = pack_sme_i8_chunk(W_lm[r0:r0 + m].tobytes(), "F32", m, K_test, out_mul)
        stream_chunks.append(b_c)
        stream_sc[r0:r0 + m] = sc_c
    stream_chunks.append(b"\x00" * ((V_rows - V_test) * K_test))
    got_b = b"".join(stream_chunks)
    assert got_b == ref_b, "Streaming SME INT8 bytes differ from hex2_compile.pack_sme_i8!"
    sc_diff = float(np.max(np.abs(stream_sc - ref_sc.astype(np.float32))))
    assert sc_diff <= 1e-7, f"Scale diff too large: {sc_diff}"
    print(f"  PASS: 0 byte diff vs pack_sme_i8 | scale max_diff={sc_diff:.2e}")

    if model_dir is not None:
        mdir = Path(os.path.expanduser(str(model_dir)))
        print(f"[self-test] 3. Layer 0 FP32 vs Q4_0 forward-pass check on {mdir.name} ...")
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        tc = cfg.get("text_config", cfg)
        dim = int(tc["hidden_size"])
        n_heads = int(tc["num_attention_heads"])
        n_kv_heads = int(tc["num_key_value_heads"])
        head_dim = int(tc["head_dim"])
        rms_eps = float(tc.get("rms_norm_eps", 1e-5))
        post_norm_eps = float(tc.get("post_norm_eps", 1e-8))
        qk_scale = float(tc.get("qk_scale_factor", 1.0))
        rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", 500000.0))
        inv_freq = (1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))).astype(np.float32)

        with StreamingSafetensors(mdir) as st:
            prefix = "model.language_model." if "model.language_model.norm.weight" in st else "model."
            p0 = f"{prefix}layers.0."
            # Read 4 real token embeddings (unit-RMS normalized as in NormedEmbedding)
            emb_raw, emb_dt = st.read_rows_raw(f"{prefix}embed_tokens.weight", 0, 4)
            x0 = rmsnorm_rows_unit(raw_to_f32(emb_raw, emb_dt, 4, dim), rms_eps)
            norms = {
                "input": (1.0 + st.read_f32(p0 + "input_layernorm.weight").astype(np.float64)).astype(np.float32),
                "post_attn": (1.0 + st.read_f32(p0 + "post_attention_layernorm.weight").astype(np.float64)).astype(np.float32),
                "pre_ffn": (1.0 + st.read_f32(p0 + "pre_feedforward_layernorm.weight").astype(np.float64)).astype(np.float32),
                "post_ffn": (1.0 + st.read_f32(p0 + "post_feedforward_layernorm.weight").astype(np.float64)).astype(np.float32),
            }
            proj_map = {
                "q": p0 + "self_attn.q_proj.weight",
                "k": p0 + "self_attn.k_proj.weight",
                "v": p0 + "self_attn.v_proj.weight",
                "attn_gate": p0 + "self_attn.gate_proj.weight",
                "o": p0 + "self_attn.o_proj.weight",
                "mlp_gate": p0 + "mlp.gate_proj.weight",
                "mlp_up": p0 + "mlp.up_proj.weight",
                "mlp_down": p0 + "mlp.down_proj.weight",
            }
            w_fp32: dict[str, np.ndarray] = {}
            w_q4: dict[str, np.ndarray] = {}
            for short, tname in proj_map.items():
                N_w, K_w = st.shape(tname)
                w = st.read_f32(tname)
                c_w, d_w = quantize_f32_q4_0(w)
                packed_w = pack_q4_0_tiles_from_codes(c_w, d_w)
                w_rec = unpack_q4_0_tiles(packed_w, N_w, K_w)
                wcos, wsqnr = _cos_sqnr(w, w_rec)
                print(f"    {short:10s} [{N_w:5d}x{K_w:5d}]: cos={wcos:.6f} SQNR={wsqnr:.2f} dB")
                assert wcos > 0.995, f"{short} Q4_0 cosine too low: {wcos}"
                w_fp32[short] = w
                w_q4[short] = w_rec

        use_rope = tc.get("layer_types", ["sliding_attention"])[0] == "sliding_attention"
        y_fp32 = _layer0_forward_ref(
            x0, w_fp32, norms, n_heads, n_kv_heads, head_dim,
            rms_eps, post_norm_eps, qk_scale, inv_freq, use_rope,
        )
        y_q4 = _layer0_forward_ref(
            x0, w_q4, norms, n_heads, n_kv_heads, head_dim,
            rms_eps, post_norm_eps, qk_scale, inv_freq, use_rope,
        )
        l0_cos, l0_sqnr = _cos_sqnr(y_fp32, y_q4)
        print(f"  PASS: Layer 0 end-to-end FP32 vs Q4_0: cos={l0_cos:.6f} | SQNR={l0_sqnr:.2f} dB")
        assert l0_cos > 0.99, f"Layer 0 cosine {l0_cos} <= 0.99"


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming BF16/FP16/FP32 safetensors -> .hex2 v3 compiler")
    ap.add_argument("model_dir", nargs="?", help="Path to safetensors model directory (with config.json)")
    ap.add_argument("-o", "--out", dest="out_path", help="Output .hex2 file path")
    ap.add_argument("--layers", type=int, default=0, help="Keep only the first N layers (0 = all)")
    ap.add_argument("--max-seq", type=int, default=4096, help="Default max_seq stored in header (default 4096)")
    ap.add_argument("--workers", type=int, default=4, help="Quantizer worker threads (default 4)")
    ap.add_argument("--chunk-rows", type=int, default=256, help="Streaming chunk rows (multiple of 32, default 256)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit & Layer 0 accuracy self-test")
    ap.add_argument("--verify", metavar="HEX2_PATH", help="Verify an existing compiled .hex2 file")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.model_dir)
        return
    if args.verify:
        verify_hex2_file(args.verify)
        return
    if not args.model_dir or not args.out_path:
        ap.error("model_dir and -o/--out are required (or pass --self-test / --verify)")

    compile_safetensors(
        model_dir=args.model_dir,
        out_path=args.out_path,
        layers_limit=args.layers,
        max_seq=args.max_seq,
        workers=args.workers,
        chunk_rows=args.chunk_rows,
    )
    verify_hex2_file(args.out_path)


if __name__ == "__main__":
    main()
