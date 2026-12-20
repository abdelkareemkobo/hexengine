#!/usr/bin/env python3
"""
HexEngine v2 - GGUF -> .hex2 compiler (llama / qwen2 / qwen3 dense models).

Matmul weights keep the GGUF quantization grid byte-exactly: integer codes and scale factors are
copied out of the GGUF blocks and rearranged into 32-row HVX tiles (see include/hex2_format.h):
  Q4_0 -> W4G32_Q4_0, Q4_1 -> W4G32_Q4_1, Q4_K -> W4G32_Q4_K, Q6_K -> W6G16_Q6_K, Q8_0 -> W8G32_Q8_0.
Model structure (QKV bias, q/k norm, RoPE style/frequencies, tied output) comes from GGUF metadata and
tensor presence and is encoded as VM instructions + flags; the DSP runtime has no model branches.
SEG_VOCAB keeps the host LM head as per-row INT8 (from the dequantized output / tied embedding matrix)
and the token embeddings as FP16.

Usage: uv run --with numpy python tools/hex2_compile.py --in model.gguf --out model.hex2 [--layers N]
(--layers keeps only the first N blocks: a structurally complete small build for testing models whose
full weights do not fit the DSP address space.)
"""
import argparse
import os
import struct
import time

import numpy as np

HEX2_MAGIC = 0x32584548
HEX2_VERSION = 3
SEG_ALIGN = 2 * 1024 * 1024
MAX_SEQ = 1024
TILE_ROWS = 32

OP_HALT, OP_RMSNORM, OP_MATMUL, OP_ATTENTION, OP_SWIGLU = 0, 1, 2, 3, 4
SLOT_X, SLOT_XNORM, SLOT_Q, SLOT_K, SLOT_V, SLOT_OUT = 0, 1, 2, 3, 4, 5
MM_ADD_TO_DST, MM_BIAS = 1 << 8, 1 << 9
ATT_NEOX, ATT_QK_NORM = 1 << 0, 1 << 1

# GGUF type -> (hex2 format id, superblock k, superblock bytes per 32-row tile)
GGML_Q4_0, GGML_Q4_1, GGML_Q8_0, GGML_Q4_K, GGML_Q6_K = 2, 3, 8, 12, 14
FORMATS = {
    GGML_Q4_0: (1, 64, 2 * 512 + 128),
    GGML_Q4_1: (2, 64, 2 * 512 + 256),
    GGML_Q4_K: (3, 256, 8 * 512 + 128 + 256 + 256),
    GGML_Q6_K: (4, 256, 8 * 768 + 128 + 512),
    GGML_Q8_0: (5, 64, 2 * 1024 + 128),
}
BLOCK = {0: (1, 4), 1: (1, 2), GGML_Q4_0: (32, 18), GGML_Q4_1: (32, 20), GGML_Q8_0: (32, 34),
         GGML_Q4_K: (256, 144), GGML_Q6_K: (256, 210)}
ROPE_NEOX_ARCHS = {"qwen2", "qwen3"}  # llama.cpp llama_model_rope_type(): NEOX for these, NORM for llama


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _rd(f, fmt):
    s = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(s))


def _str(f):
    (n,) = _rd(f, "Q")
    return f.read(n).decode("utf-8", "replace")


_SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _val(f, t):
    if t in _SC:
        return _rd(f, _SC[t])[0]
    if t == 8:
        return _str(f)
    if t == 9:
        (et,) = _rd(f, "I")
        (n,) = _rd(f, "Q")
        if et == 8:
            return [_str(f) for _ in range(n)]
        if et in _SC:
            return np.frombuffer(f.read(n * struct.calcsize(_SC[et])), dtype="<" + _SC[et]).tolist()
        return [_val(f, et) for _ in range(n)]
    raise ValueError(f"Unsupported GGUF metadata type {t}")


class GGUFReader:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("Not a valid GGUF file")
            _, nt, nkv = _rd(f, "IQQ")
            self.kv = {}
            for _ in range(nkv):
                k = _str(f)
                (t,) = _rd(f, "I")
                self.kv[k] = _val(f, t)
            self.t = {}
            for _ in range(nt):
                name = _str(f)
                (nd,) = _rd(f, "I")
                dims = _rd(f, "Q" * nd)
                typ, off = _rd(f, "IQ")
                self.t[name] = (dims, typ, off)
            al = self.kv.get("general.alignment", 32)
            self.base = align_up(f.tell(), al)
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def shape(self, name):
        dims = self.t[name][0]
        ncol = dims[0]
        nrow = int(np.prod(dims[1:])) if len(dims) > 1 else 1
        return nrow, ncol

    def blocks(self, name):
        """Raw blocks [nrow, nblk, block_bytes] (uint8)."""
        dims, typ, off = self.t[name]
        nrow, ncol = self.shape(name)
        bk, bb = BLOCK[typ]
        nblk = ncol // bk
        raw = self.mm[self.base + off: self.base + off + nrow * nblk * bb]
        return np.asarray(raw).reshape(nrow, nblk, bb), typ

    def codes(self, name):
        """Integer view of a quantized tensor: (typ, codes u8 [N, K] in natural k order, params dict)."""
        b, typ = self.blocks(name)
        N, nb, _ = b.shape
        f16 = lambda x: np.ascontiguousarray(x).view("<u2")[..., 0]  # raw half bits
        if typ in (GGML_Q4_0, GGML_Q4_1):
            o = 2 if typ == GGML_Q4_0 else 4
            qs = b[:, :, o:o + 16]
            c = np.concatenate([qs & 0x0F, qs >> 4], axis=2).reshape(N, nb * 32)
            p = {"d": f16(b[:, :, 0:2])}
            if typ == GGML_Q4_1:
                p["m"] = f16(b[:, :, 2:4])
            return typ, c, p
        if typ == GGML_Q8_0:
            c = (b[:, :, 2:34].view(np.int8).astype(np.int16) + 128).astype(np.uint8).reshape(N, nb * 32)
            return typ, c, {"d": f16(b[:, :, 0:2])}
        if typ == GGML_Q4_K:
            sc12 = b[:, :, 4:16].astype(np.uint8)
            sc = np.empty((N, nb, 8), np.uint8)
            mn = np.empty((N, nb, 8), np.uint8)
            for j in range(4):  # llama.cpp get_scale_min_k4
                sc[:, :, j] = sc12[:, :, j] & 63
                mn[:, :, j] = sc12[:, :, j + 4] & 63
            for j in range(4, 8):
                sc[:, :, j] = (sc12[:, :, j + 4] & 0x0F) | ((sc12[:, :, j - 4] >> 6) << 4)
                mn[:, :, j] = (sc12[:, :, j + 4] >> 4) | ((sc12[:, :, j] >> 6) << 4)
            qs = b[:, :, 16:144].reshape(N, nb, 4, 32)
            c = np.stack([qs & 0x0F, qs >> 4], axis=3).reshape(N, nb * 256)  # group 2j = low, 2j+1 = high nibbles
            return typ, c, {"d": f16(b[:, :, 0:2]), "dmin": f16(b[:, :, 2:4]), "sc": sc, "m": mn}
        if typ == GGML_Q6_K:
            ql = b[:, :, 0:128].reshape(N, nb, 2, 64)
            qh = b[:, :, 128:192].reshape(N, nb, 2, 32)
            L0, L1 = ql[..., :32], ql[..., 32:]
            q1 = (L0 & 15) | (((qh >> 0) & 3) << 4)
            q2 = (L1 & 15) | (((qh >> 2) & 3) << 4)
            q3 = (L0 >> 4) | (((qh >> 4) & 3) << 4)
            q4 = (L1 >> 4) | (((qh >> 6) & 3) << 4)
            c = np.stack([q1, q2, q3, q4], axis=3).reshape(N, nb * 256)  # k = 128h + 32s + l
            sc = b[:, :, 192:208].view(np.int8)
            return typ, c, {"d": f16(b[:, :, 208:210]), "sc": np.ascontiguousarray(sc)}
        raise ValueError(f"{name}: unsupported tensor type {typ}")

    def load_f32(self, name: str) -> np.ndarray:
        dims, typ, off = self.t[name]
        nrow, ncol = self.shape(name)
        if typ in (0, 1):
            bb = 4 if typ == 0 else 2
            raw = np.asarray(self.mm[self.base + off: self.base + off + nrow * ncol * bb])
            return raw.view("<f4" if typ == 0 else "<f2").astype(np.float32).reshape(nrow, ncol)
        typ, c, p = self.codes(name)
        h = lambda x: x.view(np.float16).astype(np.float32)
        q = c.astype(np.float32)
        if typ in (GGML_Q4_0, GGML_Q4_1, GGML_Q8_0):
            q = q.reshape(nrow, -1, 32)
            d = h(p["d"])[..., None]
            if typ == GGML_Q4_0:
                w = d * (q - 8.0)
            elif typ == GGML_Q8_0:
                w = d * (q - 128.0)
            else:
                w = d * q + h(p["m"])[..., None]
        elif typ == GGML_Q4_K:
            q = q.reshape(nrow, -1, 8, 32)
            w = (h(p["d"])[..., None] * p["sc"].astype(np.float32))[..., None] * q \
                - (h(p["dmin"])[..., None] * p["m"].astype(np.float32))[..., None]
        else:
            q = q.reshape(nrow, -1, 16, 16)
            w = (h(p["d"])[..., None] * p["sc"].astype(np.float32))[..., None] * (q - 32.0)
        return w.reshape(nrow, ncol).astype(np.float32)


# ---------------------------------------------------------------- tile packing

def _code_vectors(c, N, K):
    """[N, K] codes -> [T, G, 8, 128]: code vector e of group g holds row r, k = 32g + 4e + j at byte 4r + j."""
    return c.reshape(N // 32, 32, K // 32, 8, 4).transpose(0, 2, 3, 1, 4).reshape(N // 32, K // 32, 8, 128)


def _pack4(cv):
    return (cv[:, :, 0::2] | (cv[:, :, 1::2] << 4)).astype(np.uint8)  # [T, G, 4, 128]


def _per_tile(x, N):
    """[N, S, ...] per-row params -> [T, S, ..., 32] (rows innermost)."""
    x = x.reshape((N // 32, 32) + x.shape[1:])
    return np.moveaxis(x, 1, -1)


def _u8(x):
    return np.ascontiguousarray(x).view(np.uint8)


def pack_tiles(g: GGUFReader, name: str):
    """Returns (fmt, tile_bytes, bytes) for a [N, K] matmul weight in its exact grouped format."""
    N, K = g.shape(name)
    typ = g.t[name][1]
    if typ not in FORMATS:
        raise ValueError(f"{name}: GGUF type {typ} has no exact hex2 format")
    fmt, sbk, sbb = FORMATS[typ]
    assert N % TILE_ROWS == 0 and K % 128 == 0 and K % sbk == 0, (name, N, K)
    typ, c, p = g.codes(name)
    T, G, S = N // 32, K // 32, K // sbk
    cv = _code_vectors(c, N, K)
    if typ in (GGML_Q4_0, GGML_Q4_1, GGML_Q8_0):
        codes = (_pack4(cv) if typ != GGML_Q8_0 else cv).reshape(T, S, -1)  # 2 groups per SB
        parts = [codes, _u8(_per_tile(p["d"], N)).reshape(T, S, 128)]
        if typ == GGML_Q4_1:
            parts.append(_u8(_per_tile(p["m"], N)).reshape(T, S, 128))
    elif typ == GGML_Q4_K:
        codes = _pack4(cv).reshape(T, S, 8 * 512)
        dd = np.stack([_per_tile(p["d"], N), _per_tile(p["dmin"], N)], axis=2)  # [T, S, 2, 32]
        parts = [codes, _u8(dd).reshape(T, S, 128),
                 _per_tile(p["sc"], N).reshape(T, S, 256), _per_tile(p["m"], N).reshape(T, S, 256)]
    else:  # Q6_K
        lo = _pack4(cv & 0x0F)                                           # [T, G, 4, 128]
        hb = ((cv >> 4) & 3).reshape(T, G, 2, 4, 128)
        hv = (hb[:, :, :, 0] | (hb[:, :, :, 1] << 2) | (hb[:, :, :, 2] << 4) | (hb[:, :, :, 3] << 6)).astype(np.uint8)
        codes = np.concatenate([lo, hv], axis=2).reshape(T, S, 8 * 768)
        d = np.zeros((T, S, 64), np.uint16)
        d[:, :, :32] = _per_tile(p["d"], N)
        parts = [codes, _u8(d).reshape(T, S, 128), _u8(_per_tile(p["sc"], N)).reshape(T, S, 512)]
    sb = np.concatenate([np.ascontiguousarray(x).reshape(T, S, -1).view(np.uint8) for x in parts], axis=2)
    assert sb.shape[2] == sbb, (name, sb.shape, sbb)
    return fmt, S * sbb, np.ascontiguousarray(sb).tobytes()


def pack_sme_i8(W_f32: np.ndarray, rows: int):
    """Per-row symmetric INT8 LM head, rows padded with zeros to `rows`, SME layout [rows/16][K/4][16][4]."""
    N, K = W_f32.shape
    sc = np.maximum(np.max(np.abs(W_f32), axis=1), 1e-8) / 127.0
    q = np.clip(np.rint(W_f32 / sc[:, None]), -127, 127).astype(np.int8)
    q = np.pad(q, ((0, rows - N), (0, 0)))
    sc = np.pad(sc.astype(np.float32), (0, rows - N))
    packed = np.ascontiguousarray(q.reshape(rows // 16, 16, K // 4, 4).transpose(0, 2, 1, 3))
    return packed.tobytes(), sc.tobytes()


def rope_inv_freq(g: GGUFReader, arch: str, rope_dim: int) -> np.ndarray:
    """llama.cpp rope frequencies: theta_base^(-2i/n_dims) / freq_factors[i] * freq_scale."""
    theta = float(g.kv.get(f"{arch}.rope.freq_base", 10000.0))
    inv = theta ** (-np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim)
    if "rope_freqs.weight" in g.t:
        inv = inv / g.load_f32("rope_freqs.weight").ravel().astype(np.float64)
    stype = g.kv.get(f"{arch}.rope.scaling.type", "none")
    if stype == "linear":
        inv = inv / float(g.kv[f"{arch}.rope.scaling.factor"])
    elif stype not in ("none", ""):
        raise ValueError(f"rope scaling '{stype}' not supported")
    return inv.astype(np.float32)


# Used by hex2_ref_ppl.py ablations (not part of the .hex2 format)
def fwht128_rows(W: np.ndarray) -> np.ndarray:
    """Orthonormal block-128 Fast Walsh-Hadamard Transform along last axis (H^T H = I)."""
    N, K = W.shape
    x = W.reshape(N, K // 128, 128).astype(np.float32, copy=True)
    h = 1
    while h < 128:
        x = x.reshape(N, K // 128, 128 // (2 * h), 2, h)
        a = x[..., 0, :].copy()
        b = x[..., 1, :]
        x[..., 0, :] = a + b
        x[..., 1, :] = a - b
        x = x.reshape(N, K // 128, 128)
        h <<= 1
    x *= np.float32(1.0 / np.sqrt(128.0))
    return x.reshape(N, K)


def row4_quantize(W_f32: np.ndarray):
    """Per-row symmetric 4-bit codes and MSE-best scales (hex2_ref_ppl.py 'row4' ablation)."""
    N = W_f32.shape[0]
    amax = np.max(np.abs(W_f32), axis=1)
    rms = np.sqrt(np.mean(W_f32 * W_f32, axis=1))
    c_lo = np.where((rms > 0) & (amax > 4.5 * rms), 2.9 * rms, 0.58 * amax)
    cands = np.stack([amax, 0.85 * amax, 0.72 * amax, c_lo], axis=1) / 7.0
    best_d = cands[:, 0].copy()
    best_err = np.full(N, np.inf, dtype=np.float32)
    for ci in range(4):
        d = np.maximum(cands[:, ci], 1e-12)
        q = np.clip(np.rint(W_f32 / d[:, None]), -8.0, 7.0)
        err = np.sum((W_f32 - q * d[:, None]) ** 2, axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    q_i8 = np.clip(np.rint(W_f32 / best_d[:, None]), -8, 7).astype(np.int32)
    return q_i8, best_d


def build_llama3_rope_freq(head_dim: int, theta: float) -> bytes:
    """Llama-3 scaled RoPE frequencies (hex2_ref_ppl.py)."""
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    factor, low_f, high_f, old_ctx = 32.0, 1.0, 4.0, 8192.0
    wavelen = 2.0 * np.pi / inv_freq
    hi_w, lo_w = old_ctx / high_f, old_ctx / low_f
    scaled = np.empty_like(inv_freq)
    for i, wl in enumerate(wavelen):
        if wl < hi_w:
            scaled[i] = inv_freq[i]
        elif wl > lo_w:
            scaled[i] = inv_freq[i] / factor
        else:
            sm = (old_ctx / wl - low_f) / (high_f - low_f)
            scaled[i] = (1.0 - sm) * inv_freq[i] / factor + sm * inv_freq[i]
    return scaled.astype(np.float32).tobytes()


def pack_inst(op, layer=0, fmt=0, flags=0, n=0, k=0, w_off=0, tile_bytes=0, aux0=0, aux1=0) -> bytes:
    return struct.pack("<4H2IQ4I", op, layer, fmt, flags, n, k, w_off, tile_bytes, aux0, aux1, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--layers", type=int, default=0, help="keep only the first N blocks (testing)")
    args = ap.parse_args()

    t0 = time.time()
    g = GGUFReader(args.in_path)
    arch = g.kv["general.architecture"]
    if arch not in ("llama", "qwen2", "qwen3"):
        raise SystemExit(f"unsupported architecture {arch}")
    kv = lambda k, d=None: g.kv.get(f"{arch}.{k}", d)
    n_layers = int(kv("block_count"))
    if args.layers:
        n_layers = min(n_layers, args.layers)
    dim = int(kv("embedding_length"))
    ffn_dim = int(kv("feed_forward_length"))
    n_heads = int(kv("attention.head_count"))
    n_kv = int(kv("attention.head_count_kv"))
    hd = int(kv("attention.key_length", dim // n_heads))
    if int(kv("attention.value_length", hd)) != hd or hd not in (64, 128):
        raise SystemExit(f"head_dim {hd} not supported")
    rope_dim = int(kv("rope.dimension_count", hd))
    q_dim, kv_dim = n_heads * hd, n_kv * hd
    eps = float(kv("attention.layer_norm_rms_epsilon", 1e-5))
    theta = float(kv("rope.freq_base", 10000.0))
    neox = arch in ROPE_NEOX_ARCHS
    has_bias = "blk.0.attn_q.bias" in g.t
    has_qk_norm = "blk.0.attn_q_norm.weight" in g.t

    vocab_size, emb_dim = g.shape("token_embd.weight")
    assert emb_dim == dim
    tokens = g.kv.get("tokenizer.ggml.tokens", [])
    bos = int(g.kv.get("tokenizer.ggml.bos_token_id", -1))
    eos = int(g.kv.get("tokenizer.ggml.eos_token_id", -1))
    eot = int(g.kv.get("tokenizer.ggml.eot_token_id", -1))
    if eot < 0 or eot == eos:
        eot = -1
        for s in ("<|end_of_text|>", "<|endoftext|>", "<|eot_id|>", "<|im_end|>"):
            if s in tokens and tokens.index(s) != eos:
                eot = tokens.index(s)
                break
    print(f"[hex2_compile] {arch} {n_layers}L D={dim} FFN={ffn_dim} H={n_heads}/{n_kv} hd={hd} rope={rope_dim}"
          f"{' neox' if neox else ''} theta={theta:g} bias={has_bias} qk_norm={has_qk_norm} V={vocab_size}"
          f" tied={'output.weight' not in g.t} bos={bos} eos={eos} eot={eot}")

    # SEG_SRAM: FP32 gammas, biases, q/k norm gammas, RoPE inv_freq (each 128-B aligned)
    sram = bytearray()

    def sram_add(arr) -> int:
        off = align_up(len(sram), 128)
        sram.extend(b"\x00" * (off - len(sram)))
        sram.extend(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        return off

    # SEG_TILES plan: every matmul weight gets a 1 KiB aligned tile stream
    tiles_plan = []
    tiles_size = 0

    def plan(name):
        nonlocal tiles_size
        N, K = g.shape(name)
        typ = g.t[name][1]
        if typ not in FORMATS:
            raise SystemExit(f"{name}: GGUF type {typ} has no exact hex2 format")
        fmt, sbk, sbb = FORMATS[typ]
        off = align_up(tiles_size, 1024)
        tb = (K // sbk) * sbb
        tiles_size = off + (N // TILE_ROWS) * tb
        tiles_plan.append((name, off))
        return fmt, N, K, off, tb

    insts = []
    max_k = 0

    def matmul(layer, name, src, dst, add=False, bias=None):
        nonlocal max_k
        fmt, N, K, off, tb = plan(name)
        max_k = max(max_k, K)
        flags = src | (dst << 4) | (MM_ADD_TO_DST if add else 0)
        aux0 = 0
        if bias is not None:
            flags |= MM_BIAS
            aux0 = sram_add(g.load_f32(bias).ravel())
        insts.append(pack_inst(OP_MATMUL, layer, fmt, flags, N, K, off, tb, aux0))

    att_flags = (ATT_NEOX if neox else 0) | (ATT_QK_NORM if has_qk_norm else 0)
    for l in range(n_layers):
        p = f"blk.{l}."
        insts.append(pack_inst(OP_RMSNORM, l, aux0=sram_add(g.load_f32(p + "attn_norm.weight").ravel())))
        matmul(l, p + "attn_q.weight", SLOT_XNORM, SLOT_Q, bias=(p + "attn_q.bias") if has_bias else None)
        matmul(l, p + "attn_k.weight", SLOT_XNORM, SLOT_K, bias=(p + "attn_k.bias") if has_bias else None)
        matmul(l, p + "attn_v.weight", SLOT_XNORM, SLOT_V, bias=(p + "attn_v.bias") if has_bias else None)
        qn = sram_add(g.load_f32(p + "attn_q_norm.weight").ravel()) if has_qk_norm else 0
        kn = sram_add(g.load_f32(p + "attn_k_norm.weight").ravel()) if has_qk_norm else 0
        insts.append(pack_inst(OP_ATTENTION, l, flags=att_flags, n=q_dim, k=kv_dim, aux0=qn, aux1=kn))
        matmul(l, p + "attn_output.weight", SLOT_OUT, SLOT_X, add=True)
        insts.append(pack_inst(OP_RMSNORM, l, aux0=sram_add(g.load_f32(p + "ffn_norm.weight").ravel())))
        matmul(l, p + "ffn_gate.weight", SLOT_XNORM, SLOT_Q)
        matmul(l, p + "ffn_up.weight", SLOT_XNORM, SLOT_K)
        insts.append(pack_inst(OP_SWIGLU, l, n=ffn_dim, k=ffn_dim))
        matmul(l, p + "ffn_down.weight", SLOT_XNORM, SLOT_X, add=True)
    insts.append(pack_inst(OP_RMSNORM, n_layers, flags=1, aux0=sram_add(g.load_f32("output_norm.weight").ravel())))
    insts.append(pack_inst(OP_HALT))
    rope_off = sram_add(rope_inv_freq(g, arch, rope_dim))
    manifest = b"".join(insts)

    # SEG_VOCAB: [INT8 LM head (rows padded to 64) | FP32 row scales | FP16 token embeddings]
    vocab_rows = align_up(vocab_size, 64)
    emb = g.load_f32("token_embd.weight")
    out_w = g.load_f32("output.weight") if "output.weight" in g.t else emb
    lm_b, lm_sc = pack_sme_i8(out_w, vocab_rows)
    del out_w
    vocab_scales_off = align_up(len(lm_b), 128)
    vocab_emb_off = align_up(vocab_scales_off + len(lm_sc), 4096)
    emb_b = emb.astype(np.float16).tobytes()
    del emb
    vocab_bytes = vocab_emb_off + len(emb_b)

    manifest_off = 4096
    sram_off = align_up(manifest_off + len(manifest), SEG_ALIGN)
    tiles_off = align_up(sram_off + len(sram), SEG_ALIGN)
    vocab_off = align_up(tiles_off + tiles_size, SEG_ALIGN)

    hdr = struct.pack(
        "<10I2f8Q4IQIiiiI3I",
        HEX2_MAGIC, HEX2_VERSION, n_layers, dim, ffn_dim, n_heads, n_kv, hd, vocab_size, MAX_SEQ,
        eps, theta,
        manifest_off, len(manifest), sram_off, len(sram), tiles_off, tiles_size, vocab_off, vocab_bytes,
        len(insts), rope_dim, rope_off, vocab_scales_off,
        vocab_emb_off, vocab_rows, bos, eos, eot, max_k, 0, 0, 0,
    )
    assert len(hdr) == 168

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    fmt_bytes = {}
    with open(args.out_path, "wb") as f:
        f.write(hdr)
        f.seek(manifest_off)
        f.write(manifest)
        f.seek(sram_off)
        f.write(sram)
        for name, off in tiles_plan:
            fmt, tb, data = pack_tiles(g, name)
            fmt_bytes[fmt] = fmt_bytes.get(fmt, 0) + len(data)
            f.seek(tiles_off + off)
            f.write(data)
        f.seek(vocab_off)
        f.write(lm_b)
        f.seek(vocab_off + vocab_scales_off)
        f.write(lm_sc)
        f.seek(vocab_off + vocab_emb_off)
        f.write(emb_b)

    names = {1: "W4G32_Q4_0", 2: "W4G32_Q4_1", 3: "W4G32_Q4_K", 4: "W6G16_Q6_K", 5: "W8G32_Q8_0"}
    mix = ", ".join(f"{names[k]} {v / 2**20:.1f} MiB" for k, v in sorted(fmt_bytes.items()))
    print(f"[hex2_compile] Wrote {args.out_path} ({os.path.getsize(args.out_path) / 2**20:.1f} MiB) in "
          f"{time.time() - t0:.1f}s | SRAM {len(sram) / 1024:.1f} KiB | TILES {tiles_size / 2**20:.1f} MiB ({mix}) | "
          f"VOCAB {vocab_bytes / 2**20:.1f} MiB | {len(insts)} instructions, max_k={max_k}")


if __name__ == "__main__":
    main()
