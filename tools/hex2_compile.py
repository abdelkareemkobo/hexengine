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
HEX2_EXT_MAGIC = 0x33584548
HEX2_VERSION = 3
HEX2_EXT_OFF_STD = 192
HEX2_HDR_ASR = 1 << 2
HEX2_HDR_MOE = 1 << 4
HEX2_HDR_SRAM_STREAM = 1 << 5
SEG_ALIGN = 2 * 1024 * 1024
MAX_SEQ = 1024
TILE_ROWS = 32

OP_HALT, OP_RMSNORM, OP_MATMUL, OP_ATTENTION, OP_SWIGLU = 0, 1, 2, 3, 4
OP_ROUTER_TOPK, OP_EXPERT_FFN = 7, 8
OP_REL_POS_ATTN, OP_CONV_DW, OP_CROSS_ATTN = 9, 10, 11
SLOT_X, SLOT_XNORM, SLOT_Q, SLOT_K, SLOT_V, SLOT_OUT = 0, 1, 2, 3, 4, 5
SLOT_POS, SLOT_POS_P = 6, 7
NORM_INPLACE, NORM_LAYERNORM = 1 << 0, 1 << 1
MM_ADD_TO_DST, MM_BIAS, MM_HALF_RES = 1 << 8, 1 << 9, 1 << 10
ATT_NEOX, ATT_QK_NORM, ATT_NO_ROPE = 1 << 0, 1 << 1, 1 << 2
SWIGLU_SWIGLU, SWIGLU_SILU, SWIGLU_RELU, SWIGLU_GLU = 0, 1, 2, 3
CONV_SILU = 1 << 0
XATTN_WRITE_KV = 1 << 0
RTR_SIGMOID, RTR_RENORM, RTR_TOPK_FIRST = 1 << 4, 1 << 5, 1 << 6
ACT_SWIGLU, ACT_GEGLU, ACT_RELU = 0, 1, 2
W_FP32, W_FP16 = 6, 7

# GGUF type -> (hex2 format id, superblock k, superblock bytes per 32-row tile)
GGML_F32, GGML_F16 = 0, 1
GGML_Q4_0, GGML_Q4_1 = 2, 3
GGML_Q5_0, GGML_Q5_1 = 6, 7
GGML_Q8_0 = 8
GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K = 10, 11, 12, 13, 14
GGML_IQ4_NL, GGML_IQ4_XS = 20, 23
GGML_BF16 = 30

GGML_TYPE_NAMES = {
    GGML_F32: "F32",
    GGML_F16: "F16",
    GGML_Q4_0: "Q4_0",
    GGML_Q4_1: "Q4_1",
    GGML_Q5_0: "Q5_0",
    GGML_Q5_1: "Q5_1",
    GGML_Q8_0: "Q8_0",
    GGML_Q2_K: "Q2_K",
    GGML_Q3_K: "Q3_K",
    GGML_Q4_K: "Q4_K",
    GGML_Q5_K: "Q5_K",
    GGML_Q6_K: "Q6_K",
    GGML_IQ4_NL: "IQ4_NL",
    GGML_IQ4_XS: "IQ4_XS",
    GGML_BF16: "BF16",
}
HEX2_FMT_NAMES = {
    1: "W4G32_Q4_0",
    2: "W4G32_Q4_1",
    3: "W4G32_Q4_K",
    4: "W6G16_Q6_K",
    5: "W8G32_Q8_0",
    6: "W_FP32",
    7: "W_FP16",
}
FORMATS = {
    GGML_Q4_0: (1, 64, 2 * 512 + 128),
    GGML_Q4_1: (2, 64, 2 * 512 + 256),
    GGML_Q4_K: (3, 256, 8 * 512 + 128 + 256 + 256),
    GGML_Q6_K: (4, 256, 8 * 768 + 128 + 512),
    GGML_Q8_0: (5, 64, 2 * 1024 + 128),
}
UPNORM_FLOAT_TYPES = (GGML_F32, GGML_F16, GGML_BF16)
UPNORM_QUANT_TYPES = (GGML_Q5_0, GGML_Q5_1, GGML_Q5_K, GGML_Q3_K, GGML_Q2_K, GGML_IQ4_NL, GGML_IQ4_XS)
UPNORM_TYPES = set(UPNORM_FLOAT_TYPES) | set(UPNORM_QUANT_TYPES)
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
BLOCK = {
    GGML_F32: (1, 4),
    GGML_F16: (1, 2),
    GGML_BF16: (1, 2),
    GGML_Q4_0: (32, 18),
    GGML_Q4_1: (32, 20),
    GGML_Q5_0: (32, 22),
    GGML_Q5_1: (32, 24),
    GGML_Q8_0: (32, 34),
    GGML_Q2_K: (256, 84),
    GGML_Q3_K: (256, 110),
    GGML_Q4_K: (256, 144),
    GGML_Q5_K: (256, 176),
    GGML_Q6_K: (256, 210),
    GGML_IQ4_NL: (32, 18),
    GGML_IQ4_XS: (256, 136),
}
SUPPORTED_ARCHS = ("llama", "qwen2", "qwen3", "qwen3moe", "qwen2moe", "mixtral", "olmoe", "cohere_asr")
ROPE_NEOX_ARCHS = {"qwen2", "qwen3", "qwen2moe", "qwen3moe", "olmoe"}  # llama.cpp llama_model_rope_type()


def resolve_target_ggml_type(name: str, typ: int, K: int) -> int:
    """Return native GGML format for a matmul weight: identity for native types, up-normalized otherwise."""
    if typ in FORMATS:
        return typ
    if typ in UPNORM_FLOAT_TYPES:
        if K % 64 != 0:
            raise ValueError(f"{name}: K={K} must be a multiple of 64 for Q8_0 up-normalization")
        return GGML_Q8_0
    if typ in UPNORM_QUANT_TYPES:
        if K % 256 == 0:
            return GGML_Q6_K
        if K % 64 == 0:
            return GGML_Q8_0
        raise ValueError(f"{name}: K={K} must be a multiple of 64 for up-normalization")
    raise ValueError(f"{name}: GGUF type {typ} has no exact or up-normalized hex2 format")


def format_upnorm_summary(stats: dict[tuple[int, int], list[int]]) -> str:
    """Format one crisp summary line describing up-normalized tensors and MiB delta."""
    total_tensors = sum(v[0] for v in stats.values())
    total_orig = sum(v[1] for v in stats.values())
    total_norm = sum(v[2] for v in stats.values())
    parts = []
    for (src_typ, dst_typ), (cnt, _, _) in sorted(stats.items()):
        src_name = GGML_TYPE_NAMES.get(src_typ, f"T{src_typ}")
        dst_name = HEX2_FMT_NAMES[FORMATS[dst_typ][0]]
        parts.append(f"{src_name}->{dst_name} ({cnt})")
    orig_mib = total_orig / 2**20
    norm_mib = total_norm / 2**20
    delta_mib = norm_mib - orig_mib
    sign = "+" if delta_mib >= 0 else ""
    return (f"[hex2_compile] Up-normalized {total_tensors} tensors: {', '.join(parts)} | "
            f"{orig_mib:.2f} -> {norm_mib:.2f} MiB ({sign}{delta_mib:.2f} MiB)")


def _unpack_k4_scales_mins(sc12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """llama.cpp get_scale_min_k4 vectorized over [N, nb, 12] -> (sc [N, nb, 8], mn [N, nb, 8])."""
    N, nb, _ = sc12.shape
    sc = np.empty((N, nb, 8), np.uint8)
    mn = np.empty((N, nb, 8), np.uint8)
    for j in range(4):
        sc[:, :, j] = sc12[:, :, j] & 63
        mn[:, :, j] = sc12[:, :, j + 4] & 63
    for j in range(4, 8):
        sc[:, :, j] = (sc12[:, :, j + 4] & 0x0F) | ((sc12[:, :, j - 4] >> 6) << 4)
        mn[:, :, j] = (sc12[:, :, j + 4] >> 4) | ((sc12[:, :, j] >> 6) << 4)
    return sc, mn


def dequantize_ggml_blocks(b: np.ndarray, typ: int) -> np.ndarray:
    """Vectorized exact GGML dequantization for unsupported block quant formats [N, nb, bb] -> FP32 [N, K]."""
    N, nb, _ = b.shape
    f16_f32 = lambda x: np.ascontiguousarray(x).view("<f2")[..., 0].astype(np.float32)
    if typ == GGML_Q5_0:
        d = f16_f32(b[:, :, 0:2])
        qh = np.unpackbits(b[:, :, 2:6], axis=2, bitorder="little")
        qs = b[:, :, 6:22]
        ql = np.concatenate([qs & 0x0F, qs >> 4], axis=2)
        q = (ql | (qh << 4)).astype(np.float32) - 16.0
        return (d[..., None] * q).reshape(N, nb * 32)
    if typ == GGML_Q5_1:
        d = f16_f32(b[:, :, 0:2])
        m = f16_f32(b[:, :, 2:4])
        qh = np.unpackbits(b[:, :, 4:8], axis=2, bitorder="little")
        qs = b[:, :, 8:24]
        ql = np.concatenate([qs & 0x0F, qs >> 4], axis=2)
        q = (ql | (qh << 4)).astype(np.float32)
        return (d[..., None] * q + m[..., None]).reshape(N, nb * 32)
    if typ == GGML_Q5_K:
        d = f16_f32(b[:, :, 0:2])
        dmin = f16_f32(b[:, :, 2:4])
        sc, mn = _unpack_k4_scales_mins(b[:, :, 4:16].astype(np.uint8))
        qh = np.unpackbits(b[:, :, 16:48, None], axis=3, bitorder="little").swapaxes(2, 3)
        qs = b[:, :, 48:176].reshape(N, nb, 4, 32)
        ql = np.stack([qs & 0x0F, qs >> 4], axis=3).reshape(N, nb, 8, 32)
        q = (ql | (qh << 4)).astype(np.float32)
        w = (d[..., None] * sc.astype(np.float32))[..., None] * q \
            - (dmin[..., None] * mn.astype(np.float32))[..., None]
        return w.reshape(N, nb * 256)
    if typ == GGML_Q3_K:
        hm = np.unpackbits(b[:, :, 0:32, None], axis=3, bitorder="little").swapaxes(2, 3)
        qs = b[:, :, 32:96].reshape(N, nb, 2, 32)
        shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 1, 4, 1)
        q2 = ((qs[:, :, :, None, :] >> shifts) & 3).reshape(N, nb, 8, 32)
        q = ((q2 | (hm << 2)).astype(np.int16) - 4).reshape(N, nb, 16, 16).astype(np.float32)
        sc12 = b[:, :, 96:108]
        s0, s1, s2 = sc12[:, :, 0:4], sc12[:, :, 4:8], sc12[:, :, 8:12]
        sc = np.concatenate([
            (s0 & 0x0F) | (((s2 >> 0) & 3) << 4),
            (s1 & 0x0F) | (((s2 >> 2) & 3) << 4),
            (s0 >> 4) | (((s2 >> 4) & 3) << 4),
            (s1 >> 4) | (((s2 >> 6) & 3) << 4),
        ], axis=2).astype(np.int16) - 32
        d = f16_f32(b[:, :, 108:110])
        return ((d[..., None] * sc.astype(np.float32))[..., None] * q).reshape(N, nb * 256)
    if typ == GGML_Q2_K:
        scales = b[:, :, 0:16]
        sc = (scales & 0x0F).astype(np.float32)
        mn = (scales >> 4).astype(np.float32)
        qs = b[:, :, 16:80].reshape(N, nb, 2, 32)
        shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 1, 4, 1)
        q = ((qs[:, :, :, None, :] >> shifts) & 3).reshape(N, nb, 16, 16).astype(np.float32)
        d = f16_f32(b[:, :, 80:82])
        dmin = f16_f32(b[:, :, 82:84])
        w = (d[..., None] * sc)[..., None] * q - (dmin[..., None] * mn)[..., None]
        return w.reshape(N, nb * 256)
    if typ == GGML_IQ4_NL:
        d = f16_f32(b[:, :, 0:2])
        qs = b[:, :, 2:18]
        idx = np.concatenate([qs & 0x0F, qs >> 4], axis=2)
        return (d[..., None] * KVALUES_IQ4NL[idx]).reshape(N, nb * 32)
    if typ == GGML_IQ4_XS:
        d = f16_f32(b[:, :, 0:2])
        sh = np.ascontiguousarray(b[:, :, 2:4]).view("<u2")[..., 0]
        sl = b[:, :, 4:8]
        sl_u = np.stack([sl & 0x0F, sl >> 4], axis=3).reshape(N, nb, 8)
        sh_shifts = np.arange(0, 16, 2, dtype=np.uint16).reshape(1, 1, 8)
        sh_u = ((sh[..., None] >> sh_shifts) & 3).astype(np.uint8)
        ls = (sl_u | (sh_u << 4)).astype(np.int16) - 32
        dl = d[..., None] * ls.astype(np.float32)
        qs = b[:, :, 8:136].reshape(N, nb, 8, 16)
        idx = np.concatenate([qs & 0x0F, qs >> 4], axis=3)
        return (dl[..., None] * KVALUES_IQ4NL[idx]).reshape(N, nb * 256)
    raise ValueError(f"unsupported GGML block type {typ}")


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

    def blocks(self, name, row0: int = 0, nrows: int = -1):
        """Raw blocks [nrows, nblk, block_bytes] (uint8); optional row slice for 3D MoE tensors."""
        dims, typ, off = self.t[name]
        tot_rows, ncol = self.shape(name)
        if nrows < 0:
            nrows = tot_rows - row0
        bk, bb = BLOCK[typ]
        nblk = ncol // bk
        rb = nblk * bb
        start = self.base + off + row0 * rb
        raw = self.mm[start: start + nrows * rb]
        return np.asarray(raw).reshape(nrows, nblk, bb), typ

    def codes(self, name, row0: int = 0, nrows: int = -1):
        """Integer view of a quantized tensor: (typ, codes u8 [N, K] in natural k order, params dict)."""
        b, typ = self.blocks(name, row0, nrows)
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
            sc, mn = _unpack_k4_scales_mins(b[:, :, 4:16].astype(np.uint8))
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

    def load_f32(self, name: str, row0: int = 0, nrows: int = -1) -> np.ndarray:
        dims, typ, off = self.t[name]
        tot_rows, ncol = self.shape(name)
        nrow = (tot_rows - row0) if nrows < 0 else nrows
        if typ in (GGML_F32, GGML_F16, GGML_BF16):
            bb = 4 if typ == GGML_F32 else 2
            start = self.base + off + row0 * ncol * bb
            raw = np.asarray(self.mm[start: start + nrow * ncol * bb])
            if typ == GGML_BF16:
                u16 = np.ascontiguousarray(raw).view("<u2")
                return (u16.astype(np.uint32) << 16).view("<f4").reshape(nrow, ncol)
            return np.ascontiguousarray(raw).view("<f4" if typ == GGML_F32 else "<f2").astype(np.float32).reshape(nrow, ncol)
        if typ in UPNORM_QUANT_TYPES:
            b, _ = self.blocks(name, row0, nrow)
            return dequantize_ggml_blocks(b, typ)
        typ, c, p = self.codes(name, row0, nrow)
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


def pack_tiles(g: GGUFReader, name: str, row0: int = 0, nrows: int = -1):
    """Returns (fmt, tile_bytes, bytes) for a [N, K] matmul weight (or row slice).
    Native formats are packed byte-exactly without requantization; unsupported types are up-normalized."""
    tot_N, K = g.shape(name)
    N = (tot_N - row0) if nrows < 0 else nrows
    typ = g.t[name][1]
    if typ not in FORMATS:
        target = resolve_target_ggml_type(name, typ, K)
        W = g.load_f32(name, row0, N)
        if target == GGML_Q6_K:
            return pack_f32_as_q6_k_tiles(W)
        return pack_f32_as_q8_0_tiles(W)
    fmt, sbk, sbb = FORMATS[typ]
    assert N % TILE_ROWS == 0 and K % 128 == 0 and K % sbk == 0, (name, N, K)
    typ, c, p = g.codes(name, row0, N)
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


def pack_f32_as_q8_0_tiles(W: np.ndarray):
    """Symmetric per-32 Q8_0 tile packing for FP32/FP16/BF16 (or K%256!=0 up-norm) -> W8G32_Q8_0."""
    N, K = W.shape
    assert N % TILE_ROWS == 0 and K % 64 == 0, (N, K)
    G = K // 32
    w_g = W.astype(np.float32, copy=False).reshape(N, G, 32)
    amax = np.max(np.abs(w_g), axis=2)
    min_sub = np.float32(np.finfo(np.float16).smallest_subnormal)
    d_raw = np.where(amax > 0.0, np.maximum(amax / 127.0, min_sub), 0.0)
    d_f16 = np.minimum(d_raw, np.float32(65504.0)).astype(np.float16)
    d_eff = d_f16.astype(np.float32)
    inv = np.divide(1.0, d_eff, out=np.zeros_like(d_eff), where=d_eff > 0.0)
    q = np.clip(np.rint(w_g * inv[..., None]), -127, 127).astype(np.int16)
    c = (q + 128).astype(np.uint8).reshape(N, K)
    T, S = N // 32, K // 64
    cv = _code_vectors(c, N, K).reshape(T, S, -1)
    d_u16 = d_f16.view(np.uint16)
    parts = [cv, _u8(_per_tile(d_u16, N)).reshape(T, S, 128)]
    sb = np.concatenate([np.ascontiguousarray(x).reshape(T, S, -1).view(np.uint8) for x in parts], axis=2)
    sbb = 2 * 1024 + 128
    assert sb.shape[2] == sbb, (sb.shape, sbb)
    return 5, S * sbb, np.ascontiguousarray(sb).tobytes()


def pack_f32_as_q6_k_tiles(W: np.ndarray):
    """Per-16 symmetric Q6_K tile packing for up-normalized quantized weights -> W6G16_Q6_K."""
    N, K = W.shape
    assert N % TILE_ROWS == 0 and K % 256 == 0, (N, K)
    T, G, S = N // 32, K // 32, K // 256
    w_sb = W.astype(np.float32, copy=False).reshape(N, S, 16, 16)
    w_max = np.maximum(np.max(w_sb, axis=3), 0.0)
    w_min = np.maximum(-np.min(w_sb, axis=3), 0.0)
    s_ideal = np.maximum(w_max / 31.0, w_min / 32.0)  # [N, S, 16]
    max_s = np.max(s_ideal, axis=2)                   # [N, S]
    min_sub = np.float32(np.finfo(np.float16).smallest_subnormal)
    d_raw = np.where(max_s > 0.0, np.maximum(max_s / 127.0, min_sub), 0.0)
    d_f16 = np.minimum(d_raw, np.float32(65504.0)).astype(np.float16)
    d_eff = d_f16.astype(np.float32)                  # [N, S]
    inv_d = np.divide(1.0, d_eff, out=np.zeros_like(d_eff), where=d_eff > 0.0)
    sc = np.clip(np.ceil(s_ideal * inv_d[..., None]), 0.0, 127.0).astype(np.int8)  # [N, S, 16]
    eff_s = d_eff[..., None] * sc.astype(np.float32)  # [N, S, 16]
    inv_s = np.divide(1.0, eff_s, out=np.zeros_like(eff_s), where=eff_s > 0.0)
    q_s = np.clip(np.rint(w_sb * inv_s[..., None]), -32, 31).astype(np.int16)
    c = (q_s + 32).astype(np.uint8).reshape(N, K)

    cv = _code_vectors(c, N, K)
    lo = _pack4(cv & 0x0F)
    hb = ((cv >> 4) & 3).reshape(T, G, 2, 4, 128)
    hv = (hb[:, :, :, 0] | (hb[:, :, :, 1] << 2) | (hb[:, :, :, 2] << 4) | (hb[:, :, :, 3] << 6)).astype(np.uint8)
    codes = np.concatenate([lo, hv], axis=2).reshape(T, S, 8 * 768)
    d_tile = np.zeros((T, S, 64), np.uint16)
    d_tile[:, :, :32] = _per_tile(d_f16.view(np.uint16), N)
    parts = [codes, _u8(d_tile).reshape(T, S, 128), _u8(_per_tile(sc, N)).reshape(T, S, 512)]
    sb = np.concatenate([np.ascontiguousarray(x).reshape(T, S, -1).view(np.uint8) for x in parts], axis=2)
    sbb = 8 * 768 + 128 + 512
    assert sb.shape[2] == sbb, (sb.shape, sbb)
    return 4, S * sbb, np.ascontiguousarray(sb).tobytes()


def compile_cohere_asr(g: GGUFReader, args, t0: float):
    """Compile Cohere Transcribe (cohere_asr) 48L Conformer + 8L Transformer decoder -> .hex2 v3."""
    enc_layers = int(g.kv["stt.cohere.encoder.n_layers"])
    if args.layers:
        enc_layers = min(enc_layers, args.layers)
    enc_dim = int(g.kv["stt.cohere.encoder.d_model"])
    enc_ffn_dim = int(g.kv["stt.cohere.encoder.d_ff"])
    enc_heads = int(g.kv["stt.cohere.encoder.n_heads"])
    enc_head_dim = enc_dim // enc_heads
    enc_conv_kernel = int(g.kv["stt.cohere.encoder.conv_kernel"])
    enc_max_seq = min(int(g.kv.get("stt.cohere.encoder.pos_emb_max_len", 1024)), 1024)
    enc_ln_eps = 1e-5

    dec_layers = int(g.kv["stt.cohere.decoder.n_layers"])
    dec_dim = int(g.kv["stt.cohere.decoder.hidden_size"])
    dec_ffn_dim = int(g.kv["stt.cohere.decoder.inner_size"])
    dec_heads = int(g.kv["stt.cohere.decoder.n_heads"])
    dec_head_dim = dec_dim // dec_heads
    dec_max_seq = int(g.kv.get("stt.cohere.decoder.max_seq_len", 1024))
    dec_act = str(g.kv.get("stt.cohere.decoder.activation", "relu")).lower()
    dec_sw_mode = SWIGLU_RELU if dec_act == "relu" else SWIGLU_SILU

    vocab_size, emb_dim = g.shape("dec.embed.token.weight")
    assert emb_dim == dec_dim, (emb_dim, dec_dim)
    bos = int(g.kv.get("stt.cohere.decoder_start_token_id", 13764))
    eos = int(g.kv.get("tokenizer.ggml.eos_token_id", 3))
    eot = -1

    print(f"[hex2_compile] cohere_asr ENC={enc_layers}L D={enc_dim} FF={enc_ffn_dim} H={enc_heads} hd={enc_head_dim} "
          f"k={enc_conv_kernel} | DEC={dec_layers}L D={dec_dim} FF={dec_ffn_dim} H={dec_heads} hd={dec_head_dim} "
          f"act={dec_act} V={vocab_size} bos={bos} eos={eos}")

    # Reserve [0..128) as zeros so offset 0 unambiguously means absent beta/bias
    sram = bytearray(128)

    def sram_add(arr) -> int:
        off = align_up(len(sram), 128)
        sram.extend(b"\x00" * (off - len(sram)))
        sram.extend(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        return off

    tiles_plan = []
    tiles_size = 0
    upnorm_stats: dict[tuple[int, int], list[int]] = {}

    def upnorm_record(src_typ: int, dst_typ: int, orig_b: int, norm_b: int):
        st = upnorm_stats.setdefault((src_typ, dst_typ), [0, 0, 0])
        st[0] += 1
        st[1] += orig_b
        st[2] += norm_b

    def plan_mat(name):
        nonlocal tiles_size
        dims, typ, _ = g.t[name]
        if typ in UPNORM_FLOAT_TYPES and len(dims) == 3 and dims[0] == 1:
            # FP16/FP32/BF16 conv pointwise weights: dims=(1, K, N) -> squeeze leading 1 -> (N, K), pack as Q8_0
            K, N = int(dims[1]), int(dims[2])
            try:
                target = resolve_target_ggml_type(name, typ, K)
            except ValueError as e:
                raise SystemExit(str(e)) from e
            fmt, sbk, sbb = FORMATS[target]
            off = align_up(tiles_size, 1024)
            tb = (K // sbk) * sbb
            nbytes = (N // TILE_ROWS) * tb
            tiles_size = off + nbytes
            bk, bb = BLOCK[typ]
            upnorm_record(typ, target, N * (K // bk) * bb, nbytes)
            tiles_plan.append(("float_q8", name, off, N, K))
            return fmt, N, K, off, tb
        N, K = g.shape(name)
        if typ in FORMATS:
            target = typ
        else:
            try:
                target = resolve_target_ggml_type(name, typ, K)
            except ValueError as e:
                raise SystemExit(str(e)) from e
        fmt, sbk, sbb = FORMATS[target]
        off = align_up(tiles_size, 1024)
        tb = (K // sbk) * sbb
        nbytes = (N // TILE_ROWS) * tb
        tiles_size = off + nbytes
        if target != typ:
            bk, bb = BLOCK[typ]
            upnorm_record(typ, target, N * (K // bk) * bb, nbytes)
        tiles_plan.append(("tiles", name, off, 0, N))
        return fmt, N, K, off, tb

    max_k = 0

    def emit_matmul(dst_insts, layer, name, src, dst, add=False, half_res=False, bias=None):
        nonlocal max_k
        fmt, N, K, off, tb = plan_mat(name)
        max_k = max(max_k, K)
        flags = src | (dst << 4) | (MM_ADD_TO_DST if add else 0) | (MM_HALF_RES if half_res else 0)
        aux0 = 0
        if bias is not None and bias in g.t:
            flags |= MM_BIAS
            aux0 = sram_add(g.load_f32(bias).ravel())
        dst_insts.append(pack_inst(OP_MATMUL, layer, fmt, flags, N, K, off, tb, aux0))

    def emit_ln(dst_insts, layer, w_name, b_name, dim_k, inplace=False):
        w_off = sram_add(g.load_f32(w_name).ravel())
        b_off = sram_add(g.load_f32(b_name).ravel()) if b_name in g.t else 0
        flags = NORM_LAYERNORM | (NORM_INPLACE if inplace else 0)
        dst_insts.append(pack_inst(OP_RMSNORM, layer, flags=flags, n=dim_k, k=dim_k, aux0=w_off, aux1=b_off))

    # 1. Main program: 8L Transformer Decoder
    dec_insts = []
    for l in range(dec_layers):
        p = f"dec.blocks.{l}."
        emit_ln(dec_insts, l, p + "norm_self.weight", p + "norm_self.bias", dec_dim)
        emit_matmul(dec_insts, l, p + "self_attn.q.weight", SLOT_XNORM, SLOT_Q, bias=p + "self_attn.q.bias")
        emit_matmul(dec_insts, l, p + "self_attn.k.weight", SLOT_XNORM, SLOT_K, bias=p + "self_attn.k.bias")
        emit_matmul(dec_insts, l, p + "self_attn.v.weight", SLOT_XNORM, SLOT_V, bias=p + "self_attn.v.bias")
        dec_insts.append(pack_inst(OP_ATTENTION, l, flags=ATT_NO_ROPE, n=dec_dim, k=dec_dim))
        emit_matmul(dec_insts, l, p + "self_attn.out.weight", SLOT_OUT, SLOT_X, add=True, bias=p + "self_attn.out.bias")

        emit_ln(dec_insts, l, p + "norm_cross.weight", p + "norm_cross.bias", dec_dim)
        emit_matmul(dec_insts, l, p + "cross_attn.q.weight", SLOT_XNORM, SLOT_Q, bias=p + "cross_attn.q.bias")
        dec_insts.append(pack_inst(OP_CROSS_ATTN, l, flags=0, n=dec_dim, k=dec_dim))
        emit_matmul(dec_insts, l, p + "cross_attn.out.weight", SLOT_OUT, SLOT_X, add=True, bias=p + "cross_attn.out.bias")

        emit_ln(dec_insts, l, p + "norm_ff.weight", p + "norm_ff.bias", dec_dim)
        emit_matmul(dec_insts, l, p + "ff.dense_in.weight", SLOT_XNORM, SLOT_Q, bias=p + "ff.dense_in.bias")
        dec_insts.append(pack_inst(OP_SWIGLU, l, flags=dec_sw_mode, n=dec_ffn_dim, k=dec_ffn_dim))
        emit_matmul(dec_insts, l, p + "ff.dense_out.weight", SLOT_XNORM, SLOT_X, add=True, bias=p + "ff.dense_out.bias")

    emit_ln(dec_insts, dec_layers, "dec.final_norm.weight", "dec.final_norm.bias", dec_dim, inplace=True)
    dec_insts.append(pack_inst(OP_HALT))

    # 2. Encoder program: 48L Conformer + enc_dec_proj + 8L cross_kv write
    enc_insts = []
    for l in range(enc_layers):
        p = f"enc.blocks.{l}."
        # Macaron FF1: x += 0.5 * linear2(SiLU(linear1(LN(x))))
        emit_ln(enc_insts, l, p + "norm_ff1.weight", p + "norm_ff1.bias", enc_dim)
        emit_matmul(enc_insts, l, p + "ff1.linear1.weight", SLOT_XNORM, SLOT_Q, bias=p + "ff1.linear1.bias")
        enc_insts.append(pack_inst(OP_SWIGLU, l, flags=SWIGLU_SILU, n=enc_ffn_dim, k=enc_ffn_dim))
        emit_matmul(enc_insts, l, p + "ff1.linear2.weight", SLOT_Q, SLOT_X, add=True, half_res=True,
                    bias=p + "ff1.linear2.bias")

        # RelPos MHSA
        emit_ln(enc_insts, l, p + "norm_attn.weight", p + "norm_attn.bias", enc_dim)
        emit_matmul(enc_insts, l, p + "attn.linear_q.weight", SLOT_XNORM, SLOT_Q, bias=p + "attn.linear_q.bias")
        emit_matmul(enc_insts, l, p + "attn.linear_k.weight", SLOT_XNORM, SLOT_K, bias=p + "attn.linear_k.bias")
        emit_matmul(enc_insts, l, p + "attn.linear_v.weight", SLOT_XNORM, SLOT_V, bias=p + "attn.linear_v.bias")
        emit_matmul(enc_insts, l, p + "attn.linear_pos.weight", SLOT_POS, SLOT_POS_P)
        pu_off = sram_add(g.load_f32(p + "attn.pos_bias_u").ravel())
        pv_off = sram_add(g.load_f32(p + "attn.pos_bias_v").ravel())
        enc_insts.append(pack_inst(OP_REL_POS_ATTN, l, n=enc_dim, k=enc_dim, aux0=pu_off, aux1=pv_off))
        emit_matmul(enc_insts, l, p + "attn.linear_out.weight", SLOT_OUT, SLOT_X, add=True,
                    bias=p + "attn.linear_out.bias")

        # Conformer Conv: LN -> pw1 -> GLU -> dw_conv(folded BN) + SiLU -> pw2
        emit_ln(enc_insts, l, p + "norm_conv.weight", p + "norm_conv.bias", enc_dim)
        emit_matmul(enc_insts, l, p + "conv.pointwise1.weight", SLOT_XNORM, SLOT_Q, bias=p + "conv.pointwise1.bias")
        enc_insts.append(pack_inst(OP_SWIGLU, l, flags=SWIGLU_GLU, n=enc_dim, k=enc_dim))
        # Exact float64 BatchNorm1d folding into depthwise conv (stored transposed [k x D] for contiguous HVX)
        dw_w = g.load_f32(p + "conv.depthwise.weight").reshape(enc_dim, enc_conv_kernel).astype(np.float64)
        dw_b = g.load_f32(p + "conv.depthwise.bias").ravel().astype(np.float64)
        bn_w = g.load_f32(p + "conv.bn.weight").ravel().astype(np.float64)
        bn_b = g.load_f32(p + "conv.bn.bias").ravel().astype(np.float64)
        bn_m = g.load_f32(p + "conv.bn.running_mean").ravel().astype(np.float64)
        bn_v = g.load_f32(p + "conv.bn.running_var").ravel().astype(np.float64)
        sc = bn_w / np.sqrt(bn_v + 1e-5)
        fw = np.ascontiguousarray((dw_w * sc[:, None]).T, dtype=np.float32)  # [k x D]
        fb = np.ascontiguousarray((dw_b - bn_m) * sc + bn_b, dtype=np.float32)
        enc_insts.append(pack_inst(OP_CONV_DW, l, flags=CONV_SILU, n=enc_dim, k=enc_conv_kernel,
                                   aux0=sram_add(fw), aux1=sram_add(fb)))
        emit_matmul(enc_insts, l, p + "conv.pointwise2.weight", SLOT_Q, SLOT_X, add=True,
                    bias=p + "conv.pointwise2.bias")

        # Macaron FF2
        emit_ln(enc_insts, l, p + "norm_ff2.weight", p + "norm_ff2.bias", enc_dim)
        emit_matmul(enc_insts, l, p + "ff2.linear1.weight", SLOT_XNORM, SLOT_Q, bias=p + "ff2.linear1.bias")
        enc_insts.append(pack_inst(OP_SWIGLU, l, flags=SWIGLU_SILU, n=enc_ffn_dim, k=enc_ffn_dim))
        emit_matmul(enc_insts, l, p + "ff2.linear2.weight", SLOT_Q, SLOT_X, add=True, half_res=True,
                    bias=p + "ff2.linear2.bias")

        # Block final LayerNorm (in-place on X)
        emit_ln(enc_insts, l, p + "norm_out.weight", p + "norm_out.bias", enc_dim, inplace=True)

    # Encoder -> Decoder projection + Cross-KV population for all decoder layers
    emit_matmul(enc_insts, enc_layers, "enc_dec_proj.weight", SLOT_X, SLOT_XNORM, bias="enc_dec_proj.bias")
    for dl in range(dec_layers):
        dp = f"dec.blocks.{dl}."
        emit_matmul(enc_insts, dl, dp + "cross_attn.k.weight", SLOT_XNORM, SLOT_K, bias=dp + "cross_attn.k.bias")
        emit_matmul(enc_insts, dl, dp + "cross_attn.v.weight", SLOT_XNORM, SLOT_V, bias=dp + "cross_attn.v.bias")
        enc_insts.append(pack_inst(OP_CROSS_ATTN, dl, flags=XATTN_WRITE_KV, n=dec_dim, k=dec_dim))
    enc_insts.append(pack_inst(OP_HALT))

    manifest = b"".join(dec_insts) + b"".join(enc_insts)

    # SEG_VOCAB: INT8 tied LM head | FP32 scales | FP16 tok_emb | head.bias | pos_enc | embed.norm.{w,b}
    vocab_rows = align_up(vocab_size, 64)
    emb = g.load_f32("dec.embed.token.weight")
    lm_b, lm_sc = pack_sme_i8(emb, vocab_rows)
    vocab_scales_off = align_up(len(lm_b), 128)
    vocab_emb_off = align_up(vocab_scales_off + len(lm_sc), 4096)
    emb_b = emb.astype(np.float16).tobytes()
    del emb

    head_bias = np.pad(g.load_f32("head.bias").ravel(), (0, vocab_rows - vocab_size)).astype(np.float32).tobytes()
    pos_enc = np.ascontiguousarray(g.load_f32("dec.embed.pos_enc"), dtype=np.float32).tobytes()
    emb_nw = np.ascontiguousarray(g.load_f32("dec.embed.norm.weight").ravel(), dtype=np.float32).tobytes()
    emb_nb = np.ascontiguousarray(g.load_f32("dec.embed.norm.bias").ravel(), dtype=np.float32).tobytes()

    vocab_bias_off = align_up(vocab_emb_off + len(emb_b), 128)
    vocab_pos_off = align_up(vocab_bias_off + len(head_bias), 128)
    vocab_emb_nw_off = align_up(vocab_pos_off + len(pos_enc), 128)
    vocab_emb_nb_off = align_up(vocab_emb_nw_off + len(emb_nw), 128)
    vocab_bytes = vocab_emb_nb_off + len(emb_nb)

    manifest_off = 4096
    sram_off = align_up(manifest_off + len(manifest), SEG_ALIGN)
    tiles_off = align_up(sram_off + len(sram), SEG_ALIGN)
    vocab_off = align_up(tiles_off + tiles_size, SEG_ALIGN)

    runtime_flags = HEX2_HDR_ASR | (HEX2_HDR_SRAM_STREAM if len(sram) > 1536 * 1024 else 0)
    ext_off = HEX2_EXT_OFF_STD
    hdr = struct.pack(
        "<10I2f8Q4IQIiiiI3I",
        HEX2_MAGIC, HEX2_VERSION, dec_layers, dec_dim, dec_ffn_dim, dec_heads, dec_heads, dec_head_dim,
        vocab_size, dec_max_seq, enc_ln_eps, 0.0,
        manifest_off, len(manifest), sram_off, len(sram), tiles_off, tiles_size, vocab_off, vocab_bytes,
        len(dec_insts), 0, 0, vocab_scales_off,
        vocab_emb_off, vocab_rows, bos, eos, eot, max_k, 0, runtime_flags, ext_off,
    )
    assert len(hdr) == 168
    ext_hdr = struct.pack(
        "<16If4I11I",
        HEX2_EXT_MAGIC, 128,
        0, 0, 0, 0, 0, 0,
        enc_layers, enc_dim, enc_ffn_dim, enc_heads, enc_head_dim, enc_max_seq,
        len(enc_insts), enc_conv_kernel, enc_ln_eps,
        vocab_bias_off, vocab_pos_off, vocab_emb_nw_off, vocab_emb_nb_off,
        *([0] * 11),
    )
    assert len(ext_hdr) == 128

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    fmt_bytes = {}
    with open(args.out_path, "wb") as f:
        f.write(hdr)
        f.seek(ext_off)
        f.write(ext_hdr)
        f.seek(manifest_off)
        f.write(manifest)
        f.seek(sram_off)
        f.write(sram)
        for kind, name, off, a, b in tiles_plan:
            if kind == "float_q8":
                N, K = a, b
                W = g.load_f32(name).reshape(N, K)
                fmt, tb, data = pack_f32_as_q8_0_tiles(W)
            else:
                fmt, tb, data = pack_tiles(g, name, a, b)
            fmt_bytes[fmt] = fmt_bytes.get(fmt, 0) + len(data)
            f.seek(tiles_off + off)
            f.write(data)
        f.seek(vocab_off)
        f.write(lm_b)
        f.seek(vocab_off + vocab_scales_off)
        f.write(lm_sc)
        f.seek(vocab_off + vocab_emb_off)
        f.write(emb_b)
        f.seek(vocab_off + vocab_bias_off)
        f.write(head_bias)
        f.seek(vocab_off + vocab_pos_off)
        f.write(pos_enc)
        f.seek(vocab_off + vocab_emb_nw_off)
        f.write(emb_nw)
        f.seek(vocab_off + vocab_emb_nb_off)
        f.write(emb_nb)

    if upnorm_stats:
        print(format_upnorm_summary(upnorm_stats))
    mix = ", ".join(f"{HEX2_FMT_NAMES[k]} {v / 2**20:.1f} MiB" for k, v in sorted(fmt_bytes.items()))
    print(f"[hex2_compile] Wrote {args.out_path} ({os.path.getsize(args.out_path) / 2**20:.1f} MiB) in "
          f"{time.time() - t0:.1f}s | SRAM {len(sram) / 2**20:.2f} MiB"
          f"{' (SRAM_STREAM)' if (runtime_flags & HEX2_HDR_SRAM_STREAM) else ''} | "
          f"TILES {tiles_size / 2**20:.1f} MiB ({mix}) | VOCAB {vocab_bytes / 2**20:.1f} MiB | "
          f"insts dec={len(dec_insts)} enc={len(enc_insts)} max_k={max_k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--layers", type=int, default=0, help="keep only the first N blocks (testing)")
    args = ap.parse_args()

    t0 = time.time()
    g = GGUFReader(args.in_path)
    arch = g.kv["general.architecture"]
    if arch not in SUPPORTED_ARCHS:
        raise SystemExit(f"unsupported architecture {arch}")
    if arch == "cohere_asr":
        compile_cohere_asr(g, args, t0)
        return
    kv = lambda k, d=None: g.kv.get(f"{arch}.{k}", d)
    n_layers = int(kv("block_count"))
    if args.layers:
        n_layers = min(n_layers, args.layers)
    dim = int(kv("embedding_length"))
    ffn_dim = int(kv("feed_forward_length", 0))
    n_experts = int(kv("expert_count", 0))
    n_experts_used = int(kv("expert_used_count", 0))
    expert_ffn_dim = int(kv("expert_feed_forward_length", ffn_dim)) if n_experts else 0
    shared_ffn_dim = int(kv("expert_shared_feed_forward_length", 0))
    gating_func = int(kv("expert_gating_func", 0))
    w_norm_default = arch in ("qwen3moe", "mixtral")
    weights_norm = bool(kv("expert_weights_norm", w_norm_default))
    weights_scale = float(kv("expert_weights_scale", 1.0))
    if not ffn_dim:
        ffn_dim = max(expert_ffn_dim, shared_ffn_dim)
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
    moe_desc = (f" MoE E={n_experts} K={n_experts_used} ffn_exp={expert_ffn_dim}"
                f"{f' shexp={shared_ffn_dim}' if shared_ffn_dim else ''}"
                f"{' sigmoid' if gating_func == 2 else ' softmax'}"
                f"{' renorm' if weights_norm else ''}") if n_experts else ""
    print(f"[hex2_compile] {arch} {n_layers}L D={dim} FFN={ffn_dim}{moe_desc} H={n_heads}/{n_kv} hd={hd} rope={rope_dim}"
          f"{' neox' if neox else ''} theta={theta:g} bias={has_bias} qk_norm={has_qk_norm} V={vocab_size}"
          f" tied={'output.weight' not in g.t} bos={bos} eos={eos} eot={eot}")

    # SEG_SRAM: FP32 gammas, biases, q/k norm gammas, RoPE inv_freq (each 128-B aligned)
    sram = bytearray()

    def sram_add(arr) -> int:
        off = align_up(len(sram), 128)
        sram.extend(b"\x00" * (off - len(sram)))
        sram.extend(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        return off

    # SEG_TILES plan: every matmul / router / expert weight gets a 1 KiB aligned tile stream
    # entries: (kind, name, off, row0, nrows)
    tiles_plan = []
    tiles_size = 0
    upnorm_stats: dict[tuple[int, int], list[int]] = {}

    def plan(name, row0: int = 0, nrows: int = -1):
        nonlocal tiles_size
        tot_N, K = g.shape(name)
        N = (tot_N - row0) if nrows < 0 else nrows
        typ = g.t[name][1]
        if typ in FORMATS:
            target = typ
        else:
            try:
                target = resolve_target_ggml_type(name, typ, K)
            except ValueError as e:
                raise SystemExit(str(e)) from e
        fmt, sbk, sbb = FORMATS[target]
        off = align_up(tiles_size, 1024)
        tb = (K // sbk) * sbb
        nbytes = (N // TILE_ROWS) * tb
        tiles_size = off + nbytes
        if target != typ:
            bk, bb = BLOCK[typ]
            orig_bytes = N * (K // bk) * bb
            st = upnorm_stats.setdefault((typ, target), [0, 0, 0])
            st[0] += 1
            st[1] += orig_bytes
            st[2] += nbytes
        tiles_plan.append(("tiles", name, off, row0, N))
        return fmt, N, K, off, tb

    def plan_router(name):
        nonlocal tiles_size
        E, K = g.shape(name)
        typ = g.t[name][1]
        if typ == 1:
            fmt, eb = W_FP16, 2
        else:
            fmt, eb = W_FP32, 4
        off = align_up(tiles_size, 1024)
        rb = K * eb
        tiles_size = off + align_up(E * rb, 128)
        tiles_plan.append(("router", name, off, 0, E))
        return fmt, E, K, off, rb

    insts = []
    max_k = 0
    moe_table = bytearray()
    n_moe_layers = 0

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

    rtr_scale_u32 = 0 if abs(weights_scale - 1.0) < 1e-9 else struct.unpack("<I", struct.pack("<f", weights_scale))[0]
    rtr_flags_base = SLOT_XNORM | (RTR_SIGMOID if gating_func == 2 else 0) | (RTR_RENORM if weights_norm else 0)
    att_flags = (ATT_NEOX if neox else 0) | (ATT_QK_NORM if has_qk_norm else 0)
    hdr_ffn_dim = ffn_dim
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
        if p + "ffn_gate_inp.weight" in g.t:
            rfmt, rE, rK, roff, rrb = plan_router(p + "ffn_gate_inp.weight")
            assert rE == n_experts and rK == dim, (p, rE, n_experts, rK, dim)
            insts.append(pack_inst(OP_ROUTER_TOPK, l, rfmt, rtr_flags_base, rE, rK, roff, rrb,
                                   aux0=n_experts_used, aux1=rtr_scale_u32))
            layer_tbl_off = len(moe_table)
            has_3d = (p + "ffn_gate_exps.weight") in g.t
            gu_fmt = dn_fmt = gu_tb = dn_tb = 0
            effn = expert_ffn_dim
            if has_3d:
                g_name, u_name, d_name = p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", p + "ffn_down_exps.weight"
                g_dims = g.t[g_name][0]
                u_dims = g.t[u_name][0]
                d_dims = g.t[d_name][0]
                assert len(g_dims) == 3 and g_dims[0] == dim and g_dims[2] == n_experts, (g_name, g_dims)
                assert len(u_dims) == 3 and u_dims == g_dims, (u_name, u_dims, g_dims)
                effn = int(g_dims[1])
                assert len(d_dims) == 3 and d_dims[0] == effn and d_dims[1] == dim and d_dims[2] == n_experts, (d_name, d_dims)
                for e in range(n_experts):
                    gf, _, _, goff, gtb = plan(g_name, e * effn, effn)
                    uf, _, _, uoff, utb = plan(u_name, e * effn, effn)
                    df, _, _, doff, dtb = plan(d_name, e * dim, dim)
                    assert gf == uf and gtb == utb, f"{p}: gate/up expert quant mismatch ({gf} vs {uf})"
                    gu_fmt, dn_fmt, gu_tb, dn_tb = gf, df, gtb, dtb
                    moe_table.extend(struct.pack("<6I", goff >> 32, goff & 0xFFFFFFFF,
                                                 uoff >> 32, uoff & 0xFFFFFFFF,
                                                 doff >> 32, doff & 0xFFFFFFFF))
            else:
                for e in range(n_experts):
                    gf, gn, gk, goff, gtb = plan(p + f"ffn_gate.{e}.weight")
                    uf, un, uk, uoff, utb = plan(p + f"ffn_up.{e}.weight")
                    df, dn, dk, doff, dtb = plan(p + f"ffn_down.{e}.weight")
                    assert gf == uf and gtb == utb and gn == un and gk == dim and uk == dim and dn == dim and dk == gn
                    if e == 0:
                        effn, gu_fmt, dn_fmt, gu_tb, dn_tb = gn, gf, df, gtb, dtb
                    else:
                        assert gn == effn and gf == gu_fmt and df == dn_fmt and gtb == gu_tb and dtb == dn_tb
                    moe_table.extend(struct.pack("<6I", goff >> 32, goff & 0xFFFFFFFF,
                                                 uoff >> 32, uoff & 0xFFFFFFFF,
                                                 doff >> 32, doff & 0xFFFFFFFF))
            if not expert_ffn_dim:
                expert_ffn_dim = effn
            assert effn == expert_ffn_dim
            hdr_ffn_dim = max(hdr_ffn_dim, effn)
            max_k = max(max_k, dim, effn)
            effn_fmt = gu_fmt | (dn_fmt << 8)
            effn_flags = SLOT_XNORM | (SLOT_X << 4) | MM_ADD_TO_DST | (ACT_SWIGLU << 10)
            insts.append(pack_inst(OP_EXPERT_FFN, l, effn_fmt, effn_flags, effn, dim, layer_tbl_off, gu_tb,
                                   aux0=dn_tb, aux1=n_experts))
            n_moe_layers += 1
            if p + "ffn_gate_shexp.weight" in g.t:
                sh_n, _ = g.shape(p + "ffn_gate_shexp.weight")
                hdr_ffn_dim = max(hdr_ffn_dim, sh_n)
                matmul(l, p + "ffn_gate_shexp.weight", SLOT_XNORM, SLOT_Q)
                matmul(l, p + "ffn_up_shexp.weight", SLOT_XNORM, SLOT_K)
                insts.append(pack_inst(OP_SWIGLU, l, n=sh_n, k=sh_n))
                matmul(l, p + "ffn_down_shexp.weight", SLOT_XNORM, SLOT_X, add=True)
        else:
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
    is_moe = n_moe_layers > 0
    runtime_flags = HEX2_HDR_MOE if is_moe else 0
    ext_off = HEX2_EXT_OFF_STD if is_moe else 0
    moe_table_off = align_up(manifest_off + len(manifest), 64) if is_moe else 0
    manifest_end = (moe_table_off + len(moe_table)) if is_moe else (manifest_off + len(manifest))
    sram_off = align_up(manifest_end, SEG_ALIGN)
    tiles_off = align_up(sram_off + len(sram), SEG_ALIGN)
    vocab_off = align_up(tiles_off + tiles_size, SEG_ALIGN)

    hdr = struct.pack(
        "<10I2f8Q4IQIiiiI3I",
        HEX2_MAGIC, HEX2_VERSION, n_layers, dim, hdr_ffn_dim, n_heads, n_kv, hd, vocab_size, MAX_SEQ,
        eps, theta,
        manifest_off, len(manifest), sram_off, len(sram), tiles_off, tiles_size, vocab_off, vocab_bytes,
        len(insts), rope_dim, rope_off, vocab_scales_off,
        vocab_emb_off, vocab_rows, bos, eos, eot, max_k, 0, runtime_flags, ext_off,
    )
    assert len(hdr) == 168
    ext_hdr = b""
    if is_moe:
        ext_hdr = struct.pack(
            "<16If15I",
            HEX2_EXT_MAGIC, 128,
            n_experts, n_experts_used, expert_ffn_dim, moe_table_off, n_moe_layers, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0.0,
            *([0] * 15),
        )
        assert len(ext_hdr) == 128

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    fmt_bytes = {}
    with open(args.out_path, "wb") as f:
        f.write(hdr)
        if is_moe:
            f.seek(ext_off)
            f.write(ext_hdr)
        f.seek(manifest_off)
        f.write(manifest)
        if is_moe:
            f.seek(moe_table_off)
            f.write(moe_table)
        f.seek(sram_off)
        f.write(sram)
        for kind, name, off, row0, nrows in tiles_plan:
            if kind == "router":
                typ = g.t[name][1]
                if typ == 1:
                    raw_off = g.base + g.t[name][2]
                    data = np.asarray(g.mm[raw_off: raw_off + nrows * dim * 2]).tobytes()
                    fmt = W_FP16
                elif typ == 0:
                    raw_off = g.base + g.t[name][2]
                    data = np.asarray(g.mm[raw_off: raw_off + nrows * dim * 4]).tobytes()
                    fmt = W_FP32
                else:
                    data = g.load_f32(name).astype(np.float32).tobytes()
                    fmt = W_FP32
                fmt_bytes[fmt] = fmt_bytes.get(fmt, 0) + len(data)
                f.seek(tiles_off + off)
                f.write(data)
            else:
                fmt, tb, data = pack_tiles(g, name, row0, nrows)
                fmt_bytes[fmt] = fmt_bytes.get(fmt, 0) + len(data)
                f.seek(tiles_off + off)
                f.write(data)
        f.seek(vocab_off)
        f.write(lm_b)
        f.seek(vocab_off + vocab_scales_off)
        f.write(lm_sc)
        f.seek(vocab_off + vocab_emb_off)
        f.write(emb_b)

    if upnorm_stats:
        print(format_upnorm_summary(upnorm_stats))
    mix = ", ".join(f"{HEX2_FMT_NAMES[k]} {v / 2**20:.1f} MiB" for k, v in sorted(fmt_bytes.items()))
    print(f"[hex2_compile] Wrote {args.out_path} ({os.path.getsize(args.out_path) / 2**20:.1f} MiB) in "
          f"{time.time() - t0:.1f}s | SRAM {len(sram) / 1024:.1f} KiB | TILES {tiles_size / 2**20:.1f} MiB ({mix}) | "
          f"VOCAB {vocab_bytes / 2**20:.1f} MiB | {len(insts)} instructions, max_k={max_k}"
          f"{f' | MoE table {len(moe_table)} B ({n_moe_layers}L x {n_experts}E)' if is_moe else ''}")


if __name__ == "__main__":
    main()
