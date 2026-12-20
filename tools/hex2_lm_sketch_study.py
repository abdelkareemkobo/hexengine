#!/usr/bin/env python3
"""
LM-head sketch study (step B): can a low-bit coarse LM head + exact INT8 rescoring of a few
candidates keep the argmax identical to the full per-row INT8 head?

  dump   run the NumPy reference forward (Llama: interleaved llama3 RoPE; qwen2: NEOX RoPE + QKV
         bias) over `--chunks` x `--ctx` corpus tokens and save the final hidden states after
         output_norm (all positions) plus the INT8 head (per-row symmetric, exactly hex2_compile's
         pack_sme_i8 grid) into --out.
  eval   score each sketch on the dumped states: exact INT8 argmax vs sketch rank, global and per
         C thread slice (18 slices of 32-row blocks, as hex2_lmsk_argmax), recall vs K, bytes/token.
  export write raw files for the C validation harness (SME-packed INT8 head, scales, hidden states,
         reference argmax).

Sketch arithmetic mirrors hex2_sme_lmhead.c's NEON LUT kernel (hex2_lmsk_*): rows are FWHT-128
rotated, the activation is FWHT-128 rotated and quantized to |a| <= A_MAX so every 16-entry nibble
table entry fits int8 exactly, score_v = float(acc_v) * alpha_v; the "exact top-m" variants take the
m largest-|h| channels out of the sketched activation and add their exact INT8 contribution.

Usage:
  uv run --with numpy python tools/hex2_lm_sketch_study.py dump model.gguf ids.txt --out DIR --chunks 10
  uv run --with numpy python tools/hex2_lm_sketch_study.py eval DIR
  uv run --with numpy python tools/hex2_lm_sketch_study.py export DIR
"""
import os

os.environ.setdefault("OPENBLAS_CORETYPE", "NEOVERSEN1")  # OpenBLAS' SME autodetect SIGILLs on Oryon
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")

import argparse  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hex2_compile import GGUFReader, build_llama3_rope_freq, fwht128_rows  # noqa: E402

N_THREADS = 18
A_MAX = {1: 31, 2: 21}  # 1-bit: |sum of 4 +-a| <= 124; 2-bit: |3a0 + 3a1| <= 126


def _scale_min_k4(sc):
    """Q4_K 6-bit (scale, min) for the 8 sub-blocks, sc: [nb, 12] uint8."""
    sc = sc.astype(np.int32)
    s = np.empty((sc.shape[0], 8), np.int32)
    m = np.empty((sc.shape[0], 8), np.int32)
    s[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    s[:, 4:] = (sc[:, 8:12] & 0xF) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return s.astype(np.float32), m.astype(np.float32)


def load_f32(g, name):
    dims, typ, off = g.t[name]
    if typ != 12:
        return g.load_f32(name)
    ncol = dims[0]
    nrow = int(np.prod(dims[1:])) if len(dims) > 1 else 1
    raw = g.mm[g.base + off: g.base + off + nrow * (ncol // 256) * 144].reshape(-1, 144)
    d = raw[:, 0:2].copy().view("<f2").astype(np.float32)
    dmin = raw[:, 2:4].copy().view("<f2").astype(np.float32)
    s, m = _scale_min_k4(raw[:, 4:16])
    qs = raw[:, 16:144]
    y = np.empty((raw.shape[0], 256), np.float32)
    for i in range(4):
        q = qs[:, 32 * i: 32 * i + 32]
        y[:, 64 * i: 64 * i + 32] = d * s[:, 2 * i: 2 * i + 1] * (q & 0xF) - dmin * m[:, 2 * i: 2 * i + 1]
        y[:, 64 * i + 32: 64 * i + 64] = d * s[:, 2 * i + 1: 2 * i + 2] * (q >> 4) - dmin * m[:, 2 * i + 1: 2 * i + 2]
    return y.reshape(nrow, ncol)


def rmsnorm(x, w, eps):
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def int8_head(W):
    """Exactly hex2_compile.pack_sme_i8's grid: per-row symmetric INT8, scale = amax/127 (FP32)."""
    sc = np.maximum(np.max(np.abs(W), axis=1), 1e-8) / 127.0
    q = np.clip(np.rint(W / sc[:, None]), -127, 127).astype(np.int8)
    return q, sc.astype(np.float32)


def quant_i8(x):
    """hex2_main.c quant_i8 (FP32 math, lrintf = round-half-even, clamp +-127), row-wise."""
    x = x.astype(np.float32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    return np.clip(np.rint(x * inv), -127, 127).astype(np.int8)


def cmd_dump(args):
    os.makedirs(args.out, exist_ok=True)
    ids = [int(t) for t in re.findall(r"\d+", open(args.ids).read())]
    g = GGUFReader(args.gguf)
    arch = g.kv.get("general.architecture", "llama")
    n_layers = int(g.kv[f"{arch}.block_count"])
    dim = int(g.kv[f"{arch}.embedding_length"])
    n_heads = int(g.kv[f"{arch}.attention.head_count"])
    n_kv = int(g.kv[f"{arch}.attention.head_count_kv"])
    hd = dim // n_heads
    eps = float(g.kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    theta = float(g.kv.get(f"{arch}.rope.freq_base", 500000.0))
    neox = arch in ("qwen2", "qwen3")
    t0 = time.time()
    emb = load_f32(g, "token_embd.weight")
    out_w = load_f32(g, "output.weight") if "output.weight" in g.t else emb
    out_norm = load_f32(g, "output_norm.weight").ravel()

    def opt(name):
        return load_f32(g, name).ravel() if name in g.t else None

    L = []
    for l in range(n_layers):
        L.append({
            "an": load_f32(g, f"blk.{l}.attn_norm.weight").ravel(),
            "fn": load_f32(g, f"blk.{l}.ffn_norm.weight").ravel(),
            **{k: load_f32(g, f"blk.{l}.{n}.weight").T.copy() for k, n in (
                ("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output"),
                ("g", "ffn_gate"), ("u", "ffn_up"), ("d", "ffn_down"))},
            "qb": opt(f"blk.{l}.attn_q.bias"), "kb": opt(f"blk.{l}.attn_k.bias"), "vb": opt(f"blk.{l}.attn_v.bias"),
        })
    q8, s8 = int8_head(out_w)
    np.save(os.path.join(args.out, "head_q8.npy"), q8)
    np.save(os.path.join(args.out, "head_s8.npy"), s8)
    out_wT = out_w.T.astype(np.float32).copy()
    del out_w
    print(f"{arch}: {n_layers} layers dim {dim} vocab {q8.shape[0]} loaded in {time.time() - t0:.1f}s", flush=True)

    if neox:
        inv_freq = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    else:
        inv_freq = np.frombuffer(build_llama3_rope_freq(hd, theta), dtype=np.float32).astype(np.float64)
    T = args.ctx
    ang = np.arange(T, dtype=np.float64)[:, None] * inv_freq[None, :]
    cos = np.cos(ang).astype(np.float32)[:, None, :]
    sin = np.sin(ang).astype(np.float32)[:, None, :]
    mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), k=1)

    def rope(x):
        if neox:
            x0, x1 = x[..., : hd // 2], x[..., hd // 2:]
            return np.concatenate([x0 * cos - x1 * sin, x0 * sin + x1 * cos], axis=-1)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x0 * cos - x1 * sin
        out[..., 1::2] = x0 * sin + x1 * cos
        return out

    def lin(h, w, b):
        y = h @ w
        return y + b if b is not None else y

    hs, nll = [], []
    n_chunk = min(args.chunks, len(ids) // T)
    for ci in range(n_chunk):
        toks = np.array(ids[ci * T:(ci + 1) * T])
        toks[0] = ids[0]
        x = emb[toks].astype(np.float32)
        for lw in L:
            h = rmsnorm(x, lw["an"], eps)
            q = rope(lin(h, lw["q"], lw["qb"]).reshape(T, n_heads, hd))
            k = rope(lin(h, lw["k"], lw["kb"]).reshape(T, n_kv, hd))
            v = lin(h, lw["v"], lw["vb"]).reshape(T, n_kv, hd)
            rep = n_heads // n_kv
            qt = q.transpose(1, 0, 2)
            kt = np.repeat(k, rep, axis=1).transpose(1, 2, 0)
            vt = np.repeat(v, rep, axis=1).transpose(1, 0, 2)
            sc = qt @ kt / np.float32(np.sqrt(hd)) + mask
            sc -= sc.max(axis=-1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=-1, keepdims=True)
            a = (p @ vt).transpose(1, 0, 2).reshape(T, dim)
            x = x + a @ lw["o"]
            h = rmsnorm(x, lw["fn"], eps)
            gt = h @ lw["g"]
            x = x + (gt / (1.0 + np.exp(-gt)) * (h @ lw["u"])) @ lw["d"]
        hf = rmsnorm(x, out_norm, eps).astype(np.float32)
        hs.append(hf)
        # sanity: llama-perplexity protocol PPL on the second half (FP32 head)
        first = T // 2
        logits = (hf[first:T - 1] @ out_wT).astype(np.float64)
        m = logits.max(axis=1, keepdims=True)
        lse = (m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True))).ravel()
        tgt = toks[first + 1:T]
        nll.extend((lse - logits[np.arange(len(tgt)), tgt]).tolist())
        print(f"[{ci + 1}]{np.exp(np.mean(nll)):.4f} ", end="", flush=True)
    H = np.concatenate(hs, axis=0)
    np.save(os.path.join(args.out, "hidden.npy"), H)
    print(f"\nsaved {H.shape[0]} hidden states [{H.shape[1]}] to {args.out} ({time.time() - t0:.0f}s)")


def slice_bounds(N):
    nblk = (N + 31) // 32
    return [min(N, (nblk * t // N_THREADS) * 32) for t in range(N_THREADS + 1)]


def build_sketches(q8, s8):
    """FWHT-rotated sketches of the INT8 head. Returns {name: (codes [N,K] f32 small ints, alpha [N] f32, bits, A_MAX)}."""
    N, K = q8.shape
    sk = {}
    codes1 = np.empty((N, K), np.float32)
    alpha1 = np.empty(N, np.float32)
    codes2 = np.empty((N, K), np.float32)
    alpha2 = np.empty(N, np.float32)
    codes4 = np.empty((N, K), np.float32)
    alpha4 = np.empty(N, np.float32)
    for r0 in range(0, N, 16384):
        r1 = min(N, r0 + 16384)
        R = fwht128_rows(q8[r0:r1].astype(np.float32))
        # 1-bit: sign (>= 0 -> +1), L2-optimal alpha = mean |r|
        codes1[r0:r1] = np.where(R >= 0, 1.0, -1.0)
        alpha1[r0:r1] = np.mean(np.abs(R), axis=1) * s8[r0:r1]
        # 2-bit: levels {-3,-1,1,3} * delta, per-row MSE-optimal delta over a small grid
        sig = np.sqrt(np.mean(R * R, axis=1))
        best_e = np.full(r1 - r0, np.inf, np.float32)
        best_d = np.ones(r1 - r0, np.float32)
        for f in (0.40, 0.44, 0.48, 0.50, 0.52, 0.56, 0.60):
            dl = np.maximum(sig * f, 1e-6)[:, None]
            c = np.clip(2.0 * np.floor(R / (2.0 * dl)) + 1.0, -3.0, 3.0)
            e = np.sum((R - c * dl) ** 2, axis=1)
            bt = e < best_e
            best_e = np.where(bt, e, best_e)
            best_d = np.where(bt, dl[:, 0], best_d)
        codes2[r0:r1] = np.clip(2.0 * np.floor(R / (2.0 * best_d[:, None])) + 1.0, -3.0, 3.0)
        alpha2[r0:r1] = best_d * s8[r0:r1]
        # 4-bit as today (hex2_lm4_build): amax/7, round half away from zero, clamp [-8, 7]
        amax = np.max(np.abs(R), axis=1)
        scr = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float32)
        t = R * (np.float32(1.0) / scr)[:, None]
        codes4[r0:r1] = np.clip(np.trunc(t + np.where(t >= 0, 0.5, -0.5)), -8, 7)
        alpha4[r0:r1] = scr * s8[r0:r1]
    sk["1bit"] = (codes1, alpha1, 1)
    sk["2bit"] = (codes2, alpha2, 2)
    sk["4bit"] = (codes4, alpha4, 4)
    return sk


def quant_act(hrot, amax_q):
    amax = np.max(np.abs(hrot), axis=1, keepdims=True)
    inv = np.where(amax > 0, np.float32(amax_q) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    return np.rint(hrot * inv).astype(np.float32)


def act_rows(H):
    """hex2_main.c lm_prepare: q1 = quant(h), q2 = quant(h - a1*q1); h ~= a1*q1 + a2*q2 (FP32)."""
    H = H.astype(np.float32)
    a1 = (np.max(np.abs(H), axis=1) / np.float32(127.0)).astype(np.float32)
    q1 = quant_i8(H)
    R = H - a1[:, None] * q1.astype(np.float32)
    a2 = (np.max(np.abs(R), axis=1) / np.float32(127.0)).astype(np.float32)
    return q1, a1, quant_i8(R), a2


def exact_argmax(H, q8, s8):
    """Argmax of the full INT8 head with two activation rows (hex2_main.c lm_logit):
    s8[v] * (a1 * dot(W_v, q1) + a2 * dot(W_v, q2)), lowest id on ties."""
    q1, a1, q2, a2 = act_rows(H)
    qT = q8.astype(np.float64).T.copy()
    top, gap = np.empty(len(H), np.int64), np.empty(len(H), np.float32)
    for b in range(0, len(H), 256):
        c0 = (q1[b:b + 256].astype(np.float64) @ qT).astype(np.float32)  # exact int32 values
        c1 = (q2[b:b + 256].astype(np.float64) @ qT).astype(np.float32)
        lg = s8[None, :] * (a1[b:b + 256, None] * c0 + a2[b:b + 256, None] * c1)
        i = np.argmax(lg, axis=1)
        top[b:b + 256] = i
        v = lg[np.arange(len(i)), i]
        lg[np.arange(len(i)), i] = -np.inf
        gap[b:b + 256] = v - lg.max(axis=1)
    return top, gap


def cmd_eval(args):
    d = args.dir
    H = np.load(os.path.join(d, "hidden.npy"))
    q8 = np.load(os.path.join(d, "head_q8.npy"))
    s8 = np.load(os.path.join(d, "head_s8.npy"))
    N, K = q8.shape
    T = len(H)
    t0 = time.time()
    top, gap = exact_argmax(H, q8, s8)
    np.save(os.path.join(d, "ref_top.npy"), top)
    print(f"{d}: {T} tokens, N={N} K={K}; exact INT8 argmax in {time.time() - t0:.0f}s; "
          f"top1-top2 logit gap min {gap.min():.4g} median {np.median(gap):.3g}", flush=True)
    sk = build_sketches(q8, s8)
    bnd = np.array(slice_bounds(N))
    slice_of = np.searchsorted(bnd, top, side="right") - 1
    a8 = quant_i8(H).astype(np.float32)
    a_scale = (np.max(np.abs(H), axis=1) / 127.0).astype(np.float32)
    q8T = q8.astype(np.float32).T.copy()

    def scorer(codes, alpha, bits, m_exact):
        """Batch scorer reproducing the C kernel: LUT-exact integer acc * alpha (+ exact INT8 part of
        the m largest-|h| channels, which are removed from the sketched activation)."""
        cT = codes.T.copy()

        def fn(b, e):
            A = H[b:e].copy()
            if bits == 4:
                return (quant_i8(fwht128_rows(A)).astype(np.float32) @ cT) * alpha[None, :]
            if m_exact:
                o = np.argsort(-np.abs(A), axis=1)[:, :m_exact]
                np.put_along_axis(A, o, 0.0, 1)
                ex = np.zeros_like(A)
                np.put_along_axis(ex, o, np.take_along_axis(a8[b:e], o, 1), 1)
            Ar = fwht128_rows(A)
            acc = quant_act(Ar, A_MAX[bits]) @ cT
            if not m_exact:
                return acc * alpha[None, :]
            ratio = (a_scale[b:e] / (np.max(np.abs(Ar), axis=1) / np.float32(A_MAX[bits])))[:, None]
            return acc * alpha[None, :] + (ex @ q8T) * (s8[None, :] * ratio)
        return fn

    variants = [("1bit sign", sk["1bit"], 0), ("2bit", sk["2bit"], 0), ("2bit + exact top-4 |h| chans", sk["2bit"], 4),
                ("2bit + exact top-8 |h| chans", sk["2bit"], 8), ("4bit (today)", sk["4bit"], 0)]
    Ks = [8, 16, 32, 64, 128, 256]
    print("\nrank of the exact INT8 argmax under each sketch (0 = sketch top-1); per-slice = within its C thread "
          "slice (18 slices); recall % at per-slice top-k (k per thread, 18k candidates) and global top-K")
    for name, (codes, alpha, bits), m in variants:
        fn = scorer(codes, alpha, bits, m)
        g_rank = np.empty(T, np.int64)
        s_rank = np.empty(T, np.int64)
        for b in range(0, T, 256):
            S = fn(b, min(T, b + 256))
            idx = np.arange(S.shape[0])
            st = S[idx, top[b:b + 256]][:, None]
            beat = (S > st) | ((S == st) & (np.arange(N)[None, :] < top[b:b + 256, None]))
            g_rank[b:b + 256] = beat.sum(axis=1)
            for j in range(S.shape[0]):
                t = slice_of[b + j]
                s_rank[b + j] = beat[j, bnd[t]:bnd[t + 1]].sum()
        mb = (N * K * bits / 8 + 4 * N + m * N) / 1e6
        print(f"{name:30s} coarse {mb:6.2f} MB/tok | slice rank max {s_rank.max():5d} p99.9 {np.quantile(s_rank, 0.999):5.0f}"
              f" | global rank max {g_rank.max():5d} p99.9 {np.quantile(g_rank, 0.999):5.0f}", flush=True)
        print(f"{'':30s} per-slice k: " + " ".join(f"{k}={100.0 * np.mean(s_rank < k):.2f}" for k in Ks), flush=True)
        print(f"{'':30s} global K:    " + " ".join(f"{k}={100.0 * np.mean(g_rank < k):.2f}" for k in Ks), flush=True)
        # hex2_lmsk_argmax rescores a row iff slice rank < k_slice and global rank < k_global
        print(f"{'':30s} (k_slice, k_global): " + " ".join(
            f"({ks},{kg})={100.0 * np.mean((s_rank < ks) & (g_rank < kg)):.2f}" for ks, kg in ((32, 64), (64, 128), (128, 256))),
            flush=True)
    print(f"INT8 head {N * K / 1e6:.2f} MB/tok; exact rescoring reads ~k_global*{K} B (k_global=256: {256 * K / 1e6:.2f} MB)")


def cmd_export(args):
    d = args.dir
    H = np.load(os.path.join(d, "hidden.npy"))
    q8 = np.load(os.path.join(d, "head_q8.npy"))
    s8 = np.load(os.path.join(d, "head_s8.npy"))
    top = np.load(os.path.join(d, "ref_top.npy"))
    q1, a1, q2, a2 = act_rows(H)
    N, K = q8.shape
    n_pad = (N + 15) // 16 * 16
    qp = np.pad(q8, ((0, n_pad - N), (0, 0))) if n_pad > N else q8
    packed = np.ascontiguousarray(qp.reshape(n_pad // 16, 16, K // 4, 4).transpose(0, 2, 1, 3))
    packed.tofile(os.path.join(d, "head_sme.bin"))
    s8.astype(np.float32).tofile(os.path.join(d, "s8.bin"))
    H.astype(np.float32).tofile(os.path.join(d, "hidden.bin"))
    np.concatenate([q1, q2], axis=1).tofile(os.path.join(d, "act_q.bin"))  # [T][2K] int8
    np.stack([a1, a2], axis=1).astype(np.float32).tofile(os.path.join(d, "act_scale.bin"))  # [T][2]
    top.astype(np.int32).tofile(os.path.join(d, "ref_top.bin"))
    with open(os.path.join(d, "meta.txt"), "w") as f:
        f.write(f"{N} {K} {len(H)}\n")
    print(f"exported N={N} K={K} T={len(H)} to {d}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("dump")
    p.add_argument("gguf")
    p.add_argument("ids")
    p.add_argument("--out", required=True)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--chunks", type=int, default=10)
    p = sp.add_parser("eval")
    p.add_argument("dir")
    p = sp.add_parser("export")
    p.add_argument("dir")
    args = ap.parse_args()
    {"dump": cmd_dump, "eval": cmd_eval, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
