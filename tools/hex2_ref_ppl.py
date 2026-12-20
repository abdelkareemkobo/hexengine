#!/usr/bin/env python3
"""
NumPy reference perplexity for .hex2 numeric ablations (llama-perplexity chunk protocol).

Runs a Llama-family GGUF in FP32 and swaps in v2's numeric choices one at a time, so a PPL gap
between hex2_main and llama.cpp can be attributed to a specific part of the format:
  --weights q4_0   matmul weights as stored in the GGUF (what llama.cpp computes)
  --weights row4   v2 SEG_TILES: FWHT-128 + per-row 4-bit (hex2_compile.row4_quantize)
  --weights g128   FWHT-128 + one 4-bit scale per 128-weight rotated block (4.125 bpw with FP16 scales)
  --act8           v2 HMX input: FWHT-128 + per-token symmetric 8-bit on every matmul input
  --kv16           FP16 K/V cache
  --lm int8        v2 LM head: per-row INT8 weights x per-token INT8 activation

Usage:
  uv run --with numpy tools/hex2_ref_ppl.py model.gguf ids.txt --chunks 4 --weights row4 --act8
ids.txt is `llama-tokenize --ids` output (first id is BOS).
"""
import argparse
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hex2_compile import GGUFReader, build_llama3_rope_freq, fwht128_rows, row4_quantize  # noqa: E402


def rmsnorm(x, w, eps):
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def act8(x):
    """FWHT-128, per-token symmetric 8-bit (DSP: round(x/s)+128 clamped to [0,255]), back-rotated."""
    r = fwht128_rows(x)
    s = np.max(np.abs(r), axis=1, keepdims=True) / 127.0
    s = np.where(s > 0, s, 1.0)
    q = np.clip(np.rint(r / s), -128, 127)
    return fwht128_rows(q * s)


def row4(W, group=0):
    N, K = W.shape
    R = fwht128_rows(W)
    if group:
        R = R.reshape(N * K // group, group)
    q, d = row4_quantize(R)
    return fwht128_rows((q.astype(np.float32) * d[:, None].astype(np.float32)).reshape(N, K))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("ids")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--weights", choices=["q4_0", "row4", "g128"], default="q4_0")
    ap.add_argument("--act8", action="store_true")
    ap.add_argument("--kv16", action="store_true")
    ap.add_argument("--lm", choices=["f32", "int8"], default="f32")
    args = ap.parse_args()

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

    t0 = time.time()
    emb = g.load_f32("token_embd.weight")
    out_w = g.load_f32("output.weight") if "output.weight" in g.t else emb
    out_norm = g.load_f32("output_norm.weight").ravel()
    wq = {"q4_0": lambda w: w, "row4": row4, "g128": lambda w: row4(w, 128)}[args.weights]
    L = []
    for l in range(n_layers):
        L.append({
            "an": g.load_f32(f"blk.{l}.attn_norm.weight").ravel(),
            "fn": g.load_f32(f"blk.{l}.ffn_norm.weight").ravel(),
            **{k: wq(g.load_f32(f"blk.{l}.{n}.weight")).T.copy() for k, n in (
                ("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output"),
                ("g", "ffn_gate"), ("u", "ffn_up"), ("d", "ffn_down"))},
        })
    if args.lm == "int8":
        s8 = np.maximum(np.max(np.abs(out_w), axis=1), 1e-8) / 127.0
        out_w = np.clip(np.rint(out_w / s8[:, None]), -127, 127) * s8[:, None]
    out_wT = out_w.T.astype(np.float32).copy()
    print(f"loaded in {time.time() - t0:.1f}s | weights={args.weights} act8={args.act8} kv16={args.kv16} lm={args.lm}",
          flush=True)

    inv_freq = np.frombuffer(build_llama3_rope_freq(hd, theta), dtype=np.float32).astype(np.float64)
    T = args.ctx
    ang = np.arange(T, dtype=np.float64)[:, None] * inv_freq[None, :]
    cos = np.cos(ang).astype(np.float32)[:, None, :]
    sin = np.sin(ang).astype(np.float32)[:, None, :]
    mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), k=1)
    pre = act8 if args.act8 else (lambda x: x)

    def rope(x):
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x0 * cos - x1 * sin
        out[..., 1::2] = x0 * sin + x1 * cos
        return out

    first = T // 2
    nll = []
    n_chunk = min(args.chunks, len(ids) // T)
    for ci in range(n_chunk):
        toks = np.array(ids[ci * T:(ci + 1) * T])
        toks[0] = ids[0]
        x = emb[toks].astype(np.float32)
        for lw in L:
            h = pre(rmsnorm(x, lw["an"], eps))
            q = rope((h @ lw["q"]).reshape(T, n_heads, hd))
            k = rope((h @ lw["k"]).reshape(T, n_kv, hd))
            v = (h @ lw["v"]).reshape(T, n_kv, hd)
            if args.kv16:
                k = k.astype(np.float16).astype(np.float32)
                v = v.astype(np.float16).astype(np.float32)
            rep = n_heads // n_kv
            qt = q.transpose(1, 0, 2)
            kt = np.repeat(k, rep, axis=1).transpose(1, 2, 0)
            vt = np.repeat(v, rep, axis=1).transpose(1, 0, 2)
            sc = qt @ kt / np.float32(np.sqrt(hd)) + mask
            sc -= sc.max(axis=-1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=-1, keepdims=True)
            a = (p @ vt).transpose(1, 0, 2).reshape(T, dim)
            x = x + pre(a) @ lw["o"]
            h = pre(rmsnorm(x, lw["fn"], eps))
            gt = h @ lw["g"]
            f = gt / (1.0 + np.exp(-gt)) * (h @ lw["u"])
            x = x + pre(f) @ lw["d"]
        hf = rmsnorm(x[first:T - 1], out_norm, eps)
        if args.lm == "int8":
            s = np.max(np.abs(hf), axis=1, keepdims=True) / 127.0
            hf = np.clip(np.rint(hf / s), -127, 127) * s
        logits = (hf @ out_wT).astype(np.float64)
        m = logits.max(axis=1, keepdims=True)
        lse = (m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True))).ravel()
        tgt = toks[first + 1:T]
        nll.extend((lse - logits[np.arange(len(tgt)), tgt]).tolist())
        print(f"[{ci + 1}]{np.exp(np.mean(nll)):.4f} ", end="", flush=True)
    nll = np.array(nll)
    ppl = float(np.exp(nll.mean()))
    print(f"\nFinal estimate: PPL = {ppl:.4f} +/- {ppl * nll.std() / np.sqrt(len(nll) - 1):.5f} ({len(nll)} tokens)")


if __name__ == "__main__":
    main()
