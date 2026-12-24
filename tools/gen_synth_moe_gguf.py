#!/usr/bin/env python3
"""
Generate a valid GGUF v3 synthetic Sparse MoE model (qwen3moe style) and run an exact NumPy
reference forward pass for bit-accurate CDSP Regime 1 & Regime 2 verification.

Model shape:
  arch = qwen3moe, 2L, D=256, H=4/2, hd=64, E=8, K=2, ffn_exp=256, V=512
  weights = Q4_0 (attention + 3D stacked expert gate/up/down), router = FP32, emb/output = FP16.

Usage:
  uv run --with numpy python tools/gen_synth_moe_gguf.py \
      --out /tmp/synth_moe.gguf --prompt-out /tmp/synth_moe_prompt.txt
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hex2_compile import GGUFReader, align_up  # noqa: E402

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2

# GGUF KV value types
V_U32 = 4
V_F32 = 6
V_BOOL = 7
V_STR = 8
V_ARR = 9

N_LAYERS = 2
DIM = 256
N_HEADS = 4
N_KV_HEADS = 2
HEAD_DIM = 64
N_EXPERTS = 8
N_EXPERTS_USED = 2
FFN_EXP = 256
VOCAB_SIZE = 512
RMS_EPS = 1e-6
ROPE_THETA = 1000000.0


def _pstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_u32(k: str, v: int) -> bytes:
    return _pstr(k) + struct.pack("<II", V_U32, v)


def _kv_f32(k: str, v: float) -> bytes:
    return _pstr(k) + struct.pack("<If", V_F32, v)


def _kv_bool(k: str, v: bool) -> bytes:
    return _pstr(k) + struct.pack("<I?", V_BOOL, v)


def _kv_str(k: str, v: str) -> bytes:
    return _pstr(k) + struct.pack("<I", V_STR) + _pstr(v)


def _kv_str_arr(k: str, items: list[str]) -> bytes:
    return _pstr(k) + struct.pack("<IIQ", V_ARR, V_STR, len(items)) + b"".join(_pstr(s) for s in items)


def quantize_q4_0(w: np.ndarray) -> bytes:
    """Pack float32 tensor [..., K] (K % 32 == 0) into exact GGUF Q4_0 blocks (18 B per 32 elems)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    k = w.shape[-1]
    assert k % 32 == 0
    rows = w.reshape(-1, k // 32, 32)
    amax = np.max(np.abs(rows), axis=2)
    d = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
    d_f32 = d.astype(np.float32)[..., None]
    inv = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(rows * inv), -8.0, 7.0).astype(np.int32) + 8  # [0..15]
    packed = (q[..., :16] | (q[..., 16:] << 4)).astype(np.uint8)
    d_bytes = np.ascontiguousarray(d).view(np.uint8).reshape(rows.shape[0], rows.shape[1], 2)
    blocks = np.concatenate([d_bytes, packed], axis=2)
    return np.ascontiguousarray(blocks).tobytes()


def write_synth_moe_gguf(out_path: str, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    tokens = [f"t{i}" for i in range(VOCAB_SIZE)]
    tokens[0] = "<bos>"
    tokens[VOCAB_SIZE - 1] = "<eos>"

    kvs = [
        _kv_str("general.architecture", "qwen3moe"),
        _kv_str("general.name", "hex2-synth-moe-2L"),
        _kv_u32("general.alignment", 32),
        _kv_u32("qwen3moe.block_count", N_LAYERS),
        _kv_u32("qwen3moe.context_length", 4096),
        _kv_u32("qwen3moe.embedding_length", DIM),
        _kv_u32("qwen3moe.feed_forward_length", FFN_EXP),
        _kv_u32("qwen3moe.expert_feed_forward_length", FFN_EXP),
        _kv_u32("qwen3moe.expert_count", N_EXPERTS),
        _kv_u32("qwen3moe.expert_used_count", N_EXPERTS_USED),
        _kv_bool("qwen3moe.expert_weights_norm", True),
        _kv_u32("qwen3moe.attention.head_count", N_HEADS),
        _kv_u32("qwen3moe.attention.head_count_kv", N_KV_HEADS),
        _kv_u32("qwen3moe.attention.key_length", HEAD_DIM),
        _kv_u32("qwen3moe.attention.value_length", HEAD_DIM),
        _kv_f32("qwen3moe.attention.layer_norm_rms_epsilon", RMS_EPS),
        _kv_f32("qwen3moe.rope.freq_base", ROPE_THETA),
        _kv_u32("qwen3moe.rope.dimension_count", HEAD_DIM),
        _kv_str("tokenizer.ggml.model", "gpt2"),
        _kv_str_arr("tokenizer.ggml.tokens", tokens),
        _kv_u32("tokenizer.ggml.bos_token_id", 0),
        _kv_u32("tokenizer.ggml.eos_token_id", VOCAB_SIZE - 1),
    ]

    # (name, gguf_dims_ne, ggml_type, payload_bytes)
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, arr: np.ndarray, dims: tuple[int, ...]):
        tensors.append((name, dims, GGML_F32, np.ascontiguousarray(arr, dtype=np.float32).tobytes()))

    def add_f16(name: str, arr: np.ndarray, dims: tuple[int, ...]):
        tensors.append((name, dims, GGML_F16, np.ascontiguousarray(arr, dtype=np.float16).tobytes()))

    def add_q4_0(name: str, arr: np.ndarray, dims: tuple[int, ...]):
        tensors.append((name, dims, GGML_Q4_0, quantize_q4_0(arr)))

    # Well-conditioned embeddings and untied LM head so argmax margins are large & clean
    emb = rng.standard_normal((VOCAB_SIZE, DIM)).astype(np.float32) * 0.5
    out_w = rng.standard_normal((VOCAB_SIZE, DIM)).astype(np.float32) * 0.5
    add_f16("token_embd.weight", emb, (DIM, VOCAB_SIZE))
    add_f16("output.weight", out_w, (DIM, VOCAB_SIZE))
    add_f32("output_norm.weight", np.ones(DIM, dtype=np.float32) + rng.uniform(-0.1, 0.1, DIM), (DIM,))

    q_dim = N_HEADS * HEAD_DIM
    kv_dim = N_KV_HEADS * HEAD_DIM
    for l in range(N_LAYERS):
        p = f"blk.{l}."
        add_f32(p + "attn_norm.weight", np.ones(DIM, dtype=np.float32) + rng.uniform(-0.1, 0.1, DIM), (DIM,))
        add_q4_0(p + "attn_q.weight", rng.standard_normal((q_dim, DIM)) * (1.0 / np.sqrt(DIM)), (DIM, q_dim))
        add_q4_0(p + "attn_k.weight", rng.standard_normal((kv_dim, DIM)) * (1.0 / np.sqrt(DIM)), (DIM, kv_dim))
        add_q4_0(p + "attn_v.weight", rng.standard_normal((kv_dim, DIM)) * (1.0 / np.sqrt(DIM)), (DIM, kv_dim))
        add_f32(p + "attn_q_norm.weight", np.ones(HEAD_DIM, dtype=np.float32) + rng.uniform(-0.1, 0.1, HEAD_DIM), (HEAD_DIM,))
        add_f32(p + "attn_k_norm.weight", np.ones(HEAD_DIM, dtype=np.float32) + rng.uniform(-0.1, 0.1, HEAD_DIM), (HEAD_DIM,))
        add_q4_0(p + "attn_output.weight", rng.standard_normal((DIM, q_dim)) * (1.0 / np.sqrt(q_dim)), (q_dim, DIM))
        add_f32(p + "ffn_norm.weight", np.ones(DIM, dtype=np.float32) + rng.uniform(-0.1, 0.1, DIM), (DIM,))
        # Strong distinct router directions so top-2 routing is crisp and diverse across tokens
        router_w = rng.standard_normal((N_EXPERTS, DIM)).astype(np.float32) * (1.5 / np.sqrt(DIM))
        add_f32(p + "ffn_gate_inp.weight", router_w, (DIM, N_EXPERTS))
        # 3D stacked experts: numpy [E, out, in] -> GGUF ne=(in, out, E)
        add_q4_0(p + "ffn_gate_exps.weight", rng.standard_normal((N_EXPERTS, FFN_EXP, DIM)) * (1.0 / np.sqrt(DIM)),
                 (DIM, FFN_EXP, N_EXPERTS))
        add_q4_0(p + "ffn_up_exps.weight", rng.standard_normal((N_EXPERTS, FFN_EXP, DIM)) * (1.0 / np.sqrt(DIM)),
                 (DIM, FFN_EXP, N_EXPERTS))
        add_q4_0(p + "ffn_down_exps.weight", rng.standard_normal((N_EXPERTS, DIM, FFN_EXP)) * (1.0 / np.sqrt(FFN_EXP)),
                 (FFN_EXP, DIM, N_EXPERTS))

    # Build GGUF v3 binary
    header = struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs))
    kv_blob = b"".join(kvs)
    t_dir = bytearray()
    data_off = 0
    offsets = []
    for name, dims, typ, payload in tensors:
        off = align_up(data_off, 32)
        offsets.append(off)
        t_dir.extend(_pstr(name))
        t_dir.extend(struct.pack("<I", len(dims)))
        t_dir.extend(struct.pack(f"<{len(dims)}Q", *dims))
        t_dir.extend(struct.pack("<IQ", typ, off))
        data_off = off + len(payload)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(kv_blob)
        f.write(t_dir)
        base = align_up(f.tell(), 32)
        f.seek(base)
        for (_, _, _, payload), off in zip(tensors, offsets):
            f.seek(base + off)
            f.write(payload)
    print(f"[gen_synth_moe] Wrote {out_path} ({os.path.getsize(out_path) / 2**20:.2f} MiB, {len(tensors)} tensors)")


def rmsnorm(x: np.ndarray, gamma: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * gamma


def rope_neox(x: np.ndarray, pos: int, inv_freq: np.ndarray) -> np.ndarray:
    """Apply NEOX RoPE to [n_heads, head_dim] at position pos."""
    half = x.shape[-1] // 2
    ang = float(pos) * inv_freq
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x1 * c + x0 * s], axis=-1)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def reference_forward(gguf_path: str, prompt_ids: list[int], n_decode: int = 8):
    g = GGUFReader(gguf_path)
    emb = g.load_f32("token_embd.weight")  # FP16->FP32 exact
    out_w = g.load_f32("output.weight")
    # Match SEG_VOCAB per-row symmetric INT8 LM head
    lm_sc = np.maximum(np.max(np.abs(out_w), axis=1), 1e-8) / 127.0
    lm_q = np.clip(np.rint(out_w / lm_sc[:, None]), -127, 127).astype(np.float32)
    lm_deq = lm_q * lm_sc[:, None]
    out_norm = g.load_f32("output_norm.weight").ravel()

    inv_freq = (ROPE_THETA ** (-np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM)).astype(np.float32)

    layers = []
    for l in range(N_LAYERS):
        p = f"blk.{l}."
        layers.append({
            "attn_norm": g.load_f32(p + "attn_norm.weight").ravel(),
            "wq": g.load_f32(p + "attn_q.weight"),
            "wk": g.load_f32(p + "attn_k.weight"),
            "wv": g.load_f32(p + "attn_v.weight"),
            "qn": g.load_f32(p + "attn_q_norm.weight").ravel(),
            "kn": g.load_f32(p + "attn_k_norm.weight").ravel(),
            "wo": g.load_f32(p + "attn_output.weight"),
            "ffn_norm": g.load_f32(p + "ffn_norm.weight").ravel(),
            "router": g.load_f32(p + "ffn_gate_inp.weight"),
            "gate": g.load_f32(p + "ffn_gate_exps.weight").reshape(N_EXPERTS, FFN_EXP, DIM),
            "up": g.load_f32(p + "ffn_up_exps.weight").reshape(N_EXPERTS, FFN_EXP, DIM),
            "down": g.load_f32(p + "ffn_down_exps.weight").reshape(N_EXPERTS, DIM, FFN_EXP),
        })

    kv_k = [[] for _ in range(N_LAYERS)]
    kv_v = [[] for _ in range(N_LAYERS)]
    rep = N_HEADS // N_KV_HEADS

    def step_token(tok_id: int, pos: int):
        x = emb[tok_id].astype(np.float32).copy()
        routes_step = []
        for l, L in enumerate(layers):
            xn = rmsnorm(x, L["attn_norm"])
            q = (L["wq"] @ xn).reshape(N_HEADS, HEAD_DIM)
            k = (L["wk"] @ xn).reshape(N_KV_HEADS, HEAD_DIM)
            v = (L["wv"] @ xn).reshape(N_KV_HEADS, HEAD_DIM)
            q = rope_neox(rmsnorm(q, L["qn"]), pos, inv_freq)
            k = rope_neox(rmsnorm(k, L["kn"]), pos, inv_freq)
            kv_k[l].append(k)
            kv_v[l].append(v)
            ks = np.stack(kv_k[l], axis=0)  # [T, n_kv, hd]
            vs = np.stack(kv_v[l], axis=0)
            attn_out = np.zeros((N_HEADS, HEAD_DIM), dtype=np.float32)
            scale = 1.0 / np.sqrt(float(HEAD_DIM))
            for h in range(N_HEADS):
                kh = h // rep
                scores = (ks[:, kh, :] @ q[h]) * scale
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                attn_out[h] = probs @ vs[:, kh, :]
            x = x + L["wo"] @ attn_out.reshape(-1)

            xn = rmsnorm(x, L["ffn_norm"])
            logits = L["router"] @ xn
            z = logits - np.max(logits)
            p_all = np.exp(z)
            p_all /= np.sum(p_all)
            # Deterministic lowest-index tie break (matches DSP worker_router_topk)
            chosen = []
            for _ in range(N_EXPERTS_USED):
                best_e, best_v = -1, -np.inf
                for e in range(N_EXPERTS):
                    if e in chosen:
                        continue
                    if p_all[e] > best_v:
                        best_v = p_all[e]
                        best_e = e
                chosen.append(best_e)
            w = np.array([p_all[e] for e in chosen], dtype=np.float32)
            w /= np.sum(w)
            routes_step.append(list(zip(chosen, w.tolist())))
            moe_y = np.zeros(DIM, dtype=np.float32)
            for e, wt in zip(chosen, w):
                g_out = L["gate"][e] @ xn
                u_out = L["up"][e] @ xn
                h_act = silu(g_out) * u_out
                moe_y += wt * (L["down"][e] @ h_act)
            x = x + moe_y
        x = rmsnorm(x, out_norm)
        logits_v = lm_deq @ x
        next_tok = int(np.argmax(logits_v))
        return x, next_tok, float(logits_v[next_tok]), routes_step

    print(f"\n=== Exact NumPy Reference Forward Pass (prompt={len(prompt_ids)} tokens, decode={n_decode} steps) ===")
    prompt_experts = [set() for _ in range(N_LAYERS)]
    h_last, next_tok, top_logit, routes = None, 0, 0.0, None
    for pos, tid in enumerate(prompt_ids):
        h_last, next_tok, top_logit, routes = step_token(tid, pos)
        for l in range(N_LAYERS):
            for e, _ in routes[l]:
                prompt_experts[l].add(e)
        if pos in (0, len(prompt_ids) - 1):
            r_str = " | ".join(
                f"L{l}:[" + ",".join(f"e{e}:{w:.4f}" for e, w in routes[l]) + "]"
                for l in range(N_LAYERS)
            )
            print(f"  prompt[{pos:2d}] tok={tid:3d} -> ||h||={np.linalg.norm(h_last):.6f} "
                  f"h[:4]={np.round(h_last[:4], 5).tolist()} next={next_tok} (logit={top_logit:.4f}) | {r_str}")
    print("  prompt unique experts visited:", [sorted(s) for s in prompt_experts])

    gen_ids = [next_tok]
    pos = len(prompt_ids)
    for step in range(n_decode):
        h_dec, nxt, lg, routes = step_token(gen_ids[-1], pos)
        r_str = " | ".join(
            f"L{l}:[" + ",".join(f"e{e}:{w:.4f}" for e, w in routes[l]) + "]"
            for l in range(N_LAYERS)
        )
        print(f"  decode[{step}] pos={pos:2d} in={gen_ids[-1]:3d} -> ||h||={np.linalg.norm(h_dec):.6f} "
              f"h[:4]={np.round(h_dec[:4], 5).tolist()} next={nxt:3d} (logit={lg:.4f}) | {r_str}")
        gen_ids.append(nxt)
        pos += 1
    print(f"\nExpected greedy token sequence (prefill next + {n_decode} decode steps): {gen_ids}")
    return gen_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/synth_moe.gguf", help="output GGUF v3 path")
    ap.add_argument("--prompt-out", default="/tmp/synth_moe_prompt.txt", help="output 16-token prompt ids path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-prompt", type=int, default=16)
    ap.add_argument("--n-decode", type=int, default=8)
    args = ap.parse_args()

    write_synth_moe_gguf(args.out, seed=args.seed)
    prompt_ids = list(range(args.n_prompt))
    if args.prompt_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.prompt_out)), exist_ok=True)
        with open(args.prompt_out, "w") as f:
            f.write(" ".join(str(x) for x in prompt_ids) + "\n")
        print(f"[gen_synth_moe] Wrote prompt ({len(prompt_ids)} ids) to {args.prompt_out}")
    reference_forward(args.out, prompt_ids, n_decode=args.n_decode)


if __name__ == "__main__":
    main()
