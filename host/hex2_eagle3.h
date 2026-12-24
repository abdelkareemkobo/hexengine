#ifndef HEX2_EAGLE3_H
#define HEX2_EAGLE3_H

/*
 * HexEngine v2 - Standalone neural EAGLE-3 speculative drafter (ARM64 CPU).
 *
 * Implements the 1-layer EAGLE-3 draft architecture directly from GGUF weights
 * using host/hex2_gguf.h and host/hex2_quant.h (NEON + dotprod + i8mm), reusing
 * the target model's FP16 token embedding table with zero duplicate embeddings.
 */

#include "hex2_spec.h"
#include <stddef.h>
#include <stdint.h>

typedef struct hex2_eagle3 hex2_eagle3_t;

typedef struct {
    uint32_t target_hidden_size;   /* target hidden width (fc takes 3 * target_hidden_size) */
    uint32_t hidden_size;          /* draft embedding_length, e.g. 2048 */
    uint32_t ffn_size;             /* draft feed_forward_length, e.g. 4096 */
    uint32_t n_layers;             /* draft block_count (1 for EAGLE-3) */
    uint32_t n_heads;              /* query heads, e.g. 32 */
    uint32_t n_kv_heads;           /* KV heads, e.g. 8 */
    uint32_t head_dim;             /* per-head width, e.g. 64 */
    uint32_t rope_dim;             /* rotary width, e.g. 64 */
    uint32_t target_vocab;         /* target vocabulary size, e.g. 128256 */
    uint32_t draft_vocab;          /* compact draft vocabulary size, e.g. 32768 */
    uint32_t max_seq;              /* allocated draft KV cache capacity */
    uint32_t tap_layers[3];        /* target t_layer_inp indices, e.g. [2, 8, 13] */
    float    rms_eps;              /* RMSNorm epsilon, e.g. 1e-5 */
    float    rope_freq_base;       /* RoPE theta base, e.g. 500000.0 */
    int      norm_before_residual; /* 0: residual = raw g; 1: residual = attn_norm_2(g) */
    int      norm_before_fc;       /* 0: fc on raw 3x concat; 1: rmsnorm before fc */
    int      has_rope_freqs;       /* 1 if rope_freqs.weight tensor was loaded */
    int      has_tap_layers_kv;    /* 1 if GGUF provided eagle3.target_layers, 0 if defaulted */
    int      d2t_was_delta;        /* 1 if GGUF d2t used delta encoding, 0 if direct IDs */
    int      n_threads;            /* active CPU worker threads (including caller) */
} hex2_eagle3_info_t;

/* Default EAGLE-3 target tap layer indices for a target model with n_target_layers blocks.
 * Follows the official EAGLE-3 / llama.cpp t_layer_inp convention: [2, N/2, N-3].
 * For 16-layer Llama-3.2-1B this returns [2, 8, 13], corresponding to the inputs of
 * 0-indexed target layers 2, 8, 13 (equivalently outputs of 0-indexed layers 1, 7, 12). */
void hex2_eagle3_tap_layers(uint32_t n_target_layers, uint32_t out[3]);

/* Open a standalone EAGLE-3 drafter from a GGUF checkpoint.
 * target_emb points to the target model's row-major FP16 token embedding table of shape
 * [target_vocab, hidden_size] and must outlive the returned context.
 * Returns NULL on error (details printed to stderr). */
hex2_eagle3_t *hex2_eagle3_open(const char *gguf_path,
                                const __fp16 *target_emb,
                                uint32_t target_vocab,
                                uint32_t max_seq);

/* Query parsed model metadata, tap layers, and runtime configuration. */
void hex2_eagle3_info(const hex2_eagle3_t *ctx, hex2_eagle3_info_t *out);

/* Query the materialized draft-to-target vocabulary table (length = info.draft_vocab).
 * Each entry d2t[draft_id] is the direct target token ID in [0, target_vocab). */
const uint32_t *hex2_eagle3_d2t(const hex2_eagle3_t *ctx);

/* Map one draft token ID to its target vocabulary token ID (-1 if out of range). */
int hex2_eagle3_map_token(const hex2_eagle3_t *ctx, uint32_t draft_id);

/* Fuse m concatenated 3-layer target hidden states h_3x[m, 3 * target_hidden_size]
 * into g_out[m, hidden_size] via fc.weight. Returns 0 on success, -1 on error. */
int hex2_eagle3_fuse_hidden(hex2_eagle3_t *ctx,
                            const float *h_3x,
                            float *g_out,
                            uint32_t m);

/* Advance the drafter's 1-layer KV cache over m positions [pos0 .. pos0 + m - 1],
 * pairing tokens[i] with fused hidden states fc(h_3x[i]). Updates internal kv_len to
 * pos0 + m and caches the final pre-output-norm hidden state. Returns 0 or -1. */
int hex2_eagle3_prefill(hex2_eagle3_t *ctx,
                        const int *tokens,
                        const float *h_3x,
                        uint32_t m,
                        uint32_t pos0);

/* Autoregressively draft up to max_k tokens starting at draft KV position `pos`
 * (must satisfy pos <= hex2_eagle3_kv_len(ctx)), conditioned on (last_tok, last_g[hidden_size]).
 * Step 0 writes KV at `pos` using (last_tok, last_g); step s > 0 writes KV at `pos + s`
 * using (draft_toks[s - 1], h_out[s - 1]) where h_out is pre-output-norm.
 * Draft tokens are selected deterministically via argmax over the draft vocabulary and mapped
 * through d2t into target-vocabulary token IDs. If draft_probs != NULL, writes 1.0f for every
 * proposed token (exact point-mass probability q(draft) = 1.0 for lossless verification in
 * hex2_spec_verify_sample()).
 * Returns K in [0, max_k], or -1 on error. */
int hex2_eagle3_propose(hex2_eagle3_t *ctx,
                        int last_tok,
                        const float *last_g,
                        uint32_t pos,
                        int max_k,
                        int *draft_toks,
                        float *draft_probs);

/* Roll back draft KV cache length to new_kv_len (clamped to current kv_len). */
void hex2_eagle3_rollback(hex2_eagle3_t *ctx, uint32_t new_kv_len);

/* Current valid draft KV cache length. */
uint32_t hex2_eagle3_kv_len(const hex2_eagle3_t *ctx);

/* Stage fused hidden state last_g[hidden_size] at draft KV position kv_pos for the
 * hex2_drafter_t adapter (e.g. after prompt prefill or target verification). */
int hex2_eagle3_set_state(hex2_eagle3_t *ctx, const float *last_g, uint32_t kv_pos);

/* Apply target-verified 3-layer hidden states h_3x[0..n_accepted] after a verify step:
 * rolls back speculative KV past the base proposal position, prefills the n_accepted
 * accepted tokens with real target hidden states h_3x[0..n_accepted-1], and stages
 * fc(h_3x[n_accepted]) as last_g for the next draft step. Returns 0 or -1. */
int hex2_eagle3_accept_hidden(hex2_eagle3_t *ctx,
                              const int *emitted_toks,
                              const float *h_3x,
                              int n_accepted);

/* Read-only access to the most recent step's draft logits [draft_vocab] and
 * pre-output-norm hidden state [hidden_size] (diagnostic / test use). */
const float *hex2_eagle3_last_logits(const hex2_eagle3_t *ctx);
const float *hex2_eagle3_last_hidden(const hex2_eagle3_t *ctx);

/* Create a hex2_drafter_t vtable adapter backed by ctx (does NOT take ownership of ctx;
 * calling adapter->free(adapter) frees only the adapter wrapper, not ctx). */
hex2_drafter_t *hex2_eagle3_as_drafter(hex2_eagle3_t *ctx);

/* Destroy drafter context, stop worker threads, unmap GGUF, and free all buffers. */
void hex2_eagle3_free(hex2_eagle3_t *ctx);

#endif /* HEX2_EAGLE3_H */
