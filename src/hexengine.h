/*
 * hexengine.h — Standalone, Zero-PyTorch, Zero-Python C99 Unified Inference Engine
 * for Snapdragon X2 Elite (Oryon Prime CPU + Hexagon v81 HMX/HVX NPU over Zero-Copy UMA).
 *
 * Any frontend (GGUF, safetensors, PyTorch FX, ONNX, JAX, Rust, Swift) emits a HexGraph
 * of universal ops; libhexengine.so executes the entire graph with:
 *   - Spin-barrier Oryon Prime thread pool (~0.3 us wakeup, zero OpenMP contention)
 *   - Single unified zero-copy rpcmem weight + workspace arena
 *   - Zero-transpose QKV -> op 17 VTCM FlashAttention -> O_proj dataflow
 *   - Async double-buffered HMX ring (Q8_F16, Q4_F16, 82 TOPS I8_F16)
 */

#ifndef HEXENGINE_H
#define HEXENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Largest supported KV context (tokens): per-thread softmax scratch is heap-allocated on demand. */
#define HEX_MAX_CTX 65536U
typedef struct hex_engine hex_engine_t;
typedef struct hex_graph hex_graph_t;

typedef enum {
    HEX_QUANT_Q8_F16 = 0, /* Exact K32 Q8_0 -> in-VTCM FP16 -> HMX FP16 (op 14, cos ~0.9999) */
    HEX_QUANT_Q4_F16 = 1, /* Exact K32 Q4_0 -> in-VTCM FP16 -> HMX FP16 (op 15, 0.625 B/w) */
    HEX_QUANT_I8_F16 = 2, /* Native 82.3 TOPS W8A8 -> scaled FP16 (op 4, zero HVX unpack) */
} hex_quant_t;

typedef enum {
    HEX_EPI_NONE = 0,
    HEX_EPI_SILU = 1,
    HEX_EPI_GELU = 2,
} hex_epilogue_t;

typedef struct {
    double total_ms;
    double linear_wall_ms;
    double linear_dsp_ms;
    double attn_wall_ms;
    double attn_dsp_ms;
    double norm_ms;
    double elem_ms;
    uint64_t linear_flops;
    uint64_t attn_flops;
    double attn_proj_ms, router_ms, moe_ffn_ms, moe_stage_ms, moe_dsp_ms;
    uint64_t moe_cpu_rows, moe_hmx_rows, moe_hmx_groups;
    uint64_t flash_hmx_calls;
} hex_profile_t;

hex_engine_t *hex_engine_create(uint32_t weights_mb, uint32_t workspace_mb, int n_threads);
void hex_engine_destroy(hex_engine_t *eng);

/* Quantize & pack FP32 weight [N, K] once into zero-copy rpcmem arena; returns weight_id >= 0 */
int hex_register_weight_f32(hex_engine_t *eng, const float *w_f32, uint32_t n, uint32_t k, hex_quant_t mode);
/* Direct zero-dequant registration of GGML Q4_0 [N, K/32 * 18B] for Hexagon HMX Q4_0_F16 (M>=16)
 * AND fast Oryon Prime NEON Q4_0 GEMV (M<16 decode)! Caller keeps ggml_q4_0 alive (e.g. mmap). */
int hex_register_weight_q4_0(hex_engine_t *eng, const void *ggml_q4_0, uint32_t n, uint32_t k);
/* Register GGML Q4_0 for 82.3 TOPS native HMX I8_F16 (op 4) prefill + NEON Q4_0 M<16 decode */
int hex_register_weight_q4_0_i8(hex_engine_t *eng, const void *ggml_q4_0, uint32_t n, uint32_t k);

/* Direct registration of GGML Q8_0 [N, K/32 * 34B]: HMX Q8_F16 (op 14, M>=16 prefill) +
 * 4-row-interleaved NEON sdot Q8_0 GEMV (M<16 decode). Caller keeps ggml_q8_0 alive (e.g. mmap). */
int hex_register_weight_q8_0(hex_engine_t *eng, const void *ggml_q8_0, uint32_t n, uint32_t k);

typedef enum { HEX_LM_Q6_K = 0, HEX_LM_Q8_0 = 1, HEX_LM_F16 = 2 } hex_lm_type_t;
/* Parallel LM head over all engine threads. Returns greedy argmax; if logits_out != NULL it also
 * receives all vocab_size logits (needed for perplexity). dim: Q6_K %256, Q8_0 %32, F16 %8. */
int hex_lm_head(hex_engine_t *eng, hex_lm_type_t type, const void *weights, const float *hidden,
                uint32_t vocab_size, uint32_t dim, float *logits_out);

/* Parallel spin-barrier Q6_K LM-head greedy argmax across all engine threads */
int hex_lm_head_q6_k_argmax(hex_engine_t *eng, const void *q6_k_weights, const float *hidden,
                            uint32_t vocab_size, uint32_t dim);

/* Draft-head helpers (EAGLE3): CPU-only Q4_0 weight (no HMX arena), y[m,n] = x[m,k] . W^T via the multi-row GEMV
 * (m <= 16, weight streamed once), and single-token GQA attention over a caller-owned fp32 KV cache
 * [pos+1, n_kv_heads*head_dim] (causal, rows 0..pos; q/out are [n_heads*head_dim]). */
int hex_register_weight_q4_0_cpu(hex_engine_t *eng, const void *ggml_q4_0, uint32_t n, uint32_t k);
int hex_gemv_rows(hex_engine_t *eng, int weight_id, const float *x, uint32_t m, float *y);
int hex_attn_decode(hex_engine_t *eng, const float *q, const float *k_cache, const float *v_cache, float *out,
                    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t pos);

/* Batched LM head for speculative verify: m <= 16 hidden rows [m, dim]; the (vocab x dim) weight is
 * streamed once for all rows. argmax_out[r] is bit-identical to hex_lm_head() on row r. */
int hex_lm_head_batch(hex_engine_t *eng, hex_lm_type_t type, const void *weights, const float *hidden,
                      uint32_t m, uint32_t vocab_size, uint32_t dim, int *argmax_out);

/* Linear ops with M < min_m rows run on the Oryon CPU (M=1: GEMV, 2<=M<min_m: multi-row GEMV, weights read
 * once for all rows); M >= min_m run on Hexagon HMX. Default 16. Lower it (4..8) to verify speculative
 * drafts on HMX, raise it (up to 16) to force the CPU path. */
void hex_engine_set_hmx_min_m(hex_engine_t *eng, uint32_t min_m);
uint32_t hex_engine_get_hmx_min_m(const hex_engine_t *eng);
/* Non-zero when the engine fell back to portable CPU NEON mode (no Hexagon FastRPC NPU). */
int hex_engine_is_cpu_only(const hex_engine_t *eng);
/* Graph builder API (zero model-specific C code!) */
hex_graph_t *hex_graph_create(hex_engine_t *eng, uint32_t max_seq);
void hex_graph_destroy(hex_graph_t *g);

/* Allocate an activation tensor slot [max_seq, dim] inside the graph's unified buffer pool */
int hex_graph_tensor(hex_graph_t *g, uint32_t dim);

/* Universal ops: all tensor IDs are returned by hex_graph_tensor() */
int hex_op_rms_norm(hex_graph_t *g, int out_t, int x_t, const float *w_f32, uint32_t dim, float eps);
int hex_op_layer_norm(hex_graph_t *g, int out_t, int x_t, const float *w_f32, const float *b_f32, uint32_t dim, float eps);
int hex_op_linear(hex_graph_t *g, int out_t, int x_t, int weight_id, const float *bias_f32, hex_epilogue_t epi);
/* Zero-transpose VTCM FlashAttention (op 17) with optional persistent KV-cache for decode!
 * Pass kv_max_seq > 0 to enable KV-cache (prefill M>=16 runs op 17 HMX, decode M<16 runs CPU GQA). */
int hex_op_flash_attn(hex_graph_t *g, int out_t, int qkv_t,
                      uint32_t q_col_off, uint32_t k_col_off, uint32_t v_col_off,
                      uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, int is_causal);
int hex_op_flash_attn_kv(hex_graph_t *g, int out_t, int qkv_t,
                         uint32_t q_col_off, uint32_t k_col_off, uint32_t v_col_off,
                         uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                         int is_causal, uint32_t kv_max_seq);
/* In-place Llama/Qwen RoPE on token-major QKV buffer (supports pos_offset + optional freq_factors) */
int hex_op_rope(hex_graph_t *g, int qkv_t, uint32_t q_col_off, uint32_t k_col_off,
                uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                float freq_base, const float *freq_factors, int neox_style);
/* Fused SwiGLU: reads fused [T, 2*ff] (gate|up) and writes SiLU(gate)*up to [T, ff] */
int hex_op_swiglu(hex_graph_t *g, int out_t, int gate_up_t, uint32_t ff);
/* Residual vector add: out = a + b (NEON vectorized) */
int hex_op_add(hex_graph_t *g, int out_t, int a_t, int b_t, uint32_t dim);

/* In-place RMSNorm of a band of a token-major tensor. The same weights apply to each group. */
int hex_op_rms_norm_band(hex_graph_t *g, int t, uint32_t offset, uint32_t groups,
                         const float *weights, uint32_t dim, float eps);
void hex_engine_set_moe_hmx_min(hex_engine_t *eng, uint32_t min_m);
/* Register one expert matrix, or two identical-shape matrices concatenated by output rows.
 * GGML type numbers and formats are defined by hex_quants.h. Keep source data alive. */
int hex_register_expert(hex_engine_t *eng, uint32_t type, const void *first, const void *second,
                        uint32_t n, uint32_t k);
/* triples[e] = {gate or fused gate|up id, up id or -1, down id}. A shared expert uses
 * the extra triple at index count, with optional sigmoid gating. */
int hex_op_moe(hex_graph_t *g, int out, int in, const float *router, uint32_t count,
                uint32_t top_k, uint32_t ff, int renorm, float scale, const int *triples,
                uint32_t shared_ff, const float *shared_gate);

/* Execute the entire compiled graph for dynamic sequence length `seq_len` at KV position `pos_offset`. */
int hex_graph_run(hex_graph_t *g, uint32_t seq_len, int in_t, const float *input,
                  int out_t, float *output, hex_profile_t *prof);
int hex_graph_run_pos(hex_graph_t *g, uint32_t seq_len, uint32_t pos_offset,
                      int in_t, const float *input, int out_t, float *output, hex_profile_t *prof);

float *hex_graph_tensor_ptr(hex_graph_t *g, int tensor_id);

/* ---- Continuous batching + block prefix KV cache ---- */
/* Number of independent KV caches ("slots") each KV attention op owns; call BEFORE adding hex_op_flash_attn_kv ops.
 * Slot memory is calloc'd (pages are only touched when a slot is used). Default 1. */
int hex_graph_set_kv_slots(hex_graph_t *g, uint32_t n_slots);
/* Touch every KV page now (returns bytes). Avoids 30-90 ms first-touch fault stalls per fresh slot under memory pressure. */
size_t hex_graph_kv_prefault(hex_graph_t *g);
/* Round appended K/V to FP16 precision (FP16 KV-cache semantics) so FP16 block export/import is lossless. */
void hex_graph_set_kv_f16(hex_graph_t *g, int on);
/* Always use the CPU KV attention kernel (never op-17): every row's result is then independent of how the prompt
 * was chunked, which makes prefix-cache reuse bit-exact. */
void hex_graph_set_force_cpu_attn(hex_graph_t *g, int on);
/* Single-sequence run in KV slot `slot` (hex_graph_run_pos == slot 0). */
int hex_graph_run_slot(hex_graph_t *g, uint32_t seq_len, uint32_t pos_offset, uint32_t slot,
                       int in_t, const float *input, int out_t, float *output, hex_profile_t *prof);
/* Batched decode of m independent sequences: row r = one token at KV position row_pos[r] of slot row_slot[r].
 * Linear ops see M = m rows (CPU multi-row GEMV below hmx_min_m, Hexagon HMX at or above it: one weight stream
 * for all sequences); attention runs per row against that row's own slot. */
int hex_graph_run_batch(hex_graph_t *g, uint32_t m, const uint32_t *row_pos, const uint32_t *row_slot,
                        int in_t, const float *input, int out_t, float *output, hex_profile_t *prof);
/* KV block transfer: n_layers KV ops, each kv_dim = n_kv_heads*head_dim floats per token. FP16 layout per layer
 * (graph order): K[n][kv_dim] then V[n][kv_dim]; total n_layers*2*n*kv_dim halves. */
int hex_graph_kv_info(const hex_graph_t *g, uint32_t *n_layers, uint32_t *kv_dim);
int hex_graph_kv_export_f16(hex_graph_t *g, uint32_t slot, uint32_t pos0, uint32_t n, uint16_t *dst);
int hex_graph_kv_import_f16(hex_graph_t *g, uint32_t slot, uint32_t pos0, uint32_t n, const uint16_t *src);
/* hex_lm_head_batch + optional logits_out [m][vocab_size] (for sampled rows). */
int hex_lm_head_batch_logits(hex_engine_t *eng, hex_lm_type_t type, const void *weights, const float *hidden,
                             uint32_t m, uint32_t vocab_size, uint32_t dim, int *argmax_out, float *logits_out);

/* Hidden-state capture (EAGLE3 features): before executing op index `before_op`, every run copies the
 * first seq_len rows of `tensor_id` into dst (caller buffer [>= seq_len, dim]). Up to 8 captures.
 * hex_graph_num_ops() returns the index the NEXT op added will have. */
int hex_graph_num_ops(const hex_graph_t *g);
int hex_graph_add_capture(hex_graph_t *g, int tensor_id, int before_op, float *dst);

#ifdef __cplusplus
}
#endif

#endif /* HEXENGINE_H */
