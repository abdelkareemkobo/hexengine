#define _GNU_SOURCE
/*
 * HexEngine v2 - Standalone neural EAGLE-3 speculative drafter (ARM64 CPU).
 *
 * Exact EAGLE-3 forward equations (verified against llama.cpp GGUF layout):
 *   1. Fusion:    g = fc.weight @ [h_low, h_mid, h_high]   (6144 -> 2048)
 *                 (optional rmsnorm before fc when eagle3.norm_before_fc == true)
 *   2. Block 0:   e = target_emb[tok]                       (FP16 -> FP32, 2048)
 *                 e_n = rmsnorm(e, blk.0.attn_norm)
 *                 g_n = rmsnorm(g, blk.0.attn_norm_2)
 *                 res = norm_before_residual ? g_n : g
 *                 cat = [e_n, g_n]                          (4096 = 2 * hidden_size)
 *                 q = attn_q @ cat, k = attn_k @ cat, v = attn_v @ cat
 *                 RoPE(q, pos), RoPE(k, pos) using rope_freqs.weight if present
 *                 KV[pos] = (k, v); attn = GQA_causal(q, KV[0..pos])
 *                 h = res + attn_output @ attn
 *                 h_n = rmsnorm(h, blk.0.ffn_norm)
 *                 h_out = h + ffn_down @ (silu(ffn_gate @ h_n) * (ffn_up @ h_n))
 *   3. LM-head:   logits = output.weight @ rmsnorm(h_out, output_norm)
 *                 target_tok = d2t[argmax(logits)]
 *   4. Autoregressive step s+1 feeds (target_tok, h_out [pre-output-norm]) at pos + s + 1.
 *
 * Threading:
 *   Persistent futex-sleeping pthread pool keeping all worker threads off cpu0 (IRQ core),
 *   ordering Oryon Prime cores first and using dynamic atomic row chunks so heterogeneous
 *   clusters balance naturally with zero straggler stalls.
 */

#include "hex2_eagle3.h"
#include "hex2_gguf.h"
#include "hex2_quant.h"

#include <arm_neon.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#define E3_MAX_THREADS   18
#define E3_MAX_DRAFT     32
#define E3_ROW_CHUNK     32U
#define E3_LM_CHUNK      128U
#define E3_HEAD_CHUNK    2U
#define E3_GGUF_MAGIC    0x46554747U

/* GGUF integer tensor types not declared in hex2_quant.h */
#define E3_GGML_TYPE_I32 26
#define E3_GGML_TYPE_I64 27

/* GGUF metadata value types */
enum {
    E3_V_U8 = 0, E3_V_I8 = 1, E3_V_U16 = 2, E3_V_I16 = 3,
    E3_V_U32 = 4, E3_V_I32 = 5, E3_V_F32 = 6, E3_V_BOOL = 7,
    E3_V_STR = 8, E3_V_ARR = 9, E3_V_U64 = 10, E3_V_I64 = 11,
    E3_V_F64 = 12, E3_V_COUNT = 13
};

typedef struct {
    const uint8_t *data;
    int      type;
    int      act_type;   /* -1 for F32/F16/BF16 direct dot; >= 0 for hex2_quant Q8_* */
    uint32_t cols;       /* ne[0] */
    uint32_t rows;       /* ne[1] */
    size_t   row_bytes;
} e3_mat_t;

typedef struct {
    int   id;
    float val;
} e3_best_t;

typedef struct {
    _Alignas(64) volatile uint32_t claim;
    _Alignas(64) volatile uint32_t done;
} e3_counter_t;

enum {
    E3_JOB_NONE    = 0,
    E3_JOB_FUSE    = 1,
    E3_JOB_PREFILL = 2,
    E3_JOB_PROPOSE = 3,
    E3_JOB_STEP    = 4
};

/* Phases inside one 1-layer EAGLE-3 step */
enum {
    E3_PH_QKV  = 0,
    E3_PH_ATTN = 1,
    E3_PH_O    = 2,
    E3_PH_GU   = 3,
    E3_PH_DN   = 4,
    E3_PH_LM   = 5,
    E3_PH_CNT  = 6
};

typedef struct {
    hex2_eagle3_t *ctx;
    int tid;
    int cpu;
    pthread_t th;
} e3_worker_t;

struct hex2_eagle3 {
    /* GGUF backing mapping */
    const uint8_t *map;
    size_t         map_size;
    hex2_gguf_t    gguf;

    /* Target embeddings (non-owning) */
    const __fp16  *target_emb;

    /* Model configuration */
    hex2_eagle3_info_t info;
    int      has_tap_layers_kv;
    int      rope_neox;
    int      rope_scaling_is_linear;
    float    rope_scaling_factor;

    /* Weights */
    e3_mat_t w_fc;
    e3_mat_t w_q, w_k, w_v, w_o;
    e3_mat_t w_gate, w_up, w_down;
    e3_mat_t w_lm;
    float   *fc_norm;
    float   *attn_norm;
    float   *attn_norm_2;
    float   *ffn_norm;
    float   *output_norm;
    float   *inv_freq;          /* [rope_dim / 2] */
    uint32_t *d2t;              /* [draft_vocab] direct target IDs */

    /* Draft KV cache: [max_seq, kv_dim] FP32 */
    float   *k_cache;
    float   *v_cache;
    uint32_t kv_len;

    /* Staging / rollback state for hex2_drafter_t adapter */
    float   *staged_g;          /* [hidden_size] */
    int      has_staged_g;
    int      has_pending_propose;
    uint32_t last_propose_pos;
    int      last_propose_k;
    float   *spec_h;            /* [E3_MAX_DRAFT, hidden_size] pre-output-norm h_out per step */

    /* Working buffers (64-byte aligned, allocated once at open) */
    float   *buf_e;             /* [hidden_size] */
    float   *buf_g;             /* [hidden_size] */
    float   *buf_res;           /* [hidden_size] */
    float   *buf_cat;           /* [2 * hidden_size] */
    float   *buf_q;             /* [q_dim] */
    float   *buf_k;             /* [kv_dim] */
    float   *buf_v;             /* [kv_dim] */
    float   *buf_attn;          /* [q_dim] */
    float   *buf_h;             /* [hidden_size] */
    float   *buf_hn;            /* [hidden_size] */
    float   *buf_ffn;           /* [ffn_size] */
    float   *buf_hout;          /* [hidden_size] */
    float   *buf_hfinal;        /* [hidden_size] */
    float   *buf_logits;        /* [draft_vocab] */
    float   *buf_rope_c;        /* [rope_dim / 2] */
    float   *buf_rope_s;        /* [rope_dim / 2] */
    float   *attn_scores;       /* [n_threads * max_seq] */
    e3_best_t *lm_best;         /* [ceil(draft_vocab / E3_LM_CHUNK)] */
    uint32_t lm_n_chunks;

    /* Quantized activation scratch buffers */
    uint8_t *xq_fc;
    uint8_t *xq_q;
    uint8_t *xq_k;
    uint8_t *xq_v;
    uint8_t *xq_o;
    uint8_t *xq_gate;
    uint8_t *xq_up;
    uint8_t *xq_down;
    uint8_t *xq_lm;
    size_t   xq_fc_bytes;

    /* Persistent worker pool */
    int      n_threads;
    int      caller_pin_cpu;    /* >= 0: temporary non-worker core for unpinned caller during burst */
    e3_worker_t workers[E3_MAX_THREADS];
    _Alignas(64) volatile uint32_t epoch;
    _Alignas(64) volatile uint32_t exited;
    uint32_t started;
    volatile uint32_t quit;

    /* Active job parameters */
    int            job_kind;
    const float   *job_h3x;
    float         *job_g_out;
    const int     *job_tokens;
    const float   *job_last_g;
    int            job_last_tok;
    uint32_t       job_m;
    uint32_t       job_pos0;
    int            job_k;
    int           *job_draft_toks;
    float         *job_draft_probs;

    /* Per-phase lock-free counters & readiness gates */
    _Alignas(64) volatile uint32_t gate;
    e3_counter_t   ph[E3_PH_CNT];
};

/* ------------------------------------------------------------------ Small helpers */

static int mul_size_ok(size_t a, size_t b, size_t *out) {
    return !__builtin_mul_overflow(a, b, out);
}

static int mul3_size_ok(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab = 0U;
    if (__builtin_mul_overflow(a, b, &ab)) return 0;
    return !__builtin_mul_overflow(ab, c, out);
}

static void *alloc64(size_t bytes) {
    if (bytes == 0U) bytes = 64U;
    size_t padded = 0U;
    if (__builtin_add_overflow(bytes, (size_t)63U, &padded)) return NULL;
    return aligned_alloc(64U, padded & ~(size_t)63U);
}

static inline void cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}

static inline void wait_ge(volatile uint32_t *p, uint32_t want) {
    while (__atomic_load_n(p, __ATOMIC_ACQUIRE) < want) cpu_relax();
}

static inline float fp16_bits_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, sizeof(v));
    return (float)v;
}

static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

void hex2_eagle3_tap_layers(uint32_t n_target_layers, uint32_t out[3]) {
    if (!out) return;
    if (n_target_layers == 0U) {
        out[0] = out[1] = out[2] = 0U;
        return;
    }
    out[0] = (n_target_layers > 2U) ? 2U : 0U;
    out[1] = n_target_layers / 2U;
    out[2] = (n_target_layers >= 3U) ? (n_target_layers - 3U) : (n_target_layers - 1U);
}

/* ------------------------------------------------------------------ NEON primitives */

static void load_emb_f16(const __fp16 * __restrict src, float * __restrict dst, uint32_t n) {
    uint32_t i = 0U;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; i + 8U <= n; i += 8U) {
        float16x8_t v = vld1q_f16(src + i);
        vst1q_f32(dst + i,      vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(dst + i + 4U, vcvt_f32_f16(vget_high_f16(v)));
    }
#endif
    for (; i < n; ++i) dst[i] = (float)src[i];
}

static void rmsnorm_f32(const float * __restrict x, const float * __restrict w,
                        float * __restrict out, uint32_t n, float eps) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    uint32_t i = 0U;
    for (; i + 16U <= n; i += 16U) {
        float32x4_t v0 = vld1q_f32(x + i);
        float32x4_t v1 = vld1q_f32(x + i + 4U);
        float32x4_t v2 = vld1q_f32(x + i + 8U);
        float32x4_t v3 = vld1q_f32(x + i + 12U);
        s0 = vfmaq_f32(s0, v0, v0);
        s1 = vfmaq_f32(s1, v1, v1);
        s2 = vfmaq_f32(s2, v2, v2);
        s3 = vfmaq_f32(s3, v3, v3);
    }
    float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0U;
    for (; i + 16U <= n; i += 16U) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 4U);
        float32x4_t x2 = vld1q_f32(x + i + 8U);
        float32x4_t x3 = vld1q_f32(x + i + 12U);
        float32x4_t w0 = vld1q_f32(w + i);
        float32x4_t w1 = vld1q_f32(w + i + 4U);
        float32x4_t w2 = vld1q_f32(w + i + 8U);
        float32x4_t w3 = vld1q_f32(w + i + 12U);
        vst1q_f32(out + i,       vmulq_f32(vmulq_f32(x0, vinv), w0));
        vst1q_f32(out + i + 4U,  vmulq_f32(vmulq_f32(x1, vinv), w1));
        vst1q_f32(out + i + 8U,  vmulq_f32(vmulq_f32(x2, vinv), w2));
        vst1q_f32(out + i + 12U, vmulq_f32(vmulq_f32(x3, vinv), w3));
    }
    for (; i < n; ++i) out[i] = x[i] * inv * w[i];
}

static float dot_f32_neon(const float * __restrict a, const float * __restrict b, uint32_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    uint32_t i = 0U;
    for (; i + 16U <= n; i += 16U) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),       vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4U),  vld1q_f32(b + i + 4U));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8U),  vld1q_f32(b + i + 8U));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12U), vld1q_f32(b + i + 12U));
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

static float dot_f16_f32_neon(const __fp16 * __restrict w, const float * __restrict x, uint32_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    uint32_t i = 0U;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; i + 8U <= n; i += 8U) {
        float16x8_t wh = vld1q_f16(w + i);
        s0 = vfmaq_f32(s0, vcvt_f32_f16(vget_low_f16(wh)),  vld1q_f32(x + i));
        s1 = vfmaq_f32(s1, vcvt_f32_f16(vget_high_f16(wh)), vld1q_f32(x + i + 4U));
    }
#endif
    float acc = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) acc += (float)w[i] * x[i];
    return acc;
}

static float dot_bf16_f32_neon(const uint16_t * __restrict w, const float * __restrict x, uint32_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    uint32_t i = 0U;
    for (; i + 8U <= n; i += 8U) {
        uint16x8_t raw = vld1q_u16(w + i);
        float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
        s0 = vfmaq_f32(s0, w0, vld1q_f32(x + i));
        s1 = vfmaq_f32(s1, w1, vld1q_f32(x + i + 4U));
    }
    float acc = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) acc += bf16_bits_to_f32(w[i]) * x[i];
    return acc;
}

static inline float mat_row_dot(const e3_mat_t *m, uint32_t row,
                                const float *x_f32, const void *x_q) {
    const uint8_t *rp = m->data + (size_t)row * m->row_bytes;
    if (m->act_type >= 0) {
        float s = 0.0f;
        hex2_q_vec_dot(m->type, (int)m->cols, &s, rp, x_q);
        return s;
    }
    if (m->type == HEX2_T_F32)  return dot_f32_neon((const float *)rp, x_f32, m->cols);
    if (m->type == HEX2_T_F16)  return dot_f16_f32_neon((const __fp16 *)rp, x_f32, m->cols);
    if (m->type == HEX2_T_BF16) return dot_bf16_f32_neon((const uint16_t *)rp, x_f32, m->cols);
    return 0.0f;
}

static void apply_rope_head(float * __restrict h, uint32_t rope_dim,
                            const float * __restrict ctab, const float * __restrict stab,
                            int neox) {
    const uint32_t half = rope_dim >> 1;
    if (!neox) {
        for (uint32_t i = 0U; i < half; ++i) {
            const float c = ctab[i], s = stab[i];
            const float x0 = h[2U * i];
            const float x1 = h[2U * i + 1U];
            h[2U * i]      = x0 * c - x1 * s;
            h[2U * i + 1U] = x1 * c + x0 * s;
        }
    } else {
        for (uint32_t i = 0U; i < half; ++i) {
            const float c = ctab[i], s = stab[i];
            const float x0 = h[i];
            const float x1 = h[i + half];
            h[i]        = x0 * c - x1 * s;
            h[i + half] = x1 * c + x0 * s;
        }
    }
}

/* ------------------------------------------------------------------ GGUF metadata parser */

typedef struct {
    const uint8_t *p, *end;
    int bad;
} e3_cur_t;

static int cur_take(e3_cur_t *c, void *dst, size_t n) {
    if (c->bad || (size_t)(c->end - c->p) < n) { c->bad = 1; return -1; }
    if (dst) memcpy(dst, c->p, n);
    c->p += n;
    return 0;
}

static uint32_t cur_u32(e3_cur_t *c) { uint32_t v = 0U; cur_take(c, &v, 4U); return v; }
static int32_t  cur_i32(e3_cur_t *c) { int32_t  v = 0;  cur_take(c, &v, 4U); return v; }
static uint64_t cur_u64(e3_cur_t *c) { uint64_t v = 0U; cur_take(c, &v, 8U); return v; }
static float    cur_f32(e3_cur_t *c) { float    v = 0.0f; cur_take(c, &v, 4U); return v; }
static uint8_t  cur_u8(e3_cur_t *c)  { uint8_t  v = 0U; cur_take(c, &v, 1U); return v; }

static const char *cur_str(e3_cur_t *c, uint64_t *len) {
    *len = cur_u64(c);
    const char *s = (const char *)c->p;
    if (cur_take(c, NULL, (size_t)*len) != 0) { *len = 0U; return NULL; }
    return s;
}

static size_t e3_scalar_bytes(uint32_t t) {
    switch (t) {
        case E3_V_U8: case E3_V_I8: case E3_V_BOOL: return 1U;
        case E3_V_U16: case E3_V_I16: return 2U;
        case E3_V_U32: case E3_V_I32: case E3_V_F32: return 4U;
        case E3_V_U64: case E3_V_I64: case E3_V_F64: return 8U;
        default: return 0U;
    }
}

static void cur_skip(e3_cur_t *c, uint32_t t, int depth) {
    if (t == E3_V_STR) { uint64_t n; (void)cur_str(c, &n); return; }
    if (t == E3_V_ARR) {
        const uint32_t et = cur_u32(c);
        const uint64_t n = cur_u64(c);
        if (depth > 2 || et >= E3_V_COUNT) { c->bad = 1; return; }
        const size_t sb = e3_scalar_bytes(et);
        if (sb) {
            if (n > (uint64_t)(c->end - c->p) / sb) { c->bad = 1; return; }
            c->p += n * sb;
            return;
        }
        for (uint64_t i = 0U; i < n && !c->bad; ++i) cur_skip(c, et, depth + 1);
        return;
    }
    const size_t sb = e3_scalar_bytes(t);
    if (!sb) { c->bad = 1; return; }
    cur_take(c, NULL, sb);
}

static int kv_eq(const char *k, uint64_t kn, const char *want) {
    const size_t wn = strlen(want);
    return kn == wn && memcmp(k, want, wn) == 0;
}

static uint32_t read_uint_kv(e3_cur_t *c, uint32_t t, int *ok) {
    *ok = 1;
    if (t == E3_V_U32) return cur_u32(c);
    if (t == E3_V_I32) { int32_t v = cur_i32(c); return v >= 0 ? (uint32_t)v : 0U; }
    if (t == E3_V_U64) return (uint32_t)cur_u64(c);
    *ok = 0;
    cur_skip(c, t, 0);
    return 0U;
}

static int parse_eagle3_kv(hex2_eagle3_t *ctx) {
    e3_cur_t c = { ctx->map, ctx->map + ctx->map_size, 0 };
    const uint32_t magic = cur_u32(&c);
    const uint32_t ver   = cur_u32(&c);
    const uint64_t nt    = cur_u64(&c);
    const uint64_t nkv   = cur_u64(&c);
    (void)nt;
    if (c.bad || magic != E3_GGUF_MAGIC || ver < 2U || ver > 3U) return -1;

    for (uint64_t i = 0U; i < nkv && !c.bad; ++i) {
        uint64_t kn = 0U;
        const char *k = cur_str(&c, &kn);
        const uint32_t t = cur_u32(&c);
        if (c.bad) break;

        int ok = 0;
        if (kv_eq(k, kn, "eagle3.target_hidden_size")) {
            uint32_t v = read_uint_kv(&c, t, &ok);
            if (ok) ctx->info.target_hidden_size = v;
        } else if (kv_eq(k, kn, "eagle3.embedding_length")) {
            uint32_t v = read_uint_kv(&c, t, &ok);
            if (ok) ctx->info.hidden_size = v;
        } else if (kv_eq(k, kn, "eagle3.feed_forward_length")) {
            uint32_t v = read_uint_kv(&c, t, &ok);
            if (ok) ctx->info.ffn_size = v;
        } else if (kv_eq(k, kn, "eagle3.block_count")) {
            uint32_t v = read_uint_kv(&c, t, &ok);
            if (ok) ctx->info.n_layers = v;
        } else if (kv_eq(k, kn, "eagle3.attention.head_count")) {
            uint32_t v = read_uint_kv(&c, t, &ok);
            if (ok) ctx->info.n_heads = v;
        } else if (kv_eq(k, kn, "eagle3.attention.head_count_kv")) {
            uint32_t v = read_uint_kv(&c, t, &ok);
            if (ok) ctx->info.n_kv_heads = v;
        } else if (kv_eq(k, kn, "eagle3.attention.key_length")) {
            uint32_t v = read_uint_kv(&c, t, &ok);
            if (ok) ctx->info.head_dim = v;
        } else if (kv_eq(k, kn, "eagle3.rope.dimension_count")) {
            uint32_t v = read_uint_kv(&c, t, &ok);
            if (ok) ctx->info.rope_dim = v;
        } else if (kv_eq(k, kn, "eagle3.rope.freq_base") && t == E3_V_F32) {
            ctx->info.rope_freq_base = cur_f32(&c);
        } else if (kv_eq(k, kn, "eagle3.attention.layer_norm_rms_epsilon") && t == E3_V_F32) {
            ctx->info.rms_eps = cur_f32(&c);
        } else if (kv_eq(k, kn, "eagle3.norm_before_residual") && t == E3_V_BOOL) {
            ctx->info.norm_before_residual = cur_u8(&c) != 0U;
        } else if (kv_eq(k, kn, "eagle3.norm_before_fc") && t == E3_V_BOOL) {
            ctx->info.norm_before_fc = cur_u8(&c) != 0U;
        } else if (kv_eq(k, kn, "eagle3.rope.scaling.type") && t == E3_V_STR) {
            uint64_t sl = 0U;
            const char *s = cur_str(&c, &sl);
            ctx->rope_scaling_is_linear = (s && sl == 6U && memcmp(s, "linear", 6U) == 0) ? 1 : 0;
        } else if (kv_eq(k, kn, "eagle3.rope.scaling.factor") && t == E3_V_F32) {
            ctx->rope_scaling_factor = cur_f32(&c);
        } else if (kv_eq(k, kn, "eagle3.target_layers") && t == E3_V_ARR) {
            const uint32_t et = cur_u32(&c);
            const uint64_t n = cur_u64(&c);
            if ((et == E3_V_U32 || et == E3_V_I32) && n == 3U) {
                for (int j = 0; j < 3; ++j)
                    ctx->info.tap_layers[j] = (et == E3_V_U32) ? cur_u32(&c) : (uint32_t)cur_i32(&c);
                ctx->has_tap_layers_kv = 1;
                ctx->info.has_tap_layers_kv = 1;
            } else {
                const size_t sb = e3_scalar_bytes(et);
                if (!sb || n > (uint64_t)(c.end - c.p) / sb) { c.bad = 1; break; }
                c.p += n * sb;
            }
        } else {
            cur_skip(&c, t, 0);
        }
    }
    return c.bad ? -1 : 0;
}

/* ------------------------------------------------------------------ Tensor binding */

static int bind_mat(const hex2_eagle3_t *ctx, const char *name,
                    uint32_t expect_cols, uint32_t expect_rows, e3_mat_t *out) {
    const hex2_gguf_tensor_t *t = hex2_gguf_find(&ctx->gguf, name);
    if (!t) {
        fprintf(stderr, "eagle3: missing required tensor '%s'\n", name);
        return -1;
    }
    if (t->n_dims != 2U) {
        fprintf(stderr, "eagle3: tensor '%s' has %u dims (expected 2)\n", name, t->n_dims);
        return -1;
    }
    const uint32_t cols = (uint32_t)t->ne[0];
    const uint32_t rows = (uint32_t)t->ne[1];
    if ((expect_cols && cols != expect_cols) || (expect_rows && rows != expect_rows)) {
        fprintf(stderr, "eagle3: tensor '%s' shape [%u, %u] != expected [%u, %u]\n",
                name, cols, rows, expect_cols, expect_rows);
        return -1;
    }
    const int at = hex2_q_act_type(t->type);
    if (at < 0 && t->type != HEX2_T_F32 && t->type != HEX2_T_F16 && t->type != HEX2_T_BF16) {
        fprintf(stderr, "eagle3: tensor '%s' has unsupported type %d (%s)\n",
                name, t->type, hex2_q_type_name(t->type));
        return -1;
    }
    const size_t rb = hex2_q_row_size(t->type, (int64_t)cols);
    if (!rb) {
        fprintf(stderr, "eagle3: tensor '%s' invalid row size (cols=%u type=%d)\n",
                name, cols, t->type);
        return -1;
    }
    const uint64_t total_bytes = (uint64_t)rb * (uint64_t)rows;
    const uint64_t abs_off = ctx->gguf.data_offset + t->offset;
    if (abs_off > ctx->map_size || total_bytes > ctx->map_size - abs_off) {
        fprintf(stderr, "eagle3: tensor '%s' extends beyond end of file\n", name);
        return -1;
    }
    out->data      = ctx->map + abs_off;
    out->type      = t->type;
    out->act_type  = at;
    out->cols      = cols;
    out->rows      = rows;
    out->row_bytes = rb;
    return 0;
}

static float *load_vec_f32(const hex2_eagle3_t *ctx, const char *name,
                           uint32_t expect_n, int required) {
    const hex2_gguf_tensor_t *t = hex2_gguf_find(&ctx->gguf, name);
    if (!t) {
        if (required) fprintf(stderr, "eagle3: missing required tensor '%s'\n", name);
        return NULL;
    }
    if (t->n_dims != 1U || (uint32_t)t->ne[0] != expect_n) {
        fprintf(stderr, "eagle3: tensor '%s' shape mismatch (got %lld, want %u)\n",
                name, (long long)t->ne[0], expect_n);
        return NULL;
    }
    const size_t elem_sz = (t->type == HEX2_T_F32) ? 4U
                         : (t->type == HEX2_T_F16 || t->type == HEX2_T_BF16) ? 2U : 0U;
    if (!elem_sz) {
        fprintf(stderr, "eagle3: tensor '%s' unsupported vec type %d\n", name, t->type);
        return NULL;
    }
    const uint64_t abs_off = ctx->gguf.data_offset + t->offset;
    const uint64_t bytes = (uint64_t)expect_n * (uint64_t)elem_sz;
    if (abs_off > ctx->map_size || bytes > ctx->map_size - abs_off) {
        fprintf(stderr, "eagle3: tensor '%s' extends beyond end of file\n", name);
        return NULL;
    }
    float *buf = (float *)alloc64((size_t)expect_n * sizeof(float));
    if (!buf) return NULL;
    const uint8_t *src = ctx->map + abs_off;
    if (t->type == HEX2_T_F32) {
        memcpy(buf, src, (size_t)expect_n * sizeof(float));
    } else if (t->type == HEX2_T_F16) {
        for (uint32_t i = 0U; i < expect_n; ++i) {
            uint16_t h = 0U;
            memcpy(&h, src + (size_t)i * 2U, 2U);
            buf[i] = fp16_bits_to_f32(h);
        }
    } else {
        for (uint32_t i = 0U; i < expect_n; ++i) {
            uint16_t b = 0U;
            memcpy(&b, src + (size_t)i * 2U, 2U);
            buf[i] = bf16_bits_to_f32(b);
        }
    }
    return buf;
}

static int load_d2t(hex2_eagle3_t *ctx) {
    const uint32_t dv = ctx->info.draft_vocab;
    const uint32_t tv = ctx->info.target_vocab;
    ctx->d2t = (uint32_t *)alloc64((size_t)dv * sizeof(uint32_t));
    if (!ctx->d2t) return -1;

    const hex2_gguf_tensor_t *t = hex2_gguf_find(&ctx->gguf, "d2t");
    if (!t) {
        if (dv != tv) {
            fprintf(stderr, "eagle3: missing 'd2t' tensor with draft_vocab=%u != target_vocab=%u\n", dv, tv);
            return -1;
        }
        for (uint32_t i = 0U; i < dv; ++i) ctx->d2t[i] = i;
        ctx->info.d2t_was_delta = 0;
        return 0;
    }
    if (t->n_dims != 1U || (uint32_t)t->ne[0] != dv) {
        fprintf(stderr, "eagle3: 'd2t' shape [%lld] != draft_vocab %u\n", (long long)t->ne[0], dv);
        return -1;
    }
    size_t elem_sz = 0U;
    if (t->type == E3_GGML_TYPE_I64) elem_sz = 8U;
    else if (t->type == E3_GGML_TYPE_I32) elem_sz = 4U;
    else {
        fprintf(stderr, "eagle3: 'd2t' unsupported type %d (expected I32=26 or I64=27)\n", t->type);
        return -1;
    }
    const uint64_t abs_off = ctx->gguf.data_offset + t->offset;
    const uint64_t bytes = (uint64_t)dv * (uint64_t)elem_sz;
    if (abs_off > ctx->map_size || bytes > ctx->map_size - abs_off) {
        fprintf(stderr, "eagle3: 'd2t' extends beyond end of file\n");
        return -1;
    }
    const uint8_t *raw = ctx->map + abs_off;

    /* Check whether GGUF stores direct target IDs (llama.cpp standard: strictly increasing
     * values in [0, target_vocab)) or HF-style deltas (target_id = i + raw[i]). */
    int direct_ok = 1;
    int delta_ok = 1;
    int64_t prev_direct = -1;
    int64_t prev_delta = -1;
    for (uint32_t i = 0U; i < dv; ++i) {
        int64_t v = 0;
        if (elem_sz == 8U) {
            memcpy(&v, raw + (size_t)i * 8U, 8U);
        } else {
            int32_t v32 = 0;
            memcpy(&v32, raw + (size_t)i * 4U, 4U);
            v = (int64_t)v32;
        }
        if (v < 0 || (uint64_t)v >= (uint64_t)tv || v <= prev_direct) direct_ok = 0;
        prev_direct = v;

        const int64_t d = (int64_t)i + v;
        if (d < 0 || (uint64_t)d >= (uint64_t)tv || d <= prev_delta) delta_ok = 0;
        prev_delta = d;
    }

    if (!direct_ok && !delta_ok) {
        fprintf(stderr, "eagle3: 'd2t' fails validation for both direct and delta encoding (target_vocab=%u)\n", tv);
        return -1;
    }
    const int use_delta = (!direct_ok && delta_ok);
    ctx->info.d2t_was_delta = use_delta;
    for (uint32_t i = 0U; i < dv; ++i) {
        int64_t v = 0;
        if (elem_sz == 8U) {
            memcpy(&v, raw + (size_t)i * 8U, 8U);
        } else {
            int32_t v32 = 0;
            memcpy(&v32, raw + (size_t)i * 4U, 4U);
            v = (int64_t)v32;
        }
        ctx->d2t[i] = (uint32_t)(use_delta ? ((int64_t)i + v) : v);
    }
    return 0;
}

/* ------------------------------------------------------------------ Parallel execution kernels */

static inline uint32_t claim_range(volatile uint32_t *c, uint32_t end, uint32_t step) {
    uint32_t cur = __atomic_load_n(c, __ATOMIC_RELAXED);
    for (;;) {
        if (cur >= end) return end;
        const uint32_t nxt = (cur + step < end) ? (cur + step) : end;
        if (__atomic_compare_exchange_n(c, &cur, nxt, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            return cur;
    }
}

static void quant_if_needed(const e3_mat_t *m, const float *x, uint8_t *xq) {
    if (m->act_type >= 0) hex2_q_quantize(m->act_type, x, xq, (int64_t)m->cols);
}

/* Worker routine for fusion projection: g_out[m, hidden_size] = fc @ h_3x[m, 3*target_hidden] */
static void run_fuse_job(hex2_eagle3_t *ctx, int tid) {
    const uint32_t M = ctx->job_m;
    const uint32_t dim = ctx->info.hidden_size;
    const uint32_t cols = ctx->w_fc.cols;
    const uint32_t fc_act = (ctx->w_fc.act_type >= 0) ? 1U : 0U;

    /* Process tokens in tiles of up to 8 so fc.weight is reused across tokens in L1/L2 */
    const uint32_t tile_max = 8U;
    uint32_t gate_idx = 0U;
    uint32_t base = 0U;
    for (uint32_t m0 = 0U; m0 < M; m0 += tile_max) {
        const uint32_t mt = (M - m0 < tile_max) ? (M - m0) : tile_max;
        const uint32_t end = base + dim;
        if (tid == 0) {
            if (fc_act) {
                for (uint32_t t = 0U; t < mt; ++t) {
                    const float *src = ctx->job_h3x + (size_t)(m0 + t) * cols;
                    hex2_q_quantize(ctx->w_fc.act_type, src,
                                    ctx->xq_fc + (size_t)t * ctx->xq_fc_bytes, (int64_t)cols);
                }
            }
            __atomic_store_n(&ctx->gate, ++gate_idx, __ATOMIC_RELEASE);
        } else {
            wait_ge(&ctx->gate, ++gate_idx);
        }

        e3_counter_t *c = &ctx->ph[E3_PH_QKV];
        for (;;) {
            const uint32_t g0 = claim_range(&c->claim, end, E3_ROW_CHUNK);
            if (g0 >= end) break;
            const uint32_t r0 = g0 - base;
            const uint32_t r1 = (r0 + E3_ROW_CHUNK < dim) ? (r0 + E3_ROW_CHUNK) : dim;
            for (uint32_t r = r0; r < r1; ++r) {
                for (uint32_t t = 0U; t < mt; ++t) {
                    const float *src = ctx->job_h3x + (size_t)(m0 + t) * cols;
                    const void *xq = fc_act ? (const void *)(ctx->xq_fc + (size_t)t * ctx->xq_fc_bytes) : NULL;
                    ctx->job_g_out[(size_t)(m0 + t) * dim + r] = mat_row_dot(&ctx->w_fc, r, src, xq);
                }
            }
            __atomic_add_fetch(&c->done, r1 - r0, __ATOMIC_ACQ_REL);
        }
        wait_ge(&c->done, end);
        base = end;
    }
}

/* Execute one 1-layer EAGLE-3 forward step at KV position `pos`, with optional 32K LM-head.
 * Monotonic cumulative phase bases guarantee zero deadlocks or races even with late-waking workers. */
static void run_one_layer_step(hex2_eagle3_t *ctx, int tid, uint32_t *gate_seq,
                               uint32_t ph_base[E3_PH_CNT],
                               uint32_t pos, int need_logits) {
    const uint32_t dim    = ctx->info.hidden_size;
    const uint32_t ffn    = ctx->info.ffn_size;
    const uint32_t nh     = ctx->info.n_heads;
    const uint32_t nkv    = ctx->info.n_kv_heads;
    const uint32_t hd     = ctx->info.head_dim;
    const uint32_t q_dim  = nh * hd;
    const uint32_t kv_dim = nkv * hd;
    const uint32_t qkv_rows = q_dim + 2U * kv_dim;
    const uint32_t rdim   = ctx->info.rope_dim;
    const uint32_t dv     = ctx->info.draft_vocab;
    const float    eps    = ctx->info.rms_eps;

    /* ---- Phase 0 -> 1: Dual RMSNorm + concat [norm_e(e), norm_g(g)] + fused QKV matvec */
    if (tid == 0) {
        rmsnorm_f32(ctx->buf_e, ctx->attn_norm,   ctx->buf_cat,       dim, eps);
        rmsnorm_f32(ctx->buf_g, ctx->attn_norm_2, ctx->buf_cat + dim, dim, eps);
        if (ctx->info.norm_before_residual)
            memcpy(ctx->buf_res, ctx->buf_cat + dim, (size_t)dim * sizeof(float));
        else
            memcpy(ctx->buf_res, ctx->buf_g, (size_t)dim * sizeof(float));

        quant_if_needed(&ctx->w_q, ctx->buf_cat, ctx->xq_q);
        if (ctx->w_k.act_type >= 0 && ctx->w_k.act_type != ctx->w_q.act_type)
            quant_if_needed(&ctx->w_k, ctx->buf_cat, ctx->xq_k);
        if (ctx->w_v.act_type >= 0 && ctx->w_v.act_type != ctx->w_q.act_type &&
            ctx->w_v.act_type != ctx->w_k.act_type)
            quant_if_needed(&ctx->w_v, ctx->buf_cat, ctx->xq_v);

        /* Precompute RoPE sin/cos once for this position */
        const uint32_t half = rdim >> 1;
        for (uint32_t i = 0U; i < half; ++i) {
            const float ang = (float)pos * ctx->inv_freq[i];
            ctx->buf_rope_c[i] = cosf(ang);
            ctx->buf_rope_s[i] = sinf(ang);
        }
        __atomic_store_n(&ctx->gate, ++(*gate_seq), __ATOMIC_RELEASE);
    } else {
        wait_ge(&ctx->gate, ++(*gate_seq));
    }

    const void *xq_q = ctx->xq_q;
    const void *xq_k = (ctx->w_k.act_type == ctx->w_q.act_type) ? ctx->xq_q : ctx->xq_k;
    const void *xq_v = (ctx->w_v.act_type == ctx->w_q.act_type) ? ctx->xq_q
                     : (ctx->w_v.act_type == ctx->w_k.act_type) ? ctx->xq_k : ctx->xq_v;

    {
        e3_counter_t *c = &ctx->ph[E3_PH_QKV];
        const uint32_t base = ph_base[E3_PH_QKV];
        const uint32_t end  = base + qkv_rows;
        for (;;) {
            const uint32_t g0 = claim_range(&c->claim, end, E3_ROW_CHUNK);
            if (g0 >= end) break;
            const uint32_t r0 = g0 - base;
            const uint32_t r1 = (r0 + E3_ROW_CHUNK < qkv_rows) ? (r0 + E3_ROW_CHUNK) : qkv_rows;
            for (uint32_t r = r0; r < r1; ++r) {
                if (r < q_dim) {
                    ctx->buf_q[r] = mat_row_dot(&ctx->w_q, r, ctx->buf_cat, xq_q);
                } else if (r < q_dim + kv_dim) {
                    ctx->buf_k[r - q_dim] = mat_row_dot(&ctx->w_k, r - q_dim, ctx->buf_cat, xq_k);
                } else {
                    ctx->buf_v[r - q_dim - kv_dim] = mat_row_dot(&ctx->w_v, r - q_dim - kv_dim, ctx->buf_cat, xq_v);
                }
            }
            __atomic_add_fetch(&c->done, r1 - r0, __ATOMIC_ACQ_REL);
        }
        wait_ge(&c->done, end);
        ph_base[E3_PH_QKV] = end;
    }

    /* ---- Phase 2: RoPE on K + store KV[pos], then parallel RoPE on Q + causal GQA */
    if (tid == 0) {
        for (uint32_t kh = 0U; kh < nkv; ++kh)
            apply_rope_head(ctx->buf_k + (size_t)kh * hd, rdim, ctx->buf_rope_c, ctx->buf_rope_s, ctx->rope_neox);
        memcpy(ctx->k_cache + (size_t)pos * kv_dim, ctx->buf_k, (size_t)kv_dim * sizeof(float));
        memcpy(ctx->v_cache + (size_t)pos * kv_dim, ctx->buf_v, (size_t)kv_dim * sizeof(float));
        __atomic_store_n(&ctx->gate, ++(*gate_seq), __ATOMIC_RELEASE);
    } else {
        wait_ge(&ctx->gate, ++(*gate_seq));
    }

    {
        e3_counter_t *c = &ctx->ph[E3_PH_ATTN];
        const uint32_t base = ph_base[E3_PH_ATTN];
        const uint32_t end  = base + nh;
        const uint32_t rep  = nh / nkv;
        const uint32_t span = pos + 1U;
        const float scale   = 1.0f / sqrtf((float)hd);
        float *scores       = ctx->attn_scores + (size_t)tid * ctx->info.max_seq;

        for (;;) {
            const uint32_t g0 = claim_range(&c->claim, end, E3_HEAD_CHUNK);
            if (g0 >= end) break;
            const uint32_t h0 = g0 - base;
            const uint32_t h1 = (h0 + E3_HEAD_CHUNK < nh) ? (h0 + E3_HEAD_CHUNK) : nh;
            for (uint32_t h = h0; h < h1; ++h) {
                float *qh = ctx->buf_q + (size_t)h * hd;
                apply_rope_head(qh, rdim, ctx->buf_rope_c, ctx->buf_rope_s, ctx->rope_neox);

                const uint32_t kh = h / rep;
                const size_t kh_off = (size_t)kh * hd;
                float mx = -3.0e38f;
                for (uint32_t t = 0U; t < span; ++t) {
                    const float *kt = ctx->k_cache + (size_t)t * kv_dim + kh_off;
                    const float s = dot_f32_neon(qh, kt, hd) * scale;
                    scores[t] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (uint32_t t = 0U; t < span; ++t) {
                    const float w = expf(scores[t] - mx);
                    scores[t] = w;
                    sum += w;
                }
                const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

                float *oh = ctx->buf_attn + (size_t)h * hd;
                memset(oh, 0, (size_t)hd * sizeof(float));
                for (uint32_t t = 0U; t < span; ++t) {
                    const float w = scores[t] * inv_s;
                    const float *vt = ctx->v_cache + (size_t)t * kv_dim + kh_off;
                    const float32x4_t vw = vdupq_n_f32(w);
                    uint32_t d = 0U;
                    for (; d + 4U <= hd; d += 4U) {
                        float32x4_t acc = vld1q_f32(oh + d);
                        acc = vfmaq_f32(acc, vld1q_f32(vt + d), vw);
                        vst1q_f32(oh + d, acc);
                    }
                    for (; d < hd; ++d) oh[d] += w * vt[d];
                }
            }
            __atomic_add_fetch(&c->done, h1 - h0, __ATOMIC_ACQ_REL);
        }
        wait_ge(&c->done, end);
        ph_base[E3_PH_ATTN] = end;
    }

    /* ---- Phase 3: attn_output projection + residual add (h = res + attn_output @ buf_attn) */
    if (tid == 0) {
        quant_if_needed(&ctx->w_o, ctx->buf_attn, ctx->xq_o);
        __atomic_store_n(&ctx->gate, ++(*gate_seq), __ATOMIC_RELEASE);
    } else {
        wait_ge(&ctx->gate, ++(*gate_seq));
    }

    {
        e3_counter_t *c = &ctx->ph[E3_PH_O];
        const uint32_t base = ph_base[E3_PH_O];
        const uint32_t end  = base + dim;
        for (;;) {
            const uint32_t g0 = claim_range(&c->claim, end, E3_ROW_CHUNK);
            if (g0 >= end) break;
            const uint32_t r0 = g0 - base;
            const uint32_t r1 = (r0 + E3_ROW_CHUNK < dim) ? (r0 + E3_ROW_CHUNK) : dim;
            for (uint32_t r = r0; r < r1; ++r)
                ctx->buf_h[r] = ctx->buf_res[r] + mat_row_dot(&ctx->w_o, r, ctx->buf_attn, ctx->xq_o);
            __atomic_add_fetch(&c->done, r1 - r0, __ATOMIC_ACQ_REL);
        }
        wait_ge(&c->done, end);
        ph_base[E3_PH_O] = end;
    }

    /* ---- Phase 4: FFN norm + fused SwiGLU (silu(gate) * up) */
    if (tid == 0) {
        rmsnorm_f32(ctx->buf_h, ctx->ffn_norm, ctx->buf_hn, dim, eps);
        quant_if_needed(&ctx->w_gate, ctx->buf_hn, ctx->xq_gate);
        if (ctx->w_up.act_type >= 0 && ctx->w_up.act_type != ctx->w_gate.act_type)
            quant_if_needed(&ctx->w_up, ctx->buf_hn, ctx->xq_up);
        __atomic_store_n(&ctx->gate, ++(*gate_seq), __ATOMIC_RELEASE);
    } else {
        wait_ge(&ctx->gate, ++(*gate_seq));
    }

    {
        const void *xq_up = (ctx->w_up.act_type == ctx->w_gate.act_type) ? ctx->xq_gate : ctx->xq_up;
        e3_counter_t *c = &ctx->ph[E3_PH_GU];
        const uint32_t base = ph_base[E3_PH_GU];
        const uint32_t end  = base + ffn;
        for (;;) {
            const uint32_t g0 = claim_range(&c->claim, end, E3_ROW_CHUNK);
            if (g0 >= end) break;
            const uint32_t r0 = g0 - base;
            const uint32_t r1 = (r0 + E3_ROW_CHUNK < ffn) ? (r0 + E3_ROW_CHUNK) : ffn;
            for (uint32_t r = r0; r < r1; ++r) {
                const float g = mat_row_dot(&ctx->w_gate, r, ctx->buf_hn, ctx->xq_gate);
                const float u = mat_row_dot(&ctx->w_up,   r, ctx->buf_hn, xq_up);
                ctx->buf_ffn[r] = silu_f32(g) * u;
            }
            __atomic_add_fetch(&c->done, r1 - r0, __ATOMIC_ACQ_REL);
        }
        wait_ge(&c->done, end);
        ph_base[E3_PH_GU] = end;
    }

    /* ---- Phase 5: ffn_down + residual add (h_out = h + ffn_down @ buf_ffn) */
    if (tid == 0) {
        quant_if_needed(&ctx->w_down, ctx->buf_ffn, ctx->xq_down);
        __atomic_store_n(&ctx->gate, ++(*gate_seq), __ATOMIC_RELEASE);
    } else {
        wait_ge(&ctx->gate, ++(*gate_seq));
    }

    {
        e3_counter_t *c = &ctx->ph[E3_PH_DN];
        const uint32_t base = ph_base[E3_PH_DN];
        const uint32_t end  = base + dim;
        for (;;) {
            const uint32_t g0 = claim_range(&c->claim, end, E3_ROW_CHUNK);
            if (g0 >= end) break;
            const uint32_t r0 = g0 - base;
            const uint32_t r1 = (r0 + E3_ROW_CHUNK < dim) ? (r0 + E3_ROW_CHUNK) : dim;
            for (uint32_t r = r0; r < r1; ++r)
                ctx->buf_hout[r] = ctx->buf_h[r] + mat_row_dot(&ctx->w_down, r, ctx->buf_ffn, ctx->xq_down);
            __atomic_add_fetch(&c->done, r1 - r0, __ATOMIC_ACQ_REL);
        }
        wait_ge(&c->done, end);
        ph_base[E3_PH_DN] = end;
    }

    if (!need_logits) return;

    /* ---- Phase 6: output_norm + 32K draft LM-head with lock-free per-chunk argmax */
    if (tid == 0) {
        rmsnorm_f32(ctx->buf_hout, ctx->output_norm, ctx->buf_hfinal, dim, eps);
        quant_if_needed(&ctx->w_lm, ctx->buf_hfinal, ctx->xq_lm);
        __atomic_store_n(&ctx->gate, ++(*gate_seq), __ATOMIC_RELEASE);
    } else {
        wait_ge(&ctx->gate, ++(*gate_seq));
    }

    {
        e3_counter_t *c = &ctx->ph[E3_PH_LM];
        const uint32_t base = ph_base[E3_PH_LM];
        const uint32_t end  = base + dv;
        for (;;) {
            const uint32_t g0 = claim_range(&c->claim, end, E3_LM_CHUNK);
            if (g0 >= end) break;
            const uint32_t r0 = g0 - base;
            const uint32_t r1 = (r0 + E3_LM_CHUNK < dv) ? (r0 + E3_LM_CHUNK) : dv;
            const uint32_t cid = r0 / E3_LM_CHUNK;
            int bi = (int)r0;
            float bv = -3.0e38f;
            for (uint32_t r = r0; r < r1; ++r) {
                const float v = mat_row_dot(&ctx->w_lm, r, ctx->buf_hfinal, ctx->xq_lm);
                ctx->buf_logits[r] = v;
                if (v > bv) { bv = v; bi = (int)r; }
            }
            ctx->lm_best[cid].id  = bi;
            ctx->lm_best[cid].val = bv;
            __atomic_add_fetch(&c->done, r1 - r0, __ATOMIC_ACQ_REL);
        }
        wait_ge(&c->done, end);
        ph_base[E3_PH_LM] = end;
    }
}

static void run_prefill_job(hex2_eagle3_t *ctx, int tid) {
    const uint32_t M = ctx->job_m;
    const uint32_t dim = ctx->info.hidden_size;
    uint32_t gate_seq = 0U;
    uint32_t ph_base[E3_PH_CNT] = { 0 };

    /* Step 1: fuse h_3x[M] -> job_g_out[M] inside the same dispatch */
    const uint32_t cols = ctx->w_fc.cols;
    const uint32_t fc_act = (ctx->w_fc.act_type >= 0) ? 1U : 0U;
    const uint32_t tile_max = 8U;
    for (uint32_t m0 = 0U; m0 < M; m0 += tile_max) {
        const uint32_t mt = (M - m0 < tile_max) ? (M - m0) : tile_max;
        const uint32_t base = ph_base[E3_PH_QKV];
        const uint32_t end  = base + dim;
        if (tid == 0) {
            if (fc_act) {
                for (uint32_t t = 0U; t < mt; ++t) {
                    const float *src = ctx->job_h3x + (size_t)(m0 + t) * cols;
                    hex2_q_quantize(ctx->w_fc.act_type, src,
                                    ctx->xq_fc + (size_t)t * ctx->xq_fc_bytes, (int64_t)cols);
                }
            }
            __atomic_store_n(&ctx->gate, ++gate_seq, __ATOMIC_RELEASE);
        } else {
            wait_ge(&ctx->gate, ++gate_seq);
        }

        e3_counter_t *c = &ctx->ph[E3_PH_QKV];
        for (;;) {
            const uint32_t g0 = claim_range(&c->claim, end, E3_ROW_CHUNK);
            if (g0 >= end) break;
            const uint32_t r0 = g0 - base;
            const uint32_t r1 = (r0 + E3_ROW_CHUNK < dim) ? (r0 + E3_ROW_CHUNK) : dim;
            for (uint32_t r = r0; r < r1; ++r) {
                for (uint32_t t = 0U; t < mt; ++t) {
                    const float *src = ctx->job_h3x + (size_t)(m0 + t) * cols;
                    const void *xq = fc_act ? (const void *)(ctx->xq_fc + (size_t)t * ctx->xq_fc_bytes) : NULL;
                    ctx->job_g_out[(size_t)(m0 + t) * dim + r] = mat_row_dot(&ctx->w_fc, r, src, xq);
                }
            }
            __atomic_add_fetch(&c->done, r1 - r0, __ATOMIC_ACQ_REL);
        }
        wait_ge(&c->done, end);
        ph_base[E3_PH_QKV] = end;
    }

    /* Step 2: run 1-layer EAGLE-3 block for each position [pos0 .. pos0 + M - 1] */
    for (uint32_t i = 0U; i < M; ++i) {
        if (tid == 0) {
            const uint32_t tok = (uint32_t)ctx->job_tokens[i];
            load_emb_f16(ctx->target_emb + (size_t)tok * dim, ctx->buf_e, dim);
            memcpy(ctx->buf_g, ctx->job_g_out + (size_t)i * dim, (size_t)dim * sizeof(float));
        }
        run_one_layer_step(ctx, tid, &gate_seq, ph_base, ctx->job_pos0 + i, 0);
    }
}

static void run_propose_job(hex2_eagle3_t *ctx, int tid) {
    const uint32_t dim = ctx->info.hidden_size;
    const int K = ctx->job_k;
    uint32_t gate_seq = 0U;
    uint32_t ph_base[E3_PH_CNT] = { 0 };

    for (int s = 0; s < K; ++s) {
        if (tid == 0) {
            const uint32_t tok = (s == 0) ? (uint32_t)ctx->job_last_tok
                                          : (uint32_t)ctx->job_draft_toks[s - 1];
            load_emb_f16(ctx->target_emb + (size_t)tok * dim, ctx->buf_e, dim);
            if (s == 0) {
                memcpy(ctx->buf_g, ctx->job_last_g, (size_t)dim * sizeof(float));
            } else {
                /* Autoregressive EAGLE-3 feeds pre-output-norm h_out from previous draft step */
                memcpy(ctx->buf_g, ctx->buf_hout, (size_t)dim * sizeof(float));
            }
        }

        run_one_layer_step(ctx, tid, &gate_seq, ph_base, ctx->job_pos0 + (uint32_t)s, 1);

        if (tid == 0) {
            /* Save pre-output-norm trajectory for vtable on_accept rollback */
            if (s < E3_MAX_DRAFT)
                memcpy(ctx->spec_h + (size_t)s * dim, ctx->buf_hout, (size_t)dim * sizeof(float));

            int best_id = ctx->lm_best[0].id;
            float best_val = ctx->lm_best[0].val;
            for (uint32_t c = 1U; c < ctx->lm_n_chunks; ++c) {
                if (ctx->lm_best[c].val > best_val) {
                    best_val = ctx->lm_best[c].val;
                    best_id  = ctx->lm_best[c].id;
                }
            }
            ctx->job_draft_toks[s] = (int)ctx->d2t[best_id];

            /* Deterministic argmax drafting has point-mass proposal probability q(draft) = 1.0,
             * which is required for lossless rejection sampling in hex2_spec_verify_sample(). */
            if (ctx->job_draft_probs) ctx->job_draft_probs[s] = 1.0f;
        }
    }
}

static void run_step_job(hex2_eagle3_t *ctx, int tid) {
    const uint32_t dim = ctx->info.hidden_size;
    uint32_t gate_seq = 0U;
    uint32_t ph_base[E3_PH_CNT] = { 0 };
    if (tid == 0) {
        const uint32_t tok = (uint32_t)ctx->job_last_tok;
        load_emb_f16(ctx->target_emb + (size_t)tok * dim, ctx->buf_e, dim);
        memcpy(ctx->buf_g, ctx->job_last_g, (size_t)dim * sizeof(float));
    }
    run_one_layer_step(ctx, tid, &gate_seq, ph_base, ctx->job_pos0, 0);
}

static void worker_exec(hex2_eagle3_t *ctx, int tid) {
    if (ctx->job_kind == E3_JOB_FUSE)         run_fuse_job(ctx, tid);
    else if (ctx->job_kind == E3_JOB_PREFILL) run_prefill_job(ctx, tid);
    else if (ctx->job_kind == E3_JOB_PROPOSE) run_propose_job(ctx, tid);
    else if (ctx->job_kind == E3_JOB_STEP)    run_step_job(ctx, tid);
}

static void *worker_main(void *arg) {
    e3_worker_t *w = (e3_worker_t *)arg;
    hex2_eagle3_t *ctx = w->ctx;
    if (w->cpu > 0) {
        /* Never pin a worker to cpu0 (IRQ core). */
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(w->cpu, &set);
        (void)sched_setaffinity(0, sizeof(set), &set);
    }
    uint32_t seen = 0U;
    for (;;) {
        uint32_t ep;
        while ((ep = __atomic_load_n(&ctx->epoch, __ATOMIC_ACQUIRE)) == seen)
            syscall(SYS_futex, (uint32_t *)&ctx->epoch, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
        seen = ep;
        if (__atomic_load_n(&ctx->quit, __ATOMIC_ACQUIRE)) break;
        worker_exec(ctx, w->tid);
        __atomic_add_fetch(&ctx->exited, 1U, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void pool_dispatch(hex2_eagle3_t *ctx) {
    wait_ge(&ctx->exited, ctx->started);

    /* If caller is not already pinned to a single core, temporarily isolate it on its dedicated
     * non-worker Prime core for the duration of this burst, then restore its original affinity. */
    cpu_set_t orig_set;
    int restore_affinity = 0;
    if (ctx->n_threads > 1 && ctx->caller_pin_cpu > 0) {
        CPU_ZERO(&orig_set);
        if (sched_getaffinity(0, sizeof(orig_set), &orig_set) == 0 &&
            CPU_COUNT(&orig_set) > 1 && CPU_ISSET(ctx->caller_pin_cpu, &orig_set)) {
            cpu_set_t pin;
            CPU_ZERO(&pin);
            CPU_SET(ctx->caller_pin_cpu, &pin);
            if (sched_setaffinity(0, sizeof(pin), &pin) == 0) restore_affinity = 1;
        }
    }

    __atomic_store_n(&ctx->gate, 0U, __ATOMIC_RELAXED);
    for (int p = 0; p < E3_PH_CNT; ++p) {
        __atomic_store_n(&ctx->ph[p].claim, 0U, __ATOMIC_RELAXED);
        __atomic_store_n(&ctx->ph[p].done,  0U, __ATOMIC_RELAXED);
    }
    if (ctx->n_threads > 1) {
        ctx->started += (uint32_t)(ctx->n_threads - 1);
        __atomic_add_fetch(&ctx->epoch, 1U, __ATOMIC_ACQ_REL);
        syscall(SYS_futex, (uint32_t *)&ctx->epoch, FUTEX_WAKE_PRIVATE, ctx->n_threads, NULL, NULL, 0);
    }
    worker_exec(ctx, 0);
    wait_ge(&ctx->exited, ctx->started);

    if (restore_affinity) (void)sched_setaffinity(0, sizeof(orig_set), &orig_set);
}

static int pool_init(hex2_eagle3_t *ctx) {
    const long n_online_raw = sysconf(_SC_NPROCESSORS_ONLN);
    long n_online = n_online_raw;
    if (n_online < 1L) n_online = 1L;
    if (n_online > E3_MAX_THREADS) n_online = E3_MAX_THREADS;

    /* Default: use all non-cpu0 cores (17 on 18-core Oryon; 1 if single-core). */
    int want = (n_online > 1L) ? (int)(n_online - 1L) : 1;
    const char *env = getenv("HEX2_EAGLE3_THREADS");
    if (env && *env) {
        int v = atoi(env);
        if (v >= 1) want = v;
    }
    if (want > E3_MAX_THREADS) want = E3_MAX_THREADS;
    if (n_online > 1L && want > (int)(n_online - 1L)) want = (int)(n_online - 1L);
    if (want < 1) want = 1;

    /* Build worker CPU list keeping ALL workers strictly off cpu0.
     * On 18-core Oryon (cpu0-5 Perf, cpu6-17 Prime), place Prime cores first. */
    int cpus[E3_MAX_THREADS];
    int n_cand = 0;
    if (n_online_raw == 18L) {
        for (int c = 6; c < 18; ++c) cpus[n_cand++] = c;
        for (int c = 1; c < 6; ++c)  cpus[n_cand++] = c;
    } else {
        for (int c = 1; c < (int)n_online; ++c) cpus[n_cand++] = c;
    }

    /* Respect caller's existing affinity without mutating it permanently.
     * Reserve one dedicated non-worker core for caller_pin_cpu if caller is unpinned. */
    int caller_cpu = -1;
    ctx->caller_pin_cpu = -1;
    cpu_set_t cur_set;
    CPU_ZERO(&cur_set);
    if (sched_getaffinity(0, sizeof(cur_set), &cur_set) == 0 && CPU_COUNT(&cur_set) == 1) {
        for (int c = 0; c < (int)n_online; ++c) {
            if (CPU_ISSET(c, &cur_set)) { caller_cpu = c; break; }
        }
    } else if (n_cand > 0 && want > 1) {
        caller_cpu = cpus[0];
        ctx->caller_pin_cpu = cpus[0];
    }

    ctx->n_threads = want;
    ctx->info.n_threads = want;
    ctx->workers[0].ctx = ctx;
    ctx->workers[0].tid = 0;
    ctx->workers[0].cpu = caller_cpu;

    int ci = 0;
    for (int t = 1; t < want; ++t) {
        while (ci < n_cand && cpus[ci] == caller_cpu) ++ci;
        int target_cpu = (ci < n_cand) ? cpus[ci++] : -1;
        /* Guard: never pin a worker to cpu0 */
        if (target_cpu == 0) target_cpu = -1;
        ctx->workers[t].ctx = ctx;
        ctx->workers[t].tid = t;
        ctx->workers[t].cpu = target_cpu;
        if (pthread_create(&ctx->workers[t].th, NULL, worker_main, &ctx->workers[t]) != 0) {
            ctx->n_threads = t;
            ctx->info.n_threads = t;
            break;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ Public lifecycle API */

hex2_eagle3_t *hex2_eagle3_open(const char *gguf_path,
                                const __fp16 *target_emb,
                                uint32_t target_vocab,
                                uint32_t max_seq) {
    if (!gguf_path || !target_emb || target_vocab == 0U || max_seq == 0U) {
        fprintf(stderr, "eagle3: invalid open arguments\n");
        return NULL;
    }
    hex2_eagle3_t *ctx = (hex2_eagle3_t *)alloc64(sizeof(hex2_eagle3_t));
    if (!ctx) return NULL;
    memset(ctx, 0, sizeof(*ctx));

    ctx->target_emb            = target_emb;
    ctx->info.target_vocab     = target_vocab;
    ctx->info.max_seq          = max_seq;
    ctx->info.n_layers         = 1U;
    ctx->info.rms_eps          = 1e-5f;
    ctx->info.rope_freq_base   = 500000.0f;

    char err[256];
    if (hex2_gguf_open(gguf_path, &ctx->gguf, err, sizeof(err)) != 0) {
        fprintf(stderr, "eagle3: %s\n", err);
        hex2_eagle3_free(ctx);
        return NULL;
    }

    const int fd = open(gguf_path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb) != 0 || sb.st_size <= 0) {
        if (fd >= 0) close(fd);
        fprintf(stderr, "eagle3: cannot open %s\n", gguf_path);
        hex2_eagle3_free(ctx);
        return NULL;
    }
    ctx->map_size = (size_t)sb.st_size;
    void *m = mmap(NULL, ctx->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) {
        fprintf(stderr, "eagle3: mmap failed for %s\n", gguf_path);
        hex2_eagle3_free(ctx);
        return NULL;
    }
    ctx->map = (const uint8_t *)m;

    if (parse_eagle3_kv(ctx) != 0) {
        fprintf(stderr, "eagle3: failed to parse EAGLE-3 GGUF metadata\n");
        hex2_eagle3_free(ctx);
        return NULL;
    }

    /* Validate core 2D tensor metadata before inferring or dividing dimensions */
    const hex2_gguf_tensor_t *t_fc  = hex2_gguf_find(&ctx->gguf, "fc.weight");
    const hex2_gguf_tensor_t *t_lm  = hex2_gguf_find(&ctx->gguf, "output.weight");
    const hex2_gguf_tensor_t *t_q   = hex2_gguf_find(&ctx->gguf, "blk.0.attn_q.weight");
    const hex2_gguf_tensor_t *t_k   = hex2_gguf_find(&ctx->gguf, "blk.0.attn_k.weight");
    const hex2_gguf_tensor_t *t_gt  = hex2_gguf_find(&ctx->gguf, "blk.0.ffn_gate.weight");
    const hex2_gguf_tensor_t *core_2d[5] = { t_fc, t_lm, t_q, t_k, t_gt };
    for (int i = 0; i < 5; ++i) {
        if (!core_2d[i] || core_2d[i]->n_dims != 2U ||
            core_2d[i]->ne[0] <= 0 || core_2d[i]->ne[0] > (int64_t)UINT32_MAX ||
            core_2d[i]->ne[1] <= 0 || core_2d[i]->ne[1] > (int64_t)UINT32_MAX) {
            fprintf(stderr, "eagle3: GGUF missing or invalid core 2D EAGLE-3 tensor\n");
            hex2_eagle3_free(ctx);
            return NULL;
        }
    }
    if ((t_fc->ne[0] % 3) != 0) {
        fprintf(stderr, "eagle3: fc.weight cols (%lld) not divisible by 3\n", (long long)t_fc->ne[0]);
        hex2_eagle3_free(ctx);
        return NULL;
    }

    if (!ctx->info.hidden_size)        ctx->info.hidden_size = (uint32_t)t_fc->ne[1];
    if (!ctx->info.target_hidden_size) ctx->info.target_hidden_size = (uint32_t)(t_fc->ne[0] / 3);
    if (!ctx->info.ffn_size)           ctx->info.ffn_size = (uint32_t)t_gt->ne[1];
    ctx->info.draft_vocab = (uint32_t)t_lm->ne[1];

    const uint32_t q_dim  = (uint32_t)t_q->ne[1];
    const uint32_t kv_dim = (uint32_t)t_k->ne[1];
    if (!ctx->info.n_heads) ctx->info.n_heads = 32U;
    if (!ctx->info.head_dim) {
        if (ctx->info.n_heads == 0U || (q_dim % ctx->info.n_heads) != 0U) {
            fprintf(stderr, "eagle3: invalid head_count=%u for q_dim=%u\n", ctx->info.n_heads, q_dim);
            hex2_eagle3_free(ctx);
            return NULL;
        }
        ctx->info.head_dim = q_dim / ctx->info.n_heads;
    }
    if (ctx->info.head_dim == 0U) {
        fprintf(stderr, "eagle3: head_dim is 0\n");
        hex2_eagle3_free(ctx);
        return NULL;
    }
    if (!ctx->info.n_kv_heads) ctx->info.n_kv_heads = kv_dim / ctx->info.head_dim;
    if (!ctx->info.rope_dim)   ctx->info.rope_dim   = ctx->info.head_dim;

    if (ctx->info.n_layers != 1U ||
        ctx->info.target_hidden_size == 0U || ctx->info.target_hidden_size > UINT32_MAX / 3U ||
        ctx->info.hidden_size == 0U || ctx->info.hidden_size > UINT32_MAX / 2U ||
        ctx->info.ffn_size == 0U || ctx->info.draft_vocab == 0U ||
        ctx->info.n_heads == 0U || ctx->info.n_kv_heads == 0U ||
        (ctx->info.n_heads % ctx->info.n_kv_heads) != 0U ||
        (uint64_t)ctx->info.n_heads * (uint64_t)ctx->info.head_dim != (uint64_t)q_dim ||
        (uint64_t)ctx->info.n_kv_heads * (uint64_t)ctx->info.head_dim != (uint64_t)kv_dim ||
        ctx->info.rope_dim > ctx->info.head_dim || (ctx->info.rope_dim & 1U) != 0U) {
        fprintf(stderr, "eagle3: inconsistent model dimensions (layers=%u ths=%u dim=%u ffn=%u dv=%u nh=%u nkv=%u hd=%u rope=%u)\n",
                ctx->info.n_layers, ctx->info.target_hidden_size, ctx->info.hidden_size,
                ctx->info.ffn_size, ctx->info.draft_vocab, ctx->info.n_heads,
                ctx->info.n_kv_heads, ctx->info.head_dim, ctx->info.rope_dim);
        hex2_eagle3_free(ctx);
        return NULL;
    }

    if (!ctx->has_tap_layers_kv) {
        /* Default for 16-layer model when metadata array is omitted */
        hex2_eagle3_tap_layers(16U, ctx->info.tap_layers);
    }

    const uint32_t dim  = ctx->info.hidden_size;
    const uint32_t ths  = ctx->info.target_hidden_size;
    const uint32_t ffn  = ctx->info.ffn_size;
    const uint32_t dv   = ctx->info.draft_vocab;

    if (bind_mat(ctx, "fc.weight",            3U * ths, dim,   &ctx->w_fc)   != 0 ||
        bind_mat(ctx, "blk.0.attn_q.weight",  2U * dim, q_dim, &ctx->w_q)    != 0 ||
        bind_mat(ctx, "blk.0.attn_k.weight",  2U * dim, kv_dim,&ctx->w_k)    != 0 ||
        bind_mat(ctx, "blk.0.attn_v.weight",  2U * dim, kv_dim,&ctx->w_v)    != 0 ||
        bind_mat(ctx, "blk.0.attn_output.weight", q_dim, dim,  &ctx->w_o)    != 0 ||
        bind_mat(ctx, "blk.0.ffn_gate.weight",    dim,  ffn,   &ctx->w_gate) != 0 ||
        bind_mat(ctx, "blk.0.ffn_up.weight",      dim,  ffn,   &ctx->w_up)   != 0 ||
        bind_mat(ctx, "blk.0.ffn_down.weight",    ffn,  dim,   &ctx->w_down) != 0 ||
        bind_mat(ctx, "output.weight",            dim,  dv,    &ctx->w_lm)   != 0) {
        hex2_eagle3_free(ctx);
        return NULL;
    }

    ctx->attn_norm   = load_vec_f32(ctx, "blk.0.attn_norm.weight",   dim, 1);
    ctx->attn_norm_2 = load_vec_f32(ctx, "blk.0.attn_norm_2.weight", dim, 1);
    ctx->ffn_norm    = load_vec_f32(ctx, "blk.0.ffn_norm.weight",    dim, 1);
    ctx->output_norm = load_vec_f32(ctx, "output_norm.weight",       dim, 1);
    if (!ctx->attn_norm || !ctx->attn_norm_2 || !ctx->ffn_norm || !ctx->output_norm) {
        hex2_eagle3_free(ctx);
        return NULL;
    }

    if (ctx->info.norm_before_fc) {
        ctx->fc_norm = load_vec_f32(ctx, "fc_norm.weight", 3U * ths, 1);
        if (!ctx->fc_norm) {
            hex2_eagle3_free(ctx);
            return NULL;
        }
    }

    /* Precompute RoPE inverse frequencies (dividing by rope_freqs.weight if present).
     * Linear scaling is applied only when eagle3.rope.scaling.type == "linear". */
    const uint32_t half = ctx->info.rope_dim >> 1;
    ctx->inv_freq = (float *)alloc64((size_t)half * sizeof(float));
    if (!ctx->inv_freq) { hex2_eagle3_free(ctx); return NULL; }
    float *rf = load_vec_f32(ctx, "rope_freqs.weight", half, 0);
    ctx->info.has_rope_freqs = (rf != NULL);
    const double base = (double)ctx->info.rope_freq_base;
    const double lin_scale = (ctx->rope_scaling_is_linear && ctx->rope_scaling_factor > 0.0f)
                           ? (double)ctx->rope_scaling_factor : 1.0;
    for (uint32_t i = 0U; i < half; ++i) {
        double inv = pow(base, -2.0 * (double)i / (double)ctx->info.rope_dim);
        if (rf && rf[i] != 0.0f) inv /= (double)rf[i];
        inv /= lin_scale;
        ctx->inv_freq[i] = (float)inv;
    }
    free(rf);

    if (load_d2t(ctx) != 0) {
        hex2_eagle3_free(ctx);
        return NULL;
    }

    if (pool_init(ctx) != 0) {
        hex2_eagle3_free(ctx);
        return NULL;
    }

    /* Overflow-checked allocation sizes */
    size_t kv_bytes = 0U, scores_bytes = 0U, spec_h_bytes = 0U, cat_bytes = 0U, xq_fc_total = 0U;
    ctx->xq_fc_bytes = (ctx->w_fc.act_type >= 0) ? hex2_q_row_size(ctx->w_fc.act_type, ctx->w_fc.cols) : 0U;
    if (!mul3_size_ok((size_t)max_seq, (size_t)kv_dim, sizeof(float), &kv_bytes) ||
        !mul3_size_ok((size_t)ctx->n_threads, (size_t)max_seq, sizeof(float), &scores_bytes) ||
        !mul3_size_ok((size_t)E3_MAX_DRAFT, (size_t)dim, sizeof(float), &spec_h_bytes) ||
        !mul3_size_ok(2U, (size_t)dim, sizeof(float), &cat_bytes) ||
        !mul_size_ok(8U, ctx->xq_fc_bytes, &xq_fc_total)) {
        fprintf(stderr, "eagle3: buffer size overflow (max_seq=%u kv_dim=%u)\n", max_seq, kv_dim);
        hex2_eagle3_free(ctx);
        return NULL;
    }

    /* Allocate KV cache and scratch buffers */
    ctx->k_cache     = (float *)alloc64(kv_bytes);
    ctx->v_cache     = (float *)alloc64(kv_bytes);
    ctx->staged_g    = (float *)alloc64((size_t)dim * sizeof(float));
    ctx->spec_h      = (float *)alloc64(spec_h_bytes);
    ctx->buf_e       = (float *)alloc64((size_t)dim * sizeof(float));
    ctx->buf_g       = (float *)alloc64((size_t)dim * sizeof(float));
    ctx->buf_res     = (float *)alloc64((size_t)dim * sizeof(float));
    ctx->buf_cat     = (float *)alloc64(cat_bytes);
    ctx->buf_q       = (float *)alloc64((size_t)q_dim * sizeof(float));
    ctx->buf_k       = (float *)alloc64((size_t)kv_dim * sizeof(float));
    ctx->buf_v       = (float *)alloc64((size_t)kv_dim * sizeof(float));
    ctx->buf_attn    = (float *)alloc64((size_t)q_dim * sizeof(float));
    ctx->buf_h       = (float *)alloc64((size_t)dim * sizeof(float));
    ctx->buf_hn      = (float *)alloc64((size_t)dim * sizeof(float));
    ctx->buf_ffn     = (float *)alloc64((size_t)ffn * sizeof(float));
    ctx->buf_hout    = (float *)alloc64((size_t)dim * sizeof(float));
    ctx->buf_hfinal  = (float *)alloc64((size_t)dim * sizeof(float));
    ctx->buf_logits  = (float *)alloc64((size_t)dv * sizeof(float));
    ctx->buf_rope_c  = (float *)alloc64((size_t)half * sizeof(float));
    ctx->buf_rope_s  = (float *)alloc64((size_t)half * sizeof(float));
    ctx->attn_scores = (float *)alloc64(scores_bytes);
    ctx->lm_n_chunks = (dv + E3_LM_CHUNK - 1U) / E3_LM_CHUNK;
    ctx->lm_best     = (e3_best_t *)alloc64((size_t)ctx->lm_n_chunks * sizeof(e3_best_t));

    ctx->xq_fc       = ctx->xq_fc_bytes ? (uint8_t *)alloc64(xq_fc_total) : NULL;
    ctx->xq_q        = (ctx->w_q.act_type >= 0)    ? (uint8_t *)alloc64(hex2_q_row_size(ctx->w_q.act_type,    ctx->w_q.cols))    : NULL;
    ctx->xq_k        = (ctx->w_k.act_type >= 0)    ? (uint8_t *)alloc64(hex2_q_row_size(ctx->w_k.act_type,    ctx->w_k.cols))    : NULL;
    ctx->xq_v        = (ctx->w_v.act_type >= 0)    ? (uint8_t *)alloc64(hex2_q_row_size(ctx->w_v.act_type,    ctx->w_v.cols))    : NULL;
    ctx->xq_o        = (ctx->w_o.act_type >= 0)    ? (uint8_t *)alloc64(hex2_q_row_size(ctx->w_o.act_type,    ctx->w_o.cols))    : NULL;
    ctx->xq_gate     = (ctx->w_gate.act_type >= 0) ? (uint8_t *)alloc64(hex2_q_row_size(ctx->w_gate.act_type, ctx->w_gate.cols)) : NULL;
    ctx->xq_up       = (ctx->w_up.act_type >= 0)   ? (uint8_t *)alloc64(hex2_q_row_size(ctx->w_up.act_type,   ctx->w_up.cols))   : NULL;
    ctx->xq_down     = (ctx->w_down.act_type >= 0) ? (uint8_t *)alloc64(hex2_q_row_size(ctx->w_down.act_type, ctx->w_down.cols)) : NULL;
    ctx->xq_lm       = (ctx->w_lm.act_type >= 0)   ? (uint8_t *)alloc64(hex2_q_row_size(ctx->w_lm.act_type,   ctx->w_lm.cols))   : NULL;

    if (!ctx->k_cache || !ctx->v_cache || !ctx->staged_g || !ctx->spec_h ||
        !ctx->buf_e || !ctx->buf_g || !ctx->buf_res || !ctx->buf_cat ||
        !ctx->buf_q || !ctx->buf_k || !ctx->buf_v || !ctx->buf_attn ||
        !ctx->buf_h || !ctx->buf_hn || !ctx->buf_ffn || !ctx->buf_hout ||
        !ctx->buf_hfinal || !ctx->buf_logits || !ctx->buf_rope_c || !ctx->buf_rope_s ||
        !ctx->attn_scores || !ctx->lm_best ||
        (ctx->w_fc.act_type >= 0 && !ctx->xq_fc) ||
        (ctx->w_q.act_type >= 0 && !ctx->xq_q) ||
        (ctx->w_k.act_type >= 0 && !ctx->xq_k) ||
        (ctx->w_v.act_type >= 0 && !ctx->xq_v) ||
        (ctx->w_o.act_type >= 0 && !ctx->xq_o) ||
        (ctx->w_gate.act_type >= 0 && !ctx->xq_gate) ||
        (ctx->w_up.act_type >= 0 && !ctx->xq_up) ||
        (ctx->w_down.act_type >= 0 && !ctx->xq_down) ||
        (ctx->w_lm.act_type >= 0 && !ctx->xq_lm)) {
        fprintf(stderr, "eagle3: out of memory allocating runtime buffers\n");
        hex2_eagle3_free(ctx);
        return NULL;
    }

    (void)madvise((void *)ctx->map, ctx->map_size, MADV_WILLNEED);
    return ctx;
}

void hex2_eagle3_info(const hex2_eagle3_t *ctx, hex2_eagle3_info_t *out) {
    if (!ctx || !out) return;
    *out = ctx->info;
}

const uint32_t *hex2_eagle3_d2t(const hex2_eagle3_t *ctx) {
    return ctx ? ctx->d2t : NULL;
}

int hex2_eagle3_map_token(const hex2_eagle3_t *ctx, uint32_t draft_id) {
    if (!ctx || !ctx->d2t || draft_id >= ctx->info.draft_vocab) return -1;
    return (int)ctx->d2t[draft_id];
}

int hex2_eagle3_fuse_hidden(hex2_eagle3_t *ctx,
                            const float *h_3x,
                            float *g_out,
                            uint32_t m) {
    if (!ctx || !h_3x || !g_out || m == 0U) return -1;
    float *normed = NULL;
    const float *in = h_3x;
    if (ctx->info.norm_before_fc) {
        if (!ctx->fc_norm) return -1;
        const uint32_t cols = ctx->w_fc.cols;
        size_t nbytes = 0U;
        if (!mul3_size_ok((size_t)m, (size_t)cols, sizeof(float), &nbytes)) return -1;
        normed = (float *)alloc64(nbytes);
        if (!normed) return -1;
        for (uint32_t i = 0U; i < m; ++i)
            rmsnorm_f32(h_3x + (size_t)i * cols, ctx->fc_norm,
                        normed + (size_t)i * cols, cols, ctx->info.rms_eps);
        in = normed;
    }
    ctx->job_kind  = E3_JOB_FUSE;
    ctx->job_h3x   = in;
    ctx->job_g_out = g_out;
    ctx->job_m     = m;
    pool_dispatch(ctx);
    free(normed);
    return 0;
}

int hex2_eagle3_prefill(hex2_eagle3_t *ctx,
                        const int *tokens,
                        const float *h_3x,
                        uint32_t m,
                        uint32_t pos0) {
    if (!ctx || !tokens || !h_3x || m == 0U) return -1;
    if (pos0 > ctx->kv_len || pos0 > ctx->info.max_seq || m > ctx->info.max_seq - pos0) return -1;
    for (uint32_t i = 0U; i < m; ++i) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= ctx->info.target_vocab) return -1;
    }

    size_t gbytes = 0U;
    if (!mul3_size_ok((size_t)m, (size_t)ctx->info.hidden_size, sizeof(float), &gbytes)) return -1;
    float *g_tmp = (float *)alloc64(gbytes);
    if (!g_tmp) return -1;

    float *normed = NULL;
    const float *in = h_3x;
    if (ctx->info.norm_before_fc) {
        if (!ctx->fc_norm) { free(g_tmp); return -1; }
        const uint32_t cols = ctx->w_fc.cols;
        size_t nbytes = 0U;
        if (!mul3_size_ok((size_t)m, (size_t)cols, sizeof(float), &nbytes)) { free(g_tmp); return -1; }
        normed = (float *)alloc64(nbytes);
        if (!normed) { free(g_tmp); return -1; }
        for (uint32_t i = 0U; i < m; ++i)
            rmsnorm_f32(h_3x + (size_t)i * cols, ctx->fc_norm,
                        normed + (size_t)i * cols, cols, ctx->info.rms_eps);
        in = normed;
    }

    ctx->job_kind   = E3_JOB_PREFILL;
    ctx->job_h3x    = in;
    ctx->job_g_out  = g_tmp;
    ctx->job_tokens = tokens;
    ctx->job_m      = m;
    ctx->job_pos0   = pos0;
    pool_dispatch(ctx);

    free(normed);
    free(g_tmp);
    ctx->kv_len = pos0 + m;
    ctx->has_pending_propose = 0;
    return 0;
}

int hex2_eagle3_propose(hex2_eagle3_t *ctx,
                        int last_tok,
                        const float *last_g,
                        uint32_t pos,
                        int max_k,
                        int *draft_toks,
                        float *draft_probs) {
    if (!ctx || !last_g || !draft_toks || max_k <= 0) return -1;
    if (last_tok < 0 || (uint32_t)last_tok >= ctx->info.target_vocab) return -1;
    if (pos > ctx->kv_len) return -1;
    if (pos >= ctx->info.max_seq) return 0;

    int k = max_k;
    if (k > E3_MAX_DRAFT) k = E3_MAX_DRAFT;
    const uint32_t avail = ctx->info.max_seq - pos;
    if ((uint32_t)k > avail) k = (int)avail;
    if (k <= 0) return 0;

    ctx->last_propose_pos    = pos;
    ctx->last_propose_k      = k;
    ctx->has_pending_propose = 1;

    ctx->job_kind        = E3_JOB_PROPOSE;
    ctx->job_last_tok    = last_tok;
    ctx->job_last_g      = last_g;
    ctx->job_pos0        = pos;
    ctx->job_k           = k;
    ctx->job_draft_toks  = draft_toks;
    ctx->job_draft_probs = draft_probs;
    pool_dispatch(ctx);

    ctx->kv_len = pos + (uint32_t)k;
    return k;
}

void hex2_eagle3_rollback(hex2_eagle3_t *ctx, uint32_t new_kv_len) {
    if (!ctx) return;
    if (new_kv_len < ctx->kv_len) ctx->kv_len = new_kv_len;
    ctx->has_pending_propose = 0;
}

uint32_t hex2_eagle3_kv_len(const hex2_eagle3_t *ctx) {
    return ctx ? ctx->kv_len : 0U;
}

int hex2_eagle3_set_state(hex2_eagle3_t *ctx, const float *last_g, uint32_t kv_pos) {
    if (!ctx || !last_g || kv_pos > ctx->kv_len || kv_pos >= ctx->info.max_seq) return -1;
    memcpy(ctx->staged_g, last_g, (size_t)ctx->info.hidden_size * sizeof(float));
    ctx->kv_len              = kv_pos;
    ctx->has_staged_g        = 1;
    ctx->has_pending_propose = 0;
    return 0;
}

int hex2_eagle3_accept_hidden(hex2_eagle3_t *ctx,
                              const int *emitted_toks,
                              const float *h_3x,
                              int n_accepted) {
    if (!ctx || !emitted_toks || !h_3x || n_accepted < 0) return -1;
    if (!ctx->has_pending_propose || n_accepted > ctx->last_propose_k) return -1;
    const uint32_t base_pos = ctx->last_propose_pos + 1U;
    if (base_pos > ctx->info.max_seq || (uint32_t)n_accepted >= ctx->info.max_seq - base_pos) return -1;
    for (int i = 0; i < n_accepted; ++i) {
        if (emitted_toks[i] < 0 || (uint32_t)emitted_toks[i] >= ctx->info.target_vocab) return -1;
    }

    /* Discard speculative KV entries past the committed base step */
    ctx->kv_len = base_pos;

    /* Prefill accepted draft tokens with real target hidden states h_3x[0..n_accepted-1] */
    if (n_accepted > 0) {
        if (hex2_eagle3_prefill(ctx, emitted_toks, h_3x, (uint32_t)n_accepted, base_pos) != 0)
            return -1;
    }

    /* Fuse h_3x[n_accepted] (which produced emitted_toks[n_accepted]) as last_g for next step */
    const float *last_h3x = h_3x + (size_t)n_accepted * ctx->w_fc.cols;
    if (hex2_eagle3_fuse_hidden(ctx, last_h3x, ctx->staged_g, 1U) != 0) return -1;
    ctx->kv_len              = base_pos + (uint32_t)n_accepted;
    ctx->has_staged_g        = 1;
    ctx->has_pending_propose = 0;
    return 0;
}

const float *hex2_eagle3_last_logits(const hex2_eagle3_t *ctx) {
    return ctx ? ctx->buf_logits : NULL;
}

const float *hex2_eagle3_last_hidden(const hex2_eagle3_t *ctx) {
    return ctx ? ctx->buf_hout : NULL;
}

/* ------------------------------------------------------------------ hex2_drafter_t vtable adapter */

static int eagle3_vtable_propose(hex2_drafter_t *self, const int *history, int hist_len,
                                 int *draft_out, float *draft_probs_out, int max_k) {
    if (!self || !self->ctx || !history || hist_len <= 0 || !draft_out || max_k <= 0) return 0;
    hex2_eagle3_t *ctx = (hex2_eagle3_t *)self->ctx;
    if (!ctx->has_staged_g || ctx->kv_len >= ctx->info.max_seq) return 0;

    const int last_tok = history[hist_len - 1];
    const int k = hex2_eagle3_propose(ctx, last_tok, ctx->staged_g,
                                      ctx->kv_len, max_k, draft_out, draft_probs_out);
    return (k > 0) ? k : 0;
}

static void eagle3_vtable_on_accept(hex2_drafter_t *self, const int *emitted_toks,
                                    int n_emitted, int n_drafted, int n_accepted) {
    if (!self || !self->ctx || n_drafted <= 0) return;
    hex2_eagle3_t *ctx = (hex2_eagle3_t *)self->ctx;
    if (!ctx->has_pending_propose) return;

    int acc = n_accepted;
    if (acc < 0) acc = 0;
    if (acc > ctx->last_propose_k) acc = ctx->last_propose_k;

    const uint32_t dim = ctx->info.hidden_size;

    if (acc < ctx->last_propose_k && acc < E3_MAX_DRAFT) {
        /* Partial acceptance: positions [last_propose_pos .. last_propose_pos + acc] are valid;
         * discard rejected speculative KV entries past last_propose_pos + acc. */
        const uint32_t keep_len = ctx->last_propose_pos + 1U + (uint32_t)acc;
        if (keep_len < ctx->kv_len) ctx->kv_len = keep_len;
        memcpy(ctx->staged_g, ctx->spec_h + (size_t)acc * dim, (size_t)dim * sizeof(float));
        ctx->has_staged_g = 1;
    } else if (acc == ctx->last_propose_k && acc > 0 && acc <= E3_MAX_DRAFT &&
               emitted_toks && n_emitted > acc &&
               emitted_toks[acc - 1] >= 0 &&
               (uint32_t)emitted_toks[acc - 1] < ctx->info.target_vocab &&
               ctx->last_propose_pos + (uint32_t)acc < ctx->info.max_seq) {
        /* 100% acceptance: advance 1 block step (need_logits = 0) at pos = last_propose_pos + acc
         * pairing emitted_toks[acc - 1] with spec_h[acc - 1], then stage h_out for the bonus token. */
        const uint32_t step_pos = ctx->last_propose_pos + (uint32_t)acc;
        ctx->job_kind     = E3_JOB_STEP;
        ctx->job_last_tok = emitted_toks[acc - 1];
        ctx->job_last_g   = ctx->spec_h + (size_t)(acc - 1) * dim;
        ctx->job_pos0     = step_pos;
        pool_dispatch(ctx);
        ctx->kv_len = step_pos + 1U;
        memcpy(ctx->staged_g, ctx->buf_hout, (size_t)dim * sizeof(float));
        ctx->has_staged_g = 1;
    } else {
        ctx->has_staged_g = 0;
    }
}

static void eagle3_vtable_free(hex2_drafter_t *self) {
    free(self);
}

hex2_drafter_t *hex2_eagle3_as_drafter(hex2_eagle3_t *ctx) {
    if (!ctx) return NULL;
    hex2_drafter_t *d = (hex2_drafter_t *)calloc(1U, sizeof(*d));
    if (!d) return NULL;
    d->name      = "eagle3";
    d->propose   = eagle3_vtable_propose;
    d->on_accept = eagle3_vtable_on_accept;
    d->free      = eagle3_vtable_free;
    d->ctx       = ctx;
    return d;
}

void hex2_eagle3_free(hex2_eagle3_t *ctx) {
    if (!ctx) return;
    if (ctx->n_threads > 1) {
        wait_ge(&ctx->exited, ctx->started);
        __atomic_store_n(&ctx->quit, 1U, __ATOMIC_RELEASE);
        __atomic_add_fetch(&ctx->epoch, 1U, __ATOMIC_ACQ_REL);
        syscall(SYS_futex, (uint32_t *)&ctx->epoch, FUTEX_WAKE_PRIVATE, ctx->n_threads, NULL, NULL, 0);
        for (int t = 1; t < ctx->n_threads; ++t) {
            if (ctx->workers[t].th) pthread_join(ctx->workers[t].th, NULL);
        }
    }
    if (ctx->map && ctx->map_size) munmap((void *)ctx->map, ctx->map_size);
    hex2_gguf_free(&ctx->gguf);

    free(ctx->fc_norm);
    free(ctx->attn_norm);
    free(ctx->attn_norm_2);
    free(ctx->ffn_norm);
    free(ctx->output_norm);
    free(ctx->inv_freq);
    free(ctx->d2t);
    free(ctx->k_cache);
    free(ctx->v_cache);
    free(ctx->staged_g);
    free(ctx->spec_h);
    free(ctx->buf_e);
    free(ctx->buf_g);
    free(ctx->buf_res);
    free(ctx->buf_cat);
    free(ctx->buf_q);
    free(ctx->buf_k);
    free(ctx->buf_v);
    free(ctx->buf_attn);
    free(ctx->buf_h);
    free(ctx->buf_hn);
    free(ctx->buf_ffn);
    free(ctx->buf_hout);
    free(ctx->buf_hfinal);
    free(ctx->buf_logits);
    free(ctx->buf_rope_c);
    free(ctx->buf_rope_s);
    free(ctx->attn_scores);
    free(ctx->lm_best);
    free(ctx->xq_fc);
    free(ctx->xq_q);
    free(ctx->xq_k);
    free(ctx->xq_v);
    free(ctx->xq_o);
    free(ctx->xq_gate);
    free(ctx->xq_up);
    free(ctx->xq_down);
    free(ctx->xq_lm);
    free(ctx);
}
