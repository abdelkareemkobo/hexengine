/*
 * hexengine.c — Standalone C99 Unified Inference Engine for Snapdragon X2 Elite.
 * Zero PyTorch, Zero Python, Zero OpenMP.
 */

#define _GNU_SOURCE
#include <arm_fp16.h>
#include <arm_neon.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "hexengine.h"
#include "hex_quants.h"
#include "hexrt.h"

#define MAX_WEIGHTS 32768
#define MAX_TENSORS 256
#define MAX_OPS     1024
#define MAX_THREADS 12
#define SLAB_M      256U
#define EPI_XSCALE_32 32.0f
#define MAX_MR 16U   /* max rows of the CPU multi-row GEMV / batched LM head */
#define MR_MAX_K 16384U

typedef struct {
    uint32_t n;
    uint32_t k;
    hex_quant_t mode;
    size_t arena_off;
    size_t arena_bytes;
    float *w_scales;
    int32_t *w_colsum;
    const uint8_t *raw_q4_0; /* optional GGML Q4_0 pointer for fast M<16 CPU decode GEMV */
    uint8_t *owned_q4_0;     /* if hex_register_weight_f32 created Q4_0 */
    uint8_t *q4x4;           /* load-time repack: 4-row-interleaved Q4_0 (72 B per 4 rows x 32 k) for M<16 GEMV */
    size_t q4x4_bytes;
    uint8_t *q8x4;           /* load-time repack: 4-row-interleaved Q8_0 (136 B per 4 rows x 32 k) for M<16 GEMV */
    size_t q8x4_bytes;
    uint8_t *expert_hmx;
    const uint8_t *expert_raw;
    uint32_t expert_type;
} weight_slot_t;

typedef enum {
    JOB_IDLE = 0,
    JOB_PACK_A_F16,
    JOB_UNPACK_C_F16,
    JOB_PACK_A_I8,
    JOB_UNPACK_C_I8_F16,
    JOB_SDPA_PACK_Q_STRIDED,
    JOB_SDPA_PACK_KT_STRIDED,
    JOB_SDPA_PACK_V_STRIDED,
    JOB_SDPA_UNPACK_O_STRIDED,
    JOB_RMS_NORM,
    JOB_LAYER_NORM,
    JOB_SWIGLU,
    JOB_ADD,
    JOB_GEMV_Q4_0,
    JOB_ROPE,
    JOB_ATTN_DECODE,
    JOB_LM_HEAD_Q6_K,
    JOB_UNPACK_C_F16_SWIGLU,
    JOB_UNPACK_C_I8_SWIGLU,
    JOB_GEMV_Q8_0,
    JOB_GEMV_Q4_0_MR,
    JOB_GEMV_Q8_0_MR,
    JOB_LM_HEAD_MR,
    JOB_EXPERT_RAW,
    JOB_ROUTER,
    JOB_MOE_M1_GATE,
    JOB_MOE_M1_DOWN,
    JOB_QUIT = 99
} job_kind_t;

typedef struct { uint32_t row, expert; float prob; } moe_route_t;

typedef struct {
    job_kind_t kind;
    const float *x;
    const float *x2;
    const float *w;
    const float *bias;
    float *y;
    void *a_dst;
    const void *c_src;
    float *a_scales;
    const float *w_scales;
    const int32_t *w_colsum;
    const uint8_t *raw_q4_0;
    const int8_t *xq_i8;
    const float *xq_scales;
    const int32_t *xq_sums;
    const uint8_t *q4x4;
    const uint8_t *q8x4;
    int lm_type;           /* hex_lm_type_t for JOB_LM_HEAD */
    uint32_t *work_ctr; /* dynamic chunk scheduler (NULL = static partition) */
    uint32_t chunk;
    uint32_t m_real, m_pad, n, k;
    uint32_t row_stride; /* element stride between rows in token-major buffer */
    uint32_t col_off;    /* starting column offset inside token-major buffer */
    uint32_t k_col_off, v_col_off;
    uint32_t kv_real, kv_pad;
    uint32_t pos_offset, n_heads, n_kv_heads, head_dim;
    int neox_style, is_causal;
    float *kv_k;
    float *kv_v;
    const uint32_t *row_pos;  /* batched multi-sequence decode: per-row KV position (NULL = pos_offset + r) */
    const uint32_t *row_slot; /* per-row KV slot (NULL = slot 0 / kv_k as given) */
    size_t slot_stride;       /* floats between KV slots */
    const float *rope_cos; /* precomputed [max_seq, D/2] */
    const float *rope_sin; /* precomputed [max_seq, D/2] */
    float *lm_best_val;    /* [MAX_THREADS] */
    int *lm_best_id;       /* [MAX_THREADS] */
    float freq_base;
    float scale;
    float eps;
    hex_epilogue_t epi;
    uint32_t groups, raw_type;
    float *attn_scores;
    uint32_t attn_scores_stride;
    const weight_slot_t *expert_slots;
    const int *expert_ids;
    const moe_route_t *routes;
} pool_task_t;

struct hex_engine {
    int cpu_only;
    uint64_t cdsp_handle;
    hexrt_hmx_ring_t *ring;
    uint8_t *weights_arena;
    size_t weights_cap;
    size_t weights_used;
    size_t dyn_b_off;
    size_t dyn_b_cap;

    uint8_t *workspace;
    size_t workspace_cap;
    size_t a_off[2];
    size_t c_off[2];

    weight_slot_t weights[MAX_WEIGHTS];
    int n_weights;

    /* Speculative verify: rows m < hmx_min_m run the CPU multi-row GEMV (weights streamed once for
     * all rows), rows m >= hmx_min_m run Hexagon HMX. Scratch holds up to MAX_MR quantized rows. */
    uint32_t hmx_min_m, moe_hmx_min;
    int8_t *mr_xq;
    float *mr_xs;
    int32_t *mr_xsum;
    float *attn_scores;
    uint32_t attn_scores_stride;
    /* Spin-barrier thread pool (sub-microsecond wakeup!) */
    int n_threads;
    pthread_t threads[MAX_THREADS];
    __attribute__((aligned(64))) uint32_t gen;
    __attribute__((aligned(64))) uint32_t done_count;
    __attribute__((aligned(64))) int quit_flag;
    __attribute__((aligned(64))) uint32_t work_ctr;
    pool_task_t task;
};

typedef enum {
    OP_RMS_NORM = 0,
    OP_LAYER_NORM,
    OP_LINEAR,
    OP_FLASH_ATTN,
    OP_ROPE,
    OP_SWIGLU,
    OP_ADD,
    OP_MOE,
} op_kind_t;

typedef struct {
    uint32_t count, top_k, ff, shared_ff;
    int renorm;
    float scale;
    const float *shared_gate;
    int ids[];
} moe_layer_t;

typedef struct {
    float *input, *gate, *up, *hidden, *output;
    moe_route_t *routes, *grouped;
    uint32_t max_dim, max_ff, max_routes;
} moe_scratch_t;

typedef struct {
    op_kind_t kind;
    int out_t, x_t, x2_t;
    int weight_id;
    const float *w_f32;
    const float *b_f32;
    uint32_t dim;
    uint32_t q_col_off, k_col_off, v_col_off;
    uint32_t n_heads, n_kv_heads, head_dim;
    int is_causal, neox_style;
    uint32_t kv_max_seq;
    float *kv_k;
    float *kv_v;
    float *rope_cos; /* precomputed [max_seq, D/2] */
    float *rope_sin; /* precomputed [max_seq, D/2] */
    float freq_base;
    float eps;
    hex_epilogue_t epi;
    uint32_t norm_groups;
    moe_layer_t *moe;
} hex_op_t;

typedef struct {
    uint32_t dim;
    float *data;
} hex_tensor_slot_t;

struct hex_graph {
    hex_engine_t *eng;
    moe_scratch_t moe;
    uint32_t max_seq;
    uint32_t kv_slots;      /* independent KV caches per attention op (continuous batching), default 1 */
    int kv_f16;             /* round K/V to FP16 precision when appending (lossless F16 block export) */
    int force_cpu_attn;     /* never use op-17 HMX attention: row results independent of chunking */
    hex_tensor_slot_t tensors[MAX_TENSORS];
    int n_tensors;
    hex_op_t ops[MAX_OPS];
    int n_ops;
    int n_caps;
    struct { int tensor_id, before_op; float *dst; } caps[8];
};

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static inline uint16_t f32_to_f16_bits(float v) {
    __fp16 h = (__fp16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_bits_to_f32(uint16_t b) {
    __fp16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static inline float apply_epi(float v, hex_epilogue_t epi) {
    if (epi == HEX_EPI_SILU) return v / (1.0f + expf(-v));
    if (epi == HEX_EPI_GELU) {
        const float k = 0.7978845608f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanhf(k));
    }
    return v;
}

/* ==================== WORKER KERNELS ==================== */

static void worker_pack_a_f16(const pool_task_t *t, int tid, int nt) {
    const uint32_t mt_tot = t->m_pad / 32;
    const uint32_t kt_tot = t->k / 32;
    const uint32_t total = mt_tot * kt_tot;
    const uint32_t start = (total * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t end   = (total * (uint32_t)(tid + 1)) / (uint32_t)nt;
    uint16_t *dst = (uint16_t *)t->a_dst;
    const uint32_t stride = t->row_stride;

    for (uint32_t idx = start; idx < end; ++idx) {
        const uint32_t mt = idx / kt_tot;
        const uint32_t kt = idx % kt_tot;
        uint16_t *tile = dst + (size_t)idx * 1024;
        const uint32_t r0 = mt * 32;
        const uint32_t c0 = t->col_off + kt * 32;
        for (uint32_t rp = 0; rp < 16; ++rp) {
            const uint32_t re = r0 + rp * 2;
            const uint32_t ro = re + 1;
            uint16_t *out = tile + rp * 64;
            if (re >= t->m_real) {
                memset(out, 0, 64 * sizeof(uint16_t));
                continue;
            }
            const float *p0 = t->x + (size_t)re * stride + c0;
            if (ro < t->m_real) {
                const float *p1 = t->x + (size_t)ro * stride + c0;
                for (uint32_t c = 0; c < 32; c += 8) {
                    float16x4_t a0 = vcvt_f16_f32(vld1q_f32(p0 + c));
                    float16x4_t a1 = vcvt_f16_f32(vld1q_f32(p0 + c + 4));
                    float16x4_t b0 = vcvt_f16_f32(vld1q_f32(p1 + c));
                    float16x4_t b1 = vcvt_f16_f32(vld1q_f32(p1 + c + 4));
                    float16x8x2_t z = { { vcombine_f16(a0, a1), vcombine_f16(b0, b1) } };
                    vst2q_f16((__fp16 *)(out + 2 * c), z);
                }
            } else {
                float16x8_t zero = vdupq_n_f16((__fp16)0.0f);
                for (uint32_t c = 0; c < 32; c += 8) {
                    float16x4_t a0 = vcvt_f16_f32(vld1q_f32(p0 + c));
                    float16x4_t a1 = vcvt_f16_f32(vld1q_f32(p0 + c + 4));
                    float16x8x2_t z = { { vcombine_f16(a0, a1), zero } };
                    vst2q_f16((__fp16 *)(out + 2 * c), z);
                }
            }
        }
    }
}

static void worker_unpack_c_f16(const pool_task_t *t, int tid, int nt) {
    const uint32_t nt_tot = t->n / 32;
    const uint32_t r_start = (t->m_real * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_real * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint16_t *src = (const uint16_t *)t->c_src;
    const float32x4_t vscale = vdupq_n_f32(EPI_XSCALE_32);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t mt = r / 32;
        const uint32_t lr = r % 32;
        const uint32_t rp = lr / 2;
        const uint32_t odd = lr & 1;
        float *dst = t->y + (size_t)r * t->n;
        for (uint32_t ntile = 0; ntile < nt_tot; ++ntile) {
            const uint16_t *tile = src + ((size_t)mt * nt_tot + ntile) * 1024 + rp * 64;
            float *out = dst + ntile * 32;
            const float *bp = t->bias ? (t->bias + ntile * 32) : NULL;
            if (t->epi == HEX_EPI_NONE) {
                for (uint32_t c = 0; c < 32; c += 8) {
                    float16x8x2_t z = vld2q_f16((const __fp16 *)(tile + 2 * c));
                    float16x8_t h = odd ? z.val[1] : z.val[0];
                    float32x4_t f0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vscale);
                    float32x4_t f1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vscale);
                    if (bp) {
                        f0 = vaddq_f32(f0, vld1q_f32(bp + c));
                        f1 = vaddq_f32(f1, vld1q_f32(bp + c + 4));
                    }
                    vst1q_f32(out + c, f0);
                    vst1q_f32(out + c + 4, f1);
                }
            } else {
                for (uint32_t c = 0; c < 32; ++c) {
                    float v = f16_bits_to_f32(tile[2 * c + odd]) * EPI_XSCALE_32;
                    if (bp) v += bp[c];
                    out[c] = apply_epi(v, t->epi);
                }
            }
        }
    }
}

static void worker_pack_a_i8(const pool_task_t *t, int tid, int nt) {
    const uint32_t r_start = (t->m_pad * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_pad * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t kt_tot = t->k / 32;
    uint8_t *dst = (uint8_t *)t->a_dst;
    const int16x8_t v128 = vdupq_n_s16(128);
    const int32x4_t vmin = vdupq_n_s32(-127);
    const int32x4_t vmax = vdupq_n_s32(127);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t mt = r / 64;
        const uint32_t lr = r % 64;
        if (r >= t->m_real) {
            for (uint32_t kt = 0; kt < kt_tot; ++kt)
                memset(dst + ((size_t)mt * kt_tot + kt) * 2048 + lr * 32, 128, 32);
            continue;
        }
        const float *row = t->x + (size_t)r * t->k;
        float32x4_t vamax = vdupq_n_f32(0.0f);
        for (uint32_t j = 0; j < t->k; j += 4)
            vamax = vmaxq_f32(vamax, vabsq_f32(vld1q_f32(row + j)));
        float amax = vmaxvq_f32(vamax);
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        t->a_scales[r] = scale;
        const float32x4_t vinv = vdupq_n_f32(inv);

        for (uint32_t kt = 0; kt < kt_tot; ++kt) {
            uint8_t *out = dst + ((size_t)mt * kt_tot + kt) * 2048 + lr * 32;
            const float *p = row + kt * 32;
            for (uint32_t c = 0; c < 32; c += 8) {
                int32x4_t q0 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + c), vinv))));
                int32x4_t q1 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + c + 4), vinv))));
                int16x8_t q16 = vaddq_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)), v128);
                vst1_u8(out + c, vqmovun_s16(q16));
            }
        }
    }
}

static void worker_unpack_c_i8_f16(const pool_task_t *t, int tid, int nt) {
    const uint32_t nt_tot = t->n / 32;
    const uint32_t r_start = (t->m_real * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_real * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint16_t *src = (const uint16_t *)t->c_src;
    const float32x4_t v16384 = vdupq_n_f32(16384.0f);
    const float32x4_t v128   = vdupq_n_f32(128.0f);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t mt = r / 64;
        const uint32_t lr = r % 64;
        const float32x4_t vas = vdupq_n_f32(t->a_scales[r]);
        float *dst = t->y + (size_t)r * t->n;
        for (uint32_t ntile = 0; ntile < nt_tot; ++ntile) {
            const uint16_t *row_c = src + ((size_t)mt * nt_tot + ntile) * 2048 + lr * 32;
            const uint32_t c0 = ntile * 32;
            float *out = dst + c0;
            const float *ws = t->w_scales + c0;
            const int32_t *cs = t->w_colsum + c0;
            const float *bp = t->bias ? (t->bias + c0) : NULL;
            if (t->epi == HEX_EPI_NONE) {
                for (uint32_t c = 0; c < 32; c += 8) {
                    float16x8_t h = vld1q_f16((const __fp16 *)(row_c + c));
                    float32x4_t raw0 = vsubq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), v16384),
                                                 vmulq_f32(v128, vcvtq_f32_s32(vld1q_s32(cs + c))));
                    float32x4_t raw1 = vsubq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), v16384),
                                                 vmulq_f32(v128, vcvtq_f32_s32(vld1q_s32(cs + c + 4))));
                    float32x4_t y0 = vmulq_f32(raw0, vmulq_f32(vas, vld1q_f32(ws + c)));
                    float32x4_t y1 = vmulq_f32(raw1, vmulq_f32(vas, vld1q_f32(ws + c + 4)));
                    if (bp) {
                        y0 = vaddq_f32(y0, vld1q_f32(bp + c));
                        y1 = vaddq_f32(y1, vld1q_f32(bp + c + 4));
                    }
                    vst1q_f32(out + c, y0);
                    vst1q_f32(out + c + 4, y1);
                }
            } else {
                const float as = t->a_scales[r];
                for (uint32_t c = 0; c < 32; ++c) {
                    float raw = f16_bits_to_f32(row_c[c]) * 16384.0f - 128.0f * (float)cs[c];
                    float v = raw * as * ws[c];
                    if (bp) v += bp[c];
                    out[c] = apply_epi(v, t->epi);
                }
            }
        }
    }
}

/* Zero-transpose strided K^T pack directly from token-major [T, stride] at col_off */
static void worker_sdpa_pack_kt_strided(const pool_task_t *t, int tid, int nt) {
    const uint32_t nt_tot = t->kv_pad / 32;
    const uint32_t kt_tot = t->k / 32;
    const uint32_t total = nt_tot * kt_tot;
    const uint32_t start = (total * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t end   = (total * (uint32_t)(tid + 1)) / (uint32_t)nt;
    uint16_t *dst = (uint16_t *)t->a_dst;
    const float sc = t->scale;
    const uint32_t stride = t->row_stride;

    for (uint32_t idx = start; idx < end; ++idx) {
        const uint32_t ntile = idx / kt_tot;
        const uint32_t ktile = idx % kt_tot;
        uint16_t *tile = dst + (size_t)idx * 1024;
        const uint32_t n0 = ntile * 32;
        const uint32_t k0 = t->col_off + ktile * 32;
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t row_k = n0 + c;
            uint32_t *tl = (uint32_t *)tile + c; /* 32-bit (k-pair) slot; rows rp are 32 u32 apart */
            if (row_k >= t->kv_real) {
                for (uint32_t rp = 0; rp < 16; ++rp) tl[rp * 32] = 0;
            } else {
                const float *p = t->x + (size_t)row_k * stride + k0;
                float16x8_t h[4];
                for (int i = 0; i < 4; ++i)
                    h[i] = vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(p + 8 * i), sc)),
                                        vcvt_f16_f32(vmulq_n_f32(vld1q_f32(p + 8 * i + 4), sc)));
                for (int i = 0; i < 4; ++i) {
                    const uint32x4_t u0 = vreinterpretq_u32_f16(h[i]);
                    uint32_t *d = tl + (size_t)(i * 4) * 32;
                    vst1q_lane_u32(d,       u0, 0);
                    vst1q_lane_u32(d + 32,  u0, 1);
                    vst1q_lane_u32(d + 64,  u0, 2);
                    vst1q_lane_u32(d + 96,  u0, 3);
                }
            }
        }
    }
}

/* Zero-transpose strided V pack directly from token-major [T, stride] at col_off */
static void worker_sdpa_pack_v_strided(const pool_task_t *t, int tid, int nt) {
    const uint32_t nt_tot = t->n / 32;
    const uint32_t kt_tot = t->kv_pad / 32;
    const uint32_t total = nt_tot * kt_tot;
    const uint32_t start = (total * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t end   = (total * (uint32_t)(tid + 1)) / (uint32_t)nt;
    uint16_t *dst = (uint16_t *)t->a_dst;
    const uint32_t stride = t->row_stride;

    for (uint32_t idx = start; idx < end; ++idx) {
        const uint32_t ntile = idx / kt_tot;
        const uint32_t ktile = idx % kt_tot;
        uint16_t *tile = dst + (size_t)idx * 1024;
        const uint32_t c0 = t->col_off + ntile * 32;
        const uint32_t r0 = ktile * 32;
        for (uint32_t rp = 0; rp < 16; ++rp) {
            const uint32_t re = r0 + rp * 2;
            const uint32_t ro = re + 1;
            uint16_t *out = tile + rp * 64;
            if (re >= t->kv_real) {
                memset(out, 0, 64 * sizeof(uint16_t));
                continue;
            }
            const float *p0 = t->x + (size_t)re * stride + c0;
            if (ro < t->kv_real) {
                const float *p1 = t->x + (size_t)ro * stride + c0;
                for (uint32_t c = 0; c < 32; c += 8) {
                    float16x4_t a0 = vcvt_f16_f32(vld1q_f32(p0 + c));
                    float16x4_t a1 = vcvt_f16_f32(vld1q_f32(p0 + c + 4));
                    float16x4_t b0 = vcvt_f16_f32(vld1q_f32(p1 + c));
                    float16x4_t b1 = vcvt_f16_f32(vld1q_f32(p1 + c + 4));
                    float16x8x2_t z = { { vcombine_f16(a0, a1), vcombine_f16(b0, b1) } };
                    vst2q_f16((__fp16 *)(out + 2 * c), z);
                }
            } else {
                float16x8_t zero = vdupq_n_f16((__fp16)0.0f);
                for (uint32_t c = 0; c < 32; c += 8) {
                    float16x4_t a0 = vcvt_f16_f32(vld1q_f32(p0 + c));
                    float16x4_t a1 = vcvt_f16_f32(vld1q_f32(p0 + c + 4));
                    float16x8x2_t z = { { vcombine_f16(a0, a1), zero } };
                    vst2q_f16((__fp16 *)(out + 2 * c), z);
                }
            }
        }
    }
}

/* Zero-transpose strided O unpack directly into token-major [T, row_stride] at col_off */
static void worker_sdpa_unpack_o_strided(const pool_task_t *t, int tid, int nt) {
    const uint32_t nt_tot = t->n / 32;
    const uint32_t r_start = (t->m_real * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_real * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint16_t *src = (const uint16_t *)t->c_src;
    const uint32_t stride = t->row_stride;

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t mt = r / 32;
        const uint32_t lr = r % 32;
        const uint32_t rp = lr / 2;
        const uint32_t odd = lr & 1;
        float *dst = t->y + (size_t)r * stride + t->col_off;
        for (uint32_t ntile = 0; ntile < nt_tot; ++ntile) {
            const uint16_t *tile = src + ((size_t)mt * nt_tot + ntile) * 1024 + rp * 64;
            float *out = dst + ntile * 32;
            for (uint32_t c = 0; c < 32; c += 8) {
                float16x8x2_t z = vld2q_f16((const __fp16 *)(tile + 2 * c));
                float16x8_t h = odd ? z.val[1] : z.val[0];
                vst1q_f32(out + c,     vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(out + c + 4, vcvt_f32_f16(vget_high_f16(h)));
            }
        }
    }
}

static void worker_rms_norm(const pool_task_t *t, int tid, int nt) {
    const uint32_t r_start = (t->m_real * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_real * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t d = t->n;
    const float inv_d = 1.0f / (float)d;

    for (uint32_t r = r_start; r < r_end; ++r) {
        const size_t offset = t->groups ? (size_t)(r / t->groups) * t->row_stride +
                                            (size_t)(r % t->groups) * d : (size_t)r * d;
        const float *xr = t->x + offset;
        float *yr = t->y + offset;
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (uint32_t j = 0; j < d; j += 4) {
            float32x4_t v = vld1q_f32(xr + j);
            vsum = vfmaq_f32(vsum, v, v);
        }
        float ss = vaddvq_f32(vsum) * inv_d + t->eps;
        float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(ss));
        for (uint32_t j = 0; j < d; j += 4) {
            float32x4_t v = vmulq_f32(vld1q_f32(xr + j), vinv);
            if (t->w) v = vmulq_f32(v, vld1q_f32(t->w + j));
            vst1q_f32(yr + j, v);
        }
    }
}

static void worker_layer_norm(const pool_task_t *t, int tid, int nt) {
    const uint32_t r_start = (t->m_real * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_real * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t d = t->n;
    const float inv_d = 1.0f / (float)d;

    for (uint32_t r = r_start; r < r_end; ++r) {
        const float *xr = t->x + (size_t)r * d;
        float *yr = t->y + (size_t)r * d;
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (uint32_t j = 0; j < d; j += 4) vsum = vaddq_f32(vsum, vld1q_f32(xr + j));
        float mean = vaddvq_f32(vsum) * inv_d;
        float32x4_t vmean = vdupq_n_f32(mean);
        float32x4_t vvar = vdupq_n_f32(0.0f);
        for (uint32_t j = 0; j < d; j += 4) {
            float32x4_t df = vsubq_f32(vld1q_f32(xr + j), vmean);
            vvar = vfmaq_f32(vvar, df, df);
        }
        float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(vvar) * inv_d + t->eps));
        for (uint32_t j = 0; j < d; j += 4) {
            float32x4_t v = vmulq_f32(vsubq_f32(vld1q_f32(xr + j), vmean), vinv);
            if (t->w) v = vmulq_f32(v, vld1q_f32(t->w + j));
            if (t->bias) v = vaddq_f32(v, vld1q_f32(t->bias + j));
            vst1q_f32(yr + j, v);
        }
    }
}

/* Cephes-style vector expf (rel. err ~1e-7), input clamped to [-87, 87]. */
static inline float32x4_t vexpq_f32(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(87.0f));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504089f)));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t y = vdupq_n_f32(1.9875691500E-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), y, r);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), y, r);
    y = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), vmulq_f32(r, r), y);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(e));
}

static void worker_swiglu(const pool_task_t *t, int tid, int nt) {
    const uint32_t r_start = (t->m_real * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_real * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t ff = t->n;
    const float32x4_t one = vdupq_n_f32(1.0f);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const float *g = t->x + (size_t)r * (t->x2 ? ff : 2 * ff);
        const float *u = t->x2 ? t->x2 + (size_t)r * ff : g + ff;
        float *out = t->y + (size_t)r * ff;
        uint32_t j = 0;
        for (; j + 4 <= ff; j += 4) {
            const float32x4_t gv = vld1q_f32(g + j);
            const float32x4_t sg = vdivq_f32(gv, vaddq_f32(one, vexpq_f32(vnegq_f32(gv))));
            vst1q_f32(out + j, vmulq_f32(sg, vld1q_f32(u + j)));
        }
        for (; j < ff; ++j) out[j] = (g[j] / (1.0f + expf(-g[j]))) * u[j];
    }
}

/* Fused gate|up unpack + SwiGLU epilogue: C tiles [0, n/2) are gate, [n/2, n) are up; writes [m, n/2]. */
static inline void swiglu_store(float *out, float32x4_t g, float32x4_t u) {
    const float32x4_t sg = vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.0f), vexpq_f32(vnegq_f32(g))));
    vst1q_f32(out, vmulq_f32(sg, u));
}

static void worker_unpack_c_f16_swiglu(const pool_task_t *t, int tid, int nt) {
    const uint32_t nt_tot = t->n / 32, half = nt_tot / 2, ff = t->n / 2;
    const uint32_t r_start = (t->m_real * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_real * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint16_t *src = (const uint16_t *)t->c_src;
    const float32x4_t vscale = vdupq_n_f32(EPI_XSCALE_32);
    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t mt = r / 32, lr = r % 32, rp = lr / 2, odd = lr & 1;
        float *dst = t->y + (size_t)r * ff;
        for (uint32_t ntile = 0; ntile < half; ++ntile) {
            const uint16_t *tg = src + ((size_t)mt * nt_tot + ntile) * 1024 + rp * 64;
            const uint16_t *tu = src + ((size_t)mt * nt_tot + ntile + half) * 1024 + rp * 64;
            for (uint32_t c = 0; c < 32; c += 8) {
                float16x8x2_t zg = vld2q_f16((const __fp16 *)(tg + 2 * c));
                float16x8x2_t zu = vld2q_f16((const __fp16 *)(tu + 2 * c));
                float16x8_t hg = odd ? zg.val[1] : zg.val[0];
                float16x8_t hu = odd ? zu.val[1] : zu.val[0];
                swiglu_store(dst + ntile * 32 + c,     vmulq_f32(vcvt_f32_f16(vget_low_f16(hg)), vscale),
                                                        vmulq_f32(vcvt_f32_f16(vget_low_f16(hu)), vscale));
                swiglu_store(dst + ntile * 32 + c + 4, vmulq_f32(vcvt_f32_f16(vget_high_f16(hg)), vscale),
                                                        vmulq_f32(vcvt_f32_f16(vget_high_f16(hu)), vscale));
            }
        }
    }
}

static inline float32x4_t i8_raw_to_f32(float16x4_t h, const int32_t *cs, float32x4_t vas, const float *ws) {
    const float32x4_t raw = vsubq_f32(vmulq_f32(vcvt_f32_f16(h), vdupq_n_f32(16384.0f)),
                                      vmulq_f32(vdupq_n_f32(128.0f), vcvtq_f32_s32(vld1q_s32(cs))));
    return vmulq_f32(raw, vmulq_f32(vas, vld1q_f32(ws)));
}

static void worker_unpack_c_i8_swiglu(const pool_task_t *t, int tid, int nt) {
    const uint32_t nt_tot = t->n / 32, half = nt_tot / 2, ff = t->n / 2;
    const uint32_t r_start = (t->m_real * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_real * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint16_t *src = (const uint16_t *)t->c_src;
    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t mt = r / 64, lr = r % 64;
        const float32x4_t vas = vdupq_n_f32(t->a_scales[r]);
        float *dst = t->y + (size_t)r * ff;
        for (uint32_t ntile = 0; ntile < half; ++ntile) {
            const uint16_t *rg = src + ((size_t)mt * nt_tot + ntile) * 2048 + lr * 32;
            const uint16_t *ru = src + ((size_t)mt * nt_tot + ntile + half) * 2048 + lr * 32;
            const uint32_t cg = ntile * 32, cu = (ntile + half) * 32;
            for (uint32_t c = 0; c < 32; c += 8) {
                float16x8_t hg = vld1q_f16((const __fp16 *)(rg + c));
                float16x8_t hu = vld1q_f16((const __fp16 *)(ru + c));
                swiglu_store(dst + cg + c,
                             i8_raw_to_f32(vget_low_f16(hg), t->w_colsum + cg + c, vas, t->w_scales + cg + c),
                             i8_raw_to_f32(vget_low_f16(hu), t->w_colsum + cu + c, vas, t->w_scales + cu + c));
                swiglu_store(dst + cg + c + 4,
                             i8_raw_to_f32(vget_high_f16(hg), t->w_colsum + cg + c + 4, vas, t->w_scales + cg + c + 4),
                             i8_raw_to_f32(vget_high_f16(hu), t->w_colsum + cu + c + 4, vas, t->w_scales + cu + c + 4));
            }
        }
    }
}

static void worker_add(const pool_task_t *t, int tid, int nt) {
    const size_t total = (size_t)t->m_real * t->n;
    const size_t s = ((total * (size_t)tid) / (size_t)nt) & ~3ULL;
    const size_t e = (tid == nt - 1) ? total : (((total * (size_t)(tid + 1)) / (size_t)nt) & ~3ULL);
    size_t i = s;
    for (; i + 4 <= e; i += 4) {
        vst1q_f32(t->y + i, vaddq_f32(vld1q_f32(t->x + i), vld1q_f32(t->x2 + i)));
    }
    for (; i < e; ++i) t->y[i] = t->x[i] + t->x2[i];
}

/* Quantize x[k] into Q8 blocks of 32 (scale + int8 + block-sum) with NEON. */
static void quant_x_q8(const float *x, uint32_t k, int8_t *xq, float *xs, int32_t *xsum) {
    for (uint32_t b = 0; b < k / 32; ++b) {
        const float *p = x + b * 32;
        float32x4_t v[8];
        float32x4_t am = vdupq_n_f32(0.0f);
        for (int i = 0; i < 8; ++i) { v[i] = vld1q_f32(p + 4 * i); am = vmaxq_f32(am, vabsq_f32(v[i])); }
        const float amax = vmaxvq_f32(am);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xs[b] = d;
        const float32x4_t vid = vdupq_n_f32(id);
        int16x8_t q16[4];
        for (int i = 0; i < 4; ++i) {
            int32x4_t a = vcvtnq_s32_f32(vmulq_f32(v[2 * i], vid));
            int32x4_t c = vcvtnq_s32_f32(vmulq_f32(v[2 * i + 1], vid));
            q16[i] = vcombine_s16(vqmovn_s32(a), vqmovn_s32(c));
        }
        vst1q_s8(xq + b * 32,      vcombine_s8(vqmovn_s16(q16[0]), vqmovn_s16(q16[1])));
        vst1q_s8(xq + b * 32 + 16, vcombine_s8(vqmovn_s16(q16[2]), vqmovn_s16(q16[3])));
        int16x8_t s16 = vaddq_s16(vaddq_s16(q16[0], q16[1]), vaddq_s16(q16[2], q16[3]));
        xsum[b] = vaddlvq_s16(s16);
    }
}

/* Repack GGML Q4_0 [n, k] rows into 4-row-interleaved groups:
 *   per group G (rows 4G..4G+3), per block b: [d0 d1 d2 d3 : 4 x f16][V0 V1 V2 V3 : 4 x 16 B],
 *   V_j = for r in 0..3: qs_r[4j..4j+3]  (so one 16 B vector = 4 rows x 4 packed bytes).
 * One contiguous 72 B stream per block feeds all 4 rows; lanes of vusdot give row sums directly. */
static uint8_t *repack_q4x4(const uint8_t *src, uint32_t n, uint32_t k, size_t *bytes_out) {
    const uint32_t nb = k / 32;
    const size_t bytes = (size_t)(n / 4) * nb * 72;
    const size_t cap = align_up(bytes, 2ULL << 20);
    void *aligned;
    if (posix_memalign(&aligned, 2ULL << 20, cap) != 0) return NULL;
    uint8_t *dst = aligned;
    madvise(dst, cap, MADV_HUGEPAGE);
    const size_t row_bytes = (size_t)nb * 18;
    for (uint32_t g = 0; g < n / 4; ++g) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t *o = dst + ((size_t)g * nb + b) * 72;
            for (uint32_t r = 0; r < 4; ++r) {
                const uint8_t *blk = src + (size_t)(4 * g + r) * row_bytes + (size_t)b * 18;
                memcpy(o + 2 * r, blk, 2);
                for (uint32_t j = 0; j < 4; ++j) memcpy(o + 8 + j * 16 + r * 4, blk + 2 + j * 4, 4);
            }
        }
    }
    *bytes_out = bytes;
    return dst;
}

/* 4-row-interleaved i8mm (usdot) Q4_0 GEMV. Dynamic chunk scheduling so a core stolen by
 * another process never stalls the barrier on a fixed slice. */
static void worker_gemv_q4_0(const pool_task_t *t, int tid, int nt) {
    const uint32_t n = t->n, nb = t->k / 32;
    const uint32_t groups = n / 4;
    const size_t g_bytes = (size_t)nb * 72;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const uint32_t chunk = t->chunk ? t->chunk : groups;
    uint32_t gs, ge;
    if (!t->work_ctr) { gs = 0; ge = groups; (void)tid; (void)nt; }
    else { gs = ge = 0; }

    for (;;) {
        if (t->work_ctr) {
            gs = __atomic_fetch_add(t->work_ctr, chunk, __ATOMIC_RELAXED);
            if (gs >= groups) break;
            ge = gs + chunk < groups ? gs + chunk : groups;
        }
        for (uint32_t g = gs; g < ge; ++g) {
            const uint8_t *w = t->q4x4 + (size_t)g * g_bytes;
            float32x4_t facc0 = vdupq_n_f32(0.0f), facc1 = vdupq_n_f32(0.0f);
            uint32_t b = 0;
            for (; b + 2 <= nb; b += 2) {
                __builtin_prefetch(w + (size_t)(b + 6) * 72, 0, 0);
                __builtin_prefetch(w + (size_t)(b + 6) * 72 + 64, 0, 0);
                for (int u = 0; u < 2; ++u) {
                    const uint8_t *blk = w + (size_t)(b + u) * 72;
                    const int8x16_t x_lo = vld1q_s8(t->xq_i8 + (b + u) * 32);
                    const int8x16_t x_hi = vld1q_s8(t->xq_i8 + (b + u) * 32 + 16);
                    const float32x4_t dv = vcvt_f32_f16(vld1_f16((const __fp16 *)blk));
                    const uint8x16_t v0 = vld1q_u8(blk + 8), v1 = vld1q_u8(blk + 24);
                    const uint8x16_t v2 = vld1q_u8(blk + 40), v3 = vld1q_u8(blk + 56);
                    int32x4_t acc = vusdotq_laneq_s32(vdupq_n_s32(0), vandq_u8(v0, mask0f), x_lo, 0);
                    acc = vusdotq_laneq_s32(acc, vandq_u8(v1, mask0f), x_lo, 1);
                    acc = vusdotq_laneq_s32(acc, vandq_u8(v2, mask0f), x_lo, 2);
                    acc = vusdotq_laneq_s32(acc, vandq_u8(v3, mask0f), x_lo, 3);
                    acc = vusdotq_laneq_s32(acc, vshrq_n_u8(v0, 4), x_hi, 0);
                    acc = vusdotq_laneq_s32(acc, vshrq_n_u8(v1, 4), x_hi, 1);
                    acc = vusdotq_laneq_s32(acc, vshrq_n_u8(v2, 4), x_hi, 2);
                    acc = vusdotq_laneq_s32(acc, vshrq_n_u8(v3, 4), x_hi, 3);
                    acc = vsubq_s32(acc, vdupq_n_s32(8 * t->xq_sums[b + u]));
                    const float32x4_t sc = vmulq_n_f32(dv, t->xq_scales[b + u]);
                    if (u == 0) facc0 = vfmaq_f32(facc0, vcvtq_f32_s32(acc), sc);
                    else        facc1 = vfmaq_f32(facc1, vcvtq_f32_s32(acc), sc);
                }
            }
            for (; b < nb; ++b) {
                const uint8_t *blk = w + (size_t)b * 72;
                const int8x16_t x_lo = vld1q_s8(t->xq_i8 + b * 32);
                const int8x16_t x_hi = vld1q_s8(t->xq_i8 + b * 32 + 16);
                const float32x4_t dv = vcvt_f32_f16(vld1_f16((const __fp16 *)blk));
                const uint8x16_t v0 = vld1q_u8(blk + 8), v1 = vld1q_u8(blk + 24);
                const uint8x16_t v2 = vld1q_u8(blk + 40), v3 = vld1q_u8(blk + 56);
                int32x4_t acc = vusdotq_laneq_s32(vdupq_n_s32(0), vandq_u8(v0, mask0f), x_lo, 0);
                acc = vusdotq_laneq_s32(acc, vandq_u8(v1, mask0f), x_lo, 1);
                acc = vusdotq_laneq_s32(acc, vandq_u8(v2, mask0f), x_lo, 2);
                acc = vusdotq_laneq_s32(acc, vandq_u8(v3, mask0f), x_lo, 3);
                acc = vusdotq_laneq_s32(acc, vshrq_n_u8(v0, 4), x_hi, 0);
                acc = vusdotq_laneq_s32(acc, vshrq_n_u8(v1, 4), x_hi, 1);
                acc = vusdotq_laneq_s32(acc, vshrq_n_u8(v2, 4), x_hi, 2);
                acc = vusdotq_laneq_s32(acc, vshrq_n_u8(v3, 4), x_hi, 3);
                acc = vsubq_s32(acc, vdupq_n_s32(8 * t->xq_sums[b]));
                facc0 = vfmaq_f32(facc0, vcvtq_f32_s32(acc), vmulq_n_f32(dv, t->xq_scales[b]));
            }
            float res[4];
            vst1q_f32(res, vaddq_f32(facc0, facc1));
            for (uint32_t j = 0; j < 4; ++j) {
                float v = res[j];
                if (t->bias) v += t->bias[4 * g + j];
                if (t->epi != HEX_EPI_NONE) v = apply_epi(v, t->epi);
                t->y[4 * g + j] = v;
            }
        }
        if (!t->work_ctr) break;
    }
}

/* Repack GGML Q8_0 [n, k] rows (34 B per 32) into 4-row-interleaved groups:
 *   per group G (rows 4G..4G+3), per block b: [d0 d1 d2 d3 : 4 x f16][V0..V7 : 8 x 16 B],
 *   V_j = for r in 0..3: qs_r[4j..4j+3]  (one 16 B vector = 4 rows x 4 int8).
 * With lane-indexed sdot (vdotq_laneq_s32) the 4 accumulator lanes ARE the 4 row sums. */
static uint8_t *repack_q8x4(const uint8_t *src, uint32_t n, uint32_t k, size_t *bytes_out) {
    const uint32_t nb = k / 32;
    const size_t bytes = (size_t)(n / 4) * nb * 136;
    const size_t cap = align_up(bytes, 2ULL << 20);
    void *aligned;
    if (posix_memalign(&aligned, 2ULL << 20, cap) != 0) return NULL;
    uint8_t *dst = aligned;
    madvise(dst, cap, MADV_HUGEPAGE);
    const size_t row_bytes = (size_t)nb * 34;
    for (uint32_t g = 0; g < n / 4; ++g) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t *o = dst + ((size_t)g * nb + b) * 136;
            for (uint32_t r = 0; r < 4; ++r) {
                const uint8_t *blk = src + (size_t)(4 * g + r) * row_bytes + (size_t)b * 34;
                memcpy(o + 2 * r, blk, 2);
                for (uint32_t j = 0; j < 8; ++j) memcpy(o + 8 + j * 16 + r * 4, blk + 2 + j * 4, 4);
            }
        }
    }
    *bytes_out = bytes;
    return dst;
}

/* 4-row-interleaved Q8_0 GEMV (signed x signed, lane-indexed sdot). Same dynamic chunking as Q4_0. */
static void worker_gemv_q8_0(const pool_task_t *t, int tid, int nt) {
    const uint32_t n = t->n, nb = t->k / 32;
    const uint32_t groups = n / 4;
    const size_t g_bytes = (size_t)nb * 136;
    const uint32_t chunk = t->chunk ? t->chunk : groups;
    uint32_t gs, ge;
    if (!t->work_ctr) { gs = 0; ge = groups; (void)tid; (void)nt; }
    else { gs = ge = 0; }

    for (;;) {
        if (t->work_ctr) {
            gs = __atomic_fetch_add(t->work_ctr, chunk, __ATOMIC_RELAXED);
            if (gs >= groups) break;
            ge = gs + chunk < groups ? gs + chunk : groups;
        }
        for (uint32_t g = gs; g < ge; ++g) {
            const uint8_t *w = t->q8x4 + (size_t)g * g_bytes;
            float32x4_t facc0 = vdupq_n_f32(0.0f), facc1 = vdupq_n_f32(0.0f);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = w + (size_t)b * 136;
                __builtin_prefetch(blk + 6 * 136, 0, 0);
                __builtin_prefetch(blk + 6 * 136 + 64, 0, 0);
                __builtin_prefetch(blk + 6 * 136 + 128, 0, 0);
                const int8x16_t x_lo = vld1q_s8(t->xq_i8 + b * 32);
                const int8x16_t x_hi = vld1q_s8(t->xq_i8 + b * 32 + 16);
                const float32x4_t dv = vcvt_f32_f16(vld1_f16((const __fp16 *)blk));
                int32x4_t acc = vdotq_laneq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)blk + 8),   x_lo, 0);
                acc = vdotq_laneq_s32(acc, vld1q_s8((const int8_t *)blk + 24),  x_lo, 1);
                acc = vdotq_laneq_s32(acc, vld1q_s8((const int8_t *)blk + 40),  x_lo, 2);
                acc = vdotq_laneq_s32(acc, vld1q_s8((const int8_t *)blk + 56),  x_lo, 3);
                acc = vdotq_laneq_s32(acc, vld1q_s8((const int8_t *)blk + 72),  x_hi, 0);
                acc = vdotq_laneq_s32(acc, vld1q_s8((const int8_t *)blk + 88),  x_hi, 1);
                acc = vdotq_laneq_s32(acc, vld1q_s8((const int8_t *)blk + 104), x_hi, 2);
                acc = vdotq_laneq_s32(acc, vld1q_s8((const int8_t *)blk + 120), x_hi, 3);
                const float32x4_t sc = vmulq_n_f32(dv, t->xq_scales[b]);
                if (b & 1) facc1 = vfmaq_f32(facc1, vcvtq_f32_s32(acc), sc);
                else       facc0 = vfmaq_f32(facc0, vcvtq_f32_s32(acc), sc);
            }
            float res[4];
            vst1q_f32(res, vaddq_f32(facc0, facc1));
            for (uint32_t j = 0; j < 4; ++j) {
                float v = res[j];
                if (t->bias) v += t->bias[4 * g + j];
                if (t->epi != HEX_EPI_NONE) v = apply_epi(v, t->epi);
                t->y[4 * g + j] = v;
            }
        }
        if (!t->work_ctr) break;
    }
}


/* ---- Multi-row (speculative-verify) GEMV: weights stream from DRAM once for all rows. ----
 * Each row follows EXACTLY the same operation order as the single-row kernels above (same sdot
 * chain, same even/odd block accumulators), so row r is bit-identical to an M=1 call. */
static inline __attribute__((always_inline)) void q4_tile(const uint8_t *w, uint32_t nb, const int8_t *const *xq,
                                                          const float *const *xs, const int32_t *const *xsum,
                                                          float32x4_t *out, const int NR) {
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    float32x4_t facc[2][4];
    for (int r = 0; r < NR; ++r) { facc[0][r] = vdupq_n_f32(0.0f); facc[1][r] = vdupq_n_f32(0.0f); }
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 72;
        __builtin_prefetch(blk + 6 * 72, 0, 0);
        const float32x4_t dv = vcvt_f32_f16(vld1_f16((const __fp16 *)blk));
        const uint8x16_t v0 = vld1q_u8(blk + 8), v1 = vld1q_u8(blk + 24);
        const uint8x16_t v2 = vld1q_u8(blk + 40), v3 = vld1q_u8(blk + 56);
        const uint8x16_t l0 = vandq_u8(v0, mask0f), l1 = vandq_u8(v1, mask0f);
        const uint8x16_t l2 = vandq_u8(v2, mask0f), l3 = vandq_u8(v3, mask0f);
        const uint8x16_t h0 = vshrq_n_u8(v0, 4), h1 = vshrq_n_u8(v1, 4);
        const uint8x16_t h2 = vshrq_n_u8(v2, 4), h3 = vshrq_n_u8(v3, 4);
        for (int r = 0; r < NR; ++r) {
            const int8x16_t x_lo = vld1q_s8(xq[r] + b * 32);
            const int8x16_t x_hi = vld1q_s8(xq[r] + b * 32 + 16);
            /* two independent int32 chains (lo / hi nibbles) break the usdot dependency chain; ints are exact,
             * so the sum equals the single-row kernel's single chain bit for bit */
            int32x4_t acc_a = vusdotq_laneq_s32(vdupq_n_s32(0), l0, x_lo, 0);
            int32x4_t acc_b = vusdotq_laneq_s32(vdupq_n_s32(0), h0, x_hi, 0);
            acc_a = vusdotq_laneq_s32(acc_a, l1, x_lo, 1);
            acc_b = vusdotq_laneq_s32(acc_b, h1, x_hi, 1);
            acc_a = vusdotq_laneq_s32(acc_a, l2, x_lo, 2);
            acc_b = vusdotq_laneq_s32(acc_b, h2, x_hi, 2);
            acc_a = vusdotq_laneq_s32(acc_a, l3, x_lo, 3);
            acc_b = vusdotq_laneq_s32(acc_b, h3, x_hi, 3);
            int32x4_t acc = vaddq_s32(acc_a, acc_b);
            acc = vsubq_s32(acc, vdupq_n_s32(8 * xsum[r][b]));
            const float32x4_t sc = vmulq_n_f32(dv, xs[r][b]);
            facc[b & 1][r] = vfmaq_f32(facc[b & 1][r], vcvtq_f32_s32(acc), sc);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = vaddq_f32(facc[0][r], facc[1][r]);
}

static inline __attribute__((always_inline)) void q8_tile(const uint8_t *w, uint32_t nb, const int8_t *const *xq,
                                                          const float *const *xs, float32x4_t *out, const int NR) {
    float32x4_t facc[2][4];
    for (int r = 0; r < NR; ++r) { facc[0][r] = vdupq_n_f32(0.0f); facc[1][r] = vdupq_n_f32(0.0f); }
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 136;
        __builtin_prefetch(blk + 6 * 136, 0, 0);
        __builtin_prefetch(blk + 6 * 136 + 64, 0, 0);
        __builtin_prefetch(blk + 6 * 136 + 128, 0, 0);
        const float32x4_t dv = vcvt_f32_f16(vld1_f16((const __fp16 *)blk));
        int8x16_t wv[8];
        for (int j = 0; j < 8; ++j) wv[j] = vld1q_s8((const int8_t *)blk + 8 + 16 * j);
        for (int r = 0; r < NR; ++r) {
            const int8x16_t x_lo = vld1q_s8(xq[r] + b * 32);
            const int8x16_t x_hi = vld1q_s8(xq[r] + b * 32 + 16);
            int32x4_t acc_a = vdotq_laneq_s32(vdupq_n_s32(0), wv[0], x_lo, 0);
            int32x4_t acc_b = vdotq_laneq_s32(vdupq_n_s32(0), wv[4], x_hi, 0);
            acc_a = vdotq_laneq_s32(acc_a, wv[1], x_lo, 1);
            acc_b = vdotq_laneq_s32(acc_b, wv[5], x_hi, 1);
            acc_a = vdotq_laneq_s32(acc_a, wv[2], x_lo, 2);
            acc_b = vdotq_laneq_s32(acc_b, wv[6], x_hi, 2);
            acc_a = vdotq_laneq_s32(acc_a, wv[3], x_lo, 3);
            acc_b = vdotq_laneq_s32(acc_b, wv[7], x_hi, 3);
            const int32x4_t acc = vaddq_s32(acc_a, acc_b);
            const float32x4_t sc = vmulq_n_f32(dv, xs[r][b]);
            facc[b & 1][r] = vfmaq_f32(facc[b & 1][r], vcvtq_f32_s32(acc), sc);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = vaddq_f32(facc[0][r], facc[1][r]);
}

static void worker_moe_m1(const pool_task_t *task) {
    const uint32_t ff = task->k, d = task->n;
    const int down = task->kind == JOB_MOE_M1_DOWN;
    const uint32_t nb = (down ? ff : d) / 32;
    const size_t stride = (size_t)nb * 72;
    const uint32_t groups = (down ? d : ff) / 4;
    const uint32_t chunk = task->chunk;
    const uint32_t jobs = (groups / chunk) * (down ? 1 : task->m_real);
    for (;;) {
        const uint32_t job = __atomic_fetch_add(task->work_ctr, 1, __ATOMIC_RELAXED);
        if (job >= jobs) break;
        const uint32_t g0 = (job % (groups / chunk)) * chunk;
        if (!down) {
            const uint32_t e = job / (groups / chunk);
            const uint8_t *gate = task->expert_slots[task->expert_ids[3 * task->routes[e].expert]].q4x4;
            const uint8_t *up = gate + (size_t)groups * stride;
            for (uint32_t i = g0; i < g0 + chunk; ++i) {
                float32x4_t a, b;
                q4_tile(gate + i * stride, nb, &task->xq_i8, &task->xq_scales, &task->xq_sums, &a, 1);
                q4_tile(up + i * stride, nb, &task->xq_i8, &task->xq_scales, &task->xq_sums, &b, 1);
                swiglu_store(task->y + (size_t)e * ff + 4 * i, a, b);
            }
        } else {
            float32x4_t acc[8] = {0};
            for (uint32_t e = 0; e < task->m_real; ++e) {
                const moe_route_t route = task->routes[e];
                const uint8_t *w = task->expert_slots[task->expert_ids[3 * route.expert + 2]].q4x4;
                const int8_t *q = task->xq_i8 + (size_t)e * ff;
                const float *scales = task->xq_scales + (size_t)e * nb;
                const int32_t *sums = task->xq_sums + (size_t)e * nb;
                for (uint32_t i = 0; i < chunk; ++i) {
                    float32x4_t value;
                    q4_tile(w + (g0 + i) * stride, nb, &q, &scales, &sums, &value, 1);
                    acc[i] = vfmaq_n_f32(acc[i], value, route.prob);
                }
            }
            for (uint32_t i = 0; i < chunk; ++i)
                vst1q_f32(task->y + 4 * (g0 + i), acc[i]);
        }
    }
}

static void worker_gemv_mr(const pool_task_t *t, int is_q8) {
    const uint32_t n = t->n, k = t->k, nb = k / 32, groups = n / 4, M = t->m_real;
    const size_t g_bytes = (size_t)nb * (is_q8 ? 136 : 72);
    const uint8_t *base = is_q8 ? t->q8x4 : t->q4x4;
    const uint32_t chunk = t->chunk ? t->chunk : groups;
    for (;;) {
        const uint32_t gs = __atomic_fetch_add(t->work_ctr, chunk, __ATOMIC_RELAXED);
        if (gs >= groups) break;
        const uint32_t ge = gs + chunk < groups ? gs + chunk : groups;
        for (uint32_t g = gs; g < ge; ++g) {
            const uint8_t *w = base + (size_t)g * g_bytes;
            for (uint32_t r0 = 0; r0 < M; r0 += 4) {
                const int NR = (M - r0 < 4) ? (int)(M - r0) : 4;
                const int8_t *xq[4]; const float *xs[4]; const int32_t *xsum[4];
                for (int r = 0; r < NR; ++r) {
                    xq[r] = t->xq_i8 + (size_t)(r0 + r) * k;
                    xs[r] = t->xq_scales + (size_t)(r0 + r) * nb;
                    xsum[r] = t->xq_sums + (size_t)(r0 + r) * nb;
                }
                float32x4_t out[4];
                if (is_q8) {
                    switch (NR) { case 1: q8_tile(w, nb, xq, xs, out, 1); break; case 2: q8_tile(w, nb, xq, xs, out, 2); break;
                                  case 3: q8_tile(w, nb, xq, xs, out, 3); break; default: q8_tile(w, nb, xq, xs, out, 4); break; }
                } else {
                    switch (NR) { case 1: q4_tile(w, nb, xq, xs, xsum, out, 1); break; case 2: q4_tile(w, nb, xq, xs, xsum, out, 2); break;
                                  case 3: q4_tile(w, nb, xq, xs, xsum, out, 3); break; default: q4_tile(w, nb, xq, xs, xsum, out, 4); break; }
                }
                for (int r = 0; r < NR; ++r) {
                    float res[4];
                    vst1q_f32(res, out[r]);
                    float *y = t->y + (size_t)(r0 + r) * n + 4 * g;
                    for (uint32_t j = 0; j < 4; ++j) {
                        float v = res[j];
                        if (t->bias) v += t->bias[4 * g + j];
                        if (t->epi != HEX_EPI_NONE) v = apply_epi(v, t->epi);
                        y[j] = v;
                    }
                }
            }
        }
    }
}

/* In-place RoPE on token-major QKV buffer [m_real, row_stride] using precomputed cos/sin LUT. */
static inline void rope_head(float *p, const float *cs_row, const float *sn_row, uint32_t half, int neox) {
    uint32_t i = 0;
    if (!neox) {
        for (; i + 4 <= half; i += 4) {
            float32x4x2_t xv = vld2q_f32(p + 2 * i);
            const float32x4_t cs = vld1q_f32(cs_row + i), sn = vld1q_f32(sn_row + i);
            float32x4x2_t o;
            o.val[0] = vfmsq_f32(vmulq_f32(xv.val[0], cs), xv.val[1], sn);
            o.val[1] = vfmaq_f32(vmulq_f32(xv.val[1], cs), xv.val[0], sn);
            vst2q_f32(p + 2 * i, o);
        }
        for (; i < half; ++i) {
            const float cs = cs_row[i], sn = sn_row[i], x0 = p[2 * i], x1 = p[2 * i + 1];
            p[2 * i] = x0 * cs - x1 * sn;
            p[2 * i + 1] = x0 * sn + x1 * cs;
        }
    } else {
        for (; i + 4 <= half; i += 4) {
            const float32x4_t x0 = vld1q_f32(p + i), x1 = vld1q_f32(p + i + half);
            const float32x4_t cs = vld1q_f32(cs_row + i), sn = vld1q_f32(sn_row + i);
            vst1q_f32(p + i, vfmsq_f32(vmulq_f32(x0, cs), x1, sn));
            vst1q_f32(p + i + half, vfmaq_f32(vmulq_f32(x1, cs), x0, sn));
        }
        for (; i < half; ++i) {
            const float cs = cs_row[i], sn = sn_row[i], x0 = p[i], x1 = p[i + half];
            p[i] = x0 * cs - x1 * sn;
            p[i + half] = x0 * sn + x1 * cs;
        }
    }
}

static void worker_rope(const pool_task_t *t, int tid, int nt) {
    const uint32_t r_start = (t->m_real * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t r_end   = (t->m_real * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t D = t->head_dim, half = D / 2;
    const uint32_t stride = t->row_stride;

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t pos = t->row_pos ? t->row_pos[r] : t->pos_offset + r;
        const float *cs_row = t->rope_cos + (size_t)pos * half;
        const float *sn_row = t->rope_sin + (size_t)pos * half;
        float *row = t->y + (size_t)r * stride;
        for (uint32_t h = 0; h < t->n_heads; ++h)
            rope_head(row + t->col_off + h * D, cs_row, sn_row, half, t->neox_style);
        for (uint32_t h = 0; h < t->n_kv_heads; ++h)
            rope_head(row + t->k_col_off + h * D, cs_row, sn_row, half, t->neox_style);
    }
}

/* Q6_K row . Q8_K activation (integer NEON vdotq_s32) */
/* Q6_K row . Q8_K activation rows. The 6-bit unpack is done once per block and shared by NR activation rows;
 * per-block integer partial sums are kept as vectors (scale applied with vmlaq_n_s32, one horizontal add per
 * block) -- integer arithmetic is exact, so every row equals the classic per-dot vaddv formulation bit for bit. */
static inline __attribute__((always_inline)) void lm_q6k_tile(const uint8_t *row, uint32_t nb, const int8_t *const *xq,
                                                              const float *const *xs, float *sum, const int NR) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const int8x16_t  v32 = vdupq_n_s8(32);
    for (int r = 0; r < NR; ++r) sum[r] = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * 210;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t  *sc = (const int8_t *)(blk + 192);
        uint16_t d16;
        memcpy(&d16, blk + 208, 2);
        const float dw = f16_bits_to_f32(d16);
        int32x4_t acc[8];
        for (int r = 0; r < NR; ++r) acc[r] = vdupq_n_s32(0);
        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; l += 16) {
                const int is = l / 16;
                uint8x16_t ql0 = vld1q_u8(ql + l);
                uint8x16_t ql1 = vld1q_u8(ql + l + 32);
                uint8x16_t qhv = vld1q_u8(qh + l);
                int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m0f), vshlq_n_u8(vandq_u8(qhv, m03), 4))), v32);
                int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m03), 4))), v32);
                int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m03), 4))), v32);
                int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), v32);
                const int s0 = sc[is + 0], s2 = sc[is + 2], s4 = sc[is + 4], s6 = sc[is + 6];
                for (int r = 0; r < NR; ++r) {
                    const int8_t *xb = xq[r] + b * 256 + half * 128;
                    acc[r] = vmlaq_n_s32(acc[r], vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xb + l +  0)), s0);
                    acc[r] = vmlaq_n_s32(acc[r], vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(xb + l + 32)), s2);
                    acc[r] = vmlaq_n_s32(acc[r], vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(xb + l + 64)), s4);
                    acc[r] = vmlaq_n_s32(acc[r], vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(xb + l + 96)), s6);
                }
            }
            ql += 64; qh += 32; sc += 8;
        }
        for (int r = 0; r < NR; ++r) {
            const float d = dw * xs[r][b];
            sum[r] += d * (float)vaddvq_s32(acc[r]);
        }
    }
}

static inline void lm_q6k_rows(const uint8_t *row, uint32_t nb, const int8_t *const *xq, const float *const *xs,
                               float *sum, int nr) {
    switch (nr) {
    case 1: lm_q6k_tile(row, nb, xq, xs, sum, 1); break;
    case 2: lm_q6k_tile(row, nb, xq, xs, sum, 2); break;
    case 3: lm_q6k_tile(row, nb, xq, xs, sum, 3); break;
    case 4: lm_q6k_tile(row, nb, xq, xs, sum, 4); break;
    case 5: lm_q6k_tile(row, nb, xq, xs, sum, 5); break;
    case 6: lm_q6k_tile(row, nb, xq, xs, sum, 6); break;
    case 7: lm_q6k_tile(row, nb, xq, xs, sum, 7); break;
    default: lm_q6k_tile(row, nb, xq, xs, sum, 8); break;
    }
}

static inline float lm_row_q6_k(const uint8_t *row, uint32_t nb, const int8_t *xq, const float *xs) {
    float sum;
    lm_q6k_tile(row, nb, &xq, &xs, &sum, 1);
    return sum;
}

/* Q8_0 row . Q8_0 activation */
static inline float lm_row_q8_0(const uint8_t *row, uint32_t nb, const int8_t *xq, const float *xs) {
    float32x4_t fa = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * 34;
        uint16_t d16;
        memcpy(&d16, blk, 2);
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)blk + 2), vld1q_s8(xq + b * 32));
        acc = vdotq_s32(acc, vld1q_s8((const int8_t *)blk + 18), vld1q_s8(xq + b * 32 + 16));
        fa = vfmaq_n_f32(fa, vcvtq_f32_s32(acc), f16_bits_to_f32(d16) * xs[b]);
    }
    return vaddvq_f32(fa);
}

/* F16 row . F32 activation */
static inline float lm_row_f16(const uint8_t *row, uint32_t dim, const float *x) {
    const __fp16 *w = (const __fp16 *)row;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (uint32_t i = 0; i < dim; i += 8) {
        const float16x8_t h = vld1q_f16(w + i);
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h)),  vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x + i + 4));
    }
    return vaddvq_f32(vaddq_f32(a0, a1));
}

/* Parallel LM head (Q6_K / Q8_0 / F16): optional full-logit output (t->y), per-thread argmax. */
static void worker_lm_head(const pool_task_t *t, int tid, int nt) {
    const uint32_t vocab = t->n, dim = t->k;
    size_t row_bytes;
    switch (t->lm_type) {
    case HEX_LM_Q8_0: row_bytes = (size_t)(dim / 32) * 34; break;
    case HEX_LM_F16:  row_bytes = (size_t)dim * 2; break;
    default:          row_bytes = (size_t)(dim / 256) * 210; break;
    }
    const uint32_t nb = (t->lm_type == HEX_LM_Q8_0) ? dim / 32 : dim / 256;
    const uint8_t *base = (const uint8_t *)t->c_src;
    float best_v = -1e30f;
    int best_id = 0;
    const uint32_t chunk = t->chunk ? t->chunk : vocab;
    (void)nt;

    for (;;) {
        uint32_t v_start = 0, v_end = vocab;
        if (t->work_ctr) {
            v_start = __atomic_fetch_add(t->work_ctr, chunk, __ATOMIC_RELAXED);
            if (v_start >= vocab) break;
            v_end = v_start + chunk < vocab ? v_start + chunk : vocab;
        }
        for (uint32_t v = v_start; v < v_end; ++v) {
            if (v + 4 < v_end) __builtin_prefetch(base + (size_t)(v + 4) * row_bytes, 0, 0);
            const uint8_t *row = base + (size_t)v * row_bytes;
            float sum;
            if (t->lm_type == HEX_LM_Q8_0)     sum = lm_row_q8_0(row, nb, t->xq_i8, t->xq_scales);
            else if (t->lm_type == HEX_LM_F16) sum = lm_row_f16(row, dim, t->x);
            else                               sum = lm_row_q6_k(row, nb, t->xq_i8, t->xq_scales);
            if (t->y) t->y[v] = sum;
            if (sum > best_v || (sum == best_v && (int)v < best_id)) { best_v = sum; best_id = (int)v; }
        }
        if (!t->work_ctr) break;
    }
    t->lm_best_val[tid] = best_v;
    t->lm_best_id[tid] = best_id;
}

/* Batched LM head: each vocab row is streamed from DRAM once and dotted with all m_real hidden rows.
 * Per-row math == lm_row_*(): argmax is bit-identical to m_real separate hex_lm_head() calls. */
static void worker_lm_head_mr(const pool_task_t *t, int tid, int nt) {
    (void)nt;
    const uint32_t vocab = t->n, dim = t->k, M = t->m_real;
    size_t row_bytes;
    switch (t->lm_type) {
    case HEX_LM_Q8_0: row_bytes = (size_t)(dim / 32) * 34; break;
    case HEX_LM_F16:  row_bytes = (size_t)dim * 2; break;
    default:          row_bytes = (size_t)(dim / 256) * 210; break;
    }
    const uint32_t nb = (t->lm_type == HEX_LM_Q8_0) ? dim / 32 : dim / 256;
    const uint32_t xs_stride = nb;
    const uint8_t *base = (const uint8_t *)t->c_src;
    float best_v[MAX_MR];
    int best_id[MAX_MR];
    for (uint32_t r = 0; r < MAX_MR; ++r) { best_v[r] = -1e30f; best_id[r] = 0; }
    const uint32_t chunk = t->chunk ? t->chunk : vocab;
    for (;;) {
        const uint32_t v_start = __atomic_fetch_add(t->work_ctr, chunk, __ATOMIC_RELAXED);
        if (v_start >= vocab) break;
        const uint32_t v_end = v_start + chunk < vocab ? v_start + chunk : vocab;
        for (uint32_t v = v_start; v < v_end; ++v) {
            if (v + 4 < v_end) __builtin_prefetch(base + (size_t)(v + 4) * row_bytes, 0, 0);
            const uint8_t *row = base + (size_t)v * row_bytes;
            if (t->lm_type == HEX_LM_Q6_K) {
                for (uint32_t r0 = 0; r0 < M; r0 += 8) {
                    const int nr = (M - r0 < 8) ? (int)(M - r0) : 8;
                    const int8_t *xqs[8]; const float *xss[8]; float sums[8];
                    for (int r = 0; r < nr; ++r) { xqs[r] = t->xq_i8 + (size_t)(r0 + r) * dim; xss[r] = t->xq_scales + (size_t)(r0 + r) * xs_stride; }
                    lm_q6k_rows(row, nb, xqs, xss, sums, nr);
                    for (int r = 0; r < nr; ++r) {
                        const uint32_t rr = r0 + (uint32_t)r;
                        if (t->y) t->y[(size_t)rr * vocab + v] = sums[r];
                        if (sums[r] > best_v[rr] || (sums[r] == best_v[rr] && (int)v < best_id[rr])) { best_v[rr] = sums[r]; best_id[rr] = (int)v; }
                    }
                }
                continue;
            }
            for (uint32_t r = 0; r < M; ++r) {
                float sum;
                if (t->lm_type == HEX_LM_Q8_0)     sum = lm_row_q8_0(row, nb, t->xq_i8 + (size_t)r * dim, t->xq_scales + (size_t)r * xs_stride);
                else if (t->lm_type == HEX_LM_F16) sum = lm_row_f16(row, dim, t->x + (size_t)r * dim);
                else                               sum = lm_row_q6_k(row, nb, t->xq_i8 + (size_t)r * dim, t->xq_scales + (size_t)r * xs_stride);
                if (t->y) t->y[(size_t)r * vocab + v] = sum;
                if (sum > best_v[r] || (sum == best_v[r] && (int)v < best_id[r])) { best_v[r] = sum; best_id[r] = (int)v; }
            }
        }
    }
    for (uint32_t r = 0; r < M; ++r) {
        t->lm_best_val[(size_t)tid * MAX_MR + r] = best_v[r];
        t->lm_best_id[(size_t)tid * MAX_MR + r] = best_id[r];
    }
}

/* Multi-head GQA KV-cache attention for M<16 decode / speculative verify (or pos_offset > 0).
 * Work unit = (row, head) so M verify rows spread over all threads; every unit runs the same code, so row r of an
 * M-row verify is bit-identical to the M=1 decode of that position. 4 independent FMA chains per dot, NEON exp. */
static void worker_attn_decode(const pool_task_t *t, int sl, int ns, int worker_tid) {
    const uint32_t H_q = t->n_heads, H_kv = t->n_kv_heads, D = t->head_dim;
    const uint32_t groups = H_q / H_kv;
    const uint32_t kv_stride = H_kv * D;
    const uint32_t out_stride = H_q * D;
    const float scale = 1.0f / sqrtf((float)D);
    const uint32_t units = t->m_real * H_q;
    const uint32_t u0 = (uint32_t)(((uint64_t)units * (uint64_t)sl) / (uint64_t)ns);
    const uint32_t u1 = (uint32_t)(((uint64_t)units * (uint64_t)(sl + 1)) / (uint64_t)ns);

    /* Per-OS-thread heap softmax scratch sized dynamically for active kv_len (removes 8K thread-stack cap). */
    float *scores = t->attn_scores + (size_t)worker_tid * t->attn_scores_stride;
    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t r = u / H_q, hq = u % H_q;
        const uint32_t hkv = hq / groups;
        const uint32_t cur_pos = t->row_pos ? t->row_pos[r] : t->pos_offset + r;
        const uint32_t kv_len = (t->is_causal || t->row_pos) ? (cur_pos + 1) : t->kv_real;
        const float *q = t->x + (size_t)r * t->row_stride + t->col_off + hq * D;
        const size_t soff = t->row_slot ? (size_t)t->row_slot[r] * t->slot_stride : 0;
        const float *kv_k = t->kv_k + soff, *kv_v = t->kv_v + soff;
        float rmax = -1e30f;
        for (uint32_t p = 0; p < kv_len; ++p) {
            const float *kp = kv_k + (size_t)p * kv_stride + hkv * D;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            for (uint32_t d = 0; d < D; d += 16) {
                a0 = vfmaq_f32(a0, vld1q_f32(q + d),      vld1q_f32(kp + d));
                a1 = vfmaq_f32(a1, vld1q_f32(q + d + 4),  vld1q_f32(kp + d + 4));
                a2 = vfmaq_f32(a2, vld1q_f32(q + d + 8),  vld1q_f32(kp + d + 8));
                a3 = vfmaq_f32(a3, vld1q_f32(q + d + 12), vld1q_f32(kp + d + 12));
            }
            const float sv = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * scale;
            scores[p] = sv;
            if (sv > rmax) rmax = sv;
        }
        float32x4_t vsum = vdupq_n_f32(0.0f);
        uint32_t p = 0;
        const float32x4_t vmax = vdupq_n_f32(rmax);
        for (; p + 4 <= kv_len; p += 4) {
            const float32x4_t e = vexpq_f32(vsubq_f32(vld1q_f32(scores + p), vmax));
            vst1q_f32(scores + p, e);
            vsum = vaddq_f32(vsum, e);
        }
        float rsum = vaddvq_f32(vsum);
        for (; p < kv_len; ++p) { const float e = expf(scores[p] - rmax); scores[p] = e; rsum += e; }
        const float inv = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        float *out = t->y + (size_t)r * out_stride + hq * D;
        for (uint32_t d0 = 0; d0 < D; d0 += 64) {
            const uint32_t dn = (D - d0 < 64) ? (D - d0) : 64;   /* multiple of 16 (head_dim % 32 == 0) */
            float32x4_t acc[16];
            for (uint32_t i = 0; i < dn / 4; ++i) acc[i] = vdupq_n_f32(0.0f);
            for (uint32_t pp = 0; pp < kv_len; ++pp) {
                const float32x4_t vw = vdupq_n_f32(scores[pp] * inv);
                const float *vp = kv_v + (size_t)pp * kv_stride + hkv * D + d0;
                for (uint32_t i = 0; i < dn / 4; ++i) acc[i] = vfmaq_f32(acc[i], vw, vld1q_f32(vp + 4 * i));
            }
            for (uint32_t i = 0; i < dn / 4; ++i) vst1q_f32(out + d0 + 4 * i, acc[i]);
        }
    }
}

static inline float dot_f32(const float *a, const float *b, uint32_t n) {
    float32x4_t sum[4] = {0};
    for (uint32_t i = 0; i < n; i += 16)
        for (uint32_t j = 0; j < 4; ++j)
            sum[j] = vfmaq_f32(sum[j], vld1q_f32(a + i + j * 4), vld1q_f32(b + i + j * 4));
    return vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
}

static void worker_router(const pool_task_t *t, int tid, int nt) {
    const uint32_t size = t->m_real * t->n;
    for (uint32_t i = size * tid / nt; i < size * (tid + 1) / nt; ++i)
        t->y[i] = dot_f32(t->x + (size_t)(i / t->n) * t->k,
                          t->w + (size_t)(i % t->n) * t->k, t->k);
}

static void worker_expert_raw(const pool_task_t *t, int tid, int nt) {
    const size_t bytes = hex_row_bytes(t->raw_type, t->k);
    float row[MR_MAX_K];
    for (uint32_t i = t->n * tid / nt; i < t->n * (tid + 1) / nt; ++i) {
        hex_dequant_rows(t->raw_type, t->raw_q4_0 + i * bytes, 1, t->k, row);
        for (uint32_t r = 0; r < t->m_real; ++r)
            t->y[(size_t)r * t->n + i] = dot_f32(t->x + (size_t)r * t->k, row, t->k);
    }
}

static void run_task_slice(const pool_task_t *t, int sl, int ns, int worker_tid);

/* Dynamic scheduling: GEMV / LM-head self-schedule row chunks; every other kernel is cut into
 * 4*nt slices claimed from an atomic counter, so a preempted core never stalls the barrier. */
static void run_task_dynamic(const pool_task_t *t, int tid, int nt) {
    if (!t->work_ctr || t->kind == JOB_GEMV_Q4_0 || t->kind == JOB_GEMV_Q8_0 || t->kind == JOB_LM_HEAD_Q6_K ||
        t->kind == JOB_GEMV_Q4_0_MR || t->kind == JOB_GEMV_Q8_0_MR || t->kind == JOB_LM_HEAD_MR ||
        t->kind == JOB_MOE_M1_GATE || t->kind == JOB_MOE_M1_DOWN) {
        run_task_slice(t, tid, nt, tid);
        return;
    }
    const uint32_t ns = (uint32_t)nt * 4U;
    for (;;) {
        const uint32_t sl = __atomic_fetch_add(t->work_ctr, 1, __ATOMIC_RELAXED);
        if (sl >= ns) break;
        run_task_slice(t, (int)sl, (int)ns, tid);
    }
}

static void run_task_slice(const pool_task_t *t, int tid, int nt, int worker_tid) {
    switch (t->kind) {
    case JOB_PACK_A_F16:
    case JOB_SDPA_PACK_Q_STRIDED:   worker_pack_a_f16(t, tid, nt); break;
    case JOB_UNPACK_C_F16:          worker_unpack_c_f16(t, tid, nt); break;
    case JOB_PACK_A_I8:             worker_pack_a_i8(t, tid, nt); break;
    case JOB_UNPACK_C_I8_F16:       worker_unpack_c_i8_f16(t, tid, nt); break;
    case JOB_SDPA_PACK_KT_STRIDED:  worker_sdpa_pack_kt_strided(t, tid, nt); break;
    case JOB_SDPA_PACK_V_STRIDED:   worker_sdpa_pack_v_strided(t, tid, nt); break;
    case JOB_SDPA_UNPACK_O_STRIDED: worker_sdpa_unpack_o_strided(t, tid, nt); break;
    case JOB_RMS_NORM:              worker_rms_norm(t, tid, nt); break;
    case JOB_LAYER_NORM:            worker_layer_norm(t, tid, nt); break;
    case JOB_SWIGLU:                worker_swiglu(t, tid, nt); break;
    case JOB_ADD:                   worker_add(t, tid, nt); break;
    case JOB_GEMV_Q4_0:             worker_gemv_q4_0(t, tid, nt); break;
    case JOB_GEMV_Q8_0:             worker_gemv_q8_0(t, tid, nt); break;
    case JOB_GEMV_Q4_0_MR:          worker_gemv_mr(t, 0); break;
    case JOB_GEMV_Q8_0_MR:          worker_gemv_mr(t, 1); break;
    case JOB_MOE_M1_GATE:
    case JOB_MOE_M1_DOWN:           worker_moe_m1(t); break;
    case JOB_ROUTER:                worker_router(t, tid, nt); break;
    case JOB_EXPERT_RAW:            worker_expert_raw(t, tid, nt); break;
    case JOB_LM_HEAD_MR:            worker_lm_head_mr(t, tid, nt); break;
    case JOB_ROPE:                  worker_rope(t, tid, nt); break;
    case JOB_ATTN_DECODE:           worker_attn_decode(t, tid, nt, worker_tid); break;
    case JOB_LM_HEAD_Q6_K:          worker_lm_head(t, tid, nt); break;
    case JOB_UNPACK_C_F16_SWIGLU:   worker_unpack_c_f16_swiglu(t, tid, nt); break;
    case JOB_UNPACK_C_I8_SWIGLU:    worker_unpack_c_i8_swiglu(t, tid, nt); break;
    default: break;
    }
}

/* ==================== SPIN-BARRIER THREAD POOL ==================== */

typedef struct {
    hex_engine_t *eng;
    int tid;
} worker_arg_t;

static void *spin_worker_fn(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    hex_engine_t *eng = wa->eng;
    const int tid = wa->tid;
    free(wa);

    uint32_t seen = 0;
    for (;;) {
        uint32_t cur;
        uint32_t spins = 0;
        /* Short hot spin for back-to-back dispatches, then park the core in WFE (monitor-armed via LDAXR,
         * woken by the dispatcher's store to `gen`, plus the architected event stream as a safety net). */
        while ((cur = __atomic_load_n(&eng->gen, __ATOMIC_ACQUIRE)) == seen) {
            if (++spins < 4000U) {
                __asm__ volatile("yield" ::: "memory");
            } else {
                uint32_t v;
                __asm__ volatile("sevl\n"
                                 "1: wfe\n"
                                 "ldaxr %w0, [%1]\n"
                                 "cmp %w0, %w2\n"
                                 "b.eq 1b\n"
                                 : "=&r"(v) : "r"(&eng->gen), "r"(seen) : "memory", "cc");
                (void)v;
            }
        }
        seen = cur;
        if (__atomic_load_n(&eng->quit_flag, __ATOMIC_RELAXED)) return NULL;
        run_task_dynamic(&eng->task, tid, eng->n_threads);
        __atomic_fetch_add(&eng->done_count, 1, __ATOMIC_RELEASE);
    }
}

static void dispatch_pool(hex_engine_t *eng, const pool_task_t *task) {
    /* Tiny M=1 elementwise ops (2048 floats = 8 KiB) run faster on 1 core than bouncing a 12-core barrier! */
    if (eng->n_threads <= 1 ||
        (task->m_real <= 1 && (task->kind == JOB_RMS_NORM || task->kind == JOB_LAYER_NORM ||
                               task->kind == JOB_ROPE || task->kind == JOB_ADD || task->kind == JOB_SWIGLU))) {
        if (task->kind == JOB_GEMV_Q4_0_MR || task->kind == JOB_GEMV_Q8_0_MR || task->kind == JOB_LM_HEAD_MR ||
            task->kind == JOB_MOE_M1_GATE || task->kind == JOB_MOE_M1_DOWN) {
            pool_task_t tt = *task;
            uint32_t ctr = 0;
            tt.work_ctr = &ctr;
            run_task_slice(&tt, 0, 1, 0);
            return;
        }
        run_task_slice(task, 0, 1, 0);
        return;
    }
    eng->task = *task;
    __atomic_store_n(&eng->work_ctr, 0, __ATOMIC_RELAXED);
    eng->task.work_ctr = &eng->work_ctr;
    __atomic_store_n(&eng->done_count, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&eng->gen, 1, __ATOMIC_RELEASE);
    run_task_dynamic(&eng->task, 0, eng->n_threads);
    const uint32_t need = (uint32_t)(eng->n_threads - 1);
    while (__atomic_load_n(&eng->done_count, __ATOMIC_ACQUIRE) < need) {
        __asm__ volatile("yield" ::: "memory");
    }
}

/* ==================== ENGINE LIFECYCLE & WEIGHTS ==================== */

static int ensure_ring_open(hex_engine_t *eng) {
    if (eng->cpu_only || eng->ring) return 0;
    return hexrt_npu_hmx_ring_open(eng->cdsp_handle, eng->weights_arena,
                                   (uint32_t)eng->weights_cap, eng->workspace,
                                   (uint32_t)eng->workspace_cap, &eng->ring);
}

static int ensure_attn_scores(hex_engine_t *eng, uint32_t need) {
    if (need <= eng->attn_scores_stride && eng->attn_scores) return 0;
    uint32_t stride = eng->attn_scores_stride ? eng->attn_scores_stride : 2048U;
    while (stride < need) stride = (stride < HEX_MAX_CTX / 2) ? (stride * 2U) : HEX_MAX_CTX;
    if (stride > HEX_MAX_CTX) stride = HEX_MAX_CTX;
    float *buf = (float *)malloc((size_t)MAX_THREADS * stride * sizeof(float));
    if (!buf) return -ENOMEM;
    free(eng->attn_scores);
    eng->attn_scores = buf;
    eng->attn_scores_stride = stride;
    return 0;
}
static int reopen_ring(hex_engine_t *eng) {
    if (eng->ring) { hexrt_npu_hmx_ring_close(eng->ring); eng->ring = NULL; }
    return ensure_ring_open(eng);
}

hex_engine_t *hex_engine_create(uint32_t weights_mb, uint32_t workspace_mb, int n_threads) {
    void *aligned;
    if (posix_memalign(&aligned, 64, sizeof(hex_engine_t)) != 0) return NULL;
    hex_engine_t *eng = aligned;
    memset(eng, 0, sizeof(*eng));
    const int force_cpu = (weights_mb == 0);
    if (!force_cpu && weights_mb < 64) weights_mb = 512;
    if (workspace_mb < 32) workspace_mb = 64;
    if (n_threads < 1) n_threads = 6;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;

    if (!force_cpu) {
        eng->weights_cap = (size_t)weights_mb * 1024ULL * 1024ULL;
        eng->dyn_b_cap = 32ULL * 1024ULL * 1024ULL;
        eng->dyn_b_off = eng->weights_cap - eng->dyn_b_cap;
        eng->workspace_cap = (size_t)workspace_mb * 1024ULL * 1024ULL;
        eng->weights_arena = (uint8_t *)hexrt_rpcmem_alloc(eng->weights_cap);
        eng->workspace = (uint8_t *)hexrt_rpcmem_alloc(eng->workspace_cap);
        if (!eng->weights_arena || !eng->workspace || hexrt_npu_open(&eng->cdsp_handle) != 0) {
            if (eng->cdsp_handle) { hexrt_npu_close(eng->cdsp_handle); eng->cdsp_handle = 0; }
            if (eng->weights_arena) { hexrt_rpcmem_free(eng->weights_arena); eng->weights_arena = NULL; }
            if (eng->workspace) { hexrt_rpcmem_free(eng->workspace); eng->workspace = NULL; }
            eng->weights_cap = eng->workspace_cap = eng->dyn_b_cap = eng->dyn_b_off = 0;
            eng->cpu_only = 1;
        }
    } else {
        eng->cpu_only = 1;
    }

    eng->a_off[0] = 0;
    eng->a_off[1] = 8ULL * 1024ULL * 1024ULL;
    eng->c_off[0] = 16ULL * 1024ULL * 1024ULL;
    eng->c_off[1] = 40ULL * 1024ULL * 1024ULL;

    eng->hmx_min_m = eng->cpu_only ? UINT32_MAX : 16U;
    eng->moe_hmx_min = eng->cpu_only ? UINT32_MAX : 8U;
    eng->mr_xq = (int8_t *)malloc((size_t)MAX_MR * MR_MAX_K);
    eng->mr_xs = (float *)malloc((size_t)MAX_MR * (MR_MAX_K / 32) * sizeof(float));
    eng->mr_xsum = (int32_t *)malloc((size_t)MAX_MR * (MR_MAX_K / 32) * sizeof(int32_t));
    if (!eng->mr_xq || !eng->mr_xs || !eng->mr_xsum) { hex_engine_destroy(eng); return NULL; }
    eng->n_threads = n_threads;
    for (int t = 1; t < n_threads; ++t) {
        worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(*wa));
        wa->eng = eng;
        wa->tid = t;
        pthread_create(&eng->threads[t], NULL, spin_worker_fn, wa);
    }
    return eng;
}

void hex_engine_destroy(hex_engine_t *eng) {
    if (!eng) return;
    if (eng->n_threads > 1) {
        __atomic_store_n(&eng->quit_flag, 1, __ATOMIC_RELEASE);
        __atomic_fetch_add(&eng->gen, 1, __ATOMIC_RELEASE);
        for (int t = 1; t < eng->n_threads; ++t) pthread_join(eng->threads[t], NULL);
    }
    if (eng->ring) hexrt_npu_hmx_ring_close(eng->ring);
    if (eng->cdsp_handle) hexrt_npu_close(eng->cdsp_handle);
    for (int i = 0; i < eng->n_weights; ++i) {
        free(eng->weights[i].w_scales);
        free(eng->weights[i].w_colsum);
        free(eng->weights[i].owned_q4_0);
        free(eng->weights[i].expert_hmx);
        free(eng->weights[i].q4x4);
        free(eng->weights[i].q8x4);
    }
    free(eng->mr_xq); free(eng->mr_xs); free(eng->mr_xsum); free(eng->attn_scores);
    if (eng->weights_arena) hexrt_rpcmem_free(eng->weights_arena);
    if (eng->workspace) hexrt_rpcmem_free(eng->workspace);
    free(eng);
}

int hex_register_weight_f32(hex_engine_t *eng, const float *w, uint32_t n, uint32_t k, hex_quant_t mode) {
    if (!eng || eng->n_weights >= MAX_WEIGHTS || (n % 32) || (k % 32)) return -EINVAL;
    if (mode == HEX_QUANT_I8_F16 && (n % 64)) return -EINVAL;

    weight_slot_t *slot = &eng->weights[eng->n_weights];
    memset(slot, 0, sizeof(*slot));
    slot->n = n;
    slot->k = k;
    slot->mode = mode;

    const size_t off = align_up(eng->weights_used, 4096);
    if (mode == HEX_QUANT_Q8_F16) {
        const size_t n_blocks = ((size_t)n * k) / 32;
        const size_t dst_bytes = ((size_t)(n / 32) * (k / 32)) * 1152ULL;
        if (!eng->cpu_only && off + dst_bytes > eng->dyn_b_off) return -ENOMEM;
        uint8_t *tmp = (uint8_t *)malloc(n_blocks * 34);
        if (!tmp) return -ENOMEM;
        for (size_t b = 0; b < n_blocks; ++b) {
            const float *p = w + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) { float av = fabsf(p[i]); if (av > amax) amax = av; }
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t *blk = tmp + b * 34;
            uint16_t d16 = f32_to_f16_bits(d);
            memcpy(blk, &d16, 2);
            int8_t *qs = (int8_t *)(blk + 2);
            for (int i = 0; i < 32; ++i) {
                int q = (int)lrintf(p[i] * id);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qs[i] = (int8_t)q;
            }
        }
        int32_t rc = eng->cpu_only ? 0 : hexrt_pack_hmx_q8_f16(eng->weights_arena + off, tmp, n, k);
        if (rc == 0) slot->q8x4 = repack_q8x4(tmp, n, k, &slot->q8x4_bytes);
        free(tmp);
        if (rc != 0) return rc;
        if (!slot->q8x4) return -ENOMEM;
        if (!eng->cpu_only) {
            slot->arena_off = off;
            slot->arena_bytes = dst_bytes;
            eng->weights_used = off + dst_bytes;
        }
    } else if (mode == HEX_QUANT_Q4_F16 || eng->cpu_only) {
        const size_t n_blocks = ((size_t)n * k) / 32;
        const size_t dst_bytes = ((size_t)(n / 32) * (k / 32)) * 640ULL;
        if (!eng->cpu_only && off + dst_bytes > eng->dyn_b_off) return -ENOMEM;
        uint8_t *tmp = (uint8_t *)malloc(n_blocks * 18);
        if (!tmp) return -ENOMEM;
        for (size_t b = 0; b < n_blocks; ++b) {
            const float *p = w + b * 32;
            float amax = 0.0f, maxv = 0.0f;
            for (int i = 0; i < 32; ++i) { float av = fabsf(p[i]); if (av > amax) { amax = av; maxv = p[i]; } }
            const float d = maxv / -8.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t *blk = tmp + b * 18;
            uint16_t d16 = f32_to_f16_bits(d);
            memcpy(blk, &d16, 2);
            uint8_t *qs = blk + 2;
            for (int i = 0; i < 16; ++i) {
                int q0 = (int)truncf(p[i] * id + 8.5f);
                int q1 = (int)truncf(p[i + 16] * id + 8.5f);
                q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                qs[i] = (uint8_t)(q0 | (q1 << 4));
            }
        }
        int32_t rc = eng->cpu_only ? 0 : hexrt_pack_hmx_q4_f16(eng->weights_arena + off, tmp, n, k);
        if (rc != 0) { free(tmp); return rc; }
        slot->raw_q4_0 = tmp;
        slot->owned_q4_0 = tmp;
        slot->q4x4 = repack_q4x4(tmp, n, k, &slot->q4x4_bytes);
        if (!slot->q4x4) { free(tmp); slot->raw_q4_0 = slot->owned_q4_0 = NULL; return -ENOMEM; }
        if (!eng->cpu_only) {
            slot->arena_off = off;
            slot->arena_bytes = dst_bytes;
            eng->weights_used = off + dst_bytes;
        }
    } else {
        const size_t dst_bytes = (size_t)n * k;
        if (off + dst_bytes > eng->dyn_b_off) return -ENOMEM;
        slot->w_scales = (float *)calloc(n, sizeof(float));
        slot->w_colsum = (int32_t *)calloc(n, sizeof(int32_t));
        int8_t *qmat = (int8_t *)malloc(dst_bytes);
        if (!slot->w_scales || !slot->w_colsum || !qmat) { free(qmat); return -ENOMEM; }
        for (uint32_t col = 0; col < n; ++col) {
            const float *row = w + (size_t)col * k;
            float amax = 0.0f;
            for (uint32_t j = 0; j < k; ++j) { float av = fabsf(row[j]); if (av > amax) amax = av; }
            const float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            slot->w_scales[col] = s;
            int32_t csum = 0;
            for (uint32_t j = 0; j < k; ++j) {
                int q = (int)lrintf(row[j] * inv);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qmat[(size_t)col * k + j] = (int8_t)q;
                csum += q;
            }
            slot->w_colsum[col] = csum;
        }
        int8_t *dst = (int8_t *)(eng->weights_arena + off);
        const uint32_t nt64 = n / 64, kt32 = k / 32;
        for (uint32_t nt = 0; nt < nt64; ++nt) {
            for (uint32_t kt = 0; kt < kt32; ++kt) {
                int8_t *tl = dst + ((size_t)nt * kt32 + kt) * 2048;
                int8_t *tr = tl + 1024;
                for (uint32_t lk = 0; lk < 32; ++lk) {
                    const uint32_t ki = kt * 32 + lk;
                    for (uint32_t lc = 0; lc < 32; ++lc) {
                        const uint32_t bo = (lk / 4) * 128 + lc * 4 + (lk % 4);
                        tl[bo] = qmat[(size_t)(nt * 64 + lc) * k + ki];
                        tr[bo] = qmat[(size_t)(nt * 64 + 32 + lc) * k + ki];
                    }
                }
            }
        }
        free(qmat);
        /* Also keep a compact Q4_0 copy so M<16 decode stays 100% on fast CPU NEON (never bounces to NPU!) */
        const size_t nb = ((size_t)n * k) / 32;
        uint8_t *q4_copy = (uint8_t *)malloc(nb * 18);
        if (q4_copy) {
            for (size_t b = 0; b < nb; ++b) {
                const float *p = w + b * 32;
                float amax = 0.0f, maxv = 0.0f;
                for (int i = 0; i < 32; ++i) { float av = fabsf(p[i]); if (av > amax) { amax = av; maxv = p[i]; } }
                const float d = maxv / -8.0f;
                const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                uint8_t *blk = q4_copy + b * 18;
                uint16_t d16 = f32_to_f16_bits(d);
                memcpy(blk, &d16, 2);
                uint8_t *qs = blk + 2;
                for (int i = 0; i < 16; ++i) {
                    int q0 = (int)truncf(p[i] * id + 8.5f);
                    int q1 = (int)truncf(p[i + 16] * id + 8.5f);
                    q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                    q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                    qs[i] = (uint8_t)(q0 | (q1 << 4));
                }
            }
            slot->raw_q4_0 = q4_copy;
            slot->owned_q4_0 = q4_copy;
            slot->q4x4 = repack_q4x4(q4_copy, n, k, &slot->q4x4_bytes);
        }
        slot->arena_off = off;
        slot->arena_bytes = dst_bytes;
        eng->weights_used = off + dst_bytes;
    }
    return eng->n_weights++;
}

int hex_register_weight_q4_0(hex_engine_t *eng, const void *ggml_q4_0, uint32_t n, uint32_t k) {
    if (!eng || !ggml_q4_0 || eng->n_weights >= MAX_WEIGHTS || (n % 32) || (k % 32)) return -EINVAL;
    weight_slot_t *slot = &eng->weights[eng->n_weights];
    memset(slot, 0, sizeof(*slot));
    slot->n = n;
    slot->k = k;
    slot->mode = HEX_QUANT_Q4_F16;
    slot->raw_q4_0 = (const uint8_t *)ggml_q4_0;

    if (!eng->cpu_only) {
        const size_t dst_bytes = ((size_t)(n / 32) * (k / 32)) * 640ULL;
        const size_t off = align_up(eng->weights_used, 4096);
        if (off + dst_bytes > eng->dyn_b_off) return -ENOMEM;
        int32_t rc = hexrt_pack_hmx_q4_f16(eng->weights_arena + off, ggml_q4_0, n, k);
        if (rc != 0) return rc;
        slot->arena_off = off;
        slot->arena_bytes = dst_bytes;
        eng->weights_used = off + dst_bytes;
    }
    slot->q4x4 = repack_q4x4((const uint8_t *)ggml_q4_0, n, k, &slot->q4x4_bytes);
    if (!slot->q4x4) return -ENOMEM;
    return eng->n_weights++;
}

/* CPU-only Q4_0 registration (4-row-interleaved repack, no HMX arena use): for hex_gemv_rows() draft heads. */
int hex_register_weight_q4_0_cpu(hex_engine_t *eng, const void *ggml_q4_0, uint32_t n, uint32_t k) {
    if (!eng || !ggml_q4_0 || eng->n_weights >= MAX_WEIGHTS || (n % 32) || (k % 32)) return -EINVAL;
    weight_slot_t *slot = &eng->weights[eng->n_weights];
    memset(slot, 0, sizeof(*slot));
    slot->n = n;
    slot->k = k;
    slot->mode = HEX_QUANT_Q4_F16;
    slot->raw_q4_0 = (const uint8_t *)ggml_q4_0;
    slot->q4x4 = repack_q4x4((const uint8_t *)ggml_q4_0, n, k, &slot->q4x4_bytes);
    if (!slot->q4x4) return -ENOMEM;
    return eng->n_weights++;
}

int hex_gemv_rows(hex_engine_t *eng, int weight_id, const float *x, uint32_t m, float *y) {
    if (!eng || weight_id < 0 || weight_id >= eng->n_weights || m < 1 || m > MAX_MR) return -EINVAL;
    const weight_slot_t *slot = &eng->weights[weight_id];
    if (slot->k > MR_MAX_K || !(slot->q4x4 || slot->q8x4)) return -EINVAL;
    const uint32_t nb = slot->k / 32, n = slot->n, k = slot->k;
    const int is_q8 = slot->q8x4 != NULL;
    for (uint32_t r = 0; r < m; ++r)
        quant_x_q8(x + (size_t)r * k, k, eng->mr_xq + (size_t)r * k, eng->mr_xs + (size_t)r * nb, eng->mr_xsum + (size_t)r * nb);
    const uint32_t chunk = (uint32_t)(((size_t)64 * 1024) / ((size_t)nb * (is_q8 ? 136 : 72)));
    pool_task_t t = {
        .kind = is_q8 ? JOB_GEMV_Q8_0_MR : JOB_GEMV_Q4_0_MR, .q4x4 = slot->q4x4, .q8x4 = slot->q8x4,
        .xq_i8 = eng->mr_xq, .xq_scales = eng->mr_xs, .xq_sums = eng->mr_xsum, .y = y,
        .m_real = m, .n = n, .k = k, .epi = HEX_EPI_NONE, .chunk = chunk ? chunk : 1,
    };
    dispatch_pool(eng, &t);
    return 0;
}

int hex_attn_decode(hex_engine_t *eng, const float *q, const float *k_cache, const float *v_cache, float *out,
                    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t pos) {
    if (!eng || !q || !k_cache || !v_cache || !out || !n_kv_heads || (n_heads % n_kv_heads) || pos >= HEX_MAX_CTX) return -EINVAL;
    if (ensure_attn_scores(eng, pos + 1) != 0) return -ENOMEM;
    pool_task_t t = {
        .kind = JOB_ATTN_DECODE, .x = q, .y = out, .m_real = 1, .row_stride = n_heads * head_dim, .col_off = 0,
        .n_heads = n_heads, .n_kv_heads = n_kv_heads, .head_dim = head_dim, .pos_offset = pos, .kv_real = pos + 1,
        .is_causal = 1, .kv_k = (float *)k_cache, .kv_v = (float *)v_cache,
        .attn_scores = eng->attn_scores, .attn_scores_stride = eng->attn_scores_stride,
    };
    dispatch_pool(eng, &t);
    return 0;
}

int hex_register_weight_q4_0_i8(hex_engine_t *eng, const void *ggml_q4_0, uint32_t n, uint32_t k) {
    if (!eng || !ggml_q4_0 || (n % 64) || (k % 32)) return -EINVAL;
    if (eng->cpu_only) return hex_register_weight_q4_0(eng, ggml_q4_0, n, k);
    float *tmp = (float *)malloc((size_t)n * k * sizeof(float));
    if (!tmp) return -ENOMEM;
    const uint8_t *src = (const uint8_t *)ggml_q4_0;
    const size_t nb = ((size_t)n * k) / 32;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t *blk = src + b * 18;
        uint16_t d16;
        memcpy(&d16, blk, 2);
        const float d = f16_bits_to_f32(d16);
        const uint8_t *qs = blk + 2;
        float *o = tmp + b * 32;
        for (int i = 0; i < 16; ++i) {
            o[i]      = (float)((int)(qs[i] & 0x0F) - 8) * d;
            o[i + 16] = (float)((int)(qs[i] >> 4)   - 8) * d;
        }
    }
    int wid = hex_register_weight_f32(eng, tmp, n, k, HEX_QUANT_I8_F16);
    free(tmp);
    if (wid >= 0) {
        weight_slot_t *ws = &eng->weights[wid];
        if (!ws->q4x4) ws->q4x4 = repack_q4x4((const uint8_t *)ggml_q4_0, n, k, &ws->q4x4_bytes);
        ws->raw_q4_0 = (const uint8_t *)ggml_q4_0;
    }
    return wid;
}

int hex_register_weight_q8_0(hex_engine_t *eng, const void *ggml_q8_0, uint32_t n, uint32_t k) {
    if (!eng || !ggml_q8_0 || eng->n_weights >= MAX_WEIGHTS || (n % 32) || (k % 32)) return -EINVAL;
    weight_slot_t *slot = &eng->weights[eng->n_weights];
    memset(slot, 0, sizeof(*slot));
    slot->n = n;
    slot->k = k;
    slot->mode = HEX_QUANT_Q8_F16;

    if (!eng->cpu_only) {
        const size_t dst_bytes = ((size_t)(n / 32) * (k / 32)) * 1152ULL;
        const size_t off = align_up(eng->weights_used, 4096);
        if (off + dst_bytes > eng->dyn_b_off) return -ENOMEM;
        int32_t rc = hexrt_pack_hmx_q8_f16(eng->weights_arena + off, ggml_q8_0, n, k);
        if (rc != 0) return rc;
        slot->arena_off = off;
        slot->arena_bytes = dst_bytes;
        eng->weights_used = off + dst_bytes;
    }
    slot->q8x4 = repack_q8x4((const uint8_t *)ggml_q8_0, n, k, &slot->q8x4_bytes);
    if (!slot->q8x4) return -ENOMEM;
    return eng->n_weights++;
}

void hex_engine_set_moe_hmx_min(hex_engine_t *eng, uint32_t min_m) {
    if (!eng) return;
    eng->moe_hmx_min = eng->cpu_only ? UINT32_MAX : (min_m < 2 ? 2 : min_m);
}

int hex_register_expert(hex_engine_t *eng, uint32_t type, const void *first, const void *second,
                        uint32_t n, uint32_t k) {
    const size_t row_bytes = hex_row_bytes(type, k);
    if (!eng || eng->n_weights >= MAX_WEIGHTS || !first || !row_bytes || !n || k % 16 || k > MR_MAX_K)
        return -EINVAL;
    weight_slot_t ws = { .n = n, .k = k, .expert_raw = first, .expert_type = type };
    if ((type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) && !(n % 32)) {
        const int q4 = type == GGML_TYPE_Q4_0;
        const int parts = second ? 2 : 1;
        ws.n *= parts;
        ws.mode = q4 ? HEX_QUANT_Q4_F16 : HEX_QUANT_Q8_F16;
        const size_t half_bytes = (size_t)n * k / 1024 * (q4 ? 640 : 1152);
        ws.arena_bytes = half_bytes * parts;
        if (!eng->cpu_only && ws.arena_bytes <= eng->dyn_b_cap) ws.expert_hmx = malloc(ws.arena_bytes);
        uint8_t *joined = NULL;
        if (second) {
            const size_t part_bytes = row_bytes * n;
            joined = malloc(2 * part_bytes);
            if (joined) {
                memcpy(joined, first, part_bytes);
                memcpy(joined + part_bytes, second, part_bytes);
            }
        }
        const void *raw = second ? joined : first;
        int rc = raw ? 0 : -ENOMEM;
        if (!rc && ws.expert_hmx)
            rc = q4 ? hexrt_pack_hmx_q4_f16(ws.expert_hmx, raw, ws.n, k) :
                      hexrt_pack_hmx_q8_f16(ws.expert_hmx, raw, ws.n, k);
        if (!rc && q4) ws.q4x4 = repack_q4x4(raw, ws.n, k, &ws.q4x4_bytes);
        if (!rc && !q4) ws.q8x4 = repack_q8x4(raw, ws.n, k, &ws.q8x4_bytes);
        free(joined);
        if (rc || (!ws.q4x4 && !ws.q8x4) || (!eng->cpu_only && !ws.expert_hmx && ws.arena_bytes <= eng->dyn_b_cap)) {
            free(ws.expert_hmx);
            free(ws.q4x4);
            free(ws.q8x4);
            return rc ? rc : -ENOMEM;
        }
    } else if (second) {
        return -EINVAL;
    }
    eng->weights[eng->n_weights] = ws;
    return eng->n_weights++;
}

int hex_lm_head(hex_engine_t *eng, hex_lm_type_t type, const void *weights, const float *hidden,
                uint32_t vocab_size, uint32_t dim, float *logits_out) {
    if (!eng || !weights || !hidden || dim > 16384) return -EINVAL;
    if (type == HEX_LM_Q6_K && (dim % 256)) return -EINVAL;
    if (type == HEX_LM_Q8_0 && (dim % 32)) return -EINVAL;
    if (type == HEX_LM_F16 && (dim % 8)) return -EINVAL;
    int8_t xq_i8[16384];
    float xq_scales[512];
    if (type == HEX_LM_Q6_K) {
        /* Quantize hidden[dim] into 256-element Q8_K blocks once (< 2 us!) */
        const uint32_t nb = dim / 256;
        for (uint32_t b = 0; b < nb; ++b) {
            const float *p = hidden + b * 256;
            float amax = 0.0f;
            for (int i = 0; i < 256; ++i) { float av = fabsf(p[i]); if (av > amax) amax = av; }
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            xq_scales[b] = d;
            for (int i = 0; i < 256; ++i) {
                int q = (int)lrintf(p[i] * id);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                xq_i8[b * 256 + i] = (int8_t)q;
            }
        }
    } else if (type == HEX_LM_Q8_0) {
        int32_t xsum[512];
        quant_x_q8(hidden, dim, xq_i8, xq_scales, xsum);
    }
    float best_vals[MAX_THREADS];
    int best_ids[MAX_THREADS];
    pool_task_t task = {
        .kind = JOB_LM_HEAD_Q6_K, .c_src = weights, .x = hidden, .y = logits_out, .lm_type = (int)type,
        .xq_i8 = xq_i8, .xq_scales = xq_scales,
        .n = vocab_size, .k = dim, .lm_best_val = best_vals, .lm_best_id = best_ids, .chunk = 256,
    };
    for (int i = 0; i < MAX_THREADS; ++i) { best_vals[i] = -1e30f; best_ids[i] = 0; }
    dispatch_pool(eng, &task);
    float bv = best_vals[0];
    int bi = best_ids[0];
    for (int t = 1; t < eng->n_threads; ++t) {
        if (best_vals[t] > bv || (best_vals[t] == bv && best_ids[t] < bi)) { bv = best_vals[t]; bi = best_ids[t]; }
    }
    return bi;
}

int hex_lm_head_q6_k_argmax(hex_engine_t *eng, const void *q6_k_weights, const float *hidden,
                            uint32_t vocab_size, uint32_t dim) {
    return hex_lm_head(eng, HEX_LM_Q6_K, q6_k_weights, hidden, vocab_size, dim, NULL);
}

void hex_engine_set_hmx_min_m(hex_engine_t *eng, uint32_t min_m) {
    if (!eng) return;
    if (eng->cpu_only) { eng->hmx_min_m = UINT32_MAX; return; }
    if (min_m < 1) min_m = 1;
    eng->hmx_min_m = min_m;
}

uint32_t hex_engine_get_hmx_min_m(const hex_engine_t *eng) { return eng ? eng->hmx_min_m : 0; }
int hex_engine_is_cpu_only(const hex_engine_t *eng) { return eng ? eng->cpu_only : 1; }
int hex_lm_head_batch(hex_engine_t *eng, hex_lm_type_t type, const void *weights, const float *hidden,
                      uint32_t m, uint32_t vocab_size, uint32_t dim, int *argmax_out) {
    return hex_lm_head_batch_logits(eng, type, weights, hidden, m, vocab_size, dim, argmax_out, NULL);
}

int hex_lm_head_batch_logits(hex_engine_t *eng, hex_lm_type_t type, const void *weights, const float *hidden,
                             uint32_t m, uint32_t vocab_size, uint32_t dim, int *argmax_out, float *logits_out) {
    if (!eng || !weights || !hidden || !argmax_out || m < 1 || m > MAX_MR || dim > MR_MAX_K) return -EINVAL;
    if (type == HEX_LM_Q6_K && (dim % 256)) return -EINVAL;
    if (type == HEX_LM_Q8_0 && (dim % 32)) return -EINVAL;
    if (type == HEX_LM_F16 && (dim % 8)) return -EINVAL;
    for (uint32_t r = 0; r < m; ++r) {
        const float *h = hidden + (size_t)r * dim;
        int8_t *xq = eng->mr_xq + (size_t)r * dim;
        float *xs = eng->mr_xs + (size_t)r * (dim / ((type == HEX_LM_Q6_K) ? 256 : 32));
        if (type == HEX_LM_Q6_K) {
            for (uint32_t b = 0; b < dim / 256; ++b) {
                const float *p = h + b * 256;
                float amax = 0.0f;
                for (int i = 0; i < 256; ++i) { float av = fabsf(p[i]); if (av > amax) amax = av; }
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                xs[b] = d;
                for (int i = 0; i < 256; ++i) {
                    int q = (int)lrintf(p[i] * id);
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    xq[b * 256 + i] = (int8_t)q;
                }
            }
        } else if (type == HEX_LM_Q8_0) {
            int32_t xsum[512];
            quant_x_q8(h, dim, xq, xs, xsum);
        }
    }
    float best_vals[MAX_THREADS * MAX_MR];
    int best_ids[MAX_THREADS * MAX_MR];
    for (int i = 0; i < MAX_THREADS * (int)MAX_MR; ++i) { best_vals[i] = -1e30f; best_ids[i] = 0; }
    pool_task_t task = {
        .kind = JOB_LM_HEAD_MR, .c_src = weights, .x = hidden, .y = logits_out, .lm_type = (int)type,
        .xq_i8 = eng->mr_xq, .xq_scales = eng->mr_xs, .m_real = m,
        .n = vocab_size, .k = dim, .lm_best_val = best_vals, .lm_best_id = best_ids, .chunk = 256,
    };
    dispatch_pool(eng, &task);
    for (uint32_t r = 0; r < m; ++r) {
        float bv = best_vals[r];
        int bi = best_ids[r];
        for (int t = 1; t < eng->n_threads; ++t) {
            const float v = best_vals[(size_t)t * MAX_MR + r];
            const int id = best_ids[(size_t)t * MAX_MR + r];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        argmax_out[r] = bi;
    }
    return 0;
}

hex_graph_t *hex_graph_create(hex_engine_t *eng, uint32_t max_seq) {
    hex_graph_t *g = (hex_graph_t *)calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->eng = eng;
    g->max_seq = max_seq;
    g->kv_slots = 1;
    return g;
}

void hex_graph_destroy(hex_graph_t *g) {
    if (!g) return;
    for (int i = 0; i < g->n_tensors; ++i) free(g->tensors[i].data);
    free(g->moe.input);
    free(g->moe.gate);
    free(g->moe.up);
    free(g->moe.hidden);
    free(g->moe.output);
    free(g->moe.routes);
    free(g->moe.grouped);
    for (int i = 0; i < g->n_ops; ++i) {
        free(g->ops[i].kv_k);
        free(g->ops[i].kv_v);
        free(g->ops[i].rope_cos);
        free(g->ops[i].rope_sin);
        free(g->ops[i].moe);
    }
    free(g);
}

int hex_graph_tensor(hex_graph_t *g, uint32_t dim) {
    if (!g || g->n_tensors >= MAX_TENSORS) return -EINVAL;
    size_t bytes = align_up((size_t)g->max_seq * dim * sizeof(float), 64);
    float *buf = NULL;
    if (posix_memalign((void **)&buf, 64, bytes) != 0) return -ENOMEM;
    memset(buf, 0, bytes);
    int id = g->n_tensors++;
    g->tensors[id].dim = dim;
    g->tensors[id].data = buf;
    return id;
}

int hex_graph_num_ops(const hex_graph_t *g) { return g ? g->n_ops : -1; }

int hex_graph_add_capture(hex_graph_t *g, int tensor_id, int before_op, float *dst) {
    if (!g || !dst || g->n_caps >= 8 || tensor_id < 0 || tensor_id >= g->n_tensors) return -EINVAL;
    g->caps[g->n_caps].tensor_id = tensor_id;
    g->caps[g->n_caps].before_op = before_op;
    g->caps[g->n_caps].dst = dst;
    g->n_caps++;
    return 0;
}

float *hex_graph_tensor_ptr(hex_graph_t *g, int id) {
    return (g && id >= 0 && id < g->n_tensors) ? g->tensors[id].data : NULL;
}

int hex_op_rms_norm(hex_graph_t *g, int out_t, int x_t, const float *w_f32, uint32_t dim, float eps) {
    if (!g || g->n_ops >= MAX_OPS) return -EINVAL;
    g->ops[g->n_ops++] = (hex_op_t){ .kind = OP_RMS_NORM, .out_t = out_t, .x_t = x_t, .w_f32 = w_f32, .dim = dim, .eps = eps };
    return 0;
}

int hex_op_rms_norm_band(hex_graph_t *g, int t, uint32_t offset, uint32_t groups,
                         const float *weights, uint32_t dim, float eps) {
    if (!g || t < 0 || t >= g->n_tensors || !weights || !groups || !dim || dim % 4 ||
        offset + (uint64_t)groups * dim > g->tensors[t].dim)
        return -EINVAL;
    int rc = hex_op_rms_norm(g, t, t, weights, dim, eps);
    if (!rc) {
        g->ops[g->n_ops - 1].norm_groups = groups;
        g->ops[g->n_ops - 1].q_col_off = offset;
    }
    return rc;
}

int hex_op_moe(hex_graph_t *g, int out, int in, const float *router, uint32_t count,
                uint32_t top_k, uint32_t ff, int renorm, float scale, const int *triples,
                uint32_t shared_ff, const float *shared_gate) {
    if (!g || g->n_ops >= MAX_OPS || out < 0 || in < 0 || out >= g->n_tensors ||
        in >= g->n_tensors || in == out || !router || !triples || !count || count > 1024 ||
        !top_k || top_k > count || !ff || g->tensors[in].dim != g->tensors[out].dim)
        return -EINVAL;
    const uint32_t d = g->tensors[in].dim;
    if (!d || d % 16) return -EINVAL;
    const uint32_t matrices = 3 * (count + (shared_ff != 0));
    for (uint32_t i = 0; i < matrices; i += 3) {
        const int gate = triples[i], up = triples[i + 1], down = triples[i + 2];
        const uint32_t f = i / 3 == count ? shared_ff : ff;
        if (gate < 0 || down < 0 || gate >= g->eng->n_weights || up >= g->eng->n_weights ||
            down >= g->eng->n_weights)
            return -EINVAL;
        const weight_slot_t *w = g->eng->weights;
        if (w[gate].k != d || w[gate].n != (up < 0 ? 2 * f : f) ||
            (up >= 0 && (w[up].k != d || w[up].n != f)) || w[down].k != f || w[down].n != d)
            return -EINVAL;
    }
    moe_layer_t *layer = malloc(sizeof(*layer) + matrices * sizeof(int));
    if (!layer) return -ENOMEM;
    *layer = (moe_layer_t){count, top_k, ff, shared_ff, renorm, scale, shared_gate};
    memcpy(layer->ids, triples, matrices * sizeof(int));
    moe_scratch_t *s = &g->moe;
    const uint32_t wide_ff = ff > shared_ff ? ff : shared_ff;
    const uint32_t f = 2 * wide_ff >= count ? wide_ff : (count + 1) / 2;
    if (d > s->max_dim || f > s->max_ff || top_k > s->max_routes) {
        const uint32_t md = d > s->max_dim ? d : s->max_dim;
        const uint32_t mf = f > s->max_ff ? f : s->max_ff;
        const uint32_t mr = top_k > s->max_routes ? top_k : s->max_routes;
        const size_t m = g->max_seq > mr ? g->max_seq : mr;
        moe_scratch_t next = {
            .input = malloc(m * md * sizeof(float)), .output = malloc(m * md * sizeof(float)),
            .gate = malloc(2 * m * mf * sizeof(float)), .up = malloc(m * mf * sizeof(float)),
            .hidden = malloc(m * mf * sizeof(float)), .routes = malloc(m * mr * sizeof(moe_route_t)),
            .grouped = malloc(m * mr * sizeof(moe_route_t)), .max_dim = md, .max_ff = mf, .max_routes = mr,
        };
        if (!next.input || !next.output || !next.gate || !next.up || !next.hidden || !next.routes || !next.grouped) {
            free(next.input); free(next.output); free(next.gate); free(next.up);
            free(next.hidden); free(next.routes); free(next.grouped); free(layer);
            return -ENOMEM;
        }
        free(s->input); free(s->output); free(s->gate); free(s->up);
        free(s->hidden); free(s->routes); free(s->grouped);
        *s = next;
    }
    g->ops[g->n_ops++] = (hex_op_t){ .kind = OP_MOE, .out_t = out, .x_t = in, .dim = d, .w_f32 = router, .moe = layer };
    return 0;
}

int hex_op_layer_norm(hex_graph_t *g, int out_t, int x_t, const float *w_f32, const float *b_f32, uint32_t dim, float eps) {
    if (!g || g->n_ops >= MAX_OPS) return -EINVAL;
    g->ops[g->n_ops++] = (hex_op_t){ .kind = OP_LAYER_NORM, .out_t = out_t, .x_t = x_t, .w_f32 = w_f32, .b_f32 = b_f32, .dim = dim, .eps = eps };
    return 0;
}

int hex_op_linear(hex_graph_t *g, int out_t, int x_t, int weight_id, const float *bias_f32, hex_epilogue_t epi) {
    if (!g || g->n_ops >= MAX_OPS) return -EINVAL;
    g->ops[g->n_ops++] = (hex_op_t){ .kind = OP_LINEAR, .out_t = out_t, .x_t = x_t, .weight_id = weight_id, .b_f32 = bias_f32, .epi = epi };
    return 0;
}

int hex_op_flash_attn(hex_graph_t *g, int out_t, int qkv_t,
                      uint32_t q_col_off, uint32_t k_col_off, uint32_t v_col_off,
                      uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, int is_causal) {
    return hex_op_flash_attn_kv(g, out_t, qkv_t, q_col_off, k_col_off, v_col_off,
                                n_heads, n_kv_heads, head_dim, is_causal, 0);
}

int hex_op_flash_attn_kv(hex_graph_t *g, int out_t, int qkv_t,
                         uint32_t q_col_off, uint32_t k_col_off, uint32_t v_col_off,
                         uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                         int is_causal, uint32_t kv_max_seq) {
    if (!g || g->n_ops >= MAX_OPS || kv_max_seq > HEX_MAX_CTX) return -EINVAL;
    float *kv_k = NULL, *kv_v = NULL;
    if (kv_max_seq > 0) {
        size_t bytes = (size_t)g->kv_slots * kv_max_seq * n_kv_heads * head_dim * sizeof(float);
        kv_k = (float *)calloc(1, bytes);
        kv_v = (float *)calloc(1, bytes);
        if (!kv_k || !kv_v) { free(kv_k); free(kv_v); return -ENOMEM; }
    }
    g->ops[g->n_ops++] = (hex_op_t){
        .kind = OP_FLASH_ATTN, .out_t = out_t, .x_t = qkv_t,
        .q_col_off = q_col_off, .k_col_off = k_col_off, .v_col_off = v_col_off,
        .n_heads = n_heads, .n_kv_heads = n_kv_heads, .head_dim = head_dim,
        .is_causal = is_causal, .kv_max_seq = kv_max_seq, .kv_k = kv_k, .kv_v = kv_v,
    };
    return 0;
}

int hex_op_rope(hex_graph_t *g, int qkv_t, uint32_t q_col_off, uint32_t k_col_off,
                uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                float freq_base, const float *freq_factors, int neox_style) {
    if (!g || g->n_ops >= MAX_OPS) return -EINVAL;
    const uint32_t half = head_dim / 2;
    float *rcos = (float *)malloc((size_t)g->max_seq * half * sizeof(float));
    float *rsin = (float *)malloc((size_t)g->max_seq * half * sizeof(float));
    if (!rcos || !rsin) { free(rcos); free(rsin); return -ENOMEM; }
    for (uint32_t i = 0; i < half; ++i) {
        float freq = powf(freq_base, -2.0f * (float)i / (float)head_dim);
        if (freq_factors) freq /= freq_factors[i];
        for (uint32_t pos = 0; pos < g->max_seq; ++pos) {
            float ang = (float)pos * freq;
            rcos[(size_t)pos * half + i] = cosf(ang);
            rsin[(size_t)pos * half + i] = sinf(ang);
        }
    }
    g->ops[g->n_ops++] = (hex_op_t){
        .kind = OP_ROPE, .out_t = qkv_t, .x_t = qkv_t, .w_f32 = freq_factors,
        .q_col_off = q_col_off, .k_col_off = k_col_off,
        .n_heads = n_heads, .n_kv_heads = n_kv_heads, .head_dim = head_dim,
        .rope_cos = rcos, .rope_sin = rsin, .freq_base = freq_base, .neox_style = neox_style,
    };
    return 0;
}

int hex_op_swiglu(hex_graph_t *g, int out_t, int gate_up_t, uint32_t ff) {
    if (!g || g->n_ops >= MAX_OPS) return -EINVAL;
    g->ops[g->n_ops++] = (hex_op_t){ .kind = OP_SWIGLU, .out_t = out_t, .x_t = gate_up_t, .dim = ff };
    return 0;
}

int hex_op_add(hex_graph_t *g, int out_t, int a_t, int b_t, uint32_t dim) {
    if (!g || g->n_ops >= MAX_OPS) return -EINVAL;
    g->ops[g->n_ops++] = (hex_op_t){ .kind = OP_ADD, .out_t = out_t, .x_t = a_t, .x2_t = b_t, .dim = dim };
    return 0;
}

/* ==================== GRAPH EXECUTION ==================== */

static int exec_linear(hex_engine_t *eng, const hex_op_t *op, const float *x, float *y, uint32_t m, hex_profile_t *prof, int fuse_swiglu, uint32_t hmx_min, const void *staged) {
    const double t0 = now_ms();
    const weight_slot_t *slot = &eng->weights[op->weight_id];
    const uint32_t n = slot->n, k = slot->k;

    /* Roofline auto-placement: M < hmx_min_m -> Oryon Prime NEON Q4_0 / Q8_0 GEMV (zero RPC latency!).
     * M >= 2 uses the multi-row kernel: weights are streamed once for all M rows (bit-identical per row). */
    if (m >= 2 && m < hmx_min && k <= MR_MAX_K && (slot->q8x4 || slot->q4x4)) {
        const uint32_t nb = k / 32;
        const int is_q8 = slot->q8x4 != NULL;
        const uint32_t chunk = (uint32_t)(((size_t)64 * 1024) / ((size_t)nb * (is_q8 ? 136 : 72)));
        for (uint32_t r0 = 0; r0 < m; r0 += MAX_MR) {
            const uint32_t mr = (m - r0 < MAX_MR) ? (m - r0) : MAX_MR;
            for (uint32_t r = 0; r < mr; ++r)
                quant_x_q8(x + (size_t)(r0 + r) * k, k, eng->mr_xq + (size_t)r * k, eng->mr_xs + (size_t)r * nb, eng->mr_xsum + (size_t)r * nb);
            pool_task_t gtask = {
                .kind = is_q8 ? JOB_GEMV_Q8_0_MR : JOB_GEMV_Q4_0_MR, .q4x4 = slot->q4x4, .q8x4 = slot->q8x4,
                .xq_i8 = eng->mr_xq, .xq_scales = eng->mr_xs, .xq_sums = eng->mr_xsum, .bias = op->b_f32,
                .y = y + (size_t)r0 * n, .m_real = mr, .n = n, .k = k, .epi = op->epi, .chunk = chunk ? chunk : 1,
            };
            dispatch_pool(eng, &gtask);
        }
        if (prof) {
            prof->linear_wall_ms += (now_ms() - t0);
            prof->linear_flops += 2ULL * (uint64_t)m * n * k;
        }
        return 0;
    }
    if (m < hmx_min && slot->q8x4 != NULL) {
        const uint32_t nb = k / 32;
        int8_t xq_i8[16384];
        float xq_scales[512];
        int32_t xq_sums[512];
        const uint32_t chunk = (uint32_t)(((size_t)64 * 1024) / ((size_t)nb * 136));
        for (uint32_t r = 0; r < m; ++r) {
            quant_x_q8(x + (size_t)r * k, k, xq_i8, xq_scales, xq_sums);
            pool_task_t gtask = {
                .kind = JOB_GEMV_Q8_0, .q8x4 = slot->q8x4, .xq_i8 = xq_i8,
                .xq_scales = xq_scales, .xq_sums = xq_sums, .bias = op->b_f32, .y = y + (size_t)r * n,
                .n = n, .k = k, .epi = op->epi, .chunk = chunk ? chunk : 1,
            };
            dispatch_pool(eng, &gtask);
        }
        if (prof) {
            prof->linear_wall_ms += (now_ms() - t0);
            prof->linear_flops += 2ULL * (uint64_t)m * n * k;
        }
        return 0;
    }
    if (m < hmx_min && slot->q4x4 != NULL) {
        const uint32_t nb = k / 32;
        int8_t xq_i8[16384];
        float xq_scales[512];
        int32_t xq_sums[512];
        const uint32_t chunk = (uint32_t)(((size_t)64 * 1024) / ((size_t)nb * 72));
        for (uint32_t r = 0; r < m; ++r) {
            quant_x_q8(x + (size_t)r * k, k, xq_i8, xq_scales, xq_sums);
            pool_task_t gtask = {
                .kind = JOB_GEMV_Q4_0, .q4x4 = slot->q4x4, .xq_i8 = xq_i8,
                .xq_scales = xq_scales, .xq_sums = xq_sums, .bias = op->b_f32, .y = y + (size_t)r * n,
                .n = n, .k = k, .epi = op->epi, .chunk = chunk ? chunk : 1,
            };
            dispatch_pool(eng, &gtask);
        }
        if (prof) {
            prof->linear_wall_ms += (now_ms() - t0);
            prof->linear_flops += 2ULL * (uint64_t)m * n * k;
        }
        return 0;
    }

    const uint32_t m_align = (slot->mode == HEX_QUANT_I8_F16) ? 64U : 32U;
    const uint32_t n_slabs = (m + SLAB_M - 1) / SLAB_M;
    float a_scales[2][SLAB_M];
    const void *b_ptr = staged ? staged : eng->weights_arena + slot->arena_off;

    uint32_t s0_real = (m < SLAB_M) ? m : SLAB_M;
    pool_task_t ptask = {
        .kind = (slot->mode == HEX_QUANT_I8_F16) ? JOB_PACK_A_I8 : JOB_PACK_A_F16,
        .x = x, .a_dst = eng->workspace + eng->a_off[0], .a_scales = a_scales[0],
        .m_real = s0_real, .m_pad = (uint32_t)align_up(s0_real, m_align), .k = k, .row_stride = k, .col_off = 0,
    };
    dispatch_pool(eng, &ptask);

#define LIN_SUBMIT(S) do { \
        const uint32_t cur_ = (S) & 1; \
        const uint32_t r0_ = (S) * SLAB_M; \
        const uint32_t mr_ = (m - r0_ < SLAB_M) ? (m - r0_) : SLAB_M; \
        const uint32_t mp_ = (uint32_t)align_up(mr_, m_align); \
        const void *a_ = eng->workspace + eng->a_off[cur_]; \
        void *c_ = eng->workspace + eng->c_off[cur_]; \
        for (int attempt_ = 0; attempt_ < 2; ++attempt_) { \
            if (slot->mode == HEX_QUANT_Q8_F16) \
                rc = hexrt_npu_hmx_ring_submit_q8_f16(eng->ring, (const uint16_t *)a_, b_ptr, (uint16_t *)c_, mr_, n, k, 128, 5); \
            else if (slot->mode == HEX_QUANT_Q4_F16) \
                rc = hexrt_npu_hmx_ring_submit_q4_f16(eng->ring, (const uint16_t *)a_, b_ptr, (uint16_t *)c_, mr_, n, k, 128, 5); \
            else { \
                hexrt_npu_gemm_i8_t ireq = { .a = a_, .b = b_ptr, .c = c_, .m = mp_, .n = n, .k = k, .repeats = 1, .use_dma64 = 1 }; \
                rc = hexrt_npu_hmx_ring_submit_i8_f16(eng->ring, &ireq); \
            } \
            if (rc == -32 && attempt_ == 0 && reopen_ring(eng) == 0) continue; \
            break; \
        } \
        if (rc != 0) return rc; \
    } while (0)

    int rc = 0;
    LIN_SUBMIT(0);
    for (uint32_t s = 0; s < n_slabs; ++s) {
        const uint32_t cur = s & 1;
        const uint32_t r0 = s * SLAB_M;
        const uint32_t m_real = (m - r0 < SLAB_M) ? (m - r0) : SLAB_M;
        const uint32_t m_pad  = (uint32_t)align_up(m_real, m_align);
        void *c_ptr = eng->workspace + eng->c_off[cur];

        if (s + 1 < n_slabs) { /* pack next slab while the NPU runs this one */
            const uint32_t nxt = (s + 1) & 1;
            const uint32_t nr0 = (s + 1) * SLAB_M;
            const uint32_t nm_real = (m - nr0 < SLAB_M) ? (m - nr0) : SLAB_M;
            ptask.x = x + (size_t)nr0 * k;
            ptask.a_dst = eng->workspace + eng->a_off[nxt];
            ptask.a_scales = a_scales[nxt];
            ptask.m_real = nm_real;
            ptask.m_pad = (uint32_t)align_up(nm_real, m_align);
            dispatch_pool(eng, &ptask);
        }

        hexrt_npu_ring_timing_t tim = {0};
        rc = hexrt_npu_hmx_ring_wait(eng->ring, &tim);
        if (rc != 0) return rc;
        if (prof) prof->linear_dsp_ms += (double)tim.dsp_qtimer_ticks / 19200.0;

        if (s + 1 < n_slabs) LIN_SUBMIT(s + 1); /* keep NPU busy during our unpack */

        pool_task_t utask = {
            .kind = fuse_swiglu ? ((slot->mode == HEX_QUANT_I8_F16) ? JOB_UNPACK_C_I8_SWIGLU : JOB_UNPACK_C_F16_SWIGLU)
                                : ((slot->mode == HEX_QUANT_I8_F16) ? JOB_UNPACK_C_I8_F16 : JOB_UNPACK_C_F16),
            .c_src = c_ptr, .y = y + (size_t)r0 * (fuse_swiglu ? n / 2 : n), .bias = op->b_f32,
            .a_scales = a_scales[cur], .w_scales = slot->w_scales, .w_colsum = slot->w_colsum,
            .m_real = m_real, .m_pad = m_pad, .n = n, .k = k, .epi = op->epi,
        };
        dispatch_pool(eng, &utask);
    }
#undef LIN_SUBMIT

    if (prof) {
        prof->linear_wall_ms += (now_ms() - t0);
        prof->linear_flops += 2ULL * (uint64_t)m * n * k;
    }
    return 0;
}

static int exec_expert_linear(hex_engine_t *eng, int id, const float *x, float *y, uint32_t m,
                               int hmx, int fuse, hex_profile_t *prof) {
    const weight_slot_t *slot = &eng->weights[id];
    if (!slot->q4x4 && !slot->q8x4) {
        pool_task_t task = {
            .kind = JOB_EXPERT_RAW, .x = x, .y = y, .raw_q4_0 = slot->expert_raw,
            .raw_type = slot->expert_type, .m_real = m, .n = slot->n, .k = slot->k,
        };
        dispatch_pool(eng, &task);
        return 0;
    }
    const void *staged = NULL;
    if (hmx) {
        double start = prof ? now_ms() : 0;
        uint8_t *dst = eng->weights_arena + eng->dyn_b_off;
        memcpy(dst, slot->expert_hmx, slot->arena_bytes);
        staged = dst;
        if (prof) prof->moe_stage_ms += now_ms() - start;
    }
    hex_op_t op = { .weight_id = id };
    hex_profile_t linear = {0};
    int rc = exec_linear(eng, &op, x, y, m, prof ? &linear : NULL, fuse,
                         hmx ? 1 : UINT32_MAX, staged);
    if (prof) prof->moe_dsp_ms += linear.linear_dsp_ms;
    return rc;
}

static int exec_expert(hex_engine_t *eng, const int *ids, const float *x, moe_scratch_t *s,
                        uint32_t m, uint32_t ff, int hmx_batch, hex_profile_t *prof) {
    const int use_hmx = hmx_batch && m >= eng->moe_hmx_min &&
        eng->weights[ids[0]].expert_hmx && eng->weights[ids[2]].expert_hmx &&
        (ids[1] < 0 || eng->weights[ids[1]].expert_hmx);
    if (prof) {
        if (use_hmx) {
            prof->moe_hmx_rows += m;
            prof->moe_hmx_groups++;
        } else {
            prof->moe_cpu_rows += m;
        }
    }
    for (uint32_t r = 0; r < m;) {
        /* The CPU multi-row kernel has a fixed quantized-activation scratch capacity. */
        const uint32_t rows = !use_hmx && m - r > MAX_MR ? MAX_MR : m - r;
        const int fuse = use_hmx && ids[1] < 0;
        const float *in = x + (size_t)r * eng->weights[ids[0]].k;
        int rc = exec_expert_linear(eng, ids[0], in, fuse ? s->hidden : s->gate, rows, use_hmx, fuse, prof);
        if (rc) return rc;
        if (!fuse) {
            if (ids[1] >= 0) {
                rc = exec_expert_linear(eng, ids[1], in, s->up, rows, use_hmx, 0, prof);
                if (rc) return rc;
            }
            pool_task_t task = {
                .kind = JOB_SWIGLU, .x = s->gate, .x2 = ids[1] < 0 ? NULL : s->up,
                .y = s->hidden, .m_real = rows, .n = ff,
            };
            if (rows == 1) worker_swiglu(&task, 0, 1);
            else dispatch_pool(eng, &task);
        }
        const uint32_t d = eng->weights[ids[2]].n;
        rc = exec_expert_linear(eng, ids[2], s->hidden, s->output + (size_t)r * d, rows, use_hmx, 0, prof);
        if (rc) return rc;
        r += rows;
    }
    return 0;
}

static int moe_m1_q4(hex_engine_t *eng, const moe_layer_t *layer, moe_scratch_t *s,
                     const float *x, float *y, uint32_t d) {
    const uint32_t ff = layer->ff, top_k = layer->top_k;
    if (layer->shared_ff || top_k > MAX_MR || d % 32 || ff % 32 ||
        ff > MR_MAX_K || d > MR_MAX_K)
        return 0;
    for (uint32_t e = 0; e < top_k; ++e) {
        const int *ids = layer->ids + 3 * s->grouped[e].expert;
        if (ids[1] >= 0 || !eng->weights[ids[0]].q4x4 || !eng->weights[ids[2]].q4x4)
            return 0;
    }
    quant_x_q8(x, d, eng->mr_xq, eng->mr_xs, eng->mr_xsum);
    pool_task_t task = {
        .kind = JOB_MOE_M1_GATE, .expert_slots = eng->weights, .expert_ids = layer->ids,
        .routes = s->grouped, .xq_i8 = eng->mr_xq, .xq_scales = eng->mr_xs,
        .xq_sums = eng->mr_xsum, .y = s->hidden, .k = ff, .n = d, .m_real = top_k, .chunk = 8,
    };
    dispatch_pool(eng, &task);
    const uint32_t nb = ff / 32;
    for (uint32_t e = 0; e < top_k; ++e)
        quant_x_q8(s->hidden + (size_t)e * ff, ff, eng->mr_xq + (size_t)e * ff,
                   eng->mr_xs + (size_t)e * nb, eng->mr_xsum + (size_t)e * nb);
    task.kind = JOB_MOE_M1_DOWN;
    task.y = y;
    dispatch_pool(eng, &task);
    return 1;
}

static int exec_moe(hex_graph_t *g, const hex_op_t *op, const float *x, float *y, uint32_t m, hex_profile_t *prof) {
    const moe_layer_t *layer = op->moe;
    moe_scratch_t *s = &g->moe;
    const uint32_t count = layer->count, top_k = layer->top_k, d = op->dim;
    uint32_t offsets[count + 1], cursor[count];
    memset(offsets, 0, sizeof(offsets));
    double start = prof ? now_ms() : 0;
    pool_task_t router = {
        .kind = JOB_ROUTER, .x = x, .w = op->w_f32, .y = s->gate,
        .m_real = m, .n = count, .k = d,
    };
    dispatch_pool(g->eng, &router);
    for (uint32_t r = 0; r < m; ++r) {
        float *logits = s->gate + (size_t)r * count;
        float max = -INFINITY;
        for (uint32_t e = 0; e < count; ++e) max = fmaxf(max, logits[e]);
        float sum = 0;
        for (uint32_t e = 0; e < count; ++e) {
            logits[e] = expf(logits[e] - max);
            sum += logits[e];
        }
        if (!isfinite(sum) || sum <= 0) return -ERANGE;
        for (uint32_t e = 0; e < count; ++e) logits[e] /= sum;
        float selected = 0;
        moe_route_t *routes = s->routes + (size_t)r * top_k;
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t best = 0;
            for (uint32_t e = 1; e < count; ++e)
                if (logits[e] > logits[best]) best = e;
            const float prob = logits[best];
            logits[best] = -1;
            routes[k] = (moe_route_t){r, best, prob};
            selected += prob;
            offsets[1 + best]++;
        }
        const float scale = layer->scale / (layer->renorm ? fmaxf(selected, 0x1p-14f) : 1.0f);
        for (uint32_t k = 0; k < top_k; ++k) routes[k].prob *= scale;
    }
    for (uint32_t e = 0; e < count; ++e) offsets[e + 1] += offsets[e];
    memcpy(cursor, offsets, sizeof(cursor));
    for (size_t i = 0; i < (size_t)m * top_k; ++i) {
        const moe_route_t route = s->routes[i];
        s->grouped[cursor[route.expert]++] = route;
    }
    if (prof) {
        prof->router_ms += now_ms() - start;
        start = now_ms();
    }

    if (m == 1 && moe_m1_q4(g->eng, layer, s, x, y, d)) {
        if (prof) {
            prof->moe_ffn_ms += now_ms() - start;
            prof->moe_cpu_rows += top_k;
        }
        return 0;
    }
    const int batch = m >= g->eng->hmx_min_m;
    memset(y, 0, (size_t)m * d * sizeof(float));
    for (uint32_t e = 0; e <= count; ++e) {
        const int shared = e == count;
        const uint32_t rows = shared ? (layer->shared_ff ? m : 0) : offsets[e + 1] - offsets[e];
        if (!rows) continue;
        const moe_route_t *group = s->grouped + offsets[e];
        if (!shared && m > 1)
            for (uint32_t j = 0; j < rows; ++j)
                memcpy(s->input + (size_t)j * d, x + (size_t)group[j].row * d, d * sizeof(float));
        int rc = exec_expert(g->eng, layer->ids + 3 * e, shared || m == 1 ? x : s->input,
                             s, rows, shared ? layer->shared_ff : layer->ff, batch, prof);
        if (rc) return rc;
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t row = shared ? j : group[j].row;
            float prob = shared ? 1 : group[j].prob;
            if (shared && layer->shared_gate)
                prob = 1.0f / (1.0f + expf(-dot_f32(x + (size_t)row * d, layer->shared_gate, d)));
            float *out = y + (size_t)row * d;
            const float *result = s->output + (size_t)j * d;
            for (uint32_t i = 0; i < d; i += 4)
                vst1q_f32(out + i, vfmaq_n_f32(vld1q_f32(out + i), vld1q_f32(result + i), prob));
        }
    }
    if (prof) prof->moe_ffn_ms += now_ms() - start;
    return 0;
}

#define FLASH_HW_MAX_T 4096U
static int flash_hw_fits(const hex_op_t *op, uint32_t T) {
    return T <= FLASH_HW_MAX_T && (size_t)align_up(T, 32) * op->head_dim * sizeof(uint16_t) <= (1ULL << 20);
}

static int exec_flash_attn(hex_engine_t *eng, const hex_op_t *op, const float *qkv, uint32_t qkv_stride,
                           float *out, uint32_t T, uint32_t pos, uint32_t slot, hex_profile_t *prof) {
    const double t0 = now_ms();
    const uint32_t D = op->head_dim;
    const uint32_t H_q = op->n_heads, H_kv = op->n_kv_heads;
    const uint32_t groups = H_q / H_kv;
    const uint32_t out_stride = H_q * D;
    const uint32_t total_kv = pos + T;
    const uint32_t kv_pad_full = (uint32_t)align_up(total_kv, 32);
    const uint32_t kv_stride = pos ? H_kv * D : qkv_stride;
    const size_t slot_base = (size_t)slot * op->kv_max_seq * kv_stride;
    const float *keys = pos ? op->kv_k + slot_base : qkv;
    const float *values = pos ? op->kv_v + slot_base : qkv;
    const uint32_t n_slabs = (T + SLAB_M - 1) / SLAB_M;
    const float scale = 1.0f / sqrtf((float)D);
    const size_t SET = 1ULL << 20; /* per-head packed K^T / V footprint must fit one 1 MiB slot */
    if ((size_t)kv_pad_full * D * sizeof(uint16_t) > SET) return -EINVAL;

    /* Double-buffered (per-KV-head parity) K^T / V and (per-job parity) causal V sub-slices. */
    uint8_t *dyn = eng->weights_arena + eng->dyn_b_off;
    uint16_t *kt_set[2] = { (uint16_t *)dyn, (uint16_t *)(dyn + SET) };
    uint16_t *v_set[2]  = { (uint16_t *)(dyn + 8 * SET), (uint16_t *)(dyn + 9 * SET) };
    uint16_t *v_sub[2]  = { (uint16_t *)(dyn + 16 * SET), (uint16_t *)(dyn + 17 * SET) };
    uint16_t *a_q[2] = { (uint16_t *)(eng->workspace + eng->a_off[0]), (uint16_t *)(eng->workspace + eng->a_off[1]) };
    uint16_t *c_o[2] = { (uint16_t *)(eng->workspace + eng->c_off[0]), (uint16_t *)(eng->workspace + eng->c_off[1]) };

    const uint32_t J = H_kv * groups * n_slabs;
    uint32_t kvlim_real[2];
    uint16_t *v_use[2];
    int rc = 0;

    /* prep(j): pack K^T,V when entering a new KV head; pack the Q slab; slice V for causal truncation. */
#define ATT_PREP(JJ) do { \
        const uint32_t j_ = (JJ), p_ = j_ & 1; \
        const uint32_t s_ = j_ % n_slabs, hq_ = (j_ / n_slabs); \
        const uint32_t hkv_ = hq_ / groups, g_ = hq_ % groups, hqi_ = hkv_ * groups + g_; \
        if (g_ == 0 && s_ == 0) { \
            pool_task_t kt_ = { .kind = JOB_SDPA_PACK_KT_STRIDED, .x = keys, .a_dst = kt_set[hkv_ & 1], \
                .k = D, .row_stride = kv_stride, .col_off = (pos ? 0 : op->k_col_off) + hkv_ * D, \
                .kv_real = total_kv, .kv_pad = kv_pad_full, .scale = scale }; \
            dispatch_pool(eng, &kt_); \
            pool_task_t v_ = { .kind = JOB_SDPA_PACK_V_STRIDED, .x = values, .a_dst = v_set[hkv_ & 1], \
                .n = D, .row_stride = kv_stride, .col_off = (pos ? 0 : op->v_col_off) + hkv_ * D, \
                .kv_real = total_kv, .kv_pad = kv_pad_full }; \
            dispatch_pool(eng, &v_); \
        } \
        const uint32_t r0_ = s_ * SLAB_M; \
        const uint32_t mr_ = (T - r0_ < SLAB_M) ? (T - r0_) : SLAB_M; \
        pool_task_t q_ = { .kind = JOB_SDPA_PACK_Q_STRIDED, .x = qkv + (size_t)r0_ * qkv_stride, .a_dst = a_q[p_], \
            .m_real = mr_, .m_pad = (uint32_t)align_up(mr_, 32), .k = D, .row_stride = qkv_stride, \
            .col_off = op->q_col_off + hqi_ * D }; \
        dispatch_pool(eng, &q_); \
        kvlim_real[p_] = pos + (op->is_causal ? r0_ + mr_ : T); \
        const uint32_t kvp_ = (uint32_t)align_up(kvlim_real[p_], 32); \
        v_use[p_] = v_set[hkv_ & 1]; \
        if (kvp_ < kv_pad_full) { \
            const uint32_t dt_n = D / 32, kt_full = kv_pad_full / 32, kt_lim = kvp_ / 32; \
            for (uint32_t dt = 0; dt < dt_n; ++dt) \
                memcpy(v_sub[p_] + (size_t)dt * kt_lim * 1024, v_set[hkv_ & 1] + (size_t)dt * kt_full * 1024, \
                       (size_t)kt_lim * 1024 * sizeof(uint16_t)); \
            v_use[p_] = v_sub[p_]; \
        } \
    } while (0)

#define ATT_SUBMIT(JJ) do { \
        const uint32_t j_ = (JJ), p_ = j_ & 1; \
        const uint32_t s_ = j_ % n_slabs, hkv_ = (j_ / n_slabs) / groups; \
        const uint32_t r0_ = s_ * SLAB_M; \
        const uint32_t mr_ = (T - r0_ < SLAB_M) ? (T - r0_) : SLAB_M; \
        for (int attempt_ = 0; attempt_ < 2; ++attempt_) { \
            rc = hexrt_npu_hmx_ring_submit_flash_attn_f16(eng->ring, a_q[p_], kt_set[hkv_ & 1], v_use[p_], c_o[p_], \
                    mr_, kvlim_real[p_], D, pos + r0_, op->is_causal ? 1U : 0U); \
            if (rc == -32 && attempt_ == 0 && reopen_ring(eng) == 0) continue; \
            break; \
        } \
        if (rc != 0) return rc; \
    } while (0)

    ATT_PREP(0);
    ATT_SUBMIT(0);
    if (J > 1) ATT_PREP(1);
    for (uint32_t j = 0; j < J; ++j) {
        hexrt_npu_ring_timing_t tim = {0};
        rc = hexrt_npu_hmx_ring_wait(eng->ring, &tim);
        if (rc != 0) return rc;
        if (prof) prof->attn_dsp_ms += (double)tim.dsp_qtimer_ticks / 19200.0;
        if (j + 1 < J) ATT_SUBMIT(j + 1);   /* NPU starts job j+1 immediately ... */

        const uint32_t p = j & 1;           /* ... while the CPU unpacks job j and preps job j+2 */
        const uint32_t s = j % n_slabs, hq = (j / n_slabs);
        const uint32_t r0 = s * SLAB_M;
        const uint32_t m_real = (T - r0 < SLAB_M) ? (T - r0) : SLAB_M;
        pool_task_t o_task = {
            .kind = JOB_SDPA_UNPACK_O_STRIDED, .c_src = c_o[p],
            .y = out + (size_t)r0 * out_stride, .m_real = m_real,
            .n = D, .row_stride = out_stride, .col_off = hq * D,
        };
        dispatch_pool(eng, &o_task);
        if (j + 2 < J) ATT_PREP(j + 2);
    }
#undef ATT_PREP
#undef ATT_SUBMIT

    if (prof) {
        prof->attn_wall_ms += (now_ms() - t0);
        const uint64_t pairs = op->is_causal ? (uint64_t)T * (2 * pos + T + 1) / 2 :
                                                   (uint64_t)T * total_kv;
        const uint64_t f = 4ULL * H_q * D * pairs;
        prof->attn_flops += f;
    }
    return 0;
}

int hex_graph_run(hex_graph_t *g, uint32_t seq_len, int in_t, const float *input,
                  int out_t, float *output, hex_profile_t *prof) {
    return hex_graph_run_pos(g, seq_len, 0, in_t, input, out_t, output, prof);
}

/* One graph pass. Single sequence: rows are positions pos_offset.. of KV slot `slot`. Batched multi-sequence
 * (row_pos != NULL): row r is ONE token of an independent sequence at KV position row_pos[r] in slot row_slot[r]. */
static int graph_run_ex(hex_graph_t *g, uint32_t seq_len, uint32_t pos_offset, uint32_t slot,
                        const uint32_t *row_pos, const uint32_t *row_slot,
                        int in_t, const float *input, int out_t, float *output, hex_profile_t *prof) {
    if (!g || seq_len == 0 || seq_len > g->max_seq) return -EINVAL;
    if (row_pos) {
        if (!row_slot) return -EINVAL;
        for (uint32_t r = 0; r < seq_len; ++r)
            if (row_pos[r] >= g->max_seq || row_slot[r] >= g->kv_slots) return -EINVAL;
    } else if ((uint64_t)pos_offset + seq_len > g->max_seq || slot >= g->kv_slots) {
        return -EINVAL;
    }
    hex_engine_t *eng = g->eng;
    int rc = ensure_ring_open(eng);
    if (rc != 0) return rc;

    if (prof) memset(prof, 0, sizeof(*prof));
    const double t_total0 = now_ms();

    if (input && in_t >= 0) {
        memcpy(g->tensors[in_t].data, input, (size_t)seq_len * g->tensors[in_t].dim * sizeof(float));
    }

    for (int i = 0; i < g->n_ops; ++i) {
        for (int c = 0; c < g->n_caps; ++c)
            if (g->caps[c].before_op == i)
                memcpy(g->caps[c].dst, g->tensors[g->caps[c].tensor_id].data,
                       (size_t)seq_len * g->tensors[g->caps[c].tensor_id].dim * sizeof(float));
        const hex_op_t *op = &g->ops[i];
        const float *x = g->tensors[op->x_t].data;
        float *y = g->tensors[op->out_t].data;

        if (op->kind == OP_LINEAR) {
            /* Fuse LINEAR(gate|up) -> SWIGLU into the HMX unpack epilogue (saves a 33 MB write + 49 MB read per layer). */
            int fuse = 0;
            const weight_slot_t *ws = &eng->weights[op->weight_id];
            if (seq_len >= eng->hmx_min_m && i + 1 < g->n_ops && g->ops[i + 1].kind == OP_SWIGLU && g->ops[i + 1].x_t == op->out_t &&
                !op->b_f32 && op->epi == HEX_EPI_NONE && (ws->n % 64) == 0 &&
                g->ops[i + 1].dim * 2 == ws->n && g->ops[i + 1].out_t != op->out_t)
                fuse = 1;
            const double linear_start = prof && g->moe.input ? now_ms() : 0;
            rc = exec_linear(eng, op, x, fuse ? g->tensors[g->ops[i + 1].out_t].data : y, seq_len, prof, fuse, eng->hmx_min_m, NULL);
            if (rc != 0) return rc;
            if (prof && g->moe.input) prof->attn_proj_ms += now_ms() - linear_start;
            if (fuse) ++i;
        } else if (op->kind == OP_MOE) {
            rc = exec_moe(g, op, x, y, seq_len, prof);
            if (rc) return rc;
        } else if (op->kind == OP_ROPE) {
            double t0 = now_ms();
            pool_task_t task = {
                .kind = JOB_ROPE, .y = y, .w = op->w_f32, .m_real = seq_len,
                .row_stride = g->tensors[op->x_t].dim, .col_off = op->q_col_off,
                .k_col_off = op->k_col_off, .n_heads = op->n_heads, .n_kv_heads = op->n_kv_heads,
                .head_dim = op->head_dim, .pos_offset = pos_offset, .row_pos = row_pos,
                .rope_cos = op->rope_cos, .rope_sin = op->rope_sin,
                .freq_base = op->freq_base, .neox_style = op->neox_style,
            };
            dispatch_pool(eng, &task);
            if (prof) prof->elem_ms += (now_ms() - t0);
        } else if (op->kind == OP_FLASH_ATTN) {
            const uint32_t qkv_stride = g->tensors[op->x_t].dim;
            /* Append K, V to persistent KV cache if enabled */
            const size_t slot_stride = (size_t)op->kv_max_seq * op->n_kv_heads * op->head_dim;
            if (op->kv_max_seq > 0) {
                const uint32_t kv_dim = op->n_kv_heads * op->head_dim;
                for (uint32_t r = 0; r < seq_len; ++r) {
                    const uint32_t p = row_pos ? row_pos[r] : pos_offset + r;
                    const size_t so = (size_t)(row_pos ? row_slot[r] : slot) * slot_stride;
                    if (p < op->kv_max_seq) {
                        float *kd = op->kv_k + so + (size_t)p * kv_dim, *vd = op->kv_v + so + (size_t)p * kv_dim;
                        const float *ks = x + (size_t)r * qkv_stride + op->k_col_off, *vs = x + (size_t)r * qkv_stride + op->v_col_off;
                        if (g->kv_f16) {
                            /* FP16 KV cache semantics (as llama.cpp's default F16 cache): values are rounded to
                             * FP16 once, so exporting/importing a block as FP16 is lossless. */
                            for (uint32_t i = 0; i < kv_dim; i += 4) {
                                vst1q_f32(kd + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(ks + i))));
                                vst1q_f32(vd + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(vs + i))));
                            }
                        } else {
                            memcpy(kd, ks, kv_dim * sizeof(float));
                            memcpy(vd, vs, kv_dim * sizeof(float));
                        }
                    }
                }
            }
            /* op 17 (HMX VTCM flash attention) only when K^T/V fit its 1 MiB slot AND T <= 4096; longer prompts
             * fall back to the multi-threaded CPU GQA kernel (same causal math, O(T^2) scalar-ish cost).
             * force_cpu_attn: always the CPU kernel, whose per-row result does not depend on how a prompt is
             * chunked (required for exact prefix-cache reuse). */
            const int moe_flash = g->moe.input && seq_len > 1 && seq_len >= eng->hmx_min_m &&
                                  pos_offset + seq_len <= op->kv_max_seq;
            const int dense_flash = !g->moe.input && seq_len >= 16 && pos_offset == 0;
            if (!eng->cpu_only && !row_pos && !g->force_cpu_attn && (moe_flash || dense_flash) &&
                op->head_dim <= 256 && flash_hw_fits(op, pos_offset + seq_len)) {
                if (prof) prof->flash_hmx_calls++;
                rc = exec_flash_attn(eng, op, x, qkv_stride, y, seq_len, pos_offset, slot, prof);
                if (rc != 0) return rc;
            } else {
                double t0 = now_ms();
                uint32_t need_kv = pos_offset + seq_len;
                if (row_pos) {
                    need_kv = 1;
                    for (uint32_t r = 0; r < seq_len; ++r)
                        if (row_pos[r] + 1 > need_kv) need_kv = row_pos[r] + 1;
                }
                if (ensure_attn_scores(eng, need_kv) != 0) return -ENOMEM;
                pool_task_t task = {
                    .kind = JOB_ATTN_DECODE, .x = x, .y = y, .m_real = seq_len,
                    .row_stride = qkv_stride, .col_off = op->q_col_off,
                    .n_heads = op->n_heads, .n_kv_heads = op->n_kv_heads, .head_dim = op->head_dim,
                    .pos_offset = pos_offset, .kv_real = pos_offset + seq_len,
                    .is_causal = op->is_causal, .kv_k = op->kv_k + (row_pos ? 0 : (size_t)slot * slot_stride),
                    .kv_v = op->kv_v + (row_pos ? 0 : (size_t)slot * slot_stride),
                    .row_pos = row_pos, .row_slot = row_slot, .slot_stride = slot_stride,
                    .attn_scores = eng->attn_scores, .attn_scores_stride = eng->attn_scores_stride,
                };
                dispatch_pool(eng, &task);
                if (prof) prof->attn_wall_ms += (now_ms() - t0);
            }
        } else if (op->kind == OP_RMS_NORM) {
            double t0 = now_ms();
            const uint32_t groups = op->norm_groups;
            pool_task_t task = {
                .kind = JOB_RMS_NORM, .x = x + op->q_col_off, .w = op->w_f32,
                .y = y + op->q_col_off, .m_real = groups ? seq_len * groups : seq_len,
                .n = op->dim, .eps = op->eps, .groups = groups, .row_stride = g->tensors[op->x_t].dim,
            };
            dispatch_pool(eng, &task);
            if (prof) prof->norm_ms += (now_ms() - t0);
        } else if (op->kind == OP_LAYER_NORM) {
            double t0 = now_ms();
            pool_task_t task = { .kind = JOB_LAYER_NORM, .x = x, .w = op->w_f32, .bias = op->b_f32, .y = y, .m_real = seq_len, .n = op->dim, .eps = op->eps };
            dispatch_pool(eng, &task);
            if (prof) prof->norm_ms += (now_ms() - t0);
        } else if (op->kind == OP_SWIGLU) {
            double t0 = now_ms();
            pool_task_t task = { .kind = JOB_SWIGLU, .x = x, .y = y, .m_real = seq_len, .n = op->dim };
            dispatch_pool(eng, &task);
            if (prof) prof->elem_ms += (now_ms() - t0);
        } else if (op->kind == OP_ADD) {
            double t0 = now_ms();
            pool_task_t task = { .kind = JOB_ADD, .x = x, .x2 = g->tensors[op->x2_t].data, .y = y, .m_real = seq_len, .n = op->dim };
            dispatch_pool(eng, &task);
            if (prof) prof->elem_ms += (now_ms() - t0);
        }
    }

    if (output && out_t >= 0) {
        memcpy(output, g->tensors[out_t].data, (size_t)seq_len * g->tensors[out_t].dim * sizeof(float));
    }
    if (prof) prof->total_ms = now_ms() - t_total0;
    return 0;
}

int hex_graph_run_pos(hex_graph_t *g, uint32_t seq_len, uint32_t pos_offset,
                      int in_t, const float *input, int out_t, float *output, hex_profile_t *prof) {
    return graph_run_ex(g, seq_len, pos_offset, 0, NULL, NULL, in_t, input, out_t, output, prof);
}

int hex_graph_run_slot(hex_graph_t *g, uint32_t seq_len, uint32_t pos_offset, uint32_t slot,
                       int in_t, const float *input, int out_t, float *output, hex_profile_t *prof) {
    return graph_run_ex(g, seq_len, pos_offset, slot, NULL, NULL, in_t, input, out_t, output, prof);
}

int hex_graph_run_batch(hex_graph_t *g, uint32_t m, const uint32_t *row_pos, const uint32_t *row_slot,
                        int in_t, const float *input, int out_t, float *output, hex_profile_t *prof) {
    if (!row_pos || !row_slot) return -EINVAL;
    return graph_run_ex(g, m, 0, 0, row_pos, row_slot, in_t, input, out_t, output, prof);
}

int hex_graph_set_kv_slots(hex_graph_t *g, uint32_t n_slots) {
    if (!g || n_slots < 1) return -EINVAL;
    for (int i = 0; i < g->n_ops; ++i) if (g->ops[i].kv_max_seq > 0) return -EBUSY;  /* must precede the KV ops */
    g->kv_slots = n_slots;
    return 0;
}

size_t hex_graph_kv_prefault(hex_graph_t *g) {
    if (!g) return 0;
    size_t bytes = 0;
    for (int i = 0; i < g->n_ops; ++i) {
        const hex_op_t *op = &g->ops[i];
        if (op->kind != OP_FLASH_ATTN || op->kv_max_seq == 0) continue;
        const size_t n = (size_t)g->kv_slots * op->kv_max_seq * op->n_kv_heads * op->head_dim * sizeof(float);
        for (int kv = 0; kv < 2; ++kv) {
            volatile char *b = (volatile char *)(kv ? op->kv_v : op->kv_k);
            for (size_t o = 0; o < n; o += 4096) b[o] = 0;
        }
        bytes += 2 * n;
    }
    return bytes;
}

void hex_graph_set_kv_f16(hex_graph_t *g, int on) { if (g) g->kv_f16 = on ? 1 : 0; }
void hex_graph_set_force_cpu_attn(hex_graph_t *g, int on) { if (g) g->force_cpu_attn = on ? 1 : 0; }

int hex_graph_kv_info(const hex_graph_t *g, uint32_t *n_layers, uint32_t *kv_dim) {
    if (!g) return -EINVAL;
    uint32_t nl = 0, kd = 0;
    for (int i = 0; i < g->n_ops; ++i) {
        const hex_op_t *op = &g->ops[i];
        if (op->kind != OP_FLASH_ATTN || op->kv_max_seq == 0) continue;
        const uint32_t d = op->n_kv_heads * op->head_dim;
        if (kd && d != kd) return -EINVAL;
        kd = d;
        nl++;
    }
    if (n_layers) *n_layers = nl;
    if (kv_dim) *kv_dim = kd;
    return 0;
}

/* Block layout (FP16): for each KV layer in graph order: K[n][kv_dim] then V[n][kv_dim]. */
static int kv_xfer(hex_graph_t *g, uint32_t slot, uint32_t pos0, uint32_t n, uint16_t *dst, const uint16_t *src) {
    if (!g || slot >= g->kv_slots || n == 0) return -EINVAL;
    size_t o = 0;
    for (int i = 0; i < g->n_ops; ++i) {
        const hex_op_t *op = &g->ops[i];
        if (op->kind != OP_FLASH_ATTN || op->kv_max_seq == 0) continue;
        if ((uint64_t)pos0 + n > op->kv_max_seq) return -EINVAL;
        const size_t kd = (size_t)op->n_kv_heads * op->head_dim;
        const size_t base = (size_t)slot * op->kv_max_seq * kd + (size_t)pos0 * kd, cnt = (size_t)n * kd;
        for (int kv = 0; kv < 2; ++kv) {
            float *f = (kv ? op->kv_v : op->kv_k) + base;
            if (dst) {
                for (size_t j = 0; j < cnt; j += 4) vst1_u16(dst + o + j, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(f + j))));
            } else {
                for (size_t j = 0; j < cnt; j += 4) vst1q_f32(f + j, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + o + j))));
            }
            o += cnt;
        }
    }
    return 0;
}

int hex_graph_kv_export_f16(hex_graph_t *g, uint32_t slot, uint32_t pos0, uint32_t n, uint16_t *dst) {
    return dst ? kv_xfer(g, slot, pos0, n, dst, NULL) : -EINVAL;
}

int hex_graph_kv_import_f16(hex_graph_t *g, uint32_t slot, uint32_t pos0, uint32_t n, const uint16_t *src) {
    return src ? kv_xfer(g, slot, pos0, n, NULL, src) : -EINVAL;
}
