#ifndef HEX2_HVX_POOL_H
#define HEX2_HVX_POOL_H

#include "hex2_format.h"

#define HEX2_KV_TILE_POS 128U /* halve for wide KV rows to cap the double buffer */
#define HEX2_PF_LT_BLK 16U

#define HEX2_HVX_MAX_WORKERS 8U
#define HEX2_GEMV_MAX_ITEMS 64U  /* split-K work items per chunk */
#define HEX2_ABLK_PER_ROW 1U     /* per-row whole-K symmetric int8 (native HMX N2X / SC / C GEMV) */

typedef enum {
    HEX2_JOB_NONE    = 0,
    HEX2_JOB_RMSNORM = 1,
    HEX2_JOB_QUANT   = 2, /* FP32 [M x K] -> per-32 int8 + scales + per-16 sums */
    HEX2_JOB_GEMV    = 3, /* one weight chunk (whole 32-row tiles) x M tokens */
    HEX2_JOB_SWIGLU  = 4,
    HEX2_JOB_ATTN    = 5,
    HEX2_JOB_EXPORT  = 6, /* src0 (VTCM) [M x N] -> dst (cached DDR shared with the CPU), cleaned to memory */
    HEX2_JOB_ADD     = 7, /* dst (VTCM) [M x N] += src0 (cached DDR written by the CPU), invalidated first */
    /* Prefill (HMX) steps; FP16 HMX tiles (hex2_format.h) for M_pad = roundup(M, 32) rows */
    HEX2_JOB_PF_NORM = 8, /* RMSNorm rows of src0 [M x K] -> FP16 activation tiles a_out (or NULL) and/or FP32 dst
                             (dst_clean: workspace export buffer, cleaned for the CPU) */
    HEX2_JOB_PF_DEQ  = 10,/* exact tiles (fmt, ntiles, tile_bytes, K) -> FP16 weight tiles e_out */
    HEX2_JOB_PF_OUT  = 11,/* FP16 output tiles c_in [M_pad x N] -> FP32 dst rows (stride dst_stride) (+bias, +=) */
    HEX2_JOB_PF_SWIGLU = 12, /* FP16 tiles: g_io = SiLU(g_io) * u_in * s(row) over M_pad x N (see row_scale) */
    /* Prefill attention on HMX (queries q = g * M_pad + r per KV head, g = head within the group) */
    HEX2_JOB_PF_ATT_PREP = 13, /* q/k norm + RoPE + KV append (as ATTN), then scaled FP16 Q activation tiles att_qt */
    HEX2_JOB_PF_ATT_KV   = 14, /* KV heads [att_kh0, +att_nb): K^T weight tiles att_kt, V weight tiles att_vt */
    HEX2_JOB_PF_ATT_SOFTMAX = 15,
    HEX2_JOB_PF_ATT_ACCUM = 16,
    HEX2_JOB_ATTN_PREP = 17,
    HEX2_JOB_ATTN_TILE = 18,
    HEX2_JOB_LAYERNORM = 19,      /* Track C ASR: FP32 LayerNorm (gamma + optional beta) */
    HEX2_JOB_CONV_DW   = 20,      /* Track C ASR: 1D depthwise conv + folded BN + optional SiLU */
    HEX2_JOB_ROUTER_TOPK = 21,
    HEX2_JOB_REL_POS_ATTN = 22,   /* Track C ASR: Transformer-XL relative-position bidirectional MHSA */
    HEX2_JOB_CROSS_KV_WRITE = 23, /* Track C ASR: quantize K/V rows into VTCM KV staging buffer */
    HEX2_JOB_PF_QUANT_U8_SM = 24, /* Prefill native HMX: FP32/FP16 tiles -> optional FWHT-128 -> U8 spatial-major */
    HEX2_JOB_PF_BITS_OUT    = 25, /* Prefill native HMX: N2X 2-plane / SC & C 3-plane digits -> FP32 or FP16 tiles */
    HEX2_JOB_BIDIR_ATTN     = 26, /* Track C ASR: bidirectional QK-Norm + NeoX-RoPE encoder MHSA (any hd % 32 == 0) */
    HEX2_JOB_SHORTCONV     = 27,
    HEX2_JOB_PF_PACK       = 28, /* FP32 rows -> FP16 activation tiles */
    HEX2_JOB_RMSNORM_QUANT = 29, /* Fused RMSNorm -> FP32 dst + per-32/256 int8 aq/as/asum16 */
    HEX2_JOB_SWIGLU_QUANT  = 30, /* Fused SwiGLU/GeGLU -> FP32 dst + per-32/256 int8 aq/as/asum16 */
    HEX2_JOB_DELTANET_CONV = 31, /* DeltaNet causal conv1d + SiLU + per-head Q/K L2-norm */
    HEX2_JOB_DELTANET_STEP = 32, /* DeltaNet transposed-S M=1/small-M recurrence + gated RMSNorm (+ optional Q8_0 quant) */
    HEX2_JOB_DELTANET_CHUNK = 33, /* DeltaNet chunkwise WY-form FP32 prefill (C<=32) -> FP16 pf_a */
    HEX2_JOB_DELTANET_HMX_PREP = 34, /* HMX chunkwise DeltaNet: pack K, Q, S_T, K^T, K_dec^T */
    HEX2_JOB_DELTANET_HMX_MID  = 35, /* HMX chunkwise DeltaNet: solve T=(I+A)^-1, pack A_T, A_P, W_BRHS */
    HEX2_JOB_DELTANET_HMX_OUT  = 36, /* HMX chunkwise DeltaNet: gated RMSNorm -> pf_a + S_T update */
    HEX2_JOB_PF_DEQ_OUT        = 37, /* Fused PF_DEQ(chunk q) + PF_OUT(chunk q-2) overlapped with HMX(chunk q-1) */
    HEX2_JOB_QUIT    = 99,
} hex2_hvx_job_kind_t;

typedef struct {
    uint32_t kind;
    uint32_t M;

    /* RMSNORM / SWIGLU / QUANT / EXPORT / ADD */
    uint32_t K;                 /* row width (RMSNORM dim, QUANT K) */
    uint32_t N;                 /* SWIGLU / EXPORT / ADD width */
    const float *src0;
    const float *src1;
    const float *gamma;
    const float *beta;
    float       *dst;
    float        eps;
    float       *conv_state;    /* chronological VTCM rows, oldest first */
    uint32_t     d_conv, skip_state_write;
    /* DeltaNet parameters */
    uint32_t     dn_hv, dn_hk, dn_dh, dn_h0, dn_wave_heads, dn_quant_ablk, dn_m0, dn_c;
    uint32_t     dn_slot, dn_qk_reuse;
    const float *dn_ba;           /* SLOT_V: [M x align32(2*H_v)] */
    float       *dn_ssm_stage;    /* VTCM [dn_wave_heads x dh x dh] (or 32 KiB HMX-aligned FP16 W_S per head) */
    float       *dn_s_scales;     /* VTCM [dn_hv] per-head FP16 state scales (128-B aligned, 0 = uninitialized) */
    uint8_t     *dn_chunk_scratch;/* VTCM scratch from idle pf_e[0..1] */
    uint8_t     *dn_qk_cache;     /* optional VTCM shared Q/K/KT/KK/QK cache (4 x 14 tiles = 112 KiB) */
    float       *dn_ddr_scratch;  /* cached DDR [dn_wave_heads x 2 x 32 x dh] floats */
    float        dn_s_scale[HEX2_HVX_MAX_WORKERS];
    float        dn_wd_scale[HEX2_HVX_MAX_WORKERS];
    float        dn_dec_end[HEX2_HVX_MAX_WORKERS];

    /* Quantized activations (cached DDR: the GEMV reads them with scalar loads, which stall on VTCM):
     * token m at aq + m*act_stride, as + m*act_stride/32, asum16 + m*act_stride/16 */
    uint32_t     act_stride;
    uint32_t     ablk;          /* activation scale block: 32 (legacy formats) or 256 (K-quants) */
    int8_t      *aq;
    float       *as;
    int32_t     *asum16;

    /* GEMV chunk */
    uint32_t       fmt;
    uint32_t       ntiles;
    uint32_t       tile_bytes;
    uint32_t       row0;
    uint32_t       dst_stride;  /* floats between token rows of dst */
    uint32_t       accumulate;  /* dst += y */
    uint32_t       half_res;    /* scale output (+ bias) by 0.5f before store/add */
    const uint8_t *tiles;
    const float   *bias;        /* FP32 [N] (indexed by absolute row) or NULL */
    uint32_t       ksplit;      /* > 1: each tile's superblocks are split over this many work items */
    void          *part;        /* split-K partial sums: 128-byte vectors [HEX2_GEMV_MAX_ITEMS][M] */

    /* Sparse MoE & Track C ASR extensions (NULL / 0 on dense fast path) */
    uint32_t          act;          /* SWIGLU activation: HEX2_ACT_* (mode 0) or CONV_DW HEX2_CONV_SILU */
    uint32_t          swiglu_mode;  /* HEX2_SWIGLU_SWIGLU / SILU / RELU / GLU */
    const uint32_t   *src_tok;      /* GEMV: optional token indirection for quantized src [M] (cached DDR) */
    const uint32_t   *dst_tok;      /* GEMV: optional token indirection for FP32 dst [M] (cached DDR) */
    const float      *out_scale;    /* GEMV: optional per-token output scale [M] (cached DDR) */
    uint32_t          router_E;     /* total experts */
    uint32_t          router_e0;    /* first expert row in this DMA chunk */
    uint32_t          router_topk;
    uint32_t          router_flags;
    uint32_t          router_finalize;
    float             router_scale;
    float            *router_logits;/* cached DDR [M x E] */
    hex2_moe_route_t *moe_route;    /* cached DDR [M] (128-B aligned per token) */

    /* Prefill */
    uint8_t       *a_out;       /* FP16 activation tiles [M_pad/32][K/32][2048 B] */
    uint32_t       dst_clean;   /* PF_NORM: dccleana every dst line (CPU reads it) */
    uint8_t       *e_out;       /* PF_DEQ: FP16 weight tiles [ntiles][K/32][2048 B] */
    const uint8_t *c_in;        /* PF_OUT: FP16 output tiles [M_pad/32][N/32][2048 B] */
    uint16_t      *g_io;        /* PF_SWIGLU */
    const uint16_t *u_in;
    float         *row_scale;   /* PF_SWIGLU writes 1/s per row (FP16 h = SiLU(g) * u * s, s = 2^-n keeps |h| <= 2048);
                                   PF_OUT (when non-NULL) multiplies output row r by row_scale[r]. Cached DDR. */
    float         *att_acc;     /* [batch][mqt][hd / 32][32][32], FP32 */
    float         *att_state;   /* (max, sum, alpha) per query, (max, sum) for decode */
    uint32_t       att_online;
    uint8_t       *att_qt;      /* [n_kv][rep * M_pad / 32][hd / 32][2048 B] */
    uint8_t       *att_kt;      /* [att_nb][att_lt][hd / 32][2048 B] (or BIDIR_ATTN VTCM K_hf scratch, size att_lt B) */
    uint8_t       *att_vt;      /* [att_nb][hd / 32][att_lt][2048 B] (or BIDIR_ATTN VTCM V_hf scratch, size att_lt B) */
    uint8_t       *att_s;       /* [att_nb][rep * M_pad / 32][att_lt][2048 B] scores -> probabilities */
    uint32_t       att_kh0, att_nb, att_lt, kv_len;

    /* Native HMX bit-pipeline (HEX2_W4_HMX_N2X / HEX2_W2_HMX_SC / HEX2_W2_HMX_C) + FWHT-128 */
    uint32_t       bits_fwht;       /* != 0: apply deterministic randomized FWHT-128 before quant */
    uint32_t       bits_src_fp16;   /* PF_QUANT_U8_SM: 1 = read FP16 HMX tiles (bits_a_fp16), 0 = FP32 (src0) */
    uint32_t       bits_src_stride; /* PF_QUANT_U8_SM: full source width (elements) */
    uint32_t       bits_k0;         /* PF_QUANT_U8_SM: starting K column offset (multiple of 32) */
    const uint8_t *bits_a_fp16;     /* PF_QUANT_U8_SM: FP16 HMX activation tiles */
    float         *bits_a_scale;    /* [M] cached DDR: per-row U8 activation scale */
    uint32_t       bits_shift;      /* PF_BITS_OUT: N2X two-plane shift (0 for SC) */
    uint32_t       bits_round_shift;/* PF_BITS_OUT: N2X truncation bias compensation (1 for N2X) */
    uint32_t       bits_out_fp16;   /* PF_BITS_OUT: 1 = write FP16 HMX tiles (bits_dst_fp16), 0 = FP32 (dst) */
    uint8_t       *bits_dst_fp16;   /* PF_BITS_OUT: FP16 HMX destination tiles (pf_g / pf_u) */

    /* Attention */
    uint32_t        n_heads, n_kv, hd, rope_dim, neox, qk_norm, no_rope, non_causal, group, kv_fmt;
    uint32_t        pos0, sliding_window;
    float           attn_logit_softcap, q_scale;
    uint32_t        multi_seq, multi_seq_staged;
    const uint32_t *seq_base;   /* [M] physical KV start row when multi_seq != 0 */
    const uint32_t *seq_pos;    /* [M] logical RoPE / relative KV offset when multi_seq != 0 */
    const float    *rope_c;     /* [M][head_dim]: x' = x*rope_c + swap(x)*rope_s (swap = pair or half swap) */
    const float    *rope_s;
    const float    *q_gamma, *k_gamma;
    float          *q_buf, *k_buf;
    const float    *v_buf;
    hex2_kv_t       kv;
    uint32_t        append, tile_start, tile_rows;
    float          *attn_out;   /* FP32 accumulator until the final tile */
    float           partial_ss[HEX2_HVX_MAX_WORKERS] __attribute__((aligned(64)));

    /* Lock-free epoch dispatch + conditional futex wakeup (separate cache lines to avoid ping-pong) */
    volatile uint32_t epoch        __attribute__((aligned(64)));
    volatile uint32_t done_cnt     __attribute__((aligned(64)));
    volatile uint32_t running;
    volatile uint32_t sleeping_cnt __attribute__((aligned(64)));
    uint32_t          n_workers;
    int               started;
    uint32_t          tids[HEX2_HVX_MAX_WORKERS];
} hex2_hvx_pool_t;

int  hex2_hvx_pool_init(hex2_hvx_pool_t *p);
void hex2_hvx_pool_destroy(hex2_hvx_pool_t *p);
void hex2_hvx_pool_kick(hex2_hvx_pool_t *p, uint32_t kind);
static inline int hex2_hvx_pool_busy(const hex2_hvx_pool_t *p) {
    return __atomic_load_n(&p->running, __ATOMIC_ACQUIRE) != 0U;
}

#endif /* HEX2_HVX_POOL_H */
