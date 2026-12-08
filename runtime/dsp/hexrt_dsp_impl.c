/* Peak Hexagon v81 HVX 128B kernel skeleton for libhexrt (zero llama.cpp):
 * - HAP_power_set_DCVS_v3 (MAX core + MAX bus + DDR perf mode + sleep disable)
 * - Persistent 8-thread QuRT HVX128 worker pool
 * - 4-row unrolled Q6_Vw_vrmpyacc_VwVbVb with DMA64/VTCM or l2fetch
 */

#include "hexrt_dsp.h"
#include "hexrt_hmx_ring.h"

#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_mem.h>
#include <HAP_perf.h>
#include <HAP_power.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define N_HVX_WORKERS 8
#define WORKER_STACK_SZ (16 * 1024)
#define SMALL_WEIGHT_TILE_BYTES (256U * 1024)
#define MAX_WEIGHT_TILE_BYTES (512U * 1024)
#define SMALL_WEIGHT_MATRIX_BYTES (2U * 1024 * 1024)
#define GEMV_ROWS_PER_GROUP (4 * N_HVX_WORKERS)
#define NVFP4_EXPANDED_TILE_BYTES (HEXRT_NVFP4_TILE_K * HEXRT_NVFP4_TILE_N * sizeof(uint16_t))
#define NVFP4_FP8_TILE_BYTES (HEXRT_NVFP4_TILE_K * HEXRT_NVFP4_TILE_N)
#define NVFP4_DMA_PANEL_BYTES (162U * 1024)
#define VQ2D32_DMA_PANEL_BYTES (168U * 1024)
#define HMX_TILE_DIM 32U
#define HMX_TILE_BYTES (HMX_TILE_DIM * HMX_TILE_DIM * sizeof(uint16))

/* v81 User DMA descriptor, 2D format with 24-bit sizes and 32-bit DSP VAs.
 * Transfer each contiguous weight tile as one DMA row, bypassing the caches. */
typedef struct {
    uint32_t next;
    uint32_t control;
    uint32_t src;
    uint32_t dst;
    uint32_t type;
    uint32_t width_rows_lo;
    uint32_t stride_rows_hi;
    uint32_t offset;
} dma64_desc_t;

_Static_assert(sizeof(dma64_desc_t) == 32, "v81 DMA descriptor must be 32 bytes");

#define DMA64_2D (1U << 24)
#define DMA64_BYPASS_CACHES (3U << 28)
#define DMA64_DONE (1U << 31)
#define DMA64_TYPE_2D_24BIT 9U
#define DMA64_IDLE 0U

static void dma64_start(volatile dma64_desc_t *desc, void *dst, const void *src, uint32_t bytes) {
    *desc = (dma64_desc_t){
        .control = bytes | DMA64_2D | DMA64_BYPASS_CACHES,
        .src = (uintptr_t)src,
        .dst = (uintptr_t)dst,
        .type = DMA64_TYPE_2D_24BIT,
        .width_rows_lo = bytes | (1U << 24),
        .stride_rows_hi = bytes << 8,
    };
    __asm__ volatile("release(%0):at\n\tdmstart(%0)" :: "r"(desc) : "memory");
}

static bool dma64_finish(const volatile dma64_desc_t *desc) {
    uint32_t status;
    __asm__ volatile("%0 = dmwait" : "=r"(status) :: "memory");
    return status == DMA64_IDLE && (desc->control & DMA64_DONE);
}

static inline void l2fetch_row(const void *p, uint32_t width, uint32_t height, uint32_t stride) {
    uint64_t control = ((uint64_t)stride << 32) | ((uint64_t)width << 16) | height;
    __asm__ volatile("l2fetch(%0, %1)" :: "r"(p), "r"(control));
}

static inline int32_t hvx_hsum_i32(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    int32_t out[32] __attribute__((aligned(128)));
    *(HVX_Vector *)out = v;
    return out[0];
}

typedef struct hexrt_dsp_ctx hexrt_dsp_ctx_t;

enum { HVX_ADD_I32, HVX_GEMV_I8, HVX_UNPACK_NVFP4, HVX_MOE_PACK,
       HVX_MOE_SITU, HVX_MOE_SCATTER, HVX_MOE_REDUCE, HVX_MOE_GEMV, HVX_W4_REDUCE,
       HVX_NVFP4_FP8_UNPACK, HVX_NVFP4_FP8_SPLIT_A, HVX_NVFP4_FP8_REDUCE,
       HVX_Q8_DOT, HVX_Q8_PREPARE, HVX_Q8_REDUCE, HVX_Q8_COMMON, HVX_UNPACK_Q8_F16, HVX_UNPACK_Q4_F16,
       HVX_UNPACK_VQ2D32_F16, HVX_FLASH_SOFTMAX };

typedef struct {
    HVX_Vector *s_tiles; /* VTCM S_slab [m_pad/32][kv_pad/32][16 HVX_Vectors], overwritten in-place with P */
    uint32_t m_real, m_pad, kv_real, kv_pad, row_offset, is_causal;
    uint32_t phase, shift, d_tiles; /* phase 0: softmax S->P; 1: scale O slab (d_tiles wide) by 2^shift/row_sum */
    float *row_sum;        /* [m_pad] softmax denominators */
} flash_softmax_job_t;

typedef struct {
    const uint32_t *a;
    const float *a_scales;
    const HVX_Vector *b, *b_scales, *digits;
    HVX_Vector *c, *scales, *correction;
    uint32_t m, rows, groups, pairs, panel_pairs, pair, first_group, count;
} q8_job_t;

typedef struct {
    const HVX_Vector *digits, *scale, *zp;
    const float *a_scale;
    HVX_Vector *out;
    uint32_t groups;
    bool first;
} w4_reduce_job_t;

/* Zero-padding HVX MoE: weight items stream through a VTCM slot ring. */
#define MOE_HVX_MAX_SLOTS 96U
#define MOE_HVX_HIDDEN_BUFS 3U
#define MOE_HVX_D_STRIPS 4U
#define MOE_HVX_MAX_ROUTES (HEXRT_MOE_HVX_MAX_TOKENS * HEXRT_HMX_MOE_TOP_K)
#define MOE_HVX_TILE_VECS (HEXRT_NVFP4_TILE_BYTES / 128U)
/* SiTU output is bounded by 4 * 25. Scale it into binary16's upper range
 * before the hi/lo split, and fold the inverse into the route scale. */
#define MOE_HVX_HIDDEN_SCALE 256.0f

typedef struct moe_hvx_job moe_hvx_job_t;

typedef struct {
    const HVX_Vector *x;
    HVX_Vector *a, *hidden, *projection, *routed, *y;
    const uint16_t *tokens;
    const uint16_t *route_indices;
    const float *route_scales;
    const uint8_t *route_masks;
    uint32_t embd, ff, m, rows;
    float scale;
} nvfp4_moe_job_t;

typedef struct {
    HVX_Vector *a, *a_high;
    const HVX_Vector *compact, *partials;
    HVX_Vector *out;
    uint32_t m, rows, k, n, cols, col, shift;
    uint16_t max_abs[N_HVX_WORKERS];
    float inverse_gain;
} nvfp4_fp8_job_t;

typedef struct {
    hexrt_dsp_ctx_t *ctx;
    int tid;
} worker_arg_t;

struct hexrt_dsp_ctx {
    qurt_thread_t threads[N_HVX_WORKERS];
    void *stacks[N_HVX_WORKERS];
    worker_arg_t args[N_HVX_WORKERS];
    unsigned int n_hvx_workers;
    atomic_int stop;
    atomic_uint epoch;
    atomic_int done_count;
    atomic_int workers_ready;
    atomic_int worker_lock_failed;
    qurt_mutex_t job_lock;
    unsigned int vtcm_id;
    int8 *vtcm;
    unsigned int hmx_vtcm_id;
    unsigned int hmx_vtcm_size;
    void *hmx_vtcm;

    /* Current job descriptor */
    int job_kind;
    const int32 *a;
    const int32 *b;
    int32 *c;
    int n_add;

    const int8 *w;
    const int8 *x;
    int32 *y;
    uint32 n_rows;
    uint32 k_cols;
    bool weights_in_vtcm;

    const uint8_t *nvfp4_src;
    uint8_t *nvfp4_dst;
    uint32_t nvfp4_tiles;
    const uint16_t (*vq2d32_tables)[64];
    const w4_reduce_job_t *w4_reduce;
    const q8_job_t *q8;
    const nvfp4_moe_job_t *moe;
    nvfp4_fp8_job_t *fp8;
    const flash_softmax_job_t *flash_sm;
    uint16_t moe_indices[HEXRT_HMX_MOE_MAX_ROUTES];
    uint16_t moe_tokens[HEXRT_HMX_MOE_MAX_ROUTES];
    float moe_scales[HEXRT_HMX_MOE_MAX_ROUTES];

    /* Zero-padding HVX MoE. The RPC thread streams DMA64 items and the
     * workers claim them in order. Counters live in cached DDR. */
    const moe_hvx_job_t *hvx;
    atomic_uint hvx_claim, hvx_ready, hvx_done, hvx_sync, hvx_abort, hvx_x_ready;
    atomic_uint hvx_slot_free[MOE_HVX_MAX_SLOTS];
    atomic_uint hvx_gu_done[HEXRT_HMX_MOE_MAX_EXPERTS];
    atomic_uint hvx_d_done[HEXRT_HMX_MOE_MAX_EXPERTS];
    uint32_t hvx_gu_off[HEXRT_HMX_MOE_MAX_EXPERTS], hvx_d_off[HEXRT_HMX_MOE_MAX_EXPERTS];
    uint32_t hvx_rows[HEXRT_HMX_MOE_MAX_EXPERTS], hvx_first[HEXRT_HMX_MOE_MAX_EXPERTS];
    float hvx_gscale[HEXRT_HMX_MOE_MAX_EXPERTS];
    float hvx_route_scale[MOE_HVX_MAX_ROUTES];
    volatile dma64_desc_t *hvx_last[MOE_HVX_MAX_SLOTS];
    dma64_desc_t hvx_desc[MOE_HVX_MAX_SLOTS] __attribute__((aligned(128)));
    dma64_desc_t hvx_x_desc __attribute__((aligned(128)));
    int power_rc;
};

typedef struct {
    HVX_Vector pairs[8];
    HVX_Vector scale;
} moe_hvx_i16_group_t;

struct moe_hvx_job {
    const uint8_t *weights;
    uint8_t *ring;
    const uint8_t *xraw;   /* [m][embd] binary16 */
    HVX_Vector *xs;        /* [m][embd/2] splatted K pairs */
    HVX_Vector *hs;        /* [3][4 rows][ff/2 pairs][hi, lo] splatted hidden pairs */
    moe_hvx_i16_group_t *xi, *hi;
    HVX_Vector *routed;    /* [route][embd/32] FP32, already route-scaled */
    HVX_Vector *y;         /* [m][embd/32] FP32 */
    const uint16_t *route_tokens, *indices;
    const uint8_t *masks;
    uint32_t m, embd, ff, n_experts, gu_items, d_items, d_strips, n_items;
    uint32_t slot_bytes, n_slots, gu_strip_bytes, d_strip_bytes, flags, hidden_rows;
};

/* vlut16 selects even halfwords with table index 0. GGML uses unsigned
 * UE4M3 and maps the raw byte 0x7f to zero. Each nonzero FP4 product
 * is a normal and exactly representable binary16 number. */
static const __fp16 nvfp4_values[64] __attribute__((aligned(128))) = {
    0, 0, 0.5, 0, 1, 0, 1.5, 0, 2, 0, 3, 0, 4, 0, 6, 0,
    0, 0, -0.5, 0, -1, 0, -1.5, 0, -2, 0, -3, 0, -4, 0, -6, 0,
};

static inline HVX_Vector nvfp4_scale_f16(HVX_Vector raw) {
    const HVX_Vector code = Q6_V_vand_VV(raw, Q6_Vh_vsplat_R(127));
    const HVX_Vector normal = Q6_Vh_vadd_VhVh(Q6_Vh_vasl_VhR(code, 7), Q6_Vh_vsplat_R(0x2000));
    const HVX_Vector subnormal = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(code), Q6_Vh_vsplat_R(0x1800)));
    const HVX_VectorPred small = Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(8), code);
    const HVX_VectorPred zero = Q6_Q_vcmp_eq_VhVh(raw, Q6_Vh_vsplat_R(127));
    return Q6_V_vmux_QVV(zero, Q6_V_vzero(), Q6_V_vmux_QVV(small, subnormal, normal));
}

static const __fp16 q4_0_values[64] __attribute__((aligned(128))) = {
    -8, 0, -7, 0, -6, 0, -5, 0, -4, 0, -3, 0, -2, 0, -1, 0,
     0, 0,  1, 0,  2, 0,  3, 0,  4, 0,  5, 0,  6, 0,  7, 0,
};

static void unpack_q4_f16_tiles(const uint8_t *src, uint8_t *dst, uint32_t count) {
    const HVX_Vector table = *(const HVX_Vector *)q4_0_values;
    const HVX_Vector mask = Q6_Vb_vsplat_R(15);
    for (uint32_t tile = 0; tile < count; ++tile, src += HEXRT_Q4_F16_TILE_BYTES, dst += HMX_TILE_BYTES) {
        const HVX_Vector *q = (const HVX_Vector *)src;
        HVX_Vector *out = (HVX_Vector *)dst;
        const HVX_Vector s = q[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const HVX_VectorPair lo = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(q[i], mask), table, 0);
            const HVX_VectorPair hi = Q6_Wh_vlut16_VbVhR(Q6_Vub_vlsr_VubR(q[i], 4), table, 0);
            out[4 * i + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(lo), s));
            out[4 * i + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(lo), s));
            out[4 * i + 2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(hi), s));
            out[4 * i + 3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(hi), s));
        }
    }
}

static inline HVX_Vector vq2d32_scaled_pair(HVX_Vector weights, HVX_Vector scale,
                                             HVX_Vector neg_scale, HVX_Vector *signs) {
    // Each 32-bit column lane supplies one sign for both FP16 weights.
    const HVX_VectorPred neg = Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), *signs);
    *signs = Q6_Vw_vasl_VwR(*signs, 1);
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(weights, Q6_V_vmux_QVV(neg, neg_scale, scale)));
}

static inline void unpack_vq2d32_pair_vectors(HVX_Vector *out, HVX_Vector ids,
                                              HVX_Vector table_a, HVX_Vector table_b,
                                              HVX_Vector scale, HVX_Vector neg_scale,
                                              HVX_Vector *signs) {
    const HVX_VectorPair a = Q6_Wh_vlut16_VbVhR_nomatch(ids, table_a, 0);
    const HVX_VectorPair b = Q6_Wh_vlut16_VbVhR_nomatch(ids, table_b, 0);
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -2);
    const HVX_VectorPair p23 = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -2);
    out[0] = vq2d32_scaled_pair(Q6_V_lo_W(p01), scale, neg_scale, signs);
    out[1] = vq2d32_scaled_pair(Q6_V_hi_W(p01), scale, neg_scale, signs);
    out[2] = vq2d32_scaled_pair(Q6_V_lo_W(p23), scale, neg_scale, signs);
    out[3] = vq2d32_scaled_pair(Q6_V_hi_W(p23), scale, neg_scale, signs);
}

static void unpack_vq2d32_f16_tiles(const HVX_Vector *src, HVX_Vector *dst, uint32_t groups,
                                    const uint16_t tables[2][64]) {
    const HVX_Vector table_a = *(const HVX_Vector *)tables[0];
    const HVX_Vector table_b = *(const HVX_Vector *)tables[1];
    const HVX_Vector sign_mask = Q6_Vh_vsplat_R(0x8000);
    for (uint32_t group = 0; group < groups; ++group, src += 21, dst += 128) {
        const HVX_VectorPair raw = Q6_Wuh_vunpack_Vub(src[20]);
        const HVX_Vector s01 = nvfp4_scale_f16(Q6_V_lo_W(raw));
        const HVX_Vector s23 = nvfp4_scale_f16(Q6_V_hi_W(raw));
        const HVX_VectorPair dup01 = Q6_W_vshuff_VVR(s01, s01, -2);
        const HVX_VectorPair dup23 = Q6_W_vshuff_VVR(s23, s23, -2);
        const HVX_Vector scales[4] = {Q6_V_lo_W(dup01), Q6_V_hi_W(dup01), Q6_V_lo_W(dup23), Q6_V_hi_W(dup23)};

        #pragma unroll
        for (unsigned block = 0; block < 4; ++block) {
            const HVX_Vector scale = scales[block], neg = Q6_V_vxor_VV(scale, sign_mask);
            HVX_Vector signs = src[16 + block];
            #pragma unroll
            for (unsigned vec = 0; vec < 4; ++vec) {
                const HVX_Vector ids = src[4 * block + vec];
                HVX_Vector *out = dst + block * 32 + vec * 8;
                unpack_vq2d32_pair_vectors(out, ids, table_a, table_b, scale, neg, &signs);
                unpack_vq2d32_pair_vectors(out + 4, Q6_Vub_vlsr_VubR(ids, 4), table_a, table_b, scale, neg, &signs);
            }
        }
    }
}

static void unpack_q8_f16_tiles(const uint8_t *src, uint8_t *dst, uint32_t count) {
    for (uint32_t tile = 0; tile < count; ++tile, src += HEXRT_Q8_F16_TILE_BYTES, dst += HMX_TILE_BYTES) {
        const HVX_Vector *q = (const HVX_Vector *)src;
        HVX_Vector *out = (HVX_Vector *)dst;
        const HVX_Vector s = q[8];
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const HVX_VectorPair w16 = Q6_Wh_vunpack_Vb(q[i]);
            out[2 * i + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(w16)), s));
            out[2 * i + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(w16)), s));
        }
    }
}

static void unpack_nvfp4_tiles(const uint8_t *src, uint8_t *dst, uint32_t count) {
    const HVX_Vector table = *(const HVX_Vector *)nvfp4_values;
    const HVX_Vector mask = Q6_Vb_vsplat_R(15);
    for (uint32_t tile = 0; tile < count; ++tile, src += HEXRT_NVFP4_TILE_BYTES, dst += NVFP4_EXPANDED_TILE_BYTES) {
        const HVX_Vector *quants = (const HVX_Vector *)src;
        HVX_Vector *out = (HVX_Vector *)dst;
        const HVX_VectorPair raw = Q6_Wuh_vunpack_Vub(quants[HEXRT_NVFP4_TILE_QUANT_BYTES / sizeof(HVX_Vector)]);
        const HVX_Vector ds0 = nvfp4_scale_f16(Q6_V_lo_W(raw));
        const HVX_Vector ds1 = nvfp4_scale_f16(Q6_V_hi_W(raw));
        const HVX_VectorPair dup0 = Q6_W_vshuff_VVR(ds0, ds0, -2);
        const HVX_VectorPair dup1 = Q6_W_vshuff_VVR(ds1, ds1, -2);
        const HVX_Vector scales[] = {Q6_V_lo_W(dup0), Q6_V_hi_W(dup0), Q6_V_lo_W(dup1), Q6_V_hi_W(dup1)};
        #pragma unroll
        for (unsigned group = 0; group < 4; ++group) {
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const HVX_Vector q = quants[group * 2 + i];
                // vlut16 widens even and odd byte lanes into separate K pairs.
                const HVX_VectorPair lo = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(q, mask), table, 0);
                const HVX_VectorPair hi = Q6_Wh_vlut16_VbVhR(Q6_Vub_vlsr_VubR(q, 4), table, 0);
                HVX_Vector *d = out + group * 8 + i * 2;
                const HVX_Vector s = scales[group];
                d[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(lo), s));
                d[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(lo), s));
                d[4] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(hi), s));
                d[5] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(hi), s));
            }
        }
    }
}

/* HMX FNUZ encoding in the normalized convention (0x38 is unity).
 * Both E2M1 zeros map to zero; 0x80 would be NaN. */
static const uint8_t nvfp4_fp8[128] __attribute__((aligned(128))) = {
    0x00, 0, 0x30, 0, 0x38, 0, 0x3c, 0, 0x40, 0, 0x44, 0, 0x48, 0, 0x4c, 0,
    0x00, 0, 0xb0, 0, 0xb8, 0, 0xbc, 0, 0xc0, 0, 0xc4, 0, 0xc8, 0, 0xcc, 0,
};

static void unpack_nvfp4_fp8_tiles(const HVX_Vector *src, HVX_Vector *dst, uint32_t count) {
    const HVX_Vector lut = *(const HVX_Vector *)nvfp4_fp8;
    const HVX_Vector mask = Q6_Vb_vsplat_R(15);
    for (uint32_t tile = 0; tile < count; ++tile, src += 9, dst += 16) {
        #pragma unroll
        for (uint32_t g = 0; g < 4; ++g) {
            #pragma unroll
            for (uint32_t q = 0; q < 2; ++q) {
                // The compact U8 vectors already use the FP8 K order [0,2,1,3].
                const HVX_Vector v = src[2 * g + q];
                dst[4 * g + q] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v, mask), lut, 0);
                dst[4 * g + 2 + q] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v, 4), lut, 0);
            }
        }
    }
}

static void nvfp4_fp8_split_a(nvfp4_fp8_job_t *j, unsigned tid) {
    const HVX_Vector zero = Q6_V_vzero(), abs_mask = Q6_Vh_vsplat_R(0x7fff);
    const HVX_VectorPred low = Q6_Q_vsetq_R(64);
    const uint32_t n = j->rows * j->k / 64;
    HVX_Vector abs_max = zero;
    for (uint32_t i = n * tid / N_HVX_WORKERS; i < n * (tid + 1) / N_HVX_WORKERS; ++i) {
        const HVX_Vector a = j->a[i];
        j->a_high[i] = Q6_V_vmux_QVV(low, zero, a);
        j->a[i] = Q6_V_vmux_QVV(low, a, zero);
        abs_max = Q6_Vuh_vmax_VuhVuh(abs_max, Q6_V_vand_VV(a, abs_mask));
    }
    for (unsigned delta = 64; delta >= 2; delta /= 2)
        abs_max = Q6_Vuh_vmax_VuhVuh(abs_max, Q6_V_vror_VR(abs_max, delta));
    union { HVX_Vector v; uint16_t h[64]; } result;
    result.v = abs_max;
    j->max_abs[tid] = result.h[0];
}

static inline HVX_Vector moe_splat_f32(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return Q6_V_vsplat_R(bits);
}

/* Each k/16 partial has one exact UE4M3 scale per output column.
 * Reduce only live output row pairs, followed by one binary16 store. */
static void nvfp4_fp8_reduce(const nvfp4_fp8_job_t *j, unsigned tid) {
    const uint32_t groups = j->k / 16, tiles = j->rows / 32;
    const uint32_t pairs = (j->m + 1) / 2;
    const uint32_t n = j->cols / 32 * pairs;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector gain = moe_splat_f32(ldexpf(j->inverse_gain, -(int)j->shift));
    for (uint32_t i = n * tid / N_HVX_WORKERS; i < n * (tid + 1) / N_HVX_WORKERS; ++i) {
        const uint32_t col = i / pairs, pair = i % pairs;
        const HVX_Vector *p = j->partials + (col * tiles + pair / 16) * groups * 16 + pair % 16;
        const HVX_Vector *w = j->compact + col * (j->k / 64) * 9;
        HVX_Vector lo = zero, hi = zero;
        for (uint32_t g = 0; g < groups; ++g) {
            const HVX_Vector raw = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(Q6_V_vror_VR(w[g / 4 * 9 + 8], g % 4 * 32)));
            const HVX_Vector s = nvfp4_scale_f16(raw);
            const HVX_Vector ss = Q6_V_lo_W(Q6_W_vshuff_VVR(s, s, -2));
            const HVX_VectorPair v = Q6_Wqf32_vmpy_VhfVhf(p[g * 16], ss);
            const HVX_VectorPred live = Q6_Q_vcmp_gt_VuhVuh(s, zero);
            const HVX_Vector mask = Q6_V_vmux_QVV(live, Q6_V_vsplat_R(-1), zero);
            const HVX_Vector lanes = Q6_V_lo_W(Q6_W_vshuff_VVR(mask, mask, -2));
            lo = Q6_Vqf32_vadd_Vqf32Vqf32(lo, Q6_V_vand_VV(Q6_V_lo_W(v), lanes));
            hi = Q6_Vqf32_vadd_Vqf32Vqf32(hi, Q6_V_vand_VV(Q6_V_hi_W(v), lanes));
        }
        lo = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(lo), gain);
        hi = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(hi), gain);
        const uint32_t dst = (pair / 16 * (j->n / 32) + j->col / 32 + col) * 16 + pair % 16;
        j->out[dst] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(hi, lo));
    }
}

/* exp(x) for x <= 0. Truncating x/log(2) leaves |residual| <= log(2).
 * The degree-8 Taylor error there is below 3e-7 relative. The lower
 * bound is far below binary16's range, even after SiTU scaling. */
static inline HVX_Vector moe_exp_negative(HVX_Vector x) {
    x = Q6_Vsf_vmax_VsfVsf(x, moe_splat_f32(-80.0f));
    HVX_Vector k = Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(x, moe_splat_f32(1.4426950408889634f)));
    HVX_Vector f = Q6_Vsf_equals_Vw(k);
    x = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(f, moe_splat_f32(0.693145751953125f)));
    x = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(f, moe_splat_f32(1.428606765330187e-6f)));
    HVX_Vector p = moe_splat_f32(1.0f / 40320.0f);
    const float coeff[] = {1.0f / 5040, 1.0f / 720, 1.0f / 120, 1.0f / 24,
                           1.0f / 6, 0.5f, 1.0f, 1.0f};
    #pragma unroll
    for (unsigned i = 0; i < sizeof(coeff) / sizeof(*coeff); ++i)
        p = Q6_Vsf_vadd_VsfVsf(moe_splat_f32(coeff[i]), Q6_Vsf_vmpy_VsfVsf(p, x));
    return Q6_Vw_vaslacc_VwVwR(p, k, 23);
}

/* Newton reciprocal for a denominator in [1, 2]. */
static inline HVX_Vector moe_reciprocal(HVX_Vector d) {
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), d);
    const HVX_Vector two = moe_splat_f32(2.0f);
    #pragma unroll
    for (unsigned i = 0; i < 3; ++i)
        r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, r)));
    return r;
}

static inline HVX_Vector moe_tanh(HVX_Vector x, HVX_Vector exp) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x80000000U);
    const HVX_Vector ax = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff));
    const HVX_Vector one = moe_splat_f32(1.0f);
    HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(one, exp),
                                      moe_reciprocal(Q6_Vsf_vadd_VsfVsf(one, exp)));
    // Avoid subtractive cancellation at the origin.
    const HVX_Vector x2 = Q6_Vsf_vmpy_VsfVsf(ax, ax);
    HVX_Vector p = Q6_Vsf_vadd_VsfVsf(moe_splat_f32(2.0f / 15), Q6_Vsf_vmpy_VsfVsf(x2, moe_splat_f32(-17.0f / 315)));
    p = Q6_Vsf_vadd_VsfVsf(moe_splat_f32(-1.0f / 3), Q6_Vsf_vmpy_VsfVsf(x2, p));
    p = Q6_Vsf_vmpy_VsfVsf(ax, Q6_Vsf_vadd_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(x2, p)));
    y = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(moe_splat_f32(0.125f), ax), p, y);
    return Q6_V_vor_VV(y, Q6_V_vand_VV(x, sign_mask));
}

static inline HVX_Vector moe_situ_f32(HVX_Vector g, HVX_Vector u, HVX_Vector scale) {
    g = Q6_Vsf_vmpy_VsfVsf(g, scale);
    u = Q6_Vsf_vmpy_VsfVsf(u, scale);
    const HVX_Vector sign = Q6_V_vsplat_R(0x80000000U);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one = moe_splat_f32(1.0f);
    const HVX_Vector gate_exp = moe_exp_negative(Q6_Vsf_vmpy_VsfVsf(Q6_V_vor_VV(g, sign), moe_splat_f32(0.5f)));
    const HVX_Vector up_exp = moe_exp_negative(Q6_Vsf_vmpy_VsfVsf(Q6_V_vor_VV(u, sign), moe_splat_f32(2.0f / 25)));
    const HVX_Vector e = Q6_Vsf_vmpy_VsfVsf(gate_exp, gate_exp);
    const HVX_Vector sigmoid = Q6_Vsf_vmpy_VsfVsf(
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero, g), e, one),
        moe_reciprocal(Q6_Vsf_vadd_VsfVsf(one, e)));
    g = Q6_Vsf_vmpy_VsfVsf(moe_tanh(Q6_Vsf_vmpy_VsfVsf(g, moe_splat_f32(0.25f)), gate_exp), moe_splat_f32(4.0f));
    u = Q6_Vsf_vmpy_VsfVsf(moe_tanh(Q6_Vsf_vmpy_VsfVsf(u, moe_splat_f32(1.0f / 25)), up_exp), moe_splat_f32(25.0f));
    return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g, sigmoid), u);
}

static void moe_pack(const nvfp4_moe_job_t *j, unsigned tid) {
    // One HMX tile vector holds 32 columns of an interleaved row pair.
    const uint32_t blocks = j->embd / 64;
    const uint32_t first = blocks * tid / N_HVX_WORKERS;
    const uint32_t end = blocks * (tid + 1) / N_HVX_WORKERS;
    for (uint32_t p = 0; p < j->rows / 2; ++p) {
        const HVX_Vector *a = 2 * p < j->m ? j->x + j->tokens[2 * p] * blocks : NULL;
        const HVX_Vector *b = 2 * p + 1 < j->m ? j->x + j->tokens[2 * p + 1] * blocks : NULL;
        HVX_Vector *dst = j->a + (p / 16) * (j->embd / 2) + first * 32 + p % 16;
        for (uint32_t col = first; col < end; ++col, dst += 32) {
            const HVX_VectorPair v = Q6_W_vshuff_VVR(b ? b[col] : Q6_V_vzero(),
                                                     a ? a[col] : Q6_V_vzero(), -2);
            dst[0] = Q6_V_lo_W(v);
            dst[16] = Q6_V_hi_W(v);
        }
    }
}

static inline HVX_Vector hvx_hmax_f32_splat(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    return v;
}

static inline HVX_Vector hvx_hsum_f32_splat(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    return v;
}

/* Fast 4-term minimax exp(x) for x <= 0 (max rel err < 3e-5, 16x finer than FP16!).
 * Cuts exp vector ops in half vs degree-8 Taylor in flash_softmax_worker. */
static inline HVX_Vector flash_exp_fast(HVX_Vector x) {
    x = Q6_Vsf_vmax_VsfVsf(x, moe_splat_f32(-80.0f));
    HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(x, moe_splat_f32(1.4426950408889634f)); /* x / ln(2) */
    HVX_Vector k = Q6_Vw_equals_Vsf(t);
    HVX_Vector f = Q6_Vsf_vsub_VsfVsf(t, Q6_Vsf_equals_Vw(k)); /* fractional part in (-1, 0] */
    /* 2^f via degree-4 polynomial on [-1, 0]: 1 + c1*f + c2*f^2 + c3*f^3 + c4*f^4 */
    HVX_Vector p = moe_splat_f32(0.0096181291f);
    p = Q6_Vsf_vadd_VsfVsf(moe_splat_f32(0.0555041087f), Q6_Vsf_vmpy_VsfVsf(p, f));
    p = Q6_Vsf_vadd_VsfVsf(moe_splat_f32(0.2402265070f), Q6_Vsf_vmpy_VsfVsf(p, f));
    p = Q6_Vsf_vadd_VsfVsf(moe_splat_f32(0.6931471806f), Q6_Vsf_vmpy_VsfVsf(p, f));
    p = Q6_Vsf_vadd_VsfVsf(moe_splat_f32(1.0f),          Q6_Vsf_vmpy_VsfVsf(p, f));
    return Q6_Vw_vaslacc_VwVwR(p, k, 23);
}

/* 8x HVX128 in-place VTCM Causal Mask + Softmax over HMX FP16 tiles, 2 passes.
 * Row pairs (2*p, 2*p+1) are dealt round-robin to the 8 workers (causal rows have very
 * unequal lengths, a contiguous split left the last worker with ~1.9x the mean work).
 * Pass 1: row max, on raw binary16 for fully valid tiles (no widening).
 * Pass 2: exp(x - max) in FP32, row sum, store UNNORMALIZED P in [0, 1] as binary16
 *         in-place (exact HMX A layout). The 1/sum normalisation is deferred to the much
 *         smaller O slab (phase 1 below), which removes the third pass over S.
 * Zero DDR traffic. */
static inline HVX_Vector flash_lane_mask_neg_inf(HVX_Vector v, uint32_t valid_in_tile, HVX_Vector v_lane,
                                                 HVX_Vector fill) {
    HVX_VectorPred m = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t)valid_in_tile), v_lane);
    return Q6_V_vmux_QVV(m, v, fill);
}

static void flash_softmax_worker(const flash_softmax_job_t *j, unsigned tid) {
    static const int32_t lane_idx_arr[32] __attribute__((aligned(128))) = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    };
    const HVX_Vector v_lane = *(const HVX_Vector *)lane_idx_arr;
    const HVX_Vector one_hf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector neg_inf = moe_splat_f32(-1e30f);
    const HVX_Vector zero = Q6_V_vzero();
    const uint32_t n_pairs = j->m_pad / 2;

    if (j->phase == 1) {
        /* Phase 1: O[row] *= 2^shift / row_sum[row] over the [m_pad/32][d/32][16] O slab. */
        const uint32_t d_tiles = j->d_tiles;
        const float up = (float)(1U << j->shift);
        for (uint32_t p = tid; p < n_pairs; p += N_HVX_WORKERS) {
            const uint32_t mt = p / 16, rp = p % 16;
            const uint32_t r0 = 2 * p;
            HVX_Vector *base = j->s_tiles + (mt * d_tiles) * 16 + rp;
            const float s0 = j->row_sum[r0], s1 = j->row_sum[r0 + 1];
            const HVX_Vector inv0 = moe_splat_f32(s0 > 0.0f ? up / s0 : 0.0f);
            const HVX_Vector inv1 = moe_splat_f32(s1 > 0.0f ? up / s1 : 0.0f);
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                const HVX_VectorPair sf = Q6_Wsf_vmpy_VhfVhf(base[dt * 16], one_hf);
                const HVX_Vector o0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sf), inv0);
                const HVX_Vector o1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sf), inv1);
                base[dt * 16] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_equals_Vsf(o1), Q6_Vqf32_equals_Vsf(o0)));
            }
        }
        return;
    }

    const uint32_t kv_tiles = j->kv_pad / 32;
    for (uint32_t p = tid; p < n_pairs; p += N_HVX_WORKERS) {
        const uint32_t mt = p / 16;
        const uint32_t rp = p % 16;
        const uint32_t r0 = 2 * p;
        const uint32_t r1 = r0 + 1;
        HVX_Vector *base = j->s_tiles + (mt * kv_tiles) * 16 + rp;

        if (r0 >= j->m_real) {
            for (uint32_t kt = 0; kt < kv_tiles; ++kt) base[kt * 16] = zero;
            j->row_sum[r0] = j->row_sum[r1] = 0.0f;
            continue;
        }

        const uint32_t valid0 = j->is_causal
            ? ((j->row_offset + r0 + 1 < j->kv_real) ? (j->row_offset + r0 + 1) : j->kv_real)
            : j->kv_real;
        /* A padding row (r1 >= m_real) is softmaxed like r0: finite, never read back. */
        const uint32_t valid1 = (r1 < j->m_real && j->is_causal)
            ? ((j->row_offset + r1 + 1 < j->kv_real) ? (j->row_offset + r1 + 1) : j->kv_real)
            : valid0;
        const uint32_t max_valid = valid0 > valid1 ? valid0 : valid1;
        const uint32_t min_valid = valid0 < valid1 ? valid0 : valid1;
        const uint32_t active_tiles = (max_valid + 31) / 32;
        const uint32_t full_tiles = min_valid / 32; /* tiles with every lane valid for both rows */

        /* Pass 1: row max. Clean tiles stay in binary16; boundary tiles widen and mask. */
        HVX_Vector hm0 = Q6_Vh_vsplat_R((int16_t)0xfbff), hm1 = hm0; /* -65504 */
        uint32_t kt = 0;
        for (; kt + 2 <= full_tiles; kt += 2) {
            hm0 = Q6_Vhf_vmax_VhfVhf(hm0, base[kt * 16]);
            hm1 = Q6_Vhf_vmax_VhfVhf(hm1, base[(kt + 1) * 16]);
        }
        for (; kt < full_tiles; ++kt) hm0 = Q6_Vhf_vmax_VhfVhf(hm0, base[kt * 16]);
        const HVX_VectorPair hmw = Q6_Wsf_vmpy_VhfVhf(Q6_Vhf_vmax_VhfVhf(hm0, hm1), one_hf);
        HVX_Vector vmax0 = Q6_V_lo_W(hmw), vmax1 = Q6_V_hi_W(hmw);
        for (kt = full_tiles; kt < active_tiles; ++kt) {
            const uint32_t c0 = kt * 32;
            const HVX_VectorPair sf = Q6_Wsf_vmpy_VhfVhf(base[kt * 16], one_hf);
            HVX_Vector v0 = Q6_V_lo_W(sf), v1 = Q6_V_hi_W(sf);
            if (c0 + 32 > valid0) v0 = c0 >= valid0 ? neg_inf : flash_lane_mask_neg_inf(v0, valid0 - c0, v_lane, neg_inf);
            if (c0 + 32 > valid1) v1 = c0 >= valid1 ? neg_inf : flash_lane_mask_neg_inf(v1, valid1 - c0, v_lane, neg_inf);
            vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, v0);
            vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, v1);
        }
        vmax0 = hvx_hmax_f32_splat(vmax0);
        vmax1 = hvx_hmax_f32_splat(vmax1);

        /* Pass 2: unnormalized exp(x - max), row sums, in-place binary16 store. */
        HVX_Vector vsum0 = zero, vsum1 = zero;
        for (kt = 0; kt < full_tiles; ++kt) {
            const HVX_VectorPair sf = Q6_Wsf_vmpy_VhfVhf(base[kt * 16], one_hf);
            const HVX_Vector e0 = flash_exp_fast(Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(sf), vmax0));
            const HVX_Vector e1 = flash_exp_fast(Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(sf), vmax1));
            vsum0 = Q6_Vsf_vadd_VsfVsf(vsum0, e0);
            vsum1 = Q6_Vsf_vadd_VsfVsf(vsum1, e1);
            base[kt * 16] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_equals_Vsf(e1), Q6_Vqf32_equals_Vsf(e0)));
        }
        for (; kt < active_tiles; ++kt) {
            const uint32_t c0 = kt * 32;
            const HVX_VectorPair sf = Q6_Wsf_vmpy_VhfVhf(base[kt * 16], one_hf);
            HVX_Vector e0 = flash_exp_fast(Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(sf), vmax0));
            HVX_Vector e1 = flash_exp_fast(Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(sf), vmax1));
            if (c0 + 32 > valid0) e0 = c0 >= valid0 ? zero : flash_lane_mask_neg_inf(e0, valid0 - c0, v_lane, zero);
            if (c0 + 32 > valid1) e1 = c0 >= valid1 ? zero : flash_lane_mask_neg_inf(e1, valid1 - c0, v_lane, zero);
            vsum0 = Q6_Vsf_vadd_VsfVsf(vsum0, e0);
            vsum1 = Q6_Vsf_vadd_VsfVsf(vsum1, e1);
            base[kt * 16] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_equals_Vsf(e1), Q6_Vqf32_equals_Vsf(e0)));
        }
        for (; kt < kv_tiles; ++kt) base[kt * 16] = zero;

        float sum0_arr[32] __attribute__((aligned(128)));
        float sum1_arr[32] __attribute__((aligned(128)));
        *(HVX_Vector *)sum0_arr = hvx_hsum_f32_splat(vsum0);
        *(HVX_Vector *)sum1_arr = hvx_hsum_f32_splat(vsum1);
        j->row_sum[r0] = sum0_arr[0];
        j->row_sum[r1] = sum1_arr[0];
    }
}

static void moe_activate(const nvfp4_moe_job_t *j, unsigned tid) {
    // HMX C and A have the same row-pair layout. Widen the even and odd
    // rows, then narrow back into the hidden projection's A tiles.
    const uint32_t cols = j->ff / HMX_TILE_DIM;
    const uint32_t pairs = (j->m + 1) / 2;
    const uint32_t end = cols * (tid + 1) / N_HVX_WORKERS;
    const HVX_Vector scale = moe_splat_f32(j->scale);
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector abs_mask = Q6_Vh_vsplat_R(0x7fff);
    for (uint32_t col = cols * tid / N_HVX_WORKERS; col < end; ++col) {
        for (uint32_t p = 0; p < j->rows / 2; ++p) {
            HVX_Vector v = Q6_V_vzero();
            if (p < pairs && j->scale != 0.0f) {
                const HVX_Vector *gate = j->projection + ((p / 16) * 2 * cols + col) * 16 + p % 16;
                const HVX_Vector gate_hf = gate[0], up_hf = gate[cols * 16];
                const HVX_VectorPair g = Q6_Wsf_vmpy_VhfVhf(gate_hf, one);
                const HVX_VectorPair u = Q6_Wsf_vmpy_VhfVhf(up_hf, one);
                const HVX_Vector lo = moe_situ_f32(Q6_V_lo_W(g), Q6_V_lo_W(u), scale);
                const HVX_Vector hi = 2 * p + 1 < j->m
                    ? moe_situ_f32(Q6_V_hi_W(g), Q6_V_hi_W(u), scale) : Q6_V_vzero();
                v = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_equals_Vsf(hi), Q6_Vqf32_equals_Vsf(lo)));
                const HVX_Vector zero = Q6_V_vzero();
                const HVX_VectorPred zero_operand = Q6_Q_or_QQ(
                    Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(gate_hf, abs_mask), zero),
                    Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(up_hf, abs_mask), zero));
                v = Q6_V_vmux_QVV(zero_operand, zero, v);
            }
            j->hidden[((p / 16) * cols + col) * 16 + p % 16] = v;
        }
    }
}

static void moe_scatter(const nvfp4_moe_job_t *j, unsigned tid) {
    // Store only logical routes so even 128 small experts fit in VTCM.
    const uint32_t blocks = j->embd / 64;
    const uint32_t end = blocks * (tid + 1) / N_HVX_WORKERS;
    for (uint32_t col = blocks * tid / N_HVX_WORKERS; col < end; ++col) {
        for (uint32_t r = 0; r < j->m; r += 2) {
            const HVX_Vector *p = j->projection + (r / 32) * (j->embd / 2) + col * 32 + (r % 32) / 2;
            const HVX_VectorPair v = Q6_W_vdeal_VVR(p[16], p[0], -2);
            j->routed[r * blocks + col] = Q6_V_lo_W(v);
            if (r + 1 < j->m) j->routed[(r + 1) * blocks + col] = Q6_V_hi_W(v);
        }
    }
}

static void moe_reduce(const nvfp4_moe_job_t *j, unsigned tid) {
    // Slot order fixes FP32 rounding independently of expert traversal.
    const uint32_t blocks = j->embd / 64;
    const uint32_t end = blocks * (tid + 1) / N_HVX_WORKERS;
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    for (uint32_t t = 0; t < j->m; ++t) {
        const uint16_t *indices = j->route_indices + t * HEXRT_HMX_MOE_TOP_K;
        const float *scales = j->route_scales + t * HEXRT_HMX_MOE_TOP_K;
        for (uint32_t col = blocks * tid / N_HVX_WORKERS; col < end; ++col) {
            HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
            for (uint32_t mask = j->route_masks[t]; mask; mask &= mask - 1) {
                const uint32_t s = __builtin_ctz(mask);
                const HVX_VectorPair v = Q6_Wsf_vmpy_VhfVhf(j->routed[indices[s] * blocks + col], one);
                HVX_Vector scale = moe_splat_f32(scales[s]);
                a = Q6_Vsf_vadd_VsfVsf(a, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(v), scale));
                b = Q6_Vsf_vadd_VsfVsf(b, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(v), scale));
            }
            const HVX_VectorPair v = Q6_W_vshuff_VVR(b, a, -4);
            j->y[(t * blocks + col) * 2] = Q6_V_lo_W(v);
            j->y[(t * blocks + col) * 2 + 1] = Q6_V_hi_W(v);
        }
    }
}

/* ---- Zero-padding DMA64 + 8x HVX128 NVFP4 MoE (m_e <= 4) ----
 * A compact tile holds 32 output columns by 64 K. Quant vector (g, i) packs
 * K pairs g*8 + i*2 + {0, 1, 4, 5}; vlut16 widens each into 32 columns by
 * two consecutive K in binary16, the HMX weight layout. Every decoded
 * weight E2M1 x UE4M3 is exact in binary16 and every product with a
 * binary16 activation is exact in FP32. vdmpy reduces each K pair into the
 * column's FP32 lane, so only the summation order differs from scalar
 * FP32, and no row is ever padded. */
/* UE4M3 codes in halfword lanes to their exact bf16 bits, with the same
 * code 127 and subnormal semantics as nvfp4_scale_f16. Every value has at
 * most four significant bits, so FP32 is just the bf16 bits shifted up. */
static inline HVX_Vector moe_hvx_scale_bf16(HVX_Vector raw) {
    const HVX_Vector code = Q6_V_vand_VV(raw, Q6_Vh_vsplat_R(127));
    const HVX_Vector normal = Q6_Vh_vadd_VhVh(Q6_Vh_vasl_VhR(code, 4), Q6_Vh_vsplat_R(120 << 7));
    // m * 2^-9: binary16 of m, rebased from bias 15 to 127 and shifted by -9.
    const HVX_Vector subnormal = Q6_Vh_vadd_VhVh(Q6_Vuh_vlsr_VuhR(Q6_Vhf_equals_Vh(code), 3),
                                                 Q6_Vh_vsplat_R(103 << 7));
    const HVX_VectorPred small = Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(8), code);
    const HVX_VectorPred zero = Q6_Q_or_QQ(Q6_Q_vcmp_eq_VhVh(raw, Q6_Vh_vsplat_R(127)),
                                           Q6_Q_vcmp_eq_VhVh(code, Q6_V_vzero()));
    return Q6_V_vmux_QVV(zero, Q6_V_vzero(), Q6_V_vmux_QVV(small, subnormal, normal));
}

/* qf32 scales of groups 2h and 2h + 1, one FP32 lane per column. bf16
 * avoids the multiply: its halves gain a zero low half, then a qf32 add.
 * A qf32 product with a zero operand is not reliably zero, so tiles with a
 * zero scale (UE4M3 code 0 or 127) also get lane masks for the products. */
static inline __attribute__((always_inline)) void moe_hvx_scales(HVX_Vector raw_scales, uint32_t h, const bool bf16,
                                                                 const bool masked, HVX_Vector sc[2], HVX_Vector nz[2]) {
    const HVX_Vector raw = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(Q6_V_vror_VR(raw_scales, h * 64)));
    const HVX_Vector zero = Q6_V_vzero();
    // Both forms are zero exactly for zero scales and positive otherwise.
    const HVX_Vector halves = bf16 ? moe_hvx_scale_bf16(raw) : nvfp4_scale_f16(raw);
    if (masked) {
        const HVX_Vector live = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuhVuh(halves, zero), Q6_V_vsplat_R(-1), zero);
        const HVX_VectorPair masks = Q6_W_vshuff_VVR(live, live, -2);
        nz[0] = Q6_V_lo_W(masks);
        nz[1] = Q6_V_hi_W(masks);
    }
    if (bf16) {
        const HVX_VectorPair w = Q6_W_vshuff_VVR(halves, zero, -2);
        sc[0] = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(w), zero);
        sc[1] = Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(w), zero);
    } else {
        // Interleave both groups so the widening multiply deinterleaves them.
        const HVX_VectorPair w = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(halves), Q6_Vh_vsplat_R(0x3c00));
        sc[0] = Q6_V_lo_W(w);
        sc[1] = Q6_V_hi_W(w);
    }
}

/* True when any tile of the strips holds a zero scale (code 0 or 127). */
static bool moe_hvx_zero_scales(const HVX_Vector *w0, const HVX_Vector *w1, uint32_t blocks) {
    const HVX_Vector zero = Q6_V_vzero(), low = Q6_Vb_vsplat_R(127);
    HVX_Vector any = zero;
    for (uint32_t b = 0; b < blocks; ++b) {
        #pragma unroll
        for (uint32_t t = 0; t < 2; ++t) {
            const HVX_Vector raw = (t ? w1 : w0)[b * MOE_HVX_TILE_VECS + 8];
            const HVX_VectorPred q = Q6_Q_or_QQ(Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(raw, low), zero),
                                                Q6_Q_vcmp_eq_VbVb(raw, low));
            any = Q6_V_vor_VV(any, Q6_V_vmux_QVV(q, low, zero));
        }
    }
    // Scalar reloads from a stack copy, not a vector-to-scalar stall per word.
    union { HVX_Vector v; uint64_t d[16]; } u __attribute__((aligned(128)));
    u.v = any;
    uint64_t acc = 0;
    for (unsigned i = 0; i < 16; ++i) acc |= u.d[i];
    return acc != 0;
}

/* Unscaled E2M1 values for K pairs +0, +1, +4, +5 of quant vector q. */
static inline void moe_hvx_decode(HVX_Vector q, HVX_Vector table, HVX_Vector mask, HVX_Vector w[4]) {
    const HVX_VectorPair lo = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(q, mask), table, 0);
    const HVX_VectorPair hi = Q6_Wh_vlut16_VbVhR(Q6_Vub_vlsr_VubR(q, 4), table, 0);
    w[0] = Q6_V_lo_W(lo);
    w[1] = Q6_V_hi_W(lo);
    w[2] = Q6_V_lo_W(hi);
    w[3] = Q6_V_hi_W(hi);
}

/* Sum of both K lanes of one widening product. */
static inline HVX_Vector moe_hvx_mac(HVX_Vector w, HVX_Vector x) {
    const HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(w, x);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m), Q6_V_hi_W(m));
}

/* Pair p of row r, hi plus optional binary16 residual. */
static inline HVX_Vector moe_hvx_mac_x(HVX_Vector w, const HVX_Vector *restrict x, uint32_t p, const bool split) {
    HVX_Vector t = moe_hvx_mac(w, x[p]);
    if (split) t = Q6_Vqf32_vadd_Vqf32Vqf32(t, moe_hvx_mac(w, x[p + 1]));
    return t;
}

/* One 16-K group (quant vectors 2g, 2g + 1) of S strips for every row,
 * reduced pairwise and scaled once into the accumulators. */
static inline __attribute__((always_inline)) void moe_hvx_group(
    const HVX_Vector *const *w, const uint32_t S, const HVX_Vector *restrict const *xr, uint32_t k0,
    uint32_t g, const uint32_t rows, const bool split, const bool masked, const HVX_Vector *sc,
    const HVX_Vector *nz, HVX_Vector table, HVX_Vector mask, HVX_Vector acc[][HEXRT_MOE_HVX_MAX_ROWS]) {
    const uint32_t step = split ? 2 : 1;
    HVX_Vector p[2][HEXRT_MOE_HVX_MAX_ROWS];
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        HVX_Vector a[2][4];
        #pragma unroll
        for (uint32_t t = 0; t < S; ++t) moe_hvx_decode(w[t][g * 2 + i], table, mask, a[t]);
        const uint32_t k = k0 + g * 8 + i * 2;
        #pragma unroll
        for (uint32_t r = 0; r < rows; ++r) {
            #pragma unroll
            for (uint32_t t = 0; t < S; ++t) {
                const HVX_Vector u = Q6_Vqf32_vadd_Vqf32Vqf32(moe_hvx_mac_x(a[t][0], xr[r], k * step, split),
                                                              moe_hvx_mac_x(a[t][1], xr[r], (k + 1) * step, split));
                const HVX_Vector v = Q6_Vqf32_vadd_Vqf32Vqf32(moe_hvx_mac_x(a[t][2], xr[r], (k + 4) * step, split),
                                                              moe_hvx_mac_x(a[t][3], xr[r], (k + 5) * step, split));
                const HVX_Vector uv = Q6_Vqf32_vadd_Vqf32Vqf32(u, v);
                p[t][r] = i ? Q6_Vqf32_vadd_Vqf32Vqf32(p[t][r], uv) : uv;
            }
        }
    }
    #pragma unroll
    for (uint32_t r = 0; r < rows; ++r) {
        #pragma unroll
        for (uint32_t t = 0; t < S; ++t)
        {
            HVX_Vector scaled = Q6_Vqf32_vmpy_Vqf32Vqf32(p[t][r], sc[t]);
            if (masked) scaled = Q6_V_vand_VV(scaled, nz[t]);
            acc[t][r] = Q6_Vqf32_vadd_Vqf32Vqf32(acc[t][r], scaled);
        }
    }
}

/* S (1 or 2) 32-column strips share every activation load. x[r][p * step]
 * is the splatted K pair p of row r; with split, x[r][p * 2 + 1] is the
 * binary16 residual of the same FP32 pair. Each E2M1 x binary16 product is
 * exact in qf32 and the widening multiply puts K and K + 1 of a column in
 * the same lane of its two halves. A 16-K group sums in qf32 and is then
 * scaled by its UE4M3 column scale, so only the summation order differs
 * from scalar FP32. v81 HVX has no IEEE float arithmetic: sf/hf intrinsics
 * such as vdmpy expand to qf32 multiplies, adds and conversions, so the
 * kernel stays in qf32 and converts once. Everything stays in the 32
 * vector registers: a spill is an L2 round trip. */
static inline __attribute__((always_inline)) void moe_hvx_dot(
    const HVX_Vector *w0, const HVX_Vector *w1, const uint32_t S, uint32_t blocks,
    const HVX_Vector *const *x, const uint32_t rows, const bool split, const bool masked,
    HVX_Vector *out0, HVX_Vector *out1) {
    const HVX_Vector table = *(const HVX_Vector *)nvfp4_values;
    const HVX_Vector mask = Q6_Vb_vsplat_R(15);
    const HVX_Vector *restrict xr[HEXRT_MOE_HVX_MAX_ROWS];
    HVX_Vector acc[2][HEXRT_MOE_HVX_MAX_ROWS];
    #pragma unroll
    for (uint32_t r = 0; r < rows; ++r) {
        xr[r] = x[r];
        acc[0][r] = acc[1][r] = Q6_V_vzero();
    }
    for (uint32_t b = 0; b < blocks; ++b, w0 += MOE_HVX_TILE_VECS, w1 += MOE_HVX_TILE_VECS) {
        const HVX_Vector *w[2] = {w0, w1};
        if (rows == 1 && !split) {
            // Small bodies: one basic block per tile gives the scheduler 64 multiplies.
            #pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
                HVX_Vector sc[2][2], nz[2][2], sa[2], sb[2], na[2], nb[2];
                #pragma unroll
                for (uint32_t t = 0; t < S; ++t) {
                    moe_hvx_scales(w[t][8], h, true, masked, sc[t], nz[t]);
                    sa[t] = sc[t][0];
                    sb[t] = sc[t][1];
                    na[t] = nz[t][0];
                    nb[t] = nz[t][1];
                }
                moe_hvx_group(w, S, xr, b * 32, 2 * h, rows, split, masked, sa, na, table, mask, acc);
                moe_hvx_group(w, S, xr, b * 32, 2 * h + 1, rows, split, masked, sb, nb, table, mask, acc);
            }
            continue;
        }
        #pragma clang loop unroll(disable)
        for (uint32_t h = 0; h < 2; ++h) {
            HVX_Vector sc[2][2], nz[2][2], sa[2], sb[2], na[2], nb[2];
            #pragma unroll
            for (uint32_t t = 0; t < S; ++t) {
                moe_hvx_scales(w[t][8], h, rows == 1, masked, sc[t], nz[t]);
                sa[t] = sc[t][0];
                sb[t] = sc[t][1];
                na[t] = nz[t][0];
                nb[t] = nz[t][1];
            }
            moe_hvx_group(w, S, xr, b * 32, 2 * h, rows, split, masked, sa, na, table, mask, acc);
            moe_hvx_group(w, S, xr, b * 32, 2 * h + 1, rows, split, masked, sb, nb, table, mask, acc);
        }
    }
    #pragma unroll
    for (uint32_t r = 0; r < rows; ++r) {
        out0[r] = Q6_Vsf_equals_Vqf32(acc[0][r]);
        if (S == 2) out1[r] = Q6_Vsf_equals_Vqf32(acc[1][r]);
    }
}

/* One noinline function per shape keeps register allocation independent. */
#define MOE_HVX_DOT_FN(R, SPLIT, MASKED, NAME)                                                 \
    static __attribute__((noinline, aligned(64))) void NAME(                                   \
        const HVX_Vector *w0, const HVX_Vector *w1, uint32_t blocks, const HVX_Vector *const *x, \
        HVX_Vector *acc0, HVX_Vector *acc1) {                                                  \
        if ((R) * ((SPLIT) ? 2 : 1) <= 2) {                                                    \
            moe_hvx_dot(w0, w1, 2, blocks, x, R, SPLIT, MASKED, acc0, acc1);                   \
        } else {                                                                               \
            moe_hvx_dot(w0, w0, 1, blocks, x, R, SPLIT, MASKED, acc0, acc0);                   \
            moe_hvx_dot(w1, w1, 1, blocks, x, R, SPLIT, MASKED, acc1, acc1);                   \
        }                                                                                      \
    }
#define MOE_HVX_DOT_FNS(SPLIT, MASKED, SUFFIX)                  \
    MOE_HVX_DOT_FN(1, SPLIT, MASKED, moe_hvx_dot_r1##SUFFIX)    \
    MOE_HVX_DOT_FN(2, SPLIT, MASKED, moe_hvx_dot_r2##SUFFIX)    \
    MOE_HVX_DOT_FN(3, SPLIT, MASKED, moe_hvx_dot_r3##SUFFIX)    \
    MOE_HVX_DOT_FN(4, SPLIT, MASKED, moe_hvx_dot_r4##SUFFIX)
MOE_HVX_DOT_FNS(false, false, )
MOE_HVX_DOT_FNS(true, false, s)
MOE_HVX_DOT_FNS(false, true, m)
MOE_HVX_DOT_FNS(true, true, sm)

typedef void (*moe_hvx_dot_fn)(const HVX_Vector *, const HVX_Vector *, uint32_t, const HVX_Vector *const *,
                               HVX_Vector *, HVX_Vector *);

/* Writes the FP32 dot products of strips w0 and w1 for every row. */
static inline void moe_hvx_dot2_rows(
    const HVX_Vector *w0, const HVX_Vector *w1, uint32_t blocks, const HVX_Vector *const *x,
    uint32_t rows, bool split, HVX_Vector *acc0, HVX_Vector *acc1) {
    static const moe_hvx_dot_fn fns[2][2][HEXRT_MOE_HVX_MAX_ROWS] = {
        {{moe_hvx_dot_r1, moe_hvx_dot_r2, moe_hvx_dot_r3, moe_hvx_dot_r4},
         {moe_hvx_dot_r1s, moe_hvx_dot_r2s, moe_hvx_dot_r3s, moe_hvx_dot_r4s}},
        {{moe_hvx_dot_r1m, moe_hvx_dot_r2m, moe_hvx_dot_r3m, moe_hvx_dot_r4m},
         {moe_hvx_dot_r1sm, moe_hvx_dot_r2sm, moe_hvx_dot_r3sm, moe_hvx_dot_r4sm}},
    };
    fns[moe_hvx_zero_scales(w0, w1, blocks)][split][rows - 1](w0, w1, blocks, x, acc0, acc1);
}

/* Exact E2M1 coefficients doubled to signed halfwords for vdmpy. */
static const int16_t nvfp4_i16[64] __attribute__((aligned(128))) = {
     0, 0,  1, 0,  2, 0,  3, 0,  4, 0,  6, 0,  8, 0,  12, 0,
     0, 0, -1, 0, -2, 0, -3, 0, -4, 0, -6, 0, -8, 0, -12, 0,
};

/* Share a binary point over 16 binary16 activations. The largest mantissa
 * uses 15 magnitude bits; round smaller exponents to the same point. */
static void moe_hvx_pack_i16(moe_hvx_i16_group_t *dst, const uint16_t *src) {
    uint32_t exponent = 1;
    for (unsigned k = 0; k < 16; ++k) {
        const uint32_t e = (src[k] >> 10) & 31;
        if (e > exponent) exponent = e;
    }
    // Fold the coefficient LUT's factor of two into the activation scale.
    dst->scale = Q6_V_vsplat_R((exponent + 97) << 23);
    for (unsigned pair = 0; pair < 8; ++pair) {
        uint32_t packed = 0;
        #pragma unroll
        for (unsigned p = 0; p < 2; ++p) {
            const uint32_t h = src[2 * pair + p], e = (h >> 10) & 31;
            const uint32_t shift = exponent - (e ? e : 1);
            const uint32_t m = ((h & 1023) | (e ? 1024 : 0)) << 4;
            const uint32_t rounded = ((2 * m >> shift) + 1) >> 1;
            const uint32_t q = h & 0x8000 ? -rounded : rounded;
            packed |= (q & 65535) << (16 * p);
        }
        dst->pairs[pair] = Q6_V_vsplat_R(packed);
    }
}

static inline HVX_Vector moe_hvx_i16_mac(HVX_Vector sum, HVX_Vector raw, HVX_Vector lut,
                                        HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3) {
    // With :nomatch, the low-nibble lookup ignores the high nibble.
    const HVX_VectorPair lo = Q6_Wh_vlut16_VbVhR_nomatch(raw, lut, 0);
    const HVX_VectorPair hi = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vub_vlsr_VubR(raw, 4), lut, 0);
    sum = Q6_Vw_vdmpyacc_VwVhVh_sat(sum, Q6_V_lo_W(lo), x0);
    sum = Q6_Vw_vdmpyacc_VwVhVh_sat(sum, Q6_V_hi_W(lo), x1);
    sum = Q6_Vw_vdmpyacc_VwVhVh_sat(sum, Q6_V_lo_W(hi), x2);
    return Q6_Vw_vdmpyacc_VwVhVh_sat(sum, Q6_V_hi_W(hi), x3);
}

static inline HVX_Vector moe_hvx_i16_accumulate(HVX_Vector acc, HVX_Vector sum,
                                               HVX_Vector s, HVX_Vector xscale) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector scaled = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sum), s);
    const HVX_Vector p = Q6_Vqf32_vmpy_VsfVsf(scaled, xscale);
    // The qf32 multiply can leave a residue on zero operands.
    const HVX_VectorPred inactive = Q6_Q_or_QQ(Q6_Q_vcmp_eq_VwVw(s, zero), Q6_Q_vcmp_eq_VwVw(sum, zero));
    return Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vmux_QVV(inactive, zero, p));
}

static __attribute__((noinline, aligned(64))) void moe_hvx_dot_i16(
    const HVX_Vector *w0, const HVX_Vector *w1, uint32_t blocks,
    const moe_hvx_i16_group_t *x, HVX_Vector *out0, HVX_Vector *out1) {
    const HVX_Vector lut = *(const HVX_Vector *)nvfp4_i16;
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector a0 = zero, a1 = zero;
    for (uint32_t b = 0; b < blocks; ++b, w0 += MOE_HVX_TILE_VECS, w1 += MOE_HVX_TILE_VECS) {
        // Put the two 32-byte strips for each K16 group next to each other.
        const HVX_VectorPair raw = Q6_W_vshuff_VVR(w1[8], w0[8], 96);
        HVX_Vector scales = Q6_V_lo_W(raw), next_scales = Q6_V_hi_W(raw);
        #pragma clang loop unroll(disable)
        for (unsigned g = 0; g < 4; ++g, ++x) {
            HVX_Vector sum0 = zero, sum1 = zero;
            #pragma unroll
            for (unsigned q = 0; q < 2; ++q) {
                const HVX_Vector x0 = x->pairs[2 * q], x1 = x->pairs[2 * q + 1];
                const HVX_Vector x2 = x->pairs[2 * q + 4], x3 = x->pairs[2 * q + 5];
                sum0 = moe_hvx_i16_mac(sum0, w0[2 * g + q], lut, x0, x1, x2, x3);
                sum1 = moe_hvx_i16_mac(sum1, w1[2 * g + q], lut, x0, x1, x2, x3);
            }
            const HVX_Vector codes = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(scales));
            const HVX_VectorPair s = Q6_W_vshuff_VVR(moe_hvx_scale_bf16(codes), zero, -2);
            a0 = moe_hvx_i16_accumulate(a0, sum0, Q6_V_lo_W(s), x->scale);
            a1 = moe_hvx_i16_accumulate(a1, sum1, Q6_V_hi_W(s), x->scale);
            // Advance by one group of 64 scale bytes across the register pair.
            scales = Q6_V_valign_VVR(next_scales, scales, 64);
            next_scales = Q6_V_vror_VR(next_scales, 64);
        }
    }
    *out0 = Q6_Vsf_equals_Vqf32(a0);
    *out1 = Q6_Vsf_equals_Vqf32(a1);
}

/* Binary16 of FP32 lanes in natural order: word p holds lanes 2p, 2p+1. */
static inline HVX_Vector moe_hvx_hf_pairs(HVX_Vector v) {
    const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -4);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_equals_Vsf(Q6_V_hi_W(d)),
                                                Q6_Vqf32_equals_Vsf(Q6_V_lo_W(d))));
}

static inline bool moe_hvx_wait(hexrt_dsp_ctx_t *ctx, atomic_uint *counter, uint32_t target) {
    while (atomic_load_explicit(counter, memory_order_acquire) < target) {
        if (atomic_load_explicit(&ctx->hvx_abort, memory_order_relaxed)) return false;
    }
    return true;
}

/* Item order per phase p = 0..U: Gate/Up of expert p, then Down of p-1. */
static inline void moe_hvx_item(const moe_hvx_job_t *j, uint32_t i, bool *gu, uint32_t *e, uint32_t *local) {
    const uint32_t g = j->gu_items, d = j->d_items;
    if (i < g) {
        *gu = true; *e = 0; *local = i;
        return;
    }
    const uint32_t k = i - g, p = 1 + k / (g + d), l = k % (g + d);
    if (p < j->n_experts && l < g) {
        *gu = true; *e = p; *local = l;
    } else {
        *gu = false; *e = p - 1; *local = p < j->n_experts ? l - g : l;
    }
}

static bool moe_hvx_gate_up(hexrt_dsp_ctx_t *ctx, const moe_hvx_job_t *j, uint32_t e, uint32_t s,
                            const HVX_Vector *slot) {
    const uint32_t rows = ctx->hvx_rows[e], first = ctx->hvx_first[e];
    const uint32_t blocks = j->embd / 64;
    const HVX_Vector *x[HEXRT_MOE_HVX_MAX_ROWS];
    HVX_Vector g[HEXRT_MOE_HVX_MAX_ROWS], u[HEXRT_MOE_HVX_MAX_ROWS];
    for (uint32_t r = 0; r < rows; ++r) {
        x[r] = j->xs + j->route_tokens[first + r] * (j->embd / 2);
        g[r] = u[r] = Q6_V_vzero();
    }
    const bool i16 = j->flags & HEXRT_MOE_HVX_I16;
    if (i16) {
        moe_hvx_dot_i16(slot, slot + blocks * MOE_HVX_TILE_VECS, blocks,
                        j->xi + j->route_tokens[first] * (j->embd / 16), g, u);
    } else {
        moe_hvx_dot2_rows(slot, slot + blocks * MOE_HVX_TILE_VECS, blocks, x, rows, false, g, u);
    }
    // Hidden buffer e % 3 was last read by Down of expert e - 3.
    if (e >= MOE_HVX_HIDDEN_BUFS &&
        !moe_hvx_wait(ctx, &ctx->hvx_d_done[e - MOE_HVX_HIDDEN_BUFS], j->d_items)) return false;
    HVX_Vector *hs = j->hs + (e % MOE_HVX_HIDDEN_BUFS) * j->hidden_rows * j->ff;
    const HVX_Vector scale = moe_splat_f32(ctx->hvx_gscale[e]);
    const HVX_Vector prescale = moe_splat_f32(MOE_HVX_HIDDEN_SCALE);
    const HVX_Vector hi_mask = Q6_V_vsplat_R(0xffffe000U);
    const bool split = j->flags & HEXRT_MOE_HVX_EXACT;
    // Scalar reloads from a stack copy avoid 32 vector-to-scalar stalls.
    union { HVX_Vector v[2]; uint32_t w[64]; uint16_t h[128]; } pk __attribute__((aligned(128)));
    for (uint32_t r = 0; r < rows; ++r) {
        const HVX_Vector h = Q6_Vsf_vmpy_VsfVsf(moe_situ_f32(g[r], u[r], scale), prescale);
        if (i16) {
            pk.v[0] = moe_hvx_hf_pairs(h);
            moe_hvx_i16_group_t *dst = j->hi + (e % MOE_HVX_HIDDEN_BUFS) * (j->ff / 16) + s * 2;
            moe_hvx_pack_i16(dst, pk.h);
            moe_hvx_pack_i16(dst + 1, pk.h + 16);
        } else if (split) {
            // Truncation leaves an 11-bit binary16 head and an exact FP32 tail.
            const HVX_Vector head = Q6_V_vand_VV(h, hi_mask);
            pk.v[0] = moe_hvx_hf_pairs(head);
            pk.v[1] = moe_hvx_hf_pairs(Q6_Vsf_vsub_VsfVsf(h, head));
            HVX_Vector *dst = hs + r * j->ff + s * 32;
            #pragma unroll
            for (uint32_t p = 0; p < 16; ++p) {
                dst[2 * p] = Q6_V_vsplat_R(pk.w[p]);
                dst[2 * p + 1] = Q6_V_vsplat_R(pk.w[32 + p]);
            }
        } else {
            // Round-to-nearest binary16 hidden, the HMX path's Down operand.
            pk.v[0] = moe_hvx_hf_pairs(h);
            HVX_Vector *dst = hs + r * j->ff + s * 16;
            #pragma unroll
            for (uint32_t p = 0; p < 16; ++p) dst[p] = Q6_V_vsplat_R(pk.w[p]);
        }
    }
    return true;
}

static inline HVX_Vector moe_hvx_i16_route(HVX_Vector dot, uint32_t scale) {
    const HVX_Vector zero = Q6_V_vzero();
    // Finite K16 contributions are multiples of 2^-38 or larger. A
    // subnormal dot is qf32 residue and must be zero before route scaling.
    const HVX_Vector exponent = Q6_Vuw_vlsr_VuwR(Q6_Vw_vasl_VwR(dot, 1), 24);
    const HVX_Vector scaled = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(dot, scale));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(exponent, zero), zero, scaled);
}

static void moe_hvx_down(hexrt_dsp_ctx_t *ctx, const moe_hvx_job_t *j, uint32_t e, uint32_t q,
                         const HVX_Vector *slot) {
    const uint32_t rows = ctx->hvx_rows[e], first = ctx->hvx_first[e];
    const uint32_t blocks = j->ff / 64, cols = j->embd / 32;
    const uint32_t strip0 = q * MOE_HVX_D_STRIPS;
    const uint32_t strips = j->d_strips - strip0 < MOE_HVX_D_STRIPS ? j->d_strips - strip0 : MOE_HVX_D_STRIPS;
    if (j->flags & HEXRT_MOE_HVX_I16) {
        const moe_hvx_i16_group_t *h = j->hi + (e % MOE_HVX_HIDDEN_BUFS) * (j->ff / 16);
        HVX_Vector *out = j->routed + first * cols + strip0;
        const float route_scale = ctx->hvx_route_scale[first];
        if (route_scale == 0.0f) {
            memset(out, 0, strips * sizeof(*out));
            return;
        }
        uint32_t scale;
        memcpy(&scale, &route_scale, sizeof(scale));
        for (uint32_t st = 0; st < strips; st += 2) {
            HVX_Vector a, b;
            const HVX_Vector *w = slot + st * blocks * MOE_HVX_TILE_VECS;
            moe_hvx_dot_i16(w, w + blocks * MOE_HVX_TILE_VECS, blocks, h, &a, &b);
            out[st] = moe_hvx_i16_route(a, scale);
            out[st + 1] = moe_hvx_i16_route(b, scale);
        }
        return;
    }
    const HVX_Vector *x[HEXRT_MOE_HVX_MAX_ROWS];
    const HVX_Vector *hs = j->hs + (e % MOE_HVX_HIDDEN_BUFS) * j->hidden_rows * j->ff;
    for (uint32_t r = 0; r < rows; ++r) x[r] = hs + r * j->ff;
    for (uint32_t st = 0; st < strips; st += 2) {
        HVX_Vector a[HEXRT_MOE_HVX_MAX_ROWS], b[HEXRT_MOE_HVX_MAX_ROWS];
        for (uint32_t r = 0; r < rows; ++r) a[r] = b[r] = Q6_V_vzero();
        const HVX_Vector *w0 = slot + st * blocks * MOE_HVX_TILE_VECS;
        moe_hvx_dot2_rows(w0, w0 + blocks * MOE_HVX_TILE_VECS, blocks, x, rows,
                          (j->flags & HEXRT_MOE_HVX_EXACT) != 0, a, b);
        for (uint32_t r = 0; r < rows; ++r) {
            const HVX_Vector scale = moe_splat_f32(ctx->hvx_route_scale[first + r]);
            HVX_Vector *out = j->routed + (first + r) * cols + strip0 + st;
            out[0] = Q6_Vsf_vmpy_VsfVsf(a[r], scale);
            out[1] = Q6_Vsf_vmpy_VsfVsf(b[r], scale);
        }
    }
}

static void moe_hvx_worker(hexrt_dsp_ctx_t *ctx, unsigned tid) {
    const moe_hvx_job_t *j = ctx->hvx;
    if (!moe_hvx_wait(ctx, &ctx->hvx_x_ready, 1)) return;
    // Splat every activation K pair once per command.
    const uint32_t pairs = j->m * j->embd / 2;
    const uint32_t *xw = (const uint32_t *)j->xraw;
    if (j->flags & HEXRT_MOE_HVX_I16) {
        const uint32_t groups = pairs / 8;
        for (uint32_t g = groups * tid / N_HVX_WORKERS; g < groups * (tid + 1) / N_HVX_WORKERS; ++g)
            moe_hvx_pack_i16(j->xi + g, (const uint16_t *)xw + 16 * g);
    } else {
        for (uint32_t p = pairs * tid / N_HVX_WORKERS; p < pairs * (tid + 1) / N_HVX_WORKERS; ++p)
            j->xs[p] = Q6_V_vsplat_R(xw[p]);
    }
    __asm__ volatile("barrier" ::: "memory");
    atomic_fetch_add_explicit(&ctx->hvx_sync, 1, memory_order_release);
    if (!moe_hvx_wait(ctx, &ctx->hvx_sync, N_HVX_WORKERS)) return;

    const bool compute = !(j->flags & HEXRT_MOE_HVX_DMA_ONLY);
    for (;;) {
        const uint32_t i = atomic_fetch_add_explicit(&ctx->hvx_claim, 1, memory_order_relaxed);
        if (i >= j->n_items) break;
        if (!moe_hvx_wait(ctx, &ctx->hvx_ready, i + 1)) return;
        bool gu;
        uint32_t e, local;
        moe_hvx_item(j, i, &gu, &e, &local);
        const HVX_Vector *slot = (const HVX_Vector *)(j->ring + (i % j->n_slots) * j->slot_bytes);
        if (gu) {
            if (compute && !moe_hvx_gate_up(ctx, j, e, local, slot)) return;
        } else {
            if (!moe_hvx_wait(ctx, &ctx->hvx_gu_done[e], j->gu_items)) return;
            if (compute) moe_hvx_down(ctx, j, e, local, slot);
        }
        __asm__ volatile("barrier" ::: "memory");
        atomic_fetch_add_explicit(gu ? &ctx->hvx_gu_done[e] : &ctx->hvx_d_done[e], 1, memory_order_release);
        atomic_store_explicit(&ctx->hvx_slot_free[i % j->n_slots], i + j->n_slots, memory_order_release);
        atomic_fetch_add_explicit(&ctx->hvx_done, 1, memory_order_release);
    }
    if (!moe_hvx_wait(ctx, &ctx->hvx_done, j->n_items) || !compute) return;

    // Each output column block sums its routes in router slot order.
    const uint32_t cols = j->embd / 32;
    for (uint32_t t = 0; t < j->m; ++t) {
        const uint16_t *indices = j->indices + t * HEXRT_HMX_MOE_TOP_K;
        for (uint32_t col = cols * tid / N_HVX_WORKERS; col < cols * (tid + 1) / N_HVX_WORKERS; ++col) {
            HVX_Vector acc = Q6_V_vzero();
            for (uint32_t mask = j->masks[t]; mask; mask &= mask - 1)
                acc = Q6_Vsf_vadd_VsfVsf(acc, j->routed[indices[__builtin_ctz(mask)] * cols + col]);
            j->y[t * cols + col] = acc;
        }
    }
}

/* One job owns a contiguous range of row quads. Each digit vector covers
 * four rows by 32 channels, with the four row bytes adjacent in memory. */
static inline HVX_VectorPair w4_duplicate_halves(HVX_Vector v) {
    return Q6_W_vshuff_VVR(v, v, -2);
}

static void w4_reduce(const w4_reduce_job_t *j, uint32_t tid) {
    const uint32_t quads = 16 / N_HVX_WORKERS;
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    for (uint32_t q = tid * quads; q < (tid + 1) * quads; ++q) {
        /* Broadcast the four row scales across all 8 channels of each vector. */
        typedef uint32_t u32_quad_t __attribute__((vector_size(16)));
        union { HVX_Vector v; u32_quad_t quad[8]; } scales;
        u32_quad_t bits;
        memcpy(&bits, j->a_scale + 4 * q, sizeof(bits));
        for (uint32_t i = 0; i < 8; ++i) scales.quad[i] = bits;
        HVX_Vector sum[2][4];
        for (uint32_t h = 0; h < 2; ++h)
            for (uint32_t i = 0; i < 4; ++i)
                sum[h][i] = j->first ? Q6_V_vzero() : j->out[64 * h + 4 * q + i];
        for (uint32_t g = 0; g < j->groups; ++g) {
            const HVX_VectorPair ws = w4_duplicate_halves(j->scale[g]);
            const HVX_VectorPair zp = w4_duplicate_halves(j->zp[g]);
            for (uint32_t h = 0; h < 2; ++h) {
                const HVX_Vector *p = j->digits + 64 * g + 32 * h + q;
                const HVX_VectorPair raw = Q6_W_vshuff_VVR(p[16], p[0], -1);
                const HVX_VectorPair s4 = w4_duplicate_halves(h ? Q6_V_hi_W(ws) : Q6_V_lo_W(ws));
                const HVX_VectorPair z4 = w4_duplicate_halves(h ? Q6_V_hi_W(zp) : Q6_V_lo_W(zp));
                for (uint32_t part = 0; part < 2; ++part) {
                    const HVX_Vector centered = Q6_Vh_vsub_VhVh(
                        part ? Q6_V_hi_W(raw) : Q6_V_lo_W(raw),
                        part ? Q6_V_hi_W(z4) : Q6_V_lo_W(z4));
                    const HVX_VectorPair dot = Q6_Ww_vunpack_Vh(centered);
                    const HVX_VectorPair weight = Q6_Wsf_vmpy_VhfVhf(
                        Q6_Vh_vshuff_Vh(part ? Q6_V_hi_W(s4) : Q6_V_lo_W(s4)), one);
                    const HVX_Vector lo = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(dot)), Q6_V_lo_W(weight));
                    const HVX_Vector hi = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(dot)), Q6_V_hi_W(weight));
                    sum[h][2 * part] = Q6_Vsf_vadd_VsfVsf(sum[h][2 * part], Q6_Vsf_vmpy_VsfVsf(lo, scales.v));
                    sum[h][2 * part + 1] = Q6_Vsf_vadd_VsfVsf(sum[h][2 * part + 1], Q6_Vsf_vmpy_VsfVsf(hi, scales.v));
                }
            }
        }
        for (uint32_t h = 0; h < 2; ++h)
            for (uint32_t i = 0; i < 4; ++i)
                j->out[64 * h + 4 * q + i] = sum[h][i];
    }
}

static void q8_hvx_dot(const q8_job_t *job, uint32_t tid);
static void q8_hvx_prepare(const q8_job_t *job, uint32_t tid);
static void q8_hvx_reduce(const q8_job_t *job, uint32_t tid);
static void q8_hvx_common(const q8_job_t *job, uint32_t tid);

static void run_worker_job(hexrt_dsp_ctx_t *ctx, int tid) {
    if (ctx->job_kind == HVX_MOE_GEMV) {
        moe_hvx_worker(ctx, tid);
    } else if (ctx->job_kind == HVX_UNPACK_VQ2D32_F16) {
        const uint32_t first = ctx->nvfp4_tiles * tid / N_HVX_WORKERS;
        const uint32_t end = ctx->nvfp4_tiles * (tid + 1) / N_HVX_WORKERS;
        unpack_vq2d32_f16_tiles((const HVX_Vector *)(ctx->nvfp4_src + first * HEXRT_VQ2D32_F16_GROUP_BYTES),
                                 (HVX_Vector *)(ctx->nvfp4_dst + first * HEXRT_VQ2D32_F16_GROUP_TILES * HMX_TILE_BYTES),
                                 end - first, ctx->vq2d32_tables);
    } else if (ctx->job_kind == HVX_UNPACK_Q4_F16) {
        const uint32_t first = ctx->nvfp4_tiles * tid / N_HVX_WORKERS;
        const uint32_t end = ctx->nvfp4_tiles * (tid + 1) / N_HVX_WORKERS;
        unpack_q4_f16_tiles(ctx->nvfp4_src + first * HEXRT_Q4_F16_TILE_BYTES,
                            ctx->nvfp4_dst + first * HMX_TILE_BYTES, end - first);
    } else if (ctx->job_kind == HVX_UNPACK_Q8_F16) {
        const uint32_t first = ctx->nvfp4_tiles * tid / N_HVX_WORKERS;
        const uint32_t end = ctx->nvfp4_tiles * (tid + 1) / N_HVX_WORKERS;
        unpack_q8_f16_tiles(ctx->nvfp4_src + first * HEXRT_Q8_F16_TILE_BYTES,
                            ctx->nvfp4_dst + first * HMX_TILE_BYTES, end - first);
    } else if (ctx->job_kind == HVX_UNPACK_NVFP4) {
        const uint32_t first = ctx->nvfp4_tiles * tid / N_HVX_WORKERS;
        const uint32_t end = ctx->nvfp4_tiles * (tid + 1) / N_HVX_WORKERS;
        unpack_nvfp4_tiles(ctx->nvfp4_src + first * HEXRT_NVFP4_TILE_BYTES,
                          ctx->nvfp4_dst + first * NVFP4_EXPANDED_TILE_BYTES, end - first);
    } else if (ctx->job_kind == HVX_NVFP4_FP8_UNPACK) {
        const uint32_t first = ctx->nvfp4_tiles * tid / N_HVX_WORKERS;
        const uint32_t end = ctx->nvfp4_tiles * (tid + 1) / N_HVX_WORKERS;
        unpack_nvfp4_fp8_tiles((const HVX_Vector *)ctx->nvfp4_src + first * 9,
                               (HVX_Vector *)ctx->nvfp4_dst + first * 16, end - first);
    } else if (ctx->job_kind == HVX_NVFP4_FP8_SPLIT_A) {
        nvfp4_fp8_split_a(ctx->fp8, tid);
    } else if (ctx->job_kind == HVX_NVFP4_FP8_REDUCE) {
        nvfp4_fp8_reduce(ctx->fp8, tid);
    } else if (ctx->job_kind == HVX_FLASH_SOFTMAX) {
        flash_softmax_worker(ctx->flash_sm, tid);
    } else if (ctx->job_kind == HVX_MOE_PACK) {
        moe_pack(ctx->moe, tid);
    } else if (ctx->job_kind == HVX_MOE_SITU) {
        moe_activate(ctx->moe, tid);
    } else if (ctx->job_kind == HVX_MOE_SCATTER) {
        moe_scatter(ctx->moe, tid);
    } else if (ctx->job_kind == HVX_MOE_REDUCE) {
        moe_reduce(ctx->moe, tid);
    } else if (ctx->job_kind == HVX_W4_REDUCE) {
        w4_reduce(ctx->w4_reduce, tid);
    } else if (ctx->job_kind == HVX_Q8_DOT) {
        q8_hvx_dot(ctx->q8, tid);
    } else if (ctx->job_kind == HVX_Q8_PREPARE) {
        q8_hvx_prepare(ctx->q8, tid);
    } else if (ctx->job_kind == HVX_Q8_REDUCE) {
        q8_hvx_reduce(ctx->q8, tid);
    } else if (ctx->job_kind == HVX_Q8_COMMON) {
        q8_hvx_common(ctx->q8, tid);
    } else if (ctx->job_kind == HVX_ADD_I32) {
        int n = ctx->n_add;
        int chunk = (n / N_HVX_WORKERS) & ~31;
        int i0 = tid * chunk;
        int i1 = (tid == N_HVX_WORKERS - 1) ? n : i0 + chunk;
        int i = i0;
        int i_vec = i0 + ((i1 - i0) & ~31);
        for (; i < i_vec; i += 32) {
            HVX_Vector va = *(const HVX_Vector *)(ctx->a + i);
            HVX_Vector vb = *(const HVX_Vector *)(ctx->b + i);
            *(HVX_Vector *)(ctx->c + i) = Q6_Vw_vadd_VwVw(va, vb);
        }
        for (; i < i1; i++) {
            ctx->c[i] = ctx->a[i] + ctx->b[i];
        }
    } else {
        uint32 N = ctx->n_rows;
        uint32 K = ctx->k_cols;
        uint32 chunk = (N / N_HVX_WORKERS) & ~3U;
        uint32 r0 = (uint32)tid * chunk;
        uint32 r1 = (tid == N_HVX_WORKERS - 1) ? N : r0 + chunk;

        if (((K | (uintptr_t)ctx->w | (uintptr_t)ctx->x) & 127U) == 0) {
            uint32 r = r0;
            /* Load x once for four rows and prefetch DDR weights through L2. */
            for (; r + 4 <= r1; r += 4) {
                const int8 *w0 = ctx->w + (size_t)(r + 0) * K;
                const int8 *w1 = ctx->w + (size_t)(r + 1) * K;
                const int8 *w2 = ctx->w + (size_t)(r + 2) * K;
                const int8 *w3 = ctx->w + (size_t)(r + 3) * K;
                if (!ctx->weights_in_vtcm && r + 8 <= r1 && K <= UINT16_MAX) {
                    l2fetch_row(ctx->w + (size_t)(r + 4) * K, K, 4, K);
                }
                HVX_Vector a0 = Q6_V_vzero();
                HVX_Vector a1 = Q6_V_vzero();
                HVX_Vector a2 = Q6_V_vzero();
                HVX_Vector a3 = Q6_V_vzero();
                for (uint32 k = 0; k < K; k += 128) {
                    HVX_Vector vx = *(const HVX_Vector *)(ctx->x + k);
                    a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, *(const HVX_Vector *)(w0 + k), vx);
                    a1 = Q6_Vw_vrmpyacc_VwVbVb(a1, *(const HVX_Vector *)(w1 + k), vx);
                    a2 = Q6_Vw_vrmpyacc_VwVbVb(a2, *(const HVX_Vector *)(w2 + k), vx);
                    a3 = Q6_Vw_vrmpyacc_VwVbVb(a3, *(const HVX_Vector *)(w3 + k), vx);
                }
                ctx->y[r + 0] = hvx_hsum_i32(a0);
                ctx->y[r + 1] = hvx_hsum_i32(a1);
                ctx->y[r + 2] = hvx_hsum_i32(a2);
                ctx->y[r + 3] = hvx_hsum_i32(a3);
            }
            for (; r < r1; r++) {
                const int8 *wr = ctx->w + (size_t)r * K;
                HVX_Vector acc = Q6_V_vzero();
                for (uint32 k = 0; k < K; k += 128) {
                    acc = Q6_Vw_vrmpyacc_VwVbVb(acc, *(const HVX_Vector *)(wr + k), *(const HVX_Vector *)(ctx->x + k));
                }
                ctx->y[r] = hvx_hsum_i32(acc);
            }
        } else {
            for (uint32 r = r0; r < r1; r++) {
                const int8 *wr = ctx->w + (size_t)r * K;
                uint32_t sum = 0;
                for (uint32 k = 0; k < K; k++) sum += (int32)wr[k] * (int32)ctx->x[k];
                ctx->y[r] = sum;
            }
        }
    }
}

static void hvx_worker_entry(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    hexrt_dsp_ctx_t *ctx = wa->ctx;
    int tid = wa->tid;

    int locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
    if (!locked) atomic_store_explicit(&ctx->worker_lock_failed, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->workers_ready, 1, memory_order_release);
    if (!locked) return;
    unsigned int seen = 0;
    while (!atomic_load_explicit(&ctx->stop, memory_order_acquire)) {
        unsigned int cur = atomic_load_explicit(&ctx->epoch, memory_order_acquire);
        if (cur == seen) {
            continue;
        }
        seen = cur;
        run_worker_job(ctx, tid);
        atomic_fetch_add_explicit(&ctx->done_count, 1, memory_order_release);
    }
    qurt_hvx_unlock();
}

static int vote_turbo_power(void *client_ctx, int enable) {
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = enable ? FALSE : TRUE;
    if (enable) {
        req.dcvs_v3.set_bus_params = TRUE;
        req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
        req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
        req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
        req.dcvs_v3.set_core_params = TRUE;
        req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
        req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
        req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
        req.dcvs_v3.set_sleep_disable = TRUE;
        req.dcvs_v3.sleep_disable = HAP_DCVS_LPM_LEVEL1;
    }
    return HAP_power_set(client_ctx, &req);
}

static int vote_hvx_power(void *client_ctx, bool enable) {
    HAP_power_request_t req = { .type = HAP_power_set_HVX, .hvx.power_up = enable };
    return HAP_power_set(client_ctx, &req);
}

static void stop_hvx_workers(hexrt_dsp_ctx_t *ctx) {
    atomic_store_explicit(&ctx->stop, 1, memory_order_release);
    for (unsigned int i = 0; i < ctx->n_hvx_workers; i++) {
        int status;
        qurt_thread_join(ctx->threads[i], &status);
    }
    ctx->n_hvx_workers = 0;
    for (int i = 0; i < N_HVX_WORKERS; i++) {
        free(ctx->stacks[i]);
        ctx->stacks[i] = NULL;
    }
    vote_hvx_power(ctx, false);
}

/* HMX-only sessions don't need the HVX locks or polling workers. */
static int start_hvx_workers(hexrt_dsp_ctx_t *ctx) {
    if (ctx->n_hvx_workers) return AEE_SUCCESS;
    for (int i = 0; i < N_HVX_WORKERS; i++) {
        ctx->stacks[i] = memalign(128, WORKER_STACK_SZ);
        if (!ctx->stacks[i]) {
            for (int j = 0; j < i; j++) {
                free(ctx->stacks[j]);
                ctx->stacks[j] = NULL;
            }
            return AEE_ENOMEMORY;
        }
    }

    int rc = vote_hvx_power(ctx, true);
    if (rc) {
        stop_hvx_workers(ctx);
        return rc;
    }
    atomic_store_explicit(&ctx->stop, 0, memory_order_release);
    atomic_store_explicit(&ctx->epoch, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->workers_ready, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->worker_lock_failed, 0, memory_order_relaxed);
    for (int i = 0; i < N_HVX_WORKERS; i++) {
        ctx->args[i].ctx = ctx;
        ctx->args[i].tid = i;
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, ctx->stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_SZ);
        qurt_thread_attr_set_priority(&attr, 64);
        if (qurt_thread_create(&ctx->threads[i], &attr, hvx_worker_entry, &ctx->args[i]) != QURT_EOK) {
            stop_hvx_workers(ctx);
            return AEE_EFAILED;
        }
        ctx->n_hvx_workers++;
    }
    while (atomic_load_explicit(&ctx->workers_ready, memory_order_acquire) < N_HVX_WORKERS) {
    }
    if (atomic_load_explicit(&ctx->worker_lock_failed, memory_order_relaxed)) {
        stop_hvx_workers(ctx);
        return AEE_EBUSY;
    }
    return AEE_SUCCESS;
}

int hexrt_dsp_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    if (!handle) return AEE_EBADPARM;
    // DMA descriptors inside the context need 128-byte alignment.
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)memalign(128, sizeof(*ctx));
    if (!ctx) return AEE_ENOMEMORY;
    memset(ctx, 0, sizeof(*ctx));

    atomic_init(&ctx->stop, 0);
    atomic_init(&ctx->epoch, 0);
    atomic_init(&ctx->done_count, 0);
    atomic_init(&ctx->workers_ready, 0);
    atomic_init(&ctx->worker_lock_failed, 0);
    qurt_mutex_init(&ctx->job_lock);
    ctx->power_rc = vote_turbo_power(ctx, 1);
    *handle = (remote_handle64)(uintptr_t)ctx;
    return AEE_SUCCESS;
}

int hexrt_dsp_close(remote_handle64 handle) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)handle;
    if (!ctx) return AEE_SUCCESS;
    if (ctx->n_hvx_workers) stop_hvx_workers(ctx);
    if (ctx->vtcm_id) HAP_compute_res_release(ctx->vtcm_id);
    if (ctx->hmx_vtcm_id) HAP_compute_res_release(ctx->hmx_vtcm_id);
    qurt_mutex_destroy(&ctx->job_lock);
    (void)vote_turbo_power(ctx, 0);
    free(ctx);
    return AEE_SUCCESS;
}

static void start_pool_job(hexrt_dsp_ctx_t *ctx) {
    atomic_store_explicit(&ctx->done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->epoch, 1, memory_order_release);
}

static void wait_pool_job(hexrt_dsp_ctx_t *ctx) {
    while (atomic_load_explicit(&ctx->done_count, memory_order_acquire) < N_HVX_WORKERS) {
    }
}

static void dispatch_pool(hexrt_dsp_ctx_t *ctx) {
    start_pool_job(ctx);
    wait_pool_job(ctx);
}

static void report_elapsed(uint64_t t0, uint64_t c0, uint64 *pcycles, uint64 *usec) {
    uint64_t c1 = HAP_perf_get_pcycles();
    uint64_t t1 = HAP_perf_get_time_us();
    if (pcycles) *pcycles = c1 - c0;
    if (usec) *usec = t1 - t0;
}

static bool acquire_weight_vtcm(hexrt_dsp_ctx_t *ctx) {
    /* Cache the mapping across requests and lease the physical VTCM per GEMV. */
    if (!ctx->vtcm_id) {
        compute_res_attr_t attr;
        if (HAP_compute_res_attr_init(&attr) != 0 ||
            HAP_compute_res_attr_set_cache_mode(&attr, 1) != 0 ||
            HAP_compute_res_attr_set_vtcm_param(&attr, 2 * MAX_WEIGHT_TILE_BYTES, 1) != 0) return false;
        unsigned int vtcm_id = HAP_compute_res_acquire(&attr, 0);
        if (!vtcm_id) return false;
        int8 *vtcm = HAP_compute_res_attr_get_vtcm_ptr(&attr);
        if (!vtcm || ((uintptr_t)vtcm & 127U) != 0) {
            HAP_compute_res_release(vtcm_id);
            return false;
        }
        ctx->vtcm = vtcm;
        ctx->vtcm_id = vtcm_id;
    }
    return HAP_compute_res_acquire_cached(ctx->vtcm_id, 0) == 0;
}

static bool gemv_dma64(hexrt_dsp_ctx_t *ctx, const int8 *w, int32 *y, uint32_t rows) {
    const uint32_t k = ctx->k_cols;
    if (k == 0 || ((k | (uintptr_t)w | (uintptr_t)ctx->x) & 127U) != 0) return false;

    /* Smaller tiles reduce the fill and drain cost for the 2 MiB workload. */
    const uint32_t tile_bytes = (rows * k <= SMALL_WEIGHT_MATRIX_BYTES)
        ? SMALL_WEIGHT_TILE_BYTES : MAX_WEIGHT_TILE_BYTES;
    const uint32_t tile_rows = tile_bytes / k / GEMV_ROWS_PER_GROUP * GEMV_ROWS_PER_GROUP;
    if (tile_rows == 0 || rows <= tile_rows) return false;

    uint32_t dma_status;
    __asm__ volatile("%0 = dmpoll" : "=r"(dma_status) :: "memory");
    if (dma_status != DMA64_IDLE || !acquire_weight_vtcm(ctx)) return false;

    int8 *vtcm = ctx->vtcm;
    volatile dma64_desc_t desc __attribute__((aligned(128)));
    uint32_t slot = 0;
    uint32_t first = 0;
    uint32_t count = tile_rows;
    dma64_start(&desc, vtcm, w, count * k);
    bool ok = dma64_finish(&desc);
    ctx->weights_in_vtcm = true;

    while (ok) {
        const uint32_t next = first + count;
        const uint32_t remaining = rows - next;
        const uint32_t next_count = remaining < tile_rows ? remaining : tile_rows;
        const uint32_t next_slot = slot ^ 1;
        if (next_count) {
            dma64_start(&desc, vtcm + next_slot * tile_bytes, w + (size_t)next * k, next_count * k);
        }

        ctx->w = vtcm + slot * tile_bytes;
        ctx->y = y + first;
        ctx->n_rows = count;
        dispatch_pool(ctx);
        if (!next_count) break;

        /* The workers have finished reading this slot. Wait for the other
         * slot to be ready before handing it to the pool. */
        ok = dma64_finish(&desc);
        slot = next_slot;
        first = next;
        count = next_count;
    }
    if (HAP_compute_res_release_cached(ctx->vtcm_id) != 0) {
        HAP_compute_res_release(ctx->vtcm_id);
        ctx->vtcm_id = 0;
        ctx->vtcm = NULL;
    }
    return ok;
}

AEEResult hexrt_dsp_hvx_add_i32(
    remote_handle64 handle,
    const int32 *a, int aLen,
    const int32 *b, int bLen,
    int32 *c, int cLen,
    uint64 *pcycles,
    uint64 *usec
) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)handle;
    if (!ctx) return AEE_EBADPARM;
    int n = aLen;
    if (bLen < n) n = bLen;
    if (cLen < n) n = cLen;
    qurt_mutex_lock(&ctx->job_lock);
    int rc = start_hvx_workers(ctx);
    if (rc != 0) {
        qurt_mutex_unlock(&ctx->job_lock);
        return rc;
    }
    ctx->job_kind = HVX_ADD_I32;
    ctx->a = a;
    ctx->b = b;
    ctx->c = c;
    ctx->n_add = n;
    uint64_t t0 = HAP_perf_get_time_us();
    uint64_t c0 = HAP_perf_get_pcycles();
    dispatch_pool(ctx);
    report_elapsed(t0, c0, pcycles, usec);
    qurt_mutex_unlock(&ctx->job_lock);
    return AEE_SUCCESS;
}

AEEResult hexrt_dsp_hvx_gemv_i8(
    remote_handle64 handle,
    const int8 *w, int wLen,
    const int8 *x, int xLen,
    int32 *y, int yLen,
    uint32 n_rows,
    uint32 k_cols,
    uint64 *pcycles,
    uint64 *usec
) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)handle;
    if (!ctx) return AEE_EBADPARM;
    if (wLen < 0 || xLen < 0 || yLen < 0 ||
        (uint64_t)n_rows * k_cols > (uint64_t)wLen || k_cols > (uint32)xLen || n_rows > (uint32)yLen) {
        return AEE_EBADPARM;
    }
    qurt_mutex_lock(&ctx->job_lock);
    int rc = start_hvx_workers(ctx);
    if (rc != 0) {
        qurt_mutex_unlock(&ctx->job_lock);
        return rc;
    }
    ctx->job_kind = HVX_GEMV_I8;
    ctx->x = x;
    ctx->k_cols = k_cols;
    uint64_t t0 = HAP_perf_get_time_us();
    uint64_t c0 = HAP_perf_get_pcycles();
    if (!gemv_dma64(ctx, w, y, n_rows)) {
        ctx->weights_in_vtcm = false;
        ctx->w = w;
        ctx->y = y;
        ctx->n_rows = n_rows;
        dispatch_pool(ctx);
    }
    report_elapsed(t0, c0, pcycles, usec);
    qurt_mutex_unlock(&ctx->job_lock);
    return AEE_SUCCESS;
}

#define HMX_VTCM_BYTES (8U * 1024 * 1024)
#define HMX_DMA_PANEL_ROWS 128U

static int acquire_hmx_vtcm(hexrt_dsp_ctx_t *ctx, uint32_t page) {
    if (ctx->hmx_vtcm_id && ctx->hmx_vtcm_size < page) {
        int rc = HAP_compute_res_release(ctx->hmx_vtcm_id);
        if (rc != 0) return rc;
        ctx->hmx_vtcm_id = 0;
    }
    if (!ctx->hmx_vtcm_id) {
        compute_res_attr_t attr;
        int rc = HAP_compute_res_attr_init(&attr);
        if (rc == 0) rc = HAP_compute_res_attr_set_serialize(&attr, 0);
        if (rc == 0) rc = HAP_compute_res_attr_set_cache_mode(&attr, 1);
        if (rc == 0) rc = HAP_compute_res_attr_set_vtcm_param_v2(&attr, page, page, page);
        if (rc == 0) rc = HAP_compute_res_attr_set_hmx_param(&attr, 1);
        if (rc != 0) return rc;
        unsigned int resource = HAP_compute_res_acquire(&attr, 1000000);
        if (!resource) return AEE_ENOMEMORY;
        void *vtcm = NULL;
        unsigned int usable = 0;
        rc = HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vtcm, &usable);
        if (rc != 0 || !vtcm || ((uintptr_t)vtcm & (HMX_TILE_BYTES - 1)) || usable < page) {
            HAP_compute_res_release(resource);
            return rc ? rc : AEE_ENOMEMORY;
        }
        ctx->hmx_vtcm_id = resource;
        ctx->hmx_vtcm_size = usable;
        ctx->hmx_vtcm = vtcm;
    }
    // Keep the virtual mapping with the handle and lease physical VTCM per RPC.
    return HAP_compute_res_acquire_cached(ctx->hmx_vtcm_id, 1000000);
}

static int vote_hmx_power(hexrt_dsp_ctx_t *ctx, bool enable) {
    HAP_power_request_t req = {
        .type = HAP_power_set_HMX_v2,
        .hmx_v2 = {
            .set_power = TRUE,
            .power_up = enable,
            .set_clock = enable,
            .min_corner = HAP_DCVS_EXP_VCORNER_MAX,
            .max_corner = HAP_DCVS_EXP_VCORNER_MAX,
            .target_corner = HAP_DCVS_EXP_VCORNER_MAX,
            .perf_mode = HAP_CLK_PERF_HIGH,
        },
    };
    return HAP_power_set(ctx, &req);
}

/* The activation and weight loads are one VLIW packet. Deep mode consumes
 * up to 32 consecutive K tiles through the inclusive 16-bit byte range. */
static inline void hmx_f16_dot(const void *a, const void *b, uint32_t range) {
    __asm__ volatile(
        "{ activation.hf = mxmem(%0, %2):deep\n"
        "  weight.hf = mxmem(%1, %2) }"
        :: "r"(a), "r"(b), "r"(range) : "memory");
}

__attribute__((always_inline))
static inline void hmx_f16_gemm_panel_strided(
    const uint8_t *a, const uint8_t *b, uint8_t *c, uint32_t m, uint32_t n, uint32_t k, uint32_t c_stride) {
    const uint32_t k_bytes = k * (HMX_TILE_BYTES / HMX_TILE_DIM);
    const uint32_t deep_bytes = 32 * HMX_TILE_BYTES;
    for (uint32_t row = 0; row < m; row += HMX_TILE_DIM, a += k_bytes, c += c_stride) {
        const uint8_t *weight = b;
        uint8_t *out = c;
        for (uint32_t col = 0; col < n; col += HMX_TILE_DIM, weight += k_bytes, out += HMX_TILE_BYTES) {
            uint32_t offset = 0;
            __asm__ volatile("mxclracc.hf");
            for (; k_bytes - offset > deep_bytes; offset += deep_bytes) {
                hmx_f16_dot(a + offset, weight + offset, deep_bytes - 1);
            }
            hmx_f16_dot(a + offset, weight + offset, k_bytes - offset - 1);
            __asm__ volatile("mxmem(%0, %1):after.hf = acc" :: "r"(out), "r"(0) : "memory");
        }
    }
    // Drain HMX stores before CPU or DMA reads the output tiles.
    __asm__ volatile("syncht" ::: "memory");
}

static void hmx_f16_gemm_panel(const uint8_t *a, const uint8_t *b, uint8_t *c,
                              uint32_t m, uint32_t n, uint32_t k) {
    hmx_f16_gemm_panel_strided(a, b, c, m, n, k, n * HMX_TILE_DIM * sizeof(uint16));
}

static bool hmx_f16_dma64(const uint8_t *a, const uint8_t *b, uint8_t *c, uint8_t *vtcm_a,
                          uint8_t *vtcm_b, uint8_t *vtcm_c, uint32_t m, uint32_t n, uint32_t k,
                          uint32_t panel_rows, uint32_t panel_cols) {
    uint32_t dma_status;
    __asm__ volatile("%0 = dmpoll" : "=r"(dma_status) :: "memory");
    if (dma_status != DMA64_IDLE) return false;

    const uint32_t a_stride = k * sizeof(uint16);
    const uint32_t c_stride = n * sizeof(uint16);
    const uint32_t a_panel_bytes = panel_rows * a_stride;
    const bool keep_a = panel_rows == m;
    volatile dma64_desc_t desc __attribute__((aligned(128)));

    for (uint32_t col = 0; col < n; col += panel_cols) {
        uint32_t cols = n - col < panel_cols ? n - col : panel_cols;
        uint32_t panel_c_stride = cols * sizeof(uint16);
        dma64_start(&desc, vtcm_b, b + (size_t)col * a_stride, k * panel_c_stride);
        if (!dma64_finish(&desc)) return false;
        if (!keep_a || col == 0) {
            dma64_start(&desc, vtcm_a, a, a_panel_bytes);
            if (!dma64_finish(&desc)) return false;
        }

        uint32_t slot = 0;
        for (uint32_t first = 0; first < m; first += panel_rows, slot ^= 1) {
            uint32_t count = m - first < panel_rows ? m - first : panel_rows;
            uint32_t next = first + count;
            if (next < m) {
                uint32_t next_count = m - next < panel_rows ? m - next : panel_rows;
                dma64_start(&desc, vtcm_a + (slot ^ 1) * a_panel_bytes,
                            a + (size_t)next * a_stride, next_count * a_stride);
            }
            hmx_f16_gemm_panel(vtcm_a + slot * a_panel_bytes, vtcm_b, vtcm_c, count, cols, k);
            if (next < m && !dma64_finish(&desc)) return false;

            // C's packed M tiles are separated by the full output stride.
            uint8_t *out = c + (size_t)first * c_stride + (size_t)col * HMX_TILE_DIM * sizeof(uint16);
            uint32_t rows_per_copy = cols == n ? count : HMX_TILE_DIM;
            for (uint32_t row = 0; row < count; row += rows_per_copy) {
                dma64_start(&desc, out + (size_t)row * c_stride,
                            vtcm_c + row * panel_c_stride, rows_per_copy * panel_c_stride);
                if (!dma64_finish(&desc)) return false;
            }
        }
    }
    return true;
}

typedef struct {
    uint32_t panel_rows;
    uint32_t panel_cols;
    uint32_t a_bytes;
    uint32_t b_bytes;
    uint32_t c_bytes;
    uint32_t vtcm_bytes;
} hmx_f16_plan_t;

static bool plan_hmx_f16(uint32_t m, uint32_t n, uint32_t k, bool use_dma64,
                         uint32_t vtcm_limit, hmx_f16_plan_t *plan) {
    uint32_t panel_rows = use_dma64 && m > HMX_DMA_PANEL_ROWS ? HMX_DMA_PANEL_ROWS : m;
    const uint64_t one_col_tile = HMX_TILE_DIM * sizeof(uint16);
    if (use_dma64 && panel_rows < m &&
        (2ULL * panel_rows * k + (uint64_t)(k + panel_rows) * n) * sizeof(uint16) +
            HMX_TILE_BYTES > vtcm_limit &&
        (uint64_t)m * k * sizeof(uint16) + (m + (uint64_t)k) * one_col_tile +
            HMX_TILE_BYTES <= vtcm_limit) {
        // Reuse all of A across B slabs when it fits with at least one N tile.
        panel_rows = m;
    }
    const uint32_t a_slots = panel_rows < m ? 2 : 1;
    const uint64_t a_bytes = (uint64_t)panel_rows * k * sizeof(uint16);
    const uint64_t fixed_bytes = a_slots * a_bytes + HMX_TILE_BYTES;
    if (fixed_bytes >= vtcm_limit) return false;
    uint32_t panel_cols = n;
    if (use_dma64) {
        uint32_t max_cols = (vtcm_limit - fixed_bytes) / ((k + (uint64_t)panel_rows) * sizeof(uint16));
        max_cols &= ~(HMX_TILE_DIM - 1);
        if (!max_cols) return false;
        if (panel_cols > max_cols) panel_cols = max_cols;
    }
    const uint64_t b_bytes = (uint64_t)k * panel_cols * sizeof(uint16);
    const uint64_t c_bytes = (uint64_t)panel_rows * panel_cols * sizeof(uint16);
    const uint64_t vtcm_bytes = a_slots * a_bytes + b_bytes + c_bytes + HMX_TILE_BYTES;
    if (vtcm_bytes > vtcm_limit) return false;
    plan->panel_rows = panel_rows;
    plan->panel_cols = panel_cols;
    plan->a_bytes = a_slots * a_bytes;
    plan->b_bytes = b_bytes;
    plan->c_bytes = c_bytes;
    plan->vtcm_bytes = vtcm_bytes;
    return true;
}

static int release_hmx_job(hexrt_dsp_ctx_t *ctx, bool powered, int rc) {
    const unsigned int resource = ctx->hmx_vtcm_id;
    if (powered) {
        const int power_rc = vote_hmx_power(ctx, false);
        if (rc == 0) rc = power_rc;
    }
    const int release_rc = HAP_compute_res_release_cached(resource);
    if (release_rc != 0) {
        if (HAP_compute_res_release(resource) == 0) ctx->hmx_vtcm_id = 0;
        if (rc == 0) rc = release_rc;
    }
    qurt_mutex_unlock(&ctx->job_lock);
    return rc;
}

static int lock_hmx_job(hexrt_dsp_ctx_t *ctx, uint32_t vtcm_bytes) {
    // Deep HMX reads need one VTCM page rather than a collection of mappings.
    uint32_t vtcm_page = 4096;
    while (vtcm_page < vtcm_bytes && vtcm_page < HMX_VTCM_BYTES / 2) vtcm_page *= 4;
    if (vtcm_page < vtcm_bytes) vtcm_page = HMX_VTCM_BYTES;

    qurt_mutex_lock(&ctx->job_lock);
    int rc = acquire_hmx_vtcm(ctx, vtcm_page);
    if (rc != 0) {
        qurt_mutex_unlock(&ctx->job_lock);
        return rc;
    }
    rc = vote_hmx_power(ctx, true);
    if (rc != 0) return release_hmx_job(ctx, false, rc);
    rc = HAP_compute_res_hmx_lock(ctx->hmx_vtcm_id);
    if (rc != 0) return release_hmx_job(ctx, true, rc);
    return AEE_SUCCESS;
}

static int unlock_hmx_job(hexrt_dsp_ctx_t *ctx, int rc) {
    const int unlock_rc = HAP_compute_res_hmx_unlock(ctx->hmx_vtcm_id);
    return release_hmx_job(ctx, true, rc ? rc : unlock_rc);
}

static void load_hmx_f16_bias(uint8_t *table, uint32_t scale) {
    volatile uint32_t *scale_bias = (uint32_t *)table;
    // Binary16 column scale in each low halfword, zero bias.
    // Scalar stores keep the compiler from emitting HVX on the RPC thread.
    for (uint32_t col = 0; col < HMX_TILE_DIM; ++col) {
        scale_bias[col] = scale;
        scale_bias[HMX_TILE_DIM + col] = 0;
    }
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(scale_bias) : "memory");
}

static void load_hmx_identity_bias(uint8_t *table) {
    load_hmx_f16_bias(table, 0x3c00);
}

AEEResult hexrt_dsp_hmx_gemm_f16(
    remote_handle64 handle,
    const uint16 *a, int aLen,
    const uint16 *b, int bLen,
    uint16 *c, int cLen,
    uint32 m, uint32 n, uint32 k, uint32 repeats, uint32 use_dma64,
    uint64 *pcycles, uint64 *qtimer_ticks
) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)handle;
    *pcycles = 0;
    *qtimer_ticks = 0;
    if (!ctx || !a || !b || !c || !m || !n || !k || !repeats || use_dma64 > 1 ||
        ((m | n | k) & (HMX_TILE_DIM - 1)) || aLen <= 0 || bLen <= 0 || cLen <= 0 ||
        (uint64_t)m * k != (uint32_t)aLen || (uint64_t)k * n != (uint32_t)bLen ||
        (uint64_t)m * n != (uint32_t)cLen) return AEE_EBADPARM;

    hmx_f16_plan_t plan;
    if (!plan_hmx_f16(m, n, k, use_dma64, HMX_VTCM_BYTES, &plan)) return AEE_EBADPARM;
    int rc = lock_hmx_job(ctx, plan.vtcm_bytes);
    if (rc != 0) return rc;

    uint8_t *vtcm_a = ctx->hmx_vtcm;
    uint8_t *vtcm_b = vtcm_a + plan.a_bytes;
    uint8_t *vtcm_c = vtcm_b + plan.b_bytes;
    if (!use_dma64) {
        memcpy(vtcm_a, a, plan.a_bytes);
        memcpy(vtcm_b, b, plan.b_bytes);
    }
    load_hmx_identity_bias(vtcm_c + plan.c_bytes);

    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    for (uint32_t i = 0; i < repeats; ++i) {
        if (use_dma64) {
            if (!hmx_f16_dma64((const uint8_t *)a, (const uint8_t *)b, (uint8_t *)c,
                               vtcm_a, vtcm_b, vtcm_c, m, n, k, plan.panel_rows, plan.panel_cols)) {
                rc = AEE_EFAILED;
                break;
            }
        } else {
            hmx_f16_gemm_panel(vtcm_a, vtcm_b, vtcm_c, m, n, k);
        }
    }
    *pcycles = HAP_perf_get_pcycles() - p0;
    *qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    if (!use_dma64) memcpy(c, vtcm_c, plan.c_bytes);
    return unlock_hmx_job(ctx, rc);
}

static bool fits_hmx_buffer(uint32_t offset, uint64_t elements, int buffer_elements) {
    return !(offset & (HMX_TILE_BYTES - 1)) && offset / sizeof(uint16) <= (uint32_t)buffer_elements &&
           elements <= (uint32_t)buffer_elements - offset / sizeof(uint16);
}

/* ---- Native W8A8 HMX GEMM: C[M,N] (int32) = A[M,K] (u8) x B[K,N] (s8) ----
 * M and N are multiples of 64, K of 32. Exact: the fixed-point accumulator is
 * read out as four byte planes through four bias banks (scale 2^-0/8/16/24,
 * zero bias, wrapping converts), so no rounding or saturation is applied.
 *   A: 64x32 u8 tiles in (m_tile, k_tile) order, byte r*32 + k.
 *   B: s8, for each 64-column pair and each k_tile, two 1024-byte 32x32 tiles
 *      (left, right), byte (k/4)*128 + c*4 + k%4.
 *   C: per 64x32 tile in (m_tile, n_tile) order, four 2048-byte planes;
 *      plane p holds byte p of the little-endian int32 at r*32 + c.
 * Signed activations use A = a + 128 and C - 128 * colsum(B) on the host. */
#define HMX_I8_A_TILE 2048U
#define HMX_I8_B_PAIR_TILE 2048U
#define HMX_I8_C_TILE (4U * 2048U)
#define HMX_I8_BUDGET (HMX_VTCM_BYTES - 4096U)
#define HMX_I8_TABLE_OFF HMX_I8_BUDGET
#define HMX_I8_PANEL_CAP 512U
#define HMX_DMA_MAX_CHAIN 16

static void hmx_i8_load_bias(uint8_t *table) {
    volatile uint32_t *w = (volatile uint32_t *)table;
    // Scalar stores keep HVX off the RPC thread (see load_hmx_identity_bias).
    for (uint32_t b = 0; b < 4; ++b) {
        for (uint32_t col = 0; col < HMX_TILE_DIM; ++col) {
            w[b * 64 + col] = (24U - 8U * b) << 10;
            w[b * 64 + 32 + col] = 0;
        }
    }
    for (uint32_t b = 0; b < 4; ++b) {
        const uint32_t rs = (uint32_t)(uintptr_t)(table + 256 * b) | b;
        __asm__ volatile("bias = mxmem2(%0)" :: "r"(rs) : "memory");
    }
    __asm__ volatile("syncht" ::: "memory");
}

/* Bank b retains for b < 3; bank 3 clears and swaps to the other accumulator. */
static inline void hmx_i8_store_acc(uint8_t *tile) {
    const uint32_t range = 0x3fU << 5;
    __asm__ volatile(
        "cvt.ub = acc(%0)\n\tmxmem(%4, %8):cm = cvt\n\t"
        "cvt.ub = acc(%1)\n\tmxmem(%5, %8):cm = cvt\n\t"
        "cvt.ub = acc(%2)\n\tmxmem(%6, %8):cm = cvt\n\t"
        "cvt.ub = acc(%3)\n\tmxmem(%7, %8):cm = cvt"
        :: "r"(0x8003U), "r"(0x9003U), "r"(0xA003U), "r"(0xB002U),
           "r"(tile), "r"(tile + 2048), "r"(tile + 4096), "r"(tile + 6144), "r"(range)
        : "memory");
}

static void hmx_i8_gemm_panel(const uint8_t *a, const uint8_t *b, uint8_t *c,
                              uint32_t rows, uint32_t cols, uint32_t k) {
    const uint32_t a_row_bytes = k * 64U;
    const uint32_t b_pair_bytes = k * 64U;
    const uint32_t c_row_bytes = (cols / HMX_TILE_DIM) * HMX_I8_C_TILE;
    const uint32_t k_tiles = k / HMX_TILE_DIM;
    for (uint32_t row = 0; row < rows; row += 64, a += a_row_bytes, c += c_row_bytes) {
        const uint8_t *w = b;
        uint8_t *out = c;
        for (uint32_t col = 0; col < cols; col += 64, w += b_pair_bytes, out += 2 * HMX_I8_C_TILE) {
            __asm__ volatile("mxclracc" ::: "memory");
            for (uint32_t kt = 0; kt < k_tiles; kt += 32) {
                const uint32_t n = k_tiles - kt < 32 ? k_tiles - kt : 32;
                const uint32_t range = n * HMX_I8_A_TILE - 1;
                __asm__ volatile(
                    "{ activation.ub = mxmem(%0, %1):deep:cm\n"
                    "  weight.b = mxmem(%2, %1):deep }"
                    :: "r"(a + kt * HMX_I8_A_TILE), "r"(range), "r"(w + kt * HMX_I8_B_PAIR_TILE)
                    : "memory");
            }
            hmx_i8_store_acc(out);
            hmx_i8_store_acc(out + HMX_I8_C_TILE);
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

typedef struct {
    dma64_desc_t d[HMX_DMA_MAX_CHAIN];
    uint32_t n;
} __attribute__((aligned(128))) hmx_dma_chain_t;

static bool hmx_dma_chain_wait(hmx_dma_chain_t *ch) {
    if (!ch->n) return true;
    uint32_t status;
    __asm__ volatile("%0 = dmwait" : "=r"(status) :: "memory");
    bool ok = status == DMA64_IDLE;
    for (uint32_t i = 0; i < ch->n; ++i) {
        ok = ok && (((volatile dma64_desc_t *)&ch->d[i])->control & DMA64_DONE);
    }
    ch->n = 0;
    return ok;
}

/* Append a linear transfer to the running chain (dmlink) or start one. */
static bool hmx_dma_chain_add_rows(hmx_dma_chain_t *ch, void *dst, const void *src,
                                   uint32_t width, uint32_t rows, uint32_t dst_stride, uint32_t src_stride) {
    if (ch->n == HMX_DMA_MAX_CHAIN && !hmx_dma_chain_wait(ch)) return false;
    volatile dma64_desc_t *desc = &ch->d[ch->n];
    *desc = (dma64_desc_t){
        .control = dst_stride | DMA64_2D | DMA64_BYPASS_CACHES,
        .src = (uintptr_t)src,
        .dst = (uintptr_t)dst,
        .type = DMA64_TYPE_2D_24BIT,
        .width_rows_lo = width | (rows << 24),
        .stride_rows_hi = (src_stride << 8) | (rows >> 8),
    };
    if (ch->n == 0) {
        __asm__ volatile("release(%0):at\n\tdmstart(%0)" :: "r"(desc) : "memory");
    } else {
        __asm__ volatile("release(%1):at\n\tdmlink(%0, %1)" :: "r"(&ch->d[ch->n - 1]), "r"(desc) : "memory");
    }
    ch->n++;
    return true;
}

static bool hmx_dma_chain_add(hmx_dma_chain_t *ch, void *dst, const void *src, uint32_t bytes) {
    return hmx_dma_chain_add_rows(ch, dst, src, bytes, 1, bytes, bytes);
}

typedef struct {
    uint32_t stream_a; /* 1: B resident, A row panels; 0: A resident, B column panels */
    uint32_t panel;    /* rows or columns per panel */
    uint32_t res_bytes, s_bytes, c_bytes, vtcm_bytes;
} hmx_i8_plan_t;

static bool plan_hmx_i8(uint32_t m, uint32_t n, uint32_t k, bool use_dma64,
                        uint32_t vtcm_budget, hmx_i8_plan_t *p) {
    const uint64_t a = (uint64_t)m * k, b = (uint64_t)k * n, c = 4ULL * m * n;
    if (!use_dma64) {
        if (a + b + c > vtcm_budget) return false;
        *p = (hmx_i8_plan_t){0, n, (uint32_t)a, (uint32_t)b, (uint32_t)c, (uint32_t)(a + b + c)};
        return true;
    }
    // Keep the smaller operand resident and double-buffer panels of the other.
    for (int pass = 0; pass < 2; ++pass) {
        const bool stream_a = (pass == 0) == (a > b);
        const uint64_t res = stream_a ? b : a;
        const uint32_t total = stream_a ? m : n;
        const uint64_t per_unit = k + 4ULL * (stream_a ? n : m);
        if (res >= vtcm_budget) continue;
        uint64_t units = (vtcm_budget - res) / (2 * per_unit);
        units &= ~63ULL;
        if (!units) continue;
        uint32_t panel = total;
        uint32_t quarter = (total / 4) & ~63U;
        if (quarter >= 64 && panel > quarter) panel = quarter;
        if (panel > HMX_I8_PANEL_CAP) panel = HMX_I8_PANEL_CAP;
        if (panel > units) panel = (uint32_t)units;
        const uint64_t s_bytes = (uint64_t)panel * k;
        const uint64_t c_bytes = 4ULL * panel * (stream_a ? n : m);
        *p = (hmx_i8_plan_t){stream_a, panel, (uint32_t)res, (uint32_t)s_bytes, (uint32_t)c_bytes,
                             (uint32_t)(res + 2 * (s_bytes + c_bytes))};
        return true;
    }
    return false;
}

__attribute__((noinline))
static void hmx_i8_pack_f16(uint8_t *c, uint32_t tile_count, uint8_t *scratch) {
    const HVX_Vector scale = Q6_V_vsplat_R(0x38800000U); /* 1/16384 as FP32 */
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        const HVX_Vector *p = (const HVX_Vector *)(c + tile * HMX_I8_C_TILE);
        /* Only the first compressed tile overlaps the input tile. */
        HVX_Vector *dst = (HVX_Vector *)(tile ? c + tile * (HMX_I8_C_TILE / 2) : scratch);
        for (uint32_t i = 0; i < 16; ++i) {
            const HVX_VectorPair lo = Q6_W_vshuff_VVR(p[i + 16], p[i], -1);
            const HVX_VectorPair hi = Q6_W_vshuff_VVR(p[i + 48], p[i + 32], -1);
            const HVX_VectorPair a = Q6_W_vshuff_VVR(Q6_V_lo_W(hi), Q6_V_lo_W(lo), -2);
            const HVX_VectorPair b = Q6_W_vshuff_VVR(Q6_V_hi_W(hi), Q6_V_hi_W(lo), -2);
            const HVX_Vector a0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(a)), scale);
            const HVX_Vector a1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(a)), scale);
            const HVX_Vector b0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(b)), scale);
            const HVX_Vector b1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(b)), scale);
            *dst++ = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(a0, a1));
            *dst++ = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(b0, b1));
        }
    }
    for (uint32_t i = 0; i < 32; ++i)
        ((HVX_Vector *)c)[i] = ((const HVX_Vector *)scratch)[i];
    __asm__ volatile("barrier" ::: "memory");
}

static bool hmx_i8_writeback(hmx_dma_chain_t *ch, uint8_t *c, const uint8_t *cbuf, uint32_t m,
                             uint32_t n, uint32_t first, uint32_t count, bool stream_a, uint32_t elem_bytes) {
    if (stream_a) return hmx_dma_chain_add(ch, c + (size_t)first * n * elem_bytes, cbuf, count * n * elem_bytes);
    const uint32_t tile_bytes = 64 * HMX_TILE_DIM * elem_bytes;
    const uint32_t seg = (count / HMX_TILE_DIM) * tile_bytes;
    const uint32_t row_stride = (n / HMX_TILE_DIM) * tile_bytes;
    for (uint32_t mt = 0; mt < m / 64; ++mt) {
        if (!hmx_dma_chain_add(ch, c + (size_t)mt * row_stride + (first / HMX_TILE_DIM) * tile_bytes,
                              cbuf + mt * seg, seg)) return false;
    }
    return true;
}

static bool hmx_i8_dma64(const uint8_t *a, const uint8_t *b, uint8_t *c, uint8_t *vtcm,
                         uint32_t m, uint32_t n, uint32_t k, const hmx_i8_plan_t *p, uint8_t *narrow_scratch,
                         bool reuse_a) {
    uint32_t dma_status;
    __asm__ volatile("%0 = dmpoll" : "=r"(dma_status) :: "memory");
    if (dma_status != DMA64_IDLE) return false;

    const bool stream_a = p->stream_a;
    const uint32_t elem_bytes = narrow_scratch ? 2 : 4;
    uint8_t *res = vtcm;
    uint8_t *sbuf[2] = {vtcm + p->res_bytes, vtcm + p->res_bytes + p->s_bytes};
    uint8_t *cbuf[2] = {sbuf[1] + p->s_bytes, sbuf[1] + p->s_bytes + p->c_bytes};
    const uint8_t *src = stream_a ? a : b;
    const uint32_t total = stream_a ? m : n;
    hmx_dma_chain_t ch;
    ch.n = 0;

    bool ok = reuse_a || hmx_dma_chain_add(&ch, res, stream_a ? b : a, p->res_bytes);
    uint32_t count = total < p->panel ? total : p->panel;
    ok = ok && hmx_dma_chain_add(&ch, sbuf[0], src, count * k) && hmx_dma_chain_wait(&ch);

    uint32_t slot = 0, first = 0, prev_first = 0, prev_count = 0;
    while (ok && first < total) {
        const uint32_t next = first + count;
        const uint32_t next_count = total - next < p->panel ? total - next : p->panel;
        if (prev_count) ok = hmx_i8_writeback(&ch, c, cbuf[slot ^ 1], m, n, prev_first, prev_count, stream_a, elem_bytes);
        if (ok && next < total) ok = hmx_dma_chain_add(&ch, sbuf[slot ^ 1], src + (size_t)next * k, next_count * k);
        if (!ok) break;
        if (stream_a) hmx_i8_gemm_panel(sbuf[slot], res, cbuf[slot], count, n, k);
        else hmx_i8_gemm_panel(res, sbuf[slot], cbuf[slot], m, count, k);
        if (narrow_scratch) hmx_i8_pack_f16(cbuf[slot], count / 64 * ((stream_a ? n : m) / 32), narrow_scratch);
        ok = hmx_dma_chain_wait(&ch);
        prev_first = first;
        prev_count = count;
        first = next;
        count = next_count;
        slot ^= 1;
    }
    if (ok) ok = hmx_i8_writeback(&ch, c, cbuf[slot ^ 1], m, n, prev_first, prev_count, stream_a, elem_bytes);
    return hmx_dma_chain_wait(&ch) && ok;
}

AEEResult hexrt_dsp_hmx_gemm_i8(
    remote_handle64 handle,
    const uint8 *a, int aLen,
    const int8 *b, int bLen,
    int32 *c, int cLen,
    uint32 m, uint32 n, uint32 k, uint32 repeats, uint32 use_dma64,
    uint64 *pcycles, uint64 *qtimer_ticks
) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)handle;
    *pcycles = 0;
    *qtimer_ticks = 0;
    if (!ctx || !a || !b || !c || !m || !n || !k || !repeats || use_dma64 > 1 ||
        ((m | n) & 63U) || (k & (HMX_TILE_DIM - 1)) || aLen <= 0 || bLen <= 0 || cLen <= 0 ||
        (uint64_t)m * k != (uint32_t)aLen || (uint64_t)k * n != (uint32_t)bLen ||
        (uint64_t)m * n != (uint32_t)cLen) return AEE_EBADPARM;

    hmx_i8_plan_t plan;
    if (!plan_hmx_i8(m, n, k, use_dma64, HMX_I8_BUDGET, &plan)) return AEE_EBADPARM;
    int rc = lock_hmx_job(ctx, HMX_VTCM_BYTES);
    if (rc != 0) return rc;

    uint8_t *vtcm = ctx->hmx_vtcm;
    hmx_i8_load_bias(vtcm + HMX_I8_TABLE_OFF);
    if (!use_dma64) {
        memcpy(vtcm, a, plan.res_bytes);
        memcpy(vtcm + plan.res_bytes, b, plan.s_bytes);
    }
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    for (uint32_t i = 0; i < repeats; ++i) {
        if (use_dma64) {
            if (!hmx_i8_dma64((const uint8_t *)a, (const uint8_t *)b, (uint8_t *)c, vtcm, m, n, k, &plan, NULL, false)) {
                rc = AEE_EFAILED;
                break;
            }
        } else {
            hmx_i8_gemm_panel(vtcm, vtcm + plan.res_bytes, vtcm + plan.res_bytes + plan.s_bytes, m, n, k);
        }
    }
    *pcycles = HAP_perf_get_pcycles() - p0;
    *qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    if (!use_dma64) memcpy(c, vtcm + plan.res_bytes + plan.s_bytes, plan.c_bytes);
    return unlock_hmx_job(ctx, rc);
}

static bool fits_hmx_bytes(uint32_t offset, uint64_t bytes, uint32_t buffer_bytes) {
    return !(offset & (HMX_TILE_BYTES - 1)) && offset <= buffer_bytes && bytes <= buffer_bytes - offset;
}

typedef struct {
    uint32_t offset, m, k;
} hmx_resident_a_t;

#define HMX_W4_GROUP_BATCH 16U
#define HMX_W4_DOT_BYTES 8192U

typedef struct {
    uint32_t a, as, m, k, op;
} hmx_w4_resident_t;

static void hmx_w4_load_bias(uint8_t *table, uint32_t shift) {
    volatile uint32_t *w = (volatile uint32_t *)table;
    #pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t digit = 0; digit < 2; ++digit) {
        for (uint32_t col = 0; col < 32; ++col) {
            w[digit * 64 + col] = (20U - shift - 8U * digit) << 10;
            w[digit * 64 + 32 + col] = 0;
        }
        const uint32_t rs = (uint32_t)(uintptr_t)(table + 256 * digit) | digit;
        __asm__ volatile("bias = mxmem2(%0)" :: "r"(rs) : "memory");
    }
    __asm__ volatile("syncht" ::: "memory");
}

static inline void hmx_w4_mac(const uint8_t *a, const uint8_t *b, uint32_t groups) {
    __asm__ volatile("{ activation.ub=mxmem(%0,%1):deep\n"
                     "  weight.n=mxmem(%2,%3):2x }"
                     :: "r"(a), "r"(groups * 2048 - 1), "r"(b), "r"(groups * 1024 - 1) : "memory");
}

static inline void hmx_w4_store(uint8_t *c) {
    __asm__ volatile("cvt.ub=acc(%0):sc0\n mxmem(%2,%6)=cvt\n"
                     "cvt.ub=acc(%1):sc0\n mxmem(%3,%6)=cvt\n"
                     "cvt.ub=acc(%0):sc1\n mxmem(%4,%6)=cvt\n"
                     "cvt.ub=acc(%1):sc1\n mxmem(%5,%6)=cvt"
                     :: "r"(3), "r"(0x1003), "r"(c), "r"(c + 2048), "r"(c + 4096),
                        "r"(c + 6144), "r"(0) : "memory");
}

static inline void hmx_w4_store_cm(uint8_t *c) {
    __asm__ volatile("cvt.ub=acc(%0):sc0\n mxmem(%2,%6):cm=cvt\n"
                     "cvt.ub=acc(%1):sc0\n mxmem(%3,%6):cm=cvt\n"
                     "cvt.ub=acc(%0):sc1\n mxmem(%4,%6):cm=cvt\n"
                     "cvt.ub=acc(%1):sc1\n mxmem(%5,%6):cm=cvt"
                     :: "r"(3), "r"(0x1003), "r"(c), "r"(c + 2048), "r"(c + 4096),
                        "r"(c + 6144), "r"(0x7e0) : "memory");
}

static void hmx_w4_grouped_tile(hexrt_dsp_ctx_t *ctx, const uint8_t *a, const uint8_t *b,
                                const uint8_t *scales, const uint8_t *zp, const float *a_scale,
                                uint8_t *out, uint8_t *scratch, uint32_t groups) {
    w4_reduce_job_t job;
    bool pending = false;
    uint32_t slot = 0;
    for (uint32_t g = 0; g < groups; g += HMX_W4_GROUP_BATCH, slot ^= 1) {
        const uint32_t count = groups - g < HMX_W4_GROUP_BATCH ? groups - g : HMX_W4_GROUP_BATCH;
        uint8_t *dst = scratch + slot * HMX_W4_GROUP_BATCH * HMX_W4_DOT_BYTES;
        for (uint32_t i = 0; i < count; ++i) {
            __asm__ volatile("mxclracc" ::: "memory");
            hmx_w4_mac(a + (g + i) * 2048, b + (g + i) * 1024, 1);
            hmx_w4_store(dst + i * HMX_W4_DOT_BYTES);
        }
        __asm__ volatile("syncht" ::: "memory");
        if (pending) wait_pool_job(ctx);
        job = (w4_reduce_job_t){
            (const HVX_Vector *)dst, (const HVX_Vector *)(scales + g * 128),
            (const HVX_Vector *)(zp + g * 128), a_scale, (HVX_Vector *)out, count, g == 0,
        };
        ctx->w4_reduce = &job;
        start_pool_job(ctx);
        pending = true;
    }
    wait_pool_job(ctx);
    ctx->w4_reduce = NULL;
}

static inline void hmx_w4_dot(const uint8_t *a, const uint8_t *b, uint32_t groups) {
    for (uint32_t g = 0; g < groups; g += 32) {
        const uint32_t count = groups - g < 32 ? groups - g : 32;
        hmx_w4_mac(a + g * 2048, b + g * 1024, count);
    }
}

static __attribute__((noinline)) void hmx_w4_common_panel(const uint8_t *a, const uint8_t *b, uint8_t *c,
                                                          uint32_t m, uint32_t n, uint32_t k, bool swap) {
    const uint32_t groups = k / 32, pair_bytes = k * 32;
    for (uint32_t row = 0; row < m; row += 64) {
        const uint8_t *ar = a + row * k;
        uint32_t col = 0;
        if (swap) {
            /* An n:2x MAC writes two subchannels to the active accumulator.
             * Queue the next column pair on the other bank before draining. */
            for (; col + 128 <= n; col += 128, c += 2 * HMX_W4_DOT_BYTES) {
                const uint8_t *br = b + (col / 64) * pair_bytes;
                __asm__ volatile("mxclracc" ::: "memory");
                hmx_w4_dot(ar, br, groups);
                __asm__ volatile("mxswapacc" ::: "memory");
                hmx_w4_dot(ar, br + pair_bytes, groups);
                __asm__ volatile("mxswapacc" ::: "memory");
                hmx_w4_store_cm(c);
                __asm__ volatile("mxswapacc" ::: "memory");
                hmx_w4_store_cm(c + HMX_W4_DOT_BYTES);
            }
        }
        for (; col < n; col += 64, c += HMX_W4_DOT_BYTES) {
            __asm__ volatile("mxclracc" ::: "memory");
            hmx_w4_dot(ar, b + (col / 64) * pair_bytes, groups);
            hmx_w4_store_cm(c);
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

static void hmx_w4_grouped_panel(hexrt_dsp_ctx_t *ctx, const uint8_t *a, const uint8_t *b, uint8_t *c,
                                  const uint8_t *scales, const uint8_t *zp, const float *a_scale,
                                  uint8_t *scratch, uint32_t m, uint32_t n, uint32_t k) {
    for (uint32_t row = 0; row < m; row += 64) {
        for (uint32_t col = 0; col < n; col += 64, c += 2 * HMX_W4_DOT_BYTES) {
            hmx_w4_grouped_tile(ctx, a + row * k, b + col * (k / 2), scales + col * (k / 16),
                                zp + col * (k / 16), a_scale + row, c, scratch, k / 32);
        }
    }
    __asm__ volatile("barrier" ::: "memory");
}

static bool hmx_w4_stage(hmx_dma_chain_t *ch, uint8_t *slot, const uint8_t *b,
                          const uint8_t *scales, const uint8_t *zp,
                          uint32_t panel, uint32_t count, uint32_t k) {
    if (!hmx_dma_chain_add(ch, slot, b, count * (k / 2))) return false;
    if (!scales) return true;
    uint8_t *ws = slot + panel * (k / 2);
    return hmx_dma_chain_add(ch, ws, scales, count * (k / 16)) &&
           hmx_dma_chain_add(ch, ws + panel * (k / 16), zp, count * (k / 16));
}

static bool hmx_w4_fits(uint32_t off, uint64_t bytes, uint32_t size, uint32_t align) {
    return !(off & (align - 1)) && off <= size && bytes <= size - off;
}

#define Q8_HMX_GROUP_BATCH 16U
#define Q8_HMX_PLANE_VECS 16U
#define Q8_HMX_C_TILE (3U * 2048U)

static inline HVX_VectorPair q8_scales_f32(HVX_Vector half) {
    return Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(half));
}

static inline HVX_Vector q8_scaled_dot(HVX_Vector dot, HVX_Vector ws, float as) {
    const HVX_Vector scale = Q6_Vsf_vmpy_VsfVsf(ws, moe_splat_f32(as));
    return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), scale);
}

static inline HVX_Vector q8_accumulate(HVX_Vector acc, HVX_Vector dot, HVX_Vector ws, float as) {
    return Q6_Vsf_vadd_VsfVsf(acc, q8_scaled_dot(dot, ws, as));
}

/* One vrmpy adds four K products to each of 32 independent output lanes. */
static inline HVX_Vector q8_dot(const HVX_Vector *b, const uint32_t *a) {
    HVX_Vector dot = Q6_V_vzero();
    #pragma clang loop unroll(full)
    for (uint32_t i = 0; i < 8; ++i)
        dot = Q6_Vw_vrmpyacc_VwVbVb(dot, b[i], Q6_V_vsplat_R(a[i]));
    return dot;
}

static __attribute__((noinline)) void q8_hvx_dot(const q8_job_t *j, uint32_t tid) {
    for (uint32_t pair = tid; pair < j->pairs; pair += N_HVX_WORKERS) {
        for (uint32_t r = 0; r < j->m; ++r) {
            const HVX_Vector *b = j->b + pair * j->groups * 16;
            const HVX_Vector *ws = j->b_scales + pair * j->groups;
            HVX_Vector lo = Q6_V_vzero(), hi = Q6_V_vzero();
            for (uint32_t g = 0; g < j->groups; ++g, b += 16) {
                const uint32_t *a = j->a + (g * j->m + r) * 8;
                const float as = j->a_scales[g * j->m + r];
                const HVX_VectorPair s = q8_scales_f32(ws[g]);
                lo = q8_accumulate(lo, q8_dot(b, a), Q6_V_lo_W(s), as);
                hi = q8_accumulate(hi, q8_dot(b + 8, a), Q6_V_hi_W(s), as);
            }
            j->c[2 * (r * j->panel_pairs + pair)] = lo;
            j->c[2 * (r * j->panel_pairs + pair) + 1] = hi;
        }
    }
}

static inline HVX_Vector q8_sum_codes(HVX_Vector sum, const HVX_Vector *b) {
    const HVX_Vector ones = Q6_Vb_vsplat_R(1);
    #pragma clang loop unroll(full)
    for (uint32_t i = 0; i < 8; ++i)
        sum = Q6_Vw_vrmpyacc_VwVbVb(sum, b[i], ones);
    return sum;
}

static void q8_hvx_prepare(const q8_job_t *j, uint32_t tid) {
    for (uint32_t g = tid; g < j->groups; g += N_HVX_WORKERS) {
        const HVX_VectorPair s = q8_scales_f32(j->b_scales[g]);
        j->scales[2 * g] = Q6_V_lo_W(s);
        j->scales[2 * g + 1] = Q6_V_hi_W(s);
        for (uint32_t half = 0; half < 2; ++half) {
            const HVX_Vector *b = j->b + 16 * g + 8 * half;
            j->correction[2 * g + half] = Q6_Vw_vasl_VwR(q8_sum_codes(Q6_V_vzero(), b), 7);
        }
    }
}

static void q8_hvx_common(const q8_job_t *j, uint32_t tid) {
    const uint32_t cols = 2 * j->pairs, stride = 2 * j->panel_pairs;
    for (uint32_t c = tid; c < cols; c += N_HVX_WORKERS) {
        const HVX_VectorPair s = q8_scales_f32(j->b_scales[c / 2]);
        const HVX_Vector scale = c & 1 ? Q6_V_hi_W(s) : Q6_V_lo_W(s);
        const HVX_Vector *b = j->b + (c / 2) * j->groups * 16 + (c & 1) * 8;
        HVX_Vector sum = Q6_V_vzero();
        for (uint32_t g = 0; g < j->groups; ++g, b += 16) sum = q8_sum_codes(sum, b);
        const HVX_Vector correction = Q6_Vw_vasl_VwR(sum, 7);
        for (uint32_t r = 0; r < j->m; r += 4) {
            const HVX_Vector *p = j->digits + ((r / 64) * cols + c) * (HMX_I8_C_TILE / 128) + (r % 64) / 4;
            const HVX_VectorPair low = Q6_W_vshuff_VVR(p[Q8_HMX_PLANE_VECS], p[0], -1);
            const HVX_VectorPair high = Q6_W_vshuff_VVR(p[3 * Q8_HMX_PLANE_VECS], p[2 * Q8_HMX_PLANE_VECS], -1);
            const HVX_VectorPair d01 = Q6_W_vshuff_VVR(Q6_V_lo_W(high), Q6_V_lo_W(low), -2);
            const HVX_VectorPair d23 = Q6_W_vshuff_VVR(Q6_V_hi_W(high), Q6_V_hi_W(low), -2);
            HVX_Vector *out = j->c + r * stride + c;
            out[0] = q8_scaled_dot(Q6_Vw_vsub_VwVw(Q6_V_lo_W(d01), correction), scale, j->a_scales[r]);
            if (r + 1 < j->m)
                out[stride] = q8_scaled_dot(Q6_Vw_vsub_VwVw(Q6_V_hi_W(d01), correction), scale, j->a_scales[r + 1]);
            if (r + 2 < j->m)
                out[2 * stride] = q8_scaled_dot(Q6_Vw_vsub_VwVw(Q6_V_lo_W(d23), correction), scale, j->a_scales[r + 2]);
            if (r + 3 < j->m)
                out[3 * stride] = q8_scaled_dot(Q6_Vw_vsub_VwVw(Q6_V_hi_W(d23), correction), scale, j->a_scales[r + 3]);
        }
    }
}

static inline HVX_Vector q8_reduce_row(HVX_Vector acc, HVX_Vector dot, HVX_Vector correction,
                                       HVX_Vector scale, float a_scale) {
    return q8_accumulate(acc, Q6_Vw_vsub_VwVw(dot, correction), scale, a_scale);
}

/* Each worker owns four-row slices. Reassemble four signed K32 dots from
 * HMX's byte planes and keep their FP32 sums in registers for this batch. */
static void q8_hvx_reduce(const q8_job_t *j, uint32_t tid) {
    for (uint32_t r = 4 * tid; r < j->m; r += 4 * N_HVX_WORKERS) {
        for (uint32_t half = 0; half < 2; ++half) {
            HVX_Vector *out = j->c + 2 * (r * j->panel_pairs + j->pair) + half;
            const uint32_t stride = 2 * j->panel_pairs;
            const uint32_t live = j->m - r;
            const bool first = j->first_group == 0;
            HVX_Vector a0 = first ? Q6_V_vzero() : out[0];
            HVX_Vector a1 = first || live < 2 ? Q6_V_vzero() : out[stride];
            HVX_Vector a2 = first || live < 3 ? Q6_V_vzero() : out[2 * stride];
            HVX_Vector a3 = first || live < 4 ? Q6_V_vzero() : out[3 * stride];
            const uint32_t tile = 2 * (r / 64) + half;
            const HVX_Vector *p = j->digits + tile * 3 * Q8_HMX_PLANE_VECS + (r % 64) / 4;
            const uint32_t step = 2 * (j->rows / 64) * 3 * Q8_HMX_PLANE_VECS;
            for (uint32_t g = j->first_group; g < j->first_group + j->count; ++g, p += step) {
                const HVX_Vector msb = p[2 * Q8_HMX_PLANE_VECS];
                const HVX_Vector sign = Q6_V_vand_QR(Q6_Q_vcmp_gt_VbVb(Q6_V_vzero(), msb), -1);
                const HVX_VectorPair low = Q6_W_vshuff_VVR(p[Q8_HMX_PLANE_VECS], p[0], -1);
                const HVX_VectorPair high = Q6_W_vshuff_VVR(sign, msb, -1);
                const HVX_VectorPair d01 = Q6_W_vshuff_VVR(Q6_V_lo_W(high), Q6_V_lo_W(low), -2);
                const HVX_VectorPair d23 = Q6_W_vshuff_VVR(Q6_V_hi_W(high), Q6_V_hi_W(low), -2);
                const HVX_Vector correction = j->correction[2 * g + half], scale = j->scales[2 * g + half];
                const float *as = j->a_scales + g * j->m + r;
                a0 = q8_reduce_row(a0, Q6_V_lo_W(d01), correction, scale, as[0]);
                if (live >= 2) a1 = q8_reduce_row(a1, Q6_V_hi_W(d01), correction, scale, as[1]);
                if (live >= 3) a2 = q8_reduce_row(a2, Q6_V_lo_W(d23), correction, scale, as[2]);
                if (live >= 4) a3 = q8_reduce_row(a3, Q6_V_hi_W(d23), correction, scale, as[3]);
            }
            out[0] = a0;
            if (live >= 2) out[stride] = a1;
            if (live >= 3) out[2 * stride] = a2;
            if (live >= 4) out[3 * stride] = a3;
        }
    }
}

static inline void q8_hmx_store(uint8_t *out) {
    /* U8*S8 over 32 terms is inside +/- 2^20. Three of the four
     * existing INT8 bias banks recover the full signed dot. */
    __asm__ volatile(
        "cvt.ub = acc(%0)\n\tmxmem(%3, %6):cm = cvt\n\t"
        "cvt.ub = acc(%1)\n\tmxmem(%4, %6):cm = cvt\n\t"
        "cvt.ub = acc(%2)\n\tmxmem(%5, %6):cm = cvt"
        :: "r"(0x8003U), "r"(0x9003U), "r"(0xA002U),
           "r"(out), "r"(out + 2048), "r"(out + 4096), "r"(0x7e0) : "memory");
}

static void q8_hmx_panel(hexrt_dsp_ctx_t *ctx, q8_job_t panel, uint8_t *scratch) {
    q8_job_t prep = panel, reduce = panel;
    const uint32_t batch_bytes = Q8_HMX_GROUP_BATCH * (panel.rows / 64) * 2 * Q8_HMX_C_TILE;
    for (uint32_t pair = 0; pair < panel.pairs; ++pair) {
        prep.b = panel.b + pair * panel.groups * 16;
        prep.b_scales = panel.b_scales + pair * panel.groups;
        ctx->q8 = &prep;
        ctx->job_kind = HVX_Q8_PREPARE;
        start_pool_job(ctx);
        for (uint32_t g = 0, slot = 0; g < panel.groups; slot ^= 1) {
            const uint32_t count = panel.groups - g < Q8_HMX_GROUP_BATCH ? panel.groups - g : Q8_HMX_GROUP_BATCH;
            uint8_t *out = scratch + slot * batch_bytes;
            for (uint32_t i = 0; i < count; ++i) {
                const uint8_t *a = (const uint8_t *)panel.a + (g + i) * panel.rows * 32;
                const HVX_Vector *b = prep.b + (g + i) * 16;
                for (uint32_t r = 0; r < panel.rows; r += 64, out += 2 * Q8_HMX_C_TILE) {
                    __asm__ volatile("mxclracc\n\t"
                                     "{ activation.ub = mxmem(%0, %2):deep:cm\n"
                                     "  weight.b = mxmem(%1, %2):deep }"
                                     :: "r"(a + r * 32), "r"(b), "r"(2047) : "memory");
                    q8_hmx_store(out);
                    q8_hmx_store(out + Q8_HMX_C_TILE);
                }
            }
            __asm__ volatile("syncht" ::: "memory");
            wait_pool_job(ctx);
            reduce.digits = (const HVX_Vector *)(scratch + slot * batch_bytes);
            reduce.pair = pair;
            reduce.first_group = g;
            reduce.count = count;
            ctx->q8 = &reduce;
            ctx->job_kind = HVX_Q8_REDUCE;
            start_pool_job(ctx);
            g += count;
        }
        wait_pool_job(ctx);
    }
}

static bool q8_stage(hmx_dma_chain_t *ch, uint8_t *slot, uint8_t *scales, const uint8_t *b, uint32_t b_size,
                      uint32_t first, uint32_t count, uint32_t k, uint32_t scale_bytes) {
    return hmx_dma_chain_add(ch, slot, b + first * k, count * k) &&
           hmx_dma_chain_add(ch, scales, b + b_size + first * scale_bytes, count * scale_bytes);
}

static int hmx_ring_gemm_q8_0(hexrt_dsp_ctx_t *ctx, hexrt_hmx_ring_ctrl_t *ctrl,
                              const uint8_t *weights, uint32_t weights_bytes,
                              uint8_t *work, uint32_t work_bytes, uint8_t *vtcm, uint32_t limit,
                              uint32_t *bias_op) {
    const uint32_t m = ctrl->m, n = ctrl->n, k = ctrl->k;
    const uint32_t a = ctrl->a_off, b = ctrl->b_off, c = ctrl->c_off, s = ctrl->q8_a_scale_off;
    const bool common = ctrl->op == HEXRT_HMX_RING_OP_GEMM_Q8_0_COMMON;
    const bool hmx = m >= HEXRT_Q8_0_HMX_MIN_M;
    if (!m || m > HEXRT_Q8_0_MAX_M || !n || n % 64 || n >= (1U << 22) ||
        !k || k > HEXRT_Q8_0_MAX_K || k % 32 || (common && !hmx)) return AEE_EBADPARM;
    const uint32_t rows = hmx ? (m + 63U) & ~63U : m, groups = k / 32;
    const uint32_t scale_groups = common ? 1 : groups, scale_bytes = 2 * scale_groups;
    const uint32_t ab = rows * k, sb = m * scale_groups * 4;
    const uint64_t cb = (uint64_t)m * n * 4, bb = (uint64_t)n * (k + scale_bytes);
    if (!hmx_w4_fits(a, ab, work_bytes, 128) || !hmx_w4_fits(s, sb, work_bytes, 128) ||
        !hmx_w4_fits(c, cb, work_bytes, 128) || !hmx_w4_fits(b, bb, weights_bytes, 128) ||
        (a < c + cb && c < a + ab) || (s < c + cb && c < s + sb) ||
        (a < s + sb && s < a + ab)) return AEE_EBADPARM;
    const uint32_t scale_off = (ab + 127) & ~127U;
    const uint32_t aux_off = (scale_off + sb + 2047) & ~2047U;
    const uint32_t aux_bytes = hmx && !common ? (groups * 4 * 128 + 2047) & ~2047U : 0;
    const uint32_t scratch_bytes = hmx && !common ? 2 * Q8_HMX_GROUP_BATCH * (rows / 64) * 2 * Q8_HMX_C_TILE : 0;
    const uint32_t fixed = aux_off + aux_bytes + scratch_bytes;
    if (fixed >= limit) return AEE_EBADPARM;
    const uint32_t per_col = k + scale_bytes + m * 4 + (common ? rows * 2 : 0);
    uint32_t panel = (limit - fixed) / (2 * per_col) & ~63U;
    const uint32_t cap = ((2U * 1024 * 1024) / k) & ~63U;
    if (panel > cap) panel = cap;
    if (panel > n) panel = n;
    if (!panel) return AEE_EBADPARM;

    uint32_t status;
    __asm__ volatile("%0 = dmpoll" : "=r"(status) :: "memory");
    if (status != DMA64_IDLE) return AEE_EFAILED;

    const uint64_t t0 = HAP_perf_get_qtimer_count(), p0 = HAP_perf_get_pcycles();
    ctrl->dsp_qtimer_start = t0;
    if (hmx && *bias_op != HEXRT_HMX_RING_OP_GEMM_I8) {
        hmx_i8_load_bias(vtcm + HMX_I8_TABLE_OFF);
        *bias_op = HEXRT_HMX_RING_OP_GEMM_I8;
    }

    uint8_t *scratch = vtcm + aux_off + aux_bytes;
    const uint32_t quant_slot = panel * k, scale_slot = panel * scale_bytes, out_slot = panel * m * 4;
    const uint32_t quant_offset = fixed + (common ? panel * rows * 4 : 0);
    /* Both quant slots precede the two scale slots, with no alignment padding. */
    uint8_t *bs[2] = {vtcm + quant_offset, vtcm + quant_offset + quant_slot};
    uint8_t *ss[2] = {bs[1] + quant_slot, bs[1] + quant_slot + scale_slot};
    uint8_t *cs[2] = {ss[1] + scale_slot, ss[1] + scale_slot + out_slot};
    q8_job_t job = {
        .a = (const uint32_t *)vtcm, .a_scales = (const float *)(vtcm + scale_off), .digits = (const HVX_Vector *)scratch,
        .scales = (HVX_Vector *)(vtcm + aux_off), .correction = (HVX_Vector *)(vtcm + aux_off) + 2 * groups,
        .m = m, .rows = rows, .groups = groups, .panel_pairs = panel / 64,
    };
    hmx_dma_chain_t ch = { .n = 0 };
    uint32_t first = 0, count = panel, prev = 0, slot = 0;
    bool ok = hmx_dma_chain_add(&ch, vtcm, work + a, ab) &&
              hmx_dma_chain_add(&ch, vtcm + scale_off, work + s, sb) &&
              q8_stage(&ch, bs[0], ss[0], weights + b, n * k, first, count, k, scale_bytes) &&
              hmx_dma_chain_wait(&ch);
    while (ok && first < n) {
        const uint32_t next = first + count, next_count = n - next < panel ? n - next : panel;
        if (next_count) ok = q8_stage(&ch, bs[slot ^ 1], ss[slot ^ 1], weights + b,
                                      n * k, next, next_count, k, scale_bytes);
        if (ok && prev) ok = hmx_dma_chain_add_rows(&ch, work + c + 4 * (first - prev), cs[slot ^ 1],
                                                   prev * 4, m, n * 4, panel * 4);
        if (!ok) break;
        job.b = (const HVX_Vector *)bs[slot];
        job.b_scales = (const HVX_Vector *)ss[slot];
        job.c = (HVX_Vector *)cs[slot];
        job.pairs = count / 64;
        if (hmx && !common) {
            q8_hmx_panel(ctx, job, scratch);
        } else {
            if (common) hmx_i8_gemm_panel(vtcm, bs[slot], scratch, rows, count, k);
            ctx->q8 = &job;
            ctx->job_kind = common ? HVX_Q8_COMMON : HVX_Q8_DOT;
            dispatch_pool(ctx);
        }
        __asm__ volatile("barrier" ::: "memory");
        ok = hmx_dma_chain_wait(&ch);
        prev = count;
        first = next;
        count = next_count;
        slot ^= 1;
    }
    if (ok) {
        /* For the final short panel, issue DMA with the allocated source
         * row stride. The last rows are never copied from slot padding. */
        ok = hmx_dma_chain_add_rows(&ch, work + c + 4 * (first - prev), cs[slot ^ 1],
                                   prev * 4, m, n * 4, panel * 4);
    }
    ok = hmx_dma_chain_wait(&ch) && ok;
    ctx->q8 = NULL;
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

static int hmx_ring_gemm_w4a8(hexrt_dsp_ctx_t *ctx, hexrt_hmx_ring_ctrl_t *ctrl,
                              const uint8_t *weights, uint32_t weights_bytes,
                              uint8_t *work, uint32_t work_bytes, uint8_t *vtcm, uint32_t limit,
                              hmx_w4_resident_t *resident, uint32_t *bias_shift) {
    const uint32_t m = ctrl->m, n = ctrl->n, k = ctrl->k, op = ctrl->op, shift = ctrl->w4_shift;
    const uint32_t a = ctrl->a_off, b = ctrl->b_off, c = ctrl->c_off;
    const uint32_t ws = ctrl->w4_scale_off, zp = ctrl->w4_zp_off, as = ctrl->w4_a_scale_off;
    const bool grouped = op == HEXRT_HMX_RING_OP_GEMM_W4A8_GROUPED;
    const bool swap = (ctrl->w4_flags & HEXRT_HMX_W4A8_SWAP) != 0;
    const uint32_t elem = grouped ? 4 : 2;
    const bool reuse = (ctrl->w4_flags & HEXRT_HMX_W4A8_REUSE_A) &&
        resident->a == a && resident->as == as && resident->m == m && resident->k == k && resident->op == op;
    resident->m = 0;
    if (!m || !n || !k || ((m | n) & 63U) || (k & 31U) || k > HEXRT_HMX_W4A8_MAX_K ||
        shift > HEXRT_HMX_W4A8_MAX_SHIFT || (grouped && (shift || swap)) ||
        (ctrl->w4_flags & ~(HEXRT_HMX_W4A8_REUSE_A | HEXRT_HMX_W4A8_SWAP))) return AEE_EBADPARM;
    const uint64_t ab = (uint64_t)m * k, bb = (uint64_t)n * k / 2;
    const uint64_t ce = (uint64_t)m * n;
    if (ce > work_bytes / elem) return AEE_EBADPARM;
    const uint64_t cb = ce * elem, wb = bb / 8, asb = grouped ? 4ULL * m : 0;
    if (!fits_hmx_bytes(a, ab, work_bytes) || !fits_hmx_bytes(c, cb, work_bytes) ||
        !hmx_w4_fits(b, bb, weights_bytes, 1024) || (a < c + cb && c < a + ab) ||
        (grouped && (!hmx_w4_fits(ws, wb, weights_bytes, 128) ||
                     !hmx_w4_fits(zp, wb, weights_bytes, 128) ||
                     !hmx_w4_fits(as, asb, work_bytes, 128) ||
                     (ws < b + bb && b < ws + wb) || (zp < b + bb && b < zp + wb) ||
                     (ws < zp + wb && zp < ws + wb) || (as < a + ab && a < as + asb) ||
                     (as < c + cb && c < as + asb)))) return AEE_EBADPARM;

    const uint64_t res_bytes = ab + ((asb + 2047) & ~2047ULL);
    const uint32_t scratch_bytes = grouped ? 2 * HMX_W4_GROUP_BATCH * HMX_W4_DOT_BYTES : 0;
    if (res_bytes + scratch_bytes >= limit) return AEE_EBADPARM;
    const uint32_t b_stride = k / 2 + (grouped ? k / 8 : 0);
    const uint64_t capacity = (limit - res_bytes - scratch_bytes) / (2 * (b_stride + (uint64_t)m * elem));
    uint32_t panel = (uint32_t)capacity & ~63U;
    if (panel > HMX_I8_PANEL_CAP) panel = HMX_I8_PANEL_CAP;
    if (panel > n) panel = n;
    /* Keep the following B slot, and all C tiles, 2 KiB aligned. */
    const uint32_t b_slot_bytes = (panel * b_stride + 2047) & ~2047U;
    const uint32_t c_slot_bytes = panel * m * elem;
    if (!panel || res_bytes + scratch_bytes + 2ULL * (b_slot_bytes + c_slot_bytes) > limit)
        return AEE_EBADPARM;
    uint32_t dma_status;
    __asm__ volatile("%0 = dmpoll" : "=r"(dma_status) :: "memory");
    if (dma_status != DMA64_IDLE) return AEE_EFAILED;

    const uint64_t t0 = HAP_perf_get_qtimer_count(), p0 = HAP_perf_get_pcycles();
    ctrl->dsp_qtimer_start = t0;
    if (*bias_shift != shift) {
        hmx_w4_load_bias(vtcm + HMX_I8_TABLE_OFF, shift);
        *bias_shift = shift;
    }
    uint8_t *scratch = vtcm + res_bytes;
    uint8_t *bs[2] = {scratch + scratch_bytes, scratch + scratch_bytes + b_slot_bytes};
    uint8_t *cs[2] = {bs[1] + b_slot_bytes, bs[1] + b_slot_bytes + c_slot_bytes};
    const float *a_scale = grouped ? (const float *)(vtcm + ab) : NULL;
    if (grouped) ctx->job_kind = HVX_W4_REDUCE;

    hmx_dma_chain_t ch;
    ch.n = 0;
    bool ok = reuse || hmx_dma_chain_add(&ch, vtcm, work + a, (uint32_t)ab);
    if (ok && grouped && !reuse) ok = hmx_dma_chain_add(&ch, vtcm + ab, work + as, (uint32_t)asb);
    uint32_t first = 0, count = panel, prev_first = 0, prev_count = 0, slot = 0;
    if (ok) ok = hmx_w4_stage(&ch, bs[0], weights + b, grouped ? weights + ws : NULL,
                              weights + zp, panel, count, k) && hmx_dma_chain_wait(&ch);
    while (ok && first < n) {
        const uint32_t next = first + count;
        const uint32_t next_count = n - next < panel ? n - next : panel;
        if (prev_count) ok = hmx_i8_writeback(&ch, work + c, cs[slot ^ 1], m, n, prev_first, prev_count, false, elem);
        if (ok && next_count) ok = hmx_w4_stage(&ch, bs[slot ^ 1], weights + b + next * (k / 2),
            grouped ? weights + ws + next * (k / 16) : NULL, weights + zp + next * (k / 16), panel, next_count, k);
        if (!ok) break;
        if (grouped) {
            const uint8_t *scales = bs[slot] + panel * (k / 2);
            hmx_w4_grouped_panel(ctx, vtcm, bs[slot], cs[slot], scales, scales + panel * (k / 16),
                                 a_scale, scratch, m, count, k);
        } else {
            hmx_w4_common_panel(vtcm, bs[slot], cs[slot], m, count, k, swap);
        }
        ok = hmx_dma_chain_wait(&ch);
        prev_first = first;
        prev_count = count;
        first = next;
        count = next_count;
        slot ^= 1;
    }
    if (ok) ok = hmx_i8_writeback(&ch, work + c, cs[slot ^ 1], m, n, prev_first, prev_count, false, elem);
    ok = hmx_dma_chain_wait(&ch) && ok;
    if (ok) *resident = (hmx_w4_resident_t){a, as, m, k, op};
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

static int hmx_ring_gemm_i8(hexrt_hmx_ring_ctrl_t *ctrl, const uint8_t *weights, uint32_t weights_bytes,
                            uint8_t *workspace, uint32_t workspace_bytes, uint8_t *vtcm,
                            uint32_t vtcm_budget, bool narrow, hmx_resident_a_t *resident_a) {
    const uint32_t m = ctrl->m, n = ctrl->n, k = ctrl->k;
    const uint32_t a = ctrl->a_off, b = ctrl->b_off, c = ctrl->c_off;
    const uint64_t a_bytes = (uint64_t)m * k, c_bytes = (narrow ? 2ULL : 4ULL) * m * n;
    const uint32_t scratch_bytes = narrow ? HMX_I8_C_TILE / 2 : 0;
    const bool same_a = ctrl->op == HEXRT_HMX_RING_OP_GEMM_I8_REUSE_A &&
                        resident_a->offset == a && resident_a->m == m && resident_a->k == k;
    resident_a->m = 0;
    hmx_i8_plan_t plan;
    ctrl->dsp_pcycles = ctrl->dsp_qtimer_ticks = 0;
    if (!m || !n || !k || ((m | n) & 63U) || (k & (HMX_TILE_DIM - 1)) ||
        (narrow && k > HEXRT_HMX_I8_F16_MAX_K) ||
        !fits_hmx_bytes(a, a_bytes, workspace_bytes) ||
        !fits_hmx_bytes(b, (uint64_t)k * n, weights_bytes) ||
        !fits_hmx_bytes(c, c_bytes, workspace_bytes) ||
        (a < c + c_bytes && c < a + a_bytes) ||
        !plan_hmx_i8(m, n, k, true, vtcm_budget - scratch_bytes, &plan)) return AEE_EBADPARM;

    const uint64_t t0 = HAP_perf_get_qtimer_count();
    ctrl->dsp_qtimer_start = t0;
    const uint64_t p0 = HAP_perf_get_pcycles();
    uint8_t *scratch = narrow ? vtcm + vtcm_budget - scratch_bytes : NULL;
    const bool reuse_a = same_a && !plan.stream_a;
    const bool ok = hmx_i8_dma64(workspace + a, weights + b, workspace + c, vtcm, m, n, k, &plan, scratch, reuse_a);
    if (ok && !narrow && !plan.stream_a) *resident_a = (hmx_resident_a_t){a, m, k};
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

#define HMX_RING_IDLE_TICKS (5ULL * 19200000)
#define HMX_RING_SPIN_TICKS (2ULL * 19200)
#define HMX_RING_COOP_WORKER_TICKS (8ULL * 19200)
#define HMX_RING_COOP_RELEASE_TICKS (80ULL * 19200)
#define HMX_RING_COOP_IDLE_TICKS (30ULL * 19200000)

static int hmx_ring_gemm(hexrt_hmx_ring_ctrl_t *ctrl, const uint8_t *weights, uint32_t weights_bytes,
                         uint8_t *workspace, uint32_t workspace_bytes, uint8_t *vtcm,
                         uint32_t vtcm_limit) {
    const uint32_t m = ctrl->m, n = ctrl->n, k = ctrl->k;
    const uint32_t a = ctrl->a_off, b = ctrl->b_off, c = ctrl->c_off;
    const uint64_t a_elems = (uint64_t)m * k, c_elems = (uint64_t)m * n;
    hmx_f16_plan_t plan;
    ctrl->dsp_pcycles = ctrl->dsp_qtimer_ticks = 0;
    if (!m || !n || !k || ((m | n | k) & (HMX_TILE_DIM - 1)) ||
        !fits_hmx_buffer(a, a_elems, workspace_bytes / sizeof(uint16)) ||
        !fits_hmx_buffer(b, (uint64_t)k * n, weights_bytes / sizeof(uint16)) ||
        !fits_hmx_buffer(c, c_elems, workspace_bytes / sizeof(uint16)) ||
        (a < c + c_elems * sizeof(uint16) && c < a + a_elems * sizeof(uint16)) ||
        !plan_hmx_f16(m, n, k, true, vtcm_limit, &plan)) return AEE_EBADPARM;

    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    const bool ok = hmx_f16_dma64(workspace + a, weights + b, workspace + c,
                                 vtcm, vtcm + plan.a_bytes, vtcm + plan.a_bytes + plan.b_bytes,
                                 m, n, k, plan.panel_rows, plan.panel_cols);
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

static void start_nvfp4_unpack(hexrt_dsp_ctx_t *ctx, const uint8_t *src, uint8_t *dst, uint32_t tiles) {
    ctx->job_kind = HVX_UNPACK_NVFP4;
    ctx->nvfp4_src = src;
    ctx->nvfp4_dst = dst;
    ctx->nvfp4_tiles = tiles;
    start_pool_job(ctx);
}

static bool write_nvfp4_panel(hmx_dma_chain_t *dma, uint8_t *c, const uint8_t *panel,
                              uint32_t rows, uint32_t n, uint32_t col, uint32_t cols) {
    for (uint32_t row = 0; row < rows; row += HMX_TILE_DIM) {
        const uint32_t stride = HMX_TILE_DIM * sizeof(uint16_t);
        if (!hmx_dma_chain_add(dma, c + row * n * sizeof(uint16_t) + col * stride,
                               panel + row * cols * sizeof(uint16_t), cols * stride)) return false;
    }
    return true;
}

static uint32_t nvfp4_panel_cols(uint32_t n, uint32_t col, uint32_t panel) {
    return n - col < panel ? n - col : panel;
}

/* With resident A, C is also VTCM-resident and HMX stores directly into its
 * full-width layout. Standalone GEMM stages A and drains C via DMA64. */
static bool hmx_nvfp4_dma64(hexrt_dsp_ctx_t *ctx, const uint8_t *a, const uint8_t *b, uint8_t *c,
                           uint8_t *va, uint8_t *scratch,
                           uint32_t rows, uint32_t n, uint32_t k, uint32_t panel) {
    uint32_t status;
    __asm__ volatile("%0 = dmpoll" : "=r"(status) :: "memory");
    if (status != DMA64_IDLE) return false;

    const uint32_t a_bytes = rows * k * sizeof(uint16_t);
    const uint32_t b_bytes = panel * k * sizeof(uint16_t);
    const uint32_t c_bytes = a ? panel * rows * sizeof(uint16_t) : 0;
    const uint32_t compact_stride = k / HEXRT_NVFP4_TILE_K * HEXRT_NVFP4_BLOCK_BYTES;
    const uint32_t compact_bytes = panel * compact_stride;
    uint8_t *vb[2] = {scratch, scratch + b_bytes};
    uint8_t *vc[2] = {vb[1] + b_bytes, vb[1] + b_bytes + c_bytes};
    uint8_t *packed[2] = {vc[1] + c_bytes, vc[1] + c_bytes + compact_bytes};

    hmx_dma_chain_t dma = {.n = 0};
    if (a) hmx_dma_chain_add(&dma, va, a, a_bytes);
    hmx_dma_chain_add(&dma, packed[0], b, compact_bytes);
    // A resident MoE projection prepares its A tiles while the first weight
    // panel is in flight. Workers reuse the same slots after the join.
    if (!a) start_pool_job(ctx);
    const bool first_ready = hmx_dma_chain_wait(&dma);
    if (!a) wait_pool_job(ctx);
    if (!first_ready) return false;
    if (panel < n) {
        hmx_dma_chain_add(&dma, packed[1], b + compact_bytes,
                          nvfp4_panel_cols(n, panel, panel) * compact_stride);
    }
    start_nvfp4_unpack(ctx, packed[0], vb[0], compact_bytes / HEXRT_NVFP4_TILE_BYTES);
    wait_pool_job(ctx);
    if (!hmx_dma_chain_wait(&dma)) return false;

    /* HMX reads expanded B[i] while HVX expands B[i+1]. DMA fills the
     * other compact slot with B[i+2] and drains the previous C panel.
     * Both asynchronous stages are joined before their slots are reused. */
    uint32_t slot = 0, last_col = 0;
    for (uint32_t col = 0; col < n; col += panel, slot ^= 1) {
        const uint32_t cols = nvfp4_panel_cols(n, col, panel);
        const uint32_t next = col + cols;
        if (n - next > panel) {
            const uint32_t future = next + panel;
            hmx_dma_chain_add(&dma, packed[slot], b + (size_t)future * compact_stride,
                              nvfp4_panel_cols(n, future, panel) * compact_stride);
        }
        if (a && col && !write_nvfp4_panel(&dma, c, vc[slot ^ 1], rows, n, last_col, panel)) {
            hmx_dma_chain_wait(&dma);
            return false;
        }
        if (next < n) {
            const uint32_t next_bytes = nvfp4_panel_cols(n, next, panel) * compact_stride;
            start_nvfp4_unpack(ctx, packed[slot ^ 1], vb[slot ^ 1], next_bytes / HEXRT_NVFP4_TILE_BYTES);
        }
        if (a) {
            hmx_f16_gemm_panel(va, vb[slot], vc[slot], rows, cols, k);
        } else {
            hmx_f16_gemm_panel_strided(va, vb[slot], c + col * HMX_TILE_DIM * sizeof(uint16_t),
                                       rows, cols, k, n * HMX_TILE_DIM * sizeof(uint16_t));
        }
        if (next < n) wait_pool_job(ctx);
        if (!hmx_dma_chain_wait(&dma)) return false;
        last_col = col;
    }

    bool ok = !a || write_nvfp4_panel(&dma, c, vc[slot ^ 1], rows, n, last_col, n - last_col);
    return hmx_dma_chain_wait(&dma) && ok;
}

static uint32_t nvfp4_panel_cap(uint32_t n, uint32_t stride) {
    uint32_t panel = (NVFP4_DMA_PANEL_BYTES / stride) & ~(HMX_TILE_DIM - 1);
    if (panel < HMX_TILE_DIM) panel = HMX_TILE_DIM;
    if (panel > 256) panel = 256;
    return panel < n ? panel : n;
}

static inline void start_packed_f16_unpack(hexrt_dsp_ctx_t *ctx, const uint8_t *src, uint8_t *dst,
                                          uint32_t groups, unsigned job) {
    ctx->nvfp4_src = src;
    ctx->nvfp4_dst = dst;
    ctx->nvfp4_tiles = groups;
    ctx->job_kind = job;
    start_pool_job(ctx);
}

static inline uint32_t packed_timestamp(const hexrt_hmx_packed_profile_t *profile) {
    return profile ? HAP_perf_get_qtimer_count() : 0;
}

static inline bool packed_dma_wait(hmx_dma_chain_t *dma, hexrt_hmx_packed_profile_t *profile) {
    const uint32_t start = packed_timestamp(profile);
    const bool ok = hmx_dma_chain_wait(dma);
    if (profile) profile->dma_wait += packed_timestamp(profile) - start;
    return ok;
}

static inline void packed_hvx_wait(hexrt_dsp_ctx_t *ctx, hexrt_hmx_packed_profile_t *profile,
                                   uint32_t launch) {
    const uint32_t start = packed_timestamp(profile);
    wait_pool_job(ctx);
    if (profile) {
        const uint32_t end = packed_timestamp(profile);
        profile->hvx_span += end - launch;
        profile->hvx_wait += end - start;
    }
}

static inline __attribute__((always_inline)) bool hmx_packed_f16_dma64(hexrt_dsp_ctx_t *ctx, const uint8_t *a, const uint8_t *b, uint8_t *c,
                             uint8_t *va, uint8_t *scratch,
                             uint32_t rows, uint32_t n, uint32_t k, uint32_t panel,
                             uint32_t compact_stride, uint32_t group_bytes, unsigned job,
                             hexrt_hmx_packed_profile_t *profile, bool serial_dma) {
    uint32_t status;
    __asm__ volatile("%0 = dmpoll" : "=r"(status) :: "memory");
    if (status != DMA64_IDLE) return false;

    const uint32_t a_bytes = rows * k * sizeof(uint16_t);
    const uint32_t b_bytes = panel * k * sizeof(uint16_t);
    const uint32_t c_bytes = panel * rows * sizeof(uint16_t);
    const uint32_t compact_bytes = panel * compact_stride;
    uint8_t *vb[2] = {scratch, scratch + b_bytes};
    uint8_t *vc[2] = {vb[1] + b_bytes, vb[1] + b_bytes + c_bytes};
    uint8_t *packed[2] = {vc[1] + c_bytes, vc[1] + c_bytes + compact_bytes};

    hmx_dma_chain_t dma = {.n = 0};
    hmx_dma_chain_add(&dma, va, a, a_bytes);
    hmx_dma_chain_add(&dma, packed[0], b, compact_bytes);
    if (!packed_dma_wait(&dma, profile)) return false;

    if (panel < n) {
        hmx_dma_chain_add(&dma, packed[1], b + compact_bytes,
                          nvfp4_panel_cols(n, panel, panel) * compact_stride);
    }
    if (serial_dma && !packed_dma_wait(&dma, profile)) return false;
    const uint32_t first_hvx = packed_timestamp(profile);
    start_packed_f16_unpack(ctx, packed[0], vb[0], compact_bytes / group_bytes, job);
    packed_hvx_wait(ctx, profile, first_hvx);
    if (!packed_dma_wait(&dma, profile)) return false;

    uint32_t slot = 0, last_col = 0;
    for (uint32_t col = 0; col < n; col += panel, slot ^= 1) {
        const uint32_t cols = nvfp4_panel_cols(n, col, panel);
        const uint32_t next = col + cols;
        if (n - next > panel) {
            const uint32_t future = next + panel;
            hmx_dma_chain_add(&dma, packed[slot], b + (size_t)future * compact_stride,
                              nvfp4_panel_cols(n, future, panel) * compact_stride);
        }
        if (col && !write_nvfp4_panel(&dma, c, vc[slot ^ 1], rows, n, last_col, panel)) {
            packed_dma_wait(&dma, profile);
            return false;
        }
        if (serial_dma && !packed_dma_wait(&dma, profile)) return false;
        const uint32_t hvx_start = packed_timestamp(profile);
        if (next < n) {
            const uint32_t next_bytes = nvfp4_panel_cols(n, next, panel) * compact_stride;
            start_packed_f16_unpack(ctx, packed[slot ^ 1], vb[slot ^ 1], next_bytes / group_bytes, job);
        }
        const uint32_t hmx_start = packed_timestamp(profile);
        hmx_f16_gemm_panel(va, vb[slot], vc[slot], rows, cols, k);
        if (profile) profile->hmx += packed_timestamp(profile) - hmx_start;
        if (next < n) packed_hvx_wait(ctx, profile, hvx_start);
        if (!packed_dma_wait(&dma, profile)) return false;
        last_col = col;
    }
    bool ok = write_nvfp4_panel(&dma, c, vc[slot ^ 1], rows, n, last_col, n - last_col);
    return packed_dma_wait(&dma, profile) && ok;
}

static int hmx_ring_gemm_q4_f16(hexrt_dsp_ctx_t *ctx, hexrt_hmx_ring_ctrl_t *ctrl,
                                const uint8_t *weights, uint32_t weights_bytes,
                                uint8_t *workspace, uint32_t workspace_bytes, uint32_t vtcm_limit) {
    const uint32_t m = ctrl->m, n = ctrl->n, k = ctrl->k;
    const uint32_t a = ctrl->a_off, b = ctrl->b_off, c = ctrl->c_off;
    if (!m || !n || !k || m > UINT32_MAX - 31 || n % HEXRT_Q8_F16_TILE_N || k % HEXRT_Q8_F16_TILE_K)
        return AEE_EBADPARM;
    const uint32_t rows = (m + 31U) & ~31U;
    const uint64_t a_elems = (uint64_t)rows * k, c_elems = (uint64_t)rows * n;
    const uint32_t compact_stride = (k / HEXRT_Q8_F16_TILE_K) * 20U;
    const uint64_t b_bytes = (uint64_t)n * compact_stride;
    if (a_elems > workspace_bytes / 2 || c_elems > workspace_bytes / 2 ||
        !fits_hmx_bytes(a, 2 * a_elems, workspace_bytes) ||
        !fits_hmx_bytes(c, 2 * c_elems, workspace_bytes) ||
        (a < c + 2 * c_elems && c < a + 2 * a_elems) ||
        (b & 127U) || b > weights_bytes || b_bytes > weights_bytes - b) return AEE_EBADPARM;

    const uint64_t fixed = 2 * a_elems + HMX_TILE_BYTES;
    const uint64_t per_col = 2 * (2ULL * (k + (uint64_t)rows) + compact_stride);
    if (fixed >= vtcm_limit) return AEE_EBADPARM;
    uint32_t max_fit = ((vtcm_limit - fixed) / per_col) & ~(HMX_TILE_DIM - 1);
    uint32_t panel = max_fit;
    if (ctrl->w4_flags && (ctrl->w4_flags % 32U == 0) && ctrl->w4_flags <= max_fit) {
        panel = ctrl->w4_flags;
    } else {
        const uint32_t cap = nvfp4_panel_cap(n, compact_stride);
        if (panel > cap) panel = cap;
    }
    if (panel > n) panel = n;
    if (!panel) return AEE_EBADPARM;

    int rc = start_hvx_workers(ctx);
    if (rc) return rc;
    hexrt_hmx_packed_profile_t stats = {0};
    hexrt_hmx_packed_profile_t *profile = ctrl->packed_profile ? &stats : NULL;
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    uint8_t *vtcm = ctx->hmx_vtcm;
    const bool ok = hmx_packed_f16_dma64(ctx, workspace + a, weights + b, workspace + c,
                                     vtcm, vtcm + 2 * a_elems, rows, n, k, panel, compact_stride,
                                     HEXRT_Q4_F16_TILE_BYTES, HVX_UNPACK_Q4_F16, profile, ctrl->packed_profile == 2);
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    if (profile) ctrl->packed_timing = stats;
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

static bool hmx_vq2d32_f16_dma64(hexrt_dsp_ctx_t *ctx, const uint8_t *a, const uint8_t *b, uint8_t *c,
                                  uint8_t *va, uint8_t *scratch, uint32_t rows, uint32_t n, uint32_t k,
                                  uint32_t panel, uint32_t stride, hexrt_hmx_packed_profile_t *profile,
                                  bool serial_dma) {
    return hmx_packed_f16_dma64(ctx, a, b, c, va, scratch, rows, n, k, panel, stride,
                                HEXRT_VQ2D32_F16_GROUP_BYTES, HVX_UNPACK_VQ2D32_F16, profile, serial_dma);
}

static int hmx_ring_gemm_vq2d32_f16(hexrt_dsp_ctx_t *ctx, hexrt_hmx_ring_ctrl_t *ctrl,
                                    const uint8_t *weights, uint32_t weights_bytes,
                                    uint8_t *workspace, uint32_t workspace_bytes, uint32_t vtcm_limit) {
    const uint32_t m = ctrl->m, n = ctrl->n, k = ctrl->k;
    const uint32_t a = ctrl->a_off, b = ctrl->b_off, c = ctrl->c_off;
    if (!m || !n || !k || m > UINT32_MAX - 31U || n % 32 || k % HEXRT_VQ2D32_F16_GROUP_K)
        return AEE_EBADPARM;
    const uint32_t rows = (m + 31U) & ~31U;
    const uint64_t a_elems = (uint64_t)rows * k, c_elems = (uint64_t)rows * n;
    const uint32_t stride = (k / HEXRT_VQ2D32_F16_GROUP_K) * (HEXRT_VQ2D32_F16_GROUP_BYTES / 32U);
    const uint64_t payload = (uint64_t)n * stride;
    if (a_elems > workspace_bytes / 2 || c_elems > workspace_bytes / 2 ||
        !fits_hmx_bytes(a, 2 * a_elems, workspace_bytes) ||
        !fits_hmx_bytes(c, 2 * c_elems, workspace_bytes) ||
        (a < c + 2 * c_elems && c < a + 2 * a_elems) ||
        (b & 127U) || b > weights_bytes || payload + HEXRT_VQ2D32_F16_METADATA_BYTES > weights_bytes - b)
        return AEE_EBADPARM;

    const uint64_t fixed = 2 * a_elems + HMX_TILE_BYTES;
    const uint64_t per_col = 2 * (2ULL * (k + (uint64_t)rows) + stride);
    if (fixed >= vtcm_limit) return AEE_EBADPARM;
    const uint32_t max_fit = ((vtcm_limit - fixed) / per_col) & ~31U;
    uint32_t panel = ctrl->w4_flags;
    if (panel && (panel % 32 || panel > max_fit)) return AEE_EBADPARM;
    if (!panel) {
        // A larger panel amortizes worker launch and inter-panel barriers.
        uint32_t cap = (VQ2D32_DMA_PANEL_BYTES / stride) & ~31U;
        if (cap < 32) cap = 32;
        if (cap > 256) cap = 256;
        panel = max_fit < cap ? max_fit : cap;
    }
    if (panel > n) panel = n;
    if (!panel) return AEE_EBADPARM;

    int rc = start_hvx_workers(ctx);
    if (rc) return rc;
    hexrt_hmx_packed_profile_t stats = {0};
    hexrt_hmx_packed_profile_t *profile = ctrl->packed_profile ? &stats : NULL;
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    ctrl->dsp_qtimer_start = t0;

    // Stage the coherent arena's codebooks in temporary VTCM scratch.
    // vlut16(..., 0) selects the even halfwords of the expanded tables.
    uint16_t tables[2][64] __attribute__((aligned(128))) = {{0}};
    uint16_t *codebooks = (uint16_t *)(ctx->hmx_vtcm + 2 * a_elems);
    // The trailer is only 68 bytes. Read exactly the two 32-byte codebooks.
    volatile dma64_desc_t desc __attribute__((aligned(128)));
    const uint32_t dma_start = packed_timestamp(profile);
    dma64_start(&desc, codebooks, weights + b + payload, 64);
    if (!dma64_finish(&desc)) return AEE_EFAILED;
    if (profile) profile->dma_wait += packed_timestamp(profile) - dma_start;
    for (unsigned component = 0; component < 2; ++component)
        for (unsigned id = 0; id < 16; ++id)
            tables[component][2 * id] = codebooks[component * 16 + id];
    ctx->vq2d32_tables = tables;

    uint8_t *vtcm = ctx->hmx_vtcm;
    const bool ok = hmx_vq2d32_f16_dma64(ctx, workspace + a, weights + b, workspace + c,
                                         vtcm, vtcm + 2 * a_elems, rows, n, k, panel, stride, profile,
                                         ctrl->packed_profile == 2);
    ctx->vq2d32_tables = NULL;
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    if (profile) ctrl->packed_timing = stats;
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

static void start_q8_f16_unpack(hexrt_dsp_ctx_t *ctx, const uint8_t *src, uint8_t *dst, uint32_t tiles) {
    ctx->nvfp4_src = src;
    ctx->nvfp4_dst = dst;
    ctx->nvfp4_tiles = tiles;
    ctx->job_kind = HVX_UNPACK_Q8_F16;
    start_pool_job(ctx);
}

static bool hmx_q8_f16_dma64(hexrt_dsp_ctx_t *ctx, const uint8_t *a, const uint8_t *b, uint8_t *c,
                             uint8_t *va, uint8_t *scratch,
                             uint32_t rows, uint32_t n, uint32_t k, uint32_t panel) {
    uint32_t status;
    __asm__ volatile("%0 = dmpoll" : "=r"(status) :: "memory");
    if (status != DMA64_IDLE) return false;

    const uint32_t a_bytes = rows * k * sizeof(uint16_t);
    const uint32_t b_bytes = panel * k * sizeof(uint16_t);
    const uint32_t c_bytes = panel * rows * sizeof(uint16_t);
    const uint32_t compact_stride = (k / HEXRT_Q8_F16_TILE_K) * 36U;
    const uint32_t compact_bytes = panel * compact_stride;
    uint8_t *vb[2] = {scratch, scratch + b_bytes};
    uint8_t *vc[2] = {vb[1] + b_bytes, vb[1] + b_bytes + c_bytes};
    uint8_t *packed[2] = {vc[1] + c_bytes, vc[1] + c_bytes + compact_bytes};

    hmx_dma_chain_t dma = {.n = 0};
    hmx_dma_chain_add(&dma, va, a, a_bytes);
    hmx_dma_chain_add(&dma, packed[0], b, compact_bytes);
    if (!hmx_dma_chain_wait(&dma)) return false;

    if (panel < n) {
        hmx_dma_chain_add(&dma, packed[1], b + compact_bytes,
                          nvfp4_panel_cols(n, panel, panel) * compact_stride);
    }
    start_q8_f16_unpack(ctx, packed[0], vb[0], compact_bytes / HEXRT_Q8_F16_TILE_BYTES);
    wait_pool_job(ctx);
    if (!hmx_dma_chain_wait(&dma)) return false;

    uint32_t slot = 0, last_col = 0;
    for (uint32_t col = 0; col < n; col += panel, slot ^= 1) {
        const uint32_t cols = nvfp4_panel_cols(n, col, panel);
        const uint32_t next = col + cols;
        if (n - next > panel) {
            const uint32_t future = next + panel;
            hmx_dma_chain_add(&dma, packed[slot], b + (size_t)future * compact_stride,
                              nvfp4_panel_cols(n, future, panel) * compact_stride);
        }
        if (col && !write_nvfp4_panel(&dma, c, vc[slot ^ 1], rows, n, last_col, panel)) {
            hmx_dma_chain_wait(&dma);
            return false;
        }
        if (next < n) {
            const uint32_t next_bytes = nvfp4_panel_cols(n, next, panel) * compact_stride;
            start_q8_f16_unpack(ctx, packed[slot ^ 1], vb[slot ^ 1], next_bytes / HEXRT_Q8_F16_TILE_BYTES);
        }
        hmx_f16_gemm_panel(va, vb[slot], vc[slot], rows, cols, k);
        if (next < n) wait_pool_job(ctx);
        if (!hmx_dma_chain_wait(&dma)) return false;
        last_col = col;
    }
    bool ok = write_nvfp4_panel(&dma, c, vc[slot ^ 1], rows, n, last_col, n - last_col);
    return hmx_dma_chain_wait(&dma) && ok;
}

static int hmx_ring_gemm_q8_f16(hexrt_dsp_ctx_t *ctx, hexrt_hmx_ring_ctrl_t *ctrl,
                                const uint8_t *weights, uint32_t weights_bytes,
                                uint8_t *workspace, uint32_t workspace_bytes, uint32_t vtcm_limit) {
    const uint32_t m = ctrl->m, n = ctrl->n, k = ctrl->k;
    const uint32_t a = ctrl->a_off, b = ctrl->b_off, c = ctrl->c_off;
    if (!m || !n || !k || m > UINT32_MAX - 31 || n % HEXRT_Q8_F16_TILE_N || k % HEXRT_Q8_F16_TILE_K)
        return AEE_EBADPARM;
    const uint32_t rows = (m + 31U) & ~31U;
    const uint64_t a_elems = (uint64_t)rows * k, c_elems = (uint64_t)rows * n;
    const uint32_t compact_stride = (k / HEXRT_Q8_F16_TILE_K) * 36U;
    const uint64_t b_bytes = (uint64_t)n * compact_stride;
    if (a_elems > workspace_bytes / 2 || c_elems > workspace_bytes / 2 ||
        !fits_hmx_bytes(a, 2 * a_elems, workspace_bytes) ||
        !fits_hmx_bytes(c, 2 * c_elems, workspace_bytes) ||
        (a < c + 2 * c_elems && c < a + 2 * a_elems) ||
        (b & 127U) || b > weights_bytes || b_bytes > weights_bytes - b) return AEE_EBADPARM;

    const uint64_t fixed = 2 * a_elems + HMX_TILE_BYTES;
    const uint64_t per_col = 2 * (2ULL * (k + (uint64_t)rows) + compact_stride);
    if (fixed >= vtcm_limit) return AEE_EBADPARM;
    uint32_t max_fit = ((vtcm_limit - fixed) / per_col) & ~(HMX_TILE_DIM - 1);
    uint32_t panel = max_fit;
    if (ctrl->w4_flags && (ctrl->w4_flags % 32U == 0) && ctrl->w4_flags <= max_fit) {
        panel = ctrl->w4_flags;
    } else {
        const uint32_t cap = nvfp4_panel_cap(n, compact_stride);
        if (panel > cap) panel = cap;
    }
    if (panel > n) panel = n;
    if (!panel) return AEE_EBADPARM;

    int rc = start_hvx_workers(ctx);
    if (rc) return rc;
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    uint8_t *vtcm = ctx->hmx_vtcm;
    const bool ok = hmx_q8_f16_dma64(ctx, workspace + a, weights + b, workspace + c,
                                     vtcm, vtcm + 2 * a_elems, rows, n, k, panel);
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

static int hmx_ring_gemm_nvfp4(hexrt_dsp_ctx_t *ctx, hexrt_hmx_ring_ctrl_t *ctrl,
                              const uint8_t *weights, uint32_t weights_bytes,
                              uint8_t *workspace, uint32_t workspace_bytes, uint32_t vtcm_limit) {
    const uint32_t m = ctrl->m, n = ctrl->n, k = ctrl->k;
    const uint32_t a = ctrl->a_off, b = ctrl->b_off, c = ctrl->c_off;
    if (!m || !n || !k || m > UINT32_MAX - 31 || n % HEXRT_NVFP4_TILE_N || k % HEXRT_NVFP4_TILE_K)
        return AEE_EBADPARM;
    const uint32_t rows = (m + 31U) & ~31U;
    const uint64_t a_elems = (uint64_t)rows * k, c_elems = (uint64_t)rows * n;
    const uint32_t compact_stride = k / HEXRT_NVFP4_TILE_K * HEXRT_NVFP4_BLOCK_BYTES;
    const uint64_t b_bytes = (uint64_t)n * compact_stride;
    if (a_elems > workspace_bytes / 2 || c_elems > workspace_bytes / 2 ||
        !fits_hmx_bytes(a, 2 * a_elems, workspace_bytes) ||
        !fits_hmx_bytes(c, 2 * c_elems, workspace_bytes) ||
        (a < c + 2 * c_elems && c < a + 2 * a_elems) ||
        (b & 127U) || b > weights_bytes || b_bytes > weights_bytes - b) return AEE_EBADPARM;

    const uint64_t fixed = 2 * a_elems + HMX_TILE_BYTES;
    const uint64_t per_col = 2 * (2ULL * (k + (uint64_t)rows) + compact_stride);
    if (fixed >= vtcm_limit) return AEE_EBADPARM;
    uint32_t panel = ((vtcm_limit - fixed) / per_col) & ~(HMX_TILE_DIM - 1);
    // Cap the compact panel to balance DMA/HVX startup and overlap.
    const uint32_t max_panel = nvfp4_panel_cap(n, compact_stride);
    if (panel > max_panel) panel = max_panel;
    if (!panel) return AEE_EBADPARM;

    int rc = start_hvx_workers(ctx);
    if (rc) return rc;
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    uint8_t *vtcm = ctx->hmx_vtcm;
    const bool ok = hmx_nvfp4_dma64(ctx, workspace + a, weights + b, workspace + c,
                                   vtcm, vtcm + 2 * a_elems, rows, n, k, panel);
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

static bool moe_range_fits(uint32_t off, uint32_t len, uint32_t arena_bytes) {
    return !(off & 127U) && off <= arena_bytes && len <= arena_bytes - off;
}

/* Move a normal binary16 power of two into the HMX store. Small MoE
 * GGUF expert scales otherwise follow an FP16 store of very large raw sums. */
static uint32_t moe_store_shift(float scale) {
    uint32_t bits;
    memcpy(&bits, &scale, sizeof(bits));
    const uint32_t exponent = (bits >> 23) & 255U;
    if (exponent >= 127) return 0;
    const uint32_t shift = 127 - exponent;
    return shift > HEXRT_NVFP4_MAX_STORE_SHIFT ? HEXRT_NVFP4_MAX_STORE_SHIFT : shift;
}

static void set_hmx_store_shift(hexrt_dsp_ctx_t *ctx, uint32_t shift, uint32_t *active_shift) {
    if (*active_shift == shift) return;
    load_hmx_f16_bias((uint8_t *)ctx->hmx_vtcm + HMX_VTCM_BYTES - HMX_TILE_BYTES, (15U - shift) << 10);
    *active_shift = shift;
}

static bool moe_collect_routes(const hexrt_hmx_moe_params_t *params, uint32_t n_experts, uint32_t m,
                               uint32_t down_bytes, uint32_t weights_bytes, uint16_t *indices,
                               float *scales, uint16_t *route_tokens, uint8_t *masks,
                               uint32_t *routed_rows, uint32_t *max_rows) {
    uint32_t next = 0;
    uint8_t seen[HEXRT_HMX_MOE_MAX_TOKENS] = {0};
    for (uint32_t i = 0; i < n_experts; ++i) {
        const hexrt_hmx_moe_expert_t *e = &params->experts[i];
        if (!e->rows || e->rows > m || e->rows > m * HEXRT_HMX_MOE_TOP_K - next ||
            !moe_range_fits(e->gate_up_off, 2 * down_bytes, weights_bytes) ||
            !moe_range_fits(e->down_off, down_bytes, weights_bytes) ||
            !isfinite(e->gate_up_scale) || !isfinite(e->down_scale)) return false;
        const uint32_t down_shift = moe_store_shift(e->down_scale);
        for (uint32_t r = 0; r < e->rows; ++r, ++next) {
            const hexrt_hmx_moe_route_t route = params->routes[next];
            if (route.token >= m || route.slot >= HEXRT_HMX_MOE_TOP_K) return false;
            const uint32_t s = route.token * HEXRT_HMX_MOE_TOP_K + route.slot;
            const uint8_t slot_bit = 1U << route.slot;
            const float scale = (route.weight * e->down_scale) * (float)(1U << down_shift);
            if (seen[route.token] == i + 1 || (masks[route.token] & slot_bit) || !isfinite(scale)) return false;
            seen[route.token] = i + 1;
            masks[route.token] |= slot_bit;
            indices[s] = next;
            scales[s] = scale;
            route_tokens[next] = route.token;
        }
        if (e->rows > *max_rows) *max_rows = e->rows;
    }
    *routed_rows = next;
    return true;
}

/* Each FP8 B crouton holds two independently scaled groups. Multiply it
 * against separate low- and high-K16 views of A, using a signed readback.
 * A group's scale remains in the compact panel for the HVX reduction. */
static void hmx_nvfp4_fp8_partials(const nvfp4_fp8_job_t *j, const uint8_t *b, uint8_t *partials) {
    const uint32_t tiles = j->k / 32, a_stride = tiles * HMX_TILE_BYTES;
    for (uint32_t c = 0; c < j->cols / 32; ++c, b += tiles * 1024) {
        const uint8_t *a0 = (const uint8_t *)j->a, *a1 = (const uint8_t *)j->a_high;
        for (uint32_t r = 0; r < j->rows; r += 32, a0 += a_stride, a1 += a_stride) {
            for (uint32_t t = 0; t < tiles; ++t) {
                const uint8_t *w = b + t * 1024;
                __asm__ volatile(
                    "mxclracc.hf\n\t"
                    "{ activation.hf = mxmem(%0,%4):deep\n\t weight.f8 = mxmem(%2,%5) }\n\t"
                    "cvt.hf = acc(%6)\n\t mxmem(%3,%7) = cvt\n\t"
                    "mxclracc.hf\n\t"
                    "{ activation.hf = mxmem(%1,%4):deep\n\t weight.f8 = mxmem(%2,%5) }\n\t"
                    "cvt.hf = acc(%6)\n\t mxmem(%8,%7) = cvt"
                    :: "r"(a0 + t * HMX_TILE_BYTES), "r"(a1 + t * HMX_TILE_BYTES), "r"(w),
                       "r"(partials), "r"(2047), "r"(1023), "r"(2), "r"(0),
                       "r"(partials + HMX_TILE_BYTES) : "memory");
                partials += 2 * HMX_TILE_BYTES;
            }
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

static bool hmx_nvfp4_fp8_projection(hexrt_dsp_ctx_t *ctx, const nvfp4_moe_job_t *moe, const uint8_t *weights,
                                    uint8_t *scratch, HVX_Vector *a_high, uint32_t n, uint32_t k,
                                    uint32_t panel, uint32_t shift, bool gate) {
    nvfp4_fp8_job_t job = {
        .a = gate ? moe->a : moe->hidden, .a_high = a_high, .out = moe->projection,
        .m = moe->m, .rows = moe->rows, .n = n, .k = k, .shift = shift,
    };
    ctx->fp8 = &job;
    const uint32_t stride = k / 64 * HEXRT_NVFP4_BLOCK_BYTES, compact = panel * stride;
    uint8_t *packed[2] = {scratch, scratch + compact};
    uint8_t *b = scratch + ((2 * compact + HMX_TILE_BYTES - 1) & ~(HMX_TILE_BYTES - 1));
    uint8_t *partials = b + panel * k;
    hmx_dma_chain_t dma = {.n = 0};
    hmx_dma_chain_add(&dma, packed[0], weights, compact);
    dispatch_pool(ctx);  // Pack X or apply SiTU as the first compact panel arrives.
    ctx->job_kind = HVX_NVFP4_FP8_SPLIT_A;
    dispatch_pool(ctx);
    uint16_t max_abs = 0;
    for (unsigned tid = 0; tid < N_HVX_WORKERS; ++tid)
        if (job.max_abs[tid] > max_abs) max_abs = job.max_abs[tid];
    // Worst unscaled K16 dot is 96 * max_abs. Read back at unit gain for
    // |A| <= 512, then give up one bit of gain per activation exponent.
    const uint32_t exponent = max_abs >> 10;
    const uint32_t gain_shift = exponent > 23 ? exponent - 23 : 0;
    job.inverse_gain = (float)(1U << gain_shift);
    load_hmx_f16_bias((uint8_t *)ctx->hmx_vtcm + HMX_VTCM_BYTES - HMX_TILE_BYTES, (23U - gain_shift) << 10);
    bool ok = hmx_dma_chain_wait(&dma);
    for (uint32_t col = 0, slot = 0; ok && col < n; col += panel, slot ^= 1) {
        job.col = col;
        job.cols = nvfp4_panel_cols(n, col, panel);
        job.compact = (const HVX_Vector *)packed[slot];
        job.partials = (const HVX_Vector *)partials;
        const uint32_t next = col + job.cols;
        if (next < n)
            hmx_dma_chain_add(&dma, packed[slot ^ 1], weights + (size_t)next * stride,
                              nvfp4_panel_cols(n, next, panel) * stride);
        ctx->job_kind = HVX_NVFP4_FP8_UNPACK;
        ctx->nvfp4_src = packed[slot];
        ctx->nvfp4_dst = b;
        ctx->nvfp4_tiles = job.cols * stride / HEXRT_NVFP4_TILE_BYTES;
        dispatch_pool(ctx);
        hmx_nvfp4_fp8_partials(&job, b, partials);
        ctx->job_kind = HVX_NVFP4_FP8_REDUCE;
        dispatch_pool(ctx);
        ok = hmx_dma_chain_wait(&dma);
    }
    ctx->fp8 = NULL;
    return ok;
}

static uint32_t nvfp4_fp8_panel(uint32_t n, uint32_t k, uint32_t rows, uint32_t limit) {
    const uint32_t stride = k / 64 * HEXRT_NVFP4_BLOCK_BYTES;
    const uint32_t per_col = 2 * stride + k + rows * (k / 16) * sizeof(uint16_t);
    uint32_t cols = (limit > HMX_TILE_BYTES ? (limit - HMX_TILE_BYTES) / per_col : 0) & ~31U;
    const uint32_t cap = nvfp4_panel_cap(n, stride);
    return cols < cap ? cols : cap;
}

static uint32_t nvfp4_fp8_scratch(uint32_t panel, uint32_t k, uint32_t rows) {
    const uint32_t compact = 2 * panel * (k / 64 * HEXRT_NVFP4_BLOCK_BYTES);
    const uint32_t aligned = (compact + HMX_TILE_BYTES - 1) & ~(HMX_TILE_BYTES - 1);
    return aligned + panel * (k + rows * (k / 16) * sizeof(uint16_t));
}

static bool hmx_moe_nvfp4_run(hexrt_dsp_ctx_t *ctx, const hexrt_hmx_moe_params_t *params,
                              const uint8_t *weights, const uint8_t *x, uint8_t *y,
                              uint32_t n_experts, nvfp4_moe_job_t *j,
                              uint8_t *scratch, uint32_t gu_panel, uint32_t down_panel, HVX_Vector *a_high) {
    uint32_t status;
    __asm__ volatile("%0 = dmpoll" : "=r"(status) :: "memory");
    if (status != DMA64_IDLE) return false;
    const uint32_t m = j->m, embd = j->embd, ff = j->ff;
    const uint32_t x_bytes = m * embd * sizeof(uint16_t);
    volatile dma64_desc_t desc __attribute__((aligned(128)));
    dma64_start(&desc, (void *)j->x, x, x_bytes);
    if (!dma64_finish(&desc)) return false;

    ctx->moe = j;
    uint32_t active_shift = UINT32_MAX;
    HVX_Vector *routed = j->routed;
    for (uint32_t i = 0; i < n_experts; ++i) {
        const hexrt_hmx_moe_expert_t e = params->experts[i];
        j->m = e.rows;
        j->rows = (e.rows + 31U) & ~31U;
        const uint32_t gate_shift = moe_store_shift(e.gate_up_scale);
        j->scale = e.gate_up_scale * (float)(1U << gate_shift);
        if (a_high) {
            ctx->job_kind = HVX_MOE_PACK;
            if (!hmx_nvfp4_fp8_projection(ctx, j, weights + e.gate_up_off, scratch, a_high,
                                          2 * ff, embd, gu_panel, gate_shift, true)) return false;
            ctx->job_kind = HVX_MOE_SITU;
            if (!hmx_nvfp4_fp8_projection(ctx, j, weights + e.down_off, scratch, a_high,
                                          embd, ff, down_panel, moe_store_shift(e.down_scale), false)) return false;
        } else {
            set_hmx_store_shift(ctx, gate_shift, &active_shift);
            ctx->job_kind = HVX_MOE_PACK;
            if (!hmx_nvfp4_dma64(ctx, NULL, weights + e.gate_up_off, (uint8_t *)j->projection,
                                 (uint8_t *)j->a, scratch, j->rows, 2 * ff, embd, gu_panel)) return false;
            set_hmx_store_shift(ctx, moe_store_shift(e.down_scale), &active_shift);
            ctx->job_kind = HVX_MOE_SITU;
            if (!hmx_nvfp4_dma64(ctx, NULL, weights + e.down_off, (uint8_t *)j->projection,
                                 (uint8_t *)j->hidden, scratch, j->rows, embd, ff, down_panel)) return false;
        }
        ctx->job_kind = HVX_MOE_SCATTER;
        dispatch_pool(ctx);
        j->routed += e.rows * embd / 64;
        j->tokens += e.rows;
    }

    j->m = m;
    j->routed = routed;
    ctx->job_kind = HVX_MOE_REDUCE;
    dispatch_pool(ctx);
    __asm__ volatile("barrier" ::: "memory");
    dma64_start(&desc, y, j->y, 2 * x_bytes);
    return dma64_finish(&desc);
}

static inline void dma64_fill(volatile dma64_desc_t *desc, void *dst, const void *src, uint32_t bytes) {
    *desc = (dma64_desc_t){
        .control = bytes | DMA64_2D | DMA64_BYPASS_CACHES,
        .src = (uintptr_t)src,
        .dst = (uintptr_t)dst,
        .type = DMA64_TYPE_2D_24BIT,
        .width_rows_lo = bytes | (1U << 24),
        .stride_rows_hi = bytes << 8,
    };
}

static inline void dma64_link(volatile dma64_desc_t *tail, volatile dma64_desc_t *desc) {
    __asm__ volatile("release(%1):at\n\tdmlink(%0, %1)" :: "r"(tail), "r"(desc) : "memory");
}

#define MOE_HVX_STALL_TICKS (19200000ULL / 5)

/* The RPC thread is the DMA proxy: one in-order DMA64 chain feeds the VTCM
 * slot ring as far ahead as the workers release slots. A descriptor's done
 * bit publishes its item. */
static bool moe_hvx_stream(hexrt_dsp_ctx_t *ctx, const moe_hvx_job_t *j, const uint8_t *x, uint32_t x_bytes) {
    const uint32_t n = j->n_items, ns = j->n_slots;
    volatile dma64_desc_t *xdesc = &ctx->hvx_x_desc;
    dma64_fill(xdesc, (void *)j->xraw, x, x_bytes);
    __asm__ volatile("release(%0):at\n\tdmstart(%0)" :: "r"(xdesc) : "memory");
    volatile dma64_desc_t *tail = xdesc;
    bool x_done = false;
    uint32_t issued = 0, ready = 0;
    uint64_t last = HAP_perf_get_qtimer_count();
    while (ready < n) {
        bool progress = false;
        while (issued < n &&
               atomic_load_explicit(&ctx->hvx_slot_free[issued % ns], memory_order_acquire) >= issued) {
            bool gu;
            uint32_t e, local;
            moe_hvx_item(j, issued, &gu, &e, &local);
            const uint32_t slot = issued % ns;
            uint8_t *dst = j->ring + slot * j->slot_bytes;
            volatile dma64_desc_t *d = &ctx->hvx_desc[slot];
            if (j->flags & HEXRT_MOE_HVX_COMPUTE_ONLY) {
                // Probe: reuse whatever the slot holds; the activation DMA marks it done.
                ctx->hvx_last[slot] = xdesc;
                ++issued;
                progress = true;
                continue;
            }
            if (gu) {
                const uint32_t strip = j->gu_strip_bytes;
                const uint8_t *src = j->weights + ctx->hvx_gu_off[e] + local * strip;
                // Descriptor 9 packs the destination stride in control[23:0].
                *d = (dma64_desc_t){
                    .control = strip | DMA64_2D | DMA64_BYPASS_CACHES,
                    .src = (uintptr_t)src, .dst = (uintptr_t)dst,
                    .type = DMA64_TYPE_2D_24BIT, .width_rows_lo = strip | (2U << 24),
                    .stride_rows_hi = (j->gu_items * strip) << 8,
                };
            } else {
                const uint32_t first = local * MOE_HVX_D_STRIPS;
                const uint32_t strips = j->d_strips - first < MOE_HVX_D_STRIPS ? j->d_strips - first : MOE_HVX_D_STRIPS;
                dma64_fill(d, dst, j->weights + ctx->hvx_d_off[e] + first * j->d_strip_bytes,
                           strips * j->d_strip_bytes);
            }
            dma64_link(tail, d);
            tail = d;
            ctx->hvx_last[slot] = tail;
            ++issued;
            progress = true;
        }
        if (!x_done && (xdesc->control & DMA64_DONE)) {
            x_done = true;
            atomic_store_explicit(&ctx->hvx_x_ready, 1, memory_order_release);
            progress = true;
        }
        while (x_done && ready < issued && (ctx->hvx_last[ready % ns]->control & DMA64_DONE)) {
            atomic_store_explicit(&ctx->hvx_ready, ++ready, memory_order_release);
            progress = true;
        }
        const uint64_t now = HAP_perf_get_qtimer_count();
        if (progress) {
            last = now;
        } else {
            uint32_t status;
            __asm__ volatile("%0 = dmpoll" : "=r"(status) :: "memory");
            if (((now - last) & ((1ULL << 56) - 1)) > MOE_HVX_STALL_TICKS) {
                atomic_store_explicit(&ctx->hvx_abort, 1, memory_order_release);
                return false;
            }
        }
    }
    uint32_t status;
    __asm__ volatile("%0 = dmwait" : "=r"(status) :: "memory");
    return status == DMA64_IDLE;
}

/* Returns AEE_ENOMEMORY when the layout does not fit so the caller can use HMX. */
static int moe_hvx_run(hexrt_dsp_ctx_t *ctx, const hexrt_hmx_moe_params_t *params, uint32_t n_experts,
                       const uint8_t *weights, const uint8_t *x, uint8_t *y, uint32_t m, uint32_t embd,
                       uint32_t ff, uint32_t routed_rows, const uint8_t *masks, uint32_t vtcm_limit,
                       uint32_t flags, uint32_t max_rows) {
    const uint32_t blocks_e = embd / 64, blocks_f = ff / 64;
    const uint32_t gu_strip = blocks_e * HEXRT_NVFP4_TILE_BYTES, d_strip = blocks_f * HEXRT_NVFP4_TILE_BYTES;
    const uint32_t d_strips = embd / 32;
    const uint32_t slot_bytes = 2 * gu_strip > MOE_HVX_D_STRIPS * d_strip ? 2 * gu_strip : MOE_HVX_D_STRIPS * d_strip;
    const uint32_t x_bytes = (m * embd * sizeof(uint16_t) + 127U) & ~127U;
    const bool i16 = flags & HEXRT_MOE_HVX_I16;
    const uint32_t xs_bytes = i16 ? m * (embd / 16) * sizeof(moe_hvx_i16_group_t)
                                  : m * (embd / 2) * sizeof(HVX_Vector);
    const uint32_t hs_bytes = i16 ? MOE_HVX_HIDDEN_BUFS * (ff / 16) * sizeof(moe_hvx_i16_group_t)
                                  : MOE_HVX_HIDDEN_BUFS * max_rows * ff * sizeof(HVX_Vector);
    const uint32_t routed_bytes = routed_rows * embd * sizeof(float);
    const uint32_t y_bytes = m * embd * sizeof(float);
    const uint32_t fixed = x_bytes + xs_bytes + hs_bytes + routed_bytes + y_bytes;
    const uint32_t limit = vtcm_limit - HMX_TILE_BYTES;
    if (fixed >= limit) return AEE_ENOMEMORY;
    uint32_t n_slots = (limit - fixed) / slot_bytes;
    if (n_slots > MOE_HVX_MAX_SLOTS) n_slots = MOE_HVX_MAX_SLOTS;
    if (n_slots < 4) return AEE_ENOMEMORY;

    uint8_t *vtcm = ctx->hmx_vtcm;
    moe_hvx_job_t job = {
        .weights = weights,
        .xraw = vtcm,
        .xs = (HVX_Vector *)(vtcm + x_bytes),
        .hs = (HVX_Vector *)(vtcm + x_bytes + xs_bytes),
        .xi = (void *)(vtcm + x_bytes),
        .hi = (void *)(vtcm + x_bytes + xs_bytes),
        .routed = (HVX_Vector *)(vtcm + x_bytes + xs_bytes + hs_bytes),
        .y = (HVX_Vector *)(vtcm + x_bytes + xs_bytes + hs_bytes + routed_bytes),
        .ring = vtcm + fixed,
        .route_tokens = ctx->moe_tokens, .indices = ctx->moe_indices, .masks = masks,
        .m = m, .embd = embd, .ff = ff, .n_experts = n_experts,
        .gu_items = ff / 32, .d_items = (d_strips + MOE_HVX_D_STRIPS - 1) / MOE_HVX_D_STRIPS,
        .d_strips = d_strips, .slot_bytes = slot_bytes, .n_slots = n_slots,
        .gu_strip_bytes = gu_strip, .d_strip_bytes = d_strip, .flags = flags, .hidden_rows = max_rows,
    };
    job.n_items = n_experts * (job.gu_items + job.d_items);

    // Copy descriptors out of the uncached control map once. The 8 workers
    // hold every HVX context, so this RPC-thread code must stay scalar.
    uint32_t next = 0;
    #pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t i = 0; i < n_experts; ++i) {
        const hexrt_hmx_moe_expert_t e = params->experts[i];
        ctx->hvx_gu_off[i] = e.gate_up_off;
        ctx->hvx_d_off[i] = e.down_off;
        ctx->hvx_rows[i] = e.rows;
        ctx->hvx_first[i] = next;
        ctx->hvx_gscale[i] = e.gate_up_scale;
        #pragma clang loop vectorize(disable) interleave(disable)
        for (uint32_t r = 0; r < e.rows; ++r, ++next)
            ctx->hvx_route_scale[next] = (params->routes[next].weight * e.down_scale) * (1.0f / MOE_HVX_HIDDEN_SCALE);
        atomic_store_explicit(&ctx->hvx_gu_done[i], 0, memory_order_relaxed);
        atomic_store_explicit(&ctx->hvx_d_done[i], 0, memory_order_relaxed);
    }
    #pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t s = 0; s < n_slots; ++s)
        atomic_store_explicit(&ctx->hvx_slot_free[s], s, memory_order_relaxed);
    atomic_store_explicit(&ctx->hvx_claim, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->hvx_ready, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->hvx_done, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->hvx_sync, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->hvx_abort, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->hvx_x_ready, 0, memory_order_relaxed);

    uint32_t status;
    __asm__ volatile("%0 = dmpoll" : "=r"(status) :: "memory");
    if (status != DMA64_IDLE) return AEE_EFAILED;
    ctx->hvx = &job;
    ctx->job_kind = HVX_MOE_GEMV;
    start_pool_job(ctx);
    bool ok = moe_hvx_stream(ctx, &job, x, m * embd * sizeof(uint16_t));
    wait_pool_job(ctx);
    ctx->hvx = NULL;
    if (!ok) return AEE_EFAILED;
    __asm__ volatile("barrier" ::: "memory");
    volatile dma64_desc_t desc __attribute__((aligned(128)));
    dma64_start(&desc, y, job.y, y_bytes);
    return dma64_finish(&desc) ? AEE_SUCCESS : AEE_EFAILED;
}

static int power_set_dcvs(hexrt_dsp_ctx_t *ctx, uint32_t mode, uint32_t latency) {
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = (mode & HEXRT_POWER_PERF_MODE) ? TRUE : FALSE;
    req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    const HAP_dcvs_voltage_corner_t core = (mode & HEXRT_POWER_CORE_L3) ? HAP_DCVS_VCORNER_TURBO_L3 : HAP_DCVS_VCORNER_MAX;
    const HAP_dcvs_voltage_corner_t bus = (mode & HEXRT_POWER_BUS_L3) ? HAP_DCVS_VCORNER_TURBO_L3 : HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = core;
    req.dcvs_v3.core_params.max_corner = core;
    req.dcvs_v3.core_params.target_corner = core;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = bus;
    req.dcvs_v3.bus_params.max_corner = bus;
    req.dcvs_v3.bus_params.target_corner = bus;
    req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = (mode & HEXRT_POWER_LPM_ALL) ? HAP_DCVS_LPM_ENABLE_ALL : HAP_DCVS_LPM_LEVEL1;
    if (mode & HEXRT_POWER_LATENCY) {
        req.dcvs_v3.set_latency = TRUE;
        req.dcvs_v3.latency = latency ? latency : 1;
    }
    return HAP_power_set(ctx, &req);
}

static int hmx_ring_power(hexrt_dsp_ctx_t *ctx, hexrt_hmx_ring_ctrl_t *ctrl) {
    const uint32_t mode = ctrl->a_off, bus_mbps = ctrl->b_off, latency = ctrl->c_off;
    uint32_t failed = 0;
    if (mode & (HEXRT_POWER_DEFAULT | HEXRT_POWER_LATENCY | HEXRT_POWER_CORE_L3 | HEXRT_POWER_BUS_L3 |
                HEXRT_POWER_LPM_ALL | HEXRT_POWER_PERF_MODE)) {
        if (power_set_dcvs(ctx, mode, latency)) failed |= 1;
    }
    if (mode & HEXRT_POWER_BUS_BW) {
        HAP_power_request_t req;
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_mips_bw;
        req.mips_bw.set_mips = TRUE;
        req.mips_bw.mipsPerThread = 0xffffffffU / 10;
        req.mips_bw.mipsTotal = 0xffffffffU;
        req.mips_bw.set_bus_bw = TRUE;
        req.mips_bw.bwBytePerSec = (uint64)bus_mbps * 1000000ULL;
        req.mips_bw.busbwUsagePercentage = 100;
        if (HAP_power_set(ctx, &req)) failed |= 2;
    }
    static const HAP_Power_response_type clocks[] = {
        HAP_power_get_clk_Freq, HAP_power_get_hmx_core_clk_Freq, HAP_power_get_dma_core_clk_Freq,
    };
    uint32_t *out[] = {&ctrl->m, &ctrl->n, &ctrl->k};
    for (unsigned i = 0; i < 3; ++i) {
        HAP_power_response_t r = {.type = clocks[i]};
        if (HAP_power_get(ctx, &r)) {
            failed |= 4U << i;
            *out[i] = 0;
        } else {
            *out[i] = r.clkFreqHz;
        }
    }
    HAP_power_response_t bw = {.type = HAP_power_get_max_bus_bw};
    if (HAP_power_get(ctx, &bw)) failed |= 32;
    HAP_power_response_t mips = {.type = HAP_power_get_max_mips};
    if (HAP_power_get(ctx, &mips)) failed |= 64;
    HAP_power_response_t dcvs = {.type = HAP_power_get_dcvsEnabled};
    if (HAP_power_get(ctx, &dcvs)) failed |= 128;
    ctrl->dsp_pcycles = bw.max_bus_bw;
    ctrl->dsp_qtimer_ticks = ((uint64_t)mips.max_mips << 32) | (dcvs.dcvsEnabled ? 1U : 0U);
    ctrl->c_off = failed | ((uint32_t)(ctx->power_rc != 0) << 8);
    return AEE_SUCCESS;
}

static int hmx_ring_moe_nvfp4(hexrt_dsp_ctx_t *ctx, hexrt_hmx_ring_ctrl_t *ctrl, uint32_t ctrl_bytes,
                             const uint8_t *weights, uint32_t weights_bytes,
                             uint8_t *workspace, uint32_t workspace_bytes, uint32_t vtcm_limit) {
    const uint32_t m = ctrl->m, embd = ctrl->n, ff = ctrl->k, n_experts = ctrl->b_off;
    if (ctrl_bytes < HEXRT_HMX_RING_CTRL_BYTES || !m || m > HEXRT_HMX_MOE_MAX_TOKENS ||
        !embd || embd > HEXRT_HMX_MOE_MAX_EMBD || embd % HEXRT_NVFP4_TILE_K ||
        !ff || ff > HEXRT_HMX_MOE_MAX_FF || ff % HEXRT_NVFP4_TILE_K ||
        !n_experts || n_experts > HEXRT_HMX_MOE_MAX_EXPERTS) return AEE_EBADPARM;
    const uint32_t x_bytes = m * embd * sizeof(uint16_t);
    const uint32_t a = ctrl->a_off, c = ctrl->c_off;
    if (!moe_range_fits(a, x_bytes, workspace_bytes) || !moe_range_fits(c, 2 * x_bytes, workspace_bytes) ||
        (a < c + 2 * x_bytes && c < a + x_bytes)) return AEE_EBADPARM;

    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    const hexrt_hmx_moe_params_t *params = (const void *)(ctrl + 1);
    const uint32_t gu_stride = embd / HEXRT_NVFP4_TILE_K * HEXRT_NVFP4_BLOCK_BYTES;
    const uint32_t down_stride = ff / HEXRT_NVFP4_TILE_K * HEXRT_NVFP4_BLOCK_BYTES;
    uint32_t gu_panel = nvfp4_panel_cap(2 * ff, gu_stride);
    uint32_t down_panel = nvfp4_panel_cap(embd, down_stride);
    uint16_t *indices = ctx->moe_indices;
    uint16_t *route_tokens = ctx->moe_tokens;
    float *scales = ctx->moe_scales;
    uint8_t masks[HEXRT_HMX_MOE_MAX_TOKENS] = {0};
    uint32_t routed_rows = 0, max_rows = 0;
    if (!moe_collect_routes(params, n_experts, m, embd * down_stride, weights_bytes, indices, scales,
                            route_tokens, masks, &routed_rows, &max_rows)) return AEE_EBADPARM;
    const uint32_t flags = ctrl->moe_flags;
    // Auto uses fixed-point HVX for single-row experts. Explicit HVX modes
    // retain their own arithmetic and row limits.
    const uint32_t hvx_rows = (flags & HEXRT_MOE_FORCE_HVX) && !(flags & HEXRT_MOE_HVX_I16)
        ? HEXRT_MOE_HVX_MAX_ROWS : HEXRT_MOE_HVX_AUTO_ROWS;
    const bool hvx_eligible = !(flags & (HEXRT_MOE_FORCE_HMX | HEXRT_MOE_HMX_FP8)) && max_rows <= hvx_rows &&
                              m <= HEXRT_MOE_HVX_MAX_TOKENS;
    if ((flags & HEXRT_MOE_FORCE_HVX) && !hvx_eligible) return AEE_EBADPARM;
    if (hvx_eligible) {
        int rc = start_hvx_workers(ctx);
        if (rc) return rc;
        const uint32_t hvx_flags = flags ? flags : HEXRT_MOE_HVX_I16;
        rc = moe_hvx_run(ctx, params, n_experts, weights, workspace + a, workspace + c, m, embd, ff,
                         routed_rows, masks, vtcm_limit, hvx_flags, max_rows);
        if (rc != (int)AEE_ENOMEMORY || (flags & HEXRT_MOE_FORCE_HVX)) {
            ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
            ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
            return rc;
        }
    }
    const uint32_t rows = (max_rows + 31U) & ~31U;
    const uint32_t projection_dim = embd > 2 * ff ? embd : 2 * ff;
    const bool fp8 = flags & HEXRT_MOE_HMX_FP8;
    const uint32_t extra_a = fp8 ? 2 * rows * (embd > ff ? embd : ff) : 0;
    const uint32_t hmx_bytes = 2 * rows * (embd + ff + projection_dim) + extra_a;
    const uint32_t routed_bytes = 2 * routed_rows * embd;
    uint32_t gu_scratch = 2 * gu_panel * (2 * embd + gu_stride);
    uint32_t down_scratch = 2 * down_panel * (2 * ff + down_stride);
    if (fp8) {
        const uint32_t fixed = hmx_bytes + HMX_TILE_BYTES + 2 * x_bytes;
        if (fixed >= vtcm_limit) return AEE_ENOMEMORY;
        gu_panel = nvfp4_fp8_panel(2 * ff, embd, rows, vtcm_limit - fixed);
        down_panel = nvfp4_fp8_panel(embd, ff, rows, vtcm_limit - fixed);
        if (!gu_panel || !down_panel) return AEE_ENOMEMORY;
        gu_scratch = nvfp4_fp8_scratch(gu_panel, embd, rows);
        down_scratch = nvfp4_fp8_scratch(down_panel, ff, rows);
    }
    const uint32_t scratch_bytes = gu_scratch > down_scratch ? gu_scratch : down_scratch;
    // The two HMX projections reuse C and the streaming panels.
    const uint32_t fixed_bytes = hmx_bytes + scratch_bytes + HMX_TILE_BYTES;
    const bool resident = fixed_bytes + routed_bytes + 3 * x_bytes <= vtcm_limit;
    uint8_t *vtcm = ctx->hmx_vtcm;
    uint8_t *scratch = vtcm + hmx_bytes;
    uint8_t *io = scratch + scratch_bytes;
    uint8_t *routed = io;
    uint8_t *output;
    if (resident) {
        io += routed_bytes;
        output = io + x_bytes;
    } else {
        // Once the experts finish, Y can reuse the VTCM occupied by X.
        const uint32_t spill_off = a + x_bytes > c + 2 * x_bytes ? a + x_bytes : c + 2 * x_bytes;
        if (fixed_bytes + 2 * x_bytes > vtcm_limit ||
            !moe_range_fits(spill_off, routed_bytes, workspace_bytes)) return AEE_ENOMEMORY;
        routed = workspace + spill_off;
        output = io;
    }
    nvfp4_moe_job_t job = {
        .a = (void *)vtcm,
        .hidden = (void *)(vtcm + 2 * rows * embd),
        .projection = (void *)(vtcm + 2 * rows * (embd + ff)),
        .routed = (void *)routed,
        .x = (void *)io,
        .y = (void *)output,
        .tokens = route_tokens, .route_indices = indices, .route_scales = scales, .route_masks = masks,
        .m = m, .embd = embd, .ff = ff,
    };
    int rc = start_hvx_workers(ctx);
    if (rc) return rc;
    const bool ok = hmx_moe_nvfp4_run(ctx, params, weights, workspace + a, workspace + c, n_experts,
                                     &job, scratch, gu_panel, down_panel,
                                     fp8 ? (HVX_Vector *)(scratch - extra_a) : NULL);
    ctx->moe = NULL;
    // A later command may DMA through the same workspace. Spill lines are dead.
    if (!resident) {
        rc = qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)routed, routed_bytes,
                                  QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return rc ? rc : ok ? AEE_SUCCESS : AEE_EFAILED;
}

/* Protect packed B and the padded activation tile row from streaming GEMMs
 * until this VTCM lease ends. Draft I/O and C planes reuse the low workspace. */
#define DRAFT_WEIGHT_OFF (HMX_I8_TABLE_OFF - HEXRT_DRAFT_WEIGHT_BYTES)
#define DRAFT_A_OFF (DRAFT_WEIGHT_OFF - 64U * HEXRT_DRAFT_HIDDEN)
#define DRAFT_OUT_BYTES (HEXRT_DRAFT_OUTPUTS * sizeof(int32_t))
#define DRAFT_PLANES_OFF (HEXRT_DRAFT_HIDDEN + DRAFT_OUT_BYTES)

_Static_assert(DRAFT_A_OFF % HMX_TILE_BYTES == 0 && DRAFT_PLANES_OFF % HMX_TILE_BYTES == 0 &&
               DRAFT_PLANES_OFF + (HEXRT_DRAFT_OUTPUTS / 32) * HMX_I8_C_TILE <= DRAFT_A_OFF,
               "draft VTCM layout");

/* Only the draft commands enter these functions. The ring thread holds an
 * HVX128 context as well as HMX while draft weights are resident. */
static __attribute__((noinline)) void draft_zero_activation(uint8_t *tiles) {
    HVX_Vector zero = Q6_V_vzero();
    for (uint32_t i = 0; i < 64U * HEXRT_DRAFT_HIDDEN; i += sizeof(HVX_Vector))
        *(HVX_Vector *)(tiles + i) = zero;
}

static __attribute__((noinline)) void draft_pack_activation(uint8_t *tiles, const uint8_t *hidden) {
    HVX_Vector signs = Q6_V_vsplat_R(0x80808080U);
    HVX_VectorPred row0 = Q6_Q_vsetq_R(32);
    HVX_VectorPred row01 = Q6_Q_vsetq_R(64);
    HVX_Vector correction = Q6_V_vmux_QVV(row01, signs, Q6_V_vzero());
    for (uint32_t i = 0; i < HEXRT_DRAFT_HIDDEN; i += sizeof(HVX_Vector)) {
        HVX_Vector raw = Q6_V_vxor_VV(*(const HVX_Vector *)(hidden + i), signs);
        for (uint32_t offset = 0; offset < sizeof(HVX_Vector); offset += 32) {
            // Row 0 is hidden + 128. Row 1 is 128 for the zero-point term.
            *(HVX_Vector *)(tiles + ((i + offset) / 32) * HMX_I8_A_TILE) =
                Q6_V_vmux_QVV(row0, Q6_V_vror_VR(raw, offset), correction);
        }
    }
    __asm__ volatile("barrier" ::: "memory");
}

static __attribute__((noinline)) void draft_unpack_output(uint8_t *output, const uint8_t *planes) {
    for (uint32_t col = 0; col < HEXRT_DRAFT_OUTPUTS; col += 32, planes += HMX_I8_C_TILE) {
        HVX_Vector p0 = *(const HVX_Vector *)(planes + 0);
        HVX_Vector p1 = *(const HVX_Vector *)(planes + 2048);
        HVX_Vector p2 = *(const HVX_Vector *)(planes + 4096);
        HVX_Vector p3 = *(const HVX_Vector *)(planes + 6144);
        HVX_Vector lo = Q6_V_lo_W(Q6_W_vshuff_VVR(p1, p0, -1));
        HVX_Vector hi = Q6_V_lo_W(Q6_W_vshuff_VVR(p3, p2, -1));
        HVX_VectorPair rows = Q6_W_vshuff_VVR(hi, lo, -2);
        *(HVX_Vector *)(output + 4 * col) = Q6_Vw_vsub_VwVw(Q6_V_lo_W(rows), Q6_V_hi_W(rows));
    }
}

static int hmx_ring_lock_hvx(hexrt_dsp_ctx_t *ctx, bool *hvx_locked) {
    if (!*hvx_locked) {
        if (!ctx->n_hvx_workers) {
            int rc = vote_hvx_power(ctx, true);
            if (rc) return rc;
        }
        // On v81 QuRT configures the thread for scheduled 128-byte HVX.
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) {
            if (!ctx->n_hvx_workers) vote_hvx_power(ctx, false);
            return AEE_EBUSY;
        }
        *hvx_locked = true;
    }
    return AEE_SUCCESS;
}

static int hmx_ring_draft_load(hexrt_hmx_ring_ctrl_t *ctrl, const uint8_t *weights,
                               uint32_t weights_bytes, uint8_t *vtcm, bool *draft_loaded,
                               bool *hvx_locked, hexrt_dsp_ctx_t *ctx) {
    if (!fits_hmx_bytes(ctrl->b_off, HEXRT_DRAFT_WEIGHT_BYTES, weights_bytes)) return AEE_EBADPARM;
    uint32_t dma_status;
    __asm__ volatile("%0 = dmpoll" : "=r"(dma_status) :: "memory");
    if (dma_status != DMA64_IDLE) return AEE_EFAILED;
    int rc = hmx_ring_lock_hvx(ctx, hvx_locked);
    if (rc) return rc;
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    volatile dma64_desc_t desc __attribute__((aligned(128)));
    dma64_start(&desc, vtcm + DRAFT_WEIGHT_OFF, weights + ctrl->b_off, HEXRT_DRAFT_WEIGHT_BYTES);
    *draft_loaded = dma64_finish(&desc);
    if (*draft_loaded) draft_zero_activation(vtcm + DRAFT_A_OFF);
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return *draft_loaded ? AEE_SUCCESS : AEE_EFAILED;
}

static int hmx_ring_draft_i8(hexrt_hmx_ring_ctrl_t *ctrl, uint8_t *workspace, uint32_t workspace_bytes,
                             uint8_t *vtcm, bool draft_loaded, uint32_t *bias_op) {
    const uint32_t a = ctrl->a_off, c = ctrl->c_off;
    if (!draft_loaded) return AEE_EBADSTATE;
    if (!fits_hmx_bytes(a, HEXRT_DRAFT_HIDDEN, workspace_bytes) ||
        !fits_hmx_bytes(c, DRAFT_OUT_BYTES, workspace_bytes) ||
        (a < c + DRAFT_OUT_BYTES && c < a + HEXRT_DRAFT_HIDDEN)) return AEE_EBADPARM;
    uint32_t dma_status;
    __asm__ volatile("%0 = dmpoll" : "=r"(dma_status) :: "memory");
    if (dma_status != DMA64_IDLE) return AEE_EFAILED;

    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    if (*bias_op != HEXRT_HMX_RING_OP_GEMM_I8) {
        hmx_i8_load_bias(vtcm + HMX_I8_TABLE_OFF);
        *bias_op = HEXRT_HMX_RING_OP_GEMM_I8;
    }
    volatile dma64_desc_t desc __attribute__((aligned(128)));
    dma64_start(&desc, vtcm, workspace + a, HEXRT_DRAFT_HIDDEN);
    bool ok = dma64_finish(&desc);
    if (ok) {
        draft_pack_activation(vtcm + DRAFT_A_OFF, vtcm);
        hmx_i8_gemm_panel(vtcm + DRAFT_A_OFF, vtcm + DRAFT_WEIGHT_OFF, vtcm + DRAFT_PLANES_OFF,
                           64, HEXRT_DRAFT_OUTPUTS, HEXRT_DRAFT_HIDDEN);
        draft_unpack_output(vtcm + HEXRT_DRAFT_HIDDEN, vtcm + DRAFT_PLANES_OFF);
        __asm__ volatile("barrier" ::: "memory");
        dma64_start(&desc, workspace + c, vtcm + HEXRT_DRAFT_HIDDEN, DRAFT_OUT_BYTES);
        ok = dma64_finish(&desc);
    }
    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - p0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

/* True VTCM-Resident FlashAttention (op 17):
 * DMA64(Q_slab + K^T + V -> VTCM) -> HMX Q@K^T -> 8x HVX in-place Softmax -> HMX P@V -> DMA64(O_slab -> DDR).
 * Zero DDR traffic for S or P! Fits up to M_pad=256, T_kv<=4096, D<=256 inside 8 MiB VTCM! */
static int hmx_ring_flash_attn_f16(hexrt_dsp_ctx_t *ctx, hexrt_hmx_ring_ctrl_t *ctrl,
                                   const uint8_t *weights, uint32_t weights_bytes,
                                   uint8_t *workspace, uint32_t workspace_bytes, uint32_t vtcm_limit) {
    const uint32_t m_real = ctrl->m;
    const uint32_t kv_real = ctrl->n;
    const uint32_t d = ctrl->k;
    const uint32_t m_pad = (m_real + 31U) & ~31U;
    const uint32_t kv_pad = (kv_real + 31U) & ~31U;
    if (!m_real || !kv_real || !d || m_pad > 256U || kv_pad > 4096U || (d % 32U) != 0 || d > 256U) {
        return AEE_EBADPARM;
    }

    const uint32_t q_bytes  = m_pad * d * 2U;
    const uint32_t kv_bytes = kv_pad * d * 2U;
    const uint32_t s_bytes  = m_pad * kv_pad * 2U;
    const uint32_t o_bytes  = m_pad * d * 2U;

    const uint32_t q_off  = ctrl->a_off;
    const uint32_t kt_off = ctrl->b_off;
    const uint32_t v_off  = ctrl->w4_scale_off;
    const uint32_t o_off  = ctrl->c_off;

    if (((q_off | kt_off | v_off | o_off) & 2047U) != 0) return AEE_EBADPARM;
    if ((uint64_t)q_off + q_bytes > workspace_bytes || (uint64_t)o_off + o_bytes > workspace_bytes)
        return AEE_EBADPARM;
    if ((uint64_t)kt_off + kv_bytes > weights_bytes || (uint64_t)v_off + kv_bytes > weights_bytes)
        return AEE_EBADPARM;

    const uint32_t total_vtcm = q_bytes + kv_bytes + kv_bytes + s_bytes + o_bytes;
    /* Keep the identity/shift bias tile at the top of VTCM untouched. */
    if ((uint64_t)total_vtcm + HMX_TILE_BYTES > vtcm_limit) return AEE_ENOMEMORY;

    int rc = start_hvx_workers(ctx);
    if (rc) return rc;

    uint8_t *vtcm = (uint8_t *)ctx->hmx_vtcm;
    uint8_t *vq  = vtcm;
    uint8_t *vkt = vq + q_bytes;
    uint8_t *vv  = vkt + kv_bytes;
    uint8_t *vs  = vv + kv_bytes;
    uint8_t *vo  = vs + s_bytes;

    uint64_t c0 = HAP_perf_get_pcycles();
    uint64_t t0 = HAP_perf_get_qtimer_count();
    hexrt_hmx_packed_profile_t fa_stats = {0};
    const bool fa_prof = ctrl->packed_profile != 0;
    uint32_t ph = (uint32_t)t0;
#define FA_PHASE(field) do { if (fa_prof) { const uint32_t n_ = (uint32_t)HAP_perf_get_qtimer_count(); \
        fa_stats.field += n_ - ph; ph = n_; } } while (0)

    volatile dma64_desc_t descs[3] __attribute__((aligned(128)));
    /* 1. Chained single-launch DMA64 for Q_slab, K^T, V into VTCM (1 dmwait instead of 3!) */
    descs[0] = (dma64_desc_t){
        .next = (uint32_t)(uintptr_t)&descs[1],
        .control = q_bytes | DMA64_2D | DMA64_BYPASS_CACHES,
        .src = (uint32_t)(uintptr_t)(workspace + q_off),
        .dst = (uint32_t)(uintptr_t)vq,
        .type = DMA64_TYPE_2D_24BIT,
        .width_rows_lo = q_bytes | (1U << 24),
        .stride_rows_hi = q_bytes << 8,
    };
    descs[1] = (dma64_desc_t){
        .next = (uint32_t)(uintptr_t)&descs[2],
        .control = kv_bytes | DMA64_2D | DMA64_BYPASS_CACHES,
        .src = (uint32_t)(uintptr_t)(weights + kt_off),
        .dst = (uint32_t)(uintptr_t)vkt,
        .type = DMA64_TYPE_2D_24BIT,
        .width_rows_lo = kv_bytes | (1U << 24),
        .stride_rows_hi = kv_bytes << 8,
    };
    descs[2] = (dma64_desc_t){
        .next = 0,
        .control = kv_bytes | DMA64_2D | DMA64_BYPASS_CACHES,
        .src = (uint32_t)(uintptr_t)(weights + v_off),
        .dst = (uint32_t)(uintptr_t)vv,
        .type = DMA64_TYPE_2D_24BIT,
        .width_rows_lo = kv_bytes | (1U << 24),
        .stride_rows_hi = kv_bytes << 8,
    };
    __asm__ volatile("release(%0):at\n\tdmstart(%0)" :: "r"(&descs[0]) : "memory");
    if (!dma64_finish(&descs[2])) return AEE_EFAILED;
    FA_PHASE(dma_wait);

    /* 2. HMX FP16: S_slab[m_pad, kv_pad] = Q_slab[m_pad, d] @ K^T[d, kv_pad] (100% VTCM-resident!) */
    hmx_f16_gemm_panel(vq, vkt, vs, m_pad, kv_pad, d);
    FA_PHASE(hmx);

    /* 3. 8x HVX128 in-place Causal Mask + 2-pass Softmax directly in VTCM (S_slab -> unnormalized P_slab) */
    float row_sum[256] __attribute__((aligned(128)));
    flash_softmax_job_t sm_job = {
        .s_tiles = (HVX_Vector *)vs,
        .m_real = m_real,
        .m_pad = m_pad,
        .kv_real = kv_real,
        .kv_pad = kv_pad,
        .row_offset = ctrl->w4_zp_off,
        .is_causal = ctrl->w4_flags,
        .row_sum = row_sum,
    };
    ctx->job_kind = HVX_FLASH_SOFTMAX;
    ctx->flash_sm = &sm_job;
    dispatch_pool(ctx);
    FA_PHASE(hvx_span);

    /* Unnormalized P sums to <= kv_real, so O = P@V could exceed binary16 for uniform attention
     * with large |V|. Let the HMX store scale O by 2^-shift (exact), undone in phase 1. */
    float max_sum = 1.0f;
    for (uint32_t r = 0; r < m_real; ++r) if (row_sum[r] > max_sum) max_sum = row_sum[r];
    uint32_t shift = 0;
    while (shift < HEXRT_NVFP4_MAX_STORE_SHIFT && (float)(64U << shift) < max_sum) ++shift;
    uint32_t active_shift = 0;
    if (shift) set_hmx_store_shift(ctx, shift, &active_shift);

    /* 4. HMX FP16: O_slab[m_pad, d] = P_slab[m_pad, kv_pad] @ V[kv_pad, d] (100% VTCM-resident!) */
    hmx_f16_gemm_panel(vs, vv, vo, m_pad, d, kv_pad);
    if (shift) set_hmx_store_shift(ctx, 0, &active_shift);
    FA_PHASE(hmx);

    /* 4b. O[row] *= 2^shift / row_sum (the deferred softmax normalisation) on the small O slab */
    sm_job.phase = 1;
    sm_job.shift = shift;
    sm_job.d_tiles = d / 32U;
    sm_job.s_tiles = (HVX_Vector *)vo;
    dispatch_pool(ctx);
    ctx->flash_sm = NULL;
    FA_PHASE(hvx_span);

    /* 5. DMA64 O_slab back to DDR */
    dma64_start(&descs[0], workspace + o_off, vo, o_bytes);
    if (!dma64_finish(&descs[0])) return AEE_EFAILED;
    FA_PHASE(hvx_wait);
    ctrl->packed_timing = fa_stats;
#undef FA_PHASE

    ctrl->dsp_pcycles = HAP_perf_get_pcycles() - c0;
    ctrl->dsp_qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return AEE_SUCCESS;
}

AEEResult hexrt_dsp_hmx_ring_run(remote_handle64 handle, int32 ctrl_fd, uint32 ctrl_bytes,
                                int32 weights_fd, uint32 weights_bytes,
                                int32 workspace_fd, uint32 workspace_bytes) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)handle;
    if (!ctx || ctrl_bytes < sizeof(hexrt_hmx_ring_ctrl_t) || ctrl_fd == weights_fd ||
        ctrl_fd == workspace_fd || weights_fd == workspace_fd) return AEE_EBADPARM;

    int fds[2 + HEXRT_HMX_MAX_WEIGHT_ARENAS] = {ctrl_fd, weights_fd, workspace_fd};
    uint32_t sizes[2 + HEXRT_HMX_MAX_WEIGHT_ARENAS] = {ctrl_bytes, weights_bytes, workspace_bytes};
    const int prot[] = {HAP_PROT_READ | HAP_PROT_WRITE | HAP_MEM_CACHE_NON_SHARED,
                        HAP_PROT_READ, HAP_PROT_READ | HAP_PROT_WRITE};
    void *maps[2 + HEXRT_HMX_MAX_WEIGHT_ARENAS];
    unsigned mapped = 0, map_count = 3;
    int rc = AEE_SUCCESS;
    for (unsigned i = 0; i < map_count; ++i) {
        if (fds[i] < 0 || !sizes[i] || sizes[i] > INT32_MAX || (sizes[i] & 4095)) {
            rc = AEE_EBADPARM;
            goto done;
        }
        for (unsigned j = 0; j < i; ++j) {
            if (fds[j] == fds[i]) {
                rc = AEE_EBADPARM;
                goto done;
            }
        }
        void *addr = HAP_mmap2(NULL, sizes[i], prot[i < 3 ? i : 1], 0, fds[i], 0);
        if (!addr || addr == (void *)-1) {
            rc = AEE_ENOSUCHMAP;
            goto done;
        }
        maps[mapped++] = addr;
        if (i == 0) {
            const hexrt_hmx_ring_ctrl_t *header = addr;
            const uint32_t extra = header->extra_weights;
            if (extra >= HEXRT_HMX_MAX_WEIGHT_ARENAS) {
                rc = AEE_EBADPARM;
                goto done;
            }
            for (unsigned j = 0; j < extra; ++j) {
                fds[3 + j] = header->extra_weight_fd[j];
                sizes[3 + j] = header->extra_weight_bytes[j];
            }
            map_count += extra;
        }
    }

    hexrt_hmx_ring_ctrl_t *ctrl = maps[0];
    if (atomic_load_explicit(&ctrl->stop_flag, memory_order_acquire)) goto done;
    const bool cooperative = ctrl->cooperative != 0;
    uint8_t *vtcm = NULL;
    if (!cooperative) {
        rc = lock_hmx_job(ctx, HMX_VTCM_BYTES);
        if (rc) goto done;
        vtcm = ctx->hmx_vtcm;
        load_hmx_identity_bias(vtcm + HMX_VTCM_BYTES - HMX_TILE_BYTES);
    }
    const uint32_t ready = map_count > 3 ? 3 : cooperative ? 2 : 1;
    atomic_store_explicit(&ctrl->ready, ready, memory_order_release);

    uint32_t ack = 0, bias_op = HEXRT_HMX_RING_OP_GEMM_F16;
    uint32_t store_shift = 0;
    uint32_t w4_bias_shift = UINT32_MAX;
    bool draft_loaded = false, hvx_locked = false, nvfp4_workers = false;
    hmx_resident_a_t resident_a = {0};
    hmx_w4_resident_t w4_resident = {0};
    uint64_t last = HAP_perf_get_qtimer_count();
    while (!atomic_load_explicit(&ctrl->stop_flag, memory_order_acquire)) {
        uint32_t seq = atomic_load_explicit(&ctrl->cmd_seq, memory_order_acquire);
        if (seq != ack) {
            const uint32_t op = ctrl->op;
            ctrl->dsp_pcycles = ctrl->dsp_qtimer_ticks = 0;
            ctrl->dsp_qtimer_start = 0;
            if (op == HEXRT_HMX_RING_OP_POWER) {
                ctrl->status = hmx_ring_power(ctx, ctrl);
                goto acknowledge;
            }
            if (cooperative && op == HEXRT_HMX_RING_OP_YIELD) {
                if (nvfp4_workers) stop_hvx_workers(ctx);
                nvfp4_workers = false;
                ctrl->status = vtcm ? unlock_hmx_job(ctx, 0) : 0;
                vtcm = NULL;
                goto acknowledge;
            }
            if (cooperative && op != HEXRT_HMX_RING_OP_MOE_NVFP4) {
                ctrl->status = AEE_EBADPARM;
                goto acknowledge;
            }
            if (!vtcm) {
                ctrl->status = lock_hmx_job(ctx, HMX_VTCM_BYTES);
                if (ctrl->status) goto acknowledge;
                vtcm = ctx->hmx_vtcm;
                load_hmx_identity_bias(vtcm + HMX_VTCM_BYTES - HMX_TILE_BYTES);
            }
            const uint32_t vtcm_limit = draft_loaded ? DRAFT_A_OFF : HMX_VTCM_BYTES;
            const bool exact_i8 = op == HEXRT_HMX_RING_OP_GEMM_I8 || op == HEXRT_HMX_RING_OP_GEMM_I8_REUSE_A;
            const bool w4_grouped = op == HEXRT_HMX_RING_OP_GEMM_W4A8_GROUPED;
            const bool w4 = op == HEXRT_HMX_RING_OP_GEMM_W4A8 || w4_grouped;
            if (nvfp4_workers && (op == HEXRT_HMX_RING_OP_GEMM_I8_F16 || op == HEXRT_HMX_RING_OP_DRAFT_LOAD)) {
                stop_hvx_workers(ctx);
                nvfp4_workers = false;
            }
            if (!exact_i8) resident_a.m = 0;
            if (!w4) w4_resident.m = 0;
            if (op == HEXRT_HMX_RING_OP_GEMM_Q8_0 || op == HEXRT_HMX_RING_OP_GEMM_Q8_0_COMMON) {
                ctrl->status = hvx_locked ? qurt_hvx_unlock() : AEE_SUCCESS;
                if (!ctrl->status) {
                    hvx_locked = false;
                    ctrl->status = start_hvx_workers(ctx);
                    nvfp4_workers = ctx->n_hvx_workers != 0;
                }
                if (!ctrl->status)
                    ctrl->status = hmx_ring_gemm_q8_0(ctx, ctrl, maps[1], weights_bytes, maps[2],
                        workspace_bytes, vtcm, draft_loaded ? DRAFT_A_OFF : HMX_I8_BUDGET, &bias_op);
            } else if (w4) {
                ctrl->status = AEE_SUCCESS;
                if (w4_grouped && hvx_locked) {
                    ctrl->status = qurt_hvx_unlock();
                    if (!ctrl->status) hvx_locked = false;
                }
                if (w4_grouped && !ctrl->status) {
                    ctrl->status = start_hvx_workers(ctx);
                    nvfp4_workers = ctx->n_hvx_workers != 0;
                }
                if (!ctrl->status) {
                    if (bias_op != HEXRT_HMX_RING_OP_GEMM_W4A8) w4_bias_shift = UINT32_MAX;
                    bias_op = HEXRT_HMX_RING_OP_GEMM_W4A8;
                    ctrl->status = hmx_ring_gemm_w4a8(ctx, ctrl, maps[1], weights_bytes, maps[2],
                        workspace_bytes, vtcm, draft_loaded ? DRAFT_A_OFF : HMX_I8_BUDGET,
                        &w4_resident, &w4_bias_shift);
                }
                if (ctrl->status) w4_resident.m = 0;
            } else if (exact_i8 || op == HEXRT_HMX_RING_OP_GEMM_I8_F16) {
                const bool narrow = op == HEXRT_HMX_RING_OP_GEMM_I8_F16;
                if (bias_op != HEXRT_HMX_RING_OP_GEMM_I8) hmx_i8_load_bias(vtcm + HMX_I8_TABLE_OFF);
                bias_op = HEXRT_HMX_RING_OP_GEMM_I8;
                ctrl->status = narrow ? hmx_ring_lock_hvx(ctx, &hvx_locked) : AEE_SUCCESS;
                if (!ctrl->status) {
                    ctrl->status = hmx_ring_gemm_i8(ctrl, maps[1], weights_bytes, maps[2], workspace_bytes,
                                                   vtcm, draft_loaded ? DRAFT_A_OFF : HMX_I8_BUDGET, narrow, &resident_a);
                }
            } else if (op == HEXRT_HMX_RING_OP_GEMM_F16 || op == HEXRT_HMX_RING_OP_GEMM_NVFP4 ||
                       op == HEXRT_HMX_RING_OP_MOE_NVFP4 || op == HEXRT_HMX_RING_OP_GEMM_Q8_0_F16 ||
                       op == HEXRT_HMX_RING_OP_GEMM_Q4_0_F16 || op == HEXRT_HMX_RING_OP_GEMM_VQ2D32_F16 ||
                       op == HEXRT_HMX_RING_OP_FLASH_ATTN_F16) {
                if (op != HEXRT_HMX_RING_OP_MOE_NVFP4) {
                    const uint32_t shift = (op == HEXRT_HMX_RING_OP_GEMM_F16 || op == HEXRT_HMX_RING_OP_FLASH_ATTN_F16)
                        ? 0 : ctrl->nvfp4_store_shift;
                    if (shift > HEXRT_NVFP4_MAX_STORE_SHIFT) {
                        ctrl->status = AEE_EBADPARM;
                        goto acknowledge;
                    }
                    if (bias_op != HEXRT_HMX_RING_OP_GEMM_F16) store_shift = UINT32_MAX;
                    set_hmx_store_shift(ctx, shift, &store_shift);
                    bias_op = HEXRT_HMX_RING_OP_GEMM_F16;
                }
                if (op != HEXRT_HMX_RING_OP_GEMM_F16) {
                    ctrl->status = hvx_locked ? qurt_hvx_unlock() : AEE_SUCCESS;
                    if (!ctrl->status) {
                        hvx_locked = false;
                        if (op == HEXRT_HMX_RING_OP_MOE_NVFP4) {
                            bias_op = HEXRT_HMX_RING_OP_MOE_NVFP4;
                            const uint32_t arena = ctrl->weight_arena;
                            const uint32_t map = arena ? arena + 2 : 1;
                            ctrl->status = arena > map_count - 3 ? AEE_EBADPARM :
                                hmx_ring_moe_nvfp4(ctx, ctrl, ctrl_bytes, maps[map], sizes[map],
                                                  maps[2], workspace_bytes, vtcm_limit);
                        } else if (op == HEXRT_HMX_RING_OP_GEMM_Q8_0_F16) {
                            ctrl->status = hmx_ring_gemm_q8_f16(ctx, ctrl, maps[1], weights_bytes,
                                                               maps[2], workspace_bytes, vtcm_limit);
                        } else if (op == HEXRT_HMX_RING_OP_GEMM_Q4_0_F16) {
                            ctrl->status = hmx_ring_gemm_q4_f16(ctx, ctrl, maps[1], weights_bytes,
                                                               maps[2], workspace_bytes, vtcm_limit);
                        } else if (op == HEXRT_HMX_RING_OP_GEMM_VQ2D32_F16) {
                            ctrl->status = hmx_ring_gemm_vq2d32_f16(ctx, ctrl, maps[1], weights_bytes,
                                                                   maps[2], workspace_bytes, vtcm_limit);
                        } else if (op == HEXRT_HMX_RING_OP_FLASH_ATTN_F16) {
                            ctrl->status = hmx_ring_flash_attn_f16(ctx, ctrl, maps[1], weights_bytes,
                                                                   maps[2], workspace_bytes, vtcm_limit);
                        } else {
                            ctrl->status = hmx_ring_gemm_nvfp4(ctx, ctrl, maps[1], weights_bytes,
                                                              maps[2], workspace_bytes, vtcm_limit);
                        }
                        nvfp4_workers = ctx->n_hvx_workers != 0;
                        if (!nvfp4_workers) vote_hvx_power(ctx, false);
                    }
                } else {
                    ctrl->status = hmx_ring_gemm(ctrl, maps[1], weights_bytes, maps[2], workspace_bytes,
                                                vtcm, vtcm_limit);
                }
            } else if (op == HEXRT_HMX_RING_OP_DRAFT_LOAD) {
                ctrl->status = hmx_ring_draft_load(ctrl, maps[1], weights_bytes, vtcm,
                                                   &draft_loaded, &hvx_locked, ctx);
            } else if (op == HEXRT_HMX_RING_OP_DRAFT_I8) {
                ctrl->status = hmx_ring_draft_i8(ctrl, maps[2], workspace_bytes, vtcm, draft_loaded, &bias_op);
            } else {
                ctrl->status = AEE_EBADPARM;
            }
        acknowledge:
            // DMA64 bypasses DSP caches. dmwait above completes all C writes
            // before we publish the result through the uncached control page.
            atomic_store_explicit(&ctrl->ack_seq, seq, memory_order_release);
            ack = seq;
            last = HAP_perf_get_qtimer_count();
        } else {
            uint64_t idle = (HAP_perf_get_qtimer_count() - last) & ((1ULL << 56) - 1);
            if (idle >= (cooperative ? HMX_RING_COOP_IDLE_TICKS : HMX_RING_IDLE_TICKS)) break;
            if (idle >= (cooperative ? HMX_RING_COOP_WORKER_TICKS : HMX_RING_SPIN_TICKS) && nvfp4_workers) {
                stop_hvx_workers(ctx);
                nvfp4_workers = false;
            }
            if (cooperative && vtcm && idle >= HMX_RING_COOP_RELEASE_TICKS) {
                rc = unlock_hmx_job(ctx, 0);
                vtcm = NULL;
                if (rc) break;
            }
            if (idle >= HMX_RING_SPIN_TICKS) qurt_sleep(100);
        }
    }
    if (nvfp4_workers) stop_hvx_workers(ctx);
    if (hvx_locked) {
        rc = qurt_hvx_unlock();
        if (!ctx->n_hvx_workers) {
            int power_rc = vote_hvx_power(ctx, false);
            if (!rc) rc = power_rc;
        }
    }
    if (vtcm) rc = unlock_hmx_job(ctx, rc);

done:
    while (mapped) {
        --mapped;
        int unmap_rc = HAP_munmap2(maps[mapped], sizes[mapped]);
        if (!rc) rc = unmap_rc;
    }
    return rc;
}

AEEResult hexrt_dsp_hmx_moe_batch_f16(
    remote_handle64 handle,
    const uint16 *a, int aLen,
    const uint16 *b, int bLen,
    uint16 *c, int cLen,
    const hexrt_dsp_moe_expert_f16 *experts, int expertsLen,
    uint64 *pcycles, uint64 *qtimer_ticks
) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)handle;
    *pcycles = 0;
    *qtimer_ticks = 0;
    if (!ctx || !a || !b || !c || aLen <= 0 || bLen <= 0 || cLen <= 0 ||
        !experts || expertsLen <= 0 ||
        (((uintptr_t)a | (uintptr_t)b | (uintptr_t)c) & (HMX_TILE_BYTES - 1))) {
        return AEE_EBADPARM;
    }

    // Validate the entire batch before touching C and size the shared VTCM workspace.
    uint32_t vtcm_bytes = 0;
    for (int i = 0; i < expertsLen; ++i) {
        const hexrt_dsp_moe_expert_f16 *expert = &experts[i];
        const uint32_t m = expert->m_rows, n = expert->n_cols, k = expert->k_cols;
        if (!m || m > UINT32_MAX - (HMX_TILE_DIM - 1) || !n || !k ||
            ((n | k) & (HMX_TILE_DIM - 1))) return AEE_EBADPARM;

        const uint32_t rows = (m + HMX_TILE_DIM - 1) & ~(HMX_TILE_DIM - 1);
        hmx_f16_plan_t plan;
        if (!fits_hmx_buffer(expert->a_off_bytes, (uint64_t)rows * k, aLen) ||
            !fits_hmx_buffer(expert->b_off_bytes, (uint64_t)k * n, bLen) ||
            !fits_hmx_buffer(expert->c_off_bytes, (uint64_t)rows * n, cLen) ||
            !plan_hmx_f16(rows, n, k, true, HMX_VTCM_BYTES, &plan)) return AEE_EBADPARM;
        if (plan.vtcm_bytes > vtcm_bytes) vtcm_bytes = plan.vtcm_bytes;
    }

    int rc = lock_hmx_job(ctx, vtcm_bytes);
    if (rc != 0) return rc;
    uint8_t *vtcm_a = ctx->hmx_vtcm;
    load_hmx_identity_bias(vtcm_a + vtcm_bytes - HMX_TILE_BYTES);

    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const uint64_t p0 = HAP_perf_get_pcycles();
    for (int i = 0; i < expertsLen; ++i) {
        const hexrt_dsp_moe_expert_f16 *expert = &experts[i];
        const uint32_t m = (expert->m_rows + HMX_TILE_DIM - 1) & ~(HMX_TILE_DIM - 1);
        const uint32_t n = expert->n_cols, k = expert->k_cols;
        hmx_f16_plan_t plan;
        if (!plan_hmx_f16(m, n, k, true, HMX_VTCM_BYTES, &plan)) {
            rc = AEE_EBADPARM;
            break;
        }
        uint8_t *vtcm_b = vtcm_a + plan.a_bytes;
        uint8_t *vtcm_c = vtcm_b + plan.b_bytes;
        if (!hmx_f16_dma64((const uint8_t *)a + expert->a_off_bytes,
                           (const uint8_t *)b + expert->b_off_bytes,
                           (uint8_t *)c + expert->c_off_bytes, vtcm_a, vtcm_b, vtcm_c,
                           m, n, k, plan.panel_rows, plan.panel_cols)) {
            rc = AEE_EFAILED;
            break;
        }
    }
    *pcycles = HAP_perf_get_pcycles() - p0;
    *qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    return unlock_hmx_job(ctx, rc);
}

/* ---- INT8 (u8 activation x s8 weight) HMX bring-up probe ----
 * mode bit0: weight.b :deep (paired 64-column weights)
 * mode bit1: activation :cm
 * mode bit2: store :cm
 * mode bit3: cvt.uh :2x1 instead of cvt.ub
 * Up to four bias banks (64 words each) and eight converts. */
#define HMX_I8_PROBE_ACT 0U
#define HMX_I8_PROBE_WT (64U * 1024)
#define HMX_I8_PROBE_BIAS (128U * 1024)
#define HMX_I8_PROBE_OUT (192U * 1024)

#define HMX_I8_LOAD(ACT_SFX, WT_SFX)                                                \
    __asm__ volatile("{ activation.ub = mxmem(%0, %1):deep" ACT_SFX "\n"            \
                     "  weight.b = mxmem(%2, %3)" WT_SFX " }"                       \
                     :: "r"(act), "r"(act_range), "r"(wt), "r"(wt_range) : "memory")

AEEResult hexrt_dsp_hmx_i8_probe(remote_handle64 handle, const uint8 *act, int actLen,
                                 const uint8 *wt, int wtLen, const uint32 *bias, int biasLen,
                                 const uint32 *cvt_ctrl, int cvtLen, uint8 *out, int outLen,
                                 uint32 mode, uint32 act_range, uint32 wt_range, uint32 out_range) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)handle;
    if (!ctx || actLen <= 0 || actLen > 64 * 1024 || wtLen <= 0 || wtLen > 64 * 1024 ||
        biasLen < 0 || biasLen > 4 * 64 || (biasLen & 63) || cvtLen <= 0 || cvtLen > 8 ||
        outLen != cvtLen * 2048 || mode > 15 || act_range >= 64 * 1024 || wt_range >= 64 * 1024)
        return AEE_EBADPARM;
    int rc = lock_hmx_job(ctx, 256 * 1024);
    if (rc != 0) return rc;
    uint8_t *v = ctx->hmx_vtcm;
    memset(v, 0, 256 * 1024);
    memcpy(v + HMX_I8_PROBE_ACT, act, actLen);
    memcpy(v + HMX_I8_PROBE_WT, wt, wtLen);
    if (biasLen) memcpy(v + HMX_I8_PROBE_BIAS, bias, biasLen * 4);
    for (int b = 0; b < biasLen / 64; ++b) {
        uint32_t rs = (uint32_t)(uintptr_t)(v + HMX_I8_PROBE_BIAS + 256 * b) | (uint32_t)b;
        __asm__ volatile("bias = mxmem2(%0)" :: "r"(rs) : "memory");
    }
    const uint8_t *a = v + HMX_I8_PROBE_ACT;
    const uint8_t *w = v + HMX_I8_PROBE_WT;
    {
        const uint8_t *act = a, *wt = w;
        __asm__ volatile("mxclracc" ::: "memory");
        switch (mode & 3) {
        case 0: HMX_I8_LOAD("", ""); break;
        case 1: HMX_I8_LOAD("", ":deep"); break;
        case 2: HMX_I8_LOAD(":cm", ""); break;
        default: HMX_I8_LOAD(":cm", ":deep"); break;
        }
    }
    for (int i = 0; i < cvtLen; ++i) {
        uint8_t *dst = v + HMX_I8_PROBE_OUT + 2048 * i;
        const uint32_t ctrl = cvt_ctrl[i];
        switch (mode >> 2) {
        case 0: __asm__ volatile("cvt.ub = acc(%0)\n\tmxmem(%1, %2) = cvt" :: "r"(ctrl), "r"(dst), "r"(out_range) : "memory"); break;
        case 1: __asm__ volatile("cvt.ub = acc(%0)\n\tmxmem(%1, %2):cm = cvt" :: "r"(ctrl), "r"(dst), "r"(out_range) : "memory"); break;
        case 2: __asm__ volatile("cvt.uh = acc(%0):2x1\n\tmxmem(%1, %2) = cvt" :: "r"(ctrl), "r"(dst), "r"(out_range) : "memory"); break;
        default: __asm__ volatile("cvt.uh = acc(%0):2x1\n\tmxmem(%1, %2):cm = cvt" :: "r"(ctrl), "r"(dst), "r"(out_range) : "memory"); break;
        }
    }
    __asm__ volatile("syncht" ::: "memory");
    memcpy(out, v + HMX_I8_PROBE_OUT, outLen);
    return unlock_hmx_job(ctx, rc);
}

/* v81 ISA experiments. Keep these modes separate from the production ring ABI.
 * FastRPC carries at most 32 seed tiles, repeated in contiguous VTCM for long K. */
enum v81_probe_mode {
    V81_FP8, V81_MIXED_FP8, V81_F16, V81_NIBBLE, V81_NIBBLE_2X,
    V81_SBIT, V81_SC, V81_I32, V81_UH_SM, V81_UH_CM, V81_TWO_PLANES,
    V81_UH_WIDE, V81_UH_2X2, V81_NIBBLE_SWAP, V81_NIBBLE_2X_SWAP,
};
#define V81_PROBE_OUT_BYTES (16U * 1024)
#define V81_PROBE_GUARD_BYTES 2048U
#define V81_PROBE_CANARY 0xa5

#define V81_DOT(activation, weight, weight_tile)                                  \
    for (uint32_t kt = 0; kt < k_tiles; kt += 32) {                               \
        const uint32_t tiles = k_tiles - kt < 32 ? k_tiles - kt : 32;             \
        const uint32_t ar = (uint32_t)(uintptr_t)(a + kt * 2048) | a_select;       \
        const uint8_t *wr = b + kt * (weight_tile);                               \
        __asm__ volatile("{ activation." activation "\n weight." weight " }"    \
                         :: "r"(ar), "r"(tiles * 2048 - 1),                      \
                            "r"(wr), "r"(tiles * (weight_tile) - 1) : "memory");  \
    }

static inline void v81_nibble_read(uint8_t *out) {
    for (uint32_t digit = 0; digit < 3; ++digit, out += 4096) {
        const uint32_t rs = (digit << 12) | 3;
        __asm__ volatile("cvt.ub=acc(%0):sc0\n mxmem(%1,%3)=cvt\n"
                         "cvt.ub=acc(%0):sc1\n mxmem(%2,%3)=cvt"
                         :: "r"(rs), "r"(out), "r"(out + 2048), "r"(0) : "memory");
    }
}

static inline void v81_store_uh(uint8_t *out, uint32_t rs, uint32_t mode) {
    switch (mode) {
    case V81_UH_CM:
        __asm__ volatile("cvt.uh=acc(%0):2x1\n mxmem(%1,%2):cm=cvt"
                         :: "r"(rs), "r"(out), "r"(0x7e0) : "memory");
        break;
    case V81_UH_WIDE:
        __asm__ volatile("cvt.uh=acc(%0):2x1\n mxmem(%1,%2):2x2=cvt"
                         :: "r"(rs), "r"(out), "r"(0) : "memory");
        break;
    case V81_UH_2X2:
        __asm__ volatile("cvt.uh=acc(%0):2x2\n mxmem(%1,%2):2x2=cvt"
                         :: "r"(rs), "r"(out), "r"(0) : "memory");
        break;
    default:
        __asm__ volatile("cvt.uh=acc(%0):2x1\n mxmem(%1,%2)=cvt"
                         :: "r"(rs), "r"(out), "r"(0) : "memory");
        break;
    }
}

static inline void v81_store_two_planes(uint8_t *out) {
    __asm__ volatile("cvt.ub=acc(%0)\n mxmem(%2,%4):cm=cvt\n"
                     "cvt.ub=acc(%1)\n mxmem(%3,%4):cm=cvt"
                     :: "r"(0x8003), "r"(0x9002), "r"(out), "r"(out + 2048),
                        "r"(0x7e0) : "memory");
}

/* Both plain-n projections share staged A. Retaining converts leave the
 * active bank unchanged so the explicit swaps determine bank orientation. */
static void v81_nibble_swap(const uint8_t *a, const uint8_t *b, uint8_t *out, uint32_t groups) {
    for (uint32_t g = 0; g < groups; ++g, a += 2048, b += 1024) {
        __asm__ volatile("{ activation.ub=mxmem(%0,%1):deep\n"
                         "  weight.n=mxmem(%2,%3) }\n"
                         "mxswapacc\n"
                         "{ activation.ub=mxmem(%0,%1):deep\n"
                         "  weight.n=mxmem(%4,%3) }\n"
                         "mxswapacc"
                         :: "r"(a), "r"(2047), "r"(b), "r"(511), "r"(b + 512) : "memory");
    }
    const uint32_t range = 0x7e0;
    for (uint32_t bank = 0; bank < 2; ++bank, out += 4096) {
        __asm__ volatile("cvt.ub=acc(%0)\n mxmem(%2,%4):cm=cvt\n"
                         "cvt.ub=acc(%1)\n mxmem(%3,%4):cm=cvt\n mxswapacc"
                         :: "r"(0x8003), "r"(0x9003), "r"(out), "r"(out + 2048), "r"(range) : "memory");
    }
}

static void v81_probe_tile(const uint8_t *a, const uint8_t *b, uint8_t *out,
                           uint32_t mode, uint32_t k_tiles, uint32_t convert) {
    uint32_t a_select = 0;
    if (mode <= V81_F16) {
        __asm__ volatile("mxclracc.hf" ::: "memory");
        if (mode == V81_FP8) {
            a_select = convert & 1;
            V81_DOT("f8=mxmem(%0,%1):deep", "f8=mxmem(%2,%3)", 1024);
        } else if (mode == V81_MIXED_FP8) {
            V81_DOT("hf=mxmem(%0,%1):deep", "f8=mxmem(%2,%3)", 1024);
        } else {
            V81_DOT("hf=mxmem(%0,%1):deep", "hf=mxmem(%2,%3)", 2048);
        }
        if (convert & 4) {
            /* Select the convert-state byte and the VTCM byte independently. */
            const uint32_t rs = ((convert & 8) << 8) | (convert & 2);
            const uintptr_t dst = (uintptr_t)out | ((convert & 32) >> 5);
            __asm__ volatile("cvt.f8=acc(%0)\n mxmem(%1,%2).f8=cvt"
                             :: "r"(rs), "r"(dst), "r"(0) : "memory");
        } else {
            __asm__ volatile("cvt.hf=acc(%0)\n mxmem(%1,%2)=cvt"
                             :: "r"(convert & 2), "r"(out), "r"(0) : "memory");
        }
    } else {
        __asm__ volatile("mxclracc" ::: "memory");
        switch (mode) {
        case V81_NIBBLE:
            V81_DOT("ub=mxmem(%0,%1):deep", "n=mxmem(%2,%3)", 512);
            break;
        case V81_NIBBLE_2X:
            V81_DOT("ub=mxmem(%0,%1):deep", "n=mxmem(%2,%3):2x", 1024);
            break;
        case V81_NIBBLE_2X_SWAP:
            V81_DOT("ub=mxmem(%0,%1):deep", "n=mxmem(%2,%3):2x", 1024);
            __asm__ volatile("mxswapacc" ::: "memory");
            hmx_w4_store_cm(out);
            __asm__ volatile("mxswapacc" ::: "memory");
            hmx_w4_store_cm(out + HMX_W4_DOT_BYTES);
            __asm__ volatile("syncht" ::: "memory");
            return;
        case V81_SBIT:
            V81_DOT("ub=mxmem(%0,%1):deep", "sbit=mxmem(%2,%3)", 128);
            break;
        case V81_SC:
            V81_DOT("ub=mxmem(%0,%1):deep", "sc=mxmem(%2,%3)", 256);
            break;
        case V81_NIBBLE_SWAP:
            v81_nibble_swap(a, b, out, k_tiles);
            __asm__ volatile("syncht" ::: "memory");
            return;
        default:
            V81_DOT("ub=mxmem(%0,%1):deep:cm", "b=mxmem(%2,%3):deep", 2048);
            break;
        }
        switch (mode) {
        case V81_NIBBLE_2X:
            v81_nibble_read(out);
            break;
        case V81_UH_SM:
        case V81_UH_CM:
        case V81_UH_WIDE:
        case V81_UH_2X2:
            /* Clearing the first accumulator exposes the second 32 columns. */
            v81_store_uh(out, convert & ~0x1000U, mode);
            v81_store_uh(out + 8192, convert, mode);
            break;
        case V81_TWO_PLANES:
            v81_store_two_planes(out);
            v81_store_two_planes(out + 4096);
            break;
        default:
            hmx_i8_store_acc(out);
            if (mode == V81_I32) hmx_i8_store_acc(out + HMX_I8_C_TILE);
            break;
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

static void v81_seed_tiles(uint8_t *dst, const uint8_t *seed, uint32_t bytes, uint32_t seed_bytes) {
    while (bytes) {
        const uint32_t count = bytes < seed_bytes ? bytes : seed_bytes;
        memcpy(dst, seed, count);
        dst += count;
        bytes -= count;
    }
}

AEEResult hexrt_dsp_hmx_v81_probe(remote_handle64 handle, const uint8 *a, int aLen,
                                  const uint8 *b, int bLen, const uint32 *bias, int biasLen,
                                  uint32 mode, uint32 k_tiles, uint32 repeats, uint32 convert,
                                  uint8 *out, int outLen, uint64 *pcycles, uint64 *qtimer_ticks,
                                  uint32 *hmx_hz, int32 *hmx_clock_status) {
    static const uint32_t b_tile[] = {1024, 1024, 2048, 512, 1024, 128, 256,
                                      2048, 2048, 2048, 2048, 2048, 2048, 1024, 1024};
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)handle;
    if (!ctx || mode >= sizeof(b_tile) / sizeof(b_tile[0]) ||
        !k_tiles || k_tiles > 1920 || !repeats || repeats > 8192 || k_tiles * repeats > 262144 ||
        aLen <= 0 || aLen > 65536 || aLen % 2048 ||
        bLen <= 0 || bLen % b_tile[mode] || bLen / b_tile[mode] != (uint32_t)aLen / 2048 ||
        (uint32_t)aLen / 2048 > k_tiles || biasLen != 256 || outLen != V81_PROBE_OUT_BYTES)
        return AEE_EBADPARM;
    const bool uh = mode == V81_UH_SM || mode == V81_UH_CM ||
                    mode == V81_UH_WIDE || mode == V81_UH_2X2;
    if ((mode <= V81_F16 && (convert & ~0x2fU)) ||
        (uh && (convert & ~0xd002U)) ||
        (mode > V81_F16 && !uh && convert))
        return AEE_EBADPARM;

    const uint32_t a_bytes = k_tiles * 2048;
    const uint32_t b_bytes = k_tiles * b_tile[mode];
    const uint32_t table_off = (a_bytes + b_bytes + 2047) & ~2047U;
    const uint32_t out_off = table_off + 2048 + V81_PROBE_GUARD_BYTES;
    const uint32_t end = out_off + V81_PROBE_OUT_BYTES + V81_PROBE_GUARD_BYTES;
    uint32_t page = 256 * 1024;
    while (page < end && page < HMX_VTCM_BYTES) {
        page = page < HMX_VTCM_BYTES / 4 ? page * 4 : HMX_VTCM_BYTES;
    }
    const int rc = lock_hmx_job(ctx, page);
    if (rc != 0) return rc;

    uint8_t *v = ctx->hmx_vtcm;
    uint8_t *dst = v + out_off;
    v81_seed_tiles(v, a, a_bytes, aLen);
    v81_seed_tiles(v + a_bytes, b, b_bytes, bLen);
    memset(dst - V81_PROBE_GUARD_BYTES, V81_PROBE_CANARY,
           V81_PROBE_OUT_BYTES + 2 * V81_PROBE_GUARD_BYTES);
    memcpy(v + table_off, bias, 1024);
    for (uint32_t bank = 0; bank < 4; ++bank) {
        const uint32_t rs = (uint32_t)(uintptr_t)(v + table_off + bank * 256) | bank;
        __asm__ volatile("bias=mxmem2(%0)" :: "r"(rs) : "memory");
    }
    __asm__ volatile("syncht" ::: "memory");
    const uint64_t c0 = HAP_perf_get_pcycles();
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    for (uint32_t i = 0; i < repeats; ++i) {
        v81_probe_tile(v, v + a_bytes, dst, mode, k_tiles, convert);
    }
    *qtimer_ticks = (HAP_perf_get_qtimer_count() - t0) & ((1ULL << 56) - 1);
    *pcycles = HAP_perf_get_pcycles() - c0;
    HAP_power_response_t clock = {.type = HAP_power_get_hmx_core_clk_Freq};
    *hmx_clock_status = HAP_power_get(ctx, &clock);
    *hmx_hz = *hmx_clock_status == 0 ? clock.clkFreqHz : 0;
    for (uint32_t i = 0; i < V81_PROBE_GUARD_BYTES; ++i) {
        if ((dst - V81_PROBE_GUARD_BYTES)[i] != V81_PROBE_CANARY ||
            dst[V81_PROBE_OUT_BYTES + i] != V81_PROBE_CANARY)
            return unlock_hmx_job(ctx, AEE_EFAILED);
    }
    memcpy(out, dst, V81_PROBE_OUT_BYTES);
    return unlock_hmx_job(ctx, AEE_SUCCESS);
}
