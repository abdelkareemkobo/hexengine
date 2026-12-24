/*
 * HexEngine v2 - persistent HVX worker pool (-mhvx-length=128B).
 *
 * Compiled in its own translation unit so the VM/DMA thread (hex2_vm.c, -fno-vectorize) never
 * executes HVX. Jobs: RMSNorm, per-32 int8 activation quantization, exact grouped-format GEMV
 * (one VTCM weight chunk per job), SwiGLU and causal GQA attention with RoPE / q,k-norm.
 *
 * GEMV: one 32-row tile per worker iteration. A code vector holds 4 consecutive k of 32 rows, so
 * vrmpy(Vub codes, Rb = 4 int8 activations) yields 32 per-row partial dots; 8 of them make a 32-k
 * group, which is scaled in FP32 by (weight group scale x activation group scale).
 */

#include "hex2_hvx_pool.h"
#include "hex2_format.h"

#include "hexagon_types.h"
#include "hexagon_protos.h"
#include "hvx_hexagon_protos.h"
#include "qurt.h"
#include "qurt_futex.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static inline HVX_Vector splat_f32(float f) {
    int32_t bits;
    memcpy(&bits, &f, 4);
    return Q6_V_vsplat_R(bits);
}

/* 64 halfs -> (lo = elements 0..31, hi = 32..63) as FP32 */
static inline HVX_VectorPair hf_to_sf(HVX_Vector h) {
    return Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(h));
}

/* exp(x) for x <= 0: 2^k * 2^f with k = round(x*log2e), f in [-0.5, 0.5], degree-5 Taylor in qf32 (rel err ~3e-6) */
static inline HVX_Vector hvx_exp_neg(HVX_Vector x) {
    x = Q6_Vsf_vmax_VsfVsf(x, splat_f32(-80.0f));
    const HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(x, splat_f32(1.4426950408889634f));
    const HVX_Vector k = Q6_Vw_equals_Vsf(Q6_Vsf_vsub_VsfVsf(t, splat_f32(0.5f))); /* t <= 0: trunc(t - 0.5) = round(t) */
    const HVX_Vector f = Q6_Vsf_vsub_VsfVsf(t, Q6_Vsf_equals_Vw(k));
    const HVX_Vector fq = Q6_Vqf32_vadd_VsfVsf(f, Q6_V_vzero());
    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(splat_f32(0.0013333558f), f), splat_f32(0.0096181291f));
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq), splat_f32(0.0555041087f));
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq), splat_f32(0.2402265070f));
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq), splat_f32(0.6931471806f));
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq), splat_f32(1.0f));
    return Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p), k, 23);
}

/* 2-iteration qf32 Newton-Raphson reciprocal for positive normal inputs (rel err < 2.5e-6, SLOT0123). */
static inline HVX_Vector hvx_rcp(HVX_Vector d) {
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), d);
    const HVX_Vector two = splat_f32(2.0f);
    const HVX_Vector zero = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const HVX_Vector err = Q6_Vqf32_vsub_VsfVsf(two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d, r)));
        r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r, zero), err));
    }
    return r;
}

/* sigmoid(z) = 1 / (1 + exp(-z)) via exp(-|z|) */
static inline HVX_Vector hvx_sigmoid(HVX_Vector z) {
    const HVX_Vector neg_abs = Q6_V_vor_VV(z, Q6_V_vsplat_R((int32_t)0x80000000U));
    const HVX_Vector e = hvx_exp_neg(neg_abs);
    const HVX_Vector inv = hvx_rcp(Q6_Vsf_vadd_VsfVsf(splat_f32(1.0f), e));
    const HVX_Vector sig_neg = Q6_Vsf_vmpy_VsfVsf(e, inv);
    const HVX_VectorPred is_neg = Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), z);
    return Q6_V_vmux_QVV(is_neg, sig_neg, inv);
}

/* SiLU(x) = x / (1 + exp(-x)) via exp(-|x|) */
static inline HVX_Vector hvx_silu(HVX_Vector x) {
    return Q6_Vsf_vmpy_VsfVsf(x, hvx_sigmoid(x));
}

/* GELU_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 *              = x * sigmoid(2 * sqrt(2/pi) * x * (1 + 0.044715 * x^2)) */
static inline HVX_Vector hvx_gelu(HVX_Vector x) {
    const HVX_Vector x2 = Q6_Vsf_vmpy_VsfVsf(x, x);
    const HVX_Vector inner = Q6_Vsf_vadd_VsfVsf(splat_f32(1.0f), Q6_Vsf_vmpy_VsfVsf(splat_f32(0.044715f), x2));
    const HVX_Vector z = Q6_Vsf_vmpy_VsfVsf(splat_f32(1.5957691216f), Q6_Vsf_vmpy_VsfVsf(x, inner));
    return Q6_Vsf_vmpy_VsfVsf(x, hvx_sigmoid(z));
}

static inline HVX_Vector hvx_relu(HVX_Vector x) {
    return Q6_Vsf_vmax_VsfVsf(x, Q6_V_vzero());
}

static inline HVX_Vector hsum_splat(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    return v;
}

static inline float hsum_f32_vec(HVX_Vector v) {
    v = hsum_splat(v);
    int32_t bits = Q6_R_vextract_VR(v, 0);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline HVX_Vector hmax_splat(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    return v;
}

static inline float hmax_f32_vec(HVX_Vector v) {
    v = hmax_splat(v);
    int32_t bits = Q6_R_vextract_VR(v, 0);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

/* Sense-reversing barrier across the active workers */
static volatile uint32_t g_bar_arrived = 0U;
static volatile uint32_t g_bar_sense = 0U;

static inline void pool_barrier(const hex2_hvx_pool_t *p, uint32_t *local_sense) {
    uint32_t s = *local_sense ^ 1U;
    *local_sense = s;
    if (__atomic_add_fetch(&g_bar_arrived, 1U, __ATOMIC_ACQ_REL) == p->n_workers) {
        g_bar_arrived = 0U;
        __atomic_store_n(&g_bar_sense, s, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_bar_sense, __ATOMIC_ACQUIRE) != s) {
            __asm__ volatile("pause(#4)" ::: "memory");
        }
    }
}

static void worker_rmsnorm(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    const uint32_t M = p->M, dim = p->K;
    const uint32_t n_vecs = dim >> 5;
    const float inv_d = 1.0f / (float)dim;
    const HVX_Vector *vg = (const HVX_Vector *)p->gamma;
    if (M >= p->n_workers) {
        for (uint32_t r = tid; r < M; r += p->n_workers) {
            const HVX_Vector *__restrict vx = (const HVX_Vector *)(p->src0 + (size_t)r * dim);
            HVX_Vector *__restrict vd       = (HVX_Vector *)(p->dst  + (size_t)r * dim);
            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
            uint32_t i = 0U;
            for (; i + 2U <= n_vecs; i += 2U) {
                const HVX_Vector v0 = vx[i], v1 = vx[i + 1U];
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
            }
            if (i < n_vecs) a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vx[i], vx[i]));
            const HVX_Vector vinv = splat_f32(1.0f / sqrtf(hsum_f32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1))) * inv_d + p->eps));
            for (uint32_t j = 0U; j < n_vecs; ++j) {
                vd[j] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[j], vinv), vg[j]);
            }
        }
        return;
    }
    for (uint32_t r = 0U; r < M; ++r) {
        const HVX_Vector *__restrict vx = (const HVX_Vector *)(p->src0 + (size_t)r * dim);
        HVX_Vector *__restrict vd       = (HVX_Vector *)(p->dst  + (size_t)r * dim);
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t i = tid; i < n_vecs; i += p->n_workers) {
            const HVX_Vector v = vx[i];
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v, v));
        }
        p->partial_ss[tid] = hsum_f32_vec(Q6_Vsf_equals_Vqf32(acc));
        pool_barrier(p, sense);
        float ss = 0.0f;
        for (uint32_t w = 0U; w < p->n_workers; ++w) ss += p->partial_ss[w];
        HVX_Vector vinv = splat_f32(1.0f / sqrtf(ss * inv_d + p->eps));
        for (uint32_t i = tid; i < n_vecs; i += p->n_workers) {
            vd[i] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[i], vinv), vg[i]);
        }
        /* partial_ss is rewritten for the next row: everyone must have read it first */
        if (r + 1U < M) pool_barrier(p, sense);
    }
}

/* Exact 2-pass FP32 LayerNorm: y = (x - mean) / sqrt(var + eps) * gamma + beta.
 * Row-parallel (0 barriers) when M >= p->n_workers (encoder), vector-parallel otherwise (decoder M=1). */
static void worker_layernorm(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    const uint32_t M = p->M, dim = p->K;
    const uint32_t n_vecs = dim >> 5;
    const float inv_d = 1.0f / (float)dim;
    const HVX_Vector *vg = (const HVX_Vector *)p->gamma;
    const HVX_Vector *vb = (const HVX_Vector *)p->beta;
    if (M >= p->n_workers) {
        for (uint32_t r = tid; r < M; r += p->n_workers) {
            const HVX_Vector *vx = (const HVX_Vector *)(p->src0 + (size_t)r * dim);
            HVX_Vector *vd       = (HVX_Vector *)(p->dst  + (size_t)r * dim);
            HVX_Vector sum_v = Q6_V_vzero();
            for (uint32_t i = 0U; i < n_vecs; ++i) sum_v = Q6_Vsf_vadd_VsfVsf(sum_v, vx[i]);
            const HVX_Vector vmean = splat_f32(hsum_f32_vec(sum_v) * inv_d);
            HVX_Vector var0 = Q6_V_vzero(), var1 = Q6_V_vzero();
            uint32_t i = 0U;
            for (; i + 2U <= n_vecs; i += 2U) {
                const HVX_Vector d0 = Q6_Vsf_vsub_VsfVsf(vx[i], vmean);
                const HVX_Vector d1 = Q6_Vsf_vsub_VsfVsf(vx[i + 1U], vmean);
                var0 = Q6_Vqf32_vadd_Vqf32Vqf32(var0, Q6_Vqf32_vmpy_VsfVsf(d0, d0));
                var1 = Q6_Vqf32_vadd_Vqf32Vqf32(var1, Q6_Vqf32_vmpy_VsfVsf(d1, d1));
            }
            if (i < n_vecs) {
                const HVX_Vector d0 = Q6_Vsf_vsub_VsfVsf(vx[i], vmean);
                var0 = Q6_Vqf32_vadd_Vqf32Vqf32(var0, Q6_Vqf32_vmpy_VsfVsf(d0, d0));
            }
            const HVX_Vector vinv = splat_f32(1.0f / sqrtf(hsum_f32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(var0, var1))) * inv_d + p->eps));
            for (uint32_t i = 0U; i < n_vecs; ++i) {
                HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(vx[i], vmean), vinv), vg[i]);
                if (vb) y = Q6_Vsf_vadd_VsfVsf(y, vb[i]);
                vd[i] = y;
            }
        }
        return;
    }
    for (uint32_t r = 0U; r < M; ++r) {
        const HVX_Vector *vx = (const HVX_Vector *)(p->src0 + (size_t)r * dim);
        HVX_Vector *vd       = (HVX_Vector *)(p->dst  + (size_t)r * dim);
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t i = tid; i < n_vecs; i += p->n_workers) acc = Q6_Vsf_vadd_VsfVsf(acc, vx[i]);
        p->partial_ss[tid] = hsum_f32_vec(acc);
        pool_barrier(p, sense);
        float sum = 0.0f;
        for (uint32_t w = 0U; w < p->n_workers; ++w) sum += p->partial_ss[w];
        const HVX_Vector vmean = splat_f32(sum * inv_d);
        pool_barrier(p, sense);
        HVX_Vector vacc = Q6_V_vzero();
        for (uint32_t i = tid; i < n_vecs; i += p->n_workers) {
            const HVX_Vector d = Q6_Vsf_vsub_VsfVsf(vx[i], vmean);
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(d, d));
        }
        p->partial_ss[tid] = hsum_f32_vec(vacc);
        pool_barrier(p, sense);
        float ss = 0.0f;
        for (uint32_t w = 0U; w < p->n_workers; ++w) ss += p->partial_ss[w];
        const HVX_Vector vinv = splat_f32(1.0f / sqrtf(ss * inv_d + p->eps));
        for (uint32_t i = tid; i < n_vecs; i += p->n_workers) {
            HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(vx[i], vmean), vinv), vg[i]);
            if (vb) y = Q6_Vsf_vadd_VsfVsf(y, vb[i]);
            vd[i] = y;
        }
        if (r + 1U < M) pool_barrier(p, sense);
    }
}

/* ---------------------------------------------------------------- FWHT-128 (SplitMix64 randomized) */

static const uint32_t g_bit_mask[32] __attribute__((aligned(128))) = {
    1U << 0,  1U << 1,  1U << 2,  1U << 3,  1U << 4,  1U << 5,  1U << 6,  1U << 7,
    1U << 8,  1U << 9,  1U << 10, 1U << 11, 1U << 12, 1U << 13, 1U << 14, 1U << 15,
    1U << 16, 1U << 17, 1U << 18, 1U << 19, 1U << 20, 1U << 21, 1U << 22, 1U << 23,
    1U << 24, 1U << 25, 1U << 26, 1U << 27, 1U << 28, 1U << 29, 1U << 30, 1U << 31,
};

#define FWHT_S 0x80000000U
static const uint32_t g_fwht_sign_s1[32] __attribute__((aligned(128))) = {
    0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S,
    0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S, 0, FWHT_S,
};
static const uint32_t g_fwht_sign_s2[32] __attribute__((aligned(128))) = {
    0, 0, FWHT_S, FWHT_S, 0, 0, FWHT_S, FWHT_S, 0, 0, FWHT_S, FWHT_S, 0, 0, FWHT_S, FWHT_S,
    0, 0, FWHT_S, FWHT_S, 0, 0, FWHT_S, FWHT_S, 0, 0, FWHT_S, FWHT_S, 0, 0, FWHT_S, FWHT_S,
};
static const uint32_t g_fwht_sign_s4[32] __attribute__((aligned(128))) = {
    0, 0, 0, 0, FWHT_S, FWHT_S, FWHT_S, FWHT_S, 0, 0, 0, 0, FWHT_S, FWHT_S, FWHT_S, FWHT_S,
    0, 0, 0, 0, FWHT_S, FWHT_S, FWHT_S, FWHT_S, 0, 0, 0, 0, FWHT_S, FWHT_S, FWHT_S, FWHT_S,
};
static const uint32_t g_fwht_sign_s8[32] __attribute__((aligned(128))) = {
    0, 0, 0, 0, 0, 0, 0, 0, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S,
    0, 0, 0, 0, 0, 0, 0, 0, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S,
};
static const uint32_t g_fwht_sign_s16[32] __attribute__((aligned(128))) = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S,
    FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S, FWHT_S,
};
#undef FWHT_S

static inline uint64_t fwht_splitmix64(uint64_t w) {
    uint64_t z = 0x48584D46524E4431ULL + w * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline __attribute__((always_inline))
HVX_Vector fwht_apply_sign32(HVX_Vector v, uint32_t m32, HVX_Vector bit_mask) {
    const HVX_Vector vm = Q6_V_vsplat_R((int32_t)m32);
    const HVX_VectorPred neg = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vm, bit_mask), bit_mask);
    return Q6_V_vxor_VV(v, Q6_V_vand_QR(neg, (int32_t)0x80000000U));
}

/* 5 intra-vector Sylvester butterfly stages (step = 1, 2, 4, 8, 16) via 3-op/stage vdelta. */
static inline __attribute__((always_inline))
HVX_Vector fwht32_intra(HVX_Vector v) {
    const HVX_Vector c1 = Q6_V_vsplat_R(0x04040404);
    const HVX_Vector c2 = Q6_V_vsplat_R(0x08080808);
    const HVX_Vector c4 = Q6_V_vsplat_R(0x10101010);
    const HVX_Vector c8 = Q6_V_vsplat_R(0x20202020);
    v = Q6_Vsf_vadd_VsfVsf(Q6_V_vdelta_VV(v, c1), Q6_V_vxor_VV(v, *(const HVX_Vector *)g_fwht_sign_s1));
    v = Q6_Vsf_vadd_VsfVsf(Q6_V_vdelta_VV(v, c2), Q6_V_vxor_VV(v, *(const HVX_Vector *)g_fwht_sign_s2));
    v = Q6_Vsf_vadd_VsfVsf(Q6_V_vdelta_VV(v, c4), Q6_V_vxor_VV(v, *(const HVX_Vector *)g_fwht_sign_s4));
    v = Q6_Vsf_vadd_VsfVsf(Q6_V_vdelta_VV(v, c8), Q6_V_vxor_VV(v, *(const HVX_Vector *)g_fwht_sign_s8));
    v = Q6_Vsf_vadd_VsfVsf(Q6_V_vror_VR(v, 64),   Q6_V_vxor_VV(v, *(const HVX_Vector *)g_fwht_sign_s16));
    return v;
}

/* Deterministic randomized orthonormal FWHT-128 on 4 consecutive FP32 HVX vectors (block b). */
static inline __attribute__((always_inline))
void fwht128_rand_4vec(HVX_Vector *__restrict v0, HVX_Vector *__restrict v1,
                       HVX_Vector *__restrict v2, HVX_Vector *__restrict v3, uint32_t b) {
    const HVX_Vector bit_mask = *(const HVX_Vector *)g_bit_mask;
    const uint64_t w0 = fwht_splitmix64((uint64_t)b * 2ULL + 0ULL);
    const uint64_t w1 = fwht_splitmix64((uint64_t)b * 2ULL + 1ULL);
    HVX_Vector a0 = fwht32_intra(fwht_apply_sign32(*v0, (uint32_t)w0, bit_mask));
    HVX_Vector a1 = fwht32_intra(fwht_apply_sign32(*v1, (uint32_t)(w0 >> 32), bit_mask));
    HVX_Vector a2 = fwht32_intra(fwht_apply_sign32(*v2, (uint32_t)w1, bit_mask));
    HVX_Vector a3 = fwht32_intra(fwht_apply_sign32(*v3, (uint32_t)(w1 >> 32), bit_mask));
    /* Stage 6 (step = 32) */
    const HVX_Vector b0 = Q6_Vsf_vadd_VsfVsf(a0, a1);
    const HVX_Vector b1 = Q6_Vsf_vsub_VsfVsf(a0, a1);
    const HVX_Vector b2 = Q6_Vsf_vadd_VsfVsf(a2, a3);
    const HVX_Vector b3 = Q6_Vsf_vsub_VsfVsf(a2, a3);
    /* Stage 7 (step = 64) + 1/sqrt(128) */
    const HVX_Vector inv_s = splat_f32(0.08838834764831844265f);
    *v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(b0, b2), inv_s);
    *v1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(b1, b3), inv_s);
    *v2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(b0, b2), inv_s);
    *v3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(b1, b3), inv_s);
}

/* Symmetric int8 activations + per-16 sums. ablk = 32: one scale per 32 (llama.cpp Q8_0, legacy weights);
 * ablk = 256: one scale per 256 (llama.cpp Q8_K, K-quant weights), replicated into all 8 per-32 slots;
 * ablk = HEX2_ABLK_PER_ROW: per-row whole-K symmetric int8 (with optional FWHT-128) for native HMX N2X/SC.
 * d = amax/127, q = roundf(x/d). */
static void worker_quant(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    const uint32_t K = p->K, M = p->M, st = p->act_stride;
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector sign_bit = Q6_V_vsplat_R((int32_t)0x80000000U);
    const HVX_Vector half = splat_f32(0.5f);
    if (p->ablk == HEX2_ABLK_PER_ROW) {
        const uint32_t do_fwht = p->bits_fwht;
        const HVX_Vector c_m127 = Q6_V_vsplat_R(-127);
        const HVX_Vector c_p127 = Q6_V_vsplat_R(127);
        if ((K & 127U) == 0U) {
            const uint32_t nb = K >> 7;
            for (uint32_t m = 0U; m < M; ++m) {
                const HVX_Vector *src = (const HVX_Vector *)(p->src0 + (size_t)m * K);
                int8_t *dq = p->aq + (size_t)m * st;
                HVX_Vector vmax = Q6_V_vzero();
                for (uint32_t b = tid; b < nb; b += p->n_workers) {
                    HVX_Vector v0 = src[4U * b + 0U];
                    HVX_Vector v1 = src[4U * b + 1U];
                    HVX_Vector v2 = src[4U * b + 2U];
                    HVX_Vector v3 = src[4U * b + 3U];
                    if (do_fwht) fwht128_rand_4vec(&v0, &v1, &v2, &v3, b);
                    const HVX_Vector m01 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(v0, abs_mask), Q6_V_vand_VV(v1, abs_mask));
                    const HVX_Vector m23 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(v2, abs_mask), Q6_V_vand_VV(v3, abs_mask));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(m01, m23));
                }
                p->partial_ss[tid] = hmax_f32_vec(vmax);
                pool_barrier(p, sense);
                float amax = p->partial_ss[0];
                for (uint32_t w = 1U; w < p->n_workers; ++w)
                    if (p->partial_ss[w] > amax) amax = p->partial_ss[w];
                const float d = amax / 127.0f;
                const HVX_Vector vid = splat_f32((d > 0.0f) ? (1.0f / d) : 0.0f);
                if (tid == 0U) p->as[(size_t)m * (st >> 5)] = d;
                for (uint32_t b = tid; b < nb; b += p->n_workers) {
                    HVX_Vector v0 = src[4U * b + 0U];
                    HVX_Vector v1 = src[4U * b + 1U];
                    HVX_Vector v2 = src[4U * b + 2U];
                    HVX_Vector v3 = src[4U * b + 3U];
                    if (do_fwht) fwht128_rand_4vec(&v0, &v1, &v2, &v3, b);
                    HVX_Vector q[4];
                    const HVX_Vector vv[4] = { v0, v1, v2, v3 };
                    #pragma unroll
                    for (uint32_t j = 0U; j < 4U; ++j) {
                        const HVX_Vector f = Q6_Vsf_vmpy_VsfVsf(vv[j], vid);
                        const HVX_Vector r = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(f, Q6_V_vor_VV(half, Q6_V_vand_VV(f, sign_bit))));
                        q[j] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(r, c_m127), c_p127);
                    }
                    const HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(q[1], q[0]);
                    const HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(q[3], q[2]);
                    int8_t *dv = dq + 128U * b;
                    *(HVX_Vector *)dv = Q6_Vb_vpack_VhVh_sat(h23, h01);
                    for (uint32_t l = 0U; l < 128U; l += 32U) __asm__ volatile("dcinva(%0)" :: "r"(dv + l) : "memory");
                }
                if (m + 1U < M) pool_barrier(p, sense);
            }
        } else {
            /* Small non-128-multiple K (K % 32 == 0, !do_fwht) */
            const uint32_t nv32 = K >> 5;
            for (uint32_t m = tid; m < M; m += p->n_workers) {
                const HVX_Vector *src = (const HVX_Vector *)(p->src0 + (size_t)m * K);
                int8_t *dq = p->aq + (size_t)m * st;
                HVX_Vector vmax = Q6_V_vzero();
                for (uint32_t j = 0U; j < nv32; ++j)
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(src[j], abs_mask));
                const float d = hmax_f32_vec(vmax) / 127.0f;
                const HVX_Vector vid = splat_f32((d > 0.0f) ? (1.0f / d) : 0.0f);
                p->as[(size_t)m * (st >> 5)] = d;
                for (uint32_t j0 = 0U; j0 < nv32; j0 += 4U) {
                    HVX_Vector q[4];
                    for (uint32_t jj = 0U; jj < 4U; ++jj) {
                        if (j0 + jj < nv32) {
                            const HVX_Vector f = Q6_Vsf_vmpy_VsfVsf(src[j0 + jj], vid);
                            const HVX_Vector r = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(f, Q6_V_vor_VV(half, Q6_V_vand_VV(f, sign_bit))));
                            q[jj] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(r, c_m127), c_p127);
                        } else {
                            q[jj] = Q6_V_vzero();
                        }
                    }
                    const HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(q[1], q[0]);
                    const HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(q[3], q[2]);
                    const HVX_Vector pv = Q6_Vb_vpack_VhVh_sat(h23, h01);
                    const uint32_t rem_b = (nv32 - j0 < 4U) ? ((nv32 - j0) * 32U) : 128U;
                    int8_t *dv = dq + 32U * j0;
                    if (rem_b == 128U) {
                        *(HVX_Vector *)dv = pv;
                    } else {
                        Q6_vmem_QRIV(Q6_Q_vsetq_R(rem_b), (HVX_Vector *)dv, pv);
                    }
                    for (uint32_t l = 0U; l < rem_b; l += 32U) __asm__ volatile("dcinva(%0)" :: "r"(dv + l) : "memory");
                }
            }
        }
        return;
    }
    const uint32_t nv = (p->ablk == 256U) ? 8U : 4U;
    const uint32_t nb = K / (32U * nv);
    for (uint32_t i = tid; i < M * nb; i += p->n_workers) {
        const uint32_t m = i / nb, b = i - m * nb;
        const HVX_Vector *src = (const HVX_Vector *)(p->src0 + (size_t)m * K) + nv * b;
        float *as = p->as + (size_t)m * (st >> 5) + nv * b;
        int32_t *s16 = p->asum16 + (size_t)m * (st >> 4) + 2U * nv * b;
        int8_t *dq = p->aq + (size_t)m * st + 32U * nv * b;
        float amax[8];
        for (uint32_t j = 0U; j < nv; ++j) amax[j] = hmax_f32_vec(Q6_V_vand_VV(src[j], abs_mask));
        if (nv == 8U) {
            float mx = amax[0];
            for (uint32_t j = 1U; j < 8U; ++j) mx = (amax[j] > mx) ? amax[j] : mx;
            for (uint32_t j = 0U; j < 8U; ++j) amax[j] = mx;
        }
        for (uint32_t j0 = 0U; j0 < nv; j0 += 4U) {
            HVX_Vector q[4];
            #pragma unroll
            for (uint32_t jj = 0U; jj < 4U; ++jj) {
                const uint32_t j = j0 + jj;
                const float d = amax[j] / 127.0f;
                const float id = (d > 0.0f) ? 1.0f / d : 0.0f;
                const HVX_Vector f = Q6_Vsf_vmpy_VsfVsf(src[j], splat_f32(id));
                /* vconv truncates toward zero: +-0.5 gives round-half-away like roundf */
                q[jj] = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(f, Q6_V_vor_VV(half, Q6_V_vand_VV(f, sign_bit))));
                as[j] = d;
                HVX_Vector s = q[jj];
                s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 32));
                s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 16));
                s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 8));
                s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));
                s16[2U * j]      = Q6_R_vextract_VR(s, 0);
                s16[2U * j + 1U] = Q6_R_vextract_VR(s, 64);
            }
            const HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(q[1], q[0]);
            const HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(q[3], q[2]);
            int8_t *dv = dq + 32U * j0;
            *(HVX_Vector *)dv = Q6_Vb_vpack_VhVh_sat(h23, h01);
            /* HVX stores land in L2; drop any stale L1D copy before the GEMV's scalar loads */
            for (uint32_t l = 0U; l < 128U; l += 32U) __asm__ volatile("dcinva(%0)" :: "r"(dv + l) : "memory");
        }
    }
}

/* ---------------------------------------------------------------- GEMV kernels */

typedef struct {
    const int32_t *aw;  /* int8 activations as 4-byte words */
    const float   *as;  /* per-32 scales */
    const int32_t *s16; /* per-16 sums */
} act_t;

#define VMPY(a, b) Q6_Vsf_vmpy_VsfVsf((a), (b))
#define VADD(a, b) Q6_Vsf_vadd_VsfVsf((a), (b))
#define VSUB(a, b) Q6_Vsf_vsub_VsfVsf((a), (b))
#define CVTW(a)    Q6_Vsf_equals_Vw(a)
#define RMPY(acc, v, w) Q6_Vw_vrmpyacc_VwVubRb((acc), (v), (w))

/* PACK4 group: 4 vectors -> 32 per-row integer dots (+ init) */
static inline __attribute__((always_inline))
HVX_Vector pack4_dot(const HVX_Vector *c, const int32_t *w, HVX_Vector init, HVX_Vector m0f) {
    HVX_Vector i0 = init, i1 = Q6_V_vzero();
    i0 = RMPY(i0, Q6_V_vand_VV(c[0], m0f), w[0]);
    i1 = RMPY(i1, Q6_Vub_vlsr_VubR(c[0], 4), w[1]);
    i0 = RMPY(i0, Q6_V_vand_VV(c[1], m0f), w[2]);
    i1 = RMPY(i1, Q6_Vub_vlsr_VubR(c[1], 4), w[3]);
    i0 = RMPY(i0, Q6_V_vand_VV(c[2], m0f), w[4]);
    i1 = RMPY(i1, Q6_Vub_vlsr_VubR(c[2], 4), w[5]);
    i0 = RMPY(i0, Q6_V_vand_VV(c[3], m0f), w[6]);
    i1 = RMPY(i1, Q6_Vub_vlsr_VubR(c[3], 4), w[7]);
    return Q6_Vw_vadd_VwVw(i0, i1);
}

static inline __attribute__((always_inline))
HVX_Vector pack8_dot(const HVX_Vector *c, const int32_t *w, HVX_Vector init) {
    HVX_Vector i0 = init, i1 = Q6_V_vzero();
    i0 = RMPY(i0, c[0], w[0]);
    i1 = RMPY(i1, c[1], w[1]);
    i0 = RMPY(i0, c[2], w[2]);
    i1 = RMPY(i1, c[3], w[3]);
    i0 = RMPY(i0, c[4], w[4]);
    i1 = RMPY(i1, c[5], w[5]);
    i0 = RMPY(i0, c[6], w[6]);
    i1 = RMPY(i1, c[7], w[7]);
    return Q6_Vw_vadd_VwVw(i0, i1);
}

/* PACK6 group: two 16-k halves (separate scales); codes are q+32 */
static inline __attribute__((always_inline))
void pack6_dot(const HVX_Vector *__restrict c, const int32_t *__restrict w, int32_t s0, int32_t s1,
               HVX_Vector m0f, HVX_Vector m30, HVX_Vector *__restrict o0, HVX_Vector *__restrict o1) {
    const HVX_Vector H0 = c[4], H1 = c[5];
    HVX_Vector a = Q6_V_vsplat_R(-32 * s0), b = Q6_V_vzero();
    a = RMPY(a, Q6_V_vor_VV(Q6_V_vand_VV(c[0], m0f), Q6_V_vand_VV(Q6_Vh_vasl_VhR(H0, 4), m30)), w[0]);
    b = RMPY(b, Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c[0], 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(H0, 2), m30)), w[1]);
    a = RMPY(a, Q6_V_vor_VV(Q6_V_vand_VV(c[1], m0f), Q6_V_vand_VV(H0, m30)), w[2]);
    b = RMPY(b, Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c[1], 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(H0, 2), m30)), w[3]);
    *o0 = Q6_Vw_vadd_VwVw(a, b);
    a = Q6_V_vsplat_R(-32 * s1);
    b = Q6_V_vzero();
    a = RMPY(a, Q6_V_vor_VV(Q6_V_vand_VV(c[2], m0f), Q6_V_vand_VV(Q6_Vh_vasl_VhR(H1, 4), m30)), w[4]);
    b = RMPY(b, Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c[2], 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(H1, 2), m30)), w[5]);
    a = RMPY(a, Q6_V_vor_VV(Q6_V_vand_VV(c[3], m0f), Q6_V_vand_VV(H1, m30)), w[6]);
    b = RMPY(b, Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c[3], 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(H1, 2), m30)), w[7]);
    *o1 = Q6_Vw_vadd_VwVw(a, b);
}

/* qf32 accumulation: IEEE sf vmpy/vadd are lowered to qf32 + conversion anyway */
#define QMPY(a, b) Q6_Vqf32_vmpy_VsfVsf((a), (b))
#define QADD(a, b) Q6_Vqf32_vadd_Vqf32Vqf32((a), (b))
#define Q2SF(a)    Q6_Vsf_equals_Vqf32(a)

/* Q4_0: SB = 64 k = [4+4 code vectors | d pair]; per-32 activation scales */
static HVX_Vector dot_q4_0(const HVX_Vector *t, uint32_t K, const act_t *a) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t g = 0U; g < (K >> 5); g += 2U, t += 9) {
        const HVX_VectorPair d = hf_to_sf(t[8]);
        const int32_t *s = a->s16 + 2U * g;
        const HVX_Vector i0 = pack4_dot(t,     a->aw + 8U * g,        Q6_V_vsplat_R(-8 * (s[0] + s[1])), m0f);
        const HVX_Vector i1 = pack4_dot(t + 4, a->aw + 8U * (g + 1U), Q6_V_vsplat_R(-8 * (s[2] + s[3])), m0f);
        const HVX_Vector ds0 = Q2SF(QMPY(Q6_V_lo_W(d), splat_f32(a->as[g])));
        const HVX_Vector ds1 = Q2SF(QMPY(Q6_V_hi_W(d), splat_f32(a->as[g + 1U])));
        acc = QADD(acc, QADD(QMPY(CVTW(i0), ds0), QMPY(CVTW(i1), ds1)));
    }
    return Q2SF(acc);
}

/* Q4_1: SB = 64 k = [8 code vectors | d pair | m pair]; w = d*q + m; per-32 activation scales */
static HVX_Vector dot_q4_1(const HVX_Vector *t, uint32_t K, const act_t *a) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t g = 0U; g < (K >> 5); g += 2U, t += 10) {
        const HVX_VectorPair d = hf_to_sf(t[8]);
        const HVX_VectorPair mn = hf_to_sf(t[9]);
        const int32_t *s = a->s16 + 2U * g;
        const float as0 = a->as[g], as1 = a->as[g + 1U];
        const HVX_Vector i0 = pack4_dot(t,     a->aw + 8U * g,        Q6_V_vzero(), m0f);
        const HVX_Vector i1 = pack4_dot(t + 4, a->aw + 8U * (g + 1U), Q6_V_vzero(), m0f);
        const HVX_Vector ds0 = Q2SF(QMPY(Q6_V_lo_W(d), splat_f32(as0)));
        const HVX_Vector ds1 = Q2SF(QMPY(Q6_V_hi_W(d), splat_f32(as1)));
        acc = QADD(acc, QADD(QMPY(CVTW(i0), ds0), QMPY(CVTW(i1), ds1)));
        acc = QADD(acc, QADD(QMPY(Q6_V_lo_W(mn), splat_f32(as0 * (float)(s[0] + s[1]))),
                             QMPY(Q6_V_hi_W(mn), splat_f32(as1 * (float)(s[2] + s[3])))));
    }
    return Q2SF(acc);
}

/* Q8_0: SB = 64 k = [8+8 code vectors | d pair]; codes q+128; per-32 activation scales */
static HVX_Vector dot_q8_0(const HVX_Vector *t, uint32_t K, const act_t *a) {
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t g = 0U; g < (K >> 5); g += 2U, t += 17) {
        const HVX_VectorPair d = hf_to_sf(t[16]);
        const int32_t *s = a->s16 + 2U * g;
        const HVX_Vector i0 = pack8_dot(t,     a->aw + 8U * g,        Q6_V_vsplat_R(-128 * (s[0] + s[1])));
        const HVX_Vector i1 = pack8_dot(t + 8, a->aw + 8U * (g + 1U), Q6_V_vsplat_R(-128 * (s[2] + s[3])));
        const HVX_Vector ds0 = Q2SF(QMPY(Q6_V_lo_W(d), splat_f32(a->as[g])));
        const HVX_Vector ds1 = Q2SF(QMPY(Q6_V_hi_W(d), splat_f32(a->as[g + 1U])));
        acc = QADD(acc, QADD(QMPY(CVTW(i0), ds0), QMPY(CVTW(i1), ds1)));
    }
    return Q2SF(acc);
}

/* Q4_K: SB = 256 k = [32 code vectors | (d, dmin) | sc[8][32] u8 (2 vec) | m[8][32] u8 (2 vec)].
 * Per-256 activation scale (llama.cpp Q8_K): integer sum_j sc_j*isum_j and sum_j m_j*asum_j per SB,
 * one float step per SB: y += as*(d*SI - dmin*SM). */
static HVX_Vector dot_q4_k(const HVX_Vector *t, uint32_t K, const act_t *a) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t g0 = 0U; g0 < (K >> 5); g0 += 8U, t += 37) {
        HVX_Vector si = Q6_V_vzero(), sm = Q6_V_vzero();
        #pragma unroll
        for (uint32_t h = 0U; h < 2U; ++h) {
            const HVX_VectorPair sc16 = Q6_Wuh_vunpack_Vub(t[33U + h]);
            const HVX_VectorPair mn16 = Q6_Wuh_vunpack_Vub(t[35U + h]);
            #pragma unroll
            for (uint32_t q2 = 0U; q2 < 2U; ++q2) {
                const HVX_VectorPair sc32 = Q6_Ww_vunpack_Vh(q2 ? Q6_V_hi_W(sc16) : Q6_V_lo_W(sc16));
                const HVX_VectorPair mn32 = Q6_Ww_vunpack_Vh(q2 ? Q6_V_hi_W(mn16) : Q6_V_lo_W(mn16));
                #pragma unroll
                for (uint32_t r = 0U; r < 2U; ++r) {
                    const uint32_t j = 4U * h + 2U * q2 + r, g = g0 + j;
                    const HVX_Vector isum = pack4_dot(t + 4U * j, a->aw + 8U * g, Q6_V_vzero(), m0f);
                    const uint32_t sa = (uint32_t)(a->s16[2U * g] + a->s16[2U * g + 1U]) & 0xFFFFU;
                    si = Q6_Vw_vmpyieacc_VwVwVh(si, isum, r ? Q6_V_hi_W(sc32) : Q6_V_lo_W(sc32));
                    sm = Q6_Vw_vmpyiacc_VwVwRh(sm, r ? Q6_V_hi_W(mn32) : Q6_V_lo_W(mn32), (int32_t)(sa | (sa << 16)));
                }
            }
        }
        const HVX_VectorPair dd = hf_to_sf(t[32]);
        const HVX_Vector vas = splat_f32(a->as[g0]);
        acc = VADD(acc, VSUB(VMPY(CVTW(si), VMPY(Q6_V_lo_W(dd), vas)), VMPY(CVTW(sm), VMPY(Q6_V_hi_W(dd), vas))));
    }
    return acc;
}

/* Q6_K: SB = 256 k = [8 x (4 low-nibble + 2 high-bit vectors) | d (+pad) | sc[16][32] i8 (4 vec)].
 * Per-256 activation scale: integer sum_i sc_i*isum16_i per SB, y += as*d*SI. */
static HVX_Vector dot_q6_k(const HVX_Vector *t, uint32_t K, const act_t *a) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m30 = Q6_Vb_vsplat_R(0x30);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t g0 = 0U; g0 < (K >> 5); g0 += 8U, t += 53) {
        HVX_Vector si = Q6_V_vzero();
        #pragma unroll
        for (uint32_t v = 0U; v < 4U; ++v) {
            const HVX_VectorPair sc16 = Q6_Wh_vunpack_Vb(t[49U + v]);
            #pragma unroll
            for (uint32_t gi = 0U; gi < 2U; ++gi) {
                const uint32_t j = 2U * v + gi, g = g0 + j;
                const HVX_VectorPair sc32 = Q6_Ww_vunpack_Vh(gi ? Q6_V_hi_W(sc16) : Q6_V_lo_W(sc16));
                HVX_Vector i0, i1;
                pack6_dot(t + 6U * j, a->aw + 8U * g, a->s16[2U * g], a->s16[2U * g + 1U], m0f, m30, &i0, &i1);
                si = Q6_Vw_vmpyieacc_VwVwVh(si, i0, Q6_V_lo_W(sc32));
                si = Q6_Vw_vmpyieacc_VwVwVh(si, i1, Q6_V_hi_W(sc32));
            }
        }
        acc = VADD(acc, VMPY(CVTW(si), VMPY(Q6_V_lo_W(hf_to_sf(t[48])), splat_f32(a->as[g0]))));
    }
    return acc;
}

static inline HVX_Vector dot_fmt(uint32_t fmt, const HVX_Vector *t, uint32_t K, const act_t *a) {
    switch (fmt) {
        case HEX2_W4G32_Q4_0: return dot_q4_0(t, K, a);
        case HEX2_W4G32_Q4_1: return dot_q4_1(t, K, a);
        case HEX2_W4G32_Q4_K: return dot_q4_k(t, K, a);
        case HEX2_W6G16_Q6_K: return dot_q6_k(t, K, a);
        case HEX2_W8G32_Q8_0: return dot_q8_0(t, K, a);
        default: return Q6_V_vzero();
    }
}

static inline void gemv_store(hex2_hvx_pool_t *p, uint32_t m, uint32_t row, HVX_Vector y) {
    if (p->bias) y = VADD(y, *(const HVX_Vector *)(p->bias + row));
    if (p->half_res) y = VMPY(y, splat_f32(0.5f));
    if (p->out_scale) y = VMPY(y, splat_f32(p->out_scale[m]));
    const uint32_t dm = p->dst_tok ? p->dst_tok[m] : m;
    HVX_Vector *out = (HVX_Vector *)(p->dst + (size_t)dm * p->dst_stride + row);
    *out = p->accumulate ? VADD(*out, y) : y;
}

/* Native HMX weight.n:2x zero-copy 64-row HVX GEMV (symmetric per-row int8 activations).
 * Marked noinline so worker_gemv's outer register pressure never spills inside loop0. */
static __attribute__((noinline)) void gemv_n2x_64(const uint8_t *__restrict tile_b, uint32_t K,
                               const int32_t *__restrict xp, float x_scale,
                               HVX_Vector *__restrict out_lo, HVX_Vector *__restrict out_hi) {
    const HVX_Vector v_f0 = Q6_Vb_vsplat_R((int32_t)0xF0);
    const HVX_Vector *tile = (const HVX_Vector *)tile_b;
    const uint32_t kt_cnt = K >> 5;
    HVX_Vector acc_lo = Q6_V_vzero();
    HVX_Vector acc_hi = Q6_V_vzero();
    for (uint32_t kt = 0U; kt < kt_cnt; ++kt, tile += 8U, xp += 8U) {
        #pragma clang loop unroll(full)
        for (uint32_t k4 = 0U; k4 < 8U; ++k4) {
            const HVX_Vector w = tile[k4];
            const HVX_Vector vx = Q6_V_vsplat_R(xp[k4]);
            const HVX_Vector lo = Q6_V_vand_VV(Q6_Vh_vasl_VhR(w, 4), v_f0);
            const HVX_Vector hi = Q6_V_vand_VV(w, v_f0);
            acc_lo = Q6_Vw_vrmpyacc_VwVbVb(acc_lo, lo, vx);
            acc_hi = Q6_Vw_vrmpyacc_VwVbVb(acc_hi, hi, vx);
        }
    }
    const HVX_VectorPair ws = hf_to_sf(*(const HVX_Vector *)(tile_b + (size_t)K * 32U));
    const HVX_Vector v_xsc = splat_f32(x_scale * 0.0625f);
    *out_lo = VMPY(CVTW(acc_lo), VMPY(Q6_V_lo_W(ws), v_xsc));
    *out_hi = VMPY(CVTW(acc_hi), VMPY(Q6_V_hi_W(ws), v_xsc));
}

/* vlut16 table for 2-bit weight.sc decode: code {0,1,2,3} -> signed int8 {+2,+1,-2,-1}.
 * Entry i = (c1 << 2) | c0 (0..15) sits at even halfword 2*i (Rt=0 selects even halfwords):
 *   low byte = decode(c0), high byte = decode(c1).
 * One vlut16:nomatch widens two 2-bit codes per byte simultaneously into a VectorPair:
 *   Vlo word r = [w(r, k+0), w(r, k+4), w(r, k+2), w(r, k+6)]
 *   Vhi word r = [w(r, k+1), w(r, k+5), w(r, k+3), w(r, k+7)]
 * Scalar shuffeb/shuffob permutes xp[0..3] to match with zero HVX overhead. */
#define SC_PAIR(c0, c1) ((uint16_t)(((uint16_t)(uint8_t)(int8_t)(c1) << 8) | (uint8_t)(int8_t)(c0)))
static const uint16_t g_sc_lut16[64] __attribute__((aligned(128))) = {
    SC_PAIR( 2,  2), 0, SC_PAIR( 1,  2), 0, SC_PAIR(-2,  2), 0, SC_PAIR(-1,  2), 0,
    SC_PAIR( 2,  1), 0, SC_PAIR( 1,  1), 0, SC_PAIR(-2,  1), 0, SC_PAIR(-1,  1), 0,
    SC_PAIR( 2, -2), 0, SC_PAIR( 1, -2), 0, SC_PAIR(-2, -2), 0, SC_PAIR(-1, -2), 0,
    SC_PAIR( 2, -1), 0, SC_PAIR( 1, -1), 0, SC_PAIR(-2, -1), 0, SC_PAIR(-1, -1), 0,
};
#undef SC_PAIR

/* Native HMX weight.sc zero-copy 64-row (2x32) HVX GEMV (symmetric per-row int8 activations).
 * Marked noinline so hvx_worker_entry's outer register pressure never spills v_lut inside loop0. */
static __attribute__((noinline)) void gemv_sc_64(const uint8_t *__restrict tile_b, uint32_t K,
                              const int32_t *__restrict xp, float x_scale,
                              HVX_Vector *__restrict out_lo, HVX_Vector *__restrict out_hi) {
    const HVX_Vector v_lut = *(const HVX_Vector *)g_sc_lut16;
    const HVX_Vector *t_lo = (const HVX_Vector *)tile_b;
    const HVX_Vector *t_hi = (const HVX_Vector *)(tile_b + (size_t)K * 8U);
    const uint32_t kt_cnt = K >> 5;
    HVX_Vector acc_lo = Q6_V_vzero();
    HVX_Vector acc_hi = Q6_V_vzero();
    for (uint32_t kt = 0U; kt < kt_cnt; ++kt, t_lo += 2U, t_hi += 2U, xp += 8U) {
        #pragma clang loop unroll(full)
        for (uint32_t p = 0U; p < 2U; ++p) {
            const int32_t x0 = xp[4U * p + 0U];
            const int32_t x1 = xp[4U * p + 1U];
            const int32_t x2 = xp[4U * p + 2U];
            const int32_t x3 = xp[4U * p + 3U];
            const int64_t pa = Q6_P_combine_RR(x3, x1);
            const int64_t pb = Q6_P_combine_RR(x2, x0);
            const int64_t xe = Q6_P_shuffeb_PP(pa, pb);
            const int64_t xo = Q6_P_shuffob_PP(pa, pb);
            const HVX_Vector vxe0 = Q6_V_vsplat_R((int32_t)xe);
            const HVX_Vector vxo0 = Q6_V_vsplat_R((int32_t)xo);
            const HVX_Vector vxe1 = Q6_V_vsplat_R((int32_t)((uint64_t)xe >> 32));
            const HVX_Vector vxo1 = Q6_V_vsplat_R((int32_t)((uint64_t)xo >> 32));

            const HVX_Vector l = t_lo[p], h = t_hi[p];
            const HVX_Vector l_hi = Q6_Vub_vlsr_VubR(l, 4);
            const HVX_Vector h_hi = Q6_Vub_vlsr_VubR(h, 4);

            const HVX_VectorPair lw0 = Q6_Wh_vlut16_VbVhR_nomatch(l,    v_lut, 0);
            const HVX_VectorPair hw0 = Q6_Wh_vlut16_VbVhR_nomatch(h,    v_lut, 0);
            const HVX_VectorPair lw1 = Q6_Wh_vlut16_VbVhR_nomatch(l_hi, v_lut, 0);
            const HVX_VectorPair hw1 = Q6_Wh_vlut16_VbVhR_nomatch(h_hi, v_lut, 0);

            acc_lo = Q6_Vw_vrmpyacc_VwVbVb(acc_lo, Q6_V_lo_W(lw0), vxe0);
            acc_lo = Q6_Vw_vrmpyacc_VwVbVb(acc_lo, Q6_V_hi_W(lw0), vxo0);
            acc_hi = Q6_Vw_vrmpyacc_VwVbVb(acc_hi, Q6_V_lo_W(hw0), vxe0);
            acc_hi = Q6_Vw_vrmpyacc_VwVbVb(acc_hi, Q6_V_hi_W(hw0), vxo0);

            acc_lo = Q6_Vw_vrmpyacc_VwVbVb(acc_lo, Q6_V_lo_W(lw1), vxe1);
            acc_lo = Q6_Vw_vrmpyacc_VwVbVb(acc_lo, Q6_V_hi_W(lw1), vxo1);
            acc_hi = Q6_Vw_vrmpyacc_VwVbVb(acc_hi, Q6_V_lo_W(hw1), vxe1);
            acc_hi = Q6_Vw_vrmpyacc_VwVbVb(acc_hi, Q6_V_hi_W(hw1), vxo1);
        }
    }
    const HVX_VectorPair ws = hf_to_sf(*(const HVX_Vector *)(tile_b + (size_t)K * 16U));
    const HVX_Vector v_xsc = splat_f32(x_scale);
    *out_lo = VMPY(CVTW(acc_lo), VMPY(Q6_V_lo_W(ws), v_xsc));
    *out_hi = VMPY(CVTW(acc_hi), VMPY(Q6_V_hi_W(ws), v_xsc));
}

/* vlut16 table for 2-bit weight.c decode: code {0,1,2,3} -> signed int8 {0,+1,-2,-1} (native ternary with zero).
 * Exact same 256 B K32xN32 crumb layout and 16-packet zero-spill vlut16:nomatch loop as gemv_sc_64. */
#define C_PAIR(c0, c1) ((uint16_t)(((uint16_t)(uint8_t)(int8_t)(c1) << 8) | (uint8_t)(int8_t)(c0)))
static const uint16_t g_c_lut16[64] __attribute__((aligned(128))) = {
    C_PAIR( 0,  0), 0, C_PAIR( 1,  0), 0, C_PAIR(-2,  0), 0, C_PAIR(-1,  0), 0,
    C_PAIR( 0,  1), 0, C_PAIR( 1,  1), 0, C_PAIR(-2,  1), 0, C_PAIR(-1,  1), 0,
    C_PAIR( 0, -2), 0, C_PAIR( 1, -2), 0, C_PAIR(-2, -2), 0, C_PAIR(-1, -2), 0,
    C_PAIR( 0, -1), 0, C_PAIR( 1, -1), 0, C_PAIR(-2, -1), 0, C_PAIR(-1, -1), 0,
};
#undef C_PAIR

/* Native HMX weight.c zero-copy 64-row (2x32) HVX GEMV (symmetric per-row int8 activations). */
static __attribute__((noinline)) void gemv_c_64(const uint8_t *__restrict tile_b, uint32_t K,
                              const int32_t *__restrict xp, float x_scale,
                              HVX_Vector *__restrict out_lo, HVX_Vector *__restrict out_hi) {
    const HVX_Vector v_lut = *(const HVX_Vector *)g_c_lut16;
    const HVX_Vector *t_lo = (const HVX_Vector *)tile_b;
    const HVX_Vector *t_hi = (const HVX_Vector *)(tile_b + (size_t)K * 8U);
    const uint32_t kt_cnt = K >> 5;
    HVX_Vector acc_lo = Q6_V_vzero();
    HVX_Vector acc_hi = Q6_V_vzero();
    for (uint32_t kt = 0U; kt < kt_cnt; ++kt, t_lo += 2U, t_hi += 2U, xp += 8U) {
        #pragma clang loop unroll(full)
        for (uint32_t p = 0U; p < 2U; ++p) {
            const int32_t x0 = xp[4U * p + 0U];
            const int32_t x1 = xp[4U * p + 1U];
            const int32_t x2 = xp[4U * p + 2U];
            const int32_t x3 = xp[4U * p + 3U];
            const int64_t pa = Q6_P_combine_RR(x3, x1);
            const int64_t pb = Q6_P_combine_RR(x2, x0);
            const int64_t xe = Q6_P_shuffeb_PP(pa, pb);
            const int64_t xo = Q6_P_shuffob_PP(pa, pb);
            const HVX_Vector vxe0 = Q6_V_vsplat_R((int32_t)xe);
            const HVX_Vector vxo0 = Q6_V_vsplat_R((int32_t)xo);
            const HVX_Vector vxe1 = Q6_V_vsplat_R((int32_t)((uint64_t)xe >> 32));
            const HVX_Vector vxo1 = Q6_V_vsplat_R((int32_t)((uint64_t)xo >> 32));

            const HVX_Vector l = t_lo[p], h = t_hi[p];
            const HVX_Vector l_hi = Q6_Vub_vlsr_VubR(l, 4);
            const HVX_Vector h_hi = Q6_Vub_vlsr_VubR(h, 4);

            const HVX_VectorPair lw0 = Q6_Wh_vlut16_VbVhR_nomatch(l,    v_lut, 0);
            const HVX_VectorPair hw0 = Q6_Wh_vlut16_VbVhR_nomatch(h,    v_lut, 0);
            const HVX_VectorPair lw1 = Q6_Wh_vlut16_VbVhR_nomatch(l_hi, v_lut, 0);
            const HVX_VectorPair hw1 = Q6_Wh_vlut16_VbVhR_nomatch(h_hi, v_lut, 0);

            acc_lo = Q6_Vw_vrmpyacc_VwVbVb(acc_lo, Q6_V_lo_W(lw0), vxe0);
            acc_lo = Q6_Vw_vrmpyacc_VwVbVb(acc_lo, Q6_V_hi_W(lw0), vxo0);
            acc_hi = Q6_Vw_vrmpyacc_VwVbVb(acc_hi, Q6_V_lo_W(hw0), vxe0);
            acc_hi = Q6_Vw_vrmpyacc_VwVbVb(acc_hi, Q6_V_hi_W(hw0), vxo0);

            acc_lo = Q6_Vw_vrmpyacc_VwVbVb(acc_lo, Q6_V_lo_W(lw1), vxe1);
            acc_lo = Q6_Vw_vrmpyacc_VwVbVb(acc_lo, Q6_V_hi_W(lw1), vxo1);
            acc_hi = Q6_Vw_vrmpyacc_VwVbVb(acc_hi, Q6_V_lo_W(hw1), vxe1);
            acc_hi = Q6_Vw_vrmpyacc_VwVbVb(acc_hi, Q6_V_hi_W(hw1), vxo1);
        }
    }
    const HVX_VectorPair ws = hf_to_sf(*(const HVX_Vector *)(tile_b + (size_t)K * 16U));
    const HVX_Vector v_xsc = splat_f32(x_scale);
    *out_lo = VMPY(CVTW(acc_lo), VMPY(Q6_V_lo_W(ws), v_xsc));
    *out_hi = VMPY(CVTW(acc_hi), VMPY(Q6_V_hi_W(ws), v_xsc));
}

/* ksplit == 1: one 32-row tile (or 64-row tile for native HMX N2X/SC/C) per item. ksplit > 1: split-K. */
static void worker_gemv(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    const uint32_t M = p->M, K = p->K, st = p->act_stride, fmt = p->fmt, ks = p->ksplit;
    if (hex2_is_native_hmx_fmt(fmt)) {
        if (p->ntiles < p->n_workers && M >= p->n_workers) {
            const uint32_t total = p->ntiles * M;
            for (uint32_t it = tid; it < total; it += p->n_workers) {
                const uint32_t m = it / p->ntiles, ti = it - m * p->ntiles;
                const uint8_t *tile_b = p->tiles + (size_t)ti * p->tile_bytes;
                const uint32_t row = p->row0 + 64U * ti;
                const uint32_t sm = p->src_tok ? p->src_tok[m] : m;
                const int32_t *xp = (const int32_t *)(p->aq + (size_t)sm * st);
                const float x_scale = p->as[(size_t)sm * (st >> 5)];
                HVX_Vector y_lo, y_hi;
                if (fmt == HEX2_W4_HMX_N2X)     gemv_n2x_64(tile_b, K, xp, x_scale, &y_lo, &y_hi);
                else if (fmt == HEX2_W2_HMX_SC) gemv_sc_64(tile_b, K, xp, x_scale, &y_lo, &y_hi);
                else                            gemv_c_64(tile_b, K, xp, x_scale, &y_lo, &y_hi);
                gemv_store(p, m, row, y_lo);
                gemv_store(p, m, row + 32U, y_hi);
            }
            return;
        }
        for (uint32_t ti = tid; ti < p->ntiles; ti += p->n_workers) {
            const uint8_t *tile_b = p->tiles + (size_t)ti * p->tile_bytes;
            const uint32_t row = p->row0 + 64U * ti;
            for (uint32_t m = 0U; m < M; ++m) {
                const uint32_t sm = p->src_tok ? p->src_tok[m] : m;
                const int32_t *xp = (const int32_t *)(p->aq + (size_t)sm * st);
                const float x_scale = p->as[(size_t)sm * (st >> 5)];
                HVX_Vector y_lo, y_hi;
                if (fmt == HEX2_W4_HMX_N2X)     gemv_n2x_64(tile_b, K, xp, x_scale, &y_lo, &y_hi);
                else if (fmt == HEX2_W2_HMX_SC) gemv_sc_64(tile_b, K, xp, x_scale, &y_lo, &y_hi);
                else                            gemv_c_64(tile_b, K, xp, x_scale, &y_lo, &y_hi);
                gemv_store(p, m, row, y_lo);
                gemv_store(p, m, row + 32U, y_hi);
            }
        }
        return;
    }
    if (ks <= 1U) {
        if (p->ntiles < p->n_workers && M >= p->n_workers) {
            const uint32_t total = p->ntiles * M;
            for (uint32_t it = tid; it < total; it += p->n_workers) {
                const uint32_t m = it / p->ntiles, ti = it - m * p->ntiles;
                const HVX_Vector *tile = (const HVX_Vector *)(p->tiles + (size_t)ti * p->tile_bytes);
                const uint32_t row = p->row0 + HEX2_TILE_ROWS * ti;
                const uint32_t sm = p->src_tok ? p->src_tok[m] : m;
                const act_t a = {
                    (const int32_t *)(p->aq + (size_t)sm * st),
                    p->as + (size_t)sm * (st >> 5),
                    p->asum16 + (size_t)sm * (st >> 4),
                };
                gemv_store(p, m, row, dot_fmt(fmt, tile, K, &a));
            }
            return;
        }
        for (uint32_t ti = tid; ti < p->ntiles; ti += p->n_workers) {
            const HVX_Vector *tile = (const HVX_Vector *)(p->tiles + (size_t)ti * p->tile_bytes);
            const uint32_t row = p->row0 + HEX2_TILE_ROWS * ti;
            for (uint32_t m = 0U; m < M; ++m) {
                const uint32_t sm = p->src_tok ? p->src_tok[m] : m;
                const act_t a = {
                    (const int32_t *)(p->aq + (size_t)sm * st),
                    p->as + (size_t)sm * (st >> 5),
                    p->asum16 + (size_t)sm * (st >> 4),
                };
                gemv_store(p, m, row, dot_fmt(fmt, tile, K, &a));
            }
        }
        return;
    }
    const uint32_t sbk = (fmt == HEX2_W4G32_Q4_K || fmt == HEX2_W6G16_Q6_K) ? 256U : 64U;
    const uint32_t nsb = K / sbk, sbv = p->tile_bytes / nsb / 128U;
    const uint32_t items = p->ntiles * ks;
    for (uint32_t i = tid; i < items; i += p->n_workers) {
        const uint32_t ti = i / ks, kp = i - ti * ks;
        const uint32_t sb0 = nsb * kp / ks, sb1 = nsb * (kp + 1U) / ks;
        const HVX_Vector *t = (const HVX_Vector *)(p->tiles + (size_t)ti * p->tile_bytes) + sb0 * sbv;
        const uint32_t k0 = sb0 * sbk;
        for (uint32_t m = 0U; m < M; ++m) {
            const uint32_t sm = p->src_tok ? p->src_tok[m] : m;
            const act_t a = {
                (const int32_t *)(p->aq + (size_t)sm * st + k0),
                p->as + (size_t)sm * (st >> 5) + (k0 >> 5),
                p->asum16 + (size_t)sm * (st >> 4) + (k0 >> 4),
            };
            ((HVX_Vector *)p->part)[(size_t)i * M + m] = dot_fmt(fmt, t, (sb1 - sb0) * sbk, &a);
        }
    }
    pool_barrier(p, sense);
    for (uint32_t ti = tid; ti < p->ntiles; ti += p->n_workers) {
        const uint32_t row = p->row0 + HEX2_TILE_ROWS * ti;
        for (uint32_t m = 0U; m < M; ++m) {
            const HVX_Vector *pt = (const HVX_Vector *)p->part + (size_t)(ti * ks) * M + m;
            HVX_Vector y = pt[0];
            for (uint32_t kp = 1U; kp < ks; ++kp) y = VADD(y, pt[(size_t)kp * M]);
            gemv_store(p, m, row, y);
        }
    }
}

/* Interleaved 2-vector (128-lane) QF16 sigmoid for FP32 activations: evaluates sigmoid(z) in native
 * Q6_Vqf16 (SLOT0123, 2x lane width) with exact underflow zeroing for |z| >= 9.5 (max rel err < 8e-4,
 * exact 0.0 / 1.0 at extremes, 0 stack spills). Outer multiply stays in full FP32 (Q6_Vqf32). */
static inline __attribute__((always_inline))
void hvx_sigmoid_qf16_x2(HVX_Vector z0, HVX_Vector z1,
                         HVX_Vector *__restrict s0, HVX_Vector *__restrict s1) {
    const HVX_Vector sign_h = Q6_Vh_vsplat_R((int32_t)0x8000);
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector c_m95  = Q6_Vh_vsplat_R((int32_t)0xC8C0); /* -9.5h (exp(-9.5)=7.49e-5, full normal FP16) */
    const HVX_Vector c_l2e  = Q6_Vh_vsplat_R((int32_t)0x3DC5); /* log2(e) */
    const HVX_Vector c_half = Q6_Vh_vsplat_R((int32_t)0x3800); /* 0.5h */
    const HVX_Vector c_p3q  = Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R(0x2B1C), zero);
    const HVX_Vector c_p2   = Q6_Vh_vsplat_R(0x33B0);
    const HVX_Vector c_p1   = Q6_Vh_vsplat_R(0x398C);
    const HVX_Vector c_one  = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector c_twoq = Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R(0x4000), zero);
    const HVX_Vector c_mag  = Q6_Vh_vsplat_R(0x77BA);

    const HVX_Vector na0 = Q6_V_vor_VV(z0, sign_h);
    const HVX_Vector na1 = Q6_V_vor_VV(z1, sign_h);
    const HVX_VectorPred live0 = Q6_Q_vcmp_gt_VhfVhf(na0, c_m95);
    const HVX_VectorPred live1 = Q6_Q_vcmp_gt_VhfVhf(na1, c_m95);
    const HVX_Vector xc0 = Q6_Vhf_vmax_VhfVhf(na0, c_m95);
    const HVX_Vector xc1 = Q6_Vhf_vmax_VhfVhf(na1, c_m95);

    const HVX_Vector tq0 = Q6_Vqf16_vmpy_VhfVhf(xc0, c_l2e);
    const HVX_Vector tq1 = Q6_Vqf16_vmpy_VhfVhf(xc1, c_l2e);
    const HVX_Vector k0  = Q6_Vh_vcvt_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(tq0, c_half)));
    const HVX_Vector k1  = Q6_Vh_vcvt_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(tq1, c_half)));
    const HVX_Vector fq0 = Q6_Vqf16_vsub_Vqf16Vhf(tq0, Q6_Vhf_vcvt_Vh(k0));
    const HVX_Vector fq1 = Q6_Vqf16_vsub_Vqf16Vhf(tq1, Q6_Vhf_vcvt_Vh(k1));

    HVX_Vector p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(c_p3q, fq0), c_p2);
    HVX_Vector p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(c_p3q, fq1), c_p2);
    p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(p0, fq0), c_p1);
    p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(p1, fq1), c_p1);
    p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(p0, fq0), c_one);
    p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(p1, fq1), c_one);

    const HVX_Vector e0 = Q6_V_vmux_QVV(live0, Q6_Vh_vadd_VhVh(Q6_Vhf_equals_Vqf16(p0), Q6_Vh_vasl_VhR(k0, 10)), zero);
    const HVX_Vector e1 = Q6_V_vmux_QVV(live1, Q6_Vh_vadd_VhVh(Q6_Vhf_equals_Vqf16(p1), Q6_Vh_vasl_VhR(k1, 10)), zero);
    const HVX_Vector d0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(c_one, e0));
    const HVX_Vector d1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(c_one, e1));

    HVX_Vector r0 = Q6_Vh_vsub_VhVh(c_mag, d0);
    HVX_Vector r1 = Q6_Vh_vsub_VhVh(c_mag, d1);
    r0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(r0, zero),
                                                      Q6_Vqf16_vsub_Vqf16Vqf16(c_twoq, Q6_Vqf16_vmpy_VhfVhf(d0, r0))));
    r1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(r1, zero),
                                                      Q6_Vqf16_vsub_Vqf16Vqf16(c_twoq, Q6_Vqf16_vmpy_VhfVhf(d1, r1))));
    r0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(r0, zero),
                                                      Q6_Vqf16_vsub_Vqf16Vqf16(c_twoq, Q6_Vqf16_vmpy_VhfVhf(d0, r0))));
    r1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(r1, zero),
                                                      Q6_Vqf16_vsub_Vqf16Vqf16(c_twoq, Q6_Vqf16_vmpy_VhfVhf(d1, r1))));

    const HVX_Vector sn0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e0, r0));
    const HVX_Vector sn1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e1, r1));
    *s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero, z0), sn0, r0);
    *s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero, z1), sn1, r1);
}

static void worker_swiglu(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t mode = p->swiglu_mode;
    const HVX_Vector *vg = (const HVX_Vector *)p->src0;
    HVX_Vector *vd       = (HVX_Vector *)p->dst;
    if (mode == HEX2_SWIGLU_SILU) {
        const uint32_t n_vecs = (p->M * p->N) >> 5;
        const uint32_t i0 = (n_vecs * tid) / p->n_workers;
        const uint32_t i1 = (n_vecs * (tid + 1U)) / p->n_workers;
        uint32_t i = i0;
        for (; i + 4U <= i1; i += 4U) {
            const HVX_Vector x0 = vg[i + 0U], x1 = vg[i + 1U];
            const HVX_Vector x2 = vg[i + 2U], x3 = vg[i + 3U];
            HVX_Vector sh0, sh1;
            hvx_sigmoid_qf16_x2(Q6_Vhf_vcvt_VsfVsf(x0, x1), Q6_Vhf_vcvt_VsfVsf(x2, x3), &sh0, &sh1);
            const HVX_VectorPair sp0 = Q6_Wsf_vcvt_Vhf(sh0);
            const HVX_VectorPair sp1 = Q6_Wsf_vcvt_Vhf(sh1);
            vd[i + 0U] = Q2SF(QMPY(x0, Q6_V_lo_W(sp0)));
            vd[i + 1U] = Q2SF(QMPY(x1, Q6_V_hi_W(sp0)));
            vd[i + 2U] = Q2SF(QMPY(x2, Q6_V_lo_W(sp1)));
            vd[i + 3U] = Q2SF(QMPY(x3, Q6_V_hi_W(sp1)));
        }
        for (; i < i1; ++i) vd[i] = hvx_silu(vg[i]);
        return;
    }
    if (mode == HEX2_SWIGLU_RELU) {
        const uint32_t n_vecs = (p->M * p->N) >> 5;
        const uint32_t i0 = (n_vecs * tid) / p->n_workers;
        const uint32_t i1 = (n_vecs * (tid + 1U)) / p->n_workers;
        for (uint32_t i = i0; i < i1; ++i) vd[i] = hvx_relu(vg[i]);
        return;
    }
    if (mode == HEX2_SWIGLU_GLU) {
        const uint32_t M = p->M, N = p->N, nv = N >> 5;
        if (M >= p->n_workers) {
            const uint32_t r0 = (M * tid) / p->n_workers;
            const uint32_t r1 = (M * (tid + 1U)) / p->n_workers;
            for (uint32_t r = r0; r < r1; ++r) {
                const HVX_Vector *__restrict row = (const HVX_Vector *)(p->src0 + (size_t)r * (2U * N));
                HVX_Vector *__restrict out = (HVX_Vector *)(p->dst + (size_t)r * N);
                uint32_t v = 0U;
                for (; v + 4U <= nv; v += 4U) {
                    const HVX_Vector a0 = row[v + 0U], a1 = row[v + 1U];
                    const HVX_Vector a2 = row[v + 2U], a3 = row[v + 3U];
                    const HVX_Vector b0 = row[v + nv + 0U], b1 = row[v + nv + 1U];
                    const HVX_Vector b2 = row[v + nv + 2U], b3 = row[v + nv + 3U];
                    HVX_Vector sh0, sh1;
                    hvx_sigmoid_qf16_x2(Q6_Vhf_vcvt_VsfVsf(b0, b1), Q6_Vhf_vcvt_VsfVsf(b2, b3), &sh0, &sh1);
                    const HVX_VectorPair sp0 = Q6_Wsf_vcvt_Vhf(sh0);
                    const HVX_VectorPair sp1 = Q6_Wsf_vcvt_Vhf(sh1);
                    out[v + 0U] = Q2SF(QMPY(a0, Q6_V_lo_W(sp0)));
                    out[v + 1U] = Q2SF(QMPY(a1, Q6_V_hi_W(sp0)));
                    out[v + 2U] = Q2SF(QMPY(a2, Q6_V_lo_W(sp1)));
                    out[v + 3U] = Q2SF(QMPY(a3, Q6_V_hi_W(sp1)));
                }
                for (; v < nv; ++v) out[v] = VMPY(row[v], hvx_sigmoid(row[v + nv]));
            }
        } else {
            const uint32_t v0 = (nv * tid) / p->n_workers;
            const uint32_t v1 = (nv * (tid + 1U)) / p->n_workers;
            for (uint32_t r = 0U; r < M; ++r) {
                const HVX_Vector *__restrict row = (const HVX_Vector *)(p->src0 + (size_t)r * (2U * N));
                HVX_Vector *__restrict out = (HVX_Vector *)(p->dst + (size_t)r * N);
                uint32_t v = v0;
                for (; v + 4U <= v1; v += 4U) {
                    const HVX_Vector a0 = row[v + 0U], a1 = row[v + 1U];
                    const HVX_Vector a2 = row[v + 2U], a3 = row[v + 3U];
                    const HVX_Vector b0 = row[v + nv + 0U], b1 = row[v + nv + 1U];
                    const HVX_Vector b2 = row[v + nv + 2U], b3 = row[v + nv + 3U];
                    HVX_Vector sh0, sh1;
                    hvx_sigmoid_qf16_x2(Q6_Vhf_vcvt_VsfVsf(b0, b1), Q6_Vhf_vcvt_VsfVsf(b2, b3), &sh0, &sh1);
                    const HVX_VectorPair sp0 = Q6_Wsf_vcvt_Vhf(sh0);
                    const HVX_VectorPair sp1 = Q6_Wsf_vcvt_Vhf(sh1);
                    out[v + 0U] = Q2SF(QMPY(a0, Q6_V_lo_W(sp0)));
                    out[v + 1U] = Q2SF(QMPY(a1, Q6_V_hi_W(sp0)));
                    out[v + 2U] = Q2SF(QMPY(a2, Q6_V_lo_W(sp1)));
                    out[v + 3U] = Q2SF(QMPY(a3, Q6_V_hi_W(sp1)));
                }
                for (; v < v1; ++v) out[v] = VMPY(row[v], hvx_sigmoid(row[v + nv]));
            }
        }
        return;
    }
    const uint32_t n_vecs = (p->M * p->N) >> 5;
    const HVX_Vector *vu = (const HVX_Vector *)p->src1;
    const uint32_t i0 = (n_vecs * tid) / p->n_workers;
    const uint32_t i1 = (n_vecs * (tid + 1U)) / p->n_workers;
    if (p->act == HEX2_ACT_GEGLU) {
        for (uint32_t i = i0; i < i1; ++i)
            vd[i] = Q6_Vsf_vmpy_VsfVsf(hvx_gelu(vg[i]), vu[i]);
    } else if (p->act == HEX2_ACT_RELU) {
        for (uint32_t i = i0; i < i1; ++i)
            vd[i] = Q6_Vsf_vmpy_VsfVsf(hvx_relu(vg[i]), vu[i]);
    } else {
        const HVX_Vector zero = Q6_V_vzero();
        uint32_t i = i0;
        for (; i + 4U <= i1; i += 4U) {
            const HVX_Vector g0 = vg[i + 0U], g1 = vg[i + 1U];
            const HVX_Vector g2 = vg[i + 2U], g3 = vg[i + 3U];
            HVX_Vector sh0, sh1;
            hvx_sigmoid_qf16_x2(Q6_Vhf_vcvt_VsfVsf(g0, g1), Q6_Vhf_vcvt_VsfVsf(g2, g3), &sh0, &sh1);
            const HVX_VectorPair sp0 = Q6_Wsf_vcvt_Vhf(sh0);
            const HVX_VectorPair sp1 = Q6_Wsf_vcvt_Vhf(sh1);
            vd[i + 0U] = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(g0, Q6_V_lo_W(sp0)), Q6_Vqf32_vadd_VsfVsf(vu[i + 0U], zero)));
            vd[i + 1U] = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(g1, Q6_V_hi_W(sp0)), Q6_Vqf32_vadd_VsfVsf(vu[i + 1U], zero)));
            vd[i + 2U] = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(g2, Q6_V_lo_W(sp1)), Q6_Vqf32_vadd_VsfVsf(vu[i + 2U], zero)));
            vd[i + 3U] = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(g3, Q6_V_hi_W(sp1)), Q6_Vqf32_vadd_VsfVsf(vu[i + 3U], zero)));
        }
        for (; i < i1; ++i) vd[i] = Q6_Vsf_vmpy_VsfVsf(hvx_silu(vg[i]), vu[i]);
    }
}

/* 1D depthwise conv over [T x D] with compile-time folded BN weights w[K x D] and b[D], optional SiLU.
 * Fast path (ck == 9, nv >= 8): channel-parallel sliding window keeps all 9 weights and 9 frame vectors
 * resident in HVX registers (9x less activation traffic, Tx less weight traffic, qf32 SLOT0123 FMA). */
static void worker_conv_dw(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t T = p->M, D = p->N, nv = D >> 5, ck = p->K, pad = ck >> 1;
    const uint32_t do_silu = p->act & HEX2_CONV_SILU;
    const HVX_Vector *__restrict vw = (const HVX_Vector *)p->gamma;
    const HVX_Vector *__restrict vb = (const HVX_Vector *)p->bias;
    const HVX_Vector *__restrict vx = (const HVX_Vector *)p->src0;
    HVX_Vector *__restrict vo = (HVX_Vector *)p->dst;
    const HVX_Vector zero = Q6_V_vzero();
    if (ck == 9U && nv >= p->n_workers) {
        for (uint32_t v = tid; v < nv; v += p->n_workers) {
            const HVX_Vector w0 = vw[0U * nv + v], w1 = vw[1U * nv + v], w2 = vw[2U * nv + v];
            const HVX_Vector w3 = vw[3U * nv + v], w4 = vw[4U * nv + v], w5 = vw[5U * nv + v];
            const HVX_Vector w6 = vw[6U * nv + v], w7 = vw[7U * nv + v], w8 = vw[8U * nv + v];
            const HVX_Vector bq = vb ? Q6_Vqf32_vadd_VsfVsf(vb[v], zero) : zero;
            HVX_Vector x0 = zero, x1 = zero, x2 = zero, x3 = zero;
            HVX_Vector x4 = (0U < T) ? vx[0U * nv + v] : zero;
            HVX_Vector x5 = (1U < T) ? vx[1U * nv + v] : zero;
            HVX_Vector x6 = (2U < T) ? vx[2U * nv + v] : zero;
            HVX_Vector x7 = (3U < T) ? vx[3U * nv + v] : zero;
            HVX_Vector x8 = (4U < T) ? vx[4U * nv + v] : zero;
            for (uint32_t t = 0U; t < T; ++t) {
                HVX_Vector a = QADD(bq, QMPY(x0, w0));
                a = QADD(a, QMPY(x1, w1));
                a = QADD(a, QMPY(x2, w2));
                a = QADD(a, QMPY(x3, w3));
                a = QADD(a, QMPY(x4, w4));
                a = QADD(a, QMPY(x5, w5));
                a = QADD(a, QMPY(x6, w6));
                a = QADD(a, QMPY(x7, w7));
                a = QADD(a, QMPY(x8, w8));
                const HVX_Vector acc = Q2SF(a);
                vo[(size_t)t * nv + v] = do_silu ? hvx_silu(acc) : acc;
                x0 = x1; x1 = x2; x2 = x3; x3 = x4;
                x4 = x5; x5 = x6; x6 = x7; x7 = x8;
                x8 = (t + 5U < T) ? vx[(size_t)(t + 5U) * nv + v] : zero;
            }
        }
        return;
    }
    const uint32_t total = T * nv;
    for (uint32_t it = tid; it < total; it += p->n_workers) {
        const uint32_t t = it / nv, v = it - t * nv;
        HVX_Vector acc_q = vb ? Q6_Vqf32_vadd_VsfVsf(vb[v], zero) : zero;
        if (t >= pad && t + pad < T) {
            const uint32_t t0 = t - pad;
            for (uint32_t ki = 0U; ki < ck; ++ki)
                acc_q = QADD(acc_q, QMPY(vx[(size_t)(t0 + ki) * nv + v], vw[(size_t)ki * nv + v]));
        } else {
            for (uint32_t ki = 0U; ki < ck; ++ki) {
                const int32_t ti = (int32_t)t + (int32_t)ki - (int32_t)pad;
                if (ti >= 0 && (uint32_t)ti < T)
                    acc_q = QADD(acc_q, QMPY(vx[(size_t)ti * nv + v], vw[(size_t)ki * nv + v]));
            }
        }
        const HVX_Vector acc = Q2SF(acc_q);
        vo[(size_t)t * nv + v] = do_silu ? hvx_silu(acc) : acc;
    }
}

/* Broadcast a word with a lane permutation. Both scales and probabilities
 * stay on the vector path, avoiding a scalar VTCM load or extract per row. */
static const uint32_t g_bcast_ctrl[32] __attribute__((aligned(128))) = {
    0x00000000, 0x04040404, 0x08080808, 0x0c0c0c0c, 0x10101010, 0x14141414, 0x18181818, 0x1c1c1c1c,
    0x20202020, 0x24242424, 0x28282828, 0x2c2c2c2c, 0x30303030, 0x34343434, 0x38383838, 0x3c3c3c3c,
    0x40404040, 0x44444444, 0x48484848, 0x4c4c4c4c, 0x50505050, 0x54545454, 0x58585858, 0x5c5c5c5c,
    0x60606060, 0x64646464, 0x68686868, 0x6c6c6c6c, 0x70707070, 0x74747474, 0x78787878, 0x7c7c7c7c,
};

static inline HVX_Vector broadcast_word(HVX_Vector x, uint32_t byte) {
    return Q6_V_vdelta_VV(Q6_V_vror_VR(x, byte & 127U), *(const HVX_Vector *)g_bcast_ctrl);
}

/* Bidirectional Transformer-XL relative-position MHSA for arbitrary hd % 32 == 0 <= 256 (e.g. hd=160, nv=5).
 * Score(q, k) = (dot(Q[q] + u, K[k]) + dot(Q[q] + v, P[(T - 1 - q) + k])) / sqrt(hd).
 * Uses 32-key tiled online softmax with HVX exp(-x) and FP32 V accumulation (zero T*T score allocation). */
static void worker_rel_pos_attn(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t T = p->M, H = p->n_heads, hd = p->hd, nv = hd >> 5, D = H * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    const HVX_Vector *pu_all = (const HVX_Vector *)p->q_gamma;
    const HVX_Vector *pv_all = (const HVX_Vector *)p->k_gamma;
    const uint32_t total = H * T;
    float sc_buf[32] __attribute__((aligned(128)));
    for (uint32_t it = tid; it < total; it += p->n_workers) {
        const uint32_t h = it / T, q = it - h * T;
        const HVX_Vector *qh = (const HVX_Vector *)(p->q_buf + (size_t)q * D + h * hd);
        const HVX_Vector *uh = pu_all + (size_t)h * nv;
        const HVX_Vector *vh_b = pv_all + (size_t)h * nv;
        HVX_Vector qu[8], qv[8], acc[8];
        for (uint32_t v = 0U; v < nv; ++v) {
            qu[v] = VADD(qh[v], uh[v]);
            qv[v] = VADD(qh[v], vh_b[v]);
            acc[v] = Q6_V_vzero();
        }
        float mx = -1.0e30f;
        float sum_e = 0.0f;
        const uint32_t p_base = (T - 1U) - q;
        for (uint32_t k0 = 0U; k0 < T; k0 += 32U) {
            const uint32_t blk = (T - k0 < 32U) ? (T - k0) : 32U;
            for (uint32_t j = 0U; j < blk; ++j) {
                const uint32_t k = k0 + j;
                const HVX_Vector *kh = (const HVX_Vector *)(p->k_buf + (size_t)k * D + h * hd);
                const HVX_Vector *ph = (const HVX_Vector *)(p->src1 + (size_t)(p_base + k) * D + h * hd);
                HVX_Vector d_ac = Q6_V_vzero();
                HVX_Vector d_bd = Q6_V_vzero();
                for (uint32_t v = 0U; v < nv; ++v) {
                    d_ac = QADD(d_ac, QMPY(qu[v], kh[v]));
                    d_bd = QADD(d_bd, QMPY(qv[v], ph[v]));
                }
                sc_buf[j] = hsum_f32_vec(Q2SF(QADD(d_ac, d_bd))) * scale;
            }
            for (uint32_t j = blk; j < 32U; ++j) sc_buf[j] = -1.0e30f;
            for (uint32_t l = 0U; l < 128U; l += 32U)
                __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)sc_buf + l) : "memory");
            const HVX_Vector sv = *(const HVX_Vector *)sc_buf;
            const float blk_mx = hmax_f32_vec(sv);
            const float new_mx = (k0 == 0U || blk_mx > mx) ? blk_mx : mx;
            if (k0 > 0U && new_mx > mx) {
                const float alpha = expf(mx - new_mx);
                const HVX_Vector va = splat_f32(alpha);
                sum_e *= alpha;
                for (uint32_t v = 0U; v < nv; ++v) acc[v] = VMPY(acc[v], va);
            }
            mx = new_mx;
            HVX_Vector pv = hvx_exp_neg(VSUB(sv, splat_f32(mx)));
            if (blk < 32U) pv = Q6_V_vmux_QVV(Q6_Q_vsetq_R(blk * 4U), pv, Q6_V_vzero());
            sum_e += hsum_f32_vec(pv);
            for (uint32_t j = 0U; j < blk; ++j) {
                const HVX_Vector w = broadcast_word(pv, j * 4U);
                const HVX_Vector *vv = (const HVX_Vector *)(p->v_buf + (size_t)(k0 + j) * D + h * hd);
                for (uint32_t v = 0U; v < nv; ++v) acc[v] = VADD(acc[v], VMPY(w, vv[v]));
            }
        }
        const HVX_Vector vinv = splat_f32(sum_e > 0.0f ? (1.0f / sum_e) : 0.0f);
        HVX_Vector *out = (HVX_Vector *)(p->attn_out + (size_t)q * D + h * hd);
        for (uint32_t v = 0U; v < nv; ++v) out[v] = VMPY(acc[v], vinv);
    }
}

/* MoE router: exact FP32 dot products of [M x K] activations in VTCM against DMA-streamed router
 * weights [ne x K] (FP32 or FP16) in VTCM, followed on the final chunk by softmax/sigmoid +
 * deterministic Top-K (lowest expert index wins ties) + optional renorm + scale -> moe_route[M]
 * in cached DDR (cleaned to memory with dccleana + syncht for VM / host visibility). */
static void worker_router_topk(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    const uint32_t M = p->M, K = p->K, E = p->router_E, e0 = p->router_e0, ne = p->ntiles;
    const uint32_t nv32 = K >> 5;
    const uint32_t total = M * ne;
    for (uint32_t it = tid; it < total; it += p->n_workers) {
        const uint32_t m = it / ne, el = it - m * ne;
        const HVX_Vector *vx = (const HVX_Vector *)(p->src0 + (size_t)m * K);
        HVX_Vector acc = Q6_V_vzero();
        if (p->fmt == HEX2_W_FP16) {
            const HVX_Vector *vw = (const HVX_Vector *)(p->tiles + (size_t)el * p->tile_bytes);
            const uint32_t nv64 = K >> 6;
            for (uint32_t j = 0U; j < nv64; ++j) {
                const HVX_VectorPair wp = hf_to_sf(vw[j]);
                acc = QADD(acc, QMPY(vx[2U * j], Q6_V_lo_W(wp)));
                acc = QADD(acc, QMPY(vx[2U * j + 1U], Q6_V_hi_W(wp)));
            }
        } else {
            const HVX_Vector *vw = (const HVX_Vector *)(p->tiles + (size_t)el * p->tile_bytes);
            for (uint32_t j = 0U; j < nv32; ++j) {
                acc = QADD(acc, QMPY(vx[j], vw[j]));
            }
        }
        p->router_logits[(size_t)m * E + e0 + el] = hsum_f32_vec(Q2SF(acc));
    }
    if (!p->router_finalize) return;
    pool_barrier(p, sense);

    const uint32_t flags = p->router_flags;
    const uint32_t is_sigmoid = (flags & HEX2_RTR_SIGMOID) != 0U;
    const uint32_t do_renorm = (flags & HEX2_RTR_RENORM) != 0U;
    const uint32_t topk_first = (flags & HEX2_RTR_TOPK_FIRST) != 0U;
    uint32_t k_exp = p->router_topk;
    if (k_exp > HEX2_MOE_MAX_TOPK) k_exp = HEX2_MOE_MAX_TOPK;
    if (k_exp > E) k_exp = E;
    const float rscale = p->router_scale;

    for (uint32_t m = tid; m < M; m += p->n_workers) {
        float *z = p->router_logits + (size_t)m * E;
        if (!topk_first) {
            if (!is_sigmoid) {
                float mx = z[0];
                for (uint32_t e = 1U; e < E; ++e) if (z[e] > mx) mx = z[e];
                float sum = 0.0f;
                for (uint32_t e = 0U; e < E; ++e) {
                    z[e] = expf(z[e] - mx);
                    sum += z[e];
                }
                const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                for (uint32_t e = 0U; e < E; ++e) z[e] *= inv;
            } else {
                for (uint32_t e = 0U; e < E; ++e) z[e] = 1.0f / (1.0f + expf(-z[e]));
            }
        }
        uint16_t chosen[HEX2_MOE_MAX_TOPK];
        float vals[HEX2_MOE_MAX_TOPK];
        for (uint32_t ki = 0U; ki < k_exp; ++ki) {
            uint32_t best_e = 0U;
            float best_v = -INFINITY;
            int found = 0;
            for (uint32_t e = 0U; e < E; ++e) {
                int used = 0;
                for (uint32_t j = 0U; j < ki; ++j) if (chosen[j] == (uint16_t)e) { used = 1; break; }
                if (used) continue;
                /* Strict > guarantees deterministic lowest-index tie breaking */
                if (!found || z[e] > best_v) {
                    best_v = z[e];
                    best_e = e;
                    found = 1;
                }
            }
            chosen[ki] = (uint16_t)best_e;
            vals[ki] = best_v;
        }
        if (topk_first) {
            if (!is_sigmoid) {
                const float mx = vals[0];
                float sum = 0.0f;
                for (uint32_t ki = 0U; ki < k_exp; ++ki) {
                    vals[ki] = expf(vals[ki] - mx);
                    sum += vals[ki];
                }
                const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                for (uint32_t ki = 0U; ki < k_exp; ++ki) vals[ki] *= inv;
            } else {
                for (uint32_t ki = 0U; ki < k_exp; ++ki) vals[ki] = 1.0f / (1.0f + expf(-vals[ki]));
                if (do_renorm) {
                    float sum = 0.0f;
                    for (uint32_t ki = 0U; ki < k_exp; ++ki) sum += vals[ki];
                    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                    for (uint32_t ki = 0U; ki < k_exp; ++ki) vals[ki] *= inv;
                }
            }
        } else if (do_renorm) {
            float sum = 0.0f;
            for (uint32_t ki = 0U; ki < k_exp; ++ki) sum += vals[ki];
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (uint32_t ki = 0U; ki < k_exp; ++ki) vals[ki] *= inv;
        }
        if (rscale != 1.0f) {
            for (uint32_t ki = 0U; ki < k_exp; ++ki) vals[ki] *= rscale;
        }
        hex2_moe_route_t *rt = &p->moe_route[m];
        memset(rt, 0, sizeof(*rt));
        rt->n_used = k_exp;
        for (uint32_t ki = 0U; ki < k_exp; ++ki) {
            rt->exp_id[ki] = chosen[ki];
            rt->weight[ki] = vals[ki];
        }
        for (uint32_t l = 0U; l < sizeof(hex2_moe_route_t); l += 32U) {
            __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)rt + l) : "memory");
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

/* CPU co-streaming exchange. HVX stores land in L2: dccleana pushes each line to memory, where the
 * CPU reads it; syncht before the worker reports done, so the VM thread's flag store comes after. */
static void worker_export(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t n_vecs = (p->M * p->N) >> 5;
    const HVX_Vector *vs = (const HVX_Vector *)p->src0;
    HVX_Vector *vd = (HVX_Vector *)p->dst;
    for (uint32_t i = tid; i < n_vecs; i += p->n_workers) {
        vd[i] = vs[i];
        for (uint32_t l = 0U; l < 128U; l += 32U) __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)&vd[i] + l) : "memory");
    }
    __asm__ volatile("syncht" ::: "memory");
}

/* CPU stores are visible to DSP loads once stale DSP copies are dropped (dcinva) */
static void worker_add(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t n_vecs = (p->M * p->N) >> 5;
    const HVX_Vector *vs = (const HVX_Vector *)p->src0;
    HVX_Vector *vd = (HVX_Vector *)p->dst;
    for (uint32_t i = tid; i < n_vecs; i += p->n_workers)
        for (uint32_t l = 0U; l < 128U; l += 32U) __asm__ volatile("dcinva(%0)" :: "r"((const uint8_t *)&vs[i] + l) : "memory");
    for (uint32_t i = tid; i < n_vecs; i += p->n_workers) vd[i] = Q6_Vsf_vadd_VsfVsf(vd[i], vs[i]);
}

/* ---------------------------------------------------------------- attention */

static inline void head_rmsnorm(float *__restrict x, uint32_t hd, const float *__restrict gamma, float eps) {
    const HVX_Vector *vx = (const HVX_Vector *)x;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t v = 0U; v < (hd >> 5); ++v) acc = VADD(acc, VMPY(vx[v], vx[v]));
    const HVX_Vector inv = splat_f32(1.0f / sqrtf(hsum_f32_vec(acc) / (float)hd + eps));
    HVX_Vector *vo = (HVX_Vector *)x;
    const HVX_Vector *vg = (const HVX_Vector *)gamma;
    for (uint32_t v = 0U; v < (hd >> 5); ++v) vo[v] = VMPY(VMPY(vx[v], inv), vg[v]);
}

/* The conversion truncates. Bias by signed 0.5 for round-half-away, then
 * saturate symmetrically before packing. Two 64-wide heads share a vector
 * but never write the same bytes. */
static inline void quant_kv(const HVX_Vector *__restrict src, int8_t *__restrict q, uint16_t *__restrict scale, uint32_t off, uint32_t nv) {
    HVX_Vector h[2];
    for (uint32_t i = 0; i < nv; i += 2U) {
        HVX_Vector w[2], d[2];
        #pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
            const HVX_Vector x = src[i + j];
            const float a = hmax_f32_vec(Q6_Vsf_vabs_Vsf(x));
            d[j] = VMPY(splat_f32(a), splat_f32(1.0f / 127.0f));
            /* An approximate reciprocal can flip halfway cases in HMX's FP16 projections.
             * Guard denormals below FP16 min subnormal * 127 so inv never overflows to +inf. */
            const HVX_Vector f = VMPY(x, splat_f32(a > 1e-7f ? 127.0f / a : 0.0f));
            const HVX_Vector sign = Q6_V_vand_VV(f, Q6_V_vsplat_R((int32_t)0x80000000U));
            const HVX_Vector z = Q6_Vw_equals_Vsf(VADD(f, Q6_V_vor_VV(sign, splat_f32(0.5f))));
            w[j] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(z, Q6_V_vsplat_R(-127)), Q6_V_vsplat_R(127));
        }
        const int32_t scales = Q6_R_vextract_VR(Q6_Vhf_vcvt_VsfVsf(d[0], d[1]), 0);
        memcpy(scale + off / 32U + i, &scales, sizeof(scales));
        h[i >> 1] = Q6_Vh_vpack_VwVw_sat(w[1], w[0]);
    }
    HVX_Vector *dst = (HVX_Vector *)(q + (off & ~127U));
    if (nv == 4U) *dst = Q6_Vb_vpack_VhVh_sat(h[1], h[0]);
    else {
        HVX_Vector v = Q6_Vb_vpack_VhVh_sat(h[0], h[0]);
        if (off & 64U) Q6_vmem_QnRIV(Q6_Q_vsetq_R(64), dst, v);
        else Q6_vmem_QRIV(Q6_Q_vsetq_R(64), dst, v);
    }
}

/* Planar Q4_0: 64 elements -> 32 packed bytes + 2 FP16 per-32 scales.
 * byte[i] = (q[i] + 8) | ((q[32 + i] + 8) << 4), q in [-7, 7], nibble 8 = exact 0.
 * Returns 32 words holding the packed bytes in [0x11, 0xFF] for unsigned vpack. */
static inline HVX_Vector quant_kv_q4_64(const HVX_Vector *__restrict src, uint16_t *__restrict scale, uint32_t s_off) {
    HVX_Vector u[2], d[2];
    const HVX_Vector c_m7 = Q6_V_vsplat_R(-7);
    const HVX_Vector c_p7 = Q6_V_vsplat_R(7);
    const HVX_Vector c_8  = Q6_V_vsplat_R(8);
    #pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
        const HVX_Vector x = src[j];
        const float a = hmax_f32_vec(Q6_Vsf_vabs_Vsf(x));
        d[j] = VMPY(splat_f32(a), splat_f32(1.0f / 7.0f));
        /* Guard denormals so 7.0f / a never overflows to +inf and d stays finite in FP16. */
        const HVX_Vector f = VMPY(x, splat_f32(a > 1e-7f ? 7.0f / a : 0.0f));
        const HVX_Vector sign = Q6_V_vand_VV(f, Q6_V_vsplat_R((int32_t)0x80000000U));
        const HVX_Vector z = Q6_Vw_equals_Vsf(VADD(f, Q6_V_vor_VV(sign, splat_f32(0.5f))));
        const HVX_Vector w = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(z, c_m7), c_p7);
        u[j] = Q6_Vw_vadd_VwVw(w, c_8);
    }
    const int32_t scales = Q6_R_vextract_VR(Q6_Vhf_vcvt_VsfVsf(d[0], d[1]), 0);
    memcpy(scale + s_off, &scales, sizeof(scales));
    return Q6_V_vor_VV(u[0], Q6_Vw_vasl_VwR(u[1], 4));
}

/* Signed unpack preserves the order of the two 32-element groups. Interleave
 * them so the two FP16 scales are one repeated word. */
static inline HVX_Vector kv_codes(const int8_t *q, uint32_t off) {
    HVX_VectorPair v = Q6_Wh_vunpack_Vb(*(const HVX_Vector *)(q + (off & ~127U)));
    return Q6_Vhf_vcvt_Vh((off & 64U) ? Q6_V_hi_W(v) : Q6_V_lo_W(v));
}
/* Q4_0: extract 32 bytes at byte_off = off >> 1, split low/high nibbles, interleave into
 * [q[0], q[32], q[1], q[33], ..., q[31], q[63]] as FP16 to match kv_scales() directly. */
static inline HVX_Vector kv_codes_q4_inter(const int8_t *q, uint32_t off) {
    const uint32_t boff = off >> 1;
    const HVX_Vector raw = *(const HVX_Vector *)(q + (boff & ~127U));
    const HVX_Vector rot = Q6_V_vror_VR(raw, boff & 127U);
    const HVX_Vector lo_n = Q6_V_vand_VV(rot, Q6_Vb_vsplat_R(0x0F));
    const HVX_Vector hi_n = Q6_Vub_vlsr_VubR(rot, 4);
    const HVX_Vector inter = Q6_V_lo_W(Q6_W_vshuff_VVR(hi_n, lo_n, -1));
    const HVX_Vector s8 = Q6_Vb_vsub_VbVb(inter, Q6_Vb_vsplat_R(8));
    return Q6_Vhf_vcvt_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(s8)));
}
static inline HVX_Vector kv_scales(const uint16_t *s, uint32_t off) {
    return broadcast_word(((const HVX_Vector *)s)[off >> 11], off >> 4);
}
static inline HVX_VectorPair kv_f32(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(kv_codes(q, off)), kv_scales(s, off));
}
static inline HVX_Vector kv_f16(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Vhf_vmpy_VhfVhf(kv_codes(q, off), Q6_Vh_vdeal_Vh(kv_scales(s, off)));
}
static inline HVX_VectorPair kv_f32_q4(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Wsf_vmpy_VhfVhf(kv_codes_q4_inter(q, off), kv_scales(s, off));
}
static inline HVX_Vector kv_f16_q4(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Vh_vdeal_Vh(Q6_Vhf_vmpy_VhfVhf(kv_codes_q4_inter(q, off), kv_scales(s, off)));
}

static inline void rope_head(float *__restrict x, uint32_t hd, uint32_t nv, uint32_t qk_norm, uint32_t neox,
                             uint32_t no_rope, const float *__restrict gamma, float eps, const HVX_Vector *__restrict C,
                             const HVX_Vector *__restrict S, HVX_Vector *__restrict out) {
    const HVX_Vector pair_swap = Q6_V_vsplat_R(0x04040404);
    if (qk_norm) head_rmsnorm(x, hd, gamma, eps);
    const HVX_Vector *xv = (const HVX_Vector *)x;
    if (no_rope) {
        for (uint32_t v = 0U; v < nv; ++v) out[v] = xv[v];
        return;
    }
    HVX_Vector in[4], sw[4];
    for (uint32_t v = 0U; v < nv; ++v) in[v] = xv[v];
    for (uint32_t v = 0U; v < nv; ++v) sw[v] = neox ? in[(v + nv / 2U) % nv] : Q6_V_vdelta_VV(in[v], pair_swap);
    for (uint32_t v = 0U; v < nv; ++v) out[v] = VADD(VMPY(in[v], C[v]), VMPY(sw[v], S[v]));
}

/* Quantize M encoder cross-KV rows [M x kv_dim] into VTCM kv staging buffer (Q8_0 or Q4_0).
 * Applies optional per-head RMSNorm on K before quantization when p->qk_norm is set. */
static void worker_cross_kv_write(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t hd = p->hd, n_kv = p->n_kv, nv = hd >> 5, kv_dim = n_kv * hd;
    if (p->kv_fmt == HEX2_KV_Q4_0) {
        if ((kv_dim & 255U) == 0U) {
            const uint32_t n_lines = kv_dim >> 8;
            const uint32_t hpl = 256U / hd;
            for (uint32_t it = tid; it < p->M * n_lines; it += p->n_workers) {
                const uint32_t r = it / n_lines, line = it - r * n_lines;
                const uint32_t pos = p->append + r;
                const uint32_t off = pos * kv_dim + line * 256U;
                const uint32_t s_off = off >> 5;
                HVX_Vector kb[4], vb[4];
                for (uint32_t j = 0U; j < hpl; ++j) {
                    const uint32_t kh = line * hpl + j;
                    float *kx = p->k_buf + (size_t)r * kv_dim + kh * hd;
                    if (p->qk_norm) head_rmsnorm(kx, hd, p->k_gamma, p->eps);
                    const HVX_Vector *kk = (const HVX_Vector *)kx;
                    const HVX_Vector *vv = (const HVX_Vector *)(p->v_buf + (size_t)r * kv_dim + kh * hd);
                    for (uint32_t g = 0U; g < nv; g += 2U) {
                        const uint32_t bi = j * (nv >> 1) + (g >> 1);
                        kb[bi] = quant_kv_q4_64(kk + g, p->kv.ks, s_off + 2U * bi);
                        vb[bi] = quant_kv_q4_64(vv + g, p->kv.vs, s_off + 2U * bi);
                    }
                }
                *(HVX_Vector *)(p->kv.kq + (off >> 1)) = Q6_Vub_vpack_VhVh_sat(
                    Q6_Vh_vpack_VwVw_sat(kb[3], kb[2]), Q6_Vh_vpack_VwVw_sat(kb[1], kb[0]));
                *(HVX_Vector *)(p->kv.vq + (off >> 1)) = Q6_Vub_vpack_VhVh_sat(
                    Q6_Vh_vpack_VwVw_sat(vb[3], vb[2]), Q6_Vh_vpack_VwVw_sat(vb[1], vb[0]));
            }
        } else if (tid == 0U) {
            const uint32_t n_c128 = kv_dim >> 7;
            const uint32_t hpc = 128U / hd;
            const HVX_VectorPred p64 = Q6_Q_vsetq_R(64);
            for (uint32_t r = 0U; r < p->M; ++r) {
                const uint32_t pos = p->append + r;
                for (uint32_t c = 0U; c < n_c128; ++c) {
                    const uint32_t off = pos * kv_dim + c * 128U;
                    const uint32_t boff = off >> 1;
                    const uint32_t s_off = off >> 5;
                    HVX_Vector kb[2], vb[2];
                    for (uint32_t j = 0U; j < hpc; ++j) {
                        const uint32_t kh = c * hpc + j;
                        float *kx = p->k_buf + (size_t)r * kv_dim + kh * hd;
                        if (p->qk_norm) head_rmsnorm(kx, hd, p->k_gamma, p->eps);
                        const HVX_Vector *kk = (const HVX_Vector *)kx;
                        const HVX_Vector *vv = (const HVX_Vector *)(p->v_buf + (size_t)r * kv_dim + kh * hd);
                        for (uint32_t g = 0U; g < nv; g += 2U) {
                            const uint32_t bi = j * (nv >> 1) + (g >> 1);
                            kb[bi] = quant_kv_q4_64(kk + g, p->kv.ks, s_off + 2U * bi);
                            vb[bi] = quant_kv_q4_64(vv + g, p->kv.vs, s_off + 2U * bi);
                        }
                    }
                    const HVX_Vector hk = Q6_Vh_vpack_VwVw_sat(kb[1], kb[0]);
                    const HVX_Vector hv = Q6_Vh_vpack_VwVw_sat(vb[1], vb[0]);
                    const HVX_Vector vk = Q6_Vub_vpack_VhVh_sat(hk, hk);
                    const HVX_Vector vv_out = Q6_Vub_vpack_VhVh_sat(hv, hv);
                    HVX_Vector *dk = (HVX_Vector *)(p->kv.kq + (boff & ~127U));
                    HVX_Vector *dv = (HVX_Vector *)(p->kv.vq + (boff & ~127U));
                    if (boff & 64U) {
                        Q6_vmem_QnRIV(p64, dk, vk);
                        Q6_vmem_QnRIV(p64, dv, vv_out);
                    } else {
                        Q6_vmem_QRIV(p64, dk, vk);
                        Q6_vmem_QRIV(p64, dv, vv_out);
                    }
                }
            }
        }
        return;
    }
    for (uint32_t it = tid; it < p->M * n_kv; it += p->n_workers) {
        const uint32_t r = it / n_kv, kh = it - r * n_kv;
        const uint32_t pos = p->append + r;
        const uint32_t off = pos * kv_dim + kh * hd;
        float *kx = p->k_buf + (size_t)r * kv_dim + kh * hd;
        if (p->qk_norm) head_rmsnorm(kx, hd, p->k_gamma, p->eps);
        const HVX_Vector *kk = (const HVX_Vector *)kx;
        const HVX_Vector *vv = (const HVX_Vector *)(p->v_buf + (size_t)r * kv_dim + kh * hd);
        quant_kv(kk, p->kv.kq, p->kv.ks, off, nv);
        quant_kv(vv, p->kv.vq, p->kv.vs, off, nv);
    }
}

/* Sum lanes pairwise across two vectors: [a0+a1, a2+a3, .., b0+b1, ..]. Applied as a 5-level tree over
 * 32 per-position product vectors it yields one vector of 32 position scores (lane i = position i). */
static inline HVX_Vector red2(HVX_Vector a, HVX_Vector b) {
    const HVX_VectorPair d = Q6_W_vdeal_VVR(b, a, -4);
    return VADD(Q6_V_lo_W(d), Q6_V_hi_W(d));
}

/* Bidirectional encoder self-attention with optional per-head QK-Norm and NeoX/pair RoPE
 * for any hd % 32 == 0 <= 256, including odd nv = hd / 32 (e.g. hd=160 -> nv=5, hd=96 -> nv=3). */
static inline void bidir_rope_head_gen(float *__restrict x, uint32_t hd, uint32_t nv, uint32_t qk_norm,
                                       uint32_t neox, uint32_t no_rope, const float *__restrict gamma,
                                       float eps, const HVX_Vector *__restrict C, const HVX_Vector *__restrict S) {
    if (qk_norm) head_rmsnorm(x, hd, gamma, eps);
    if (no_rope) return;
    HVX_Vector *xv = (HVX_Vector *)x;
    HVX_Vector in[8], sw[8];
    for (uint32_t v = 0U; v < nv; ++v) in[v] = xv[v];
    if (neox) {
        const uint32_t h = nv >> 1;
        if (nv & 1U) {
            for (uint32_t v = 0U; v < nv; ++v)
                sw[v] = Q6_V_valign_VVR(in[(v + h + 1U) % nv], in[(v + h) % nv], 64);
        } else {
            for (uint32_t v = 0U; v < nv; ++v)
                sw[v] = in[(v + h) % nv];
        }
    } else {
        const HVX_Vector pair_swap = Q6_V_vsplat_R(0x04040404);
        for (uint32_t v = 0U; v < nv; ++v) sw[v] = Q6_V_vdelta_VV(in[v], pair_swap);
    }
    for (uint32_t v = 0U; v < nv; ++v) xv[v] = VADD(VMPY(in[v], C[v]), VMPY(sw[v], S[v]));
}

/* Fused single-pass QK-RMSNorm + RoPE for compile-time NV <= 5 (1 load + 1 store pass, zero spills). */
static inline __attribute__((always_inline))
void bidir_rope_head_nv(float *__restrict x, uint32_t qk_norm, uint32_t neox, uint32_t no_rope,
                        const float *__restrict gamma, float eps,
                        const HVX_Vector *__restrict C, const HVX_Vector *__restrict S,
                        const uint32_t NV) {
    HVX_Vector *xv = (HVX_Vector *)__builtin_assume_aligned(x, 128);
    HVX_Vector in[5];
    #pragma unroll
    for (uint32_t v = 0U; v < NV; ++v) in[v] = xv[v];
    if (qk_norm) {
        HVX_Vector ss = QMPY(in[0], in[0]);
        #pragma unroll
        for (uint32_t v = 1U; v < NV; ++v) ss = QADD(ss, QMPY(in[v], in[v]));
        const HVX_Vector inv = splat_f32(1.0f / sqrtf(hsum_f32_vec(Q2SF(ss)) / (float)(NV * 32U) + eps));
        const HVX_Vector *vg = (const HVX_Vector *)__builtin_assume_aligned(gamma, 128);
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) in[v] = VMPY(VMPY(in[v], inv), vg[v]);
    }
    if (no_rope) {
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) xv[v] = in[v];
        return;
    }
    if (neox) {
        const uint32_t h = NV >> 1;
        if (NV & 1U) {
            #pragma unroll
            for (uint32_t v = 0U; v < NV; ++v) {
                const HVX_Vector sw = Q6_V_valign_VVR(in[(v + h + 1U) % NV], in[(v + h) % NV], 64);
                xv[v] = Q2SF(QADD(QMPY(in[v], C[v]), QMPY(sw, S[v])));
            }
        } else {
            #pragma unroll
            for (uint32_t v = 0U; v < NV; ++v) {
                const HVX_Vector sw = in[(v + h) % NV];
                xv[v] = Q2SF(QADD(QMPY(in[v], C[v]), QMPY(sw, S[v])));
            }
        }
    } else {
        const HVX_Vector pair_swap = Q6_V_vsplat_R(0x04040404);
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) {
            const HVX_Vector sw = Q6_V_vdelta_VV(in[v], pair_swap);
            xv[v] = Q2SF(QADD(QMPY(in[v], C[v]), QMPY(sw, S[v])));
        }
    }
}

/* 4-key full QK group for QT queries: qf32 dot across NV vectors, Q2SF once per key, IEEE red2 tree. */
static inline __attribute__((always_inline))
void bidir_qk4_full(const float *__restrict kp, uint32_t D,
                    const HVX_Vector qv[4][5], HVX_Vector out[4],
                    const uint32_t QT, const uint32_t NV) {
    HVX_Vector p01[4], p23[4];
    {
        const HVX_Vector *kh0 = (const HVX_Vector *)(kp + 0U * D);
        const HVX_Vector *kh1 = (const HVX_Vector *)(kp + 1U * D);
        HVX_Vector d0[4], d1[4];
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) {
            const HVX_Vector kv = kh0[v];
            #pragma unroll
            for (uint32_t q = 0U; q < QT; ++q)
                d0[q] = (v == 0U) ? QMPY(qv[q][0], kv) : QADD(d0[q], QMPY(qv[q][v], kv));
        }
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) {
            const HVX_Vector kv = kh1[v];
            #pragma unroll
            for (uint32_t q = 0U; q < QT; ++q)
                d1[q] = (v == 0U) ? QMPY(qv[q][0], kv) : QADD(d1[q], QMPY(qv[q][v], kv));
        }
        #pragma unroll
        for (uint32_t q = 0U; q < QT; ++q) p01[q] = red2(Q2SF(d0[q]), Q2SF(d1[q]));
    }
    {
        const HVX_Vector *kh2 = (const HVX_Vector *)(kp + 2U * D);
        const HVX_Vector *kh3 = (const HVX_Vector *)(kp + 3U * D);
        HVX_Vector d2[4], d3[4];
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) {
            const HVX_Vector kv = kh2[v];
            #pragma unroll
            for (uint32_t q = 0U; q < QT; ++q)
                d2[q] = (v == 0U) ? QMPY(qv[q][0], kv) : QADD(d2[q], QMPY(qv[q][v], kv));
        }
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) {
            const HVX_Vector kv = kh3[v];
            #pragma unroll
            for (uint32_t q = 0U; q < QT; ++q)
                d3[q] = (v == 0U) ? QMPY(qv[q][0], kv) : QADD(d3[q], QMPY(qv[q][v], kv));
        }
        #pragma unroll
        for (uint32_t q = 0U; q < QT; ++q) p23[q] = red2(Q2SF(d2[q]), Q2SF(d3[q]));
    }
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q) out[q] = red2(p01[q], p23[q]);
}

/* Compute 32 QK scores for QT queries using on-the-fly 5-level IEEE red2 tree (zero sc_buf / dccleana). */
static inline __attribute__((always_inline))
void bidir_qk32_core(const float *__restrict k_head, uint32_t D, uint32_t blk,
                     const HVX_Vector *__restrict qv_mem, HVX_Vector *__restrict sv_out,
                     const uint32_t QT, const uint32_t NV) {
    HVX_Vector qv[4][5];
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q)
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v)
            qv[q][v] = qv_mem[q * NV + v];

    if (blk == 32U) {
        HVX_Vector h[2][4];
        #pragma clang loop unroll(disable)
        for (uint32_t half = 0U; half < 2U; ++half) {
            const float *hp = k_head + (size_t)(half << 4) * D;
            HVX_Vector g0[4], g1[4], q01[4];
            bidir_qk4_full(hp +  0U * D, D, qv, g0, QT, NV);
            bidir_qk4_full(hp +  4U * D, D, qv, g1, QT, NV);
            #pragma unroll
            for (uint32_t q = 0U; q < QT; ++q) q01[q] = red2(g0[q], g1[q]);
            bidir_qk4_full(hp +  8U * D, D, qv, g0, QT, NV);
            bidir_qk4_full(hp + 12U * D, D, qv, g1, QT, NV);
            #pragma unroll
            for (uint32_t q = 0U; q < QT; ++q) h[half][q] = red2(q01[q], red2(g0[q], g1[q]));
        }
        #pragma unroll
        for (uint32_t q = 0U; q < QT; ++q)
            sv_out[q] = red2(h[0][q], h[1][q]);
        return;
    }

    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector h[2][4];
    #pragma clang loop unroll(disable)
    for (uint32_t half = 0U; half < 2U; ++half) {
        HVX_Vector q01[4], q23[4];
        for (uint32_t pair = 0U; pair < 2U; ++pair) {
            HVX_Vector g[2][4];
            for (uint32_t sub = 0U; sub < 2U; ++sub) {
                const uint32_t j0 = (half * 4U + pair * 2U + sub) * 4U;
                if (j0 >= blk) {
                    #pragma unroll
                    for (uint32_t q = 0U; q < QT; ++q) g[sub][q] = zero;
                    continue;
                }
                HVX_Vector p[2][4];
                for (uint32_t pr = 0U; pr < 2U; ++pr) {
                    const uint32_t ja = j0 + pr * 2U;
                    HVX_Vector da[4], db[4];
                    if (ja < blk) {
                        const HVX_Vector *kha = (const HVX_Vector *)(k_head + (size_t)ja * D);
                        #pragma unroll
                        for (uint32_t v = 0U; v < NV; ++v) {
                            const HVX_Vector kv = kha[v];
                            #pragma unroll
                            for (uint32_t q = 0U; q < QT; ++q)
                                da[q] = (v == 0U) ? QMPY(qv[q][0], kv) : QADD(da[q], QMPY(qv[q][v], kv));
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t q = 0U; q < QT; ++q) da[q] = zero;
                    }
                    if (ja + 1U < blk) {
                        const HVX_Vector *khb = (const HVX_Vector *)(k_head + (size_t)(ja + 1U) * D);
                        #pragma unroll
                        for (uint32_t v = 0U; v < NV; ++v) {
                            const HVX_Vector kv = khb[v];
                            #pragma unroll
                            for (uint32_t q = 0U; q < QT; ++q)
                                db[q] = (v == 0U) ? QMPY(qv[q][0], kv) : QADD(db[q], QMPY(qv[q][v], kv));
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t q = 0U; q < QT; ++q) db[q] = zero;
                    }
                    #pragma unroll
                    for (uint32_t q = 0U; q < QT; ++q) p[pr][q] = red2(Q2SF(da[q]), Q2SF(db[q]));
                }
                #pragma unroll
                for (uint32_t q = 0U; q < QT; ++q) g[sub][q] = red2(p[0][q], p[1][q]);
            }
            if (pair == 0U) {
                #pragma unroll
                for (uint32_t q = 0U; q < QT; ++q) q01[q] = red2(g[0][q], g[1][q]);
            } else {
                #pragma unroll
                for (uint32_t q = 0U; q < QT; ++q) q23[q] = red2(g[0][q], g[1][q]);
            }
        }
        #pragma unroll
        for (uint32_t q = 0U; q < QT; ++q) h[half][q] = red2(q01[q], q23[q]);
    }
    const HVX_VectorPred mask = Q6_Q_vsetq_R(blk * 4U);
    const HVX_Vector neg_inf = splat_f32(-1.0e30f);
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q)
        sv_out[q] = Q6_V_vmux_QVV(mask, red2(h[0][q], h[1][q]), neg_inf);
}

/* Zero-spill V accumulation across 1..32 keys in qf32 (SLOT0123), normalized to FP32 once per 32-key block. */
static inline __attribute__((always_inline))
void bidir_v32_core(const float *__restrict v_head, uint32_t D, uint32_t blk,
                    const HVX_Vector *__restrict pv_mem, HVX_Vector *__restrict acc_mem,
                    uint32_t first_blk, const uint32_t QT, const uint32_t NV) {
    const HVX_Vector ctrl = *(const HVX_Vector *)g_bcast_ctrl;
    HVX_Vector pv[4];
    HVX_Vector bacc[4][5];
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q) {
        pv[q] = pv_mem[q];
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) bacc[q][v] = Q6_V_vzero();
    }
    const float *vp = v_head;
    for (uint32_t j = 0U; j < blk; ++j, vp += D) {
        const HVX_Vector *vv = (const HVX_Vector *)vp;
        HVX_Vector w[4];
        const uint32_t sh = j << 2;
        #pragma unroll
        for (uint32_t q = 0U; q < QT; ++q)
            w[q] = Q6_V_vdelta_VV(Q6_V_vror_VR(pv[q], sh), ctrl);
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) {
            const HVX_Vector vv_v = vv[v];
            #pragma unroll
            for (uint32_t q = 0U; q < QT; ++q)
                bacc[q][v] = QADD(bacc[q][v], QMPY(w[q], vv_v));
        }
    }
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q)
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) {
            const HVX_Vector bs = Q2SF(bacc[q][v]);
            acc_mem[q * NV + v] = first_blk ? bs : VADD(acc_mem[q * NV + v], bs);
        }
}

#define HEX2_DEFINE_BIDIR_ATTN(NAME, QT, NV) \
static __attribute__((noinline)) void bidir_qk32_##NAME( \
    const float *__restrict k_head, uint32_t D, uint32_t blk, \
    const HVX_Vector *__restrict qv_mem, HVX_Vector *__restrict sv_out) { \
    bidir_qk32_core(k_head, D, blk, qv_mem, sv_out, QT, NV); \
} \
static __attribute__((noinline)) void bidir_v32_##NAME( \
    const float *__restrict v_head, uint32_t D, uint32_t blk, \
    const HVX_Vector *__restrict pv_mem, HVX_Vector *__restrict acc_mem, uint32_t first_blk) { \
    bidir_v32_core(v_head, D, blk, pv_mem, acc_mem, first_blk, QT, NV); \
} \
static __attribute__((noinline)) void bidir_attn_##NAME(const hex2_hvx_pool_t *p, uint32_t tid) { \
    const uint32_t T = p->M, H = p->n_heads, hd = (NV) << 5, D = H * hd; \
    const uint32_t n_qb = (T + (QT) - 1U) / (QT); \
    const uint32_t total_qb = H * n_qb; \
    const HVX_Vector vscale = splat_f32(1.0f / sqrtf((float)hd)); \
    HVX_Vector qv_mem[(QT) * (NV)] __attribute__((aligned(128))); \
    HVX_Vector acc_mem[(QT) * (NV)] __attribute__((aligned(128))); \
    HVX_Vector sv_mem[QT] __attribute__((aligned(128))); \
    HVX_Vector pv_mem[QT] __attribute__((aligned(128))); \
    for (uint32_t it = tid; it < total_qb; it += p->n_workers) { \
        const uint32_t h = it / n_qb, qb = it - h * n_qb; \
        const uint32_t q0 = qb * (QT); \
        const uint32_t q_live = (T - q0 < (QT)) ? (T - q0) : (QT); \
        for (uint32_t q = 0U; q < (QT); ++q) { \
            const uint32_t qr = (q < q_live) ? (q0 + q) : (T - 1U); \
            const HVX_Vector *qh = (const HVX_Vector *)(p->q_buf + (size_t)qr * D + h * hd); \
            for (uint32_t v = 0U; v < (NV); ++v) qv_mem[q * (NV) + v] = VMPY(qh[v], vscale); \
        } \
        float mx[QT], sum_e[QT]; \
        for (uint32_t q = 0U; q < (QT); ++q) { mx[q] = -1.0e30f; sum_e[q] = 0.0f; } \
        const float *k_base = p->k_buf + (size_t)h * hd; \
        const float *v_base = p->v_buf + (size_t)h * hd; \
        for (uint32_t k0 = 0U; k0 < T; k0 += 32U) { \
            const uint32_t blk = (T - k0 < 32U) ? (T - k0) : 32U; \
            bidir_qk32_##NAME(k_base + (size_t)k0 * D, D, blk, qv_mem, sv_mem); \
            const HVX_VectorPred tail_mask = (blk < 32U) ? Q6_Q_vsetq_R(blk * 4U) : Q6_Q_vsetq_R(128U); \
            for (uint32_t q = 0U; q < (QT); ++q) { \
                const HVX_Vector sv = sv_mem[q]; \
                const float blk_mx = hmax_f32_vec(sv); \
                const float new_mx = (k0 == 0U || blk_mx > mx[q]) ? blk_mx : mx[q]; \
                if (k0 > 0U && new_mx > mx[q]) { \
                    const float alpha = expf(mx[q] - new_mx); \
                    const HVX_Vector va = splat_f32(alpha); \
                    sum_e[q] *= alpha; \
                    for (uint32_t v = 0U; v < (NV); ++v) acc_mem[q * (NV) + v] = VMPY(acc_mem[q * (NV) + v], va); \
                } \
                mx[q] = new_mx; \
                HVX_Vector p_vec = hvx_exp_neg(VSUB(sv, splat_f32(mx[q]))); \
                if (blk < 32U) p_vec = Q6_V_vmux_QVV(tail_mask, p_vec, Q6_V_vzero()); \
                sum_e[q] += hsum_f32_vec(p_vec); \
                pv_mem[q] = p_vec; \
            } \
            bidir_v32_##NAME(v_base + (size_t)k0 * D, D, blk, pv_mem, acc_mem, (k0 == 0U)); \
        } \
        for (uint32_t q = 0U; q < q_live; ++q) { \
            const HVX_Vector vinv = splat_f32(sum_e[q] > 0.0f ? (1.0f / sum_e[q]) : 0.0f); \
            HVX_Vector *out = (HVX_Vector *)(p->attn_out + (size_t)(q0 + q) * D + h * hd); \
            for (uint32_t v = 0U; v < (NV); ++v) out[v] = VMPY(acc_mem[q * (NV) + v], vinv); \
        } \
    } \
}

HEX2_DEFINE_BIDIR_ATTN(nv2_qt4, 4U, 2U)
HEX2_DEFINE_BIDIR_ATTN(nv3_qt4, 4U, 3U)
HEX2_DEFINE_BIDIR_ATTN(nv4_qt4, 4U, 4U)
HEX2_DEFINE_BIDIR_ATTN(nv5_qt3, 3U, 5U)

/* VTCM-resident FP16 Q6_Vsf_vdmpyacc_VsfVhfVhf bidirectional attention (full FP32 accumulation).
 * K_hf lives in att_kt as contiguous head-major [H][T_pad32][NV_HF], V_hf lives in att_vt as
 * contiguous paired-key [H][ceil(T/2)][NV] where lane pairs hold (V[2*pr], V[2*pr+1]).
 * Eliminates strided DDR K/V reads (500 GB/s VTCM) and fuses 64 FP16 MACs -> 32 FP32 per vdmpyacc. */
static inline __attribute__((always_inline))
void bidir_qk32_hf_core(const HVX_Vector *__restrict kh_blk, const HVX_Vector *__restrict qh_mem,
                        HVX_Vector *__restrict sv_out, const uint32_t QT, const uint32_t NV_HF) {
    HVX_Vector qh[4][3];
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q)
        #pragma unroll
        for (uint32_t v = 0U; v < NV_HF; ++v)
            qh[q][v] = qh_mem[q * NV_HF + v];
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector g8[4][4] __attribute__((aligned(128)));
    #pragma clang loop unroll(disable)
    for (uint32_t b8 = 0U; b8 < 4U; ++b8) {
        HVX_Vector g4[2][4];
        #pragma clang loop unroll(disable)
        for (uint32_t sub = 0U; sub < 2U; ++sub) {
            HVX_Vector p2[2][4];
            #pragma clang loop unroll(disable)
            for (uint32_t pr = 0U; pr < 2U; ++pr) {
                const HVX_Vector *ka = kh_blk + (size_t)((b8 << 3) + (sub << 2) + (pr << 1)) * NV_HF;
                const HVX_Vector *kb = ka + NV_HF;
                HVX_Vector da[4], db[4];
                #pragma unroll
                for (uint32_t v = 0U; v < NV_HF; ++v) {
                    const HVX_Vector kav = ka[v], kbv = kb[v];
                    #pragma unroll
                    for (uint32_t q = 0U; q < QT; ++q) {
                        da[q] = Q6_Vsf_vdmpyacc_VsfVhfVhf((v == 0U) ? zero : da[q], qh[q][v], kav);
                        db[q] = Q6_Vsf_vdmpyacc_VsfVhfVhf((v == 0U) ? zero : db[q], qh[q][v], kbv);
                    }
                }
                #pragma unroll
                for (uint32_t q = 0U; q < QT; ++q) p2[pr][q] = red2(da[q], db[q]);
            }
            #pragma unroll
            for (uint32_t q = 0U; q < QT; ++q) g4[sub][q] = red2(p2[0][q], p2[1][q]);
        }
        #pragma unroll
        for (uint32_t q = 0U; q < QT; ++q) g8[b8][q] = red2(g4[0][q], g4[1][q]);
    }
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q)
        sv_out[q] = red2(red2(g8[0][q], g8[1][q]), red2(g8[2][q], g8[3][q]));
}

static inline __attribute__((always_inline))
void bidir_v32_hf_core(const HVX_Vector *__restrict vp_blk, uint32_t n_pairs,
                       const HVX_Vector *__restrict pv_mem, HVX_Vector *__restrict acc_mem,
                       uint32_t first_blk, const uint32_t QT, const uint32_t NV) {
    const HVX_Vector ctrl = *(const HVX_Vector *)g_bcast_ctrl;
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector ph[4];
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q) {
        const HVX_Vector t = Q6_Vhf_vcvt_VsfVsf(pv_mem[q], zero);
        ph[q] = Q6_Vh_vpacke_VwVw(t, t);
    }
    HVX_Vector acc[4][5];
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q)
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v)
            acc[q][v] = first_blk ? zero : acc_mem[q * NV + v];
    const HVX_Vector *vp = vp_blk;
    #pragma clang loop unroll(disable)
    for (uint32_t pr = 0U; pr < n_pairs; ++pr, vp += NV) {
        const uint32_t sh = pr << 2;
        HVX_Vector w[4];
        #pragma unroll
        for (uint32_t q = 0U; q < QT; ++q)
            w[q] = Q6_V_vdelta_VV(Q6_V_vror_VR(ph[q], sh), ctrl);
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v) {
            const HVX_Vector vv = vp[v];
            #pragma unroll
            for (uint32_t q = 0U; q < QT; ++q)
                acc[q][v] = Q6_Vsf_vdmpyacc_VsfVhfVhf(acc[q][v], w[q], vv);
        }
    }
    #pragma unroll
    for (uint32_t q = 0U; q < QT; ++q)
        #pragma unroll
        for (uint32_t v = 0U; v < NV; ++v)
            acc_mem[q * NV + v] = acc[q][v];
}

#define HEX2_DEFINE_BIDIR_ATTN_HF(NAME, QT, NV, NV_HF) \
static __attribute__((noinline)) void bidir_qk32_hf_##NAME( \
    const HVX_Vector *__restrict kh_blk, const HVX_Vector *__restrict qh_mem, HVX_Vector *__restrict sv_out) { \
    bidir_qk32_hf_core(kh_blk, qh_mem, sv_out, QT, NV_HF); \
} \
static __attribute__((noinline)) void bidir_v32_hf_##NAME( \
    const HVX_Vector *__restrict vp_blk, uint32_t n_pairs, \
    const HVX_Vector *__restrict pv_mem, HVX_Vector *__restrict acc_mem, uint32_t first_blk) { \
    bidir_v32_hf_core(vp_blk, n_pairs, pv_mem, acc_mem, first_blk, QT, NV); \
} \
static __attribute__((noinline)) void bidir_attn_hf_##NAME(const hex2_hvx_pool_t *p, uint32_t tid) { \
    const uint32_t T = p->M, H = p->n_heads, hd = (NV) << 5, D = H * hd; \
    const uint32_t T_pad32 = (T + 31U) & ~31U; \
    const uint32_t n_vp = (T + 1U) >> 1; \
    const uint32_t n_qb = (T + (QT) - 1U) / (QT); \
    const uint32_t total_qb = H * n_qb; \
    const HVX_Vector vscale = splat_f32(1.0f / sqrtf((float)hd)); \
    const HVX_Vector zero = Q6_V_vzero(); \
    const HVX_Vector neg_inf = splat_f32(-1.0e30f); \
    const HVX_Vector *k_vtcm = (const HVX_Vector *)p->att_kt; \
    const HVX_Vector *v_vtcm = (const HVX_Vector *)p->att_vt; \
    HVX_Vector qh_mem[(QT) * (NV_HF)] __attribute__((aligned(128))); \
    HVX_Vector acc_mem[(QT) * (NV)] __attribute__((aligned(128))); \
    HVX_Vector sv_mem[QT] __attribute__((aligned(128))); \
    HVX_Vector pv_mem[QT] __attribute__((aligned(128))); \
    for (uint32_t it = tid; it < total_qb; it += p->n_workers) { \
        const uint32_t h = it / n_qb, qb = it - h * n_qb; \
        const uint32_t q0 = qb * (QT); \
        const uint32_t q_live = (T - q0 < (QT)) ? (T - q0) : (QT); \
        for (uint32_t q = 0U; q < (QT); ++q) { \
            const uint32_t qr = (q < q_live) ? (q0 + q) : (T - 1U); \
            const HVX_Vector *qf = (const HVX_Vector *)(p->q_buf + (size_t)qr * D + h * hd); \
            for (uint32_t vh = 0U; vh < (NV_HF); ++vh) { \
                const HVX_Vector a = VMPY(qf[2U * vh], vscale); \
                const HVX_Vector b = (2U * vh + 1U < (NV)) ? VMPY(qf[2U * vh + 1U], vscale) : zero; \
                qh_mem[q * (NV_HF) + vh] = Q6_Vhf_vcvt_VsfVsf(a, b); \
            } \
        } \
        float mx[QT], sum_e[QT]; \
        for (uint32_t q = 0U; q < (QT); ++q) { mx[q] = -1.0e30f; sum_e[q] = 0.0f; } \
        const HVX_Vector *k_head = k_vtcm + (size_t)h * T_pad32 * (NV_HF); \
        const HVX_Vector *v_head = v_vtcm + (size_t)h * n_vp * (NV); \
        for (uint32_t k0 = 0U; k0 < T; k0 += 32U) { \
            const uint32_t blk = (T - k0 < 32U) ? (T - k0) : 32U; \
            bidir_qk32_hf_##NAME(k_head + (size_t)k0 * (NV_HF), qh_mem, sv_mem); \
            const HVX_VectorPred tail_mask = (blk < 32U) ? Q6_Q_vsetq_R(blk * 4U) : Q6_Q_vsetq_R(128U); \
            for (uint32_t q = 0U; q < (QT); ++q) { \
                HVX_Vector sv = sv_mem[q]; \
                if (blk < 32U) sv = Q6_V_vmux_QVV(tail_mask, sv, neg_inf); \
                const float blk_mx = hmax_f32_vec(sv); \
                const float new_mx = (k0 == 0U || blk_mx > mx[q]) ? blk_mx : mx[q]; \
                if (k0 > 0U && new_mx > mx[q]) { \
                    const float alpha = expf(mx[q] - new_mx); \
                    const HVX_Vector va = splat_f32(alpha); \
                    sum_e[q] *= alpha; \
                    for (uint32_t v = 0U; v < (NV); ++v) acc_mem[q * (NV) + v] = VMPY(acc_mem[q * (NV) + v], va); \
                } \
                mx[q] = new_mx; \
                HVX_Vector p_vec = hvx_exp_neg(VSUB(sv, splat_f32(mx[q]))); \
                if (blk < 32U) p_vec = Q6_V_vmux_QVV(tail_mask, p_vec, zero); \
                sum_e[q] += hsum_f32_vec(p_vec); \
                pv_mem[q] = p_vec; \
            } \
            bidir_v32_hf_##NAME(v_head + (size_t)(k0 >> 1) * (NV), (blk + 1U) >> 1, pv_mem, acc_mem, (k0 == 0U)); \
        } \
        for (uint32_t q = 0U; q < q_live; ++q) { \
            const HVX_Vector vinv = splat_f32(sum_e[q] > 0.0f ? (1.0f / sum_e[q]) : 0.0f); \
            HVX_Vector *out = (HVX_Vector *)(p->attn_out + (size_t)(q0 + q) * D + h * hd); \
            for (uint32_t v = 0U; v < (NV); ++v) out[v] = VMPY(acc_mem[q * (NV) + v], vinv); \
        } \
    } \
}

HEX2_DEFINE_BIDIR_ATTN_HF(nv2_qt4, 4U, 2U, 1U)
HEX2_DEFINE_BIDIR_ATTN_HF(nv3_qt4, 4U, 3U, 2U)
HEX2_DEFINE_BIDIR_ATTN_HF(nv4_qt4, 4U, 4U, 2U)
HEX2_DEFINE_BIDIR_ATTN_HF(nv5_qt3, 3U, 5U, 3U)

static void worker_bidir_attn(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    const uint32_t T = p->M, H = p->n_heads, hd = p->hd, nv = hd >> 5, D = H * hd;
    const uint32_t total = H * T;
    const uint32_t nv_hf = (nv + 1U) >> 1;
    const uint32_t T_pad32 = (T + 31U) & ~31U;
    const uint32_t n_vp = (T + 1U) >> 1;
    const uint64_t k_hf_bytes = (uint64_t)H * T_pad32 * nv_hf * 128ULL;
    const uint64_t v_hf_bytes = (uint64_t)H * n_vp * nv * 128ULL;
    const uint32_t use_vtcm_hf = (nv >= 2U && nv <= 5U && p->att_kt && p->att_vt &&
                                  k_hf_bytes <= (uint64_t)p->att_lt &&
                                  v_hf_bytes <= (uint64_t)p->att_lt) ? 1U : 0U;

    if (use_vtcm_hf) {
        const HVX_Vector zero = Q6_V_vzero();
        HVX_Vector *k_vtcm = (HVX_Vector *)p->att_kt;
        HVX_Vector *v_vtcm = (HVX_Vector *)p->att_vt;
        const uint32_t do_prep = (p->qk_norm || !p->no_rope) ? 1U : 0U;
        for (uint32_t it = tid; it < total; it += p->n_workers) {
            const uint32_t h = it / T, t = it - h * T;
            float *qx = p->q_buf + (size_t)t * D + h * hd;
            float *kx = p->k_buf + (size_t)t * D + h * hd;
            if (do_prep) {
                const HVX_Vector *C = (const HVX_Vector *)(p->rope_c + (size_t)t * hd);
                const HVX_Vector *S = (const HVX_Vector *)(p->rope_s + (size_t)t * hd);
                switch (nv) {
                    case 2U:
                        bidir_rope_head_nv(qx, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, 2U);
                        bidir_rope_head_nv(kx, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, 2U);
                        break;
                    case 3U:
                        bidir_rope_head_nv(qx, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, 3U);
                        bidir_rope_head_nv(kx, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, 3U);
                        break;
                    case 4U:
                        bidir_rope_head_nv(qx, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, 4U);
                        bidir_rope_head_nv(kx, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, 4U);
                        break;
                    default:
                        bidir_rope_head_nv(qx, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, 5U);
                        bidir_rope_head_nv(kx, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, 5U);
                        break;
                }
            }
            const HVX_Vector *kf = (const HVX_Vector *)kx;
            HVX_Vector *kd = k_vtcm + ((size_t)h * T_pad32 + t) * nv_hf;
            for (uint32_t vh = 0U; vh < nv_hf; ++vh) {
                const HVX_Vector b = (2U * vh + 1U < nv) ? kf[2U * vh + 1U] : zero;
                kd[vh] = Q6_Vhf_vcvt_VsfVsf(kf[2U * vh], b);
            }
        }
        if (T_pad32 > T) {
            const uint32_t pad_cnt = T_pad32 - T;
            const uint32_t pad_total = H * pad_cnt;
            for (uint32_t it = tid; it < pad_total; it += p->n_workers) {
                const uint32_t h = it / pad_cnt, pt = T + (it - h * pad_cnt);
                HVX_Vector *kd = k_vtcm + ((size_t)h * T_pad32 + pt) * nv_hf;
                for (uint32_t vh = 0U; vh < nv_hf; ++vh) kd[vh] = zero;
            }
        }
        const uint32_t total_vp = H * n_vp;
        for (uint32_t it = tid; it < total_vp; it += p->n_workers) {
            const uint32_t h = it / n_vp, pr = it - h * n_vp;
            const uint32_t t0 = pr << 1, t1 = t0 + 1U;
            const HVX_Vector *va = (const HVX_Vector *)(p->v_buf + (size_t)t0 * D + h * hd);
            const HVX_Vector *vb = (t1 < T) ? (const HVX_Vector *)(p->v_buf + (size_t)t1 * D + h * hd) : NULL;
            HVX_Vector *vd = v_vtcm + ((size_t)h * n_vp + pr) * nv;
            for (uint32_t v = 0U; v < nv; ++v)
                vd[v] = Q6_Vhf_vcvt_VsfVsf(va[v], vb ? vb[v] : zero);
        }
        pool_barrier(p, sense);
        switch (nv) {
            case 2U: bidir_attn_hf_nv2_qt4(p, tid); return;
            case 3U: bidir_attn_hf_nv3_qt4(p, tid); return;
            case 4U: bidir_attn_hf_nv4_qt4(p, tid); return;
            default: bidir_attn_hf_nv5_qt3(p, tid); return;
        }
    }

    if (p->qk_norm || !p->no_rope) {
        for (uint32_t it = tid; it < total; it += p->n_workers) {
            const uint32_t h = it / T, t = it - h * T;
            const HVX_Vector *C = (const HVX_Vector *)(p->rope_c + (size_t)t * hd);
            const HVX_Vector *S = (const HVX_Vector *)(p->rope_s + (size_t)t * hd);
            float *qx = p->q_buf + (size_t)t * D + h * hd;
            float *kx = p->k_buf + (size_t)t * D + h * hd;
            switch (nv) {
                case 2U:
                    bidir_rope_head_nv(qx, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, 2U);
                    bidir_rope_head_nv(kx, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, 2U);
                    break;
                case 3U:
                    bidir_rope_head_nv(qx, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, 3U);
                    bidir_rope_head_nv(kx, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, 3U);
                    break;
                case 4U:
                    bidir_rope_head_nv(qx, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, 4U);
                    bidir_rope_head_nv(kx, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, 4U);
                    break;
                case 5U:
                    bidir_rope_head_nv(qx, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, 5U);
                    bidir_rope_head_nv(kx, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, 5U);
                    break;
                default:
                    bidir_rope_head_gen(qx, hd, nv, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S);
                    bidir_rope_head_gen(kx, hd, nv, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S);
                    break;
            }
        }
        pool_barrier(p, sense);
    }

    switch (nv) {
        case 2U: bidir_attn_nv2_qt4(p, tid); return;
        case 3U: bidir_attn_nv3_qt4(p, tid); return;
        case 4U: bidir_attn_nv4_qt4(p, tid); return;
        case 5U: bidir_attn_nv5_qt3(p, tid); return;
        default: break;
    }

    /* Generic fallback for rare hd (32, 192, 224, 256): red2 score tree + qf32 V accumulation (zero dccleana). */
    const HVX_Vector vscale = splat_f32(1.0f / sqrtf((float)hd));
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector neg_inf = splat_f32(-1.0e30f);
    for (uint32_t it = tid; it < total; it += p->n_workers) {
        const uint32_t h = it / T, q = it - h * T;
        const HVX_Vector *qh = (const HVX_Vector *)(p->q_buf + (size_t)q * D + h * hd);
        HVX_Vector qv[8], acc[8];
        for (uint32_t v = 0U; v < nv; ++v) {
            qv[v] = VMPY(qh[v], vscale);
            acc[v] = zero;
        }
        float mx = -1.0e30f;
        float sum_e = 0.0f;
        for (uint32_t k0 = 0U; k0 < T; k0 += 32U) {
            const uint32_t blk = (T - k0 < 32U) ? (T - k0) : 32U;
            HVX_Vector tree[8];
            for (uint32_t i = 0U; i < 8U; ++i) {
                HVX_Vector d[4];
                for (uint32_t j = 0U; j < 4U; ++j) {
                    const uint32_t idx = (i << 2) + j;
                    if (idx < blk) {
                        const HVX_Vector *kh = (const HVX_Vector *)(p->k_buf + (size_t)(k0 + idx) * D + h * hd);
                        HVX_Vector acc_d = zero;
                        for (uint32_t v = 0U; v < nv; ++v) acc_d = QADD(acc_d, QMPY(qv[v], kh[v]));
                        d[j] = Q2SF(acc_d);
                    } else {
                        d[j] = zero;
                    }
                }
                tree[i] = red2(red2(d[0], d[1]), red2(d[2], d[3]));
            }
            HVX_Vector sv = red2(red2(red2(tree[0], tree[1]), red2(tree[2], tree[3])),
                                 red2(red2(tree[4], tree[5]), red2(tree[6], tree[7])));
            if (blk < 32U) sv = Q6_V_vmux_QVV(Q6_Q_vsetq_R(blk * 4U), sv, neg_inf);
            const float blk_mx = hmax_f32_vec(sv);
            const float new_mx = (k0 == 0U || blk_mx > mx) ? blk_mx : mx;
            if (k0 > 0U && new_mx > mx) {
                const float alpha = expf(mx - new_mx);
                const HVX_Vector va = splat_f32(alpha);
                sum_e *= alpha;
                for (uint32_t v = 0U; v < nv; ++v) acc[v] = VMPY(acc[v], va);
            }
            mx = new_mx;
            HVX_Vector pv = hvx_exp_neg(VSUB(sv, splat_f32(mx)));
            if (blk < 32U) pv = Q6_V_vmux_QVV(Q6_Q_vsetq_R(blk * 4U), pv, zero);
            sum_e += hsum_f32_vec(pv);
            HVX_Vector bacc[8];
            for (uint32_t v = 0U; v < nv; ++v) bacc[v] = zero;
            for (uint32_t j = 0U; j < blk; ++j) {
                const HVX_Vector w = broadcast_word(pv, j * 4U);
                const HVX_Vector *vv = (const HVX_Vector *)(p->v_buf + (size_t)(k0 + j) * D + h * hd);
                for (uint32_t v = 0U; v < nv; ++v) bacc[v] = QADD(bacc[v], QMPY(w, vv[v]));
            }
            for (uint32_t v = 0U; v < nv; ++v) acc[v] = VADD(acc[v], Q2SF(bacc[v]));
        }
        const HVX_Vector vinv = splat_f32(sum_e > 0.0f ? (1.0f / sum_e) : 0.0f);
        HVX_Vector *out = (HVX_Vector *)(p->attn_out + (size_t)q * D + h * hd);
        for (uint32_t v = 0U; v < nv; ++v) out[v] = VMPY(acc[v], vinv);
    }
}

/* q/k norm + RoPE in place, append Q8_0 or Q4_0 K/V rows for every token of the step. RoPE: x' = x*C + swap(x)*S,
 * swap = adjacent pairs (llama) or halves (NEOX), C/S tables prepared per step by the VM.
 * For Q4_0, work items are assigned per 128B output line (256 elements = 4 hd=64 or 2 hd=128 KV heads) so
 * two HVX workers never write to the same 128B VTCM vector concurrently and no predicated 32B stores are needed. */
static void attn_prep(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t hd = p->hd, n_heads = p->n_heads, n_kv = p->n_kv, nv = hd >> 5;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    if (p->kv_fmt == HEX2_KV_Q4_0) {
        if ((kv_dim & 255U) == 0U) {
            const uint32_t n_lines = kv_dim >> 8;
            const uint32_t hpl = 256U / hd; /* KV heads per 128B Q4_0 vector: 4 (hd=64) or 2 (hd=128) */
            const uint32_t n_items = n_heads + n_lines;
            for (uint32_t it = tid; it < p->M * n_items; it += p->n_workers) {
                const uint32_t r = it / n_items, item = it - r * n_items;
                const HVX_Vector *C = (const HVX_Vector *)(p->rope_c + (size_t)r * hd);
                const HVX_Vector *S = (const HVX_Vector *)(p->rope_s + (size_t)r * hd);
                if (item < n_heads) {
                    float *x = p->q_buf + (size_t)r * q_dim + item * hd;
                    HVX_Vector out[4];
                    rope_head(x, hd, nv, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, out);
                    HVX_Vector *xv = (HVX_Vector *)x;
                    for (uint32_t v = 0U; v < nv; ++v) xv[v] = out[v];
                } else {
                    const uint32_t line = item - n_heads;
                    const uint32_t pos = p->multi_seq ? (p->multi_seq_staged ? (p->seq_base[r] + p->seq_pos[r]) : r) : (p->append + r);
                    const uint32_t off = pos * kv_dim + line * 256U;
                    const uint32_t s_off = off >> 5;
                    HVX_Vector kb[4], vb[4];
                    for (uint32_t j = 0U; j < hpl; ++j) {
                        const uint32_t kh = line * hpl + j;
                        float *kx = p->k_buf + (size_t)r * kv_dim + kh * hd;
                        HVX_Vector kin[4];
                        rope_head(kx, hd, nv, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, kin);
                        const HVX_Vector *vv = (const HVX_Vector *)(p->v_buf + (size_t)r * kv_dim + kh * hd);
                        for (uint32_t g = 0U; g < nv; g += 2U) {
                            const uint32_t bi = j * (nv >> 1) + (g >> 1);
                            kb[bi] = quant_kv_q4_64(kin + g, p->kv.ks, s_off + 2U * bi);
                            vb[bi] = quant_kv_q4_64(vv + g, p->kv.vs, s_off + 2U * bi);
                        }
                    }
                    *(HVX_Vector *)(p->kv.kq + (off >> 1)) = Q6_Vub_vpack_VhVh_sat(
                        Q6_Vh_vpack_VwVw_sat(kb[3], kb[2]), Q6_Vh_vpack_VwVw_sat(kb[1], kb[0]));
                    *(HVX_Vector *)(p->kv.vq + (off >> 1)) = Q6_Vub_vpack_VhVh_sat(
                        Q6_Vh_vpack_VwVw_sat(vb[3], vb[2]), Q6_Vh_vpack_VwVw_sat(vb[1], vb[0]));
                }
            }
        } else {
            /* Odd multiple of 128 elements (e.g. kv_dim=128 or 384): 64B-strided rows share 128B vectors.
             * Parallelize all Q heads across workers and serialize KV 64B half-vector stores on tid 0. */
            for (uint32_t it = tid; it < p->M * n_heads; it += p->n_workers) {
                const uint32_t r = it / n_heads, h = it - r * n_heads;
                const HVX_Vector *C = (const HVX_Vector *)(p->rope_c + (size_t)r * hd);
                const HVX_Vector *S = (const HVX_Vector *)(p->rope_s + (size_t)r * hd);
                float *x = p->q_buf + (size_t)r * q_dim + h * hd;
                HVX_Vector out[4];
                rope_head(x, hd, nv, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, out);
                HVX_Vector *xv = (HVX_Vector *)x;
                for (uint32_t v = 0U; v < nv; ++v) xv[v] = out[v];
            }
            if (tid == 0U) {
                const uint32_t n_c128 = kv_dim >> 7;
                const uint32_t hpc = 128U / hd;
                const HVX_VectorPred p64 = Q6_Q_vsetq_R(64);
                for (uint32_t r = 0U; r < p->M; ++r) {
                    const uint32_t pos = p->multi_seq ? (p->multi_seq_staged ? (p->seq_base[r] + p->seq_pos[r]) : r) : (p->append + r);
                    const HVX_Vector *C = (const HVX_Vector *)(p->rope_c + (size_t)r * hd);
                    const HVX_Vector *S = (const HVX_Vector *)(p->rope_s + (size_t)r * hd);
                    for (uint32_t c = 0U; c < n_c128; ++c) {
                        const uint32_t off = pos * kv_dim + c * 128U;
                        const uint32_t boff = off >> 1;
                        const uint32_t s_off = off >> 5;
                        HVX_Vector kb[2], vb[2];
                        for (uint32_t j = 0U; j < hpc; ++j) {
                            const uint32_t kh = c * hpc + j;
                            float *kx = p->k_buf + (size_t)r * kv_dim + kh * hd;
                            HVX_Vector kin[4];
                            rope_head(kx, hd, nv, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, kin);
                            const HVX_Vector *vv = (const HVX_Vector *)(p->v_buf + (size_t)r * kv_dim + kh * hd);
                            for (uint32_t g = 0U; g < nv; g += 2U) {
                                const uint32_t bi = j * (nv >> 1) + (g >> 1);
                                kb[bi] = quant_kv_q4_64(kin + g, p->kv.ks, s_off + 2U * bi);
                                vb[bi] = quant_kv_q4_64(vv + g, p->kv.vs, s_off + 2U * bi);
                            }
                        }
                        const HVX_Vector hk = Q6_Vh_vpack_VwVw_sat(kb[1], kb[0]);
                        const HVX_Vector hv = Q6_Vh_vpack_VwVw_sat(vb[1], vb[0]);
                        const HVX_Vector vk = Q6_Vub_vpack_VhVh_sat(hk, hk);
                        const HVX_Vector vv_out = Q6_Vub_vpack_VhVh_sat(hv, hv);
                        HVX_Vector *dk = (HVX_Vector *)(p->kv.kq + (boff & ~127U));
                        HVX_Vector *dv = (HVX_Vector *)(p->kv.vq + (boff & ~127U));
                        if (boff & 64U) {
                            Q6_vmem_QnRIV(p64, dk, vk);
                            Q6_vmem_QnRIV(p64, dv, vv_out);
                        } else {
                            Q6_vmem_QRIV(p64, dk, vk);
                            Q6_vmem_QRIV(p64, dv, vv_out);
                        }
                    }
                }
            }
        }
        return;
    }
    for (uint32_t r = 0U; r < p->M; ++r) {
        const uint32_t pos = p->multi_seq ? (p->multi_seq_staged ? (p->seq_base[r] + p->seq_pos[r]) : r) : (p->append + r);
        const HVX_Vector *C = (const HVX_Vector *)(p->rope_c + (size_t)r * hd);
        const HVX_Vector *S = (const HVX_Vector *)(p->rope_s + (size_t)r * hd);
        for (uint32_t h = tid; h < n_heads + n_kv; h += p->n_workers) {
            const int is_q = h < n_heads;
            const uint32_t kh = h - n_heads;
            float *x = is_q ? (p->q_buf + (size_t)r * q_dim + h * hd) : (p->k_buf + (size_t)r * kv_dim + kh * hd);
            HVX_Vector in[4];
            rope_head(x, hd, nv, p->qk_norm, p->neox, p->no_rope, is_q ? p->q_gamma : p->k_gamma, p->eps, C, S, in);
            if (is_q) {
                HVX_Vector *xv = (HVX_Vector *)x;
                for (uint32_t v = 0; v < nv; ++v) xv[v] = in[v];
            } else {
                const HVX_Vector *vv = (const HVX_Vector *)(p->v_buf + (size_t)r * kv_dim + kh * hd);
                const uint32_t off = pos * kv_dim + kh * hd;
                quant_kv(in, p->kv.kq, p->kv.ks, off, nv);
                quant_kv(vv, p->kv.vq, p->kv.vs, off, nv);
            }
        }
    }
}

static const int32_t g_lane_idx[32] __attribute__((aligned(128))) = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
};

/* Share the dequantized key across G query heads. Reduce 32 independent
 * dot products to a single score vector per head, without scalar loads. */
static inline __attribute__((always_inline))
void qk32(hex2_hvx_pool_t *p, uint32_t off, uint32_t stride, HVX_Vector q[4][4],
          HVX_Vector *score, const uint32_t G, const uint32_t NV, const uint32_t KV_FMT) {
    HVX_Vector tree[4][8];
    for (uint32_t i = 0; i < 8; ++i) {
        HVX_Vector part[4][4];
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j, off += stride) {
            #pragma unroll
            for (uint32_t v = 0; v < NV; v += 2) {
                const HVX_VectorPair k = (KV_FMT == HEX2_KV_Q4_0)
                    ? kv_f32_q4(p->kv.kq, p->kv.ks, off + v * 32U)
                    : kv_f32(p->kv.kq, p->kv.ks, off + v * 32U);
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    HVX_Vector x = VADD(VMPY(q[g][v], Q6_V_lo_W(k)), VMPY(q[g][v+1], Q6_V_hi_W(k)));
                    part[g][j] = v ? VADD(part[g][j], x) : x;
                }
            }
        }
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g)
            tree[g][i] = red2(red2(part[g][0], part[g][1]), red2(part[g][2], part[g][3]));
    }
    #pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
        HVX_Vector *a = tree[g];
        score[g] = red2(red2(red2(a[0], a[1]), red2(a[2], a[3])), red2(red2(a[4], a[5]), red2(a[6], a[7])));
    }
}

static inline float online_max(float *state, float mx, uint32_t first) {
    const float prev = first ? mx : state[0];
    state[0] = prev > mx ? prev : mx;
    return first ? 0.0f : prev >= mx ? 1.0f : expf(prev - mx);
}

#define T_TILE HEX2_KV_TILE_POS
/* The output slot holds the unnormalized FP32 numerator between DMA jobs.
 * A row ending inside this tile is finalized here, even if later rows continue. */
static inline __attribute__((always_inline))
void attn_group(hex2_hvx_pool_t *p, uint32_t r, uint32_t kh, uint32_t h0,
                const uint32_t G, const uint32_t NV, const uint32_t KV_FMT) {
    const uint32_t row_base = p->multi_seq ? p->seq_base[r] : 0U;
    const uint32_t len = p->multi_seq ? (row_base + p->seq_pos[r] + 1U)
                       : (p->non_causal ? p->kv_len : (p->pos0 + r + 1U));
    const uint32_t stride = p->n_kv * p->hd, head = r * p->n_heads + h0;
    const uint32_t start = p->tile_start, end = start + p->tile_rows;
    const uint32_t lo = start > row_base ? start : row_base;
    if (lo >= len || lo >= end) return;
    if (p->non_causal && p->qk_norm && start == 0U) {
        for (uint32_t g = 0; g < G; ++g)
            head_rmsnorm(p->q_buf + (size_t)(head + g) * p->hd, p->hd, p->q_gamma, p->eps);
    }
    const HVX_Vector scale = splat_f32(1.0f / sqrtf((float)p->hd));
    const HVX_Vector *src = (const HVX_Vector *)p->q_buf + head * NV;
    HVX_Vector *out = (HVX_Vector *)p->attn_out + head * NV;
    HVX_Vector q[4][4];
    #pragma unroll
    for (uint32_t g = 0; g < G; ++g)
        for (uint32_t v = 0; v < NV; ++v) q[g][v] = VMPY(src[g * NV + v], scale);
    for (uint32_t t0 = lo; t0 < end && t0 < len; t0 += T_TILE) {
        const uint32_t rem = (end < len ? end : len) - t0, n = rem < T_TILE ? rem : T_TILE;
        const uint32_t base = (t0 - start) * stride + kh * p->hd;
        const uint32_t is_first = (t0 == row_base);
        HVX_Vector sc[T_TILE / 32U][4], acc[4][4];
        for (uint32_t t = 0; t < n; t += 32)
            qk32(p, base + t * stride, stride, q, sc[t / 32U], G, NV, KV_FMT);
        float inv[4];
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            float *st = p->att_state + 2U * (head + g);
            HVX_Vector mx = splat_f32(-1e30f);
            for (uint32_t t = 0; t < n; t += 32) {
                HVX_Vector *s = &sc[t / 32U][g];
                if (n - t < 32U) *s = Q6_V_vmux_QVV(Q6_Q_vsetq_R((n-t)*4U), *s, splat_f32(-1e30f));
                mx = Q6_Vsf_vmax_VsfVsf(mx, *s);
            }
            const float alpha = online_max(st, hmax_f32_vec(mx), is_first);
            HVX_Vector sum = Q6_V_vzero(), m = splat_f32(st[0]);
            for (uint32_t t = 0; t < n; t += 32) {
                HVX_Vector *s = &sc[t / 32U][g];
                *s = hvx_exp_neg(VSUB(*s, m));
                if (n - t < 32U) *s = Q6_V_vmux_QVV(Q6_Q_vsetq_R((n-t)*4U), *s, Q6_V_vzero());
                sum = VADD(sum, *s);
            }
            st[1] = (!is_first ? st[1] * alpha : 0.0f) + hsum_f32_vec(sum);
            inv[g] = t0 + n == len ? 1.0f / st[1] : 1.0f;
            #pragma unroll
            for (uint32_t v = 0; v < NV; ++v)
                acc[g][v] = !is_first ? VMPY(out[g * NV + v], splat_f32(alpha)) : Q6_V_vzero();
        }
        for (uint32_t t = 0; t < n; ++t) {
            HVX_Vector w[4];
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g)
                w[g] = broadcast_word(sc[t >> 5][g], t * 4U);
            #pragma unroll
            for (uint32_t v = 0; v < NV; v += 2) {
                HVX_VectorPair x = (KV_FMT == HEX2_KV_Q4_0)
                    ? kv_f32_q4(p->kv.vq, p->kv.vs, base + t * stride + v * 32U)
                    : kv_f32(p->kv.vq, p->kv.vs, base + t * stride + v * 32U);
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    acc[g][v] = VADD(acc[g][v], VMPY(w[g], Q6_V_lo_W(x)));
                    acc[g][v+1] = VADD(acc[g][v+1], VMPY(w[g], Q6_V_hi_W(x)));
                }
            }
        }
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g)
            for (uint32_t v = 0; v < NV; ++v) out[g * NV + v] = VMPY(acc[g][v], splat_f32(inv[g]));
    }
}

static __attribute__((noinline)) void worker_attn_loop(hex2_hvx_pool_t *p, uint32_t tid, const uint32_t KV_FMT) {
    const uint32_t G = p->group, NV = p->hd >> 5;
    const uint32_t rep = p->n_heads / p->n_kv, ngr = rep / G;
    const uint32_t per_tok = p->n_kv * ngr;
    for (uint32_t it = tid; it < p->M * per_tok; it += p->n_workers) {
        const uint32_t r = it / per_tok, rem = it - r * per_tok;
        const uint32_t kh = rem / ngr, h0 = kh * rep + (rem - kh * ngr) * G;
        switch (G * 8U + NV) {
            case 1U * 8U + 2U: attn_group(p, r, kh, h0, 1U, 2U, KV_FMT); break;
            case 2U * 8U + 2U: attn_group(p, r, kh, h0, 2U, 2U, KV_FMT); break;
            case 4U * 8U + 2U: attn_group(p, r, kh, h0, 4U, 2U, KV_FMT); break;
            case 1U * 8U + 4U: attn_group(p, r, kh, h0, 1U, 4U, KV_FMT); break;
            case 2U * 8U + 4U: attn_group(p, r, kh, h0, 2U, 4U, KV_FMT); break;
            default: break;
        }
    }
}

static void worker_attn(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    if (p->kind == HEX2_JOB_ATTN) {
        attn_prep(p, tid);
        pool_barrier(p, sense);
    }
    if (p->kv_fmt == HEX2_KV_Q4_0) worker_attn_loop(p, tid, HEX2_KV_Q4_0);
    else worker_attn_loop(p, tid, HEX2_KV_Q8_0);
}

#define TILE_VECS 16U /* vectors per 2048-byte FP16 HMX tile */

/* ---------------------------------------------------------------- prefill attention (HMX operands)
 * Per KV head: S = Q K^T (Q activation tiles, K^T weight tiles), causal softmax on HVX, O = P V written by
 * HMX straight into the o-proj activation tiles. Queries of a KV head: q = g * M_pad + r. */

/* 32 x 32 word transpose: x[i] word w -> out[w] word i. Each stage interleaves vectors j and j + 16 word by
 * word, which rotates the 10 index bits (vector | lane) left by one; five stages swap them. */
static inline __attribute__((always_inline)) void wtranspose32(HVX_Vector *x, HVX_Vector *t, HVX_Vector *out) {
    HVX_Vector *a = x, *b = t;
    #pragma unroll
    for (uint32_t st = 0U; st < 5U; ++st) {
        HVX_Vector *d = (st == 4U) ? out : b;
        #pragma unroll
        for (uint32_t j = 0U; j < 16U; ++j) {
            const HVX_VectorPair w = Q6_W_vshuff_VVR(a[16U + j], a[j], -4);
            d[2U * j] = Q6_V_lo_W(w);
            d[2U * j + 1U] = Q6_V_hi_W(w);
        }
        HVX_Vector *tmp = a;
        a = b;
        b = tmp;
    }
}

static void worker_pf_att_prep(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    attn_prep(p, tid);
    pool_barrier(p, sense);
    const uint32_t hd = p->hd, nv = hd >> 5, q_dim = p->n_heads * hd, M = p->M, mpad = (M + 31U) & ~31U;
    const uint32_t rep = p->n_heads / p->n_kv, mqt = rep * mpad / 32U, pairs = mpad / 2U;
    const HVX_Vector sc = splat_f32(1.0f / sqrtf((float)hd));
    for (uint32_t it = tid; it < p->n_heads * pairs; it += p->n_workers) {
        const uint32_t h = it / pairs, r0 = 2U * (it - h * pairs), r1 = r0 + 1U;
        const uint32_t kh = h / rep, g = h - kh * rep, mt = g * (mpad / 32U) + r0 / 32U;
        HVX_Vector *dst = (HVX_Vector *)(p->att_qt + ((size_t)kh * mqt + mt) * nv * HEX2_HMX_TILE_BYTES) + ((r0 & 31U) >> 1);
        const HVX_Vector *x0 = (const HVX_Vector *)(p->q_buf + (size_t)r0 * q_dim + h * hd);
        const HVX_Vector *x1 = (const HVX_Vector *)(p->q_buf + (size_t)r1 * q_dim + h * hd);
        for (uint32_t kt = 0U; kt < nv; ++kt) {
            const HVX_Vector y0 = (r0 < M) ? VMPY(x0[kt], sc) : Q6_V_vzero();
            const HVX_Vector y1 = (r1 < M) ? VMPY(x1[kt], sc) : Q6_V_vzero();
            dst[(size_t)kt * TILE_VECS] = Q6_Vhf_vcvt_VsfVsf(y0, y1);
        }
    }
}

/* K^T and V weight tiles of KV heads [att_kh0, + att_nb) for the current KV block (tail rows zero) */
static inline __attribute__((always_inline))
void pf_att_kv_impl(hex2_hvx_pool_t *p, uint32_t tid, const uint32_t KV_FMT) {
    const uint32_t hd = p->hd, nv = hd >> 5, kv_dim = p->n_kv * hd, lt = p->att_lt, len = p->tile_rows;
    HVX_Vector x[32], t[32];
    for (uint32_t it = tid; it < p->att_nb * lt; it += p->n_workers) {
        const uint32_t b = it / lt, j = it - b * lt, kh = p->att_kh0 + b;
        for (uint32_t half = 0U; half < nv / 2U; ++half) {
            const uint32_t base = p->append * kv_dim + kh * hd + half * 64U;
            for (uint32_t i = 0U; i < 32U; ++i) {
                const uint32_t pos = 32U * j + i;
                x[i] = (pos < len)
                    ? ((KV_FMT == HEX2_KV_Q4_0) ? kv_f16_q4(p->kv.kq, p->kv.ks, base + pos * kv_dim)
                                                : kv_f16(p->kv.kq, p->kv.ks, base + pos * kv_dim))
                    : Q6_V_vzero();
            }
            wtranspose32(x, t, (HVX_Vector *)(p->att_kt + (((size_t)b * lt + j) * nv + 2U * half) * HEX2_HMX_TILE_BYTES));
            for (uint32_t v = 0U; v < 16U; ++v) {
                const uint32_t pos = 32U * j + 2U * v;
                const HVX_Vector a = (pos < len)
                    ? ((KV_FMT == HEX2_KV_Q4_0) ? kv_f16_q4(p->kv.vq, p->kv.vs, base + pos * kv_dim)
                                                : kv_f16(p->kv.vq, p->kv.vs, base + pos * kv_dim))
                    : Q6_V_vzero();
                const HVX_Vector c = (pos + 1U < len)
                    ? ((KV_FMT == HEX2_KV_Q4_0) ? kv_f16_q4(p->kv.vq, p->kv.vs, base + (pos + 1U) * kv_dim)
                                                : kv_f16(p->kv.vq, p->kv.vs, base + (pos + 1U) * kv_dim))
                    : Q6_V_vzero();
                const HVX_VectorPair w = Q6_W_vshuff_VVR(c, a, -2);
                ((HVX_Vector *)(p->att_vt + (((size_t)b * nv + 2U * half) * lt + j) * HEX2_HMX_TILE_BYTES))[v] = Q6_V_lo_W(w);
                ((HVX_Vector *)(p->att_vt + (((size_t)b * nv + 2U * half + 1U) * lt + j) * HEX2_HMX_TILE_BYTES))[v] = Q6_V_hi_W(w);
            }
        }
    }
}

static void worker_pf_att_kv(hex2_hvx_pool_t *p, uint32_t tid) {
    if (p->kv_fmt == HEX2_KV_Q4_0) pf_att_kv_impl(p, tid, HEX2_KV_Q4_0);
    else pf_att_kv_impl(p, tid, HEX2_KV_Q8_0);
}

/* Item = (head of the batch, query tile, vector p): queries q0 = 32 mt + 2p and q0 + 1 (rows r, r + 1 of
 * one head). Query row r < M sees positions < pos0 + r + 1; padded rows get P = 0. */
static void worker_pf_att_softmax(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t M = p->M, mpad = (M + 31U) & ~31U, rep = p->n_heads / p->n_kv, mqt = rep * mpad / 32U, lt = p->att_lt;
    const HVX_Vector lane = *(const HVX_Vector *)g_lane_idx;
    const HVX_Vector neg = splat_f32(-1.0e30f);
    for (uint32_t it = tid; it < p->att_nb * mqt * 16U; it += p->n_workers) {
        const uint32_t b = it / (mqt * 16U), rem = it - b * mqt * 16U, mt = rem >> 4, pv = rem & 15U;
        const uint32_t r0 = (32U * mt + 2U * pv) % mpad;
        const int32_t lim0 = (r0 < M) ? (int32_t)(p->pos0 + r0 + 1U) - (int32_t)p->tile_start : 0;
        const int32_t lim1 = (r0 + 1U < M) ? lim0 + 1 : 0;
        const uint32_t dense = (lim0 > 0 && lim1 > 0) ? (uint32_t)lim0 / 32U : 0;
        HVX_Vector *sv = (HVX_Vector *)(p->att_s + ((size_t)b * mqt + mt) * lt * HEX2_HMX_TILE_BYTES) + pv;
        if (r0 >= M) {
            for (uint32_t j = 0U; j < lt; ++j) sv[(size_t)j * TILE_VECS] = Q6_V_vzero();
            continue;
        }
        HVX_Vector m0 = neg, m1 = neg;
        for (uint32_t j = 0; j < lt; ++j) {
            const HVX_VectorPair s = Q6_Wsf_vcvt_Vhf(sv[j * TILE_VECS]);
            HVX_Vector x = Q6_V_lo_W(s), y = Q6_V_hi_W(s);
            if (j >= dense) {
                x = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim0 - (int32_t)(32U*j)), lane), x, neg);
                y = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim1 - (int32_t)(32U*j)), lane), y, neg);
            }
            m0 = Q6_Vsf_vmax_VsfVsf(m0, x);
            m1 = Q6_Vsf_vmax_VsfVsf(m1, y);
        }
        HVX_Vector mx0, mx1;
        float *st = NULL;
        if (p->att_online) {
            st = p->att_state + 6U * it;
            st[2] = online_max(st, hmax_f32_vec(m0), !p->tile_start);
            st[5] = online_max(st + 3U, hmax_f32_vec(m1), !p->tile_start);
            mx0 = splat_f32(st[0]);
            mx1 = splat_f32(st[3]);
        } else {
            mx0 = hmax_splat(m0);
            mx1 = hmax_splat(m1);
        }
        HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
        uint32_t j = 0;
        for (; j < dense && j < lt; ++j) {
            const HVX_VectorPair s = Q6_Wsf_vcvt_Vhf(sv[j * TILE_VECS]);
            const HVX_Vector e0 = hvx_exp_neg(VSUB(Q6_V_lo_W(s), mx0));
            const HVX_Vector e1 = hvx_exp_neg(VSUB(Q6_V_hi_W(s), mx1));
            s0 = VADD(s0, e0);
            s1 = VADD(s1, e1);
            sv[j * TILE_VECS] = Q6_Vhf_vcvt_VsfVsf(e0, e1);
        }
        for (; j < lt; ++j) {
            const HVX_VectorPair s = Q6_Wsf_vcvt_Vhf(sv[j * TILE_VECS]);
            const HVX_VectorPred v0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim0 - (int32_t)(32U * j)), lane);
            const HVX_VectorPred v1 = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim1 - (int32_t)(32U * j)), lane);
            const HVX_Vector e0 = Q6_V_vmux_QVV(v0, hvx_exp_neg(VSUB(Q6_V_vmux_QVV(v0, Q6_V_lo_W(s), mx0), mx0)), Q6_V_vzero());
            const HVX_Vector e1 = Q6_V_vmux_QVV(v1, hvx_exp_neg(VSUB(Q6_V_vmux_QVV(v1, Q6_V_hi_W(s), mx1), mx1)), Q6_V_vzero());
            s0 = VADD(s0, e0);
            s1 = VADD(s1, e1);
            sv[j * TILE_VECS] = Q6_Vhf_vcvt_VsfVsf(e0, e1);
        }
        if (st) {
            st[1] = (p->tile_start ? st[1] * st[2] : 0.0f) + hsum_f32_vec(s0);
            st[4] = (p->tile_start ? st[4] * st[5] : 0.0f) + hsum_f32_vec(s1);
            continue;
        }
        /* A valid row contains exp(0) = 1. A padded row stays zero. */
        const HVX_Vector one = splat_f32(1.0f);
        const HVX_Vector i0 = hvx_rcp(Q6_Vsf_vmax_VsfVsf(hsum_splat(s0), one));
        const HVX_Vector i1 = hvx_rcp(Q6_Vsf_vmax_VsfVsf(hsum_splat(s1), one));
        for (uint32_t j = 0U; j < lt; ++j) {
            const HVX_VectorPair e = Q6_Wsf_vcvt_Vhf(sv[j * TILE_VECS]);
            sv[j * TILE_VECS] = Q6_Vhf_vcvt_VsfVsf(VMPY(Q6_V_lo_W(e), i0), VMPY(Q6_V_hi_W(e), i1));
        }
    }
}

/* Same row-pair partition as softmax. O_blk is in the final activation tile
 * layout. Keep all rescaling and normalization in FP32 between blocks. */
static void worker_pf_att_accum(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t rt = (p->M + 31U) / 32U, nv = p->hd / 32U, rep = p->n_heads / p->n_kv;
    const uint32_t last = p->tile_start + p->tile_rows == p->kv_len;
    for (uint32_t it = tid; it < p->att_nb * rep * rt * 16U; it += p->n_workers) {
        const uint32_t mt = it / 16U, pv = it % 16U, r = mt % rt * 32U + 2U * pv;
        if (r >= p->M) continue;
        const uint32_t h = p->att_kh0 * rep + mt / rt;
        HVX_Vector *o = (HVX_Vector *)p->a_out + ((mt % rt) * p->n_heads + h) * nv * TILE_VECS + pv;
        HVX_Vector *acc = (HVX_Vector *)p->att_acc + it * nv * 2U;
        float *st = p->att_state + it * 6U;
        HVX_Vector a = splat_f32(st[2]), b = splat_f32(st[5]);
        HVX_Vector x = splat_f32(last && st[1] > 0 ? 1.0f / st[1] : 0.0f);
        HVX_Vector y = splat_f32(last && st[4] > 0 ? 1.0f / st[4] : 0.0f);
        for (uint32_t v = 0; v < nv; ++v) {
            HVX_VectorPair z = Q6_Wsf_vcvt_Vhf(o[v * TILE_VECS]);
            HVX_Vector lo = Q6_V_lo_W(z), hi = Q6_V_hi_W(z);
            if (p->tile_start) {
                lo = VADD(lo, VMPY(acc[2U * v], a));
                hi = VADD(hi, VMPY(acc[2U * v + 1U], b));
            }
            if (last) o[v * TILE_VECS] = Q6_Vhf_vcvt_VsfVsf(VMPY(lo, x), VMPY(hi, y));
            else { acc[2U * v] = lo; acc[2U * v + 1U] = hi; }
        }
    }
}

/* ---------------------------------------------------------------- prefill (HMX) jobs
 * FP16 HMX tiles are 2048 bytes = 16 vectors. Activation / output tile (32 m x 32 k|n): vector p holds
 * rows (2p, 2p+1), halfword 2k + (m & 1); Q6_Vhf_vcvt_VsfVsf(row 2p, row 2p+1) builds it and
 * Q6_Wsf_vcvt_Vhf splits it back (lo = row 2p, hi = row 2p+1). Weight tile (32 k x 32 n): vector v holds
 * k = (2v, 2v+1), halfword 2n + (k & 1). */

/* RMSNorm of row pairs into FP16 activation tiles and/or FP32 rows */
static void worker_pf_norm(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t M = p->M, K = p->K, nv = K >> 5, mpad = (M + 31U) & ~31U;
    const HVX_Vector *vg = (const HVX_Vector *)p->gamma;
    for (uint32_t pr = tid; pr < mpad / 2U; pr += p->n_workers) {
        const uint32_t r0 = 2U * pr, r1 = r0 + 1U;
        const HVX_Vector *x0 = (const HVX_Vector *)(p->src0 + (size_t)r0 * K);
        const HVX_Vector *x1 = (const HVX_Vector *)(p->src0 + (size_t)r1 * K);
        HVX_Vector inv0 = Q6_V_vzero(), inv1 = Q6_V_vzero();
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        for (uint32_t i = 0U; i < nv && r0 < M; ++i) a0 = QADD(a0, QMPY(x0[i], x0[i]));
        for (uint32_t i = 0U; i < nv && r1 < M; ++i) a1 = QADD(a1, QMPY(x1[i], x1[i]));
        if (r0 < M) inv0 = splat_f32(1.0f / sqrtf(hsum_f32_vec(Q2SF(a0)) / (float)K + p->eps));
        if (r1 < M) inv1 = splat_f32(1.0f / sqrtf(hsum_f32_vec(Q2SF(a1)) / (float)K + p->eps));
        HVX_Vector *a = p->a_out ? (HVX_Vector *)(p->a_out + (size_t)(r0 >> 5) * nv * HEX2_HMX_TILE_BYTES) + ((r0 & 31U) >> 1) : NULL;
        HVX_Vector *d0 = p->dst ? (HVX_Vector *)(p->dst + (size_t)r0 * K) : NULL;
        HVX_Vector *d1 = p->dst ? (HVX_Vector *)(p->dst + (size_t)r1 * K) : NULL;
        for (uint32_t i = 0U; i < nv; ++i) {
            HVX_Vector y0 = Q6_V_vzero(), y1 = Q6_V_vzero();
            if (r0 < M) y0 = VMPY(VMPY(x0[i], inv0), vg[i]);
            if (r1 < M) y1 = VMPY(VMPY(x1[i], inv1), vg[i]);
            if (d0 && r0 < M) {
                d0[i] = y0;
                if (p->dst_clean) for (uint32_t l = 0U; l < 128U; l += 32U) __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)&d0[i] + l) : "memory");
            }
            if (d1 && r1 < M) {
                d1[i] = y1;
                if (p->dst_clean) for (uint32_t l = 0U; l < 128U; l += 32U) __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)&d1[i] + l) : "memory");
            }
            if (a) a[(size_t)i * TILE_VECS] = Q6_Vhf_vcvt_VsfVsf(y0, y1);
        }
    }
    if (p->dst_clean) __asm__ volatile("syncht" ::: "memory");
}

/* vlut16 tables: entry i at halfword 2i (Rt = 0 selects the even halfwords) */
static const __fp16 g_lut_q4s[64] __attribute__((aligned(128))) = {
    -8, 0, -7, 0, -6, 0, -5, 0, -4, 0, -3, 0, -2, 0, -1, 0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0,
};
static const __fp16 g_lut_q4u[64] __attribute__((aligned(128))) = {
    0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0,
};

/* Code vector (byte 4r + j = code of row r at k = 4e + j) -> byte 2i = code(r = i/2, j = i&1),
 * byte 2i+1 = code(r = i/2, j = 2 + (i&1)): vlut16's even/odd byte outputs are then weight vectors
 * 2e and 2e+1. */
static inline HVX_Vector kperm(HVX_Vector c) { return Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(c)); }

/* (lane 2r, 2r+1) = s[r] for both halves of s: lo = s[0..31] duplicated, hi = s[32..63] duplicated */
static inline HVX_VectorPair dup_h(HVX_Vector s) { return Q6_W_vshuff_VVR(s, s, -2); }

#define HF(x) Q6_Vhf_equals_Vqf16(x)

/* mode 0: w = lut(q) * S; 1: w = lut(q) * S + Mn (K-quant mins are negated up front; qf16 avoids
 * Vhf_vmpy/vmpyacc lowering to widening qf32 vector pairs on Hexagon v81). */
static inline __attribute__((always_inline))
HVX_Vector deq_apply(HVX_Vector v, HVX_Vector S, HVX_Vector Mn, const int mode) {
    const HVX_Vector m = Q6_Vqf16_vmpy_VhfVhf(v, S);
    if (mode == 1) return HF(Q6_Vqf16_vadd_Vqf16Vhf(m, Mn));
    return HF(m);
}

/* PACK4 group (4 code vectors) -> 16 FP16 weight vectors.
 * __restrict__ + 1-ahead vlut16 overlap lets Hexagon pack kperm/vlut16_nomatch with vmpy/vadd/cvt/vstore. */
static inline __attribute__((always_inline))
void deq4_group(const HVX_Vector *__restrict__ c, HVX_Vector *__restrict__ o,
                HVX_Vector lut, HVX_Vector S, HVX_Vector Mn, const int mode) {
    const HVX_Vector x0 = kperm(c[0]);
    const HVX_Vector x1 = kperm(c[1]);
    const HVX_VectorPair lo0 = Q6_Wh_vlut16_VbVhR_nomatch(x0, lut, 0);
    const HVX_VectorPair hi0 = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vub_vlsr_VubR(x0, 4), lut, 0);
    const HVX_VectorPair lo1 = Q6_Wh_vlut16_VbVhR_nomatch(x1, lut, 0);
    const HVX_VectorPair hi1 = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vub_vlsr_VubR(x1, 4), lut, 0);

    o[0] = deq_apply(Q6_V_lo_W(lo0), S, Mn, mode);
    o[1] = deq_apply(Q6_V_hi_W(lo0), S, Mn, mode);
    o[2] = deq_apply(Q6_V_lo_W(hi0), S, Mn, mode);
    o[3] = deq_apply(Q6_V_hi_W(hi0), S, Mn, mode);

    const HVX_Vector x2 = kperm(c[2]);
    const HVX_VectorPair lo2 = Q6_Wh_vlut16_VbVhR_nomatch(x2, lut, 0);
    const HVX_VectorPair hi2 = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vub_vlsr_VubR(x2, 4), lut, 0);

    o[4] = deq_apply(Q6_V_lo_W(lo1), S, Mn, mode);
    o[5] = deq_apply(Q6_V_hi_W(lo1), S, Mn, mode);
    o[6] = deq_apply(Q6_V_lo_W(hi1), S, Mn, mode);
    o[7] = deq_apply(Q6_V_hi_W(hi1), S, Mn, mode);

    const HVX_Vector x3 = kperm(c[3]);
    const HVX_VectorPair lo3 = Q6_Wh_vlut16_VbVhR_nomatch(x3, lut, 0);
    const HVX_VectorPair hi3 = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vub_vlsr_VubR(x3, 4), lut, 0);

    o[8]  = deq_apply(Q6_V_lo_W(lo2), S, Mn, mode);
    o[9]  = deq_apply(Q6_V_hi_W(lo2), S, Mn, mode);
    o[10] = deq_apply(Q6_V_lo_W(hi2), S, Mn, mode);
    o[11] = deq_apply(Q6_V_hi_W(hi2), S, Mn, mode);

    o[12] = deq_apply(Q6_V_lo_W(lo3), S, Mn, mode);
    o[13] = deq_apply(Q6_V_hi_W(lo3), S, Mn, mode);
    o[14] = deq_apply(Q6_V_lo_W(hi3), S, Mn, mode);
    o[15] = deq_apply(Q6_V_hi_W(hi3), S, Mn, mode);
}

/* Signed int8 codes (already in vdeal.h order) -> weight vectors 2e, 2e+1 */
static inline __attribute__((always_inline))
void deq8_signed_pair(HVX_Vector s8_dealt, HVX_Vector *__restrict__ o, HVX_Vector S) {
    const HVX_VectorPair u = Q6_Wh_vunpack_Vb(s8_dealt);
    o[0] = HF(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(u)), S));
    o[1] = HF(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(u)), S));
}

static __attribute__((noinline)) void pf_deq_q4_0(const HVX_Vector *__restrict__ src,
                                                  HVX_Vector *__restrict__ dst, uint32_t count) {
    const HVX_Vector lut = *(const HVX_Vector *)g_lut_q4s;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t i = 0U; i < count; ++i, src += 9, dst += 32) {
        const HVX_VectorPair d = dup_h(src[8]);
        deq4_group(src,     dst,      lut, Q6_V_lo_W(d), z, 0);
        deq4_group(src + 4, dst + 16, lut, Q6_V_hi_W(d), z, 0);
    }
}

static __attribute__((noinline)) void pf_deq_q4_1(const HVX_Vector *__restrict__ src,
                                                  HVX_Vector *__restrict__ dst, uint32_t count) {
    const HVX_Vector lut = *(const HVX_Vector *)g_lut_q4u;
    for (uint32_t i = 0U; i < count; ++i, src += 10, dst += 32) {
        const HVX_VectorPair d = dup_h(src[8]);
        const HVX_VectorPair m = dup_h(src[9]);
        deq4_group(src,     dst,      lut, Q6_V_lo_W(d), Q6_V_lo_W(m), 1);
        deq4_group(src + 4, dst + 16, lut, Q6_V_hi_W(d), Q6_V_hi_W(m), 1);
    }
}

static __attribute__((noinline)) void pf_deq_q4_k(const HVX_Vector *__restrict__ src,
                                                  HVX_Vector *__restrict__ dst, uint32_t count) {
    const HVX_Vector lut = *(const HVX_Vector *)g_lut_q4u;
    const HVX_Vector sign_h = Q6_Vh_vsplat_R((int32_t)0x8000);
    for (uint32_t i = 0U; i < count; ++i, src += 37, dst += 128) {
        /* [d[0..31], d[0..31]] and [-dmin[0..31], -dmin[0..31]] to scale two groups at once */
        const HVX_VectorPair dd2 = Q6_W_vshuff_VVR(src[32], src[32], -64);
        const HVX_Vector d2 = Q6_V_lo_W(dd2);
        const HVX_Vector m2 = Q6_V_vxor_VV(Q6_V_hi_W(dd2), sign_h);
        #pragma clang loop unroll(disable)
        for (uint32_t q2 = 0U; q2 < 4U; ++q2) {
            const HVX_VectorPair sc16 = Q6_Wuh_vunpack_Vub(src[33U + (q2 >> 1)]);
            const HVX_VectorPair mn16 = Q6_Wuh_vunpack_Vub(src[35U + (q2 >> 1)]);
            const HVX_VectorPair Sp = dup_h(HF(Q6_Vqf16_vmpy_VhfVhf(
                d2, Q6_Vhf_vcvt_Vh((q2 & 1U) ? Q6_V_hi_W(sc16) : Q6_V_lo_W(sc16)))));
            const HVX_VectorPair Mp = dup_h(HF(Q6_Vqf16_vmpy_VhfVhf(
                m2, Q6_Vhf_vcvt_Vh((q2 & 1U) ? Q6_V_hi_W(mn16) : Q6_V_lo_W(mn16)))));
            const HVX_Vector *__restrict__ c = src + 8U * q2;
            HVX_Vector *__restrict__ o = dst + 32U * q2;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0U; r < 2U; ++r) {
                deq4_group(c + 4U * r, o + 16U * r, lut,
                           r ? Q6_V_hi_W(Sp) : Q6_V_lo_W(Sp),
                           r ? Q6_V_hi_W(Mp) : Q6_V_lo_W(Mp), 1);
            }
        }
    }
}

static __attribute__((noinline)) void pf_deq_q6_k(const HVX_Vector *__restrict__ src,
                                                  HVX_Vector *__restrict__ dst, uint32_t count) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m30 = Q6_Vb_vsplat_R(0x30);
    const HVX_Vector b32 = Q6_Vb_vsplat_R(32);
    for (uint32_t i = 0U; i < count; ++i, src += 53, dst += 128) {
        const HVX_Vector d2 = Q6_V_lo_W(Q6_W_vshuff_VVR(src[48], src[48], -64));
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0U; j < 8U; ++j) {
            const HVX_VectorPair sc = Q6_Wh_vunpack_Vb(src[49U + (j >> 1)]);
            const HVX_VectorPair sd = dup_h(HF(Q6_Vqf16_vmpy_VhfVhf(
                d2, Q6_Vhf_vcvt_Vh((j & 1U) ? Q6_V_hi_W(sc) : Q6_V_lo_W(sc)))));
            const HVX_Vector Sa = Q6_V_lo_W(sd), Sb = Q6_V_hi_W(sd);
            const HVX_Vector *__restrict__ c = src + 6U * j;
            HVX_Vector *__restrict__ og = dst + 16U * j;
            const HVX_Vector q0 = Q6_Vh_vdeal_Vh(c[0]);
            const HVX_Vector q1 = Q6_Vh_vdeal_Vh(c[1]);
            const HVX_Vector H0 = Q6_Vh_vdeal_Vh(c[4]);
            const HVX_Vector s0 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(q0, m0f), Q6_V_vand_VV(Q6_Vh_vasl_VhR(H0, 4), m30)), b32);
            const HVX_Vector s1 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(q0, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(H0, 2), m30)), b32);
            const HVX_Vector s2 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(q1, m0f), Q6_V_vand_VV(H0, m30)), b32);
            const HVX_Vector s3 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(q1, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(H0, 2), m30)), b32);
            deq8_signed_pair(s0, og + 0, Sa);
            deq8_signed_pair(s1, og + 2, Sa);
            deq8_signed_pair(s2, og + 4, Sa);
            deq8_signed_pair(s3, og + 6, Sa);

            const HVX_Vector q2 = Q6_Vh_vdeal_Vh(c[2]);
            const HVX_Vector q3 = Q6_Vh_vdeal_Vh(c[3]);
            const HVX_Vector H1 = Q6_Vh_vdeal_Vh(c[5]);
            const HVX_Vector s4 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(q2, m0f), Q6_V_vand_VV(Q6_Vh_vasl_VhR(H1, 4), m30)), b32);
            const HVX_Vector s5 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(q2, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(H1, 2), m30)), b32);
            const HVX_Vector s6 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(q3, m0f), Q6_V_vand_VV(H1, m30)), b32);
            const HVX_Vector s7 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(q3, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(H1, 2), m30)), b32);
            deq8_signed_pair(s4, og + 8,  Sb);
            deq8_signed_pair(s5, og + 10, Sb);
            deq8_signed_pair(s6, og + 12, Sb);
            deq8_signed_pair(s7, og + 14, Sb);
        }
    }
}

static __attribute__((noinline)) void pf_deq_q8_0(const HVX_Vector *__restrict__ src,
                                                  HVX_Vector *__restrict__ dst, uint32_t count) {
    const HVX_Vector m80 = Q6_Vb_vsplat_R((int32_t)0x80);
    for (uint32_t i = 0U; i < count; ++i, src += 17, dst += 32) {
        const HVX_VectorPair d = dup_h(src[16]);
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0U; g < 2U; ++g) {
            const HVX_Vector S = g ? Q6_V_hi_W(d) : Q6_V_lo_W(d);
            const HVX_Vector *__restrict__ c = src + 8U * g;
            HVX_Vector *__restrict__ o = dst + 16U * g;
            #pragma unroll
            for (uint32_t e = 0U; e < 8U; ++e)
                deq8_signed_pair(Q6_Vh_vdeal_Vh(Q6_V_vxor_VV(c[e], m80)), o + 2U * e, S);
        }
    }
}

static void worker_pf_deq(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t fmt = p->fmt, K = p->K;
    const uint32_t sbk = (fmt == HEX2_W4G32_Q4_K || fmt == HEX2_W6G16_Q6_K) ? 256U : 64U;
    const uint32_t nsb = K / sbk;
    const uint32_t items = p->ntiles * nsb;
    const uint32_t i0 = items * tid / p->n_workers;
    const uint32_t i1 = items * (tid + 1U) / p->n_workers;
    const uint32_t cnt = i1 - i0;
    if (!cnt) return;
    const HVX_Vector *src = (const HVX_Vector *)p->tiles;
    HVX_Vector *dst = (HVX_Vector *)p->e_out;
    switch (fmt) {
        case HEX2_W4G32_Q4_0: pf_deq_q4_0(src + (size_t)i0 * 9U,  dst + (size_t)i0 * 32U,  cnt); break;
        case HEX2_W4G32_Q4_1: pf_deq_q4_1(src + (size_t)i0 * 10U, dst + (size_t)i0 * 32U,  cnt); break;
        case HEX2_W4G32_Q4_K: pf_deq_q4_k(src + (size_t)i0 * 37U, dst + (size_t)i0 * 128U, cnt); break;
        case HEX2_W6G16_Q6_K: pf_deq_q6_k(src + (size_t)i0 * 53U, dst + (size_t)i0 * 128U, cnt); break;
        case HEX2_W8G32_Q8_0: pf_deq_q8_0(src + (size_t)i0 * 17U, dst + (size_t)i0 * 32U,  cnt); break;
        default: break;
    }
}

/* Output tiles [M_pad/32][N/32] -> FP32 rows (+ bias, += dst) */
static void worker_pf_out(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t M = p->M, NT = p->N >> 5, MT = (M + 31U) >> 5, st = p->dst_stride;
    for (uint32_t it = tid; it < MT * NT; it += p->n_workers) {
        const uint32_t mt = it / NT, nt = it - mt * NT;
        const HVX_Vector *c = (const HVX_Vector *)(p->c_in + (size_t)it * HEX2_HMX_TILE_BYTES);
        const HVX_Vector b = p->bias ? *(const HVX_Vector *)(p->bias + 32U * nt) : Q6_V_vzero();
        for (uint32_t pv = 0U; pv < TILE_VECS; ++pv) {
            const uint32_t r0 = 32U * mt + 2U * pv;
            if (r0 >= M) break;
            const HVX_VectorPair y = Q6_Wsf_vcvt_Vhf(c[pv]);
            #pragma unroll
            for (uint32_t h = 0U; h < 2U; ++h) {
                if (r0 + h >= M) break;
                HVX_Vector v = h ? Q6_V_hi_W(y) : Q6_V_lo_W(y);
                if (p->row_scale) v = VMPY(v, splat_f32(p->row_scale[r0 + h]));
                if (p->bias) v = VADD(v, b);
                HVX_Vector *o = (HVX_Vector *)(p->dst + (size_t)(r0 + h) * st + 32U * nt);
                *o = p->accumulate ? VADD(*o, v) : v;
            }
        }
    }
}

/* Native QF16 SiLU(g) * u directly on 64-element FP16 HMX tile vectors (2.48x faster than FP32-promoted, 1 FP16 ULP). */
static inline HVX_Vector hvx_silu_mul_qf16(HVX_Vector gh, HVX_Vector uh) {
    const HVX_Vector sign_h = Q6_Vh_vsplat_R((int32_t)0x8000);
    const HVX_Vector neg_abs = Q6_V_vor_VV(gh, sign_h);
    const HVX_Vector xc = Q6_Vhf_vmax_VhfVhf(neg_abs, Q6_Vh_vsplat_R((int32_t)0xC900)); /* clamp -10.0 */
    const HVX_Vector t = HF(Q6_Vqf16_vmpy_VhfVhf(xc, Q6_Vh_vsplat_R((int32_t)0x3DC5))); /* log2(e) */
    const HVX_Vector k = Q6_Vh_vcvt_Vhf(HF(Q6_Vqf16_vsub_VhfVhf(t, Q6_Vh_vsplat_R((int32_t)0x3800))));
    const HVX_Vector f = HF(Q6_Vqf16_vsub_VhfVhf(t, Q6_Vhf_vcvt_Vh(k)));
    const HVX_Vector fq = Q6_Vqf16_vadd_VhfVhf(f, Q6_V_vzero());
    HVX_Vector p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vh_vsplat_R(0x2B1C), f), Q6_Vh_vsplat_R(0x33B0));
    p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(p, fq), Q6_Vh_vsplat_R(0x398C));
    p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(p, fq), Q6_Vh_vsplat_R(0x3C00));
    const HVX_Vector e = Q6_Vh_vadd_VhVh(HF(p), Q6_Vh_vasl_VhR(k, 10));
    const HVX_Vector d = HF(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R(0x3C00), e));
    HVX_Vector r = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(0x77BA), d);
    const HVX_Vector two = Q6_Vh_vsplat_R(0x4000);
    r = HF(Q6_Vqf16_vmpy_VhfVhf(r, HF(Q6_Vqf16_vsub_VhfVhf(two, HF(Q6_Vqf16_vmpy_VhfVhf(d, r))))));
    r = HF(Q6_Vqf16_vmpy_VhfVhf(r, HF(Q6_Vqf16_vsub_VhfVhf(two, HF(Q6_Vqf16_vmpy_VhfVhf(d, r))))));
    const HVX_Vector sig_neg = HF(Q6_Vqf16_vmpy_VhfVhf(e, r));
    const HVX_Vector sig = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vzero(), gh), sig_neg, r);
    const HVX_Vector silu_q = Q6_Vqf16_vmpy_VhfVhf(gh, sig);
    return HF(Q6_Vqf16_vmpy_Vqf16Vqf16(silu_q, Q6_Vqf16_vadd_VhfVhf(uh, Q6_V_vzero())));
}

/* Item = row pair (vector p of every column tile of row tile mt). Overflow guard for the FP16 SwiGLU
 * output and the ffn_down output tiles: a pair whose bound max|g| * max|u| exceeds 4096 is scaled by
 * s = 2^-n and the next matmul's output rows are multiplied back by 1/s (a power of two adds no rounding).
 * (Largest |h| seen: ~790, Qwen2.5's massive-activation token; the guard rarely fires.) */
static void worker_pf_swiglu(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t mpad = (p->M + 31U) & ~31U, NT = p->N >> 5;
    const HVX_Vector abs_h = Q6_Vh_vsplat_R(0x7FFF);
    for (uint32_t pr = tid; pr < mpad / 2U; pr += p->n_workers) {
        const uint32_t mt = pr >> 4, pv = pr & 15U;
        HVX_Vector *__restrict__ g = (HVX_Vector *)((uint8_t *)p->g_io + (size_t)mt * NT * HEX2_HMX_TILE_BYTES) + pv;
        const HVX_Vector *__restrict__ u = (const HVX_Vector *)((const uint8_t *)p->u_in + (size_t)mt * NT * HEX2_HMX_TILE_BYTES) + pv;
        HVX_Vector mg = Q6_V_vzero(), mu = Q6_V_vzero();
        for (uint32_t nt = 0U; nt < NT; ++nt) {
            mg = Q6_Vhf_vmax_VhfVhf(mg, Q6_V_vand_VV(g[(size_t)nt * TILE_VECS], abs_h));
            mu = Q6_Vhf_vmax_VhfVhf(mu, Q6_V_vand_VV(u[(size_t)nt * TILE_VECS], abs_h));
        }
        const HVX_VectorPair mgf = Q6_Wsf_vcvt_Vhf(mg), muf = Q6_Wsf_vcvt_Vhf(mu);
        const float bound = hmax_f32_vec(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(mgf), Q6_V_hi_W(mgf))) *
                            hmax_f32_vec(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(muf), Q6_V_hi_W(muf)));
        float s = 1.0f;
        while (bound * s > 4096.0f && s > 1.0e-9f) s *= 0.5f;
        if (s == 1.0f) {
            for (uint32_t nt = 0U; nt < NT; ++nt) {
                g[(size_t)nt * TILE_VECS] = hvx_silu_mul_qf16(g[(size_t)nt * TILE_VECS], u[(size_t)nt * TILE_VECS]);
            }
        } else {
            const HVX_Vector vs = splat_f32(s);
            for (uint32_t nt = 0U; nt < NT; ++nt) {
                const HVX_VectorPair gf = Q6_Wsf_vcvt_Vhf(g[(size_t)nt * TILE_VECS]), uf = Q6_Wsf_vcvt_Vhf(u[(size_t)nt * TILE_VECS]);
                const HVX_Vector h0 = VMPY(VMPY(hvx_silu(Q6_V_lo_W(gf)), Q6_V_lo_W(uf)), vs);
                const HVX_Vector h1 = VMPY(VMPY(hvx_silu(Q6_V_hi_W(gf)), Q6_V_hi_W(uf)), vs);
                g[(size_t)nt * TILE_VECS] = Q6_Vhf_vcvt_VsfVsf(h0, h1);
            }
        }
        p->row_scale[2U * pr] = 1.0f / s;
        p->row_scale[2U * pr + 1U] = 1.0f / s;
    }
}

/* ---------------------------------------------------------------- native HMX bit-pipeline prefill jobs */

/* Load 32 floats for up to 4 consecutive rows (r0..r0+live-1) at k-tile kt from either
 * FP32 row-major src0 or FP16 HMX activation tiles bits_a_fp16. */
static inline __attribute__((always_inline))
void pf_bits_load_quad_kt(const hex2_hvx_pool_t *p, uint32_t r0, uint32_t live, uint32_t kt,
                          uint32_t src_kt_stride, uint32_t k0_t, HVX_Vector out[4]) {
    if (p->bits_src_fp16) {
        const uint32_t mt32 = r0 >> 5;
        const uint32_t pv0 = (r0 & 31U) >> 1;
        const HVX_Vector *base = (const HVX_Vector *)p->bits_a_fp16
                               + ((size_t)mt32 * src_kt_stride + k0_t + kt) * TILE_VECS;
        const HVX_VectorPair p01 = Q6_Wsf_vcvt_Vhf(base[pv0]);
        out[0] = Q6_V_lo_W(p01);
        out[1] = (live > 1U) ? Q6_V_hi_W(p01) : Q6_V_vzero();
        if (live > 2U) {
            const HVX_VectorPair p23 = Q6_Wsf_vcvt_Vhf(base[pv0 + 1U]);
            out[2] = Q6_V_lo_W(p23);
            out[3] = (live > 3U) ? Q6_V_hi_W(p23) : Q6_V_vzero();
        } else {
            out[2] = Q6_V_vzero();
            out[3] = Q6_V_vzero();
        }
    } else {
        const uint32_t stride = p->bits_src_stride;
        const uint32_t k_off = p->bits_k0 + kt * 32U;
        for (uint32_t i = 0U; i < 4U; ++i) {
            out[i] = (i < live)
                ? *(const HVX_Vector *)(p->src0 + (size_t)(r0 + i) * stride + k_off)
                : Q6_V_vzero();
        }
    }
}

static inline __attribute__((always_inline))
HVX_Vector pf_bits_quant_u8_vec(HVX_Vector x, HVX_Vector vinv, HVX_Vector half,
                                HVX_Vector sign_bit, HVX_Vector c_128, HVX_Vector c_1, HVX_Vector c_255) {
    const HVX_Vector f = Q6_Vsf_vmpy_VsfVsf(x, vinv);
    const HVX_Vector r = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(f, Q6_V_vor_VV(half, Q6_V_vand_VV(f, sign_bit))));
    const HVX_Vector u = Q6_Vw_vadd_VwVw(r, c_128);
    return Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(u, c_1), c_255);
}

/* Zero-spill single-pass unscaled interleaved FWHT-128 for one row (K <= 4096):
 * reads src ONCE, applies randomized signs from precomputed m32_tbl, runs all 4 vectors
 * stage-by-stage in lockstep (saturating SLOT23/SLOT01), skips 1/sqrt(128) (folded into scalar
 * scale), stores transformed floats into L2-resident tmp, and returns unscaled row amax. */
static __attribute__((noinline))
void pf_fwht128_row_unscaled(const HVX_Vector *__restrict src, HVX_Vector *__restrict tmp,
                             const uint32_t *__restrict m32_tbl, uint32_t nb, float *__restrict out_amax) {
    const HVX_Vector bit_mask = *(const HVX_Vector *)g_bit_mask;
    const HVX_Vector s1  = *(const HVX_Vector *)g_fwht_sign_s1;
    const HVX_Vector s2  = *(const HVX_Vector *)g_fwht_sign_s2;
    const HVX_Vector s4  = *(const HVX_Vector *)g_fwht_sign_s4;
    const HVX_Vector s8  = *(const HVX_Vector *)g_fwht_sign_s8;
    const HVX_Vector s16 = *(const HVX_Vector *)g_fwht_sign_s16;
    const HVX_Vector c1 = Q6_V_vsplat_R(0x04040404);
    const HVX_Vector c2 = Q6_V_vsplat_R(0x08080808);
    const HVX_Vector c4 = Q6_V_vsplat_R(0x10101010);
    const HVX_Vector c8 = Q6_V_vsplat_R(0x20202020);
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector amax_v = Q6_V_vzero();
    for (uint32_t b = 0U; b < nb; ++b) {
        const uint32_t *mp = m32_tbl + 4U * b;
        HVX_Vector a0 = fwht_apply_sign32(src[4U * b + 0U], mp[0], bit_mask);
        HVX_Vector a1 = fwht_apply_sign32(src[4U * b + 1U], mp[1], bit_mask);
        HVX_Vector a2 = fwht_apply_sign32(src[4U * b + 2U], mp[2], bit_mask);
        HVX_Vector a3 = fwht_apply_sign32(src[4U * b + 3U], mp[3], bit_mask);
        a0 = VADD(Q6_V_vdelta_VV(a0, c1), Q6_V_vxor_VV(a0, s1));
        a1 = VADD(Q6_V_vdelta_VV(a1, c1), Q6_V_vxor_VV(a1, s1));
        a2 = VADD(Q6_V_vdelta_VV(a2, c1), Q6_V_vxor_VV(a2, s1));
        a3 = VADD(Q6_V_vdelta_VV(a3, c1), Q6_V_vxor_VV(a3, s1));
        a0 = VADD(Q6_V_vdelta_VV(a0, c2), Q6_V_vxor_VV(a0, s2));
        a1 = VADD(Q6_V_vdelta_VV(a1, c2), Q6_V_vxor_VV(a1, s2));
        a2 = VADD(Q6_V_vdelta_VV(a2, c2), Q6_V_vxor_VV(a2, s2));
        a3 = VADD(Q6_V_vdelta_VV(a3, c2), Q6_V_vxor_VV(a3, s2));
        a0 = VADD(Q6_V_vdelta_VV(a0, c4), Q6_V_vxor_VV(a0, s4));
        a1 = VADD(Q6_V_vdelta_VV(a1, c4), Q6_V_vxor_VV(a1, s4));
        a2 = VADD(Q6_V_vdelta_VV(a2, c4), Q6_V_vxor_VV(a2, s4));
        a3 = VADD(Q6_V_vdelta_VV(a3, c4), Q6_V_vxor_VV(a3, s4));
        a0 = VADD(Q6_V_vdelta_VV(a0, c8), Q6_V_vxor_VV(a0, s8));
        a1 = VADD(Q6_V_vdelta_VV(a1, c8), Q6_V_vxor_VV(a1, s8));
        a2 = VADD(Q6_V_vdelta_VV(a2, c8), Q6_V_vxor_VV(a2, s8));
        a3 = VADD(Q6_V_vdelta_VV(a3, c8), Q6_V_vxor_VV(a3, s8));
        a0 = VADD(Q6_V_vror_VR(a0, 64), Q6_V_vxor_VV(a0, s16));
        a1 = VADD(Q6_V_vror_VR(a1, 64), Q6_V_vxor_VV(a1, s16));
        a2 = VADD(Q6_V_vror_VR(a2, 64), Q6_V_vxor_VV(a2, s16));
        a3 = VADD(Q6_V_vror_VR(a3, 64), Q6_V_vxor_VV(a3, s16));
        const HVX_Vector b0 = Q6_Vqf32_vadd_VsfVsf(a0, a1);
        const HVX_Vector b1 = Q6_Vqf32_vsub_VsfVsf(a0, a1);
        const HVX_Vector b2 = Q6_Vqf32_vadd_VsfVsf(a2, a3);
        const HVX_Vector b3 = Q6_Vqf32_vsub_VsfVsf(a2, a3);
        const HVX_Vector r0 = Q2SF(Q6_Vqf32_vadd_Vqf32Vqf32(b0, b2));
        const HVX_Vector r1 = Q2SF(Q6_Vqf32_vadd_Vqf32Vqf32(b1, b3));
        const HVX_Vector r2 = Q2SF(Q6_Vqf32_vsub_Vqf32Vqf32(b0, b2));
        const HVX_Vector r3 = Q2SF(Q6_Vqf32_vsub_Vqf32Vqf32(b1, b3));
        tmp[4U * b + 0U] = r0;
        tmp[4U * b + 1U] = r1;
        tmp[4U * b + 2U] = r2;
        tmp[4U * b + 3U] = r3;
        const HVX_Vector m01 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(r0, abs_mask), Q6_V_vand_VV(r1, abs_mask));
        const HVX_Vector m23 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(r2, abs_mask), Q6_V_vand_VV(r3, abs_mask));
        amax_v = Q6_Vsf_vmax_VsfVsf(amax_v, Q6_Vsf_vmax_VsfVsf(m01, m23));
    }
    *out_amax = hmax_f32_vec(amax_v);
}

/* Zero-spill 4-way unrolled U8 quantization + direct VTCM spatial-major row-quad lane packing.
 * Row 0 initializes dst_base (upper 24 bits zero -> pad rows automatically zeroed); rows 1..3 OR in. */
static __attribute__((noinline))
void pf_quant_pack_row_sm(const HVX_Vector *__restrict src, HVX_Vector *__restrict dst_base,
                          uint32_t kt_cnt, HVX_Vector vinv, uint32_t byte_shift) {
    const HVX_Vector c_128_5 = splat_f32(128.5f);
    const HVX_Vector c_1   = Q6_V_vsplat_R(1);
    const HVX_Vector c_255 = Q6_V_vsplat_R(255);
    if (byte_shift == 0U) {
        uint32_t kt = 0U;
        for (; kt + 4U <= kt_cnt; kt += 4U) {
            const HVX_Vector f0 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt + 0U], vinv), c_128_5));
            const HVX_Vector f1 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt + 1U], vinv), c_128_5));
            const HVX_Vector f2 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt + 2U], vinv), c_128_5));
            const HVX_Vector f3 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt + 3U], vinv), c_128_5));
            dst_base[(size_t)(kt + 0U) * TILE_VECS] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f0), c_1), c_255);
            dst_base[(size_t)(kt + 1U) * TILE_VECS] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f1), c_1), c_255);
            dst_base[(size_t)(kt + 2U) * TILE_VECS] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f2), c_1), c_255);
            dst_base[(size_t)(kt + 3U) * TILE_VECS] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f3), c_1), c_255);
        }
        for (; kt < kt_cnt; ++kt) {
            const HVX_Vector f0 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt], vinv), c_128_5));
            dst_base[(size_t)kt * TILE_VECS] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f0), c_1), c_255);
        }
    } else {
        const int32_t sh = (int32_t)byte_shift;
        uint32_t kt = 0U;
        for (; kt + 4U <= kt_cnt; kt += 4U) {
            const HVX_Vector f0 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt + 0U], vinv), c_128_5));
            const HVX_Vector f1 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt + 1U], vinv), c_128_5));
            const HVX_Vector f2 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt + 2U], vinv), c_128_5));
            const HVX_Vector f3 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt + 3U], vinv), c_128_5));
            const HVX_Vector q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f0), c_1), c_255);
            const HVX_Vector q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f1), c_1), c_255);
            const HVX_Vector q2 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f2), c_1), c_255);
            const HVX_Vector q3 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f3), c_1), c_255);
            HVX_Vector *d0 = &dst_base[(size_t)(kt + 0U) * TILE_VECS];
            HVX_Vector *d1 = &dst_base[(size_t)(kt + 1U) * TILE_VECS];
            HVX_Vector *d2 = &dst_base[(size_t)(kt + 2U) * TILE_VECS];
            HVX_Vector *d3 = &dst_base[(size_t)(kt + 3U) * TILE_VECS];
            *d0 = Q6_V_vor_VV(*d0, Q6_Vw_vasl_VwR(q0, sh));
            *d1 = Q6_V_vor_VV(*d1, Q6_Vw_vasl_VwR(q1, sh));
            *d2 = Q6_V_vor_VV(*d2, Q6_Vw_vasl_VwR(q2, sh));
            *d3 = Q6_V_vor_VV(*d3, Q6_Vw_vasl_VwR(q3, sh));
        }
        for (; kt < kt_cnt; ++kt) {
            const HVX_Vector f0 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(src[kt], vinv), c_128_5));
            const HVX_Vector q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f0), c_1), c_255);
            HVX_Vector *d0 = &dst_base[(size_t)kt * TILE_VECS];
            *d0 = Q6_V_vor_VV(*d0, Q6_Vw_vasl_VwR(q0, sh));
        }
    }
}

/* Quantize FP32 rows or FP16 HMX activation tiles -> optional FWHT-128 -> symmetric U8 spatial-major
 * [m_pad/64][K/32][2048 B] (tile[128*(rr>>2) + 4*kk + (rr&3)] in [1,255], pad rows 0) + bits_a_scale[M]. */
static void worker_pf_quant_u8_sm(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t M = p->M, K = p->K, kt_cnt = K >> 5;
    const uint32_t m_pad = (M + 63U) & ~63U;
    const uint32_t n_quads = m_pad >> 2;
    const uint32_t do_fwht = p->bits_fwht;
    const uint32_t src_kt_stride = p->bits_src_stride >> 5;
    const uint32_t k0_t = p->bits_k0 >> 5;
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);

    /* Fast single-pass zero-spill path for FP32 row-major activations with K <= 4096 (encoder + prefill). */
    if (!p->bits_src_fp16 && K <= 4096U) {
        const uint32_t stride = p->bits_src_stride;
        const uint32_t k_off = p->bits_k0;
        if (do_fwht) {
            const uint32_t nb = K >> 7;
            uint32_t m32_tbl[128];
            for (uint32_t b = 0U; b < nb; ++b) {
                const uint64_t w0 = fwht_splitmix64((uint64_t)b * 2ULL + 0ULL);
                const uint64_t w1 = fwht_splitmix64((uint64_t)b * 2ULL + 1ULL);
                m32_tbl[4U * b + 0U] = (uint32_t)w0;
                m32_tbl[4U * b + 1U] = (uint32_t)(w0 >> 32);
                m32_tbl[4U * b + 2U] = (uint32_t)w1;
                m32_tbl[4U * b + 3U] = (uint32_t)(w1 >> 32);
            }
            HVX_Vector row_buf[128] __attribute__((aligned(128)));
            for (uint32_t q = tid; q < n_quads; q += p->n_workers) {
                const uint32_t r0 = q << 2;
                const uint32_t mt64 = r0 >> 6;
                const uint32_t quad = (r0 & 63U) >> 2;
                HVX_Vector *dst_base = (HVX_Vector *)(p->a_out + (size_t)mt64 * kt_cnt * 2048U) + quad;
                if (r0 >= M) {
                    const HVX_Vector z = Q6_V_vzero();
                    for (uint32_t kt = 0U; kt < kt_cnt; ++kt) dst_base[(size_t)kt * TILE_VECS] = z;
                    continue;
                }
                const uint32_t live = (M - r0 < 4U) ? (M - r0) : 4U;
                for (uint32_t i = 0U; i < live; ++i) {
                    const HVX_Vector *row_src = (const HVX_Vector *)(p->src0 + (size_t)(r0 + i) * stride + k_off);
                    float amax = 0.0f;
                    pf_fwht128_row_unscaled(row_src, row_buf, m32_tbl, nb, &amax);
                    const float sc_unscaled = amax / 127.0f;
                    const float sc = sc_unscaled * 0.08838834764831844265f;
                    const HVX_Vector vinv = splat_f32((sc_unscaled > 0.0f) ? (1.0f / sc_unscaled) : 0.0f);
                    p->bits_a_scale[r0 + i] = p->row_scale ? (sc * p->row_scale[r0 + i]) : sc;
                    pf_quant_pack_row_sm(row_buf, dst_base, kt_cnt, vinv, i * 8U);
                }
            }
        } else {
            for (uint32_t q = tid; q < n_quads; q += p->n_workers) {
                const uint32_t r0 = q << 2;
                const uint32_t mt64 = r0 >> 6;
                const uint32_t quad = (r0 & 63U) >> 2;
                HVX_Vector *dst_base = (HVX_Vector *)(p->a_out + (size_t)mt64 * kt_cnt * 2048U) + quad;
                if (r0 >= M) {
                    const HVX_Vector z = Q6_V_vzero();
                    for (uint32_t kt = 0U; kt < kt_cnt; ++kt) dst_base[(size_t)kt * TILE_VECS] = z;
                    continue;
                }
                const uint32_t live = (M - r0 < 4U) ? (M - r0) : 4U;
                for (uint32_t i = 0U; i < live; ++i) {
                    const HVX_Vector *row_src = (const HVX_Vector *)(p->src0 + (size_t)(r0 + i) * stride + k_off);
                    HVX_Vector m0 = Q6_V_vzero(), m1 = Q6_V_vzero();
                    uint32_t kt = 0U;
                    for (; kt + 2U <= kt_cnt; kt += 2U) {
                        m0 = Q6_Vsf_vmax_VsfVsf(m0, Q6_V_vand_VV(row_src[kt + 0U], abs_mask));
                        m1 = Q6_Vsf_vmax_VsfVsf(m1, Q6_V_vand_VV(row_src[kt + 1U], abs_mask));
                    }
                    if (kt < kt_cnt) m0 = Q6_Vsf_vmax_VsfVsf(m0, Q6_V_vand_VV(row_src[kt], abs_mask));
                    const float amax = hmax_f32_vec(Q6_Vsf_vmax_VsfVsf(m0, m1));
                    const float sc = amax / 127.0f;
                    const HVX_Vector vinv = splat_f32((sc > 0.0f) ? (1.0f / sc) : 0.0f);
                    p->bits_a_scale[r0 + i] = p->row_scale ? (sc * p->row_scale[r0 + i]) : sc;
                    pf_quant_pack_row_sm(row_src, dst_base, kt_cnt, vinv, i * 8U);
                }
            }
        }
        return;
    }

    const HVX_Vector sign_bit = Q6_V_vsplat_R((int32_t)0x80000000U);
    const HVX_Vector half = splat_f32(0.5f);
    const HVX_Vector c_128 = Q6_V_vsplat_R(128);
    const HVX_Vector c_1   = Q6_V_vsplat_R(1);
    const HVX_Vector c_255 = Q6_V_vsplat_R(255);

    for (uint32_t q = tid; q < n_quads; q += p->n_workers) {
        const uint32_t r0 = q << 2;
        const uint32_t mt64 = r0 >> 6;
        const uint32_t quad = (r0 & 63U) >> 2;
        HVX_Vector *dst_base = (HVX_Vector *)(p->a_out + (size_t)mt64 * kt_cnt * 2048U) + quad;

        if (r0 >= M) {
            const HVX_Vector z = Q6_V_vzero();
            for (uint32_t kt = 0U; kt < kt_cnt; ++kt) dst_base[(size_t)kt * TILE_VECS] = z;
            continue;
        }
        const uint32_t live = (M - r0 < 4U) ? (M - r0) : 4U;

        /* Pass 1: per-row amax across K (after optional FWHT-128). */
        HVX_Vector amax_v[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
        if (do_fwht) {
            const uint32_t nb = K >> 7;
            for (uint32_t b = 0U; b < nb; ++b) {
                HVX_Vector blk[4][4];
                #pragma unroll
                for (uint32_t sub = 0U; sub < 4U; ++sub)
                    pf_bits_load_quad_kt(p, r0, live, 4U * b + sub, src_kt_stride, k0_t, blk[sub]);
                for (uint32_t i = 0U; i < live; ++i) {
                    HVX_Vector v0 = blk[0][i], v1 = blk[1][i], v2 = blk[2][i], v3 = blk[3][i];
                    fwht128_rand_4vec(&v0, &v1, &v2, &v3, b);
                    const HVX_Vector m01 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(v0, abs_mask), Q6_V_vand_VV(v1, abs_mask));
                    const HVX_Vector m23 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(v2, abs_mask), Q6_V_vand_VV(v3, abs_mask));
                    amax_v[i] = Q6_Vsf_vmax_VsfVsf(amax_v[i], Q6_Vsf_vmax_VsfVsf(m01, m23));
                }
            }
        } else {
            for (uint32_t kt = 0U; kt < kt_cnt; ++kt) {
                HVX_Vector v[4];
                pf_bits_load_quad_kt(p, r0, live, kt, src_kt_stride, k0_t, v);
                for (uint32_t i = 0U; i < live; ++i)
                    amax_v[i] = Q6_Vsf_vmax_VsfVsf(amax_v[i], Q6_V_vand_VV(v[i], abs_mask));
            }
        }

        HVX_Vector vinv[4];
        for (uint32_t i = 0U; i < live; ++i) {
            const float amax = hmax_f32_vec(amax_v[i]);
            const float sc = amax / 127.0f;
            vinv[i] = splat_f32((sc > 0.0f) ? (1.0f / sc) : 0.0f);
            p->bits_a_scale[r0 + i] = p->row_scale ? (sc * p->row_scale[r0 + i]) : sc;
        }
        for (uint32_t i = live; i < 4U; ++i) vinv[i] = Q6_V_vzero();

        /* Pass 2: quantize to U8 [1..255] (pad rows 0) and pack spatial-major row-quad vectors. */
        if (do_fwht) {
            const uint32_t nb = K >> 7;
            for (uint32_t b = 0U; b < nb; ++b) {
                HVX_Vector blk[4][4];
                #pragma unroll
                for (uint32_t sub = 0U; sub < 4U; ++sub)
                    pf_bits_load_quad_kt(p, r0, live, 4U * b + sub, src_kt_stride, k0_t, blk[sub]);
                HVX_Vector qv[4][4];
                for (uint32_t i = 0U; i < live; ++i) {
                    HVX_Vector v0 = blk[0][i], v1 = blk[1][i], v2 = blk[2][i], v3 = blk[3][i];
                    fwht128_rand_4vec(&v0, &v1, &v2, &v3, b);
                    qv[0][i] = pf_bits_quant_u8_vec(v0, vinv[i], half, sign_bit, c_128, c_1, c_255);
                    qv[1][i] = pf_bits_quant_u8_vec(v1, vinv[i], half, sign_bit, c_128, c_1, c_255);
                    qv[2][i] = pf_bits_quant_u8_vec(v2, vinv[i], half, sign_bit, c_128, c_1, c_255);
                    qv[3][i] = pf_bits_quant_u8_vec(v3, vinv[i], half, sign_bit, c_128, c_1, c_255);
                }
                for (uint32_t i = live; i < 4U; ++i) {
                    qv[0][i] = qv[1][i] = qv[2][i] = qv[3][i] = Q6_V_vzero();
                }
                #pragma unroll
                for (uint32_t sub = 0U; sub < 4U; ++sub) {
                    const HVX_Vector p01 = Q6_V_vor_VV(qv[sub][0], Q6_Vw_vasl_VwR(qv[sub][1], 8));
                    const HVX_Vector p23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(qv[sub][2], 16), Q6_Vw_vasl_VwR(qv[sub][3], 24));
                    dst_base[(size_t)(4U * b + sub) * TILE_VECS] = Q6_V_vor_VV(p01, p23);
                }
            }
        } else {
            for (uint32_t kt = 0U; kt < kt_cnt; ++kt) {
                HVX_Vector v[4], qv[4];
                pf_bits_load_quad_kt(p, r0, live, kt, src_kt_stride, k0_t, v);
                for (uint32_t i = 0U; i < live; ++i)
                    qv[i] = pf_bits_quant_u8_vec(v[i], vinv[i], half, sign_bit, c_128, c_1, c_255);
                for (uint32_t i = live; i < 4U; ++i)
                    qv[i] = Q6_V_vzero();
                const HVX_Vector p01 = Q6_V_vor_VV(qv[0], Q6_Vw_vasl_VwR(qv[1], 8));
                const HVX_Vector p23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(qv[2], 16), Q6_Vw_vasl_VwR(qv[3], 24));
                dst_base[(size_t)kt * TILE_VECS] = Q6_V_vor_VV(p01, p23);
            }
        }
    }
}

/* Epilogue helper for one row quad r..r+3 of 32-col sub-tile c (N2X 2-plane or SC 3-plane). */
static inline __attribute__((always_inline))
void pf_bits_store_quad(const hex2_hvx_pool_t *p, uint32_t c, uint32_t r, uint32_t M,
                        HVX_Vector y0, HVX_Vector y1, HVX_Vector y2, HVX_Vector y3,
                        HVX_Vector vbias, HVX_Vector vhalf) {
    if (p->bits_out_fp16) {
        const uint32_t NT = p->dst_stride >> 5;
        const uint32_t nt_abs = (p->row0 >> 5) + c;
        const uint32_t mt32 = r >> 5;
        const uint32_t pv0 = (r & 31U) >> 1;
        HVX_Vector *out = (HVX_Vector *)p->bits_dst_fp16 + ((size_t)mt32 * NT + nt_abs) * TILE_VECS + pv0;
        if (r >= M) {
            out[0] = Q6_V_vzero();
            out[1] = Q6_V_vzero();
            return;
        }
        const uint32_t live = M - r;
        if (live < 2U) y1 = Q6_V_vzero();
        if (live < 3U) y2 = Q6_V_vzero();
        if (live < 4U) y3 = Q6_V_vzero();
        out[0] = Q6_Vhf_vcvt_VsfVsf(y0, y1);
        out[1] = Q6_Vhf_vcvt_VsfVsf(y2, y3);
        return;
    }
    if (r >= M) return;
    const uint32_t live = (M - r < 4U) ? (M - r) : 4U;
    HVX_Vector yv[4] = { y0, y1, y2, y3 };
    const uint32_t col0 = p->row0 + 32U * c;
    for (uint32_t i = 0U; i < live; ++i) {
        HVX_Vector y = yv[i];
        if (p->bias) y = VADD(y, vbias);
        if (p->half_res) y = VMPY(y, vhalf);
        HVX_Vector *out = (HVX_Vector *)(p->dst + (size_t)(r + i) * p->dst_stride + col0);
        *out = p->accumulate ? VADD(*out, y) : y;
    }
}

/* Zero-spill FP32 epilogue helpers for worker_pf_bits_out: pre-folds half_res into wsc & vbias,
 * fuses bias + accumulate in Q6_Vqf32 (SLOT0123, single Q2SF), and unrolls full 4-row quads with
 * zero stack spills (eliminating the yv[4] stack array and per-row runtime branches). */
static __attribute__((noinline))
void pf_bits_out_n2x_sh_f32(const HVX_Vector *__restrict digits, const uint32_t *__restrict as_u32,
                            HVX_Vector *__restrict dst_col, uint32_t stride_v, uint32_t M,
                            uint32_t n32_cnt, uint32_t c, uint32_t q0, uint32_t q1,
                            HVX_Vector wsc_sh, HVX_Vector zp_hi_16, HVX_Vector bias_f,
                            HVX_Vector vbias, uint32_t has_bias, uint32_t accum) {
    for (uint32_t q = q0; q < q1; ++q) {
        const uint32_t r = q << 2;
        if (r >= M) break;
        const uint32_t tile = (r >> 6) * n32_cnt + c;
        const HVX_Vector *dp = digits + (size_t)tile * 32U + ((r & 63U) >> 2);
        const HVX_VectorPair raw16 = Q6_W_vshuff_VVR(dp[16], dp[0], -1);
        const HVX_VectorPair d01 = Q6_Ww_vunpack_Vh(Q6_Vh_vsub_VhVh(Q6_V_lo_W(raw16), zp_hi_16));
        const HVX_VectorPair d23 = Q6_Ww_vunpack_Vh(Q6_Vh_vsub_VhVh(Q6_V_hi_W(raw16), zp_hi_16));
        if (r + 4U <= M) {
            HVX_Vector *o0 = dst_col + (size_t)r * stride_v;
            HVX_Vector *o1 = o0 + stride_v;
            HVX_Vector *o2 = o1 + stride_v;
            HVX_Vector *o3 = o2 + stride_v;
            HVX_Vector p0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(d01)), bias_f),
                                                     Q6_Vqf32_vmpy_VsfRsf(wsc_sh, (int32_t)as_u32[r + 0U]));
            HVX_Vector p1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(d01)), bias_f),
                                                     Q6_Vqf32_vmpy_VsfRsf(wsc_sh, (int32_t)as_u32[r + 1U]));
            HVX_Vector p2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(d23)), bias_f),
                                                     Q6_Vqf32_vmpy_VsfRsf(wsc_sh, (int32_t)as_u32[r + 2U]));
            HVX_Vector p3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(d23)), bias_f),
                                                     Q6_Vqf32_vmpy_VsfRsf(wsc_sh, (int32_t)as_u32[r + 3U]));
            if (has_bias) {
                p0 = Q6_Vqf32_vadd_Vqf32Vsf(p0, vbias);
                p1 = Q6_Vqf32_vadd_Vqf32Vsf(p1, vbias);
                p2 = Q6_Vqf32_vadd_Vqf32Vsf(p2, vbias);
                p3 = Q6_Vqf32_vadd_Vqf32Vsf(p3, vbias);
            }
            if (accum) {
                p0 = Q6_Vqf32_vadd_Vqf32Vsf(p0, *o0);
                p1 = Q6_Vqf32_vadd_Vqf32Vsf(p1, *o1);
                p2 = Q6_Vqf32_vadd_Vqf32Vsf(p2, *o2);
                p3 = Q6_Vqf32_vadd_Vqf32Vsf(p3, *o3);
            }
            *o0 = Q2SF(p0); *o1 = Q2SF(p1); *o2 = Q2SF(p2); *o3 = Q2SF(p3);
        } else {
            const uint32_t live = M - r;
            const HVX_Vector dv[3] = { Q6_V_lo_W(d01), Q6_V_hi_W(d01), Q6_V_lo_W(d23) };
            for (uint32_t i = 0U; i < live; ++i) {
                HVX_Vector *oi = dst_col + (size_t)(r + i) * stride_v;
                HVX_Vector pi = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(dv[i]), bias_f),
                                                         Q6_Vqf32_vmpy_VsfRsf(wsc_sh, (int32_t)as_u32[r + i]));
                if (has_bias) pi = Q6_Vqf32_vadd_Vqf32Vsf(pi, vbias);
                if (accum) pi = Q6_Vqf32_vadd_Vqf32Vsf(pi, *oi);
                *oi = Q2SF(pi);
            }
        }
    }
}

static __attribute__((noinline))
void pf_bits_out_sc_f32(const HVX_Vector *__restrict digits, const uint32_t *__restrict as_u32,
                        HVX_Vector *__restrict dst_col, uint32_t stride_v, uint32_t M,
                        uint32_t n32_cnt, uint32_t c, uint32_t q0, uint32_t q1,
                        HVX_Vector wsc_qf, HVX_Vector corr, HVX_Vector vbias,
                        uint32_t has_bias, uint32_t accum) {
    const HVX_Vector zero = Q6_V_vzero();
    for (uint32_t q = q0; q < q1; ++q) {
        const uint32_t r = q << 2;
        if (r >= M) break;
        const uint32_t tile = (r >> 6) * n32_cnt + c;
        const HVX_Vector *dp = digits + (size_t)tile * 48U + ((r & 63U) >> 2);
        const HVX_Vector msb = dp[32];
        const HVX_Vector sign = Q6_V_vand_QR(Q6_Q_vcmp_gt_VbVb(zero, msb), -1);
        const HVX_VectorPair lo = Q6_W_vshuff_VVR(dp[16], dp[0], -1);
        const HVX_VectorPair hi = Q6_W_vshuff_VVR(sign, msb, -1);
        const HVX_VectorPair d01 = Q6_W_vshuff_VVR(Q6_V_lo_W(hi), Q6_V_lo_W(lo), -2);
        const HVX_VectorPair d23 = Q6_W_vshuff_VVR(Q6_V_hi_W(hi), Q6_V_hi_W(lo), -2);
        if (r + 4U <= M) {
            HVX_Vector *o0 = dst_col + (size_t)r * stride_v;
            HVX_Vector *o1 = o0 + stride_v;
            HVX_Vector *o2 = o1 + stride_v;
            HVX_Vector *o3 = o2 + stride_v;
            HVX_Vector p0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(d01), corr)), (int32_t)as_u32[r + 0U]), wsc_qf);
            HVX_Vector p1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(d01), corr)), (int32_t)as_u32[r + 1U]), wsc_qf);
            HVX_Vector p2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(d23), corr)), (int32_t)as_u32[r + 2U]), wsc_qf);
            HVX_Vector p3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(d23), corr)), (int32_t)as_u32[r + 3U]), wsc_qf);
            if (has_bias) {
                p0 = Q6_Vqf32_vadd_Vqf32Vsf(p0, vbias);
                p1 = Q6_Vqf32_vadd_Vqf32Vsf(p1, vbias);
                p2 = Q6_Vqf32_vadd_Vqf32Vsf(p2, vbias);
                p3 = Q6_Vqf32_vadd_Vqf32Vsf(p3, vbias);
            }
            if (accum) {
                p0 = Q6_Vqf32_vadd_Vqf32Vsf(p0, *o0);
                p1 = Q6_Vqf32_vadd_Vqf32Vsf(p1, *o1);
                p2 = Q6_Vqf32_vadd_Vqf32Vsf(p2, *o2);
                p3 = Q6_Vqf32_vadd_Vqf32Vsf(p3, *o3);
            }
            *o0 = Q2SF(p0); *o1 = Q2SF(p1); *o2 = Q2SF(p2); *o3 = Q2SF(p3);
        } else {
            const uint32_t live = M - r;
            const HVX_Vector dv[3] = { Q6_V_lo_W(d01), Q6_V_hi_W(d01), Q6_V_lo_W(d23) };
            for (uint32_t i = 0U; i < live; ++i) {
                HVX_Vector *oi = dst_col + (size_t)(r + i) * stride_v;
                HVX_Vector pi = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(dv[i], corr)), (int32_t)as_u32[r + i]), wsc_qf);
                if (has_bias) pi = Q6_Vqf32_vadd_Vqf32Vsf(pi, vbias);
                if (accum) pi = Q6_Vqf32_vadd_Vqf32Vsf(pi, *oi);
                *oi = Q2SF(pi);
            }
        }
    }
}

/* Native HMX epilogue: converts N2X 2-plane U8 or SC 3-plane signed 24-bit digits to FP32 slot
 * (with optional bias/half_res/accumulate) or FP16 HMX tiles (pf_g / pf_u for SWIGLU). */
static void worker_pf_bits_out(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t M = p->M, K = p->K;
    const uint32_t is_n2x = (p->fmt == HEX2_W4_HMX_N2X);
    const uint32_t n32_cnt = p->ntiles * 2U;
    const uint32_t meta_off = is_n2x ? (32U * K) : (16U * K);
    const uint32_t plane_vecs = is_n2x ? 32U : 48U;
    const uint32_t shift = is_n2x ? p->bits_shift : 0U;
    const uint32_t round_shift = is_n2x ? p->bits_round_shift : 0U;
    const uint32_t m_rows = p->bits_out_fp16 ? ((M + 31U) & ~31U) : M;
    const uint32_t row_quads = (m_rows + 3U) >> 2;
    const uint32_t has_bias = (!p->bits_out_fp16 && p->bias) ? 1U : 0U;
    const uint32_t half_res = (!p->bits_out_fp16 && p->half_res) ? 1U : 0U;
    const uint32_t accum = (!p->bits_out_fp16 && p->accumulate) ? 1U : 0U;
    const uint32_t stride_v = p->dst_stride >> 5;

    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector vhalf = splat_f32(0.5f);
    const float scale_pow = (float)(1U << shift) * (half_res ? 0.5f : 1.0f);
    const HVX_Vector v_pow = splat_f32(scale_pow);
    const HVX_Vector v_inv_pow = splat_f32(1.0f / (float)(1U << shift));
    const HVX_Vector shift_mask = Q6_V_vsplat_R((int32_t)((shift ? (1U << shift) : 1U) - 1U));
    const HVX_Vector rbias_v = splat_f32((shift && round_shift) ? (0.5f * (float)((1U << shift) - 1U)) : 0.0f);
    const uint32_t *as_u32 = (const uint32_t *)p->bits_a_scale;
    const HVX_Vector *digits = (const HVX_Vector *)p->c_in;

    const uint32_t col_par = (n32_cnt >= p->n_workers) && (n32_cnt >= 32U || n32_cnt % p->n_workers == 0U);
    const uint32_t total = col_par ? n32_cnt : (n32_cnt * row_quads);

    for (uint32_t it = tid; it < total; it += p->n_workers) {
        const uint32_t c  = col_par ? it : (it / row_quads);
        const uint32_t q0 = col_par ? 0U : (it - c * row_quads);
        const uint32_t q1 = col_par ? row_quads : (q0 + 1U);

        const uint32_t ti = c >> 1, half = c & 1U;
        const uint8_t *bt = p->tiles + (size_t)ti * p->tile_bytes;
        const HVX_VectorPair ws_pair = hf_to_sf(*(const HVX_Vector *)(bt + meta_off));
        const HVX_Vector wsc = half ? Q6_V_hi_W(ws_pair) : Q6_V_lo_W(ws_pair);
        const HVX_Vector wsum = *(const HVX_Vector *)(bt + meta_off + 128U + (size_t)half * 128U);
        const HVX_Vector vbias_raw = has_bias ? *(const HVX_Vector *)(p->bias + p->row0 + 32U * c) : zero;
        const HVX_Vector vbias = (has_bias && half_res) ? Q2SF(QMPY(vbias_raw, vhalf)) : vbias_raw;

        if (!p->bits_out_fp16 && is_n2x && shift) {
            const HVX_Vector wsc_sh = Q2SF(QMPY(wsc, v_pow));
            const HVX_Vector zp_v = Q6_Vw_vasl_VwR(wsum, 7);
            const HVX_Vector zp_hi = Q6_Vw_vasr_VwR(zp_v, (int32_t)shift);
            const HVX_Vector zp_hi_16 = Q6_Vh_vpacke_VwVw(zp_hi, zp_hi);
            const HVX_Vector zp_lo_f = Q6_Vsf_equals_Vw(Q6_V_vand_VV(zp_v, shift_mask));
            const HVX_Vector bias_f = Q2SF(QMPY(Q2SF(Q6_Vqf32_vsub_VsfVsf(rbias_v, zp_lo_f)), v_inv_pow));
            HVX_Vector *dst_col = (HVX_Vector *)(p->dst + p->row0 + 32U * c);
            pf_bits_out_n2x_sh_f32(digits, as_u32, dst_col, stride_v, M, n32_cnt, c, q0, q1,
                                   wsc_sh, zp_hi_16, bias_f, vbias, has_bias, accum);
            continue;
        }
        if (!p->bits_out_fp16 && !is_n2x) {
            const HVX_Vector wsc_eff = half_res ? Q2SF(QMPY(wsc, vhalf)) : wsc;
            const HVX_Vector wsc_qf = Q6_Vqf32_vadd_VsfVsf(wsc_eff, zero);
            const HVX_Vector corr = Q6_Vw_vasl_VwR(wsum, 7);
            HVX_Vector *dst_col = (HVX_Vector *)(p->dst + p->row0 + 32U * c);
            pf_bits_out_sc_f32(digits, as_u32, dst_col, stride_v, M, n32_cnt, c, q0, q1,
                               wsc_qf, corr, vbias, has_bias, accum);
            continue;
        }

        if (is_n2x) {
            const HVX_Vector wsc_sh = shift ? Q2SF(QMPY(wsc, splat_f32((float)(1U << shift)))) : wsc;
            const HVX_Vector wsc_qf = Q6_Vqf32_vadd_VsfVsf(wsc, zero);
            const HVX_Vector zp_v = Q6_Vw_vasl_VwR(wsum, 7);
            const HVX_Vector zp_hi = shift ? Q6_Vw_vasr_VwR(zp_v, (int32_t)shift) : zp_v;
            const HVX_Vector zp_hi_16 = Q6_Vh_vpacke_VwVw(zp_hi, zp_hi);
            const HVX_Vector zp_lo_f = Q6_Vsf_equals_Vw(Q6_V_vand_VV(zp_v, shift_mask));
            const HVX_Vector bias_f = Q2SF(QMPY(Q2SF(Q6_Vqf32_vsub_VsfVsf(rbias_v, zp_lo_f)), v_inv_pow));

            for (uint32_t q = q0; q < q1; ++q) {
                const uint32_t r = q << 2;
                if (r >= M) {
                    pf_bits_store_quad(p, c, r, M, zero, zero, zero, zero, vbias_raw, vhalf);
                    continue;
                }
                const uint32_t tile = (r >> 6) * n32_cnt + c;
                const HVX_Vector *dp = digits + (size_t)tile * plane_vecs + ((r & 63U) >> 2);
                const HVX_VectorPair raw16 = Q6_W_vshuff_VVR(dp[16], dp[0], -1);
                const HVX_VectorPair d01 = Q6_Ww_vunpack_Vh(Q6_Vh_vsub_VhVh(Q6_V_lo_W(raw16), zp_hi_16));
                const HVX_VectorPair d23 = Q6_Ww_vunpack_Vh(Q6_Vh_vsub_VhVh(Q6_V_hi_W(raw16), zp_hi_16));
                const uint32_t a0 = as_u32[r + 0U];
                const uint32_t a1 = (r + 1U < M) ? as_u32[r + 1U] : 0U;
                const uint32_t a2 = (r + 2U < M) ? as_u32[r + 2U] : 0U;
                const uint32_t a3 = (r + 3U < M) ? as_u32[r + 3U] : 0U;
                HVX_Vector y0, y1, y2, y3;
                if (shift) {
                    const HVX_Vector qv0 = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(d01)), bias_f);
                    const HVX_Vector qv1 = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(d01)), bias_f);
                    const HVX_Vector qv2 = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(d23)), bias_f);
                    const HVX_Vector qv3 = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(d23)), bias_f);
                    y0 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(qv0, Q6_Vqf32_vmpy_VsfRsf(wsc_sh, (int32_t)a0)));
                    y1 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(qv1, Q6_Vqf32_vmpy_VsfRsf(wsc_sh, (int32_t)a1)));
                    y2 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(qv2, Q6_Vqf32_vmpy_VsfRsf(wsc_sh, (int32_t)a2)));
                    y3 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(qv3, Q6_Vqf32_vmpy_VsfRsf(wsc_sh, (int32_t)a3)));
                } else {
                    y0 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(d01)), (int32_t)a0), wsc_qf));
                    y1 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(d01)), (int32_t)a1), wsc_qf));
                    y2 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(d23)), (int32_t)a2), wsc_qf));
                    y3 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(d23)), (int32_t)a3), wsc_qf));
                }
                pf_bits_store_quad(p, c, r, M, y0, y1, y2, y3, vbias_raw, vhalf);
            }
        } else {
            /* weight.sc / weight.c 3-plane signed 24-bit exact symmetric epilogue (shift == 0, FP16 out). */
            const HVX_Vector wsc_qf = Q6_Vqf32_vadd_VsfVsf(wsc, zero);
            const HVX_Vector corr = Q6_Vw_vasl_VwR(wsum, 7);
            for (uint32_t q = q0; q < q1; ++q) {
                const uint32_t r = q << 2;
                if (r >= M) {
                    pf_bits_store_quad(p, c, r, M, zero, zero, zero, zero, vbias_raw, vhalf);
                    continue;
                }
                const uint32_t tile = (r >> 6) * n32_cnt + c;
                const HVX_Vector *dp = digits + (size_t)tile * plane_vecs + ((r & 63U) >> 2);
                const HVX_Vector msb = dp[32];
                const HVX_Vector sign = Q6_V_vand_QR(Q6_Q_vcmp_gt_VbVb(zero, msb), -1);
                const HVX_VectorPair lo = Q6_W_vshuff_VVR(dp[16], dp[0], -1);
                const HVX_VectorPair hi = Q6_W_vshuff_VVR(sign, msb, -1);
                const HVX_VectorPair d01 = Q6_W_vshuff_VVR(Q6_V_lo_W(hi), Q6_V_lo_W(lo), -2);
                const HVX_VectorPair d23 = Q6_W_vshuff_VVR(Q6_V_hi_W(hi), Q6_V_hi_W(lo), -2);
                const uint32_t a0 = as_u32[r + 0U];
                const uint32_t a1 = (r + 1U < M) ? as_u32[r + 1U] : 0U;
                const uint32_t a2 = (r + 2U < M) ? as_u32[r + 2U] : 0U;
                const uint32_t a3 = (r + 3U < M) ? as_u32[r + 3U] : 0U;
                const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(d01), corr)), (int32_t)a0);
                const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(d01), corr)), (int32_t)a1);
                const HVX_Vector p2 = Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(d23), corr)), (int32_t)a2);
                const HVX_Vector p3 = Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(d23), corr)), (int32_t)a3);
                const HVX_Vector y0 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, wsc_qf));
                const HVX_Vector y1 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, wsc_qf));
                const HVX_Vector y2 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(p2, wsc_qf));
                const HVX_Vector y3 = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(p3, wsc_qf));
                pf_bits_store_quad(p, c, r, M, y0, y1, y2, y3, vbias_raw, vhalf);
            }
        }
    }
}

/* ---------------------------------------------------------------- pool */

typedef struct {
    hex2_hvx_pool_t *pool;
    uint32_t tid;
} worker_arg_t;

static char g_worker_stacks[HEX2_HVX_MAX_WORKERS][40960] __attribute__((aligned(128)));
static worker_arg_t g_worker_args[HEX2_HVX_MAX_WORKERS];

static void hvx_worker_entry(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    hex2_hvx_pool_t *p = wa->pool;
    const uint32_t tid = wa->tid;
    uint32_t my_epoch = 0U;
    uint32_t local_sense = 0U;

    qurt_hvx_lock(QURT_HVX_MODE_128B);
    for (;;) {
        /* Spin (~200 us) then futex sleep: no syscalls while a step is running */
        uint32_t cur = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE);
        if (cur == my_epoch) {
            for (int sp = 0; sp < 40000; ++sp) {
                cur = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE);
                if (cur != my_epoch) break;
                __asm__ volatile("pause(#8)" ::: "memory");
            }
            if (cur == my_epoch) {
                __atomic_add_fetch(&p->sleeping_cnt, 1U, __ATOMIC_ACQ_REL);
                while ((cur = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE)) == my_epoch) {
                    qurt_futex_wait((void *)&p->epoch, (int)my_epoch);
                }
                __atomic_sub_fetch(&p->sleeping_cnt, 1U, __ATOMIC_ACQ_REL);
            }
        }
        my_epoch = cur;
        const uint32_t kind = p->kind;
        if (kind == HEX2_JOB_QUIT) break;

        switch (kind) {
            case HEX2_JOB_RMSNORM: worker_rmsnorm(p, tid, &local_sense); break;
            case HEX2_JOB_QUANT:   worker_quant(p, tid, &local_sense); break;
            case HEX2_JOB_GEMV:    worker_gemv(p, tid, &local_sense); break;
            case HEX2_JOB_SWIGLU:  worker_swiglu(p, tid); break;
            case HEX2_JOB_ATTN_PREP: attn_prep(p, tid); break;
            case HEX2_JOB_ATTN_TILE:
            case HEX2_JOB_ATTN:    worker_attn(p, tid, &local_sense); break;
            case HEX2_JOB_EXPORT:  worker_export(p, tid); break;
            case HEX2_JOB_ADD:     worker_add(p, tid); break;
            case HEX2_JOB_PF_NORM: worker_pf_norm(p, tid); break;
            case HEX2_JOB_PF_DEQ:  worker_pf_deq(p, tid); break;
            case HEX2_JOB_PF_OUT:  worker_pf_out(p, tid); break;
            case HEX2_JOB_PF_SWIGLU: worker_pf_swiglu(p, tid); break;
            case HEX2_JOB_PF_ATT_PREP: worker_pf_att_prep(p, tid, &local_sense); break;
            case HEX2_JOB_PF_ATT_KV: worker_pf_att_kv(p, tid); break;
            case HEX2_JOB_PF_ATT_ACCUM: worker_pf_att_accum(p, tid); break;
            case HEX2_JOB_PF_ATT_SOFTMAX: worker_pf_att_softmax(p, tid); break;
            case HEX2_JOB_LAYERNORM: worker_layernorm(p, tid, &local_sense); break;
            case HEX2_JOB_CONV_DW:   worker_conv_dw(p, tid); break;
            case HEX2_JOB_ROUTER_TOPK: worker_router_topk(p, tid, &local_sense); break;
            case HEX2_JOB_REL_POS_ATTN: worker_rel_pos_attn(p, tid); break;
            case HEX2_JOB_CROSS_KV_WRITE: worker_cross_kv_write(p, tid); break;
            case HEX2_JOB_PF_QUANT_U8_SM: worker_pf_quant_u8_sm(p, tid); break;
            case HEX2_JOB_PF_BITS_OUT: worker_pf_bits_out(p, tid); break;
            case HEX2_JOB_BIDIR_ATTN: worker_bidir_attn(p, tid, &local_sense); break;
            default: break;
        }

        if (__atomic_add_fetch(&p->done_cnt, 1U, __ATOMIC_ACQ_REL) == p->n_workers) {
            __atomic_store_n(&p->running, 0U, __ATOMIC_RELEASE);
        }
    }
    qurt_hvx_unlock();
    qurt_thread_exit(0);
}

int hex2_hvx_pool_init(hex2_hvx_pool_t *p) {
    memset(p, 0, sizeof(*p));
    /* QuRT encodes the number of 128-byte HVX units in bits 15:8. */
    const uint32_t units = ((uint32_t)qurt_hvx_get_units() >> 8) & 0xFFU;
    p->n_workers = units > HEX2_HVX_MAX_WORKERS ? HEX2_HVX_MAX_WORKERS : (units ? units : 1U);
    g_bar_arrived = 0U;
    g_bar_sense = 0U;
    for (uint32_t i = 0U; i < p->n_workers; ++i) {
        g_worker_args[i].pool = p;
        g_worker_args[i].tid = i;
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, "hex2_hvx");
        qurt_thread_attr_set_stack_addr(&attr, g_worker_stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, sizeof(g_worker_stacks[i]));
        qurt_thread_attr_set_priority(&attr, 96);
        qurt_thread_t tid = 0;
        if (qurt_thread_create(&tid, &attr, hvx_worker_entry, &g_worker_args[i]) != QURT_EOK) return -1;
        p->tids[i] = (uint32_t)tid;
        p->started = (int)(i + 1U);
    }
    return 0;
}

void hex2_hvx_pool_destroy(hex2_hvx_pool_t *p) {
    if (!p->started) return;
    p->kind = HEX2_JOB_QUIT;
    __atomic_add_fetch(&p->epoch, 1U, __ATOMIC_ACQ_REL);
    qurt_futex_wake((void *)&p->epoch, (int)p->n_workers);
    for (int i = 0; i < p->started; ++i) {
        int st = 0;
        qurt_thread_join((qurt_thread_t)p->tids[i], &st);
    }
    p->started = 0;
}

void hex2_hvx_pool_kick(hex2_hvx_pool_t *p, uint32_t kind) {
    p->kind = kind;
    __atomic_store_n(&p->done_cnt, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&p->running, 1U, __ATOMIC_RELEASE);
    __atomic_add_fetch(&p->epoch, 1U, __ATOMIC_ACQ_REL);
    if (__atomic_load_n(&p->sleeping_cnt, __ATOMIC_ACQUIRE) > 0U) {
        qurt_futex_wake((void *)&p->epoch, (int)p->n_workers);
    }
}
