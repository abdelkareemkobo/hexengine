/*
 * HexEngine v2 - persistent 8x HVX worker pool (-mhvx-length=128B).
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

/* Newton-Raphson reciprocal for positive normal inputs (SiLU and softmax sums). */
static inline HVX_Vector hvx_rcp(HVX_Vector d) {
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), d);
    const HVX_Vector two = splat_f32(2.0f);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, r)));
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

/* Sense-reversing barrier across the 8 workers */
static volatile uint32_t g_bar_arrived = 0U;
static volatile uint32_t g_bar_sense = 0U;

static inline void pool_barrier(uint32_t *local_sense) {
    uint32_t s = *local_sense ^ 1U;
    *local_sense = s;
    if (__atomic_add_fetch(&g_bar_arrived, 1U, __ATOMIC_ACQ_REL) == HEX2_HVX_WORKERS) {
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
    const HVX_Vector *vg = (const HVX_Vector *)p->gamma;
    for (uint32_t r = 0U; r < M; ++r) {
        const HVX_Vector *vx = (const HVX_Vector *)(p->src0 + (size_t)r * dim);
        HVX_Vector *vd       = (HVX_Vector *)(p->dst  + (size_t)r * dim);
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS) {
            HVX_Vector v = vx[i];
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(v, v));
        }
        p->partial_ss[tid] = hsum_f32_vec(acc);
        pool_barrier(sense);
        float ss = 0.0f;
        for (uint32_t w = 0U; w < HEX2_HVX_WORKERS; ++w) ss += p->partial_ss[w];
        HVX_Vector vinv = splat_f32(1.0f / sqrtf(ss / (float)dim + p->eps));
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS) {
            vd[i] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[i], vinv), vg[i]);
        }
        /* partial_ss is rewritten for the next row: everyone must have read it first */
        if (r + 1U < M) pool_barrier(sense);
    }
}

/* Exact 2-pass FP32 LayerNorm: y = (x - mean) / sqrt(var + eps) * gamma + beta.
 * Row-parallel (0 barriers) when M >= HEX2_HVX_WORKERS (encoder), vector-parallel otherwise (decoder M=1). */
static void worker_layernorm(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    const uint32_t M = p->M, dim = p->K;
    const uint32_t n_vecs = dim >> 5;
    const float inv_d = 1.0f / (float)dim;
    const HVX_Vector *vg = (const HVX_Vector *)p->gamma;
    const HVX_Vector *vb = (const HVX_Vector *)p->beta;
    if (M >= HEX2_HVX_WORKERS) {
        for (uint32_t r = tid; r < M; r += HEX2_HVX_WORKERS) {
            const HVX_Vector *vx = (const HVX_Vector *)(p->src0 + (size_t)r * dim);
            HVX_Vector *vd       = (HVX_Vector *)(p->dst  + (size_t)r * dim);
            HVX_Vector sum_v = Q6_V_vzero();
            for (uint32_t i = 0U; i < n_vecs; ++i) sum_v = Q6_Vsf_vadd_VsfVsf(sum_v, vx[i]);
            const HVX_Vector vmean = splat_f32(hsum_f32_vec(sum_v) * inv_d);
            HVX_Vector var_v = Q6_V_vzero();
            for (uint32_t i = 0U; i < n_vecs; ++i) {
                const HVX_Vector d = Q6_Vsf_vsub_VsfVsf(vx[i], vmean);
                var_v = Q6_Vsf_vadd_VsfVsf(var_v, Q6_Vsf_vmpy_VsfVsf(d, d));
            }
            const HVX_Vector vinv = splat_f32(1.0f / sqrtf(hsum_f32_vec(var_v) * inv_d + p->eps));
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
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS) acc = Q6_Vsf_vadd_VsfVsf(acc, vx[i]);
        p->partial_ss[tid] = hsum_f32_vec(acc);
        pool_barrier(sense);
        float sum = 0.0f;
        for (uint32_t w = 0U; w < HEX2_HVX_WORKERS; ++w) sum += p->partial_ss[w];
        const HVX_Vector vmean = splat_f32(sum * inv_d);
        pool_barrier(sense);
        HVX_Vector vacc = Q6_V_vzero();
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS) {
            const HVX_Vector d = Q6_Vsf_vsub_VsfVsf(vx[i], vmean);
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(d, d));
        }
        p->partial_ss[tid] = hsum_f32_vec(vacc);
        pool_barrier(sense);
        float ss = 0.0f;
        for (uint32_t w = 0U; w < HEX2_HVX_WORKERS; ++w) ss += p->partial_ss[w];
        const HVX_Vector vinv = splat_f32(1.0f / sqrtf(ss * inv_d + p->eps));
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS) {
            HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(vx[i], vmean), vinv), vg[i]);
            if (vb) y = Q6_Vsf_vadd_VsfVsf(y, vb[i]);
            vd[i] = y;
        }
        if (r + 1U < M) pool_barrier(sense);
    }
}

/* Symmetric int8 activations + per-16 sums. ablk = 32: one scale per 32 (llama.cpp Q8_0, legacy weights);
 * ablk = 256: one scale per 256 (llama.cpp Q8_K, K-quant weights), replicated into all 8 per-32 slots.
 * d = amax/127, q = roundf(x/d). */
static void worker_quant(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t K = p->K, M = p->M, st = p->act_stride;
    const uint32_t nv = (p->ablk == 256U) ? 8U : 4U;
    const uint32_t nb = K / (32U * nv);
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector sign_bit = Q6_V_vsplat_R((int32_t)0x80000000U);
    const HVX_Vector half = splat_f32(0.5f);
    for (uint32_t i = tid; i < M * nb; i += HEX2_HVX_WORKERS) {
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

/* ksplit == 1: one 32-row tile per item. ksplit > 1 (chunks of fewer tiles than workers, e.g. the large-K
 * ffn_down tiles of 8B models): item = (tile, superblock range), partial sums in p->part, then a reduction. */
static void worker_gemv(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    const uint32_t M = p->M, K = p->K, st = p->act_stride, fmt = p->fmt, ks = p->ksplit;
    if (ks <= 1U) {
        if (p->ntiles < HEX2_HVX_WORKERS && M >= HEX2_HVX_WORKERS) {
            const uint32_t total = p->ntiles * M;
            for (uint32_t it = tid; it < total; it += HEX2_HVX_WORKERS) {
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
        for (uint32_t ti = tid; ti < p->ntiles; ti += HEX2_HVX_WORKERS) {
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
    for (uint32_t i = tid; i < items; i += HEX2_HVX_WORKERS) {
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
    pool_barrier(sense);
    for (uint32_t ti = tid; ti < p->ntiles; ti += HEX2_HVX_WORKERS) {
        const uint32_t row = p->row0 + HEX2_TILE_ROWS * ti;
        for (uint32_t m = 0U; m < M; ++m) {
            const HVX_Vector *pt = (const HVX_Vector *)p->part + (size_t)(ti * ks) * M + m;
            HVX_Vector y = pt[0];
            for (uint32_t kp = 1U; kp < ks; ++kp) y = VADD(y, pt[(size_t)kp * M]);
            gemv_store(p, m, row, y);
        }
    }
}

static void worker_swiglu(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t mode = p->swiglu_mode;
    const HVX_Vector *vg = (const HVX_Vector *)p->src0;
    HVX_Vector *vd       = (HVX_Vector *)p->dst;
    if (mode == HEX2_SWIGLU_SILU) {
        const uint32_t n_vecs = (p->M * p->N) >> 5;
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS) vd[i] = hvx_silu(vg[i]);
        return;
    }
    if (mode == HEX2_SWIGLU_RELU) {
        const uint32_t n_vecs = (p->M * p->N) >> 5;
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS) vd[i] = hvx_relu(vg[i]);
        return;
    }
    if (mode == HEX2_SWIGLU_GLU) {
        const uint32_t nv = p->N >> 5;
        const uint32_t total = p->M * nv;
        for (uint32_t it = tid; it < total; it += HEX2_HVX_WORKERS) {
            const uint32_t r = it / nv, v = it - r * nv;
            const HVX_Vector *row = (const HVX_Vector *)(p->src0 + (size_t)r * (2U * p->N));
            HVX_Vector *out = (HVX_Vector *)(p->dst + (size_t)r * p->N);
            out[v] = VMPY(row[v], hvx_sigmoid(row[v + nv]));
        }
        return;
    }
    const uint32_t n_vecs = (p->M * p->N) >> 5;
    const HVX_Vector *vu = (const HVX_Vector *)p->src1;
    if (p->act == HEX2_ACT_GEGLU) {
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS)
            vd[i] = Q6_Vsf_vmpy_VsfVsf(hvx_gelu(vg[i]), vu[i]);
    } else if (p->act == HEX2_ACT_RELU) {
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS)
            vd[i] = Q6_Vsf_vmpy_VsfVsf(hvx_relu(vg[i]), vu[i]);
    } else {
        for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS)
            vd[i] = Q6_Vsf_vmpy_VsfVsf(hvx_silu(vg[i]), vu[i]);
    }
}

/* 1D depthwise conv over [T x D] with compile-time folded BN weights w[K x D] and b[D], optional SiLU. */
static void worker_conv_dw(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t T = p->M, D = p->N, nv = D >> 5, ck = p->K, pad = ck >> 1;
    const uint32_t do_silu = p->act & HEX2_CONV_SILU;
    const HVX_Vector *vw = (const HVX_Vector *)p->gamma;
    const HVX_Vector *vb = (const HVX_Vector *)p->bias;
    const HVX_Vector *vx = (const HVX_Vector *)p->src0;
    HVX_Vector *vo = (HVX_Vector *)p->dst;
    const uint32_t total = T * nv;
    for (uint32_t it = tid; it < total; it += HEX2_HVX_WORKERS) {
        const uint32_t t = it / nv, v = it - t * nv;
        HVX_Vector acc = vb ? vb[v] : Q6_V_vzero();
        for (uint32_t ki = 0U; ki < ck; ++ki) {
            const int32_t ti = (int32_t)t + (int32_t)ki - (int32_t)pad;
            if (ti >= 0 && (uint32_t)ti < T) {
                acc = VADD(acc, VMPY(vx[(size_t)ti * nv + v], vw[(size_t)ki * nv + v]));
            }
        }
        vo[(size_t)t * nv + v] = do_silu ? hvx_silu(acc) : acc;
    }
}

/* Broadcast a word with a lane permutation. Both scales and probabilities
 * stay on the vector path, avoiding a scalar VTCM load or extract per row. */
static inline HVX_Vector broadcast_word(HVX_Vector x, uint32_t byte) {
    static const uint32_t ctrl[32] __attribute__((aligned(128))) = {
        0x00000000, 0x04040404, 0x08080808, 0x0c0c0c0c, 0x10101010, 0x14141414, 0x18181818, 0x1c1c1c1c,
        0x20202020, 0x24242424, 0x28282828, 0x2c2c2c2c, 0x30303030, 0x34343434, 0x38383838, 0x3c3c3c3c,
        0x40404040, 0x44444444, 0x48484848, 0x4c4c4c4c, 0x50505050, 0x54545454, 0x58585858, 0x5c5c5c5c,
        0x60606060, 0x64646464, 0x68686868, 0x6c6c6c6c, 0x70707070, 0x74747474, 0x78787878, 0x7c7c7c7c,
    };
    return Q6_V_vdelta_VV(Q6_V_vror_VR(x, byte & 127U), *(const HVX_Vector *)ctrl);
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
    for (uint32_t it = tid; it < total; it += HEX2_HVX_WORKERS) {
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
    for (uint32_t it = tid; it < total; it += HEX2_HVX_WORKERS) {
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
    pool_barrier(sense);

    const uint32_t flags = p->router_flags;
    const uint32_t is_sigmoid = (flags & HEX2_RTR_SIGMOID) != 0U;
    const uint32_t do_renorm = (flags & HEX2_RTR_RENORM) != 0U;
    const uint32_t topk_first = (flags & HEX2_RTR_TOPK_FIRST) != 0U;
    uint32_t k_exp = p->router_topk;
    if (k_exp > HEX2_MOE_MAX_TOPK) k_exp = HEX2_MOE_MAX_TOPK;
    if (k_exp > E) k_exp = E;
    const float rscale = p->router_scale;

    for (uint32_t m = tid; m < M; m += HEX2_HVX_WORKERS) {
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
    for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS) {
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
    for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS)
        for (uint32_t l = 0U; l < 128U; l += 32U) __asm__ volatile("dcinva(%0)" :: "r"((const uint8_t *)&vs[i] + l) : "memory");
    for (uint32_t i = tid; i < n_vecs; i += HEX2_HVX_WORKERS) vd[i] = Q6_Vsf_vadd_VsfVsf(vd[i], vs[i]);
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

/* Quantize M encoder cross-KV rows [M x kv_dim] into VTCM kv staging buffer (Q8_0 or Q4_0). */
static void worker_cross_kv_write(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t hd = p->hd, n_kv = p->n_kv, nv = hd >> 5, kv_dim = n_kv * hd;
    if (p->kv_fmt == HEX2_KV_Q4_0) {
        if ((kv_dim & 255U) == 0U) {
            const uint32_t n_lines = kv_dim >> 8;
            const uint32_t hpl = 256U / hd;
            for (uint32_t it = tid; it < p->M * n_lines; it += HEX2_HVX_WORKERS) {
                const uint32_t r = it / n_lines, line = it - r * n_lines;
                const uint32_t pos = p->append + r;
                const uint32_t off = pos * kv_dim + line * 256U;
                const uint32_t s_off = off >> 5;
                HVX_Vector kb[4], vb[4];
                for (uint32_t j = 0U; j < hpl; ++j) {
                    const uint32_t kh = line * hpl + j;
                    const HVX_Vector *kk = (const HVX_Vector *)(p->k_buf + (size_t)r * kv_dim + kh * hd);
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
                        const HVX_Vector *kk = (const HVX_Vector *)(p->k_buf + (size_t)r * kv_dim + kh * hd);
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
    for (uint32_t it = tid; it < p->M * n_kv; it += HEX2_HVX_WORKERS) {
        const uint32_t r = it / n_kv, kh = it - r * n_kv;
        const uint32_t pos = p->append + r;
        const uint32_t off = pos * kv_dim + kh * hd;
        const HVX_Vector *kk = (const HVX_Vector *)(p->k_buf + (size_t)r * kv_dim + kh * hd);
        const HVX_Vector *vv = (const HVX_Vector *)(p->v_buf + (size_t)r * kv_dim + kh * hd);
        quant_kv(kk, p->kv.kq, p->kv.ks, off, nv);
        quant_kv(vv, p->kv.vq, p->kv.vs, off, nv);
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
            for (uint32_t it = tid; it < p->M * n_items; it += HEX2_HVX_WORKERS) {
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
                    const uint32_t pos = p->append + r;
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
            for (uint32_t it = tid; it < p->M * n_heads; it += HEX2_HVX_WORKERS) {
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
                    const uint32_t pos = p->append + r;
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
        const uint32_t pos = p->append + r;
        const HVX_Vector *C = (const HVX_Vector *)(p->rope_c + (size_t)r * hd);
        const HVX_Vector *S = (const HVX_Vector *)(p->rope_s + (size_t)r * hd);
        for (uint32_t h = tid; h < n_heads + n_kv; h += HEX2_HVX_WORKERS) {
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

/* Sum lanes pairwise across two vectors: [a0+a1, a2+a3, .., b0+b1, ..]. Applied as a 5-level tree over
 * 32 per-position product vectors it yields one vector of 32 position scores (lane i = position i). */
static inline HVX_Vector red2(HVX_Vector a, HVX_Vector b) {
    const HVX_VectorPair d = Q6_W_vdeal_VVR(b, a, -4);
    return VADD(Q6_V_lo_W(d), Q6_V_hi_W(d));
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
    const uint32_t len = p->non_causal ? p->kv_len : (p->pos0 + r + 1U), stride = p->n_kv * p->hd, head = r * p->n_heads + h0;
    const uint32_t start = p->tile_start, end = start + p->tile_rows;
    if (start >= len) return;
    const HVX_Vector scale = splat_f32(1.0f / sqrtf((float)p->hd));
    const HVX_Vector *src = (const HVX_Vector *)p->q_buf + head * NV;
    HVX_Vector *out = (HVX_Vector *)p->attn_out + head * NV;
    HVX_Vector q[4][4];
    #pragma unroll
    for (uint32_t g = 0; g < G; ++g)
        for (uint32_t v = 0; v < NV; ++v) q[g][v] = VMPY(src[g * NV + v], scale);
    for (uint32_t t0 = start; t0 < end && t0 < len; t0 += T_TILE) {
        const uint32_t rem = (end < len ? end : len) - t0, n = rem < T_TILE ? rem : T_TILE;
        const uint32_t base = (t0 - start) * stride + kh * p->hd;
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
            const float alpha = online_max(st, hmax_f32_vec(mx), !t0);
            HVX_Vector sum = Q6_V_vzero(), m = splat_f32(st[0]);
            for (uint32_t t = 0; t < n; t += 32) {
                HVX_Vector *s = &sc[t / 32U][g];
                *s = hvx_exp_neg(VSUB(*s, m));
                if (n - t < 32U) *s = Q6_V_vmux_QVV(Q6_Q_vsetq_R((n-t)*4U), *s, Q6_V_vzero());
                sum = VADD(sum, *s);
            }
            st[1] = (t0 ? st[1] * alpha : 0.0f) + hsum_f32_vec(sum);
            inv[g] = t0 + n == len ? 1.0f / st[1] : 1.0f;
            #pragma unroll
            for (uint32_t v = 0; v < NV; ++v)
                acc[g][v] = t0 ? VMPY(out[g * NV + v], splat_f32(alpha)) : Q6_V_vzero();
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
    for (uint32_t it = tid; it < p->M * per_tok; it += HEX2_HVX_WORKERS) {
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
        pool_barrier(sense);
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
    pool_barrier(sense);
    const uint32_t hd = p->hd, nv = hd >> 5, q_dim = p->n_heads * hd, M = p->M, mpad = (M + 31U) & ~31U;
    const uint32_t rep = p->n_heads / p->n_kv, mqt = rep * mpad / 32U, pairs = mpad / 2U;
    const HVX_Vector sc = splat_f32(1.0f / sqrtf((float)hd));
    for (uint32_t it = tid; it < p->n_heads * pairs; it += HEX2_HVX_WORKERS) {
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
    for (uint32_t it = tid; it < p->att_nb * lt; it += HEX2_HVX_WORKERS) {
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
    for (uint32_t it = tid; it < p->att_nb * mqt * 16U; it += HEX2_HVX_WORKERS) {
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
    for (uint32_t it = tid; it < p->att_nb * rep * rt * 16U; it += HEX2_HVX_WORKERS) {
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
    for (uint32_t pr = tid; pr < mpad / 2U; pr += HEX2_HVX_WORKERS) {
        const uint32_t r0 = 2U * pr, r1 = r0 + 1U;
        const HVX_Vector *x0 = (const HVX_Vector *)(p->src0 + (size_t)r0 * K);
        const HVX_Vector *x1 = (const HVX_Vector *)(p->src0 + (size_t)r1 * K);
        HVX_Vector inv0 = Q6_V_vzero(), inv1 = Q6_V_vzero();
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        for (uint32_t i = 0U; i < nv && r0 < M; ++i) a0 = VADD(a0, VMPY(x0[i], x0[i]));
        for (uint32_t i = 0U; i < nv && r1 < M; ++i) a1 = VADD(a1, VMPY(x1[i], x1[i]));
        if (r0 < M) inv0 = splat_f32(1.0f / sqrtf(hsum_f32_vec(a0) / (float)K + p->eps));
        if (r1 < M) inv1 = splat_f32(1.0f / sqrtf(hsum_f32_vec(a1) / (float)K + p->eps));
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
    const uint32_t i0 = items * tid / HEX2_HVX_WORKERS;
    const uint32_t i1 = items * (tid + 1U) / HEX2_HVX_WORKERS;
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
    for (uint32_t it = tid; it < MT * NT; it += HEX2_HVX_WORKERS) {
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

/* Item = row pair (vector p of every column tile of row tile mt). Overflow guard for the FP16 SwiGLU
 * output and the ffn_down output tiles: a pair whose bound max|g| * max|u| exceeds 4096 is scaled by
 * s = 2^-n and the next matmul's output rows are multiplied back by 1/s (a power of two adds no rounding).
 * (Largest |h| seen: ~790, Qwen2.5's massive-activation token; the guard rarely fires.) */
static void worker_pf_swiglu(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t mpad = (p->M + 31U) & ~31U, NT = p->N >> 5;
    const HVX_Vector abs_h = Q6_Vh_vsplat_R(0x7FFF);
    for (uint32_t pr = tid; pr < mpad / 2U; pr += HEX2_HVX_WORKERS) {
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
        const HVX_Vector vs = splat_f32(s);
        for (uint32_t nt = 0U; nt < NT; ++nt) {
            const HVX_VectorPair gf = Q6_Wsf_vcvt_Vhf(g[(size_t)nt * TILE_VECS]), uf = Q6_Wsf_vcvt_Vhf(u[(size_t)nt * TILE_VECS]);
            HVX_Vector h0 = VMPY(hvx_silu(Q6_V_lo_W(gf)), Q6_V_lo_W(uf));
            HVX_Vector h1 = VMPY(hvx_silu(Q6_V_hi_W(gf)), Q6_V_hi_W(uf));
            if (s != 1.0f) { h0 = VMPY(h0, vs); h1 = VMPY(h1, vs); }
            g[(size_t)nt * TILE_VECS] = Q6_Vhf_vcvt_VsfVsf(h0, h1);
        }
        p->row_scale[2U * pr] = 1.0f / s;
        p->row_scale[2U * pr + 1U] = 1.0f / s;
    }
}

/* ---------------------------------------------------------------- pool */

typedef struct {
    hex2_hvx_pool_t *pool;
    uint32_t tid;
} worker_arg_t;

static char g_worker_stacks[HEX2_HVX_WORKERS][32768] __attribute__((aligned(128)));
static worker_arg_t g_worker_args[HEX2_HVX_WORKERS];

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
            case HEX2_JOB_QUANT:   worker_quant(p, tid); break;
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
            default: break;
        }

        if (__atomic_add_fetch(&p->done_cnt, 1U, __ATOMIC_ACQ_REL) == HEX2_HVX_WORKERS) {
            __atomic_store_n(&p->running, 0U, __ATOMIC_RELEASE);
        }
    }
    qurt_hvx_unlock();
    qurt_thread_exit(0);
}

int hex2_hvx_pool_init(hex2_hvx_pool_t *p) {
    memset(p, 0, sizeof(*p));
    g_bar_arrived = 0U;
    g_bar_sense = 0U;
    for (uint32_t i = 0U; i < HEX2_HVX_WORKERS; ++i) {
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
    qurt_futex_wake((void *)&p->epoch, (int)HEX2_HVX_WORKERS);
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
        qurt_futex_wake((void *)&p->epoch, (int)HEX2_HVX_WORKERS);
    }
}
