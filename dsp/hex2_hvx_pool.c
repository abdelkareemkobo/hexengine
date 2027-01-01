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

/* Hexagon v73 (and earlier) lacks v79+ IEEE FP HVX arithmetic/conversion instructions;
 * emulate them through v68+/v73 qf32 and legacy vconv_hf_h intrinsics. */
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
static inline HVX_Vector hex2_vadd_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}
static inline HVX_Vector hex2_vsub_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}
static inline HVX_Vector hex2_vmpy_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}
static inline HVX_Vector hex2_vabs_sf(HVX_Vector x) {
    return Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7FFFFFFF));
}
static inline HVX_VectorPair hex2_wsf_vmpy_vhf(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(a, b);
    return Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(m)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(m)));
}
static inline HVX_VectorPair hex2_wsf_vcvt_vhf(HVX_Vector v) {
    return hex2_wsf_vmpy_vhf(v, Q6_Vh_vsplat_R(0x3C00));
}
static inline HVX_Vector hex2_vhf_vcvt_vsfvsf(HVX_Vector lo, HVX_Vector hi) {
    HVX_Vector z = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(lo, z);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(hi, z);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
}
static inline HVX_Vector hex2_vhf_vmpy_vhf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(a, b));
}
static inline HVX_Vector hex2_vqf32_vmpy_vsf_rsf(HVX_Vector v, int32_t s) {
    return Q6_Vqf32_vmpy_VsfVsf(v, Q6_V_vsplat_R(s));
}
static inline HVX_Vector hex2_vsf_vdmpyacc_vhf(HVX_Vector acc, HVX_Vector u, HVX_Vector v) {
    HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(u, v);
    HVX_Vector sum = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m), Q6_V_hi_W(m));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(sum, acc));
}
#undef Q6_Vsf_vadd_VsfVsf
#define Q6_Vsf_vadd_VsfVsf(a, b)      hex2_vadd_sf((a), (b))
#undef Q6_Vsf_vsub_VsfVsf
#define Q6_Vsf_vsub_VsfVsf(a, b)      hex2_vsub_sf((a), (b))
#undef Q6_Vsf_vmpy_VsfVsf
#define Q6_Vsf_vmpy_VsfVsf(a, b)      hex2_vmpy_sf((a), (b))
#undef Q6_Vsf_vabs_Vsf
#define Q6_Vsf_vabs_Vsf(x)            hex2_vabs_sf((x))
#undef Q6_Wsf_vmpy_VhfVhf
#define Q6_Wsf_vmpy_VhfVhf(a, b)      hex2_wsf_vmpy_vhf((a), (b))
#undef Q6_Wsf_vcvt_Vhf
#define Q6_Wsf_vcvt_Vhf(v)            hex2_wsf_vcvt_vhf((v))
#undef Q6_Vhf_vcvt_VsfVsf
#define Q6_Vhf_vcvt_VsfVsf(lo, hi)    hex2_vhf_vcvt_vsfvsf((lo), (hi))
#undef Q6_Vhf_vmpy_VhfVhf
#define Q6_Vhf_vmpy_VhfVhf(a, b)      hex2_vhf_vmpy_vhf((a), (b))
#undef Q6_Vhf_vcvt_Vh
#define Q6_Vhf_vcvt_Vh(v)             Q6_Vhf_equals_Vh((v))
#undef Q6_Vh_vcvt_Vhf
#define Q6_Vh_vcvt_Vhf(v)             Q6_Vh_equals_Vhf((v))
#undef Q6_Vqf32_vmpy_VsfRsf
#define Q6_Vqf32_vmpy_VsfRsf(v, s)    hex2_vqf32_vmpy_vsf_rsf((v), (s))
#undef Q6_Vsf_vdmpyacc_VsfVhfVhf
#define Q6_Vsf_vdmpyacc_VsfVhfVhf(acc, u, v) hex2_vsf_vdmpyacc_vhf((acc), (u), (v))
#endif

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
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector two_q = Q6_Vqf32_vadd_VsfVsf(splat_f32(2.0f), zero);
    const HVX_Vector dq = Q6_Vqf32_vadd_VsfVsf(d, zero);
    HVX_Vector rq = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), d), zero);
    rq = Q6_Vqf32_vmpy_Vqf32Vqf32(rq, Q6_Vqf32_vsub_Vqf32Vqf32(two_q, Q6_Vqf32_vmpy_Vqf32Vqf32(dq, rq)));
    rq = Q6_Vqf32_vmpy_Vqf32Vqf32(rq, Q6_Vqf32_vsub_Vqf32Vqf32(two_q, Q6_Vqf32_vmpy_Vqf32Vqf32(dq, rq)));
    return Q6_Vsf_equals_Vqf32(rq);
}

/* Fast exact scalar rsqrt: initial magic guess + 2 FP32 Newton-Raphson iterations (< 2e-7 rel err, ~15 cycles vs ~200 for libm 1/sqrtf). */
static inline float fast_rsqrtf(float x) {
    uint32_t i;
    memcpy(&i, &x, 4);
    i = 0x5f375a86U - (i >> 1);
    float y;
    memcpy(&y, &i, 4);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

/* softplus(x) = max(x, 0) + log1p(exp(-|x|)) via t = u/(2+u) in [0, 1/3], rel err < 1.5e-6. */
static inline HVX_Vector hvx_softplus(HVX_Vector x) {
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector neg_abs = Q6_V_vor_VV(x, Q6_V_vsplat_R((int32_t)0x80000000U));
    const HVX_Vector u = hvx_exp_neg(neg_abs);
    const HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(u, hvx_rcp(Q6_Vsf_vadd_VsfVsf(splat_f32(2.0f), u)));
    const HVX_Vector t2 = Q6_Vsf_vmpy_VsfVsf(t, t);
    const HVX_Vector t2q = Q6_Vqf32_vadd_VsfVsf(t2, vz);
    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(splat_f32(1.0f / 9.0f), t2), splat_f32(1.0f / 7.0f));
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, t2q), splat_f32(1.0f / 5.0f));
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, t2q), splat_f32(1.0f / 3.0f));
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, t2q), splat_f32(1.0f));
    const HVX_Vector ln1p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(splat_f32(2.0f), t), p));
    return Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, vz), ln1p);
}

static const float g_unit0[32] __attribute__((aligned(128))) = { 1.0f };

/* Multiply FP16 state matrix by an arbitrary FP32 rescale ratio in QFloat32 before narrowing
 * back to FP16 so ratios exceeding FP16 max (e.g. 2 / 2^-16 = 131072 after strong decay) never
 * overflow to Inf/NaN. */
static __attribute__((noinline)) void dn_fp16_rescale_state(HVX_Vector *W_S, float ratio) {
    const HVX_Vector c_one_h = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector vratio_q = Q6_Vqf32_vadd_VsfVsf(splat_f32(ratio), Q6_V_vzero());
    for (uint32_t i = 0U; i < 256U; ++i) {
        const HVX_VectorPair sp = Q6_Wqf32_vmpy_VhfVhf(W_S[i], c_one_h);
        const HVX_Vector q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sp), vratio_q);
        const HVX_Vector q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sp), vratio_q);
        W_S[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    }
}

/* Return exact power-of-2 scale so amax / scale lies in [8, 16) (or 1.0f if amax <= 1e-6f).
 * Exact power-of-2 scaling introduces zero mantissa rounding error in FP16 state storage. */
static inline float pow2_scale(float amax) {
    if (amax <= 1.0e-6f) return 1.0f;
    uint32_t bits;
    memcpy(&bits, &amax, 4);
    int32_t exp = (int32_t)((bits >> 23) & 0xFFU) - 127 - 3;
    if (exp < -16) exp = -16;
    if (exp > 16) exp = 16;
    uint32_t sbits = (uint32_t)(exp + 127) << 23;
    float s;
    memcpy(&s, &sbits, 4);
    return s;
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

/* Fast qf32 horizontal sum: 5 qf32 adds + 1 final qf32->sf conversion (2x faster on v73). */
static inline float hsum_qf32_vec(HVX_Vector v) {
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 4));
    int32_t bits = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(v), 0);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

/* Coherent HVX->L1D copy: HVX stores land in L2, so invalidate L1D lines before scalar loads. */
static inline __attribute__((always_inline))
void hvx_copy_to_scalar(float *__restrict dst, const HVX_Vector *__restrict src, uint32_t n_vecs) {
    HVX_Vector *dv = (HVX_Vector *)dst;
    for (uint32_t i = 0U; i < n_vecs; ++i) {
        dv[i] = src[i];
        uint8_t *p = (uint8_t *)&dv[i];
        __asm__ volatile("dcinva(%0); dcinva(%1); dcinva(%2); dcinva(%3)"
                         :: "r"(p), "r"(p + 32), "r"(p + 64), "r"(p + 96) : "memory");
    }
}

static inline void hvx_flush_from_scalar(const void *ptr, uint32_t bytes) {
    const uint8_t *p = (const uint8_t *)ptr;
    for (uint32_t off = 0U; off < bytes; off += 32U)
        __asm__ volatile("dccleana(%0)" :: "r"(p + off) : "memory");
    __asm__ volatile("syncht" ::: "memory");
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
                const HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[j], vinv), vg[j]);
                vd[j] = p->accumulate ? Q6_Vsf_vadd_VsfVsf(vd[j], y) : y;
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
            const HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[i], vinv), vg[i]);
            vd[i] = p->accumulate ? Q6_Vsf_vadd_VsfVsf(vd[i], y) : y;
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

/* One worker owns each packed 128-byte store. Only aq needs L1 invalidation. */
static inline __attribute__((always_inline)) void quant_pack_store_blk(
    const HVX_Vector *__restrict src_v, uint32_t m, uint32_t b, uint32_t nv,
    uint32_t st, int8_t *__restrict aq_base, float *__restrict as_base,
    int32_t *__restrict asum16_base) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector sign_bit = Q6_V_vsplat_R((int32_t)0x80000000U);
    const HVX_Vector half = splat_f32(0.5f);
    float *as = as_base + (size_t)m * (st >> 5) + nv * b;
    int32_t *s16 = asum16_base + (size_t)m * (st >> 4) + 2U * nv * b;
    int8_t *dq = aq_base + (size_t)m * st + 32U * nv * b;
    float amax[8];
    #pragma unroll
    for (uint32_t j = 0U; j < nv; ++j) amax[j] = hmax_f32_vec(Q6_V_vand_VV(src_v[j], abs_mask));
    if (nv == 8U) {
        float mx = amax[0];
        for (uint32_t j = 1U; j < 8U; ++j) mx = (amax[j] > mx) ? amax[j] : mx;
        for (uint32_t j = 0U; j < 8U; ++j) amax[j] = mx;
    }
    #pragma unroll
    for (uint32_t j0 = 0U; j0 < nv; j0 += 4U) {
        HVX_Vector q[4];
        #pragma unroll
        for (uint32_t jj = 0U; jj < 4U; ++jj) {
            const uint32_t j = j0 + jj;
            const float d = amax[j] / 127.0f;
            const float id = (d > 0.0f) ? 1.0f / d : 0.0f;
            const HVX_Vector f = Q6_Vsf_vmpy_VsfVsf(src_v[j], splat_f32(id));
            /* vconv truncates toward zero: +-0.5 gives round-half-away like roundf */
            q[jj] = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(f, Q6_V_vor_VV(half, Q6_V_vand_VV(f, sign_bit))));
            as[j] = d;
            HVX_Vector s = q[jj];
            s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 32));
            s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 16));
            s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 8));
            s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));
            s16[2U * j]      = Q6_R_vextract_VR(s, 0);
            /* Keep LLVM from lowering paired extracts to a vector stack store and scalar loads. */
            __asm__("" : "+v"(s));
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
        if (nv == 4U) quant_pack_store_blk(src, m, b, 4U, st, p->aq, p->as, p->asum16);
        else quant_pack_store_blk(src, m, b, 8U, st, p->aq, p->as, p->asum16);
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
HVX_Vector pack4_dot(const HVX_Vector *c, const int32_t *w, HVX_Vector init, HVX_Vector m0f, HVX_Vector mf0) {
    HVX_Vector i0 = init, i1 = Q6_V_vzero();
    i0 = RMPY(i0, Q6_V_vand_VV(c[0], m0f), w[0]);
    i1 = RMPY(i1, Q6_V_vand_VV(c[0], mf0), w[1]);
    i0 = RMPY(i0, Q6_V_vand_VV(c[1], m0f), w[2]);
    i1 = RMPY(i1, Q6_V_vand_VV(c[1], mf0), w[3]);
    i0 = RMPY(i0, Q6_V_vand_VV(c[2], m0f), w[4]);
    i1 = RMPY(i1, Q6_V_vand_VV(c[2], mf0), w[5]);
    i0 = RMPY(i0, Q6_V_vand_VV(c[3], m0f), w[6]);
    i1 = RMPY(i1, Q6_V_vand_VV(c[3], mf0), w[7]);
    return Q6_Vw_vadd_VwVw(i0, Q6_Vw_vasr_VwR(i1, 4));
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

/* Interleaved PACK4 pair (two consecutive 32-k groups): bit-exact (u & 0xF0) = 16*(u >> 4) replaces
 * 8 SLOT23 vlsr shifts with free SLOT01 vand + 2 vasr(4), freeing SLOT23 for back-to-back 2x vrmpy/pkt! */
static inline __attribute__((always_inline))
void pack4_dot_pair(const HVX_Vector *__restrict c0, const HVX_Vector *__restrict c1,
                    const int32_t *__restrict w0, const int32_t *__restrict w1,
                    HVX_Vector m0f, HVX_Vector mf0, HVX_Vector *__restrict o0, HVX_Vector *__restrict o1) {
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
    HVX_Vector b0 = Q6_V_vzero(), b1 = Q6_V_vzero();
    #pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
        const HVX_Vector u0 = c0[k], u1 = c1[k];
        a0 = RMPY(a0, Q6_V_vand_VV(u0, m0f), w0[2U * k]);
        b0 = RMPY(b0, Q6_V_vand_VV(u1, m0f), w1[2U * k]);
        a1 = RMPY(a1, Q6_V_vand_VV(u0, mf0), w0[2U * k + 1U]);
        b1 = RMPY(b1, Q6_V_vand_VV(u1, mf0), w1[2U * k + 1U]);
    }
    *o0 = Q6_Vw_vadd_VwVw(a0, Q6_Vw_vasr_VwR(a1, 4));
    *o1 = Q6_Vw_vadd_VwVw(b0, Q6_Vw_vasr_VwR(b1, 4));
}

/* PACK6 group: two 16-k halves interleaved (2x vrmpy/pkt, 0 spills); codes are q+32.
 * Odd halves accumulate 4*q in uint8 (max 4*63=252 <= 255), reusing H<<4 and unshifted H&0xC0
 * to eliminate 4 SLOT23 shifts per group (bit-exact via single vasr(2) at end). */
static inline __attribute__((always_inline))
void pack6_dot(const HVX_Vector *__restrict c, const int32_t *__restrict w, int32_t s0, int32_t s1,
               HVX_Vector m0f, HVX_Vector m30, HVX_Vector m3c, HVX_Vector mc0,
               HVX_Vector *__restrict o0, HVX_Vector *__restrict o1) {
    const HVX_Vector H0 = c[4], H1 = c[5];
    const HVX_Vector H0_s4 = Q6_Vh_vasl_VhR(H0, 4);
    const HVX_Vector H1_s4 = Q6_Vh_vasl_VhR(H1, 4);
    HVX_Vector a0 = Q6_V_vsplat_R(-32 * s0), a1 = Q6_V_vzero();
    HVX_Vector b0 = Q6_V_vsplat_R(-32 * s1), b1 = Q6_V_vzero();
    const HVX_Vector u0 = c[0], u2 = c[2];
    a0 = RMPY(a0, Q6_V_vor_VV(Q6_V_vand_VV(u0, m0f), Q6_V_vand_VV(H0_s4, m30)), w[0]);
    b0 = RMPY(b0, Q6_V_vor_VV(Q6_V_vand_VV(u2, m0f), Q6_V_vand_VV(H1_s4, m30)), w[4]);
    a1 = RMPY(a1, Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u0, 2), m3c), Q6_V_vand_VV(H0_s4, mc0)), w[1]);
    b1 = RMPY(b1, Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u2, 2), m3c), Q6_V_vand_VV(H1_s4, mc0)), w[5]);
    const HVX_Vector u1 = c[1], u3 = c[3];
    a0 = RMPY(a0, Q6_V_vor_VV(Q6_V_vand_VV(u1, m0f), Q6_V_vand_VV(H0, m30)), w[2]);
    b0 = RMPY(b0, Q6_V_vor_VV(Q6_V_vand_VV(u3, m0f), Q6_V_vand_VV(H1, m30)), w[6]);
    a1 = RMPY(a1, Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 2), m3c), Q6_V_vand_VV(H0, mc0)), w[3]);
    b1 = RMPY(b1, Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u3, 2), m3c), Q6_V_vand_VV(H1, mc0)), w[7]);
    *o0 = Q6_Vw_vadd_VwVw(a0, Q6_Vw_vasr_VwR(a1, 2));
    *o1 = Q6_Vw_vadd_VwVw(b0, Q6_Vw_vasr_VwR(b1, 2));
}

/* qf32 accumulation: IEEE sf vmpy/vadd are lowered to qf32 + conversion anyway */
#define QMPY(a, b) Q6_Vqf32_vmpy_VsfVsf((a), (b))
#define QADD(a, b) Q6_Vqf32_vadd_Vqf32Vqf32((a), (b))
#define Q2SF(a)    Q6_Vsf_equals_Vqf32(a)

/* Q4_0: SB = 64 k = [4+4 code vectors | d pair]; per-32 activation scales (pure qf32, zero Q2SF in loop) */
static __attribute__((noinline)) HVX_Vector dot_q4_0(const HVX_Vector *t, uint32_t K, const act_t *a) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mf0 = Q6_Vb_vsplat_R((int32_t)0xF0);
    const HVX_Vector one_h = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t g = 0U; g < (K >> 5); g += 2U, t += 9) {
        const HVX_VectorPair d = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t[8]), one_h);
        const int32_t *s = a->s16 + 2U * g;
        const HVX_Vector i0 = pack4_dot(t,     a->aw + 8U * g,        Q6_V_vsplat_R(-8 * (s[0] + s[1])), m0f, mf0);
        const HVX_Vector i1 = pack4_dot(t + 4, a->aw + 8U * (g + 1U), Q6_V_vsplat_R(-8 * (s[2] + s[3])), m0f, mf0);
        const HVX_Vector p0 = Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(i0), splat_f32(a->as[g])), Q6_V_lo_W(d));
        const HVX_Vector p1 = Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(i1), splat_f32(a->as[g + 1U])), Q6_V_hi_W(d));
        acc = QADD(acc, QADD(p0, p1));
    }
    return Q2SF(acc);
}

/* Q4_1: SB = 64 k = [8 code vectors | d pair | m pair]; w = d*q + m; per-32 activation scales */
static __attribute__((noinline)) HVX_Vector dot_q4_1(const HVX_Vector *t, uint32_t K, const act_t *a) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mf0 = Q6_Vb_vsplat_R((int32_t)0xF0);
    const HVX_Vector one_h = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector vz = Q6_V_vzero();
    HVX_Vector acc = vz;
    for (uint32_t g = 0U; g < (K >> 5); g += 2U, t += 10) {
        const HVX_VectorPair d = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t[8]), one_h);
        const HVX_VectorPair mn = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t[9]), one_h);
        const int32_t *s = a->s16 + 2U * g;
        const float as0 = a->as[g], as1 = a->as[g + 1U];
        const HVX_Vector i0 = pack4_dot(t,     a->aw + 8U * g,        vz, m0f, mf0);
        const HVX_Vector i1 = pack4_dot(t + 4, a->aw + 8U * (g + 1U), vz, m0f, mf0);
        const HVX_Vector p0 = Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(i0), splat_f32(as0)), Q6_V_lo_W(d));
        const HVX_Vector p1 = Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(i1), splat_f32(as1)), Q6_V_hi_W(d));
        const HVX_Vector m0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(mn), Q6_Vqf32_vadd_VsfVsf(splat_f32(as0 * (float)(s[0] + s[1])), vz));
        const HVX_Vector m1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(mn), Q6_Vqf32_vadd_VsfVsf(splat_f32(as1 * (float)(s[2] + s[3])), vz));
        acc = QADD(acc, QADD(QADD(p0, p1), QADD(m0, m1)));
    }
    return Q2SF(acc);
}

/* Dual-tile interleaved PACK4 group: shares all 8 scalar activation loads & keeps <= 12 HVX regs live */
static inline __attribute__((always_inline))
void pack4_dot_x2(const HVX_Vector *__restrict c0, const HVX_Vector *__restrict c1,
                  const int32_t *__restrict w, HVX_Vector init, HVX_Vector m0f,
                  HVX_Vector *__restrict o0, HVX_Vector *__restrict o1) {
    HVX_Vector a0 = init, a1 = Q6_V_vzero();
    HVX_Vector b0 = init, b1 = Q6_V_vzero();
    #pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
        const int32_t wl = w[2U * k], wh = w[2U * k + 1U];
        const HVX_Vector u0 = c0[k], u1 = c1[k];
        a0 = RMPY(a0, Q6_V_vand_VV(u0, m0f), wl);
        b0 = RMPY(b0, Q6_V_vand_VV(u1, m0f), wl);
        a1 = RMPY(a1, Q6_Vub_vlsr_VubR(u0, 4), wh);
        b1 = RMPY(b1, Q6_Vub_vlsr_VubR(u1, 4), wh);
    }
    *o0 = Q6_Vw_vadd_VwVw(a0, a1);
    *o1 = Q6_Vw_vadd_VwVw(b0, b1);
}

/* Q4_0 dual-tile (64 rows): zero spills, shares all activation loads and vsplats across both tiles */
static __attribute__((noinline)) void dot_q4_0_x2(const HVX_Vector *__restrict t0,
                                                  const HVX_Vector *__restrict t1,
                                                  uint32_t K, const act_t *__restrict a,
                                                  HVX_Vector *__restrict y0, HVX_Vector *__restrict y1) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector one_h = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
    for (uint32_t g = 0U; g < (K >> 5); g += 2U, t0 += 9, t1 += 9) {
        const int32_t *s = a->s16 + 2U * g;
        const int32_t *w0 = a->aw + 8U * g;
        HVX_Vector ai, bi;
        pack4_dot_x2(t0, t1, w0, Q6_V_vsplat_R(-8 * (s[0] + s[1])), m0f, &ai, &bi);
        const HVX_Vector as0 = splat_f32(a->as[g]);
        const HVX_VectorPair d0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t0[8]), one_h);
        const HVX_VectorPair d1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t1[8]), one_h);
        acc0 = QADD(acc0, Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(ai), as0), Q6_V_lo_W(d0)));
        acc1 = QADD(acc1, Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(bi), as0), Q6_V_lo_W(d1)));
        const HVX_Vector d0_hi = Q6_V_hi_W(d0), d1_hi = Q6_V_hi_W(d1);
        pack4_dot_x2(t0 + 4, t1 + 4, w0 + 8, Q6_V_vsplat_R(-8 * (s[2] + s[3])), m0f, &ai, &bi);
        const HVX_Vector as1 = splat_f32(a->as[g + 1U]);
        acc0 = QADD(acc0, Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(ai), as1), d0_hi));
        acc1 = QADD(acc1, Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(bi), as1), d1_hi));
    }
    *y0 = Q2SF(acc0);
    *y1 = Q2SF(acc1);
}

/* Q8_0: SB = 64 k = [8+8 code vectors | d pair]; codes q+128; per-32 activation scales */
static __attribute__((noinline)) HVX_Vector dot_q8_0(const HVX_Vector *t, uint32_t K, const act_t *a) {
    const HVX_Vector one_h = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t g = 0U; g < (K >> 5); g += 2U, t += 17) {
        const HVX_VectorPair d = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t[16]), one_h);
        const int32_t *s = a->s16 + 2U * g;
        const HVX_Vector i0 = pack8_dot(t,     a->aw + 8U * g,        Q6_V_vsplat_R(-128 * (s[0] + s[1])));
        const HVX_Vector i1 = pack8_dot(t + 8, a->aw + 8U * (g + 1U), Q6_V_vsplat_R(-128 * (s[2] + s[3])));
        const HVX_Vector p0 = Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(i0), splat_f32(a->as[g])), Q6_V_lo_W(d));
        const HVX_Vector p1 = Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(i1), splat_f32(a->as[g + 1U])), Q6_V_hi_W(d));
        acc = QADD(acc, QADD(p0, p1));
    }
    return Q2SF(acc);
}

/* Q8_0 dual-tile (64 rows): shares all activation loads and vsplats across both tiles */
static __attribute__((noinline)) void dot_q8_0_x2(const HVX_Vector *__restrict t0,
                                                  const HVX_Vector *__restrict t1,
                                                  uint32_t K, const act_t *__restrict a,
                                                  HVX_Vector *__restrict y0, HVX_Vector *__restrict y1) {
    const HVX_Vector one_h = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
    for (uint32_t g = 0U; g < (K >> 5); g += 2U, t0 += 17, t1 += 17) {
        const int32_t *s = a->s16 + 2U * g;
        const HVX_Vector init0 = Q6_V_vsplat_R(-128 * (s[0] + s[1]));
        const HVX_Vector init1 = Q6_V_vsplat_R(-128 * (s[2] + s[3]));
        const int32_t *w0 = a->aw + 8U * g;
        const int32_t *w1 = w0 + 8;
        const HVX_Vector a0_i0 = pack8_dot(t0,     w0, init0);
        const HVX_Vector b0_i0 = pack8_dot(t1,     w0, init0);
        const HVX_Vector a0_i1 = pack8_dot(t0 + 8, w1, init1);
        const HVX_Vector b0_i1 = pack8_dot(t1 + 8, w1, init1);
        const HVX_Vector as0 = splat_f32(a->as[g]);
        const HVX_Vector as1 = splat_f32(a->as[g + 1U]);
        const HVX_VectorPair d0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t0[16]), one_h);
        const HVX_VectorPair d1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t1[16]), one_h);
        acc0 = QADD(acc0, QADD(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(a0_i0), as0), Q6_V_lo_W(d0)),
                               Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(a0_i1), as1), Q6_V_hi_W(d0))));
        acc1 = QADD(acc1, QADD(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(b0_i0), as0), Q6_V_lo_W(d1)),
                               Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(b0_i1), as1), Q6_V_hi_W(d1))));
    }
    *y0 = Q2SF(acc0);
    *y1 = Q2SF(acc1);
}

/* Q4_K: SB = 256 k = [32 code vectors | (d, dmin) | sc[8][32] u8 (2 vec) | m[8][32] u8 (2 vec)].
 * Zero-spill hardware loop over h = 0..1 with shiftless 0xF0 pack4_dot_pair (2x vrmpy/pkt). */
static __attribute__((noinline)) HVX_Vector dot_q4_k(const HVX_Vector *t, uint32_t K, const act_t *a) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mf0 = Q6_Vb_vsplat_R((int32_t)0xF0);
    const HVX_Vector one_h = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t g0 = 0U; g0 < (K >> 5); g0 += 8U, t += 37) {
        HVX_Vector si = Q6_V_vzero(), sm = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (uint32_t h = 0U; h < 2U; ++h) {
            const uint32_t j0 = 4U * h, g = g0 + j0;
            const HVX_VectorPair sc16 = Q6_Wuh_vunpack_Vub(t[33U + h]);
            const HVX_VectorPair mn16 = Q6_Wuh_vunpack_Vub(t[35U + h]);
            {
                HVX_Vector isum0, isum1;
                pack4_dot_pair(t + 4U * j0, t + 4U * (j0 + 1U), a->aw + 8U * g, a->aw + 8U * (g + 1U), m0f, mf0, &isum0, &isum1);
                const HVX_VectorPair sc32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(sc16));
                const HVX_VectorPair mn32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(mn16));
                const uint32_t sa0 = (uint32_t)(a->s16[2U * g]      + a->s16[2U * g + 1U]) & 0xFFFFU;
                const uint32_t sa1 = (uint32_t)(a->s16[2U * g + 2U] + a->s16[2U * g + 3U]) & 0xFFFFU;
                si = Q6_Vw_vmpyieacc_VwVwVh(si, isum0, Q6_V_lo_W(sc32));
                sm = Q6_Vw_vmpyiacc_VwVwRh(sm, Q6_V_lo_W(mn32), (int32_t)(sa0 | (sa0 << 16)));
                si = Q6_Vw_vmpyieacc_VwVwVh(si, isum1, Q6_V_hi_W(sc32));
                sm = Q6_Vw_vmpyiacc_VwVwRh(sm, Q6_V_hi_W(mn32), (int32_t)(sa1 | (sa1 << 16)));
            }
            {
                HVX_Vector isum0, isum1;
                pack4_dot_pair(t + 4U * (j0 + 2U), t + 4U * (j0 + 3U), a->aw + 8U * (g + 2U), a->aw + 8U * (g + 3U), m0f, mf0, &isum0, &isum1);
                const HVX_VectorPair sc32 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(sc16));
                const HVX_VectorPair mn32 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(mn16));
                const uint32_t sa0 = (uint32_t)(a->s16[2U * g + 4U] + a->s16[2U * g + 5U]) & 0xFFFFU;
                const uint32_t sa1 = (uint32_t)(a->s16[2U * g + 6U] + a->s16[2U * g + 7U]) & 0xFFFFU;
                si = Q6_Vw_vmpyieacc_VwVwVh(si, isum0, Q6_V_lo_W(sc32));
                sm = Q6_Vw_vmpyiacc_VwVwRh(sm, Q6_V_lo_W(mn32), (int32_t)(sa0 | (sa0 << 16)));
                si = Q6_Vw_vmpyieacc_VwVwVh(si, isum1, Q6_V_hi_W(sc32));
                sm = Q6_Vw_vmpyiacc_VwVwRh(sm, Q6_V_hi_W(mn32), (int32_t)(sa1 | (sa1 << 16)));
            }
        }
        const HVX_VectorPair dd = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t[32]), one_h);
        const HVX_Vector vas = splat_f32(a->as[g0]);
        const HVX_Vector pi = Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(si), vas), Q6_V_lo_W(dd));
        const HVX_Vector pm = Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(sm), vas), Q6_V_hi_W(dd));
        acc = QADD(acc, Q6_Vqf32_vsub_Vqf32Vqf32(pi, pm));
    }
    return Q2SF(acc);
}

/* Q6_K: SB = 256 k = [8 x (4 low-nibble + 2 high-bit vectors) | d (+pad) | sc[16][32] i8 (4 vec)].
 * Zero-spill hardware loop over j = 0..7 with 4x-scaled shift-reduced pack6_dot. */
static __attribute__((noinline)) HVX_Vector dot_q6_k(const HVX_Vector *t, uint32_t K, const act_t *a) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m30 = Q6_Vb_vsplat_R(0x30);
    const HVX_Vector m3c = Q6_Vb_vsplat_R(0x3C);
    const HVX_Vector mc0 = Q6_Vb_vsplat_R((int32_t)0xC0);
    const HVX_Vector one_h = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t g0 = 0U; g0 < (K >> 5); g0 += 8U, t += 53) {
        HVX_Vector si = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t g = g0 + j;
            HVX_Vector i0, i1;
            pack6_dot(t + 6U * j, a->aw + 8U * g, a->s16[2U * g], a->s16[2U * g + 1U], m0f, m30, m3c, mc0, &i0, &i1);
            const HVX_VectorPair sc16 = Q6_Wh_vunpack_Vb(t[49U + (j >> 1)]);
            const HVX_VectorPair sc32 = Q6_Ww_vunpack_Vh((j & 1U) ? Q6_V_hi_W(sc16) : Q6_V_lo_W(sc16));
            si = Q6_Vw_vmpyieacc_VwVwVh(si, i0, Q6_V_lo_W(sc32));
            si = Q6_Vw_vmpyieacc_VwVwVh(si, i1, Q6_V_hi_W(sc32));
        }
        const HVX_VectorPair d = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(t[48]), one_h);
        acc = QADD(acc, Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(CVTW(si), splat_f32(a->as[g0])), Q6_V_lo_W(d)));
    }
    return Q2SF(acc);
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

static inline void dot_fmt_x2(uint32_t fmt, const HVX_Vector *t0, const HVX_Vector *t1,
                              uint32_t K, const act_t *a, HVX_Vector *y0, HVX_Vector *y1) {
    switch (fmt) {
        case HEX2_W4G32_Q4_0: dot_q4_0_x2(t0, t1, K, a, y0, y1); return;
        case HEX2_W8G32_Q8_0: dot_q8_0_x2(t0, t1, K, a, y0, y1); return;
        default:
            *y0 = dot_fmt(fmt, t0, K, a);
            *y1 = dot_fmt(fmt, t1, K, a);
            return;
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
        const uint32_t ti0 = p->ntiles * tid / p->n_workers;
        const uint32_t ti1 = p->ntiles * (tid + 1U) / p->n_workers;
        uint32_t ti = ti0;
        for (; ti + 2U <= ti1; ti += 2U) {
            const HVX_Vector *tile0 = (const HVX_Vector *)(p->tiles + (size_t)ti * p->tile_bytes);
            const HVX_Vector *tile1 = (const HVX_Vector *)(p->tiles + (size_t)(ti + 1U) * p->tile_bytes);
            const uint32_t row0 = p->row0 + HEX2_TILE_ROWS * ti;
            for (uint32_t m = 0U; m < M; ++m) {
                const uint32_t sm = p->src_tok ? p->src_tok[m] : m;
                const act_t a = {
                    (const int32_t *)(p->aq + (size_t)sm * st),
                    p->as + (size_t)sm * (st >> 5),
                    p->asum16 + (size_t)sm * (st >> 4),
                };
                HVX_Vector y0, y1;
                dot_fmt_x2(fmt, tile0, tile1, K, &a, &y0, &y1);
                gemv_store(p, m, row0, y0);
                gemv_store(p, m, row0 + HEX2_TILE_ROWS, y1);
            }
        }
        for (; ti < ti1; ++ti) {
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

static inline __attribute__((always_inline)) void rmsnorm_quant_blocks(
    hex2_hvx_pool_t *p, const HVX_Vector *vx, const HVX_Vector *vg, HVX_Vector *vd,
    HVX_Vector vinv, uint32_t r, uint32_t first, uint32_t step, uint32_t nv) {
    const uint32_t nb = p->K / (32U * nv), st = p->act_stride;
    for (uint32_t b = first; b < nb; b += step) {
        HVX_Vector y[8];
        #pragma unroll
        for (uint32_t j = 0U; j < nv; ++j) {
            const uint32_t i = nv * b + j;
            y[j] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[i], vinv), vg[i]);
            vd[i] = y[j];
        }
        quant_pack_store_blk(y, r, b, nv, st, p->aq, p->as, p->asum16);
    }
}

/* Keep vector constants local to one row so they do not spill across sqrtf. */
static __attribute__((noinline)) void rmsnorm_quant_row(
    hex2_hvx_pool_t *p, uint32_t r, uint32_t tid, uint32_t *sense, float inv_d, int by_row) {
    const HVX_Vector *vx = (const HVX_Vector *)(p->src0 + (size_t)r * p->K);
    const HVX_Vector *vg = (const HVX_Vector *)p->gamma;
    HVX_Vector *vd = (HVX_Vector *)(p->dst + (size_t)r * p->K);
    const uint32_t n_vecs = p->K >> 5;
    float ss = 0.0f;
    if (by_row) {
        /* Whole quant blocks always contain an even number of vectors. */
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        for (uint32_t i = 0U; i + 2U <= n_vecs; i += 2U) {
            const HVX_Vector v0 = vx[i], v1 = vx[i + 1U];
            a0 = QADD(a0, QMPY(v0, v0));
            a1 = QADD(a1, QMPY(v1, v1));
        }
        ss = hsum_f32_vec(Q2SF(QADD(a0, a1)));
    } else {
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t i = tid; i < n_vecs; i += p->n_workers) acc = QADD(acc, QMPY(vx[i], vx[i]));
        p->partial_ss[tid] = hsum_f32_vec(Q2SF(acc));
        pool_barrier(p, sense);
        for (uint32_t w = 0U; w < p->n_workers; ++w) ss += p->partial_ss[w];
    }
    const HVX_Vector vinv = splat_f32(1.0f / sqrtf(ss * inv_d + p->eps));
    const uint32_t first = by_row ? 0U : tid, step = by_row ? 1U : p->n_workers;
    if (p->ablk == 256U) rmsnorm_quant_blocks(p, vx, vg, vd, vinv, r, first, step, 8U);
    else rmsnorm_quant_blocks(p, vx, vg, vd, vinv, r, first, step, 4U);
}

static __attribute__((noinline)) void worker_rmsnorm_quant(hex2_hvx_pool_t *p, uint32_t tid, uint32_t *sense) {
    const uint32_t M = p->M;
    const float inv_d = 1.0f / (float)p->K;
    const int by_row = M >= p->n_workers;
    for (uint32_t r = by_row ? tid : 0U; r < M; r += by_row ? p->n_workers : 1U) {
        rmsnorm_quant_row(p, r, tid, sense, inv_d, by_row);
        if (!by_row && r + 1U < M) pool_barrier(p, sense);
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

static inline HVX_Vector broadcast_word(HVX_Vector x, uint32_t byte);

static inline __attribute__((always_inline)) void swiglu4(
    const HVX_Vector *g, const HVX_Vector *u, HVX_Vector *y) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector g0 = g[0U], g1 = g[1U];
    const HVX_Vector g2 = g[2U], g3 = g[3U];
    HVX_Vector sh0, sh1;
    hvx_sigmoid_qf16_x2(Q6_Vhf_vcvt_VsfVsf(g0, g1), Q6_Vhf_vcvt_VsfVsf(g2, g3), &sh0, &sh1);
    const HVX_VectorPair sp0 = Q6_Wsf_vcvt_Vhf(sh0);
    const HVX_VectorPair sp1 = Q6_Wsf_vcvt_Vhf(sh1);
    y[0U] = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(g0, Q6_V_lo_W(sp0)), Q6_Vqf32_vadd_VsfVsf(u[0U], zero)));
    y[1U] = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(g1, Q6_V_hi_W(sp0)), Q6_Vqf32_vadd_VsfVsf(u[1U], zero)));
    y[2U] = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(g2, Q6_V_lo_W(sp1)), Q6_Vqf32_vadd_VsfVsf(u[2U], zero)));
    y[3U] = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(g3, Q6_V_hi_W(sp1)), Q6_Vqf32_vadd_VsfVsf(u[3U], zero)));
}

/* Loop without udiv calls inside the body so HVX constants hoist once with zero spills. */
static __attribute__((noinline)) void swiglu_quant_loop4(
    hex2_hvx_pool_t *p, uint32_t tid, int geglu) {
    const uint32_t M = p->M, N = p->N, st = p->act_stride, step = p->n_workers;
    const uint32_t nb = N >> 7, total = M * nb;
    if (tid >= total) return;
    const HVX_Vector *__restrict g_all = (const HVX_Vector *)p->src0;
    const HVX_Vector *__restrict u_all = (const HVX_Vector *)p->src1;
    HVX_Vector *__restrict d_all = (HVX_Vector *)p->dst;
    uint32_t m = tid / nb, b = tid - m * nb;
    if (!geglu) {
        for (uint32_t i = tid; i < total; i += step) {
            const uint32_t off_v = m * (N >> 5) + 4U * b;
            HVX_Vector *__restrict vd = d_all + off_v;
            HVX_Vector y[4];
            swiglu4(g_all + off_v, u_all + off_v, y);
            #pragma unroll
            for (uint32_t j = 0U; j < 4U; ++j) vd[j] = y[j];
            quant_pack_store_blk(y, m, b, 4U, st, p->aq, p->as, p->asum16);
            b += step;
            while (b >= nb) { b -= nb; ++m; }
        }
    } else {
        for (uint32_t i = tid; i < total; i += step) {
            const uint32_t off_v = m * (N >> 5) + 4U * b;
            const HVX_Vector *__restrict g = g_all + off_v;
            const HVX_Vector *__restrict u = u_all + off_v;
            HVX_Vector *__restrict vd = d_all + off_v;
            HVX_Vector y[4];
            #pragma unroll
            for (uint32_t j = 0U; j < 4U; ++j) {
                y[j] = VMPY(hvx_gelu(g[j]), u[j]);
                vd[j] = y[j];
            }
            quant_pack_store_blk(y, m, b, 4U, st, p->aq, p->as, p->asum16);
            b += step;
            while (b >= nb) { b -= nb; ++m; }
        }
    }
}

static __attribute__((noinline)) void swiglu_quant_loop8(
    hex2_hvx_pool_t *p, uint32_t tid, int geglu) {
    const uint32_t M = p->M, N = p->N, st = p->act_stride, step = p->n_workers;
    const uint32_t nb = N >> 8, total = M * nb;
    if (tid >= total) return;
    const HVX_Vector *__restrict g_all = (const HVX_Vector *)p->src0;
    const HVX_Vector *__restrict u_all = (const HVX_Vector *)p->src1;
    HVX_Vector *__restrict d_all = (HVX_Vector *)p->dst;
    uint32_t m = tid / nb, b = tid - m * nb;
    if (!geglu) {
        for (uint32_t i = tid; i < total; i += step) {
            const uint32_t off_v = m * (N >> 5) + 8U * b;
            const HVX_Vector *__restrict g = g_all + off_v;
            const HVX_Vector *__restrict u = u_all + off_v;
            HVX_Vector *__restrict vd = d_all + off_v;
            /* Retire each half to VTCM before the next sigmoid uses the vector registers. */
            #pragma clang loop unroll(disable)
            for (uint32_t h = 0U; h < 8U; h += 4U) swiglu4(g + h, u + h, vd + h);
            quant_pack_store_blk(vd, m, b, 8U, st, p->aq, p->as, p->asum16);
            b += step;
            while (b >= nb) { b -= nb; ++m; }
        }
    } else {
        for (uint32_t i = tid; i < total; i += step) {
            const uint32_t off_v = m * (N >> 5) + 8U * b;
            const HVX_Vector *__restrict g = g_all + off_v;
            const HVX_Vector *__restrict u = u_all + off_v;
            HVX_Vector *__restrict vd = d_all + off_v;
            for (uint32_t j = 0U; j < 8U; ++j) vd[j] = VMPY(hvx_gelu(g[j]), u[j]);
            quant_pack_store_blk(vd, m, b, 8U, st, p->aq, p->as, p->asum16);
            b += step;
            while (b >= nb) { b -= nb; ++m; }
        }
    }
}

static __attribute__((noinline)) void worker_swiglu_quant(hex2_hvx_pool_t *p, uint32_t tid) {
    const int geglu = p->swiglu_mode == HEX2_SWIGLU_GEGLU || p->act == HEX2_ACT_GEGLU;
    if (p->ablk == 256U) swiglu_quant_loop8(p, tid, geglu);
    else swiglu_quant_loop4(p, tid, geglu);
}

static void worker_swiglu(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t mode = p->swiglu_mode;
    const HVX_Vector *vg = (const HVX_Vector *)p->src0;
    HVX_Vector *vd       = (HVX_Vector *)p->dst;
    if (mode == HEX2_SWIGLU_SIGMOID_MUL) {
        if (!p->K) {
            for (uint32_t i = tid; i < p->M * (p->N / 32U); i += p->n_workers)
                vd[i] = VMPY(vd[i], hvx_sigmoid(vg[i]));
        } else {
            const uint32_t stride = (p->N + 31U) / 32U, nv = p->K / 32U;
            for (uint32_t i = tid; i < p->M * p->N; i += p->n_workers) {
                const uint32_t r = i / p->N, h = i % p->N;
                const HVX_Vector gates = hvx_sigmoid(vg[r * stride + h / 32U]);
                const HVX_Vector gate = broadcast_word(gates, h * 4U);
                for (uint32_t v = i * nv; v < (i + 1U) * nv; ++v) vd[v] = VMPY(vd[v], gate);
            }
        }
        return;
    }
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
    if (mode == HEX2_SWIGLU_GEGLU || p->act == HEX2_ACT_GEGLU) {
        for (uint32_t i = i0; i < i1; ++i)
            vd[i] = Q6_Vsf_vmpy_VsfVsf(hvx_gelu(vg[i]), vu[i]);
    } else if (p->act == HEX2_ACT_RELU) {
        for (uint32_t i = i0; i < i1; ++i)
            vd[i] = Q6_Vsf_vmpy_VsfVsf(hvx_relu(vg[i]), vu[i]);
    } else {
        uint32_t i = i0;
        for (; i + 4U <= i1; i += 4U) swiglu4(vg + i, vu + i, vd + i);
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
    for (uint32_t v = 0U; v < (hd >> 5); ++v) acc = QADD(acc, QMPY(vx[v], vx[v]));
    const HVX_Vector inv = splat_f32(fast_rsqrtf(hsum_qf32_vec(acc) / (float)hd + eps));
    HVX_Vector *vo = (HVX_Vector *)x;
    const HVX_Vector *vg = (const HVX_Vector *)gamma;
    for (uint32_t v = 0U; v < (hd >> 5); ++v) vo[v] = VMPY(VMPY(vx[v], inv), vg[v]);
}

/* The conversion truncates. Bias by signed 0.5 for round-half-away, then
 * saturate symmetrically before packing. Two 64-wide heads share a vector
 * but never write the same bytes. */
static inline void quant_kv(const HVX_Vector *__restrict src, int8_t *__restrict q, uint16_t *__restrict scale, uint32_t off, uint32_t nv) {
    HVX_Vector h[4];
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
    if (nv >= 4U) {
        dst[0] = Q6_Vb_vpack_VhVh_sat(h[1], h[0]);
        if (nv == 8U) dst[1] = Q6_Vb_vpack_VhVh_sat(h[3], h[2]);
    } else {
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
static inline HVX_Vector kv_f16(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Vhf_vmpy_VhfVhf(kv_codes(q, off), Q6_Vh_vdeal_Vh(kv_scales(s, off)));
}
static inline HVX_Vector kv_f16_q4(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Vh_vdeal_Vh(Q6_Vhf_vmpy_VhfVhf(kv_codes_q4_inter(q, off), kv_scales(s, off)));
}
/* Exact 24-bit KV dequant for decode attention: qf32 on v73 (zero Q2SF), native sf on v79+. */
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
static inline HVX_VectorPair kv_qf32(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(kv_codes(q, off)), kv_scales(s, off));
}
static inline HVX_VectorPair kv_qf32_q4(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Wqf32_vmpy_VhfVhf(kv_codes_q4_inter(q, off), kv_scales(s, off));
}
#else
static inline HVX_VectorPair kv_f32(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(kv_codes(q, off)), kv_scales(s, off));
}
static inline HVX_VectorPair kv_f32_q4(const int8_t *__restrict q, const uint16_t *__restrict s, uint32_t off) {
    return Q6_Wsf_vmpy_VhfVhf(kv_codes_q4_inter(q, off), kv_scales(s, off));
}
#endif

static inline void rope_head(float *__restrict x, uint32_t hd, uint32_t rd, uint32_t qk_norm, uint32_t neox,
                             uint32_t no_rope, const float *__restrict gamma, float eps, const HVX_Vector *__restrict C,
                             const HVX_Vector *__restrict S, HVX_Vector *__restrict out) {
    const HVX_Vector pair_swap = Q6_V_vsplat_R(0x04040404);
    if (qk_norm) head_rmsnorm(x, hd, gamma, eps);
    const HVX_Vector *xv = (const HVX_Vector *)x;
    const uint32_t nv = hd / 32U;
    if (no_rope) {
        for (uint32_t v = 0U; v < nv; ++v) out[v] = xv[v];
        return;
    }
    if (neox && rd < hd) {
        /* A partial NeoX head swaps the two halves of the rotary prefix only; copy untouched tail directly. */
        if ((rd & 63U) == 0U) {
            const uint32_t hv = rd >> 6;
            const uint32_t rv = rd >> 5;
            for (uint32_t v = 0U; v < hv; ++v)
                out[v] = Q2SF(QADD(QMPY(xv[v], C[v]), QMPY(xv[v + hv], S[v])));
            for (uint32_t v = hv; v < rv; ++v)
                out[v] = Q2SF(QADD(QMPY(xv[v], C[v]), QMPY(xv[v - hv], S[v])));
            for (uint32_t v = rv; v < nv; ++v) out[v] = xv[v];
            return;
        }
        if (rd == 32U) {
            const HVX_Vector sw = Q6_V_vror_VR(xv[0], 64);
            out[0] = Q2SF(QADD(QMPY(xv[0], C[0]), QMPY(sw, S[0])));
            for (uint32_t v = 1U; v < nv; ++v) out[v] = xv[v];
            return;
        }
        float *tmp = (float *)out;
        memcpy(tmp, x + rd / 2U, rd * 2U);
        memcpy(tmp + rd / 2U, x, rd * 2U);
        memcpy(tmp + rd, x + rd, (hd - rd) * sizeof(float));
        for (uint32_t v = 0; v < nv; ++v) out[v] = VADD(VMPY(xv[v], C[v]), VMPY(out[v], S[v]));
        return;
    }
    for (uint32_t v = 0U; v < nv; ++v) {
        const HVX_Vector sw = neox ? xv[(v + nv / 2U) % nv] : Q6_V_vdelta_VV(xv[v], pair_swap);
        out[v] = VADD(VMPY(xv[v], C[v]), VMPY(sw, S[v]));
    }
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
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
static inline HVX_Vector red2_qf(HVX_Vector a, HVX_Vector b) {
    const HVX_VectorPair d = Q6_W_vdeal_VVR(b, a, -4);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(d), Q6_V_hi_W(d));
}
#endif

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
 * For Q4_0, work items are assigned per 128B output line (256 elements = 4, 2 or 1 KV heads) so
 * two HVX workers never write to the same 128B VTCM vector concurrently and no predicated 32B stores are needed. */
static void attn_prep(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t hd = p->hd, n_heads = p->n_heads, n_kv = p->n_kv, nv = hd >> 5;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    if (p->kv_fmt == HEX2_KV_Q4_0) {
        if ((kv_dim & 255U) == 0U) {
            const uint32_t n_lines = kv_dim >> 8;
            const uint32_t hpl = 256U / hd; /* KV heads per 128B Q4_0 vector: 4, 2 or 1 */
            const uint32_t n_items = n_heads + n_lines;
            for (uint32_t it = tid; it < p->M * n_items; it += p->n_workers) {
                const uint32_t r = it / n_items, item = it - r * n_items;
                const HVX_Vector *C = (const HVX_Vector *)(p->rope_c + (size_t)r * hd);
                const HVX_Vector *S = (const HVX_Vector *)(p->rope_s + (size_t)r * hd);
                if (item < n_heads) {
                    float *x = p->q_buf + (size_t)r * q_dim + item * hd;
                    HVX_Vector out[8];
                    rope_head(x, hd, p->rope_dim, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, out);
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
                        HVX_Vector kin[8];
                        rope_head(kx, hd, p->rope_dim, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, kin);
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
                HVX_Vector out[8];
                rope_head(x, hd, p->rope_dim, p->qk_norm, p->neox, p->no_rope, p->q_gamma, p->eps, C, S, out);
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
                            HVX_Vector kin[8];
                            rope_head(kx, hd, p->rope_dim, p->qk_norm, p->neox, p->no_rope, p->k_gamma, p->eps, C, S, kin);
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
    const uint32_t total_h = n_heads + n_kv;
    for (uint32_t it = tid; it < p->M * total_h; it += p->n_workers) {
        const uint32_t r = it / total_h, h = it - r * total_h;
        const uint32_t pos = p->multi_seq ? (p->multi_seq_staged ? (p->seq_base[r] + p->seq_pos[r]) : r) : (p->append + r);
        const HVX_Vector *C = (const HVX_Vector *)(p->rope_c + (size_t)r * hd);
        const HVX_Vector *S = (const HVX_Vector *)(p->rope_s + (size_t)r * hd);
        const int is_q = h < n_heads;
        const uint32_t kh = h - n_heads;
        float *x = is_q ? (p->q_buf + (size_t)r * q_dim + h * hd) : (p->k_buf + (size_t)r * kv_dim + kh * hd);
        HVX_Vector in[8];
        rope_head(x, hd, p->rope_dim, p->qk_norm, p->neox, p->no_rope, is_q ? p->q_gamma : p->k_gamma, p->eps, C, S, in);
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

static const int32_t g_lane_idx[32] __attribute__((aligned(128))) = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
};

/* tanh(x) = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|)).
 * hvx_exp_neg clamps the negative tail before conversion to integers. */
static inline HVX_Vector softcap(HVX_Vector score, float cap) {
    const HVX_Vector e = hvx_exp_neg(VMPY(Q6_Vsf_vabs_Vsf(score), splat_f32(-2.0f / cap)));
    const HVX_Vector one = splat_f32(1.0f);
    const HVX_Vector sign = Q6_V_vand_VV(score, Q6_V_vsplat_R((int32_t)0x80000000U));
    return VMPY(Q6_V_vor_VV(splat_f32(cap), sign), VMPY(VSUB(one, e), hvx_rcp(VADD(one, e))));
}

/* Share the exact 24-bit dequantized key across G query heads (pure qf32 with zero Q2SF in the
 * inner loop and 5-level tree on v73; native sf on v79+). Called via noinline per-(G,NV,KV_FMT)
 * wrapper so q[G*NV] stays register-pinned across all 8 iterations without spilling against V-loop acc[]. */
static inline __attribute__((always_inline))
void qk32_core(const hex2_hvx_pool_t *__restrict p, uint32_t off, uint32_t stride, uint32_t rows,
               const HVX_Vector *__restrict q_mem, HVX_Vector *__restrict score,
               const uint32_t G, const uint32_t NV, const uint32_t KV_FMT) {
    HVX_Vector q[16];
    #pragma unroll
    for (uint32_t i = 0U; i < G * NV; ++i) q[i] = q_mem[i];
    HVX_Vector tree[8][4] __attribute__((aligned(128)));
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < 8; ++i) {
        HVX_Vector p01[4];
        #pragma unroll
        for (uint32_t pr = 0; pr < 2; ++pr) {
            HVX_Vector d[2][4];
            #pragma unroll
            for (uint32_t jj = 0; jj < 2; ++jj) {
                const uint32_t j = pr * 2U + jj;
                const uint32_t row = off + (i * 4U + j < rows ? (i * 4U + j) * stride : 0U);
                #pragma unroll
                for (uint32_t v = 0; v < NV; v += 2) {
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
                    const HVX_VectorPair k = (KV_FMT == HEX2_KV_Q4_0)
                        ? kv_qf32_q4(p->kv.kq, p->kv.ks, row + v * 32U)
                        : kv_qf32(p->kv.kq, p->kv.ks, row + v * 32U);
                    #pragma unroll
                    for (uint32_t g = 0; g < G; ++g) {
                        const HVX_Vector x = QADD(Q6_Vqf32_vmpy_Vqf32Vqf32(q[g * NV + v], Q6_V_lo_W(k)),
                                                  Q6_Vqf32_vmpy_Vqf32Vqf32(q[g * NV + v + 1], Q6_V_hi_W(k)));
                        d[jj][g] = v ? QADD(d[jj][g], x) : x;
                    }
#else
                    const HVX_VectorPair k = (KV_FMT == HEX2_KV_Q4_0)
                        ? kv_f32_q4(p->kv.kq, p->kv.ks, row + v * 32U)
                        : kv_f32(p->kv.kq, p->kv.ks, row + v * 32U);
                    #pragma unroll
                    for (uint32_t g = 0; g < G; ++g) {
                        const HVX_Vector x = VADD(VMPY(q[g * NV + v], Q6_V_lo_W(k)),
                                                  VMPY(q[g * NV + v + 1], Q6_V_hi_W(k)));
                        d[jj][g] = v ? VADD(d[jj][g], x) : x;
                    }
#endif
                }
            }
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
                const HVX_Vector pair = red2_qf(d[0][g], d[1][g]);
                if (pr == 0U) p01[g] = pair;
                else tree[i][g] = red2_qf(p01[g], pair);
#else
                const HVX_Vector pair = red2(d[0][g], d[1][g]);
                if (pr == 0U) p01[g] = pair;
                else tree[i][g] = red2(p01[g], pair);
#endif
            }
        }
    }
    #pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
        score[g] = Q2SF(red2_qf(red2_qf(red2_qf(tree[0][g], tree[1][g]), red2_qf(tree[2][g], tree[3][g])),
                                red2_qf(red2_qf(tree[4][g], tree[5][g]), red2_qf(tree[6][g], tree[7][g]))));
#else
        score[g] = red2(red2(red2(tree[0][g], tree[1][g]), red2(tree[2][g], tree[3][g])),
                        red2(red2(tree[4][g], tree[5][g]), red2(tree[6][g], tree[7][g])));
#endif
    }
}

typedef void (*qk32_fn_t)(const hex2_hvx_pool_t *__restrict, uint32_t, uint32_t, uint32_t,
                          const HVX_Vector *__restrict, HVX_Vector *__restrict);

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
                const uint32_t G, const uint32_t NV, const uint32_t KV_FMT, qk32_fn_t qk_fn) {
    const uint32_t row_base = p->multi_seq ? p->seq_base[r] : 0U;
    const uint32_t len = p->multi_seq ? (row_base + p->seq_pos[r] + 1U)
                       : (p->non_causal ? p->kv_len : (p->pos0 + r + 1U));
    const uint32_t stride = p->n_kv * p->hd, head = r * p->n_heads + h0;
    const uint32_t start = p->tile_start, end = start + p->tile_rows;
    const uint32_t first = p->sliding_window && len - row_base > p->sliding_window ? len - p->sliding_window : row_base;
    const uint32_t lo = start > first ? start : first;
    if (lo >= len || lo >= end) return;
    if (p->non_causal && p->qk_norm && start == 0U) {
        for (uint32_t g = 0; g < G; ++g)
            head_rmsnorm(p->q_buf + (size_t)(head + g) * p->hd, p->hd, p->q_gamma, p->eps);
    }
    const HVX_Vector scale = splat_f32(p->q_scale);
    const HVX_Vector *src = (const HVX_Vector *)p->q_buf + head * NV;
    HVX_Vector *out = (HVX_Vector *)p->attn_out + head * NV;
    HVX_Vector q[16] __attribute__((aligned(128)));
    #pragma unroll
    for (uint32_t g = 0; g < G; ++g)
        for (uint32_t v = 0; v < NV; ++v)
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
            q[g * NV + v] = QMPY(src[g * NV + v], scale);
#else
            q[g * NV + v] = VMPY(src[g * NV + v], scale);
#endif
    for (uint32_t t0 = lo; t0 < end && t0 < len; t0 += T_TILE) {
        const uint32_t rem = (end < len ? end : len) - t0, n = rem < T_TILE ? rem : T_TILE;
        const uint32_t base = (t0 - start) * stride + kh * p->hd;
        const uint32_t is_first = (t0 == first);
        HVX_Vector sc[T_TILE / 32U][4] __attribute__((aligned(128)));
        HVX_Vector acc[16];
        for (uint32_t t = 0; t < n; t += 32)
            qk_fn(p, base + t * stride, stride, n - t, q, sc[t / 32U]);
        float inv[4];
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            float *st = p->att_state + 2U * (head + g);
            HVX_Vector mx = splat_f32(-1e30f);
            for (uint32_t t = 0; t < n; t += 32) {
                HVX_Vector *s = &sc[t / 32U][g];
                if (p->attn_logit_softcap > 0.0f) *s = softcap(*s, p->attn_logit_softcap);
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
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
                *s = Q6_Vqf32_vadd_VsfVsf(*s, Q6_V_vzero());
#endif
            }
            st[1] = (!is_first ? st[1] * alpha : 0.0f) + hsum_f32_vec(sum);
            inv[g] = t0 + n == len ? 1.0f / st[1] : 1.0f;
            const HVX_Vector va = splat_f32(alpha);
            #pragma unroll
            for (uint32_t v = 0; v < NV; ++v)
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
                acc[g * NV + v] = !is_first ? QMPY(out[g * NV + v], va) : Q6_V_vzero();
#else
                acc[g * NV + v] = !is_first ? VMPY(out[g * NV + v], va) : Q6_V_vzero();
#endif
        }
        for (uint32_t t = 0; t < n; ++t) {
            HVX_Vector w[4];
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g)
                w[g] = broadcast_word(sc[t >> 5][g], t * 4U);
            #pragma unroll
            for (uint32_t v = 0; v < NV; v += 2) {
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
                const HVX_VectorPair x = (KV_FMT == HEX2_KV_Q4_0)
                    ? kv_qf32_q4(p->kv.vq, p->kv.vs, base + t * stride + v * 32U)
                    : kv_qf32(p->kv.vq, p->kv.vs, base + t * stride + v * 32U);
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    acc[g * NV + v]     = QADD(acc[g * NV + v],     Q6_Vqf32_vmpy_Vqf32Vqf32(w[g], Q6_V_lo_W(x)));
                    acc[g * NV + v + 1] = QADD(acc[g * NV + v + 1], Q6_Vqf32_vmpy_Vqf32Vqf32(w[g], Q6_V_hi_W(x)));
                }
#else
                const HVX_VectorPair x = (KV_FMT == HEX2_KV_Q4_0)
                    ? kv_f32_q4(p->kv.vq, p->kv.vs, base + t * stride + v * 32U)
                    : kv_f32(p->kv.vq, p->kv.vs, base + t * stride + v * 32U);
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    acc[g * NV + v]     = VADD(acc[g * NV + v],     VMPY(w[g], Q6_V_lo_W(x)));
                    acc[g * NV + v + 1] = VADD(acc[g * NV + v + 1], VMPY(w[g], Q6_V_hi_W(x)));
                }
#endif
            }
        }
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
            const HVX_Vector ivq = Q6_Vqf32_vadd_VsfVsf(splat_f32(inv[g]), Q6_V_vzero());
            for (uint32_t v = 0; v < NV; ++v) out[g * NV + v] = Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(acc[g * NV + v], ivq));
#else
            const HVX_Vector iv = splat_f32(inv[g]);
            for (uint32_t v = 0; v < NV; ++v) out[g * NV + v] = VMPY(acc[g * NV + v], iv);
#endif
        }
    }
}

#define HEX2_DEF_ATTN_GRP(NAME, G, NV) \
static __attribute__((noinline)) void qk32_##NAME##_q8( \
    const hex2_hvx_pool_t *__restrict p, uint32_t off, uint32_t stride, uint32_t rows, \
    const HVX_Vector *__restrict q_mem, HVX_Vector *__restrict score) { \
    qk32_core(p, off, stride, rows, q_mem, score, (G), (NV), HEX2_KV_Q8_0); \
} \
static __attribute__((noinline)) void qk32_##NAME##_q4( \
    const hex2_hvx_pool_t *__restrict p, uint32_t off, uint32_t stride, uint32_t rows, \
    const HVX_Vector *__restrict q_mem, HVX_Vector *__restrict score) { \
    qk32_core(p, off, stride, rows, q_mem, score, (G), (NV), HEX2_KV_Q4_0); \
} \
static __attribute__((noinline)) void attn_grp_##NAME##_q8(hex2_hvx_pool_t *p, uint32_t r, uint32_t kh, uint32_t h0) { \
    attn_group(p, r, kh, h0, (G), (NV), HEX2_KV_Q8_0, qk32_##NAME##_q8); \
} \
static __attribute__((noinline)) void attn_grp_##NAME##_q4(hex2_hvx_pool_t *p, uint32_t r, uint32_t kh, uint32_t h0) { \
    attn_group(p, r, kh, h0, (G), (NV), HEX2_KV_Q4_0, qk32_##NAME##_q4); \
}

HEX2_DEF_ATTN_GRP(g1_nv2, 1U, 2U)
HEX2_DEF_ATTN_GRP(g2_nv2, 2U, 2U)
HEX2_DEF_ATTN_GRP(g4_nv2, 4U, 2U)
HEX2_DEF_ATTN_GRP(g1_nv4, 1U, 4U)
HEX2_DEF_ATTN_GRP(g2_nv4, 2U, 4U)
HEX2_DEF_ATTN_GRP(g4_nv4, 4U, 4U)
HEX2_DEF_ATTN_GRP(g1_nv8, 1U, 8U)
HEX2_DEF_ATTN_GRP(g2_nv8, 2U, 8U)
#undef HEX2_DEF_ATTN_GRP

static __attribute__((noinline)) void worker_attn_loop(hex2_hvx_pool_t *p, uint32_t tid, const uint32_t KV_FMT) {
    const uint32_t G = p->group, NV = p->hd >> 5;
    const uint32_t rep = p->n_heads / p->n_kv, ngr = rep / G;
    const uint32_t per_tok = p->n_kv * ngr;
    const int q4 = (KV_FMT == HEX2_KV_Q4_0);
    for (uint32_t it = tid; it < p->M * per_tok; it += p->n_workers) {
        const uint32_t r = it / per_tok, rem = it - r * per_tok;
        const uint32_t kh = rem / ngr, h0 = kh * rep + (rem - kh * ngr) * G;
        switch (G * 16U + NV) {
            case 1U * 16U + 2U: if (q4) attn_grp_g1_nv2_q4(p, r, kh, h0); else attn_grp_g1_nv2_q8(p, r, kh, h0); break;
            case 2U * 16U + 2U: if (q4) attn_grp_g2_nv2_q4(p, r, kh, h0); else attn_grp_g2_nv2_q8(p, r, kh, h0); break;
            case 4U * 16U + 2U: if (q4) attn_grp_g4_nv2_q4(p, r, kh, h0); else attn_grp_g4_nv2_q8(p, r, kh, h0); break;
            case 1U * 16U + 4U: if (q4) attn_grp_g1_nv4_q4(p, r, kh, h0); else attn_grp_g1_nv4_q8(p, r, kh, h0); break;
            case 2U * 16U + 4U: if (q4) attn_grp_g2_nv4_q4(p, r, kh, h0); else attn_grp_g2_nv4_q8(p, r, kh, h0); break;
            case 4U * 16U + 4U: if (q4) attn_grp_g4_nv4_q4(p, r, kh, h0); else attn_grp_g4_nv4_q8(p, r, kh, h0); break;
            case 1U * 16U + 8U: if (q4) attn_grp_g1_nv8_q4(p, r, kh, h0); else attn_grp_g1_nv8_q8(p, r, kh, h0); break;
            case 2U * 16U + 8U: if (q4) attn_grp_g2_nv8_q4(p, r, kh, h0); else attn_grp_g2_nv8_q8(p, r, kh, h0); break;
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
    const HVX_Vector sc = splat_f32(p->q_scale);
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
    /* tile_start is the window offset within the packed block for this job. */
    const uint32_t tiles = (len + 31U) / 32U;
    HVX_Vector x[32], t[32];
    for (uint32_t it = tid; it < p->att_nb * tiles; it += p->n_workers) {
        const uint32_t b = it / tiles, j = it - b * tiles, kh = p->att_kh0 + b;
        const uint32_t dst_j = p->tile_start / 32U + j;
        for (uint32_t half = 0U; half < nv / 2U; ++half) {
            const uint32_t base = p->append * kv_dim + kh * hd + half * 64U;
            for (uint32_t i = 0U; i < 32U; ++i) {
                const uint32_t pos = 32U * j + i;
                x[i] = (pos < len)
                    ? ((KV_FMT == HEX2_KV_Q4_0) ? kv_f16_q4(p->kv.kq, p->kv.ks, base + pos * kv_dim)
                                                : kv_f16(p->kv.kq, p->kv.ks, base + pos * kv_dim))
                    : Q6_V_vzero();
            }
            wtranspose32(x, t, (HVX_Vector *)(p->att_kt + (((size_t)b * lt + dst_j) * nv + 2U * half) * HEX2_HMX_TILE_BYTES));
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
                ((HVX_Vector *)(p->att_vt + (((size_t)b * nv + 2U * half) * lt + dst_j) * HEX2_HMX_TILE_BYTES))[v] = Q6_V_lo_W(w);
                ((HVX_Vector *)(p->att_vt + (((size_t)b * nv + 2U * half + 1U) * lt + dst_j) * HEX2_HMX_TILE_BYTES))[v] = Q6_V_hi_W(w);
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
static inline HVX_VectorPred pf_visible(HVX_Vector lane, int32_t limit, uint32_t window) {
    const HVX_VectorPred past = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(limit), lane);
    if (!window) return past;
    return Q6_Q_and_QQn(past, Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(limit - (int32_t)window), lane));
}

static void worker_pf_att_softmax(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t M = p->M, mpad = (M + 31U) & ~31U, rep = p->n_heads / p->n_kv, mqt = rep * mpad / 32U, lt = p->att_lt;
    const HVX_Vector lane = *(const HVX_Vector *)g_lane_idx;
    const HVX_Vector neg = splat_f32(-1.0e30f);
    for (uint32_t it = tid; it < p->att_nb * mqt * 16U; it += p->n_workers) {
        const uint32_t b = it / (mqt * 16U), rem = it - b * mqt * 16U, mt = rem >> 4, pv = rem & 15U;
        const uint32_t r0 = (32U * mt + 2U * pv) % mpad;
        const int32_t lim0 = (r0 < M) ? (int32_t)(p->pos0 + r0 + 1U) - (int32_t)p->tile_start : 0;
        const int32_t lim1 = (r0 + 1U < M) ? lim0 + 1 : 0;
        const uint32_t window = p->sliding_window;
        const float cap = p->attn_logit_softcap;
        const uint32_t dense = ((!window || lim1 <= (int32_t)window) && lim0 > 0 && lim1 > 0) ? (uint32_t)lim0 / 32U : 0;
        HVX_Vector *sv = (HVX_Vector *)(p->att_s + ((size_t)b * mqt + mt) * lt * HEX2_HMX_TILE_BYTES) + pv;
        if (r0 >= M) {
            for (uint32_t j = 0U; j < lt; ++j) sv[(size_t)j * TILE_VECS] = Q6_V_vzero();
            continue;
        }
        HVX_Vector m0 = neg, m1 = neg;
        for (uint32_t j = 0; j < lt; ++j) {
            const HVX_VectorPair s = Q6_Wsf_vcvt_Vhf(sv[j * TILE_VECS]);
            HVX_Vector x = Q6_V_lo_W(s), y = Q6_V_hi_W(s);
            if (cap > 0.0f) { x = softcap(x, cap); y = softcap(y, cap); }
            if (j >= dense) {
                x = Q6_V_vmux_QVV(pf_visible(lane, lim0 - (int32_t)(32U * j), window), x, neg);
                y = Q6_V_vmux_QVV(pf_visible(lane, lim1 - (int32_t)(32U * j), window), y, neg);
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
            const HVX_Vector e0 = hvx_exp_neg(VSUB(cap > 0.0f ? softcap(Q6_V_lo_W(s), cap) : Q6_V_lo_W(s), mx0));
            const HVX_Vector e1 = hvx_exp_neg(VSUB(cap > 0.0f ? softcap(Q6_V_hi_W(s), cap) : Q6_V_hi_W(s), mx1));
            s0 = VADD(s0, e0);
            s1 = VADD(s1, e1);
            sv[j * TILE_VECS] = Q6_Vhf_vcvt_VsfVsf(e0, e1);
        }
        for (; j < lt; ++j) {
            const HVX_VectorPair s = Q6_Wsf_vcvt_Vhf(sv[j * TILE_VECS]);
            const HVX_VectorPred v0 = pf_visible(lane, lim0 - (int32_t)(32U * j), window);
            const HVX_VectorPred v1 = pf_visible(lane, lim1 - (int32_t)(32U * j), window);
            HVX_Vector x = Q6_V_lo_W(s), y = Q6_V_hi_W(s);
            if (cap > 0.0f) { x = softcap(x, cap); y = softcap(y, cap); }
            const HVX_Vector e0 = Q6_V_vmux_QVV(v0, hvx_exp_neg(VSUB(Q6_V_vmux_QVV(v0, x, mx0), mx0)), Q6_V_vzero());
            const HVX_Vector e1 = Q6_V_vmux_QVV(v1, hvx_exp_neg(VSUB(Q6_V_vmux_QVV(v1, y, mx1), mx1)), Q6_V_vzero());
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

/* Each worker owns a stripe of channels for the entire chronological window.
 * Only real rows advance state. Paired HMX rows beyond M are zero. */
static inline __attribute__((always_inline))
void shortconv_rows(hex2_hvx_pool_t *p, uint32_t tid, const uint32_t d) {
    const uint32_t nv = p->K / 32U;
    const HVX_Vector *src = (const HVX_Vector *)p->src0;
    const HVX_Vector *weights = (const HVX_Vector *)p->gamma;
    HVX_Vector *state = (HVX_Vector *)p->conv_state;
    HVX_Vector *dst = (HVX_Vector *)p->dst, *tiles = (HVX_Vector *)p->a_out;
    const uint32_t rows = tiles ? (p->M + 31U) & ~31U : p->M;
    for (uint32_t v = tid; v < nv; v += p->n_workers) {
        HVX_Vector w[8], st[7], even = Q6_V_vzero();
        for (uint32_t j = 0; j <= d; ++j) w[j] = weights[j * nv + v];
        for (uint32_t j = 0; j < d; ++j) st[j] = state[j * nv + v];
        for (uint32_t m = 0; m < rows; ++m) {
            HVX_Vector y = Q6_V_vzero();
            if (m < p->M) {
                const HVX_Vector *b = src + m * 3U * nv + v;
                const HVX_Vector bx = Q2SF(QMPY(b[0], b[2U * nv]));
                HVX_Vector acc = QMPY(st[0], w[0]);
                for (uint32_t j = 1; j < d; ++j) {
                    acc = QADD(acc, QMPY(st[j], w[j]));
                    st[j - 1U] = st[j];
                }
                st[d - 1U] = bx;
                acc = QADD(acc, QMPY(bx, w[d]));
                y = Q2SF(QMPY(b[nv], Q2SF(acc)));
                if (dst) dst[m * nv + v] = y;
            }
            if (tiles && (m & 1U))
                tiles[((m >> 5) * nv + v) * TILE_VECS + ((m & 31U) >> 1)] = Q6_Vhf_vcvt_VsfVsf(even, y);
            even = y;
        }
        if (!p->skip_state_write)
            for (uint32_t j = 0; j < d; ++j) state[j * nv + v] = st[j];
    }
}

/* Constant bounds let the compiler keep all taps and history in vector registers. */
static void worker_shortconv(hex2_hvx_pool_t *p, uint32_t tid) {
    switch (p->d_conv) {
        case 1: shortconv_rows(p, tid, 1); break;
        case 2: shortconv_rows(p, tid, 2); break;
        case 3: shortconv_rows(p, tid, 3); break;
        case 4: shortconv_rows(p, tid, 4); break;
        case 5: shortconv_rows(p, tid, 5); break;
        case 6: shortconv_rows(p, tid, 6); break;
        case 7: shortconv_rows(p, tid, 7); break;
    }
}

/* DeltaNet Phase 1: causal depthwise conv1d + SiLU on [M x conv_dim] in-place in SLOT_Q,
 * followed immediately (zero barrier!) by per-head L2-norm on Q and K heads owned by this worker.
 * Uses QF16 2x64-element hvx_sigmoid_qf16_x2 + fused Q/K L2-norm (fast_rsqrtf) for nv_h == 4. */
static inline __attribute__((always_inline))
void deltanet_conv_rows(hex2_hvx_pool_t *p, uint32_t tid, const uint32_t d) {
    const uint32_t nv = p->K / 32U;
    const uint32_t nv_h = p->dn_dh / 32U;
    const uint32_t n_qk_heads = 2U * p->dn_hk;
    const uint32_t total_heads = n_qk_heads + p->dn_hv;
    const HVX_Vector *weights = (const HVX_Vector *)p->gamma;
    HVX_Vector *state = (HVX_Vector *)p->conv_state;
    HVX_Vector *qkv = (HVX_Vector *)p->dst;
    const uint32_t M = p->M;
    for (uint32_t u = tid; u < total_heads; u += p->n_workers) {
        const uint32_t vbase = u * nv_h;
        if (nv_h == 4U) {
            for (uint32_t j = 0U; j < 4U; ++j) {
                const uint32_t v = vbase + j;
                HVX_Vector w[8], st[7];
                for (uint32_t t = 0U; t <= d; ++t) w[t] = weights[t * nv + v];
                for (uint32_t t = 0U; t < d; ++t) st[t] = state[t * nv + v];
                for (uint32_t m = 0U; m < M; ++m) {
                    const HVX_Vector x = qkv[m * nv + v];
                    HVX_Vector acc = QMPY(st[0], w[0]);
                    for (uint32_t t = 1U; t < d; ++t) {
                        acc = QADD(acc, QMPY(st[t], w[t]));
                        st[t - 1U] = st[t];
                    }
                    st[d - 1U] = x;
                    acc = QADD(acc, QMPY(x, w[d]));
                    qkv[m * nv + v] = Q2SF(acc);
                }
                if (!p->skip_state_write)
                    for (uint32_t t = 0U; t < d; ++t) state[t * nv + v] = st[t];
            }
            for (uint32_t m = 0U; m < M; ++m) {
                HVX_Vector *xh = qkv + m * nv + vbase;
                const HVX_Vector a0 = xh[0], a1 = xh[1], a2 = xh[2], a3 = xh[3];
                HVX_Vector sh0, sh1;
                hvx_sigmoid_qf16_x2(Q6_Vhf_vcvt_VsfVsf(a0, a1), Q6_Vhf_vcvt_VsfVsf(a2, a3), &sh0, &sh1);
                const HVX_VectorPair sp0 = Q6_Wsf_vcvt_Vhf(sh0);
                const HVX_VectorPair sp1 = Q6_Wsf_vcvt_Vhf(sh1);
                HVX_Vector s0 = VMPY(a0, Q6_V_lo_W(sp0));
                HVX_Vector s1 = VMPY(a1, Q6_V_hi_W(sp0));
                HVX_Vector s2 = VMPY(a2, Q6_V_lo_W(sp1));
                HVX_Vector s3 = VMPY(a3, Q6_V_hi_W(sp1));
                if (u < n_qk_heads) {
                    HVX_Vector acc = QADD(QADD(QMPY(s0, s0), QMPY(s1, s1)), QADD(QMPY(s2, s2), QMPY(s3, s3)));
                    const HVX_Vector vinv = splat_f32(fast_rsqrtf(hsum_qf32_vec(acc) + p->eps));
                    s0 = VMPY(s0, vinv);
                    s1 = VMPY(s1, vinv);
                    s2 = VMPY(s2, vinv);
                    s3 = VMPY(s3, vinv);
                }
                xh[0] = s0; xh[1] = s1; xh[2] = s2; xh[3] = s3;
            }
        } else {
            for (uint32_t j = 0U; j < nv_h; ++j) {
                const uint32_t v = vbase + j;
                HVX_Vector w[8], st[7];
                for (uint32_t t = 0U; t <= d; ++t) w[t] = weights[t * nv + v];
                for (uint32_t t = 0U; t < d; ++t) st[t] = state[t * nv + v];
                for (uint32_t m = 0U; m < M; ++m) {
                    const HVX_Vector x = qkv[m * nv + v];
                    HVX_Vector acc = QMPY(st[0], w[0]);
                    for (uint32_t t = 1U; t < d; ++t) {
                        acc = QADD(acc, QMPY(st[t], w[t]));
                        st[t - 1U] = st[t];
                    }
                    st[d - 1U] = x;
                    acc = QADD(acc, QMPY(x, w[d]));
                    qkv[m * nv + v] = hvx_silu(Q2SF(acc));
                }
                if (!p->skip_state_write)
                    for (uint32_t t = 0U; t < d; ++t) state[t * nv + v] = st[t];
            }
            if (u < n_qk_heads) {
                for (uint32_t m = 0U; m < M; ++m) {
                    HVX_Vector *xh = qkv + m * nv + vbase;
                    HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(xh[0], xh[0]);
                    for (uint32_t j = 1U; j < nv_h; ++j)
                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(xh[j], xh[j]));
                    const HVX_Vector vinv = splat_f32(fast_rsqrtf(hsum_qf32_vec(acc) + p->eps));
                    for (uint32_t j = 0U; j < nv_h; ++j)
                        xh[j] = Q6_Vsf_vmpy_VsfVsf(xh[j], vinv);
                }
            }
        }
    }
}

static __attribute__((noinline)) void worker_deltanet_conv(hex2_hvx_pool_t *p, uint32_t tid) {
    switch (p->d_conv) {
        case 1: deltanet_conv_rows(p, tid, 1); break;
        case 2: deltanet_conv_rows(p, tid, 2); break;
        case 3: deltanet_conv_rows(p, tid, 3); break;
        case 4: deltanet_conv_rows(p, tid, 4); break;
        case 5: deltanet_conv_rows(p, tid, 5); break;
        case 6: deltanet_conv_rows(p, tid, 6); break;
        case 7: deltanet_conv_rows(p, tid, 7); break;
    }
}

/* DeltaNet Phase 2 (Decode / small-M): 1 HVX worker per head in the current wave.
 * State S_T[i][j] is stored transposed (row i = K/Q dim, col j = V/out dim = nv_h HVX vectors):
 *   - Eliminates ALL dh*2 horizontal reductions per token!
 *   - Pass 1: dot_k[0..nv_h-1] = sum_i S_T[i] * k[i] (pure Vqf32, zero sf conversions inside loop)
 *   - Pass 2: S_T[i] = decay*S_T[i] + delta*k[i], fused with out[0..nv_h-1] = sum_i S_T[i] * q[i]
 *   - Gated RMSNorm -> SLOT_XNORM (+ optional fused Q8_0 quant for ssm_out) or FP16 pf_a tiles. */
static inline __attribute__((always_inline))
void deltanet_step_head(hex2_hvx_pool_t *p, uint32_t tid, const uint32_t nv_h) {
    const uint32_t h = p->dn_h0 + tid;
    const uint32_t qk_h = h % p->dn_hk;
    const uint32_t dh = nv_h * 32U;
    const uint32_t nv_conv = p->K / 32U;
    const uint32_t nv_val = p->dn_hv * nv_h;
    const uint32_t ba_stride = HEX2_DELTANET_BA_STRIDE(p->dn_hv);
    const HVX_Vector *qkv = (const HVX_Vector *)p->src0;
    const HVX_Vector *z_all = (const HVX_Vector *)p->src1;
    const float *prm = p->beta;
    const float a_h = prm[h];
    const float dt_h = prm[p->dn_hv + h];
    const HVX_Vector *vnorm = (const HVX_Vector *)(prm + ba_stride);
    HVX_Vector *S = (HVX_Vector *)(p->dn_ssm_stage + tid * dh * dh);
    HVX_Vector *dst = (HVX_Vector *)p->dst;
    HVX_Vector *tiles = (HVX_Vector *)p->a_out;
    const uint32_t M = p->M;
    const uint32_t rows = tiles ? ((M + 31U) & ~31U) : M;
    const float scale = 1.0f / sqrtf((float)dh);
    const float inv_dh = 1.0f / (float)dh;
    const HVX_Vector vscale = splat_f32(scale);
    const uint32_t do_quant = (!tiles && p->dn_quant_ablk == 32U && nv_h == 4U) ? 1U : 0U;

    HVX_Vector even[8];
    for (uint32_t vi = 0U; vi < nv_h; ++vi) even[vi] = Q6_V_vzero();

    for (uint32_t m = 0U; m < rows; ++m) {
        HVX_Vector y_vec[8];
        if (m < M) {
            const HVX_Vector *q_ptr = qkv + m * nv_conv + qk_h * nv_h;
            const HVX_Vector *k_ptr = qkv + m * nv_conv + (p->dn_hk + qk_h) * nv_h;
            const HVX_Vector *v_ptr = qkv + m * nv_conv + (2U * p->dn_hk + h) * nv_h;
            const HVX_Vector *z_ptr = z_all + m * nv_val + h * nv_h;
            float q_loc[256] __attribute__((aligned(128)));
            float k_loc[256] __attribute__((aligned(128)));
            hvx_copy_to_scalar(q_loc, q_ptr, nv_h);
            hvx_copy_to_scalar(k_loc, k_ptr, nv_h);

            const float beta_raw = p->dn_ba[m * ba_stride + h];
            const float alpha_raw = p->dn_ba[m * ba_stride + p->dn_hv + h];
            const float beta = 1.0f / (1.0f + expf(-beta_raw));
            const float ax = alpha_raw + dt_h;
            const float sp = ax > 20.0f ? ax : log1pf(expf(ax));
            const HVX_Vector vdecay = splat_f32(expf(a_h * sp));
            const HVX_Vector vbeta = splat_f32(beta);

            /* Pass 1: dot_k = k @ S_T (factor decay outside inner loop) */
            HVX_Vector dk[8];
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) dk[vi] = Q6_V_vzero();
            for (uint32_t i = 0U; i < dh; ++i) {
                const HVX_Vector vki = splat_f32(k_loc[i]);
                const HVX_Vector *srow = S + i * nv_h;
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi)
                    dk[vi] = Q6_Vqf32_vadd_Vqf32Vqf32(dk[vi], Q6_Vqf32_vmpy_VsfVsf(srow[vi], vki));
            }
            HVX_Vector delta[8];
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                const HVX_Vector kd = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(dk[vi]), vdecay);
                delta[vi] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(v_ptr[vi], kd), vbeta);
            }

            /* Pass 2: S_T = decay*S_T + k^T*delta, fused with out = q @ S_T */
            HVX_Vector out_q[8];
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) out_q[vi] = Q6_V_vzero();
            for (uint32_t i = 0U; i < dh; ++i) {
                const HVX_Vector vki = splat_f32(k_loc[i]);
                const HVX_Vector vqi = splat_f32(q_loc[i]);
                HVX_Vector *srow = S + i * nv_h;
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                    const HVX_Vector r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(srow[vi], vdecay),
                        Q6_Vqf32_vmpy_VsfVsf(delta[vi], vki)));
                    srow[vi] = r;
                    out_q[vi] = Q6_Vqf32_vadd_Vqf32Vqf32(out_q[vi], Q6_Vqf32_vmpy_VsfVsf(r, vqi));
                }
            }

            /* Gated RMSNorm directly in registers */
            HVX_Vector ov[8];
            HVX_Vector ss_v = Q6_V_vzero();
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                ov[vi] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(out_q[vi]), vscale);
                ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(ov[vi], ov[vi]));
            }
            const HVX_Vector vinv = splat_f32(fast_rsqrtf(hsum_qf32_vec(ss_v) * inv_dh + p->eps));
            if (nv_h == 4U) {
                HVX_Vector ny[4];
                #pragma unroll
                for (uint32_t vi = 0U; vi < 4U; ++vi)
                    ny[vi] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ov[vi], vinv), vnorm[vi]);
                swiglu4(z_ptr, ny, y_vec);
                if (dst) {
                    #pragma unroll
                    for (uint32_t vi = 0U; vi < 4U; ++vi) dst[m * nv_val + h * 4U + vi] = y_vec[vi];
                }
            } else {
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                    const HVX_Vector ny = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ov[vi], vinv), vnorm[vi]);
                    y_vec[vi] = Q6_Vsf_vmpy_VsfVsf(ny, hvx_silu(z_ptr[vi]));
                    if (dst) dst[m * nv_val + h * nv_h + vi] = y_vec[vi];
                }
            }
            if (do_quant)
                quant_pack_store_blk(y_vec, m, h, 4U, p->act_stride, p->aq, p->as, p->asum16);
        } else {
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) y_vec[vi] = Q6_V_vzero();
        }
        if (tiles) {
            if (m & 1U) {
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                    const uint32_t vcol = h * nv_h + vi;
                    tiles[((m >> 5) * nv_val + vcol) * TILE_VECS + ((m & 31U) >> 1)] =
                        Q6_Vhf_vcvt_VsfVsf(even[vi], y_vec[vi]);
                }
            } else {
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi) even[vi] = y_vec[vi];
            }
        }
    }
}

/* DeltaNet Phase 2 (Decode / small-M, dh == 128): Per-head power-of-2 scaled FP16 state W_S[nt][kt][pr]
 * stored directly in 32 KiB HMX-aligned weight tile layout (per-head scales in p->dn_s_scales[h]).
 * Cuts DDR R+W bandwidth by 2x, VTCM loads/stores by 2x, and processes 2 rows per Q6_Wqf32_vmpy_VhfVhf! */
#define DN_FP16_HEAD_BYTES 32768U

/* Zero-spill noinline Pass 1 for DeltaNet M=1 FP16 decode: dk[0..3] = k @ W_S */
static __attribute__((noinline))
void dn_fp16_pass1_dotk(const HVX_Vector *__restrict W_S, const HVX_Vector *__restrict kh_pack,
                        HVX_Vector *__restrict dk_out) {
    const HVX_Vector vz = Q6_V_vzero();
    HVX_Vector dk0 = vz, dk1 = vz, dk2 = vz, dk3 = vz;
    for (uint32_t kt = 0U; kt < 4U; ++kt) {
        const HVX_Vector khp = kh_pack[kt];
        const HVX_Vector *w0 = W_S + kt * 16U;
        for (uint32_t pr = 0U; pr < 16U; ++pr) {
            const HVX_Vector vkh = broadcast_word(khp, pr * 4U);
            const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(w0[pr],       vkh);
            const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(w0[pr + 64U], vkh);
            const HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(w0[pr + 128U], vkh);
            const HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(w0[pr + 192U], vkh);
            dk0 = Q6_Vqf32_vadd_Vqf32Vqf32(dk0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0)));
            dk1 = Q6_Vqf32_vadd_Vqf32Vqf32(dk1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1)));
            dk2 = Q6_Vqf32_vadd_Vqf32Vqf32(dk2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2)));
            dk3 = Q6_Vqf32_vadd_Vqf32Vqf32(dk3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p3), Q6_V_hi_W(p3)));
        }
    }
    dk_out[0] = dk0; dk_out[1] = dk1; dk_out[2] = dk2; dk_out[3] = dk3;
}

/* Zero-spill noinline Pass 2 for DeltaNet M=1 FP16 decode (non-zero state path):
 * W_S = dec_eff * W_S + k^T * delta_s fused with out_q = q @ W_S (full FP32 decay). */
static __attribute__((noinline))
HVX_Vector dn_fp16_pass2_nonzero(HVX_Vector *__restrict W_S, const HVX_Vector *__restrict k_ptr,
                                 const HVX_Vector *__restrict qh_pack, const HVX_Vector *__restrict delta_s,
                                 HVX_Vector vdec_q, HVX_Vector *__restrict out_q_out) {
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector c_one_h = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector abs_h = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector d0 = delta_s[0], d1 = delta_s[1], d2 = delta_s[2], d3 = delta_s[3];
    HVX_Vector o0 = vz, o1 = vz, o2 = vz, o3 = vz;
    HVX_Vector amax_h = vz;
    for (uint32_t kt = 0U; kt < 4U; ++kt) {
        const HVX_Vector kvec = k_ptr[kt];
        const HVX_Vector qhp = qh_pack[kt];
        HVX_Vector *w0 = W_S + kt * 16U;
        for (uint32_t pr = 0U; pr < 16U; ++pr) {
            const HVX_Vector vk0 = broadcast_word(kvec, (2U * pr) * 4U);
            const HVX_Vector vk1 = broadcast_word(kvec, (2U * pr + 1U) * 4U);
            const HVX_Vector vqh = broadcast_word(qhp, pr * 4U);
            {
                const HVX_VectorPair sp = Q6_Wqf32_vmpy_VhfVhf(w0[pr], c_one_h);
                const HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sp), vdec_q), Q6_Vqf32_vmpy_VsfVsf(d0, vk0));
                const HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sp), vdec_q), Q6_Vqf32_vmpy_VsfVsf(d0, vk1));
                const HVX_Vector wn = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
                w0[pr] = wn;
                amax_h = Q6_Vhf_vmax_VhfVhf(amax_h, Q6_V_vand_VV(wn, abs_h));
                const HVX_VectorPair qp = Q6_Wqf32_vmpy_VhfVhf(wn, vqh);
                o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(qp), Q6_V_hi_W(qp)));
            }
            {
                const HVX_VectorPair sp = Q6_Wqf32_vmpy_VhfVhf(w0[pr + 64U], c_one_h);
                const HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sp), vdec_q), Q6_Vqf32_vmpy_VsfVsf(d1, vk0));
                const HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sp), vdec_q), Q6_Vqf32_vmpy_VsfVsf(d1, vk1));
                const HVX_Vector wn = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
                w0[pr + 64U] = wn;
                amax_h = Q6_Vhf_vmax_VhfVhf(amax_h, Q6_V_vand_VV(wn, abs_h));
                const HVX_VectorPair qp = Q6_Wqf32_vmpy_VhfVhf(wn, vqh);
                o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(qp), Q6_V_hi_W(qp)));
            }
            {
                const HVX_VectorPair sp = Q6_Wqf32_vmpy_VhfVhf(w0[pr + 128U], c_one_h);
                const HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sp), vdec_q), Q6_Vqf32_vmpy_VsfVsf(d2, vk0));
                const HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sp), vdec_q), Q6_Vqf32_vmpy_VsfVsf(d2, vk1));
                const HVX_Vector wn = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
                w0[pr + 128U] = wn;
                amax_h = Q6_Vhf_vmax_VhfVhf(amax_h, Q6_V_vand_VV(wn, abs_h));
                const HVX_VectorPair qp = Q6_Wqf32_vmpy_VhfVhf(wn, vqh);
                o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(qp), Q6_V_hi_W(qp)));
            }
            {
                const HVX_VectorPair sp = Q6_Wqf32_vmpy_VhfVhf(w0[pr + 192U], c_one_h);
                const HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sp), vdec_q), Q6_Vqf32_vmpy_VsfVsf(d3, vk0));
                const HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sp), vdec_q), Q6_Vqf32_vmpy_VsfVsf(d3, vk1));
                const HVX_Vector wn = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
                w0[pr + 192U] = wn;
                amax_h = Q6_Vhf_vmax_VhfVhf(amax_h, Q6_V_vand_VV(wn, abs_h));
                const HVX_VectorPair qp = Q6_Wqf32_vmpy_VhfVhf(wn, vqh);
                o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(qp), Q6_V_hi_W(qp)));
            }
        }
    }
    out_q_out[0] = o0; out_q_out[1] = o1; out_q_out[2] = o2; out_q_out[3] = o3;
    return amax_h;
}

/* Zero-spill noinline Pass 2 for initial zero-state token */
static __attribute__((noinline))
HVX_Vector dn_fp16_pass2_zero(HVX_Vector *__restrict W_S, const HVX_Vector *__restrict k_ptr,
                              const HVX_Vector *__restrict qh_pack, const HVX_Vector *__restrict delta_s,
                              HVX_Vector *__restrict out_q_out) {
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector abs_h = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector d0 = delta_s[0], d1 = delta_s[1], d2 = delta_s[2], d3 = delta_s[3];
    HVX_Vector o0 = vz, o1 = vz, o2 = vz, o3 = vz;
    HVX_Vector amax_h = vz;
    #pragma clang loop unroll(disable)
    for (uint32_t kt = 0U; kt < 4U; ++kt) {
        const HVX_Vector kvec = k_ptr[kt];
        const HVX_Vector qhp = qh_pack[kt];
        HVX_Vector *w0 = W_S + kt * 16U;
        #pragma clang loop unroll(disable)
        for (uint32_t pr = 0U; pr < 16U; ++pr) {
            const HVX_Vector vk0 = broadcast_word(kvec, (2U * pr) * 4U);
            const HVX_Vector vk1 = broadcast_word(kvec, (2U * pr + 1U) * 4U);
            const HVX_Vector vqh = broadcast_word(qhp, pr * 4U);
            {
                const HVX_Vector wn = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(d0, vk1), Q6_Vqf32_vmpy_VsfVsf(d0, vk0)));
                w0[pr] = wn;
                amax_h = Q6_Vhf_vmax_VhfVhf(amax_h, Q6_V_vand_VV(wn, abs_h));
                const HVX_VectorPair qp = Q6_Wqf32_vmpy_VhfVhf(wn, vqh);
                o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(qp), Q6_V_hi_W(qp)));
            }
            {
                const HVX_Vector wn = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(d1, vk1), Q6_Vqf32_vmpy_VsfVsf(d1, vk0)));
                w0[pr + 64U] = wn;
                amax_h = Q6_Vhf_vmax_VhfVhf(amax_h, Q6_V_vand_VV(wn, abs_h));
                const HVX_VectorPair qp = Q6_Wqf32_vmpy_VhfVhf(wn, vqh);
                o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(qp), Q6_V_hi_W(qp)));
            }
            {
                const HVX_Vector wn = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(d2, vk1), Q6_Vqf32_vmpy_VsfVsf(d2, vk0)));
                w0[pr + 128U] = wn;
                amax_h = Q6_Vhf_vmax_VhfVhf(amax_h, Q6_V_vand_VV(wn, abs_h));
                const HVX_VectorPair qp = Q6_Wqf32_vmpy_VhfVhf(wn, vqh);
                o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(qp), Q6_V_hi_W(qp)));
            }
            {
                const HVX_Vector wn = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(d3, vk1), Q6_Vqf32_vmpy_VsfVsf(d3, vk0)));
                w0[pr + 192U] = wn;
                amax_h = Q6_Vhf_vmax_VhfVhf(amax_h, Q6_V_vand_VV(wn, abs_h));
                const HVX_VectorPair qp = Q6_Wqf32_vmpy_VhfVhf(wn, vqh);
                o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(qp), Q6_V_hi_W(qp)));
            }
        }
    }
    out_q_out[0] = o0; out_q_out[1] = o1; out_q_out[2] = o2; out_q_out[3] = o3;
    return amax_h;
}

static __attribute__((noinline))
void deltanet_step_head_fp16(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t nv_conv = p->K / 32U;
    const uint32_t nv_val = p->dn_hv * 4U;
    const uint32_t ba_stride = HEX2_DELTANET_BA_STRIDE(p->dn_hv);
    const HVX_Vector *qkv = (const HVX_Vector *)p->src0;
    const HVX_Vector *z_all = (const HVX_Vector *)p->src1;
    const float *prm = p->beta;
    const HVX_Vector *vnorm = (const HVX_Vector *)(prm + ba_stride);
    HVX_Vector *dst = (HVX_Vector *)p->dst;
    HVX_Vector *tiles = (HVX_Vector *)p->a_out;
    const uint32_t M = p->M;
    const uint32_t rows = tiles ? ((M + 31U) & ~31U) : M;
    const float scale = 1.0f / sqrtf(128.0f);
    const float inv_dh = 1.0f / 128.0f;
    const uint32_t do_quant = (!tiles && p->dn_quant_ablk == 32U) ? 1U : 0U;
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector abs_f = Q6_V_vsplat_R(0x7FFFFFFF);

    for (uint32_t bi = tid; bi < p->dn_wave_heads; bi += p->n_workers) {
        const uint32_t h = p->dn_h0 + bi;
        const uint32_t qk_h = h % p->dn_hk;
        const float a_h = prm[h];
        const float dt_h = prm[p->dn_hv + h];
        HVX_Vector *W_S = (HVX_Vector *)((uint8_t *)p->dn_ssm_stage + (size_t)bi * DN_FP16_HEAD_BYTES);
        float s_scale = p->dn_s_scales[h];
        HVX_Vector even[4] = { vz, vz, vz, vz };

        for (uint32_t m = 0U; m < rows; ++m) {
            HVX_Vector y_vec[4];
            if (m < M) {
                const HVX_Vector *q_ptr = qkv + m * nv_conv + qk_h * 4U;
                const HVX_Vector *k_ptr = qkv + m * nv_conv + (p->dn_hk + qk_h) * 4U;
                const HVX_Vector *v_ptr = qkv + m * nv_conv + (2U * p->dn_hk + h) * 4U;
                const HVX_Vector *z_ptr = z_all + m * nv_val + h * 4U;

                const float beta_raw = p->dn_ba[m * ba_stride + h];
                const float alpha_raw = p->dn_ba[m * ba_stride + p->dn_hv + h];
                const float beta = 1.0f / (1.0f + expf(-beta_raw));
                const float ax = alpha_raw + dt_h;
                const float sp = ax > 20.0f ? ax : log1pf(expf(ax));
                const float decay = expf(a_h * sp);
                const HVX_Vector vbeta = splat_f32(beta);

                /* Pre-pack K and Q into paired-row FP16 vectors [fp16(x[2*pr]), fp16(x[2*pr+1])] per kt */
                HVX_Vector kh_pack[4] __attribute__((aligned(128)));
                HVX_Vector qh_pack[4] __attribute__((aligned(128)));
                #pragma unroll
                for (uint32_t kt = 0U; kt < 4U; ++kt) {
                    const HVX_VectorPair kd = Q6_W_vdeal_VVR(k_ptr[kt], k_ptr[kt], -4);
                    kh_pack[kt] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(kd), Q6_V_hi_W(kd));
                    const HVX_VectorPair qd = Q6_W_vdeal_VVR(q_ptr[kt], q_ptr[kt], -4);
                    qh_pack[kt] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(qd), Q6_V_hi_W(qd));
                }

                const int was_zero = (s_scale == 0.0f);
                HVX_Vector delta[4];
                if (was_zero) {
                    #pragma unroll
                    for (uint32_t nt = 0U; nt < 4U; ++nt) delta[nt] = Q6_Vsf_vmpy_VsfVsf(v_ptr[nt], vbeta);
                } else {
                    HVX_Vector dk[4] __attribute__((aligned(128)));
                    dn_fp16_pass1_dotk(W_S, kh_pack, dk);
                    const HVX_Vector vdec_s = splat_f32(decay * s_scale);
                    #pragma unroll
                    for (uint32_t nt = 0U; nt < 4U; ++nt) {
                        const HVX_Vector kd = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(dk[nt]), vdec_s);
                        delta[nt] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(v_ptr[nt], kd), vbeta);
                    }
                }

                /* Choose safe write scale before Pass 2 (prevents FP16 overflow with zero extra pass!) */
                const HVX_Vector dm01 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(delta[0], abs_f), Q6_V_vand_VV(delta[1], abs_f));
                const HVX_Vector dm23 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(delta[2], abs_f), Q6_V_vand_VV(delta[3], abs_f));
                const float d_amax = hmax_f32_vec(Q6_Vsf_vmax_VsfVsf(dm01, dm23));
                float new_s = was_zero ? pow2_scale(d_amax) : s_scale;
                if (!was_zero && d_amax > 16.0f * new_s) new_s = pow2_scale(d_amax);
                const HVX_Vector vinv_ns = splat_f32(1.0f / new_s);
                HVX_Vector delta_s[4] __attribute__((aligned(128)));
                #pragma unroll
                for (uint32_t nt = 0U; nt < 4U; ++nt) delta_s[nt] = Q6_Vsf_vmpy_VsfVsf(delta[nt], vinv_ns);

                HVX_Vector out_q[4] __attribute__((aligned(128)));
                HVX_Vector amax_h;
                if (was_zero) {
                    amax_h = dn_fp16_pass2_zero(W_S, k_ptr, qh_pack, delta_s, out_q);
                } else {
                    const HVX_Vector vdec_q = Q6_Vqf32_vadd_VsfVsf(splat_f32(decay * (s_scale / new_s)), vz);
                    amax_h = dn_fp16_pass2_nonzero(W_S, k_ptr, qh_pack, delta_s, vdec_q, out_q);
                }
                s_scale = new_s;

                /* Rare power-of-2 hygiene rescale if state grew/shrank outside [0.5, 256] */
                const HVX_VectorPair amf = Q6_Wsf_vcvt_Vhf(amax_h);
                const float amax_scaled = hmax_f32_vec(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(amf), Q6_V_hi_W(amf)));
                if (__builtin_expect(amax_scaled > 256.0f || (amax_scaled > 1.0e-5f && amax_scaled < 0.5f), 0)) {
                    const float opt_s = pow2_scale(amax_scaled * s_scale);
                    if (opt_s != s_scale) {
                        dn_fp16_rescale_state(W_S, s_scale / opt_s);
                        s_scale = opt_s;
                    }
                }

                /* Gated RMSNorm directly in registers */
                const HVX_Vector vout_s = splat_f32(scale * new_s);
                HVX_Vector ov[4];
                HVX_Vector ss_v = vz;
                #pragma unroll
                for (uint32_t nt = 0U; nt < 4U; ++nt) {
                    ov[nt] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(out_q[nt]), vout_s);
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(ov[nt], ov[nt]));
                }
                const HVX_Vector vinv = splat_f32(fast_rsqrtf(hsum_qf32_vec(ss_v) * inv_dh + p->eps));
                HVX_Vector ny[4];
                #pragma unroll
                for (uint32_t nt = 0U; nt < 4U; ++nt)
                    ny[nt] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ov[nt], vinv), vnorm[nt]);
                swiglu4(z_ptr, ny, y_vec);
                if (dst) {
                    #pragma unroll
                    for (uint32_t nt = 0U; nt < 4U; ++nt) dst[m * nv_val + h * 4U + nt] = y_vec[nt];
                }
                if (do_quant)
                    quant_pack_store_blk(y_vec, m, h, 4U, p->act_stride, p->aq, p->as, p->asum16);
            } else {
                #pragma unroll
                for (uint32_t nt = 0U; nt < 4U; ++nt) y_vec[nt] = vz;
            }
            if (tiles) {
                if (m & 1U) {
                    #pragma unroll
                    for (uint32_t nt = 0U; nt < 4U; ++nt) {
                        const uint32_t vcol = h * 4U + nt;
                        tiles[((m >> 5) * nv_val + vcol) * TILE_VECS + ((m & 31U) >> 1)] =
                            Q6_Vhf_vcvt_VsfVsf(even[nt], y_vec[nt]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t nt = 0U; nt < 4U; ++nt) even[nt] = y_vec[nt];
                }
            }
        }
        if (!p->skip_state_write) p->dn_s_scales[h] = s_scale;
    }
}

static __attribute__((noinline)) void worker_deltanet_step(hex2_hvx_pool_t *p, uint32_t tid) {
    if (tid >= p->dn_wave_heads) return;
    const uint32_t nv_h = p->dn_dh / 32U;
    if (nv_h == 4U) deltanet_step_head_fp16(p, tid);
    else deltanet_step_head(p, tid, nv_h);
}

/* DeltaNet Phase 2 (Chunkwise WY-form FP32 Prefill, C <= 32):
 * Exact mathematical equivalence to token-by-token recurrence while cutting S_T VTCM passes by 16x-32x!
 *   1. Precompute G_t, exp(G_t), and exact decay triangle dec[t][u] = exp(G_t - G_u) (32 expf calls).
 *   2. 4-token register-blocked GEMM: KS = K @ S_T, QS = Q @ S_T into idle VTCM pf_e[0].
 *   3. Forward-substitute (I + A) W_delta = diag(beta)*(V - diag(expG)*KS) in-place.
 *   4. Compute O_t = scale*(expG_t*QS_t + sum_{u<=t} dec[t][u]*(q_t.k_u)*W_delta[u]) + gated RMSNorm -> FP16 pf_a.
 *   5. Single-pass state update: S_T = expG[C-1]*S_T + K_dec^T @ W_delta. */
static inline __attribute__((always_inline))
void deltanet_chunk_head(hex2_hvx_pool_t *p, uint32_t tid, const uint32_t nv_h) {
    const uint32_t h = p->dn_h0 + tid;
    const uint32_t qk_h = h % p->dn_hk;
    const uint32_t dh = nv_h * 32U;
    const uint32_t nv_conv = p->K / 32U;
    const uint32_t nv_val = p->dn_hv * nv_h;
    const uint32_t ba_stride = HEX2_DELTANET_BA_STRIDE(p->dn_hv);
    const HVX_Vector *qkv = (const HVX_Vector *)p->src0;
    const HVX_Vector *z_all = (const HVX_Vector *)p->src1;
    const float *prm = p->beta;
    const float a_h = prm[h];
    const float dt_h = prm[p->dn_hv + h];
    const HVX_Vector *vnorm = (const HVX_Vector *)(prm + ba_stride);
    HVX_Vector *S = (HVX_Vector *)(p->dn_ssm_stage + tid * dh * dh);
    HVX_Vector *tiles = (HVX_Vector *)p->a_out;
    const uint32_t M = p->M;
    const uint32_t rows_pad = (M + 31U) & ~31U;
    const float scale = 1.0f / sqrtf((float)dh);
    const float inv_dh = 1.0f / (float)dh;
    const HVX_Vector vscale = splat_f32(scale);

    /* Per-worker VTCM chunk matrices inside idle pf_e[0]: KS, QS, WD ([32 x nv_h] HVX_Vectors each) */
    HVX_Vector *vtcm_base = (HVX_Vector *)(p->dn_chunk_scratch + (size_t)tid * 3U * 32U * dh * 4U);
    HVX_Vector *KS = vtcm_base;
    HVX_Vector *QS = vtcm_base + 32U * nv_h;
    HVX_Vector *WD = vtcm_base + 64U * nv_h;

    /* Per-worker cached DDR scratch: k_ddr[32 x dh] and q_ddr[32 x dh] (reused as kd_T[dh x 32] in Step 5) */
    float *k_ddr = p->dn_ddr_scratch + (size_t)tid * 2U * 32U * dh;
    float *q_ddr = k_ddr + 32U * dh;

    HVX_Vector even[8];
    #pragma unroll
    for (uint32_t vi = 0U; vi < nv_h; ++vi) even[vi] = Q6_V_vzero();

    for (uint32_t m0 = 0U; m0 < M; m0 += 32U) {
        const uint32_t C = (M - m0 < 32U) ? (M - m0) : 32U;
        float beta_t[32], expG[32], dec[32][32];
        float g_cum = 0.0f;
        for (uint32_t t = 0U; t < C; ++t) {
            const uint32_t mt = m0 + t;
            const float beta_raw = p->dn_ba[mt * ba_stride + h];
            const float alpha_raw = p->dn_ba[mt * ba_stride + p->dn_hv + h];
            beta_t[t] = 1.0f / (1.0f + expf(-beta_raw));
            const float ax = alpha_raw + dt_h;
            const float g_t = a_h * (ax > 20.0f ? ax : log1pf(expf(ax)));
            const float sd = expf(g_t);
            g_cum += g_t;
            expG[t] = expf(g_cum);
            dec[t][t] = 1.0f;
            for (uint32_t u = 0U; u < t; ++u) dec[t][u] = dec[t - 1U][u] * sd;
            hvx_copy_to_scalar(k_ddr + t * dh, qkv + mt * nv_conv + (p->dn_hk + qk_h) * nv_h, nv_h);
            hvx_copy_to_scalar(q_ddr + t * dh, qkv + mt * nv_conv + qk_h * nv_h, nv_h);
        }

        /* Step 2: 4-token register-blocked KS = K @ S_T and QS = Q @ S_T */
        for (uint32_t t0 = 0U; t0 < C; t0 += 4U) {
            const uint32_t nt = (C - t0 < 4U) ? (C - t0) : 4U;
            if (nt == 4U && nv_h == 4U) {
                HVX_Vector a00 = Q6_V_vzero(), a01 = Q6_V_vzero(), a02 = Q6_V_vzero(), a03 = Q6_V_vzero();
                HVX_Vector a10 = Q6_V_vzero(), a11 = Q6_V_vzero(), a12 = Q6_V_vzero(), a13 = Q6_V_vzero();
                HVX_Vector a20 = Q6_V_vzero(), a21 = Q6_V_vzero(), a22 = Q6_V_vzero(), a23 = Q6_V_vzero();
                HVX_Vector a30 = Q6_V_vzero(), a31 = Q6_V_vzero(), a32 = Q6_V_vzero(), a33 = Q6_V_vzero();
                const float *k0 = k_ddr + (t0 + 0U) * 128U, *k1 = k_ddr + (t0 + 1U) * 128U;
                const float *k2 = k_ddr + (t0 + 2U) * 128U, *k3 = k_ddr + (t0 + 3U) * 128U;
                for (uint32_t i = 0U; i < 128U; ++i) {
                    const HVX_Vector *sr = S + i * 4U;
                    const HVX_Vector s0 = sr[0], s1 = sr[1], s2 = sr[2], s3 = sr[3];
                    const HVX_Vector vk0 = splat_f32(k0[i]), vk1 = splat_f32(k1[i]);
                    const HVX_Vector vk2 = splat_f32(k2[i]), vk3 = splat_f32(k3[i]);
                    a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(s0, vk0));
                    a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(s1, vk0));
                    a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_Vqf32_vmpy_VsfVsf(s2, vk0));
                    a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_Vqf32_vmpy_VsfVsf(s3, vk0));
                    a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(s0, vk1));
                    a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(s1, vk1));
                    a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_Vqf32_vmpy_VsfVsf(s2, vk1));
                    a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_Vqf32_vmpy_VsfVsf(s3, vk1));
                    a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(s0, vk2));
                    a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(s1, vk2));
                    a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_Vqf32_vmpy_VsfVsf(s2, vk2));
                    a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_Vqf32_vmpy_VsfVsf(s3, vk2));
                    a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(s0, vk3));
                    a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(s1, vk3));
                    a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_Vqf32_vmpy_VsfVsf(s2, vk3));
                    a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_Vqf32_vmpy_VsfVsf(s3, vk3));
                }
                KS[(t0 + 0U) * 4U + 0U] = Q6_Vsf_equals_Vqf32(a00); KS[(t0 + 0U) * 4U + 1U] = Q6_Vsf_equals_Vqf32(a01);
                KS[(t0 + 0U) * 4U + 2U] = Q6_Vsf_equals_Vqf32(a02); KS[(t0 + 0U) * 4U + 3U] = Q6_Vsf_equals_Vqf32(a03);
                KS[(t0 + 1U) * 4U + 0U] = Q6_Vsf_equals_Vqf32(a10); KS[(t0 + 1U) * 4U + 1U] = Q6_Vsf_equals_Vqf32(a11);
                KS[(t0 + 1U) * 4U + 2U] = Q6_Vsf_equals_Vqf32(a12); KS[(t0 + 1U) * 4U + 3U] = Q6_Vsf_equals_Vqf32(a13);
                KS[(t0 + 2U) * 4U + 0U] = Q6_Vsf_equals_Vqf32(a20); KS[(t0 + 2U) * 4U + 1U] = Q6_Vsf_equals_Vqf32(a21);
                KS[(t0 + 2U) * 4U + 2U] = Q6_Vsf_equals_Vqf32(a22); KS[(t0 + 2U) * 4U + 3U] = Q6_Vsf_equals_Vqf32(a23);
                KS[(t0 + 3U) * 4U + 0U] = Q6_Vsf_equals_Vqf32(a30); KS[(t0 + 3U) * 4U + 1U] = Q6_Vsf_equals_Vqf32(a31);
                KS[(t0 + 3U) * 4U + 2U] = Q6_Vsf_equals_Vqf32(a32); KS[(t0 + 3U) * 4U + 3U] = Q6_Vsf_equals_Vqf32(a33);

                a00 = a01 = a02 = a03 = a10 = a11 = a12 = a13 = Q6_V_vzero();
                a20 = a21 = a22 = a23 = a30 = a31 = a32 = a33 = Q6_V_vzero();
                const float *q0 = q_ddr + (t0 + 0U) * 128U, *q1 = q_ddr + (t0 + 1U) * 128U;
                const float *q2 = q_ddr + (t0 + 2U) * 128U, *q3 = q_ddr + (t0 + 3U) * 128U;
                for (uint32_t i = 0U; i < 128U; ++i) {
                    const HVX_Vector *sr = S + i * 4U;
                    const HVX_Vector s0 = sr[0], s1 = sr[1], s2 = sr[2], s3 = sr[3];
                    const HVX_Vector vq0 = splat_f32(q0[i]), vq1 = splat_f32(q1[i]);
                    const HVX_Vector vq2 = splat_f32(q2[i]), vq3 = splat_f32(q3[i]);
                    a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(s0, vq0));
                    a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(s1, vq0));
                    a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_Vqf32_vmpy_VsfVsf(s2, vq0));
                    a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_Vqf32_vmpy_VsfVsf(s3, vq0));
                    a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(s0, vq1));
                    a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(s1, vq1));
                    a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_Vqf32_vmpy_VsfVsf(s2, vq1));
                    a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_Vqf32_vmpy_VsfVsf(s3, vq1));
                    a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(s0, vq2));
                    a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(s1, vq2));
                    a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_Vqf32_vmpy_VsfVsf(s2, vq2));
                    a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_Vqf32_vmpy_VsfVsf(s3, vq2));
                    a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(s0, vq3));
                    a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(s1, vq3));
                    a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_Vqf32_vmpy_VsfVsf(s2, vq3));
                    a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_Vqf32_vmpy_VsfVsf(s3, vq3));
                }
                QS[(t0 + 0U) * 4U + 0U] = Q6_Vsf_equals_Vqf32(a00); QS[(t0 + 0U) * 4U + 1U] = Q6_Vsf_equals_Vqf32(a01);
                QS[(t0 + 0U) * 4U + 2U] = Q6_Vsf_equals_Vqf32(a02); QS[(t0 + 0U) * 4U + 3U] = Q6_Vsf_equals_Vqf32(a03);
                QS[(t0 + 1U) * 4U + 0U] = Q6_Vsf_equals_Vqf32(a10); QS[(t0 + 1U) * 4U + 1U] = Q6_Vsf_equals_Vqf32(a11);
                QS[(t0 + 1U) * 4U + 2U] = Q6_Vsf_equals_Vqf32(a12); QS[(t0 + 1U) * 4U + 3U] = Q6_Vsf_equals_Vqf32(a13);
                QS[(t0 + 2U) * 4U + 0U] = Q6_Vsf_equals_Vqf32(a20); QS[(t0 + 2U) * 4U + 1U] = Q6_Vsf_equals_Vqf32(a21);
                QS[(t0 + 2U) * 4U + 2U] = Q6_Vsf_equals_Vqf32(a22); QS[(t0 + 2U) * 4U + 3U] = Q6_Vsf_equals_Vqf32(a23);
                QS[(t0 + 3U) * 4U + 0U] = Q6_Vsf_equals_Vqf32(a30); QS[(t0 + 3U) * 4U + 1U] = Q6_Vsf_equals_Vqf32(a31);
                QS[(t0 + 3U) * 4U + 2U] = Q6_Vsf_equals_Vqf32(a32); QS[(t0 + 3U) * 4U + 3U] = Q6_Vsf_equals_Vqf32(a33);
            } else {
                for (uint32_t r = 0U; r < nt; ++r) {
                    const uint32_t t = t0 + r;
                    HVX_Vector ak[8], aq[8];
                    #pragma unroll
                    for (uint32_t vi = 0U; vi < nv_h; ++vi) ak[vi] = aq[vi] = Q6_V_vzero();
                    const float *kt = k_ddr + t * dh, *qt = q_ddr + t * dh;
                    for (uint32_t i = 0U; i < dh; ++i) {
                        const HVX_Vector *sr = S + i * nv_h;
                        const HVX_Vector vk = splat_f32(kt[i]), vq = splat_f32(qt[i]);
                        #pragma unroll
                        for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                            ak[vi] = Q6_Vqf32_vadd_Vqf32Vqf32(ak[vi], Q6_Vqf32_vmpy_VsfVsf(sr[vi], vk));
                            aq[vi] = Q6_Vqf32_vadd_Vqf32Vqf32(aq[vi], Q6_Vqf32_vmpy_VsfVsf(sr[vi], vq));
                        }
                    }
                    #pragma unroll
                    for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                        KS[t * nv_h + vi] = Q6_Vsf_equals_Vqf32(ak[vi]);
                        QS[t * nv_h + vi] = Q6_Vsf_equals_Vqf32(aq[vi]);
                    }
                }
            }
        }

        /* Step 3: Solve (I + A) W_delta = diag(beta) * (V - diag(expG) * KS) in-place in WD */
        for (uint32_t t = 0U; t < C; ++t) {
            const uint32_t mt = m0 + t;
            const HVX_Vector *vt = qkv + mt * nv_conv + (2U * p->dn_hk + h) * nv_h;
            const HVX_Vector *kt = qkv + mt * nv_conv + (p->dn_hk + qk_h) * nv_h;
            const HVX_Vector vbt = splat_f32(beta_t[t]), veg = splat_f32(expG[t]);
            HVX_Vector w[8];
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                const HVX_Vector rhs = Q6_Vsf_vsub_VsfVsf(vt[vi], Q6_Vsf_vmpy_VsfVsf(KS[t * nv_h + vi], veg));
                w[vi] = Q6_Vqf32_vmpy_VsfVsf(rhs, vbt);
            }
            for (uint32_t u = 0U; u < t; ++u) {
                const HVX_Vector *ku = qkv + (m0 + u) * nv_conv + (p->dn_hk + qk_h) * nv_h;
                HVX_Vector dkk = Q6_Vqf32_vmpy_VsfVsf(kt[0], ku[0]);
                #pragma unroll
                for (uint32_t vi = 1U; vi < nv_h; ++vi)
                    dkk = Q6_Vqf32_vadd_Vqf32Vqf32(dkk, Q6_Vqf32_vmpy_VsfVsf(kt[vi], ku[vi]));
                const HVX_Vector va = splat_f32(-beta_t[t] * dec[t][u] * hsum_qf32_vec(dkk));
                const HVX_Vector *wu = WD + u * nv_h;
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi)
                    w[vi] = Q6_Vqf32_vadd_Vqf32Vqf32(w[vi], Q6_Vqf32_vmpy_VsfVsf(wu[vi], va));
            }
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) WD[t * nv_h + vi] = Q6_Vsf_equals_Vqf32(w[vi]);
        }

        /* Step 4: Output O_t = scale*(expG_t*QS_t + sum_{u<=t} dec[t][u]*(q_t.k_u)*WD_u) + gated RMSNorm -> pf_a */
        for (uint32_t t = 0U; t < C; ++t) {
            const uint32_t mt = m0 + t;
            const HVX_Vector *qt = qkv + mt * nv_conv + qk_h * nv_h;
            const HVX_Vector *zt = z_all + mt * nv_val + h * nv_h;
            const HVX_Vector veg = splat_f32(expG[t]);
            HVX_Vector oq[8];
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi)
                oq[vi] = Q6_Vqf32_vmpy_VsfVsf(QS[t * nv_h + vi], veg);
            for (uint32_t u = 0U; u <= t; ++u) {
                const HVX_Vector *ku = qkv + (m0 + u) * nv_conv + (p->dn_hk + qk_h) * nv_h;
                HVX_Vector dqk = Q6_Vqf32_vmpy_VsfVsf(qt[0], ku[0]);
                #pragma unroll
                for (uint32_t vi = 1U; vi < nv_h; ++vi)
                    dqk = Q6_Vqf32_vadd_Vqf32Vqf32(dqk, Q6_Vqf32_vmpy_VsfVsf(qt[vi], ku[vi]));
                const HVX_Vector vp = splat_f32(dec[t][u] * hsum_qf32_vec(dqk));
                const HVX_Vector *wu = WD + u * nv_h;
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi)
                    oq[vi] = Q6_Vqf32_vadd_Vqf32Vqf32(oq[vi], Q6_Vqf32_vmpy_VsfVsf(wu[vi], vp));
            }
            HVX_Vector ov[8];
            HVX_Vector ss_v = Q6_V_vzero();
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                ov[vi] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oq[vi]), vscale);
                ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(ov[vi], ov[vi]));
            }
            const HVX_Vector vinv = splat_f32(1.0f / sqrtf(hsum_qf32_vec(ss_v) * inv_dh + p->eps));
            HVX_Vector y_vec[8];
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                const HVX_Vector ny = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ov[vi], vinv), vnorm[vi]);
                y_vec[vi] = Q6_Vsf_vmpy_VsfVsf(ny, hvx_silu(zt[vi]));
            }
            if (mt & 1U) {
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                    const uint32_t vcol = h * nv_h + vi;
                    tiles[((mt >> 5) * nv_val + vcol) * TILE_VECS + ((mt & 31U) >> 1)] =
                        Q6_Vhf_vcvt_VsfVsf(even[vi], y_vec[vi]);
                }
            } else {
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi) even[vi] = y_vec[vi];
            }
        }

        /* Step 5: Single-pass state update S_T = expG[C-1]*S_T + K_dec^T @ WD */
        if (p->skip_state_write && m0 + C >= M) break;
        /* Transpose K_dec into q_ddr (dead after Step 4) for contiguous L1 reads */
        float *kd_T = q_ddr;
        for (uint32_t i = 0U; i < dh; ++i) {
            float *dst_i = kd_T + i * 32U;
            for (uint32_t t = 0U; t < C; ++t) dst_i[t] = k_ddr[t * dh + i] * dec[C - 1U][t];
        }
        const HVX_Vector vdec_all = splat_f32(expG[C - 1U]);
        for (uint32_t i = 0U; i < dh; ++i) {
            HVX_Vector *srow = S + i * nv_h;
            HVX_Vector a[8];
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) a[vi] = Q6_Vqf32_vmpy_VsfVsf(srow[vi], vdec_all);
            const float *kdi = kd_T + i * 32U;
            for (uint32_t t = 0U; t < C; ++t) {
                const HVX_Vector vk = splat_f32(kdi[t]);
                const HVX_Vector *wt = WD + t * nv_h;
                #pragma unroll
                for (uint32_t vi = 0U; vi < nv_h; ++vi)
                    a[vi] = Q6_Vqf32_vadd_Vqf32Vqf32(a[vi], Q6_Vqf32_vmpy_VsfVsf(wt[vi], vk));
            }
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) srow[vi] = Q6_Vsf_equals_Vqf32(a[vi]);
        }
    }

    /* Zero-pad any remaining HMX tile rows in [M .. rows_pad) */
    const HVX_Vector vz = Q6_V_vzero();
    for (uint32_t m = M; m < rows_pad; ++m) {
        if (m & 1U) {
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) {
                const uint32_t vcol = h * nv_h + vi;
                tiles[((m >> 5) * nv_val + vcol) * TILE_VECS + ((m & 31U) >> 1)] =
                    Q6_Vhf_vcvt_VsfVsf(even[vi], vz);
            }
        } else {
            #pragma unroll
            for (uint32_t vi = 0U; vi < nv_h; ++vi) even[vi] = vz;
        }
    }
}

static __attribute__((noinline)) void worker_deltanet_chunk(hex2_hvx_pool_t *p, uint32_t tid) {
    if (tid >= p->dn_wave_heads) return;
    const uint32_t nv_h = p->dn_dh / 32U;
    if (nv_h == 4U) deltanet_chunk_head(p, tid, 4U);
    else deltanet_chunk_head(p, tid, nv_h);
}

/* ============================================================================
 * HMX-Accelerated Chunkwise WY-Form DeltaNet Prefill (dh = 128, C <= 32)
 * Per-head VTCM tile layout inside idle pf_e[0] (42 tiles = 84 KiB per head):
 *   [ 0.. 3] A_K   (Pass 1) / C_WD   (Pass 2)
 *   [ 4.. 7] A_Q   (Pass 1) / C_OI   (Pass 2)
 *   [ 8..23] W_S   (Pass 1) / C_DS   (Pass 2)
 *   [24..27] W_KT  (Pass 1)
 *   [28..31] A_KD_T(Pass 2)
 *   [32..35] C_KS  (Pass 1) / W_BRHS (Pass 2)
 *   [36..39] C_QS  (live Pass 1 -> OUT)
 *   [40]     C_KK  (Pass 1) / A_T    (Pass 2)
 *   [41]     C_QK  (Pass 1) / A_P    (Pass 2)
 * Per-head cached DDR scratch (8192 floats = 32 KiB per worker):
 *   [0..1023]    KK[32][32] / T[32][32]
 *   [1024..2047] QK[32][32] / P[32][32]
 *   [2048..3071] dec[32][32]
 *   [3072..3103] beta_t[32]
 *   [3104..3135] expG[32]
 * ============================================================================ */
#define DN_HMX_HEAD_BYTES (42U * HEX2_HMX_TILE_BYTES)
#define DN_HMX_QK_BYTES   (14U * HEX2_HMX_TILE_BYTES)

static __attribute__((noinline)) void worker_deltanet_hmx_prep(hex2_hvx_pool_t *p, uint32_t tid) {
    if (tid >= p->dn_wave_heads) return;
    const uint32_t h = p->dn_h0 + tid;
    const uint32_t qk_h = h % p->dn_hk;
    const uint32_t m0 = p->dn_m0, C = p->dn_c;
    const uint32_t slot = p->dn_slot;
    const uint32_t sidx = slot * 4U + tid;
    const uint32_t nv_conv = p->K / 32U;
    const uint32_t ba_stride = HEX2_DELTANET_BA_STRIDE(p->dn_hv);
    const HVX_Vector *qkv = (const HVX_Vector *)p->src0;
    const float *prm = p->beta;
    const float a_h = prm[h], dt_h = prm[p->dn_hv + h];
    uint8_t *hb = p->dn_chunk_scratch + (size_t)tid * DN_HMX_HEAD_BYTES;
    uint8_t *qk = p->dn_qk_cache ? (p->dn_qk_cache + (size_t)tid * DN_HMX_QK_BYTES) : NULL;
    HVX_Vector *A_K    = (HVX_Vector *)(qk ? (qk + 0U * HEX2_HMX_TILE_BYTES) : (hb + 0U  * HEX2_HMX_TILE_BYTES));
    HVX_Vector *A_Q    = (HVX_Vector *)(qk ? (qk + 4U * HEX2_HMX_TILE_BYTES) : (hb + 4U  * HEX2_HMX_TILE_BYTES));
    HVX_Vector *W_KT   = (HVX_Vector *)(qk ? (qk + 8U * HEX2_HMX_TILE_BYTES) : (hb + 24U * HEX2_HMX_TILE_BYTES));
    HVX_Vector *A_KD_T = (HVX_Vector *)(hb + 28U * HEX2_HMX_TILE_BYTES);

    float *ddr = p->dn_ddr_scratch + (size_t)tid * 8192U + (size_t)slot * 128U;
    float *beta_buf = ddr;          /* [32] */
    float *sd_buf   = ddr + 32U;    /* [32] */
    float *expG_buf = ddr + 64U;    /* [32] */

    /* 1. Vectorized HVX beta_t, sd_t = exp(g_t), expG_t = exp(cumsum(g_t)), and dec_end (zero libm expf/log1pf!) */
    float dec_end[32];
    if (a_h <= 0.0f) {
        float tmp_in[64] __attribute__((aligned(128)));
        for (uint32_t t = 0U; t < C; ++t) {
            const uint32_t mt = m0 + t;
            tmp_in[t]       = p->dn_ba[mt * ba_stride + h];
            tmp_in[32U + t] = p->dn_ba[mt * ba_stride + p->dn_hv + h] + dt_h;
        }
        for (uint32_t t = C; t < 32U; ++t) { tmp_in[t] = 0.0f; tmp_in[32U + t] = 0.0f; }
        hvx_flush_from_scalar(tmp_in, 64U * sizeof(float));
        const HVX_Vector *vin = (const HVX_Vector *)tmp_in;
        const HVX_Vector vbeta = hvx_sigmoid(vin[0]);
        const HVX_Vector vg    = Q6_Vsf_vmpy_VsfVsf(splat_f32(a_h), hvx_softplus(vin[1]));
        const HVX_Vector vsd   = hvx_exp_neg(vg);
        float g_s[32] __attribute__((aligned(128)));
        hvx_copy_to_scalar(beta_buf, &vbeta, 1U);
        hvx_copy_to_scalar(sd_buf,   &vsd,   1U);
        hvx_copy_to_scalar(g_s,      &vg,    1U);
        float g_cum = 0.0f;
        for (uint32_t t = 0U; t < C; ++t) { g_cum += g_s[t]; tmp_in[t] = g_cum; }
        for (uint32_t t = C; t < 32U; ++t) tmp_in[t] = 0.0f;
        hvx_flush_from_scalar(tmp_in, 32U * sizeof(float));
        const HVX_Vector vexpG = hvx_exp_neg(vin[0]);
        hvx_copy_to_scalar(expG_buf, &vexpG, 1U);
    } else {
        float g_cum = 0.0f;
        for (uint32_t t = 0U; t < C; ++t) {
            const uint32_t mt = m0 + t;
            beta_buf[t] = 1.0f / (1.0f + expf(-p->dn_ba[mt * ba_stride + h]));
            const float ax = p->dn_ba[mt * ba_stride + p->dn_hv + h] + dt_h;
            const float g_t = a_h * (ax > 20.0f ? ax : log1pf(expf(ax)));
            sd_buf[t] = expf(g_t);
            g_cum += g_t;
            expG_buf[t] = expf(g_cum);
        }
    }
    p->dn_dec_end[sidx] = expG_buf[C - 1U];
    dec_end[C - 1U] = 1.0f;
    for (uint32_t t = C - 1U; t > 0U; --t) dec_end[t - 1U] = dec_end[t] * sd_buf[t];

    /* 2. Pack A_K and A_Q ([32 x 128] -> 4 HMX activation tiles each) unless cached for this qk_h */
    const HVX_Vector vz = Q6_V_vzero();
    const uint32_t do_qk = !p->dn_qk_reuse;
    if (do_qk) {
        for (uint32_t pr = 0U; pr < 16U; ++pr) {
            const uint32_t t0 = 2U * pr, t1 = t0 + 1U;
            const HVX_Vector *k0 = (t0 < C) ? (qkv + (m0 + t0) * nv_conv + (p->dn_hk + qk_h) * 4U) : NULL;
            const HVX_Vector *k1 = (t1 < C) ? (qkv + (m0 + t1) * nv_conv + (p->dn_hk + qk_h) * 4U) : NULL;
            const HVX_Vector *q0 = (t0 < C) ? (qkv + (m0 + t0) * nv_conv + qk_h * 4U) : NULL;
            const HVX_Vector *q1 = (t1 < C) ? (qkv + (m0 + t1) * nv_conv + qk_h * 4U) : NULL;
            #pragma unroll
            for (uint32_t kt = 0U; kt < 4U; ++kt) {
                A_K[kt * TILE_VECS + pr] = Q6_Vhf_vcvt_VsfVsf(k0 ? k0[kt] : vz, k1 ? k1[kt] : vz);
                A_Q[kt * TILE_VECS + pr] = Q6_Vhf_vcvt_VsfVsf(q0 ? q0[kt] : vz, q1 ? q1[kt] : vz);
            }
        }
    }

    /* 3. Pack W_KT (K^T, skipped when cached) and A_KD_T (K_dec^T) via wtranspose32.
     * Stage xk/xkd/tmp in dead VTCM tiles [8..13] (12 KiB) instead of cached DDR stack! */
    const uint32_t need_kd = !(p->skip_state_write && m0 + C >= p->M);
    if (do_qk || need_kd) {
        HVX_Vector *xk  = (HVX_Vector *)(hb + 8U  * HEX2_HMX_TILE_BYTES); /* 32 vecs (4 KiB VTCM) */
        HVX_Vector *xkd = (HVX_Vector *)(hb + 10U * HEX2_HMX_TILE_BYTES); /* 32 vecs (4 KiB VTCM) */
        HVX_Vector *tmp = (HVX_Vector *)(hb + 12U * HEX2_HMX_TILE_BYTES); /* 32 vecs (4 KiB VTCM) */
        for (uint32_t half = 0U; half < 2U; ++half) {
            for (uint32_t t = 0U; t < 32U; ++t) {
                if (t < C) {
                    const HVX_Vector *kt = qkv + (m0 + t) * nv_conv + (p->dn_hk + qk_h) * 4U + 2U * half;
                    const HVX_VectorPair d = Q6_W_vdeal_VVR(kt[1], kt[0], -4);
                    if (do_qk) xk[t] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
                    if (need_kd) {
                        const HVX_Vector vd = splat_f32(dec_end[t]);
                        xkd[t] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            QMPY(Q6_V_hi_W(d), vd), QMPY(Q6_V_lo_W(d), vd)));
                    }
                } else {
                    if (do_qk) xk[t] = vz;
                    if (need_kd) xkd[t] = vz;
                }
            }
            if (do_qk)   wtranspose32(xk,  tmp, W_KT   + 2U * half * TILE_VECS);
            if (need_kd) wtranspose32(xkd, tmp, A_KD_T + 2U * half * TILE_VECS);
        }
    }

    /* 4. W_S is ALREADY stored in scaled FP16 HMX tile layout in ssm_buf — zero packing! */
    const float s_raw = p->dn_s_scales[h];
    p->dn_s_scale[sidx] = (s_raw > 0.0f) ? s_raw : 1.0f;
}

static __attribute__((noinline)) void worker_deltanet_hmx_mid(hex2_hvx_pool_t *p, uint32_t tid) {
    if (tid >= p->dn_wave_heads) return;
    const uint32_t h = p->dn_h0 + tid;
    const uint32_t m0 = p->dn_m0, C = p->dn_c;
    const uint32_t slot = p->dn_slot;
    const uint32_t sidx = slot * 4U + tid;
    const uint32_t nv_conv = p->K / 32U;
    const HVX_Vector *qkv = (const HVX_Vector *)p->src0;
    uint8_t *hb = p->dn_chunk_scratch + (size_t)tid * DN_HMX_HEAD_BYTES;
    const uint8_t *qk = p->dn_qk_cache ? (p->dn_qk_cache + (size_t)tid * DN_HMX_QK_BYTES) : NULL;
    /* Dead VTCM tiles [0..7] (16 KiB) and [8..11] (8 KiB) hold brhs_v, vdec, and vt (zero stack/DDR traffic!). */
    HVX_Vector *brhs_v = (HVX_Vector *)(hb + 0U  * HEX2_HMX_TILE_BYTES); /* 128 vecs */
    HVX_Vector *vdec   = (HVX_Vector *)(hb + 8U  * HEX2_HMX_TILE_BYTES); /* 32 vecs */
    HVX_Vector *vt     = (HVX_Vector *)(hb + 10U * HEX2_HMX_TILE_BYTES); /* 32 vecs */
    HVX_Vector *C_KS   = (HVX_Vector *)(hb + 32U * HEX2_HMX_TILE_BYTES); /* -> overwritten with W_BRHS */
    HVX_Vector *A_T    = (HVX_Vector *)(hb + 40U * HEX2_HMX_TILE_BYTES);
    HVX_Vector *A_P    = (HVX_Vector *)(hb + 41U * HEX2_HMX_TILE_BYTES);
    const HVX_Vector *C_KK = qk ? (const HVX_Vector *)(qk + 12U * HEX2_HMX_TILE_BYTES) : A_T;
    const HVX_Vector *C_QK = qk ? (const HVX_Vector *)(qk + 13U * HEX2_HMX_TILE_BYTES) : A_P;

    const float *ddr      = p->dn_ddr_scratch + (size_t)tid * 8192U + (size_t)slot * 128U;
    const float *beta_buf = ddr;
    const float *sd_buf   = ddr + 32U;
    const float *expG_buf = ddr + 64U;

    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector unit0 = *(const HVX_Vector *)g_unit0;

    /* 1. Build lower-triangular decay matrix vdec[0..C-1] in pure HVX (32 multiplies, zero scalar loops!) */
    vdec[0] = unit0;
    for (uint32_t t = 1U; t < C; ++t) {
        const HVX_Vector u_t = Q6_V_vror_VR(unit0, (128U - 4U * t) & 127U);
        vdec[t] = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(QMPY(vdec[t - 1U], splat_f32(sd_buf[t])), u_t));
    }

    /* 2. Build A_P = tril(dec * C_QK) in pure HVX (16 pairs, zero scalar!) */
    for (uint32_t pr = 0U; pr < 16U; ++pr) {
        const uint32_t t0 = 2U * pr, t1 = t0 + 1U;
        const HVX_VectorPair wq = Q6_Wsf_vcvt_Vhf(C_QK[pr]);
        const HVX_Vector p0 = (t0 < C) ? QMPY(Q6_V_lo_W(wq), vdec[t0]) : vz;
        const HVX_Vector p1 = (t1 < C) ? QMPY(Q6_V_hi_W(wq), vdec[t1]) : vz;
        A_P[pr] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(p1, p0));
    }

    /* 3. Invert T = (I + A)^-1 in 100% pure HVX: row vt[t] = unit(t) + sum_{k<t} (-beta[t]*dec[t][k]*KK[t][k]) * vt[k] */
    vt[0] = unit0;
    HVX_Vector vmax_t = unit0;
    for (uint32_t pr = 0U; pr < 16U; ++pr) {
        const uint32_t t0 = 2U * pr, t1 = t0 + 1U;
        if (t0 >= C) { vt[t0] = vz; vt[t1] = vz; continue; }
        const HVX_VectorPair wk = Q6_Wsf_vcvt_Vhf(C_KK[pr]);
        if (t0 > 0U) {
            const HVX_Vector va0 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(t0 * 4U),
                Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(wk), Q6_Vsf_vmpy_VsfVsf(vdec[t0], splat_f32(-beta_buf[t0]))), vz);
            const HVX_Vector u0 = Q6_V_vror_VR(unit0, (128U - 4U * t0) & 127U);
            HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(u0, vz);
            for (uint32_t k = 0U; k < t0; ++k)
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vt[k], broadcast_word(va0, k * 4U)));
            const HVX_Vector r0 = Q6_Vsf_equals_Vqf32(acc);
            vt[t0] = r0;
            vmax_t = Q6_Vsf_vmax_VsfVsf(vmax_t, Q6_V_vand_VV(r0, abs_mask));
        }
        if (t1 < C) {
            const HVX_Vector va1 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(t1 * 4U),
                Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(wk), Q6_Vsf_vmpy_VsfVsf(vdec[t1], splat_f32(-beta_buf[t1]))), vz);
            const HVX_Vector u1 = Q6_V_vror_VR(unit0, (128U - 4U * t1) & 127U);
            HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(u1, vz);
            for (uint32_t k = 0U; k < t1; ++k)
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vt[k], broadcast_word(va1, k * 4U)));
            const HVX_Vector r1 = Q6_Vsf_equals_Vqf32(acc);
            vt[t1] = r1;
            vmax_t = Q6_Vsf_vmax_VsfVsf(vmax_t, Q6_V_vand_VV(r1, abs_mask));
        } else {
            vt[t1] = vz;
        }
    }
    const float t_amax = hmax_f32_vec(vmax_t);
    const float t_scale = (t_amax > 16.0f) ? (t_amax * 0.0625f) : 1.0f;
    const HVX_Vector vinv_t = splat_f32(1.0f / t_scale);
    for (uint32_t pr = 0U; pr < 16U; ++pr) {
        A_T[pr] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            QMPY(vt[2U * pr + 1U], vinv_t), QMPY(vt[2U * pr], vinv_t)));
    }

    /* 4. Compute B_rhs = beta*(V - expG*(C_KS*s_scale)) into dead VTCM brhs_v, max-scale, pack into W_BRHS (C_KS) */
    const float s_sc = p->dn_s_scale[sidx];
    const HVX_Vector c_one_h = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector bmax = vz;
    for (uint32_t pr = 0U; pr < 16U; ++pr) {
        const uint32_t t0 = 2U * pr, t1 = t0 + 1U;
        const HVX_Vector *v0 = (t0 < C) ? (qkv + (m0 + t0) * nv_conv + (2U * p->dn_hk + h) * 4U) : NULL;
        const HVX_Vector *v1 = (t1 < C) ? (qkv + (m0 + t1) * nv_conv + (2U * p->dn_hk + h) * 4U) : NULL;
        const HVX_Vector vb0 = (t0 < C) ? Q6_Vqf32_vadd_VsfVsf(splat_f32(beta_buf[t0]), vz) : vz;
        const HVX_Vector vb1 = (t1 < C) ? Q6_Vqf32_vadd_VsfVsf(splat_f32(beta_buf[t1]), vz) : vz;
        const HVX_Vector ve0 = (t0 < C) ? Q6_Vqf32_vadd_VsfVsf(splat_f32(-expG_buf[t0] * s_sc), vz) : vz;
        const HVX_Vector ve1 = (t1 < C) ? Q6_Vqf32_vadd_VsfVsf(splat_f32(-expG_buf[t1] * s_sc), vz) : vz;
        #pragma unroll
        for (uint32_t nt = 0U; nt < 4U; ++nt) {
            const HVX_VectorPair ks = Q6_Wqf32_vmpy_VhfVhf(C_KS[nt * TILE_VECS + pr], c_one_h);
            const HVX_Vector b0 = v0 ? Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(ks), ve0), v0[nt]), vb0)) : vz;
            const HVX_Vector b1 = v1 ? Q2SF(Q6_Vqf32_vmpy_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(ks), ve1), v1[nt]), vb1)) : vz;
            brhs_v[t0 * 4U + nt] = b0;
            brhs_v[t1 * 4U + nt] = b1;
            bmax = Q6_Vsf_vmax_VsfVsf(bmax, Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(b0, abs_mask), Q6_V_vand_VV(b1, abs_mask)));
        }
    }
    const float b_amax = hmax_f32_vec(bmax);
    const float b_scale = (b_amax > 1.0e-5f) ? (b_amax * 0.0625f) : 1.0f;
    p->dn_wd_scale[sidx] = b_scale * t_scale;
    const HVX_Vector vinv_b = splat_f32(1.0f / b_scale);
    for (uint32_t pr = 0U; pr < 16U; ++pr) {
        const uint32_t t0 = 2U * pr, t1 = t0 + 1U;
        #pragma unroll
        for (uint32_t nt = 0U; nt < 4U; ++nt) {
            C_KS[nt * TILE_VECS + pr] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                QMPY(brhs_v[t1 * 4U + nt], vinv_b), QMPY(brhs_v[t0 * 4U + nt], vinv_b)));
        }
    }
}

static __attribute__((noinline)) void worker_deltanet_hmx_out(hex2_hvx_pool_t *p, uint32_t tid) {
    if (tid >= p->dn_wave_heads) return;
    const uint32_t h = p->dn_h0 + tid;
    const uint32_t m0 = p->dn_m0, C = p->dn_c;
    const uint32_t slot = p->dn_slot;
    const uint32_t sidx = slot * 4U + tid;
    const uint32_t nv_val = p->dn_hv * 4U;
    const uint32_t ba_stride = HEX2_DELTANET_BA_STRIDE(p->dn_hv);
    const HVX_Vector *z_all = (const HVX_Vector *)p->src1;
    const HVX_Vector *vnorm = (const HVX_Vector *)(p->beta + ba_stride);
    HVX_Vector *W_S = (HVX_Vector *)((uint8_t *)p->dn_ssm_stage + (size_t)tid * DN_FP16_HEAD_BYTES);
    HVX_Vector *tiles = (HVX_Vector *)p->a_out;
    uint8_t *hb = p->dn_chunk_scratch + (size_t)tid * DN_HMX_HEAD_BYTES;
    const HVX_Vector *C_OI = (const HVX_Vector *)(hb + 4U  * HEX2_HMX_TILE_BYTES);
    const HVX_Vector *C_DS = (const HVX_Vector *)(hb + 8U  * HEX2_HMX_TILE_BYTES);
    const HVX_Vector *C_QS = (const HVX_Vector *)(hb + 36U * HEX2_HMX_TILE_BYTES);
    const float *expG_buf = p->dn_ddr_scratch + (size_t)tid * 8192U + (size_t)slot * 128U + 64U;

    const float scale = 1.0f / sqrtf(128.0f);
    const float inv_dh = 1.0f / 128.0f;
    const HVX_Vector vwd_q0 = Q6_Vqf32_vadd_VsfVsf(splat_f32(p->dn_wd_scale[sidx] * scale), Q6_V_vzero());
    const HVX_Vector c_one_h = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector vz = Q6_V_vzero();

    /* 1. Combine O = scale*(expG*QS + O_intra), apply gated RMSNorm (QF16 2x64 SiLU directly -> FP16 pf_a!) */
    const uint32_t mt_tile = m0 >> 5;
    for (uint32_t pr = 0U; pr < 16U; ++pr) {
        const uint32_t t0 = 2U * pr, t1 = t0 + 1U;
        if (t0 < C) {
            const HVX_Vector ve0 = Q6_Vqf32_vadd_VsfVsf(splat_f32(expG_buf[t0] * p->dn_s_scale[sidx] * scale), vz);
            const HVX_Vector ve1 = (t1 < C) ? Q6_Vqf32_vadd_VsfVsf(splat_f32(expG_buf[t1] * p->dn_s_scale[sidx] * scale), vz) : vz;
            HVX_Vector o0[4], o1[4];
            HVX_Vector ss0 = vz, ss1 = vz;
            #pragma unroll
            for (uint32_t nt = 0U; nt < 4U; ++nt) {
                const HVX_VectorPair qs = Q6_Wqf32_vmpy_VhfVhf(C_QS[nt * TILE_VECS + pr], c_one_h);
                const HVX_VectorPair oi = Q6_Wqf32_vmpy_VhfVhf(C_OI[nt * TILE_VECS + pr], c_one_h);
                o0[nt] = Q2SF(QADD(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qs), ve0),
                                   Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(oi), vwd_q0)));
                ss0 = QADD(ss0, QMPY(o0[nt], o0[nt]));
                if (t1 < C) {
                    o1[nt] = Q2SF(QADD(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qs), ve1),
                                       Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(oi), vwd_q0)));
                    ss1 = QADD(ss1, QMPY(o1[nt], o1[nt]));
                }
            }
            const HVX_Vector vinv0 = splat_f32(fast_rsqrtf(hsum_qf32_vec(ss0) * inv_dh + p->eps));
            const HVX_Vector vinv1 = (t1 < C) ? splat_f32(fast_rsqrtf(hsum_qf32_vec(ss1) * inv_dh + p->eps)) : vz;
            const HVX_Vector *z0 = z_all + (m0 + t0) * nv_val + h * 4U;
            const HVX_Vector *z1 = (t1 < C) ? (z_all + (m0 + t1) * nv_val + h * 4U) : NULL;
            HVX_Vector zh[4], nyh[4], sig[4];
            #pragma unroll
            for (uint32_t nt = 0U; nt < 4U; ++nt) {
                const HVX_Vector gq = Q6_Vqf32_vadd_VsfVsf(vnorm[nt], vz);
                const HVX_Vector n0 = Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(o0[nt], vinv0), gq);
                const HVX_Vector n1 = z1 ? Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(o1[nt], vinv1), gq) : vz;
                nyh[nt] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(n1, n0));
                zh[nt]  = Q6_Vhf_vcvt_VsfVsf(z0[nt], z1 ? z1[nt] : vz);
            }
            hvx_sigmoid_qf16_x2(zh[0], zh[1], &sig[0], &sig[1]);
            hvx_sigmoid_qf16_x2(zh[2], zh[3], &sig[2], &sig[3]);
            #pragma unroll
            for (uint32_t nt = 0U; nt < 4U; ++nt) {
                const HVX_Vector silu_q = Q6_Vqf16_vmpy_VhfVhf(zh[nt], sig[nt]);
                const HVX_Vector out_h = Q6_Vhf_equals_Vqf16(
                    Q6_Vqf16_vmpy_Vqf16Vqf16(silu_q, Q6_Vqf16_vadd_VhfVhf(nyh[nt], vz)));
                const uint32_t vcol = h * 4U + nt;
                tiles[(mt_tile * nv_val + vcol) * TILE_VECS + pr] = out_h;
            }
        } else {
            #pragma unroll
            for (uint32_t nt = 0U; nt < 4U; ++nt) {
                const uint32_t vcol = h * 4U + nt;
                tiles[(mt_tile * nv_val + vcol) * TILE_VECS + pr] = vz;
            }
        }
    }

    /* 2. Single-pass scaled FP16 state update directly in HMX W_S[nt][mt][pr] layout */
    if (p->skip_state_write && m0 + C >= p->M) return;
    const float old_s = p->dn_s_scales[h];
    const int was_zero = (old_s == 0.0f);
    const float wd_s = p->dn_wd_scale[sidx];
    float new_s = was_zero ? pow2_scale(wd_s * 4.0f) : old_s;
    if (!was_zero && wd_s > 16.0f * new_s) new_s = pow2_scale(wd_s * 4.0f);
    const HVX_Vector vdec_q = Q6_Vqf32_vadd_VsfVsf(was_zero ? vz : splat_f32(p->dn_dec_end[sidx] * (old_s / new_s)), vz);
    const HVX_Vector vwd_q  = Q6_Vqf32_vadd_VsfVsf(splat_f32(wd_s / new_s), vz);
    const HVX_Vector abs_h  = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector amax_h = vz;
    for (uint32_t mt = 0U; mt < 4U; ++mt) {
        for (uint32_t nt = 0U; nt < 4U; ++nt) {
            HVX_Vector *ws_blk = W_S + (nt * 4U + mt) * TILE_VECS;
            const HVX_Vector *ds_blk = C_DS + (mt * 4U + nt) * TILE_VECS;
            for (uint32_t pr = 0U; pr < 16U; ++pr) {
                const HVX_VectorPair ds = Q6_Wqf32_vmpy_VhfVhf(ds_blk[pr], c_one_h);
                HVX_Vector q0, q1;
                if (was_zero) {
                    q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(ds), vwd_q);
                    q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(ds), vwd_q);
                } else {
                    const HVX_VectorPair sp = Q6_Wqf32_vmpy_VhfVhf(ws_blk[pr], c_one_h);
                    q0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sp), vdec_q),
                                                  Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(ds), vwd_q));
                    q1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sp), vdec_q),
                                                  Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(ds), vwd_q));
                }
                const HVX_Vector wnew = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
                ws_blk[pr] = wnew;
                amax_h = Q6_Vhf_vmax_VhfVhf(amax_h, Q6_V_vand_VV(wnew, abs_h));
            }
        }
    }
    const HVX_VectorPair amf = Q6_Wsf_vcvt_Vhf(amax_h);
    const float amax_scaled = hmax_f32_vec(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(amf), Q6_V_hi_W(amf)));
    if (__builtin_expect(amax_scaled > 256.0f || (amax_scaled > 1.0e-5f && amax_scaled < 0.5f), 0)) {
        const float opt_s = pow2_scale(amax_scaled * new_s);
        if (opt_s != new_s) {
            dn_fp16_rescale_state(W_S, new_s / opt_s);
            new_s = opt_s;
        }
    }
    p->dn_s_scales[h] = new_s;
}

/* RMSNorm of row pairs into FP16 activation tiles and/or FP32 rows */
static void worker_pf_pack(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t nv = p->K / 32U, pairs = ((p->M + 31U) & ~31U) / 2U;
    const HVX_Vector *src = (const HVX_Vector *)p->src0;
    HVX_Vector *dst = (HVX_Vector *)p->a_out;
    for (uint32_t i = tid; i < pairs; i += p->n_workers) {
        for (uint32_t v = 0; v < nv; ++v) {
            const HVX_Vector a = 2U * i < p->M ? src[2U * i * nv + v] : Q6_V_vzero();
            const HVX_Vector b = 2U * i + 1U < p->M ? src[(2U * i + 1U) * nv + v] : Q6_V_vzero();
            dst[((i / 16U) * nv + v) * TILE_VECS + i % 16U] = Q6_Vhf_vcvt_VsfVsf(a, b);
        }
    }
}

static __attribute__((noinline)) void worker_pf_norm(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t M = p->M, K = p->K, nv = K >> 5, mpad = (M + 31U) & ~31U;
    const HVX_Vector *vg = (const HVX_Vector *)p->gamma;
    const HVX_Vector vz = Q6_V_vzero();
    for (uint32_t pr = tid; pr < mpad / 2U; pr += p->n_workers) {
        const uint32_t r0 = 2U * pr, r1 = r0 + 1U;
        const HVX_Vector *x0 = (const HVX_Vector *)(p->src0 + (size_t)r0 * K);
        const HVX_Vector *x1 = (const HVX_Vector *)(p->src0 + (size_t)r1 * K);
        HVX_Vector inv0 = vz, inv1 = vz;
        HVX_Vector a0 = vz, a1 = vz;
        for (uint32_t i = 0U; i < nv && r0 < M; ++i) a0 = QADD(a0, QMPY(x0[i], x0[i]));
        for (uint32_t i = 0U; i < nv && r1 < M; ++i) a1 = QADD(a1, QMPY(x1[i], x1[i]));
        if (r0 < M) inv0 = splat_f32(1.0f / sqrtf(hsum_qf32_vec(a0) / (float)K + p->eps));
        if (r1 < M) inv1 = splat_f32(1.0f / sqrtf(hsum_qf32_vec(a1) / (float)K + p->eps));
        HVX_Vector *a = p->a_out ? (HVX_Vector *)(p->a_out + (size_t)(r0 >> 5) * nv * HEX2_HMX_TILE_BYTES) + ((r0 & 31U) >> 1) : NULL;
        HVX_Vector *d0 = p->dst ? (HVX_Vector *)(p->dst + (size_t)r0 * K) : NULL;
        HVX_Vector *d1 = p->dst ? (HVX_Vector *)(p->dst + (size_t)r1 * K) : NULL;
        if (!d0 && a) {
            for (uint32_t i = 0U; i < nv; ++i) {
                const HVX_Vector gq = Q6_Vqf32_vadd_VsfVsf(vg[i], vz);
                const HVX_Vector q0 = (r0 < M) ? Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(x0[i], inv0), gq) : vz;
                const HVX_Vector q1 = (r1 < M) ? Q6_Vqf32_vmpy_Vqf32Vqf32(QMPY(x1[i], inv1), gq) : vz;
                a[(size_t)i * TILE_VECS] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
            }
            continue;
        }
        for (uint32_t i = 0U; i < nv; ++i) {
            HVX_Vector y0 = vz, y1 = vz;
            if (r0 < M) y0 = VMPY(VMPY(x0[i], inv0), vg[i]);
            if (r1 < M) y1 = VMPY(VMPY(x1[i], inv1), vg[i]);
            if (d0 && r0 < M) {
                d0[i] = p->accumulate ? VADD(d0[i], y0) : y0;
                if (p->dst_clean) for (uint32_t l = 0U; l < 128U; l += 32U) __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)&d0[i] + l) : "memory");
            }
            if (d1 && r1 < M) {
                d1[i] = p->accumulate ? VADD(d1[i], y1) : y1;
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
static inline __attribute__((always_inline))
HVX_Vector kperm(HVX_Vector c) {
    return Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(c));
}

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
 * 1-ahead vlut16 overlap + split o2 = o + 8 avoids immediate offset overflows & spills. */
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

    HVX_Vector *__restrict__ o2 = o + 8;
    o2[0] = deq_apply(Q6_V_lo_W(lo2), S, Mn, mode);
    o2[1] = deq_apply(Q6_V_hi_W(lo2), S, Mn, mode);
    o2[2] = deq_apply(Q6_V_lo_W(hi2), S, Mn, mode);
    o2[3] = deq_apply(Q6_V_hi_W(hi2), S, Mn, mode);

    o2[4] = deq_apply(Q6_V_lo_W(lo3), S, Mn, mode);
    o2[5] = deq_apply(Q6_V_hi_W(lo3), S, Mn, mode);
    o2[6] = deq_apply(Q6_V_lo_W(hi3), S, Mn, mode);
    o2[7] = deq_apply(Q6_V_hi_W(hi3), S, Mn, mode);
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
        __asm__ volatile("" ::: "memory");
        deq4_group(src + 4, dst + 16, lut, Q6_V_hi_W(d), z, 0);
    }
}

static __attribute__((noinline)) void pf_deq_q4_1(const HVX_Vector *__restrict__ src,
                                                  HVX_Vector *__restrict__ dst, uint32_t count) {
    const HVX_Vector lut = *(const HVX_Vector *)g_lut_q4u;
    for (uint32_t i = 0U; i < count; ++i, src += 10, dst += 32) {
        const HVX_VectorPair d = dup_h(src[8]);
        const HVX_VectorPair m = dup_h(src[9]);
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0U; g < 2U; ++g) {
            deq4_group(src + 4U * g, dst + 16U * g, lut,
                       g ? Q6_V_hi_W(d) : Q6_V_lo_W(d),
                       g ? Q6_V_hi_W(m) : Q6_V_lo_W(m), 1);
        }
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
            const HVX_Vector sh = Q6_Vhf_vcvt_Vh((q2 & 1U) ? Q6_V_hi_W(sc16) : Q6_V_lo_W(sc16));
            const HVX_Vector mh = Q6_Vhf_vcvt_Vh((q2 & 1U) ? Q6_V_hi_W(mn16) : Q6_V_lo_W(mn16));
            const HVX_Vector qs = Q6_Vqf16_vmpy_VhfVhf(d2, sh);
            const HVX_Vector qm = Q6_Vqf16_vmpy_VhfVhf(m2, mh);
            const HVX_VectorPair Sp = dup_h(HF(qs));
            const HVX_VectorPair Mp = dup_h(HF(qm));
            const HVX_Vector *__restrict__ c = src + 8U * q2;
            HVX_Vector *__restrict__ o = dst + 32U * q2;
            deq4_group(c,     o,      lut, Q6_V_lo_W(Sp), Q6_V_lo_W(Mp), 1);
            __asm__ volatile("" ::: "memory");
            deq4_group(c + 4, o + 16, lut, Q6_V_hi_W(Sp), Q6_V_hi_W(Mp), 1);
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
            HVX_Vector *__restrict__ og2 = og + 8;
            deq8_signed_pair(s4, og2 + 0, Sb);
            deq8_signed_pair(s5, og2 + 2, Sb);
            deq8_signed_pair(s6, og2 + 4, Sb);
            deq8_signed_pair(s7, og2 + 6, Sb);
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

static __attribute__((noinline)) void worker_pf_deq(hex2_hvx_pool_t *p, uint32_t tid) {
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
static __attribute__((noinline)) void worker_pf_out(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t M = p->M, NT = p->N >> 5, MT = (M + 31U) >> 5, st = p->dst_stride;
    if (!p->bias && !p->row_scale) {
        if (p->accumulate) {
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
            const HVX_Vector one_h = Q6_Vh_vsplat_R(0x3C00);
#endif
            for (uint32_t it = tid; it < MT * NT; it += p->n_workers) {
                const uint32_t mt = it / NT, nt = it - mt * NT;
                const HVX_Vector *c = (const HVX_Vector *)(p->c_in + (size_t)it * HEX2_HMX_TILE_BYTES);
                for (uint32_t pv = 0U; pv < TILE_VECS; ++pv) {
                    const uint32_t r0 = 32U * mt + 2U * pv;
                    if (r0 >= M) break;
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)
                    const HVX_VectorPair y = Q6_Wqf32_vmpy_VhfVhf(c[pv], one_h);
                    HVX_Vector *o0 = (HVX_Vector *)(p->dst + (size_t)r0 * st + 32U * nt);
                    *o0 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(y), *o0));
                    if (r0 + 1U < M) {
                        HVX_Vector *o1 = (HVX_Vector *)(p->dst + (size_t)(r0 + 1U) * st + 32U * nt);
                        *o1 = Q2SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(y), *o1));
                    }
#else
                    const HVX_VectorPair y = Q6_Wsf_vcvt_Vhf(c[pv]);
                    HVX_Vector *o0 = (HVX_Vector *)(p->dst + (size_t)r0 * st + 32U * nt);
                    *o0 = VADD(*o0, Q6_V_lo_W(y));
                    if (r0 + 1U < M) {
                        HVX_Vector *o1 = (HVX_Vector *)(p->dst + (size_t)(r0 + 1U) * st + 32U * nt);
                        *o1 = VADD(*o1, Q6_V_hi_W(y));
                    }
#endif
                }
            }
            return;
        }
        /* Fast overwrite path (!accumulate && !bias && !row_scale): Q/K/V/qkv/z/ba projections */
        for (uint32_t it = tid; it < MT * NT; it += p->n_workers) {
            const uint32_t mt = it / NT, nt = it - mt * NT;
            const HVX_Vector *c = (const HVX_Vector *)(p->c_in + (size_t)it * HEX2_HMX_TILE_BYTES);
            const uint32_t r_base = 32U * mt;
            for (uint32_t pv = 0U; pv < TILE_VECS; ++pv) {
                const uint32_t r0 = r_base + 2U * pv;
                if (r0 >= M) break;
                const HVX_VectorPair y = Q6_Wsf_vcvt_Vhf(c[pv]);
                *(HVX_Vector *)(p->dst + (size_t)r0 * st + 32U * nt) = Q6_V_lo_W(y);
                if (r0 + 1U < M)
                    *(HVX_Vector *)(p->dst + (size_t)(r0 + 1U) * st + 32U * nt) = Q6_V_hi_W(y);
            }
        }
        return;
    }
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
    const HVX_Vector dq = Q6_Vqf16_vadd_VhfVhf(d, Q6_V_vzero());
    const HVX_Vector two_q = Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R(0x4000), Q6_V_vzero());
    const HVX_Vector r0 = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(0x77BA), d);
    HVX_Vector rq = Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(r0, Q6_V_vzero()),
                                             Q6_Vqf16_vsub_Vqf16Vqf16(two_q, Q6_Vqf16_vmpy_VhfVhf(d, r0)));
    rq = Q6_Vqf16_vmpy_Vqf16Vqf16(rq, Q6_Vqf16_vsub_Vqf16Vqf16(two_q, Q6_Vqf16_vmpy_Vqf16Vqf16(dq, rq)));
    const HVX_Vector r = HF(rq);
    const HVX_Vector sig_neg = HF(Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(e, Q6_V_vzero()), rq));
    const HVX_Vector sig = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vzero(), gh), sig_neg, r);
    const HVX_Vector silu_q = Q6_Vqf16_vmpy_VhfVhf(gh, sig);
    return HF(Q6_Vqf16_vmpy_Vqf16Vqf16(silu_q, Q6_Vqf16_vadd_VhfVhf(uh, Q6_V_vzero())));
}

/* Item = row pair (vector p of every column tile of row tile mt). Overflow guard for the FP16 SwiGLU
 * output and the ffn_down output tiles: a pair whose bound max|g| * max|u| exceeds 4096 is scaled by
 * s = 2^-n and the next matmul's output rows are multiplied back by 1/s (a power of two adds no rounding).
 * (Largest |h| seen: ~790, Qwen2.5's massive-activation token; the guard rarely fires.) */
static __attribute__((noinline)) void worker_pf_swiglu(hex2_hvx_pool_t *p, uint32_t tid) {
    const uint32_t mpad = (p->M + 31U) & ~31U, NT = p->N >> 5;
    const HVX_Vector abs_h = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector vz = Q6_V_vzero();
    for (uint32_t pr = tid; pr < mpad / 2U; pr += p->n_workers) {
        const uint32_t mt = pr >> 4, pv = pr & 15U;
        HVX_Vector *__restrict__ g = (HVX_Vector *)((uint8_t *)p->g_io + (size_t)mt * NT * HEX2_HMX_TILE_BYTES) + pv;
        const HVX_Vector *__restrict__ u = (const HVX_Vector *)((const uint8_t *)p->u_in + (size_t)mt * NT * HEX2_HMX_TILE_BYTES) + pv;
        HVX_Vector mg0 = vz, mg1 = vz, mu0 = vz, mu1 = vz;
        uint32_t nt = 0U;
        for (; nt + 2U <= NT; nt += 2U) {
            mg0 = Q6_Vhf_vmax_VhfVhf(mg0, Q6_V_vand_VV(g[(size_t)nt * TILE_VECS], abs_h));
            mg1 = Q6_Vhf_vmax_VhfVhf(mg1, Q6_V_vand_VV(g[(size_t)(nt + 1U) * TILE_VECS], abs_h));
            mu0 = Q6_Vhf_vmax_VhfVhf(mu0, Q6_V_vand_VV(u[(size_t)nt * TILE_VECS], abs_h));
            mu1 = Q6_Vhf_vmax_VhfVhf(mu1, Q6_V_vand_VV(u[(size_t)(nt + 1U) * TILE_VECS], abs_h));
        }
        if (nt < NT) {
            mg0 = Q6_Vhf_vmax_VhfVhf(mg0, Q6_V_vand_VV(g[(size_t)nt * TILE_VECS], abs_h));
            mu0 = Q6_Vhf_vmax_VhfVhf(mu0, Q6_V_vand_VV(u[(size_t)nt * TILE_VECS], abs_h));
        }
        const HVX_VectorPair mgf = Q6_Wsf_vcvt_Vhf(Q6_Vhf_vmax_VhfVhf(mg0, mg1));
        const HVX_VectorPair muf = Q6_Wsf_vcvt_Vhf(Q6_Vhf_vmax_VhfVhf(mu0, mu1));
        const float bound = hmax_f32_vec(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(mgf), Q6_V_hi_W(mgf))) *
                            hmax_f32_vec(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(muf), Q6_V_hi_W(muf)));
        float s = 1.0f;
        while (bound * s > 4096.0f && s > 1.0e-9f) s *= 0.5f;
        const int gelu = p->swiglu_mode == HEX2_SWIGLU_GEGLU;
        if (s == 1.0f && !gelu) {
            for (nt = 0U; nt < NT; ++nt) {
                g[(size_t)nt * TILE_VECS] = hvx_silu_mul_qf16(g[(size_t)nt * TILE_VECS], u[(size_t)nt * TILE_VECS]);
            }
        } else {
            const HVX_Vector vs = splat_f32(s);
            for (nt = 0U; nt < NT; ++nt) {
                const HVX_VectorPair gf = Q6_Wsf_vcvt_Vhf(g[(size_t)nt * TILE_VECS]), uf = Q6_Wsf_vcvt_Vhf(u[(size_t)nt * TILE_VECS]);
                const HVX_Vector h0 = VMPY(VMPY(gelu ? hvx_gelu(Q6_V_lo_W(gf)) : hvx_silu(Q6_V_lo_W(gf)), Q6_V_lo_W(uf)), vs);
                const HVX_Vector h1 = VMPY(VMPY(gelu ? hvx_gelu(Q6_V_hi_W(gf)) : hvx_silu(Q6_V_hi_W(gf)), Q6_V_hi_W(uf)), vs);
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
            case HEX2_JOB_RMSNORM_QUANT: worker_rmsnorm_quant(p, tid, &local_sense); break;
            case HEX2_JOB_SWIGLU_QUANT:  worker_swiglu_quant(p, tid); break;
            case HEX2_JOB_QUANT:   worker_quant(p, tid, &local_sense); break;
            case HEX2_JOB_GEMV:    worker_gemv(p, tid, &local_sense); break;
            case HEX2_JOB_SWIGLU:  worker_swiglu(p, tid); break;
            case HEX2_JOB_ATTN_PREP: attn_prep(p, tid); break;
            case HEX2_JOB_ATTN_TILE:
            case HEX2_JOB_ATTN:    worker_attn(p, tid, &local_sense); break;
            case HEX2_JOB_EXPORT:  worker_export(p, tid); break;
            case HEX2_JOB_ADD:     worker_add(p, tid); break;
            case HEX2_JOB_SHORTCONV: worker_shortconv(p, tid); break;
            case HEX2_JOB_DELTANET_CONV: worker_deltanet_conv(p, tid); break;
            case HEX2_JOB_DELTANET_STEP: worker_deltanet_step(p, tid); break;
            case HEX2_JOB_DELTANET_CHUNK: worker_deltanet_chunk(p, tid); break;
            case HEX2_JOB_DELTANET_HMX_PREP: worker_deltanet_hmx_prep(p, tid); break;
            case HEX2_JOB_DELTANET_HMX_MID:  worker_deltanet_hmx_mid(p, tid); break;
            case HEX2_JOB_DELTANET_HMX_OUT:  worker_deltanet_hmx_out(p, tid); break;
            case HEX2_JOB_PF_PACK: worker_pf_pack(p, tid); break;
            case HEX2_JOB_PF_NORM: worker_pf_norm(p, tid); break;
            case HEX2_JOB_PF_DEQ:  worker_pf_deq(p, tid); break;
            case HEX2_JOB_PF_OUT:  worker_pf_out(p, tid); break;
            case HEX2_JOB_PF_DEQ_OUT: worker_pf_deq(p, tid); worker_pf_out(p, tid); break;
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
