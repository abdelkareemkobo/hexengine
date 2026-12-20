/*
 * HexEngine v2 - self-contained GGUF block kernels for the CPU co-stream (NEON + dotprod + i8mm).
 *
 * The activation quantizers and the M = 1 dot products are ports of ggml's ARM NEON kernels
 * (ggml/src/ggml-cpu/arch/arm/quants.c, ggml/src/ggml-quants.c; MIT License, Copyright (c) 2023-2024
 * The ggml authors): same block layouts, same integer sums and the same float expressions in the same
 * order, so with the same compiler flags they give bit-identical results to libggml-cpu.
 *
 * The M > 1 GEMMs (Q4_K, Q6_K) unpack 4 weight rows once and run 2x2 i8mm tiles (vmmlaq_s32) over
 * token pairs. Each superblock still yields exactly the integers of the M = 1 kernel (sub-block sums
 * times scales, and the min/offset term as two more i8mm products of the int16 activation sums split
 * as 64*hi + lo), followed by the same two float operations, so the GEMM equals the M = 1 kernel bit
 * for bit. Other weight types fall back to M = 1 dot products per token.
 */

#include "hex2_quant.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define QK_K 256

typedef uint16_t fp16_t;
typedef struct { fp16_t d; uint8_t qs[16]; } blk_q4_0;
typedef struct { fp16_t d, m; uint8_t qs[16]; } blk_q4_1;
typedef struct { fp16_t d; int8_t qs[32]; } blk_q8_0;
typedef struct { fp16_t d, s; int8_t qs[32]; } blk_q8_1;
typedef struct { fp16_t d, dmin; uint8_t scales[12]; uint8_t qs[QK_K / 2]; } blk_q4_K;
typedef struct { uint8_t ql[QK_K / 2]; uint8_t qh[QK_K / 4]; int8_t scales[QK_K / 16]; fp16_t d; } blk_q6_K;
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K / 16]; } blk_q8_K;
_Static_assert(sizeof(blk_q4_0) == 18 && sizeof(blk_q4_1) == 20 && sizeof(blk_q8_0) == 34 && sizeof(blk_q8_1) == 36 &&
               sizeof(blk_q4_K) == 144 && sizeof(blk_q6_K) == 210 && sizeof(blk_q8_K) == 292, "GGUF block sizes");

static inline float fp16_to_f32(fp16_t h) {
    __fp16 t;
    memcpy(&t, &h, sizeof(t));
    return (float)t;
}

static inline fp16_t f32_to_fp16(float f) {
    __fp16 t = f;
    fp16_t r;
    memcpy(&r, &t, sizeof(r));
    return r;
}

/* ------------------------------------------------------------------ type table */

int hex2_q_block_elems(int type) {
    switch (type) {
        case HEX2_T_F32: case HEX2_T_F16: case HEX2_T_BF16: return 1;
        case HEX2_T_Q4_0: case HEX2_T_Q4_1: case HEX2_T_Q5_0: case HEX2_T_Q5_1: case HEX2_T_Q8_0: case HEX2_T_Q8_1: return 32;
        case HEX2_T_Q2_K: case HEX2_T_Q3_K: case HEX2_T_Q4_K: case HEX2_T_Q5_K: case HEX2_T_Q6_K: case HEX2_T_Q8_K: return QK_K;
        default: return 0;
    }
}

size_t hex2_q_block_bytes(int type) {
    switch (type) {
        case HEX2_T_F32: return 4;
        case HEX2_T_F16: case HEX2_T_BF16: return 2;
        case HEX2_T_Q4_0: return 18;
        case HEX2_T_Q4_1: return 20;
        case HEX2_T_Q5_0: return 22;
        case HEX2_T_Q5_1: return 24;
        case HEX2_T_Q8_0: return 34;
        case HEX2_T_Q8_1: return 36;
        case HEX2_T_Q2_K: return 84;
        case HEX2_T_Q3_K: return 110;
        case HEX2_T_Q4_K: return 144;
        case HEX2_T_Q5_K: return 176;
        case HEX2_T_Q6_K: return 210;
        case HEX2_T_Q8_K: return 292;
        default: return 0;
    }
}

size_t hex2_q_row_size(int type, int64_t n) {
    const int be = hex2_q_block_elems(type);
    if (be <= 0 || n < 0 || n % be) return 0;
    return (size_t)(n / be) * hex2_q_block_bytes(type);
}

const char *hex2_q_type_name(int type) {
    switch (type) {
        case HEX2_T_F32: return "F32";   case HEX2_T_F16: return "F16";   case HEX2_T_BF16: return "BF16";
        case HEX2_T_Q4_0: return "Q4_0"; case HEX2_T_Q4_1: return "Q4_1"; case HEX2_T_Q5_0: return "Q5_0";
        case HEX2_T_Q5_1: return "Q5_1"; case HEX2_T_Q8_0: return "Q8_0"; case HEX2_T_Q8_1: return "Q8_1";
        case HEX2_T_Q2_K: return "Q2_K"; case HEX2_T_Q3_K: return "Q3_K"; case HEX2_T_Q4_K: return "Q4_K";
        case HEX2_T_Q5_K: return "Q5_K"; case HEX2_T_Q6_K: return "Q6_K"; case HEX2_T_Q8_K: return "Q8_K";
        default: return "?";
    }
}

int hex2_q_act_type(int wtype) {
    switch (wtype) {
        case HEX2_T_Q4_0: case HEX2_T_Q8_0: return HEX2_T_Q8_0;
        case HEX2_T_Q4_1: return HEX2_T_Q8_1;
        case HEX2_T_Q4_K: case HEX2_T_Q6_K: return HEX2_T_Q8_K;
        default: return -1;
    }
}

/* ------------------------------------------------------------------ activation quantizers */

/* ggml quantize_row_q8_0 (ARM NEON) */
static void quant_q8_0(const float *restrict x, void *restrict vy, int64_t k) {
    const int nb = (int)(k / 32);
    blk_q8_0 *restrict y = (blk_q8_0 *)vy;
    for (int i = 0; i < nb; i++) {
        float32x4_t srcv[8], asrcv[8], amaxv[8];
        for (int j = 0; j < 8; j++) srcv[j] = vld1q_f32(x + i * 32 + 4 * j);
        for (int j = 0; j < 8; j++) asrcv[j] = vabsq_f32(srcv[j]);
        for (int j = 0; j < 4; j++) amaxv[2 * j] = vmaxq_f32(asrcv[2 * j], asrcv[2 * j + 1]);
        for (int j = 0; j < 2; j++) amaxv[4 * j] = vmaxq_f32(amaxv[4 * j], amaxv[4 * j + 2]);
        amaxv[0] = vmaxq_f32(amaxv[0], amaxv[4]);
        const float amax = vmaxvq_f32(amaxv[0]);
        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = f32_to_fp16(d);
        for (int j = 0; j < 8; j++) {
            const float32x4_t v = vmulq_n_f32(srcv[j], id);
            const int32x4_t vi = vcvtnq_s32_f32(v);
            y[i].qs[4 * j + 0] = (int8_t)vgetq_lane_s32(vi, 0);
            y[i].qs[4 * j + 1] = (int8_t)vgetq_lane_s32(vi, 1);
            y[i].qs[4 * j + 2] = (int8_t)vgetq_lane_s32(vi, 2);
            y[i].qs[4 * j + 3] = (int8_t)vgetq_lane_s32(vi, 3);
        }
    }
}

/* ggml quantize_row_q8_1 (ARM NEON) */
static void quant_q8_1(const float *restrict x, void *restrict vy, int64_t k) {
    const int nb = (int)(k / 32);
    blk_q8_1 *restrict y = (blk_q8_1 *)vy;
    for (int i = 0; i < nb; i++) {
        float32x4_t srcv[8], asrcv[8], amaxv[8];
        for (int j = 0; j < 8; j++) srcv[j] = vld1q_f32(x + i * 32 + 4 * j);
        for (int j = 0; j < 8; j++) asrcv[j] = vabsq_f32(srcv[j]);
        for (int j = 0; j < 4; j++) amaxv[2 * j] = vmaxq_f32(asrcv[2 * j], asrcv[2 * j + 1]);
        for (int j = 0; j < 2; j++) amaxv[4 * j] = vmaxq_f32(amaxv[4 * j], amaxv[4 * j + 2]);
        amaxv[0] = vmaxq_f32(amaxv[0], amaxv[4]);
        const float amax = vmaxvq_f32(amaxv[0]);
        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = f32_to_fp16(d);
        int32x4_t accv = vdupq_n_s32(0);
        for (int j = 0; j < 8; j++) {
            const float32x4_t v = vmulq_n_f32(srcv[j], id);
            const int32x4_t vi = vcvtnq_s32_f32(v);
            y[i].qs[4 * j + 0] = (int8_t)vgetq_lane_s32(vi, 0);
            y[i].qs[4 * j + 1] = (int8_t)vgetq_lane_s32(vi, 1);
            y[i].qs[4 * j + 2] = (int8_t)vgetq_lane_s32(vi, 2);
            y[i].qs[4 * j + 3] = (int8_t)vgetq_lane_s32(vi, 3);
            accv = vaddq_s32(accv, vi);
        }
        y[i].s = f32_to_fp16(d * vaddvq_s32(accv));
    }
}

/* ggml quantize_row_q8_K_ref, vectorized: max |x| (the first such x sets the sign), q = min(127,
 * round_half_even(iscale * x)) (ggml's nearest_int is round-half-even), bsums of 16, d = 1 / iscale. */
static void quant_q8_K(const float *restrict x, void *restrict vy, int64_t k) {
    const int nb = (int)(k / QK_K);
    blk_q8_K *restrict y = (blk_q8_K *)vy;
    for (int i = 0; i < nb; i++, x += QK_K) {
        float32x4_t am = vdupq_n_f32(0.0f);
        for (int j = 0; j < QK_K; j += 4) am = vmaxq_f32(am, vabsq_f32(vld1q_f32(x + j)));
        const float amax = vmaxvq_f32(am);
        if (!amax) {
            y[i].d = 0;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        float xmax = 0.0f;
        for (int jm = 0; jm < QK_K; ++jm) {
            if (fabsf(x[jm]) == amax) { xmax = x[jm]; break; }
        }
        if (xmax == 0.0f) {
            y[i].d = 0;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.f / xmax;
        const int32x4_t c127 = vdupq_n_s32(127);
        for (int j = 0; j < QK_K; j += 16) {
            int32x4_t v[4];
            for (int t = 0; t < 4; ++t) v[t] = vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 4 * t), iscale)), c127);
            const int16x8_t lo = vcombine_s16(vmovn_s32(v[0]), vmovn_s32(v[1]));
            const int16x8_t hi = vcombine_s16(vmovn_s32(v[2]), vmovn_s32(v[3]));
            const int8x16_t q = vcombine_s8(vmovn_s16(lo), vmovn_s16(hi));
            vst1q_s8(y[i].qs + j, q);
            y[i].bsums[j / 16] = (int16_t)vaddvq_s16(vaddq_s16(lo, hi));
        }
        y[i].d = 1 / iscale;
    }
}

void hex2_q_quantize(int act_type, const float *x, void *y, int64_t k) {
    switch (act_type) {
        case HEX2_T_Q8_0: quant_q8_0(x, y, k); break;
        case HEX2_T_Q8_1: quant_q8_1(x, y, k); break;
        case HEX2_T_Q8_K: quant_q8_K(x, y, k); break;
        default: break;
    }
}

/* ------------------------------------------------------------------ M = 1 dot products (ggml NEON paths) */

static void vec_dot_q4_0_q8_0(int n, float *restrict s, const void *restrict vx, const void *restrict vy) {
    const int nb = n / 32;
    const blk_q4_0 *restrict x = (const blk_q4_0 *)vx;
    const blk_q8_0 *restrict y = (const blk_q8_0 *)vy;
    int ib = 0;
    float sumf = 0;
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);
    for (; ib + 1 < nb; ib += 2) {
        const blk_q4_0 *restrict x0 = &x[ib + 0];
        const blk_q4_0 *restrict x1 = &x[ib + 1];
        const blk_q8_0 *restrict y0 = &y[ib + 0];
        const blk_q8_0 *restrict y1 = &y[ib + 1];
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const int8x16_t s8b = vdupq_n_s8(0x8);
        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);
        const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
        const int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8(v0_1, m4b));
        const int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));
        const int8x16_t v0_0ls = vsubq_s8(v0_0l, s8b);
        const int8x16_t v0_0hs = vsubq_s8(v0_0h, s8b);
        const int8x16_t v0_1ls = vsubq_s8(v0_1l, s8b);
        const int8x16_t v0_1hs = vsubq_s8(v0_1h, s8b);
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);
        const int32x4_t p_0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v0_0ls, v1_0l), v0_0hs, v1_0h);
        const int32x4_t p_1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v0_1ls, v1_1l), v0_1hs, v1_1h);
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), fp16_to_f32(x0->d) * fp16_to_f32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), fp16_to_f32(x1->d) * fp16_to_f32(y1->d));
    }
    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
    for (; ib < nb; ++ib) {
        int sumi0 = 0, sumi1 = 0;
        for (int j = 0; j < 16; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >> 4) - 8;
            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + 16]);
        }
        int sumi = sumi0 + sumi1;
        sumf += sumi * fp16_to_f32(x[ib].d) * fp16_to_f32(y[ib].d);
    }
    *s = sumf;
}

static void vec_dot_q4_1_q8_1(int n, float *restrict s, const void *restrict vx, const void *restrict vy) {
    const int nb = n / 32;
    const blk_q4_1 *restrict x = (const blk_q4_1 *)vx;
    const blk_q8_1 *restrict y = (const blk_q8_1 *)vy;
    int ib = 0;
    float sumf = 0;
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);
    float summs = 0;
    for (; ib + 1 < nb; ib += 2) {
        const blk_q4_1 *restrict x0 = &x[ib + 0];
        const blk_q4_1 *restrict x1 = &x[ib + 1];
        const blk_q8_1 *restrict y0 = &y[ib + 0];
        const blk_q8_1 *restrict y1 = &y[ib + 1];
        summs += fp16_to_f32(x0->m) * fp16_to_f32(y0->s) + fp16_to_f32(x1->m) * fp16_to_f32(y1->s);
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);
        const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
        const int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8(v0_1, m4b));
        const int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);
        const int32x4_t p_0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v0_0l, v1_0l), v0_0h, v1_0h);
        const int32x4_t p_1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v0_1l, v1_1l), v0_1h, v1_1h);
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), fp16_to_f32(x0->d) * fp16_to_f32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), fp16_to_f32(x1->d) * fp16_to_f32(y1->d));
    }
    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + summs;
    for (; ib < nb; ++ib) {
        int sumi0 = 0, sumi1 = 0;
        for (int j = 0; j < 16; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >> 4);
            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + 16]);
        }
        int sumi = sumi0 + sumi1;
        sumf += (fp16_to_f32(x[ib].d) * fp16_to_f32(y[ib].d)) * sumi + fp16_to_f32(x[ib].m) * fp16_to_f32(y[ib].s);
    }
    *s = sumf;
}

static void vec_dot_q8_0_q8_0(int n, float *restrict s, const void *restrict vx, const void *restrict vy) {
    const int nb = n / 32;
    const blk_q8_0 *restrict x = (const blk_q8_0 *)vx;
    const blk_q8_0 *restrict y = (const blk_q8_0 *)vy;
    int ib = 0;
    float sumf = 0;
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);
    for (; ib + 1 < nb; ib += 2) {
        const blk_q8_0 *restrict x0 = &x[ib + 0];
        const blk_q8_0 *restrict x1 = &x[ib + 1];
        const blk_q8_0 *restrict y0 = &y[ib + 0];
        const blk_q8_0 *restrict y1 = &y[ib + 1];
        const int8x16_t x0_0 = vld1q_s8(x0->qs);
        const int8x16_t x0_1 = vld1q_s8(x0->qs + 16);
        const int8x16_t x1_0 = vld1q_s8(x1->qs);
        const int8x16_t x1_1 = vld1q_s8(x1->qs + 16);
        const int8x16_t y0_0 = vld1q_s8(y0->qs);
        const int8x16_t y0_1 = vld1q_s8(y0->qs + 16);
        const int8x16_t y1_0 = vld1q_s8(y1->qs);
        const int8x16_t y1_1 = vld1q_s8(y1->qs + 16);
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(vdotq_s32(vdupq_n_s32(0), x0_0, y0_0),
                                                           vdotq_s32(vdupq_n_s32(0), x0_1, y0_1))),
                            fp16_to_f32(x0->d) * fp16_to_f32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(vdotq_s32(vdupq_n_s32(0), x1_0, y1_0),
                                                           vdotq_s32(vdupq_n_s32(0), x1_1, y1_1))),
                            fp16_to_f32(x1->d) * fp16_to_f32(y1->d));
    }
    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
    for (; ib < nb; ++ib) {
        int sumi = 0;
        for (int j = 0; j < 32; j++) sumi += x[ib].qs[j] * y[ib].qs[j];
        sumf += sumi * (fp16_to_f32(x[ib].d) * fp16_to_f32(y[ib].d));
    }
    *s = sumf;
}

static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;

static void vec_dot_q4_K_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy) {
    const blk_q4_K *restrict x = (const blk_q4_K *)vx;
    const blk_q8_K *restrict y = (const blk_q8_K *)vy;
    const int nb = n / QK_K;
    uint32_t utmp[4];
    const uint8x16_t m4b = vdupq_n_u8(0xf);
    const int32x4_t mzero = vdupq_n_s32(0);
    int8x16x2_t q4bytes, q8bytes;
    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_f32(x[i].d);
        const float dmin = y[i].d * fp16_to_f32(x[i].dmin);
        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));
        memcpy(utmp, x[i].scales, 12);
        uint32x2_t mins8 = { 0 };
        mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[0] &= kmask1;
        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        sumf -= dmin * vaddvq_s32(prod);
        const uint8_t *scales = (const uint8_t *)utmp;
        const uint8_t *restrict q4 = x[i].qs;
        const int8_t *restrict q8 = y[i].qs;
        int32_t sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK_K / 64; ++j) {
            const uint8x16x2_t q4bits = vld1q_u8_x2(q4); q4 += 32;
            q8bytes = vld1q_s8_x2(q8); q8 += 32;
            q4bytes.val[0] = vreinterpretq_s8_u8(vandq_u8(q4bits.val[0], m4b));
            q4bytes.val[1] = vreinterpretq_s8_u8(vandq_u8(q4bits.val[1], m4b));
            const int32x4_t p1 = vdotq_s32(vdotq_s32(mzero, q4bytes.val[0], q8bytes.val[0]), q4bytes.val[1], q8bytes.val[1]);
            sumi1 += vaddvq_s32(p1) * scales[2 * j + 0];
            q8bytes = vld1q_s8_x2(q8); q8 += 32;
            q4bytes.val[0] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[0], 4));
            q4bytes.val[1] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[1], 4));
            const int32x4_t p2 = vdotq_s32(vdotq_s32(mzero, q4bytes.val[0], q8bytes.val[0]), q4bytes.val[1], q8bytes.val[1]);
            sumi2 += vaddvq_s32(p2) * scales[2 * j + 1];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

static void vec_dot_q6_K_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy) {
    const blk_q6_K *restrict x = (const blk_q6_K *)vx;
    const blk_q8_K *restrict y = (const blk_q8_K *)vy;
    const int nb = n / QK_K;
    float sum = 0;
    const uint8x16_t m4b = vdupq_n_u8(0xF);
    const int32x4_t vzero = vdupq_n_s32(0);
    const uint8x16_t mone = vdupq_n_u8(3);
    int8x16x4_t q6bytes;
    uint8x16x4_t q6h;
    for (int i = 0; i < nb; ++i) {
        const float d_all = fp16_to_f32(x[i].d);
        const uint8_t *restrict q6 = x[i].ql;
        const uint8_t *restrict qh = x[i].qh;
        const int8_t *restrict q8 = y[i].qs;
        const int8_t *restrict scale = x[i].scales;
        const int16x8x2_t q8sums = vld1q_s16_x2(y[i].bsums);
        const int8x16_t scales = vld1q_s8(scale);
        const int16x8x2_t q6scales = { { vmovl_s8(vget_low_s8(scales)), vmovl_s8(vget_high_s8(scales)) } };
        const int32x4_t prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(q8sums.val[0]), vget_low_s16(q6scales.val[0])),
                                                   vmull_s16(vget_high_s16(q8sums.val[0]), vget_high_s16(q6scales.val[0]))),
                                         vaddq_s32(vmull_s16(vget_low_s16(q8sums.val[1]), vget_low_s16(q6scales.val[1])),
                                                   vmull_s16(vget_high_s16(q8sums.val[1]), vget_high_s16(q6scales.val[1]))));
        int32_t isum_mins = vaddvq_s32(prod);
        int32_t isum = 0;
        for (int j = 0; j < QK_K / 128; ++j) {
            uint8x16x2_t qhbits = vld1q_u8_x2(qh); qh += 32;
            uint8x16x4_t q6bits = vld1q_u8_x4(q6); q6 += 64;
            int8x16x4_t q8bytes = vld1q_s8_x4(q8); q8 += 64;
            q6h.val[0] = vshlq_n_u8(vandq_u8(mone, qhbits.val[0]), 4);
            q6h.val[1] = vshlq_n_u8(vandq_u8(mone, qhbits.val[1]), 4);
            uint8x16_t shifted = vshrq_n_u8(qhbits.val[0], 2);
            q6h.val[2] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[1], 2);
            q6h.val[3] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            q6bytes.val[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[0], m4b), q6h.val[0]));
            q6bytes.val[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[1], m4b), q6h.val[1]));
            q6bytes.val[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[2], m4b), q6h.val[2]));
            q6bytes.val[3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[3], m4b), q6h.val[3]));
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes.val[0], q8bytes.val[0])) * scale[0] +
                    vaddvq_s32(vdotq_s32(vzero, q6bytes.val[1], q8bytes.val[1])) * scale[1] +
                    vaddvq_s32(vdotq_s32(vzero, q6bytes.val[2], q8bytes.val[2])) * scale[2] +
                    vaddvq_s32(vdotq_s32(vzero, q6bytes.val[3], q8bytes.val[3])) * scale[3];
            scale += 4;
            q8bytes = vld1q_s8_x4(q8); q8 += 64;
            shifted = vshrq_n_u8(qhbits.val[0], 4);
            q6h.val[0] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[1], 4);
            q6h.val[1] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[0], 6);
            q6h.val[2] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[1], 6);
            q6h.val[3] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            q6bytes.val[0] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[0], 4), q6h.val[0]));
            q6bytes.val[1] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[1], 4), q6h.val[1]));
            q6bytes.val[2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[2], 4), q6h.val[2]));
            q6bytes.val[3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[3], 4), q6h.val[3]));
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes.val[0], q8bytes.val[0])) * scale[0] +
                    vaddvq_s32(vdotq_s32(vzero, q6bytes.val[1], q8bytes.val[1])) * scale[1] +
                    vaddvq_s32(vdotq_s32(vzero, q6bytes.val[2], q8bytes.val[2])) * scale[2] +
                    vaddvq_s32(vdotq_s32(vzero, q6bytes.val[3], q8bytes.val[3])) * scale[3];
            scale += 4;
        }
        sum += d_all * y[i].d * (isum - 32 * isum_mins);
    }
    *s = sum;
}

void hex2_q_vec_dot(int wtype, int n, float *s, const void *vx, const void *vy) {
    switch (wtype) {
        case HEX2_T_Q4_0: vec_dot_q4_0_q8_0(n, s, vx, vy); break;
        case HEX2_T_Q4_1: vec_dot_q4_1_q8_1(n, s, vx, vy); break;
        case HEX2_T_Q8_0: vec_dot_q8_0_q8_0(n, s, vx, vy); break;
        case HEX2_T_Q4_K: vec_dot_q4_K_q8_K(n, s, vx, vy); break;
        case HEX2_T_Q6_K: vec_dot_q6_K_q8_K(n, s, vx, vy); break;
        default: *s = 0.0f; break;
    }
}

/* ------------------------------------------------------------------ M > 1 activations */

static void *alloc64(size_t n) { return aligned_alloc(64, (n + 63U) & ~(size_t)63U); }

void hex2_q_acts_free(hex2_q_acts_t *a) {
    free(a->rows); free(a->pairs); free(a->dpair); free(a->s32); free(a->s16);
    memset(a, 0, sizeof(*a));
}

int hex2_q_acts_init(hex2_q_acts_t *a, int act_type, int K, int m_cap) {
    memset(a, 0, sizeof(*a));
    a->act_type = act_type;
    a->K = K;
    a->row_bytes = hex2_q_row_size(act_type, K);
    const size_t np = (size_t)(m_cap + 1) / 2, nsb = (size_t)K / QK_K;
    if (!a->row_bytes) return -1;
    a->rows = (uint8_t *)alloc64(2U * np * a->row_bytes);
    if (!a->rows) return -1;
    if (act_type == HEX2_T_Q8_K) {
        a->pairs = (int8_t *)alloc64(np * (size_t)K * 2U);
        a->dpair = (float *)alloc64(np * nsb * 4U * sizeof(float));
        a->s32 = (int8_t *)alloc64(np * nsb * 32U);
        a->s16 = (int8_t *)alloc64(np * nsb * 64U);
        if (!a->pairs || !a->dpair || !a->s32 || !a->s16) { hex2_q_acts_free(a); return -1; }
    }
    return 0;
}

/* v = 64 * hi + lo, lo in [0, 63]: |v| <= 4064 for sums of 32 int8 values in [-127, 127] */
static inline void split64(int v, int8_t *hi, int8_t *lo) {
    const int h = v >> 6; /* arithmetic shift: floor(v / 64) */
    *hi = (int8_t)h;
    *lo = (int8_t)(v - 64 * h);
}

void hex2_q_acts_pair(hex2_q_acts_t *a, const float *x, int p) {
    const int K = a->K;
    uint8_t *r0 = a->rows + (size_t)(2 * p) * a->row_bytes, *r1 = r0 + a->row_bytes;
    hex2_q_quantize(a->act_type, x + (size_t)(2 * p) * K, r0, K);
    if (2 * p + 1 < a->M) hex2_q_quantize(a->act_type, x + (size_t)(2 * p + 1) * K, r1, K);
    else memset(r1, 0, a->row_bytes);
    if (a->act_type != HEX2_T_Q8_K) return;
    const int nsb = K / QK_K;
    const blk_q8_K *y0 = (const blk_q8_K *)r0, *y1 = (const blk_q8_K *)r1;
    int8_t *pp = a->pairs + (size_t)p * K * 2U;
    for (int sb = 0; sb < nsb; ++sb) {
        for (int g = 0; g < QK_K / 16; ++g) {
            const int8x16_t q0 = vld1q_s8(y0[sb].qs + 16 * g), q1 = vld1q_s8(y1[sb].qs + 16 * g);
            const int64x2_t a0 = vreinterpretq_s64_s8(q0), a1 = vreinterpretq_s64_s8(q1);
            vst1q_s8(pp + ((size_t)sb * 32U + 2U * g) * 16U, vreinterpretq_s8_s64(vzip1q_s64(a0, a1)));
            vst1q_s8(pp + ((size_t)sb * 32U + 2U * g + 1U) * 16U, vreinterpretq_s8_s64(vzip2q_s64(a0, a1)));
        }
        float *dp = a->dpair + ((size_t)p * nsb + sb) * 4U;
        dp[0] = dp[2] = y0[sb].d;
        dp[1] = dp[3] = y1[sb].d;
        int8_t *s32 = a->s32 + ((size_t)p * nsb + sb) * 32U;   /* [hi|lo][tok][8] */
        int8_t *s16 = a->s16 + ((size_t)p * nsb + sb) * 64U;   /* [group][hi|lo][tok][8] */
        for (int t = 0; t < 2; ++t) {
            const blk_q8_K *y = t ? &y1[sb] : &y0[sb];
            for (int j = 0; j < 8; ++j) {
                split64(y->bsums[2 * j] + y->bsums[2 * j + 1], &s32[8 * t + j], &s32[16 + 8 * t + j]);
                split64(y->bsums[j], &s16[8 * t + j], &s16[16 + 8 * t + j]);
                split64(y->bsums[8 + j], &s16[32 + 8 * t + j], &s16[48 + 8 * t + j]);
            }
        }
    }
}

/* ------------------------------------------------------------------ M > 1 GEMMs */

/* Unpacked 4-row tile: rows (0,1) = pair 0, (2,3) = pair 1 */
typedef struct {
    int8_t *w;      /* [2][K/8][16]: per 8 values, row 2i then row 2i+1 */
    int32_t *sc;    /* [2][K/sub][4]: sub-block scale of rows 2i, 2i, 2i+1, 2i+1 */
    int8_t *mn;     /* [2][K/256][2 or 4][16]: Q4_K: mins (8 per row, interleaved); Q6_K: scales 0-7, 8-15 */
    float *xd;      /* [2][K/256][4]: d of rows 2i, 2i, 2i+1, 2i+1 */
    float *xm;      /* [2][K/256][4]: Q4_K dmin likewise */
} tile_t;

size_t hex2_q_gemm_scratch(int K) {
    const size_t nsb = (size_t)K / QK_K;
    return 4U * (size_t)K + 2U * ((size_t)K / 16U) * 16U + 2U * nsb * 64U + 2U * 2U * nsb * 16U + 256U;
}

static void tile_map(tile_t *t, void *scratch, int K) {
    const size_t nsb = (size_t)K / QK_K;
    uint8_t *p = (uint8_t *)scratch;
    t->w = (int8_t *)p;  p += 4U * (size_t)K;
    t->sc = (int32_t *)p; p += 2U * ((size_t)K / 16U) * 16U;
    t->mn = (int8_t *)p; p += 2U * nsb * 64U;
    t->xd = (float *)p;  p += 2U * nsb * 16U;
    t->xm = (float *)p;
}

/* Store 8 int8 values (k = 8*k8 .. 8*k8+7 of row half h of pair i) */
static inline void tile_put8(const tile_t *t, int K, int i, int h, int k8, int8x8_t v) {
    vst1_s8(t->w + ((size_t)i * (K / 8) + k8) * 16U + 8U * h, v);
}

static void unpack_q4_K(tile_t *t, int K, const void *const rows[4]) {
    const int nsb = K / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0xF);
    for (int q = 0; q < 4; ++q) {
        const int i = q >> 1, h = q & 1;
        const blk_q4_K *x = (const blk_q4_K *)rows[q];
        for (int sb = 0; sb < nsb; ++sb) {
            uint32_t utmp[4];
            memcpy(utmp, x[sb].scales, 12);
            const uint32_t m0 = utmp[1] & kmask1, m1 = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[0] &= kmask1;
            const uint8_t *scales = (const uint8_t *)utmp;
            int8_t *mn = t->mn + ((size_t)i * nsb + sb) * 64U;
            memcpy(mn + 8 * h, &m0, 4);
            memcpy(mn + 8 * h + 4, &m1, 4);
            for (int j = 0; j < 8; ++j) {
                int32_t *sc = t->sc + (((size_t)i * (K / 32) + sb * 8 + j) * 4U);
                sc[2 * h] = sc[2 * h + 1] = scales[j];
            }
            float *xd = t->xd + ((size_t)i * nsb + sb) * 4U, *xm = t->xm + ((size_t)i * nsb + sb) * 4U;
            xd[2 * h] = xd[2 * h + 1] = fp16_to_f32(x[sb].d);
            xm[2 * h] = xm[2 * h + 1] = fp16_to_f32(x[sb].dmin);
            for (int c = 0; c < 4; ++c) {
                const uint8x16_t b0 = vld1q_u8(x[sb].qs + 32 * c), b1 = vld1q_u8(x[sb].qs + 32 * c + 16);
                const int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(b0, m4b)), l1 = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
                const int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), h1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
                const int k8 = sb * 32 + c * 8; /* 64 values per c: lo nibbles k 0-31, hi nibbles k 32-63 */
                tile_put8(t, K, i, h, k8 + 0, vget_low_s8(l0)); tile_put8(t, K, i, h, k8 + 1, vget_high_s8(l0));
                tile_put8(t, K, i, h, k8 + 2, vget_low_s8(l1)); tile_put8(t, K, i, h, k8 + 3, vget_high_s8(l1));
                tile_put8(t, K, i, h, k8 + 4, vget_low_s8(h0)); tile_put8(t, K, i, h, k8 + 5, vget_high_s8(h0));
                tile_put8(t, K, i, h, k8 + 6, vget_low_s8(h1)); tile_put8(t, K, i, h, k8 + 7, vget_high_s8(h1));
            }
        }
    }
}

static void unpack_q6_K(tile_t *t, int K, const void *const rows[4]) {
    const int nsb = K / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0xF), m3 = vdupq_n_u8(3);
    for (int q = 0; q < 4; ++q) {
        const int i = q >> 1, h = q & 1;
        const blk_q6_K *x = (const blk_q6_K *)rows[q];
        for (int sb = 0; sb < nsb; ++sb) {
            int8_t *mn = t->mn + ((size_t)i * nsb + sb) * 64U;
            memcpy(mn + 8 * h, x[sb].scales, 8);          /* group 0: scales 0-7 */
            memcpy(mn + 16 + 8 * h, x[sb].scales + 8, 8); /* group 1: scales 8-15 */
            for (int j = 0; j < 16; ++j) {
                int32_t *sc = t->sc + (((size_t)i * (K / 16) + sb * 16 + j) * 4U);
                sc[2 * h] = sc[2 * h + 1] = x[sb].scales[j];
            }
            float *xd = t->xd + ((size_t)i * nsb + sb) * 4U;
            xd[2 * h] = xd[2 * h + 1] = fp16_to_f32(x[sb].d);
            for (int half = 0; half < 2; ++half) {
                const uint8_t *ql = x[sb].ql + 64 * half, *qh = x[sb].qh + 32 * half;
                const uint8x16_t qh0 = vld1q_u8(qh), qh1 = vld1q_u8(qh + 16);
                for (int s = 0; s < 8; ++s) {
                    /* 16 values k = 128*half + 16*s: low nibbles of ql[16*(s&3)..] for s < 4, high for s >= 4;
                     * 2 high bits from qh[0..15] (even s) or qh[16..31] (odd s), shifted by 2*(s>>1) */
                    const uint8x16_t lb = vld1q_u8(ql + 16 * (s & 3));
                    const uint8x16_t lo = s < 4 ? vandq_u8(lb, m4b) : vshrq_n_u8(lb, 4);
                    const uint8x16_t hb = (s & 1) ? qh1 : qh0;
                    uint8x16_t hs;
                    switch (s >> 1) {
                        case 0: hs = hb; break;
                        case 1: hs = vshrq_n_u8(hb, 2); break;
                        case 2: hs = vshrq_n_u8(hb, 4); break;
                        default: hs = vshrq_n_u8(hb, 6); break;
                    }
                    const int8x16_t v = vreinterpretq_s8_u8(vorrq_u8(lo, vshlq_n_u8(vandq_u8(hs, m3), 4)));
                    const int k8 = sb * 32 + half * 16 + 2 * s;
                    tile_put8(t, K, i, h, k8, vget_low_s8(v));
                    tile_put8(t, K, i, h, k8 + 1, vget_high_s8(v));
                }
            }
        }
    }
}

/* c[i][t] lanes: (row 2i, tok 2t), (2i, 2t+1), (2i+1, 2t), (2i+1, 2t+1) */
static inline void tile_store(float *out, size_t ldo, int r0, int nr, int m0, int M, int i, int t, float32x4_t c) {
    float v[4];
    vst1q_f32(v, c);
    for (int l = 0; l < 4; ++l) {
        const int r = r0 + 2 * i + (l >> 1), m = m0 + 2 * t + (l & 1);
        if (r < nr && m < M) out[(size_t)m * ldo + r] = v[l];
    }
}

/* hi/lo split int8 products: 64 * (a . hi) + (a . lo) */
static inline int32x4_t mm_split(int8x16_t a, const int8_t *hl, size_t lo_off) {
    const int32x4_t z = vdupq_n_s32(0);
    return vaddq_s32(vshlq_n_s32(vmmlaq_s32(z, a, vld1q_s8(hl)), 6), vmmlaq_s32(z, a, vld1q_s8(hl + lo_off)));
}

static void gemm_q4_K(const tile_t *T, int K, const hex2_q_acts_t *a, int r0, int nr, float *out, size_t ldo) {
    const int nsb = K / QK_K, np = (a->M + 1) / 2;
    const int8_t *w0 = T->w, *w1 = T->w + (size_t)K * 2U;
    for (int tp = 0; tp < np; tp += 2) {
        const int tq = (tp + 1 < np) ? tp + 1 : tp;
        const int8_t *x0 = a->pairs + (size_t)tp * K * 2U, *x1 = a->pairs + (size_t)tq * K * 2U;
        float32x4_t f00 = vdupq_n_f32(0.0f), f01 = f00, f10 = f00, f11 = f00;
        for (int sb = 0; sb < nsb; ++sb) {
            int32x4_t i00 = vdupq_n_s32(0), i01 = i00, i10 = i00, i11 = i00;
            for (int j = 0; j < 8; ++j) {
                int32x4_t s00 = vdupq_n_s32(0), s01 = s00, s10 = s00, s11 = s00;
                const size_t o = ((size_t)sb * 32U + 4U * j) * 16U;
                for (int g = 0; g < 4; ++g) {
                    const int8x16_t wa = vld1q_s8(w0 + o + 16U * g), wb = vld1q_s8(w1 + o + 16U * g);
                    const int8x16_t xa = vld1q_s8(x0 + o + 16U * g), xb = vld1q_s8(x1 + o + 16U * g);
                    s00 = vmmlaq_s32(s00, wa, xa); s01 = vmmlaq_s32(s01, wa, xb);
                    s10 = vmmlaq_s32(s10, wb, xa); s11 = vmmlaq_s32(s11, wb, xb);
                }
                const int32x4_t c0 = vld1q_s32(T->sc + ((size_t)sb * 8U + j) * 4U);
                const int32x4_t c1 = vld1q_s32(T->sc + ((size_t)(K / 32) + sb * 8U + j) * 4U);
                i00 = vmlaq_s32(i00, s00, c0); i01 = vmlaq_s32(i01, s01, c0);
                i10 = vmlaq_s32(i10, s10, c1); i11 = vmlaq_s32(i11, s11, c1);
            }
            /* sum_j mins[j] * (sum of the 32 activations of sub-block j), per (row, token) */
            const int8x16_t mn0 = vld1q_s8(T->mn + (size_t)sb * 64U), mn1 = vld1q_s8(T->mn + ((size_t)nsb + sb) * 64U);
            const int8_t *sa = a->s32 + ((size_t)tp * nsb + sb) * 32U, *sbq = a->s32 + ((size_t)tq * nsb + sb) * 32U;
            const int32x4_t p00 = mm_split(mn0, sa, 16), p01 = mm_split(mn0, sbq, 16);
            const int32x4_t p10 = mm_split(mn1, sa, 16), p11 = mm_split(mn1, sbq, 16);
            const float32x4_t ya = vld1q_f32(a->dpair + ((size_t)tp * nsb + sb) * 4U);
            const float32x4_t yb = vld1q_f32(a->dpair + ((size_t)tq * nsb + sb) * 4U);
            const float32x4_t xd0 = vld1q_f32(T->xd + (size_t)sb * 4U), xd1 = vld1q_f32(T->xd + ((size_t)nsb + sb) * 4U);
            const float32x4_t xm0 = vld1q_f32(T->xm + (size_t)sb * 4U), xm1 = vld1q_f32(T->xm + ((size_t)nsb + sb) * 4U);
            /* M = 1 kernel per superblock: sumf -= dmin * mins_dot; sumf += d * isum (dmin, d = y.d * x.dmin, y.d * x.d) */
            f00 = vfmsq_f32(f00, vmulq_f32(ya, xm0), vcvtq_f32_s32(p00));
            f01 = vfmsq_f32(f01, vmulq_f32(yb, xm0), vcvtq_f32_s32(p01));
            f10 = vfmsq_f32(f10, vmulq_f32(ya, xm1), vcvtq_f32_s32(p10));
            f11 = vfmsq_f32(f11, vmulq_f32(yb, xm1), vcvtq_f32_s32(p11));
            f00 = vfmaq_f32(f00, vmulq_f32(ya, xd0), vcvtq_f32_s32(i00));
            f01 = vfmaq_f32(f01, vmulq_f32(yb, xd0), vcvtq_f32_s32(i01));
            f10 = vfmaq_f32(f10, vmulq_f32(ya, xd1), vcvtq_f32_s32(i10));
            f11 = vfmaq_f32(f11, vmulq_f32(yb, xd1), vcvtq_f32_s32(i11));
        }
        tile_store(out, ldo, r0, nr, 0, a->M, 0, tp, f00);
        tile_store(out, ldo, r0, nr, 0, a->M, 1, tp, f10);
        if (tq != tp) {
            tile_store(out, ldo, r0, nr, 0, a->M, 0, tq, f01);
            tile_store(out, ldo, r0, nr, 0, a->M, 1, tq, f11);
        }
    }
}

static void gemm_q6_K(const tile_t *T, int K, const hex2_q_acts_t *a, int r0, int nr, float *out, size_t ldo) {
    const int nsb = K / QK_K, np = (a->M + 1) / 2;
    const int8_t *w0 = T->w, *w1 = T->w + (size_t)K * 2U;
    for (int tp = 0; tp < np; tp += 2) {
        const int tq = (tp + 1 < np) ? tp + 1 : tp;
        const int8_t *x0 = a->pairs + (size_t)tp * K * 2U, *x1 = a->pairs + (size_t)tq * K * 2U;
        float32x4_t f00 = vdupq_n_f32(0.0f), f01 = f00, f10 = f00, f11 = f00;
        for (int sb = 0; sb < nsb; ++sb) {
            int32x4_t i00 = vdupq_n_s32(0), i01 = i00, i10 = i00, i11 = i00;
            for (int j = 0; j < 16; ++j) {
                int32x4_t s00 = vdupq_n_s32(0), s01 = s00, s10 = s00, s11 = s00;
                const size_t o = ((size_t)sb * 32U + 2U * j) * 16U;
                for (int g = 0; g < 2; ++g) {
                    const int8x16_t wa = vld1q_s8(w0 + o + 16U * g), wb = vld1q_s8(w1 + o + 16U * g);
                    const int8x16_t xa = vld1q_s8(x0 + o + 16U * g), xb = vld1q_s8(x1 + o + 16U * g);
                    s00 = vmmlaq_s32(s00, wa, xa); s01 = vmmlaq_s32(s01, wa, xb);
                    s10 = vmmlaq_s32(s10, wb, xa); s11 = vmmlaq_s32(s11, wb, xb);
                }
                const int32x4_t c0 = vld1q_s32(T->sc + ((size_t)sb * 16U + j) * 4U);
                const int32x4_t c1 = vld1q_s32(T->sc + ((size_t)(K / 16) + sb * 16U + j) * 4U);
                i00 = vmlaq_s32(i00, s00, c0); i01 = vmlaq_s32(i01, s01, c0);
                i10 = vmlaq_s32(i10, s10, c1); i11 = vmlaq_s32(i11, s11, c1);
            }
            /* isum_mins = sum_j scale[j] * bsums[j] (16 groups of 16), per (row, token) */
            const int8_t *mr0 = T->mn + (size_t)sb * 64U, *mr1 = T->mn + ((size_t)nsb + sb) * 64U;
            const int8_t *sa = a->s16 + ((size_t)tp * nsb + sb) * 64U, *sbq = a->s16 + ((size_t)tq * nsb + sb) * 64U;
            const int8x16_t g00 = vld1q_s8(mr0), g01 = vld1q_s8(mr0 + 16), g10 = vld1q_s8(mr1), g11 = vld1q_s8(mr1 + 16);
            const int32x4_t p00 = vaddq_s32(mm_split(g00, sa, 16), mm_split(g01, sa + 32, 16));
            const int32x4_t p01 = vaddq_s32(mm_split(g00, sbq, 16), mm_split(g01, sbq + 32, 16));
            const int32x4_t p10 = vaddq_s32(mm_split(g10, sa, 16), mm_split(g11, sa + 32, 16));
            const int32x4_t p11 = vaddq_s32(mm_split(g10, sbq, 16), mm_split(g11, sbq + 32, 16));
            const float32x4_t ya = vld1q_f32(a->dpair + ((size_t)tp * nsb + sb) * 4U);
            const float32x4_t yb = vld1q_f32(a->dpair + ((size_t)tq * nsb + sb) * 4U);
            const float32x4_t xd0 = vld1q_f32(T->xd + (size_t)sb * 4U), xd1 = vld1q_f32(T->xd + ((size_t)nsb + sb) * 4U);
            /* M = 1 kernel per superblock: sum += (d_all * y.d) * (isum - 32 * isum_mins) */
            f00 = vfmaq_f32(f00, vmulq_f32(xd0, ya), vcvtq_f32_s32(vsubq_s32(i00, vshlq_n_s32(p00, 5))));
            f01 = vfmaq_f32(f01, vmulq_f32(xd0, yb), vcvtq_f32_s32(vsubq_s32(i01, vshlq_n_s32(p01, 5))));
            f10 = vfmaq_f32(f10, vmulq_f32(xd1, ya), vcvtq_f32_s32(vsubq_s32(i10, vshlq_n_s32(p10, 5))));
            f11 = vfmaq_f32(f11, vmulq_f32(xd1, yb), vcvtq_f32_s32(vsubq_s32(i11, vshlq_n_s32(p11, 5))));
        }
        tile_store(out, ldo, r0, nr, 0, a->M, 0, tp, f00);
        tile_store(out, ldo, r0, nr, 0, a->M, 1, tp, f10);
        if (tq != tp) {
            tile_store(out, ldo, r0, nr, 0, a->M, 0, tq, f01);
            tile_store(out, ldo, r0, nr, 0, a->M, 1, tq, f11);
        }
    }
}

void hex2_q_gemm(int wtype, const void *W, size_t wrb, int nr, const hex2_q_acts_t *a, float *out, size_t ldo,
                 void *scratch) {
    const int K = a->K;
    if ((wtype == HEX2_T_Q4_K || wtype == HEX2_T_Q6_K) && a->act_type == HEX2_T_Q8_K && a->pairs) {
        tile_t T;
        tile_map(&T, scratch, K);
        for (int r0 = 0; r0 < nr; r0 += 4) {
            const void *rows[4];
            for (int q = 0; q < 4; ++q) rows[q] = (const uint8_t *)W + (size_t)(r0 + q < nr ? r0 + q : nr - 1) * wrb;
            if (wtype == HEX2_T_Q4_K) {
                unpack_q4_K(&T, K, rows);
                gemm_q4_K(&T, K, a, r0, nr, out, ldo);
            } else {
                unpack_q6_K(&T, K, rows);
                gemm_q6_K(&T, K, a, r0, nr, out, ldo);
            }
        }
        return;
    }
    for (int r = 0; r < nr; ++r)
        for (int m = 0; m < a->M; ++m)
            hex2_q_vec_dot(wtype, K, &out[(size_t)m * ldo + r], (const uint8_t *)W + (size_t)r * wrb,
                           a->rows + (size_t)m * a->row_bytes);
}
