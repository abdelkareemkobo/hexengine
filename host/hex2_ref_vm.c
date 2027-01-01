/*
 * HexEngine v3 - Portable pure-C CPU reference .hex2 VM executor.
 * Executes every opcode (0..11), all 5 planar tile weight formats + FP32/FP16 routers,
 * Q8_0 and Q4_0 split-plane KV caches, Sparse MoE, and Track C ASR Conformer/Cross-Attn.
 */

#include "hex2_ref_vm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct hex2_ref_vm {
    uint8_t *owned_buf;
    const uint8_t *buf;
    size_t size, kv_layer_bytes;
    hex2_header_t hdr;
    hex2_ext_hdr_t ext;
    int has_ext, is_asr;
    uint32_t max_seq, kv_fmt, enc_len, moe_cap;
    uint8_t *kv_mem, *cross_kv_mem;
    float *conv;
    size_t conv_stride;
    hex2_kv_t kv[HEX2_MAX_LAYERS], cross_kv[HEX2_MAX_LAYERS];
    hex2_moe_route_t *moe_route;
};

static inline uint16_t rd_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline float    rd_f32(const uint8_t *p) { float    v; memcpy(&v, p, 4); return v; }
static inline uint32_t umax32(uint32_t a, uint32_t b) { return a > b ? a : b; }
static inline float    sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float    silu_f(float x)    { return x * sigmoid_f(x); }
static inline float    softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static inline float    gelu_f(float x)    { return x * sigmoid_f(1.5957691216f * x * (1.0f + 0.044715f * x * x)); }
static inline int      range_ok(size_t total, uint64_t off, uint64_t len) { return off <= total && len <= total - off; }

static inline const float *sram_f32(const hex2_ref_vm_t *vm, uint32_t off, uint64_t count) {
    if (!range_ok((size_t)vm->hdr.sram_bytes, off, count * 4U)) return NULL;
    return (const float *)(vm->buf + vm->hdr.sram_off + off);
}

static void softmax_inplace(float *v, uint32_t n) {
    float mx = v[0], sum = 0.0f;
    for (uint32_t i = 1; i < n; ++i) if (v[i] > mx) mx = v[i];
    for (uint32_t i = 0; i < n; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint32_t i = 0; i < n; ++i) v[i] *= inv;
}

static void renorm_inplace(float *v, uint32_t n) {
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) sum += v[i];
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint32_t i = 0; i < n; ++i) v[i] *= inv;
}

float hex2_ref_f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000U) << 16, e = (h >> 10) & 0x1FU, m = h & 0x3FFU;
    uint32_t u;
    if (e == 0U) {
        if (m == 0U) u = s;
        else {
            int32_t se = 113;
            uint32_t sm = m;
            while ((sm & 0x400U) == 0U) { sm <<= 1; se--; }
            u = s | ((uint32_t)se << 23) | ((sm & 0x3FFU) << 13);
        }
    } else if (e == 31U) {
        u = s | 0x7F800000U | (m << 13);
    } else {
        u = s | ((e + 112U) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t hex2_ref_f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint16_t s = (uint16_t)((u >> 16) & 0x8000U);
    int32_t e = (int32_t)((u >> 23) & 0xFFU) - 112;
    uint32_t m = u & 0x7FFFFFU;
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x800000U;
        const uint32_t sh = (uint32_t)(14 - e);
        return (uint16_t)(s | ((m + (1U << (sh - 1U)) - 1U + ((m >> sh) & 1U)) >> sh));
    }
    if (e >= 31) return (uint16_t)(s | 0x7C00U | ((e == 143 && m) ? 0x200U : 0U));
    const uint32_t r = m + 0xFFFU + ((m >> 13) & 1U);
    if (r & 0x800000U) return (++e >= 31) ? (uint16_t)(s | 0x7C00U) : (uint16_t)(s | ((uint32_t)e << 10));
    return (uint16_t)(s | ((uint32_t)e << 10) | (r >> 13));
}

/* ---------------------------------------------------------------- planar tile matvec */

static float pack4_dot(const uint8_t *grp, uint32_t r, const float *xg, int bias) {
    float s = 0.0f;
    for (uint32_t c = 0; c < 4U; ++c) {
        const uint8_t *p = grp + c * 128U + r * 4U;
        for (uint32_t j = 0; j < 4U; ++j)
            s += (float)((int)(p[j] & 0x0FU) + bias) * xg[c * 8U + j]
               + (float)((int)(p[j] >> 4) + bias) * xg[c * 8U + 4U + j];
    }
    return s;
}

static float sum32(const float *x) { float s = 0.0f; for (uint32_t i = 0; i < 32U; ++i) s += x[i]; return s; }

static int tile_matvec_32(uint32_t fmt, const uint8_t *sb, uint32_t K, const float *x, float acc[32]) {
    memset(acc, 0, 32U * sizeof(float));
    if (fmt == HEX2_W4G32_Q4_0) {
        for (uint32_t k0 = 0; k0 < K; k0 += 64U, sb += 1152U)
            for (uint32_t g = 0; g < 2U; ++g)
                for (uint32_t r = 0; r < 32U; ++r)
                    acc[r] += hex2_ref_f16_to_f32(rd_u16(sb + 1024U + (g * 32U + r) * 2U))
                            * pack4_dot(sb + g * 512U, r, x + k0 + g * 32U, -8);
    } else if (fmt == HEX2_W4G32_Q4_1) {
        for (uint32_t k0 = 0; k0 < K; k0 += 64U, sb += 1280U)
            for (uint32_t g = 0; g < 2U; ++g) {
                const float *xg = x + k0 + g * 32U;
                const float xs = sum32(xg);
                for (uint32_t r = 0; r < 32U; ++r)
                    acc[r] += hex2_ref_f16_to_f32(rd_u16(sb + 1024U + (g * 32U + r) * 2U)) * pack4_dot(sb + g * 512U, r, xg, 0)
                            + hex2_ref_f16_to_f32(rd_u16(sb + 1152U + (g * 32U + r) * 2U)) * xs;
            }
    } else if (fmt == HEX2_W4G32_Q4_K) {
        for (uint32_t k0 = 0; k0 < K; k0 += 256U, sb += 4736U)
            for (uint32_t g = 0; g < 8U; ++g) {
                const float *xg = x + k0 + g * 32U;
                const float xs = sum32(xg);
                for (uint32_t r = 0; r < 32U; ++r) {
                    const float d  = hex2_ref_f16_to_f32(rd_u16(sb + 4096U + r * 2U));
                    const float dm = hex2_ref_f16_to_f32(rd_u16(sb + 4160U + r * 2U));
                    acc[r] += d * (float)sb[4224U + g * 32U + r] * pack4_dot(sb + g * 512U, r, xg, 0)
                            - dm * (float)sb[4480U + g * 32U + r] * xs;
                }
            }
    } else if (fmt == HEX2_W6G16_Q6_K) {
        for (uint32_t k0 = 0; k0 < K; k0 += 256U, sb += 6784U)
            for (uint32_t g = 0; g < 8U; ++g) {
                const uint8_t *grp = sb + g * 768U;
                const float *xg = x + k0 + g * 32U;
                for (uint32_t r = 0; r < 32U; ++r) {
                    const float d = hex2_ref_f16_to_f32(rd_u16(sb + 6144U + r * 2U));
                    float s[2] = { 0.0f, 0.0f };
                    for (uint32_t c = 0; c < 4U; ++c) {
                        const uint8_t *lp = grp + c * 128U + r * 4U, *hp = grp + (4U + (c >> 1)) * 128U + r * 4U;
                        const uint32_t sh = (c & 1U) * 4U;
                        for (uint32_t j = 0; j < 4U; ++j) {
                            const int q0 = (int)((lp[j] & 0x0FU) | (((hp[j] >> sh) & 3U) << 4)) - 32;
                            const int q1 = (int)((lp[j] >> 4) | (((hp[j] >> (sh + 2U)) & 3U) << 4)) - 32;
                            s[c >> 1] += (float)q0 * xg[c * 8U + j] + (float)q1 * xg[c * 8U + 4U + j];
                        }
                    }
                    acc[r] += d * ((float)(int8_t)sb[6272U + (2U * g) * 32U + r] * s[0]
                                 + (float)(int8_t)sb[6272U + (2U * g + 1U) * 32U + r] * s[1]);
                }
            }
    } else if (fmt == HEX2_W8G32_Q8_0) {
        for (uint32_t k0 = 0; k0 < K; k0 += 64U, sb += 2176U)
            for (uint32_t g = 0; g < 2U; ++g) {
                const uint8_t *grp = sb + g * 1024U;
                const float *xg = x + k0 + g * 32U;
                for (uint32_t r = 0; r < 32U; ++r) {
                    float s = 0.0f;
                    for (uint32_t e = 0; e < 8U; ++e)
                        for (uint32_t j = 0; j < 4U; ++j)
                            s += (float)((int)grp[e * 128U + r * 4U + j] - 128) * xg[e * 4U + j];
                    acc[r] += hex2_ref_f16_to_f32(rd_u16(sb + 2048U + (g * 32U + r) * 2U)) * s;
                }
            }
    } else {
        return -1;
    }
    return 0;
}

static int run_tiled_mm(const hex2_ref_vm_t *vm, uint32_t fmt, uint64_t w_off, uint32_t tb,
                        uint32_t N, uint32_t K, const float *src, uint32_t s_stride, uint32_t k_off,
                        float *dst, uint32_t M, const float *bias, int add, int half_res, float scale) {
    const uint32_t sbk = (fmt == HEX2_W4G32_Q4_K || fmt == HEX2_W6G16_Q6_K) ? 256U : 64U;
    if ((N % HEX2_TILE_ROWS) != 0U || !K || (K % sbk) != 0U || k_off + K > s_stride) return -1;
    const uint32_t nt = N / HEX2_TILE_ROWS;
    if (!range_ok((size_t)vm->hdr.tiles_bytes, w_off, (uint64_t)nt * tb)) return -1;
    const uint8_t *base = vm->buf + vm->hdr.tiles_off + w_off;
    float acc[32];
    for (uint32_t m = 0; m < M; ++m) {
        const float *xm = src + (size_t)m * s_stride + k_off;
        float *ym = dst + (size_t)m * N;
        for (uint32_t t = 0; t < nt; ++t) {
            if (tile_matvec_32(fmt, base + (size_t)t * tb, K, xm, acc) != 0) return -1;
            const uint32_t r0 = t * HEX2_TILE_ROWS;
            for (uint32_t r = 0; r < 32U; ++r) {
                float v = (bias ? (acc[r] + bias[r0 + r]) : acc[r]) * (half_res ? 0.5f : 1.0f) * scale;
                ym[r0 + r] = add ? (ym[r0 + r] + v) : v;
            }
        }
    }
    return 0;
}

/* ---------------------------------------------------------------- KV Q8_0 / Q4_0 */

static inline int32_t qround(float f, int32_t lo, int32_t hi) {
    const int32_t v = (int32_t)(f + (f >= 0.0f ? 0.5f : -0.5f));
    return v < lo ? lo : (v > hi ? hi : v);
}

static float amax32(const float *x) {
    float a = 0.0f;
    for (uint32_t i = 0; i < 32U; ++i) { const float ax = fabsf(x[i]); if (ax > a) a = ax; }
    return a;
}

static void kv_store_row(hex2_kv_t kv, uint32_t kv_fmt, uint32_t pos, uint32_t kv_dim,
                         const float *k_row, const float *v_row) {
    const uint32_t row_off = pos * kv_dim;
    const float *srcs[2] = { k_row, v_row };
    int8_t *qs[2] = { kv.kq, kv.vq };
    uint16_t *ss[2] = { kv.ks, kv.vs };
    for (int p = 0; p < 2; ++p) {
        if (kv_fmt == HEX2_KV_Q4_0) {
            for (uint32_t off = 0; off < kv_dim; off += 64U) {
                const float a0 = amax32(srcs[p] + off), a1 = amax32(srcs[p] + off + 32U);
                const float inv0 = a0 > 1e-7f ? (7.0f / a0) : 0.0f, inv1 = a1 > 1e-7f ? (7.0f / a1) : 0.0f;
                ss[p][(row_off + off) / 32U + 0U] = hex2_ref_f32_to_f16(a0 * (1.0f / 7.0f));
                ss[p][(row_off + off) / 32U + 1U] = hex2_ref_f32_to_f16(a1 * (1.0f / 7.0f));
                const uint32_t boff = (row_off + off) >> 1;
                for (uint32_t i = 0; i < 32U; ++i) {
                    const uint32_t q0 = (uint32_t)(qround(srcs[p][off + i] * inv0, -7, 7) + 8);
                    const uint32_t q1 = (uint32_t)(qround(srcs[p][off + 32U + i] * inv1, -7, 7) + 8);
                    qs[p][boff + i] = (int8_t)(uint8_t)(q0 | (q1 << 4));
                }
            }
        } else {
            for (uint32_t off = 0; off < kv_dim; off += 32U) {
                const float a = amax32(srcs[p] + off), inv = a > 1e-7f ? (127.0f / a) : 0.0f;
                ss[p][(row_off + off) / 32U] = hex2_ref_f32_to_f16(a * (1.0f / 127.0f));
                for (uint32_t i = 0; i < 32U; ++i)
                    qs[p][row_off + off + i] = (int8_t)qround(srcs[p][off + i] * inv, -127, 127);
            }
        }
    }
}

static void kv_load_head(const int8_t *q, const uint16_t *sc, uint32_t kv_fmt, uint32_t eo0, uint32_t hd, float *dst) {
    for (uint32_t g = 0; g < hd; g += 32U) {
        const uint32_t eo = eo0 + g;
        const float d = hex2_ref_f16_to_f32(sc[eo >> 5]);
        if (kv_fmt == HEX2_KV_Q4_0) {
            const uint32_t boff = (eo & ~63U) >> 1;
            const int hi = (eo & 32U) != 0U;
            for (uint32_t i = 0; i < 32U; ++i) {
                const uint8_t b = (uint8_t)q[boff + i];
                dst[g + i] = d * (float)((hi ? (int)(b >> 4) : (int)(b & 0x0FU)) - 8);
            }
        } else {
            for (uint32_t i = 0; i < 32U; ++i) dst[g + i] = d * (float)q[eo + i];
        }
    }
}

/* ---------------------------------------------------------------- core ops */

static void apply_norm(const float *src, float *dst, uint32_t M, uint32_t K,
                       const float *gamma, const float *beta, float eps, int is_ln, int add_to_dst) {
    for (uint32_t m = 0; m < M; ++m) {
        const float *x = src + (size_t)m * K;
        float *y = dst + (size_t)m * K;
        double mean = 0.0, ss = 0.0;
        if (is_ln) {
            for (uint32_t i = 0; i < K; ++i) mean += (double)x[i];
            mean /= (double)K;
        }
        for (uint32_t i = 0; i < K; ++i) { const double d = (double)x[i] - mean; ss += d * d; }
        const float inv = (float)(1.0 / sqrt(ss / (double)K + (double)eps)), mf = (float)mean;
        for (uint32_t i = 0; i < K; ++i) {
            const float v = (x[i] - mf) * inv * gamma[i] + (beta ? beta[i] : 0.0f);
            y[i] = add_to_dst ? (y[i] + v) : v;
        }
    }
}

static void apply_rope(float *x, uint32_t rope_dim, uint32_t pos, const float *inv_freq, int neox) {
    const uint32_t half = rope_dim / 2U;
    for (uint32_t i = 0; i < half; ++i) {
        const float ang = (float)pos * inv_freq[i], c = cosf(ang), s = sinf(ang);
        const uint32_t a = neox ? i : (2U * i), b = neox ? (i + half) : (2U * i + 1U);
        const float xa = x[a], xb = x[b];
        x[a] = xa * c - xb * s;
        x[b] = xb * c + xa * s;
    }
}

static int run_gqa_attn(const hex2_ref_vm_t *vm, hex2_kv_t kv, uint32_t n_heads, uint32_t n_kv, uint32_t hd,
                        const float *q_buf, float *out_buf, uint32_t M, uint32_t pos0, uint32_t kv_len,
                        int causal, uint32_t swa_window, uint32_t scale_dim) {
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd, rep = n_heads / n_kv;
    if (!scale_dim) return -1;
    const float scale = 1.0f / sqrtf((float)scale_dim);
    float *scores = (float *)malloc((size_t)kv_len * sizeof(float)), *tmp = (float *)malloc((size_t)hd * sizeof(float));
    if (!scores || !tmp) { free(scores); free(tmp); return -1; }
    for (uint32_t r = 0; r < M; ++r) {
        const uint32_t t_end = causal ? (pos0 + r + 1U) : kv_len;
        const uint32_t t_start = (causal && swa_window && t_end > swa_window) ? (t_end - swa_window) : 0U;
        const uint32_t span = t_end - t_start;
        for (uint32_t h = 0; h < n_heads; ++h) {
            const uint32_t kh = h / rep;
            const float *qh = q_buf + (size_t)r * q_dim + h * hd;
            for (uint32_t t = t_start; t < t_end; ++t) {
                kv_load_head(kv.kq, kv.ks, vm->kv_fmt, t * kv_dim + kh * hd, hd, tmp);
                float dot = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * tmp[d];
                const float cap = causal ? vm->ext.attn_logit_softcap : 0.0f;
                scores[t - t_start] = cap > 0.0f ? cap * tanhf(dot * scale / cap) : dot * scale;
            }
            softmax_inplace(scores, span);
            float *oh = out_buf + (size_t)r * q_dim + h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (uint32_t t = t_start; t < t_end; ++t) {
                kv_load_head(kv.vq, kv.vs, vm->kv_fmt, t * kv_dim + kh * hd, hd, tmp);
                for (uint32_t d = 0; d < hd; ++d) oh[d] += scores[t - t_start] * tmp[d];
            }
        }
    }
    free(tmp); free(scores);
    return 0;
}

static int run_router_topk(hex2_ref_vm_t *vm, const hex2_vm_inst_t *ins, const float *src, uint32_t M) {
    const uint32_t E = ins->n, K = ins->k, eb = (ins->fmt == HEX2_W_FP16) ? 2U : (ins->fmt == HEX2_W_FP32) ? 4U : 0U;
    if (!eb || !E || !K || !ins->aux0 || ins->tile_bytes != K * eb ||
        !range_ok((size_t)vm->hdr.tiles_bytes, ins->w_off, (uint64_t)E * ins->tile_bytes)) return -1;
    if (M > vm->moe_cap) {
        hex2_moe_route_t *nr = (hex2_moe_route_t *)aligned_alloc(128U, (size_t)M * sizeof(*nr));
        if (!nr) return -1;
        free(vm->moe_route); vm->moe_route = nr; vm->moe_cap = M;
    }
    float *z = (float *)malloc((size_t)E * sizeof(float));
    if (!z) return -1;
    const uint8_t *wbase = vm->buf + vm->hdr.tiles_off + ins->w_off;
    float rscale = 1.0f;
    if (ins->aux1) memcpy(&rscale, &ins->aux1, sizeof(rscale));
    const int is_sig = (ins->flags & HEX2_RTR_SIGMOID) != 0U, renorm = (ins->flags & HEX2_RTR_RENORM) != 0U;
    const int tk_first = (ins->flags & HEX2_RTR_TOPK_FIRST) != 0U;
    uint32_t k_exp = ins->aux0 > HEX2_MOE_MAX_TOPK ? HEX2_MOE_MAX_TOPK : ins->aux0;
    if (k_exp > E) k_exp = E;
    for (uint32_t m = 0; m < M; ++m) {
        const float *xm = src + (size_t)m * K;
        for (uint32_t e = 0; e < E; ++e) {
            const uint8_t *wr = wbase + (size_t)e * ins->tile_bytes;
            float acc = 0.0f;
            if (ins->fmt == HEX2_W_FP16) for (uint32_t i = 0; i < K; ++i) acc += xm[i] * hex2_ref_f16_to_f32(rd_u16(wr + i * 2U));
            else                         for (uint32_t i = 0; i < K; ++i) acc += xm[i] * rd_f32(wr + i * 4U);
            z[e] = acc;
        }
        if (!tk_first) {
            if (!is_sig) softmax_inplace(z, E);
            else for (uint32_t e = 0; e < E; ++e) z[e] = sigmoid_f(z[e]);
        }
        hex2_moe_route_t *rt = &vm->moe_route[m];
        memset(rt, 0, sizeof(*rt));
        rt->n_used = k_exp;
        for (uint32_t ki = 0; ki < k_exp; ++ki) {
            uint32_t best_e = 0U; float best_v = -INFINITY; int found = 0;
            for (uint32_t e = 0; e < E; ++e) {
                int used = 0;
                for (uint32_t j = 0; j < ki; ++j) if (rt->exp_id[j] == (uint16_t)e) { used = 1; break; }
                if (!used && (!found || z[e] > best_v)) { best_v = z[e]; best_e = e; found = 1; }
            }
            rt->exp_id[ki] = (uint16_t)best_e; rt->weight[ki] = best_v;
        }
        if (tk_first) {
            if (!is_sig) softmax_inplace(rt->weight, k_exp);
            else { for (uint32_t ki = 0; ki < k_exp; ++ki) rt->weight[ki] = sigmoid_f(rt->weight[ki]); if (renorm) renorm_inplace(rt->weight, k_exp); }
        } else if (renorm) {
            renorm_inplace(rt->weight, k_exp);
        }
        if (rscale != 1.0f) for (uint32_t ki = 0; ki < k_exp; ++ki) rt->weight[ki] *= rscale;
    }
    free(z);
    return 0;
}

static int run_expert_ffn(hex2_ref_vm_t *vm, const hex2_vm_inst_t *ins, const float *src, float *dst, uint32_t M) {
    if (!vm->has_ext || !vm->ext.moe_table_off || !vm->moe_route || M > vm->moe_cap) return -1;
    const uint32_t ffn_e = ins->n, dim = ins->k, E = ins->aux1;
    const uint32_t gu_fmt = HEX2_EFFN_GU_FMT(ins->fmt), dn_fmt = HEX2_EFFN_DN_FMT(ins->fmt), act = HEX2_EFFN_ACT(ins->flags);
    const uint64_t tbl_off = (uint64_t)vm->ext.moe_table_off + ins->w_off;
    if (!range_ok(vm->size, tbl_off, (uint64_t)E * sizeof(hex2_expert_loc_t))) return -1;
    if (!(ins->flags & HEX2_MM_ADD_TO_DST)) memset(dst, 0, (size_t)M * dim * sizeof(float));
    float *gb = (float *)malloc((size_t)ffn_e * 4U), *ub = (float *)malloc((size_t)ffn_e * 4U);
    if (!gb || !ub) { free(gb); free(ub); return -1; }
    int rc = 0;
    for (uint32_t m = 0; m < M && rc == 0; ++m) {
        const hex2_moe_route_t *rt = &vm->moe_route[m];
        for (uint32_t ki = 0; ki < rt->n_used && rc == 0; ++ki) {
            if (rt->exp_id[ki] >= E) { rc = -1; break; }
            hex2_expert_loc_t loc;
            memcpy(&loc, vm->buf + tbl_off + (size_t)rt->exp_id[ki] * sizeof(loc), sizeof(loc));
            const uint64_t go = ((uint64_t)loc.gate_arena << 32) | loc.gate_off;
            const uint64_t uo = ((uint64_t)loc.up_arena << 32)   | loc.up_off;
            const uint64_t doff = ((uint64_t)loc.down_arena << 32) | loc.down_off;
            rc = run_tiled_mm(vm, gu_fmt, go, ins->tile_bytes, ffn_e, dim, src + (size_t)m * dim, dim, 0U, gb, 1U, NULL, 0, 0, 1.0f);
            if (!rc) rc = run_tiled_mm(vm, gu_fmt, uo, ins->tile_bytes, ffn_e, dim, src + (size_t)m * dim, dim, 0U, ub, 1U, NULL, 0, 0, 1.0f);
            if (rc) break;
            for (uint32_t i = 0; i < ffn_e; ++i) {
                const float g = gb[i];
                gb[i] = ((act == HEX2_ACT_GEGLU) ? gelu_f(g) : (act == HEX2_ACT_RELU) ? (g > 0.0f ? g : 0.0f) : silu_f(g)) * ub[i];
            }
            rc = run_tiled_mm(vm, dn_fmt, doff, ins->aux0, dim, ffn_e, gb, ffn_e, 0U, dst + (size_t)m * dim, 1U, NULL, 1, 0, rt->weight[ki]);
        }
    }
    free(ub); free(gb);
    return rc;
}

static int run_rel_pos_attn(const float *Q, const float *K, const float *V, const float *P,
                            const float *u, const float *v, float *O, uint32_t T, uint32_t H, uint32_t hd) {
    const uint32_t D = H * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    float *sc = (float *)malloc((size_t)T * sizeof(float));
    if (!sc) return -1;
    for (uint32_t h = 0; h < H; ++h) {
        const float *uh = u + (size_t)h * hd, *vh = v + (size_t)h * hd;
        for (uint32_t q = 0; q < T; ++q) {
            const float *qh = Q + (size_t)q * D + h * hd;
            const uint32_t pb = (T - 1U) - q;
            for (uint32_t k = 0; k < T; ++k) {
                const float *kh = K + (size_t)k * D + h * hd, *ph = P + (size_t)(pb + k) * D + h * hd;
                float s = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) s += (qh[d] + uh[d]) * kh[d] + (qh[d] + vh[d]) * ph[d];
                sc[k] = s * scale;
            }
            softmax_inplace(sc, T);
            float *oh = O + (size_t)q * D + h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (uint32_t k = 0; k < T; ++k) {
                const float *vk = V + (size_t)k * D + h * hd;
                for (uint32_t d = 0; d < hd; ++d) oh[d] += sc[k] * vk[d];
            }
        }
    }
    free(sc);
    return 0;
}

/* ---------------------------------------------------------------- VM interpreter */

static int exec_program(hex2_ref_vm_t *vm, const uint8_t *prog, uint32_t n_inst,
                        float *slots[8], uint32_t slot_w[8], uint32_t M, uint32_t pos0,
                        uint32_t norm_dim, float norm_eps, int is_enc) {
    const hex2_header_t *hdr = &vm->hdr;
    const uint32_t kv_dim = hdr->n_kv_heads * hdr->head_dim;
    for (uint32_t pc = 0; pc < n_inst; ++pc) {
        hex2_vm_inst_t ins;
        memcpy(&ins, prog + (size_t)pc * sizeof(ins), sizeof(ins));
        if (ins.op == HEX2_OP_HALT) break;
        if (ins.op == HEX2_OP_RMSNORM) {
            const int add_x = (ins.flags & HEX2_NORM_ADD_TO_X) != 0U;
            const uint32_t s_id = HEX2_NORM_SRC(ins.flags);
            const uint32_t d_id = (add_x || (ins.flags & HEX2_NORM_INPLACE)) ? HEX2_SLOT_X : HEX2_SLOT_XNORM;
            const int is_ln = (ins.flags & HEX2_NORM_LAYERNORM) != 0U;
            const float eps = ((ins.flags & HEX2_NORM_POST_EPS) && vm->has_ext && vm->ext.post_norm_eps > 0.0f)
                              ? vm->ext.post_norm_eps : norm_eps;
            const uint32_t K = ins.k ? ins.k : norm_dim;
            const float *gm = sram_f32(vm, ins.aux0, K), *bt = (is_ln && ins.aux1) ? sram_f32(vm, ins.aux1, K) : NULL;
            if (s_id >= 8U || !slots[s_id] || !gm || (is_ln && ins.aux1 && !bt)) return -1;
            apply_norm(slots[s_id], slots[d_id], M, K, gm, bt, eps, is_ln, add_x);
            slot_w[d_id] = K;
        } else if (ins.op == HEX2_OP_MATMUL) {
            const uint32_t s_id = HEX2_MM_SRC(ins.flags), d_id = HEX2_MM_DST(ins.flags);
            if (s_id >= 8U || d_id >= 8U || !slots[s_id] || !slots[d_id]) return -1;
            const float *bias = (ins.flags & HEX2_MM_BIAS) ? sram_f32(vm, ins.aux0, ins.n) : NULL;
            if ((ins.flags & HEX2_MM_BIAS) && !bias) return -1;
            const uint32_t rows = (s_id == HEX2_SLOT_POS) ? (2U * M - 1U) : M;
            if (run_tiled_mm(vm, ins.fmt, ins.w_off, ins.tile_bytes, ins.n, ins.k,
                             slots[s_id], slot_w[s_id] ? slot_w[s_id] : ins.k, ins.aux1, slots[d_id], rows, bias,
                             (ins.flags & HEX2_MM_ADD_TO_DST) != 0U, (ins.flags & HEX2_MM_HALF_RES) != 0U, 1.0f) != 0) return -1;
            slot_w[d_id] = ins.n;
        } else if (ins.op == HEX2_OP_SHORTCONV) {
            if (is_enc || ins.layer >= vm->ext.n_conv_layers || ins.n != hdr->dim ||
                ins.k != vm->ext.shortconv_l_cache || (ins.flags & ~HEX2_SC_NO_WRITE) ||
                slot_w[HEX2_SLOT_Q] != 3U * ins.n) return -1;
            const uint32_t d = ins.k - 1U, dim = ins.n;
            const float *w = sram_f32(vm, ins.aux0, (uint64_t)ins.k * dim);
            if (!w) return -1;
            float *state = vm->conv + ins.layer * vm->conv_stride;
            for (uint32_t c = 0; c < dim; ++c) {
                float window[8];
                for (uint32_t j = 0; j < d; ++j) window[j] = state[j * dim + c];
                for (uint32_t m = 0; m < M; ++m) {
                    const float *b = slots[HEX2_SLOT_Q] + (size_t)m * 3U * dim + c;
                    window[d] = b[0] * b[2U * dim];
                    float sum = 0.0f;
                    for (uint32_t j = 0; j <= d; ++j) sum += window[j] * w[j * dim + c];
                    slots[HEX2_SLOT_XNORM][(size_t)m * dim + c] = b[dim] * sum;
                    memmove(window, window + 1, d * sizeof(float));
                }
                if (!(ins.flags & HEX2_SC_NO_WRITE))
                    for (uint32_t j = 0; j < d; ++j) state[j * dim + c] = window[j];
            }
            slot_w[HEX2_SLOT_XNORM] = dim;
        } else if (ins.op == HEX2_OP_DELTANET) {
            const uint32_t spec = vm->has_ext ? vm->ext.pad : 0U;
            const uint32_t hv = HEX2_DELTANET_HV(spec), hk = HEX2_DELTANET_HK(spec), dh = HEX2_DELTANET_DHEAD(spec);
            const uint32_t key_dim = hk * dh, val_dim = hv * dh, conv_dim = 2U * key_dim + val_dim;
            const uint32_t ba_stride = HEX2_DELTANET_BA_STRIDE(hv);
            if (is_enc || !spec || !hv || !hk || (hv % hk) || !dh || (dh % 32U) || dh > 256U ||
                ins.layer >= vm->ext.n_conv_layers || ins.n != val_dim || ins.k != vm->ext.shortconv_l_cache ||
                ins.fmt != (uint16_t)((hv << 8) | hk) || (ins.flags & ~HEX2_SC_NO_WRITE) ||
                slot_w[HEX2_SLOT_Q] != conv_dim || slot_w[HEX2_SLOT_K] != val_dim || slot_w[HEX2_SLOT_V] != ba_stride)
                return -1;
            const uint32_t d = ins.k - 1U;
            const float *cw = sram_f32(vm, ins.aux0, (uint64_t)ins.k * conv_dim);
            const float *pr = sram_f32(vm, ins.aux1, HEX2_DELTANET_PARAMS_FLOATS(hv, dh));
            if (!cw || !pr) return -1;
            const float *ssm_a = pr, *ssm_dt_bias = pr + hv, *ssm_norm = pr + ba_stride;
            const size_t hist_floats = hex2_conv_hist_bytes(d, conv_dim) / 4U;
            float *layer_st = vm->conv + (size_t)ins.layer * vm->conv_stride;
            float *conv_st = layer_st;
            float *ssm_st = layer_st + hist_floats;
            const int no_write = (ins.flags & HEX2_SC_NO_WRITE) != 0U;
            for (uint32_t c = 0; c < conv_dim; ++c) {
                float window[8];
                for (uint32_t j = 0; j < d; ++j) window[j] = conv_st[(size_t)j * conv_dim + c];
                for (uint32_t m = 0; m < M; ++m) {
                    window[d] = slots[HEX2_SLOT_Q][(size_t)m * conv_dim + c];
                    float sum = 0.0f;
                    for (uint32_t j = 0; j <= d; ++j) sum += window[j] * cw[(size_t)j * conv_dim + c];
                    slots[HEX2_SLOT_Q][(size_t)m * conv_dim + c] = silu_f(sum);
                    memmove(window, window + 1, d * sizeof(float));
                }
                if (!no_write)
                    for (uint32_t j = 0; j < d; ++j) conv_st[(size_t)j * conv_dim + c] = window[j];
            }
            for (uint32_t m = 0; m < M; ++m) {
                float *row = slots[HEX2_SLOT_Q] + (size_t)m * conv_dim;
                for (uint32_t h = 0; h < 2U * hk; ++h) {
                    float *xh = row + (size_t)h * dh;
                    float ss = 0.0f;
                    for (uint32_t i = 0; i < dh; ++i) ss += xh[i] * xh[i];
                    const float inv = 1.0f / sqrtf(ss + hdr->rms_eps);
                    for (uint32_t i = 0; i < dh; ++i) xh[i] *= inv;
                }
            }
            float *s_tmp = no_write ? (float *)malloc((size_t)dh * dh * sizeof(float)) : NULL;
            if (no_write && !s_tmp) return -1;
            const float scale = 1.0f / sqrtf((float)dh);
            for (uint32_t h = 0; h < hv; ++h) {
                float *S = no_write ? s_tmp : (ssm_st + (size_t)h * dh * dh);
                if (no_write) memcpy(S, ssm_st + (size_t)h * dh * dh, (size_t)dh * dh * sizeof(float));
                const uint32_t qk_h = h % hk;
                for (uint32_t m = 0; m < M; ++m) {
                    const float *q = slots[HEX2_SLOT_Q] + (size_t)m * conv_dim + (size_t)qk_h * dh;
                    const float *k = slots[HEX2_SLOT_Q] + (size_t)m * conv_dim + key_dim + (size_t)qk_h * dh;
                    const float *v = slots[HEX2_SLOT_Q] + (size_t)m * conv_dim + 2U * key_dim + (size_t)h * dh;
                    const float *z = slots[HEX2_SLOT_K] + (size_t)m * val_dim + (size_t)h * dh;
                    const float beta = sigmoid_f(slots[HEX2_SLOT_V][(size_t)m * ba_stride + h]);
                    const float g = ssm_a[h] * softplus_f(slots[HEX2_SLOT_V][(size_t)m * ba_stride + hv + h] + ssm_dt_bias[h]);
                    const float decay = expf(g);
                    float out[256];
                    float ss = 0.0f;
                    for (uint32_t j = 0; j < dh; ++j) {
                        float *srow = S + (size_t)j * dh;
                        float dot_k = 0.0f;
                        for (uint32_t i = 0; i < dh; ++i) {
                            srow[i] *= decay;
                            dot_k += srow[i] * k[i];
                        }
                        const float delta = (v[j] - dot_k) * beta;
                        float dot_q = 0.0f;
                        for (uint32_t i = 0; i < dh; ++i) {
                            srow[i] += delta * k[i];
                            dot_q += srow[i] * q[i];
                        }
                        out[j] = dot_q * scale;
                        ss += out[j] * out[j];
                    }
                    const float inv = 1.0f / sqrtf(ss / (float)dh + hdr->rms_eps);
                    float *dst = slots[HEX2_SLOT_XNORM] + (size_t)m * val_dim + (size_t)h * dh;
                    for (uint32_t j = 0; j < dh; ++j) dst[j] = out[j] * inv * ssm_norm[j] * silu_f(z[j]);
                }
            }
            free(s_tmp);
            slot_w[HEX2_SLOT_XNORM] = val_dim;
        } else if (ins.op == HEX2_OP_ATTENTION) {
            if (ins.layer >= hdr->n_layers || pos0 + M > vm->max_seq) return -1;
            const uint32_t hd = hdr->head_dim, q_dim = hdr->n_heads * hd;
            const uint32_t width = vm->ext.n_conv_layers ? ins.k : kv_dim;
            if (!width || width > kv_dim || width % hd || q_dim % width) return -1;
            const uint32_t n_kv = width / hd;
            const int neox = (ins.flags & HEX2_ATT_NEOX) != 0U, qkn = (ins.flags & HEX2_ATT_QK_NORM) != 0U;
            const int no_rope = (ins.flags & HEX2_ATT_NO_ROPE) != 0U || hdr->rope_dim == 0U;
            const float *qn = qkn ? sram_f32(vm, ins.aux0, hd) : NULL, *kn = qkn ? sram_f32(vm, ins.aux1, hd) : NULL;
            const int windowed = (ins.flags & HEX2_ATT_SWA) != 0;
            if (windowed && !vm->ext.sliding_window) return -1;
            const uint32_t freq = windowed && vm->ext.sram_rope_freq_swa_off
                ? vm->ext.sram_rope_freq_swa_off : hdr->sram_rope_freq_off;
            const float *rf = no_rope ? NULL : sram_f32(vm, freq, hdr->rope_dim / 2U);
            if ((qkn && (!qn || !kn)) || (!no_rope && (!rf || hdr->rope_dim > hd || (hdr->rope_dim & 1U)))) return -1;
            for (uint32_t r = 0; r < M; ++r) {
                float *qr = slots[HEX2_SLOT_Q] + (size_t)r * q_dim, *kr = slots[HEX2_SLOT_K] + (size_t)r * width;
                for (uint32_t h = 0; h < hdr->n_heads; ++h) {
                    if (qkn) apply_norm(qr + h * hd, qr + h * hd, 1U, hd, qn, NULL, hdr->rms_eps, 0, 0);
                    if (!no_rope) apply_rope(qr + h * hd, hdr->rope_dim, pos0 + r, rf, neox);
                }
                for (uint32_t h = 0; h < n_kv; ++h) {
                    if (qkn) apply_norm(kr + h * hd, kr + h * hd, 1U, hd, kn, NULL, hdr->rms_eps, 0, 0);
                    if (!no_rope) apply_rope(kr + h * hd, hdr->rope_dim, pos0 + r, rf, neox);
                }
                kv_store_row(vm->kv[ins.layer], vm->kv_fmt, pos0 + r, width, kr, slots[HEX2_SLOT_V] + (size_t)r * width);
            }
            const uint32_t swa = windowed ? vm->ext.sliding_window : 0U;
            const uint32_t scale_dim = (ins.flags & HEX2_ATT_SCALE_EMBD) ? hdr->dim / hdr->n_heads : hd;
            if (run_gqa_attn(vm, vm->kv[ins.layer], hdr->n_heads, n_kv, hd,
                             slots[HEX2_SLOT_Q], slots[HEX2_SLOT_OUT], M, pos0, pos0 + M, 1, swa, scale_dim) != 0) return -1;
            slot_w[HEX2_SLOT_OUT] = q_dim;
        } else if (ins.op == HEX2_OP_SWIGLU) {
            const uint32_t mode = HEX2_SWIGLU_MODE(ins.flags), N = ins.n;
            const float *q = slots[HEX2_SLOT_Q], *k = slots[HEX2_SLOT_K];
            if (mode == HEX2_SWIGLU_SILU) {
                for (size_t i = 0; i < (size_t)M * N; ++i) slots[HEX2_SLOT_Q][i] = silu_f(q[i]);
                slot_w[HEX2_SLOT_Q] = N;
            } else if (mode == HEX2_SWIGLU_RELU) {
                for (size_t i = 0; i < (size_t)M * N; ++i) slots[HEX2_SLOT_XNORM][i] = q[i] > 0.0f ? q[i] : 0.0f;
                slot_w[HEX2_SLOT_XNORM] = N;
            } else if (mode == HEX2_SWIGLU_GLU) {
                for (uint32_t r = 0; r < M; ++r)
                    for (uint32_t i = 0; i < N; ++i)
                        slots[HEX2_SLOT_XNORM][(size_t)r * N + i] = q[(size_t)r * 2U * N + i] * sigmoid_f(q[(size_t)r * 2U * N + N + i]);
                slot_w[HEX2_SLOT_XNORM] = N;
            } else if (mode == HEX2_SWIGLU_SIGMOID_MUL) {
                const uint32_t width = ins.k ? ins.k : 1U;
                if (!N || slot_w[HEX2_SLOT_Q] < N || (uint64_t)N * width != slot_w[HEX2_SLOT_OUT]) return -1;
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t h = 0; h < N; ++h) {
                        const float gate = sigmoid_f(q[(size_t)r * slot_w[HEX2_SLOT_Q] + h]);
                        float *out = slots[HEX2_SLOT_OUT] + ((size_t)r * N + h) * width;
                        for (uint32_t i = 0; i < width; ++i) out[i] *= gate;
                    }
                }
            } else if (mode == HEX2_SWIGLU_GEGLU) {
                for (size_t i = 0; i < (size_t)M * N; ++i) slots[HEX2_SLOT_XNORM][i] = gelu_f(q[i]) * k[i];
                slot_w[HEX2_SLOT_XNORM] = N;
            } else {
                for (size_t i = 0; i < (size_t)M * N; ++i) slots[HEX2_SLOT_XNORM][i] = silu_f(q[i]) * k[i];
                slot_w[HEX2_SLOT_XNORM] = N;
            }
        } else if (ins.op == HEX2_OP_ROUTER_TOPK) {
            const uint32_t s_id = HEX2_MM_SRC(ins.flags);
            if (s_id >= 6U || run_router_topk(vm, &ins, slots[s_id], M) != 0) return -1;
        } else if (ins.op == HEX2_OP_EXPERT_FFN) {
            const uint32_t s_id = HEX2_MM_SRC(ins.flags), d_id = HEX2_MM_DST(ins.flags);
            if (s_id >= 6U || d_id >= 6U || run_expert_ffn(vm, &ins, slots[s_id], slots[d_id], M) != 0) return -1;
            slot_w[d_id] = ins.k;
        } else if (ins.op == HEX2_OP_REL_POS_ATTN) {
            const float *pu = is_enc && vm->has_ext ? sram_f32(vm, ins.aux0, vm->ext.enc_dim) : NULL;
            const float *pv = is_enc && vm->has_ext ? sram_f32(vm, ins.aux1, vm->ext.enc_dim) : NULL;
            if (!pu || !pv || run_rel_pos_attn(slots[HEX2_SLOT_Q], slots[HEX2_SLOT_K], slots[HEX2_SLOT_V],
                                               slots[HEX2_SLOT_POS_P], pu, pv, slots[HEX2_SLOT_OUT],
                                               M, vm->ext.enc_heads, vm->ext.enc_head_dim) != 0) return -1;
            slot_w[HEX2_SLOT_OUT] = vm->ext.enc_dim;
        } else if (ins.op == HEX2_OP_CONV_DW) {
            const float *w = sram_f32(vm, ins.aux0, (uint64_t)ins.k * ins.n);
            const float *b = ins.aux1 ? sram_f32(vm, ins.aux1, ins.n) : NULL;
            if (!w || (ins.aux1 && !b)) return -1;
            const int32_t pad = (int32_t)(ins.k / 2U);
            const int do_silu = (ins.flags & HEX2_CONV_SILU) != 0U;
            for (uint32_t t = 0; t < M; ++t)
                for (uint32_t d = 0; d < ins.n; ++d) {
                    float acc = b ? b[d] : 0.0f;
                    for (uint32_t ki = 0; ki < ins.k; ++ki) {
                        const int32_t ti = (int32_t)t + (int32_t)ki - pad;
                        if (ti >= 0 && (uint32_t)ti < M) acc += slots[HEX2_SLOT_XNORM][(size_t)ti * ins.n + d] * w[(size_t)ki * ins.n + d];
                    }
                    slots[HEX2_SLOT_Q][(size_t)t * ins.n + d] = do_silu ? silu_f(acc) : acc;
                }
            slot_w[HEX2_SLOT_Q] = ins.n;
        } else if (ins.op == HEX2_OP_CROSS_ATTN) {
            if (!vm->is_asr || ins.layer >= hdr->n_layers) return -1;
            if (ins.flags & HEX2_XATTN_WRITE_KV) {
                if (M > vm->max_seq) return -1;
                for (uint32_t t = 0; t < M; ++t)
                    kv_store_row(vm->cross_kv[ins.layer], vm->kv_fmt, t, kv_dim,
                                 slots[HEX2_SLOT_K] + (size_t)t * kv_dim, slots[HEX2_SLOT_V] + (size_t)t * kv_dim);
                vm->enc_len = M;
            } else {
                if (!vm->enc_len || run_gqa_attn(vm, vm->cross_kv[ins.layer], hdr->n_heads, hdr->n_kv_heads, hdr->head_dim,
                                                 slots[HEX2_SLOT_Q], slots[HEX2_SLOT_OUT], M, 0U, vm->enc_len, 0, 0U, hdr->head_dim) != 0) return -1;
                slot_w[HEX2_SLOT_OUT] = hdr->n_heads * hdr->head_dim;
            }
        } else {
            return -1;
        }
    }
    return 0;
}

/* ---------------------------------------------------------------- lifecycle & API */

hex2_ref_vm_t *hex2_ref_vm_open_mem(const uint8_t *data, size_t size, uint32_t max_seq, uint32_t kv_fmt) {
    if (!data || size < sizeof(hex2_header_t)) return NULL;
    hex2_ref_vm_t *vm = (hex2_ref_vm_t *)calloc(1, sizeof(*vm));
    if (!vm) return NULL;
    vm->buf = data; vm->size = size;
    memcpy(&vm->hdr, data, sizeof(vm->hdr));
    const hex2_header_t *h = &vm->hdr;
    if (h->magic != HEX2_MAGIC || h->version != HEX2_VERSION || !h->n_layers || h->n_layers > HEX2_MAX_LAYERS ||
        !h->dim || !h->n_heads || !h->n_kv_heads || (h->n_heads % h->n_kv_heads) || !h->head_dim || (h->head_dim % 32U) ||
        !range_ok(size, h->manifest_off, h->manifest_bytes) || !range_ok(size, h->sram_off, h->sram_bytes) ||
        !range_ok(size, h->tiles_off, h->tiles_bytes) || !range_ok(size, h->vocab_off, h->vocab_bytes) ||
        (uint64_t)h->n_instructions * sizeof(hex2_vm_inst_t) > h->manifest_bytes) { free(vm); return NULL; }
    if (h->ext_off) {
        if (!range_ok(size, h->ext_off, sizeof(hex2_ext_hdr_t))) { free(vm); return NULL; }
        memcpy(&vm->ext, data + h->ext_off, sizeof(vm->ext));
        if (vm->ext.magic != HEX2_EXT_MAGIC || vm->ext.size < sizeof(hex2_ext_hdr_t)) { free(vm); return NULL; }
        vm->has_ext = 1;
        vm->is_asr = (h->runtime_flags & HEX2_HDR_ASR) != 0U;
    }
    vm->max_seq = max_seq ? max_seq : h->max_seq;
    vm->kv_fmt = (kv_fmt == HEX2_REF_KV_AUTO) ? HEX2_HDR_KV_FMT(h->runtime_flags) : kv_fmt;
    const uint32_t kv_dim = h->n_kv_heads * h->head_dim;
    if (!vm->max_seq || (vm->kv_fmt != HEX2_KV_Q8_0 && vm->kv_fmt != HEX2_KV_Q4_0) ||
        (kv_dim % (vm->kv_fmt == HEX2_KV_Q4_0 ? 64U : 32U))) { free(vm); return NULL; }
    if (vm->ext.n_conv_layers) {
        const uint32_t taps = vm->ext.shortconv_l_cache;
        const uint32_t spec = vm->ext.pad;
        if (taps < 2 || taps > 8 || vm->ext.n_conv_layers > h->n_layers || !h->dim || h->dim > 65536 || h->dim % 32) {
            free(vm);
            return NULL;
        }
        if (spec) {
            const uint32_t hv = HEX2_DELTANET_HV(spec), hk = HEX2_DELTANET_HK(spec), dh = HEX2_DELTANET_DHEAD(spec);
            const uint32_t conv_dim = HEX2_DELTANET_CONV_DIM(hv, hk, dh);
            if (!hv || !hk || (hv % hk) || !dh || (dh % 32U) || dh > 256U || conv_dim > 65536U) {
                free(vm);
                return NULL;
            }
            vm->conv_stride = hex2_conv_layer_bytes(taps - 1U, conv_dim, spec) / 4U;
        } else {
            vm->conv_stride = (size_t)(taps - 1) * h->dim;
        }
        vm->conv = (float *)calloc(vm->ext.n_conv_layers * vm->conv_stride, sizeof(float));
        if (!vm->conv) { free(vm); return NULL; }
    }
    vm->kv_layer_bytes = (size_t)hex2_kv_layer_bytes_fmt(vm->max_seq, kv_dim, vm->kv_fmt);
    vm->kv_mem = (uint8_t *)calloc(h->n_layers, vm->kv_layer_bytes);
    if (!vm->kv_mem) { hex2_ref_vm_close(vm); return NULL; }
    for (uint32_t l = 0; l < h->n_layers; ++l)
        vm->kv[l] = hex2_kv_view_fmt(vm->kv_mem + (size_t)l * vm->kv_layer_bytes, vm->max_seq, kv_dim, vm->kv_fmt);
    if (vm->is_asr) {
        vm->cross_kv_mem = (uint8_t *)calloc(h->n_layers, vm->kv_layer_bytes);
        if (!vm->cross_kv_mem) { hex2_ref_vm_close(vm); return NULL; }
        for (uint32_t l = 0; l < h->n_layers; ++l)
            vm->cross_kv[l] = hex2_kv_view_fmt(vm->cross_kv_mem + (size_t)l * vm->kv_layer_bytes, vm->max_seq, kv_dim, vm->kv_fmt);
    }
    return vm;
}

hex2_ref_vm_t *hex2_ref_vm_open(const char *path, uint32_t max_seq, uint32_t kv_fmt) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    const long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    hex2_ref_vm_t *vm = hex2_ref_vm_open_mem(buf, (size_t)sz, max_seq, kv_fmt);
    if (!vm) { free(buf); return NULL; }
    vm->owned_buf = buf;
    return vm;
}

void hex2_ref_vm_close(hex2_ref_vm_t *vm) {
    if (!vm) return;
    free(vm->conv); free(vm->moe_route); free(vm->cross_kv_mem); free(vm->kv_mem); free(vm->owned_buf); free(vm);
}

void hex2_ref_vm_reset_kv(hex2_ref_vm_t *vm) {
    if (!vm) return;
    if (vm->conv) memset(vm->conv, 0, vm->ext.n_conv_layers * vm->conv_stride * sizeof(float));
    memset(vm->kv_mem, 0, (size_t)vm->hdr.n_layers * vm->kv_layer_bytes);
    if (vm->cross_kv_mem) memset(vm->cross_kv_mem, 0, (size_t)vm->hdr.n_layers * vm->kv_layer_bytes);
    vm->enc_len = 0U;
}

const hex2_header_t  *hex2_ref_vm_header(const hex2_ref_vm_t *vm)     { return vm ? &vm->hdr : NULL; }
const hex2_ext_hdr_t *hex2_ref_vm_ext_header(const hex2_ref_vm_t *vm) { return (vm && vm->has_ext) ? &vm->ext : NULL; }
uint32_t              hex2_ref_vm_kv_fmt(const hex2_ref_vm_t *vm)     { return vm ? vm->kv_fmt : 0U; }

int hex2_ref_vm_embed(const hex2_ref_vm_t *vm, int32_t token_id, uint32_t pos, float *out) {
    if (!vm || !out || token_id < 0 || (uint32_t)token_id >= vm->hdr.vocab_size) return -1;
    const uint32_t dim = vm->hdr.dim;
    const uint64_t off = vm->hdr.vocab_emb_off + (uint64_t)(uint32_t)token_id * dim * 2U;
    if (!range_ok((size_t)vm->hdr.vocab_bytes, off, (uint64_t)dim * 2U)) return -1;
    const uint8_t *eb = vm->buf + vm->hdr.vocab_off + off;
    for (uint32_t i = 0; i < dim; ++i) out[i] = hex2_ref_f16_to_f32(rd_u16(eb + i * 2U));
    if (vm->is_asr && vm->has_ext && vm->ext.vocab_pos_off && vm->ext.vocab_emb_norm_w_off) {
        const uint8_t *vb = vm->buf + vm->hdr.vocab_off;
        const float *pe = (const float *)(vb + vm->ext.vocab_pos_off) + (size_t)pos * dim;
        for (uint32_t i = 0; i < dim; ++i) out[i] += pe[i];
        apply_norm(out, out, 1U, dim, (const float *)(vb + vm->ext.vocab_emb_norm_w_off),
                   vm->ext.vocab_emb_norm_b_off ? (const float *)(vb + vm->ext.vocab_emb_norm_b_off) : NULL,
                   vm->hdr.rms_eps, 1, 0);
    }
    return 0;
}

int hex2_ref_vm_step(hex2_ref_vm_t *vm, const float *hidden_in, float *hidden_out, uint32_t m, uint32_t pos0) {
    if (!vm || !hidden_in || !hidden_out || !m || pos0 > vm->max_seq || m > vm->max_seq - pos0) return -1;
    const hex2_header_t *h = &vm->hdr;
    const uint32_t dim = h->dim, qd = h->n_heads * h->head_dim, kd = h->n_kv_heads * h->head_dim;
    const uint32_t ffn = umax32(h->ffn_dim, vm->has_ext ? vm->ext.expert_ffn_dim : 0U);
    const uint32_t spec = vm->has_ext ? vm->ext.pad : 0U;
    const uint32_t dn_hv = HEX2_DELTANET_HV(spec), dn_hk = HEX2_DELTANET_HK(spec), dn_dh = HEX2_DELTANET_DHEAD(spec);
    const uint32_t dn_val = spec ? dn_hv * dn_dh : 0U;
    const uint32_t dn_conv = spec ? HEX2_DELTANET_CONV_DIM(dn_hv, dn_hk, dn_dh) : 0U;
    const uint32_t dn_ba = spec ? HEX2_DELTANET_BA_STRIDE(dn_hv) : 0U;
    if (vm->conv && pos0 == 0) hex2_ref_vm_reset_kv(vm);
    const uint32_t q_width = umax32(umax32(qd, ffn), spec ? dn_conv : (vm->conv ? 3U * dim : dim));
    const uint32_t w[6] = { dim, umax32(umax32(dim, ffn), dn_val), q_width, umax32(umax32(kd, ffn), dn_val), umax32(kd, dn_ba), qd };
    float *slots[8] = { 0 };
    uint32_t slot_w[8] = { dim, 0, 0, 0, 0, 0, 0, 0 };
    for (int i = 0; i < 6; ++i)
        if (!(slots[i] = (float *)calloc((size_t)m * umax32(w[i], 1U), 4U))) { while (--i >= 0) free(slots[i]); return -1; }
    memcpy(slots[HEX2_SLOT_X], hidden_in, (size_t)m * dim * 4U);
    const int rc = exec_program(vm, vm->buf + h->manifest_off, h->n_instructions, slots, slot_w, m, pos0, dim, h->rms_eps, 0);
    if (!rc) memcpy(hidden_out, slots[HEX2_SLOT_X], (size_t)m * dim * 4U);
    for (int i = 0; i < 6; ++i) free(slots[i]);
    return rc;
}

int hex2_ref_vm_encode(hex2_ref_vm_t *vm, const float *enc_in, uint32_t T) {
    if (!vm || !enc_in || !vm->is_asr || !vm->has_ext || !T || T > vm->max_seq) return -1;
    const hex2_ext_hdr_t *e = &vm->ext;
    if ((uint64_t)(vm->hdr.n_instructions + e->enc_n_inst) * sizeof(hex2_vm_inst_t) > vm->hdr.manifest_bytes) return -1;
    const uint32_t ed = e->enc_dim, ef = e->enc_ffn_dim, dd = vm->hdr.dim, pl = 2U * T - 1U;
    const size_t sz[8] = { (size_t)T * ed, (size_t)T * umax32(ed, dd), (size_t)T * umax32(ef, 2U * ed),
                           (size_t)T * umax32(ed, dd), (size_t)T * umax32(ed, dd), (size_t)T * ed, (size_t)pl * ed, (size_t)pl * ed };
    float *slots[8] = { 0 };
    uint32_t slot_w[8] = { ed, 0, 0, 0, 0, 0, ed, ed };
    for (int i = 0; i < 8; ++i)
        if (!(slots[i] = (float *)calloc(sz[i] ? sz[i] : 1U, 4U))) { while (--i >= 0) free(slots[i]); return -1; }
    memcpy(slots[HEX2_SLOT_X], enc_in, (size_t)T * ed * 4U);
    const float neg_ln = -logf(10000.0f) / (float)ed;
    for (uint32_t i = 0; i < pl; ++i) {
        const float pos = (float)((int32_t)(T - 1U) - (int32_t)i);
        for (uint32_t k = 0; k < ed / 2U; ++k) {
            const float ang = pos * expf((float)(2U * k) * neg_ln);
            slots[HEX2_SLOT_POS][(size_t)i * ed + 2U * k] = sinf(ang);
            slots[HEX2_SLOT_POS][(size_t)i * ed + 2U * k + 1U] = cosf(ang);
        }
    }
    const uint8_t *ep = vm->buf + vm->hdr.manifest_off + (size_t)vm->hdr.n_instructions * sizeof(hex2_vm_inst_t);
    const int rc = exec_program(vm, ep, e->enc_n_inst, slots, slot_w, T, 0U, ed, e->enc_ln_eps > 0.0f ? e->enc_ln_eps : 1e-5f, 1);
    for (int i = 0; i < 8; ++i) free(slots[i]);
    return rc;
}

int32_t hex2_ref_vm_lmhead(const hex2_ref_vm_t *vm, const float *hidden, float *logits_out) {
    if (!vm || !hidden || (vm->hdr.dim % 4U) || (vm->hdr.vocab_rows % 16U) || vm->hdr.vocab_size > vm->hdr.vocab_rows) return -1;
    const uint32_t V = vm->hdr.vocab_size, K = vm->hdr.dim, K4 = K / 4U;
    if (!range_ok((size_t)vm->hdr.vocab_bytes, 0U, (uint64_t)vm->hdr.vocab_rows * K) ||
        !range_ok((size_t)vm->hdr.vocab_bytes, vm->hdr.vocab_scales_off, (uint64_t)vm->hdr.vocab_rows * 4U)) return -1;
    const uint8_t *vb = vm->buf + vm->hdr.vocab_off;
    const int8_t *b8 = (const int8_t *)vb;
    const float *sc = (const float *)(vb + vm->hdr.vocab_scales_off), *bias = NULL;
    if (vm->is_asr && vm->has_ext && vm->ext.vocab_bias_off) {
        if (!range_ok((size_t)vm->hdr.vocab_bytes, vm->ext.vocab_bias_off, (uint64_t)vm->hdr.vocab_rows * 4U)) return -1;
        bias = (const float *)(vb + vm->ext.vocab_bias_off);
    }
    int32_t best_id = 0;
    float best_v = -INFINITY;
    for (uint32_t v = 0; v < V; ++v) {
        const int8_t *blk = b8 + (size_t)(v >> 4) * K4 * 64U;
        const uint32_t r = v & 15U;
        float dot = 0.0f;
        for (uint32_t kb = 0; kb < K4; ++kb) {
            const int8_t *w4 = blk + (size_t)kb * 64U + (size_t)r * 4U;
            const float *x4 = hidden + kb * 4U;
            dot += (float)w4[0] * x4[0] + (float)w4[1] * x4[1] + (float)w4[2] * x4[2] + (float)w4[3] * x4[3];
        }
        float lg = dot * sc[v] + (bias ? bias[v] : 0.0f);
        if (vm->has_ext && vm->ext.output_multiplier > 0.0f) lg *= vm->ext.output_multiplier;
        if (vm->has_ext && vm->ext.final_logit_softcap > 0.0f) {
            const float cap = vm->ext.final_logit_softcap;
            lg = cap * tanhf(lg / cap);
        }
        if (logits_out) logits_out[v] = lg;
        if (lg > best_v) { best_v = lg; best_id = (int32_t)v; }
    }
    return best_id;
}

int32_t hex2_ref_vm_forward_tokens(hex2_ref_vm_t *vm, const int32_t *tokens, uint32_t m, uint32_t pos0, float *out_top_logit) {
    if (!vm || !tokens || !m) return -1;
    const uint32_t dim = vm->hdr.dim;
    float *h = (float *)malloc((size_t)m * dim * 4U);
    float *logits = out_top_logit ? (float *)malloc((size_t)vm->hdr.vocab_size * 4U) : NULL;
    if (!h || (out_top_logit && !logits)) { free(h); free(logits); return -1; }
    int32_t next = -1;
    for (uint32_t i = 0; i < m; ++i)
        if (hex2_ref_vm_embed(vm, tokens[i], pos0 + i, h + (size_t)i * dim) != 0) goto done;
    if (hex2_ref_vm_step(vm, h, h, m, pos0) != 0) goto done;
    next = hex2_ref_vm_lmhead(vm, h + (size_t)(m - 1U) * dim, logits);
    if (next >= 0 && out_top_logit) *out_top_logit = logits[next];
done:
    free(logits); free(h);
    return next;
}
