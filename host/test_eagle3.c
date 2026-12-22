#define _GNU_SOURCE
/*
 * HexEngine v2 - Standalone verification and benchmark suite for host/hex2_eagle3.
 *
 * Usage:
 *   ./test_eagle3                          (synthetic Q4_0 GGUF CI self-test)
 *   ./test_eagle3 <eagle3.gguf> [target.gguf]  (real GGUF verification + benchmark)
 *
 * Also honors HEX2_TEST_EAGLE3_GGUF and HEX2_TEST_TARGET_GGUF environment variables.
 */

#include "hex2_eagle3.h"
#include "hex2_gguf.h"
#include "hex2_quant.h"
#include "hex2_sampler.h"
#include "hex2_spec.h"

#include <fcntl.h>
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHECK(cond, ...) do {                                               \
    if (!(cond)) {                                                          \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);              \
        fprintf(stderr, __VA_ARGS__);                                       \
        fprintf(stderr, "\n");                                              \
        exit(1);                                                            \
    }                                                                       \
} while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static float rng_sym(uint64_t *st, float scale) {
    uint32_t r = (uint32_t)(rng_next(st) >> 40);
    return (((float)r / 16777215.0f) * 2.0f - 1.0f) * scale;
}

static double cosine_sim(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0U; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static float max_abs_diff(const float *a, const float *b, uint32_t n) {
    float md = 0.0f;
    for (uint32_t i = 0U; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static inline float fp16_to_f32_scalar(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
}

static inline uint16_t f32_to_fp16_scalar(float f) {
    __fp16 h = (__fp16)f;
    uint16_t bits = 0U;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline float bf16_to_f32_scalar(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* ------------------------------------------------------------------ Scalar Q4_0 / Q6_K dequantizers */

static void dequant_q4_0_row(const uint8_t *src, float *dst, uint32_t n) {
    const uint32_t nb = n / 32U;
    for (uint32_t b = 0U; b < nb; ++b) {
        const uint8_t *blk = src + (size_t)b * 18U;
        uint16_t dh = 0U;
        memcpy(&dh, blk, 2U);
        const float d = fp16_to_f32_scalar(dh);
        const uint8_t *qs = blk + 2U;
        float *out = dst + (size_t)b * 32U;
        for (uint32_t j = 0U; j < 16U; ++j) {
            out[j]       = (float)((int)(qs[j] & 0x0FU) - 8) * d;
            out[j + 16U] = (float)((int)(qs[j] >> 4)    - 8) * d;
        }
    }
}

static void quant_q4_0_row(const float *src, uint8_t *dst, uint32_t n) {
    const uint32_t nb = n / 32U;
    for (uint32_t b = 0U; b < nb; ++b) {
        const float *in = src + (size_t)b * 32U;
        float amax = 0.0f, vmax = 0.0f;
        for (uint32_t j = 0U; j < 32U; ++j) {
            float a = fabsf(in[j]);
            if (a > amax) { amax = a; vmax = in[j]; }
        }
        const float d = vmax / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t *blk = dst + (size_t)b * 18U;
        uint16_t dh = f32_to_fp16_scalar(d);
        memcpy(blk, &dh, 2U);
        uint8_t *qs = blk + 2U;
        for (uint32_t j = 0U; j < 16U; ++j) {
            float x0 = in[j] * id;
            float x1 = in[j + 16U] * id;
            int q0 = (int)(x0 + 8.5f);
            int q1 = (int)(x1 + 8.5f);
            if (q0 < 0) q0 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            if (q1 > 15) q1 = 15;
            qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

static void dequant_q6_k_row(const uint8_t *src, float *dst, uint32_t n) {
    const uint32_t nb = n / 256U;
    for (uint32_t b = 0U; b < nb; ++b) {
        const uint8_t *blk = src + (size_t)b * 210U;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128U;
        const int8_t  *sc = (const int8_t *)(blk + 192U);
        uint16_t dh = 0U;
        memcpy(&dh, blk + 208U, 2U);
        const float d = fp16_to_f32_scalar(dh);
        float *y = dst + (size_t)b * 256U;
        for (uint32_t n128 = 0U; n128 < 2U; ++n128) {
            for (uint32_t l = 0U; l < 32U; ++l) {
                const uint32_t is = l / 16U;
                const int q1 = (int)((ql[l]      & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                const int q3 = (int)((ql[l]      >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                y[l +  0U] = d * (float)sc[is + 0U] * (float)q1;
                y[l + 32U] = d * (float)sc[is + 2U] * (float)q2;
                y[l + 64U] = d * (float)sc[is + 4U] * (float)q3;
                y[l + 96U] = d * (float)sc[is + 6U] * (float)q4;
            }
            y  += 128U;
            ql += 64U;
            qh += 32U;
            sc += 8U;
        }
    }
}

static float scalar_q4_0_q8_0_dot(const uint8_t *w_row, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 32U;
    float sumf = 0.0f;
    for (uint32_t b = 0U; b < nb; ++b) {
        const float *xb = x + (size_t)b * 32U;
        float amax = 0.0f;
        for (uint32_t j = 0U; j < 32U; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        const float yd = amax / 127.0f;
        const float id = (yd != 0.0f) ? (1.0f / yd) : 0.0f;
        const float yd_f16 = fp16_to_f32_scalar(f32_to_fp16_scalar(yd));

        const uint8_t *blk = w_row + (size_t)b * 18U;
        uint16_t dh = 0U;
        memcpy(&dh, blk, 2U);
        const float xd = fp16_to_f32_scalar(dh);
        const uint8_t *qs = blk + 2U;

        int sumi = 0;
        for (uint32_t j = 0U; j < 16U; ++j) {
            int q0 = (int)roundf(xb[j] * id);
            int q1 = (int)roundf(xb[j + 16U] * id);
            if (q0 > 127) q0 = 127;
            if (q0 < -127) q0 = -127;
            if (q1 > 127) q1 = 127;
            if (q1 < -127) q1 = -127;
            sumi += ((int)(qs[j] & 0x0FU) - 8) * q0;
            sumi += ((int)(qs[j] >> 4)    - 8) * q1;
        }
        sumf += (float)sumi * (xd * yd_f16);
    }
    return sumf;
}

static float scalar_mat_row_dot(const uint8_t *map, const hex2_gguf_t *g,
                                const hex2_gguf_tensor_t *t, uint32_t row,
                                const float *x, int use_q8_act) {
    const uint32_t cols = (uint32_t)t->ne[0];
    const size_t rb = hex2_q_row_size(t->type, (int64_t)cols);
    const uint8_t *rp = map + g->data_offset + t->offset + (size_t)row * rb;
    double acc = 0.0;
    if (t->type == HEX2_T_F32) {
        const float *w = (const float *)rp;
        for (uint32_t i = 0U; i < cols; ++i) acc += (double)w[i] * (double)x[i];
        return (float)acc;
    }
    if (t->type == HEX2_T_F16) {
        for (uint32_t i = 0U; i < cols; ++i) {
            uint16_t h = 0U;
            memcpy(&h, rp + (size_t)i * 2U, 2U);
            acc += (double)fp16_to_f32_scalar(h) * (double)x[i];
        }
        return (float)acc;
    }
    if (t->type == HEX2_T_BF16) {
        for (uint32_t i = 0U; i < cols; ++i) {
            uint16_t b = 0U;
            memcpy(&b, rp + (size_t)i * 2U, 2U);
            acc += (double)bf16_to_f32_scalar(b) * (double)x[i];
        }
        return (float)acc;
    }
    if (t->type == HEX2_T_Q4_0) {
        if (use_q8_act) return scalar_q4_0_q8_0_dot(rp, x, cols);
        const uint32_t nb = cols / 32U;
        for (uint32_t b = 0U; b < nb; ++b) {
            const uint8_t *blk = rp + (size_t)b * 18U;
            uint16_t dh = 0U;
            memcpy(&dh, blk, 2U);
            const double d = (double)fp16_to_f32_scalar(dh);
            const uint8_t *qs = blk + 2U;
            const float *xb = x + (size_t)b * 32U;
            double bsum = 0.0;
            for (uint32_t j = 0U; j < 16U; ++j) {
                bsum += (double)((int)(qs[j] & 0x0FU) - 8) * (double)xb[j];
                bsum += (double)((int)(qs[j] >> 4)    - 8) * (double)xb[j + 16U];
            }
            acc += d * bsum;
        }
        return (float)acc;
    }
    CHECK(0, "scalar reference: unsupported weight type %d", t->type);
    return 0.0f;
}

static void scalar_rmsnorm(const float *x, const float *w, float *out, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0U; i < n; ++i) ss += (double)x[i] * (double)x[i];
    const double inv = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (uint32_t i = 0U; i < n; ++i) out[i] = (float)((double)x[i] * inv * (double)w[i]);
}

/* ------------------------------------------------------------------ Pure FP32 scalar reference */

typedef struct {
    const uint8_t *map;
    size_t         map_size;
    hex2_gguf_t    gguf;
    hex2_eagle3_info_t info;
    const __fp16  *target_emb;
    const hex2_gguf_tensor_t *t_fc, *t_q, *t_k, *t_v, *t_o, *t_gt, *t_up, *t_dn, *t_lm;
    const float   *attn_norm, *attn_norm_2, *ffn_norm, *output_norm;
    float         *inv_freq;
    float         *k_cache, *v_cache;
} ref_eagle3_t;

static void ref_init(ref_eagle3_t *r, const char *gguf_path, const hex2_eagle3_t *fast,
                     const __fp16 *target_emb) {
    memset(r, 0, sizeof(*r));
    hex2_eagle3_info(fast, &r->info);
    r->target_emb = target_emb;
    char err[256];
    CHECK(hex2_gguf_open(gguf_path, &r->gguf, err, sizeof(err)) == 0, "ref gguf open: %s", err);
    int fd = open(gguf_path, O_RDONLY);
    struct stat sb;
    CHECK(fd >= 0 && fstat(fd, &sb) == 0, "ref open/stat failed");
    r->map_size = (size_t)sb.st_size;
    void *m = mmap(NULL, r->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    CHECK(m != MAP_FAILED, "ref mmap failed");
    r->map = (const uint8_t *)m;

    r->t_fc = hex2_gguf_find(&r->gguf, "fc.weight");
    r->t_q  = hex2_gguf_find(&r->gguf, "blk.0.attn_q.weight");
    r->t_k  = hex2_gguf_find(&r->gguf, "blk.0.attn_k.weight");
    r->t_v  = hex2_gguf_find(&r->gguf, "blk.0.attn_v.weight");
    r->t_o  = hex2_gguf_find(&r->gguf, "blk.0.attn_output.weight");
    r->t_gt = hex2_gguf_find(&r->gguf, "blk.0.ffn_gate.weight");
    r->t_up = hex2_gguf_find(&r->gguf, "blk.0.ffn_up.weight");
    r->t_dn = hex2_gguf_find(&r->gguf, "blk.0.ffn_down.weight");
    r->t_lm = hex2_gguf_find(&r->gguf, "output.weight");

    const hex2_gguf_tensor_t *tn1 = hex2_gguf_find(&r->gguf, "blk.0.attn_norm.weight");
    const hex2_gguf_tensor_t *tn2 = hex2_gguf_find(&r->gguf, "blk.0.attn_norm_2.weight");
    const hex2_gguf_tensor_t *tnf = hex2_gguf_find(&r->gguf, "blk.0.ffn_norm.weight");
    const hex2_gguf_tensor_t *tno = hex2_gguf_find(&r->gguf, "output_norm.weight");
    CHECK(tn1 && tn2 && tnf && tno && tn1->type == HEX2_T_F32 && tn2->type == HEX2_T_F32 &&
          tnf->type == HEX2_T_F32 && tno->type == HEX2_T_F32, "ref norm tensors must be F32");
    r->attn_norm   = (const float *)(r->map + r->gguf.data_offset + tn1->offset);
    r->attn_norm_2 = (const float *)(r->map + r->gguf.data_offset + tn2->offset);
    r->ffn_norm    = (const float *)(r->map + r->gguf.data_offset + tnf->offset);
    r->output_norm = (const float *)(r->map + r->gguf.data_offset + tno->offset);

    const uint32_t half = r->info.rope_dim / 2U;
    r->inv_freq = (float *)calloc(half, sizeof(float));
    const hex2_gguf_tensor_t *trf = hex2_gguf_find(&r->gguf, "rope_freqs.weight");
    const float *rf = trf ? (const float *)(r->map + r->gguf.data_offset + trf->offset) : NULL;
    for (uint32_t i = 0U; i < half; ++i) {
        double inv = pow((double)r->info.rope_freq_base, -2.0 * (double)i / (double)r->info.rope_dim);
        if (rf && rf[i] != 0.0f) inv /= (double)rf[i];
        r->inv_freq[i] = (float)inv;
    }

    const uint32_t kv_dim = r->info.n_kv_heads * r->info.head_dim;
    r->k_cache = (float *)calloc((size_t)r->info.max_seq * kv_dim, sizeof(float));
    r->v_cache = (float *)calloc((size_t)r->info.max_seq * kv_dim, sizeof(float));
}

static void ref_free(ref_eagle3_t *r) {
    if (r->map && r->map_size) munmap((void *)r->map, r->map_size);
    hex2_gguf_free(&r->gguf);
    free(r->inv_freq);
    free(r->k_cache);
    free(r->v_cache);
}

static void ref_fuse(const ref_eagle3_t *r, const float *h_3x, float *g_out, int use_q8_act) {
    const uint32_t dim = r->info.hidden_size;
    for (uint32_t i = 0U; i < dim; ++i)
        g_out[i] = scalar_mat_row_dot(r->map, &r->gguf, r->t_fc, i, h_3x, use_q8_act);
}

static void ref_step(ref_eagle3_t *r, int tok, const float *g_in, uint32_t pos,
                     float *h_out, float *logits_out, int use_q8_act) {
    const uint32_t dim = r->info.hidden_size;
    const uint32_t ffn = r->info.ffn_size;
    const uint32_t nh = r->info.n_heads;
    const uint32_t nkv = r->info.n_kv_heads;
    const uint32_t hd = r->info.head_dim;
    const uint32_t q_dim = nh * hd;
    const uint32_t kv_dim = nkv * hd;
    const uint32_t half = r->info.rope_dim / 2U;
    const float eps = r->info.rms_eps;

    float *e = (float *)malloc((size_t)dim * sizeof(float));
    float *cat = (float *)malloc((size_t)2U * dim * sizeof(float));
    float *res = (float *)malloc((size_t)dim * sizeof(float));
    float *q = (float *)malloc((size_t)q_dim * sizeof(float));
    float *k = (float *)malloc((size_t)kv_dim * sizeof(float));
    float *v = (float *)malloc((size_t)kv_dim * sizeof(float));
    float *attn = (float *)calloc((size_t)q_dim, sizeof(float));
    float *h = (float *)malloc((size_t)dim * sizeof(float));
    float *hn = (float *)malloc((size_t)dim * sizeof(float));
    float *fmid = (float *)malloc((size_t)ffn * sizeof(float));
    float *hfin = (float *)malloc((size_t)dim * sizeof(float));
    float *sc = (float *)malloc((size_t)(pos + 1U) * sizeof(float));

    const __fp16 *erow = r->target_emb + (size_t)tok * dim;
    for (uint32_t i = 0U; i < dim; ++i) e[i] = (float)erow[i];

    scalar_rmsnorm(e,    r->attn_norm,   cat,       dim, eps);
    scalar_rmsnorm(g_in, r->attn_norm_2, cat + dim, dim, eps);
    memcpy(res, r->info.norm_before_residual ? (cat + dim) : g_in, (size_t)dim * sizeof(float));

    for (uint32_t i = 0U; i < q_dim; ++i)  q[i] = scalar_mat_row_dot(r->map, &r->gguf, r->t_q, i, cat, use_q8_act);
    for (uint32_t i = 0U; i < kv_dim; ++i) k[i] = scalar_mat_row_dot(r->map, &r->gguf, r->t_k, i, cat, use_q8_act);
    for (uint32_t i = 0U; i < kv_dim; ++i) v[i] = scalar_mat_row_dot(r->map, &r->gguf, r->t_v, i, cat, use_q8_act);

    for (uint32_t hh = 0U; hh < nh; ++hh) {
        float *qh = q + (size_t)hh * hd;
        for (uint32_t i = 0U; i < half; ++i) {
            float ang = (float)pos * r->inv_freq[i], c = cosf(ang), s = sinf(ang);
            float x0 = qh[2U * i], x1 = qh[2U * i + 1U];
            qh[2U * i] = x0 * c - x1 * s;
            qh[2U * i + 1U] = x1 * c + x0 * s;
        }
    }
    for (uint32_t kh = 0U; kh < nkv; ++kh) {
        float *khp = k + (size_t)kh * hd;
        for (uint32_t i = 0U; i < half; ++i) {
            float ang = (float)pos * r->inv_freq[i], c = cosf(ang), s = sinf(ang);
            float x0 = khp[2U * i], x1 = khp[2U * i + 1U];
            khp[2U * i] = x0 * c - x1 * s;
            khp[2U * i + 1U] = x1 * c + x0 * s;
        }
    }

    memcpy(r->k_cache + (size_t)pos * kv_dim, k, (size_t)kv_dim * sizeof(float));
    memcpy(r->v_cache + (size_t)pos * kv_dim, v, (size_t)kv_dim * sizeof(float));

    const uint32_t rep = nh / nkv;
    const float scale = 1.0f / sqrtf((float)hd);
    for (uint32_t hh = 0U; hh < nh; ++hh) {
        const uint32_t kh = hh / rep;
        const float *qh = q + (size_t)hh * hd;
        float mx = -3.0e38f;
        for (uint32_t t = 0U; t <= pos; ++t) {
            const float *kt = r->k_cache + (size_t)t * kv_dim + (size_t)kh * hd;
            double dot = 0.0;
            for (uint32_t d = 0U; d < hd; ++d) dot += (double)qh[d] * (double)kt[d];
            sc[t] = (float)dot * scale;
            if (sc[t] > mx) mx = sc[t];
        }
        double sum = 0.0;
        for (uint32_t t = 0U; t <= pos; ++t) { sc[t] = expf(sc[t] - mx); sum += (double)sc[t]; }
        float *oh = attn + (size_t)hh * hd;
        for (uint32_t t = 0U; t <= pos; ++t) {
            const float w = (float)((double)sc[t] / sum);
            const float *vt = r->v_cache + (size_t)t * kv_dim + (size_t)kh * hd;
            for (uint32_t d = 0U; d < hd; ++d) oh[d] += w * vt[d];
        }
    }

    for (uint32_t i = 0U; i < dim; ++i)
        h[i] = res[i] + scalar_mat_row_dot(r->map, &r->gguf, r->t_o, i, attn, use_q8_act);

    scalar_rmsnorm(h, r->ffn_norm, hn, dim, eps);
    for (uint32_t i = 0U; i < ffn; ++i) {
        float g = scalar_mat_row_dot(r->map, &r->gguf, r->t_gt, i, hn, use_q8_act);
        float u = scalar_mat_row_dot(r->map, &r->gguf, r->t_up, i, hn, use_q8_act);
        fmid[i] = (g / (1.0f + expf(-g))) * u;
    }
    for (uint32_t i = 0U; i < dim; ++i)
        h_out[i] = h[i] + scalar_mat_row_dot(r->map, &r->gguf, r->t_dn, i, fmid, use_q8_act);

    if (logits_out) {
        scalar_rmsnorm(h_out, r->output_norm, hfin, dim, eps);
        const uint32_t dv = r->info.draft_vocab;
        for (uint32_t i = 0U; i < dv; ++i)
            logits_out[i] = scalar_mat_row_dot(r->map, &r->gguf, r->t_lm, i, hfin, use_q8_act);
    }

    free(e); free(cat); free(res); free(q); free(k); free(v);
    free(attn); free(h); free(hn); free(fmid); free(hfin); free(sc);
}

/* ------------------------------------------------------------------ Synthetic GGUF generator (CI) */

typedef struct {
    uint8_t *buf;
    size_t   len, cap;
} wbuf_t;

static void wb_put(wbuf_t *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2U : 65536U;
        while (nc < b->len + n) nc *= 2U;
        b->buf = (uint8_t *)realloc(b->buf, nc);
        CHECK(b->buf != NULL, "oom in synth writer");
        b->cap = nc;
    }
    memcpy(b->buf + b->len, src, n);
    b->len += n;
}

static void wb_u32(wbuf_t *b, uint32_t v) { wb_put(b, &v, 4U); }
static void wb_u64(wbuf_t *b, uint64_t v) { wb_put(b, &v, 8U); }
static void wb_f32(wbuf_t *b, float v)    { wb_put(b, &v, 4U); }
static void wb_u8(wbuf_t *b, uint8_t v)   { wb_put(b, &v, 1U); }
static void wb_str(wbuf_t *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    wb_u64(b, n);
    wb_put(b, s, (size_t)n);
}

static void wb_kv_u32(wbuf_t *b, const char *k, uint32_t v) { wb_str(b, k); wb_u32(b, 4U); wb_u32(b, v); }
static void wb_kv_f32(wbuf_t *b, const char *k, float v)    { wb_str(b, k); wb_u32(b, 6U); wb_f32(b, v); }
static void wb_kv_bool(wbuf_t *b, const char *k, uint8_t v) { wb_str(b, k); wb_u32(b, 7U); wb_u8(b, v); }
static void wb_kv_str(wbuf_t *b, const char *k, const char *v) { wb_str(b, k); wb_u32(b, 8U); wb_str(b, v); }
static void wb_kv_u32_arr3(wbuf_t *b, const char *k, uint32_t a, uint32_t c, uint32_t d) {
    wb_str(b, k); wb_u32(b, 9U); wb_u32(b, 4U); wb_u64(b, 3U);
    wb_u32(b, a); wb_u32(b, c); wb_u32(b, d);
}

typedef struct {
    const char *name;
    uint32_t    ndims;
    uint64_t    ne[2];
    uint32_t    type;
    uint8_t    *data;
    size_t      bytes;
    uint64_t    offset;
} synth_t;

static uint8_t *make_q4_0_mat(uint32_t cols, uint32_t rows, uint64_t *rng, float scale, size_t *out_bytes) {
    const size_t rb = hex2_q_row_size(HEX2_T_Q4_0, (int64_t)cols);
    *out_bytes = rb * (size_t)rows;
    uint8_t *buf = (uint8_t *)calloc(1U, *out_bytes);
    float *tmp = (float *)malloc((size_t)cols * sizeof(float));
    CHECK(buf && tmp, "oom");
    for (uint32_t r = 0U; r < rows; ++r) {
        for (uint32_t c = 0U; c < cols; ++c) tmp[c] = rng_sym(rng, scale);
        quant_q4_0_row(tmp, buf + (size_t)r * rb, cols);
    }
    free(tmp);
    return buf;
}

static uint8_t *make_f32_vec(uint32_t n, uint64_t *rng, float base, float jitter, size_t *out_bytes) {
    *out_bytes = (size_t)n * sizeof(float);
    float *buf = (float *)malloc(*out_bytes);
    CHECK(buf != NULL, "oom");
    for (uint32_t i = 0U; i < n; ++i) buf[i] = base + rng_sym(rng, jitter);
    return (uint8_t *)buf;
}

static void write_synth_gguf(const char *path, uint32_t dim, uint32_t ffn,
                             uint32_t nh, uint32_t nkv, uint32_t hd,
                             uint32_t draft_vocab, uint32_t target_vocab) {
    uint64_t rng = 0x5EED1234EA61E3ULL;
    const uint32_t q_dim = nh * hd;
    const uint32_t kv_dim = nkv * hd;

    synth_t ts[15];
    memset(ts, 0, sizeof(ts));
    int nt = 0;

    /* d2t (INT64, type 27): strictly monotonic direct target IDs in [0, target_vocab) */
    int64_t *d2t = (int64_t *)malloc((size_t)draft_vocab * sizeof(int64_t));
    CHECK(d2t != NULL, "oom");
    const uint32_t stride = target_vocab / draft_vocab;
    for (uint32_t i = 0U; i < draft_vocab; ++i)
        d2t[i] = (int64_t)(i * stride + (i & 1U));
    ts[nt++] = (synth_t){ "d2t", 1U, { draft_vocab, 1U }, 27U, (uint8_t *)d2t, (size_t)draft_vocab * 8U, 0U };

    size_t b = 0U;
    uint8_t *p = NULL;
    p = make_q4_0_mat(3U * dim, dim, &rng, 0.08f, &b);
    ts[nt++] = (synth_t){ "fc.weight", 2U, { 3U * dim, dim }, HEX2_T_Q4_0, p, b, 0U };
    p = make_q4_0_mat(dim, draft_vocab, &rng, 0.08f, &b);
    ts[nt++] = (synth_t){ "output.weight", 2U, { dim, draft_vocab }, HEX2_T_Q4_0, p, b, 0U };
    p = make_f32_vec(dim, &rng, 1.1f, 0.2f, &b);
    ts[nt++] = (synth_t){ "output_norm.weight", 1U, { dim, 1U }, HEX2_T_F32, p, b, 0U };

    float *rf = (float *)malloc((size_t)(hd / 2U) * sizeof(float));
    CHECK(rf != NULL, "oom");
    for (uint32_t i = 0U; i < hd / 2U; ++i) rf[i] = (i < hd / 4U) ? 1.0f : 8.0f;
    ts[nt++] = (synth_t){ "rope_freqs.weight", 1U, { hd / 2U, 1U }, HEX2_T_F32, (uint8_t *)rf, (size_t)(hd / 2U) * 4U, 0U };

    p = make_q4_0_mat(2U * dim, kv_dim, &rng, 0.08f, &b);
    ts[nt++] = (synth_t){ "blk.0.attn_k.weight", 2U, { 2U * dim, kv_dim }, HEX2_T_Q4_0, p, b, 0U };
    p = make_f32_vec(dim, &rng, 0.85f, 0.1f, &b);
    ts[nt++] = (synth_t){ "blk.0.attn_norm.weight", 1U, { dim, 1U }, HEX2_T_F32, p, b, 0U };
    p = make_f32_vec(dim, &rng, 0.55f, 0.1f, &b);
    ts[nt++] = (synth_t){ "blk.0.attn_norm_2.weight", 1U, { dim, 1U }, HEX2_T_F32, p, b, 0U };
    p = make_q4_0_mat(q_dim, dim, &rng, 0.08f, &b);
    ts[nt++] = (synth_t){ "blk.0.attn_output.weight", 2U, { q_dim, dim }, HEX2_T_Q4_0, p, b, 0U };
    p = make_q4_0_mat(2U * dim, q_dim, &rng, 0.08f, &b);
    ts[nt++] = (synth_t){ "blk.0.attn_q.weight", 2U, { 2U * dim, q_dim }, HEX2_T_Q4_0, p, b, 0U };
    p = make_q4_0_mat(2U * dim, kv_dim, &rng, 0.08f, &b);
    ts[nt++] = (synth_t){ "blk.0.attn_v.weight", 2U, { 2U * dim, kv_dim }, HEX2_T_Q4_0, p, b, 0U };
    p = make_q4_0_mat(ffn, dim, &rng, 0.08f, &b);
    ts[nt++] = (synth_t){ "blk.0.ffn_down.weight", 2U, { ffn, dim }, HEX2_T_Q4_0, p, b, 0U };
    p = make_q4_0_mat(dim, ffn, &rng, 0.08f, &b);
    ts[nt++] = (synth_t){ "blk.0.ffn_gate.weight", 2U, { dim, ffn }, HEX2_T_Q4_0, p, b, 0U };
    p = make_f32_vec(dim, &rng, 0.6f, 0.1f, &b);
    ts[nt++] = (synth_t){ "blk.0.ffn_norm.weight", 1U, { dim, 1U }, HEX2_T_F32, p, b, 0U };
    p = make_q4_0_mat(dim, ffn, &rng, 0.08f, &b);
    ts[nt++] = (synth_t){ "blk.0.ffn_up.weight", 2U, { dim, ffn }, HEX2_T_Q4_0, p, b, 0U };

    uint64_t off = 0U;
    for (int i = 0; i < nt; ++i) {
        off = (off + 31U) & ~(uint64_t)31U;
        ts[i].offset = off;
        off += (uint64_t)ts[i].bytes;
    }

    wbuf_t wb = { 0 };
    wb_u32(&wb, 0x46554747U); /* GGUF */
    wb_u32(&wb, 3U);          /* v3 */
    wb_u64(&wb, (uint64_t)nt);
    wb_u64(&wb, 15U);         /* n_kv */

    wb_kv_str(&wb,  "general.architecture", "eagle3");
    wb_kv_u32(&wb,  "general.alignment", 32U);
    wb_kv_u32_arr3(&wb, "eagle3.target_layers", 2U, 8U, 13U);
    wb_kv_u32(&wb,  "eagle3.target_hidden_size", dim);
    wb_kv_u32(&wb,  "eagle3.embedding_length", dim);
    wb_kv_u32(&wb,  "eagle3.feed_forward_length", ffn);
    wb_kv_u32(&wb,  "eagle3.block_count", 1U);
    wb_kv_u32(&wb,  "eagle3.attention.head_count", nh);
    wb_kv_u32(&wb,  "eagle3.attention.head_count_kv", nkv);
    wb_kv_u32(&wb,  "eagle3.attention.key_length", hd);
    wb_kv_u32(&wb,  "eagle3.rope.dimension_count", hd);
    wb_kv_f32(&wb,  "eagle3.rope.freq_base", 500000.0f);
    wb_kv_f32(&wb,  "eagle3.attention.layer_norm_rms_epsilon", 1e-5f);
    wb_kv_bool(&wb, "eagle3.norm_before_residual", 0U);
    wb_kv_bool(&wb, "eagle3.norm_before_fc", 0U);

    for (int i = 0; i < nt; ++i) {
        wb_str(&wb, ts[i].name);
        wb_u32(&wb, ts[i].ndims);
        for (uint32_t d = 0U; d < ts[i].ndims; ++d) wb_u64(&wb, ts[i].ne[d]);
        wb_u32(&wb, ts[i].type);
        wb_u64(&wb, ts[i].offset);
    }
    while (wb.len & 31U) wb_u8(&wb, 0U);
    const size_t data_base = wb.len;
    for (int i = 0; i < nt; ++i) {
        while (wb.len < data_base + (size_t)ts[i].offset) wb_u8(&wb, 0U);
        wb_put(&wb, ts[i].data, ts[i].bytes);
        free(ts[i].data);
    }

    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "cannot create %s", path);
    CHECK(fwrite(wb.buf, 1U, wb.len, fp) == wb.len, "write failed");
    fclose(fp);
    free(wb.buf);
}

/* Load target FP16 embeddings from a target GGUF (supports F16, F32, Q4_0, Q6_K). */
static __fp16 *load_target_emb_from_gguf(const char *target_path,
                                         uint32_t *out_vocab, uint32_t *out_dim) {
    hex2_gguf_t g;
    char err[256];
    CHECK(hex2_gguf_open(target_path, &g, err, sizeof(err)) == 0, "target gguf open: %s", err);
    const hex2_gguf_tensor_t *t = hex2_gguf_find(&g, "token_embd.weight");
    CHECK(t != NULL && t->n_dims == 2U, "target GGUF missing token_embd.weight");
    const uint32_t dim = (uint32_t)t->ne[0];
    const uint32_t vocab = (uint32_t)t->ne[1];
    const size_t rb = hex2_q_row_size(t->type, (int64_t)dim);
    CHECK(rb > 0U, "unsupported token_embd.weight type %d", t->type);

    int fd = open(target_path, O_RDONLY);
    struct stat sb;
    CHECK(fd >= 0 && fstat(fd, &sb) == 0, "cannot stat %s", target_path);
    void *m = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    CHECK(m != MAP_FAILED, "mmap failed for %s", target_path);

    const uint8_t *src = (const uint8_t *)m + g.data_offset + t->offset;
    __fp16 *emb = (__fp16 *)malloc((size_t)vocab * dim * sizeof(__fp16));
    float *row_f32 = (float *)malloc((size_t)dim * sizeof(float));
    CHECK(emb && row_f32, "oom loading target embeddings");

    if (t->type == HEX2_T_F16) {
        memcpy(emb, src, (size_t)vocab * dim * sizeof(__fp16));
    } else {
        for (uint32_t v = 0U; v < vocab; ++v) {
            const uint8_t *rp = src + (size_t)v * rb;
            if (t->type == HEX2_T_F32) {
                memcpy(row_f32, rp, (size_t)dim * sizeof(float));
            } else if (t->type == HEX2_T_Q4_0) {
                dequant_q4_0_row(rp, row_f32, dim);
            } else if (t->type == HEX2_T_Q6_K) {
                dequant_q6_k_row(rp, row_f32, dim);
            } else {
                CHECK(0, "unsupported target embedding type %d (%s)", t->type, hex2_q_type_name(t->type));
            }
            __fp16 *dst = emb + (size_t)v * dim;
            for (uint32_t d = 0U; d < dim; ++d) dst[d] = (__fp16)row_f32[d];
        }
    }
    free(row_f32);
    munmap(m, (size_t)sb.st_size);
    hex2_gguf_free(&g);
    *out_vocab = vocab;
    *out_dim   = dim;
    return emb;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* ------------------------------------------------------------------ Full suite runner */

static void run_suite(const char *label, const char *eagle_path,
                      const __fp16 *target_emb, uint32_t target_vocab,
                      int expect_16l_taps, int run_bench) {
    printf("=== EAGLE-3 Suite: %s ===\n", label);

    /* 1. Tap layer formula check & caller CPU affinity preservation check */
    uint32_t taps16[3] = { 0 };
    hex2_eagle3_tap_layers(16U, taps16);
    CHECK(taps16[0] == 2U && taps16[1] == 8U && taps16[2] == 13U,
          "tap_layers(16) = [%u,%u,%u] != [2,8,13]", taps16[0], taps16[1], taps16[2]);

    cpu_set_t aff_before, aff_after_open, aff_after_propose, aff_after_free;
    CPU_ZERO(&aff_before);
    const int have_aff = (sched_getaffinity(0, sizeof(aff_before), &aff_before) == 0);

    hex2_eagle3_t *ctx = hex2_eagle3_open(eagle_path, target_emb, target_vocab, 512U);
    CHECK(ctx != NULL, "hex2_eagle3_open failed for %s", eagle_path);
    if (have_aff) {
        CPU_ZERO(&aff_after_open);
        CHECK(sched_getaffinity(0, sizeof(aff_after_open), &aff_after_open) == 0 &&
              CPU_EQUAL(&aff_before, &aff_after_open),
              "hex2_eagle3_open mutated caller thread CPU affinity!");
    }

    hex2_eagle3_info_t info;
    hex2_eagle3_info(ctx, &info);
    printf("  model: ths=%u dim=%u ffn=%u L=%u nh=%u nkv=%u hd=%u rope=%u dv=%u tv=%u threads=%d\n",
           info.target_hidden_size, info.hidden_size, info.ffn_size, info.n_layers,
           info.n_heads, info.n_kv_heads, info.head_dim, info.rope_dim,
           info.draft_vocab, info.target_vocab, info.n_threads);
    printf("  meta:  tap_layers=[%u,%u,%u] eps=%g freq_base=%g rope_freqs=%d norm_before_res=%d norm_before_fc=%d d2t_delta=%d\n",
           info.tap_layers[0], info.tap_layers[1], info.tap_layers[2],
           info.rms_eps, info.rope_freq_base, info.has_rope_freqs,
           info.norm_before_residual, info.norm_before_fc, info.d2t_was_delta);
    CHECK(info.tap_layers[0] < info.tap_layers[1] && info.tap_layers[1] < info.tap_layers[2],
          "GGUF tap_layers not strictly ascending: [%u,%u,%u]",
          info.tap_layers[0], info.tap_layers[1], info.tap_layers[2]);
    if (expect_16l_taps) {
        CHECK(info.tap_layers[0] == 2U && info.tap_layers[1] == 8U && info.tap_layers[2] == 13U,
              "16L GGUF tap_layers mismatch");
    }

    /* 2. Test 1: Exhaustive d2t verification */
    const uint32_t *d2t = hex2_eagle3_d2t(ctx);
    CHECK(d2t != NULL, "d2t table is NULL");
    uint8_t *seen = (uint8_t *)calloc(info.target_vocab, 1U);
    CHECK(seen != NULL, "oom");
    uint32_t unique_cnt = 0U;
    for (uint32_t i = 0U; i < info.draft_vocab; ++i) {
        const uint32_t tid = d2t[i];
        CHECK(tid < info.target_vocab, "d2t[%u]=%u >= target_vocab %u", i, tid, info.target_vocab);
        CHECK(hex2_eagle3_map_token(ctx, i) == (int)tid, "map_token mismatch at %u", i);
        if (i > 0U) CHECK(d2t[i - 1U] < tid, "d2t not strictly monotonic at %u (%u >= %u)", i, d2t[i - 1U], tid);
        if (!seen[tid]) { seen[tid] = 1U; unique_cnt++; }
    }
    CHECK(unique_cnt == info.draft_vocab, "d2t unique=%u != draft_vocab=%u", unique_cnt, info.draft_vocab);
    CHECK(hex2_eagle3_map_token(ctx, info.draft_vocab) == -1, "map_token OOB did not return -1");
    free(seen);
    printf("  [PASS] Test 1 (d2t): %u/%u unique, strictly monotonic, range [%u..%u] < %u\n",
           unique_cnt, info.draft_vocab, d2t[0], d2t[info.draft_vocab - 1U], info.target_vocab);

    /* 3. Test 2: Scalar FP32 reference vs multi-threaded hex2_quant fast path */
    const uint32_t dim = info.hidden_size;
    const uint32_t h3_dim = 3U * info.target_hidden_size;
    const uint32_t dv = info.draft_vocab;
    const uint32_t n_prompt = 4U;

    uint64_t rng = 0xCAFEBABE12345678ULL;
    float *h3x = (float *)malloc((size_t)(n_prompt + 4U) * h3_dim * sizeof(float));
    float *g_fast = (float *)malloc((size_t)(n_prompt + 4U) * dim * sizeof(float));
    float *g_ref  = (float *)malloc((size_t)(n_prompt + 4U) * dim * sizeof(float));
    float *h_ref  = (float *)malloc((size_t)dim * sizeof(float));
    float *logits_ref = (float *)malloc((size_t)dv * sizeof(float));
    CHECK(h3x && g_fast && g_ref && h_ref && logits_ref, "oom");

    for (uint32_t i = 0U; i < (n_prompt + 4U) * h3_dim; ++i) h3x[i] = rng_sym(&rng, 0.5f);
    int prompt_toks[8];
    for (int i = 0; i < 8; ++i) prompt_toks[i] = (int)d2t[(uint32_t)(i * 17 + 5) % dv];

    ref_eagle3_t ref_q8, ref_fp32;
    ref_init(&ref_q8,   eagle_path, ctx, target_emb);
    ref_init(&ref_fp32, eagle_path, ctx, target_emb);

    CHECK(hex2_eagle3_fuse_hidden(ctx, h3x, g_fast, n_prompt) == 0, "fuse_hidden failed");
    for (uint32_t i = 0U; i < n_prompt; ++i)
        ref_fuse(&ref_q8, h3x + (size_t)i * h3_dim, g_ref + (size_t)i * dim, 1);
    const double cos_fc_q8 = cosine_sim(g_fast, g_ref, n_prompt * dim);
    const float  md_fc_q8  = max_abs_diff(g_fast, g_ref, n_prompt * dim);

    float *g_ref_fp32 = (float *)malloc((size_t)n_prompt * dim * sizeof(float));
    CHECK(g_ref_fp32 != NULL, "oom");
    for (uint32_t i = 0U; i < n_prompt; ++i)
        ref_fuse(&ref_fp32, h3x + (size_t)i * h3_dim, g_ref_fp32 + (size_t)i * dim, 0);
    const double cos_fc_fp32 = cosine_sim(g_fast, g_ref_fp32, n_prompt * dim);

    /* Prefill positions 0..n_prompt-2 on fast, scalar Q8 ref, and pure FP32 ref */
    CHECK(hex2_eagle3_prefill(ctx, prompt_toks, h3x, n_prompt - 1U, 0U) == 0, "prefill failed");
    for (uint32_t p = 0U; p < n_prompt - 1U; ++p) {
        ref_step(&ref_q8,   prompt_toks[p], g_ref      + (size_t)p * dim, p, h_ref, NULL, 1);
        ref_step(&ref_fp32, prompt_toks[p], g_ref_fp32 + (size_t)p * dim, p, h_ref, NULL, 0);
    }

    int tok0_fast = -1;
    float prob0_fast = 0.0f;
    CHECK(hex2_eagle3_propose(ctx, prompt_toks[n_prompt - 1U],
                              g_fast + (size_t)(n_prompt - 1U) * dim,
                              n_prompt - 1U, 1, &tok0_fast, &prob0_fast) == 1, "propose step0 failed");

    ref_step(&ref_q8, prompt_toks[n_prompt - 1U], g_ref + (size_t)(n_prompt - 1U) * dim,
             n_prompt - 1U, h_ref, logits_ref, 1);
    const double cos_h0_q8 = cosine_sim(hex2_eagle3_last_hidden(ctx), h_ref, dim);
    const double cos_l0_q8 = cosine_sim(hex2_eagle3_last_logits(ctx), logits_ref, dv);
    const float  md_l0_q8  = max_abs_diff(hex2_eagle3_last_logits(ctx), logits_ref, dv);
    int bi_q8 = 0;
    for (uint32_t r = 1U; r < dv; ++r)
        if (logits_ref[r] > logits_ref[bi_q8]) bi_q8 = (int)r;
    const int tok0_q8 = (int)d2t[bi_q8];

    ref_step(&ref_fp32, prompt_toks[n_prompt - 1U], g_ref_fp32 + (size_t)(n_prompt - 1U) * dim,
             n_prompt - 1U, h_ref, logits_ref, 0);
    const double cos_h0_fp32 = cosine_sim(hex2_eagle3_last_hidden(ctx), h_ref, dim);
    const double cos_l0_fp32 = cosine_sim(hex2_eagle3_last_logits(ctx), logits_ref, dv);
    int bi_fp32 = 0;
    for (uint32_t r = 1U; r < dv; ++r)
        if (logits_ref[r] > logits_ref[bi_fp32]) bi_fp32 = (int)r;
    const int tok0_fp32 = (int)d2t[bi_fp32];

    CHECK(cos_fc_q8 >= 0.999999 && cos_h0_q8 >= 0.999999 && cos_l0_q8 >= 0.999999,
          "scalar Q4_0xQ8_0 ref mismatch: cos_fc=%.8f cos_h0=%.8f cos_l0=%.8f",
          cos_fc_q8, cos_h0_q8, cos_l0_q8);
    CHECK(tok0_fast == tok0_q8, "argmax mismatch vs scalar Q8 ref: fast=%d ref=%d", tok0_fast, tok0_q8);
    CHECK(cos_fc_fp32 >= 0.9999 && cos_h0_fp32 >= 0.9999 && cos_l0_fp32 >= 0.9995,
          "FP32 dequant ref mismatch: cos_fc=%.6f cos_h0=%.6f cos_l0=%.6f",
          cos_fc_fp32, cos_h0_fp32, cos_l0_fp32);
    CHECK(prob0_fast == 1.0f, "deterministic argmax draft_prob must be 1.0f, got %.6f", prob0_fast);
    if (have_aff) {
        CPU_ZERO(&aff_after_propose);
        CHECK(sched_getaffinity(0, sizeof(aff_after_propose), &aff_after_propose) == 0 &&
              CPU_EQUAL(&aff_before, &aff_after_propose),
              "hex2_eagle3_propose mutated caller thread CPU affinity!");
    }
    printf("  [PASS] Test 2A (scalar Q4_0xQ8_0 ref vs MT fast): cos_fc=%.8f cos_h0=%.8f cos_l0=%.8f (max_diff_fc=%.2e max_diff_l0=%.2e, tok=%d==%d)\n",
           cos_fc_q8, cos_h0_q8, cos_l0_q8, md_fc_q8, md_l0_q8, tok0_fast, tok0_q8);
    printf("  [PASS] Test 2B (pure FP32 dequant ref vs Q8_0 fast): cos_fc=%.6f cos_h0=%.6f cos_l0=%.6f (tok fast=%d fp32=%d, q_draft=%.1f)\n",
           cos_fc_fp32, cos_h0_fp32, cos_l0_fp32, tok0_fast, tok0_fp32, prob0_fast);

    free(g_ref_fp32);
    ref_free(&ref_q8);
    ref_free(&ref_fp32);

    /* 3b. Test 2C: Lossless rejection sampling at temp > 0 via hex2_spec_verify_sample() */
    {
        hex2_sampler_params_t sp = { .temp = 0.8f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f,
                                     .repeat_penalty = 1.0f, .repeat_last_n = 0, .seed = 0x12345678ULL };
        hex2_sampler_t sampler;
        hex2_sampler_init(&sampler, &sp);

        /* 8 candidate target tokens including tok0_fast with realistic logits */
        const int n_cand = 8;
        hex2_logit_pair_t cands[8];
        const float raw_logits[8] = { 2.4f, 1.9f, 1.5f, 1.1f, 0.7f, 0.3f, -0.2f, -0.8f };
        for (int i = 0; i < n_cand; ++i) {
            cands[i].id = (i == 0) ? tok0_fast : (int)d2t[(uint32_t)(i * 31 + 7) % dv];
            if (i > 0 && cands[i].id == tok0_fast) cands[i].id = (int)d2t[(uint32_t)(i * 31 + 8) % dv];
            cands[i].logit = raw_logits[i];
        }
        double p_exact[8];
        double z = 0.0;
        for (int i = 0; i < n_cand; ++i) {
            p_exact[i] = exp((double)(raw_logits[i] - raw_logits[0]) / (double)sp.temp);
            z += p_exact[i];
        }
        for (int i = 0; i < n_cand; ++i) p_exact[i] /= z;

        const int trials = 40000;
        int counts[8] = { 0 };
        int acc_cnt = 0;
        for (int tr = 0; tr < trials; ++tr) {
            int accepted = 0, tok_out = -1;
            float logit_out = 0.0f;
            CHECK(hex2_spec_verify_sample(&sampler, cands, NULL, n_cand,
                                          tok0_fast, prob0_fast,
                                          &accepted, &tok_out, &logit_out) == 0,
                  "hex2_spec_verify_sample failed");
            if (accepted) ++acc_cnt;
            int found = 0;
            for (int i = 0; i < n_cand; ++i) {
                if (cands[i].id == tok_out) { counts[i]++; found = 1; break; }
            }
            CHECK(found, "verify_sample returned unknown token %d", tok_out);
        }
        double max_err = 0.0;
        for (int i = 0; i < n_cand; ++i) {
            double emp = (double)counts[i] / (double)trials;
            double err = fabs(emp - p_exact[i]);
            if (err > max_err) max_err = err;
        }
        double emp_acc = (double)acc_cnt / (double)trials;
        CHECK(max_err < 0.015, "lossless temp>0 distribution mismatch: max_err=%.4f", max_err);
        CHECK(fabs(emp_acc - p_exact[0]) < 0.015,
              "lossless acceptance rate mismatch: emp=%.4f exact=%.4f", emp_acc, p_exact[0]);
        printf("  [PASS] Test 2C (lossless temp=0.8 verify_sample, N=%d): max_prob_err=%.4f (acc=%.4f vs p_target=%.4f)\n",
               trials, max_err, emp_acc, p_exact[0]);
    }

    /* 4. Test 3A: KV rollback + accept_hidden vs clean replay (bit-for-bit!) */
    hex2_eagle3_t *ctx_rb = hex2_eagle3_open(eagle_path, target_emb, target_vocab, 512U);
    hex2_eagle3_t *ctx_cl = hex2_eagle3_open(eagle_path, target_emb, target_vocab, 512U);
    CHECK(ctx_rb && ctx_cl, "open rollback/clean contexts failed");

    /* Path A: prefill 0..2, propose K=5 at pos 3 (writes 3..7), accept 2 with target h3x, propose K=5 at pos 6 */
    CHECK(hex2_eagle3_prefill(ctx_rb, prompt_toks, h3x, 3U, 0U) == 0, "rb prefill failed");
    CHECK(hex2_eagle3_fuse_hidden(ctx_rb, h3x + (size_t)3U * h3_dim, g_fast, 1U) == 0, "rb fuse failed");
    int draft_first[5] = { 0 };
    CHECK(hex2_eagle3_propose(ctx_rb, prompt_toks[3], g_fast, 3U, 5, draft_first, NULL) == 5, "rb propose1 failed");
    CHECK(hex2_eagle3_kv_len(ctx_rb) == 8U, "expected kv_len=8, got %u", hex2_eagle3_kv_len(ctx_rb));

    /* Suppose target verified (prompt_toks[3], draft_first[0..4]), accepted 2 (draft_first[0], draft_first[1]),
     * and emitted corrected token prompt_toks[6] as emitted[2], with target hidden states h3x[4..6]. */
    int emitted[3] = { draft_first[0], draft_first[1], prompt_toks[6] };
    CHECK(hex2_eagle3_accept_hidden(ctx_rb, emitted, h3x + (size_t)4U * h3_dim, 2) == 0, "accept_hidden failed");
    CHECK(hex2_eagle3_kv_len(ctx_rb) == 6U, "expected kv_len=6 after accept_hidden, got %u", hex2_eagle3_kv_len(ctx_rb));

    hex2_drafter_t *d_rb = hex2_eagle3_as_drafter(ctx_rb);
    CHECK(d_rb != NULL, "as_drafter failed");
    int hist_rb[7] = { prompt_toks[0], prompt_toks[1], prompt_toks[2], prompt_toks[3],
                       emitted[0], emitted[1], emitted[2] };
    int out_rb[5] = { 0 };
    float probs_rb[5] = { 0 };
    CHECK(d_rb->propose(d_rb, hist_rb, 7, out_rb, probs_rb, 5) == 5, "rb propose2 failed");

    /* Path B (clean replay): directly prefill 0..5 with exact accepted tokens and target h3x, never drafting 3..7! */
    int clean_toks[6] = { prompt_toks[0], prompt_toks[1], prompt_toks[2],
                          prompt_toks[3], emitted[0], emitted[1] };
    CHECK(hex2_eagle3_prefill(ctx_cl, clean_toks, h3x, 6U, 0U) == 0, "clean prefill failed");
    float *g_cl_last = (float *)malloc((size_t)dim * sizeof(float));
    CHECK(g_cl_last != NULL, "oom");
    CHECK(hex2_eagle3_fuse_hidden(ctx_cl, h3x + (size_t)6U * h3_dim, g_cl_last, 1U) == 0, "clean fuse failed");
    int out_cl[5] = { 0 };
    float probs_cl[5] = { 0 };
    CHECK(hex2_eagle3_propose(ctx_cl, emitted[2], g_cl_last, 6U, 5, out_cl, probs_cl) == 5, "clean propose failed");

    for (int i = 0; i < 5; ++i) {
        CHECK(out_rb[i] == out_cl[i], "Test 3A tok mismatch at %d: rb=%d cl=%d", i, out_rb[i], out_cl[i]);
        CHECK(memcmp(&probs_rb[i], &probs_cl[i], sizeof(float)) == 0,
              "Test 3A prob mismatch at %d: rb=%.8g cl=%.8g", i, probs_rb[i], probs_cl[i]);
    }
    const float diff_h_3a = max_abs_diff(hex2_eagle3_last_hidden(ctx_rb), hex2_eagle3_last_hidden(ctx_cl), dim);
    const float diff_l_3a = max_abs_diff(hex2_eagle3_last_logits(ctx_rb), hex2_eagle3_last_logits(ctx_cl), dv);
    CHECK(diff_h_3a == 0.0f && diff_l_3a == 0.0f,
          "Test 3A not bit-exact: diff_h=%g diff_l=%g", diff_h_3a, diff_l_3a);

    d_rb->free(d_rb);
    free(g_cl_last);
    hex2_eagle3_free(ctx_rb);
    hex2_eagle3_free(ctx_cl);

    /* 5. Test 3B: Pure hex2_drafter_t vtable propose(K=5) -> on_accept(2) -> propose(K=4) vs clean replay */
    hex2_eagle3_t *ctx_va = hex2_eagle3_open(eagle_path, target_emb, target_vocab, 512U);
    hex2_eagle3_t *ctx_vb = hex2_eagle3_open(eagle_path, target_emb, target_vocab, 512U);
    CHECK(ctx_va && ctx_vb, "open vtable contexts failed");
    hex2_drafter_t *d_va = hex2_eagle3_as_drafter(ctx_va);
    hex2_drafter_t *d_vb = hex2_eagle3_as_drafter(ctx_vb);
    CHECK(d_va && d_vb, "as_drafter failed");

    CHECK(hex2_eagle3_prefill(ctx_va, prompt_toks, h3x, 3U, 0U) == 0, "va prefill failed");
    CHECK(hex2_eagle3_prefill(ctx_vb, prompt_toks, h3x, 3U, 0U) == 0, "vb prefill failed");
    CHECK(hex2_eagle3_fuse_hidden(ctx_va, h3x + (size_t)3U * h3_dim, g_fast, 1U) == 0, "va fuse failed");
    CHECK(hex2_eagle3_set_state(ctx_va, g_fast, 3U) == 0, "va set_state failed");
    CHECK(hex2_eagle3_set_state(ctx_vb, g_fast, 3U) == 0, "vb set_state failed");

    int va_d1[5] = { 0 }, vb_d1[3] = { 0 };
    CHECK(d_va->propose(d_va, prompt_toks, 4, va_d1, NULL, 5) == 5, "va propose1 failed");
    CHECK(d_vb->propose(d_vb, prompt_toks, 4, vb_d1, NULL, 3) == 3, "vb propose1 failed");

    int emit_v[3] = { va_d1[0], va_d1[1], prompt_toks[7] };
    d_va->on_accept(d_va, emit_v, 3, 5, 2);
    d_vb->on_accept(d_vb, emit_v, 3, 3, 2);
    CHECK(hex2_eagle3_kv_len(ctx_va) == 6U && hex2_eagle3_kv_len(ctx_vb) == 6U,
          "vtable rollback kv_len mismatch: va=%u vb=%u",
          hex2_eagle3_kv_len(ctx_va), hex2_eagle3_kv_len(ctx_vb));

    int hist_v[7] = { prompt_toks[0], prompt_toks[1], prompt_toks[2], prompt_toks[3],
                      emit_v[0], emit_v[1], emit_v[2] };
    int va_d2[4] = { 0 }, vb_d2[4] = { 0 };
    float va_p2[4] = { 0 }, vb_p2[4] = { 0 };
    CHECK(d_va->propose(d_va, hist_v, 7, va_d2, va_p2, 4) == 4, "va propose2 failed");
    CHECK(d_vb->propose(d_vb, hist_v, 7, vb_d2, vb_p2, 4) == 4, "vb propose2 failed");

    for (int i = 0; i < 4; ++i) {
        CHECK(va_d2[i] == vb_d2[i], "Test 3B tok mismatch at %d: va=%d vb=%d", i, va_d2[i], vb_d2[i]);
        CHECK(memcmp(&va_p2[i], &vb_p2[i], sizeof(float)) == 0, "Test 3B prob mismatch at %d", i);
    }
    const float diff_h_3b = max_abs_diff(hex2_eagle3_last_hidden(ctx_va), hex2_eagle3_last_hidden(ctx_vb), dim);
    const float diff_l_3b = max_abs_diff(hex2_eagle3_last_logits(ctx_va), hex2_eagle3_last_logits(ctx_vb), dv);
    CHECK(diff_h_3b == 0.0f && diff_l_3b == 0.0f,
          "Test 3B not bit-exact: diff_h=%g diff_l=%g", diff_h_3b, diff_l_3b);

    d_va->free(d_va);
    d_vb->free(d_vb);
    hex2_eagle3_free(ctx_va);
    hex2_eagle3_free(ctx_vb);

    /* 5b. Test 3C: 100% Full Acceptance (n_accepted == K) via eagle3_vtable_on_accept vs clean replay */
    hex2_eagle3_t *ctx_fa = hex2_eagle3_open(eagle_path, target_emb, target_vocab, 512U);
    hex2_eagle3_t *ctx_fb = hex2_eagle3_open(eagle_path, target_emb, target_vocab, 512U);
    CHECK(ctx_fa && ctx_fb, "open full-accept contexts failed");
    hex2_drafter_t *d_fa = hex2_eagle3_as_drafter(ctx_fa);
    hex2_drafter_t *d_fb = hex2_eagle3_as_drafter(ctx_fb);
    CHECK(d_fa && d_fb, "as_drafter failed");

    CHECK(hex2_eagle3_prefill(ctx_fa, prompt_toks, h3x, 3U, 0U) == 0, "fa prefill failed");
    CHECK(hex2_eagle3_prefill(ctx_fb, prompt_toks, h3x, 3U, 0U) == 0, "fb prefill failed");
    CHECK(hex2_eagle3_fuse_hidden(ctx_fa, h3x + (size_t)3U * h3_dim, g_fast, 1U) == 0, "fa fuse failed");
    CHECK(hex2_eagle3_set_state(ctx_fa, g_fast, 3U) == 0, "fa set_state failed");
    CHECK(hex2_eagle3_set_state(ctx_fb, g_fast, 3U) == 0, "fb set_state failed");

    int fa_d1[5] = { 0 };
    CHECK(d_fa->propose(d_fa, prompt_toks, 4, fa_d1, NULL, 5) == 5, "fa propose1 failed");
    /* All 5 draft tokens accepted + bonus token prompt_toks[7] */
    int emit_full[6] = { fa_d1[0], fa_d1[1], fa_d1[2], fa_d1[3], fa_d1[4], prompt_toks[7] };
    d_fa->on_accept(d_fa, emit_full, 6, 5, 5);
    CHECK(hex2_eagle3_kv_len(ctx_fa) == 9U, "Test 3C expected kv_len=9, got %u", hex2_eagle3_kv_len(ctx_fa));

    int hist_full[10] = { prompt_toks[0], prompt_toks[1], prompt_toks[2], prompt_toks[3],
                          emit_full[0], emit_full[1], emit_full[2], emit_full[3], emit_full[4], emit_full[5] };
    int fa_d2[4] = { 0 };
    float fa_p2[4] = { 0 };
    CHECK(d_fa->propose(d_fa, hist_full, 10, fa_d2, fa_p2, 4) == 4, "fa propose2 after 100%% accept failed");

    /* Clean replay: propose K=6 directly (step 5 advances (fa_d1[4], spec_h[4]) at pos 8),
     * then stage h_out of pos 8 at kv_len=9 and propose K=4 with bonus token emit_full[5]. */
    int fb_d1[6] = { 0 };
    CHECK(d_fb->propose(d_fb, prompt_toks, 4, fb_d1, NULL, 6) == 6, "fb propose1 failed");
    CHECK(hex2_eagle3_kv_len(ctx_fb) == 9U, "fb expected kv_len=9");
    float *fb_h8 = (float *)malloc((size_t)dim * sizeof(float));
    CHECK(fb_h8 != NULL, "oom");
    memcpy(fb_h8, hex2_eagle3_last_hidden(ctx_fb), (size_t)dim * sizeof(float));
    CHECK(hex2_eagle3_set_state(ctx_fb, fb_h8, 9U) == 0, "fb set_state failed");
    int fb_d2[4] = { 0 };
    float fb_p2[4] = { 0 };
    CHECK(d_fb->propose(d_fb, hist_full, 10, fb_d2, fb_p2, 4) == 4, "fb propose2 failed");

    for (int i = 0; i < 4; ++i) {
        CHECK(fa_d2[i] == fb_d2[i], "Test 3C tok mismatch at %d: fa=%d fb=%d", i, fa_d2[i], fb_d2[i]);
        CHECK(fa_p2[i] == 1.0f && fb_p2[i] == 1.0f, "Test 3C prob != 1.0f");
    }
    const float diff_h_3c = max_abs_diff(hex2_eagle3_last_hidden(ctx_fa), hex2_eagle3_last_hidden(ctx_fb), dim);
    const float diff_l_3c = max_abs_diff(hex2_eagle3_last_logits(ctx_fa), hex2_eagle3_last_logits(ctx_fb), dv);
    CHECK(diff_h_3c == 0.0f && diff_l_3c == 0.0f,
          "Test 3C (100%% accept) not bit-exact: diff_h=%g diff_l=%g", diff_h_3c, diff_l_3c);

    /* 5c. Test 3D: State-machine & KV-bounds safety guards */
    CHECK(hex2_eagle3_propose(ctx_fb, prompt_toks[0], g_fast, 99U, 2, fb_d2, NULL) == -1,
          "propose with pos > kv_len must fail");
    CHECK(hex2_eagle3_prefill(ctx_fb, prompt_toks, h3x, 1U, 99U) == -1,
          "prefill with pos0 > kv_len must fail");
    CHECK(hex2_eagle3_set_state(ctx_fb, g_fast, 99U) == -1,
          "set_state with kv_pos > kv_len must fail");
    hex2_eagle3_rollback(ctx_fb, 0U);
    CHECK(hex2_eagle3_accept_hidden(ctx_fb, emit_v, h3x, 1) == -1,
          "accept_hidden without pending propose must fail");

    free(fb_h8);
    d_fa->free(d_fa);
    d_fb->free(d_fb);
    hex2_eagle3_free(ctx_fa);
    hex2_eagle3_free(ctx_fb);
    printf("  [PASS] Test 3 (KV rollback & guards): 3A accept_hidden + 3B partial + 3C 100%%-accept BIT-EXACT (diff=0.0) + 3D bounds PASS\n");

    /* 6. Test 4: Latency benchmark */
    if (run_bench) {
        const int bench_k = 5;
        const int n_warm = 5;
        const int n_iter = 30;
        int btoks[8];
        float bprobs[8];
        double per_tok_ms[30];

        CHECK(hex2_eagle3_prefill(ctx, prompt_toks, h3x, 3U, 0U) == 0, "bench prefill failed");
        CHECK(hex2_eagle3_fuse_hidden(ctx, h3x + (size_t)3U * h3_dim, g_fast, 1U) == 0, "bench fuse failed");

        for (int w = 0; w < n_warm; ++w) {
            hex2_eagle3_rollback(ctx, 3U);
            CHECK(hex2_eagle3_propose(ctx, prompt_toks[3], g_fast, 3U, bench_k, btoks, bprobs) == bench_k,
                  "bench warmup failed");
        }

        double sum_ms = 0.0;
        for (int it = 0; it < n_iter; ++it) {
            hex2_eagle3_rollback(ctx, 3U);
            const double t0 = now_ms();
            CHECK(hex2_eagle3_propose(ctx, prompt_toks[3], g_fast, 3U, bench_k, btoks, bprobs) == bench_k,
                  "bench iter failed");
            const double dt = (now_ms() - t0) / (double)bench_k;
            per_tok_ms[it] = dt;
            sum_ms += dt;
        }
        qsort(per_tok_ms, (size_t)n_iter, sizeof(double), cmp_double);
        const double med_ms  = per_tok_ms[n_iter / 2];
        const double min_ms  = per_tok_ms[0];
        const double max_ms  = per_tok_ms[n_iter - 1];
        const double mean_ms = sum_ms / (double)n_iter;

        /* Also measure greedy (draft_probs == NULL) and fuse_hidden(m=1) */
        double sum_greedy = 0.0;
        for (int it = 0; it < n_iter; ++it) {
            hex2_eagle3_rollback(ctx, 3U);
            const double t0 = now_ms();
            CHECK(hex2_eagle3_propose(ctx, prompt_toks[3], g_fast, 3U, bench_k, btoks, NULL) == bench_k,
                  "bench greedy failed");
            sum_greedy += (now_ms() - t0) / (double)bench_k;
        }
        const double t_f0 = now_ms();
        for (int it = 0; it < n_iter; ++it)
            CHECK(hex2_eagle3_fuse_hidden(ctx, h3x, g_fast, 1U) == 0, "bench fuse iter failed");
        const double fuse_ms = (now_ms() - t_f0) / (double)n_iter;

        printf("  [BENCH] K=%d (%d threads): median=%.3f ms/tok (%.1f tok/s), mean=%.3f, min=%.3f, max=%.3f | greedy=%.3f ms/tok | fuse(m=1)=%.3f ms\n",
               bench_k, info.n_threads, med_ms, 1000.0 / med_ms, mean_ms, min_ms, max_ms,
               sum_greedy / (double)n_iter, fuse_ms);
    }

    free(h3x);
    free(g_fast);
    free(g_ref);
    free(h_ref);
    free(logits_ref);
    hex2_eagle3_free(ctx);
    if (have_aff) {
        CPU_ZERO(&aff_after_free);
        CHECK(sched_getaffinity(0, sizeof(aff_after_free), &aff_after_free) == 0 &&
              CPU_EQUAL(&aff_before, &aff_after_free),
              "hex2_eagle3_free mutated caller thread CPU affinity!");
    }
}

int main(int argc, char **argv) {
    /* Always run synthetic Q4_0 CI suite first */
    {
        char synth_path[128];
        snprintf(synth_path, sizeof(synth_path), "/tmp/hex2_test_eagle3_synth_%lu.gguf",
                 (unsigned long)getpid());
        const uint32_t dim = 128U, ffn = 256U, nh = 4U, nkv = 2U, hd = 32U;
        const uint32_t dv = 256U, tv = 1024U;
        write_synth_gguf(synth_path, dim, ffn, nh, nkv, hd, dv, tv);

        __fp16 *emb = (__fp16 *)malloc((size_t)tv * dim * sizeof(__fp16));
        CHECK(emb != NULL, "oom");
        uint64_t rng = 0x1122334455667788ULL;
        for (size_t i = 0U; i < (size_t)tv * dim; ++i)
            emb[i] = (__fp16)rng_sym(&rng, 0.25f);

        run_suite("synthetic Q4_0 GGUF", synth_path, emb, tv, 1, 1);
        free(emb);
        unlink(synth_path);
    }

    /* Optionally run against real EAGLE-3 + target GGUFs from argv or env */
    const char *eagle_path  = (argc > 1) ? argv[1] : getenv("HEX2_TEST_EAGLE3_GGUF");
    const char *target_path = (argc > 2) ? argv[2] : getenv("HEX2_TEST_TARGET_GGUF");
    if (eagle_path && *eagle_path) {
        __fp16 *emb = NULL;
        uint32_t tv = 128256U, dim = 2048U;
        if (target_path && *target_path) {
            printf("Loading target embeddings from %s ...\n", target_path);
            emb = load_target_emb_from_gguf(target_path, &tv, &dim);
        } else {
            emb = (__fp16 *)malloc((size_t)tv * dim * sizeof(__fp16));
            CHECK(emb != NULL, "oom");
            uint64_t rng = 0x99AABBCCDDEEFF01ULL;
            for (size_t i = 0U; i < (size_t)tv * dim; ++i)
                emb[i] = (__fp16)rng_sym(&rng, 0.1f);
        }
        run_suite("real EAGLE-3 GGUF", eagle_path, emb, tv, 0, 1);
        free(emb);
    }

    printf("ALL EAGLE-3 TESTS PASSED\n");
    return 0;
}
