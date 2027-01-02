/*
 * Standalone portable self-test and CLI runner for the pure-C CPU reference .hex2 VM.
 * Compiles cleanly on x86_64 and aarch64 with -O3 -Wall -Werror and -fsanitize=address,undefined.
 *
 * Usage:
 *   ./host/test_ref_vm                                              (run built-in self-tests)
 *   ./host/test_ref_vm [--kv q8|q4] [--expect a,b,c] <model.hex2> <prompt_ids.txt> <n_gen>
 */

#include "hex2_ref_vm.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- helpers for synthetic .hex2 */

static uint32_t rng_state = 0x12345678U;
static float rng_f32(float scale) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return (((float)(x & 0xFFFFU) / 32768.0f) - 1.0f) * scale;
}

static size_t align_up(size_t x, size_t a) { return (x + a - 1U) / a * a; }

typedef struct {
    uint8_t *data;
    size_t   len, cap;
} buf_t;

static void buf_grow(buf_t *b, size_t need) {
    if (need <= b->cap) return;
    size_t nc = b->cap ? b->cap : 4096U;
    while (nc < need) nc *= 2U;
    uint8_t *p = (uint8_t *)realloc(b->data, nc);
    assert(p != NULL);
    b->data = p;
    b->cap = nc;
}

static size_t buf_append(buf_t *b, const void *src, size_t n, size_t align) {
    size_t off = align_up(b->len, align);
    buf_grow(b, off + n);
    if (off > b->len) memset(b->data + b->len, 0, off - b->len);
    if (src && n) memcpy(b->data + off, src, n);
    else if (n) memset(b->data + off, 0, n);
    b->len = off + n;
    return off;
}

static void wr_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }

/* Pack exact planar tiles for all 5 native .hex2 formats and compute exact dequantized weights [N x K]. */
static size_t pack_tile_q4_0(buf_t *tiles, uint32_t N, uint32_t K, const float *W, float *W_deq, uint32_t *tb_out) {
    assert((N % 32U) == 0U && (K % 64U) == 0U);
    const uint32_t T = N / 32U, S = K / 64U, tb = S * 1152U;
    *tb_out = tb;
    const size_t off = buf_append(tiles, NULL, (size_t)T * tb, 1024U);
    uint8_t *base = tiles->data + off;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < S; ++s) {
            uint8_t *sb = base + (size_t)t * tb + (size_t)s * 1152U;
            for (uint32_t g = 0; g < 2U; ++g) {
                uint8_t *grp = sb + g * 512U;
                for (uint32_t r = 0; r < 32U; ++r) {
                    const uint32_t row = t * 32U + r;
                    const uint32_t k0 = s * 64U + g * 32U;
                    float amax = 0.0f;
                    for (uint32_t i = 0; i < 32U; ++i) {
                        const float a = fabsf(W[(size_t)row * K + k0 + i]);
                        if (a > amax) amax = a;
                    }
                    const uint16_t dh = hex2_ref_f32_to_f16(amax / 7.0f);
                    const float d = hex2_ref_f16_to_f32(dh);
                    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
                    wr_u16(sb + 1024U + (g * 32U + r) * 2U, dh);
                    uint8_t q[32];
                    for (uint32_t i = 0; i < 32U; ++i) {
                        int qi = (int)lrintf(W[(size_t)row * K + k0 + i] * inv);
                        if (qi < -8) qi = -8;
                        if (qi > 7) qi = 7;
                        q[i] = (uint8_t)(qi + 8);
                        if (W_deq) W_deq[(size_t)row * K + k0 + i] = d * (float)qi;
                    }
                    for (uint32_t c = 0; c < 4U; ++c)
                        for (uint32_t j = 0; j < 4U; ++j)
                            grp[c * 128U + r * 4U + j] = (uint8_t)(q[c * 8U + j] | (q[c * 8U + 4U + j] << 4));
                }
            }
        }
    }
    return off;
}

static size_t pack_tile_q4_1(buf_t *tiles, uint32_t N, uint32_t K, const float *W, float *W_deq, uint32_t *tb_out) {
    assert((N % 32U) == 0U && (K % 64U) == 0U);
    const uint32_t T = N / 32U, S = K / 64U, tb = S * 1280U;
    *tb_out = tb;
    const size_t off = buf_append(tiles, NULL, (size_t)T * tb, 1024U);
    uint8_t *base = tiles->data + off;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < S; ++s) {
            uint8_t *sb = base + (size_t)t * tb + (size_t)s * 1280U;
            for (uint32_t g = 0; g < 2U; ++g) {
                uint8_t *grp = sb + g * 512U;
                for (uint32_t r = 0; r < 32U; ++r) {
                    const uint32_t row = t * 32U + r, k0 = s * 64U + g * 32U;
                    float mn = W[(size_t)row * K + k0], mx = mn;
                    for (uint32_t i = 1; i < 32U; ++i) {
                        const float v = W[(size_t)row * K + k0 + i];
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    const uint16_t dh = hex2_ref_f32_to_f16((mx - mn) / 15.0f);
                    const uint16_t mh = hex2_ref_f32_to_f16(mn);
                    const float d = hex2_ref_f16_to_f32(dh), m = hex2_ref_f16_to_f32(mh);
                    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
                    wr_u16(sb + 1024U + (g * 32U + r) * 2U, dh);
                    wr_u16(sb + 1152U + (g * 32U + r) * 2U, mh);
                    uint8_t q[32];
                    for (uint32_t i = 0; i < 32U; ++i) {
                        int qi = (int)lrintf((W[(size_t)row * K + k0 + i] - m) * inv);
                        if (qi < 0) qi = 0;
                        if (qi > 15) qi = 15;
                        q[i] = (uint8_t)qi;
                        if (W_deq) W_deq[(size_t)row * K + k0 + i] = d * (float)qi + m;
                    }
                    for (uint32_t c = 0; c < 4U; ++c)
                        for (uint32_t j = 0; j < 4U; ++j)
                            grp[c * 128U + r * 4U + j] = (uint8_t)(q[c * 8U + j] | (q[c * 8U + 4U + j] << 4));
                }
            }
        }
    }
    return off;
}

static size_t pack_tile_q4_k(buf_t *tiles, uint32_t N, uint32_t K, float *W_deq, uint32_t *tb_out) {
    assert((N % 32U) == 0U && (K % 256U) == 0U);
    const uint32_t T = N / 32U, S = K / 256U, tb = S * 4736U;
    *tb_out = tb;
    const size_t off = buf_append(tiles, NULL, (size_t)T * tb, 1024U);
    uint8_t *base = tiles->data + off;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < S; ++s) {
            uint8_t *sb = base + (size_t)t * tb + (size_t)s * 4736U;
            for (uint32_t r = 0; r < 32U; ++r) {
                const uint32_t row = t * 32U + r;
                const uint16_t dh  = hex2_ref_f32_to_f16(0.01f + fabsf(rng_f32(0.02f)));
                const uint16_t dmh = hex2_ref_f32_to_f16(0.005f + fabsf(rng_f32(0.01f)));
                const float d = hex2_ref_f16_to_f32(dh), dm = hex2_ref_f16_to_f32(dmh);
                wr_u16(sb + 4096U + r * 2U, dh);
                wr_u16(sb + 4160U + r * 2U, dmh);
                for (uint32_t g = 0; g < 8U; ++g) {
                    const uint8_t sc = (uint8_t)(1U + ((row * 7U + g * 5U) % 29U));
                    const uint8_t mn = (uint8_t)((row * 3U + g * 11U) % 19U);
                    sb[4224U + g * 32U + r] = sc;
                    sb[4480U + g * 32U + r] = mn;
                    uint8_t q[32];
                    for (uint32_t i = 0; i < 32U; ++i) {
                        q[i] = (uint8_t)((row + g * 3U + i * 5U) & 0x0FU);
                        W_deq[(size_t)row * K + s * 256U + g * 32U + i] = d * (float)sc * (float)q[i] - dm * (float)mn;
                    }
                    uint8_t *grp = sb + g * 512U;
                    for (uint32_t c = 0; c < 4U; ++c)
                        for (uint32_t j = 0; j < 4U; ++j)
                            grp[c * 128U + r * 4U + j] = (uint8_t)(q[c * 8U + j] | (q[c * 8U + 4U + j] << 4));
                }
            }
        }
    }
    return off;
}

static size_t pack_tile_q6_k(buf_t *tiles, uint32_t N, uint32_t K, float *W_deq, uint32_t *tb_out) {
    assert((N % 32U) == 0U && (K % 256U) == 0U);
    const uint32_t T = N / 32U, S = K / 256U, tb = S * 6784U;
    *tb_out = tb;
    const size_t off = buf_append(tiles, NULL, (size_t)T * tb, 1024U);
    uint8_t *base = tiles->data + off;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < S; ++s) {
            uint8_t *sb = base + (size_t)t * tb + (size_t)s * 6784U;
            for (uint32_t r = 0; r < 32U; ++r) {
                const uint32_t row = t * 32U + r;
                const uint16_t dh = hex2_ref_f32_to_f16(0.004f + fabsf(rng_f32(0.008f)));
                const float d = hex2_ref_f16_to_f32(dh);
                wr_u16(sb + 6144U + r * 2U, dh);
                for (uint32_t g = 0; g < 8U; ++g) {
                    const int8_t sc0 = (int8_t)((int)((row * 5U + g * 3U) % 21U) - 10);
                    const int8_t sc1 = (int8_t)((int)((row * 7U + g * 9U) % 21U) - 10);
                    sb[6272U + (2U * g + 0U) * 32U + r] = (uint8_t)sc0;
                    sb[6272U + (2U * g + 1U) * 32U + r] = (uint8_t)sc1;
                    uint8_t q[32];
                    for (uint32_t i = 0; i < 32U; ++i) {
                        q[i] = (uint8_t)((row * 3U + g * 13U + i * 7U) & 63U);
                        const float sc = (i < 16U) ? (float)sc0 : (float)sc1;
                        W_deq[(size_t)row * K + s * 256U + g * 32U + i] = d * sc * (float)((int)q[i] - 32);
                    }
                    uint8_t *grp = sb + g * 768U;
                    for (uint32_t c = 0; c < 4U; ++c)
                        for (uint32_t j = 0; j < 4U; ++j)
                            grp[c * 128U + r * 4U + j] = (uint8_t)((q[c * 8U + j] & 0x0FU) | ((q[c * 8U + 4U + j] & 0x0FU) << 4));
                    for (uint32_t h = 0; h < 2U; ++h)
                        for (uint32_t j = 0; j < 4U; ++j) {
                            const uint8_t b0 = (uint8_t)((q[h * 16U + 0U + j] >> 4) & 3U);
                            const uint8_t b1 = (uint8_t)((q[h * 16U + 4U + j] >> 4) & 3U);
                            const uint8_t b2 = (uint8_t)((q[h * 16U + 8U + j] >> 4) & 3U);
                            const uint8_t b3 = (uint8_t)((q[h * 16U + 12U + j] >> 4) & 3U);
                            grp[(4U + h) * 128U + r * 4U + j] = (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
                        }
                }
            }
        }
    }
    return off;
}

static size_t pack_tile_q8_0(buf_t *tiles, uint32_t N, uint32_t K, const float *W, float *W_deq, uint32_t *tb_out) {
    assert((N % 32U) == 0U && (K % 64U) == 0U);
    const uint32_t T = N / 32U, S = K / 64U, tb = S * 2176U;
    *tb_out = tb;
    const size_t off = buf_append(tiles, NULL, (size_t)T * tb, 1024U);
    uint8_t *base = tiles->data + off;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < S; ++s) {
            uint8_t *sb = base + (size_t)t * tb + (size_t)s * 2176U;
            for (uint32_t g = 0; g < 2U; ++g) {
                uint8_t *grp = sb + g * 1024U;
                for (uint32_t r = 0; r < 32U; ++r) {
                    const uint32_t row = t * 32U + r, k0 = s * 64U + g * 32U;
                    float amax = 0.0f;
                    for (uint32_t i = 0; i < 32U; ++i) {
                        const float a = fabsf(W[(size_t)row * K + k0 + i]);
                        if (a > amax) amax = a;
                    }
                    const uint16_t dh = hex2_ref_f32_to_f16(amax / 127.0f);
                    const float d = hex2_ref_f16_to_f32(dh);
                    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
                    wr_u16(sb + 2048U + (g * 32U + r) * 2U, dh);
                    for (uint32_t e = 0; e < 8U; ++e)
                        for (uint32_t j = 0; j < 4U; ++j) {
                            int qi = (int)lrintf(W[(size_t)row * K + k0 + e * 4U + j] * inv);
                            if (qi < -127) qi = -127;
                            if (qi > 127) qi = 127;
                            grp[e * 128U + r * 4U + j] = (uint8_t)(qi + 128);
                            if (W_deq) W_deq[(size_t)row * K + k0 + e * 4U + j] = d * (float)qi;
                        }
                }
            }
        }
    }
    return off;
}

static void pack_vocab(buf_t *vocab, uint32_t V, uint32_t dim, const float *emb, const float *out_w,
                       uint32_t *scales_off_out, uint64_t *emb_off_out, uint32_t *vrows_out, float *lm_deq) {
    const uint32_t vrows = (uint32_t)align_up(V, 64U);
    *vrows_out = vrows;
    const size_t b8_bytes = (size_t)vrows * dim;
    buf_append(vocab, NULL, b8_bytes, 128U);
    int8_t *b8 = (int8_t *)vocab->data;
    float *sc = (float *)calloc(vrows, sizeof(float));
    assert(sc != NULL);
    const uint32_t K4 = dim / 4U;
    for (uint32_t v = 0; v < V; ++v) {
        float amax = 1e-8f;
        for (uint32_t k = 0; k < dim; ++k) {
            const float a = fabsf(out_w[(size_t)v * dim + k]);
            if (a > amax) amax = a;
        }
        sc[v] = amax / 127.0f;
        const uint32_t rb = v >> 4, r = v & 15U;
        for (uint32_t kb = 0; kb < K4; ++kb) {
            for (uint32_t j = 0; j < 4U; ++j) {
                int qi = (int)lrintf(out_w[(size_t)v * dim + kb * 4U + j] / sc[v]);
                if (qi < -127) qi = -127;
                if (qi > 127) qi = 127;
                b8[(((size_t)rb * K4 + kb) * 16U + r) * 4U + j] = (int8_t)qi;
                if (lm_deq) lm_deq[(size_t)v * dim + kb * 4U + j] = (float)qi * sc[v];
            }
        }
    }
    *scales_off_out = (uint32_t)buf_append(vocab, sc, (size_t)vrows * 4U, 128U);
    uint16_t *eh = (uint16_t *)malloc((size_t)V * dim * 2U);
    assert(eh != NULL);
    for (size_t i = 0; i < (size_t)V * dim; ++i) eh[i] = hex2_ref_f32_to_f16(emb[i]);
    *emb_off_out = (uint64_t)buf_append(vocab, eh, (size_t)V * dim * 2U, 4096U);
    free(eh);
    free(sc);
}

static uint8_t *build_hex2_blob(hex2_header_t *hdr, const hex2_ext_hdr_t *ext,
                                const hex2_vm_inst_t *insts, uint32_t n_total_inst,
                                const buf_t *moe_tbl, const buf_t *sram, const buf_t *tiles,
                                const buf_t *vocab, size_t *out_size) {
    buf_t img = { 0 };
    buf_append(&img, NULL, 4096U, 1U);
    hdr->manifest_off = 4096U;
    hdr->manifest_bytes = (uint64_t)n_total_inst * sizeof(hex2_vm_inst_t);
    buf_append(&img, insts, (size_t)hdr->manifest_bytes, 64U);
    hex2_ext_hdr_t ext_copy;
    if (ext) {
        ext_copy = *ext;
        hdr->ext_off = HEX2_EXT_OFF_STD;
        if (moe_tbl && moe_tbl->len)
            ext_copy.moe_table_off = (uint32_t)buf_append(&img, moe_tbl->data, moe_tbl->len, 64U);
    }
    hdr->sram_off = buf_append(&img, sram->data, sram->len ? sram->len : 128U, 128U);
    hdr->sram_bytes = sram->len ? sram->len : 128U;
    hdr->tiles_off = buf_append(&img, tiles->data, tiles->len ? tiles->len : 128U, 1024U);
    hdr->tiles_bytes = tiles->len ? tiles->len : 128U;
    hdr->vocab_off = buf_append(&img, vocab->data, vocab->len ? vocab->len : 128U, 4096U);
    hdr->vocab_bytes = vocab->len ? vocab->len : 128U;
    memcpy(img.data, hdr, sizeof(*hdr));
    if (ext) memcpy(img.data + hdr->ext_off, &ext_copy, sizeof(ext_copy));
    *out_size = img.len;
    return img.data;
}

static hex2_vm_inst_t mk_inst(uint16_t op, uint16_t layer, uint16_t fmt, uint16_t flags,
                              uint32_t n, uint32_t k, uint64_t w_off, uint32_t tb, uint32_t a0, uint32_t a1) {
    hex2_vm_inst_t in = { op, layer, fmt, flags, n, k, w_off, tb, a0, a1, 0U };
    return in;
}

/* ---------------------------------------------------------------- Test 1: FP16 helpers */

static void test_fp16(void) {
    const float vals[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -3.25f, 65504.0f, 1e-4f, 6.103515625e-5f, 5.9604645e-8f };
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); ++i) {
        const uint16_t h = hex2_ref_f32_to_f16(vals[i]);
        const float r = hex2_ref_f16_to_f32(h);
        const float tol = fabsf(vals[i]) * 1e-3f + 1e-7f;
        assert(fabsf(r - vals[i]) <= tol);
    }
    assert(isinf(hex2_ref_f16_to_f32(0x7C00U)));
    assert(isnan(hex2_ref_f16_to_f32(0x7E00U)));
    printf("[PASS] test_fp16\n");
}

/* ---------------------------------------------------------------- Test 2: All 5 tile formats */

static void test_all_5_tile_formats(void) {
    const uint32_t D = 256U;
    float *W_raw = (float *)malloc((size_t)D * D * sizeof(float));
    float *W_deq[5];
    for (int f = 0; f < 5; ++f) W_deq[f] = (float *)calloc((size_t)D * D, sizeof(float));
    float x[256], bias256[256], ones[256];
    for (uint32_t i = 0; i < D; ++i) { x[i] = rng_f32(1.0f); bias256[i] = rng_f32(0.5f); ones[i] = 1.0f; }
    for (uint32_t i = 0; i < D * D; ++i) W_raw[i] = rng_f32(0.5f);

    buf_t sram = { 0 }, tiles = { 0 }, vocab = { 0 };
    const uint32_t b256_off = (uint32_t)buf_append(&sram, bias256, sizeof(bias256), 128U);
    const uint32_t g_off = (uint32_t)buf_append(&sram, ones, sizeof(ones), 128U);
    uint32_t tb[5];
    uint64_t off[5];
    off[0] = pack_tile_q4_0(&tiles, D, D, W_raw, W_deq[0], &tb[0]);
    off[1] = pack_tile_q4_1(&tiles, D, D, W_raw, W_deq[1], &tb[1]);
    off[2] = pack_tile_q4_k(&tiles, D, D, W_deq[2], &tb[2]);
    off[3] = pack_tile_q6_k(&tiles, D, D, W_deq[3], &tb[3]);
    off[4] = pack_tile_q8_0(&tiles, D, D, W_raw, W_deq[4], &tb[4]);

    const uint16_t fmts[5] = {
        HEX2_W4G32_Q4_0, HEX2_W4G32_Q4_1, HEX2_W4G32_Q4_K, HEX2_W6G16_Q6_K, HEX2_W8G32_Q8_0,
    };
    const uint16_t extra_flags[5] = {
        0U, HEX2_MM_BIAS, HEX2_MM_HALF_RES, HEX2_MM_ADD_TO_DST, HEX2_MM_BIAS | HEX2_MM_HALF_RES | HEX2_MM_ADD_TO_DST,
    };

    for (int f = 0; f < 5; ++f) {
        hex2_vm_inst_t insts[3] = {
            mk_inst(HEX2_OP_RMSNORM, 0, 0, 0, D, D, 0, 0, g_off, 0),
            mk_inst(HEX2_OP_MATMUL, 0, fmts[f], (uint16_t)(HEX2_SLOT_XNORM | (HEX2_SLOT_X << 4) | extra_flags[f]),
                    D, D, off[f], tb[f], (extra_flags[f] & HEX2_MM_BIAS) ? b256_off : 0U, 0U),
            mk_inst(HEX2_OP_HALT, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        };
        hex2_header_t hdr = { 0 };
        hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
        hdr.n_layers = 1U; hdr.dim = D; hdr.ffn_dim = D;
        hdr.n_heads = 4U; hdr.n_kv_heads = 2U; hdr.head_dim = 64U;
        hdr.vocab_size = 64U; hdr.vocab_rows = 64U; hdr.max_seq = 128U; hdr.rms_eps = 1e-6f;
        hdr.n_instructions = 3U; hdr.max_k = D;
        size_t sz = 0;
        uint8_t *blob = build_hex2_blob(&hdr, NULL, insts, 3U, NULL, &sram, &tiles, &vocab, &sz);
        hex2_ref_vm_t *vm = hex2_ref_vm_open_mem(blob, sz, 128U, HEX2_KV_Q8_0);
        assert(vm != NULL);
        float out[256];
        assert(hex2_ref_vm_step(vm, x, out, 1U, 0U) == 0);

        /* Scalar reference */
        double ss = 0.0;
        for (uint32_t i = 0; i < D; ++i) ss += (double)x[i] * (double)x[i];
        const float inv = (float)(1.0 / sqrt(ss / (double)D + 1e-6));
        float xn[256];
        for (uint32_t i = 0; i < D; ++i) xn[i] = x[i] * inv;
        float max_err = 0.0f;
        for (uint32_t r = 0; r < D; ++r) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < D; ++k) ref += W_deq[f][(size_t)r * D + k] * xn[k];
            if (extra_flags[f] & HEX2_MM_BIAS) ref += bias256[r];
            if (extra_flags[f] & HEX2_MM_HALF_RES) ref *= 0.5f;
            if (extra_flags[f] & HEX2_MM_ADD_TO_DST) ref += x[r];
            const float err = fabsf(out[r] - ref);
            if (err > max_err) max_err = err;
        }
        assert(max_err < 1e-4f);
        hex2_ref_vm_close(vm);
        free(blob);
    }
    for (int f = 0; f < 5; ++f) free(W_deq[f]);
    free(W_raw);
    free(sram.data);
    free(tiles.data);
    free(vocab.data);
    printf("[PASS] test_all_5_tile_formats (Q4_0, Q4_1, Q4_K, Q6_K, Q8_0 + BIAS/HALF_RES/ADD_TO_DST)\n");
}

/* ---------------------------------------------------------------- Test 3: Dense LLM + Q8_0 vs Q4_0 KV */

static void test_dense_kv_q8_vs_q4(void) {
    const uint32_t D = 64U, FFN = 64U, H = 2U, HKV = 1U, HD = 64U, V = 64U;
    const uint32_t QDIM = H * HD, KVDIM = HKV * HD;
    float *wq = (float *)malloc((size_t)QDIM * D * 4U), *wk = (float *)malloc((size_t)KVDIM * D * 4U);
    float *wv = (float *)malloc((size_t)KVDIM * D * 4U), *wo = (float *)malloc((size_t)D * QDIM * 4U);
    float *wg = (float *)malloc((size_t)FFN * D * 4U), *wu = (float *)malloc((size_t)FFN * D * 4U);
    float *wd = (float *)malloc((size_t)D * FFN * 4U);
    float *emb = (float *)malloc((size_t)V * D * 4U), *lmw = (float *)malloc((size_t)V * D * 4U);
    float norm1[64], norm2[64], norm_o[64], qn[64], kn[64], qbias[128], inv_freq[32];
    for (uint32_t i = 0; i < D; ++i) { norm1[i] = 1.0f + rng_f32(0.1f); norm2[i] = 1.0f + rng_f32(0.1f); norm_o[i] = 1.0f; }
    for (uint32_t i = 0; i < HD; ++i) { qn[i] = 1.0f + rng_f32(0.1f); kn[i] = 1.0f + rng_f32(0.1f); }
    for (uint32_t i = 0; i < QDIM; ++i) qbias[i] = rng_f32(0.05f);
    for (uint32_t i = 0; i < HD / 2U; ++i) inv_freq[i] = powf(10000.0f, -2.0f * (float)i / (float)HD);
    for (size_t i = 0; i < (size_t)QDIM * D; ++i) wq[i] = rng_f32(0.15f);
    for (size_t i = 0; i < (size_t)KVDIM * D; ++i) { wk[i] = rng_f32(0.15f); wv[i] = rng_f32(0.15f); }
    for (size_t i = 0; i < (size_t)D * QDIM; ++i) wo[i] = rng_f32(0.10f);
    for (size_t i = 0; i < (size_t)FFN * D; ++i) { wg[i] = rng_f32(0.15f); wu[i] = rng_f32(0.15f); wd[i] = rng_f32(0.15f); }
    for (size_t i = 0; i < (size_t)V * D; ++i) { emb[i] = rng_f32(0.5f); lmw[i] = rng_f32(0.5f); }

    buf_t sram = { 0 }, tiles = { 0 }, vocab = { 0 };
    const uint32_t n1_o = (uint32_t)buf_append(&sram, norm1, sizeof(norm1), 128U);
    const uint32_t n2_o = (uint32_t)buf_append(&sram, norm2, sizeof(norm2), 128U);
    const uint32_t no_o = (uint32_t)buf_append(&sram, norm_o, sizeof(norm_o), 128U);
    const uint32_t qn_o = (uint32_t)buf_append(&sram, qn, sizeof(qn), 128U);
    const uint32_t kn_o = (uint32_t)buf_append(&sram, kn, sizeof(kn), 128U);
    const uint32_t qb_o = (uint32_t)buf_append(&sram, qbias, sizeof(qbias), 128U);
    const uint32_t rf_o = (uint32_t)buf_append(&sram, inv_freq, sizeof(inv_freq), 128U);

    uint32_t tbq, tbk, tbv, tbo, tbg, tbu, tbd;
    const uint64_t oq = pack_tile_q4_0(&tiles, QDIM, D, wq, NULL, &tbq);
    const uint64_t ok = pack_tile_q4_0(&tiles, KVDIM, D, wk, NULL, &tbk);
    const uint64_t ov = pack_tile_q4_0(&tiles, KVDIM, D, wv, NULL, &tbv);
    const uint64_t oo = pack_tile_q4_0(&tiles, D, QDIM, wo, NULL, &tbo);
    const uint64_t og = pack_tile_q8_0(&tiles, FFN, D, wg, NULL, &tbg);
    const uint64_t ou = pack_tile_q8_0(&tiles, FFN, D, wu, NULL, &tbu);
    const uint64_t od = pack_tile_q8_0(&tiles, D, FFN, wd, NULL, &tbd);

    uint32_t vsc_off = 0, vrows = 0;
    uint64_t vemb_off = 0;
    pack_vocab(&vocab, V, D, emb, lmw, &vsc_off, &vemb_off, &vrows, NULL);

    for (int neox = 0; neox < 2; ++neox) {
        const uint16_t att_f = (uint16_t)((neox ? HEX2_ATT_NEOX : 0U) | HEX2_ATT_QK_NORM);
        hex2_vm_inst_t insts[13] = {
            mk_inst(HEX2_OP_RMSNORM, 0, 0, 0, 0, 0, 0, 0, n1_o, 0),
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W4G32_Q4_0, HEX2_SLOT_XNORM | (HEX2_SLOT_Q << 4) | HEX2_MM_BIAS, QDIM, D, oq, tbq, qb_o, 0),
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W4G32_Q4_0, HEX2_SLOT_XNORM | (HEX2_SLOT_K << 4), KVDIM, D, ok, tbk, 0, 0),
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W4G32_Q4_0, HEX2_SLOT_XNORM | (HEX2_SLOT_V << 4), KVDIM, D, ov, tbv, 0, 0),
            mk_inst(HEX2_OP_ATTENTION, 0, 0, att_f, QDIM, KVDIM, 0, 0, qn_o, kn_o),
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W4G32_Q4_0, HEX2_SLOT_OUT | (HEX2_SLOT_X << 4) | HEX2_MM_ADD_TO_DST, D, QDIM, oo, tbo, 0, 0),
            mk_inst(HEX2_OP_RMSNORM, 0, 0, 0, 0, 0, 0, 0, n2_o, 0),
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_Q << 4), FFN, D, og, tbg, 0, 0),
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_K << 4), FFN, D, ou, tbu, 0, 0),
            mk_inst(HEX2_OP_SWIGLU, 0, 0, HEX2_SWIGLU_SWIGLU, FFN, FFN, 0, 0, 0, 0),
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_X << 4) | HEX2_MM_ADD_TO_DST, D, FFN, od, tbd, 0, 0),
            mk_inst(HEX2_OP_RMSNORM, 1, 0, HEX2_NORM_INPLACE, 0, 0, 0, 0, no_o, 0),
            mk_inst(HEX2_OP_HALT, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        };
        hex2_header_t hdr = { 0 };
        hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
        hdr.n_layers = 1U; hdr.dim = D; hdr.ffn_dim = FFN;
        hdr.n_heads = H; hdr.n_kv_heads = HKV; hdr.head_dim = HD;
        hdr.vocab_size = V; hdr.vocab_rows = vrows; hdr.max_seq = 128U;
        hdr.rms_eps = 1e-6f; hdr.rope_theta = 10000.0f; hdr.rope_dim = HD;
        hdr.sram_rope_freq_off = rf_o; hdr.vocab_scales_off = vsc_off; hdr.vocab_emb_off = vemb_off;
        hdr.n_instructions = 13U; hdr.max_k = QDIM;

        size_t sz = 0;
        uint8_t *blob = build_hex2_blob(&hdr, NULL, insts, 13U, NULL, &sram, &tiles, &vocab, &sz);
        hex2_ref_vm_t *vm_q8 = hex2_ref_vm_open_mem(blob, sz, 128U, HEX2_KV_Q8_0);
        hex2_ref_vm_t *vm_q4 = hex2_ref_vm_open_mem(blob, sz, 128U, HEX2_KV_Q4_0);
        assert(vm_q8 && vm_q4);

        const int32_t prompt[4] = { 1, 5, 13, 27 };
        /* Verify batch prefill (m=4) matches sequential (m=1 x 4) bit-closely */
        float h_batch[4 * 64], h_seq[4 * 64], h_q4[4 * 64];
        for (int i = 0; i < 4; ++i) assert(hex2_ref_vm_embed(vm_q8, prompt[i], (uint32_t)i, h_batch + i * D) == 0);
        memcpy(h_seq, h_batch, sizeof(h_batch));
        memcpy(h_q4, h_batch, sizeof(h_batch));
        assert(hex2_ref_vm_step(vm_q8, h_batch, h_batch, 4U, 0U) == 0);
        hex2_ref_vm_reset_kv(vm_q8);
        for (int i = 0; i < 4; ++i) assert(hex2_ref_vm_step(vm_q8, h_seq + i * D, h_seq + i * D, 1U, (uint32_t)i) == 0);
        for (int i = 0; i < 4 * 64; ++i) assert(fabsf(h_batch[i] - h_seq[i]) < 1e-5f);

        /* Compare Q8_0 vs Q4_0 KV cache on prompt + 3 decode steps */
        assert(hex2_ref_vm_step(vm_q4, h_q4, h_q4, 4U, 0U) == 0);
        /* Also verify Q4_0 batch == Q4_0 sequential bit-exact */
        float h_q4_seq[4 * 64];
        for (int i = 0; i < 4; ++i) assert(hex2_ref_vm_embed(vm_q4, prompt[i], (uint32_t)i, h_q4_seq + i * D) == 0);
        hex2_ref_vm_reset_kv(vm_q4);
        for (int i = 0; i < 4; ++i) assert(hex2_ref_vm_step(vm_q4, h_q4_seq + i * D, h_q4_seq + i * D, 1U, (uint32_t)i) == 0);
        for (int i = 0; i < 4 * 64; ++i) assert(fabsf(h_q4[i] - h_q4_seq[i]) < 1e-5f);

        double dot = 0.0, n8 = 0.0, n4 = 0.0;
        for (int i = 0; i < 4 * 64; ++i) {
            dot += (double)h_batch[i] * (double)h_q4[i];
            n8 += (double)h_batch[i] * (double)h_batch[i];
            n4 += (double)h_q4[i] * (double)h_q4[i];
        }
        const double cos_sim = dot / (sqrt(n8) * sqrt(n4));
        assert(cos_sim > 0.99);

        int32_t tok8 = hex2_ref_vm_lmhead(vm_q8, h_seq + 3 * D, NULL);
        int32_t tok4 = hex2_ref_vm_lmhead(vm_q4, h_q4 + 3 * D, NULL);
        assert(tok8 >= 0 && tok8 < (int32_t)V && tok4 >= 0 && tok4 < (int32_t)V);
        for (uint32_t step = 0; step < 3U; ++step) {
            tok8 = hex2_ref_vm_forward_tokens(vm_q8, &tok8, 1U, 4U + step, NULL);
            tok4 = hex2_ref_vm_forward_tokens(vm_q4, &tok4, 1U, 4U + step, NULL);
            assert(tok8 >= 0 && tok4 >= 0);
        }
        hex2_ref_vm_close(vm_q8);
        hex2_ref_vm_close(vm_q4);
        free(blob);
    }
    free(wq); free(wk); free(wv); free(wo); free(wg); free(wu); free(wd); free(emb); free(lmw);
    free(sram.data); free(tiles.data); free(vocab.data);
    printf("[PASS] test_dense_kv_q8_vs_q4 (standard + NEOX RoPE, QK_NORM, batch==seq, Q8_0 vs Q4_0 KV)\n");
}

/* ---------------------------------------------------------------- Test 4: Sparse MoE Router + Experts */

static void test_moe_router_and_experts(void) {
    const uint32_t D = 64U, FFN = 64U, E = 4U, K_USED = 2U;
    float router[4 * 64];
    for (uint32_t i = 0; i < E * D; ++i) router[i] = rng_f32(0.8f);
    float *ge[4], *ue[4], *de[4], *ge_d[4], *ue_d[4], *de_d[4];
    buf_t sram = { 0 }, tiles = { 0 }, vocab = { 0 }, moe_tbl = { 0 };
    uint32_t gu_tb = 0, dn_tb = 0;
    for (uint32_t e = 0; e < E; ++e) {
        ge[e] = (float *)malloc((size_t)FFN * D * 4U); ue[e] = (float *)malloc((size_t)FFN * D * 4U);
        de[e] = (float *)malloc((size_t)D * FFN * 4U);
        ge_d[e] = (float *)calloc((size_t)FFN * D, 4U); ue_d[e] = (float *)calloc((size_t)FFN * D, 4U);
        de_d[e] = (float *)calloc((size_t)D * FFN, 4U);
        for (size_t i = 0; i < (size_t)FFN * D; ++i) { ge[e][i] = rng_f32(0.3f); ue[e][i] = rng_f32(0.3f); de[e][i] = rng_f32(0.3f); }
        const uint64_t go = pack_tile_q4_0(&tiles, FFN, D, ge[e], ge_d[e], &gu_tb);
        const uint64_t uo = pack_tile_q4_0(&tiles, FFN, D, ue[e], ue_d[e], &gu_tb);
        const uint64_t doff = pack_tile_q8_0(&tiles, D, FFN, de[e], de_d[e], &dn_tb);
        hex2_expert_loc_t loc = { (uint32_t)(go >> 32), (uint32_t)go, (uint32_t)(uo >> 32), (uint32_t)uo,
                                  (uint32_t)(doff >> 32), (uint32_t)doff };
        buf_append(&moe_tbl, &loc, sizeof(loc), 4U);
    }
    const uint64_t rtr_f32_off = buf_append(&tiles, router, sizeof(router), 1024U);
    uint16_t router_f16[4 * 64];
    for (uint32_t i = 0; i < E * D; ++i) router_f16[i] = hex2_ref_f32_to_f16(router[i]);
    const uint64_t rtr_f16_off = buf_append(&tiles, router_f16, sizeof(router_f16), 1024U);

    float ones[64], x[2 * 64];
    for (uint32_t i = 0; i < D; ++i) ones[i] = 1.0f;
    for (uint32_t i = 0; i < 2U * D; ++i) x[i] = rng_f32(1.0f);
    const uint32_t g_off = (uint32_t)buf_append(&sram, ones, sizeof(ones), 128U);

    /* Test FP32 softmax+renorm+SWIGLU AND FP16 sigmoid+topk_first+renorm+scale+GEGLU */
    for (int mode = 0; mode < 2; ++mode) {
        const float rscale = mode ? 2.5f : 1.0f;
        uint32_t rscale_u32 = 0U;
        if (mode) memcpy(&rscale_u32, &rscale, 4U);
        const uint16_t r_fmt = mode ? HEX2_W_FP16 : HEX2_W_FP32;
        const uint16_t r_flg = (uint16_t)(HEX2_SLOT_XNORM | HEX2_RTR_RENORM | (mode ? (HEX2_RTR_SIGMOID | HEX2_RTR_TOPK_FIRST) : 0U));
        const uint16_t e_fmt = (uint16_t)(HEX2_W4G32_Q4_0 | (HEX2_W8G32_Q8_0 << 8));
        const uint16_t e_flg = (uint16_t)(HEX2_SLOT_XNORM | (HEX2_SLOT_X << 4) | HEX2_MM_ADD_TO_DST |
                                          ((mode ? HEX2_ACT_GEGLU : HEX2_ACT_SWIGLU) << 10));
        hex2_vm_inst_t insts[4] = {
            mk_inst(HEX2_OP_RMSNORM, 0, 0, 0, 0, 0, 0, 0, g_off, 0),
            mk_inst(HEX2_OP_ROUTER_TOPK, 0, r_fmt, r_flg, E, D, mode ? rtr_f16_off : rtr_f32_off,
                    D * (mode ? 2U : 4U), K_USED, rscale_u32),
            mk_inst(HEX2_OP_EXPERT_FFN, 0, e_fmt, e_flg, FFN, D, 0, gu_tb, dn_tb, E),
            mk_inst(HEX2_OP_HALT, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        };
        hex2_header_t hdr = { 0 };
        hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
        hdr.n_layers = 1U; hdr.dim = D; hdr.ffn_dim = FFN;
        hdr.n_heads = 1U; hdr.n_kv_heads = 1U; hdr.head_dim = 64U;
        hdr.vocab_size = 64U; hdr.vocab_rows = 64U; hdr.max_seq = 128U; hdr.rms_eps = 1e-6f;
        hdr.n_instructions = 4U; hdr.max_k = D; hdr.runtime_flags = HEX2_HDR_MOE;
        hex2_ext_hdr_t ext = { 0 };
        ext.magic = HEX2_EXT_MAGIC; ext.size = sizeof(ext);
        ext.n_experts = E; ext.n_experts_used = K_USED; ext.expert_ffn_dim = FFN; ext.n_moe_layers = 1U;

        size_t sz = 0;
        uint8_t *blob = build_hex2_blob(&hdr, &ext, insts, 4U, &moe_tbl, &sram, &tiles, &vocab, &sz);
        hex2_ref_vm_t *vm = hex2_ref_vm_open_mem(blob, sz, 128U, HEX2_KV_Q8_0);
        assert(vm != NULL);
        float out[2 * 64];
        assert(hex2_ref_vm_step(vm, x, out, 2U, 0U) == 0);

        /* Scalar reference for both tokens */
        for (uint32_t m = 0; m < 2U; ++m) {
            const float *xm = x + m * D;
            double ss = 0.0;
            for (uint32_t i = 0; i < D; ++i) ss += (double)xm[i] * (double)xm[i];
            const float inv = (float)(1.0 / sqrt(ss / (double)D + 1e-6));
            float xn[64], z[4];
            for (uint32_t i = 0; i < D; ++i) xn[i] = xm[i] * inv;
            for (uint32_t e = 0; e < E; ++e) {
                float s = 0.0f;
                for (uint32_t i = 0; i < D; ++i) {
                    const float w = mode ? hex2_ref_f16_to_f32(router_f16[e * D + i]) : router[e * D + i];
                    s += xn[i] * w;
                }
                z[e] = s;
            }
            if (!mode) {
                float mx = z[0], sm = 0.0f;
                for (uint32_t e = 1; e < E; ++e) if (z[e] > mx) mx = z[e];
                for (uint32_t e = 0; e < E; ++e) { z[e] = expf(z[e] - mx); sm += z[e]; }
                for (uint32_t e = 0; e < E; ++e) z[e] /= sm;
            }
            uint32_t c0 = 0, c1 = 1;
            if (z[1] > z[0]) { c0 = 1; c1 = 0; }
            for (uint32_t e = 2; e < E; ++e) {
                if (z[e] > z[c0]) { c1 = c0; c0 = e; }
                else if (z[e] > z[c1]) { c1 = e; }
            }
            uint32_t chosen[2] = { c0, c1 };
            float wt[2] = { z[c0], z[c1] };
            if (mode) { wt[0] = 1.0f / (1.0f + expf(-wt[0])); wt[1] = 1.0f / (1.0f + expf(-wt[1])); }
            const float wsum = wt[0] + wt[1];
            wt[0] = (wt[0] / wsum) * rscale; wt[1] = (wt[1] / wsum) * rscale;
            float ref[64];
            memcpy(ref, xm, sizeof(ref));
            for (int k = 0; k < 2; ++k) {
                const uint32_t e = chosen[k];
                float h[64];
                for (uint32_t i = 0; i < FFN; ++i) {
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t j = 0; j < D; ++j) {
                        g += ge_d[e][i * D + j] * xn[j];
                        u += ue_d[e][i * D + j] * xn[j];
                    }
                    const float a = mode ? (g / (1.0f + expf(-1.5957691216f * g * (1.0f + 0.044715f * g * g))))
                                         : (g / (1.0f + expf(-g)));
                    h[i] = a * u;
                }
                for (uint32_t i = 0; i < D; ++i) {
                    float y = 0.0f;
                    for (uint32_t j = 0; j < FFN; ++j) y += de_d[e][i * FFN + j] * h[j];
                    ref[i] += wt[k] * y;
                }
            }
            for (uint32_t i = 0; i < D; ++i) assert(fabsf(out[m * D + i] - ref[i]) < 1e-4f);
        }
        hex2_ref_vm_close(vm);
        free(blob);
    }
    for (uint32_t e = 0; e < E; ++e) { free(ge[e]); free(ue[e]); free(de[e]); free(ge_d[e]); free(ue_d[e]); free(de_d[e]); }
    free(sram.data); free(tiles.data); free(vocab.data); free(moe_tbl.data);
    printf("[PASS] test_moe_router_and_experts (FP32/FP16 router, softmax/sigmoid/topk_first/scale, SWIGLU/GEGLU)\n");
}

/* ---------------------------------------------------------------- Test 5: Track C ASR Ops */

static void test_asr_conformer_and_cross_attn(void) {
    const uint32_t ED = 64U, EH = 2U, EHD = 32U, CK = 3U, T = 4U;
    const uint32_t DD = 64U, DH = 1U, DHD = 64U, V = 64U;
    float *id = (float *)calloc((size_t)ED * ED, sizeof(float));
    float *pw1 = (float *)calloc((size_t)(2U * ED) * ED, sizeof(float));
    for (uint32_t i = 0; i < ED; ++i) {
        id[i * ED + i] = 1.0f;
        pw1[i * ED + i] = 1.0f;
        pw1[(ED + i) * ED + i] = 0.5f;
    }
    float ln_w[64], ln_b[64], pu[64], pv[64], dw_w[3 * 64], dw_b[64];
    for (uint32_t i = 0; i < ED; ++i) {
        ln_w[i] = 1.0f + rng_f32(0.1f); ln_b[i] = rng_f32(0.1f);
        pu[i] = rng_f32(0.2f); pv[i] = rng_f32(0.2f); dw_b[i] = rng_f32(0.1f);
    }
    for (uint32_t i = 0; i < CK * ED; ++i) dw_w[i] = rng_f32(0.3f);

    buf_t sram = { 0 }, tiles = { 0 }, vocab = { 0 };
    buf_append(&sram, NULL, 128U, 128U); /* reserve 0 as absent */
    const uint32_t lnw_o = (uint32_t)buf_append(&sram, ln_w, sizeof(ln_w), 128U);
    const uint32_t lnb_o = (uint32_t)buf_append(&sram, ln_b, sizeof(ln_b), 128U);
    const uint32_t pu_o  = (uint32_t)buf_append(&sram, pu, sizeof(pu), 128U);
    const uint32_t pv_o  = (uint32_t)buf_append(&sram, pv, sizeof(pv), 128U);
    const uint32_t dww_o = (uint32_t)buf_append(&sram, dw_w, sizeof(dw_w), 128U);
    const uint32_t dwb_o = (uint32_t)buf_append(&sram, dw_b, sizeof(dw_b), 128U);

    uint32_t tbid = 0, tbpw1 = 0;
    const uint64_t oid = pack_tile_q8_0(&tiles, ED, ED, id, NULL, &tbid);
    const uint64_t opw1 = pack_tile_q8_0(&tiles, 2U * ED, ED, pw1, NULL, &tbpw1);

    float emb[64 * 64], hbias[64], pos_enc[16 * 64];
    for (size_t i = 0; i < 64U * 64U; ++i) emb[i] = rng_f32(0.4f);
    for (uint32_t i = 0; i < 64U; ++i) hbias[i] = rng_f32(0.2f);
    for (size_t i = 0; i < 16U * 64U; ++i) pos_enc[i] = rng_f32(0.1f);
    uint32_t vsc_off = 0, vrows = 0;
    uint64_t vemb_off = 0;
    pack_vocab(&vocab, V, DD, emb, emb, &vsc_off, &vemb_off, &vrows, NULL);
    const uint32_t vbias_o = (uint32_t)buf_append(&vocab, hbias, sizeof(hbias), 128U);
    const uint32_t vpos_o  = (uint32_t)buf_append(&vocab, pos_enc, sizeof(pos_enc), 128U);
    const uint32_t venw_o  = (uint32_t)buf_append(&vocab, ln_w, sizeof(ln_w), 128U);
    const uint32_t venb_o  = (uint32_t)buf_append(&vocab, ln_b, sizeof(ln_b), 128U);

    /* Decoder program (13 insts): self-attn(NO_ROPE) + cross-attn + ReLU FFN + final LN */
    /* Encoder program (15 insts): LN -> RelPos MHSA -> Conformer Conv(pw1+GLU+CONV_DW+SiLU+pw2) -> Cross-KV write */
    hex2_vm_inst_t prog[28] = {
        /* DECODER [0..12] */
        mk_inst(HEX2_OP_RMSNORM, 0, 0, HEX2_NORM_LAYERNORM, DD, DD, 0, 0, lnw_o, lnb_o),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_Q << 4), DD, DD, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_K << 4), DD, DD, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_V << 4), DD, DD, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_ATTENTION, 0, 0, HEX2_ATT_NO_ROPE, DD, DD, 0, 0, 0, 0),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_OUT | (HEX2_SLOT_X << 4) | HEX2_MM_ADD_TO_DST, DD, DD, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_RMSNORM, 0, 0, HEX2_NORM_LAYERNORM, DD, DD, 0, 0, lnw_o, lnb_o),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_Q << 4), DD, DD, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_CROSS_ATTN, 0, 0, 0, DD, DD, 0, 0, 0, 0),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_OUT | (HEX2_SLOT_X << 4) | HEX2_MM_ADD_TO_DST, DD, DD, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_SWIGLU, 0, 0, HEX2_SWIGLU_RELU, DD, DD, 0, 0, 0, 0),
        mk_inst(HEX2_OP_RMSNORM, 1, 0, HEX2_NORM_LAYERNORM | HEX2_NORM_INPLACE, DD, DD, 0, 0, lnw_o, lnb_o),
        mk_inst(HEX2_OP_HALT, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        /* ENCODER [13..27] */
        mk_inst(HEX2_OP_RMSNORM, 0, 0, HEX2_NORM_LAYERNORM, ED, ED, 0, 0, lnw_o, lnb_o),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_Q << 4), ED, ED, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_SWIGLU, 0, 0, HEX2_SWIGLU_SILU, ED, ED, 0, 0, 0, 0),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_Q | (HEX2_SLOT_X << 4) | HEX2_MM_ADD_TO_DST | HEX2_MM_HALF_RES, ED, ED, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_RMSNORM, 0, 0, HEX2_NORM_LAYERNORM, ED, ED, 0, 0, lnw_o, lnb_o),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_Q << 4), ED, ED, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_K << 4), ED, ED, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_V << 4), ED, ED, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_POS | (HEX2_SLOT_POS_P << 4), ED, ED, oid, tbid, 0, 0),
        mk_inst(HEX2_OP_REL_POS_ATTN, 0, 0, 0, ED, ED, 0, 0, pu_o, pv_o),
        mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_XNORM | (HEX2_SLOT_Q << 4), 2U * ED, ED, opw1, tbpw1, 0, 0),
        mk_inst(HEX2_OP_SWIGLU, 0, 0, HEX2_SWIGLU_GLU, ED, ED, 0, 0, 0, 0),
        mk_inst(HEX2_OP_CONV_DW, 0, 0, HEX2_CONV_SILU, ED, CK, 0, 0, dww_o, dwb_o),
        mk_inst(HEX2_OP_CROSS_ATTN, 0, 0, HEX2_XATTN_WRITE_KV, DD, DD, 0, 0, 0, 0),
        mk_inst(HEX2_OP_HALT, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    };
    hex2_header_t hdr = { 0 };
    hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
    hdr.n_layers = 1U; hdr.dim = DD; hdr.ffn_dim = DD;
    hdr.n_heads = DH; hdr.n_kv_heads = DH; hdr.head_dim = DHD;
    hdr.vocab_size = V; hdr.vocab_rows = vrows; hdr.max_seq = 128U; hdr.rms_eps = 1e-5f;
    hdr.vocab_scales_off = vsc_off; hdr.vocab_emb_off = vemb_off;
    hdr.n_instructions = 13U; hdr.max_k = 2U * ED; hdr.runtime_flags = HEX2_HDR_ASR;
    hex2_ext_hdr_t ext = { 0 };
    ext.magic = HEX2_EXT_MAGIC; ext.size = sizeof(ext);
    ext.enc_layers = 1U; ext.enc_dim = ED; ext.enc_ffn_dim = ED;
    ext.enc_heads = EH; ext.enc_head_dim = EHD; ext.enc_max_seq = 64U;
    ext.enc_n_inst = 15U; ext.enc_conv_kernel = CK; ext.enc_ln_eps = 1e-5f;
    ext.vocab_bias_off = vbias_o; ext.vocab_pos_off = vpos_o;
    ext.vocab_emb_norm_w_off = venw_o; ext.vocab_emb_norm_b_off = venb_o;

    size_t sz = 0;
    uint8_t *blob = build_hex2_blob(&hdr, &ext, prog, 28U, NULL, &sram, &tiles, &vocab, &sz);
    hex2_ref_vm_t *vm = hex2_ref_vm_open_mem(blob, sz, 128U, HEX2_KV_Q8_0);
    assert(vm != NULL);
    float enc_in[4 * 64];
    for (uint32_t i = 0; i < T * ED; ++i) enc_in[i] = rng_f32(0.8f);
    assert(hex2_ref_vm_encode(vm, enc_in, T) == 0);
    const int32_t dec_toks[2] = { 3, 7 };
    float top_lg = 0.0f;
    int32_t nxt = hex2_ref_vm_forward_tokens(vm, dec_toks, 2U, 0U, &top_lg);
    assert(nxt >= 0 && nxt < (int32_t)V && isfinite(top_lg));
    int32_t nxt2 = hex2_ref_vm_forward_tokens(vm, &nxt, 1U, 2U, &top_lg);
    assert(nxt2 >= 0 && nxt2 < (int32_t)V && isfinite(top_lg));

    /* Direct numerical check of LayerNorm + ConvDW + SiLU via standalone decoder program */
    {
        hex2_vm_inst_t ln_conv[4] = {
            mk_inst(HEX2_OP_RMSNORM, 0, 0, HEX2_NORM_LAYERNORM, ED, ED, 0, 0, lnw_o, lnb_o),
            mk_inst(HEX2_OP_CONV_DW, 0, 0, HEX2_CONV_SILU, ED, CK, 0, 0, dww_o, dwb_o),
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W8G32_Q8_0, HEX2_SLOT_Q | (HEX2_SLOT_X << 4), ED, ED, oid, tbid, 0, 0),
            mk_inst(HEX2_OP_HALT, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        };
        hex2_header_t h2 = hdr;
        h2.runtime_flags = 0U; h2.ext_off = 0U; h2.n_instructions = 4U;
        size_t sz2 = 0;
        uint8_t *b2 = build_hex2_blob(&h2, NULL, ln_conv, 4U, NULL, &sram, &tiles, &vocab, &sz2);
        hex2_ref_vm_t *vm2 = hex2_ref_vm_open_mem(b2, sz2, 128U, HEX2_KV_Q8_0);
        assert(vm2 != NULL);
        float out2[4 * 64], xn_ref[4 * 64];
        assert(hex2_ref_vm_step(vm2, enc_in, out2, T, 0U) == 0);
        for (uint32_t t = 0; t < T; ++t) {
            double mean = 0.0, var = 0.0;
            for (uint32_t d = 0; d < ED; ++d) mean += enc_in[t * ED + d];
            mean /= (double)ED;
            for (uint32_t d = 0; d < ED; ++d) { double df = enc_in[t * ED + d] - mean; var += df * df; }
            const float inv = (float)(1.0 / sqrt(var / (double)ED + 1e-5));
            for (uint32_t d = 0; d < ED; ++d) xn_ref[t * ED + d] = (enc_in[t * ED + d] - (float)mean) * inv * ln_w[d] + ln_b[d];
        }
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < ED; ++d) {
                float acc = dw_b[d];
                for (uint32_t ki = 0; ki < CK; ++ki) {
                    const int ti = (int)t + (int)ki - (int)(CK / 2U);
                    if (ti >= 0 && ti < (int)T) acc += xn_ref[(uint32_t)ti * ED + d] * dw_w[ki * ED + d];
                }
                const float ref = acc / (1.0f + expf(-acc));
                assert(fabsf(out2[t * ED + d] - ref) < 1e-4f);
            }
        }
        hex2_ref_vm_close(vm2);
        free(b2);
    }

    hex2_ref_vm_close(vm);
    free(blob);
    free(id); free(pw1); free(sram.data); free(tiles.data); free(vocab.data);
    printf("[PASS] test_asr_conformer_and_cross_attn (LayerNorm, SiLU/ReLU/GLU, ConvDW, RelPosAttn, CrossAttn)\n");
}

/* ---------------------------------------------------------------- CLI mode */

static int run_cli(int argc, char **argv) {
    uint32_t kv_fmt = HEX2_REF_KV_AUTO;
    const char *expect_str = NULL;
    int argi = 1;
    while (argi < argc && argv[argi][0] == '-') {
        if (strcmp(argv[argi], "--kv") == 0 && argi + 1 < argc) {
            kv_fmt = (strcmp(argv[argi + 1], "q4") == 0) ? HEX2_KV_Q4_0 : HEX2_KV_Q8_0;
            argi += 2;
        } else if (strcmp(argv[argi], "--expect") == 0 && argi + 1 < argc) {
            expect_str = argv[argi + 1];
            argi += 2;
        } else {
            fprintf(stderr, "Usage: %s [--kv q8|q4] [--expect a,b,c] <model.hex2> <prompt_ids.txt> <n_gen>\n", argv[0]);
            return 2;
        }
    }
    if (argc - argi != 3) {
        fprintf(stderr, "Usage: %s [--kv q8|q4] [--expect a,b,c] <model.hex2> <prompt_ids.txt> <n_gen>\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[argi], *prompt_path = argv[argi + 1];
    const int n_gen = atoi(argv[argi + 2]);
    if (n_gen < 0) return 2;

    FILE *pf = fopen(prompt_path, "r");
    if (!pf) { perror("open prompt"); return 1; }
    int32_t *prompt = NULL;
    uint32_t n_prompt = 0U, cap = 0U;
    int32_t tid = 0;
    while (fscanf(pf, "%d", &tid) == 1) {
        if (n_prompt == cap) {
            cap = cap ? cap * 2U : 64U;
            prompt = (int32_t *)realloc(prompt, (size_t)cap * sizeof(int32_t));
            assert(prompt != NULL);
        }
        prompt[n_prompt++] = tid;
    }
    fclose(pf);
    if (n_prompt == 0U) { fprintf(stderr, "empty prompt file: %s\n", prompt_path); free(prompt); return 1; }

    hex2_ref_vm_t *vm = hex2_ref_vm_open(model_path, 0U, kv_fmt);
    if (!vm) { fprintf(stderr, "failed to load %s\n", model_path); free(prompt); return 1; }
    const hex2_header_t *h = hex2_ref_vm_header(vm);
    const hex2_ext_hdr_t *e = hex2_ref_vm_ext_header(vm);
    printf("[ref_vm] Loaded %s: %uL D=%u H=%u/%u hd=%u V=%u kv=%s",
           model_path, h->n_layers, h->dim, h->n_heads, h->n_kv_heads, h->head_dim, h->vocab_size,
           hex2_ref_vm_kv_fmt(vm) == HEX2_KV_Q4_0 ? "q4" : "q8");
    if (e && e->n_experts) printf(" MoE(E=%u,K=%u,ffn=%u)", e->n_experts, e->n_experts_used, e->expert_ffn_dim);
    printf("\n");

    int32_t *gen = (int32_t *)malloc((size_t)(n_gen + 1) * sizeof(int32_t));
    assert(gen != NULL);
    float top_lg = 0.0f;
    gen[0] = hex2_ref_vm_forward_tokens(vm, prompt, n_prompt, 0U, &top_lg);
    if (gen[0] < 0) { fprintf(stderr, "prefill failed\n"); free(gen); hex2_ref_vm_close(vm); free(prompt); return 1; }
    printf("  prefill (%u tok) -> next=%d (logit=%.4f)\n", n_prompt, gen[0], top_lg);
    for (int s = 0; s < n_gen; ++s) {
        gen[s + 1] = hex2_ref_vm_forward_tokens(vm, &gen[s], 1U, n_prompt + (uint32_t)s, &top_lg);
        if (gen[s + 1] < 0) { fprintf(stderr, "decode step %d failed\n", s); free(gen); hex2_ref_vm_close(vm); free(prompt); return 1; }
        printf("  decode[%d] pos=%u in=%d -> next=%d (logit=%.4f)\n", s, n_prompt + (uint32_t)s, gen[s], gen[s + 1], top_lg);
    }
    printf("tokens: [");
    for (int i = 0; i <= n_gen; ++i) printf("%s%d", i ? ", " : "", gen[i]);
    printf("]\n");

    int rc = 0;
    if (expect_str) {
        int matched = 0, total = 0;
        const char *p = expect_str;
        while (*p && total <= n_gen) {
            char *end = NULL;
            const long want = strtol(p, &end, 10);
            if (end == p) break;
            if (gen[total] == (int32_t)want) matched++;
            total++;
            p = (*end == ',') ? (end + 1) : end;
        }
        printf("parity: %d/%d exact match\n", matched, n_gen + 1);
        if (total != n_gen + 1 || matched != n_gen + 1) rc = 1;
    }

    free(gen);
    hex2_ref_vm_close(vm);
    free(prompt);
    return rc;
}

static void test_shortconv(void) {
    enum { D = 64 };
    const uint32_t rows[] = {1, 2, 5, 64}, starts[] = {0, 1, 2, 7};
    float x[71 * D], y[64 * D], w[8 * D], proj[3 * D * D] = {0};
    for (uint32_t i = 0; i < 71 * D; ++i) x[i] = (float)((int)(i % 17) - 8) / 16.0f;
    for (uint32_t i = 0; i < 8 * D; ++i) w[i] = (float)(i + 1) / 512.0f;
    /* Exact Q4_0 diagonal projections with distinct B, C and X scales. */
    for (uint32_t i = 0; i < 3 * D; ++i) proj[i * D + i % D] = 7.0f * (float)(1U << (i / D));
    buf_t sram = {0}, tiles = {0}, vocab = {0};
    buf_append(&sram, w, sizeof(w), 128);
    uint32_t tb;
    const uint64_t off = pack_tile_q4_0(&tiles, 3 * D, D, proj, NULL, &tb);
    for (uint32_t taps = 2; taps <= 8; ++taps) {
        hex2_header_t h = { .magic = HEX2_MAGIC, .version = HEX2_VERSION, .n_layers = 1, .dim = D,
            .n_heads = 1, .n_kv_heads = 1, .head_dim = D, .max_seq = 128, .n_instructions = 3 };
        hex2_ext_hdr_t ext = { .magic = HEX2_EXT_MAGIC, .size = 128, .shortconv_l_cache = taps, .n_conv_layers = 1 };
        hex2_vm_inst_t prog[] = {
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W4G32_Q4_0, HEX2_SLOT_Q << 4, 3 * D, D, off, tb, 0, 0),
            mk_inst(HEX2_OP_SHORTCONV, 0, 0, 0, D, taps, 0, 0, 0, 0),
            mk_inst(HEX2_OP_MATMUL, 0, HEX2_W4G32_Q4_0, HEX2_SLOT_XNORM | HEX2_MM_ADD_TO_DST, D, D, off, tb, 0, 0),
        };
        size_t size;
        uint8_t *image = build_hex2_blob(&h, &ext, prog, 3, NULL, &sram, &tiles, &vocab, &size);
        hex2_ref_vm_t *vm = hex2_ref_vm_open_mem(image, size, 0, HEX2_KV_Q8_0);
        assert(vm);
        for (unsigned a = 0; a < 4; ++a) for (unsigned b = 0; b < 4; ++b) {
            const uint32_t pos = starts[a], m = rows[b];
            if (pos) assert(!hex2_ref_vm_step(vm, x, y, pos, 0));
            for (int probe = 1; probe >= 0; --probe) {
                prog[1].flags = probe ? HEX2_SC_NO_WRITE : 0;
                memcpy(image + h.manifest_off, prog, sizeof(prog));
                assert(!hex2_ref_vm_step(vm, x + pos * D, y, m, pos));
                for (uint32_t r = 0; r < m; ++r) for (uint32_t c = 0; c < D; ++c) {
                    float sum = 0.0f;
                    for (uint32_t j = 0; j < taps; ++j) {
                        const int t = (int)(pos + r + j + 1) - (int)taps;
                        if (t < 0) continue;
                        const float z = x[t * D + c];
                        sum += (7 * z) * (28 * z) * w[j * D + c];
                    }
                    const float cur = x[(pos + r) * D + c];
                    assert(fabsf(y[r * D + c] - (cur + 7 * (14 * cur * sum))) < 1e-3f);
                }
            }
        }
        hex2_ref_vm_close(vm);
        free(image);
    }
    free(sram.data);
    free(tiles.data);
    puts("ShortConv: 2..8 taps, 4 lengths, 4 prefix positions, no-write and commit passed");
}

static hex2_vm_inst_t q4_mm(buf_t *tiles, const float *w, uint32_t n, uint32_t k, uint16_t src, uint16_t dst) {
    uint32_t tb;
    const uint64_t off = pack_tile_q4_0(tiles, n, k, w, NULL, &tb);
    return mk_inst(HEX2_OP_MATMUL, 0, HEX2_W4G32_Q4_0, src | (dst << 4), n, k, off, tb, 0, 0);
}

static void test_geglu_post_norm(void) {
    enum { D = 64, M = 16 };
    float x[M * D], y[M * D], w[D * D] = {0}, gamma[D];
    for (unsigned i = 0; i < M * D; ++i) x[i] = ((int)(i % 13) - 6) * 0.015625f;
    for (unsigned i = 0; i < D; ++i) { w[i * D + i] = 7.0f; gamma[i] = (float)i / D; }
    buf_t sram = {0}, tiles = {0}, vocab = {0};
    buf_append(&sram, gamma, sizeof(gamma), 128);
    hex2_header_t h = { .magic = HEX2_MAGIC, .version = HEX2_VERSION, .n_layers = 1, .dim = D,
        .ffn_dim = D, .n_heads = 1, .n_kv_heads = 1, .head_dim = D, .max_seq = M,
        .n_instructions = 5, .rms_eps = 0.01f };
    hex2_vm_inst_t prog[] = {
        q4_mm(&tiles, w, D, D, HEX2_SLOT_X, HEX2_SLOT_Q),
        q4_mm(&tiles, w, D, D, HEX2_SLOT_X, HEX2_SLOT_K),
        mk_inst(HEX2_OP_SWIGLU, 0, 0, HEX2_SWIGLU_GEGLU, D, 0, 0, 0, 0, 0),
        q4_mm(&tiles, w, D, D, HEX2_SLOT_XNORM, HEX2_SLOT_Q),
        mk_inst(HEX2_OP_RMSNORM, 0, 0, 0, 0, D, 0, 0, 0, 0),
    };
    for (unsigned mode = 0; mode < 3; ++mode) {
        hex2_ext_hdr_t ext = { .magic = HEX2_EXT_MAGIC, .size = 128, .post_norm_eps = mode ? 1.0f : 0.0f };
        prog[4].flags = (HEX2_SLOT_Q << 4) | HEX2_NORM_ADD_TO_X | (mode == 1 ? 0 : HEX2_NORM_POST_EPS);
        size_t size;
        uint8_t *image = build_hex2_blob(&h, &ext, prog, 5, NULL, &sram, &tiles, &vocab, &size);
        hex2_ref_vm_t *vm = hex2_ref_vm_open_mem(image, size, 0, HEX2_KV_Q8_0);
        assert(vm && !hex2_ref_vm_step(vm, x, y, M, 0));
        for (unsigned r = 0; r < M; ++r) {
            float z[D], ss = 0.0f;
            for (unsigned i = 0; i < D; ++i) {
                const float g = x[r * D + i] * 7;
                z[i] = 3.5f * g * g * (1.0f + tanhf(0.79788456f * g * (1.0f + 0.044715f * g * g)));
                ss += z[i] * z[i];
            }
            const float rms = sqrtf(ss / D + (mode == 2 ? 1.0f : h.rms_eps));
            for (unsigned i = 0; i < D; ++i)
                assert(fabsf(y[r * D + i] - x[r * D + i] - gamma[i] * z[i] / rms) < 2e-6f);
        }
        hex2_ref_vm_close(vm);
        free(image);
    }
    free(sram.data);
    free(tiles.data);
    puts("[PASS] GeGLU and FP32 sandwich residual with post epsilon and fallback");
}

/* Match the DSP's write-before-attend order against a linear history. The
 * first query of a 64-row block still needs all W-1 preceding positions. */
static void test_kv_ring(void) {
    enum { W = 256, C = W - 1 + HEX2_MAX_SEQ_BATCH };
    static const unsigned ends[] = {64, 128, 192, 255, 256, 257, 321, 385, 449, 513, 577, 641, 705};
    uint32_t linear[705], ring[C] = {0};
    hex2_kv_history_t h = {0};
    unsigned pos = 0;
    for (unsigned i = 0; i < sizeof(ends) / sizeof(*ends); ++i) {
        const unsigned end = ends[i], rows = end - pos;
        assert(hex2_kv_advance(&h, W, pos, end));
        for (unsigned r = pos; r < end; ++r) linear[r] = r + 1;
        const hex2_kv_span_t wr = hex2_kv_span(pos, rows, C);
        memcpy(ring + wr.row, linear + pos, wr.first * sizeof(*ring));
        memcpy(ring, linear + pos + wr.first, (rows - wr.first) * sizeof(*ring));
        const unsigned first = pos >= W ? pos - W + 1 : 0;
        const hex2_kv_span_t rd = hex2_kv_span(first, end - first, C);
        assert(!memcmp(ring + rd.row, linear + first, rd.first * sizeof(*ring)));
        assert(!memcmp(ring, linear + first + rd.first, (end - first - rd.first) * sizeof(*ring)));
        pos = end;
    }
    /* Rejection can rewind a complete block, but not a second block by
     * repeatedly rewinding after shorter replacement writes. */
    assert(hex2_kv_advance(&h, W, 641, 649));
    assert(!hex2_kv_advance(&h, W, 640, 641));
    assert(!hex2_kv_advance(&h, W, 650, 651));
    assert(hex2_kv_advance(&h, W, 649, 650));
    assert(hex2_kv_advance(&h, W, 0, 1));
    assert(hex2_kv_advance(&h, W, 1, 2));
    const hex2_kv_span_t full = hex2_kv_span(641, 64, 0);
    assert(full.row == 641 && full.first == 64);
}

static void test_window_gate(uint32_t fmt, int swa, int per_head, int scale_embd) {
    enum { D = 64, HD = 256, Q = 2 * HD, W = 256, M = W + 3 };
    const unsigned stride = per_head ? 32 : Q;
    float x[M * D] = {0}, y[M * D], replay[4 * D], gamma[D], freq[HD / 2] = {0};
    float q[Q * D] = {0}, v[HD * D] = {0}, gate[Q * D] = {0}, out[D * Q] = {0};
    for (unsigned i = 0; i < D; ++i) gamma[i] = i == 2 ? 2.0f : 1.0f;
    for (unsigned t = 0; t < M; ++t) {
        float *row = x + t * D;
        row[0] = 1;
        row[1] = t < 3 ? 4.0f : (t % 4 == 0 ? 1.0f : -1.0f);
        row[2] = ((int)(t % 3) - 1) / 8.0f;
        row[3] = sqrtf(D - 1 - row[1] * row[1] - row[2] * row[2]);
    }
    q[0] = q[HD * D] = v[(HD - 1) * D + 1] = 7;
    for (unsigned i = 0; i < stride; ++i) gate[i * D + 2] = i == (per_head ? 0 : HD - 1) ? 7 : -7;
    out[HD - 1] = out[2 * Q - 1] = 7;
    buf_t sram = {0}, tiles = {0}, vocab = {0};
    buf_append(&sram, gamma, sizeof(gamma), 128);
    hex2_header_t h = { .magic = HEX2_MAGIC, .version = HEX2_VERSION, .n_layers = 1, .dim = D,
        .n_heads = 2, .n_kv_heads = 1, .head_dim = HD, .rope_dim = HD, .max_seq = M,
        .sram_rope_freq_off = buf_append(&sram, freq, sizeof(freq), 128), .n_instructions = 8 };
    freq[0] = 1.57079632679f;
    hex2_ext_hdr_t ext = { .magic = HEX2_EXT_MAGIC, .size = 128, .sliding_window = W,
        .sram_rope_freq_swa_off = buf_append(&sram, freq, sizeof(freq), 128), .attn_logit_softcap = scale_embd ? 4.0f : 0.5f };
    hex2_vm_inst_t prog[] = {
        mk_inst(HEX2_OP_RMSNORM, 0, 0, 0, 0, D, 0, 0, 0, 0),
        q4_mm(&tiles, q, Q, D, HEX2_SLOT_XNORM, HEX2_SLOT_Q),
        q4_mm(&tiles, q, HD, D, HEX2_SLOT_XNORM, HEX2_SLOT_K),
        q4_mm(&tiles, v, HD, D, HEX2_SLOT_XNORM, HEX2_SLOT_V),
        mk_inst(HEX2_OP_ATTENTION, 0, 0, HEX2_ATT_NEOX | (swa ? HEX2_ATT_SWA : 0) |
                (scale_embd ? HEX2_ATT_SCALE_EMBD : 0), Q, HD, 0, 0, 0, 0),
        q4_mm(&tiles, gate, stride, D, HEX2_SLOT_XNORM, HEX2_SLOT_Q),
        mk_inst(HEX2_OP_SWIGLU, 0, 0, HEX2_SWIGLU_SIGMOID_MUL, per_head ? 2 : Q, per_head ? HD : 0, 0, 0, 0, 0),
        q4_mm(&tiles, out, D, Q, HEX2_SLOT_OUT, HEX2_SLOT_X),
    };
    size_t size;
    uint8_t *image = build_hex2_blob(&h, &ext, prog, 8, NULL, &sram, &tiles, &vocab, &size);
    hex2_ref_vm_t *vm = hex2_ref_vm_open_mem(image, size, 0, fmt);
    assert(vm);
    for (unsigned t = 0; t < M; t += 64)
        assert(!hex2_ref_vm_step(vm, x + t * D, y + t * D, M - t < 64 ? M - t : 64, t));
    /* The active first RoPE pair turns by a quarter circle on local layers only. */
    const float cosines[] = {1, 0, -1, 0};
    const float kv = fmt == HEX2_KV_Q4_0 ? 7 : 127 * hex2_ref_f16_to_f32(hex2_ref_f32_to_f16(7.0f / 127));
    for (unsigned t = 0; t < M; ++t) {
        float den = 0, num = 0;
        for (unsigned j = 0; j <= t; ++j) {
            if (swa && t - j >= W) continue;
            const float dot = 7 * kv * cosines[swa ? (t - j) % 4 : 0];
            const float cap = ext.attn_logit_softcap;
            const float p = expf(cap * tanhf(dot / (sqrtf(scale_embd ? D / 2 : HD) * cap)));
            den += p;
            num += p * x[j * D + 1];
        }
        for (unsigned a = 0; a < 2; ++a) {
            const float g = (a ? -14 : 14) * x[t * D + 2];
            const float want = (7 * kv * num / den) / (1 + expf(-g));
            assert(fabsf(y[t * D + a] - want) < 0.002f);
        }
    }
    /* Revisiting an earlier position must still see its complete prefix. */
    for (unsigned t = W - 1; t < M; ++t) {
        assert(!hex2_ref_vm_step(vm, x + t * D, replay, 1, t));
        assert(memcmp(replay, y + t * D, D * sizeof(float)) == 0);
    }
    hex2_ref_vm_close(vm);
    free(image);
    free(sram.data);
    free(tiles.data);
}

int main(int argc, char **argv) {
    if (argc > 1) return run_cli(argc, argv);
    test_fp16();
    test_all_5_tile_formats();
    test_dense_kv_q8_vs_q4();
    test_shortconv();
    test_geglu_post_norm();
    test_kv_ring();
    for (int local = 0; local <= 1; ++local) {
        test_window_gate(HEX2_KV_Q8_0, local, 1, 0);
        test_window_gate(HEX2_KV_Q4_0, local, local, 0);
    }
    test_window_gate(HEX2_KV_Q8_0, 1, 1, 1);
    puts("[PASS] SWA-256, rollback, dual RoPE, softcap, both sigmoid gates and 256-wide heads");
    test_moe_router_and_experts();
    test_asr_conformer_and_cross_attn();
    printf("ALL hex2_ref_vm self-tests PASSED.\n");
    return 0;
}
