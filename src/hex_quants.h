/*
 * hex_quants.h — GGML block geometry + scalar reference dequantizers used by hex_llama_cli and the
 * unit tests (tests/test_kquants.c). Header-only, no dependencies beyond libc.
 *
 * Supported: F32, F16, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K. The K-quant dequantizers follow
 * ggml-quants.c (dequantize_row_q4_K / q5_K / q6_K) exactly; tests/test_kquants.c checks them
 * against libggml's own quantize + to_float on random data.
 */
#ifndef HEX_QUANTS_H
#define HEX_QUANTS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define GGML_TYPE_F32  0
#define GGML_TYPE_F16  1
#define GGML_TYPE_Q4_0 2
#define GGML_TYPE_Q4_1 3
#define GGML_TYPE_Q8_0 8
#define GGML_TYPE_Q4_K 12
#define GGML_TYPE_Q5_K 13
#define GGML_TYPE_Q6_K 14

#define HEX_QK_K 256U
#define HEX_Q4_K_BLOCK_BYTES 144U /* d f16, dmin f16, scales[12], qs[128] */
#define HEX_Q5_K_BLOCK_BYTES 176U /* d f16, dmin f16, scales[12], qh[32], qs[128] */
#define HEX_Q6_K_BLOCK_BYTES 210U /* ql[128], qh[64], scales[16] i8, d f16 */

static inline float hex_fp16_to_f32(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return (float)h;
}

static inline const char *hex_type_name(uint32_t t) {
    switch (t) {
    case GGML_TYPE_F32: return "F32";   case GGML_TYPE_F16: return "F16";
    case GGML_TYPE_Q4_0: return "Q4_0"; case GGML_TYPE_Q4_1: return "Q4_1";
    case GGML_TYPE_Q8_0: return "Q8_0"; case GGML_TYPE_Q4_K: return "Q4_K";
    case GGML_TYPE_Q5_K: return "Q5_K"; case GGML_TYPE_Q6_K: return "Q6_K";
    default: return "other";
    }
}

/* bytes per row of k elements; 0 if unsupported */
static inline size_t hex_row_bytes(uint32_t type, uint32_t k) {
    switch (type) {
    case GGML_TYPE_F32:  return (size_t)k * 4;
    case GGML_TYPE_F16:  return (size_t)k * 2;
    case GGML_TYPE_Q4_0: return (k % 32) ? 0 : (size_t)(k / 32) * 18;
    case GGML_TYPE_Q4_1: return (k % 32) ? 0 : (size_t)(k / 32) * 20;
    case GGML_TYPE_Q8_0: return (k % 32) ? 0 : (size_t)(k / 32) * 34;
    case GGML_TYPE_Q4_K: return (k % HEX_QK_K) ? 0 : (size_t)(k / HEX_QK_K) * HEX_Q4_K_BLOCK_BYTES;
    case GGML_TYPE_Q5_K: return (k % HEX_QK_K) ? 0 : (size_t)(k / HEX_QK_K) * HEX_Q5_K_BLOCK_BYTES;
    case GGML_TYPE_Q6_K: return (k % HEX_QK_K) ? 0 : (size_t)(k / HEX_QK_K) * HEX_Q6_K_BLOCK_BYTES;
    default: return 0;
    }
}

/* 6-bit packed (scale, min) pair j in 0..7 of a Q4_K / Q5_K block (ggml get_scale_min_k4). */
static inline void hex_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

/* One GGML Q4_K block (144 bytes -> 256 floats): y = d*sc*q - dmin*m, q in 0..15 */
static inline void hex_dequant_q4_k_block(const uint8_t *blk, float *out) {
    uint16_t d16, m16;
    memcpy(&d16, blk, 2);
    memcpy(&m16, blk + 2, 2);
    const float d = hex_fp16_to_f32(d16), min = hex_fp16_to_f32(m16);
    const uint8_t *scales = blk + 4;
    const uint8_t *q = blk + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        hex_get_scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * sc, m1 = min * m;
        hex_get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; ++l) out[l]      = d1 * (float)(q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) out[l + 32] = d2 * (float)(q[l] >> 4)  - m2;
        out += 64;
        q += 32;
        is += 2;
    }
}

/* One GGML Q5_K block (176 bytes -> 256 floats): like Q4_K with a 5th bit from qh, q in 0..31 */
static inline void hex_dequant_q5_k_block(const uint8_t *blk, float *out) {
    uint16_t d16, m16;
    memcpy(&d16, blk, 2);
    memcpy(&m16, blk + 2, 2);
    const float d = hex_fp16_to_f32(d16), min = hex_fp16_to_f32(m16);
    const uint8_t *scales = blk + 4;
    const uint8_t *qh = blk + 16;
    const uint8_t *ql = blk + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        hex_get_scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * sc, m1 = min * m;
        hex_get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; ++l) out[l]      = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) out[l + 32] = d2 * (float)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
        out += 64;
        ql += 32;
        is += 2;
        u1 = (uint8_t)(u1 << 2);
        u2 = (uint8_t)(u2 << 2);
    }
}

/* One GGML Q6_K block (210 bytes -> 256 floats) */
static inline void hex_dequant_q6_k_block(const uint8_t *blk, float *out) {
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t  *sc = (const int8_t *)(blk + 192);
    uint16_t d16;
    memcpy(&d16, blk + 208, 2);
    const float d = hex_fp16_to_f32(d16);

    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            out[l +  0] = d * sc[is + 0] * q1;
            out[l + 32] = d * sc[is + 2] * q2;
            out[l + 64] = d * sc[is + 4] * q3;
            out[l + 96] = d * sc[is + 6] * q4;
        }
        out += 128;
        ql  += 64;
        qh  += 32;
        sc  += 8;
    }
}

/* Dequantize `rows` contiguous rows of k elements of any supported type to FP32. */
static inline int hex_dequant_rows(uint32_t type, const uint8_t *src, size_t rows, uint32_t k, float *dst) {
    const size_t rb = hex_row_bytes(type, k);
    if (!rb) return -1;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row = src + r * rb;
        float *o = dst + r * k;
        switch (type) {
        case GGML_TYPE_F32: memcpy(o, row, (size_t)k * 4); break;
        case GGML_TYPE_F16:
            for (uint32_t i = 0; i < k; ++i) { uint16_t h; memcpy(&h, row + 2 * i, 2); o[i] = hex_fp16_to_f32(h); }
            break;
        case GGML_TYPE_Q4_0:
            for (uint32_t b = 0; b < k / 32; ++b) {
                const uint8_t *blk = row + (size_t)b * 18;
                uint16_t d16; memcpy(&d16, blk, 2);
                const float d = hex_fp16_to_f32(d16);
                for (int i = 0; i < 16; ++i) {
                    o[b * 32 + i]      = (float)((int)(blk[2 + i] & 0x0F) - 8) * d;
                    o[b * 32 + i + 16] = (float)((int)(blk[2 + i] >> 4)   - 8) * d;
                }
            }
            break;
        case GGML_TYPE_Q4_1:
            for (uint32_t b = 0; b < k / 32; ++b) {
                const uint8_t *blk = row + (size_t)b * 20;
                uint16_t d16, m16; memcpy(&d16, blk, 2); memcpy(&m16, blk + 2, 2);
                const float d = hex_fp16_to_f32(d16), m = hex_fp16_to_f32(m16);
                for (int i = 0; i < 16; ++i) {
                    o[b * 32 + i]      = (float)(blk[4 + i] & 0x0F) * d + m;
                    o[b * 32 + i + 16] = (float)(blk[4 + i] >> 4)   * d + m;
                }
            }
            break;
        case GGML_TYPE_Q8_0:
            for (uint32_t b = 0; b < k / 32; ++b) {
                const uint8_t *blk = row + (size_t)b * 34;
                uint16_t d16; memcpy(&d16, blk, 2);
                const float d = hex_fp16_to_f32(d16);
                for (int i = 0; i < 32; ++i) o[b * 32 + i] = (float)(int8_t)blk[2 + i] * d;
            }
            break;
        case GGML_TYPE_Q4_K:
            for (uint32_t b = 0; b < k / HEX_QK_K; ++b) hex_dequant_q4_k_block(row + (size_t)b * HEX_Q4_K_BLOCK_BYTES, o + b * HEX_QK_K);
            break;
        case GGML_TYPE_Q5_K:
            for (uint32_t b = 0; b < k / HEX_QK_K; ++b) hex_dequant_q5_k_block(row + (size_t)b * HEX_Q5_K_BLOCK_BYTES, o + b * HEX_QK_K);
            break;
        case GGML_TYPE_Q6_K:
            for (uint32_t b = 0; b < k / HEX_QK_K; ++b) hex_dequant_q6_k_block(row + (size_t)b * HEX_Q6_K_BLOCK_BYTES, o + b * HEX_QK_K);
            break;
        default: return -1;
        }
    }
    return 0;
}

/* Quantize k floats (k % 32 == 0) to GGML Q8_0 blocks (34 B: f16 d, 32 x i8), round-to-nearest. */
static inline void hex_quantize_row_q8_0(const float *x, uint8_t *o, uint32_t k) {
    for (uint32_t b = 0; b < k / 32; ++b, o += 34) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) { const float a = x[b * 32 + i] < 0 ? -x[b * 32 + i] : x[b * 32 + i]; if (a > amax) amax = a; }
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        const __fp16 d16 = (__fp16)d;
        memcpy(o, &d16, 2);
        for (int i = 0; i < 32; ++i) {
            const float v = x[b * 32 + i] * id;
            o[2 + i] = (uint8_t)(int8_t)(int)(v < 0 ? v - 0.5f : v + 0.5f);
        }
    }
}

#endif /* HEX_QUANTS_H */
