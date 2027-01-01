/*
 * Comprehensive unit test & live Adreno X2-90 model benchmark for gpu/hex2_vk.c.
 *
 * Tests:
 *   1. Exact FP32 C reference verification for every shader:
 *      rmsnorm, quant_act_q8, matmul_{q4_0,q4_1,q4_k,q6_k,q8_0} (M=1 & M=8,
 *      ADD_TO_DST / BIAS / HALF_RES), attention (Llama RoPE, NeoX + QK-norm,
 *      NoPE, sliding window ring buffer, gated attention, Q8_0 / Q4_0 / FP16 KV),
 *      swiglu (SWIGLU, SILU, RELU, GLU).
 *   2. Bitwise batched matmul parity against single-token decode for all five formats.
 *   3. Real model validation & benchmarks on llama1b.hex2 and qwen3_8b.hex2
 *      (4.68 GiB multi-chunk SSBO) against pure-C CPU reference (hex2_ref_vm).
 */
#define _POSIX_C_SOURCE 200809L

#include "hex2_format.h"
#include "hex2_vk.h"
#include "hex2_ref_vm.h"

#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t g_rng = 0x12345678U;
static float frand(void) {
    g_rng = g_rng * 1664525U + 1013904223U;
    return ((float)((int32_t)(g_rng >> 8)) / (float)(1 << 23)) - 1.0f;
}

static float read_gpu_max_temp_c(void) {
    DIR *d = opendir("/sys/class/thermal");
    if (!d) return -1.0f;
    float max_c = -1.0f;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strncmp(e->d_name, "thermal_zone", 12) != 0) continue;
        char tpath[256], vpath[256], type[64];
        snprintf(tpath, sizeof(tpath), "/sys/class/thermal/%s/type", e->d_name);
        FILE *f = fopen(tpath, "r");
        if (!f) continue;
        if (!fgets(type, sizeof(type), f)) { fclose(f); continue; }
        fclose(f);
        if (!strstr(type, "gpu") && !strstr(type, "GPU")) continue;
        snprintf(vpath, sizeof(vpath), "/sys/class/thermal/%s/temp", e->d_name);
        f = fopen(vpath, "r");
        if (!f) continue;
        long mc = 0;
        if (fscanf(f, "%ld", &mc) == 1) {
            float c = (float)mc * 0.001f;
            if (c > max_c) max_c = c;
        }
        fclose(f);
    }
    closedir(d);
    return max_c;
}

static void compare_vec(const float *ref, const float *got, size_t n,
                        double *out_cos, double *out_max_err) {
    double dot = 0.0, nr = 0.0, ng = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = ref[i], b = got[i];
        dot += a * b;
        nr  += a * a;
        ng  += b * b;
        double e = fabs(a - b);
        if (e > mx) mx = e;
    }
    double denom = sqrt(nr * ng);
    *out_cos = (denom > 1e-18) ? (dot / denom) : ((mx < 1e-6) ? 1.0 : 0.0);
    *out_max_err = mx;
}

static int write_temp_file(const void *data, size_t bytes) {
    char tmpl[] = "/tmp/hex2_vk_test_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return -1;
    unlink(tmpl);
    const uint8_t *p = (const uint8_t *)data;
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = write(fd, p + done, bytes - done);
        if (n <= 0) { close(fd); return -1; }
        done += (size_t)n;
    }
    return fd;
}

/* ---------------------------------------------------------------- tile builders & exact FP32 refs */

static void pack_code_vectors(const uint8_t *codes, uint32_t N, uint32_t K, uint8_t *cv_out) {
    /* codes[N][K] -> cv_out[T][G][8][128]: byte 4*r + j holds row r, k = 32*g + 4*e + j */
    const uint32_t T = N / 32U, G = K / 32U;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t g = 0; g < G; ++g) {
            for (uint32_t e = 0; e < 8U; ++e) {
                uint8_t *dst = cv_out + ((((size_t)t * G + g) * 8U + e) * 128U);
                for (uint32_t r = 0; r < 32U; ++r) {
                    const uint8_t *src = codes + (size_t)(t * 32U + r) * K + g * 32U + e * 4U;
                    for (uint32_t j = 0; j < 4U; ++j) dst[r * 4U + j] = src[j];
                }
            }
        }
    }
}

static void build_synthetic_tiles(uint32_t fmt, uint32_t N, uint32_t K,
                                  uint8_t **out_tiles, size_t *out_bytes, uint32_t *out_tile_bytes,
                                  float *out_w_f32) {
    const uint32_t T = N / 32U, G = K / 32U;
    const uint32_t sbk = (fmt == HEX2_W4G32_Q4_K || fmt == HEX2_W6G16_Q6_K) ? 256U : 64U;
    const uint32_t sbb = (fmt == HEX2_W4G32_Q4_0) ? 1152U
                       : (fmt == HEX2_W4G32_Q4_1) ? 1280U
                       : (fmt == HEX2_W4G32_Q4_K) ? 4736U
                       : (fmt == HEX2_W6G16_Q6_K) ? 6784U : 2176U;
    const uint32_t S = K / sbk;
    const uint32_t tb = S * sbb;
    uint8_t *tiles = (uint8_t *)calloc((size_t)T * tb, 1);
    uint8_t *codes = (uint8_t *)malloc((size_t)N * K);
    uint8_t *cv    = (uint8_t *)malloc((size_t)T * G * 8U * 128U);

    if (fmt == HEX2_W4G32_Q4_0 || fmt == HEX2_W4G32_Q4_1) {
        uint16_t *d_arr = (uint16_t *)malloc((size_t)N * G * 2U);
        uint16_t *m_arr = (uint16_t *)malloc((size_t)N * G * 2U);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t g = 0; g < G; ++g) {
                float d = 0.02f + 0.06f * fabsf(frand());
                float m = (fmt == HEX2_W4G32_Q4_1) ? (0.1f * frand()) : 0.0f;
                uint16_t dh = hex2_ref_f32_to_f16(d);
                uint16_t mh = hex2_ref_f32_to_f16(m);
                d_arr[r * G + g] = dh;
                m_arr[r * G + g] = mh;
                float df = hex2_ref_f16_to_f32(dh);
                float mf = hex2_ref_f16_to_f32(mh);
                for (uint32_t i = 0; i < 32U; ++i) {
                    uint8_t q = (uint8_t)((g_rng = g_rng * 1664525U + 1013904223U) >> 28);
                    codes[(size_t)r * K + g * 32U + i] = q;
                    out_w_f32[(size_t)r * K + g * 32U + i] =
                        (fmt == HEX2_W4G32_Q4_0) ? (df * (float)((int)q - 8)) : (df * (float)q + mf);
                }
            }
        }
        pack_code_vectors(codes, N, K, cv);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < S; ++s) {
                uint8_t *sb = tiles + (size_t)t * tb + (size_t)s * sbb;
                for (uint32_t g = 0; g < 2U; ++g) {
                    const uint8_t *cg = cv + (((size_t)t * G + (s * 2U + g)) * 8U * 128U);
                    for (uint32_t c = 0; c < 4U; ++c) {
                        for (uint32_t b = 0; b < 128U; ++b) {
                            sb[g * 512U + c * 128U + b] = (uint8_t)(cg[(2U * c) * 128U + b] | (cg[(2U * c + 1U) * 128U + b] << 4));
                        }
                    }
                    for (uint32_t r = 0; r < 32U; ++r) {
                        uint16_t dh = d_arr[(t * 32U + r) * G + s * 2U + g];
                        memcpy(sb + 1024U + (g * 32U + r) * 2U, &dh, 2);
                        if (fmt == HEX2_W4G32_Q4_1) {
                            uint16_t mh = m_arr[(t * 32U + r) * G + s * 2U + g];
                            memcpy(sb + 1152U + (g * 32U + r) * 2U, &mh, 2);
                        }
                    }
                }
            }
        }
        free(d_arr); free(m_arr);
    } else if (fmt == HEX2_W4G32_Q4_K) {
        uint16_t *d_arr = (uint16_t *)malloc((size_t)N * S * 2U);
        uint16_t *dm_arr = (uint16_t *)malloc((size_t)N * S * 2U);
        uint8_t  *sc_arr = (uint8_t *)malloc((size_t)N * G);
        uint8_t  *mn_arr = (uint8_t *)malloc((size_t)N * G);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t s = 0; s < S; ++s) {
                uint16_t dh  = hex2_ref_f32_to_f16(0.005f + 0.01f * fabsf(frand()));
                uint16_t dmh = hex2_ref_f32_to_f16(0.003f + 0.008f * fabsf(frand()));
                d_arr[r * S + s] = dh;
                dm_arr[r * S + s] = dmh;
                float df = hex2_ref_f16_to_f32(dh), dmf = hex2_ref_f16_to_f32(dmh);
                for (uint32_t g = 0; g < 8U; ++g) {
                    uint8_t sc = (uint8_t)(((g_rng = g_rng * 1664525U + 1013904223U) >> 26) & 63U);
                    uint8_t mn = (uint8_t)(((g_rng = g_rng * 1664525U + 1013904223U) >> 26) & 63U);
                    sc_arr[r * G + s * 8U + g] = sc;
                    mn_arr[r * G + s * 8U + g] = mn;
                    for (uint32_t i = 0; i < 32U; ++i) {
                        uint8_t q = (uint8_t)((g_rng = g_rng * 1664525U + 1013904223U) >> 28);
                        codes[(size_t)r * K + (s * 8U + g) * 32U + i] = q;
                        out_w_f32[(size_t)r * K + (s * 8U + g) * 32U + i] =
                            df * (float)sc * (float)q - dmf * (float)mn;
                    }
                }
            }
        }
        pack_code_vectors(codes, N, K, cv);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < S; ++s) {
                uint8_t *sb = tiles + (size_t)t * tb + (size_t)s * sbb;
                for (uint32_t g = 0; g < 8U; ++g) {
                    const uint8_t *cg = cv + (((size_t)t * G + (s * 8U + g)) * 8U * 128U);
                    for (uint32_t c = 0; c < 4U; ++c) {
                        for (uint32_t b = 0; b < 128U; ++b) {
                            sb[g * 512U + c * 128U + b] = (uint8_t)(cg[(2U * c) * 128U + b] | (cg[(2U * c + 1U) * 128U + b] << 4));
                        }
                    }
                    for (uint32_t r = 0; r < 32U; ++r) {
                        sb[4224U + g * 32U + r] = sc_arr[(t * 32U + r) * G + s * 8U + g];
                        sb[4480U + g * 32U + r] = mn_arr[(t * 32U + r) * G + s * 8U + g];
                    }
                }
                for (uint32_t r = 0; r < 32U; ++r) {
                    uint16_t dh = d_arr[(t * 32U + r) * S + s];
                    uint16_t dmh = dm_arr[(t * 32U + r) * S + s];
                    memcpy(sb + 4096U + r * 2U, &dh, 2);
                    memcpy(sb + 4160U + r * 2U, &dmh, 2);
                }
            }
        }
        free(d_arr); free(dm_arr); free(sc_arr); free(mn_arr);
    } else if (fmt == HEX2_W6G16_Q6_K) {
        uint16_t *d_arr = (uint16_t *)malloc((size_t)N * S * 2U);
        int8_t   *sc_arr = (int8_t *)malloc((size_t)N * S * 16U);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t s = 0; s < S; ++s) {
                uint16_t dh = hex2_ref_f32_to_f16(0.002f + 0.005f * fabsf(frand()));
                d_arr[r * S + s] = dh;
                float df = hex2_ref_f16_to_f32(dh);
                for (uint32_t sg = 0; sg < 16U; ++sg) {
                    int8_t sc = (int8_t)((int)(((g_rng = g_rng * 1664525U + 1013904223U) >> 25) & 127U) - 64);
                    sc_arr[(r * S + s) * 16U + sg] = sc;
                    for (uint32_t i = 0; i < 16U; ++i) {
                        uint8_t q = (uint8_t)(((g_rng = g_rng * 1664525U + 1013904223U) >> 26) & 63U);
                        codes[(size_t)r * K + s * 256U + sg * 16U + i] = q;
                        out_w_f32[(size_t)r * K + s * 256U + sg * 16U + i] = df * (float)sc * (float)((int)q - 32);
                    }
                }
            }
        }
        pack_code_vectors(codes, N, K, cv);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < S; ++s) {
                uint8_t *sb = tiles + (size_t)t * tb + (size_t)s * sbb;
                for (uint32_t g = 0; g < 8U; ++g) {
                    const uint8_t *cg = cv + (((size_t)t * G + (s * 8U + g)) * 8U * 128U);
                    uint8_t *grp = sb + g * 768U;
                    for (uint32_t c = 0; c < 4U; ++c) {
                        for (uint32_t b = 0; b < 128U; ++b) {
                            uint8_t lo0 = cg[(2U * c) * 128U + b] & 0x0FU;
                            uint8_t lo1 = cg[(2U * c + 1U) * 128U + b] & 0x0FU;
                            grp[c * 128U + b] = (uint8_t)(lo0 | (lo1 << 4));
                        }
                    }
                    for (uint32_t h = 0; h < 2U; ++h) {
                        for (uint32_t b = 0; b < 128U; ++b) {
                            uint8_t h0 = (cg[(h * 4U + 0U) * 128U + b] >> 4) & 3U;
                            uint8_t h1 = (cg[(h * 4U + 1U) * 128U + b] >> 4) & 3U;
                            uint8_t h2 = (cg[(h * 4U + 2U) * 128U + b] >> 4) & 3U;
                            uint8_t h3 = (cg[(h * 4U + 3U) * 128U + b] >> 4) & 3U;
                            grp[(4U + h) * 128U + b] = (uint8_t)(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
                        }
                    }
                }
                for (uint32_t r = 0; r < 32U; ++r) {
                    uint16_t dh = d_arr[(t * 32U + r) * S + s];
                    memcpy(sb + 6144U + r * 2U, &dh, 2);
                    for (uint32_t sg = 0; sg < 16U; ++sg) {
                        sb[6272U + sg * 32U + r] = (uint8_t)sc_arr[((t * 32U + r) * S + s) * 16U + sg];
                    }
                }
            }
        }
        free(d_arr); free(sc_arr);
    } else { /* Q8_0 */
        uint16_t *d_arr = (uint16_t *)malloc((size_t)N * G * 2U);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t g = 0; g < G; ++g) {
                uint16_t dh = hex2_ref_f32_to_f16(0.004f + 0.01f * fabsf(frand()));
                d_arr[r * G + g] = dh;
                float df = hex2_ref_f16_to_f32(dh);
                for (uint32_t i = 0; i < 32U; ++i) {
                    int q = (int)(((g_rng = g_rng * 1664525U + 1013904223U) >> 24) & 255U) - 128;
                    if (q == -128) q = -127;
                    codes[(size_t)r * K + g * 32U + i] = (uint8_t)(q + 128);
                    out_w_f32[(size_t)r * K + g * 32U + i] = df * (float)q;
                }
            }
        }
        pack_code_vectors(codes, N, K, cv);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < S; ++s) {
                uint8_t *sb = tiles + (size_t)t * tb + (size_t)s * sbb;
                memcpy(sb, cv + (((size_t)t * G + s * 2U) * 8U * 128U), 2048U);
                for (uint32_t g = 0; g < 2U; ++g) {
                    for (uint32_t r = 0; r < 32U; ++r) {
                        uint16_t dh = d_arr[(t * 32U + r) * G + s * 2U + g];
                        memcpy(sb + 2048U + (g * 32U + r) * 2U, &dh, 2);
                    }
                }
            }
        }
        free(d_arr);
    }

    free(codes);
    free(cv);
    *out_tiles = tiles;
    *out_bytes = (size_t)T * tb;
    *out_tile_bytes = tb;
}

/* ---------------------------------------------------------------- unit tests */

static int test_rmsnorm_unit(void) {
    const uint32_t K = 512, M = 8;
    float sram[1024];
    float x[M * K], ref[M * K], got[M * K];
    for (uint32_t i = 0; i < K; ++i) {
        sram[i]       = 0.5f + 0.5f * fabsf(frand()); /* gamma */
        sram[512 + i] = 0.2f * frand();               /* beta */
    }
    for (uint32_t i = 0; i < M * K; ++i) x[i] = frand() * 2.0f;

    /* 1. RMSNorm inplace */
    hex2_header_t hdr = { .n_layers = 1, .dim = K, .ffn_dim = K, .n_heads = 4, .n_kv_heads = 2,
                          .head_dim = 128, .max_seq = 16, .rms_eps = 1e-5f, .rope_dim = 128 };
    hex2_vm_inst_t insts[2] = {
        { .op = HEX2_OP_RMSNORM, .flags = HEX2_NORM_INPLACE, .k = K, .aux0 = 0 },
        { .op = HEX2_OP_HALT },
    };
    hex2_vk_ctx_t *ctx = NULL;
    if (hex2_vk_init(&ctx, &hdr, insts, 2, (const uint8_t *)sram, sizeof(sram), -1, 0, 0, 16, HEX2_VK_KV_Q8_0) != 0) return -1;
    if (hex2_vk_step(ctx, x, got, 0, M) != 0) { hex2_vk_free(ctx); return -1; }
    hex2_vk_free(ctx);

    for (uint32_t m = 0; m < M; ++m) {
        double ss = 0.0;
        for (uint32_t i = 0; i < K; ++i) ss += (double)x[m * K + i] * x[m * K + i];
        float inv = 1.0f / sqrtf((float)(ss / K) + hdr.rms_eps);
        for (uint32_t i = 0; i < K; ++i) ref[m * K + i] = x[m * K + i] * inv * sram[i];
    }
    double c1, e1;
    compare_vec(ref, got, M * K, &c1, &e1);
    printf("  [UNIT] rmsnorm (M=%u, K=%u):     cos=%.7f max_err=%.2e %s\n",
           M, K, c1, e1, (c1 >= 0.99999 && e1 < 1e-4) ? "PASS" : "FAIL");
    if (c1 < 0.99999) return -1;

    /* 2. LayerNorm inplace */
    insts[0].flags = HEX2_NORM_INPLACE | HEX2_NORM_LAYERNORM;
    insts[0].aux1  = 512 * 4;
    if (hex2_vk_init(&ctx, &hdr, insts, 2, (const uint8_t *)sram, sizeof(sram), -1, 0, 0, 16, HEX2_VK_KV_Q8_0) != 0) return -1;
    if (hex2_vk_step(ctx, x, got, 0, M) != 0) { hex2_vk_free(ctx); return -1; }
    hex2_vk_free(ctx);

    for (uint32_t m = 0; m < M; ++m) {
        double mean = 0.0, var = 0.0;
        for (uint32_t i = 0; i < K; ++i) mean += x[m * K + i];
        mean /= K;
        for (uint32_t i = 0; i < K; ++i) { double d = x[m * K + i] - mean; var += d * d; }
        float inv = 1.0f / sqrtf((float)(var / K) + hdr.rms_eps);
        for (uint32_t i = 0; i < K; ++i) ref[m * K + i] = (x[m * K + i] - (float)mean) * inv * sram[i] + sram[512 + i];
    }
    compare_vec(ref, got, M * K, &c1, &e1);
    printf("  [UNIT] layernorm (M=%u, K=%u):   cos=%.7f max_err=%.2e %s\n",
           M, K, c1, e1, (c1 >= 0.99999 && e1 < 1e-4) ? "PASS" : "FAIL");
    return (c1 >= 0.99999) ? 0 : -1;
}

static int test_matmul_unit(uint32_t fmt, const char *name, int test_flags) {
    const uint32_t N = 256, K = 512;
    uint8_t *tiles = NULL;
    size_t tiles_bytes = 0;
    uint32_t tb = 0;
    float *w_f32 = (float *)malloc((size_t)N * K * sizeof(float));
    build_synthetic_tiles(fmt, N, K, &tiles, &tiles_bytes, &tb, w_f32);
    int fd = write_temp_file(tiles, tiles_bytes);
    free(tiles);
    if (fd < 0) { free(w_f32); return -1; }

    float bias[N];
    for (uint32_t i = 0; i < N; ++i) bias[i] = 0.25f * frand();

    hex2_header_t hdr = { .n_layers = 1, .dim = K, .ffn_dim = K, .n_heads = 4, .n_kv_heads = 2,
                          .head_dim = 128, .max_seq = 16, .rms_eps = 1e-5f, .rope_dim = 128, .max_k = K };
    uint16_t flags = (uint16_t)(HEX2_SLOT_X | (HEX2_SLOT_OUT << 4));
    if (test_flags) flags |= HEX2_MM_ADD_TO_DST | HEX2_MM_BIAS | HEX2_MM_HALF_RES;
    hex2_vm_inst_t insts[2] = {
        { .op = HEX2_OP_MATMUL, .fmt = (uint16_t)fmt, .flags = flags, .n = N, .k = K,
          .w_off = 0, .tile_bytes = tb, .aux0 = 0 },
        { .op = HEX2_OP_HALT },
    };

    hex2_vk_ctx_t *ctx = NULL;
    if (hex2_vk_init(&ctx, &hdr, insts, 2, (const uint8_t *)bias, sizeof(bias),
                     fd, 0, tiles_bytes, 64, HEX2_VK_KV_Q8_0) != 0) {
        close(fd); free(w_f32); return -1;
    }

    const uint32_t ms[7] = { 1U, 8U, 17U, 19U, 32U, 63U, 64U };
    const int n_ms = test_flags ? 3 : 7;
    int ok = 1;
    for (int mi = 0; mi < n_ms; ++mi) {
        const uint32_t M = ms[mi];
        float *x   = (float *)malloc((size_t)M * K * sizeof(float));
        float *pre = (float *)malloc((size_t)M * N * sizeof(float));
        float *ref = (float *)malloc((size_t)M * N * sizeof(float));
        float *got = (float *)malloc((size_t)M * N * sizeof(float));
        float *dum = (float *)malloc((size_t)M * K * sizeof(float));
        for (size_t i = 0; i < (size_t)M * K; ++i) x[i] = frand();
        for (size_t i = 0; i < (size_t)M * N; ++i) pre[i] = test_flags ? frand() : 0.0f;

        hex2_vk_write_slot(ctx, HEX2_SLOT_OUT, pre, M * N);
        if (hex2_vk_step(ctx, x, dum, 0, M) != 0) ok = 0;
        hex2_vk_read_slot(ctx, HEX2_SLOT_OUT, got, M * N);

        int nans = 0;
        for (size_t i = 0; i < (size_t)M * N; ++i)
            if (isnan(got[i]) || isinf(got[i])) nans++;

        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t r = 0; r < N; ++r) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k) s += (double)w_f32[(size_t)r * K + k] * x[(size_t)m * K + k];
                float y = (float)s;
                if (test_flags) y = (y + bias[r]) * 0.5f + pre[(size_t)m * N + r];
                ref[(size_t)m * N + r] = y;
            }
        }
        double cs, mx;
        compare_vec(ref, got, (size_t)M * N, &cs, &mx);
        printf("  [UNIT] matmul_%-4s M=%2u%s: cos=%.6f max_err=%.2e nan=%d %s\n",
               name, M, test_flags ? " (ADD+BIAS+HALF)" : "                ",
               cs, mx, nans, (cs >= 0.9999 && nans == 0) ? "PASS" : "FAIL");
        if (cs < 0.9999 || nans != 0) ok = 0;
        free(x); free(pre); free(ref); free(got); free(dum);
    }

    hex2_vk_free(ctx);
    close(fd);
    free(w_f32);
    return ok ? 0 : -1;
}

/* Reuse the outlier fixture so even 256-element superblocks span multiple
 * reduction iterations. Compare every token, including partially filled tiles. */
static int check_matmul_parity(hex2_vk_ctx_t *ctx, const char *name, uint32_t N, uint32_t K,
                               const float *x, float *dum, float *single, float *batch) {
    static const uint32_t sizes[] = { 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64 };
    for (uint32_t m = 0; m < 64; ++m) {
        if (hex2_vk_step(ctx, x + m * K, dum, 0, 1) != 0 ||
            hex2_vk_read_slot(ctx, HEX2_SLOT_OUT, single + m * N, N) != 0) return -1;
    }
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        const uint32_t M = sizes[i];
        /* A skipped tail store must not inherit a correct value from a prior dispatch. */
        memset(batch, 0xff, M * N * sizeof(float));
        if (hex2_vk_write_slot(ctx, HEX2_SLOT_OUT, batch, M * N) != 0 ||
            hex2_vk_step(ctx, x, dum, 0, M) != 0 ||
            hex2_vk_read_slot(ctx, HEX2_SLOT_OUT, batch, M * N) != 0) return -1;
        for (uint32_t j = 0; j < M * N; ++j) {
            if (memcmp(&single[j], &batch[j], sizeof(float)) != 0) {
                fprintf(stderr, "matmul_%s K=%u M=%u token=%u output=%u decode=%a batch=%a\n",
                        name, K, M, j / N, j % N, single[j], batch[j]);
                return -1;
            }
        }
    }
    return 0;
}

static int test_matmul_outlier_unit(uint32_t fmt, const char *name, uint32_t K) {
    const uint32_t N = 64, M = 64;
    uint8_t *tiles = NULL;
    size_t tiles_bytes = 0;
    uint32_t tb = 0;
    float *w_f32 = (float *)malloc((size_t)N * K * sizeof(float));
    build_synthetic_tiles(fmt, N, K, &tiles, &tiles_bytes, &tb, w_f32);
    int fd = write_temp_file(tiles, tiles_bytes);
    free(tiles);
    if (fd < 0) { free(w_f32); return -1; }

    hex2_header_t hdr = { .n_layers = 1, .dim = K, .ffn_dim = K, .n_heads = 4, .n_kv_heads = 2,
                          .head_dim = 128, .max_seq = 64, .rms_eps = 1e-5f, .rope_dim = 128, .max_k = K };
    hex2_vm_inst_t insts[2] = {
        { .op = HEX2_OP_MATMUL, .fmt = (uint16_t)fmt,
          .flags = (uint16_t)(HEX2_SLOT_X | (HEX2_SLOT_OUT << 4)),
          .n = N, .k = K, .w_off = 0, .tile_bytes = tb, .aux0 = 0 },
        { .op = HEX2_OP_HALT },
    };

    hex2_vk_ctx_t *ctx = NULL;
    if (hex2_vk_init(&ctx, &hdr, insts, 2, NULL, 0, fd, 0, tiles_bytes, 64, HEX2_VK_KV_Q8_0) != 0) {
        close(fd); free(w_f32); return -1;
    }

    float *x   = (float *)malloc((size_t)M * K * sizeof(float));
    float *ref = (float *)malloc((size_t)M * N * sizeof(float));
    float *got = (float *)malloc((size_t)M * N * sizeof(float));
    float *dum = (float *)malloc((size_t)M * K * sizeof(float));
    /* Post-SiLU heavy-tailed outlier activations (amax = 200) to stress accumulation range & cancellation */
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            float v = frand();
            float s = (v > 0.0f) ? (v * 30.0f) : (v * 2.0f);
            if ((k & 255u) == (m & 255u)) s = ((k & 512u) ? 200.0f : -200.0f);
            x[(size_t)m * K + k] = s;
        }
    }

    int ok = (hex2_vk_step(ctx, x, dum, 0, M) == 0);
    hex2_vk_read_slot(ctx, HEX2_SLOT_OUT, got, M * N);
    int nans = 0;
    for (size_t i = 0; i < (size_t)M * N; ++i)
        if (isnan(got[i]) || isinf(got[i])) nans++;

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t r = 0; r < N; ++r) {
            double s = 0.0;
            for (uint32_t k = 0; k < K; ++k) s += (double)w_f32[(size_t)r * K + k] * x[(size_t)m * K + k];
            ref[(size_t)m * N + r] = (float)s;
        }
    }
    double cs, mx;
    compare_vec(ref, got, (size_t)M * N, &cs, &mx);
    printf("  [UNIT] matmul_%-4s M=64 K=%u (amax=200): cos=%.6f max_err=%.2e nan=%d %s\n",
           name, K, cs, mx, nans, (ok && cs >= 0.9999 && nans == 0) ? "PASS" : "FAIL");
    if (cs < 0.9999 || nans != 0) ok = 0;

    int parity = check_matmul_parity(ctx, name, N, K, x, dum, ref, got);
    printf("  [UNIT] matmul_%-4s bitwise decode parity: %s\n", name, parity == 0 ? "PASS" : "FAIL");
    if (parity != 0) ok = 0;

    free(x); free(ref); free(got); free(dum);
    hex2_vk_free(ctx);
    close(fd);
    free(w_f32);
    return ok ? 0 : -1;
}

static int test_swiglu_unit(void) {
    const uint32_t M = 4, N = 256;
    hex2_header_t hdr = { .n_layers = 1, .dim = N, .ffn_dim = 2 * N, .n_heads = 2, .n_kv_heads = 2,
                          .head_dim = 128, .max_seq = 16, .rms_eps = 1e-5f, .rope_dim = 128 };
    const uint32_t modes[4] = { HEX2_SWIGLU_SWIGLU, HEX2_SWIGLU_SILU, HEX2_SWIGLU_RELU, HEX2_SWIGLU_GLU };
    const char *names[4] = { "SWIGLU", "SILU", "RELU", "GLU" };

    float q[M * 2 * N], k[M * N], ref[M * N], got[M * N], dum[M * N];
    for (uint32_t i = 0; i < M * 2 * N; ++i) q[i] = frand() * 3.0f;
    for (uint32_t i = 0; i < M * N; ++i) k[i] = frand() * 2.0f;

    for (int mi = 0; mi < 4; ++mi) {
        hex2_vm_inst_t insts[2] = {
            { .op = HEX2_OP_SWIGLU, .flags = (uint16_t)modes[mi], .n = N, .k = N },
            { .op = HEX2_OP_HALT },
        };
        hex2_vk_ctx_t *ctx = NULL;
        if (hex2_vk_init(&ctx, &hdr, insts, 2, NULL, 0, -1, 0, 0, 16, HEX2_VK_KV_Q8_0) != 0) return -1;
        hex2_vk_write_slot(ctx, HEX2_SLOT_Q, q, (modes[mi] == HEX2_SWIGLU_GLU) ? (M * 2 * N) : (M * N));
        hex2_vk_write_slot(ctx, HEX2_SLOT_K, k, M * N);
        if (hex2_vk_step(ctx, dum, dum, 0, M) != 0) { hex2_vk_free(ctx); return -1; }
        uint32_t dst_slot = (modes[mi] == HEX2_SWIGLU_SILU) ? HEX2_SLOT_Q : HEX2_SLOT_XNORM;
        hex2_vk_read_slot(ctx, dst_slot, got, M * N);
        hex2_vk_free(ctx);

        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t j = 0; j < N; ++j) {
                uint32_t idx = r * N + j;
                float qv = q[idx], kv = k[idx];
                if (modes[mi] == HEX2_SWIGLU_SWIGLU) ref[idx] = (qv / (1.0f + expf(-qv))) * kv;
                else if (modes[mi] == HEX2_SWIGLU_SILU) ref[idx] = qv / (1.0f + expf(-qv));
                else if (modes[mi] == HEX2_SWIGLU_RELU) ref[idx] = qv > 0.0f ? qv : 0.0f;
                else {
                    float a = q[r * 2 * N + j], b = q[r * 2 * N + N + j];
                    ref[idx] = a / (1.0f + expf(-b));
                }
            }
        }
        double cs, mx;
        compare_vec(ref, got, M * N, &cs, &mx);
        printf("  [UNIT] swiglu %-6s (M=%u,N=%u): cos=%.7f max_err=%.2e %s\n",
               names[mi], M, N, cs, mx, (cs >= 0.99999 && mx < 1e-4) ? "PASS" : "FAIL");
        if (cs < 0.99999) return -1;
    }
    return 0;
}

static void ref_head_rmsnorm(float *x, uint32_t hd, const float *g, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < hd; ++i) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / hd) + eps);
    for (uint32_t i = 0; i < hd; ++i) x[i] = x[i] * inv * g[i];
}

static void ref_rope(float *x, uint32_t rope_dim, uint32_t pos, const float *inv_freq, int neox) {
    const uint32_t half = rope_dim / 2U;
    for (uint32_t i = 0; i < half; ++i) {
        float ang = (float)pos * inv_freq[i];
        float c = cosf(ang), s = sinf(ang);
        uint32_t a = neox ? i : (2U * i);
        uint32_t b = neox ? (i + half) : (2U * i + 1U);
        float xa = x[a], xb = x[b];
        x[a] = xa * c - xb * s;
        x[b] = xb * c + xa * s;
    }
}

static int test_attention_case(const char *label, uint16_t att_flags, uint32_t kv_type,
                               uint32_t sliding_window, int gated) {
    const uint32_t n_heads = 8, n_kv = 2, hd = 128, rope_dim = 128;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    const uint32_t T = 8; /* test across 8 positions */

    /* SEG_SRAM layout: [0..127] q_norm, [128..255] k_norm, [256..319] rope_freq */
    float sram[512];
    for (uint32_t i = 0; i < hd; ++i) {
        sram[i]      = 0.7f + 0.4f * fabsf(frand());
        sram[hd + i] = 0.7f + 0.4f * fabsf(frand());
    }
    for (uint32_t i = 0; i < rope_dim / 2U; ++i) {
        sram[256 + i] = powf(10000.0f, -2.0f * (float)i / (float)rope_dim);
    }

    hex2_header_t hdr = {
        .n_layers = 1, .dim = q_dim, .ffn_dim = q_dim, .n_heads = n_heads, .n_kv_heads = n_kv,
        .head_dim = hd, .max_seq = 32, .rms_eps = 1e-5f, .rope_dim = rope_dim,
        .sram_rope_freq_off = 256U * 4U,
    };
    hex2_vm_inst_t insts[2] = {
        { .op = HEX2_OP_ATTENTION, .layer = 0, .flags = att_flags, .n = q_dim, .k = kv_dim,
          .aux0 = 0U, .aux1 = hd * 4U },
        { .op = HEX2_OP_HALT },
    };
    hex2_vk_ext_cfg_t ext = {0};
    ext.sliding_window[0] = sliding_window;
    ext.attn_gated[0]     = (uint8_t)(gated ? 1 : 0);

    hex2_vk_ctx_t *ctx = NULL;
    if (hex2_vk_init_ext(&ctx, &hdr, insts, 2, (const uint8_t *)sram, sizeof(sram),
                         -1, 0, 0, 32, kv_type, &ext) != 0) return -1;

    float *Q = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *K = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    float *V = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    float *G = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *got = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *ref = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *dum = (float *)calloc((size_t)T * q_dim, sizeof(float));
    for (size_t i = 0; i < (size_t)T * q_dim; ++i) { Q[i] = frand(); G[i] = frand() * 2.0f; }
    for (size_t i = 0; i < (size_t)T * kv_dim; ++i) { K[i] = frand(); V[i] = frand(); }

    /* Run 4 tokens prefill (M=4, pos=0) then 4 tokens decode (M=1, pos=4..7) to test both paths! */
    hex2_vk_write_slot(ctx, HEX2_SLOT_Q, Q, 4 * q_dim);
    hex2_vk_write_slot(ctx, HEX2_SLOT_K, K, 4 * kv_dim);
    hex2_vk_write_slot(ctx, HEX2_SLOT_V, V, 4 * kv_dim);
    if (gated) hex2_vk_set_attn_gate(ctx, G, 4 * q_dim);
    if (hex2_vk_step(ctx, dum, dum, 0, 4) != 0) { hex2_vk_free(ctx); return -1; }
    hex2_vk_read_slot(ctx, HEX2_SLOT_OUT, got, 4 * q_dim);

    for (uint32_t t = 4; t < T; ++t) {
        hex2_vk_write_slot(ctx, HEX2_SLOT_Q, Q + t * q_dim, q_dim);
        hex2_vk_write_slot(ctx, HEX2_SLOT_K, K + t * kv_dim, kv_dim);
        hex2_vk_write_slot(ctx, HEX2_SLOT_V, V + t * kv_dim, kv_dim);
        if (gated) hex2_vk_set_attn_gate(ctx, G + t * q_dim, q_dim);
        if (hex2_vk_step(ctx, dum, dum, t, 1) != 0) { hex2_vk_free(ctx); return -1; }
        hex2_vk_read_slot(ctx, HEX2_SLOT_OUT, got + t * q_dim, q_dim);
    }
    hex2_vk_free(ctx);

    /* Exact FP32 CPU reference */
    float *Qr = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *Kr = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    memcpy(Qr, Q, (size_t)T * q_dim * sizeof(float));
    memcpy(Kr, K, (size_t)T * kv_dim * sizeof(float));
    const int neox    = (att_flags & HEX2_ATT_NEOX) != 0;
    const int qk_norm = (att_flags & HEX2_ATT_QK_NORM) != 0;
    const int no_rope = (att_flags & HEX2_ATT_NO_ROPE) != 0;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *qh = Qr + t * q_dim + h * hd;
            if (qk_norm) ref_head_rmsnorm(qh, hd, sram, hdr.rms_eps);
            if (!no_rope) ref_rope(qh, rope_dim, t, sram + 256, neox);
        }
        for (uint32_t kh = 0; kh < n_kv; ++kh) {
            float *khp = Kr + t * kv_dim + kh * hd;
            if (qk_norm) ref_head_rmsnorm(khp, hd, sram + hd, hdr.rms_eps);
            if (!no_rope) ref_rope(khp, rope_dim, t, sram + 256, neox);
        }
    }
    const float sc = 1.0f / sqrtf((float)hd);
    const uint32_t rep = n_heads / n_kv;
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t t_end = t + 1U;
        const uint32_t t_start = (sliding_window > 0U && t_end > sliding_window) ? (t_end - sliding_window) : 0U;
        for (uint32_t h = 0; h < n_heads; ++h) {
            const uint32_t kh = h / rep;
            const float *qh = Qr + t * q_dim + h * hd;
            float scores[32], mx = -1e30f;
            for (uint32_t s = t_start; s < t_end; ++s) {
                const float *khp = Kr + s * kv_dim + kh * hd;
                double d = 0.0;
                for (uint32_t i = 0; i < hd; ++i) d += (double)qh[i] * khp[i];
                scores[s] = (float)d * sc;
                if (scores[s] > mx) mx = scores[s];
            }
            float sum = 0.0f;
            for (uint32_t s = t_start; s < t_end; ++s) { scores[s] = expf(scores[s] - mx); sum += scores[s]; }
            float *oh = ref + t * q_dim + h * hd;
            memset(oh, 0, hd * sizeof(float));
            for (uint32_t s = t_start; s < t_end; ++s) {
                float w = scores[s] / sum;
                const float *vh = V + s * kv_dim + kh * hd;
                for (uint32_t i = 0; i < hd; ++i) oh[i] += w * vh[i];
            }
            if (gated) {
                const float *gh = G + t * q_dim + h * hd;
                for (uint32_t i = 0; i < hd; ++i) oh[i] *= 1.0f / (1.0f + expf(-gh[i]));
            }
        }
    }

    double cs, mx;
    compare_vec(ref, got, (size_t)T * q_dim, &cs, &mx);
    const double thresh = (kv_type == HEX2_VK_KV_Q4_0) ? 0.990 : 0.9999;
    printf("  [UNIT] attn %-26s: cos=%.6f max_err=%.2e %s\n",
           label, cs, mx, (cs >= thresh) ? "PASS" : "FAIL");

    free(Q); free(K); free(V); free(G); free(got); free(ref); free(dum); free(Qr); free(Kr);
    return (cs >= thresh) ? 0 : -1;
}

static int test_attention_swa_wrap_unit(void) {
    /* SWA ring wraparound with M=8 and pos0 + M > kv_rows (sw=4, max_seq=128 -> kv_rows=67 < 128),
     * plus hd=256 FP16 KV check to ensure sh_kv[16][128] has zero LDS OOB! */
    const uint32_t n_heads = 4, n_kv = 2, hd = 256, rope_dim = 256;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    const uint32_t sw = 4, max_seq = 128, T = 72; /* 64 prefill + 8 wraparound across kv_rows=67 */

    float sram[512];
    memset(sram, 0, sizeof(sram));
    for (uint32_t i = 0; i < rope_dim / 2U; ++i) {
        sram[i] = powf(10000.0f, -2.0f * (float)i / (float)rope_dim);
    }

    hex2_header_t hdr = {
        .n_layers = 1, .dim = q_dim, .ffn_dim = q_dim, .n_heads = n_heads, .n_kv_heads = n_kv,
        .head_dim = hd, .max_seq = max_seq, .rms_eps = 1e-5f, .rope_dim = rope_dim,
        .sram_rope_freq_off = 0U,
    };
    hex2_vm_inst_t insts[2] = {
        { .op = HEX2_OP_ATTENTION, .layer = 0, .flags = HEX2_ATT_NEOX | HEX2_ATT_SWA,
          .n = q_dim, .k = kv_dim, .aux0 = 0U, .aux1 = 0U },
        { .op = HEX2_OP_HALT },
    };
    hex2_vk_ext_cfg_t ext = {0};
    ext.sliding_window[0] = sw;

    hex2_vk_ctx_t *ctx = NULL;
    if (hex2_vk_init_ext(&ctx, &hdr, insts, 2, (const uint8_t *)sram, sizeof(sram),
                         -1, 0, 0, max_seq, HEX2_VK_KV_FP16, &ext) != 0) return -1;

    float *Q   = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *K   = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    float *V   = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    float *got = (float *)malloc((size_t)8 * q_dim * sizeof(float));
    float *ref = (float *)malloc((size_t)8 * q_dim * sizeof(float));
    float *dum = (float *)calloc((size_t)64 * q_dim, sizeof(float));
    for (size_t i = 0; i < (size_t)T * q_dim; ++i) Q[i] = frand();
    for (size_t i = 0; i < (size_t)T * kv_dim; ++i) { K[i] = frand(); V[i] = frand(); }

    /* Prefill pos=0..63 (M=64), then wrap around kv_rows=67 with M=8 at pos=64..71! */
    hex2_vk_write_slot(ctx, HEX2_SLOT_Q, Q, 64 * q_dim);
    hex2_vk_write_slot(ctx, HEX2_SLOT_K, K, 64 * kv_dim);
    hex2_vk_write_slot(ctx, HEX2_SLOT_V, V, 64 * kv_dim);
    if (hex2_vk_step(ctx, dum, dum, 0, 64) != 0) { hex2_vk_free(ctx); return -1; }

    hex2_vk_write_slot(ctx, HEX2_SLOT_Q, Q + (size_t)64 * q_dim, 8 * q_dim);
    hex2_vk_write_slot(ctx, HEX2_SLOT_K, K + (size_t)64 * kv_dim, 8 * kv_dim);
    hex2_vk_write_slot(ctx, HEX2_SLOT_V, V + (size_t)64 * kv_dim, 8 * kv_dim);
    if (hex2_vk_step(ctx, dum, dum, 64, 8) != 0) { hex2_vk_free(ctx); return -1; }
    hex2_vk_read_slot(ctx, HEX2_SLOT_OUT, got, 8 * q_dim);
    hex2_vk_free(ctx);

    float *Qr = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *Kr = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    memcpy(Qr, Q, (size_t)T * q_dim * sizeof(float));
    memcpy(Kr, K, (size_t)T * kv_dim * sizeof(float));
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < n_heads; ++h) ref_rope(Qr + (size_t)t * q_dim + h * hd, rope_dim, t, sram, 1);
        for (uint32_t h = 0; h < n_kv; ++h)    ref_rope(Kr + (size_t)t * kv_dim + h * hd, rope_dim, t, sram, 1);
    }

    const uint32_t rep = n_heads / n_kv;
    const float sc = 1.0f / sqrtf((float)hd);
    for (uint32_t m = 0; m < 8; ++m) {
        const uint32_t t = 64U + m;
        const uint32_t t_end = t + 1U;
        const uint32_t t_start = t_end - sw;
        for (uint32_t h = 0; h < n_heads; ++h) {
            const uint32_t kh = h / rep;
            const float *qh = Qr + (size_t)t * q_dim + h * hd;
            float scores[8], mx = -1e30f;
            for (uint32_t s = t_start; s < t_end; ++s) {
                const float *khp = Kr + (size_t)s * kv_dim + kh * hd;
                double d = 0.0;
                for (uint32_t i = 0; i < hd; ++i) d += (double)qh[i] * khp[i];
                scores[s - t_start] = (float)d * sc;
                if (scores[s - t_start] > mx) mx = scores[s - t_start];
            }
            float sum = 0.0f;
            for (uint32_t j = 0; j < sw; ++j) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
            float *oh = ref + (size_t)m * q_dim + h * hd;
            memset(oh, 0, hd * sizeof(float));
            for (uint32_t j = 0; j < sw; ++j) {
                float w = scores[j] / sum;
                const float *vh = V + (size_t)(t_start + j) * kv_dim + kh * hd;
                for (uint32_t i = 0; i < hd; ++i) oh[i] += w * vh[i];
            }
        }
    }

    double cs, mx;
    compare_vec(ref, got, (size_t)8 * q_dim, &cs, &mx);
    printf("  [UNIT] attn SWA wrap M=8 hd=256 FP16  : cos=%.6f max_err=%.2e %s\n",
           cs, mx, (cs >= 0.9999) ? "PASS" : "FAIL");
    free(Q); free(K); free(V); free(got); free(ref); free(dum); free(Qr); free(Kr);
    return (cs >= 0.9999) ? 0 : -1;
}

/* ---------------------------------------------------------------- real model runner */

static int run_model_bench(const char *path, uint32_t max_seq, uint32_t kv_type, int verify_cpu) {
    struct stat st;
    if (stat(path, &st) != 0) {
        printf("\n[MODEL] Skipping %s (not found)\n", path);
        return 0;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return -1; }

    hex2_header_t hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) || hdr.magic != HEX2_MAGIC) {
        fprintf(stderr, "[MODEL] invalid .hex2 header in %s\n", path);
        close(fd);
        return -1;
    }

    hex2_vm_inst_t *insts = (hex2_vm_inst_t *)malloc((size_t)hdr.n_instructions * sizeof(hex2_vm_inst_t));
    uint8_t *sram = (uint8_t *)malloc((size_t)hdr.sram_bytes);
    if (!insts || !sram) { close(fd); return -1; }
    if (pread(fd, insts, (size_t)hdr.n_instructions * sizeof(hex2_vm_inst_t), (off_t)hdr.manifest_off)
            != (ssize_t)((size_t)hdr.n_instructions * sizeof(hex2_vm_inst_t)) ||
        pread(fd, sram, (size_t)hdr.sram_bytes, (off_t)hdr.sram_off) != (ssize_t)hdr.sram_bytes) {
        fprintf(stderr, "[MODEL] failed to read manifest/sram\n");
        free(insts); free(sram); close(fd);
        return -1;
    }

    const float temp_before = read_gpu_max_temp_c();
    printf("\n=== Real Model Test: %s ===\n", path);
    printf("  Config: %uL D=%u FFN=%u H=%u/%u hd=%u V=%u TILES=%.2f GiB | GPU temp before: %.1f C\n",
           hdr.n_layers, hdr.dim, hdr.ffn_dim, hdr.n_heads, hdr.n_kv_heads, hdr.head_dim,
           hdr.vocab_size, (double)hdr.tiles_bytes / (1024.0 * 1024.0 * 1024.0), temp_before);

    double t_load0 = now_sec();
    hex2_vk_ctx_t *vk = NULL;
    if (hex2_vk_init(&vk, &hdr, insts, hdr.n_instructions, sram, (size_t)hdr.sram_bytes,
                     fd, hdr.tiles_off, hdr.tiles_bytes, max_seq, kv_type) != 0) {
        fprintf(stderr, "[MODEL] hex2_vk_init failed\n");
        free(insts); free(sram); close(fd);
        return -1;
    }
    double load_s = now_sec() - t_load0;

    hex2_vk_info_t info;
    hex2_vk_get_info(vk, &info);
    printf("  Loaded in %.2f s | %s | sg=%u | %u weight chunks (%.2f GiB) | %u KV chunks (%.1f MiB)\n",
           load_s, info.device_name, info.subgroup_size,
           info.n_weight_chunks, (double)info.total_weight_bytes / (1024.0 * 1024.0 * 1024.0),
           info.n_kv_chunks, (double)info.total_kv_bytes / (1024.0 * 1024.0));

    /* Load CPU reference for embeddings + LM head + accuracy verification */
    hex2_ref_vm_t *ref = hex2_ref_vm_open(path, max_seq, HEX2_KV_Q8_0);
    if (!ref) {
        fprintf(stderr, "[MODEL] hex2_ref_vm_open failed\n");
        hex2_vk_free(vk); free(insts); free(sram); close(fd);
        return -1;
    }

    const int32_t tok0 = (hdr.bos_id >= 0) ? hdr.bos_id : 1;
    const uint32_t max_m = 64U;
    float *x_in    = (float *)malloc((size_t)max_m * hdr.dim * sizeof(float));
    float *gpu_out = (float *)malloc((size_t)max_m * hdr.dim * sizeof(float));
    float *cpu_out = (float *)malloc((size_t)max_m * hdr.dim * sizeof(float));

    for (uint32_t m = 0; m < max_m; ++m) {
        int32_t tid = (m == 0) ? tok0 : (int32_t)((tok0 + 17 + (int32_t)m * 13) % (int32_t)hdr.vocab_size);
        hex2_ref_vm_embed(ref, tid, m, x_in + (size_t)m * hdr.dim);
    }

    /* 1. Accuracy check against CPU reference (M=1, pos=0) */
    int acc_ok = 1;
    if (hex2_vk_step(vk, x_in, gpu_out, 0, 1) != 0) {
        fprintf(stderr, "[MODEL] hex2_vk_step(M=1) failed\n");
        acc_ok = 0;
    } else {
        int32_t gpu_top1 = hex2_ref_vm_lmhead(ref, gpu_out, NULL);
        if (verify_cpu) {
            hex2_ref_vm_step(ref, x_in, cpu_out, 1, 0);
            int32_t cpu_top1 = hex2_ref_vm_lmhead(ref, cpu_out, NULL);
            double cs = 0.0, mx = 0.0;
            compare_vec(cpu_out, gpu_out, hdr.dim, &cs, &mx);
            printf("  Accuracy (M=1, pos=0, tok=%d): hidden cos=%.6f max_err=%.3e | top1 GPU=%d CPU=%d (%s)\n",
                   tok0, cs, mx, gpu_top1, cpu_top1,
                   (cs >= 0.99 && gpu_top1 == cpu_top1) ? "EXACT MATCH" : (cs >= 0.99 ? "COS PASS" : "FAIL"));
            if (cs < 0.99) acc_ok = 0;

            /* Also verify M=8 multi-token causal prefill against CPU ref on small models (<1 GiB) */
            if (hdr.tiles_bytes < (1ULL << 30)) {
                hex2_vk_reset_kv(vk);
                hex2_ref_vm_reset_kv(ref);
                if (hex2_vk_step(vk, x_in, gpu_out, 0, 8) == 0 &&
                    hex2_ref_vm_step(ref, x_in, cpu_out, 8, 0) == 0) {
                    double cs8 = 0.0, mx8 = 0.0;
                    compare_vec(cpu_out, gpu_out, 8U * hdr.dim, &cs8, &mx8);
                    int32_t g8 = hex2_ref_vm_lmhead(ref, gpu_out + 7U * hdr.dim, NULL);
                    int32_t c8 = hex2_ref_vm_lmhead(ref, cpu_out + 7U * hdr.dim, NULL);
                    printf("  Accuracy (M=8, pos=0..7):      hidden cos=%.6f max_err=%.3e | last top1 GPU=%d CPU=%d (%s)\n",
                           cs8, mx8, g8, c8, (cs8 >= 0.99 && g8 == c8) ? "EXACT MATCH" : (cs8 >= 0.99 ? "COS PASS" : "FAIL"));
                    if (cs8 < 0.99) acc_ok = 0;
                }
            }
        } else {
            printf("  M=1 pos=0 tok=%d -> greedy top1=%d\n", tok0, gpu_top1);
        }
    }

    /* 2. Latency & bandwidth benchmarks: M=1 (decode), M=8 (verify), M=64 (prefill) */
    const uint32_t bench_ms[3]    = { 1U, 8U, 64U };
    const int      bench_iters[3] = { 10, 6, 3 };
    for (int bi = 0; bi < 3; ++bi) {
        const uint32_t M = bench_ms[bi];
        const int n_it   = bench_iters[bi];
        hex2_vk_reset_kv(vk);
        /* Warmup */
        if (hex2_vk_step(vk, x_in, gpu_out, 0, M) != 0) { acc_ok = 0; break; }

        double sum_wall = 0.0, sum_gpu = 0.0;
        uint32_t pos = M;
        for (int it = 0; it < n_it; ++it) {
            if (pos + M > max_seq) pos = 0;
            double t0 = now_sec();
            if (hex2_vk_step(vk, x_in, gpu_out, pos, M) != 0) { acc_ok = 0; break; }
            double wall_ms = (now_sec() - t0) * 1e3;
            hex2_vk_get_info(vk, &info);
            sum_wall += wall_ms;
            sum_gpu  += info.last_gpu_ms;
            pos += M;
        }
        const double avg_wall_ms = sum_wall / (double)n_it;
        const double avg_gpu_ms  = sum_gpu  / (double)n_it;
        const double tok_s       = (double)M / (avg_wall_ms * 1e-3);
        const double eff_gb_s    = ((double)info.total_weight_bytes / 1e9) / (avg_gpu_ms * 1e-3);
        printf("  Bench M=%2u (%2d iters): wall=%7.2f ms | gpu=%7.2f ms | %7.1f tok/s | eff_W_BW=%6.1f GB/s\n",
               M, n_it, avg_wall_ms, avg_gpu_ms, tok_s, eff_gb_s);
    }

    const float temp_after = read_gpu_max_temp_c();
    printf("  GPU temp after: %.1f C (limit <= 68.0 C) %s\n",
           temp_after, (temp_after <= 68.0f) ? "OK" : "OVER LIMIT!");

    free(x_in); free(gpu_out); free(cpu_out);
    hex2_ref_vm_close(ref);
    hex2_vk_free(vk);
    free(insts); free(sram);
    close(fd);
    return acc_ok ? 0 : -1;
}

int main(int argc, char **argv) {
    printf("=== HexEngine v2 Vulkan dp4acc Unit Tests ===\n");
    int fail = 0;
    if (test_rmsnorm_unit() != 0) fail++;
    if (test_matmul_unit(HEX2_W4G32_Q4_0, "q4_0", 0) != 0) fail++;
    if (test_matmul_unit(HEX2_W4G32_Q4_0, "q4_0", 1) != 0) fail++;
    if (test_matmul_unit(HEX2_W4G32_Q4_1, "q4_1", 0) != 0) fail++;
    if (test_matmul_unit(HEX2_W4G32_Q4_K, "q4_k", 0) != 0) fail++;
    if (test_matmul_unit(HEX2_W6G16_Q6_K, "q6_k", 0) != 0) fail++;
    if (test_matmul_unit(HEX2_W8G32_Q8_0, "q8_0", 0) != 0) fail++;
    /* Exercise both full and uneven groups of four superblocks. */
    for (uint32_t tail = 0; tail <= 1; ++tail) {
        const uint32_t k64 = 4096 - tail * 64, k256 = 4096 - tail * 256;
        if (test_matmul_outlier_unit(HEX2_W4G32_Q4_0, "q4_0", k64) != 0) fail++;
        if (test_matmul_outlier_unit(HEX2_W4G32_Q4_1, "q4_1", k64) != 0) fail++;
        if (test_matmul_outlier_unit(HEX2_W4G32_Q4_K, "q4_k", k256) != 0) fail++;
        if (test_matmul_outlier_unit(HEX2_W6G16_Q6_K, "q6_k", k256) != 0) fail++;
        if (test_matmul_outlier_unit(HEX2_W8G32_Q8_0, "q8_0", k64) != 0) fail++;
    }
    if (test_swiglu_unit() != 0) fail++;
    if (test_attention_case("Llama RoPE (Q8_0 KV)",     0, HEX2_VK_KV_Q8_0, 0, 0) != 0) fail++;
    if (test_attention_case("Llama RoPE (FP16 KV)",     0, HEX2_VK_KV_FP16, 0, 0) != 0) fail++;
    if (test_attention_case("Llama RoPE (Q4_0 KV)",     0, HEX2_VK_KV_Q4_0, 0, 0) != 0) fail++;
    if (test_attention_case("NeoX + QK-Norm (Q8_0 KV)", HEX2_ATT_NEOX | HEX2_ATT_QK_NORM, HEX2_VK_KV_Q8_0, 0, 0) != 0) fail++;
    if (test_attention_case("NoPE (FP16 KV)",           HEX2_ATT_NO_ROPE, HEX2_VK_KV_FP16, 0, 0) != 0) fail++;
    if (test_attention_case("SWA win=4 ring (FP16 KV)", HEX2_ATT_NEOX, HEX2_VK_KV_FP16, 4, 0) != 0) fail++;
    if (test_attention_case("Gated Attn (FP16 KV)",     HEX2_ATT_NEOX, HEX2_VK_KV_FP16, 0, 1) != 0) fail++;
    if (test_attention_swa_wrap_unit() != 0) fail++;

    if (fail) {
        fprintf(stderr, "\nUNIT TESTS FAILED (%d failures)\n", fail);
        return 1;
    }
    printf("All unit tests PASSED!\n");

    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            if (run_model_bench(argv[i], 512, HEX2_VK_KV_Q8_0, 1) != 0) fail++;
        }
    } else {
        const char *home = getenv("HOME");
        if (home) {
            char p1[512], p2[512];
            snprintf(p1, sizeof(p1), "%s/.cache/hexengine/v2_models/llama1b.hex2", home);
            snprintf(p2, sizeof(p2), "%s/.cache/hexengine/v2_models/qwen3_8b.hex2", home);
            if (run_model_bench(p1, 512, HEX2_VK_KV_Q8_0, 1) != 0) fail++;
            if (run_model_bench(p2, 512, HEX2_VK_KV_Q8_0, 1) != 0) fail++;
        }
    }

    return fail ? 1 : 0;
}
