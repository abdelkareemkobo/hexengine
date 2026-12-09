#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "hexrt.h"

#include <arm_neon.h>
#include <arm_sme.h>
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "dsp/hexrt_hmx_ring.h"

#include <sched.h>
#include <time.h>

static _Atomic int g_hexrt_power_mode = HEXRT_POWER_BURST;

int32_t hexrt_set_power_mode(hexrt_power_mode_t mode) {
    if ((int)mode < 0 || (int)mode >= HEXRT_POWER_MODE_COUNT) return -1;
    atomic_store_explicit(&g_hexrt_power_mode, (int)mode, memory_order_release);
    return 0;
}

hexrt_power_mode_t hexrt_get_power_mode(void) {
    return (hexrt_power_mode_t)atomic_load_explicit(&g_hexrt_power_mode, memory_order_acquire);
}

const char *hexrt_power_mode_name(hexrt_power_mode_t mode) {
    static const char *names[HEXRT_POWER_MODE_COUNT] = {
        "low_power_saver", "power_saver", "high_power_saver", "low_balanced",
        "balanced", "high_performance", "sustained_high_performance", "burst"
    };
    if ((int)mode < 0 || (int)mode >= HEXRT_POWER_MODE_COUNT) return "unknown";
    return names[(int)mode];
}

int32_t hexrt_parse_power_mode(const char *name, hexrt_power_mode_t *out) {
    if (!name || !out) return -1;
    for (int i = 0; i < HEXRT_POWER_MODE_COUNT; ++i) {
        if (strcmp(name, hexrt_power_mode_name((hexrt_power_mode_t)i)) == 0) {
            *out = (hexrt_power_mode_t)i;
            return 0;
        }
    }
    return -1;
}

static int cmp_arena_desc(const void *a, const void *b) {
    const hexrt_arena_item_t *ia = (const hexrt_arena_item_t *)a;
    const hexrt_arena_item_t *ib = (const hexrt_arena_item_t *)b;
    if (ia->size != ib->size) return (ib->size > ia->size) ? 1 : -1;
    return (ia->id > ib->id) - (ia->id < ib->id);
}

uint64_t hexrt_arena_plan_largest_first(hexrt_arena_item_t *items, size_t count, uint64_t align) {
    if (!items || count == 0) return 0;
    if (align < 64) align = 64;
    qsort(items, count, sizeof(*items), cmp_arena_desc);
    uint64_t off = 0;
    for (size_t i = 0; i < count; ++i) {
        off = (off + align - 1) & ~(align - 1);
        items[i].offset = off;
        off += items[i].size;
    }
    return (off + align - 1) & ~(align - 1);
}

void hexrt_fwht_b32_f32(float *data, size_t n) {
    if (!data || (n & 31U) != 0) return;
    const float inv_sqrt32 = 0.17677669529663688f; /* 1 / sqrt(32) */
    for (size_t base = 0; base < n; base += 32) {
        float *x = data + base;
        for (size_t len = 1; len < 32; len <<= 1) {
            for (size_t i = 0; i < 32; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    float a = x[i + j];
                    float b = x[i + j + len];
                    x[i + j] = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
        for (size_t i = 0; i < 32; ++i) x[i] *= inv_sqrt32;
    }
}

#ifndef HEXRT_CPU_ONLY
#include "fastrpc/remote.h"
#include "fastrpc/rpcmem.h"
#include "dsp_out/hexrt_dsp.h"
#endif

_Static_assert(sizeof(hexrt_nvfp4_block_t) == HEXRT_NVFP4_BLOCK_BYTES, "GGML NVFP4 ABI");

_Static_assert(sizeof(hexrt_vq2d32_f16_metadata_t) == HEXRT_VQ2D32_F16_METADATA_BYTES,
               "HT-VQ2D32-S64 metadata ABI");

int32_t hexrt_pack_hmx_vq2d32_f16(void *dst, const uint8_t *pair_codes, const uint8_t *scales,
                                 const hexrt_vq2d32_f16_metadata_t *metadata, uint32_t n, uint32_t k) {
    if (!dst || !pair_codes || !scales || !metadata || !n || !k || n % 32 ||
        k % HEXRT_VQ2D32_F16_GROUP_K ||
        (uint64_t)n * (k / 32U) / 32U * HEXRT_VQ2D32_F16_TILE_BYTES >
            UINT32_MAX - HEXRT_VQ2D32_F16_METADATA_BYTES) return -EINVAL;

    uint8_t *group = dst;
    for (uint32_t col = 0; col < n; col += 32) {
        for (uint32_t row = 0; row < k; row += HEXRT_VQ2D32_F16_GROUP_K, group += HEXRT_VQ2D32_F16_GROUP_BYTES) {
            uint8_t *signs = group + 2048;
            uint8_t *scale_codes = signs + 512;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint8_t *codes = pair_codes + (size_t)(col + lane) * (k / 2) + row / 2;
                const uint8_t *sc = scales + (size_t)(col + lane) * (k / 64) + row / 64;
                for (uint32_t block = 0; block < 4; ++block) {
                    if (sc[block] > 127) return -EINVAL;
                    scale_codes[block * 32 + lane] = sc[block];
                    uint32_t sign_bits = 0;
                    for (uint32_t vec = 0; vec < 4; ++vec) {
                        const uint8_t *pair = codes + block * 32 + vec * 8;
                        for (uint32_t p = 0; p < 4; ++p) {
                            const uint8_t lo = pair[p], hi = pair[p + 4];
                            if ((lo | hi) > 31) return -EINVAL;
                            // Even and odd vlut16 byte lanes widen separately.
                            group[(block * 4 + vec) * 128 + 2 * (32 * (p % 2) + lane) + p / 2] =
                                (lo & 15) | ((hi & 15) << 4);
                            sign_bits |= (uint32_t)(lo >> 4) << (31 - vec * 8 - p);
                            sign_bits |= (uint32_t)(hi >> 4) << (27 - vec * 8 - p);
                        }
                    }
                    memcpy(signs + block * 128 + lane * sizeof(sign_bits), &sign_bits, sizeof(sign_bits));
                }
            }
        }
    }
    memcpy(group, metadata, sizeof(*metadata));
    return 0;
}

static int32_t pack_q8_0_weights(void *dst, const void *src, uint32_t n, uint32_t k, bool common) {
    if (!dst || !src || !n || n % 64 || n >= (1U << 22) ||
        !k || k > HEXRT_Q8_0_MAX_K || k % 32) return -EINVAL;
    const size_t groups = k / 32, quants = (size_t)n * k, bytes = (size_t)n * groups * 34;
    const size_t dst_bytes = common ? quants + (size_t)n * 2 : bytes;
    const uintptr_t a = (uintptr_t)dst, b = (uintptr_t)src;
    if (a < b ? b - a < dst_bytes : a - b < bytes) return -EINVAL;
    const uint8_t *raw = src;
    uint8_t *tile = dst, *scales = tile + quants;
    for (uint32_t row = 0; row < n; row += 64) {
        float channel_scale[64] = {0};
        if (common) {
            for (uint32_t c = 0; c < 64; ++c) {
                float max_value = 0;
                const uint8_t *block = raw + (row + c) * groups * 34;
                for (size_t g = 0; g < groups; ++g, block += 34) {
                    _Float16 scale;
                    memcpy(&scale, block, 2);
                    if (!isfinite((float)scale)) return -EINVAL;
                    const int8x16_t lo = vld1q_s8((const int8_t *)block + 2);
                    const int8x16_t hi = vld1q_s8((const int8_t *)block + 18);
                    const int max_code = vmaxvq_s8(vmaxq_s8(lo, hi));
                    const int min_code = vminvq_s8(vminq_s8(lo, hi));
                    max_value = fmaxf(max_value, fabsf((float)scale) * (float)(max_code > -min_code ? max_code : -min_code));
                }
                const _Float16 scale = (_Float16)fminf(fmaxf(max_value / 127.0f, 0x1p-24f), 65504.0f);
                channel_scale[c] = (float)scale;
                memcpy(scales + c * 2, &scale, 2);
            }
            scales += 128;
        }
        for (size_t g = 0; g < groups; ++g, tile += 2048) {
            for (uint32_t c = 0; c < 64; ++c) {
                const uint8_t *block = raw + ((row + c) * groups + g) * 34;
                uint8_t *column = tile + (c / 32) * 1024 + (c % 32) * 4;
                if (common) {
                    _Float16 scale;
                    memcpy(&scale, block, 2);
                    const float ratio = (float)scale / channel_scale[c];
                    for (uint32_t i = 0; i < 32; ++i) {
                        const float q = (float)(int8_t)block[2 + i] * ratio;
                        column[(i / 4) * 128 + i % 4] = (uint8_t)(int8_t)fmaxf(-127, fminf(127, roundf(q)));
                    }
                } else {
                    memcpy(scales + c * 2, block, 2);
                    for (uint32_t i = 0; i < 8; ++i)
                        memcpy(column + i * 128, block + 2 + i * 4, 4);
                }
            }
            if (!common) scales += 128;
        }
    }
    return 0;
}

int32_t hexrt_pack_q8_0_weights(void *dst, const void *src, uint32_t n, uint32_t k) {
    return pack_q8_0_weights(dst, src, n, k, false);
}

int32_t hexrt_pack_q8_0_common_weights(void *dst, const void *src, uint32_t n, uint32_t k) {
    return pack_q8_0_weights(dst, src, n, k, true);
}

static inline bool ranges_overlap(const void *a, size_t ab, const void *b, size_t bb) {
    const uintptr_t ap = (uintptr_t)a, bp = (uintptr_t)b;
    return ap < bp ? bp - ap < ab : ap - bp < bb;
}

static void q8_common_codes(uint8_t *dst, const float *src, float scale) {
    const float32x4_t d = vdupq_n_f32(scale);
    const uint8x16_t bias = vdupq_n_u8(128);
    for (uint32_t i = 0; i < 32; i += 16) {
        const int16x8_t lo = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(src + i), d))),
                                        vqmovn_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(src + i + 4), d))));
        const int16x8_t hi = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(src + i + 8), d))),
                                        vqmovn_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(src + i + 12), d))));
        const int8x16_t q = vmaxq_s8(vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)), vdupq_n_s8(-127));
        vst1q_u8(dst + i, veorq_u8(vreinterpretq_u8_s8(q), bias));
    }
}

int32_t hexrt_pack_q8_0_activations(void *codes, float *scales, const void *src,
                                   uint32_t m, uint32_t k, uint32_t common) {
    if (!codes || !scales || !src || !m || m > HEXRT_Q8_0_MAX_M ||
        !k || k > HEXRT_Q8_0_MAX_K || k % 32 || common > 1 ||
        (common && (m < HEXRT_Q8_0_HMX_MIN_M || (uintptr_t)src % 4)) || (uintptr_t)scales % 4) return -EINVAL;
    const bool hmx = m >= HEXRT_Q8_0_HMX_MIN_M;
    const uint32_t rows = hmx ? (m + 63) & ~63U : m, groups = k / 32;
    const size_t code_bytes = rows * k, scale_bytes = m * (common ? 1 : groups) * sizeof(float);
    const size_t src_bytes = m * (common ? 4 * k : groups * 34);
    if (ranges_overlap(codes, code_bytes, scales, scale_bytes) ||
        ranges_overlap(codes, code_bytes, src, src_bytes) ||
        ranges_overlap(scales, scale_bytes, src, src_bytes)) return -EINVAL;
    uint8_t *out = codes;
    const uint8_t *raw = src;
    if (hmx) memset(out, 128, code_bytes);
    if (common) {
        const float *x = src;
        for (uint32_t r = 0; r < m; ++r, x += k) {
            float32x4_t peak = vdupq_n_f32(0);
            for (uint32_t i = 0; i < k; i += 4) peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(x + i)));
            const float max_value = vmaxvq_f32(peak);
            if (!isfinite(max_value)) return -EINVAL;
            const float scale = max_value / 127.0f;
            scales[r] = scale;
            if (scale == 0.0f) continue;
            uint8_t *row = out + (r / 64) * (k * 64) + (r % 64) * 32;
            for (uint32_t g = 0; g < groups; ++g) q8_common_codes(row + g * 2048, x + g * 32, scale);
        }
    } else {
        const uint8x16_t bias = vdupq_n_u8(hmx ? 128 : 0);
        for (uint32_t r = 0; r < m; ++r) {
            for (uint32_t g = 0; g < groups; ++g, raw += 34) {
                _Float16 scale;
                memcpy(&scale, raw, 2);
                scales[g * m + r] = (float)scale;
                uint8_t *block = out + (g * rows + r) * 32;
                vst1q_u8(block, veorq_u8(vld1q_u8(raw + 2), bias));
                vst1q_u8(block + 16, veorq_u8(vld1q_u8(raw + 18), bias));
            }
        }
    }
    return 0;
}

int32_t hexrt_pack_hmx_nvfp4(void *dst, const hexrt_nvfp4_block_t *src, uint32_t n, uint32_t k) {
    if (!dst || !src || !n || !k || n % HEXRT_NVFP4_TILE_N || k % HEXRT_NVFP4_TILE_K) return -EINVAL;
    const uint32_t blocks = k / HEXRT_NVFP4_TILE_K;
    const uint64_t bytes = (uint64_t)n * blocks * sizeof(*src);
    const uintptr_t a = (uintptr_t)dst, b = (uintptr_t)src;
    if (bytes > SIZE_MAX || (a < b ? b - a : a - b) < bytes) return -EINVAL;
    uint8_t *tile = dst;
    for (uint32_t row = 0; row < n; row += HEXRT_NVFP4_TILE_N) {
        for (uint32_t block = 0; block < blocks; ++block, tile += HEXRT_NVFP4_TILE_BYTES) {
            for (uint32_t group = 0; group < 4; ++group) {
                for (uint32_t col = 0; col < HEXRT_NVFP4_TILE_N; ++col) {
                    const uint8_t *raw = (const uint8_t *)(src + (size_t)(row + col) * blocks + block);
                    tile[HEXRT_NVFP4_TILE_QUANT_BYTES + group * HEXRT_NVFP4_TILE_N + col] = raw[group];
                    const uint8_t *q = raw + 4 + group * 8;
                    for (uint32_t i = 0; i < 2; ++i, q += 4) {
                        uint8_t *out = tile + (group * 2 + i) * 128 + col * 4;
                        out[0] = q[0];
                        out[1] = q[2];
                        out[2] = q[1];
                        out[3] = q[3];
                    }
                }
            }
        }
    }
    return 0;
}

typedef void (*pool_job_fn)(hexrt_executor_t *, const void *, int);

/* Persistent Oryon Prime Executor (pinned to cpu6-17, LSE-backed spin barrier). */
struct hexrt_executor {
    int n_threads;
    int core_start;
    int core_end;
    int workers;
    pthread_t *threads;
    pthread_mutex_t dispatch_lock;
    atomic_int stop;
    atomic_uint epoch;
    atomic_int done_count;
    atomic_int phase_count;
    pool_job_fn job;
    const void *job_data;
    float nvfp4_scales[256];
};

typedef struct {
    struct hexrt_executor *exec;
    int tid;
} worker_arg_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static double run_pool(hexrt_executor_t *ex, pool_job_fn job, const void *data, int repeats) {
    double best_ms = 1e9;
    cpu_set_t original, caller_set;
    int caller_core = ex->core_start + ((ex->n_threads - 1) % (ex->core_end - ex->core_start + 1));
    bool restore = false;
    pthread_mutex_lock(&ex->dispatch_lock);
    if (pthread_getaffinity_np(pthread_self(), sizeof(original), &original) == 0 &&
        CPU_ISSET(caller_core, &original) && CPU_COUNT(&original) > 1) {
        CPU_ZERO(&caller_set);
        CPU_SET(caller_core, &caller_set);
        restore = pthread_setaffinity_np(pthread_self(), sizeof(caller_set), &caller_set) == 0;
    }
    ex->job = job;
    ex->job_data = data;
    for (int it = 0; it < repeats; it++) {
        atomic_store_explicit(&ex->done_count, 0, memory_order_relaxed);
        atomic_store_explicit(&ex->phase_count, 0, memory_order_relaxed);
        double t0 = now_ms();
        atomic_fetch_add_explicit(&ex->epoch, 1, memory_order_release);
        job(ex, data, ex->workers);
        while (atomic_load_explicit(&ex->done_count, memory_order_acquire) < ex->workers) {
            __asm__ volatile("yield");
        }
        double dt = now_ms() - t0;
        if (dt < best_ms) best_ms = dt;
    }
    if (restore) pthread_setaffinity_np(pthread_self(), sizeof(original), &original);
    pthread_mutex_unlock(&ex->dispatch_lock);
    return best_ms;
}

uint64_t hexrt_query_sme_svl_bytes(void) {
    uint64_t svl = 0;
    __asm__ volatile(".inst 0x04bf5820\n mov %0, x0\n" : "=r"(svl) :: "x0");
    return svl;
}

void hexrt_pack_sme_i8(const int8_t *src, int8_t *dst, int32_t rows, int32_t k) {
    /* Pack [rows, k] -> [rows/16, k/4, 16, 4] for 512-bit SME smopa */
    const int k_blocks = k / 4;
    for (int rb = 0; rb < rows / 16; rb++) {
        for (int kb = 0; kb < k_blocks; kb++) {
            for (int r = 0; r < 16; r++) {
                for (int j = 0; j < 4; j++) {
                    dst[((size_t)rb * k_blocks + kb) * 64 + r * 4 + j] =
                        src[(size_t)(rb * 16 + r) * k + kb * 4 + j];
                }
            }
        }
    }
}

__attribute__((target("+sme")))
__arm_locally_streaming __arm_new("za")
static void run_sme_m16_slice(const hexrt_gemv_i8_t *req, int r0, int r1) {
    /* W is pre-packed [N/16, K/4, 16, 4], X is pre-packed [M/16, K/4, 16, 4], Y is [M, N] */
    const int8_t *Wp = req->w;
    const int8_t *Xp = req->x;
    int32_t *Y = req->y;
    const int N = req->n;
    const int M = req->m;
    const int k_blocks = req->k / 4;
    svbool_t pg = svptrue_b8();
    svbool_t pg32 = svptrue_b32();

    for (int mb = 0; mb < M / 16; mb++) {
        const int8_t *ap = Xp + (size_t)mb * k_blocks * 64;
        for (int n = r0; n < r1; n += 32) {
            const int8_t *bp0 = Wp + (size_t)(n / 16 + 0) * k_blocks * 64;
            const int8_t *bp1 = Wp + (size_t)(n / 16 + 1) * k_blocks * 64;
            svzero_za();
            for (int kb = 0; kb < k_blocks; kb++) {
                svint8_t va = svld1_s8(pg, ap + kb * 64);
                svint8_t vb0 = svld1_s8(pg, bp0 + kb * 64);
                svint8_t vb1 = svld1_s8(pg, bp1 + kb * 64);
                svmopa_za32_s8_m(0, pg, pg, va, vb0);
                svmopa_za32_s8_m(1, pg, pg, va, vb1);
            }
            for (uint32_t row = 0; row < 16; row++) {
                svst1_hor_za32(0, row, pg32, Y + (size_t)(mb * 16 + row) * N + n);
                svst1_hor_za32(1, row, pg32, Y + (size_t)(mb * 16 + row) * N + n + 16);
            }
        }
    }
}

static void run_slice(const hexrt_gemv_i8_t *req, int r0, int r1) {
    const int8_t *W = req->w;
    const int8_t *X = req->x;
    int32_t *Y = req->y;
    const int N = req->n;
    const int K = req->k;

    if (req->kernel_kind == HEXRT_KERNEL_VDOT_1ROW) {
        for (int r = r0; r < r1; r++) {
            const int8_t *w = W + (size_t)r * K;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            for (int k = 0; k < K; k += 32) {
                a0 = vdotq_s32(a0, vld1q_s8(w + k), vld1q_s8(X + k));
                a1 = vdotq_s32(a1, vld1q_s8(w + k + 16), vld1q_s8(X + k + 16));
            }
            Y[r] = vaddvq_s32(vaddq_s32(a0, a1));
        }
    } else if (req->kernel_kind == HEXRT_KERNEL_VDOT_4ROW_STRM) {
        for (int r = r0; r < r1; r += 4) {
            const int8_t *w0 = W + (size_t)(r + 0) * K;
            const int8_t *w1 = W + (size_t)(r + 1) * K;
            const int8_t *w2 = W + (size_t)(r + 2) * K;
            const int8_t *w3 = W + (size_t)(r + 3) * K;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
            for (int k = 0; k < K; k += 16) {
                __asm__ volatile("prfm pldl1strm, [%0]" :: "r"(w0 + k + 256));
                __asm__ volatile("prfm pldl1strm, [%0]" :: "r"(w1 + k + 256));
                __asm__ volatile("prfm pldl1strm, [%0]" :: "r"(w2 + k + 256));
                __asm__ volatile("prfm pldl1strm, [%0]" :: "r"(w3 + k + 256));
                int8x16_t xv = vld1q_s8(X + k);
                a0 = vdotq_s32(a0, vld1q_s8(w0 + k), xv);
                a1 = vdotq_s32(a1, vld1q_s8(w1 + k), xv);
                a2 = vdotq_s32(a2, vld1q_s8(w2 + k), xv);
                a3 = vdotq_s32(a3, vld1q_s8(w3 + k), xv);
            }
            Y[r + 0] = vaddvq_s32(a0);
            Y[r + 1] = vaddvq_s32(a1);
            Y[r + 2] = vaddvq_s32(a2);
            Y[r + 3] = vaddvq_s32(a3);
        }
    } else if (req->kernel_kind == HEXRT_KERNEL_I8MM_M4) {
        const int8_t *x0 = X + 0 * K;
        const int8_t *x1 = X + 1 * K;
        const int8_t *x2 = X + 2 * K;
        const int8_t *x3 = X + 3 * K;
        for (int r = r0; r < r1; r += 2) {
            const int8_t *w0 = W + (size_t)(r + 0) * K;
            const int8_t *w1 = W + (size_t)(r + 1) * K;
            int32x4_t c01 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
            for (int k = 0; k < K; k += 8) {
                __asm__ volatile("prfm pldl1strm, [%0]" :: "r"(w0 + k + 256));
                __asm__ volatile("prfm pldl1strm, [%0]" :: "r"(w1 + k + 256));
                int8x16_t wv = vcombine_s8(vld1_s8(w0 + k), vld1_s8(w1 + k));
                int8x16_t xv01 = vcombine_s8(vld1_s8(x0 + k), vld1_s8(x1 + k));
                int8x16_t xv23 = vcombine_s8(vld1_s8(x2 + k), vld1_s8(x3 + k));
                c01 = vmmlaq_s32(c01, wv, xv01);
                c23 = vmmlaq_s32(c23, wv, xv23);
            }
            Y[0 * N + r + 0] = vgetq_lane_s32(c01, 0);
            Y[1 * N + r + 0] = vgetq_lane_s32(c01, 1);
            Y[0 * N + r + 1] = vgetq_lane_s32(c01, 2);
            Y[1 * N + r + 1] = vgetq_lane_s32(c01, 3);
            Y[2 * N + r + 0] = vgetq_lane_s32(c23, 0);
            Y[3 * N + r + 0] = vgetq_lane_s32(c23, 1);
            Y[2 * N + r + 1] = vgetq_lane_s32(c23, 2);
            Y[3 * N + r + 1] = vgetq_lane_s32(c23, 3);
        }
    } else if (req->kernel_kind == HEXRT_KERNEL_SME_M16) {
        run_sme_m16_slice(req, r0, r1);
    }
}

static void run_i8_job(hexrt_executor_t *ex, const void *data, int tid) {
    const hexrt_gemv_i8_t *req = data;
    int align_mask = (req->kernel_kind == HEXRT_KERNEL_SME_M16) ? ~31 : ~3;
    int chunk = (req->n / ex->n_threads) & align_mask;
    int r0 = tid * chunk;
    int r1 = (tid == ex->n_threads - 1) ? req->n : r0 + chunk;
    run_slice(req, r0, r1);
}

static void *worker_main(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    struct hexrt_executor *ex = wa->exec;
    int tid = wa->tid;
    free(wa);

    /* Pin each worker strictly to its assigned Oryon Prime core */
    cpu_set_t set;
    CPU_ZERO(&set);
    int core = ex->core_start + (tid % (ex->core_end - ex->core_start + 1));
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);

    unsigned int seen = 0;
    for (;;) {
        unsigned int cur;
        /* LDAXR arms the event monitor so the epoch notification cannot
         * race with the worker going idle (same protocol as llama1b.c). */
        __asm__ volatile(
            "sevl\n"
            "1: wfe\n"
            "ldaxr %w[cur], [%[epoch]]\n"
            "cmp %w[cur], %w[seen]\n"
            "b.eq 1b\n"
            "clrex"
            : [cur] "=&r"(cur)
            : [epoch] "r"(&ex->epoch), [seen] "r"(seen)
            : "cc", "memory");
        if (atomic_load_explicit(&ex->stop, memory_order_acquire)) break;
        seen = cur;
        ex->job(ex, ex->job_data, tid);
        /* The explicit +lse target emits a single atomic add. */
        atomic_fetch_add_explicit(&ex->done_count, 1, memory_order_release);
    }
    return NULL;
}

hexrt_executor_t *hexrt_executor_create(const hexrt_executor_config_t *cfg) {
    struct hexrt_executor *ex = (struct hexrt_executor *)calloc(1, sizeof(*ex));
    if (!ex) return NULL;
    ex->n_threads = (cfg && cfg->n_threads > 0) ? cfg->n_threads : 12;
    ex->core_start = (cfg && cfg->core_end >= cfg->core_start && cfg->core_end > 0) ? cfg->core_start : 6;
    ex->core_end = (cfg && cfg->core_end >= cfg->core_start && cfg->core_end > 0) ? cfg->core_end : 17;
    ex->threads = (pthread_t *)calloc((size_t)(ex->n_threads - 1), sizeof(pthread_t));
    if ((ex->n_threads > 1 && !ex->threads) || pthread_mutex_init(&ex->dispatch_lock, NULL) != 0) {
        free(ex->threads);
        free(ex);
        return NULL;
    }
    atomic_init(&ex->stop, 0);
    atomic_init(&ex->epoch, 0);
    atomic_init(&ex->done_count, 0);
    atomic_init(&ex->phase_count, 0);
    /* GGML uses half-scale with the doubled integer E2M1 table. The sign
     * bit is ignored by its UE4M3 decoder, except for the exact 0x7f code. */
    for (int i = 0; i < 256; i++) {
        int exp = (i >> 3) & 15;
        int man = i & 7;
        ex->nvfp4_scales[i] = i == 0x7f ? 0.0f :
            (exp == 0 ? man * 0x1p-10f : ldexpf((float)(8 + man), exp - 11));
    }

    for (int i = 0; i < ex->n_threads - 1; i++) {
        worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(*wa));
        if (!wa) {
            hexrt_executor_destroy(ex);
            return NULL;
        }
        wa->exec = ex;
        wa->tid = i;
        if (pthread_create(&ex->threads[i], NULL, worker_main, wa) != 0) {
            free(wa);
            hexrt_executor_destroy(ex);
            return NULL;
        }
        ex->workers++;
    }
    return ex;
}

void hexrt_executor_destroy(hexrt_executor_t *exec) {
    if (!exec) return;
    atomic_store_explicit(&exec->stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&exec->epoch, 1, memory_order_release);
    for (int i = 0; i < exec->workers; i++) {
        pthread_join(exec->threads[i], NULL);
    }
    pthread_mutex_destroy(&exec->dispatch_lock);
    free(exec->threads);
    free(exec);
}

int32_t hexrt_gemv_i8(hexrt_gemv_i8_t *req) {
    if (!req || !req->executor || !req->w || !req->x || !req->y) return -1;
    struct hexrt_executor *ex = req->executor;
    int reps = (req->repeats > 0) ? req->repeats : 1;
    double best_ms = run_pool(ex, run_i8_job, req, reps);

    int batch_m = (req->kernel_kind == HEXRT_KERNEL_SME_M16)
                      ? req->m
                      : ((req->kernel_kind == HEXRT_KERNEL_I8MM_M4) ? 4 : 1);
    double bytes_gb = ((double)req->n * req->k) / 1e9;
    req->best_ms = best_ms;
    req->achieved_gb_s = bytes_gb / (best_ms / 1e3);
    req->achieved_gops = (2.0 * batch_m * req->n * req->k) / (best_ms * 1e6);
    req->status = 0;
    return 0;
}

_Static_assert(sizeof(hexrt_nvfp4_block_t) == 36, "GGML NVFP4 block size");

typedef struct {
    float32x4_t lo, hi;
} nvfp4_f32x8_t;

static inline nvfp4_f32x8_t nvfp4_load_f32(const float *x) {
    return (nvfp4_f32x8_t){vld1q_f32(x), vld1q_f32(x + 4)};
}

static inline float32x4_t nvfp4_dot_f32(nvfp4_f32x8_t x0, nvfp4_f32x8_t x1,
                                      float16x8_t w0, float16x8_t w1) {
    float32x4_t sum = vmulq_f32(x0.lo, vcvt_f32_f16(vget_low_f16(w0)));
    sum = vfmaq_f32(sum, x0.hi, vcvt_high_f32_f16(w0));
    sum = vfmaq_f32(sum, x1.lo, vcvt_f32_f16(vget_low_f16(w1)));
    return vfmaq_f32(sum, x1.hi, vcvt_high_f32_f16(w1));
}

/* The high bytes of the binary16 encodings of doubled E2M1 values. */
static const uint8_t nvfp4_e2m1[16] = {
    0x00, 0x3c, 0x40, 0x42, 0x44, 0x46, 0x48, 0x4a,
    0x00, 0xbc, 0xc0, 0xc2, 0xc4, 0xc6, 0xc8, 0xca,
};

/* One tile streams four rows together. Each pair of table lookups unpacks
 * two complete 16-element sub-blocks. Expand the inputs once for all rows. */
__attribute__((always_inline, target("+fp16fml")))
static inline void nvfp4_tile(const hexrt_nvfp4_block_t *w, const void *x, float *y,
                             int blocks, int rows, const float *scales, bool f16) {
    const uint8x16_t table = vld1q_u8(nvfp4_e2m1);
    const uint8x16_t mask = vdupq_n_u8(15);
    float32x4_t acc[4];
    for (int r = 0; r < rows; r++) acc[r] = vdupq_n_f32(0);

    for (int b = 0; b < blocks; b++) {
        if ((b & 3) == 0 && b + 8 < blocks) {
            for (int r = 0; r < rows; r++) {
                __builtin_prefetch(w + (size_t)r * blocks + b + 8, 0, 0);
            }
        }
        for (int s = 0; s < 4; s += 2) {
            size_t col = (size_t)b * HEXRT_NVFP4_BLOCK_ELEMENTS + s * 16;
            nvfp4_f32x8_t x0, x1, x2, x3;
            float16x8_t h0, h1, h2, h3;
            if (f16) {
                const uint16_t *p = (const uint16_t *)x + col;
                h0 = vreinterpretq_f16_u16(vld1q_u16(p));
                h1 = vreinterpretq_f16_u16(vld1q_u16(p + 8));
                h2 = vreinterpretq_f16_u16(vld1q_u16(p + 16));
                h3 = vreinterpretq_f16_u16(vld1q_u16(p + 24));
            } else {
                const float *p = (const float *)x + col;
                x0 = nvfp4_load_f32(p);
                x1 = nvfp4_load_f32(p + 8);
                x2 = nvfp4_load_f32(p + 16);
                x3 = nvfp4_load_f32(p + 24);
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < rows; r++) {
                const hexrt_nvfp4_block_t *block = w + (size_t)r * blocks + b;
                uint8x16_t q = vld1q_u8(block->qs + s * 8);
                uint8x16_t lo = vqtbl1q_u8(table, vandq_u8(q, mask));
                uint8x16_t hi = vqtbl1q_u8(table, vshrq_n_u8(q, 4));
                float16x8_t w0 = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(lo), 8));
                float16x8_t w1 = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(hi), 8));
                float16x8_t w2 = vreinterpretq_f16_u16(vshll_high_n_u8(lo, 8));
                float16x8_t w3 = vreinterpretq_f16_u16(vshll_high_n_u8(hi, 8));
                float32x4_t dot0, dot1;
                if (f16) {
                    dot0 = vfmlalq_low_f16(vdupq_n_f32(0), w0, h0);
                    dot0 = vfmlalq_high_f16(dot0, w0, h0);
                    dot0 = vfmlalq_low_f16(dot0, w1, h1);
                    dot0 = vfmlalq_high_f16(dot0, w1, h1);
                    dot1 = vfmlalq_low_f16(vdupq_n_f32(0), w2, h2);
                    dot1 = vfmlalq_high_f16(dot1, w2, h2);
                    dot1 = vfmlalq_low_f16(dot1, w3, h3);
                    dot1 = vfmlalq_high_f16(dot1, w3, h3);
                } else {
                    dot0 = nvfp4_dot_f32(x0, x1, w0, w1);
                    dot1 = nvfp4_dot_f32(x2, x3, w2, w3);
                }
                acc[r] = vfmaq_n_f32(acc[r], dot0, scales[block->d[s]]);
                acc[r] = vfmaq_n_f32(acc[r], dot1, scales[block->d[s + 1]]);
            }
        }
    }
    for (int r = 0; r < rows; r++) y[r] = vaddvq_f32(acc[r]);
}

__attribute__((target("+fp16fml")))
static void nvfp4_rows(const hexrt_nvfp4_block_t *w, const void *x, float *y,
                       int blocks, int rows, const float *scales, bool f16) {
    int r = 0;
    if (f16) {
        for (; rows - r >= 4; r += 4)
            nvfp4_tile(w + (size_t)r * blocks, x, y + r, blocks, 4, scales, true);
    } else {
        for (; rows - r >= 4; r += 4)
            nvfp4_tile(w + (size_t)r * blocks, x, y + r, blocks, 4, scales, false);
    }
    for (; r < rows; r++)
        nvfp4_tile(w + (size_t)r * blocks, x, y + r, blocks, 1, scales, f16);
}

static int nvfp4_row_start(int rows, int tid, int n_threads) {
    int64_t tiles = ((int64_t)rows + 3) / 4;
    int64_t start = (tiles * tid / n_threads) * 4;
    return start < rows ? (int)start : rows;
}

static void run_nvfp4_job(hexrt_executor_t *ex, const void *data, int tid) {
    const hexrt_gemv_nvfp4_t *req = data;
    int blocks = req->k / HEXRT_NVFP4_BLOCK_ELEMENTS;
    int r0 = nvfp4_row_start(req->n, tid, ex->n_threads);
    int r1 = nvfp4_row_start(req->n, tid + 1, ex->n_threads);
    nvfp4_rows(req->w + (size_t)r0 * blocks, req->x, req->y + r0,
               blocks, r1 - r0, ex->nvfp4_scales, req->x_type == HEXRT_NVFP4_F16);
}

static void run_moe_nvfp4_job(hexrt_executor_t *ex, const void *data, int tid) {
    const hexrt_moe_nvfp4_t *req = data;
    const int slots = HEXRT_NVFP4_ACTIVE_EXPERTS;
    const int embd_blocks = req->embd / HEXRT_NVFP4_BLOCK_ELEMENTS;
    const int ff_blocks = req->ff / HEXRT_NVFP4_BLOCK_ELEMENTS;
    const int h0 = nvfp4_row_start(req->ff, tid, ex->n_threads);
    const int h1 = nvfp4_row_start(req->ff, tid + 1, ex->n_threads);
    /* Write gate results into hidden, combine with up a tile at a time. */
    for (int slot = 0; slot < slots; slot++) {
        int id = req->expert_ids[slot];
        const hexrt_nvfp4_block_t *gate = req->gate_up + (size_t)id * 2 * req->ff * embd_blocks;
        const hexrt_nvfp4_block_t *up = gate + (size_t)req->ff * embd_blocks;
        float *hidden = req->hidden + (size_t)slot * req->ff;
        float scale = req->gate_up_scales ? req->gate_up_scales[id] : 1.0f;
        bool f16 = req->x_type == HEXRT_NVFP4_F16;
        nvfp4_rows(gate + (size_t)h0 * embd_blocks, req->x, hidden + h0,
                   embd_blocks, h1 - h0, ex->nvfp4_scales, f16);
        for (int h = h0; h < h1; h += 4) {
            float up_values[4];
            nvfp4_rows(up + (size_t)h * embd_blocks, req->x, up_values,
                       embd_blocks, 4, ex->nvfp4_scales, f16);
            for (int i = 0; i < 4; i++) {
                float g = hidden[h + i] * scale;
                float u = up_values[i] * scale;
                float beta = req->situ_beta, lb = req->situ_linear_beta;
                if (lb > 0.0f) u = lb * tanhf(u / lb);
                hidden[h + i] = (beta * tanhf(g / beta) / (1.0f + expf(-g))) * u;
            }
        }
    }
    /* All workers' hidden slices are visible before any down projection. */
    atomic_fetch_add_explicit(&ex->phase_count, 1, memory_order_acq_rel);
    while (atomic_load_explicit(&ex->phase_count, memory_order_acquire) < ex->n_threads) {
        __asm__ volatile("yield");
    }

    const int r0 = nvfp4_row_start(req->embd, tid, ex->n_threads);
    const int r1 = nvfp4_row_start(req->embd, tid + 1, ex->n_threads);
    for (int r = r0; r < r1; r++) req->y[r] = 0.0f;
    for (int slot = 0; slot < slots; slot++) {
        int id = req->expert_ids[slot];
        const hexrt_nvfp4_block_t *down = req->down + (size_t)id * req->embd * ff_blocks;
        const float *hidden = req->hidden + (size_t)slot * req->ff;
        float scale = req->expert_weights[slot];
        if (req->down_scales) scale *= req->down_scales[id];
        for (int r = r0; r < r1; r += 4) {
            float values[4];
            nvfp4_rows(down + (size_t)r * ff_blocks, hidden, values,
                       ff_blocks, 4, ex->nvfp4_scales, false);
            vst1q_f32(req->y + r, vfmaq_n_f32(vld1q_f32(req->y + r), vld1q_f32(values), scale));
        }
    }
}

static bool nvfp4_input_valid(int x_type) {
    return x_type == HEXRT_NVFP4_F32 || x_type == HEXRT_NVFP4_F16;
}

int32_t hexrt_gemv_nvfp4(hexrt_gemv_nvfp4_t *req) {
    if (!req) return -1;
    req->best_ms = req->achieved_gb_s = 0.0;
    req->status = -1;
    if (!req->executor || !req->w || !req->x || !req->y || req->n <= 0 ||
        req->k <= 0 || req->k % HEXRT_NVFP4_BLOCK_ELEMENTS ||
        !nvfp4_input_valid(req->x_type)) return req->status;
    req->best_ms = run_pool(req->executor, run_nvfp4_job, req, req->repeats > 0 ? req->repeats : 1);
    double bytes = (double)req->n * (req->k / HEXRT_NVFP4_BLOCK_ELEMENTS) * sizeof(*req->w);
    req->achieved_gb_s = bytes / (req->best_ms * 1e6);
    return req->status = 0;
}

int32_t hexrt_moe_nvfp4(hexrt_moe_nvfp4_t *req) {
    if (!req) return -1;
    req->best_ms = req->achieved_gb_s = 0.0;
    req->status = -1;
    if (!req->executor || !req->gate_up || !req->down || !req->x || !req->y || !req->hidden ||
        req->n_experts <= 0 || req->embd <= 0 || req->ff <= 0 ||
        (req->embd % HEXRT_NVFP4_BLOCK_ELEMENTS) || (req->ff % HEXRT_NVFP4_BLOCK_ELEMENTS) ||
        !nvfp4_input_valid(req->x_type) || !isfinite(req->situ_beta) || req->situ_beta <= 0.0f ||
        !isfinite(req->situ_linear_beta)) return req->status;

    size_t projection_bytes = (size_t)req->embd * (req->ff / HEXRT_NVFP4_BLOCK_ELEMENTS) * sizeof(*req->gate_up);
    if ((size_t)req->n_experts > PTRDIFF_MAX / 2 / projection_bytes) return req->status;
    for (int i = 0; i < HEXRT_NVFP4_ACTIVE_EXPERTS; i++) {
        if (req->expert_ids[i] < 0 || req->expert_ids[i] >= req->n_experts) return req->status;
    }
    req->best_ms = run_pool(req->executor, run_moe_nvfp4_job, req, req->repeats > 0 ? req->repeats : 1);
    double bytes = (double)HEXRT_NVFP4_ACTIVE_EXPERTS * 3 * projection_bytes;
    req->achieved_gb_s = bytes / (req->best_ms * 1e6);
    return req->status = 0;
}

/* HMX W8A8 output: four byte planes per 64x32 tile -> row-major int32. */
void hexrt_hmx_i8_unpack(const void *planes, int32_t *c, uint32_t m, uint32_t n, uint32_t ldc) {
    const uint8_t *src = planes;
    for (uint32_t mt = 0; mt < m; mt += 64) {
        for (uint32_t nt = 0; nt < n; nt += 32, src += 8192) {
            for (uint32_t r = 0; r < 64; ++r) {
                int32_t *y = c + (size_t)(mt + r) * ldc + nt;
                for (uint32_t j = 0; j < 32; j += 16) {
                    const uint8_t *p = src + r * 32 + j;
                    uint8x16_t b0 = vld1q_u8(p), b1 = vld1q_u8(p + 2048);
                    uint8x16_t b2 = vld1q_u8(p + 4096), b3 = vld1q_u8(p + 6144);
                    uint8x16x2_t lo = vzipq_u8(b0, b1), hi = vzipq_u8(b2, b3);
                    uint16x8x2_t w0 = vzipq_u16(vreinterpretq_u16_u8(lo.val[0]), vreinterpretq_u16_u8(hi.val[0]));
                    uint16x8x2_t w1 = vzipq_u16(vreinterpretq_u16_u8(lo.val[1]), vreinterpretq_u16_u8(hi.val[1]));
                    vst1q_s32(y + j, vreinterpretq_s32_u16(w0.val[0]));
                    vst1q_s32(y + j + 4, vreinterpretq_s32_u16(w0.val[1]));
                    vst1q_s32(y + j + 8, vreinterpretq_s32_u16(w1.val[0]));
                    vst1q_s32(y + j + 12, vreinterpretq_s32_u16(w1.val[1]));
                }
            }
        }
    }
}

#ifndef HEXRT_CPU_ONLY
/* --- Direct Hexagon v81 FastRPC + Unified rpcmem (dlopen libcdsprpc.so) --- */

static void *g_cdsp_lib = NULL;
static void (*fn_rpcmem_init)(void) = NULL;
static void *(*fn_rpcmem_alloc)(int, uint32_t, int) = NULL;
static void (*fn_rpcmem_free)(void *) = NULL;
static int (*fn_rpcmem_to_fd)(void *) = NULL;
static int (*fn_remote_session_control)(uint32_t, void *, uint32_t) = NULL;
static int (*fn_remote_handle_control)(uint32_t, void *, uint32_t) = NULL;
static pthread_once_t cdsp_init_once = PTHREAD_ONCE_INIT;

static void init_cdsprpc(void) {
    const char *env_path = getenv("HEXRT_CDSPRPC_PATH");
    const char *paths[] = {
        env_path && env_path[0] ? env_path : "libcdsprpc.so",
        "libcdsprpc.so",
        "/usr/lib/libcdsprpc.so",
        "/usr/local/lib/libcdsprpc.so",
        NULL
    };
    for (int i = 0; paths[i]; i++) {
        g_cdsp_lib = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
        if (g_cdsp_lib) break;
    }
    if (!g_cdsp_lib) return;
    fn_rpcmem_init = dlsym(g_cdsp_lib, "rpcmem_init");
    fn_rpcmem_alloc = dlsym(g_cdsp_lib, "rpcmem_alloc");
    fn_rpcmem_free = dlsym(g_cdsp_lib, "rpcmem_free");
    fn_rpcmem_to_fd = dlsym(g_cdsp_lib, "rpcmem_to_fd");
    fn_remote_session_control = dlsym(g_cdsp_lib, "remote_session_control");
    fn_remote_handle_control = dlsym(g_cdsp_lib, "remote_handle_control");
    if (fn_rpcmem_init) fn_rpcmem_init();
}

static int ensure_cdsprpc(void) {
    pthread_once(&cdsp_init_once, init_cdsprpc);
    return (fn_rpcmem_alloc && fn_rpcmem_free && fn_rpcmem_to_fd) ? 0 : -1;
}

void *hexrt_rpcmem_alloc(uint64_t bytes) {
    if (!bytes || bytes > INT_MAX || ensure_cdsprpc() != 0) return NULL;
    /* RPCMEM_HEAP_ID_SYSTEM = 25, RPCMEM_DEFAULT_FLAGS = 1 (DMA-coherent unified LPDDR5X) */
    return fn_rpcmem_alloc(25, 1, (int)bytes);
}

int32_t hexrt_rpcmem_to_fd(void *ptr) {
    if (!ptr || ensure_cdsprpc() != 0) return -1;
    return fn_rpcmem_to_fd(ptr);
}

void hexrt_rpcmem_free(void *ptr) {
    if (!ptr || ensure_cdsprpc() != 0) return;
    fn_rpcmem_free(ptr);
}

int32_t hexrt_npu_probe(hexrt_npu_info_t *info) {
    if (!info) return -1;
    if (ensure_cdsprpc() != 0) {
        info->status = -1;
        return -1;
    }
    info->domain_id = CDSP_DOMAIN_ID;
    info->unsigned_pd = 1;
    info->dsp_arch = 0;
    info->vtcm_bytes = 0;
    info->hvx_units = 0;

    if (fn_remote_handle_control) {
        struct remote_dsp_capability cap;
        cap.domain = CDSP_DOMAIN_ID;
        cap.attribute_ID = ARCH_VER;
        cap.capability = 0;
        if (fn_remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0)
            info->dsp_arch = cap.capability;

        cap.attribute_ID = VTCM_PAGE;
        cap.capability = 0;
        if (fn_remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0)
            info->vtcm_bytes = cap.capability;

        cap.attribute_ID = HVX_SUPPORT_128B;
        cap.capability = 0;
        if (fn_remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0)
            info->hvx_units = cap.capability;
    }
    info->status = (info->dsp_arch != 0) ? 0 : -2;
    return info->status;
}

static remote_handle64 g_npu_handle = (remote_handle64)-1;

int32_t hexrt_npu_open(uint64_t *handle) {
    if (!handle || ensure_cdsprpc() != 0) return -1;

    struct remote_rpc_control_unsigned_module data;
    data.domain = CDSP_DOMAIN_ID;
    data.enable = 1;
    if (fn_remote_session_control) {
        fn_remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &data, sizeof(data));
    }

    const char *uri = hexrt_dsp_URI "&_dom=cdsp";
    remote_handle64 dsp_handle;
    int rc = hexrt_dsp_open(uri, &dsp_handle);
    if (rc == 0) *handle = dsp_handle;
    return rc;
}

int32_t hexrt_npu_open_cdsp_session(uint32_t index, uint64_t *handle, int32_t *domain) {
    if (!handle || !domain) return -EINVAL;
    *domain = CDSP_DOMAIN_ID;
    if (!index) return hexrt_npu_open(handle);
    if (ensure_cdsprpc() != 0 || !fn_remote_session_control) return -ENOSYS;

    remote_rpc_reserve_new_session_t session = {
        .domain_name = "cdsp", .domain_name_len = 4,
        .session_name = "hexrt-ring", .session_name_len = 10,
        .session_id = index,
    };
    int rc = fn_remote_session_control(FASTRPC_RESERVE_NEW_SESSION, &session, sizeof(session));
    if (rc) return rc;
    struct remote_rpc_control_unsigned_module unsigned_pd = {
        .domain = session.effective_domain_id, .enable = 1,
    };
    rc = fn_remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &unsigned_pd, sizeof(unsigned_pd));
    if (rc) return rc;
    char uri[256];
    snprintf(uri, sizeof(uri), "%s&_dom=cdsp&_session=%u", hexrt_dsp_URI, session.session_id);
    remote_handle64 dsp_handle;
    rc = hexrt_dsp_open(uri, &dsp_handle);
    if (!rc) {
        *handle = dsp_handle;
        *domain = session.effective_domain_id;
    }
    return rc;
}

int32_t hexrt_npu_close(uint64_t handle) {
    return hexrt_dsp_close((remote_handle64)handle);
}

static int ensure_npu_session(void) {
    if (g_npu_handle != (remote_handle64)-1) return 0;
    uint64_t handle;
    int rc = hexrt_npu_open(&handle);
    if (rc == 0) g_npu_handle = handle;
    return rc;
}

void hexrt_npu_shutdown(void) {
    if (g_npu_handle != (remote_handle64)-1) {
        hexrt_npu_close(g_npu_handle);
        g_npu_handle = (remote_handle64)-1;
    }
}

int32_t hexrt_npu_hvx_add_i32(hexrt_npu_add_i32_t *req) {
    if (!req || !req->a || !req->b || !req->c || req->n <= 0) return -1;
    int rc = ensure_npu_session();
    if (rc != 0) {
        req->status = rc;
        return rc;
    }
    uint64 pcycles = 0, usec = 0;
    double t0 = now_ms();
    rc = hexrt_dsp_hvx_add_i32(g_npu_handle, req->a, req->n, req->b, req->n, req->c, req->n, &pcycles, &usec);
    req->host_wall_ms = now_ms() - t0;
    req->dsp_pcycles = pcycles;
    req->dsp_usec = usec;
    req->status = rc;
    return rc;
}

int32_t hexrt_npu_hvx_gemv_i8(hexrt_npu_gemv_i8_t *req) {
    if (!req || !req->w || !req->x || !req->y || req->n_rows == 0 || req->k_cols == 0) return -1;
    int rc = ensure_npu_session();
    if (rc != 0) {
        req->status = rc;
        return rc;
    }
    uint64 pcycles = 0, usec = 0;
    int w_len = (int)(req->n_rows * req->k_cols);
    double t0 = now_ms();
    rc = hexrt_dsp_hvx_gemv_i8(
        g_npu_handle,
        req->w, w_len,
        req->x, (int)req->k_cols,
        req->y, (int)req->n_rows,
        req->n_rows, req->k_cols,
        &pcycles, &usec
    );
    req->host_wall_ms = now_ms() - t0;
    req->dsp_pcycles = pcycles;
    req->dsp_usec = usec;
    req->status = rc;
    return rc;
}

static int32_t hmx_gemm_f16(uint64_t handle, hexrt_npu_gemm_f16_t *req) {
    if (!req) return -1;
    req->status = -1;
    req->dsp_pcycles = 0;
    req->dsp_qtimer_ticks = 0;
    req->host_wall_ms = 0;
    if (!req->a || !req->b || !req->c || req->c == req->a || req->c == req->b ||
        !req->m || !req->n || !req->k ||
        ((req->m | req->n | req->k) & 31U) || !req->repeats || req->use_dma64 > 1) return -1;

    uint64_t a_len = (uint64_t)req->m * req->k;
    uint64_t b_len = (uint64_t)req->k * req->n;
    uint64_t c_len = (uint64_t)req->m * req->n;
    if (a_len > INT_MAX / 2 || b_len > INT_MAX / 2 || c_len > INT_MAX / 2) return -1;

    if (handle == UINT64_MAX) {
        int rc = ensure_npu_session();
        if (rc != 0) return req->status = rc;
        handle = g_npu_handle;
    }
    uint64 pcycles = 0, qtimer_ticks = 0;
    double t0 = now_ms();
    int rc = hexrt_dsp_hmx_gemm_f16(
        handle, req->a, (int)a_len, req->b, (int)b_len, req->c, (int)c_len,
        req->m, req->n, req->k, req->repeats, req->use_dma64, &pcycles, &qtimer_ticks
    );
    req->host_wall_ms = now_ms() - t0;
    req->dsp_pcycles = pcycles;
    req->dsp_qtimer_ticks = qtimer_ticks;
    req->status = rc;
    return rc;
}

int32_t hexrt_npu_hmx_gemm_f16(hexrt_npu_gemm_f16_t *req) {
    return hmx_gemm_f16(UINT64_MAX, req);
}

int32_t hexrt_npu_hmx_gemm_f16_on_handle(uint64_t handle, hexrt_npu_gemm_f16_t *req) {
    if (handle == UINT64_MAX) return -1;
    return hmx_gemm_f16(handle, req);
}

static int32_t hmx_gemm_i8(uint64_t handle, hexrt_npu_gemm_i8_t *req) {
    if (!req) return -1;
    req->status = -1;
    req->dsp_pcycles = 0;
    req->dsp_qtimer_ticks = 0;
    req->host_wall_ms = 0;
    if (!req->a || !req->b || !req->c || (void *)req->c == (void *)req->a ||
        (void *)req->c == (void *)req->b || !req->m || !req->n || !req->k ||
        ((req->m | req->n) & 63U) || (req->k & 31U) || !req->repeats || req->use_dma64 > 1) return -1;

    uint64_t a_len = (uint64_t)req->m * req->k;
    uint64_t b_len = (uint64_t)req->k * req->n;
    uint64_t c_len = (uint64_t)req->m * req->n;
    if (a_len > INT_MAX || b_len > INT_MAX || c_len > INT_MAX / 4) return -1;

    if (handle == UINT64_MAX) {
        int rc = ensure_npu_session();
        if (rc != 0) return req->status = rc;
        handle = g_npu_handle;
    }
    uint64 pcycles = 0, qtimer_ticks = 0;
    double t0 = now_ms();
    int rc = hexrt_dsp_hmx_gemm_i8(
        handle, req->a, (int)a_len, req->b, (int)b_len, req->c, (int)c_len,
        req->m, req->n, req->k, req->repeats, req->use_dma64, &pcycles, &qtimer_ticks
    );
    req->host_wall_ms = now_ms() - t0;
    req->dsp_pcycles = pcycles;
    req->dsp_qtimer_ticks = qtimer_ticks;
    req->status = rc;
    return rc;
}

int32_t hexrt_npu_hmx_gemm_i8(hexrt_npu_gemm_i8_t *req) {
    return hmx_gemm_i8(UINT64_MAX, req);
}

int32_t hexrt_npu_hmx_gemm_i8_on_handle(uint64_t handle, hexrt_npu_gemm_i8_t *req) {
    if (handle == UINT64_MAX) return -1;
    return hmx_gemm_i8(handle, req);
}

typedef struct {
    void *base;
    uint32_t bytes;
    int fd;
} hmx_ring_map_t;

struct hexrt_hmx_ring {
    uint64_t handle;
    int32_t domain;
    bool cooperative;
    hexrt_hmx_ring_ctrl_t *ctrl;
    hmx_ring_map_t maps[2 + HEXRT_HMX_MAX_WEIGHT_ARENAS];
    unsigned mapped, weight_count;
    pthread_t thread;
    bool started;
    atomic_bool exited;
    int32_t rpc_status;
    uint32_t seq;
    bool pending;
    double submitted_ms;
    uint32_t moe_flags;
};

static void *run_hmx_ring(void *arg) {
    hexrt_hmx_ring_t *ring = arg;
    const hmx_ring_map_t *maps = ring->maps;
    ring->rpc_status = hexrt_dsp_hmx_ring_run(ring->handle, maps[0].fd, maps[0].bytes,
                                            maps[1].fd, maps[1].bytes, maps[2].fd, maps[2].bytes);
    atomic_store_explicit(&ring->exited, true, memory_order_release);
    return NULL;
}

static int32_t stop_hmx_ring(hexrt_hmx_ring_t *ring) {
    if (!ring->started) return ring->rpc_status;
    atomic_store_explicit(&ring->ctrl->stop_flag, 1, memory_order_release);
    pthread_join(ring->thread, NULL);
    ring->started = false;
    return ring->rpc_status;
}

int32_t hexrt_npu_hmx_ring_close(hexrt_hmx_ring_t *ring) {
    if (!ring) return 0;
    int32_t rc = stop_hmx_ring(ring);
    while (ring->mapped) {
        const hmx_ring_map_t *map = &ring->maps[--ring->mapped];
        int unmap_rc = fastrpc_munmap(ring->domain, map->fd, map->base, map->bytes);
        if (!rc) rc = unmap_rc;
    }
    hexrt_rpcmem_free(ring->ctrl);
    free(ring);
    return rc;
}

static int32_t open_hmx_ring(uint64_t handle, int32_t domain, bool cooperative,
                             const void *const *weights, const uint32_t *weights_bytes, uint32_t count,
                             void *workspace, uint32_t workspace_bytes, hexrt_hmx_ring_t **out) {
    if (!out) return -EINVAL;
    *out = NULL;
    const long page = sysconf(_SC_PAGESIZE);
    if (handle == UINT64_MAX || !weights || !weights_bytes || !count || count > HEXRT_HMX_MAX_WEIGHT_ARENAS ||
        !workspace || page < (long)sizeof(hexrt_hmx_ring_ctrl_t) || page > INT_MAX ||
        !workspace_bytes || workspace_bytes > INT_MAX ||
        (workspace_bytes | (uintptr_t)workspace) % (size_t)page) return -EINVAL;
    for (uint32_t i = 0; i < count; ++i) {
        if (!weights[i] || weights[i] == workspace || !weights_bytes[i] || weights_bytes[i] > INT_MAX ||
            (weights_bytes[i] | (uintptr_t)weights[i]) % (size_t)page) return -EINVAL;
    }

    hexrt_hmx_ring_t *ring = calloc(1, sizeof(*ring));
    if (!ring) return -ENOMEM;
    ring->handle = handle;
    ring->domain = domain;
    ring->cooperative = cooperative;
    ring->weight_count = count;
    const uint32_t ctrl_bytes = ((HEXRT_HMX_RING_CTRL_BYTES + page - 1) / page) * page;
    ring->ctrl = hexrt_rpcmem_alloc(ctrl_bytes);
    if (!ring->ctrl) {
        free(ring);
        return -ENOMEM;
    }
    atomic_init(&ring->ctrl->cmd_seq, 0);
    atomic_init(&ring->ctrl->stop_flag, 0);
    atomic_init(&ring->ctrl->ack_seq, 0);
    atomic_init(&ring->ctrl->ready, 0);
    ring->ctrl->dsp_qtimer_start = 0;
    atomic_init(&ring->exited, false);
    ring->ctrl->cooperative = cooperative;
    ring->ctrl->extra_weights = count - 1;
    ring->maps[0] = (hmx_ring_map_t){.base = ring->ctrl, .bytes = ctrl_bytes};
    ring->maps[1] = (hmx_ring_map_t){.base = (void *)weights[0], .bytes = weights_bytes[0]};
    ring->maps[2] = (hmx_ring_map_t){.base = workspace, .bytes = workspace_bytes};

    for (unsigned i = 1; i < count; ++i) {
        ring->maps[2 + i] = (hmx_ring_map_t){.base = (void *)weights[i], .bytes = weights_bytes[i]};
    }
    int32_t rc;
    for (unsigned i = 0; i < count + 2; ++i) {
        hmx_ring_map_t *map = &ring->maps[i];
        map->fd = hexrt_rpcmem_to_fd(map->base);
        if (map->fd < 0 || lseek(map->fd, 0, SEEK_END) < map->bytes) {
            rc = -EINVAL;
            goto fail;
        }
        rc = fastrpc_mmap(ring->domain, map->fd, map->base, 0, map->bytes, FASTRPC_MAP_FD_DELAYED);
        if (rc) goto fail;
        ring->mapped++;
        if (i >= 3) {
            ring->ctrl->extra_weight_fd[i - 3] = map->fd;
            ring->ctrl->extra_weight_bytes[i - 3] = map->bytes;
        }
    }
    __asm__ volatile("dmb sy" ::: "memory");
    rc = -pthread_create(&ring->thread, NULL, run_hmx_ring, ring);
    if (rc) goto fail;
    ring->started = true;
    double deadline = now_ms() + 5000;
    const struct timespec pause = {.tv_nsec = 100000};
    while (!atomic_load_explicit(&ring->exited, memory_order_acquire)) {
        const uint32_t ready = atomic_load_explicit(&ring->ctrl->ready, memory_order_acquire);
        if (ready) {
            if (cooperative && ready != (count > 1 ? 3U : 2U)) {
                rc = -ENOSYS;
                goto fail;
            }
            *out = ring;
            return 0;
        }
        if (now_ms() >= deadline) break;
        nanosleep(&pause, NULL);
    }
    rc = stop_hmx_ring(ring);
    if (!rc) rc = -ETIMEDOUT;

fail:
    hexrt_npu_hmx_ring_close(ring);
    return rc;
}

int32_t hexrt_npu_hmx_ring_open(uint64_t handle, const void *weights, uint32_t weights_bytes,
                               void *workspace, uint32_t workspace_bytes, hexrt_hmx_ring_t **out) {
    return open_hmx_ring(handle, CDSP_DOMAIN_ID, false, &weights, &weights_bytes, 1, workspace, workspace_bytes, out);
}

int32_t hexrt_npu_hmx_ring_open_cooperative(uint64_t handle, int32_t domain,
                                           const void *weights, uint32_t weights_bytes,
                                           void *workspace, uint32_t workspace_bytes, hexrt_hmx_ring_t **out) {
    return open_hmx_ring(handle, domain, true, &weights, &weights_bytes, 1, workspace, workspace_bytes, out);
}

int32_t hexrt_npu_hmx_ring_open_moe_arenas(uint64_t handle, int32_t domain,
    const void *const *weights, const uint32_t *weights_bytes, uint32_t count,
    void *workspace, uint32_t workspace_bytes, hexrt_hmx_ring_t **out) {
    return open_hmx_ring(handle, domain, true, weights, weights_bytes, count, workspace, workspace_bytes, out);
}

static bool hmx_ring_offset_aligned(const hmx_ring_map_t *map, const void *ptr, uint64_t bytes,
                                    uint32_t alignment, uint32_t *offset) {
    uintptr_t off = (uintptr_t)ptr - (uintptr_t)map->base;
    if ((off & (alignment - 1)) || off >= map->bytes || bytes > map->bytes - off) return false;
    *offset = off;
    return true;
}

static bool hmx_ring_offset_bytes(const hmx_ring_map_t *map, const void *ptr, uint64_t bytes,
                                  uint32_t *offset) {
    return hmx_ring_offset_aligned(map, ptr, bytes, 2048, offset);
}

static int32_t ring_available(const hexrt_hmx_ring_t *ring) {
    if (ring->pending) return -EBUSY;
    if (atomic_load_explicit(&ring->exited, memory_order_acquire))
        return ring->rpc_status ? ring->rpc_status : -EPIPE;
    return 0;
}

static void ring_publish(hexrt_hmx_ring_t *ring) {
    ring->submitted_ms = now_ms();
    ring->pending = true;
    /* SC8480XP rpcmem is I/O coherent on the host. Order CPU producers and
     * DMA64 across the system shareability domain, including the DSP. */
    __asm__ volatile("dmb sy" ::: "memory");
    atomic_store_explicit(&ring->ctrl->cmd_seq, ++ring->seq, memory_order_release);
}

int32_t hexrt_npu_hmx_ring_wait_clocked(hexrt_hmx_ring_t *ring, hexrt_npu_ring_timing_t *timing,
                                      uint64_t *qtimer_start) {
    hexrt_npu_ring_timing_t result = {0};
    if (timing) *timing = result;
    if (qtimer_start) *qtimer_start = 0;
    if (!ring || !ring->pending) return -EINVAL;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    int32_t status;
    for (unsigned polls = 0;; ++polls) {
        bool exited = atomic_load_explicit(&ring->exited, memory_order_acquire);
        if (atomic_load_explicit(&ctrl->ack_seq, memory_order_acquire) == ring->seq) {
            __asm__ volatile("dmb sy" ::: "memory");
            result.dsp_pcycles = ctrl->dsp_pcycles;
            result.dsp_qtimer_ticks = ctrl->dsp_qtimer_ticks;
            if (qtimer_start) *qtimer_start = ctrl->dsp_qtimer_start;
            status = ctrl->status;
            if (!status && ctrl->packed_profile && (ctrl->op == HEXRT_HMX_RING_OP_GEMM_Q4_0_F16 ||
                                                    ctrl->op == HEXRT_HMX_RING_OP_GEMM_VQ2D32_F16 ||
                                                    ctrl->op == HEXRT_HMX_RING_OP_FLASH_ATTN_F16))
                fprintf(stderr, "packed op=%u m=%u n=%u k=%u total_ns=%.0f dma_wait_ns=%.0f "
                                "hvx_span_ns=%.0f hvx_wait_ns=%.0f hmx_ns=%.0f\n",
                        ctrl->op, ctrl->m, ctrl->n, ctrl->k, ctrl->dsp_qtimer_ticks / 0.0192,
                        ctrl->packed_timing.dma_wait / 0.0192, ctrl->packed_timing.hvx_span / 0.0192,
                        ctrl->packed_timing.hvx_wait / 0.0192, ctrl->packed_timing.hmx / 0.0192);
            break;
        }
        if (exited) {
            status = ring->rpc_status ? ring->rpc_status : -EPIPE;
            break;
        }
        if (!(polls & 63U) && now_ms() - ring->submitted_ms >= 2000) {
            // Keep the arenas live until the worker has stopped using them.
            stop_hmx_ring(ring);
            status = -ETIMEDOUT;
            break;
        }
        hexrt_power_mode_t pm = hexrt_get_power_mode();
        if (pm == HEXRT_POWER_BURST) {
            __asm__ volatile("yield");
        } else if (pm >= HEXRT_POWER_HIGH_PERFORMANCE) {
            if (polls < 256U) __asm__ volatile("yield");
            else sched_yield();
        } else if (pm >= HEXRT_POWER_LOW_BALANCED) {
            if (polls < 32U) __asm__ volatile("yield");
            else { struct timespec ts = {0, 50000}; nanosleep(&ts, NULL); }
        } else {
            struct timespec ts = {0, 200000};
            nanosleep(&ts, NULL);
        }
    }
    ring->pending = false;
    result.host_wall_ms = now_ms() - ring->submitted_ms;
    if (timing) *timing = result;
    return status;
}

int32_t hexrt_npu_hmx_ring_wait(hexrt_hmx_ring_t *ring, hexrt_npu_ring_timing_t *timing) {
    return hexrt_npu_hmx_ring_wait_clocked(ring, timing, NULL);
}

int32_t hexrt_npu_hmx_ring_yield(hexrt_hmx_ring_t *ring) {
    if (!ring || !ring->cooperative) return -EINVAL;
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    ring->ctrl->op = HEXRT_HMX_RING_OP_YIELD;
    ring_publish(ring);
    return hexrt_npu_hmx_ring_wait(ring, NULL);
}

static int32_t ring_submit_gemm(hexrt_hmx_ring_t *ring, uint32_t op, uint32_t m, uint32_t n, uint32_t k,
                                const void *a_ptr, const void *b_ptr, void *c_ptr, uint32_t store_shift) {
    const bool nvfp4 = op == HEXRT_HMX_RING_OP_GEMM_NVFP4;
    const bool i8 = op != HEXRT_HMX_RING_OP_GEMM_F16 && !nvfp4;
    const uint32_t mn_mask = i8 ? 63U : 31U;
    if (!ring || !m || !n || !k || (n & mn_mask) || (m > UINT32_MAX - 31) ||
        (!nvfp4 && (m & mn_mask)) || k % (nvfp4 ? HEXRT_NVFP4_TILE_K : 32) ||
        store_shift > HEXRT_NVFP4_MAX_STORE_SHIFT) return -EINVAL;

    const uint32_t input_size = i8 ? 1 : sizeof(uint16_t);
    const uint32_t output_size = i8 && op != HEXRT_HMX_RING_OP_GEMM_I8_F16 ? sizeof(int32_t) : sizeof(uint16_t);
    uint32_t a, b, c;
    const uint32_t rows = (m + 31U) & ~31U;
    const uint64_t a_elems = (uint64_t)rows * k, c_elems = (uint64_t)rows * n;
    const uint64_t b_units = (uint64_t)n * (nvfp4 ? k / HEXRT_NVFP4_TILE_K : k);
    const uint32_t b_unit_bytes = nvfp4 ? sizeof(hexrt_nvfp4_block_t) : input_size;
    if (a_elems > ring->maps[2].bytes / input_size || b_units > ring->maps[1].bytes / b_unit_bytes ||
        c_elems > ring->maps[2].bytes / output_size) return -EINVAL;
    const uint64_t a_bytes = a_elems * input_size, c_bytes = c_elems * output_size;
    if (!hmx_ring_offset_bytes(&ring->maps[2], a_ptr, a_bytes, &a) ||
        !hmx_ring_offset_aligned(&ring->maps[1], b_ptr, b_units * b_unit_bytes, nvfp4 ? 128 : 2048, &b) ||
        !hmx_ring_offset_bytes(&ring->maps[2], c_ptr, c_bytes, &c) ||
        (a < c + c_bytes && c < a + a_bytes)) return -EINVAL;

    int32_t rc = ring_available(ring);
    if (rc) return rc;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->m = m; ctrl->n = n; ctrl->k = k;
    ctrl->a_off = a; ctrl->b_off = b; ctrl->c_off = c;
    ctrl->op = op;
    ctrl->nvfp4_store_shift = store_shift;
    ring_publish(ring);
    return 0;
}

int32_t hexrt_npu_hmx_ring_submit_nvfp4(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                      uint16_t *c, uint32_t m, uint32_t n, uint32_t k) {
    return ring_submit_gemm(ring, HEXRT_HMX_RING_OP_GEMM_NVFP4, m, n, k, a, b, c, 0);
}

int32_t hexrt_npu_hmx_ring_gemm_nvfp4(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                    uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                    hexrt_npu_ring_timing_t *timing) {
    int32_t rc = hexrt_npu_hmx_ring_submit_nvfp4(ring, a, b, c, m, n, k);
    return rc ? rc : hexrt_npu_hmx_ring_wait(ring, timing);
}

static inline uint8_t q4_0_nib(const uint8_t *qs, uint32_t k) {
    return (k < 16U) ? (qs[k] & 0x0FU) : (qs[k - 16U] >> 4);
}

int32_t hexrt_pack_hmx_q4_f16(void *dst, const void *src, uint32_t n, uint32_t k) {
    if (!dst || !src || !n || !k || n % 32 || k % 32) return -EINVAL;
    const uint32_t nt = n / 32, kt = k / 32;
    const uint8_t *raw = (const uint8_t *)src; /* GGML Q4_0: 18B per block (2B f16 d + 16B nibbles) */
    uint8_t *tile = (uint8_t *)dst;
    for (uint32_t ni = 0; ni < nt; ++ni) {
        for (uint32_t ki = 0; ki < kt; ++ki, tile += HEXRT_Q4_F16_TILE_BYTES) {
            uint16_t *scales = (uint16_t *)(tile + 512);
            for (uint32_t nn = 0; nn < 32; ++nn) {
                const uint8_t *blk = raw + ((size_t)(ni * 32 + nn) * kt + ki) * 18U;
                uint16_t d;
                memcpy(&d, blk, 2);
                scales[2 * nn + 0] = d;
                scales[2 * nn + 1] = d;
                const uint8_t *qs = blk + 2;
                for (uint32_t i = 0; i < 4; ++i) {
                    uint8_t *vec = tile + i * 128;
                    uint32_t pp0 = 4 * i + 0, pp1 = 4 * i + 1, pp2 = 4 * i + 2, pp3 = 4 * i + 3;
                    for (uint32_t sub = 0; sub < 2; ++sub) {
                        uint32_t lane = 2 * nn + sub;
                        vec[2 * lane + 0] = (uint8_t)(q4_0_nib(qs, 2 * pp0 + sub) | (q4_0_nib(qs, 2 * pp2 + sub) << 4));
                        vec[2 * lane + 1] = (uint8_t)(q4_0_nib(qs, 2 * pp1 + sub) | (q4_0_nib(qs, 2 * pp3 + sub) << 4));
                    }
                }
            }
        }
    }
    return 0;
}

static uint32_t packed_profile_mode(void) {
    const char *mode = getenv("HEXRT_HMX_PACKED_PROFILE");
    if (mode && strcmp(mode, "serial-dma") == 0) return 2;
    return mode && strcmp(mode, "1") == 0;
}

int32_t hexrt_npu_hmx_ring_submit_q4_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                         uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                         uint32_t panel_override, uint32_t store_shift) {
    if (!ring || !a || !b || !c || !m || !n || !k || n % 32 || k % 32) return -EINVAL;
    const uint32_t rows = (m + 31U) & ~31U;
    const uint64_t a_bytes = (uint64_t)rows * k * 2U;
    const uint64_t c_bytes = (uint64_t)rows * n * 2U;
    const uint64_t b_bytes = (uint64_t)n * (k / 32U) * 20U;
    uint32_t a_off, b_off, c_off;
    if (!hmx_ring_offset_aligned(&ring->maps[2], a, a_bytes, 4096, &a_off) ||
        !hmx_ring_offset_aligned(&ring->maps[1], b, b_bytes, 128, &b_off) ||
        !hmx_ring_offset_aligned(&ring->maps[2], c, c_bytes, 4096, &c_off) ||
        (a_off < c_off + c_bytes && c_off < a_off + a_bytes)) return -EINVAL;
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->m = m; ctrl->n = n; ctrl->k = k;
    ctrl->a_off = a_off; ctrl->b_off = b_off; ctrl->c_off = c_off;
    ctrl->op = HEXRT_HMX_RING_OP_GEMM_Q4_0_F16;
    ctrl->packed_profile = packed_profile_mode();
    ctrl->nvfp4_store_shift = store_shift;
    ctrl->w4_flags = panel_override;
    ring_publish(ring);
    return 0;
}

int32_t hexrt_npu_hmx_ring_gemm_q4_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                       uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                       uint32_t panel_override, uint32_t store_shift,
                                       hexrt_npu_ring_timing_t *timing) {
    int32_t rc = hexrt_npu_hmx_ring_submit_q4_f16(ring, a, b, c, m, n, k, panel_override, store_shift);
    return rc ? rc : hexrt_npu_hmx_ring_wait(ring, timing);
}

int32_t hexrt_npu_hmx_ring_submit_vq2d32_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                           uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                           uint32_t panel_override, uint32_t store_shift) {
    if (!ring || !a || !b || !c || !m || !n || !k || m > UINT32_MAX - 31U || n % 32 ||
        k % HEXRT_VQ2D32_F16_GROUP_K || panel_override % 32 || store_shift > HEXRT_NVFP4_MAX_STORE_SHIFT)
        return -EINVAL;
    const uint32_t rows = (m + 31U) & ~31U;
    const uint64_t a_elems = (uint64_t)rows * k, c_elems = (uint64_t)rows * n;
    const uint64_t b_bytes = (uint64_t)(n / 32U) * (k / HEXRT_VQ2D32_F16_GROUP_K) *
                             HEXRT_VQ2D32_F16_GROUP_BYTES + HEXRT_VQ2D32_F16_METADATA_BYTES;
    uint32_t a_off, b_off, c_off;
    if (a_elems > ring->maps[2].bytes / 2 || c_elems > ring->maps[2].bytes / 2 ||
        !hmx_ring_offset_aligned(&ring->maps[2], a, 2 * a_elems, 4096, &a_off) ||
        !hmx_ring_offset_aligned(&ring->maps[1], b, b_bytes, 128, &b_off) ||
        !hmx_ring_offset_aligned(&ring->maps[2], c, 2 * c_elems, 4096, &c_off) ||
        (a_off < c_off + 2 * c_elems && c_off < a_off + 2 * a_elems)) return -EINVAL;
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->m = m; ctrl->n = n; ctrl->k = k;
    ctrl->a_off = a_off; ctrl->b_off = b_off; ctrl->c_off = c_off;
    ctrl->op = HEXRT_HMX_RING_OP_GEMM_VQ2D32_F16;
    ctrl->packed_profile = packed_profile_mode();
    ctrl->nvfp4_store_shift = store_shift;
    ctrl->w4_flags = panel_override;
    ring_publish(ring);
    return 0;
}

int32_t hexrt_npu_hmx_ring_gemm_vq2d32_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                         uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                         uint32_t panel_override, uint32_t store_shift,
                                         hexrt_npu_ring_timing_t *timing) {
    int32_t rc = hexrt_npu_hmx_ring_submit_vq2d32_f16(ring, a, b, c, m, n, k, panel_override, store_shift);
    return rc ? rc : hexrt_npu_hmx_ring_wait(ring, timing);
}

static uint32_t packed_profile_mode(void);

int32_t hexrt_npu_hmx_ring_submit_flash_attn_f16(hexrt_hmx_ring_t *ring, const uint16_t *q,
                                                 const uint16_t *kt, const uint16_t *v,
                                                 uint16_t *o, uint32_t m_real, uint32_t kv_real,
                                                 uint32_t d, uint32_t row_offset, uint32_t is_causal) {
    if (!ring || !q || !kt || !v || !o || !m_real || !kv_real || !d ||
        m_real > 256U || kv_real > 4096U || (d % 32U) != 0 || d > 256U)
        return -EINVAL;
    const uint32_t m_pad = (m_real + 31U) & ~31U;
    const uint32_t kv_pad = (kv_real + 31U) & ~31U;
    const uint64_t q_bytes = (uint64_t)m_pad * d * 2U;
    const uint64_t kv_bytes = (uint64_t)kv_pad * d * 2U;
    uint32_t q_off, kt_off, v_off, o_off;
    if (!hmx_ring_offset_aligned(&ring->maps[2], q, q_bytes, 2048, &q_off) ||
        !hmx_ring_offset_aligned(&ring->maps[1], kt, kv_bytes, 2048, &kt_off) ||
        !hmx_ring_offset_aligned(&ring->maps[1], v, kv_bytes, 2048, &v_off) ||
        !hmx_ring_offset_aligned(&ring->maps[2], o, q_bytes, 2048, &o_off))
        return -EINVAL;
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->m = m_real;
    ctrl->n = kv_real;
    ctrl->k = d;
    ctrl->a_off = q_off;
    ctrl->b_off = kt_off;
    ctrl->w4_scale_off = v_off;
    ctrl->c_off = o_off;
    ctrl->w4_flags = is_causal ? 1U : 0U;
    ctrl->w4_zp_off = row_offset;
    ctrl->op = HEXRT_HMX_RING_OP_FLASH_ATTN_F16;
    ctrl->packed_profile = packed_profile_mode();
    ctrl->nvfp4_store_shift = 0;
    ring_publish(ring);
    return 0;
}

int32_t hexrt_pack_hmx_q8_f16(void *dst, const void *src, uint32_t n, uint32_t k) {
    if (!dst || !src || !n || !k || n % 32 || k % 32) return -EINVAL;
    const uint32_t nt = n / 32, kt = k / 32;
    const uint8_t *raw = (const uint8_t *)src; /* GGML Q8_0: 34B per block (2B f16 d + 32B int8 qs) */
    uint8_t *tile = (uint8_t *)dst;
    for (uint32_t ni = 0; ni < nt; ++ni) {
        for (uint32_t ki = 0; ki < kt; ++ki, tile += HEXRT_Q8_F16_TILE_BYTES) {
            uint16_t *scales = (uint16_t *)(tile + 1024);
            for (uint32_t nn = 0; nn < 32; ++nn) {
                const uint8_t *blk = raw + ((size_t)(ni * 32 + nn) * kt + ki) * 34U;
                uint16_t d;
                memcpy(&d, blk, 2);
                scales[2 * nn + 0] = d;
                scales[2 * nn + 1] = d;
                const uint8_t *qs = blk + 2;
                for (uint32_t pp = 0; pp < 16; ++pp) {
                    tile[pp * 64 + 2 * nn + 0] = qs[2 * pp + 0];
                    tile[pp * 64 + 2 * nn + 1] = qs[2 * pp + 1];
                }
            }
        }
    }
    return 0;
}

int32_t hexrt_npu_hmx_ring_submit_q8_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                         uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                         uint32_t panel_override, uint32_t store_shift) {
    if (!ring || !a || !b || !c || !m || !n || !k || n % 32 || k % 32) return -EINVAL;
    const uint32_t rows = (m + 31U) & ~31U;
    const uint64_t a_bytes = (uint64_t)rows * k * 2U;
    const uint64_t c_bytes = (uint64_t)rows * n * 2U;
    const uint64_t b_bytes = (uint64_t)n * (k / 32U) * 36U;
    uint32_t a_off, b_off, c_off;
    if (!hmx_ring_offset_aligned(&ring->maps[2], a, a_bytes, 4096, &a_off) ||
        !hmx_ring_offset_aligned(&ring->maps[1], b, b_bytes, 128, &b_off) ||
        !hmx_ring_offset_aligned(&ring->maps[2], c, c_bytes, 4096, &c_off) ||
        (a_off < c_off + c_bytes && c_off < a_off + a_bytes)) return -EINVAL;
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->m = m; ctrl->n = n; ctrl->k = k;
    ctrl->a_off = a_off; ctrl->b_off = b_off; ctrl->c_off = c_off;
    ctrl->op = HEXRT_HMX_RING_OP_GEMM_Q8_0_F16;
    ctrl->nvfp4_store_shift = store_shift;
    ctrl->w4_flags = panel_override;
    ring_publish(ring);
    return 0;
}

int32_t hexrt_npu_hmx_ring_gemm_q8_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                       uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                       uint32_t panel_override, uint32_t store_shift,
                                       hexrt_npu_ring_timing_t *timing) {
    int32_t rc = hexrt_npu_hmx_ring_submit_q8_f16(ring, a, b, c, m, n, k, panel_override, store_shift);
    return rc ? rc : hexrt_npu_hmx_ring_wait(ring, timing);
}

int32_t hexrt_npu_hmx_ring_gemm_nvfp4_scaled(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                            uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                            uint32_t store_shift, hexrt_npu_ring_timing_t *timing) {
    int32_t rc = ring_submit_gemm(ring, HEXRT_HMX_RING_OP_GEMM_NVFP4, m, n, k, a, b, c, store_shift);
    return rc ? rc : hexrt_npu_hmx_ring_wait(ring, timing);
}

static int32_t ring_submit_q8_0(hexrt_hmx_ring_t *ring, const void *a_ptr, const void *b_ptr,
                                const float *a_scales, float *c_ptr, uint32_t m, uint32_t n, uint32_t k,
                                bool common) {
    if (!ring || !m || m > HEXRT_Q8_0_MAX_M || !n || n % 64 || n >= (1U << 22) ||
        !k || k > HEXRT_Q8_0_MAX_K || k % 32 || (common && m < HEXRT_Q8_0_HMX_MIN_M)) return -EINVAL;
    const uint32_t rows = m < HEXRT_Q8_0_HMX_MIN_M ? m : (m + 63) & ~63U;
    const uint32_t groups = common ? 1 : k / 32;
    const uint32_t ab = rows * k, sb = m * groups * sizeof(float);
    const uint64_t cb = (uint64_t)m * n * sizeof(float), bb = (uint64_t)n * (k + 2 * groups);
    uint32_t a, b, s, c;
    if (!hmx_ring_offset_aligned(&ring->maps[2], a_ptr, ab, 128, &a) ||
        !hmx_ring_offset_aligned(&ring->maps[1], b_ptr, bb, 128, &b) ||
        !hmx_ring_offset_aligned(&ring->maps[2], a_scales, sb, 128, &s) ||
        !hmx_ring_offset_aligned(&ring->maps[2], c_ptr, cb, 128, &c) ||
        (a < c + cb && c < a + ab) || (s < c + cb && c < s + sb) ||
        (a < s + sb && s < a + ab)) return -EINVAL;
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->m = m; ctrl->n = n; ctrl->k = k;
    ctrl->a_off = a; ctrl->b_off = b; ctrl->c_off = c;
    ctrl->q8_a_scale_off = s;
    ctrl->op = common ? HEXRT_HMX_RING_OP_GEMM_Q8_0_COMMON : HEXRT_HMX_RING_OP_GEMM_Q8_0;
    ring_publish(ring);
    return 0;
}

int32_t hexrt_npu_hmx_ring_submit_q8_0(hexrt_hmx_ring_t *ring, const void *a, const void *b,
                                     const float *a_scales, float *c, uint32_t m, uint32_t n, uint32_t k) {
    return ring_submit_q8_0(ring, a, b, a_scales, c, m, n, k, false);
}

int32_t hexrt_npu_hmx_ring_submit_q8_0_common(hexrt_hmx_ring_t *ring, const void *a, const void *b,
                                            const float *a_scales, float *c, uint32_t m, uint32_t n, uint32_t k) {
    return ring_submit_q8_0(ring, a, b, a_scales, c, m, n, k, true);
}

int32_t hexrt_npu_hmx_ring_gemm_q8_0(hexrt_hmx_ring_t *ring, const void *a, const void *b,
                                   const float *a_scales, float *c, uint32_t m, uint32_t n, uint32_t k,
                                   hexrt_npu_ring_timing_t *timing) {
    int32_t rc = hexrt_npu_hmx_ring_submit_q8_0(ring, a, b, a_scales, c, m, n, k);
    return rc ? rc : hexrt_npu_hmx_ring_wait(ring, timing);
}

int32_t hexrt_npu_hmx_ring_gemm_q8_0_common(hexrt_hmx_ring_t *ring, const void *a, const void *b,
                                          const float *a_scales, float *c, uint32_t m, uint32_t n, uint32_t k,
                                          hexrt_npu_ring_timing_t *timing) {
    int32_t rc = ring_submit_q8_0(ring, a, b, a_scales, c, m, n, k, true);
    return rc ? rc : hexrt_npu_hmx_ring_wait(ring, timing);
}

int32_t hexrt_npu_hmx_ring_submit_moe_nvfp4_arena(hexrt_hmx_ring_t *ring, uint32_t arena,
                                          const uint16_t *x, float *y,
                                          uint32_t m, uint32_t embd, uint32_t ff,
                                          const hexrt_npu_moe_nvfp4_expert_t *experts, uint32_t count) {
    if (!ring || arena >= ring->weight_count || !m || m > HEXRT_HMX_MOE_MAX_TOKENS ||
        !embd || embd > HEXRT_HMX_MOE_MAX_EMBD || embd % HEXRT_NVFP4_TILE_K ||
        !ff || ff > HEXRT_HMX_MOE_MAX_FF || ff % HEXRT_NVFP4_TILE_K ||
        !experts || !count || count > HEXRT_HMX_MOE_MAX_EXPERTS) return -EINVAL;
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    const uint32_t x_bytes = m * embd * sizeof(*x), y_bytes = m * embd * sizeof(*y);
    uint32_t a, c;
    if (!hmx_ring_offset_aligned(&ring->maps[2], x, x_bytes, 128, &a) ||
        !hmx_ring_offset_aligned(&ring->maps[2], y, y_bytes, 128, &c) ||
        (a < c + y_bytes && c < a + x_bytes)) return -EINVAL;

    const uint32_t down_bytes = embd * (ff / HEXRT_NVFP4_TILE_K) * HEXRT_NVFP4_BLOCK_BYTES;
    const uint32_t weights_bytes = ring->maps[arena ? arena + 2 : 1].bytes;
    hexrt_hmx_moe_params_t *params = (void *)(ring->ctrl + 1);
    uint8_t slots[HEXRT_HMX_MOE_MAX_TOKENS] = {0};
    uint8_t seen[HEXRT_HMX_MOE_MAX_TOKENS] = {0};
    uint32_t next = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const hexrt_npu_moe_nvfp4_expert_t *e = &experts[i];
        if (!e->routes || !e->rows || e->rows > m || (e->gate_up_off | e->down_off) % 128 ||
            e->gate_up_off > weights_bytes || 2 * down_bytes > weights_bytes - e->gate_up_off ||
            e->down_off > weights_bytes || down_bytes > weights_bytes - e->down_off ||
            !isfinite(e->gate_up_scale) || !isfinite(e->down_scale)) return -EINVAL;
        for (uint32_t r = 0; r < e->rows; ++r) {
            const hexrt_npu_moe_nvfp4_route_t *route = &e->routes[r];
            if (route->token >= m || route->slot >= HEXRT_HMX_MOE_TOP_K ||
                !isfinite(route->weight * e->down_scale)) return -EINVAL;
            const uint8_t slot_bit = 1U << route->slot;
            if (seen[route->token] == i + 1 || (slots[route->token] & slot_bit)) return -EINVAL;
            seen[route->token] = i + 1;
            slots[route->token] |= slot_bit;
            params->routes[next++] = (hexrt_hmx_moe_route_t){route->token, route->slot, route->weight};
        }
        params->experts[i] = (hexrt_hmx_moe_expert_t){
            e->gate_up_off, e->down_off, e->rows, e->gate_up_scale, e->down_scale,
        };
    }
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->m = m; ctrl->n = embd; ctrl->k = ff;
    ctrl->a_off = a; ctrl->b_off = count; ctrl->c_off = c;
    ctrl->weight_arena = arena;
    ctrl->moe_flags = ring->moe_flags;
    ctrl->op = HEXRT_HMX_RING_OP_MOE_NVFP4;
    ring_publish(ring);
    return 0;
}

int32_t hexrt_npu_hmx_ring_set_moe_flags(hexrt_hmx_ring_t *ring, uint32_t flags) {
    const uint32_t probes = HEXRT_MOE_HVX_DMA_ONLY | HEXRT_MOE_HVX_COMPUTE_ONLY;
    const uint32_t hvx = HEXRT_MOE_FORCE_HVX | HEXRT_MOE_HVX_EXACT | HEXRT_MOE_HVX_I16 | probes;
    const uint32_t hmx = HEXRT_MOE_FORCE_HMX | HEXRT_MOE_HMX_FP8;
    if (!ring || (flags & ~(hvx | hmx)) || (flags & probes) == probes ||
        ((flags & HEXRT_MOE_HVX_I16) && (flags & (HEXRT_MOE_HVX_EXACT | probes))) ||
        ((flags & hmx) && (flags & hvx)))
        return -EINVAL;
    ring->moe_flags = flags;
    return 0;
}

int32_t hexrt_npu_hmx_ring_power(hexrt_hmx_ring_t *ring, uint32_t mode, uint32_t bus_mbps,
                                uint32_t latency_us, hexrt_npu_power_info_t *info) {
    if (!ring || mode >= 2 * HEXRT_POWER_PERF_MODE) return -EINVAL;
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->a_off = mode;
    ctrl->b_off = bus_mbps;
    ctrl->c_off = latency_us;
    ctrl->op = HEXRT_HMX_RING_OP_POWER;
    ring_publish(ring);
    rc = hexrt_npu_hmx_ring_wait(ring, NULL);
    if (!rc && info) {
        *info = (hexrt_npu_power_info_t){
            .core_hz = ctrl->m, .hmx_hz = ctrl->n, .dma_hz = ctrl->k, .failed = ctrl->c_off,
            .max_bus_bw = ctrl->dsp_pcycles, .max_mips = (uint32_t)(ctrl->dsp_qtimer_ticks >> 32),
            .dcvs_enabled = (uint32_t)(ctrl->dsp_qtimer_ticks & 1U),
        };
    }
    return rc;
}

int32_t hexrt_npu_hmx_ring_submit_moe_nvfp4(hexrt_hmx_ring_t *ring, const uint16_t *x, float *y,
    uint32_t m, uint32_t embd, uint32_t ff, const hexrt_npu_moe_nvfp4_expert_t *experts, uint32_t count) {
    return hexrt_npu_hmx_ring_submit_moe_nvfp4_arena(ring, 0, x, y, m, embd, ff, experts, count);
}

int32_t hexrt_npu_hmx_ring_moe_nvfp4(hexrt_hmx_ring_t *ring, const uint16_t *x, float *y,
                                   uint32_t m, uint32_t embd, uint32_t ff,
                                   const hexrt_npu_moe_nvfp4_expert_t *experts, uint32_t count,
                                   hexrt_npu_ring_timing_t *timing) {
    if (timing) *timing = (hexrt_npu_ring_timing_t){0};
    int32_t rc = hexrt_npu_hmx_ring_submit_moe_nvfp4(ring, x, y, m, embd, ff, experts, count);
    return rc ? rc : hexrt_npu_hmx_ring_wait(ring, timing);
}

int32_t hexrt_npu_hmx_ring_submit_f16(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_f16_t *req) {
    if (!req || req->repeats != 1 || req->use_dma64 != 1) return -EINVAL;
    return ring_submit_gemm(ring, HEXRT_HMX_RING_OP_GEMM_F16, req->m, req->n, req->k, req->a, req->b, req->c, 0);
}

int32_t hexrt_npu_hmx_ring_submit_i8(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_i8_t *req) {
    if (!req || req->repeats != 1 || req->use_dma64 != 1) return -EINVAL;
    return ring_submit_gemm(ring, HEXRT_HMX_RING_OP_GEMM_I8, req->m, req->n, req->k, req->a, req->b, req->c, 0);
}

int32_t hexrt_npu_hmx_ring_submit_i8_reuse_a(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_i8_t *req) {
    if (!req || req->repeats != 1 || req->use_dma64 != 1) return -EINVAL;
    return ring_submit_gemm(ring, HEXRT_HMX_RING_OP_GEMM_I8_REUSE_A, req->m, req->n, req->k, req->a, req->b, req->c, 0);
}

int32_t hexrt_npu_hmx_ring_submit_i8_f16(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_i8_t *req) {
    if (!req || req->repeats != 1 || req->use_dma64 != 1 || req->k > HEXRT_HMX_I8_F16_MAX_K) return -EINVAL;
    return ring_submit_gemm(ring, HEXRT_HMX_RING_OP_GEMM_I8_F16, req->m, req->n, req->k, req->a, req->b, req->c, 0);
}

int32_t hexrt_npu_hmx_ring_submit_w4a8(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_w4a8_t *req) {
    if (!ring || !req || ring->cooperative) return -EINVAL;
    const uint32_t m = req->m, n = req->n, k = req->k;
    const bool grouped = req->w_scale || req->w_zp || req->a_scale;
    if (!m || !n || !k || ((m | n) & 63U) || (k & 31U) || k > HEXRT_HMX_W4A8_MAX_K ||
        req->shift > HEXRT_HMX_W4A8_MAX_SHIFT || req->reuse_a > 1 || req->swap > 1 ||
        (grouped && (!req->w_scale || !req->w_zp || !req->a_scale || req->shift || req->swap))) return -EINVAL;

    const uint64_t a_bytes = (uint64_t)m * k, b_bytes = (uint64_t)n * k / 2;
    const uint64_t c_elems = (uint64_t)m * n;
    const uint32_t elem_bytes = grouped ? sizeof(float) : 2;
    if (c_elems > ring->maps[2].bytes / elem_bytes) return -EINVAL;
    const uint64_t c_bytes = c_elems * elem_bytes;
    uint32_t a, b, c, ws = 0, zp = 0, as = 0;
    if (!hmx_ring_offset_bytes(&ring->maps[2], req->a, a_bytes, &a) ||
        !hmx_ring_offset_aligned(&ring->maps[1], req->b, b_bytes, 1024, &b) ||
        !hmx_ring_offset_bytes(&ring->maps[2], req->c, c_bytes, &c) ||
        (a < c + c_bytes && c < a + a_bytes)) return -EINVAL;
    if (grouped) {
        const uint64_t sidecar = b_bytes / 8, as_bytes = (uint64_t)m * sizeof(float);
        if (!hmx_ring_offset_aligned(&ring->maps[1], req->w_scale, sidecar, 128, &ws) ||
            !hmx_ring_offset_aligned(&ring->maps[1], req->w_zp, sidecar, 128, &zp) ||
            !hmx_ring_offset_aligned(&ring->maps[2], req->a_scale, as_bytes, 128, &as) ||
            (ws < b + b_bytes && b < ws + sidecar) || (zp < b + b_bytes && b < zp + sidecar) ||
            (ws < zp + sidecar && zp < ws + sidecar) ||
            (as < a + a_bytes && a < as + as_bytes) || (as < c + c_bytes && c < as + as_bytes))
            return -EINVAL;
    }
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->m = m; ctrl->n = n; ctrl->k = k;
    ctrl->a_off = a; ctrl->b_off = b; ctrl->c_off = c;
    ctrl->op = grouped ? HEXRT_HMX_RING_OP_GEMM_W4A8_GROUPED : HEXRT_HMX_RING_OP_GEMM_W4A8;
    ctrl->w4_flags = (req->reuse_a ? HEXRT_HMX_W4A8_REUSE_A : 0) |
                     (req->swap ? HEXRT_HMX_W4A8_SWAP : 0);
    ctrl->w4_scale_off = ws; ctrl->w4_zp_off = zp; ctrl->w4_a_scale_off = as;
    ctrl->w4_shift = req->shift;
    ring_publish(ring);
    return 0;
}

int32_t hexrt_npu_hmx_ring_gemm(hexrt_hmx_ring_t *ring, hexrt_npu_gemm_f16_t *req) {
    if (!req) return -EINVAL;
    hexrt_npu_ring_timing_t timing = {0};
    int32_t rc = hexrt_npu_hmx_ring_submit_f16(ring, req);
    if (!rc) rc = hexrt_npu_hmx_ring_wait(ring, &timing);
    req->dsp_pcycles = timing.dsp_pcycles;
    req->dsp_qtimer_ticks = timing.dsp_qtimer_ticks;
    req->host_wall_ms = timing.host_wall_ms;
    return req->status = rc;
}

int32_t hexrt_npu_hmx_ring_gemm_i8(hexrt_hmx_ring_t *ring, hexrt_npu_gemm_i8_t *req) {
    if (!req) return -EINVAL;
    hexrt_npu_ring_timing_t timing = {0};
    int32_t rc = hexrt_npu_hmx_ring_submit_i8(ring, req);
    if (!rc) rc = hexrt_npu_hmx_ring_wait(ring, &timing);
    req->dsp_pcycles = timing.dsp_pcycles;
    req->dsp_qtimer_ticks = timing.dsp_qtimer_ticks;
    req->host_wall_ms = timing.host_wall_ms;
    return req->status = rc;
}

static int32_t ring_submit_draft(hexrt_hmx_ring_t *ring, uint32_t op,
                                 uint32_t a, uint32_t b, uint32_t c,
                                 hexrt_npu_ring_timing_t *timing) {
    int32_t rc = ring_available(ring);
    if (rc) return rc;
    hexrt_hmx_ring_ctrl_t *ctrl = ring->ctrl;
    ctrl->a_off = a;
    ctrl->b_off = b;
    ctrl->c_off = c;
    ctrl->op = op;
    ring_publish(ring);
    return hexrt_npu_hmx_ring_wait(ring, timing);
}

int32_t hexrt_npu_hmx_ring_draft_load(hexrt_hmx_ring_t *ring, const int8_t *weights,
                                     hexrt_npu_ring_timing_t *timing) {
    if (timing) *timing = (hexrt_npu_ring_timing_t){0};
    uint32_t b;
    if (!ring || !hmx_ring_offset_bytes(&ring->maps[1], weights, HEXRT_DRAFT_WEIGHT_BYTES, &b))
        return -EINVAL;
    return ring_submit_draft(ring, HEXRT_HMX_RING_OP_DRAFT_LOAD, 0, b, 0, timing);
}

int32_t hexrt_npu_hmx_ring_draft_i8(hexrt_hmx_ring_t *ring, const int8_t *hidden, int32_t *output,
                                   hexrt_npu_ring_timing_t *timing) {
    if (timing) *timing = (hexrt_npu_ring_timing_t){0};
    uint32_t a, c;
    const uint32_t out_bytes = HEXRT_DRAFT_OUTPUTS * sizeof(int32_t);
    if (!ring ||
        !hmx_ring_offset_bytes(&ring->maps[2], hidden, HEXRT_DRAFT_HIDDEN, &a) ||
        !hmx_ring_offset_bytes(&ring->maps[2], output, out_bytes, &c) ||
        (a < c + out_bytes && c < a + HEXRT_DRAFT_HIDDEN)) return -EINVAL;
    return ring_submit_draft(ring, HEXRT_HMX_RING_OP_DRAFT_I8, a, 0, c, timing);
}

int32_t hexrt_npu_hmx_i8_probe(const uint8_t *act, uint32_t act_bytes, const uint8_t *wt,
                               uint32_t wt_bytes, const uint32_t *bias, uint32_t bias_words,
                               const uint32_t *cvt_ctrl, uint32_t n_cvt, uint8_t *out,
                               uint32_t mode, uint32_t act_range, uint32_t wt_range,
                               uint32_t out_range) {
    if (!act || !wt || !cvt_ctrl || !out || (bias_words && !bias)) return -1;
    int rc = ensure_npu_session();
    if (rc != 0) return rc;
    return hexrt_dsp_hmx_i8_probe(g_npu_handle, act, (int)act_bytes, wt, (int)wt_bytes,
                                  bias, (int)bias_words, cvt_ctrl, (int)n_cvt, out,
                                  (int)(n_cvt * 2048), mode, act_range, wt_range, out_range);
}

int32_t hexrt_npu_hmx_v81_probe(const uint8_t *a, uint32_t a_bytes, const uint8_t *b,
                                 uint32_t b_bytes, const uint32_t *bias, uint32_t mode,
                                 uint32_t k_tiles, uint32_t repeats, uint32_t convert,
                                 uint8_t *out, uint64_t *pcycles, uint64_t *qtimer_ticks,
                                 uint32_t *hmx_hz, int32_t *hmx_clock_status) {
    if (!a || !b || !bias || !out || !pcycles || !qtimer_ticks ||
        !hmx_hz || !hmx_clock_status || a_bytes > 65536 || b_bytes > 65536) return -EINVAL;
    int rc = ensure_npu_session();
    if (rc != 0) return rc;
    return hexrt_dsp_hmx_v81_probe(g_npu_handle, a, (int)a_bytes, b, (int)b_bytes,
                                    bias, 256, mode, k_tiles, repeats, convert, out, 16384,
                                    pcycles, qtimer_ticks, hmx_hz, hmx_clock_status);
}

int32_t hexrt_npu_hmx_moe_batch_f16(hexrt_npu_moe_batch_f16_t *req) {
    if (!req) return -1;
    req->status = -1;
    req->dsp_pcycles = 0;
    req->dsp_qtimer_ticks = 0;
    req->host_wall_ms = 0;
    if (!req->a || !req->b || !req->c || req->c == req->a || req->c == req->b ||
        !req->experts || !req->n_experts || req->n_experts > INT_MAX / sizeof(hexrt_dsp_moe_expert_f16) ||
        !req->a_bytes || !req->b_bytes || !req->c_bytes ||
        ((req->a_bytes | req->b_bytes | req->c_bytes) & 1) ||
        req->a_bytes > INT_MAX || req->b_bytes > INT_MAX || req->c_bytes > INT_MAX ||
        hexrt_rpcmem_to_fd((void *)req->a) < 0 || hexrt_rpcmem_to_fd((void *)req->b) < 0 ||
        hexrt_rpcmem_to_fd(req->c) < 0) return -1;

    int rc = ensure_npu_session();
    if (rc != 0) return req->status = rc;

    hexrt_dsp_moe_expert_f16 *experts = malloc(req->n_experts * sizeof(*experts));
    if (!experts) return -1;
    for (uint32_t i = 0; i < req->n_experts; ++i) {
        const hexrt_npu_moe_expert_f16_t *src = &req->experts[i];
        experts[i] = (hexrt_dsp_moe_expert_f16){
            .m_rows = src->m_rows,
            .n_cols = src->n_cols,
            .k_cols = src->k_cols,
            .a_off_bytes = src->a_off_bytes,
            .b_off_bytes = src->b_off_bytes,
            .c_off_bytes = src->c_off_bytes,
        };
    }

    uint64 pcycles = 0, qtimer_ticks = 0;
    double t0 = now_ms();
    rc = hexrt_dsp_hmx_moe_batch_f16(
        g_npu_handle, req->a, (int)(req->a_bytes / 2), req->b, (int)(req->b_bytes / 2),
        req->c, (int)(req->c_bytes / 2), experts, (int)req->n_experts, &pcycles, &qtimer_ticks
    );
    req->host_wall_ms = now_ms() - t0;
    free(experts);
    req->dsp_pcycles = pcycles;
    req->dsp_qtimer_ticks = qtimer_ticks;
    return req->status = rc;
}

int32_t hexrt_npu_release_session(void) {
    release_npu_session();
    return 0;
}

int32_t hexrt_npu_reacquire_session(void) {
    return ensure_npu_session();
}
#else /* HEXRT_CPU_ONLY */
int32_t hexrt_npu_release_session(void) { return 0; }
int32_t hexrt_npu_reacquire_session(void) { return -1; }
void *hexrt_rpcmem_alloc(uint64_t bytes) { (void)bytes; return NULL; }
void hexrt_rpcmem_free(void *ptr) { (void)ptr; }
int32_t hexrt_npu_open(uint64_t *handle) { if (handle) *handle = 0; return -1; }
int32_t hexrt_npu_close(uint64_t handle) { (void)handle; return 0; }
int32_t hexrt_npu_hmx_ring_open(uint64_t handle, const void *weights, uint32_t weights_bytes,
                                void *workspace, uint32_t workspace_bytes, hexrt_hmx_ring_t **out) {
    (void)handle; (void)weights; (void)weights_bytes; (void)workspace; (void)workspace_bytes;
    if (out) *out = NULL;
    return -1;
}
int32_t hexrt_npu_hmx_ring_close(hexrt_hmx_ring_t *ring) { (void)ring; return 0; }
int32_t hexrt_npu_hmx_ring_wait(hexrt_hmx_ring_t *ring, hexrt_npu_ring_timing_t *timing) {
    (void)ring; (void)timing; return -1;
}
int32_t hexrt_pack_hmx_q8_f16(void *dst, const void *src, uint32_t n, uint32_t k) {
    (void)dst; (void)src; (void)n; (void)k; return -1;
}
int32_t hexrt_pack_hmx_q4_f16(void *dst, const void *src, uint32_t n, uint32_t k) {
    (void)dst; (void)src; (void)n; (void)k; return -1;
}
int32_t hexrt_npu_hmx_ring_submit_q8_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                         uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                         uint32_t panel_override, uint32_t store_shift) {
    (void)ring; (void)a; (void)b; (void)c; (void)m; (void)n; (void)k; (void)panel_override; (void)store_shift;
    return -1;
}
int32_t hexrt_npu_hmx_ring_submit_q4_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                         uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                         uint32_t panel_override, uint32_t store_shift) {
    (void)ring; (void)a; (void)b; (void)c; (void)m; (void)n; (void)k; (void)panel_override; (void)store_shift;
    return -1;
}
int32_t hexrt_npu_hmx_ring_submit_i8_f16(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_i8_t *req) {
    (void)ring; (void)req; return -1;
}
int32_t hexrt_npu_hmx_ring_submit_flash_attn_f16(hexrt_hmx_ring_t *ring, const uint16_t *q,
                                                 const uint16_t *kt, const uint16_t *v,
                                                 uint16_t *o, uint32_t m_real, uint32_t kv_real,
                                                 uint32_t d, uint32_t row_offset, uint32_t is_causal) {
    (void)ring; (void)q; (void)kt; (void)v; (void)o; (void)m_real; (void)kv_real; (void)d; (void)row_offset; (void)is_causal;
    return -1;
}
#endif /* HEXRT_CPU_ONLY */
