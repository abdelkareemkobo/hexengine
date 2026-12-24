#define _GNU_SOURCE
/*
 * Narrow Oryon Gen-3 ARM64 ISA micro-leaves (`extern service ArmOryonIsa`).
 * Audited with `hwkb audit --strict`:
 *   - NO global `+sve` (SME isolated per-function with target("+sme") + __arm_locally_streaming)
 *   - NO `-march=native` (Blood forbids `-march=` in c_flags; each micro-leaf pins explicit per-function `__attribute__((target("+...")))`)
 *   - NO spin-pinning on `cpu0` (hardware `wfxt` WFET wait sleeps on cache line with QTimer deadline)
 */

#include <arm_neon.h>
#ifndef __ANDROID__
#include <arm_sme.h>
#elif __ANDROID_API__ < 34
#include <dlfcn.h>
#include <errno.h>
#include <spawn.h>

/* Blood's process layer references this API 34 operation even for an empty cwd. */
int posix_spawn_file_actions_addchdir_np(posix_spawn_file_actions_t *actions, const char *path) {
    typeof(&posix_spawn_file_actions_addchdir_np) fn = dlsym(RTLD_NEXT, "posix_spawn_file_actions_addchdir_np");
    return fn ? fn(actions, path) : ENOSYS;
}
#endif
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

/* 1. Page-cache drop on packed weight tiles (strictly page-aligned interior, never drops shared header/vocab pages). */
int32_t oryon_madv_dontneed(const uint8_t *base, uint64_t off, uint64_t len) {
    if (base == nullptr || len < 4096ULL) return 0;
    const uintptr_t raw_start = (uintptr_t)base + (uintptr_t)off;
    const uintptr_t raw_end = raw_start + (uintptr_t)len;
    if (raw_start < (uintptr_t)base || raw_end < raw_start) return 0;
    const uintptr_t start = (raw_start + 4095ULL) & ~(uintptr_t)4095ULL;
    const uintptr_t end = raw_end & ~(uintptr_t)4095ULL;
    if (end <= start) return 0;
    return (int32_t)madvise((void *)start, (size_t)(end - start), MADV_DONTNEED);
}

/* 2. Unified 19.2 MHz Snapdragon QTimer counter (52.08 ns/tick, shared across Oryon + Hexagon + Adreno). */
uint64_t oryon_qtimer_now(void) {
    uint64_t v = 0;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

/* 3. Gen-2 uses bounded acquire polling. Only Gen-3 has LRCPC3 and WFxT. */
#ifdef __ANDROID__
#define ORYON_WAIT_ISA
#else
#define ORYON_WAIT_ISA __attribute__((target("+rcpc3")))
#endif

typedef enum { WAIT_GE_SEQ, WAIT_EQ, WAIT_NE } oryon_wait_kind;

static inline bool oryon_ready(uint32_t cur, uint32_t want, oryon_wait_kind kind) {
    if (kind == WAIT_GE_SEQ) return (int32_t)(cur - want) >= 0;
    return kind == WAIT_EQ ? cur == want : cur != want;
}

static inline __attribute__((always_inline)) uint32_t oryon_wait_u32(
    const volatile uint32_t *p, uint32_t want, uint32_t ticks, oryon_wait_kind kind
) {
    for (uint32_t spin = 0; spin < 32U; ++spin) {
        const uint32_t cur = __atomic_load_n(p, __ATOMIC_ACQUIRE);
        if (oryon_ready(cur, want, kind)) return cur;
        __asm__ volatile("yield" ::: "memory");
    }
#ifdef __ANDROID__
    (void)ticks; /* Blood checks the overall deadline and RPC liveness between polls. */
#else
    uint32_t cur;
    __asm__ volatile("ldaxr %w0, [%1]" : "=&r"(cur) : "r"(p) : "memory");
    if (oryon_ready(cur, want, kind)) {
        __asm__ volatile("clrex" ::: "memory");
        return cur;
    }
    const uint64_t deadline = oryon_qtimer_now() + ticks;
    __asm__ volatile(".arch_extension wfxt\n\twfet %0" : : "r"(deadline) : "memory");
#endif
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

ORYON_WAIT_ISA uint32_t oryon_wfet_wait_ge_seq(uint64_t addr, uint32_t want, uint32_t ticks) {
    return oryon_wait_u32((const uint32_t *)(uintptr_t)addr, want, ticks, WAIT_GE_SEQ);
}

ORYON_WAIT_ISA uint32_t oryon_wfet_wait_eq(uint64_t addr, uint32_t want, uint32_t ticks) {
    return oryon_wait_u32((const uint32_t *)(uintptr_t)addr, want, ticks, WAIT_EQ);
}

ORYON_WAIT_ISA uint32_t oryon_wfet_wait_ne_u32(const uint32_t *p, uint32_t old, uint32_t ticks) {
    return oryon_wait_u32(p, old, ticks, WAIT_NE);
}

#ifndef __ANDROID__
/* 4. Isolated 512-bit SME outer-product INT8->INT32 16x16 tile (`SVL = 64 B`, `svmopa_za32_s8_m`). */
__attribute__((target("+sme"), noinline))
__arm_locally_streaming __arm_new("za")
void oryon_sme_smopa_i8(
    const int8_t *restrict a_pack,
    const int8_t *restrict b_pack,
    int32_t *restrict c_out,
    uint64_t k4
) {
    const svbool_t pt = svptrue_b8();
    const svbool_t pt32 = svptrue_b32();
    svzero_za();
    for (uint64_t k = 0; k < k4; ++k) {
        const svint8_t va = svld1_s8(pt, a_pack + k * 64ULL);
        const svint8_t vb = svld1_s8(pt, b_pack + k * 64ULL);
        svmopa_za32_s8_m(0, pt, pt, va, vb);
    }
    for (uint32_t r = 0; r < 16U; ++r) {
        svst1_hor_za32(0, r, pt32, c_out + (uint64_t)r * 16ULL);
    }
}

/* 5. Isolated 512-bit SME outer-product FP32 16x16 tile (`svmopa_za32_f32_m`). */
__attribute__((target("+sme"), noinline))
__arm_locally_streaming __arm_new("za")
void oryon_sme_fmopa_f32(
    const float *restrict a_pack,
    const float *restrict b_pack,
    float *restrict c_out,
    uint64_t k
) {
    const svbool_t pt32 = svptrue_b32();
    svzero_za();
    for (uint64_t t = 0; t < k; ++t) {
        const svfloat32_t va = svld1_f32(pt32, a_pack + t * 16ULL);
        const svfloat32_t vb = svld1_f32(pt32, b_pack + t * 16ULL);
        svmopa_za32_f32_m(0, pt32, pt32, va, vb);
    }
    for (uint32_t r = 0; r < 16U; ++r) {
        svst1_hor_za32(0, r, pt32, c_out + (uint64_t)r * 16ULL);
    }
}

#endif

/* 6. Inline `i8mm` 2x2 matrix multiply (`SMMLA` / `USMMLA`, zero streaming overhead). */
__attribute__((target("+i8mm")))
void oryon_i8mm_smmla(const int8_t *restrict a, const int8_t *restrict b, int32_t *restrict c, uint64_t k8) {
    int32x4_t acc = vdupq_n_s32(0);
    for (uint64_t k = 0; k < k8; ++k) {
        acc = vmmlaq_s32(acc, vld1q_s8(a + k * 16ULL), vld1q_s8(b + k * 16ULL));
    }
    vst1q_s32(c, acc);
}

__attribute__((target("+i8mm")))
void oryon_i8mm_usmmla(const uint8_t *restrict a, const int8_t *restrict b, int32_t *restrict c, uint64_t k8) {
    int32x4_t acc = vdupq_n_s32(0);
    for (uint64_t k = 0; k < k8; ++k) {
        acc = vusmmlaq_s32(acc, vld1q_u8(a + k * 16ULL), vld1q_s8(b + k * 16ULL));
    }
    vst1q_s32(c, acc);
}

/* 7. Native `bf16` dot product (`BFDOT`, 8 pairs/op). */
__attribute__((target("+bf16")))
float oryon_bf16_dot_f32(const uint16_t *restrict a, const uint16_t *restrict b, uint64_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint64_t i = 0;
    for (; i + 8ULL <= n; i += 8ULL) {
        const bfloat16x8_t va = vreinterpretq_bf16_u16(vld1q_u16(a + i));
        const bfloat16x8_t vb = vreinterpretq_bf16_u16(vld1q_u16(b + i));
        acc = vbfdotq_f32(acc, va, vb);
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) {
        const uint32_t ua = (uint32_t)a[i] << 16U;
        const uint32_t ub = (uint32_t)b[i] << 16U;
        float fa = 0.0f, fb = 0.0f;
        __builtin_memcpy(&fa, &ua, 4);
        __builtin_memcpy(&fb, &ub, 4);
        sum += fa * fb;
    }
    return sum;
}

/* 8. Hardware `fcma` complex multiply-accumulate for RoPE (`(x0 + i*x1)*(cos + i*sin)`).
 * Clang 23's <arm_neon.h> gates `vcmlaq_f32` on `v8.3a`, so pin `arch=armv8.6-a+fcma` (never downgrades Oryon ISA!). */
__attribute__((target("arch=armv8.6-a+fcma")))
void oryon_fcma_rope_f32(const float *restrict x, const float *restrict cs, float *restrict out, uint64_t n_pairs) {
    uint64_t p = 0;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; p + 2ULL <= n_pairs; p += 2ULL) {
        const float32x4_t vx = vld1q_f32(x + p * 2ULL);
        const float32x4_t vc = vld1q_f32(cs + p * 2ULL);
        const float32x4_t r = vcmlaq_rot90_f32(vcmlaq_f32(zero, vx, vc), vx, vc);
        vst1q_f32(out + p * 2ULL, r);
    }
    for (; p < n_pairs; ++p) {
        const float x0 = x[p * 2ULL], x1 = x[p * 2ULL + 1ULL];
        const float c = cs[p * 2ULL], s = cs[p * 2ULL + 1ULL];
        out[p * 2ULL] = x0 * c - x1 * s;
        out[p * 2ULL + 1ULL] = x0 * s + x1 * c;
    }
}

/* 9. Hardware `rpres` / NEON pipelined FRSQRTE / FRECPE + NR refinement -> full IEEE FP32 (< 1e-6, FPCR.AH-safe). */
void oryon_rpres_rsqrt_f32(const float *restrict src, float *restrict dst, uint64_t n) {
    uint64_t i = 0;
    for (; i + 4ULL <= n; i += 4ULL) {
        const float32x4_t x = vld1q_f32(src + i);
        float32x4_t y = vrsqrteq_f32(x);
        y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(x, y), y));
        y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(x, y), y));
        vst1q_f32(dst + i, y);
    }
    for (; i < n; ++i) {
        const float32x4_t x = vdupq_n_f32(src[i]);
        float32x4_t y = vrsqrteq_f32(x);
        y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(x, y), y));
        y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(x, y), y));
        dst[i] = vgetq_lane_f32(y, 0);
    }
}

void oryon_rpres_recip_f32(const float *restrict src, float *restrict dst, uint64_t n) {
    uint64_t i = 0;
    for (; i + 4ULL <= n; i += 4ULL) {
        const float32x4_t x = vld1q_f32(src + i);
        float32x4_t y = vrecpeq_f32(x);
        y = vmulq_f32(y, vrecpsq_f32(x, y));
        y = vmulq_f32(y, vrecpsq_f32(x, y));
        vst1q_f32(dst + i, y);
    }
    for (; i < n; ++i) {
        const float32x4_t x = vdupq_n_f32(src[i]);
        float32x4_t y = vrecpeq_f32(x);
        y = vmulq_f32(y, vrecpsq_f32(x, y));
        y = vmulq_f32(y, vrecpsq_f32(x, y));
        dst[i] = vgetq_lane_f32(y, 0);
    }
}

/* 10. ARM64 cache-maintenance & outer-shareable memory barrier micro-leaves (for DMA-coherent UMA mailbox). */
void oryon_dc_clean(uint64_t addr, uint64_t off, uint64_t len) {
    if (addr == 0ULL || len == 0ULL) return;
    const uintptr_t raw = (uintptr_t)addr + (uintptr_t)off;
    const uintptr_t end = raw + (uintptr_t)len;
    if (raw < (uintptr_t)addr || end < raw) return;
    for (uintptr_t p = raw & ~(uintptr_t)63U; p < end; p += 64U) {
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

void oryon_dc_inval(uint64_t addr, uint64_t off, uint64_t len) {
    if (addr == 0ULL || len == 0ULL) return;
    const uintptr_t raw = (uintptr_t)addr + (uintptr_t)off;
    const uintptr_t end = raw + (uintptr_t)len;
    if (raw < (uintptr_t)addr || end < raw) return;
    for (uintptr_t p = raw & ~(uintptr_t)63U; p < end; p += 64U) {
        __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

void oryon_dmb_publish_u32(uint64_t addr, uint64_t off, uint32_t val) {
    if (addr == 0ULL) return;
    __asm__ volatile("dmb osh" ::: "memory");
    __asm__ volatile("dsb sy" ::: "memory");
    __atomic_store_n((volatile uint32_t *)((uint8_t *)(uintptr_t)addr + off), val, __ATOMIC_RELEASE);
}

uint32_t oryon_load_u32_acq(uint64_t addr, uint64_t off) {
    if (addr == 0ULL) return 0U;
    return __atomic_load_n((const volatile uint32_t *)((const uint8_t *)(uintptr_t)addr + off), __ATOMIC_ACQUIRE);
}

void oryon_store_u32_rel(uint64_t addr, uint64_t off, uint32_t val) {
    if (addr == 0ULL) return;
    __atomic_store_n((volatile uint32_t *)((uint8_t *)(uintptr_t)addr + off), val, __ATOMIC_RELEASE);
}

/* 11. Process-wide atomic session guard & dlopen handle cache (ZERO FastRPC headers or SDK types). */
static uint32_t g_oryon_cdsp_lock = 0U;
static uint64_t g_oryon_dl_cache = 0ULL;
static uint32_t g_oryon_dsp_path_once = 0U;

int32_t oryon_dsp_path_once(void) {
    return __atomic_exchange_n(&g_oryon_dsp_path_once, 1U, __ATOMIC_ACQ_REL) == 0U ? 1 : 0;
}

int32_t oryon_cdsp_try_lock(void) {
    uint32_t expected = 0U;
    return __atomic_compare_exchange_n(&g_oryon_cdsp_lock, &expected, 1U, 0,
                                       __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) ? 0 : -16;
}

void oryon_cdsp_unlock(void) {
    __atomic_store_n(&g_oryon_cdsp_lock, 0U, __ATOMIC_RELEASE);
}

uint64_t oryon_dl_cache_get(void) {
    return __atomic_load_n(&g_oryon_dl_cache, __ATOMIC_ACQUIRE);
}

uint64_t oryon_dl_cache_cas(uint64_t expected, uint64_t desired) {
    uint64_t cur = expected;
    if (__atomic_compare_exchange_n(&g_oryon_dl_cache, &cur, desired, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        return desired;
    }
    return cur;
}

/* 12. Generic ABI indirect-call trampolines (ZERO FastRPC headers/types; Blood owns dlopen/dlsym & QAIC marshaling). */
void oryon_call_v(uint64_t fp) {
    if (fp != 0ULL) ((void (*)(void))(uintptr_t)fp)();
}

void oryon_call_vp(uint64_t fp, uint64_t a0) {
    if (fp != 0ULL) ((void (*)(void *))(uintptr_t)fp)((void *)(uintptr_t)a0);
}

int32_t oryon_call_ip(uint64_t fp, uint64_t a0) {
    return fp != 0ULL ? ((int32_t (*)(void *))(uintptr_t)fp)((void *)(uintptr_t)a0) : -2;
}

uint64_t oryon_call_p_iui(uint64_t fp, int32_t a0, uint32_t a1, int32_t a2) {
    return fp != 0ULL ? (uint64_t)(uintptr_t)((void *(*)(int32_t, uint32_t, int32_t))(uintptr_t)fp)(a0, a1, a2) : 0ULL;
}

int32_t oryon_call_i_upu(uint64_t fp, uint32_t a0, const uint32_t *a1, uint32_t a2) {
    return fp != 0ULL ? ((int32_t (*)(uint32_t, const void *, uint32_t))(uintptr_t)fp)(a0, a1, a2) : -2;
}

int32_t oryon_call_i_sp(uint64_t fp, const char *a0, uint64_t *a1) {
    return fp != 0ULL ? ((int32_t (*)(const char *, uint64_t *))(uintptr_t)fp)(a0, a1) : -2;
}

int32_t oryon_call_i_u64(uint64_t fp, uint64_t a0) {
    return fp != 0ULL ? ((int32_t (*)(uint64_t))(uintptr_t)fp)(a0) : -2;
}

int32_t oryon_call_i_u64_u32_p(uint64_t fp, uint64_t a0, uint32_t a1, uint64_t *a2) {
    return fp != 0ULL ? ((int32_t (*)(uint64_t, uint32_t, void *))(uintptr_t)fp)(a0, a1, a2) : -2;
}

int32_t oryon_call_i_u64_u32_null(uint64_t fp, uint64_t a0, uint32_t a1) {
    return fp != 0ULL ? ((int32_t (*)(uint64_t, uint32_t, void *))(uintptr_t)fp)(a0, a1, nullptr) : -2;
}

int32_t oryon_call_i_iiu64iu64i(uint64_t fp, int32_t a0, int32_t a1, uint64_t a2, int32_t a3, uint64_t a4, int32_t a5) {
    return fp != 0ULL
        ? ((int32_t (*)(int32_t, int32_t, void *, int32_t, size_t, int32_t))(uintptr_t)fp)(a0, a1, (void *)(uintptr_t)a2, a3, (size_t)a4, a5)
        : -2;
}

int32_t oryon_call_i_iiu64u64(uint64_t fp, int32_t a0, int32_t a1, uint64_t a2, uint64_t a3) {
    return fp != 0ULL
        ? ((int32_t (*)(int32_t, int32_t, void *, size_t))(uintptr_t)fp)(a0, a1, (void *)(uintptr_t)a2, (size_t)a3)
        : -2;
}

/* 13. Generic OS pthread runner for a blocking RPC invoke(handle, scalar, pra) loop. */
typedef struct {
    void  *pv;
    size_t len;
} oryon_rpc_buf_t;

static_assert(sizeof(oryon_rpc_buf_t) == 16U);

typedef int (*oryon_rpc_invoke_fn)(uint64_t handle, uint32_t scalar, oryon_rpc_buf_t *pra);

typedef struct {
    oryon_rpc_invoke_fn invoke_fn;
    uint64_t            handle;
    uint32_t            scalar;
    pthread_t           th;
    int                 alive;
    int                 rc;
} oryon_serve_t;

static int oryon_serve_join(oryon_serve_t *s, int seconds) {
    struct timespec deadline;
#ifdef __ANDROID__
    /* Bionic has no pthread_timedjoin_np. Wait for the RPC to return before joining. */
    clock_gettime(CLOCK_MONOTONIC, &deadline);
    deadline.tv_sec += seconds;
    while (__atomic_load_n(&s->alive, __ATOMIC_ACQUIRE)) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (now.tv_sec > deadline.tv_sec ||
            (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec)) return -1;
        usleep(1000);
    }
    return pthread_join(s->th, nullptr);
#else
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += seconds;
    return pthread_timedjoin_np(s->th, nullptr, &deadline);
#endif
}

static void *oryon_serve_main(void *arg) {
    oryon_serve_t *s = (oryon_serve_t *)arg;
    uint32_t steps_done = 0U;
    oryon_rpc_buf_t pra[1] = { { .pv = &steps_done, .len = sizeof(steps_done) } };
    s->rc = s->invoke_fn(s->handle, s->scalar, pra);
    __atomic_store_n(&s->alive, 0, __ATOMIC_RELEASE);
    return nullptr;
}

uint64_t oryon_serve_spawn(
    uint64_t invoke_fp,
    uint64_t handle,
    uint32_t scalar,
    uint64_t mbox_addr,
    uint64_t serving_off,
    uint64_t stop_off
) {
    if (invoke_fp == 0ULL || handle == 0ULL || mbox_addr == 0ULL) return 0ULL;
    oryon_serve_t *s = (oryon_serve_t *)calloc(1U, sizeof(*s));
    if (s == nullptr) return 0ULL;
    s->invoke_fn = (oryon_rpc_invoke_fn)(uintptr_t)invoke_fp;
    s->handle = handle;
    s->scalar = scalar;
    s->alive = 1;
    if (pthread_create(&s->th, nullptr, oryon_serve_main, s) != 0) {
        free(s);
        return 0ULL;
    }
    for (int i = 0; i < 200000; ++i) {
        if (oryon_load_u32_acq(mbox_addr, serving_off) != 0U) return (uint64_t)(uintptr_t)s;
        if (__atomic_load_n(&s->alive, __ATOMIC_ACQUIRE) == 0) break;
        usleep(50U);
    }
    oryon_store_u32_rel(mbox_addr, stop_off, 1U);
    if (oryon_serve_join(s, 5) == 0) {
        oryon_store_u32_rel(mbox_addr, stop_off, 0U);
        free(s);
    }
    return 0ULL;
}

int32_t oryon_serve_alive(uint64_t serve_ctx) {
    if (serve_ctx == 0ULL) return 0;
    const oryon_serve_t *s = (const oryon_serve_t *)(uintptr_t)serve_ctx;
    return __atomic_load_n(&s->alive, __ATOMIC_ACQUIRE);
}

int32_t oryon_serve_stop(uint64_t serve_ctx, uint64_t mbox_addr, uint64_t stop_off) {
    if (serve_ctx == 0ULL) return 0;
    oryon_serve_t *s = (oryon_serve_t *)(uintptr_t)serve_ctx;
    oryon_store_u32_rel(mbox_addr, stop_off, 1U);
    if (oryon_serve_join(s, 15) != 0) return -1;
    oryon_store_u32_rel(mbox_addr, stop_off, 0U);
    free(s);
    return 0;
}

#ifndef __ANDROID__
/* ============================================================================
 * 14. Oryon Gen-3 512-bit ARM SME (`SVL = 64 B`, 4x `16x16` ZA tiles) + `rpres`
 *     Pure stateless tile kernels — safe to call concurrently from 1T, 12T, or
 *     ALL 18C (`cpu0-17`, e.g. Blood's `SoCWorkerPool`) with zero heap allocs!
 *     - Hardware ZA horizontal-load -> vertical-store (`svld1_hor_za32` +
 *       `svst1_ver_za32`) packs arbitrary row-major `A` & `B_t` on the fly.
 *     - Zero `memset`-idiom loops inside streaming mode (avoids `__arm_sc_memset`).
 *     - Exported under both `blood_*` and `oryon_*` names for Blood FFI.
 * ============================================================================ */

__attribute__((target("+sme")))
static inline void sme_pack_f32_panel16(
    const float *restrict src,
    int ld,
    float *restrict dst,
    int mr,
    int klen
) __arm_streaming __arm_inout("za") {
    const svbool_t pt32 = svptrue_b32();
    int k = 0;
    if (mr == 16) {
        for (; k + 64 <= klen; k += 64) {
            for (int r = 0; r < 16; ++r) {
                const float *row = src + (size_t)r * (size_t)ld + k;
                svld1_hor_za32(0, (uint32_t)r, pt32, row);
                svld1_hor_za32(1, (uint32_t)r, pt32, row + 16);
                svld1_hor_za32(2, (uint32_t)r, pt32, row + 32);
                svld1_hor_za32(3, (uint32_t)r, pt32, row + 48);
            }
            for (int t = 0; t < 16; ++t) {
                svst1_ver_za32(0, (uint32_t)t, pt32, dst + (size_t)(k + t) * 16U);
                svst1_ver_za32(1, (uint32_t)t, pt32, dst + (size_t)(k + 16 + t) * 16U);
                svst1_ver_za32(2, (uint32_t)t, pt32, dst + (size_t)(k + 32 + t) * 16U);
                svst1_ver_za32(3, (uint32_t)t, pt32, dst + (size_t)(k + 48 + t) * 16U);
            }
        }
        for (; k < klen; k += 16) {
            const int kt = (klen - k < 16) ? (klen - k) : 16;
            const svbool_t pg_k = svwhilelt_b32(0, kt);
            for (int r = 0; r < 16; ++r) {
                svld1_hor_za32(0, (uint32_t)r, pg_k, src + (size_t)r * (size_t)ld + k);
            }
            for (int t = 0; t < kt; ++t) {
                svst1_ver_za32(0, (uint32_t)t, pt32, dst + (size_t)(k + t) * 16U);
            }
        }
    } else {
        for (; k < klen; k += 16) {
            const int kt = (klen - k < 16) ? (klen - k) : 16;
            const svbool_t pg_k = svwhilelt_b32(0, kt);
            svzero_za();
            for (int r = 0; r < mr; ++r) {
                svld1_hor_za32(0, (uint32_t)r, pg_k, src + (size_t)r * (size_t)ld + k);
            }
            for (int t = 0; t < kt; ++t) {
                svst1_ver_za32(0, (uint32_t)t, pt32, dst + (size_t)(k + t) * 16U);
            }
        }
    }
}

/* 2x2 (`32x32`) FP32 outer-product tile (`ZA0..ZA3`) with fused C reload, bias, and ReLU. */
__attribute__((target("+sme")))
static inline void sme_sgemm_tile_32x32(
    const float *restrict a0,
    const float *restrict a1,
    const float *restrict b0,
    const float *restrict b1,
    const float *restrict bias,
    float *restrict C,
    int ldc,
    int m0,
    int n0,
    int mr,
    int nr,
    int klen,
    int first_k,
    int last_k,
    int apply_relu
) __arm_streaming __arm_inout("za") {
    const svbool_t pt32 = svptrue_b32();
    const int mr0 = mr < 16 ? mr : 16;
    const int mr1 = mr > 16 ? mr - 16 : 0;
    const int nr0 = nr < 16 ? nr : 16;
    const int nr1 = nr > 16 ? nr - 16 : 0;
    const svbool_t pm0 = svwhilelt_b32(0, mr0);
    const svbool_t pm1 = svwhilelt_b32(0, mr1);
    const svbool_t pn0 = svwhilelt_b32(0, nr0);
    const svbool_t pn1 = svwhilelt_b32(0, nr1);

    if (first_k) {
        svzero_za();
    } else {
        for (int r = 0; r < mr0; ++r) {
            const float *crow = C + (size_t)(m0 + r) * (size_t)ldc + n0;
            svld1_hor_za32(0, (uint32_t)r, pn0, crow);
            if (nr1 > 0) svld1_hor_za32(1, (uint32_t)r, pn1, crow + 16);
        }
        for (int r = 0; r < mr1; ++r) {
            const float *crow = C + (size_t)(m0 + 16 + r) * (size_t)ldc + n0;
            svld1_hor_za32(2, (uint32_t)r, pn0, crow);
            if (nr1 > 0) svld1_hor_za32(3, (uint32_t)r, pn1, crow + 16);
        }
    }

    if (mr1 > 0 && nr1 > 0) {
        int t = 0;
        for (; t + 2 <= klen; t += 2) {
            const svfloat32_t va0 = svld1_f32(pt32, a0 + (size_t)t * 16U);
            const svfloat32_t vb0 = svld1_f32(pt32, b0 + (size_t)t * 16U);
            const svfloat32_t va1 = svld1_f32(pt32, a1 + (size_t)t * 16U);
            const svfloat32_t vb1 = svld1_f32(pt32, b1 + (size_t)t * 16U);
            svmopa_za32_f32_m(0, pm0, pn0, va0, vb0);
            svmopa_za32_f32_m(1, pm0, pn1, va0, vb1);
            svmopa_za32_f32_m(2, pm1, pn0, va1, vb0);
            svmopa_za32_f32_m(3, pm1, pn1, va1, vb1);

            const svfloat32_t va0_1 = svld1_f32(pt32, a0 + (size_t)(t + 1) * 16U);
            const svfloat32_t vb0_1 = svld1_f32(pt32, b0 + (size_t)(t + 1) * 16U);
            const svfloat32_t va1_1 = svld1_f32(pt32, a1 + (size_t)(t + 1) * 16U);
            const svfloat32_t vb1_1 = svld1_f32(pt32, b1 + (size_t)(t + 1) * 16U);
            svmopa_za32_f32_m(0, pm0, pn0, va0_1, vb0_1);
            svmopa_za32_f32_m(1, pm0, pn1, va0_1, vb1_1);
            svmopa_za32_f32_m(2, pm1, pn0, va1_1, vb0_1);
            svmopa_za32_f32_m(3, pm1, pn1, va1_1, vb1_1);
        }
        for (; t < klen; ++t) {
            const svfloat32_t va0 = svld1_f32(pt32, a0 + (size_t)t * 16U);
            const svfloat32_t vb0 = svld1_f32(pt32, b0 + (size_t)t * 16U);
            const svfloat32_t va1 = svld1_f32(pt32, a1 + (size_t)t * 16U);
            const svfloat32_t vb1 = svld1_f32(pt32, b1 + (size_t)t * 16U);
            svmopa_za32_f32_m(0, pm0, pn0, va0, vb0);
            svmopa_za32_f32_m(1, pm0, pn1, va0, vb1);
            svmopa_za32_f32_m(2, pm1, pn0, va1, vb0);
            svmopa_za32_f32_m(3, pm1, pn1, va1, vb1);
        }
    } else {
        for (int t = 0; t < klen; ++t) {
            const svfloat32_t va0 = svld1_f32(pt32, a0 + (size_t)t * 16U);
            const svfloat32_t vb0 = svld1_f32(pt32, b0 + (size_t)t * 16U);
            svmopa_za32_f32_m(0, pm0, pn0, va0, vb0);
            if (nr1 > 0) {
                const svfloat32_t vb1 = svld1_f32(pt32, b1 + (size_t)t * 16U);
                svmopa_za32_f32_m(1, pm0, pn1, va0, vb1);
            }
            if (mr1 > 0) {
                const svfloat32_t va1 = svld1_f32(pt32, a1 + (size_t)t * 16U);
                svmopa_za32_f32_m(2, pm1, pn0, va1, vb0);
                if (nr1 > 0) {
                    const svfloat32_t vb1 = svld1_f32(pt32, b1 + (size_t)t * 16U);
                    svmopa_za32_f32_m(3, pm1, pn1, va1, vb1);
                }
            }
        }
    }

    if (last_k && (bias != nullptr || apply_relu)) {
        const svfloat32_t vzero = svdup_n_f32(0.0f);
        const svfloat32_t vbias0 = bias ? svld1_f32(pn0, bias + n0) : vzero;
        const svfloat32_t vbias1 = (bias && nr1 > 0) ? svld1_f32(pn1, bias + n0 + 16) : vzero;
        for (int r = 0; r < mr0; ++r) {
            float *crow = C + (size_t)(m0 + r) * (size_t)ldc + n0;
            svfloat32_t v0 = svread_hor_za32_f32_m(vzero, pn0, 0, (uint32_t)r);
            if (bias) v0 = svadd_f32_x(pn0, v0, vbias0);
            if (apply_relu) v0 = svmax_n_f32_x(pn0, v0, 0.0f);
            svst1_f32(pn0, crow, v0);
            if (nr1 > 0) {
                svfloat32_t v1 = svread_hor_za32_f32_m(vzero, pn1, 1, (uint32_t)r);
                if (bias) v1 = svadd_f32_x(pn1, v1, vbias1);
                if (apply_relu) v1 = svmax_n_f32_x(pn1, v1, 0.0f);
                svst1_f32(pn1, crow + 16, v1);
            }
        }
        for (int r = 0; r < mr1; ++r) {
            float *crow = C + (size_t)(m0 + 16 + r) * (size_t)ldc + n0;
            svfloat32_t v2 = svread_hor_za32_f32_m(vzero, pn0, 2, (uint32_t)r);
            if (bias) v2 = svadd_f32_x(pn0, v2, vbias0);
            if (apply_relu) v2 = svmax_n_f32_x(pn0, v2, 0.0f);
            svst1_f32(pn0, crow, v2);
            if (nr1 > 0) {
                svfloat32_t v3 = svread_hor_za32_f32_m(vzero, pn1, 3, (uint32_t)r);
                if (bias) v3 = svadd_f32_x(pn1, v3, vbias1);
                if (apply_relu) v3 = svmax_n_f32_x(pn1, v3, 0.0f);
                svst1_f32(pn1, crow + 16, v3);
            }
        }
    } else {
        for (int r = 0; r < mr0; ++r) {
            float *crow = C + (size_t)(m0 + r) * (size_t)ldc + n0;
            svst1_hor_za32(0, (uint32_t)r, pn0, crow);
            if (nr1 > 0) svst1_hor_za32(1, (uint32_t)r, pn1, crow + 16);
        }
        for (int r = 0; r < mr1; ++r) {
            float *crow = C + (size_t)(m0 + 16 + r) * (size_t)ldc + n0;
            svst1_hor_za32(2, (uint32_t)r, pn0, crow);
            if (nr1 > 0) svst1_hor_za32(3, (uint32_t)r, pn1, crow + 16);
        }
    }
}

/* 1x4 (`16x64`) FP32 outer-product tile (`ZA0..ZA3`) — keeps all 4 ZA tiles saturated when `mr <= 16`. */
__attribute__((target("+sme")))
static inline void sme_sgemm_tile_16x64(
    const float *restrict a0,
    const float *restrict b_panel,
    const float *restrict bias,
    float *restrict C,
    int ldc,
    int m0,
    int n0,
    int mr,
    int nr,
    int klen,
    int first_k,
    int last_k,
    int apply_relu
) __arm_streaming __arm_inout("za") {
    const svbool_t pt32 = svptrue_b32();
    const size_t strip_f = (size_t)klen * 16U;
    const int n0_c = nr < 16 ? nr : 16;
    const int n1_c = nr > 16 ? (nr - 16 < 16 ? nr - 16 : 16) : 0;
    const int n2_c = nr > 32 ? (nr - 32 < 16 ? nr - 32 : 16) : 0;
    const int n3_c = nr > 48 ? (nr - 48 < 16 ? nr - 48 : 16) : 0;
    const svbool_t pm0 = svwhilelt_b32(0, mr);
    const svbool_t pn0 = svwhilelt_b32(0, n0_c);
    const svbool_t pn1 = svwhilelt_b32(0, n1_c);
    const svbool_t pn2 = svwhilelt_b32(0, n2_c);
    const svbool_t pn3 = svwhilelt_b32(0, n3_c);

    if (first_k) {
        svzero_za();
    } else {
        for (int r = 0; r < mr; ++r) {
            const float *crow = C + (size_t)(m0 + r) * (size_t)ldc + n0;
            svld1_hor_za32(0, (uint32_t)r, pn0, crow);
            if (n1_c > 0) svld1_hor_za32(1, (uint32_t)r, pn1, crow + 16);
            if (n2_c > 0) svld1_hor_za32(2, (uint32_t)r, pn2, crow + 32);
            if (n3_c > 0) svld1_hor_za32(3, (uint32_t)r, pn3, crow + 48);
        }
    }

    const float *b0 = b_panel;
    const float *b1 = (n1_c > 0) ? b_panel + 1U * strip_f : b0;
    const float *b2 = (n2_c > 0) ? b_panel + 2U * strip_f : b0;
    const float *b3 = (n3_c > 0) ? b_panel + 3U * strip_f : b0;
    if (n3_c > 0) {
        int t = 0;
        for (; t + 2 <= klen; t += 2) {
            const svfloat32_t va  = svld1_f32(pt32, a0 + (size_t)t * 16U);
            const svfloat32_t vb0 = svld1_f32(pt32, b0 + (size_t)t * 16U);
            const svfloat32_t vb1 = svld1_f32(pt32, b1 + (size_t)t * 16U);
            const svfloat32_t vb2 = svld1_f32(pt32, b2 + (size_t)t * 16U);
            const svfloat32_t vb3 = svld1_f32(pt32, b3 + (size_t)t * 16U);
            svmopa_za32_f32_m(0, pm0, pn0, va, vb0);
            svmopa_za32_f32_m(1, pm0, pn1, va, vb1);
            svmopa_za32_f32_m(2, pm0, pn2, va, vb2);
            svmopa_za32_f32_m(3, pm0, pn3, va, vb3);

            const svfloat32_t va_1  = svld1_f32(pt32, a0 + (size_t)(t + 1) * 16U);
            const svfloat32_t vb0_1 = svld1_f32(pt32, b0 + (size_t)(t + 1) * 16U);
            const svfloat32_t vb1_1 = svld1_f32(pt32, b1 + (size_t)(t + 1) * 16U);
            const svfloat32_t vb2_1 = svld1_f32(pt32, b2 + (size_t)(t + 1) * 16U);
            const svfloat32_t vb3_1 = svld1_f32(pt32, b3 + (size_t)(t + 1) * 16U);
            svmopa_za32_f32_m(0, pm0, pn0, va_1, vb0_1);
            svmopa_za32_f32_m(1, pm0, pn1, va_1, vb1_1);
            svmopa_za32_f32_m(2, pm0, pn2, va_1, vb2_1);
            svmopa_za32_f32_m(3, pm0, pn3, va_1, vb3_1);
        }
        for (; t < klen; ++t) {
            const svfloat32_t va  = svld1_f32(pt32, a0 + (size_t)t * 16U);
            svmopa_za32_f32_m(0, pm0, pn0, va, svld1_f32(pt32, b0 + (size_t)t * 16U));
            svmopa_za32_f32_m(1, pm0, pn1, va, svld1_f32(pt32, b1 + (size_t)t * 16U));
            svmopa_za32_f32_m(2, pm0, pn2, va, svld1_f32(pt32, b2 + (size_t)t * 16U));
            svmopa_za32_f32_m(3, pm0, pn3, va, svld1_f32(pt32, b3 + (size_t)t * 16U));
        }
    } else {
        for (int t = 0; t < klen; ++t) {
            const svfloat32_t va = svld1_f32(pt32, a0 + (size_t)t * 16U);
            svmopa_za32_f32_m(0, pm0, pn0, va, svld1_f32(pt32, b0 + (size_t)t * 16U));
            if (n1_c > 0) svmopa_za32_f32_m(1, pm0, pn1, va, svld1_f32(pt32, b1 + (size_t)t * 16U));
            if (n2_c > 0) svmopa_za32_f32_m(2, pm0, pn2, va, svld1_f32(pt32, b2 + (size_t)t * 16U));
        }
    }

    if (last_k && (bias != nullptr || apply_relu)) {
        const svfloat32_t vzero = svdup_n_f32(0.0f);
        const svfloat32_t vb0 = bias ? svld1_f32(pn0, bias + n0) : vzero;
        const svfloat32_t vb1 = (bias && n1_c > 0) ? svld1_f32(pn1, bias + n0 + 16) : vzero;
        const svfloat32_t vb2 = (bias && n2_c > 0) ? svld1_f32(pn2, bias + n0 + 32) : vzero;
        const svfloat32_t vb3 = (bias && n3_c > 0) ? svld1_f32(pn3, bias + n0 + 48) : vzero;
        for (int r = 0; r < mr; ++r) {
            float *crow = C + (size_t)(m0 + r) * (size_t)ldc + n0;
            svfloat32_t v0 = svread_hor_za32_f32_m(vzero, pn0, 0, (uint32_t)r);
            if (bias) v0 = svadd_f32_x(pn0, v0, vb0);
            if (apply_relu) v0 = svmax_n_f32_x(pn0, v0, 0.0f);
            svst1_f32(pn0, crow, v0);
            if (n1_c > 0) {
                svfloat32_t v1 = svread_hor_za32_f32_m(vzero, pn1, 1, (uint32_t)r);
                if (bias) v1 = svadd_f32_x(pn1, v1, vb1);
                if (apply_relu) v1 = svmax_n_f32_x(pn1, v1, 0.0f);
                svst1_f32(pn1, crow + 16, v1);
            }
            if (n2_c > 0) {
                svfloat32_t v2 = svread_hor_za32_f32_m(vzero, pn2, 2, (uint32_t)r);
                if (bias) v2 = svadd_f32_x(pn2, v2, vb2);
                if (apply_relu) v2 = svmax_n_f32_x(pn2, v2, 0.0f);
                svst1_f32(pn2, crow + 32, v2);
            }
            if (n3_c > 0) {
                svfloat32_t v3 = svread_hor_za32_f32_m(vzero, pn3, 3, (uint32_t)r);
                if (bias) v3 = svadd_f32_x(pn3, v3, vb3);
                if (apply_relu) v3 = svmax_n_f32_x(pn3, v3, 0.0f);
                svst1_f32(pn3, crow + 48, v3);
            }
        }
    } else {
        for (int r = 0; r < mr; ++r) {
            float *crow = C + (size_t)(m0 + r) * (size_t)ldc + n0;
            svst1_hor_za32(0, (uint32_t)r, pn0, crow);
            if (n1_c > 0) svst1_hor_za32(1, (uint32_t)r, pn1, crow + 16);
            if (n2_c > 0) svst1_hor_za32(2, (uint32_t)r, pn2, crow + 32);
            if (n3_c > 0) svst1_hor_za32(3, (uint32_t)r, pn3, crow + 48);
        }
    }
}

/* 14a. 512-bit SME FP32 SGEMM with strided output `ldc`:
 *      `C[M, N] = A[M, K] @ B_t[N, K]^T + bias[N]` (optional ReLU).
 *      Dual-orientation cache blocking (`M >= N` packs `B_t` outer; `M < N` packs `A` outer)
 *      with 160 KiB stack working set (zero malloc, thread-safe for 18C pools). */
__attribute__((target("+sme"), noinline))
__arm_locally_streaming __arm_new("za")
void blood_sme_sgemm_f32_ldc(
    const float *A,
    const float *B_t,
    const float *bias,
    float *C,
    int M,
    int N,
    int K,
    int ldc,
    int apply_relu
) {
    if (A == nullptr || B_t == nullptr || C == nullptr || M <= 0 || N <= 0 || K <= 0 || ldc < N) return;

    alignas(64) float pack_big[32768];  /* 128 KiB: holds 256x128 or 128x256 floats */
    alignas(64) float pack_sm[8192];    /*  32 KiB: holds  64x128 or  32x256 floats */

    if (M >= N) {
        /* Tall / Cohere conv regime (`M >= N`): pack B_t panel outer so B_t is packed once. */
        const int KC = (N <= 128) ? 256 : 128;
        const int NC = (N <= 128) ? 128 : 256;
        for (int k0 = 0; k0 < K; k0 += KC) {
            const int klen = (K - k0 < KC) ? (K - k0) : KC;
            const int first_k = (k0 == 0);
            const int last_k = (k0 + klen >= K);
            const size_t strip_f = (size_t)klen * 16U;

            for (int n0 = 0; n0 < N; n0 += NC) {
                const int nlen = (N - n0 < NC) ? (N - n0) : NC;
                const int n_strips = (nlen + 15) >> 4;
                for (int ns = 0; ns < n_strips; ++ns) {
                    const int nr = (nlen - ns * 16 < 16) ? (nlen - ns * 16) : 16;
                    sme_pack_f32_panel16(B_t + (size_t)(n0 + ns * 16) * (size_t)K + k0, K,
                                         pack_big + (size_t)ns * strip_f, nr, klen);
                }

                for (int m0 = 0; m0 < M; m0 += 32) {
                    const int mr = (M - m0 < 32) ? (M - m0) : 32;
                    const int mr0 = mr < 16 ? mr : 16;
                    const int mr1 = mr > 16 ? mr - 16 : 0;
                    sme_pack_f32_panel16(A + (size_t)m0 * (size_t)K + k0, K, pack_sm, mr0, klen);
                    if (mr1 > 0) {
                        sme_pack_f32_panel16(A + (size_t)(m0 + 16) * (size_t)K + k0, K,
                                             pack_sm + strip_f, mr1, klen);
                        for (int ni = 0; ni < nlen; ni += 32) {
                            const int nr = (nlen - ni < 32) ? (nlen - ni) : 32;
                            const float *b0 = pack_big + (size_t)(ni >> 4) * strip_f;
                            const float *b1 = (nr > 16) ? b0 + strip_f : b0;
                            sme_sgemm_tile_32x32(pack_sm, pack_sm + strip_f, b0, b1,
                                                 bias, C, ldc, m0, n0 + ni, mr, nr, klen,
                                                 first_k, last_k, apply_relu);
                        }
                    } else {
                        for (int ni = 0; ni < nlen; ni += 64) {
                            const int nr = (nlen - ni < 64) ? (nlen - ni) : 64;
                            sme_sgemm_tile_16x64(pack_sm, pack_big + (size_t)(ni >> 4) * strip_f,
                                                 bias, C, ldc, m0, n0 + ni, mr0, nr, klen,
                                                 first_k, last_k, apply_relu);
                        }
                    }
                }
            }
        }
    } else {
        /* Wide / projection regime (`M < N`): pack A panel outer so both A and B_t are packed once. */
        const int KC = 128;
        const int MC = 256;
        for (int k0 = 0; k0 < K; k0 += KC) {
            const int klen = (K - k0 < KC) ? (K - k0) : KC;
            const int first_k = (k0 == 0);
            const int last_k = (k0 + klen >= K);
            const size_t strip_f = (size_t)klen * 16U;

            for (int m0 = 0; m0 < M; m0 += MC) {
                const int mlen = (M - m0 < MC) ? (M - m0) : MC;
                const int m_strips = (mlen + 15) >> 4;
                for (int ms = 0; ms < m_strips; ++ms) {
                    const int mr = (mlen - ms * 16 < 16) ? (mlen - ms * 16) : 16;
                    sme_pack_f32_panel16(A + (size_t)(m0 + ms * 16) * (size_t)K + k0, K,
                                         pack_big + (size_t)ms * strip_f, mr, klen);
                }

                for (int n0 = 0; n0 < N; n0 += 64) {
                    const int nlen = (N - n0 < 64) ? (N - n0) : 64;
                    const int n_strips = (nlen + 15) >> 4;
                    for (int ns = 0; ns < n_strips; ++ns) {
                        const int nr = (nlen - ns * 16 < 16) ? (nlen - ns * 16) : 16;
                        sme_pack_f32_panel16(B_t + (size_t)(n0 + ns * 16) * (size_t)K + k0, K,
                                             pack_sm + (size_t)ns * strip_f, nr, klen);
                    }

                    for (int mi = 0; mi < mlen; mi += 32) {
                        const int mr = (mlen - mi < 32) ? (mlen - mi) : 32;
                        const float *a0 = pack_big + (size_t)(mi >> 4) * strip_f;
                        if (mr <= 16) {
                            sme_sgemm_tile_16x64(a0, pack_sm, bias, C, ldc,
                                                 m0 + mi, n0, mr, nlen, klen,
                                                 first_k, last_k, apply_relu);
                        } else {
                            const float *a1 = a0 + strip_f;
                            for (int ni = 0; ni < nlen; ni += 32) {
                                const int nr = (nlen - ni < 32) ? (nlen - ni) : 32;
                                const float *b0 = pack_sm + (size_t)(ni >> 4) * strip_f;
                                const float *b1 = (nr > 16) ? b0 + strip_f : b0;
                                sme_sgemm_tile_32x32(a0, a1, b0, b1, bias, C, ldc,
                                                     m0 + mi, n0 + ni, mr, nr, klen,
                                                     first_k, last_k, apply_relu);
                            }
                        }
                    }
                }
            }
        }
    }
}

void blood_sme_sgemm_f32(
    const float *A,
    const float *B_t,
    const float *bias,
    float *C,
    int M,
    int N,
    int K,
    int apply_relu
) {
    blood_sme_sgemm_f32_ldc(A, B_t, bias, C, M, N, K, N, apply_relu);
}

/* 14b. 512-bit SME INT8->INT32 GEMM (`svmopa_za32_s8_m`, `16x16xK4` outer product). */
__attribute__((target("+sme")))
static inline void sme_pack_i8_panel16(
    const int8_t *restrict src,
    int ld,
    int8_t *restrict dst,
    int mr,
    int k_bytes
) __arm_streaming __arm_inout("za") {
    const svbool_t pt32 = svptrue_b32();
    const int full_k4 = k_bytes >> 2;
    const int tail_bytes = k_bytes & 3;
    int k4 = 0;
    if (mr == 16) {
        for (; k4 + 64 <= full_k4; k4 += 64) {
            const int kb = k4 << 2;
            for (int r = 0; r < 16; ++r) {
                const int8_t *row = src + (size_t)r * (size_t)ld + kb;
                svld1_hor_za32(0, (uint32_t)r, pt32, row);
                svld1_hor_za32(1, (uint32_t)r, pt32, row + 64);
                svld1_hor_za32(2, (uint32_t)r, pt32, row + 128);
                svld1_hor_za32(3, (uint32_t)r, pt32, row + 192);
            }
            for (int t = 0; t < 16; ++t) {
                svst1_ver_za32(0, (uint32_t)t, pt32, dst + (size_t)(k4 + t) * 64U);
                svst1_ver_za32(1, (uint32_t)t, pt32, dst + (size_t)(k4 + 16 + t) * 64U);
                svst1_ver_za32(2, (uint32_t)t, pt32, dst + (size_t)(k4 + 32 + t) * 64U);
                svst1_ver_za32(3, (uint32_t)t, pt32, dst + (size_t)(k4 + 48 + t) * 64U);
            }
        }
        for (; k4 < full_k4; k4 += 16) {
            const int kt = (full_k4 - k4 < 16) ? (full_k4 - k4) : 16;
            const svbool_t pg_k = svwhilelt_b32(0, kt);
            const int kb = k4 << 2;
            for (int r = 0; r < 16; ++r) {
                svld1_hor_za32(0, (uint32_t)r, pg_k, src + (size_t)r * (size_t)ld + kb);
            }
            for (int t = 0; t < kt; ++t) {
                svst1_ver_za32(0, (uint32_t)t, pt32, dst + (size_t)(k4 + t) * 64U);
            }
        }
    } else {
        for (; k4 < full_k4; k4 += 16) {
            const int kt = (full_k4 - k4 < 16) ? (full_k4 - k4) : 16;
            const svbool_t pg_k = svwhilelt_b32(0, kt);
            const int kb = k4 << 2;
            svzero_za();
            for (int r = 0; r < mr; ++r) {
                svld1_hor_za32(0, (uint32_t)r, pg_k, src + (size_t)r * (size_t)ld + kb);
            }
            for (int t = 0; t < kt; ++t) {
                svst1_ver_za32(0, (uint32_t)t, pt32, dst + (size_t)(k4 + t) * 64U);
            }
        }
    }
    if (tail_bytes > 0) {
        int8_t *out = dst + (size_t)full_k4 * 64U;
        const int kb = full_k4 << 2;
        for (int r = 0; r < 16; ++r) {
            out[r * 4 + 0] = (r < mr) ? src[(size_t)r * (size_t)ld + kb + 0] : 0;
            out[r * 4 + 1] = (r < mr && tail_bytes > 1) ? src[(size_t)r * (size_t)ld + kb + 1] : 0;
            out[r * 4 + 2] = (r < mr && tail_bytes > 2) ? src[(size_t)r * (size_t)ld + kb + 2] : 0;
            out[r * 4 + 3] = 0;
        }
    }
}

__attribute__((target("+sme")))
static inline void sme_i8_tile_16x64(
    const int8_t *restrict a0,
    const int8_t *restrict b_panel,
    size_t panel_bytes,
    int32_t *restrict C,
    int ldc,
    int m0,
    int n0,
    int mr,
    int nr,
    int k4,
    int first_k
) __arm_streaming __arm_inout("za") {
    const svbool_t pt8 = svptrue_b8();
    const int n0_c = nr < 16 ? nr : 16;
    const int n1_c = nr > 16 ? (nr - 16 < 16 ? nr - 16 : 16) : 0;
    const int n2_c = nr > 32 ? (nr - 32 < 16 ? nr - 32 : 16) : 0;
    const int n3_c = nr > 48 ? (nr - 48 < 16 ? nr - 48 : 16) : 0;
    const svbool_t pm0 = svwhilelt_b8(0, mr * 4);
    const svbool_t pn0 = svwhilelt_b32(0, n0_c);
    const svbool_t pn1 = svwhilelt_b32(0, n1_c);
    const svbool_t pn2 = svwhilelt_b32(0, n2_c);
    const svbool_t pn3 = svwhilelt_b32(0, n3_c);
    const svbool_t pb0 = svwhilelt_b8(0, n0_c * 4);
    const svbool_t pb1 = svwhilelt_b8(0, n1_c * 4);
    const svbool_t pb2 = svwhilelt_b8(0, n2_c * 4);
    const svbool_t pb3 = svwhilelt_b8(0, n3_c * 4);

    if (first_k) {
        svzero_za();
    } else {
        for (int r = 0; r < mr; ++r) {
            const int32_t *cr = C + (size_t)(m0 + r) * (size_t)ldc + n0;
            svld1_hor_za32(0, (uint32_t)r, pn0, cr);
            if (n1_c > 0) svld1_hor_za32(1, (uint32_t)r, pn1, cr + 16);
            if (n2_c > 0) svld1_hor_za32(2, (uint32_t)r, pn2, cr + 32);
            if (n3_c > 0) svld1_hor_za32(3, (uint32_t)r, pn3, cr + 48);
        }
    }

    const int8_t *b0 = b_panel;
    const int8_t *b1 = (n1_c > 0) ? b_panel + 1U * panel_bytes : b0;
    const int8_t *b2 = (n2_c > 0) ? b_panel + 2U * panel_bytes : b0;
    const int8_t *b3 = (n3_c > 0) ? b_panel + 3U * panel_bytes : b0;
    if (n3_c > 0) {
        int t = 0;
        for (; t + 2 <= k4; t += 2) {
            const svint8_t va  = svld1_s8(pt8, a0 + (size_t)t * 64U);
            const svint8_t vb0 = svld1_s8(pt8, b0 + (size_t)t * 64U);
            const svint8_t vb1 = svld1_s8(pt8, b1 + (size_t)t * 64U);
            const svint8_t vb2 = svld1_s8(pt8, b2 + (size_t)t * 64U);
            const svint8_t vb3 = svld1_s8(pt8, b3 + (size_t)t * 64U);
            svmopa_za32_s8_m(0, pm0, pb0, va, vb0);
            svmopa_za32_s8_m(1, pm0, pb1, va, vb1);
            svmopa_za32_s8_m(2, pm0, pb2, va, vb2);
            svmopa_za32_s8_m(3, pm0, pb3, va, vb3);

            const svint8_t va_1  = svld1_s8(pt8, a0 + (size_t)(t + 1) * 64U);
            const svint8_t vb0_1 = svld1_s8(pt8, b0 + (size_t)(t + 1) * 64U);
            const svint8_t vb1_1 = svld1_s8(pt8, b1 + (size_t)(t + 1) * 64U);
            const svint8_t vb2_1 = svld1_s8(pt8, b2 + (size_t)(t + 1) * 64U);
            const svint8_t vb3_1 = svld1_s8(pt8, b3 + (size_t)(t + 1) * 64U);
            svmopa_za32_s8_m(0, pm0, pb0, va_1, vb0_1);
            svmopa_za32_s8_m(1, pm0, pb1, va_1, vb1_1);
            svmopa_za32_s8_m(2, pm0, pb2, va_1, vb2_1);
            svmopa_za32_s8_m(3, pm0, pb3, va_1, vb3_1);
        }
        for (; t < k4; ++t) {
            const svint8_t va = svld1_s8(pt8, a0 + (size_t)t * 64U);
            svmopa_za32_s8_m(0, pm0, pb0, va, svld1_s8(pt8, b0 + (size_t)t * 64U));
            svmopa_za32_s8_m(1, pm0, pb1, va, svld1_s8(pt8, b1 + (size_t)t * 64U));
            svmopa_za32_s8_m(2, pm0, pb2, va, svld1_s8(pt8, b2 + (size_t)t * 64U));
            svmopa_za32_s8_m(3, pm0, pb3, va, svld1_s8(pt8, b3 + (size_t)t * 64U));
        }
    } else {
        for (int t = 0; t < k4; ++t) {
            const svint8_t va = svld1_s8(pt8, a0 + (size_t)t * 64U);
            svmopa_za32_s8_m(0, pm0, pb0, va, svld1_s8(pt8, b0 + (size_t)t * 64U));
            if (n1_c > 0) svmopa_za32_s8_m(1, pm0, pb1, va, svld1_s8(pt8, b1 + (size_t)t * 64U));
            if (n2_c > 0) svmopa_za32_s8_m(2, pm0, pb2, va, svld1_s8(pt8, b2 + (size_t)t * 64U));
        }
    }

    for (int r = 0; r < mr; ++r) {
        int32_t *cr = C + (size_t)(m0 + r) * (size_t)ldc + n0;
        svst1_hor_za32(0, (uint32_t)r, pn0, cr);
        if (n1_c > 0) svst1_hor_za32(1, (uint32_t)r, pn1, cr + 16);
        if (n2_c > 0) svst1_hor_za32(2, (uint32_t)r, pn2, cr + 32);
        if (n3_c > 0) svst1_hor_za32(3, (uint32_t)r, pn3, cr + 48);
    }
}

__attribute__((target("+sme")))
static inline void sme_i8_tile_32x32(
    const int8_t *restrict a0,
    const int8_t *restrict a1,
    const int8_t *restrict b0,
    const int8_t *restrict b1,
    int32_t *restrict C,
    int ldc,
    int m0,
    int n0,
    int mr,
    int nr,
    int k4,
    int first_k
) __arm_streaming __arm_inout("za") {
    const svbool_t pt8 = svptrue_b8();
    const int mr0 = mr < 16 ? mr : 16;
    const int mr1 = mr > 16 ? mr - 16 : 0;
    const int nr0 = nr < 16 ? nr : 16;
    const int nr1 = nr > 16 ? nr - 16 : 0;
    const svbool_t pm0 = svwhilelt_b8(0, mr0 * 4);
    const svbool_t pm1 = svwhilelt_b8(0, mr1 * 4);
    const svbool_t pn0 = svwhilelt_b32(0, nr0);
    const svbool_t pn1 = svwhilelt_b32(0, nr1);
    const svbool_t pb0 = svwhilelt_b8(0, nr0 * 4);
    const svbool_t pb1 = svwhilelt_b8(0, nr1 * 4);

    if (first_k) {
        svzero_za();
    } else {
        for (int r = 0; r < mr0; ++r) {
            const int32_t *cr = C + (size_t)(m0 + r) * (size_t)ldc + n0;
            svld1_hor_za32(0, (uint32_t)r, pn0, cr);
            if (nr1 > 0) svld1_hor_za32(1, (uint32_t)r, pn1, cr + 16);
        }
        for (int r = 0; r < mr1; ++r) {
            const int32_t *cr = C + (size_t)(m0 + 16 + r) * (size_t)ldc + n0;
            svld1_hor_za32(2, (uint32_t)r, pn0, cr);
            if (nr1 > 0) svld1_hor_za32(3, (uint32_t)r, pn1, cr + 16);
        }
    }

    if (mr1 > 0 && nr1 > 0) {
        int t = 0;
        for (; t + 2 <= k4; t += 2) {
            const svint8_t va0 = svld1_s8(pt8, a0 + (size_t)t * 64U);
            const svint8_t vb0 = svld1_s8(pt8, b0 + (size_t)t * 64U);
            const svint8_t va1 = svld1_s8(pt8, a1 + (size_t)t * 64U);
            const svint8_t vb1 = svld1_s8(pt8, b1 + (size_t)t * 64U);
            svmopa_za32_s8_m(0, pm0, pb0, va0, vb0);
            svmopa_za32_s8_m(1, pm0, pb1, va0, vb1);
            svmopa_za32_s8_m(2, pm1, pb0, va1, vb0);
            svmopa_za32_s8_m(3, pm1, pb1, va1, vb1);

            const svint8_t va0_1 = svld1_s8(pt8, a0 + (size_t)(t + 1) * 64U);
            const svint8_t vb0_1 = svld1_s8(pt8, b0 + (size_t)(t + 1) * 64U);
            const svint8_t va1_1 = svld1_s8(pt8, a1 + (size_t)(t + 1) * 64U);
            const svint8_t vb1_1 = svld1_s8(pt8, b1 + (size_t)(t + 1) * 64U);
            svmopa_za32_s8_m(0, pm0, pb0, va0_1, vb0_1);
            svmopa_za32_s8_m(1, pm0, pb1, va0_1, vb1_1);
            svmopa_za32_s8_m(2, pm1, pb0, va1_1, vb0_1);
            svmopa_za32_s8_m(3, pm1, pb1, va1_1, vb1_1);
        }
        for (; t < k4; ++t) {
            const svint8_t va0 = svld1_s8(pt8, a0 + (size_t)t * 64U);
            const svint8_t vb0 = svld1_s8(pt8, b0 + (size_t)t * 64U);
            const svint8_t va1 = svld1_s8(pt8, a1 + (size_t)t * 64U);
            const svint8_t vb1 = svld1_s8(pt8, b1 + (size_t)t * 64U);
            svmopa_za32_s8_m(0, pm0, pb0, va0, vb0);
            svmopa_za32_s8_m(1, pm0, pb1, va0, vb1);
            svmopa_za32_s8_m(2, pm1, pb0, va1, vb0);
            svmopa_za32_s8_m(3, pm1, pb1, va1, vb1);
        }
    } else {
        for (int t = 0; t < k4; ++t) {
            const svint8_t va0 = svld1_s8(pt8, a0 + (size_t)t * 64U);
            const svint8_t vb0 = svld1_s8(pt8, b0 + (size_t)t * 64U);
            svmopa_za32_s8_m(0, pm0, pb0, va0, vb0);
            if (nr1 > 0) svmopa_za32_s8_m(1, pm0, pb1, va0, svld1_s8(pt8, b1 + (size_t)t * 64U));
            if (mr1 > 0) {
                const svint8_t va1 = svld1_s8(pt8, a1 + (size_t)t * 64U);
                svmopa_za32_s8_m(2, pm1, pb0, va1, vb0);
                if (nr1 > 0) svmopa_za32_s8_m(3, pm1, pb1, va1, svld1_s8(pt8, b1 + (size_t)t * 64U));
            }
        }
    }

    for (int r = 0; r < mr0; ++r) {
        int32_t *cr = C + (size_t)(m0 + r) * (size_t)ldc + n0;
        svst1_hor_za32(0, (uint32_t)r, pn0, cr);
        if (nr1 > 0) svst1_hor_za32(1, (uint32_t)r, pn1, cr + 16);
    }
    for (int r = 0; r < mr1; ++r) {
        int32_t *cr = C + (size_t)(m0 + 16 + r) * (size_t)ldc + n0;
        svst1_hor_za32(2, (uint32_t)r, pn0, cr);
        if (nr1 > 0) svst1_hor_za32(3, (uint32_t)r, pn1, cr + 16);
    }
}

__attribute__((target("+sme"), noinline))
__arm_locally_streaming __arm_new("za")
void blood_sme_gemm_i8_s32_ldc(
    const int8_t *A,
    const int8_t *B_t,
    int32_t *C,
    int M,
    int N,
    int K,
    int ldc
) {
    if (A == nullptr || B_t == nullptr || C == nullptr || M <= 0 || N <= 0 || K <= 0 || ldc < N) return;

    /* 64 KiB total L1-resident stack (`KC = 512 B = 128 k4` steps). */
    constexpr int KC = 512;
    alignas(64) int8_t a_pack[4 * 128 * 64]; /* 32 KiB: up to 64 rows */
    alignas(64) int8_t b_pack[4 * 128 * 64]; /* 32 KiB: up to 64 cols */

    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kb = (K - k0 < KC) ? (K - k0) : KC;
        const int k4 = (kb + 3) >> 2;
        const int first_k = (k0 == 0);
        const size_t panel_bytes = (size_t)k4 * 64U;

        if (M <= N) {
            for (int m0 = 0; m0 < M; m0 += 64) {
                const int mlen = (M - m0 < 64) ? (M - m0) : 64;
                const int m_strips = (mlen + 15) >> 4;
                for (int ms = 0; ms < m_strips; ++ms) {
                    const int mr = (mlen - ms * 16 < 16) ? (mlen - ms * 16) : 16;
                    sme_pack_i8_panel16(A + (size_t)(m0 + ms * 16) * (size_t)K + k0, K,
                                        a_pack + (size_t)ms * panel_bytes, mr, kb);
                }
                for (int n0 = 0; n0 < N; n0 += 64) {
                    const int nlen = (N - n0 < 64) ? (N - n0) : 64;
                    const int n_strips = (nlen + 15) >> 4;
                    for (int ns = 0; ns < n_strips; ++ns) {
                        const int nr = (nlen - ns * 16 < 16) ? (nlen - ns * 16) : 16;
                        sme_pack_i8_panel16(B_t + (size_t)(n0 + ns * 16) * (size_t)K + k0, K,
                                            b_pack + (size_t)ns * panel_bytes, nr, kb);
                    }
                    for (int mi = 0; mi < mlen; mi += 32) {
                        const int mr = (mlen - mi < 32) ? (mlen - mi) : 32;
                        const int8_t *a0 = a_pack + (size_t)(mi >> 4) * panel_bytes;
                        if (mr <= 16) {
                            sme_i8_tile_16x64(a0, b_pack, panel_bytes, C, ldc,
                                              m0 + mi, n0, mr, nlen, k4, first_k);
                        } else {
                            const int8_t *a1 = a0 + panel_bytes;
                            for (int ni = 0; ni < nlen; ni += 32) {
                                const int nr = (nlen - ni < 32) ? (nlen - ni) : 32;
                                const int8_t *b0 = b_pack + (size_t)(ni >> 4) * panel_bytes;
                                const int8_t *b1 = (nr > 16) ? b0 + panel_bytes : b0;
                                sme_i8_tile_32x32(a0, a1, b0, b1, C, ldc,
                                                  m0 + mi, n0 + ni, mr, nr, k4, first_k);
                            }
                        }
                    }
                }
            }
        } else {
            for (int n0 = 0; n0 < N; n0 += 64) {
                const int nlen = (N - n0 < 64) ? (N - n0) : 64;
                const int n_strips = (nlen + 15) >> 4;
                for (int ns = 0; ns < n_strips; ++ns) {
                    const int nr = (nlen - ns * 16 < 16) ? (nlen - ns * 16) : 16;
                    sme_pack_i8_panel16(B_t + (size_t)(n0 + ns * 16) * (size_t)K + k0, K,
                                        b_pack + (size_t)ns * panel_bytes, nr, kb);
                }
                for (int m0 = 0; m0 < M; m0 += 64) {
                    const int mlen = (M - m0 < 64) ? (M - m0) : 64;
                    const int m_strips = (mlen + 15) >> 4;
                    for (int ms = 0; ms < m_strips; ++ms) {
                        const int mr = (mlen - ms * 16 < 16) ? (mlen - ms * 16) : 16;
                        sme_pack_i8_panel16(A + (size_t)(m0 + ms * 16) * (size_t)K + k0, K,
                                            a_pack + (size_t)ms * panel_bytes, mr, kb);
                    }
                    for (int mi = 0; mi < mlen; mi += 32) {
                        const int mr = (mlen - mi < 32) ? (mlen - mi) : 32;
                        const int8_t *a0 = a_pack + (size_t)(mi >> 4) * panel_bytes;
                        if (mr <= 16) {
                            sme_i8_tile_16x64(a0, b_pack, panel_bytes, C, ldc,
                                              m0 + mi, n0, mr, nlen, k4, first_k);
                        } else {
                            const int8_t *a1 = a0 + panel_bytes;
                            for (int ni = 0; ni < nlen; ni += 32) {
                                const int nr = (nlen - ni < 32) ? (nlen - ni) : 32;
                                const int8_t *b0 = b_pack + (size_t)(ni >> 4) * panel_bytes;
                                const int8_t *b1 = (nr > 16) ? b0 + panel_bytes : b0;
                                sme_i8_tile_32x32(a0, a1, b0, b1, C, ldc,
                                                  m0 + mi, n0 + ni, mr, nr, k4, first_k);
                            }
                        }
                    }
                }
            }
        }
    }
}

void blood_sme_gemm_i8_s32(
    const int8_t *A,
    const int8_t *B_t,
    int32_t *C,
    int M,
    int N,
    int K
) {
    blood_sme_gemm_i8_s32_ldc(A, B_t, C, M, N, K, N);
}

/* 14c. 512-bit SME row-scaled quantized INT8->FP32 matmul (`a_scale[M]`, `b_scale[N]`, optional `bias[N]`):
 *      `C[m, n] = a_scale[m] * b_scale[n] * sum_k(A[m, k] * B_t[n, k]) + bias[n]`.
 *      Accumulates exact INT32 in L1-resident `64x64` scratch across full `K`, then fuses
 *      FP32 dequant + bias on the single output store (zero heap allocs, zero `C` reloads!). */
__attribute__((target("+sme"), noinline))
__arm_locally_streaming __arm_new("za")
void blood_sme_matmul_q8_f32_ldc(
    const int8_t *A,
    const float *a_scale,
    const int8_t *B_t,
    const float *b_scale,
    const float *bias,
    float *C,
    int M,
    int N,
    int K,
    int ldc
) {
    if (A == nullptr || a_scale == nullptr || B_t == nullptr || b_scale == nullptr || C == nullptr ||
        M <= 0 || N <= 0 || K <= 0 || ldc < N) return;

    constexpr int KC = 512;
    alignas(64) int8_t a_pack[4 * 128 * 64];  /* 32 KiB */
    alignas(64) int8_t b_pack[4 * 128 * 64];  /* 32 KiB */
    alignas(64) int32_t c_tile[64 * 64];      /* 16 KiB */

    for (int m0 = 0; m0 < M; m0 += 64) {
        const int mlen = (M - m0 < 64) ? (M - m0) : 64;
        const int m_strips = (mlen + 15) >> 4;
        for (int n0 = 0; n0 < N; n0 += 64) {
            const int nlen = (N - n0 < 64) ? (N - n0) : 64;
            const int n_strips = (nlen + 15) >> 4;

            for (int k0 = 0; k0 < K; k0 += KC) {
                const int kb = (K - k0 < KC) ? (K - k0) : KC;
                const int k4 = (kb + 3) >> 2;
                const int first_k = (k0 == 0);
                const size_t panel_bytes = (size_t)k4 * 64U;

                for (int ms = 0; ms < m_strips; ++ms) {
                    const int mr = (mlen - ms * 16 < 16) ? (mlen - ms * 16) : 16;
                    sme_pack_i8_panel16(A + (size_t)(m0 + ms * 16) * (size_t)K + k0, K,
                                        a_pack + (size_t)ms * panel_bytes, mr, kb);
                }
                for (int ns = 0; ns < n_strips; ++ns) {
                    const int nr = (nlen - ns * 16 < 16) ? (nlen - ns * 16) : 16;
                    sme_pack_i8_panel16(B_t + (size_t)(n0 + ns * 16) * (size_t)K + k0, K,
                                        b_pack + (size_t)ns * panel_bytes, nr, kb);
                }
                for (int mi = 0; mi < mlen; mi += 32) {
                    const int mr = (mlen - mi < 32) ? (mlen - mi) : 32;
                    const int8_t *a0 = a_pack + (size_t)(mi >> 4) * panel_bytes;
                    if (mr <= 16) {
                        sme_i8_tile_16x64(a0, b_pack, panel_bytes, c_tile, 64,
                                          mi, 0, mr, nlen, k4, first_k);
                    } else {
                        const int8_t *a1 = a0 + panel_bytes;
                        for (int ni = 0; ni < nlen; ni += 32) {
                            const int nr = (nlen - ni < 32) ? (nlen - ni) : 32;
                            const int8_t *b0 = b_pack + (size_t)(ni >> 4) * panel_bytes;
                            const int8_t *b1 = (nr > 16) ? b0 + panel_bytes : b0;
                            sme_i8_tile_32x32(a0, a1, b0, b1, c_tile, 64,
                                              mi, ni, mr, nr, k4, first_k);
                        }
                    }
                }
            }

            /* Vectorized FP32 scale + optional bias epilogue (16 columns per SVE vector). */
            for (int ni = 0; ni < nlen; ni += 16) {
                const int nr = (nlen - ni < 16) ? (nlen - ni) : 16;
                const svbool_t pn = svwhilelt_b32(0, nr);
                const svfloat32_t vbs = svld1_f32(pn, b_scale + n0 + ni);
                const svfloat32_t vbias = bias ? svld1_f32(pn, bias + n0 + ni) : svdup_n_f32(0.0f);
                for (int r = 0; r < mlen; ++r) {
                    const svfloat32_t vf = svcvt_f32_s32_x(pn, svld1_s32(pn, c_tile + (size_t)r * 64U + ni));
                    const svfloat32_t vsc = svmul_n_f32_x(pn, vbs, a_scale[m0 + r]);
                    svfloat32_t vo = svmul_f32_x(pn, vf, vsc);
                    if (bias) vo = svadd_f32_x(pn, vo, vbias);
                    svst1_f32(pn, C + (size_t)(m0 + r) * (size_t)ldc + n0 + ni, vo);
                }
            }
        }
    }
}

void blood_sme_matmul_q8_f32(
    const int8_t *A,
    const float *a_scale,
    const int8_t *B_t,
    const float *b_scale,
    const float *bias,
    float *C,
    int M,
    int N,
    int K
) {
    blood_sme_matmul_q8_f32_ldc(A, a_scale, B_t, b_scale, bias, C, M, N, K, N);
}

/* 14d. Batched `Q4_0 x Q8_0 -> FP32` SME helper (`M >= 12` prefill/batch crossover vs NEON `sdot`).
 *      Matches `costream.blood` split layout: `w_q[N, nb*16]`, `w_s[N, nb]` (fp16 u16),
 *      `x_q[M, nb*32]`, `x_s[M, nb]`, `out[M, N]`. */
static inline float oryon_f16_to_f32_u16(uint16_t h) {
    __fp16 fh;
    __builtin_memcpy(&fh, &h, 2);
    return (float)fh;
}

__attribute__((target("+sme"), noinline))
__arm_locally_streaming __arm_new("za")
void blood_sme_q4_0_q8_0_gemm(
    const int8_t *w_q,
    const uint16_t *w_s,
    const int8_t *x_q,
    const float *x_s,
    float *out,
    int M,
    int N,
    int nb
) {
    if (w_q == nullptr || w_s == nullptr || x_q == nullptr || x_s == nullptr || out == nullptr ||
        M <= 0 || N <= 0 || nb <= 0) return;

    constexpr int NB_BLK = 16;
    alignas(64) int8_t xp_blk[NB_BLK * 8 * 64]; /* 8 KiB */
    alignas(64) int8_t wb_raw[4 * 4 * 64];      /* 1 KiB */
    alignas(64) float ws_f32[64];
    alignas(64) float acc[16 * 64];             /* 4 KiB */
    const svbool_t pt8 = svptrue_b8();
    const svbool_t pt32 = svptrue_b32();
    const svbool_t pg4 = svwhilelt_b32(0, 4);
    const svbool_t pg8 = svwhilelt_b32(0, 8);
    const svuint8_t m0f = svdup_n_u8(0x0F);
    const svint8_t off8 = svdup_n_s8(8);
    const svint32_t z32 = svdup_n_s32(0);
    const size_t k_len = (size_t)nb * 32U;

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int mr = (M - m0 < 16) ? (M - m0) : 16;
        const svbool_t pm = svwhilelt_b8(0, mr * 4);

        for (int ib0 = 0; ib0 < nb; ib0 += NB_BLK) {
            const int nbt = (nb - ib0 < NB_BLK) ? (nb - ib0) : NB_BLK;
            const int first_k = (ib0 == 0);
            for (int ib = 0; ib < nbt; ++ib) {
                const int b = ib0 + ib;
                if (mr < 16) svzero_za();
                for (int m = 0; m < mr; ++m) {
                    svld1_hor_za32(0, (uint32_t)m, pg8, x_q + (size_t)(m0 + m) * k_len + (size_t)b * 32U);
                }
                int8_t *xdst = xp_blk + (size_t)ib * 512U;
                for (int t = 0; t < 8; ++t) {
                    svst1_ver_za32(0, (uint32_t)t, pt32, xdst + (size_t)t * 64U);
                }
            }

            for (int n0 = 0; n0 < N; n0 += 64) {
                const int nr = (N - n0 < 64) ? (N - n0) : 64;
                const int n0_c = nr < 16 ? nr : 16;
                const int n1_c = nr > 16 ? (nr - 16 < 16 ? nr - 16 : 16) : 0;
                const int n2_c = nr > 32 ? (nr - 32 < 16 ? nr - 32 : 16) : 0;
                const int n3_c = nr > 48 ? (nr - 48 < 16 ? nr - 48 : 16) : 0;
                const svbool_t pn0 = svwhilelt_b32(0, n0_c);
                const svbool_t pn1 = svwhilelt_b32(0, n1_c);
                const svbool_t pn2 = svwhilelt_b32(0, n2_c);
                const svbool_t pn3 = svwhilelt_b32(0, n3_c);
                const svbool_t pb0 = svwhilelt_b8(0, n0_c * 4);
                const svbool_t pb1 = svwhilelt_b8(0, n1_c * 4);
                const svbool_t pb2 = svwhilelt_b8(0, n2_c * 4);
                const svbool_t pb3 = svwhilelt_b8(0, n3_c * 4);

                if (first_k) {
                    const svfloat32_t vf0 = svdup_n_f32(0.0f);
                    for (int m = 0; m < mr; ++m) {
                        svst1_f32(pt32, acc + (size_t)m * 64U + 0,  vf0);
                        svst1_f32(pt32, acc + (size_t)m * 64U + 16, vf0);
                        svst1_f32(pt32, acc + (size_t)m * 64U + 32, vf0);
                        svst1_f32(pt32, acc + (size_t)m * 64U + 48, vf0);
                    }
                } else {
                    for (int m = 0; m < mr; ++m) {
                        const float *cr = out + (size_t)(m0 + m) * (size_t)N + n0;
                        svst1_f32(pt32, acc + (size_t)m * 64U + 0,  svld1_f32(pn0, cr));
                        if (n1_c > 0) svst1_f32(pt32, acc + (size_t)m * 64U + 16, svld1_f32(pn1, cr + 16));
                        if (n2_c > 0) svst1_f32(pt32, acc + (size_t)m * 64U + 32, svld1_f32(pn2, cr + 32));
                        if (n3_c > 0) svst1_f32(pt32, acc + (size_t)m * 64U + 48, svld1_f32(pn3, cr + 48));
                    }
                }

                for (int ib = 0; ib < nbt; ++ib) {
                    const int b = ib0 + ib;
                    if (nr < 64) svzero_za();
                    for (int r = 0; r < n0_c; ++r) {
                        svld1_hor_za32(0, (uint32_t)r, pg4, w_q + (size_t)(n0 + r) * (size_t)nb * 16U + (size_t)b * 16U);
                        ws_f32[r] = oryon_f16_to_f32_u16(w_s[(size_t)(n0 + r) * (size_t)nb + b]);
                    }
                    for (int r = 0; r < n1_c; ++r) {
                        svld1_hor_za32(1, (uint32_t)r, pg4, w_q + (size_t)(n0 + 16 + r) * (size_t)nb * 16U + (size_t)b * 16U);
                        ws_f32[16 + r] = oryon_f16_to_f32_u16(w_s[(size_t)(n0 + 16 + r) * (size_t)nb + b]);
                    }
                    for (int r = 0; r < n2_c; ++r) {
                        svld1_hor_za32(2, (uint32_t)r, pg4, w_q + (size_t)(n0 + 32 + r) * (size_t)nb * 16U + (size_t)b * 16U);
                        ws_f32[32 + r] = oryon_f16_to_f32_u16(w_s[(size_t)(n0 + 32 + r) * (size_t)nb + b]);
                    }
                    for (int r = 0; r < n3_c; ++r) {
                        svld1_hor_za32(3, (uint32_t)r, pg4, w_q + (size_t)(n0 + 48 + r) * (size_t)nb * 16U + (size_t)b * 16U);
                        ws_f32[48 + r] = oryon_f16_to_f32_u16(w_s[(size_t)(n0 + 48 + r) * (size_t)nb + b]);
                    }
                    for (int t = 0; t < 4; ++t) {
                        svst1_ver_za32(0, (uint32_t)t, pt32, wb_raw + (size_t)(0 * 4 + t) * 64U);
                        if (n1_c > 0) svst1_ver_za32(1, (uint32_t)t, pt32, wb_raw + (size_t)(1 * 4 + t) * 64U);
                        if (n2_c > 0) svst1_ver_za32(2, (uint32_t)t, pt32, wb_raw + (size_t)(2 * 4 + t) * 64U);
                        if (n3_c > 0) svst1_ver_za32(3, (uint32_t)t, pt32, wb_raw + (size_t)(3 * 4 + t) * 64U);
                    }

                    const int8_t *xdst = xp_blk + (size_t)ib * 512U;
                    svzero_za();
                    for (int t = 0; t < 4; ++t) {
                        const svint8_t xl = svld1_s8(pt8, xdst + (size_t)t * 64U);
                        const svint8_t xh = svld1_s8(pt8, xdst + (size_t)(t + 4) * 64U);

                        const svuint8_t r0 = svld1_u8(pt8, (const uint8_t *)(wb_raw + (size_t)(0 * 4 + t) * 64U));
                        svmopa_za32_s8_m(0, pm, pb0, xl, svsub_s8_x(pt8, svreinterpret_s8_u8(svand_u8_x(pt8, r0, m0f)), off8));
                        svmopa_za32_s8_m(0, pm, pb0, xh, svsub_s8_x(pt8, svreinterpret_s8_u8(svlsr_n_u8_x(pt8, r0, 4)), off8));

                        if (n1_c > 0) {
                            const svuint8_t r1 = svld1_u8(pt8, (const uint8_t *)(wb_raw + (size_t)(1 * 4 + t) * 64U));
                            svmopa_za32_s8_m(1, pm, pb1, xl, svsub_s8_x(pt8, svreinterpret_s8_u8(svand_u8_x(pt8, r1, m0f)), off8));
                            svmopa_za32_s8_m(1, pm, pb1, xh, svsub_s8_x(pt8, svreinterpret_s8_u8(svlsr_n_u8_x(pt8, r1, 4)), off8));
                        }
                        if (n2_c > 0) {
                            const svuint8_t r2 = svld1_u8(pt8, (const uint8_t *)(wb_raw + (size_t)(2 * 4 + t) * 64U));
                            svmopa_za32_s8_m(2, pm, pb2, xl, svsub_s8_x(pt8, svreinterpret_s8_u8(svand_u8_x(pt8, r2, m0f)), off8));
                            svmopa_za32_s8_m(2, pm, pb2, xh, svsub_s8_x(pt8, svreinterpret_s8_u8(svlsr_n_u8_x(pt8, r2, 4)), off8));
                        }
                        if (n3_c > 0) {
                            const svuint8_t r3 = svld1_u8(pt8, (const uint8_t *)(wb_raw + (size_t)(3 * 4 + t) * 64U));
                            svmopa_za32_s8_m(3, pm, pb3, xl, svsub_s8_x(pt8, svreinterpret_s8_u8(svand_u8_x(pt8, r3, m0f)), off8));
                            svmopa_za32_s8_m(3, pm, pb3, xh, svsub_s8_x(pt8, svreinterpret_s8_u8(svlsr_n_u8_x(pt8, r3, 4)), off8));
                        }
                    }

                    const svfloat32_t vws0 = svld1_f32(pn0, ws_f32 + 0);
                    const svfloat32_t vws1 = n1_c > 0 ? svld1_f32(pn1, ws_f32 + 16) : vws0;
                    const svfloat32_t vws2 = n2_c > 0 ? svld1_f32(pn2, ws_f32 + 32) : vws0;
                    const svfloat32_t vws3 = n3_c > 0 ? svld1_f32(pn3, ws_f32 + 48) : vws0;
                    for (int m = 0; m < mr; ++m) {
                        const float xs_m = x_s[(size_t)(m0 + m) * (size_t)nb + b];
                        float *am = acc + (size_t)m * 64U;
                        svst1_f32(pn0, am + 0, svmla_f32_x(pn0, svld1_f32(pn0, am + 0),
                                  svcvt_f32_s32_x(pn0, svread_hor_za32_s32_m(z32, pn0, 0, (uint32_t)m)),
                                  svmul_n_f32_x(pn0, vws0, xs_m)));
                        if (n1_c > 0) svst1_f32(pn1, am + 16, svmla_f32_x(pn1, svld1_f32(pn1, am + 16),
                                  svcvt_f32_s32_x(pn1, svread_hor_za32_s32_m(z32, pn1, 1, (uint32_t)m)),
                                  svmul_n_f32_x(pn1, vws1, xs_m)));
                        if (n2_c > 0) svst1_f32(pn2, am + 32, svmla_f32_x(pn2, svld1_f32(pn2, am + 32),
                                  svcvt_f32_s32_x(pn2, svread_hor_za32_s32_m(z32, pn2, 2, (uint32_t)m)),
                                  svmul_n_f32_x(pn2, vws2, xs_m)));
                        if (n3_c > 0) svst1_f32(pn3, am + 48, svmla_f32_x(pn3, svld1_f32(pn3, am + 48),
                                  svcvt_f32_s32_x(pn3, svread_hor_za32_s32_m(z32, pn3, 3, (uint32_t)m)),
                                  svmul_n_f32_x(pn3, vws3, xs_m)));
                    }
                }

                for (int m = 0; m < mr; ++m) {
                    float *cr = out + (size_t)(m0 + m) * (size_t)N + n0;
                    const float *am = acc + (size_t)m * 64U;
                    svst1_f32(pn0, cr + 0,  svld1_f32(pn0, am + 0));
                    if (n1_c > 0) svst1_f32(pn1, cr + 16, svld1_f32(pn1, am + 16));
                    if (n2_c > 0) svst1_f32(pn2, cr + 32, svld1_f32(pn2, am + 32));
                    if (n3_c > 0) svst1_f32(pn3, cr + 48, svld1_f32(pn3, am + 48));
                }
            }
        }
    }
}

#endif

/* 14e. ARM `rpres` + 4x-unrolled NEON RMSNorm (`w` may be `nullptr` for unit scale).
 *      Empirically verified on Oryon Gen-3 (`qcom,glymur`):
 *      - With `FPCR.AH=1`, `FEAT_RPRES` gives 12-bit `FRSQRTE` (`3.2e-4`) -> 1 NR step reaches `2.7e-7`!
 *      - With default Linux `FPCR.AH=0`, `FRSQRTE` is 8-bit (`3.3e-3`) -> 1 NR is `1.6e-5`, so a 2nd
 *        pipelined `vrsqrtsq_f32` step (~1.5 ns, faster than serializing `msr fpcr` ~30 ns!) guarantees
 *        full IEEE FP32 precision (`max_abs_diff < 1e-6`) regardless of caller `FPCR.AH`! */
void blood_rmsnorm_f32_rpres(
    const float *x,
    const float *w,
    float *out,
    int n,
    float eps
) {
    if (x == nullptr || out == nullptr || n <= 0) return;

    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t x0 = vld1q_f32(x + i);
        const float32x4_t x1 = vld1q_f32(x + i + 4);
        const float32x4_t x2 = vld1q_f32(x + i + 8);
        const float32x4_t x3 = vld1q_f32(x + i + 12);
        s0 = vfmaq_f32(s0, x0, x0);
        s1 = vfmaq_f32(s1, x1, x1);
        s2 = vfmaq_f32(s2, x2, x2);
        s3 = vfmaq_f32(s3, x3, x3);
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        s0 = vfmaq_f32(s0, vx, vx);
    }
    float ss = vaddvq_f32(s0);
    for (; i < n; ++i) ss += x[i] * x[i];

    const float32x4_t vmean = vdupq_n_f32(ss / (float)n + eps);
    float32x4_t vinv = vrsqrteq_f32(vmean);
    vinv = vmulq_f32(vinv, vrsqrtsq_f32(vmulq_f32(vmean, vinv), vinv));
    vinv = vmulq_f32(vinv, vrsqrtsq_f32(vmulq_f32(vmean, vinv), vinv));
    const float inv = vgetq_lane_f32(vinv, 0);

    i = 0;
    if (w != nullptr) {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(out + i,      vmulq_f32(vmulq_f32(vld1q_f32(x + i),      vinv), vld1q_f32(w + i)));
            vst1q_f32(out + i + 4,  vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4),  vinv), vld1q_f32(w + i + 4)));
            vst1q_f32(out + i + 8,  vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8),  vinv), vld1q_f32(w + i + 8)));
            vst1q_f32(out + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
        }
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(out + i,      vmulq_f32(vld1q_f32(x + i),      vinv));
            vst1q_f32(out + i + 4,  vmulq_f32(vld1q_f32(x + i + 4),  vinv));
            vst1q_f32(out + i + 8,  vmulq_f32(vld1q_f32(x + i + 8),  vinv));
            vst1q_f32(out + i + 12, vmulq_f32(vld1q_f32(x + i + 12), vinv));
        }
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vinv));
        }
        for (; i < n; ++i) out[i] = x[i] * inv;
    }
}

/* Thin `oryon_*` aliases matching existing `package.blood` `"oryon_*"` FFI whitelist. */
#ifdef __ANDROID__
/* NEON fallback for the FP32 projection used by the audio frontend. */
void oryon_sme_sgemm_f32(
    const float *a, const float *bt, const float *bias, float *c,
    int m, int n, int k, int relu
) {
    for (int i = 0; i < m; ++i, a += k) {
        for (int j = 0; j < n; ++j) {
            const float *b = bt + (size_t)j * k;
            float32x4_t acc = vdupq_n_f32(0);
            int t = 0;
            for (; t <= k - 4; t += 4) acc = vfmaq_f32(acc, vld1q_f32(a + t), vld1q_f32(b + t));
            float sum = vaddvq_f32(acc);
            for (; t < k; ++t) sum += a[t] * b[t];
            if (bias) sum += bias[j];
            *c++ = relu && sum < 0 ? 0 : sum;
        }
    }
}
#else
void oryon_sme_sgemm_f32_ldc(
    const float *A, const float *B_t, const float *bias, float *C,
    int M, int N, int K, int ldc, int apply_relu
) {
    blood_sme_sgemm_f32_ldc(A, B_t, bias, C, M, N, K, ldc, apply_relu);
}

void oryon_sme_sgemm_f32(
    const float *A, const float *B_t, const float *bias, float *C,
    int M, int N, int K, int apply_relu
) {
    blood_sme_sgemm_f32(A, B_t, bias, C, M, N, K, apply_relu);
}

void oryon_sme_gemm_i8_s32_ldc(
    const int8_t *A, const int8_t *B_t, int32_t *C,
    int M, int N, int K, int ldc
) {
    blood_sme_gemm_i8_s32_ldc(A, B_t, C, M, N, K, ldc);
}

void oryon_sme_gemm_i8_s32(
    const int8_t *A, const int8_t *B_t, int32_t *C,
    int M, int N, int K
) {
    blood_sme_gemm_i8_s32(A, B_t, C, M, N, K);
}

void oryon_sme_matmul_q8_f32_ldc(
    const int8_t *A, const float *a_scale, const int8_t *B_t, const float *b_scale,
    const float *bias, float *C, int M, int N, int K, int ldc
) {
    blood_sme_matmul_q8_f32_ldc(A, a_scale, B_t, b_scale, bias, C, M, N, K, ldc);
}

void oryon_sme_matmul_q8_f32(
    const int8_t *A, const float *a_scale, const int8_t *B_t, const float *b_scale,
    const float *bias, float *C, int M, int N, int K
) {
    blood_sme_matmul_q8_f32(A, a_scale, B_t, b_scale, bias, C, M, N, K);
}

void oryon_sme_q4_0_q8_0_gemm(
    const int8_t *w_q, const uint16_t *w_s, const int8_t *x_q, const float *x_s,
    float *out, int M, int N, int nb
) {
    blood_sme_q4_0_q8_0_gemm(w_q, w_s, x_q, x_s, out, M, N, nb);
}

#endif

void oryon_rmsnorm_f32_rpres(
    const float *x, const float *w, float *out, int n, float eps
) {
    blood_rmsnorm_f32_rpres(x, w, out, n, eps);
}

/* Fast vectorized NEON FP32 SiLU in-place: x = x / (1 + exp(-x)), < 1e-6 rel err */
void oryon_silu_f32_inplace(float *x, int n) {
    if (x == nullptr || n <= 0) return;
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_hi = vdupq_n_f32(88.37626266f);
    const float32x4_t v_lo = vdupq_n_f32(-88.37626266f);
    const float32x4_t v_log2e = vdupq_n_f32(1.44269504089f);
    const float32x4_t v_ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t v_ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t c1 = vdupq_n_f32(1.0f);
    const float32x4_t c2 = vdupq_n_f32(0.5f);
    const float32x4_t c3 = vdupq_n_f32(0.1666666716f);
    const float32x4_t c4 = vdupq_n_f32(0.0416666418f);
    const float32x4_t c5 = vdupq_n_f32(0.00833333377f);
    const float32x4_t c6 = vdupq_n_f32(0.00138888892f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        const float32x4_t vnx = vminq_f32(vmaxq_f32(vnegq_f32(vx), v_lo), v_hi);
        const float32x4_t vkf = vrndnq_f32(vmulq_f32(vnx, v_log2e));
        const int32x4_t vki = vcvtq_s32_f32(vkf);
        float32x4_t r = vfmsq_f32(vnx, vkf, v_ln2_hi);
        r = vfmsq_f32(r, vkf, v_ln2_lo);
        float32x4_t p = vfmaq_f32(c5, c6, r);
        p = vfmaq_f32(c4, p, r);
        p = vfmaq_f32(c3, p, r);
        p = vfmaq_f32(c2, p, r);
        p = vfmaq_f32(c1, p, r);
        p = vfmaq_f32(v_one, p, r);
        const int32x4_t pow2_bits = vshlq_n_s32(vaddq_s32(vki, vdupq_n_s32(127)), 23);
        const float32x4_t vexp = vmulq_f32(p, vreinterpretq_f32_s32(pow2_bits));
        const float32x4_t denom = vaddq_f32(v_one, vexp);
        float32x4_t inv = vrecpeq_f32(denom);
        inv = vmulq_f32(vrecpsq_f32(denom, inv), inv);
        inv = vmulq_f32(vrecpsq_f32(denom, inv), inv);
        const float32x4_t out = vbslq_f32(vcgtq_f32(vx, v_lo), vmulq_f32(vx, inv), v_zero);
        vst1q_f32(x + i, out);
    }
    for (; i < n; ++i) {
        const float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}
