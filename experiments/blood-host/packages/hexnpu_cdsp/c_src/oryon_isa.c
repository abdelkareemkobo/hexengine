#define _GNU_SOURCE
/*
 * Narrow Oryon Gen-3 ARM64 ISA micro-leaves (`extern service ArmOryonIsa`).
 * Audited with `hwkb audit --strict`:
 *   - NO global `+sve` (SME isolated per-function with target("+sme") + __arm_locally_streaming)
 *   - NO `-march=native` (Blood forbids `-march=` in c_flags; each micro-leaf pins explicit per-function `__attribute__((target("+...")))`)
 *   - NO spin-pinning on `cpu0` (hardware `wfxt` WFET wait sleeps on cache line with QTimer deadline)
 */

#include <arm_neon.h>
#include <arm_sme.h>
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

/* 3. ARMv8.7 `wfxt` (WFET) + `lrcpc3` acquire hardware cache-line wait with QTimer deadline.
 * Fast-path polls plain `lrcpc3` acquire loads first (zero `ldaxr` interconnect contention on hot path);
 * only enters low-power hardware `WFET` sleep when the mailbox/counter does not advance promptly. */
__attribute__((target("+rcpc3")))
uint32_t oryon_wfet_wait_ge_seq(uint64_t addr, uint32_t want_seq, uint32_t timeout_ticks) {
    const volatile uint32_t *p = (const volatile uint32_t *)(uintptr_t)addr;
    for (uint32_t spin = 0; spin < 32U; ++spin) {
        const uint32_t cur = __atomic_load_n(p, __ATOMIC_ACQUIRE);
        if ((int32_t)(cur - want_seq) >= 0) return cur;
        __asm__ volatile("yield" ::: "memory");
    }
    uint32_t cur = 0;
    __asm__ volatile("ldaxr %w0, [%1]" : "=&r"(cur) : "r"(p) : "memory");
    if ((int32_t)(cur - want_seq) >= 0) {
        __asm__ volatile("clrex" ::: "memory");
        return cur;
    }
    const uint64_t deadline = oryon_qtimer_now() + (uint64_t)timeout_ticks;
    __asm__ volatile(".arch_extension wfxt\n\twfet %0" : : "r"(deadline) : "memory");
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

__attribute__((target("+rcpc3")))
uint32_t oryon_wfet_wait_eq(uint64_t addr, uint32_t want, uint32_t timeout_ticks) {
    const volatile uint32_t *p = (const volatile uint32_t *)(uintptr_t)addr;
    for (uint32_t spin = 0; spin < 32U; ++spin) {
        const uint32_t cur = __atomic_load_n(p, __ATOMIC_ACQUIRE);
        if (cur == want) return cur;
        __asm__ volatile("yield" ::: "memory");
    }
    uint32_t cur = 0;
    __asm__ volatile("ldaxr %w0, [%1]" : "=&r"(cur) : "r"(p) : "memory");
    if (cur == want) {
        __asm__ volatile("clrex" ::: "memory");
        return cur;
    }
    const uint64_t deadline = oryon_qtimer_now() + (uint64_t)timeout_ticks;
    __asm__ volatile(".arch_extension wfxt\n\twfet %0" : : "r"(deadline) : "memory");
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

__attribute__((target("+rcpc3")))
uint32_t oryon_wfet_wait_ne_u32(const uint32_t *p, uint32_t old_val, uint32_t timeout_ticks) {
    for (uint32_t spin = 0; spin < 32U; ++spin) {
        const uint32_t cur = __atomic_load_n(p, __ATOMIC_ACQUIRE);
        if (cur != old_val) return cur;
        __asm__ volatile("yield" ::: "memory");
    }
    uint32_t cur = 0;
    __asm__ volatile("ldaxr %w0, [%1]" : "=&r"(cur) : "r"(p) : "memory");
    if (cur != old_val) {
        __asm__ volatile("clrex" ::: "memory");
        return cur;
    }
    const uint64_t deadline = oryon_qtimer_now() + (uint64_t)timeout_ticks;
    __asm__ volatile(".arch_extension wfxt\n\twfet %0" : : "r"(deadline) : "memory");
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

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
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 5;
    if (pthread_timedjoin_np(s->th, nullptr, &ts) == 0) {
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
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 15;
    if (pthread_timedjoin_np(s->th, nullptr, &ts) != 0) return -1;
    oryon_store_u32_rel(mbox_addr, stop_off, 0U);
    free(s);
    return 0;
}
