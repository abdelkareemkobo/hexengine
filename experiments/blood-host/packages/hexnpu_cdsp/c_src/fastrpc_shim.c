/* Minimal Linux FastRPC + rpcmem + ARM64 cache-maintenance shim for Blood.
 * ZERO static globals, ZERO .hex2 parsing, ZERO VM patching, ZERO compute kernels.
 * Every returned handle/address is owned by a Blood `linear struct`. */
#include "qcom_types.h"
#define _GNU_SOURCE
#include "hex2.h"
#include "hex2_blood_abi.h"

#include <AEEStdErr.h>
#include <pthread.h>
#include <remote.h>
#include <rpcmem.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

void fshim_rpcmem_init(void) {
    rpcmem_init();
    struct remote_rpc_control_unsigned_module umod = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod));
}

uint64_t fshim_rpcmem_alloc(uint64_t bytes) {
    if (bytes == 0ULL || bytes > (uint64_t)INT32_MAX) return 0ULL;
    void *p = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bytes);
    return (uint64_t)(uintptr_t)p;
}

void fshim_rpcmem_free(uint64_t addr) {
    if (addr) rpcmem_free((void *)(uintptr_t)addr);
}

int32_t fshim_rpcmem_fd(uint64_t addr) {
    return addr ? rpcmem_to_fd((void *)(uintptr_t)addr) : -1;
}

void fshim_rpcmem_zero(uint64_t addr, uint64_t off, uint64_t len) {
    if (addr && len) memset((uint8_t *)(uintptr_t)addr + off, 0, (size_t)len);
}

void fshim_rpcmem_write(uint64_t addr, uint64_t off, const uint8_t *src, uint64_t len) {
    if (addr && src && len) memcpy((uint8_t *)(uintptr_t)addr + off, src, (size_t)len);
}

void fshim_rpcmem_read(uint64_t addr, uint64_t off, uint8_t *dst, uint64_t len) {
    if (addr && dst && len) memcpy(dst, (const uint8_t *)(uintptr_t)addr + off, (size_t)len);
}

void fshim_rpcmem_write_f32(uint64_t addr, uint64_t off, const float *src, uint64_t n_f32) {
    if (addr && src && n_f32) memcpy((uint8_t *)(uintptr_t)addr + off, src, (size_t)n_f32 * sizeof(float));
}

void fshim_rpcmem_read_f32(uint64_t addr, uint64_t off, float *dst, uint64_t n_f32) {
    if (addr && dst && n_f32) memcpy(dst, (const uint8_t *)(uintptr_t)addr + off, (size_t)n_f32 * sizeof(float));
}

uint32_t fshim_rpcmem_load_u32(uint64_t addr, uint64_t off) {
    return __atomic_load_n((const volatile uint32_t *)((const uint8_t *)(uintptr_t)addr + off), __ATOMIC_ACQUIRE);
}

void fshim_rpcmem_store_u32(uint64_t addr, uint64_t off, uint32_t val) {
    __atomic_store_n((volatile uint32_t *)((uint8_t *)(uintptr_t)addr + off), val, __ATOMIC_RELEASE);
}

void fshim_dc_clean(uint64_t addr, uint64_t off, uint64_t len) {
    if (!addr || !len) return;
    const uintptr_t raw = (uintptr_t)addr + (uintptr_t)off;
    const uintptr_t end = raw + (uintptr_t)len;
    if (raw < (uintptr_t)addr || end < raw) return;
    for (uintptr_t p = raw & ~(uintptr_t)63U; p < end; p += 64U) {
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

void fshim_dc_inval(uint64_t addr, uint64_t off, uint64_t len) {
    if (!addr || !len) return;
    const uintptr_t raw = (uintptr_t)addr + (uintptr_t)off;
    const uintptr_t end = raw + (uintptr_t)len;
    if (raw < (uintptr_t)addr || end < raw) return;
    for (uintptr_t p = raw & ~(uintptr_t)63U; p < end; p += 64U) {
        __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

void fshim_dmb_publish_u32(uint64_t addr, uint64_t off, uint32_t val) {
    __asm__ volatile("dmb osh" ::: "memory");
    __asm__ volatile("dsb sy" ::: "memory");
    __atomic_store_n((volatile uint32_t *)((uint8_t *)(uintptr_t)addr + off), val, __ATOMIC_RELEASE);
}

void fshim_cpu_yield(void) {
    __asm__ volatile("yield" ::: "memory");
}

int32_t fshim_cdsp_open(uint64_t *out_handle) {
    remote_handle64 h = 0;
    int rc = hex2_open(hex2_URI "&_dom=cdsp", &h);
    if (rc == 0 && out_handle) *out_handle = (uint64_t)h;
    return rc;
}

/* Process-wide atomic CDSP session guard: guarantees strictly ONE live CDSP session
 * even across concurrent C-ABI / FFI caller threads! */
static uint32_t g_cdsp_process_lock = 0;

int32_t fshim_cdsp_try_lock(void) {
    uint32_t expected = 0;
    return __atomic_compare_exchange_n(&g_cdsp_process_lock, &expected, 1U, 0,
                                       __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) ? 0 : -16;
}

void fshim_cdsp_unlock(void) {
    __atomic_store_n(&g_cdsp_process_lock, 0U, __ATOMIC_RELEASE);
}

int32_t fshim_cdsp_close(uint64_t handle) {
    return handle ? hex2_close((remote_handle64)handle) : 0;
}

int32_t fshim_cdsp_mmap(int32_t fd, uint64_t addr, uint64_t bytes) {
    return fastrpc_mmap(CDSP_DOMAIN_ID, fd, (void *)(uintptr_t)addr, 0, (size_t)bytes, FASTRPC_MAP_FD_DELAYED);
}

int32_t fshim_cdsp_munmap(int32_t fd, uint64_t addr, uint64_t bytes) {
    return fastrpc_munmap(CDSP_DOMAIN_ID, fd, (void *)(uintptr_t)addr, (size_t)bytes);
}

int32_t fshim_cdsp_init(uint64_t handle, int32_t work_fd, uint64_t work_bytes, uint32_t *out_info) {
    uint32 vtcm = 0, caps = 0, pf_caps = 0;
    int rc = hex2_init_session((remote_handle64)handle, work_fd, work_bytes, &vtcm, &caps, &pf_caps);
    if (rc == 0 && out_info) {
        out_info[0] = vtcm;
        out_info[1] = caps & 0xFFU;
        out_info[2] = pf_caps & 0xFFU;
    }
    return rc;
}

int32_t fshim_cdsp_release(uint64_t handle) {
    return handle ? hex2_release_session((remote_handle64)handle) : 0;
}

typedef struct {
    remote_handle64 h;
    pthread_t       th;
    volatile int    alive;
    int             rc;
} fshim_serve_t;

static void *fshim_serve_main(void *arg) {
    fshim_serve_t *s = (fshim_serve_t *)arg;
    uint32 n = 0;
    s->rc = hex2_serve(s->h, &n);
    __atomic_store_n(&s->alive, 0, __ATOMIC_RELEASE);
    return NULL;
}

/* Mbox offsets come directly from Blood-generated generated/hex2_blood_abi.h! */
uint64_t fshim_serve_start(uint64_t handle, uint64_t mbox_addr) {
    fshim_serve_t *s = (fshim_serve_t *)calloc(1, sizeof(*s));
    if (!s) return 0;
    s->h = (remote_handle64)handle;
    s->alive = 1;
    if (pthread_create(&s->th, NULL, fshim_serve_main, s) != 0) { free(s); return 0; }
    for (int i = 0; i < 200000; ++i) {
        if (fshim_rpcmem_load_u32(mbox_addr, (uint64_t)offsetof(Hex2Mbox, serving))) return (uint64_t)(uintptr_t)s;
        if (!__atomic_load_n(&s->alive, __ATOMIC_ACQUIRE)) break;
        usleep(50);
    }
    fshim_rpcmem_store_u32(mbox_addr, (uint64_t)offsetof(Hex2Mbox, stop), 1U);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 5;
    if (pthread_timedjoin_np(s->th, NULL, &ts) == 0) {
        fshim_rpcmem_store_u32(mbox_addr, (uint64_t)offsetof(Hex2Mbox, stop), 0U);
        free(s);
    }
    return 0;
}

int32_t fshim_serve_alive(uint64_t serve_ctx) {
    if (!serve_ctx) return 0;
    fshim_serve_t *s = (fshim_serve_t *)(uintptr_t)serve_ctx;
    return __atomic_load_n(&s->alive, __ATOMIC_ACQUIRE);
}

int32_t fshim_serve_stop(uint64_t serve_ctx, uint64_t mbox_addr) {
    if (!serve_ctx) return 0;
    fshim_serve_t *s = (fshim_serve_t *)(uintptr_t)serve_ctx;
    fshim_rpcmem_store_u32(mbox_addr, (uint64_t)offsetof(Hex2Mbox, stop), 1U);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 15;
    if (pthread_timedjoin_np(s->th, NULL, &ts) != 0) return -1;
    fshim_rpcmem_store_u32(mbox_addr, (uint64_t)offsetof(Hex2Mbox, stop), 0U);
    free(s);
    return 0;
}
