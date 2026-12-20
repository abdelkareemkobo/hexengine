#ifndef HEX2_DMA_H
#define HEX2_DMA_H

/*
 * HexEngine v2 - DMA64 descriptor queue + clock pinning (Hexagon v81, verified rules):
 *   - ALWAYS keep src/dst cache bypass set: clearing it craters transfers 3.7x (35.8 vs 133 GB/s).
 *   - ALWAYS pin HAP_DCVS_VCORNER_MAX core + bus votes for the session (prevents 547 MHz DDR dips).
 * Descriptors are appended to the running chain with dmlink and retired by polling their done bit,
 * so several weight chunks stay in flight while HVX computes (same scheme as llama.cpp htp/dma-queue.h).
 */

#include "HAP_dcvs.h"
#include "HAP_power.h"
#include <stdint.h>
#include <string.h>

/* Type-9 2D descriptor with 24-bit fields, used as a single 1-row transfer */
typedef struct {
    void       *next;
    uint32_t    control;        /* [23:0] dst stride, [25:24] desc size (1 = 2D), [28] dst bypass, [29] src bypass, [31] done */
    const void *src;
    void       *dst;
    uint32_t    type;           /* [7:0] = 9 */
    uint32_t    width_rows_lo;  /* [23:0] row size, [31:24] rows[7:0] */
    uint32_t    stride_rows_hi; /* [7:0] rows[15:8], [31:8] src stride */
    uint32_t    offset;
} __attribute__((aligned(32))) hex2_dma_desc_t;

#define HEX2_DMA_2D          (1U << 24)
#define HEX2_DMA_BYPASS_BOTH (3U << 28)
#define HEX2_DMA_ORDER       (1U << 30) /* udma.h bit 30: wait for all prior descriptors before starting */
#define HEX2_DMA_DONE        (1U << 31)
#define HEX2_DMA_TYPE_2D_24B 9U
#define HEX2_DMA_MAX_BYTES   0x00F00000U /* split larger copies */
#define HEX2_DMAQ_CAP        64U         /* power of two */

typedef struct {
    hex2_dma_desc_t desc[HEX2_DMAQ_CAP];
    hex2_dma_desc_t idle;     /* initial chain tail (never submitted) */
    hex2_dma_desc_t *tail;
    uint32_t head;            /* sequence number of the next descriptor */
} hex2_dmaq_t;

static inline void hex2_dmaq_init(hex2_dmaq_t *q) {
    memset(q, 0, sizeof(*q));
    q->idle.control = HEX2_DMA_DONE;
    q->tail = &q->idle;
}

static inline int hex2_dmaq_done(const hex2_dmaq_t *q, uint32_t seq) {
    if (q->head - seq > HEX2_DMAQ_CAP) return 1; /* descriptor slot already recycled => long done */
    const volatile uint32_t *c = &q->desc[seq & (HEX2_DMAQ_CAP - 1U)].control;
    return (int)(*c >> 31);
}

static inline void hex2_dmaq_wait(const hex2_dmaq_t *q, uint32_t seq) {
    while (!hex2_dmaq_done(q, seq)) {
        uint32_t st;
        __asm__ volatile("%0 = dmpoll" : "=r"(st) :: "memory");
        (void)st;
    }
}

/* Append one contiguous copy with optional extra control flags (e.g. HEX2_DMA_ORDER). */
static inline uint32_t hex2_dmaq_push_flags(hex2_dmaq_t *q, void *dst, const void *src, uint32_t bytes, uint32_t extra_flags) {
    uint32_t seq = q->head;
    while (bytes > 0U) {
        const uint32_t n = (bytes > HEX2_DMA_MAX_BYTES) ? HEX2_DMA_MAX_BYTES : bytes;
        seq = q->head;
        hex2_dma_desc_t *d = &q->desc[seq & (HEX2_DMAQ_CAP - 1U)];
        if (seq >= HEX2_DMAQ_CAP) hex2_dmaq_wait(q, seq - HEX2_DMAQ_CAP); /* slot reuse */
        d->next           = NULL;
        d->control        = n | HEX2_DMA_2D | HEX2_DMA_BYPASS_BOTH | (bytes == n ? extra_flags : 0U);
        d->src            = src;
        d->dst            = dst;
        d->type           = HEX2_DMA_TYPE_2D_24B;
        d->width_rows_lo  = n | (1U << 24);
        d->stride_rows_hi = n << 8;
        d->offset         = 0U;
        __asm__ volatile("release(%0):at" :: "r"(d) : "memory");
        __asm__ volatile("dmlink(%0, %1)" :: "r"(q->tail), "r"(d) : "memory");
        q->tail = d;
        q->head++;
        dst = (uint8_t *)dst + n;
        src = (const uint8_t *)src + n;
        bytes -= n;
    }
    return seq;
}

/* Append one contiguous copy; returns the sequence number of its (last) descriptor. */
static inline uint32_t hex2_dmaq_push(hex2_dmaq_t *q, void *dst, const void *src, uint32_t bytes) {
    return hex2_dmaq_push_flags(q, dst, src, bytes, 0U);
}

static inline void hex2_dmaq_drain(hex2_dmaq_t *q) {
    if (q->head == 0U) return;
    hex2_dmaq_wait(q, q->head - 1U);
    uint32_t st;
    __asm__ volatile("%0 = dmwait" : "=r"(st) :: "memory");
    (void)st;
}

static inline void hex2_pin_max_clocks(void *power_ctx) {
    {
        HAP_power_request_t areq;
        memset(&areq, 0, sizeof(areq));
        areq.type = HAP_power_set_apptype;
        areq.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
        (void)HAP_power_set(power_ctx, &areq);
    }

    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = FALSE;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = HAP_DCVS_LPM_LEVEL1;
    req.dcvs_v3.set_latency = TRUE;
    req.dcvs_v3.latency = 2; /* HAP_power.h requires latency > 1 us */
#if (__HEXAGON_ARCH__ >= 79)
    (void)HAP_set_dcvs_v3_protected_bus_corners(&req, 1);
    (void)HAP_set_ddr_perf_mode(&req, 1);
#endif
    (void)HAP_power_set(power_ctx, &req);

    HAP_power_request_t vreq;
    memset(&vreq, 0, sizeof(vreq));
    vreq.type = HAP_power_set_HVX;
    vreq.hvx.power_up = TRUE;
    (void)HAP_power_set(power_ctx, &vreq);
}

/* HMX power + clock vote (prefill steps multiply FP16 tiles on HMX) */
static inline int hex2_vote_hmx(void *power_ctx, int enable) {
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power = TRUE;
    req.hmx_v2.power_up = enable ? TRUE : FALSE;
    req.hmx_v2.set_clock = enable ? TRUE : FALSE;
    req.hmx_v2.min_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
    return HAP_power_set(power_ctx, &req);
}

#endif /* HEX2_DMA_H */
