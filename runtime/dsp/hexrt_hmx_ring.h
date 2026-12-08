#ifndef HEXRT_HMX_RING_H
#define HEXRT_HMX_RING_H

#include <stddef.h>
#include <stdatomic.h>
#include <stdint.h>

enum {
    HEXRT_HMX_RING_OP_GEMM_F16 = 0, /* binary16 A, B and C */
    HEXRT_HMX_RING_OP_GEMM_I8 = 1,  /* u8 A x s8 B -> exact int32 byte planes */
    HEXRT_HMX_RING_OP_DRAFT_LOAD = 2, /* b_off only, packed signed weights */
    HEXRT_HMX_RING_OP_DRAFT_I8 = 3,   /* a_off and c_off only, signed input and int32 output */
    HEXRT_HMX_RING_OP_GEMM_I8_F16 = 4, /* u8 A x s8 B -> scaled binary16 C */
    HEXRT_HMX_RING_OP_GEMM_I8_REUSE_A = 5, /* exact int32 C, unchanged A hint */
    HEXRT_HMX_RING_OP_GEMM_NVFP4 = 6, /* compact B, binary16 A and C */
    HEXRT_HMX_RING_OP_MOE_NVFP4 = 7,  /* compact expert list, binary16 X, FP32 Y */
    HEXRT_HMX_RING_OP_YIELD = 8,      /* release HMX and keep the arenas mapped */
    HEXRT_HMX_RING_OP_POWER = 9,      /* a_off mode, b_off bus MB/s, c_off latency us; clocks out */
    HEXRT_HMX_RING_OP_GEMM_W4A8 = 10, /* u8 A x s4 B, common scale, two U8 digits */
    HEXRT_HMX_RING_OP_GEMM_W4A8_GROUPED = 11, /* original Q4_0 K32 scales, FP32 C */
    HEXRT_HMX_RING_OP_GEMM_Q8_0 = 12, /* original Q8_0 K32 scales, row-major FP32 C */
    HEXRT_HMX_RING_OP_GEMM_Q8_0_COMMON = 13, /* requantized Q8_0, one scale per row/channel */
    HEXRT_HMX_RING_OP_GEMM_Q8_0_F16 = 14, /* E-Graph: compact Q8_0 (1.06x) -> HVX in-VTCM FP16 -> HMX FP16 */
    HEXRT_HMX_RING_OP_GEMM_Q4_0_F16 = 15, /* Compact Q4_0 -> HVX vlut16 in-VTCM FP16 -> HMX FP16 */
    HEXRT_HMX_RING_OP_GEMM_VQ2D32_F16 = 16, /* HT-VQ2D32-S64 -> HVX FP16 -> HMX */
    HEXRT_HMX_RING_OP_FLASH_ATTN_F16 = 17, /* VTCM-resident FlashAttention: Q@K^T -> 8xHVX Softmax -> P@V */
};

#define HEXRT_Q8_F16_TILE_N 32U
#define HEXRT_Q8_F16_TILE_K 32U
#define HEXRT_Q8_F16_TILE_BYTES 1152U /* 8*128B int8 + 1*128B dup fp16 scales = 36B/col */
#define HEXRT_Q4_F16_TILE_BYTES 640U  /* 4*128B nibbles + 1*128B dup fp16 scales = 20B/col (0.625 B/w) */

/* Each N32/K256 group is 16 index vectors, 4 sign vectors, then 1 scale vector. */
#define HEXRT_VQ2D32_F16_TILE_BYTES 336U
#define HEXRT_VQ2D32_F16_GROUP_K 256U
#define HEXRT_VQ2D32_F16_GROUP_TILES 8U
#define HEXRT_VQ2D32_F16_GROUP_BYTES (HEXRT_VQ2D32_F16_GROUP_TILES * HEXRT_VQ2D32_F16_TILE_BYTES)
#define HEXRT_VQ2D32_F16_METADATA_BYTES 68U

typedef struct {
    uint32_t dma_wait, hvx_span, hvx_wait, hmx;
} hexrt_hmx_packed_profile_t;

#define HEXRT_Q8_0_HMX_MIN_M 8U
#define HEXRT_Q8_0_MAX_M 256U
#define HEXRT_Q8_0_MAX_K 8192U

#define HEXRT_HMX_W4A8_MAX_SHIFT 8U
#define HEXRT_HMX_W4A8_MAX_K 8192U
#define HEXRT_HMX_W4A8_REUSE_A 1U
#define HEXRT_HMX_W4A8_SWAP 2U

/* moe_flags for HEXRT_HMX_RING_OP_MOE_NVFP4. Zero selects the zero-padding
 * DMA64 + 8x HVX128 fixed-point path when every expert has at most
 * HEXRT_MOE_HVX_AUTO_ROWS rows and m <= HEXRT_MOE_HVX_MAX_TOKENS, else HMX.
 * HVX computes SiTU and accumulates in FP32 and rounds the hidden to
 * binary16 before Down, as HMX does. HEXRT_MOE_HVX_EXACT
 * keeps the FP32 hidden as two binary16 terms at twice the Down cost. */
#define HEXRT_MOE_FORCE_HMX 1U
#define HEXRT_MOE_FORCE_HVX 2U      /* EBADPARM unless rows <= HEXRT_MOE_HVX_MAX_ROWS and m <= 8 */
#define HEXRT_MOE_HVX_DMA_ONLY 4U   /* probe: stream every weight item, skip compute, Y undefined */
#define HEXRT_MOE_HVX_COMPUTE_ONLY 8U /* probe: skip weight DMA, compute on stale VTCM, Y undefined */
#define HEXRT_MOE_HVX_EXACT 16U     /* HVX: FP32 hidden into Down (hi + lo binary16) */
#define HEXRT_MOE_HVX_I16 32U       /* HVX: single-row, per-K16 fixed-point activations */
#define HEXRT_MOE_HMX_FP8 64U       /* HMX: FP16 A, FP8 E2M1 B, FP32 K16 scale reduction */
#define HEXRT_MOE_HVX_AUTO_ROWS 1U
#define HEXRT_MOE_HVX_MAX_ROWS 4U
#define HEXRT_MOE_HVX_MAX_TOKENS 8U

/* HEXRT_HMX_RING_OP_POWER mode bits, applied in this order. The DSP writes
 * core/HMX/DMA clock Hz to m/n/k, the HAP_power_set status bits to c_off,
 * max bus bandwidth (bytes/s) to dsp_pcycles and max MIPS << 32 | DCVS
 * enabled to dsp_qtimer_ticks. */
#define HEXRT_POWER_DEFAULT 1U      /* re-apply the session's DCVS_v3 MAX vote */
#define HEXRT_POWER_LATENCY 2U      /* DCVS_v3 sleep latency vote = c_off us */
#define HEXRT_POWER_BUS_BW 4U       /* mips_bw: bus b_off MB/s at 100% usage, max MIPS */
#define HEXRT_POWER_CORE_L3 8U      /* core corners TURBO_L3 instead of MAX */
#define HEXRT_POWER_BUS_L3 16U      /* bus corners TURBO_L3 instead of MAX */
#define HEXRT_POWER_LPM_ALL 32U     /* sleep_disable = LPM_ENABLE_ALL (A/B only) */
#define HEXRT_POWER_PERF_MODE 64U   /* DCVS enabled in PERFORMANCE_MODE with MAX corners */

#define HEXRT_NVFP4_TILE_K 64U
#define HEXRT_NVFP4_TILE_N 32U
#define HEXRT_NVFP4_BLOCK_BYTES 36U
#define HEXRT_NVFP4_TILE_QUANT_BYTES 1024U
#define HEXRT_NVFP4_TILE_BYTES (HEXRT_NVFP4_TILE_N * HEXRT_NVFP4_BLOCK_BYTES)
#define HEXRT_NVFP4_MAX_STORE_SHIFT 14U

#define HEXRT_HMX_MOE_MAX_TOKENS 256U
#define HEXRT_HMX_MAX_WEIGHT_ARENAS 5U
#define HEXRT_HMX_MOE_MAX_EXPERTS 128U
#define HEXRT_HMX_MOE_TOP_K 8U
#define HEXRT_HMX_MOE_MAX_ROUTES (HEXRT_HMX_MOE_MAX_TOKENS * HEXRT_HMX_MOE_TOP_K)
#define HEXRT_HMX_MOE_MAX_EMBD 2304U
#define HEXRT_HMX_MOE_MAX_FF 1152U

typedef struct {
    uint32_t gate_up_off, down_off, rows;
    float gate_up_scale, down_scale;
} hexrt_hmx_moe_expert_t;

typedef struct {
    uint16_t token, slot;
    float weight;
} hexrt_hmx_moe_route_t;

/* Follows the control slot in its uncached map. Compact rows follow the
 * experts in descriptor order. Offsets into the weight arena are in bytes. */
typedef struct {
    hexrt_hmx_moe_expert_t experts[HEXRT_HMX_MOE_MAX_EXPERTS];
    hexrt_hmx_moe_route_t routes[HEXRT_HMX_MOE_MAX_ROUTES];
} hexrt_hmx_moe_params_t;

_Static_assert(sizeof(hexrt_hmx_moe_expert_t) == 20 && sizeof(hexrt_hmx_moe_route_t) == 8,
               "NVFP4 MoE descriptor ABI");

#define HEXRT_HMX_I8_F16_MAX_K 32768U
#define HEXRT_HMX_I8_F16_SCALE 16384.0f

#define HEXRT_DRAFT_HIDDEN 2048U
#define HEXRT_DRAFT_OUTPUTS (4U * 512U)
#define HEXRT_DRAFT_WEIGHT_BYTES (HEXRT_DRAFT_HIDDEN * HEXRT_DRAFT_OUTPUTS)

/* One in-flight slot. Each side writes its own cache lines. Offsets refer to
 * the mapped arenas, and sequence 0 is the initial acknowledged state.
 * The DSP drains output DMA before publishing ack_seq. The host consumes
 * that acknowledgement before reusing the slot, then may read the completed
 * C range concurrently with the next command's disjoint C range. */
typedef struct {
    _Alignas(128) _Atomic uint32_t cmd_seq;
    _Atomic uint32_t stop_flag;
    uint32_t a_off, b_off, c_off;
    uint32_t m, n, k;
    uint32_t op; /* HEXRT_HMX_RING_OP_*; MoE uses m/n/k for tokens/embd/ff, b_off for expert count */
    uint32_t nvfp4_store_shift; /* Scale standalone NVFP4 C by 2^-shift before the binary16 store. */

    uint32_t cooperative; /* Defer the resource lease until the first command. */
    uint32_t weight_arena; /* MoE offsets are relative to this arena. */
    uint32_t extra_weights;
    int32_t extra_weight_fd[HEXRT_HMX_MAX_WEIGHT_ARENAS - 1];
    uint32_t extra_weight_bytes[HEXRT_HMX_MAX_WEIGHT_ARENAS - 1];
    uint32_t moe_flags; /* HEXRT_MOE_* for MoE commands */
    uint32_t w4_flags, w4_scale_off, w4_zp_off, w4_a_scale_off, w4_shift;
    uint32_t q8_a_scale_off;
    uint32_t packed_profile; /* 0 off, 1 trace, 2 trace with serialized DMA */

    _Alignas(128) _Atomic uint32_t ack_seq;
    _Atomic uint32_t ready;
    int32_t status;
    uint64_t dsp_pcycles, dsp_qtimer_ticks;
    uint64_t dsp_qtimer_start;
    hexrt_hmx_packed_profile_t packed_timing;
} hexrt_hmx_ring_ctrl_t;

_Static_assert(sizeof(_Atomic uint32_t) == 4 && ATOMIC_INT_LOCK_FREE == 2,
               "ring sequences must be lock-free 32-bit words");
_Static_assert(offsetof(hexrt_hmx_ring_ctrl_t, ack_seq) == 128 &&
               offsetof(hexrt_hmx_ring_ctrl_t, dsp_pcycles) == 144 &&
               sizeof(hexrt_hmx_ring_ctrl_t) == 256, "HMX ring control ABI");

#define HEXRT_HMX_RING_CTRL_BYTES (sizeof(hexrt_hmx_ring_ctrl_t) + sizeof(hexrt_hmx_moe_params_t))

#endif
