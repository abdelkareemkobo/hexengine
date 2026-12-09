/* libhexrt: Thin USearch-v3-style C99 single-struct DeviceContext for Snapdragon X2 Elite.
 * One shared library (`dlopen`) behind Python / Rust / Mojo / coding agents — zero llama.cpp. */

#ifndef HEXRT_H
#define HEXRT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hexrt_executor hexrt_executor_t;

typedef enum {
    HEXRT_KERNEL_VDOT_1ROW = 0,
    HEXRT_KERNEL_VDOT_4ROW_STRM = 1,
    HEXRT_KERNEL_I8MM_M4 = 2,
    HEXRT_KERNEL_SME_M16 = 3,
} hexrt_kernel_kind_t;

typedef struct {
    int32_t n_threads;      /* default 12, including the calling thread */
    int32_t core_start;     /* default 6 (Oryon Prime cluster 1+2: cpu6-17) */
    int32_t core_end;       /* default 17 */
} hexrt_executor_config_t;

typedef struct {
    hexrt_executor_t *executor;
    const int8_t *w;        /* [N, K] row-major INT8 weights */
    const int8_t *x;        /* [M, K] row-major INT8 activations */
    int32_t *y;             /* [M, N] row-major INT32 outputs */
    int32_t n;              /* output rows (multiple of 4) */
    int32_t k;              /* inner dim (multiple of 32) */
    int32_t m;              /* batch size (1 or 4) */
    int32_t kernel_kind;    /* hexrt_kernel_kind_t */
    int32_t repeats;        /* timed repeats (default 1) */
    /* Outputs filled by libhexrt */
    double best_ms;
    double achieved_gb_s;
    double achieved_gops;
    int32_t status;         /* 0 = ok */
} hexrt_gemv_i8_t;

typedef struct {
    int32_t domain_id;      /* 3 = CDSP */
    int32_t unsigned_pd;    /* 1 = unsigned PD */
    uint32_t dsp_arch;      /* e.g. 0x8081 for v81 */
    uint32_t vtcm_bytes;    /* e.g. 8388608 */
    uint32_t hvx_units;     /* e.g. 8 */
    int32_t status;         /* 0 = ok */
} hexrt_npu_info_t;

hexrt_executor_t *hexrt_executor_create(const hexrt_executor_config_t *cfg);
void hexrt_executor_destroy(hexrt_executor_t *exec);
int32_t hexrt_gemv_i8(hexrt_gemv_i8_t *req);
void hexrt_pack_sme_i8(const int8_t *src, int8_t *dst, int32_t rows, int32_t k);
uint64_t hexrt_query_sme_svl_bytes(void);

#define HEXRT_NVFP4_BLOCK_ELEMENTS 64
#define HEXRT_NVFP4_ACTIVE_EXPERTS 8

/* GGML block_nvfp4. Within each group of 16, the low nibbles
 * encode elements 0..7 and the high nibbles encode elements 8..15. */
typedef struct {
    uint8_t d[4];
    uint8_t qs[32];
} hexrt_nvfp4_block_t;

typedef enum {
    HEXRT_NVFP4_F32 = 0,
    HEXRT_NVFP4_F16 = 1,
} hexrt_nvfp4_input_t;

/* Single-token GEMV, with FP32 accumulation and output. K is a positive
 * multiple of 64. The rows contain contiguous GGML blocks. Output storage
 * must be disjoint from the inputs. FP16 values are in uint16_t storage. */
typedef struct {
    hexrt_executor_t *executor;
    const hexrt_nvfp4_block_t *w; /* [n, k/64] */
    const void *x;               /* [k], float or IEEE binary16 */
    float *y;                    /* [n] */
    int32_t n;
    int32_t k;
    int32_t x_type;              /* hexrt_nvfp4_input_t */
    int32_t repeats;             /* default 1 */
    double best_ms;
    double achieved_gb_s;        /* packed weight bytes / time */
    int32_t status;
} hexrt_gemv_nvfp4_t;

/* Single-token MoE SiTU experts. One pool dispatch per repeat.
 * embd and ff are positive multiples of 64. Selected experts are reduced
 * in routing-array order. Optional GGUF scales have one entry per expert.
 * All writable buffers must be disjoint from each other and the inputs. */
typedef struct {
    hexrt_executor_t *executor;
    const hexrt_nvfp4_block_t *gate_up; /* [n_experts, 2*ff, embd/64], gate then up */
    const hexrt_nvfp4_block_t *down;    /* [n_experts, embd, ff/64] */
    const void *x;                     /* [embd], float or IEEE binary16 */
    float *y;                          /* [embd] */
    float *hidden;                     /* FP32 scratch [8, ff] */
    const float *gate_up_scales;       /* [n_experts] or NULL */
    const float *down_scales;          /* [n_experts] or NULL */
    int32_t expert_ids[HEXRT_NVFP4_ACTIVE_EXPERTS];
    float expert_weights[HEXRT_NVFP4_ACTIVE_EXPERTS];
    int32_t n_experts;
    int32_t embd;
    int32_t ff;
    int32_t x_type;
    float situ_beta;
    float situ_linear_beta;            /* <= 0 leaves up linear */
    int32_t repeats;
    double best_ms;
    double achieved_gb_s;
    int32_t status;
} hexrt_moe_nvfp4_t;

int32_t hexrt_gemv_nvfp4(hexrt_gemv_nvfp4_t *req);
int32_t hexrt_moe_nvfp4(hexrt_moe_nvfp4_t *req);

/* Reorder GGML B[N,K] into compact (n/32, k/64) tiles, with K divisible
 * by 64 and N by 32. Each tile holds 1024 quant bytes followed by 128 scale
 * bytes [4][32]. Each 16-K block has two quant vectors of [32][4] bytes.
 * Bytes for each column are reordered from GGML as {0,2,1,3} in the first
 * vector and {4,6,5,7} in the second. Both original nibbles are preserved.
 * Source and destination must each hold N*(K/64)*36 bytes
 * and be disjoint. Reorder once at model load or on expert cache fill.
 */
int32_t hexrt_pack_hmx_nvfp4(void *dst, const hexrt_nvfp4_block_t *src, uint32_t n, uint32_t k);

/* Unified zero-copy rpcmem (shared by Oryon Prime CPU & Hexagon v81 NPU) */
void *hexrt_rpcmem_alloc(uint64_t bytes);
int32_t hexrt_rpcmem_to_fd(void *ptr);
void hexrt_rpcmem_free(void *ptr);

typedef struct {
    const int32_t *a;
    const int32_t *b;
    int32_t *c;
    int32_t n;
    uint64_t dsp_pcycles;
    uint64_t dsp_usec;
    double host_wall_ms;
    int32_t status;
} hexrt_npu_add_i32_t;

typedef struct {
    const int8_t *w;
    const int8_t *x;
    int32_t *y;
    uint32_t n_rows;
    uint32_t k_cols;
    uint64_t dsp_pcycles;
    uint64_t dsp_usec;
    double host_wall_ms;
    int32_t status;
} hexrt_npu_gemv_i8_t;

/* Packed binary16 GEMM C[M,N] = A[M,K] * B[K,N].
 * M, N and K are positive multiples of 32. Each 32x32 tile stores row
 * pairs interleaved by column: element (r,c) is at (r/2)*64 + 2*c + r%2.
 * Tiles are ordered (m_tile,k_tile) for A, (n_tile,k_tile) for B, and
 * (m_tile,n_tile) for C. Use distinct rpcmem allocations for C and inputs.
 * C uses the native HMX FP16 store conversion. Resident mode must fit all
 * three packed matrices in VTCM. DMA64 mode stages B in column tiles when
 * needed and streams M panels if A cannot stay resident.
 * DSP counters total all repeats. Resident timings include only GEMM and
 * the HMX store fence. DMA64 timings include the DDR input and output
 * transfers for every repeat. The qtimer runs at 19.2 MHz.
 */
typedef struct {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *c;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t repeats;
    uint32_t use_dma64;
    uint64_t dsp_pcycles;
    uint64_t dsp_qtimer_ticks;
    double host_wall_ms;
    int32_t status;
} hexrt_npu_gemm_f16_t;

/* Exact native W8A8 HMX GEMM: C[M,N] (int32) = A[M,K] (uint8) x B[K,N] (int8).
 * M and N are positive multiples of 64, K of 32. No rounding or saturation.
 * A: 64x32 tiles in (m_tile,k_tile) order; element (r,k) at byte r*32 + k.
 * B: for each 64-column pair and each k_tile, two 32x32 tiles (left, right)
 *    of 1024 bytes; element (k,c) at byte (k/4)*128 + c*4 + k%4.
 * C: 64x32 tiles in (m_tile,n_tile) order, 8192 bytes each: four 2048-byte
 *    planes, plane p holding byte p of the little-endian int32 at r*32 + c.
 *    hexrt_hmx_i8_unpack converts to row-major int32.
 * For signed activations pass a + 128 and subtract 128 * column sums of B.
 * Resident mode keeps A, B and C in VTCM and times only the HMX GEMM.
 * DMA64 mode keeps the smaller of A and B in VTCM and double-buffers panels
 * of the other with chained DMA64 prefetch and C writeback overlapping HMX.
 */
typedef struct {
    const uint8_t *a;
    const int8_t *b;
    int32_t *c;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t repeats;
    uint32_t use_dma64;
    uint64_t dsp_pcycles;
    uint64_t dsp_qtimer_ticks;
    double host_wall_ms;
    int32_t status;
} hexrt_npu_gemm_i8_t;

/* Convert HMX int32 byte-plane tiles (m x n) into row-major int32 with stride ldc. */
void hexrt_hmx_i8_unpack(const void *planes, int32_t *c, uint32_t m, uint32_t n, uint32_t ldc);

/* Each expert uses the GEMM tile layout. N and K are positive multiples of
 * 32. M is the positive logical row count. Pack A and reserve C with M
 * rounded up to 32, zero-fill A's padding rows, and consume only M rows of C.
 * Byte offsets are relative to the corresponding rpcmem base and must be
 * multiples of 2048. Supply disjoint C ranges for independent outputs.
 */
typedef struct {
    uint32_t m_rows;
    uint32_t n_cols;
    uint32_t k_cols;
    uint32_t a_off_bytes;
    uint32_t b_off_bytes;
    uint32_t c_off_bytes;
} hexrt_npu_moe_expert_f16_t;

/* One DMA64/HMX RPC for all experts. A, B and C are rpcmem allocation bases,
 * with C separate from the inputs. Sizes are in bytes. Keep the buffers and
 * descriptors alive for the call. DSP counters include all expert transfers
 * and GEMMs. On a hardware error, C may contain partial results.
 */
typedef struct {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *c;
    const hexrt_npu_moe_expert_f16_t *experts;
    uint32_t a_bytes;
    uint32_t b_bytes;
    uint32_t c_bytes;
    uint32_t n_experts;
    uint64_t dsp_pcycles;
    uint64_t dsp_qtimer_ticks;
    double host_wall_ms;
    int32_t status;
} hexrt_npu_moe_batch_f16_t;

/* Direct Hexagon v81 CDSP FastRPC DeviceContext (zero llama.cpp) */
int32_t hexrt_npu_probe(hexrt_npu_info_t *info);
int32_t hexrt_npu_hvx_add_i32(hexrt_npu_add_i32_t *req);
int32_t hexrt_npu_hvx_gemv_i8(hexrt_npu_gemv_i8_t *req);
int32_t hexrt_npu_hmx_gemm_f16(hexrt_npu_gemm_f16_t *req);
int32_t hexrt_npu_hmx_moe_batch_f16(hexrt_npu_moe_batch_f16_t *req);
int32_t hexrt_npu_hmx_gemm_i8(hexrt_npu_gemm_i8_t *req);
void hexrt_npu_shutdown(void);
/* INT8 HMX bring-up probe (raw tile bytes, see hexrt_dsp_impl.c). */
int32_t hexrt_npu_hmx_i8_probe(const uint8_t *act, uint32_t act_bytes, const uint8_t *wt,
                               uint32_t wt_bytes, const uint32_t *bias, uint32_t bias_words,
                               const uint32_t *cvt_ctrl, uint32_t n_cvt, uint8_t *out,
                               uint32_t mode, uint32_t act_range, uint32_t wt_range,
                               uint32_t out_range);

/* Raw VTCM tiles for kernels/probe_hmx_v81_isa.py. The probe writes 16 KiB. */
int32_t hexrt_npu_hmx_v81_probe(const uint8_t *a, uint32_t a_bytes, const uint8_t *b,
                                 uint32_t b_bytes, const uint32_t *bias, uint32_t mode,
                                 uint32_t k_tiles, uint32_t repeats, uint32_t convert,
                                 uint8_t *out, uint64_t *pcycles, uint64_t *qtimer_ticks,
                                 uint32_t *hmx_hz, int32_t *hmx_clock_status);

/* Explicit handle ownership for callers that keep their own CDSP session. */
int32_t hexrt_npu_open(uint64_t *handle);
int32_t hexrt_npu_close(uint64_t handle);
/* Reserve and open a distinct unsigned CDSP session. Index zero uses the
 * default session. Reuse the returned effective domain for that session. */
int32_t hexrt_npu_open_cdsp_session(uint32_t index, uint64_t *handle, int32_t *domain);
int32_t hexrt_npu_hmx_gemm_f16_on_handle(uint64_t handle, hexrt_npu_gemm_f16_t *req);
int32_t hexrt_npu_hmx_gemm_i8_on_handle(uint64_t handle, hexrt_npu_gemm_i8_t *req);

/* Persistent, single-producer DMA64/HMX queue for the same packed GEMM.
 * Both arenas must be distinct rpcmem allocation bases, with page-aligned
 * sizes. Keep them and the exclusive CDSP handle alive through ring_close.
 * Each command supplies tile-aligned pointers into the arenas (A and C in
 * workspace, B in weights), repeats=1, use_dma64=1. Do not modify the buffers
 * during a command or use the handle for other RPCs while the ring is live.
 * An idle worker exits after five seconds. GEMM returns -EPIPE on idle exit;
 * close the worker before reopening. Close joins the worker and unmaps it.
 */
typedef struct hexrt_hmx_ring hexrt_hmx_ring_t;
int32_t hexrt_npu_hmx_ring_open(uint64_t handle, const void *weights, uint32_t weights_bytes,
                               void *workspace, uint32_t workspace_bytes, hexrt_hmx_ring_t **out);
/* A cooperative fused-MoE ring keeps its arenas mapped while yielding the
 * HMX lease. Yield the current ring before submitting to a different ring. */
int32_t hexrt_npu_hmx_ring_open_cooperative(uint64_t handle, int32_t domain,
                                           const void *weights, uint32_t weights_bytes,
                                           void *workspace, uint32_t workspace_bytes, hexrt_hmx_ring_t **out);
int32_t hexrt_npu_hmx_ring_yield(hexrt_hmx_ring_t *ring);
int32_t hexrt_npu_hmx_ring_gemm(hexrt_hmx_ring_t *ring, hexrt_npu_gemm_f16_t *req);
/* Same queue for the W8A8 GEMM: A and C (16 KiB of C per 64x64) in workspace. */
int32_t hexrt_npu_hmx_ring_gemm_i8(hexrt_hmx_ring_t *ring, hexrt_npu_gemm_i8_t *req);

typedef struct {
    uint64_t dsp_pcycles, dsp_qtimer_ticks;
    double host_wall_ms;
} hexrt_npu_ring_timing_t;

/* Submit copies the descriptor and returns after publication. One command
 * may be outstanding on the single-producer ring. A second submission
 * returns -EBUSY until wait consumes the acknowledgement. Keep the command's
 * A, B and C ranges reserved until wait returns, or close has joined the
 * worker. Access to disjoint ranges, including earlier outputs, is allowed.
 * Wait acquires completed DMA writes and returns the command status. Timing
 * is optional; host_wall_ms includes host work between submit and wait.
 * Closing with a pending command may discard its result.
 */
int32_t hexrt_npu_hmx_ring_submit_f16(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_f16_t *req);
/* Compact B from hexrt_pack_hmx_nvfp4 (128-byte aligned). A and C use
 * the FP16 HMX layout and 2048-byte alignment. Pass logical M, allocate A
 * and C with M rounded up to 32, and zero-fill A's padding. Only the
 * logical rows of C are needed. Padded A and two B/C panels must fit
 * the ring's VTCM lease. Apply the GGUF's separate FP32 expert scale
 * in the caller's epilogue. */
int32_t hexrt_npu_hmx_ring_submit_nvfp4(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                      uint16_t *c, uint32_t m, uint32_t n, uint32_t k);
int32_t hexrt_npu_hmx_ring_gemm_nvfp4(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                    uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                    hexrt_npu_ring_timing_t *timing);
/* Same GEMM with an exact power-of-two accumulator scale before the FP16
 * store. C holds the projection multiplied by 2^-store_shift (shift 0..14). */
int32_t hexrt_npu_hmx_ring_gemm_nvfp4_scaled(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                            uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                            uint32_t store_shift, hexrt_npu_ring_timing_t *timing);

/* All buffers are 128-byte aligned. B holds n*k bytes in HMX i8 B tile
 * order, followed by FP16 scales in [N/64][K/32][64] order. A and its
 * FP32 scales are K32-major. A holds signed bytes at M<8 and unsigned
 * (signed + 128) bytes at M>=8. Only HMX A is padded to a multiple of
 * 64 rows. Scales and row-major FP32 C always have logical M rows.
 * Each scale product, scaled dot and running sum rounds to FP32. */
/* Convert GGML row-major Q8_0 blocks to B. Both ranges hold n*k/32*34 bytes. */
int32_t hexrt_pack_q8_0_weights(void *dst, const void *src, uint32_t n, uint32_t k);
/* Prepare A and its scales directly in disjoint workspace ranges. Source
 * is row-major GGML Q8_0 when common=0 and row-major FP32 when common=1. */
int32_t hexrt_pack_q8_0_activations(void *codes, float *scales, const void *src,
                                   uint32_t m, uint32_t k, uint32_t common);
int32_t hexrt_npu_hmx_ring_submit_q8_0(hexrt_hmx_ring_t *ring, const void *a, const void *b,
                                     const float *a_scales, float *c, uint32_t m, uint32_t n, uint32_t k);
int32_t hexrt_npu_hmx_ring_gemm_q8_0(hexrt_hmx_ring_t *ring, const void *a, const void *b,
                                   const float *a_scales, float *c, uint32_t m, uint32_t n, uint32_t k,
                                   hexrt_npu_ring_timing_t *timing);
/* Opt-in requantization. Common B holds n*k bytes in HMX tile order
 * followed by n FP16 scales. Common A holds unsigned codes in W8A8 A
 * tile order with M rounded up to 64 and m FP32 scales. Logical M>=8. */
int32_t hexrt_pack_q8_0_common_weights(void *dst, const void *src, uint32_t n, uint32_t k);
int32_t hexrt_pack_hmx_q8_f16(void *dst, const void *src, uint32_t n, uint32_t k);
int32_t hexrt_npu_hmx_ring_submit_q8_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                         uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                         uint32_t panel_override, uint32_t store_shift);
int32_t hexrt_npu_hmx_ring_gemm_q8_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                       uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                       uint32_t panel_override, uint32_t store_shift,
                                       hexrt_npu_ring_timing_t *timing);
int32_t hexrt_pack_hmx_q4_f16(void *dst, const void *src, uint32_t n, uint32_t k);
int32_t hexrt_npu_hmx_ring_submit_q4_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                         uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                         uint32_t panel_override, uint32_t store_shift);
int32_t hexrt_npu_hmx_ring_gemm_q4_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                       uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                       uint32_t panel_override, uint32_t store_shift,
                                       hexrt_npu_ring_timing_t *timing);
typedef struct {
    uint16_t table_a[16], table_b[16]; /* binary16 centroid components */
    float tensor_scale;
} hexrt_vq2d32_f16_metadata_t;

/* HT-VQ2D32-S64: n is a multiple of 32 and k a multiple of 256.
 * Input is row-major N x (K/2) 5-bit codes in bytes (high bit of the
 * 5-bit code is the antipodal sign), and N x (K/64) UE4M3 scale bytes
 * (0 and 127 encode zero, 128..255 are invalid). The inputs and destination
 * must be disjoint. Allocate n*k/1024*336 + 68 bytes at 128-byte alignment.
 * The 68-byte trailer stores the codebooks and FP32 tensor scale. */
int32_t hexrt_pack_hmx_vq2d32_f16(void *dst, const uint8_t *pair_codes, const uint8_t *scales,
                                 const hexrt_vq2d32_f16_metadata_t *metadata, uint32_t n, uint32_t k);
/* A and C use the FP16 HMX layout with 4096-byte alignment and M padded
 * to 32. Zero-fill padded A rows. Apply orthonormal block-32 Hadamard to A
 * before packing. The caller multiplies C by tensor_scale * 2^store_shift
 * in FP32. store_shift is 0..14 and panel_override=0 selects automatic sizing. */
int32_t hexrt_npu_hmx_ring_submit_vq2d32_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                           uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                           uint32_t panel_override, uint32_t store_shift);
int32_t hexrt_npu_hmx_ring_gemm_vq2d32_f16(hexrt_hmx_ring_t *ring, const uint16_t *a, const void *b,
                                         uint16_t *c, uint32_t m, uint32_t n, uint32_t k,
                                         uint32_t panel_override, uint32_t store_shift,
                                         hexrt_npu_ring_timing_t *timing);
/* True VTCM-Resident FlashAttention (op 17):
 * Q[m_pad, d] in workspace, K^T[kv_pad, d] and V[kv_pad, d] in weights_arena,
 * O[m_pad, d] in workspace. All 2048-B aligned. Zero DDR traffic for S or P! */
int32_t hexrt_npu_hmx_ring_submit_flash_attn_f16(hexrt_hmx_ring_t *ring, const uint16_t *q,
                                                 const uint16_t *kt, const uint16_t *v,
                                                 uint16_t *o, uint32_t m_real, uint32_t kv_real,
                                                 uint32_t d, uint32_t row_offset, uint32_t is_causal);
int32_t hexrt_npu_hmx_ring_submit_q8_0_common(hexrt_hmx_ring_t *ring, const void *a, const void *b,
                                            const float *a_scales, float *c, uint32_t m, uint32_t n, uint32_t k);
int32_t hexrt_npu_hmx_ring_gemm_q8_0_common(hexrt_hmx_ring_t *ring, const void *a, const void *b,
                                          const float *a_scales, float *c, uint32_t m, uint32_t n, uint32_t k,
                                          hexrt_npu_ring_timing_t *timing);

typedef struct {
    uint16_t token; /* Input/output row index. */
    uint16_t slot;  /* Original router order, 0 through 7 (unique per token). */
    float weight;  /* Router weight before the expert down scale. */
} hexrt_npu_moe_nvfp4_route_t;

typedef struct {
    uint32_t gate_up_off, down_off; /* Byte offsets in the packed weights arena. */
    uint32_t rows;                 /* Number of routes for this expert. */
    float gate_up_scale, down_scale;
    const hexrt_npu_moe_nvfp4_route_t *routes;
} hexrt_npu_moe_nvfp4_expert_t;

/* One cooperative ring over up to five separate FastRPC weight buffers. */
int32_t hexrt_npu_hmx_ring_open_moe_arenas(uint64_t handle, int32_t domain,
    const void *const *weights, const uint32_t *weights_bytes, uint32_t count,
    void *workspace, uint32_t workspace_bytes, hexrt_hmx_ring_t **out);

/* MoE SiTU with separate gate/up and down scales, one expert descriptor
 * per active expert and no repeated token within an expert. Gate then up
 * are packed as one matrix by hexrt_pack_hmx_nvfp4. X[M,embd] (binary16) and
 * Y[M,embd] (FP32) are row-major, 128-byte aligned and disjoint in workspace.
 * Supports M=1..256 and U=1..128. When routed outputs exceed VTCM, reserve
 * up to 2*M*8*embd bytes of scratch after the later of X and Y. embd/ff are positive multiples of 64 up
 * to 2304/1152. Missing slots contribute zero. On success Y is overwritten
 * in router slot order. HMX applies a power-of-two factor from each
 * expert scale before storing its projection in FP16. HVX applies the
 * residual scales in FP32 and stores hidden A in FP16.
 * Expert descriptors and routes are copied during submit. */
int32_t hexrt_npu_hmx_ring_submit_moe_nvfp4_arena(hexrt_hmx_ring_t *ring, uint32_t arena,
    const uint16_t *x, float *y, uint32_t m, uint32_t embd, uint32_t ff,
    const hexrt_npu_moe_nvfp4_expert_t *experts, uint32_t count);
int32_t hexrt_npu_hmx_ring_submit_moe_nvfp4(hexrt_hmx_ring_t *ring, const uint16_t *x, float *y,
                                          uint32_t m, uint32_t embd, uint32_t ff,
                                          const hexrt_npu_moe_nvfp4_expert_t *experts, uint32_t count);
int32_t hexrt_npu_hmx_ring_moe_nvfp4(hexrt_hmx_ring_t *ring, const uint16_t *x, float *y,
                                   uint32_t m, uint32_t embd, uint32_t ff,
                                   const hexrt_npu_moe_nvfp4_expert_t *experts, uint32_t count,
                                   hexrt_npu_ring_timing_t *timing);
/* Path selection for later MoE submits on this ring (HEXRT_MOE_* in
 * dsp/hexrt_hmx_ring.h). The default 0 runs commands whose experts each have
 * one row (M <= 8) on the zero-padding DMA64 + 8x HVX128 path with per-K16
 * fixed-point activations, FP32 accumulation and SiTU, and a binary16
 * hidden. Other commands use FP16 HMX. HEXRT_MOE_HVX_I16 explicitly selects
 * the fixed-point path for single-row experts with finite activations.
 * HEXRT_MOE_HVX_EXACT keeps the hidden in FP32. HEXRT_MOE_HMX_FP8 uses FP8 E2M1 weights
 * and FP32 K16 scale reduction. Unknown or conflicting flags return -EINVAL. */
int32_t hexrt_npu_hmx_ring_set_moe_flags(hexrt_hmx_ring_t *ring, uint32_t flags);

typedef struct {
    uint32_t core_hz, hmx_hz, dma_hz; /* 0 when the query failed */
    uint32_t failed;                  /* HAP_power_set/get failure bits, see HEXRT_POWER_* */
    uint64_t max_bus_bw;              /* bytes/s reported by HAP_power_get_max_bus_bw */
    uint32_t max_mips;
    uint32_t dcvs_enabled;
} hexrt_npu_power_info_t;

/* Apply HEXRT_POWER_* votes for this ring's DSP session and read clocks. */
int32_t hexrt_npu_hmx_ring_power(hexrt_hmx_ring_t *ring, uint32_t mode, uint32_t bus_mbps,
                                uint32_t latency_us, hexrt_npu_power_info_t *info);
int32_t hexrt_npu_hmx_ring_submit_i8(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_i8_t *req);
/* Same as submit_i8. The caller may use this after a GEMM with the same
 * unchanged A, M and K. The DSP reloads A if it is no longer resident. */
int32_t hexrt_npu_hmx_ring_submit_i8_reuse_a(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_i8_t *req);
/* Same inputs and tile order as submit_i8. C holds row-major binary16
 * within each 64x32 tile, computed from the raw accumulator via FP32 and
 * scaled by 1/16384. Read C after ring_wait. K must be <= 32768. */
int32_t hexrt_npu_hmx_ring_submit_i8_f16(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_i8_t *req);

/* Native W4A8. M/N must be multiples of 64 and K a multiple of 32.
 * A is [M64][K32][2048 bytes], with byte 128*(r/4)+4*k+r%4.
 * B is [N64][K32][1024 bytes], at byte 128*(k/4)+4*(n%32)+k%4,
 * with signed low/high nibbles for the first/second 32 columns.
 * C is [M64][N32]. Each common-scale tile has two row-major 2048-byte planes
 * holding floor(raw/2^shift) modulo 65536 at r*32+n.
 * For grouped dots, supply all three scale/correction pointers, shift=0,
 * and U8 activations in [1,255]. The two weight sidecars are [N64][K32][64]
 * (original FP16 scale bits and 128*sum(s4)), and a_scale is [M].
 * Grouped C holds FP32 at 128*(r/4)+4*n+r%4 in each tile. All buffers
 * live in the ring arenas. reuse_a permits reuse after a W4A8 command
 * with the same unchanged A and shape, including a_scale for grouped C.
 * swap uses both fixed-point accumulators for adjacent common-scale tiles. */
typedef struct {
    const uint8_t *a, *b;
    void *c;
    const uint16_t *w_scale;
    const int16_t *w_zp;
    const float *a_scale;
    uint32_t m, n, k, shift, reuse_a, swap;
} hexrt_npu_gemm_w4a8_t;

int32_t hexrt_npu_hmx_ring_submit_w4a8(hexrt_hmx_ring_t *ring, const hexrt_npu_gemm_w4a8_t *req);
int32_t hexrt_npu_hmx_ring_wait(hexrt_hmx_ring_t *ring, hexrt_npu_ring_timing_t *timing);
/* Absolute DSP QTimer start for traced integer GEMMs. Zero when unavailable. */
int32_t hexrt_npu_hmx_ring_wait_clocked(hexrt_hmx_ring_t *ring, hexrt_npu_ring_timing_t *timing,
                                      uint64_t *qtimer_start);

/* LOAD copies packed signed B[2048, 4 * 512] from the weights arena using
 * the W8A8 HMX B layout. The copy lasts until the next LOAD or worker exit
 * (including the idle watchdog). While resident, regular GEMMs use the
 * remaining VTCM and fail if their minimum scratch does not fit.
 * DRAFT reads 2048 contiguous int8 values and writes 4 * 512 exact int32
 * values in head-major order. Both ranges are in workspace.
 * All arena pointers must be 2048-byte aligned. Timing may be NULL.
 */
int32_t hexrt_npu_hmx_ring_draft_load(hexrt_hmx_ring_t *ring, const int8_t *weights,
                                     hexrt_npu_ring_timing_t *timing);
int32_t hexrt_npu_hmx_ring_draft_i8(hexrt_hmx_ring_t *ring, const int8_t *hidden, int32_t *output,
                                   hexrt_npu_ring_timing_t *timing);
int32_t hexrt_npu_hmx_ring_close(hexrt_hmx_ring_t *ring);

/* ---- 8-Level NPU Power Mode & Smart Host Polling ---- */
typedef enum {
    HEXRT_POWER_LOW_POWER_SAVER = 0,
    HEXRT_POWER_POWER_SAVER = 1,
    HEXRT_POWER_HIGH_POWER_SAVER = 2,
    HEXRT_POWER_LOW_BALANCED = 3,
    HEXRT_POWER_BALANCED = 4,
    HEXRT_POWER_HIGH_PERFORMANCE = 5,
    HEXRT_POWER_SUSTAINED_HIGH_PERFORMANCE = 6,
    HEXRT_POWER_BURST = 7,
    HEXRT_POWER_MODE_COUNT = 8
} hexrt_power_mode_t;

int32_t hexrt_set_power_mode(hexrt_power_mode_t mode);
hexrt_power_mode_t hexrt_get_power_mode(void);
int32_t hexrt_parse_power_mode(const char *name, hexrt_power_mode_t *out);
const char *hexrt_power_mode_name(hexrt_power_mode_t mode);

/* ---- Clean FastRPC NPU Session Release / Reacquire ---- */
int32_t hexrt_npu_release_session(void);
int32_t hexrt_npu_reacquire_session(void);

/* ---- Largest-First IOVA Arena Layout Planner (Anti-Fragmentation) ---- */
typedef struct {
    uint32_t id;
    uint64_t size;
    uint64_t offset; /* filled by hexrt_arena_plan_largest_first */
} hexrt_arena_item_t;

uint64_t hexrt_arena_plan_largest_first(hexrt_arena_item_t *items, size_t count, uint64_t align);

/* ---- Orthonormal Block-32 Fast Walsh-Hadamard Transform (Outlier Smoothing) ---- */
void hexrt_fwht_b32_f32(float *data, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_H */
