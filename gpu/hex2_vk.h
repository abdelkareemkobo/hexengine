/*
 * HexEngine v2 - Standalone Adreno Vulkan dp4acc compute backend.
 * Zero external Vulkan header dependencies (uses gpu/vk_min.h + dlopen).
 */
#ifndef HEX2_VK_H
#define HEX2_VK_H

#include "hex2_format.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hex2_vk_ctx hex2_vk_ctx_t;

#define HEX2_VK_KV_Q8_0 HEX2_KV_Q8_0
#define HEX2_VK_KV_Q4_0 HEX2_KV_Q4_0
#define HEX2_VK_KV_FP16 2U

/* Extended per-layer / runtime configuration (all-zero = standard .hex2 defaults). */
typedef struct {
    uint32_t sliding_window[HEX2_MAX_LAYERS]; /* 0 = full causal, >0 = ring-buffered SWA window */
    float    post_norm_eps;                   /* 0.0f = use hdr->rms_eps */
    uint8_t  attn_gated[HEX2_MAX_LAYERS];     /* 1 = multiply attention out by sigmoid(gate) */
    uint32_t max_chunk_mib;                   /* 0 = default 1024 MiB per SSBO chunk */
} hex2_vk_ext_cfg_t;

typedef struct {
    char     device_name[256];
    uint32_t api_version;
    uint32_t driver_version;
    uint32_t subgroup_size;
    uint32_t max_storage_buffer_range;
    uint32_t n_weight_chunks;
    uint64_t total_weight_bytes;
    uint32_t n_kv_chunks;
    uint64_t total_kv_bytes;
    int      dp4a_ext_enabled;
    int      dp4a_reported_accel;
    double   last_gpu_ms;
} hex2_vk_info_t;

int hex2_vk_init(hex2_vk_ctx_t **out, const hex2_header_t *hdr,
                 const hex2_vm_inst_t *insts, uint32_t n_insts,
                 const uint8_t *sram, size_t sram_bytes,
                 int hex2_fd, uint64_t tiles_file_off, uint64_t tiles_bytes,
                 uint32_t max_seq, uint32_t kv_type);

int hex2_vk_init_ext(hex2_vk_ctx_t **out, const hex2_header_t *hdr,
                     const hex2_vm_inst_t *insts, uint32_t n_insts,
                     const uint8_t *sram, size_t sram_bytes,
                     int hex2_fd, uint64_t tiles_file_off, uint64_t tiles_bytes,
                     uint32_t max_seq, uint32_t kv_type,
                     const hex2_vk_ext_cfg_t *ext_cfg);

/* Upload optional attention gate tensor [m_tokens x q_dim] before hex2_vk_step(). */
int hex2_vk_set_attn_gate(hex2_vk_ctx_t *ctx, const float *gate, uint32_t n_floats);

/* Direct slot read/write helpers (for unit tests and diagnostics). */
int hex2_vk_write_slot(hex2_vk_ctx_t *ctx, uint32_t slot, const float *src, uint32_t n_floats);
int hex2_vk_read_slot(hex2_vk_ctx_t *ctx, uint32_t slot, float *dst, uint32_t n_floats);

/* Execute the compiled .hex2 VM program for m_tokens at positions [pos .. pos + m_tokens - 1].
 * x_in and x_out are [m_tokens x hdr->dim] FP32 buffers (may alias). */
int hex2_vk_step(hex2_vk_ctx_t *ctx, const float *x_in, float *x_out,
                 uint32_t pos, uint32_t m_tokens);

void hex2_vk_reset_kv(hex2_vk_ctx_t *ctx);
void hex2_vk_get_info(const hex2_vk_ctx_t *ctx, hex2_vk_info_t *info);
void hex2_vk_free(hex2_vk_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* HEX2_VK_H */
