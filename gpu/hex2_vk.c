/*
 * HexEngine v2 - Standalone Adreno Vulkan dp4acc backend implementation.
 *
 * Key design choices for Adreno UMA + Mesa Turnip:
 *   - Dynamically loads libvulkan.so.1 via dlopen (zero external Vulkan headers).
 *   - Unconditionally enables shaderIntegerDotProduct when the feature/extension is
 *     supported, even though Turnip reports integerDotProduct*Accelerated == VK_FALSE.
 *   - Shards SEG_TILES across <= 1 GiB VkBuffer chunks split strictly at matrix
 *     boundaries so every MATMUL lives inside a single SSBO with zero 2 GiB overflow.
 *   - Streams SEG_TILES directly from hex2_fd via pread() into mapped UMA VkBuffers
 *     (zero intermediate CPU copy).
 *   - Submits an entire transformer forward step (all layers) in ONE command buffer
 *     with automatic hazard tracking (overlaps Q/K/V and gate/up dispatches).
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "hex2_vk.h"
#include "vk_min.h"
#include "shaders_spv.h"

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define HEX2_VK_MAX_CHUNKS      32U
#define HEX2_VK_MAX_KV_CHUNKS   16U
#define HEX2_VK_DEFAULT_CHUNK   (1024ULL * 1024ULL * 1024ULL)

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "[hex2_vk] %s failed: %d (line %d)\n", #expr, (int)_r, __LINE__); \
        return -1; \
    } \
} while (0)

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void          *mapped;
    VkDeviceSize   size;
    int            coherent;
} vk_buf_t;

typedef struct {
    vk_buf_t        buf;
    VkDescriptorSet ds;
    uint64_t        seg_off;
    uint64_t        seg_bytes;
} vk_chunk_t;

/* Pipeline indices */
enum {
    PIPE_RMSNORM = 0,
    PIPE_QUANT_Q8,
    PIPE_ATTN_PREP,
    PIPE_ATTENTION,
    PIPE_SWIGLU,
    PIPE_MM_Q4_0_M1,
    PIPE_MM_Q4_0_M8,
    PIPE_MM_Q4_0_M16,
    PIPE_MM_Q4_1_M1,
    PIPE_MM_Q4_1_M8,
    PIPE_MM_Q4_1_M16,
    PIPE_MM_Q4_K_M1,
    PIPE_MM_Q4_K_M8,
    PIPE_MM_Q4_K_M16,
    PIPE_MM_Q6_K_M1,
    PIPE_MM_Q6_K_M8,
    PIPE_MM_Q6_K_M16,
    PIPE_MM_Q8_0_M1,
    PIPE_MM_Q8_0_M8,
    PIPE_MM_Q8_0_M16,
    PIPE_COUNT
};

struct hex2_vk_ctx {
    hex2_vk_fn_t fn;

    VkInstance       instance;
    VkPhysicalDevice phys;
    VkDevice         device;
    VkQueue          queue;
    uint32_t         qfam;

    VkPhysicalDeviceProperties       props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t subgroup_size;
    int      dp4a_ext_enabled;
    int      dp4a_reported_accel;
    int      has_timestamps;

    /* Model metadata & manifest */
    hex2_header_t     hdr;
    hex2_vk_ext_cfg_t ext_cfg;
    hex2_vm_inst_t   *insts;
    uint32_t          n_insts;
    uint32_t          max_seq;
    uint32_t          kv_type;
    uint32_t          kv_head_u32;
    uint32_t          kv_stride_u32;
    uint32_t          act_stride;

    /* Per-instruction precomputed weight chunk location */
    uint32_t *inst_chunk;
    uint32_t *inst_w_off_u32;

    /* Unified activation slot offsets (in floats inside slots_buf) */
    uint32_t slot_off[HEX2_N_SLOTS];
    uint32_t slot_width[HEX2_N_SLOTS];
    uint32_t gate_cap_floats;

    /* Device buffers */
    vk_buf_t sram_buf;
    vk_buf_t slots_buf;
    vk_buf_t aq_buf;
    vk_buf_t as_buf;
    vk_buf_t asum16_buf;
    vk_buf_t gate_buf;

    /* Sharded weight & KV chunks */
    vk_chunk_t w_chunks[HEX2_VK_MAX_CHUNKS];
    uint32_t   n_w_chunks;
    uint64_t   total_w_bytes;

    vk_chunk_t kv_chunks[HEX2_VK_MAX_KV_CHUNKS];
    uint32_t   n_kv_chunks;
    uint64_t   total_kv_bytes;
    uint32_t   layer_kv_chunk[HEX2_MAX_LAYERS];
    uint32_t   layer_kv_off_u32[HEX2_MAX_LAYERS];
    uint32_t   layer_kv_rows[HEX2_MAX_LAYERS];

    /* Descriptors & pipelines */
    VkDescriptorSetLayout dsl_common; /* set 0 */
    VkDescriptorSetLayout dsl_chunk;  /* set 1 */
    VkPipelineLayout      pipe_layout;
    VkDescriptorPool      desc_pool;
    VkDescriptorSet       ds_common;
    VkPipeline            pipes[PIPE_COUNT];

    /* Command execution */
    VkCommandPool   cmd_pool;
    VkCommandBuffer cmd;
    VkFence         fence;
    VkQueryPool     qpool;
    double          last_gpu_ms;
};

/* ---------------------------------------------------------------- helpers */

static inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline uint32_t umax32(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

static int pread_full(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        size_t chunk = len - done;
        if (chunk > (64U * 1024U * 1024U)) chunk = 64U * 1024U * 1024U;
        ssize_t n = pread(fd, p + done, chunk, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "[hex2_vk] pread(%zu at %llu) failed: %s\n",
                    chunk, (unsigned long long)(off + done), strerror(errno));
            return -1;
        }
        if (n == 0) {
            fprintf(stderr, "[hex2_vk] pread unexpected EOF at %llu\n",
                    (unsigned long long)(off + done));
            return -1;
        }
        done += (size_t)n;
    }
    return 0;
}

static int load_vk_loader(hex2_vk_fn_t *fn) {
    memset(fn, 0, sizeof(*fn));
    fn->dl = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!fn->dl) fn->dl = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
    if (!fn->dl) {
        fprintf(stderr, "[hex2_vk] dlopen(libvulkan.so.1) failed: %s\n", dlerror());
        return -1;
    }
    fn->GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(fn->dl, "vkGetInstanceProcAddr");
    if (!fn->GetInstanceProcAddr) {
        fprintf(stderr, "[hex2_vk] dlsym(vkGetInstanceProcAddr) failed\n");
        return -1;
    }
    fn->CreateInstance = (PFN_vkCreateInstance)fn->GetInstanceProcAddr(NULL, "vkCreateInstance");
    if (!fn->CreateInstance) return -1;
    return 0;
}

#define LOAD_INST(fn, inst, name) do { \
    (fn)->name = (PFN_vk##name)(fn)->GetInstanceProcAddr((inst), "vk" #name); \
    if (!(fn)->name) { fprintf(stderr, "[hex2_vk] missing instance fn vk%s\n", #name); return -1; } \
} while (0)

#define LOAD_DEV(fn, dev, name) do { \
    (fn)->name = (PFN_vk##name)(fn)->GetDeviceProcAddr((dev), "vk" #name); \
    if (!(fn)->name) { fprintf(stderr, "[hex2_vk] missing device fn vk%s\n", #name); return -1; } \
} while (0)

static int load_instance_fns(hex2_vk_fn_t *fn, VkInstance inst) {
    LOAD_INST(fn, inst, DestroyInstance);
    LOAD_INST(fn, inst, EnumeratePhysicalDevices);
    LOAD_INST(fn, inst, GetPhysicalDeviceProperties);
    LOAD_INST(fn, inst, GetPhysicalDeviceProperties2);
    LOAD_INST(fn, inst, GetPhysicalDeviceFeatures2);
    LOAD_INST(fn, inst, GetPhysicalDeviceMemoryProperties);
    LOAD_INST(fn, inst, GetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(fn, inst, EnumerateDeviceExtensionProperties);
    LOAD_INST(fn, inst, CreateDevice);
    LOAD_INST(fn, inst, GetDeviceProcAddr);
    return 0;
}

static int load_device_fns(hex2_vk_fn_t *fn, VkDevice dev) {
    LOAD_DEV(fn, dev, DestroyDevice);
    LOAD_DEV(fn, dev, GetDeviceQueue);
    LOAD_DEV(fn, dev, CreateBuffer);
    LOAD_DEV(fn, dev, DestroyBuffer);
    LOAD_DEV(fn, dev, GetBufferMemoryRequirements);
    LOAD_DEV(fn, dev, BindBufferMemory);
    LOAD_DEV(fn, dev, AllocateMemory);
    LOAD_DEV(fn, dev, FreeMemory);
    LOAD_DEV(fn, dev, MapMemory);
    LOAD_DEV(fn, dev, UnmapMemory);
    LOAD_DEV(fn, dev, FlushMappedMemoryRanges);
    LOAD_DEV(fn, dev, InvalidateMappedMemoryRanges);
    LOAD_DEV(fn, dev, CreateShaderModule);
    LOAD_DEV(fn, dev, DestroyShaderModule);
    LOAD_DEV(fn, dev, CreateDescriptorSetLayout);
    LOAD_DEV(fn, dev, DestroyDescriptorSetLayout);
    LOAD_DEV(fn, dev, CreatePipelineLayout);
    LOAD_DEV(fn, dev, DestroyPipelineLayout);
    LOAD_DEV(fn, dev, CreateComputePipelines);
    LOAD_DEV(fn, dev, DestroyPipeline);
    LOAD_DEV(fn, dev, CreateDescriptorPool);
    LOAD_DEV(fn, dev, DestroyDescriptorPool);
    LOAD_DEV(fn, dev, AllocateDescriptorSets);
    LOAD_DEV(fn, dev, UpdateDescriptorSets);
    LOAD_DEV(fn, dev, CreateCommandPool);
    LOAD_DEV(fn, dev, DestroyCommandPool);
    LOAD_DEV(fn, dev, AllocateCommandBuffers);
    LOAD_DEV(fn, dev, ResetCommandBuffer);
    LOAD_DEV(fn, dev, BeginCommandBuffer);
    LOAD_DEV(fn, dev, EndCommandBuffer);
    LOAD_DEV(fn, dev, CmdBindPipeline);
    LOAD_DEV(fn, dev, CmdBindDescriptorSets);
    LOAD_DEV(fn, dev, CmdPushConstants);
    LOAD_DEV(fn, dev, CmdDispatch);
    LOAD_DEV(fn, dev, CmdPipelineBarrier);
    LOAD_DEV(fn, dev, CmdResetQueryPool);
    LOAD_DEV(fn, dev, CmdWriteTimestamp);
    LOAD_DEV(fn, dev, CreateFence);
    LOAD_DEV(fn, dev, DestroyFence);
    LOAD_DEV(fn, dev, ResetFences);
    LOAD_DEV(fn, dev, WaitForFences);
    LOAD_DEV(fn, dev, CreateQueryPool);
    LOAD_DEV(fn, dev, DestroyQueryPool);
    LOAD_DEV(fn, dev, GetQueryPoolResults);
    LOAD_DEV(fn, dev, QueueSubmit);
    LOAD_DEV(fn, dev, QueueWaitIdle);
    LOAD_DEV(fn, dev, DeviceWaitIdle);
    return 0;
}

/* Prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (+ HOST_CACHED when requested). */
static int find_memory_type(const VkPhysicalDeviceMemoryProperties *mp,
                            uint32_t type_bits, int prefer_cached, int *out_coherent) {
    const VkFlags tiers[4] = {
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | (prefer_cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0U),
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    };
    for (int t = 0; t < 4; ++t) {
        for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
            if ((type_bits & (1U << i)) &&
                (mp->memoryTypes[i].propertyFlags & tiers[t]) == tiers[t]) {
                if (out_coherent) {
                    *out_coherent = (mp->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
                }
                return (int)i;
            }
        }
    }
    return -1;
}

static int create_vk_buf(hex2_vk_ctx_t *ctx, vk_buf_t *b, VkDeviceSize size,
                         int prefer_cached, int keep_mapped) {
    memset(b, 0, sizeof(*b));
    if (size < 256ULL) size = 256ULL;
    size = align_up_u64(size, 256ULL);
    b->size = size;

    VkBufferCreateInfo bci = {0};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(ctx->fn.CreateBuffer(ctx->device, &bci, NULL, &b->buf));

    VkMemoryRequirements req = {0};
    ctx->fn.GetBufferMemoryRequirements(ctx->device, b->buf, &req);

    int mtype = find_memory_type(&ctx->mem_props, req.memoryTypeBits, prefer_cached, &b->coherent);
    if (mtype < 0) {
        fprintf(stderr, "[hex2_vk] no suitable host-visible memory type (bits=0x%x)\n", req.memoryTypeBits);
        return -1;
    }

    VkMemoryAllocateInfo mai = {0};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = (uint32_t)mtype;
    VK_CHECK(ctx->fn.AllocateMemory(ctx->device, &mai, NULL, &b->mem));
    VK_CHECK(ctx->fn.BindBufferMemory(ctx->device, b->buf, b->mem, 0));

    if (keep_mapped) {
        VK_CHECK(ctx->fn.MapMemory(ctx->device, b->mem, 0, size, 0, &b->mapped));
    }
    return 0;
}

static void destroy_vk_buf(hex2_vk_ctx_t *ctx, vk_buf_t *b) {
    if (!ctx->device) return;
    if (b->mapped && b->mem) {
        ctx->fn.UnmapMemory(ctx->device, b->mem);
        b->mapped = NULL;
    }
    if (b->buf) {
        ctx->fn.DestroyBuffer(ctx->device, b->buf, NULL);
        b->buf = VK_NULL_HANDLE;
    }
    if (b->mem) {
        ctx->fn.FreeMemory(ctx->device, b->mem, NULL);
        b->mem = VK_NULL_HANDLE;
    }
}

static void flush_buf(hex2_vk_ctx_t *ctx, const vk_buf_t *b) {
    if (b->coherent || !b->mem) return;
    VkMappedMemoryRange r = {
        .sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = b->mem,
        .offset = 0,
        .size   = VK_WHOLE_SIZE,
    };
    ctx->fn.FlushMappedMemoryRanges(ctx->device, 1, &r);
}

static void invalidate_buf(hex2_vk_ctx_t *ctx, const vk_buf_t *b) {
    if (b->coherent || !b->mem) return;
    VkMappedMemoryRange r = {
        .sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = b->mem,
        .offset = 0,
        .size   = VK_WHOLE_SIZE,
    };
    ctx->fn.InvalidateMappedMemoryRanges(ctx->device, 1, &r);
}

static int create_compute_pipe(hex2_vk_ctx_t *ctx, const uint32_t *spv, size_t spv_bytes,
                               uint32_t spec_bm, VkPipeline *out_pipe) {
    VkShaderModuleCreateInfo smci = {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes,
        .pCode    = spv,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(ctx->fn.CreateShaderModule(ctx->device, &smci, NULL, &mod));

    VkSpecializationMapEntry entry = { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) };
    VkSpecializationInfo spec = {
        .mapEntryCount = 1,
        .pMapEntries   = &entry,
        .dataSize      = sizeof(uint32_t),
        .pData         = &spec_bm,
    };

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName  = "main";
    cpci.stage.pSpecializationInfo = (spec_bm > 0U) ? &spec : NULL;
    cpci.layout       = ctx->pipe_layout;

    VkResult r = ctx->fn.CreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, out_pipe);
    ctx->fn.DestroyShaderModule(ctx->device, mod, NULL);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[hex2_vk] CreateComputePipelines failed: %d\n", (int)r);
        return -1;
    }
    return 0;
}

/* ---------------------------------------------------------------- weight sharding */

typedef struct {
    uint64_t start;
    uint64_t end;
} w_interval_t;

static int cmp_interval(const void *a, const void *b) {
    const w_interval_t *ia = (const w_interval_t *)a;
    const w_interval_t *ib = (const w_interval_t *)b;
    if (ia->start < ib->start) return -1;
    if (ia->start > ib->start) return 1;
    return 0;
}

static int setup_weight_chunks(hex2_vk_ctx_t *ctx, int hex2_fd,
                               uint64_t tiles_file_off, uint64_t tiles_bytes) {
    uint64_t max_chunk = ctx->ext_cfg.max_chunk_mib
                       ? ((uint64_t)ctx->ext_cfg.max_chunk_mib << 20)
                       : HEX2_VK_DEFAULT_CHUNK;
    const uint64_t hw_lim = (uint64_t)ctx->props.limits.maxStorageBufferRange;
    if (hw_lim > 0ULL && max_chunk > hw_lim) {
        max_chunk = hw_lim & ~((1ULL << 20) - 1ULL);
    }

    w_interval_t *ivs = (w_interval_t *)malloc((size_t)(ctx->n_insts + 1U) * sizeof(*ivs));
    if (!ivs) return -1;

    uint32_t n_iv = 0U;
    for (uint32_t i = 0; i < ctx->n_insts; ++i) {
        const hex2_vm_inst_t *ins = &ctx->insts[i];
        if (ins->op != HEX2_OP_MATMUL) continue;
        if (ins->n == 0U || (ins->n % HEX2_TILE_ROWS) != 0U || ins->tile_bytes == 0U ||
            (ins->w_off & 15ULL) != 0ULL || (ins->tile_bytes & 15U) != 0U) {
            fprintf(stderr, "[hex2_vk] invalid MATMUL inst %u: n=%u w_off=%llu tile_bytes=%u\n",
                    i, ins->n, (unsigned long long)ins->w_off, ins->tile_bytes);
            free(ivs);
            return -1;
        }
        const uint64_t bytes = (uint64_t)(ins->n / HEX2_TILE_ROWS) * (uint64_t)ins->tile_bytes;
        if (ins->w_off + bytes > tiles_bytes) {
            fprintf(stderr, "[hex2_vk] MATMUL inst %u out of SEG_TILES bounds (%llu + %llu > %llu)\n",
                    i, (unsigned long long)ins->w_off, (unsigned long long)bytes,
                    (unsigned long long)tiles_bytes);
            free(ivs);
            return -1;
        }
        if (bytes > max_chunk) {
            fprintf(stderr, "[hex2_vk] single MATMUL (%llu B) exceeds chunk limit (%llu B)\n",
                    (unsigned long long)bytes, (unsigned long long)max_chunk);
            free(ivs);
            return -1;
        }
        ivs[n_iv].start = ins->w_off;
        ivs[n_iv].end   = ins->w_off + bytes;
        n_iv++;
    }

    if (n_iv == 0U) {
        /* Dummy 256B weight chunk for manifests without MATMUL (e.g. unit tests) */
        ctx->n_w_chunks = 1U;
        ctx->w_chunks[0].seg_off   = 0ULL;
        ctx->w_chunks[0].seg_bytes = 256ULL;
        if (create_vk_buf(ctx, &ctx->w_chunks[0].buf, 256ULL, 0, 0) != 0) {
            free(ivs);
            return -1;
        }
        free(ivs);
        return 0;
    }

    qsort(ivs, n_iv, sizeof(*ivs), cmp_interval);

    /* Greedily merge intervals into <= max_chunk chunks split strictly at matrix boundaries */
    uint32_t nc = 0U;
    uint64_t c_start = ivs[0].start;
    uint64_t c_end   = ivs[0].end;
    for (uint32_t i = 1U; i < n_iv; ++i) {
        const uint64_t new_end = (ivs[i].end > c_end) ? ivs[i].end : c_end;
        if (new_end - c_start <= max_chunk) {
            c_end = new_end;
        } else {
            if (nc + 1U >= HEX2_VK_MAX_CHUNKS) {
                fprintf(stderr, "[hex2_vk] too many weight chunks (> %u)\n", HEX2_VK_MAX_CHUNKS);
                free(ivs);
                return -1;
            }
            ctx->w_chunks[nc].seg_off   = c_start;
            ctx->w_chunks[nc].seg_bytes = c_end - c_start;
            nc++;
            c_start = ivs[i].start;
            c_end   = ivs[i].end;
        }
    }
    ctx->w_chunks[nc].seg_off   = c_start;
    ctx->w_chunks[nc].seg_bytes = c_end - c_start;
    nc++;
    ctx->n_w_chunks = nc;
    free(ivs);

    /* Allocate each chunk and pread() directly into mapped UMA VkBuffer memory (zero extra copy) */
    ctx->total_w_bytes = 0ULL;
    for (uint32_t c = 0; c < nc; ++c) {
        vk_chunk_t *ch = &ctx->w_chunks[c];
        if (create_vk_buf(ctx, &ch->buf, ch->seg_bytes, 0, 1) != 0) return -1;
        if (hex2_fd >= 0 && ch->seg_bytes > 0ULL) {
            if (pread_full(hex2_fd, ch->buf.mapped, (size_t)ch->seg_bytes,
                           tiles_file_off + ch->seg_off) != 0) {
                return -1;
            }
            flush_buf(ctx, &ch->buf);
        }
        /* Unmap after streaming into UMA buffer */
        ctx->fn.UnmapMemory(ctx->device, ch->buf.mem);
        ch->buf.mapped = NULL;
        ctx->total_w_bytes += ch->seg_bytes;
    }

    /* Map every MATMUL instruction to its owning chunk + u32 offset */
    for (uint32_t i = 0; i < ctx->n_insts; ++i) {
        const hex2_vm_inst_t *ins = &ctx->insts[i];
        if (ins->op != HEX2_OP_MATMUL) continue;
        const uint64_t bytes = (uint64_t)(ins->n / HEX2_TILE_ROWS) * (uint64_t)ins->tile_bytes;
        int found = 0;
        for (uint32_t c = 0; c < nc; ++c) {
            const uint64_t cs = ctx->w_chunks[c].seg_off;
            const uint64_t ce = cs + ctx->w_chunks[c].seg_bytes;
            if (ins->w_off >= cs && ins->w_off + bytes <= ce) {
                ctx->inst_chunk[i]     = c;
                ctx->inst_w_off_u32[i] = (uint32_t)((ins->w_off - cs) >> 2);
                found = 1;
                break;
            }
        }
        if (!found) {
            fprintf(stderr, "[hex2_vk] internal error: MATMUL inst %u not in any chunk\n", i);
            return -1;
        }
    }
    return 0;
}

static int setup_kv_chunks(hex2_vk_ctx_t *ctx) {
    const uint32_t n_layers = ctx->hdr.n_layers ? ctx->hdr.n_layers : 1U;
    const uint32_t hd       = ctx->hdr.head_dim;
    const uint32_t n_kv     = ctx->hdr.n_kv_heads;

    if (ctx->kv_type == HEX2_VK_KV_FP16) {
        ctx->kv_head_u32 = hd >> 1;
    } else if (ctx->kv_type == HEX2_VK_KV_Q4_0) {
        ctx->kv_head_u32 = (hd >> 5) * 5U;
    } else {
        ctx->kv_head_u32 = (hd >> 5) * 9U;
    }
    ctx->kv_stride_u32 = n_kv * ctx->kv_head_u32;

    uint64_t max_chunk = ctx->ext_cfg.max_chunk_mib
                       ? ((uint64_t)ctx->ext_cfg.max_chunk_mib << 20)
                       : HEX2_VK_DEFAULT_CHUNK;
    const uint64_t hw_lim = (uint64_t)ctx->props.limits.maxStorageBufferRange;
    if (hw_lim > 0ULL && max_chunk > hw_lim) {
        max_chunk = hw_lim & ~((1ULL << 20) - 1ULL);
    }

    uint32_t cur_chunk = 0U;
    uint64_t cur_off   = 0ULL;
    ctx->total_kv_bytes = 0ULL;

    for (uint32_t l = 0; l < n_layers; ++l) {
        const uint32_t sw = ctx->ext_cfg.sliding_window[l];
        uint32_t rows = ctx->max_seq;
        if (sw > 0U) {
            const uint32_t ring_rows = sw + HEX2_MAX_TOKENS - 1U;
            rows = (ring_rows < ctx->max_seq) ? ring_rows : ctx->max_seq;
        }
        ctx->layer_kv_rows[l] = rows;
        const uint64_t layer_bytes = align_up_u64(2ULL * (uint64_t)rows * (uint64_t)ctx->kv_stride_u32 * 4ULL, 256ULL);
        if (layer_bytes > max_chunk) {
            fprintf(stderr, "[hex2_vk] single layer KV (%llu B) exceeds chunk limit\n",
                    (unsigned long long)layer_bytes);
            return -1;
        }
        if (cur_off > 0ULL && cur_off + layer_bytes > max_chunk) {
            ctx->kv_chunks[cur_chunk].seg_bytes = cur_off;
            cur_chunk++;
            if (cur_chunk >= HEX2_VK_MAX_KV_CHUNKS) {
                fprintf(stderr, "[hex2_vk] too many KV chunks\n");
                return -1;
            }
            cur_off = 0ULL;
        }
        ctx->layer_kv_chunk[l]   = cur_chunk;
        ctx->layer_kv_off_u32[l] = (uint32_t)(cur_off >> 2);
        cur_off += layer_bytes;
        ctx->total_kv_bytes += layer_bytes;
    }
    ctx->kv_chunks[cur_chunk].seg_bytes = (cur_off > 0ULL) ? cur_off : 256ULL;
    ctx->n_kv_chunks = cur_chunk + 1U;

    for (uint32_t c = 0; c < ctx->n_kv_chunks; ++c) {
        if (create_vk_buf(ctx, &ctx->kv_chunks[c].buf, ctx->kv_chunks[c].seg_bytes, 0, 0) != 0) {
            return -1;
        }
    }
    return 0;
}

/* ---------------------------------------------------------------- init / free */

int hex2_vk_init_ext(hex2_vk_ctx_t **out, const hex2_header_t *hdr,
                     const hex2_vm_inst_t *insts, uint32_t n_insts,
                     const uint8_t *sram, size_t sram_bytes,
                     int hex2_fd, uint64_t tiles_file_off, uint64_t tiles_bytes,
                     uint32_t max_seq, uint32_t kv_type,
                     const hex2_vk_ext_cfg_t *ext_cfg) {
    if (!out || !hdr || !insts || n_insts == 0U) return -1;
    if (hdr->head_dim != 64U && hdr->head_dim != 128U && hdr->head_dim != 256U) {
        fprintf(stderr, "[hex2_vk] unsupported head_dim %u (must be 64, 128, or 256)\n", hdr->head_dim);
        return -1;
    }
    *out = NULL;

    hex2_vk_ctx_t *ctx = (hex2_vk_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return -1;
    ctx->hdr     = *hdr;
    ctx->n_insts = n_insts;
    ctx->max_seq = max_seq ? max_seq : (hdr->max_seq ? hdr->max_seq : 1024U);
    ctx->kv_type = kv_type;
    if (ext_cfg) ctx->ext_cfg = *ext_cfg;

    ctx->insts = (hex2_vm_inst_t *)malloc((size_t)n_insts * sizeof(hex2_vm_inst_t));
    ctx->inst_chunk = (uint32_t *)calloc(n_insts, sizeof(uint32_t));
    ctx->inst_w_off_u32 = (uint32_t *)calloc(n_insts, sizeof(uint32_t));
    if (!ctx->insts || !ctx->inst_chunk || !ctx->inst_w_off_u32) goto fail;
    memcpy(ctx->insts, insts, (size_t)n_insts * sizeof(hex2_vm_inst_t));

    if (load_vk_loader(&ctx->fn) != 0) goto fail;

    /* Create Vulkan 1.3 instance */
    VkApplicationInfo app = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "hex2_vk",
        .applicationVersion = 1,
        .pEngineName        = "hexengine",
        .engineVersion      = 2,
        .apiVersion         = VK_MAKE_API_VERSION(0, 1, 3, 0),
    };
    VkInstanceCreateInfo ici = {
        .sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (ctx->fn.CreateInstance(&ici, NULL, &ctx->instance) != VK_SUCCESS) goto fail;
    if (load_instance_fns(&ctx->fn, ctx->instance) != 0) goto fail;

    /* Select GPU physical device */
    uint32_t ndev = 0;
    if (ctx->fn.EnumeratePhysicalDevices(ctx->instance, &ndev, NULL) != VK_SUCCESS || ndev == 0) {
        fprintf(stderr, "[hex2_vk] no Vulkan physical devices found\n");
        goto fail;
    }
    VkPhysicalDevice devs[16];
    if (ndev > 16U) ndev = 16U;
    ctx->fn.EnumeratePhysicalDevices(ctx->instance, &ndev, devs);
    ctx->phys = devs[0];
    for (uint32_t i = 0; i < ndev; ++i) {
        VkPhysicalDeviceProperties p = {0};
        ctx->fn.GetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            ctx->phys = devs[i];
            break;
        }
    }

    /* Query properties + subgroup + integer dot product properties */
    VkPhysicalDeviceShaderIntegerDotProductProperties dp_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES,
    };
    VkPhysicalDeviceSubgroupProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        .pNext = &dp_props,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg_props,
    };
    ctx->fn.GetPhysicalDeviceProperties2(ctx->phys, &props2);
    ctx->props = props2.properties;
    ctx->subgroup_size = sg_props.subgroupSize;
    ctx->dp4a_reported_accel = (dp_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE) ? 1 : 0;
    if (ctx->subgroup_size < 64U) {
        fprintf(stderr, "[hex2_vk] device subgroupSize=%u < 64 (64-lane subgroup required)\n",
                ctx->subgroup_size);
        goto fail;
    }

    ctx->fn.GetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->mem_props);

    /* Query features: check shaderIntegerDotProduct unconditionally (Turnip workaround!) */
    VkPhysicalDeviceShaderIntegerDotProductFeatures dp_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
    };
    VkPhysicalDeviceFeatures2 feat2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &dp_feat,
    };
    ctx->fn.GetPhysicalDeviceFeatures2(ctx->phys, &feat2);

    /* Check if VK_KHR_shader_integer_dot_product extension is advertised */
    uint32_t nexts = 0;
    ctx->fn.EnumerateDeviceExtensionProperties(ctx->phys, NULL, &nexts, NULL);
    int has_dp4a_ext = 0;
    if (nexts > 0U) {
        VkExtensionProperties *exts = (VkExtensionProperties *)malloc((size_t)nexts * sizeof(*exts));
        if (exts) {
            ctx->fn.EnumerateDeviceExtensionProperties(ctx->phys, NULL, &nexts, exts);
            for (uint32_t i = 0; i < nexts; ++i) {
                if (strcmp(exts[i].extensionName, "VK_KHR_shader_integer_dot_product") == 0) {
                    has_dp4a_ext = 1;
                    break;
                }
            }
            free(exts);
        }
    }

    if (!dp_feat.shaderIntegerDotProduct && !has_dp4a_ext) {
        fprintf(stderr, "[hex2_vk] device does not support shaderIntegerDotProduct\n");
        goto fail;
    }

    /* Pick compute queue family */
    uint32_t nqf = 0;
    ctx->fn.GetPhysicalDeviceQueueFamilyProperties(ctx->phys, &nqf, NULL);
    VkQueueFamilyProperties qfs[16];
    if (nqf > 16U) nqf = 16U;
    ctx->fn.GetPhysicalDeviceQueueFamilyProperties(ctx->phys, &nqf, qfs);
    int chosen_qf = -1;
    for (uint32_t i = 0; i < nqf; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            chosen_qf = (int)i;
            ctx->has_timestamps = (qfs[i].timestampValidBits > 0U && ctx->props.limits.timestampPeriod > 0.0f);
            break;
        }
    }
    if (chosen_qf < 0) {
        fprintf(stderr, "[hex2_vk] no compute queue family\n");
        goto fail;
    }
    ctx->qfam = (uint32_t)chosen_qf;

    /* Create logical device with shaderIntegerDotProduct enabled unconditionally */
    const float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->qfam,
        .queueCount       = 1,
        .pQueuePriorities = &qprio,
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures enable_dp = {
        .sType                   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        .shaderIntegerDotProduct = VK_TRUE,
    };
    const char *dev_exts[1] = { "VK_KHR_shader_integer_dot_product" };
    VkDeviceCreateInfo dci = {
        .sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext                   = &enable_dp,
        .queueCreateInfoCount    = 1,
        .pQueueCreateInfos       = &qci,
        .enabledExtensionCount   = has_dp4a_ext ? 1U : 0U,
        .ppEnabledExtensionNames = has_dp4a_ext ? dev_exts : NULL,
    };
    if (ctx->fn.CreateDevice(ctx->phys, &dci, NULL, &ctx->device) != VK_SUCCESS) goto fail;
    ctx->dp4a_ext_enabled = 1;
    if (load_device_fns(&ctx->fn, ctx->device) != 0) goto fail;
    ctx->fn.GetDeviceQueue(ctx->device, ctx->qfam, 0, &ctx->queue);

    /* Compute unified activation slot widths and offsets */
    const uint32_t q_dim  = hdr->n_heads * hdr->head_dim;
    const uint32_t kv_dim = hdr->n_kv_heads * hdr->head_dim;
    uint32_t max_k = hdr->max_k;
    uint32_t max_n = umax32(umax32(hdr->dim, hdr->ffn_dim), umax32(q_dim, kv_dim));
    for (uint32_t i = 0; i < n_insts; ++i) {
        if (insts[i].op == HEX2_OP_MATMUL) {
            if (insts[i].k > max_k) max_k = insts[i].k;
            if (insts[i].n > max_n) max_n = insts[i].n;
        }
    }
    if (max_k == 0U) max_k = umax32(hdr->dim, hdr->ffn_dim);
    ctx->act_stride = (uint32_t)align_up_u64(max_k, 64ULL);

    ctx->slot_width[HEX2_SLOT_X]     = hdr->dim;
    ctx->slot_width[HEX2_SLOT_XNORM] = umax32(hdr->dim, umax32(hdr->ffn_dim, max_n));
    ctx->slot_width[HEX2_SLOT_Q]     = umax32(q_dim, umax32(hdr->ffn_dim, max_n));
    ctx->slot_width[HEX2_SLOT_K]     = umax32(kv_dim, umax32(hdr->ffn_dim, max_n));
    ctx->slot_width[HEX2_SLOT_V]     = umax32(kv_dim, max_n);
    ctx->slot_width[HEX2_SLOT_OUT]   = umax32(q_dim, hdr->dim);

    uint32_t cur_f32 = 0U;
    for (uint32_t s = 0; s < HEX2_N_SLOTS; ++s) {
        ctx->slot_off[s] = cur_f32;
        const uint32_t n_f32 = HEX2_MAX_TOKENS * ctx->slot_width[s];
        cur_f32 += (uint32_t)align_up_u64(n_f32, 64ULL);
    }

    /* Allocate SRAM, unified slots, quantized activations, and optional gate buffer */
    const VkDeviceSize sram_alloc = (sram_bytes > 0) ? (VkDeviceSize)sram_bytes : 256ULL;
    if (create_vk_buf(ctx, &ctx->sram_buf, sram_alloc, 0, 1) != 0) goto fail;
    if (sram && sram_bytes > 0) {
        memcpy(ctx->sram_buf.mapped, sram, sram_bytes);
        flush_buf(ctx, &ctx->sram_buf);
    }
    ctx->fn.UnmapMemory(ctx->device, ctx->sram_buf.mem);
    ctx->sram_buf.mapped = NULL;

    if (create_vk_buf(ctx, &ctx->slots_buf, (VkDeviceSize)cur_f32 * 4ULL, 1, 1) != 0) goto fail;
    if (create_vk_buf(ctx, &ctx->aq_buf,    (VkDeviceSize)HEX2_MAX_TOKENS * ctx->act_stride, 0, 0) != 0) goto fail;
    if (create_vk_buf(ctx, &ctx->as_buf,    (VkDeviceSize)HEX2_MAX_TOKENS * (ctx->act_stride >> 5) * 8ULL, 0, 0) != 0) goto fail;
    if (create_vk_buf(ctx, &ctx->asum16_buf,(VkDeviceSize)HEX2_MAX_TOKENS * (ctx->act_stride >> 5) * 16ULL, 0, 0) != 0) goto fail;

    ctx->gate_cap_floats = HEX2_MAX_TOKENS * umax32(q_dim, 64U);
    if (create_vk_buf(ctx, &ctx->gate_buf, (VkDeviceSize)ctx->gate_cap_floats * 4ULL, 1, 1) != 0) goto fail;

    /* Allocate & load sharded weight chunks and KV chunks */
    if (setup_weight_chunks(ctx, hex2_fd, tiles_file_off, tiles_bytes) != 0) goto fail;
    if (setup_kv_chunks(ctx) != 0) goto fail;

    /* Descriptor set layouts: set 0 (6 common SSBOs), set 1 (1 chunk SSBO) */
    VkDescriptorSetLayoutBinding b0[6];
    for (uint32_t i = 0; i < 6U; ++i) {
        b0[i] = (VkDescriptorSetLayoutBinding){
            .binding         = i,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dsl0 = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 6,
        .pBindings    = b0,
    };
    if (ctx->fn.CreateDescriptorSetLayout(ctx->device, &dsl0, NULL, &ctx->dsl_common) != VK_SUCCESS) goto fail;

    VkDescriptorSetLayoutBinding b1 = {
        .binding         = 0,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dsl1 = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings    = &b1,
    };
    if (ctx->fn.CreateDescriptorSetLayout(ctx->device, &dsl1, NULL, &ctx->dsl_chunk) != VK_SUCCESS) goto fail;

    VkDescriptorSetLayout dsls[2] = { ctx->dsl_common, ctx->dsl_chunk };
    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0,
        .size       = 128,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = 2,
        .pSetLayouts            = dsls,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges    = &pcr,
    };
    if (ctx->fn.CreatePipelineLayout(ctx->device, &plci, NULL, &ctx->pipe_layout) != VK_SUCCESS) goto fail;

    /* Descriptor pool & sets */
    const uint32_t total_sets = 1U + ctx->n_w_chunks + ctx->n_kv_chunks;
    const uint32_t total_ssbo = 6U + ctx->n_w_chunks + ctx->n_kv_chunks;
    VkDescriptorPoolSize dps = {
        .type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = total_ssbo,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets       = total_sets,
        .poolSizeCount = 1,
        .pPoolSizes    = &dps,
    };
    if (ctx->fn.CreateDescriptorPool(ctx->device, &dpci, NULL, &ctx->desc_pool) != VK_SUCCESS) goto fail;

    /* Allocate & write Set 0 */
    VkDescriptorSetAllocateInfo dsai = {
        .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool     = ctx->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts        = &ctx->dsl_common,
    };
    if (ctx->fn.AllocateDescriptorSets(ctx->device, &dsai, &ctx->ds_common) != VK_SUCCESS) goto fail;

    VkDescriptorBufferInfo common_bi[6] = {
        { ctx->sram_buf.buf,   0, VK_WHOLE_SIZE },
        { ctx->slots_buf.buf,  0, VK_WHOLE_SIZE },
        { ctx->aq_buf.buf,     0, VK_WHOLE_SIZE },
        { ctx->as_buf.buf,     0, VK_WHOLE_SIZE },
        { ctx->asum16_buf.buf, 0, VK_WHOLE_SIZE },
        { ctx->gate_buf.buf,   0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet common_w[6];
    for (uint32_t i = 0; i < 6U; ++i) {
        common_w[i] = (VkWriteDescriptorSet){
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = ctx->ds_common,
            .dstBinding      = i,
            .descriptorCount = 1,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo     = &common_bi[i],
        };
    }
    ctx->fn.UpdateDescriptorSets(ctx->device, 6, common_w, 0, NULL);

    /* Allocate & write Set 1 for every weight chunk and KV chunk */
    dsai.pSetLayouts = &ctx->dsl_chunk;
    for (uint32_t c = 0; c < ctx->n_w_chunks; ++c) {
        if (ctx->fn.AllocateDescriptorSets(ctx->device, &dsai, &ctx->w_chunks[c].ds) != VK_SUCCESS) goto fail;
        VkDescriptorBufferInfo bi = { ctx->w_chunks[c].buf.buf, 0, VK_WHOLE_SIZE };
        VkWriteDescriptorSet w = {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = ctx->w_chunks[c].ds,
            .dstBinding      = 0,
            .descriptorCount = 1,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo     = &bi,
        };
        ctx->fn.UpdateDescriptorSets(ctx->device, 1, &w, 0, NULL);
    }
    for (uint32_t c = 0; c < ctx->n_kv_chunks; ++c) {
        if (ctx->fn.AllocateDescriptorSets(ctx->device, &dsai, &ctx->kv_chunks[c].ds) != VK_SUCCESS) goto fail;
        VkDescriptorBufferInfo bi = { ctx->kv_chunks[c].buf.buf, 0, VK_WHOLE_SIZE };
        VkWriteDescriptorSet w = {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = ctx->kv_chunks[c].ds,
            .dstBinding      = 0,
            .descriptorCount = 1,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo     = &bi,
        };
        ctx->fn.UpdateDescriptorSets(ctx->device, 1, &w, 0, NULL);
    }

    /* Create all compute pipelines */
    if (create_compute_pipe(ctx, spv_rmsnorm,      spv_rmsnorm_size,      0, &ctx->pipes[PIPE_RMSNORM])    != 0) goto fail;
    if (create_compute_pipe(ctx, spv_quant_act_q8, spv_quant_act_q8_size, 0, &ctx->pipes[PIPE_QUANT_Q8])   != 0) goto fail;
    if (create_compute_pipe(ctx, spv_attn_prep,    spv_attn_prep_size,    0, &ctx->pipes[PIPE_ATTN_PREP])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_attention,    spv_attention_size,    0, &ctx->pipes[PIPE_ATTENTION])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_swiglu,       spv_swiglu_size,       0, &ctx->pipes[PIPE_SWIGLU])     != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_0_m1,  spv_matmul_q4_0_m1_size,  0, &ctx->pipes[PIPE_MM_Q4_0_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_0_m8,  spv_matmul_q4_0_m8_size,  0, &ctx->pipes[PIPE_MM_Q4_0_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_0_m16, spv_matmul_q4_0_m16_size, 0, &ctx->pipes[PIPE_MM_Q4_0_M16]) != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_1_m1,  spv_matmul_q4_1_m1_size,  0, &ctx->pipes[PIPE_MM_Q4_1_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_1_m8,  spv_matmul_q4_1_m8_size,  0, &ctx->pipes[PIPE_MM_Q4_1_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_1_m16, spv_matmul_q4_1_m16_size, 0, &ctx->pipes[PIPE_MM_Q4_1_M16]) != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_k_m1,  spv_matmul_q4_k_m1_size,  0, &ctx->pipes[PIPE_MM_Q4_K_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_k_m8,  spv_matmul_q4_k_m8_size,  0, &ctx->pipes[PIPE_MM_Q4_K_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_k_m16, spv_matmul_q4_k_m16_size, 0, &ctx->pipes[PIPE_MM_Q4_K_M16]) != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q6_k_m1,  spv_matmul_q6_k_m1_size,  0, &ctx->pipes[PIPE_MM_Q6_K_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q6_k_m8,  spv_matmul_q6_k_m8_size,  0, &ctx->pipes[PIPE_MM_Q6_K_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q6_k_m16, spv_matmul_q6_k_m16_size, 0, &ctx->pipes[PIPE_MM_Q6_K_M16]) != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q8_0_m1,  spv_matmul_q8_0_m1_size,  0, &ctx->pipes[PIPE_MM_Q8_0_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q8_0_m8,  spv_matmul_q8_0_m8_size,  0, &ctx->pipes[PIPE_MM_Q8_0_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q8_0_m16, spv_matmul_q8_0_m16_size, 0, &ctx->pipes[PIPE_MM_Q8_0_M16]) != 0) goto fail;

    /* Command pool, primary command buffer, fence, timestamp query pool */
    VkCommandPoolCreateInfo cpci = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->qfam,
    };
    if (ctx->fn.CreateCommandPool(ctx->device, &cpci, NULL, &ctx->cmd_pool) != VK_SUCCESS) goto fail;

    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = ctx->cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (ctx->fn.AllocateCommandBuffers(ctx->device, &cbai, &ctx->cmd) != VK_SUCCESS) goto fail;

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (ctx->fn.CreateFence(ctx->device, &fci, NULL, &ctx->fence) != VK_SUCCESS) goto fail;

    if (ctx->has_timestamps) {
        VkQueryPoolCreateInfo qpci = {
            .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType  = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2,
        };
        if (ctx->fn.CreateQueryPool(ctx->device, &qpci, NULL, &ctx->qpool) != VK_SUCCESS) {
            ctx->has_timestamps = 0;
        }
    }

    *out = ctx;
    return 0;

fail:
    hex2_vk_free(ctx);
    return -1;
}

int hex2_vk_init(hex2_vk_ctx_t **out, const hex2_header_t *hdr,
                 const hex2_vm_inst_t *insts, uint32_t n_insts,
                 const uint8_t *sram, size_t sram_bytes,
                 int hex2_fd, uint64_t tiles_file_off, uint64_t tiles_bytes,
                 uint32_t max_seq, uint32_t kv_type) {
    return hex2_vk_init_ext(out, hdr, insts, n_insts, sram, sram_bytes,
                            hex2_fd, tiles_file_off, tiles_bytes, max_seq, kv_type, NULL);
}

int hex2_vk_set_attn_gate(hex2_vk_ctx_t *ctx, const float *gate, uint32_t n_floats) {
    if (!ctx || !gate || n_floats > ctx->gate_cap_floats) return -1;
    memcpy(ctx->gate_buf.mapped, gate, (size_t)n_floats * sizeof(float));
    flush_buf(ctx, &ctx->gate_buf);
    return 0;
}

int hex2_vk_write_slot(hex2_vk_ctx_t *ctx, uint32_t slot, const float *src, uint32_t n_floats) {
    if (!ctx || !src || slot >= HEX2_N_SLOTS) return -1;
    if (n_floats > HEX2_MAX_TOKENS * ctx->slot_width[slot]) return -1;
    float *slots_ptr = (float *)ctx->slots_buf.mapped;
    memcpy(slots_ptr + ctx->slot_off[slot], src, (size_t)n_floats * sizeof(float));
    flush_buf(ctx, &ctx->slots_buf);
    return 0;
}

int hex2_vk_read_slot(hex2_vk_ctx_t *ctx, uint32_t slot, float *dst, uint32_t n_floats) {
    if (!ctx || !dst || slot >= HEX2_N_SLOTS) return -1;
    if (n_floats > HEX2_MAX_TOKENS * ctx->slot_width[slot]) return -1;
    invalidate_buf(ctx, &ctx->slots_buf);
    const float *slots_ptr = (const float *)ctx->slots_buf.mapped;
    memcpy(dst, slots_ptr + ctx->slot_off[slot], (size_t)n_floats * sizeof(float));
    return 0;
}

void hex2_vk_reset_kv(hex2_vk_ctx_t *ctx) {
    (void)ctx;
    /* Causal attention bounds all KV reads to [0 .. pos], so resetting pos=0 logically clears KV. */
}

void hex2_vk_get_info(const hex2_vk_ctx_t *ctx, hex2_vk_info_t *info) {
    if (!ctx || !info) return;
    memset(info, 0, sizeof(*info));
    strncpy(info->device_name, ctx->props.deviceName, sizeof(info->device_name) - 1);
    info->api_version              = ctx->props.apiVersion;
    info->driver_version           = ctx->props.driverVersion;
    info->subgroup_size            = ctx->subgroup_size;
    info->max_storage_buffer_range = ctx->props.limits.maxStorageBufferRange;
    info->n_weight_chunks          = ctx->n_w_chunks;
    info->total_weight_bytes       = ctx->total_w_bytes;
    info->n_kv_chunks              = ctx->n_kv_chunks;
    info->total_kv_bytes           = ctx->total_kv_bytes;
    info->dp4a_ext_enabled         = ctx->dp4a_ext_enabled;
    info->dp4a_reported_accel      = ctx->dp4a_reported_accel;
    info->last_gpu_ms              = ctx->last_gpu_ms;
}

void hex2_vk_free(hex2_vk_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->device) {
        ctx->fn.DeviceWaitIdle(ctx->device);
        if (ctx->qpool) ctx->fn.DestroyQueryPool(ctx->device, ctx->qpool, NULL);
        if (ctx->fence) ctx->fn.DestroyFence(ctx->device, ctx->fence, NULL);
        if (ctx->cmd_pool) ctx->fn.DestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        for (int i = 0; i < PIPE_COUNT; ++i) {
            if (ctx->pipes[i]) ctx->fn.DestroyPipeline(ctx->device, ctx->pipes[i], NULL);
        }
        if (ctx->desc_pool) ctx->fn.DestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        if (ctx->pipe_layout) ctx->fn.DestroyPipelineLayout(ctx->device, ctx->pipe_layout, NULL);
        if (ctx->dsl_chunk) ctx->fn.DestroyDescriptorSetLayout(ctx->device, ctx->dsl_chunk, NULL);
        if (ctx->dsl_common) ctx->fn.DestroyDescriptorSetLayout(ctx->device, ctx->dsl_common, NULL);
        for (uint32_t c = 0; c < ctx->n_w_chunks; ++c) destroy_vk_buf(ctx, &ctx->w_chunks[c].buf);
        for (uint32_t c = 0; c < ctx->n_kv_chunks; ++c) destroy_vk_buf(ctx, &ctx->kv_chunks[c].buf);
        destroy_vk_buf(ctx, &ctx->gate_buf);
        destroy_vk_buf(ctx, &ctx->asum16_buf);
        destroy_vk_buf(ctx, &ctx->as_buf);
        destroy_vk_buf(ctx, &ctx->aq_buf);
        destroy_vk_buf(ctx, &ctx->slots_buf);
        destroy_vk_buf(ctx, &ctx->sram_buf);
        ctx->fn.DestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) ctx->fn.DestroyInstance(ctx->instance, NULL);
    if (ctx->fn.dl) dlclose(ctx->fn.dl);
    free(ctx->inst_w_off_u32);
    free(ctx->inst_chunk);
    free(ctx->insts);
    free(ctx);
}

/* ---------------------------------------------------------------- step executor */

#define RES_BIT_SLOT(s) (1U << (s))
#define RES_BIT_ACTQ    (1U << 8)
#define RES_BIT_KV      (1U << 9)

static void emit_compute_barrier(hex2_vk_ctx_t *ctx) {
    VkMemoryBarrier mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    ctx->fn.CmdPipelineBarrier(ctx->cmd,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, 1, &mb, 0, NULL, 0, NULL);
}

static int matmul_pipe_id(uint32_t fmt, uint32_t m_tokens) {
    const int mode = (m_tokens >= 17U) ? 2 : (m_tokens > 1U) ? 1 : 0;
    switch (fmt) {
        case HEX2_W4G32_Q4_0: return PIPE_MM_Q4_0_M1 + mode;
        case HEX2_W4G32_Q4_1: return PIPE_MM_Q4_1_M1 + mode;
        case HEX2_W4G32_Q4_K: return PIPE_MM_Q4_K_M1 + mode;
        case HEX2_W6G16_Q6_K: return PIPE_MM_Q6_K_M1 + mode;
        case HEX2_W8G32_Q8_0: return PIPE_MM_Q8_0_M1 + mode;
        default: return -1;
    }
}

int hex2_vk_step(hex2_vk_ctx_t *ctx, const float *x_in, float *x_out,
                 uint32_t pos, uint32_t m_tokens) {
    if (!ctx || !x_in || !x_out || m_tokens == 0U || m_tokens > HEX2_MAX_TOKENS) return -1;
    const uint32_t dim = ctx->hdr.dim;
    const size_t io_bytes = (size_t)m_tokens * dim * sizeof(float);

    /* Copy input tokens into SLOT_X */
    float *slots_ptr = (float *)ctx->slots_buf.mapped;
    memcpy(slots_ptr + ctx->slot_off[HEX2_SLOT_X], x_in, io_bytes);
    flush_buf(ctx, &ctx->slots_buf);

    VK_CHECK(ctx->fn.ResetCommandBuffer(ctx->cmd, 0));
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(ctx->fn.BeginCommandBuffer(ctx->cmd, &cbbi));

    if (ctx->has_timestamps) {
        ctx->fn.CmdResetQueryPool(ctx->cmd, ctx->qpool, 0, 2);
        ctx->fn.CmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->qpool, 0);
    }

    /* Bind Set 0 once for the entire step */
    ctx->fn.CmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ctx->pipe_layout, 0, 1, &ctx->ds_common, 0, NULL);

    VkDescriptorSet cur_ds1 = VK_NULL_HANDLE;
    VkPipeline      cur_pipe = VK_NULL_HANDLE;
    uint32_t dirty_w = 0U; /* resources written since last barrier */
    uint32_t dirty_r = 0U; /* resources read since last barrier */

    /* Cached activation quantization state & dynamic per-slot producer widths */
    int      quant_valid  = 0;
    uint32_t quant_slot   = 0U;
    uint32_t quant_k      = 0U;
    uint32_t quant_koff   = 0U;
    uint32_t quant_stride = 0U;
    uint32_t slot_w[HEX2_N_SLOTS];
    memset(slot_w, 0, sizeof(slot_w));
    slot_w[HEX2_SLOT_X] = dim;

    const uint32_t bm = (m_tokens >= 17U) ? 16U : (m_tokens > 1U) ? 8U : 1U;
    const uint32_t gy_mm = (m_tokens + bm - 1U) / bm;
    const uint32_t m_stride = (m_tokens == 1U) ? 1U : ((m_tokens + 3U) & ~3U);

    for (uint32_t pc = 0; pc < ctx->n_insts; ++pc) {
        const hex2_vm_inst_t *ins = &ctx->insts[pc];
        if (ins->op == HEX2_OP_HALT) break;

        if (ins->op == HEX2_OP_CPU_EXPORT || ins->op == HEX2_OP_CPU_ADD) {
            continue;
        }

        if (ins->op == HEX2_OP_RMSNORM) {
            const uint32_t inplace  = (ins->flags & HEX2_NORM_INPLACE) ? 1U : 0U;
            const uint32_t add_x    = (ins->flags & HEX2_NORM_ADD_TO_X) ? 1U : 0U;
            const uint32_t post_eps = (ins->flags & HEX2_NORM_POST_EPS) ? 1U : 0U;
            const uint32_t src_s    = HEX2_NORM_SRC(ins->flags);
            const uint32_t dst_s    = (add_x || inplace) ? HEX2_SLOT_X : HEX2_SLOT_XNORM;
            const uint32_t k_w      = ins->k ? ins->k : dim;
            const uint32_t rmask    = RES_BIT_SLOT(src_s) | (add_x ? RES_BIT_SLOT(dst_s) : 0U);
            const uint32_t wmask    = RES_BIT_SLOT(dst_s);
            if ((dirty_w & (rmask | wmask)) || (dirty_r & wmask)) {
                emit_compute_barrier(ctx);
                dirty_w = 0U;
                dirty_r = 0U;
            }
            if (cur_pipe != ctx->pipes[PIPE_RMSNORM]) {
                cur_pipe = ctx->pipes[PIPE_RMSNORM];
                ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cur_pipe);
            }
            const uint32_t sh_flags = (ins->flags & (HEX2_NORM_INPLACE | HEX2_NORM_LAYERNORM))
                                    | (add_x ? 8U : 0U);
            struct {
                uint32_t M, K, src_off, dst_off, gamma_off, beta_off, flags;
                float    eps;
                uint32_t res_off;
            } p = {
                m_tokens,
                k_w,
                ctx->slot_off[src_s],
                ctx->slot_off[dst_s],
                ins->aux0 >> 2,
                ins->aux1 >> 2,
                sh_flags,
                (post_eps && ctx->ext_cfg.post_norm_eps > 0.0f) ? ctx->ext_cfg.post_norm_eps : ctx->hdr.rms_eps,
                0U,
            };
            ctx->fn.CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, sizeof(p), &p);
            ctx->fn.CmdDispatch(ctx->cmd, m_tokens, 1, 1);
            dirty_r |= rmask;
            dirty_w |= wmask;
            slot_w[dst_s] = k_w;
            if (quant_valid && quant_slot == dst_s) quant_valid = 0;

        } else if (ins->op == HEX2_OP_MATMUL) {
            const uint32_t src_s  = HEX2_MM_SRC(ins->flags);
            const uint32_t dst_s  = HEX2_MM_DST(ins->flags);
            const uint32_t k_off  = ins->aux1;
            const uint32_t K      = ins->k;
            const uint32_t N      = ins->n;
            const int pid = matmul_pipe_id(ins->fmt, m_tokens);
            if (pid < 0) {
                fprintf(stderr, "[hex2_vk] unsupported matmul fmt %u at pc=%u\n", ins->fmt, pc);
                return -1;
            }

            /* Quantize activations if not already cached for (src_s, K, k_off, src_stride) */
            const uint32_t src_stride = slot_w[src_s] ? slot_w[src_s]
                                      : ((k_off > 0U) ? ctx->slot_width[src_s] : K);
            if (!quant_valid || quant_slot != src_s || quant_k != K ||
                quant_koff != k_off || quant_stride != src_stride) {
                const uint32_t q_rmask = RES_BIT_SLOT(src_s);
                const uint32_t q_wmask = RES_BIT_ACTQ;
                if ((dirty_w & (q_rmask | q_wmask)) || (dirty_r & q_wmask)) {
                    emit_compute_barrier(ctx);
                    dirty_w = 0U;
                    dirty_r = 0U;
                }
                if (cur_pipe != ctx->pipes[PIPE_QUANT_Q8]) {
                    cur_pipe = ctx->pipes[PIPE_QUANT_Q8];
                    ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cur_pipe);
                }
                struct {
                    uint32_t M, K, src_off, src_stride, k_off, act_stride;
                } qp = {
                    m_tokens, K, ctx->slot_off[src_s], src_stride, k_off, ctx->act_stride
                };
                ctx->fn.CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                         0, sizeof(qp), &qp);
                ctx->fn.CmdDispatch(ctx->cmd, K >> 6, m_stride, 1);
                dirty_r |= q_rmask;
                dirty_w |= q_wmask;
                quant_valid  = 1;
                quant_slot   = src_s;
                quant_k      = K;
                quant_koff   = k_off;
                quant_stride = src_stride;
            }

            const uint32_t mm_rmask = RES_BIT_ACTQ | ((ins->flags & HEX2_MM_ADD_TO_DST) ? RES_BIT_SLOT(dst_s) : 0U);
            const uint32_t mm_wmask = RES_BIT_SLOT(dst_s);
            if ((dirty_w & (mm_rmask | mm_wmask)) || (dirty_r & mm_wmask)) {
                emit_compute_barrier(ctx);
                dirty_w = 0U;
                dirty_r = 0U;
            }

            const uint32_t cidx = ctx->inst_chunk[pc];
            if (cur_ds1 != ctx->w_chunks[cidx].ds) {
                cur_ds1 = ctx->w_chunks[cidx].ds;
                ctx->fn.CmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                              ctx->pipe_layout, 1, 1, &cur_ds1, 0, NULL);
            }
            if (cur_pipe != ctx->pipes[pid]) {
                cur_pipe = ctx->pipes[pid];
                ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cur_pipe);
            }
            struct {
                uint32_t N, K, M, w_off_u32, tile_u32, dst_off, bias_off, flags, k_off, act_stride;
            } mp = {
                N, K, m_tokens,
                ctx->inst_w_off_u32[pc],
                ins->tile_bytes >> 2,
                ctx->slot_off[dst_s],
                ins->aux0 >> 2,
                (uint32_t)ins->flags,
                k_off,
                ctx->act_stride,
            };
            ctx->fn.CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, sizeof(mp), &mp);
            ctx->fn.CmdDispatch(ctx->cmd, N / HEX2_TILE_ROWS, gy_mm, 1);
            dirty_r |= mm_rmask;
            dirty_w |= mm_wmask;
            slot_w[dst_s] = N;
            if (quant_valid && quant_slot == dst_s) quant_valid = 0;

        } else if (ins->op == HEX2_OP_ATTENTION) {
            const uint32_t l = ins->layer;
            if (l >= HEX2_MAX_LAYERS) return -1;
            const uint32_t sw = ctx->ext_cfg.sliding_window[l];
            const uint32_t kv_rows = ctx->layer_kv_rows[l];
            const uint32_t use_ring = (sw > 0U && kv_rows < ctx->max_seq) ? 1U : 0U;
            if (!use_ring && pos + m_tokens > kv_rows) {
                fprintf(stderr, "[hex2_vk] sequence length %u exceeds max_seq %u\n",
                        pos + m_tokens, kv_rows);
                return -1;
            }

            /* 1. attn_prep: QK-norm + RoPE + KV cache append */
            const uint32_t p_rmask = RES_BIT_SLOT(HEX2_SLOT_Q) | RES_BIT_SLOT(HEX2_SLOT_K) | RES_BIT_SLOT(HEX2_SLOT_V);
            const uint32_t p_wmask = RES_BIT_SLOT(HEX2_SLOT_Q) | RES_BIT_KV;
            if ((dirty_w & (p_rmask | p_wmask)) || (dirty_r & p_wmask)) {
                emit_compute_barrier(ctx);
                dirty_w = 0U;
                dirty_r = 0U;
            }
            const uint32_t kvc = ctx->layer_kv_chunk[l];
            if (cur_ds1 != ctx->kv_chunks[kvc].ds) {
                cur_ds1 = ctx->kv_chunks[kvc].ds;
                ctx->fn.CmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                              ctx->pipe_layout, 1, 1, &cur_ds1, 0, NULL);
            }
            if (cur_pipe != ctx->pipes[PIPE_ATTN_PREP]) {
                cur_pipe = ctx->pipes[PIPE_ATTN_PREP];
                ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cur_pipe);
            }
            const uint32_t prep_flags = (ins->flags & 7U)
                                      | (use_ring ? 8U : 0U)
                                      | ((ctx->kv_type & 3U) << 4);
            struct {
                uint32_t M, pos0, n_heads, n_kv, head_dim, rope_dim;
                uint32_t q_off, k_off, v_off;
                uint32_t q_norm_off, k_norm_off, rope_freq_off;
                uint32_t kv_base_u32, kv_stride_u32, kv_rows, flags;
                float    eps;
                uint32_t seq_off;
            } pp = {
                m_tokens, pos, ctx->hdr.n_heads, ctx->hdr.n_kv_heads, ctx->hdr.head_dim,
                ctx->hdr.rope_dim ? ctx->hdr.rope_dim : ctx->hdr.head_dim,
                ctx->slot_off[HEX2_SLOT_Q], ctx->slot_off[HEX2_SLOT_K], ctx->slot_off[HEX2_SLOT_V],
                ins->aux0 >> 2, ins->aux1 >> 2, ctx->hdr.sram_rope_freq_off >> 2,
                ctx->layer_kv_off_u32[l], ctx->kv_stride_u32, kv_rows, prep_flags,
                ctx->hdr.rms_eps, 0U,
            };
            ctx->fn.CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, sizeof(pp), &pp);
            ctx->fn.CmdDispatch(ctx->cmd, ctx->hdr.n_heads + ctx->hdr.n_kv_heads, m_tokens, 1);
            dirty_r |= p_rmask;
            dirty_w |= p_wmask;
            if (quant_valid && quant_slot == HEX2_SLOT_Q) quant_valid = 0;

            /* 2. attention: causal GQA online softmax + P*V -> SLOT_OUT */
            emit_compute_barrier(ctx);
            dirty_w = 0U;
            dirty_r = 0U;

            if (cur_pipe != ctx->pipes[PIPE_ATTENTION]) {
                cur_pipe = ctx->pipes[PIPE_ATTENTION];
                ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cur_pipe);
            }
            const uint32_t rep = ctx->hdr.n_heads / ctx->hdr.n_kv_heads;
            const uint32_t bq  = ((rep & 3U) == 0U) ? 4U : ((rep & 1U) == 0U) ? 2U : 1U;
            const uint32_t attn_flags = (ctx->kv_type & 3U)
                                      | (ctx->ext_cfg.attn_gated[l] ? 4U : 0U)
                                      | ((bq & 7U) << 3)
                                      | (use_ring ? 64U : 0U);
            struct {
                uint32_t M, pos0, n_heads, n_kv, head_dim;
                uint32_t q_off, out_off;
                uint32_t kv_base_u32, kv_stride_u32, kv_rows, sliding_window;
                uint32_t flags, gate_off;
                float    scale;
                uint32_t seq_off;
                float    attn_softcap;
            } ap = {
                m_tokens, pos, ctx->hdr.n_heads, ctx->hdr.n_kv_heads, ctx->hdr.head_dim,
                ctx->slot_off[HEX2_SLOT_Q], ctx->slot_off[HEX2_SLOT_OUT],
                ctx->layer_kv_off_u32[l], ctx->kv_stride_u32, kv_rows, sw,
                attn_flags, 0U,
                1.0f / sqrtf((float)ctx->hdr.head_dim), 0U, 0.0f,
            };
            ctx->fn.CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, sizeof(ap), &ap);
            ctx->fn.CmdDispatch(ctx->cmd, ctx->hdr.n_heads / bq, m_tokens, 1);
            dirty_r |= RES_BIT_SLOT(HEX2_SLOT_Q) | RES_BIT_KV;
            dirty_w |= RES_BIT_SLOT(HEX2_SLOT_OUT);
            slot_w[HEX2_SLOT_OUT] = ctx->hdr.n_heads * ctx->hdr.head_dim;
            if (quant_valid && quant_slot == HEX2_SLOT_OUT) quant_valid = 0;

        } else if (ins->op == HEX2_OP_SWIGLU) {
            const uint32_t mode  = HEX2_SWIGLU_MODE(ins->flags);
            const uint32_t src0_s = (mode == HEX2_SWIGLU_SIGMOID_MUL) ? HEX2_SLOT_OUT : HEX2_SLOT_Q;
            const uint32_t src1_s = (mode == HEX2_SWIGLU_SIGMOID_MUL) ? HEX2_SLOT_Q : HEX2_SLOT_K;
            const uint32_t dst_s  = (mode == HEX2_SWIGLU_SIGMOID_MUL) ? HEX2_SLOT_OUT
                                  : (mode == HEX2_SWIGLU_SILU)        ? HEX2_SLOT_Q : HEX2_SLOT_XNORM;
            const uint32_t rmask = RES_BIT_SLOT(src0_s)
                                 | ((mode == HEX2_SWIGLU_SWIGLU || mode == HEX2_SWIGLU_SIGMOID_MUL || mode == 5U)
                                    ? RES_BIT_SLOT(src1_s) : 0U);
            const uint32_t wmask = RES_BIT_SLOT(dst_s);
            if ((dirty_w & (rmask | wmask)) || (dirty_r & wmask)) {
                emit_compute_barrier(ctx);
                dirty_w = 0U;
                dirty_r = 0U;
            }
            if (cur_pipe != ctx->pipes[PIPE_SWIGLU]) {
                cur_pipe = ctx->pipes[PIPE_SWIGLU];
                ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cur_pipe);
            }
            const uint32_t N = ins->n ? ins->n : ctx->hdr.ffn_dim;
            struct {
                uint32_t M, N, src0_off, src1_off, dst_off, mode;
            } sp = {
                m_tokens, N,
                ctx->slot_off[src0_s],
                ctx->slot_off[src1_s],
                ctx->slot_off[dst_s],
                mode,
            };
            ctx->fn.CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, sizeof(sp), &sp);
            const uint32_t swi_tot = m_tokens * N;
            const uint32_t swi_n   = (mode != 3U && ((swi_tot | sp.src0_off | sp.src1_off | sp.dst_off) & 3U) == 0U)
                                   ? (swi_tot >> 2) : swi_tot;
            ctx->fn.CmdDispatch(ctx->cmd, (swi_n + 255U) / 256U, 1, 1);
            dirty_r |= rmask;
            dirty_w |= wmask;
            slot_w[dst_s] = N;
            if (quant_valid && quant_slot == dst_s) quant_valid = 0;

        } else {
            fprintf(stderr, "[hex2_vk] unsupported opcode %u at pc=%u\n", ins->op, pc);
            return -1;
        }
    }

    if (ctx->has_timestamps) {
        ctx->fn.CmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->qpool, 1);
    }

    VK_CHECK(ctx->fn.EndCommandBuffer(ctx->cmd));
    VK_CHECK(ctx->fn.ResetFences(ctx->device, 1, &ctx->fence));

    VkSubmitInfo si = {
        .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers    = &ctx->cmd,
    };
    VK_CHECK(ctx->fn.QueueSubmit(ctx->queue, 1, &si, ctx->fence));
    VK_CHECK(ctx->fn.WaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX));

    if (ctx->has_timestamps) {
        uint64_t ts[2] = {0, 0};
        if (ctx->fn.GetQueryPoolResults(ctx->device, ctx->qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            ctx->last_gpu_ms = (double)(ts[1] - ts[0]) * (double)ctx->props.limits.timestampPeriod * 1e-6;
        }
    }

    invalidate_buf(ctx, &ctx->slots_buf);
    memcpy(x_out, slots_ptr + ctx->slot_off[HEX2_SLOT_X], io_bytes);
    return 0;
}
