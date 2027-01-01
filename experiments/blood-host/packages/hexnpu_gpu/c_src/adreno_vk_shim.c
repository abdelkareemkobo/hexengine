/*
 * HexEngine Blood - Adreno X2-90 Vulkan dp4acc Compute Leaf Shim (C23).
 *
 * Minimal hardware leaf owned by Blood's `linear struct AdrenoSession`:
 *   - Loads the system Vulkan library at runtime without SDK headers.
 *   - Unconditionally enables `VK_KHR_shader_integer_dot_product` (`dp4acc`) even though
 *     Mesa Turnip falsely reports `integerDotProduct*Accelerated == VK_FALSE`.
 *   - ZERO mutable static globals; all state lives in heap `avk_ctx_t` owned by Blood.
 *   - NEVER touches GPU devfreq governor (`simple_ondemand` preserved) or Hexagon CDSP.
 *   - Supports both `.hex2` fd streaming (`pread`) and direct `.gguf` chunk uploads,
 *     plus extended per-layer SWA ring buffers, `post_norm_eps`, `attn_gated`, and `max_chunk_mib`.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "vk_min.h"
#include "shaders_spv.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <dlfcn.h>
#include <errno.h>
#include <unistd.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- ABI constants (match hexnpu_ir) */

#define AVK_MAX_LAYERS       128U
#define AVK_MAX_TOKENS       64U
#define AVK_TILE_ROWS        32U
#define AVK_N_SLOTS          6U
#define AVK_MAX_W_CHUNKS     128U
#define AVK_MAX_KV_CHUNKS    16U
#define AVK_DEFAULT_CHUNK    (1024ULL * 1024ULL * 1024ULL)

#define AVK_KV_Q8_0          0U
#define AVK_KV_Q4_0          1U
#define AVK_KV_FP16          2U

#define AVK_OP_HALT          0U
#define AVK_OP_RMSNORM       1U
#define AVK_OP_MATMUL        2U
#define AVK_OP_ATTENTION     3U
#define AVK_OP_SWIGLU        4U
#define AVK_OP_CPU_EXPORT    5U
#define AVK_OP_CPU_ADD       6U
#define AVK_OP_DELTANET      13U
#define AVK_SC_NO_WRITE      (1U << 0)

#define AVK_W4G32_Q4_0       1U
#define AVK_W4G32_Q4_1       2U
#define AVK_W4G32_Q4_K       3U
#define AVK_W6G16_Q6_K       4U
#define AVK_W8G32_Q8_0       5U

#define AVK_SLOT_X           0U
#define AVK_SLOT_XNORM       1U
#define AVK_SLOT_Q           2U
#define AVK_SLOT_K           3U
#define AVK_SLOT_V           4U
#define AVK_SLOT_OUT         5U

#define AVK_NORM_INPLACE     (1U << 0)
#define AVK_NORM_LAYERNORM   (1U << 1)
#define AVK_NORM_POST_EPS    (1U << 2)
#define AVK_NORM_ADD_TO_X    (1U << 3)
#define AVK_NORM_SRC(f)      (((uint32_t)(f) >> 4) & 0xFU)

#define AVK_MM_SRC(f)        ((uint32_t)(f) & 0xFU)
#define AVK_MM_DST(f)        (((uint32_t)(f) >> 4) & 0xFU)
#define AVK_MM_ADD_TO_DST    (1U << 8)

#define AVK_SWIGLU_MODE(f)   ((uint32_t)(f) & 0xFU)
#define AVK_SWIGLU_SWIGLU    0U
#define AVK_SWIGLU_SILU      1U
#define AVK_SWIGLU_SIGMOID_MUL 4U

/* Exact binary match to `hexnpu_ir.Hex2Header` (168 B) and `hexnpu_ir.Hex2VmInst` (40 B). */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq;
    float    rms_eps;
    float    rope_theta;
    uint64_t manifest_off;
    uint64_t manifest_bytes;
    uint64_t sram_off;
    uint64_t sram_bytes;
    uint64_t tiles_off;
    uint64_t tiles_bytes;
    uint64_t vocab_off;
    uint64_t vocab_bytes;
    uint32_t n_instructions;
    uint32_t rope_dim;
    uint32_t sram_rope_freq_off;
    uint32_t vocab_scales_off;
    uint64_t vocab_emb_off;
    uint32_t vocab_rows;
    int32_t  bos_id;
    int32_t  eos_id;
    int32_t  eot_id;
    uint32_t max_k;
    uint32_t pf_n_instructions;
    uint32_t runtime_flags;
    uint32_t ext_off;
} avk_header_t;

typedef struct {
    uint16_t op;
    uint16_t layer;
    uint16_t fmt;
    uint16_t flags;
    uint32_t n;
    uint32_t k;
    uint64_t w_off;
    uint32_t tile_bytes;
    uint32_t aux0;
    uint32_t aux1;
    uint32_t arena;
} avk_vm_inst_t;

static_assert(sizeof(avk_header_t) == 168U, "avk_header_t must match hexnpu_ir.Hex2Header (168 B)");
static_assert(sizeof(avk_vm_inst_t) == 40U, "avk_vm_inst_t must match hexnpu_ir.Hex2VmInst (40 B)");

/* ---------------------------------------------------------------- Vulkan buffer & context types */

#define AVK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "[adreno_vk] %s failed: %d (line %d)\n", #expr, (int)_r, __LINE__); \
        return -1; \
    } \
} while (0)

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void          *mapped;
    VkDeviceSize   size;
    int            coherent;
} avk_buf_t;

typedef struct {
    avk_buf_t       buf;
    VkDescriptorSet ds;
    uint64_t        seg_off;
    uint64_t        seg_bytes;
} avk_chunk_t;

enum {
    PIPE_RMSNORM = 0,
    PIPE_QUANT_Q8,
    PIPE_ATTN_PREP,
    PIPE_ATTENTION,
    PIPE_SWIGLU,
    PIPE_MM_Q4_0_M1,
    PIPE_MM_Q4_0_M8,
    PIPE_MM_Q4_0_M32,
    PIPE_MM_Q4_1_M1,
    PIPE_MM_Q4_1_M8,
    PIPE_MM_Q4_1_M32,
    PIPE_MM_Q4_K_M1,
    PIPE_MM_Q4_K_M8,
    PIPE_MM_Q4_K_M32,
    PIPE_MM_Q6_K_M1,
    PIPE_MM_Q6_K_M8,
    PIPE_MM_Q6_K_M32,
    PIPE_MM_Q8_0_M1,
    PIPE_MM_Q8_0_M8,
    PIPE_MM_Q8_0_M32,
    PIPE_DN_PREP,
    PIPE_DN_UPDATE,
    PIPE_DN_NORM,
    PIPE_COUNT
};

typedef struct {
    uint32_t sliding_window[AVK_MAX_LAYERS];
    float    post_norm_eps;
    uint8_t  attn_gated[AVK_MAX_LAYERS];
    uint8_t  layer_kv_types[AVK_MAX_LAYERS];
    uint32_t n_kv_types;
    uint32_t max_chunk_mib;
    float    attn_logit_softcap;
    uint32_t sram_rope_freq_swa_off;
} avk_ext_cfg_t;

/* Shared by all three passes of deltanet.comp. Offsets are in FP32 elements. */
typedef struct {
    uint32_t M, reset, no_write;
    uint32_t hv, hk, dh, taps, conv_dim, ba_stride;
    uint32_t q_off, k_off, v_off, dst_off;
    uint32_t weights_off, params_off, state_off;
    float eps;
} avk_delta_push_t;

typedef struct {
    hex2_vk_fn_t fn;

    VkInstance       instance;
    VkPhysicalDevice phys;
    VkDevice         device;
    VkQueue          queue;
    uint32_t         qfam;

    VkPhysicalDeviceProperties       props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t subgroup_size;
    uint64_t uma_heap_bytes;
    int      dp4a_ext_enabled;
    int      dp4a_reported_accel;
    int      has_timestamps;
    uint32_t ts_valid_bits;

    avk_header_t   hdr;
    avk_ext_cfg_t  ext_cfg;
    avk_vm_inst_t *insts;
    uint32_t       n_insts;
    uint32_t       max_seq;
    uint32_t       kv_type;
    uint32_t       act_stride;

    uint32_t *inst_chunk;
    uint32_t *inst_w_off_u32;

    uint32_t seq_off_u32;
    uint32_t slot_off[AVK_N_SLOTS];
    uint32_t slot_width[AVK_N_SLOTS];
    uint32_t gate_cap_floats;

    avk_buf_t sram_buf;
    avk_buf_t slots_buf;
    avk_buf_t aq_buf;
    avk_buf_t as_buf;
    avk_buf_t asum16_buf;
    avk_buf_t gate_buf;

    avk_chunk_t w_chunks[AVK_MAX_W_CHUNKS];
    uint32_t    n_w_chunks;
    uint64_t    total_w_bytes;

    avk_chunk_t kv_chunks[AVK_MAX_KV_CHUNKS];
    uint32_t    n_kv_chunks;
    uint64_t    total_kv_bytes;
    uint32_t    layer_kv_chunk[AVK_MAX_LAYERS];
    uint32_t    layer_kv_off_u32[AVK_MAX_LAYERS];
    uint32_t    layer_kv_rows[AVK_MAX_LAYERS];
    uint32_t    layer_kv_type[AVK_MAX_LAYERS];
    uint32_t    layer_kv_stride_u32[AVK_MAX_LAYERS];

    avk_delta_push_t dn;
    uint32_t dn_next_pos;
    int dn_writes;

    VkDescriptorSetLayout dsl_common;
    VkDescriptorSetLayout dsl_chunk;
    VkPipelineLayout      pipe_layout;
    VkDescriptorPool      desc_pool;
    VkDescriptorSet       ds_common;
    VkPipeline            pipes[PIPE_COUNT];

    VkCommandPool   cmd_pool;
    VkCommandBuffer cmd;
    VkFence         fence;
    VkQueryPool     qpool;
    uint64_t        last_gpu_ns;
} avk_ctx_t;

/* ---------------------------------------------------------------- helpers */

static inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline uint32_t umax32(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

static uint64_t largest_device_local_heap(const VkPhysicalDeviceMemoryProperties *mp) {
    uint64_t best = 0ULL;
    for (uint32_t i = 0; i < mp->memoryHeapCount; ++i) {
        if ((mp->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0U) {
            if ((uint64_t)mp->memoryHeaps[i].size > best) {
                best = (uint64_t)mp->memoryHeaps[i].size;
            }
        }
    }
    if (best == 0ULL) {
        for (uint32_t i = 0; i < mp->memoryHeapCount; ++i) {
            if ((uint64_t)mp->memoryHeaps[i].size > best) {
                best = (uint64_t)mp->memoryHeaps[i].size;
            }
        }
    }
    return best;
}

#ifdef _WIN32
/* Blood owns the pinned HANDLE. Give the CRT a separate overlapped handle to close. */
int avk_reopen_weights(uint64_t handle) {
    HANDLE file = ReOpenFile((HANDLE)(uintptr_t)handle, GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             FILE_FLAG_OVERLAPPED);
    if (file == INVALID_HANDLE_VALUE) return -1;
    const int fd = _open_osfhandle((intptr_t)file, _O_RDONLY | _O_BINARY);
    if (fd < 0) CloseHandle(file);
    return fd;
}

void avk_close_weights(int fd) {
    if (fd >= 0) _close(fd);
}
#endif

int avk_pread_all(int fd, void *buf, size_t len, uint64_t off) {
    if (fd < 0 || off > INT64_MAX || len > INT64_MAX - off) return -1;
#ifdef _WIN32
    HANDLE file = (HANDLE)_get_osfhandle(fd);
    if (file == INVALID_HANDLE_VALUE) return -1;
#endif
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        size_t chunk = len - done;
        if (chunk > (64U * 1024U * 1024U)) chunk = 64U * 1024U * 1024U;
#ifdef _WIN32
        /* Each outstanding read has its own offset and completion event. */
        const uint64_t pos = off + done;
        OVERLAPPED io = {
            .Offset = (DWORD)pos, .OffsetHigh = (DWORD)(pos >> 32),
            .hEvent = CreateEventW(NULL, TRUE, FALSE, NULL),
        };
        if (!io.hEvent) return -1;
        DWORD n = 0;
        BOOL ok = ReadFile(file, p + done, (DWORD)chunk, NULL, &io);
        if (ok || GetLastError() == ERROR_IO_PENDING) {
            ok = GetOverlappedResult(file, &io, &n, TRUE);
        }
        CloseHandle(io.hEvent);
        if (!ok) return -1;
#else
        ssize_t n = pread(fd, p + done, chunk, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "[adreno_vk] pread(%zu at %llu) failed: %s\n",
                    chunk, (unsigned long long)(off + done), strerror(errno));
            return -1;
        }
#endif
        if (n == 0) {
            fprintf(stderr, "[adreno_vk] pread unexpected EOF at %llu\n",
                    (unsigned long long)(off + done));
            return -1;
        }
        done += (size_t)n;
    }
    return 0;
}

static void unload_vk_loader(void *dl) {
#ifdef _WIN32
    FreeLibrary((HMODULE)dl);
#else
    dlclose(dl);
#endif
}

static int load_vk_loader(hex2_vk_fn_t *fn) {
    memset(fn, 0, sizeof(*fn));
#ifdef _WIN32
    fn->dl = LoadLibraryA("vulkan-1.dll");
    if (!fn->dl) {
        fprintf(stderr, "[adreno_vk] LoadLibraryA(vulkan-1.dll) failed: %lu\n", GetLastError());
        return -1;
    }
    fn->GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress((HMODULE)fn->dl, "vkGetInstanceProcAddr");
#else
    fn->dl = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!fn->dl) fn->dl = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
    if (!fn->dl) {
        fprintf(stderr, "[adreno_vk] dlopen(libvulkan.so.1) failed: %s\n", dlerror());
        return -1;
    }
    fn->GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(fn->dl, "vkGetInstanceProcAddr");
#endif
    if (fn->GetInstanceProcAddr) {
        fn->CreateInstance = (PFN_vkCreateInstance)fn->GetInstanceProcAddr(NULL, "vkCreateInstance");
    }
    if (!fn->CreateInstance) {
        unload_vk_loader(fn->dl);
        fn->dl = NULL;
        return -1;
    }
    return 0;
}

#define LOAD_INST(fn, inst, name) do { \
    (fn)->name = (PFN_vk##name)(fn)->GetInstanceProcAddr((inst), "vk" #name); \
    if (!(fn)->name) { fprintf(stderr, "[adreno_vk] missing instance fn vk%s\n", #name); return -1; } \
} while (0)

#define LOAD_DEV(fn, dev, name) do { \
    (fn)->name = (PFN_vk##name)(fn)->GetDeviceProcAddr((dev), "vk" #name); \
    if (!(fn)->name) { fprintf(stderr, "[adreno_vk] missing device fn vk%s\n", #name); return -1; } \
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

static int create_vk_buf(avk_ctx_t *ctx, avk_buf_t *b, VkDeviceSize size,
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
    AVK_CHECK(ctx->fn.CreateBuffer(ctx->device, &bci, NULL, &b->buf));

    VkMemoryRequirements req = {0};
    ctx->fn.GetBufferMemoryRequirements(ctx->device, b->buf, &req);

    int mtype = find_memory_type(&ctx->mem_props, req.memoryTypeBits, prefer_cached, &b->coherent);
    if (mtype < 0) return -1;

    VkMemoryAllocateInfo mai = {0};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = (uint32_t)mtype;
    AVK_CHECK(ctx->fn.AllocateMemory(ctx->device, &mai, NULL, &b->mem));
    AVK_CHECK(ctx->fn.BindBufferMemory(ctx->device, b->buf, b->mem, 0));

    if (keep_mapped) {
        AVK_CHECK(ctx->fn.MapMemory(ctx->device, b->mem, 0, size, 0, &b->mapped));
    }
    return 0;
}

static void destroy_vk_buf(avk_ctx_t *ctx, avk_buf_t *b) {
    if (!ctx->device) return;
    if (b->mapped && b->mem) {
        if (ctx->fn.UnmapMemory) ctx->fn.UnmapMemory(ctx->device, b->mem);
        b->mapped = NULL;
    }
    if (b->buf) {
        if (ctx->fn.DestroyBuffer) ctx->fn.DestroyBuffer(ctx->device, b->buf, NULL);
        b->buf = VK_NULL_HANDLE;
    }
    if (b->mem) {
        if (ctx->fn.FreeMemory) ctx->fn.FreeMemory(ctx->device, b->mem, NULL);
        b->mem = VK_NULL_HANDLE;
    }
}

static void flush_buf(avk_ctx_t *ctx, const avk_buf_t *b) {
    if (b->coherent || !b->mem) return;
    VkMappedMemoryRange r = {
        .sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = b->mem,
        .offset = 0,
        .size   = VK_WHOLE_SIZE,
    };
    ctx->fn.FlushMappedMemoryRanges(ctx->device, 1, &r);
}

static void invalidate_buf(avk_ctx_t *ctx, const avk_buf_t *b) {
    if (b->coherent || !b->mem) return;
    VkMappedMemoryRange r = {
        .sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = b->mem,
        .offset = 0,
        .size   = VK_WHOLE_SIZE,
    };
    ctx->fn.InvalidateMappedMemoryRanges(ctx->device, 1, &r);
}

static int create_compute_pipe(avk_ctx_t *ctx, const uint32_t *spv, size_t spv_bytes,
                               VkPipeline *out_pipe) {
    VkShaderModuleCreateInfo smci = {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes,
        .pCode    = spv,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    AVK_CHECK(ctx->fn.CreateShaderModule(ctx->device, &smci, NULL, &mod));

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName  = "main";
    cpci.layout       = ctx->pipe_layout;

    VkResult r = ctx->fn.CreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, out_pipe);
    ctx->fn.DestroyShaderModule(ctx->device, mod, NULL);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[adreno_vk] CreateComputePipelines failed: %d\n", (int)r);
        return -1;
    }
    return 0;
}

static int check_dp4a_extension(const hex2_vk_fn_t *fn, VkPhysicalDevice phys) {
    uint32_t nexts = 0;
    fn->EnumerateDeviceExtensionProperties(phys, NULL, &nexts, NULL);
    if (nexts == 0U) return 0;
    VkExtensionProperties *exts = (VkExtensionProperties *)malloc((size_t)nexts * sizeof(*exts));
    if (!exts) return 0;
    int found = 0;
    if (fn->EnumerateDeviceExtensionProperties(phys, NULL, &nexts, exts) == VK_SUCCESS) {
        for (uint32_t i = 0; i < nexts; ++i) {
            if (strcmp(exts[i].extensionName, "VK_KHR_shader_integer_dot_product") == 0) {
                found = 1;
                break;
            }
        }
    }
    free(exts);
    return found;
}

static VkPhysicalDevice pick_gpu_device(const hex2_vk_fn_t *fn, VkInstance inst) {
    uint32_t ndev = 0;
    if (fn->EnumeratePhysicalDevices(inst, &ndev, NULL) != VK_SUCCESS || ndev == 0U) {
        return NULL;
    }
    VkPhysicalDevice devs[16];
    if (ndev > 16U) ndev = 16U;
    if (fn->EnumeratePhysicalDevices(inst, &ndev, devs) != VK_SUCCESS || ndev == 0U) {
        return NULL;
    }
    VkPhysicalDevice chosen = devs[0];
    for (uint32_t i = 0; i < ndev; ++i) {
        VkPhysicalDeviceProperties p = {0};
        fn->GetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            chosen = devs[i];
            break;
        }
    }
    return chosen;
}

/* ---------------------------------------------------------------- weight & KV sharding */

typedef struct {
    uint64_t start;
    uint64_t end;
} avk_interval_t;

static int cmp_interval(const void *a, const void *b) {
    const avk_interval_t *ia = (const avk_interval_t *)a;
    const avk_interval_t *ib = (const avk_interval_t *)b;
    if (ia->start < ib->start) return -1;
    if (ia->start > ib->start) return 1;
    return 0;
}

static int setup_weight_chunks(avk_ctx_t *ctx, int hex2_fd,
                               uint64_t tiles_file_off, uint64_t tiles_bytes) {
    uint64_t max_chunk = ctx->ext_cfg.max_chunk_mib
                       ? ((uint64_t)ctx->ext_cfg.max_chunk_mib << 20)
                       : AVK_DEFAULT_CHUNK;
    const uint64_t hw_lim = (uint64_t)ctx->props.limits.maxStorageBufferRange;
    if (hw_lim > 0ULL && max_chunk > hw_lim) {
        max_chunk = hw_lim & ~((1ULL << 20) - 1ULL);
    }
    if (max_chunk < 256ULL) return -1;

    avk_interval_t *ivs = (avk_interval_t *)malloc((size_t)(ctx->n_insts + 1U) * sizeof(*ivs));
    if (!ivs) return -1;

    uint32_t n_iv = 0U;
    for (uint32_t i = 0; i < ctx->n_insts; ++i) {
        const avk_vm_inst_t *ins = &ctx->insts[i];
        if (ins->op != AVK_OP_MATMUL) continue;
        if (ins->n == 0U || (ins->n % AVK_TILE_ROWS) != 0U ||
            ins->k < 64U || (ins->k % 64U) != 0U ||
            ins->tile_bytes == 0U ||
            (ins->w_off & 15ULL) != 0ULL || (ins->tile_bytes & 15U) != 0U) {
            free(ivs);
            return -1;
        }
        const uint64_t bytes = (uint64_t)(ins->n / AVK_TILE_ROWS) * (uint64_t)ins->tile_bytes;
        if (ins->w_off > tiles_bytes || bytes > tiles_bytes - ins->w_off) {
            free(ivs);
            return -1;
        }
        if (bytes > max_chunk) {
            free(ivs);
            return -1;
        }
        ivs[n_iv].start = ins->w_off;
        ivs[n_iv].end   = ins->w_off + bytes;
        n_iv++;
    }

    if (n_iv == 0U) {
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

    uint32_t nc = 0U;
    uint64_t c_start = ivs[0].start;
    uint64_t c_end   = ivs[0].end;
    for (uint32_t i = 1U; i < n_iv; ++i) {
        const uint64_t new_end = (ivs[i].end > c_end) ? ivs[i].end : c_end;
        if (new_end - c_start <= max_chunk) {
            c_end = new_end;
        } else {
            if (nc + 1U >= AVK_MAX_W_CHUNKS) {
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

    ctx->total_w_bytes = 0ULL;
    for (uint32_t c = 0; c < nc; ++c) {
        avk_chunk_t *ch = &ctx->w_chunks[c];
        const int keep_mapped = (hex2_fd < 0) ? 1 : 1;
        if (create_vk_buf(ctx, &ch->buf, ch->seg_bytes, 0, keep_mapped) != 0) return -1;
        if (hex2_fd >= 0 && ch->seg_bytes > 0ULL) {
            if (ch->seg_off > UINT64_MAX - tiles_file_off ||
                avk_pread_all(hex2_fd, ch->buf.mapped, (size_t)ch->seg_bytes, tiles_file_off + ch->seg_off) != 0) {
                return -1;
            }
            flush_buf(ctx, &ch->buf);
            ctx->fn.UnmapMemory(ctx->device, ch->buf.mem);
            ch->buf.mapped = NULL;
        }
        ctx->total_w_bytes += ch->seg_bytes;
    }

    for (uint32_t i = 0; i < ctx->n_insts; ++i) {
        const avk_vm_inst_t *ins = &ctx->insts[i];
        if (ins->op != AVK_OP_MATMUL) continue;
        const uint64_t bytes = (uint64_t)(ins->n / AVK_TILE_ROWS) * (uint64_t)ins->tile_bytes;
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
        if (!found) return -1;
    }
    return 0;
}

/* The IR numbers recurrent states densely, whereas attention uses physical
 * layer IDs. Bind each recurrent op to its own gap in the existing KV layout. */
static int setup_kv_chunks(avk_ctx_t *ctx, const uint8_t *attention, const uint32_t *dn_pc) {
    const uint32_t n_layers = ctx->hdr.n_layers ? ctx->hdr.n_layers : 1U;
    if (n_layers > AVK_MAX_LAYERS) return -1;
    const uint32_t hd   = ctx->hdr.head_dim;
    const uint32_t n_kv = ctx->hdr.n_kv_heads;

    uint64_t max_chunk = ctx->ext_cfg.max_chunk_mib
                       ? ((uint64_t)ctx->ext_cfg.max_chunk_mib << 20)
                       : AVK_DEFAULT_CHUNK;
    const uint64_t hw_lim = (uint64_t)ctx->props.limits.maxStorageBufferRange;
    if (hw_lim > 0ULL && max_chunk > hw_lim) {
        max_chunk = hw_lim & ~((1ULL << 20) - 1ULL);
    }

    uint32_t cur_chunk = 0U;
    uint64_t cur_off   = 0ULL;
    ctx->total_kv_bytes = 0ULL;
    const avk_delta_push_t *dn = &ctx->dn;
    uint32_t state_idx = 0U;

    for (uint32_t l = 0; l < n_layers; ++l) {
        uint64_t layer_bytes;
        if (dn->hv && !attention[l]) {
            if (!dn_pc[state_idx]) return -1;
            ctx->insts[dn_pc[state_idx++] - 1U].layer = (uint16_t)l;
            layer_bytes = ((dn->taps - 1U) * dn->conv_dim + dn->hv * dn->dh * dn->dh) * 4ULL;
        } else {
            const uint32_t kt = l < ctx->ext_cfg.n_kv_types ? ctx->ext_cfg.layer_kv_types[l] : ctx->kv_type;
            if (kt > AVK_KV_FP16) return -1;
            const uint32_t kh_u32 = kt == AVK_KV_FP16 ? hd >> 1 : (hd >> 5) * (kt == AVK_KV_Q4_0 ? 5U : 9U);
            const uint64_t stride_u32 = (uint64_t)n_kv * kh_u32;
            if (stride_u32 > UINT32_MAX) return -1;
            ctx->layer_kv_type[l] = kt;
            ctx->layer_kv_stride_u32[l] = (uint32_t)stride_u32;
            const uint32_t sw = ctx->ext_cfg.sliding_window[l];
            uint32_t rows = ctx->max_seq;
            if (sw > 0U) {
                const uint64_t ring_rows64 = (uint64_t)sw + (uint64_t)AVK_MAX_TOKENS - 1ULL;
                if (ring_rows64 > (uint64_t)UINT32_MAX) return -1;
                rows = (ring_rows64 < (uint64_t)ctx->max_seq) ? (uint32_t)ring_rows64 : ctx->max_seq;
            }
            ctx->layer_kv_rows[l] = rows;
            const uint64_t plane_u32 = (uint64_t)rows * stride_u32;
            if (plane_u32 > max_chunk / 8ULL) return -1;
            layer_bytes = plane_u32 * 8ULL;
        }
        layer_bytes = align_up_u64(layer_bytes, 256ULL);
        if (layer_bytes > max_chunk) return -1;
        if (cur_off > 0ULL && cur_off + layer_bytes > max_chunk) {
            ctx->kv_chunks[cur_chunk].seg_bytes = cur_off;
            cur_chunk++;
            if (cur_chunk >= AVK_MAX_KV_CHUNKS) return -1;
            cur_off = 0ULL;
        }
        ctx->layer_kv_chunk[l]   = cur_chunk;
        ctx->layer_kv_off_u32[l] = (uint32_t)(cur_off >> 2);
        cur_off += layer_bytes;
        ctx->total_kv_bytes += layer_bytes;
    }
    for (uint32_t i = state_idx; i < n_layers; ++i) {
        if (dn_pc[i]) return -1;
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

/* ---------------------------------------------------------------- exported Blood FFI surface */

uint64_t avk_gmem_spv_bytes(void) {
    return (uint64_t)(spv_gmem_tri_size + spv_gmem_local_read_size);
}

int32_t avk_probe(uint8_t *out_name, uint64_t name_cap,
                  uint64_t *out_u64, uint32_t *out_u32) {
    if (!out_u64 || !out_u32) return -1;

    hex2_vk_fn_t fn;
    if (load_vk_loader(&fn) != 0) return -2;

    VkApplicationInfo app = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "hexnpu_gpu_probe",
        .applicationVersion = 1,
        .pEngineName        = "hexengine",
        .engineVersion      = 4,
        .apiVersion         = VK_MAKE_API_VERSION(0, 1, 3, 0),
    };
    VkInstanceCreateInfo ici = {
        .sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    if (fn.CreateInstance(&ici, NULL, &inst) != VK_SUCCESS) {
        unload_vk_loader(fn.dl);
        return -3;
    }
    if (load_instance_fns(&fn, inst) != 0) {
        if (fn.DestroyInstance) fn.DestroyInstance(inst, NULL);
        unload_vk_loader(fn.dl);
        return -4;
    }

    VkPhysicalDevice phys = pick_gpu_device(&fn, inst);
    if (!phys) {
        fn.DestroyInstance(inst, NULL);
        unload_vk_loader(fn.dl);
        return -5;
    }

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
    fn.GetPhysicalDeviceProperties2(phys, &props2);

    VkPhysicalDeviceMemoryProperties mp = {0};
    fn.GetPhysicalDeviceMemoryProperties(phys, &mp);

    const int has_dp4a = check_dp4a_extension(&fn, phys);
    const int reported = (dp_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE) ? 1 : 0;

    size_t nlen = strlen(props2.properties.deviceName);
    if (out_name && name_cap > 0ULL) {
        size_t copy_n = nlen;
        if ((uint64_t)copy_n >= name_cap) copy_n = (size_t)(name_cap - 1ULL);
        memcpy(out_name, props2.properties.deviceName, copy_n);
        out_name[copy_n] = '\0';
        nlen = copy_n;
    }

    out_u64[0] = largest_device_local_heap(&mp);

    out_u32[0] = props2.properties.apiVersion;
    out_u32[1] = props2.properties.driverVersion;
    out_u32[2] = sg_props.subgroupSize;
    out_u32[3] = props2.properties.limits.maxStorageBufferRange;
    out_u32[4] = (uint32_t)has_dp4a;
    out_u32[5] = (uint32_t)reported;
    out_u32[6] = (uint32_t)props2.properties.deviceType;
    out_u32[7] = (uint32_t)nlen;

    fn.DestroyInstance(inst, NULL);
    unload_vk_loader(fn.dl);
    return 0;
}

void avk_destroy(uint64_t handle) {
    avk_ctx_t *ctx = (avk_ctx_t *)(uintptr_t)handle;
    if (!ctx) return;
    if (ctx->device) {
        if (ctx->fn.DeviceWaitIdle) ctx->fn.DeviceWaitIdle(ctx->device);
        if (ctx->qpool && ctx->fn.DestroyQueryPool) ctx->fn.DestroyQueryPool(ctx->device, ctx->qpool, NULL);
        if (ctx->fence && ctx->fn.DestroyFence) ctx->fn.DestroyFence(ctx->device, ctx->fence, NULL);
        if (ctx->cmd_pool && ctx->fn.DestroyCommandPool) ctx->fn.DestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        for (int i = 0; i < PIPE_COUNT; ++i) {
            if (ctx->pipes[i] && ctx->fn.DestroyPipeline) ctx->fn.DestroyPipeline(ctx->device, ctx->pipes[i], NULL);
        }
        if (ctx->desc_pool && ctx->fn.DestroyDescriptorPool) ctx->fn.DestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        if (ctx->pipe_layout && ctx->fn.DestroyPipelineLayout) ctx->fn.DestroyPipelineLayout(ctx->device, ctx->pipe_layout, NULL);
        if (ctx->dsl_chunk && ctx->fn.DestroyDescriptorSetLayout) ctx->fn.DestroyDescriptorSetLayout(ctx->device, ctx->dsl_chunk, NULL);
        if (ctx->dsl_common && ctx->fn.DestroyDescriptorSetLayout) ctx->fn.DestroyDescriptorSetLayout(ctx->device, ctx->dsl_common, NULL);
        for (uint32_t c = 0; c < ctx->n_w_chunks; ++c) destroy_vk_buf(ctx, &ctx->w_chunks[c].buf);
        for (uint32_t c = 0; c < ctx->n_kv_chunks; ++c) destroy_vk_buf(ctx, &ctx->kv_chunks[c].buf);
        destroy_vk_buf(ctx, &ctx->gate_buf);
        destroy_vk_buf(ctx, &ctx->asum16_buf);
        destroy_vk_buf(ctx, &ctx->as_buf);
        destroy_vk_buf(ctx, &ctx->aq_buf);
        destroy_vk_buf(ctx, &ctx->slots_buf);
        destroy_vk_buf(ctx, &ctx->sram_buf);
        if (ctx->fn.DestroyDevice) ctx->fn.DestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance && ctx->fn.DestroyInstance) ctx->fn.DestroyInstance(ctx->instance, NULL);
    if (ctx->fn.dl) unload_vk_loader(ctx->fn.dl);
    free(ctx->inst_w_off_u32);
    free(ctx->inst_chunk);
    free(ctx->insts);
    free(ctx);
}

uint64_t avk_create(const uint8_t *hdr_bytes, uint64_t hdr_len,
                    const uint8_t *inst_bytes, uint32_t n_insts,
                    const uint8_t *sram_bytes, uint64_t sram_len,
                    int32_t hex2_fd, uint64_t tiles_file_off, uint64_t tiles_bytes,
                    uint32_t max_seq, uint32_t kv_type,
                    const uint32_t *sliding_window, uint32_t n_sw,
                    float post_norm_eps,
                    const uint8_t *attn_gated, uint32_t n_gated,
                    const uint8_t *layer_kv_types, uint32_t n_kv_types,
                    uint32_t max_chunk_mib,
                    float attn_logit_softcap, uint32_t sram_rope_freq_swa_off) {
    if (!hdr_bytes || hdr_len < sizeof(avk_header_t) || !inst_bytes || n_insts == 0U) return 0ULL;

    avk_header_t hdr;
    memcpy(&hdr, hdr_bytes, sizeof(hdr));
    if (hdr.dim == 0U) return 0ULL;
    if (sram_rope_freq_swa_off != 0U) {
        const uint32_t rope_dim = hdr.rope_dim ? hdr.rope_dim : hdr.head_dim;
        if ((sram_rope_freq_swa_off & 3U) != 0U || sram_rope_freq_swa_off >= sram_len ||
            (uint64_t)rope_dim * 2U > sram_len - sram_rope_freq_swa_off) return 0ULL;
    }
    if (hdr.n_layers > AVK_MAX_LAYERS || kv_type > AVK_KV_FP16) return 0ULL;
    if (hdr.head_dim != 64U && hdr.head_dim != 128U && hdr.head_dim != 256U) return 0ULL;
    if (hdr.n_heads == 0U || hdr.n_kv_heads == 0U || (hdr.n_heads % hdr.n_kv_heads) != 0U) return 0ULL;

    avk_ctx_t *ctx = (avk_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return 0ULL;
    ctx->hdr     = hdr;
    ctx->n_insts = n_insts;
    ctx->max_seq = max_seq ? max_seq : (hdr.max_seq ? hdr.max_seq : 1024U);
    ctx->kv_type = kv_type;
    ctx->ext_cfg.post_norm_eps = post_norm_eps;
    ctx->ext_cfg.attn_logit_softcap = attn_logit_softcap;
    ctx->ext_cfg.sram_rope_freq_swa_off = sram_rope_freq_swa_off;
    ctx->ext_cfg.max_chunk_mib = max_chunk_mib;
    if (sliding_window && n_sw > 0U) {
        uint32_t lim = n_sw < AVK_MAX_LAYERS ? n_sw : AVK_MAX_LAYERS;
        memcpy(ctx->ext_cfg.sliding_window, sliding_window, (size_t)lim * sizeof(uint32_t));
    }
    if (attn_gated && n_gated > 0U) {
        uint32_t lim = n_gated < AVK_MAX_LAYERS ? n_gated : AVK_MAX_LAYERS;
        memcpy(ctx->ext_cfg.attn_gated, attn_gated, (size_t)lim);
    }
    if (layer_kv_types && n_kv_types > 0U) {
        ctx->ext_cfg.n_kv_types = n_kv_types < AVK_MAX_LAYERS ? n_kv_types : AVK_MAX_LAYERS;
        memcpy(ctx->ext_cfg.layer_kv_types, layer_kv_types, ctx->ext_cfg.n_kv_types);
    }

    ctx->insts          = (avk_vm_inst_t *)malloc((size_t)n_insts * sizeof(avk_vm_inst_t));
    ctx->inst_chunk     = (uint32_t *)calloc(n_insts, sizeof(uint32_t));
    ctx->inst_w_off_u32 = (uint32_t *)calloc(n_insts, sizeof(uint32_t));
    if (!ctx->insts || !ctx->inst_chunk || !ctx->inst_w_off_u32) goto fail;
    memcpy(ctx->insts, inst_bytes, (size_t)n_insts * sizeof(avk_vm_inst_t));

    if (load_vk_loader(&ctx->fn) != 0) goto fail;

    VkApplicationInfo app = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "hexnpu_gpu",
        .applicationVersion = 1,
        .pEngineName        = "hexengine",
        .engineVersion      = 4,
        .apiVersion         = VK_MAKE_API_VERSION(0, 1, 3, 0),
    };
    VkInstanceCreateInfo ici = {
        .sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (ctx->fn.CreateInstance(&ici, NULL, &ctx->instance) != VK_SUCCESS) goto fail;
    if (load_instance_fns(&ctx->fn, ctx->instance) != 0) goto fail;

    ctx->phys = pick_gpu_device(&ctx->fn, ctx->instance);
    if (!ctx->phys) goto fail;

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
    ctx->props               = props2.properties;
    ctx->subgroup_size       = sg_props.subgroupSize;
    ctx->dp4a_reported_accel = (dp_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE) ? 1 : 0;
    if (ctx->subgroup_size < 64U) goto fail;

    ctx->fn.GetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->mem_props);
    ctx->uma_heap_bytes = largest_device_local_heap(&ctx->mem_props);

    VkPhysicalDeviceShaderIntegerDotProductFeatures dp_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
    };
    VkPhysicalDeviceFeatures2 feat2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &dp_feat,
    };
    ctx->fn.GetPhysicalDeviceFeatures2(ctx->phys, &feat2);
    const int has_dp4a_ext = check_dp4a_extension(&ctx->fn, ctx->phys);

    uint32_t nqf = 0;
    ctx->fn.GetPhysicalDeviceQueueFamilyProperties(ctx->phys, &nqf, NULL);
    if (nqf == 0U) goto fail;
    VkQueueFamilyProperties qfams[16];
    if (nqf > 16U) nqf = 16U;
    ctx->fn.GetPhysicalDeviceQueueFamilyProperties(ctx->phys, &nqf, qfams);
    int found_qf = -1;
    for (uint32_t i = 0; i < nqf; ++i) {
        if ((qfams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0U) {
            found_qf = (int)i;
            ctx->ts_valid_bits  = qfams[i].timestampValidBits;
            ctx->has_timestamps = (qfams[i].timestampValidBits > 0U && ctx->props.limits.timestampPeriod > 0.0f) ? 1 : 0;
            break;
        }
    }
    if (found_qf < 0) goto fail;
    ctx->qfam = (uint32_t)found_qf;

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->qfam,
        .queueCount       = 1,
        .pQueuePriorities = &qprio,
    };
    /* Unconditionally enable dp4acc despite Mesa Turnip reporting *Accelerated = VK_FALSE. */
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
    ctx->dp4a_ext_enabled = has_dp4a_ext ? 1 : 0;
    if (load_device_fns(&ctx->fn, ctx->device) != 0) goto fail;
    ctx->fn.GetDeviceQueue(ctx->device, ctx->qfam, 0, &ctx->queue);

    const uint32_t q_dim  = hdr.n_heads * hdr.head_dim;
    const uint32_t kv_dim = hdr.n_kv_heads * hdr.head_dim;
    uint32_t max_k = hdr.max_k;
    uint32_t max_out = umax32(q_dim, hdr.dim);
    uint32_t max_n = umax32(umax32(hdr.dim, hdr.ffn_dim), umax32(q_dim, kv_dim));
    uint8_t attention[AVK_MAX_LAYERS] = {0};
    uint32_t dn_pc[AVK_MAX_LAYERS] = {0}; /* pc + 1, zero means unused */
    avk_delta_push_t *dn = &ctx->dn;
    for (uint32_t i = 0; i < n_insts; ++i) {
        const avk_vm_inst_t *ins = &ctx->insts[i];
        if (ins->op == AVK_OP_MATMUL) {
            max_k = umax32(max_k, ins->k);
            max_n = umax32(max_n, ins->n);
        } else if (ins->op == AVK_OP_ATTENTION) {
            if (ins->layer >= AVK_MAX_LAYERS) goto fail;
            attention[ins->layer] = 1U;
        } else if (ins->op == AVK_OP_SWIGLU && AVK_SWIGLU_MODE(ins->flags) == AVK_SWIGLU_SIGMOID_MUL) {
            max_out = umax32(max_out, ins->n);
            max_n = umax32(max_n, ins->n);
        } else if (ins->op == AVK_OP_DELTANET) {
            const uint32_t hv = ins->fmt >> 8, hk = ins->fmt & 255U;
            if (!hv || !hk || hv % hk || ins->n % hv || ins->k < 2U || ins->k > 8U ||
                ins->layer >= hdr.n_layers || dn_pc[ins->layer] || (ins->flags & ~AVK_SC_NO_WRITE)) goto fail;
            const uint32_t dh = ins->n / hv;
            if (!dh || dh > 256U || dh % 32U ||
                (dn->hv && (hv != dn->hv || hk != dn->hk || dh != dn->dh || ins->k != dn->taps))) goto fail;
            dn->hv = hv;
            dn->hk = hk;
            dn->dh = dh;
            dn->taps = ins->k;
            dn->conv_dim = (2U * hk + hv) * dh;
            dn->ba_stride = (2U * hv + 31U) & ~31U;
            if (dn->conv_dim > 65536U || !sram_bytes || ((ins->aux0 | ins->aux1) & 15U) ||
                ins->aux0 + 4ULL * ins->k * dn->conv_dim > sram_len ||
                ins->aux1 + 4ULL * (dn->ba_stride + dh) > sram_len) goto fail;
            /* XNORM stores packed values followed by (beta, decay) pairs. */
            max_n = umax32(max_n, umax32(dn->conv_dim, ins->n + 2U * hv));
            dn_pc[ins->layer] = i + 1U;
            if (!(ins->flags & AVK_SC_NO_WRITE)) ctx->dn_writes = 1;
        }
    }
    if (max_k == 0U) max_k = umax32(hdr.dim, hdr.ffn_dim);
    ctx->act_stride = (uint32_t)align_up_u64(max_k, 64ULL);

    ctx->slot_width[AVK_SLOT_X]     = hdr.dim;
    ctx->slot_width[AVK_SLOT_XNORM] = umax32(hdr.dim, umax32(hdr.ffn_dim, max_n));
    ctx->slot_width[AVK_SLOT_Q]     = umax32(q_dim, umax32(hdr.ffn_dim, max_n));
    ctx->slot_width[AVK_SLOT_K]     = umax32(kv_dim, umax32(hdr.ffn_dim, max_n));
    ctx->slot_width[AVK_SLOT_V]     = umax32(kv_dim, max_n);
    ctx->slot_width[AVK_SLOT_OUT]   = max_out;

    uint64_t cur_f32 = 0ULL;
    for (uint32_t s = 0; s < AVK_N_SLOTS; ++s) {
        ctx->slot_off[s] = (uint32_t)cur_f32;
        const uint64_t n_f32 = (uint64_t)AVK_MAX_TOKENS * ctx->slot_width[s];
        cur_f32 += align_up_u64(n_f32, 64ULL);
    }
    if ((cur_f32 + 128ULL) * 4ULL > ctx->props.limits.maxStorageBufferRange) goto fail;

    ctx->seq_off_u32 = (uint32_t)cur_f32;
    cur_f32 += 128U; /* 64 KV bases followed by 64 local positions */

    const VkDeviceSize sram_alloc = (sram_len > 0ULL) ? (VkDeviceSize)sram_len : 256ULL;
    if (create_vk_buf(ctx, &ctx->sram_buf, sram_alloc, 0, 1) != 0) goto fail;
    if (sram_bytes && sram_len > 0ULL) {
        memcpy(ctx->sram_buf.mapped, sram_bytes, (size_t)sram_len);
        flush_buf(ctx, &ctx->sram_buf);
    }
    ctx->fn.UnmapMemory(ctx->device, ctx->sram_buf.mem);
    ctx->sram_buf.mapped = NULL;

    if (create_vk_buf(ctx, &ctx->slots_buf,  (VkDeviceSize)cur_f32 * 4ULL, 1, 1) != 0) goto fail;
    if (create_vk_buf(ctx, &ctx->aq_buf,     (VkDeviceSize)AVK_MAX_TOKENS * ctx->act_stride, 0, 0) != 0) goto fail;
    if (create_vk_buf(ctx, &ctx->as_buf,     (VkDeviceSize)AVK_MAX_TOKENS * (ctx->act_stride >> 5) * 8ULL, 0, 0) != 0) goto fail;
    if (create_vk_buf(ctx, &ctx->asum16_buf, (VkDeviceSize)AVK_MAX_TOKENS * (ctx->act_stride >> 5) * 16ULL, 0, 0) != 0) goto fail;

    ctx->gate_cap_floats = AVK_MAX_TOKENS * umax32(q_dim, 64U);
    if (create_vk_buf(ctx, &ctx->gate_buf, (VkDeviceSize)ctx->gate_cap_floats * 4ULL, 1, 1) != 0) goto fail;

    if (setup_weight_chunks(ctx, hex2_fd, tiles_file_off, tiles_bytes) != 0) goto fail;
    if (setup_kv_chunks(ctx, attention, dn_pc) != 0) goto fail;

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

    if (create_compute_pipe(ctx, spv_rmsnorm,         spv_rmsnorm_size,         &ctx->pipes[PIPE_RMSNORM])     != 0) goto fail;
    if (create_compute_pipe(ctx, spv_quant_act_q8,    spv_quant_act_q8_size,    &ctx->pipes[PIPE_QUANT_Q8])    != 0) goto fail;
    if (create_compute_pipe(ctx, spv_attn_prep,       spv_attn_prep_size,       &ctx->pipes[PIPE_ATTN_PREP])   != 0) goto fail;
    if (create_compute_pipe(ctx, spv_attention,       spv_attention_size,       &ctx->pipes[PIPE_ATTENTION])   != 0) goto fail;
    if (create_compute_pipe(ctx, spv_swiglu,          spv_swiglu_size,          &ctx->pipes[PIPE_SWIGLU])      != 0) goto fail;
    if (dn->hv) {
        dn->q_off = ctx->slot_off[AVK_SLOT_Q];
        dn->k_off = ctx->slot_off[AVK_SLOT_K];
        dn->v_off = ctx->slot_off[AVK_SLOT_V];
        dn->dst_off = ctx->slot_off[AVK_SLOT_XNORM];
        dn->eps = hdr.rms_eps;
        if (create_compute_pipe(ctx, spv_deltanet_prep, spv_deltanet_prep_size, &ctx->pipes[PIPE_DN_PREP]) != 0 ||
            create_compute_pipe(ctx, spv_deltanet_update, spv_deltanet_update_size, &ctx->pipes[PIPE_DN_UPDATE]) != 0 ||
            create_compute_pipe(ctx, spv_deltanet_norm, spv_deltanet_norm_size, &ctx->pipes[PIPE_DN_NORM]) != 0) goto fail;
    }
    if (create_compute_pipe(ctx, spv_matmul_q4_0_m1,  spv_matmul_q4_0_m1_size,  &ctx->pipes[PIPE_MM_Q4_0_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_0_m8,  spv_matmul_q4_0_m8_size,  &ctx->pipes[PIPE_MM_Q4_0_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_0_m32, spv_matmul_q4_0_m32_size, &ctx->pipes[PIPE_MM_Q4_0_M32]) != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_1_m1,  spv_matmul_q4_1_m1_size,  &ctx->pipes[PIPE_MM_Q4_1_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_1_m8,  spv_matmul_q4_1_m8_size,  &ctx->pipes[PIPE_MM_Q4_1_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_1_m32, spv_matmul_q4_1_m32_size, &ctx->pipes[PIPE_MM_Q4_1_M32]) != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_k_m1,  spv_matmul_q4_k_m1_size,  &ctx->pipes[PIPE_MM_Q4_K_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_k_m8,  spv_matmul_q4_k_m8_size,  &ctx->pipes[PIPE_MM_Q4_K_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q4_k_m32, spv_matmul_q4_k_m32_size, &ctx->pipes[PIPE_MM_Q4_K_M32]) != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q6_k_m1,  spv_matmul_q6_k_m1_size,  &ctx->pipes[PIPE_MM_Q6_K_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q6_k_m8,  spv_matmul_q6_k_m8_size,  &ctx->pipes[PIPE_MM_Q6_K_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q6_k_m32, spv_matmul_q6_k_m32_size, &ctx->pipes[PIPE_MM_Q6_K_M32]) != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q8_0_m1,  spv_matmul_q8_0_m1_size,  &ctx->pipes[PIPE_MM_Q8_0_M1])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q8_0_m8,  spv_matmul_q8_0_m8_size,  &ctx->pipes[PIPE_MM_Q8_0_M8])  != 0) goto fail;
    if (create_compute_pipe(ctx, spv_matmul_q8_0_m32, spv_matmul_q8_0_m32_size, &ctx->pipes[PIPE_MM_Q8_0_M32]) != 0) goto fail;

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

    return (uint64_t)(uintptr_t)ctx;

fail:
    avk_destroy((uint64_t)(uintptr_t)ctx);
    return 0ULL;
}

int32_t avk_upload_weight_chunk(uint64_t handle, uint32_t chunk_idx, uint64_t dst_off,
                                const uint8_t *src, uint64_t len) {
    avk_ctx_t *ctx = (avk_ctx_t *)(uintptr_t)handle;
    if (!ctx || !src || chunk_idx >= ctx->n_w_chunks) return -1;
    avk_chunk_t *ch = &ctx->w_chunks[chunk_idx];
    if (dst_off > ch->buf.size || len > ch->buf.size - dst_off) return -2;
    if (!ch->buf.mapped) {
        if (ctx->fn.MapMemory(ctx->device, ch->buf.mem, 0, ch->buf.size, 0, &ch->buf.mapped) != VK_SUCCESS) {
            return -3;
        }
    }
    if (len > 0ULL) {
        memcpy((uint8_t *)ch->buf.mapped + dst_off, src, (size_t)len);
        flush_buf(ctx, &ch->buf);
    }
    return 0;
}

int32_t avk_finalize_weights(uint64_t handle) {
    avk_ctx_t *ctx = (avk_ctx_t *)(uintptr_t)handle;
    if (!ctx) return -1;
    for (uint32_t c = 0; c < ctx->n_w_chunks; ++c) {
        if (ctx->w_chunks[c].buf.mapped) {
            flush_buf(ctx, &ctx->w_chunks[c].buf);
            ctx->fn.UnmapMemory(ctx->device, ctx->w_chunks[c].buf.mem);
            ctx->w_chunks[c].buf.mapped = NULL;
        }
    }
    return 0;
}

int32_t avk_set_attn_gate(uint64_t handle, const float *gate, uint32_t n_floats) {
    avk_ctx_t *ctx = (avk_ctx_t *)(uintptr_t)handle;
    if (!ctx || !gate || n_floats > ctx->gate_cap_floats) return -1;
    memcpy(ctx->gate_buf.mapped, gate, (size_t)n_floats * sizeof(float));
    flush_buf(ctx, &ctx->gate_buf);
    return 0;
}

int32_t avk_write_slot(uint64_t handle, uint32_t slot, const float *src, uint32_t n_floats) {
    avk_ctx_t *ctx = (avk_ctx_t *)(uintptr_t)handle;
    if (!ctx || !src || slot >= AVK_N_SLOTS) return -1;
    if (n_floats > AVK_MAX_TOKENS * ctx->slot_width[slot]) return -1;
    float *slots_ptr = (float *)ctx->slots_buf.mapped;
    memcpy(slots_ptr + ctx->slot_off[slot], src, (size_t)n_floats * sizeof(float));
    flush_buf(ctx, &ctx->slots_buf);
    return 0;
}

int32_t avk_read_slot(uint64_t handle, uint32_t slot, float *dst, uint32_t n_floats) {
    avk_ctx_t *ctx = (avk_ctx_t *)(uintptr_t)handle;
    if (!ctx || !dst || slot >= AVK_N_SLOTS) return -1;
    if (n_floats > AVK_MAX_TOKENS * ctx->slot_width[slot]) return -1;
    invalidate_buf(ctx, &ctx->slots_buf);
    const float *slots_ptr = (const float *)ctx->slots_buf.mapped;
    memcpy(dst, slots_ptr + ctx->slot_off[slot], (size_t)n_floats * sizeof(float));
    return 0;
}

void avk_reset_kv(uint64_t handle) {
    avk_ctx_t *ctx = (avk_ctx_t *)(uintptr_t)handle;
    if (ctx) ctx->dn_next_pos = 0U; /* A position-zero dispatch starts with zero history and state. */
}

uint64_t avk_last_gpu_ns(uint64_t handle) {
    const avk_ctx_t *ctx = (const avk_ctx_t *)(uintptr_t)handle;
    return ctx ? ctx->last_gpu_ns : 0ULL;
}

int32_t avk_get_info(uint64_t handle, uint8_t *out_name, uint64_t name_cap,
                     uint64_t *out_u64, uint32_t *out_u32) {
    const avk_ctx_t *ctx = (const avk_ctx_t *)(uintptr_t)handle;
    if (!ctx || !out_u64 || !out_u32) return -1;

    size_t nlen = strlen(ctx->props.deviceName);
    if (out_name && name_cap > 0ULL) {
        size_t copy_n = nlen;
        if ((uint64_t)copy_n >= name_cap) copy_n = (size_t)(name_cap - 1ULL);
        memcpy(out_name, ctx->props.deviceName, copy_n);
        out_name[copy_n] = '\0';
        nlen = copy_n;
    }

    out_u64[0] = ctx->uma_heap_bytes;
    out_u64[1] = ctx->total_w_bytes;
    out_u64[2] = ctx->total_kv_bytes;
    out_u64[3] = ctx->last_gpu_ns;

    out_u32[0] = ctx->props.apiVersion;
    out_u32[1] = ctx->props.driverVersion;
    out_u32[2] = ctx->subgroup_size;
    out_u32[3] = ctx->props.limits.maxStorageBufferRange;
    out_u32[4] = ctx->n_w_chunks;
    out_u32[5] = ctx->n_kv_chunks;
    out_u32[6] = (uint32_t)ctx->dp4a_ext_enabled;
    out_u32[7] = (uint32_t)ctx->dp4a_reported_accel;
    out_u32[8] = (uint32_t)nlen;
    return 0;
}

/* ---------------------------------------------------------------- step executor */

#define RES_BIT_SLOT(s) (1U << (s))
#define RES_BIT_ACTQ    (1U << 8)
#define RES_BIT_KV      (1U << 9)

static void emit_compute_barrier(avk_ctx_t *ctx) {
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
        case AVK_W4G32_Q4_0: return PIPE_MM_Q4_0_M1 + mode;
        case AVK_W4G32_Q4_1: return PIPE_MM_Q4_1_M1 + mode;
        case AVK_W4G32_Q4_K: return PIPE_MM_Q4_K_M1 + mode;
        case AVK_W6G16_Q6_K: return PIPE_MM_Q6_K_M1 + mode;
        case AVK_W8G32_Q8_0: return PIPE_MM_Q8_0_M1 + mode;
        default: return -1;
    }
}

static int32_t avk_step_core(avk_ctx_t *ctx, const float *x_in, float *x_out, uint32_t pos,
                             const uint32_t *seq_base, const uint32_t *seq_pos, uint32_t m_tokens) {
    avk_delta_push_t *dn = &ctx->dn;
    if (dn->hv) {
        if (seq_base || (pos && pos != ctx->dn_next_pos) ||
            pos > ctx->max_seq || m_tokens > ctx->max_seq - pos) return -5;
        dn->M = m_tokens;
    }
    const uint32_t dim = ctx->hdr.dim;
    const size_t io_bytes = (size_t)m_tokens * dim * sizeof(float);

    float *slots_ptr = (float *)ctx->slots_buf.mapped;
    memcpy(slots_ptr + ctx->slot_off[AVK_SLOT_X], x_in, io_bytes);
    const uint32_t seq_off = seq_base ? ctx->seq_off_u32 : 0U;
    if (seq_base) {
        uint32_t *table = (uint32_t *)ctx->slots_buf.mapped + seq_off;
        memcpy(table, seq_base, m_tokens * sizeof(uint32_t));
        memcpy(table + 64U, seq_pos, m_tokens * sizeof(uint32_t));
    }
    flush_buf(ctx, &ctx->slots_buf);

    AVK_CHECK(ctx->fn.ResetCommandBuffer(ctx->cmd, 0));
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    AVK_CHECK(ctx->fn.BeginCommandBuffer(ctx->cmd, &cbbi));

    if (ctx->has_timestamps) {
        ctx->fn.CmdResetQueryPool(ctx->cmd, ctx->qpool, 0, 2);
        ctx->fn.CmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->qpool, 0);
    }

    ctx->fn.CmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ctx->pipe_layout, 0, 1, &ctx->ds_common, 0, NULL);

    VkDescriptorSet cur_ds1  = VK_NULL_HANDLE;
    VkPipeline      cur_pipe = VK_NULL_HANDLE;
    uint32_t dirty_w = 0U;
    uint32_t dirty_r = 0U;

    int      quant_valid  = 0;
    uint32_t quant_slot   = 0U;
    uint32_t quant_k      = 0U;
    uint32_t quant_koff   = 0U;
    uint32_t quant_stride = 0U;
    uint32_t slot_w[AVK_N_SLOTS] = {0};
    slot_w[AVK_SLOT_X] = dim;

    const uint32_t bm       = (m_tokens >= 17U) ? 32U : (m_tokens > 1U) ? 8U : 1U;
    const uint32_t gy_mm    = (m_tokens + bm - 1U) / bm;
    const uint32_t m_stride = (m_tokens == 1U) ? 1U : ((m_tokens + 3U) & ~3U);

    for (uint32_t pc = 0; pc < ctx->n_insts; ++pc) {
        const avk_vm_inst_t *ins = &ctx->insts[pc];
        if (ins->op == AVK_OP_HALT) break;
        if (ins->op == AVK_OP_CPU_EXPORT || ins->op == AVK_OP_CPU_ADD) continue;

        if (ins->op == AVK_OP_RMSNORM) {
            const uint32_t inplace  = (ins->flags & AVK_NORM_INPLACE) ? 1U : 0U;
            const uint32_t add_x    = (ins->flags & AVK_NORM_ADD_TO_X) ? 1U : 0U;
            const uint32_t post_eps = (ins->flags & AVK_NORM_POST_EPS) ? 1U : 0U;
            const uint32_t src_s    = AVK_NORM_SRC(ins->flags);
            if (src_s >= AVK_N_SLOTS) return -2;
            const uint32_t dst_s    = (add_x || inplace) ? AVK_SLOT_X : AVK_SLOT_XNORM;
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
            const uint32_t sh_flags = (ins->flags & (AVK_NORM_INPLACE | AVK_NORM_LAYERNORM))
                                    | (add_x ? 8U : 0U);
            struct {
                uint32_t M, K, src_off, dst_off, gamma_off, beta_off, flags;
                float    eps;
                uint32_t res_off;
            } p = {
                m_tokens, k_w,
                ctx->slot_off[src_s], ctx->slot_off[dst_s],
                ins->aux0 >> 2, ins->aux1 >> 2, sh_flags,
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

        } else if (ins->op == AVK_OP_MATMUL) {
            const uint32_t src_s = AVK_MM_SRC(ins->flags);
            const uint32_t dst_s = AVK_MM_DST(ins->flags);
            if (src_s >= AVK_N_SLOTS || dst_s >= AVK_N_SLOTS) return -2;
            const uint32_t k_off = ins->aux1;
            const uint32_t K     = ins->k;
            const uint32_t N     = ins->n;
            const int pid = matmul_pipe_id(ins->fmt, m_tokens);
            if (pid < 0) return -3;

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

            const uint32_t mm_rmask = RES_BIT_ACTQ | ((ins->flags & AVK_MM_ADD_TO_DST) ? RES_BIT_SLOT(dst_s) : 0U);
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
            ctx->fn.CmdDispatch(ctx->cmd, N / AVK_TILE_ROWS, gy_mm, 1);
            dirty_r |= mm_rmask;
            dirty_w |= mm_wmask;
            slot_w[dst_s] = N;
            if (quant_valid && quant_slot == dst_s) quant_valid = 0;

        } else if (ins->op == AVK_OP_DELTANET) {
            const uint32_t l = ins->layer;
            if ((slot_w[AVK_SLOT_Q] && slot_w[AVK_SLOT_Q] != dn->conv_dim) ||
                (slot_w[AVK_SLOT_K] && slot_w[AVK_SLOT_K] != ins->n) ||
                (slot_w[AVK_SLOT_V] && slot_w[AVK_SLOT_V] != dn->ba_stride)) return -2;
            const uint32_t rmask = RES_BIT_SLOT(AVK_SLOT_Q) | RES_BIT_SLOT(AVK_SLOT_K)
                                 | RES_BIT_SLOT(AVK_SLOT_V) | RES_BIT_KV;
            const uint32_t wmask = RES_BIT_SLOT(AVK_SLOT_Q) | RES_BIT_SLOT(AVK_SLOT_XNORM) | RES_BIT_KV;
            if ((dirty_w & (rmask | wmask)) || (dirty_r & wmask)) emit_compute_barrier(ctx);
            const uint32_t kvc = ctx->layer_kv_chunk[l];
            if (cur_ds1 != ctx->kv_chunks[kvc].ds) {
                cur_ds1 = ctx->kv_chunks[kvc].ds;
                ctx->fn.CmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                              ctx->pipe_layout, 1, 1, &cur_ds1, 0, NULL);
            }
            dn->no_write = ins->flags & AVK_SC_NO_WRITE;
            /* Flags are immutable and state slots unique. A read-only layer
             * never has committed state, even alongside writable layers. */
            dn->reset = pos == 0U || dn->no_write;
            dn->weights_off = ins->aux0 >> 2;
            dn->params_off = ins->aux1 >> 2;
            dn->state_off = ctx->layer_kv_off_u32[l];
            ctx->fn.CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, sizeof(*dn), dn);
            ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipes[PIPE_DN_PREP]);
            ctx->fn.CmdDispatch(ctx->cmd, 2U * dn->hk + dn->hv + m_tokens, 1, 1);
            emit_compute_barrier(ctx);
            ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipes[PIPE_DN_UPDATE]);
            ctx->fn.CmdDispatch(ctx->cmd, dn->dh, dn->hv, 1);
            emit_compute_barrier(ctx);
            cur_pipe = ctx->pipes[PIPE_DN_NORM];
            ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cur_pipe);
            ctx->fn.CmdDispatch(ctx->cmd, dn->hv, m_tokens, 1);
            dirty_r = RES_BIT_SLOT(AVK_SLOT_XNORM) | RES_BIT_SLOT(AVK_SLOT_K);
            dirty_w = RES_BIT_SLOT(AVK_SLOT_XNORM);
            slot_w[AVK_SLOT_XNORM] = ins->n;
            if (quant_slot == AVK_SLOT_Q || quant_slot == AVK_SLOT_XNORM) quant_valid = 0;

        } else if (ins->op == AVK_OP_ATTENTION) {
            const uint32_t l = ins->layer;
            const uint32_t n_layers_eff = ctx->hdr.n_layers ? ctx->hdr.n_layers : 1U;
            if (l >= n_layers_eff || l >= AVK_MAX_LAYERS) return -4;
            const uint32_t sw       = ctx->ext_cfg.sliding_window[l];
            const uint32_t kv_rows  = ctx->layer_kv_rows[l];
            const uint32_t use_ring = (sw > 0U && kv_rows < ctx->max_seq) ? 1U : 0U;
            if (seq_base) {
                if (use_ring) return -5;
                for (uint32_t r = 0; r < m_tokens; ++r) {
                    if (seq_base[r] >= kv_rows || seq_pos[r] >= kv_rows - seq_base[r]) return -5;
                }
            } else if (!use_ring && (pos > kv_rows || m_tokens > kv_rows - pos)) return -5;

            const uint32_t rope_freq_off = (sw > 0U && ctx->ext_cfg.sram_rope_freq_swa_off != 0U)
                                         ? (ctx->ext_cfg.sram_rope_freq_swa_off >> 2)
                                         : (ctx->hdr.sram_rope_freq_off >> 2);

            const uint32_t p_rmask = RES_BIT_SLOT(AVK_SLOT_Q) | RES_BIT_SLOT(AVK_SLOT_K) | RES_BIT_SLOT(AVK_SLOT_V);
            const uint32_t p_wmask = RES_BIT_SLOT(AVK_SLOT_Q) | RES_BIT_KV;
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
                                      | ((ctx->layer_kv_type[l] & 3U) << 4);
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
                ctx->slot_off[AVK_SLOT_Q], ctx->slot_off[AVK_SLOT_K], ctx->slot_off[AVK_SLOT_V],
                ins->aux0 >> 2, ins->aux1 >> 2, rope_freq_off,
                ctx->layer_kv_off_u32[l], ctx->layer_kv_stride_u32[l], kv_rows, prep_flags,
                ctx->hdr.rms_eps, seq_off,
            };
            static_assert(sizeof(pp) == 72U);
            ctx->fn.CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, sizeof(pp), &pp);
            ctx->fn.CmdDispatch(ctx->cmd, ctx->hdr.n_heads + ctx->hdr.n_kv_heads, m_tokens, 1);
            dirty_r |= p_rmask;
            dirty_w |= p_wmask;
            if (quant_valid && quant_slot == AVK_SLOT_Q) quant_valid = 0;

            const uint32_t a_rmask = RES_BIT_SLOT(AVK_SLOT_Q) | RES_BIT_KV;
            const uint32_t a_wmask = RES_BIT_SLOT(AVK_SLOT_OUT);
            if ((dirty_w & (a_rmask | a_wmask)) || (dirty_r & a_wmask)) {
                emit_compute_barrier(ctx);
                dirty_w = 0U;
                dirty_r = 0U;
            }
            if (cur_pipe != ctx->pipes[PIPE_ATTENTION]) {
                cur_pipe = ctx->pipes[PIPE_ATTENTION];
                ctx->fn.CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cur_pipe);
            }
            const float scale_d = ((ins->flags & 32U) != 0U && ctx->hdr.dim >= ctx->hdr.n_heads)
                                ? (float)(ctx->hdr.dim / ctx->hdr.n_heads) : (float)ctx->hdr.head_dim;
            const float attn_scale = 1.0f / sqrtf(scale_d);
            const uint32_t rep = ctx->hdr.n_heads / ctx->hdr.n_kv_heads;
            const uint32_t bq  = ((rep & 3U) == 0U) ? 4U : ((rep & 1U) == 0U) ? 2U : 1U;
            const uint32_t attn_flags = (ctx->layer_kv_type[l] & 3U)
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
                ctx->slot_off[AVK_SLOT_Q], ctx->slot_off[AVK_SLOT_OUT],
                ctx->layer_kv_off_u32[l], ctx->layer_kv_stride_u32[l], kv_rows, sw,
                attn_flags, 0U,
                attn_scale, seq_off, ctx->ext_cfg.attn_logit_softcap,
            };
            static_assert(sizeof(ap) == 64U);
            ctx->fn.CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, sizeof(ap), &ap);
            ctx->fn.CmdDispatch(ctx->cmd, ctx->hdr.n_heads / bq, m_tokens, 1);
            dirty_r |= a_rmask;
            dirty_w |= a_wmask;
            slot_w[AVK_SLOT_OUT] = ctx->hdr.n_heads * ctx->hdr.head_dim;
            if (quant_valid && quant_slot == AVK_SLOT_OUT) quant_valid = 0;

        } else if (ins->op == AVK_OP_SWIGLU) {
            const uint32_t mode   = AVK_SWIGLU_MODE(ins->flags);
            const uint32_t src0_s = (mode == AVK_SWIGLU_SIGMOID_MUL) ? AVK_SLOT_OUT : AVK_SLOT_Q;
            const uint32_t src1_s = (mode == AVK_SWIGLU_SIGMOID_MUL) ? AVK_SLOT_Q : AVK_SLOT_K;
            const uint32_t dst_s  = (mode == AVK_SWIGLU_SIGMOID_MUL) ? AVK_SLOT_OUT
                                  : (mode == AVK_SWIGLU_SILU)        ? AVK_SLOT_Q : AVK_SLOT_XNORM;
            const uint32_t rmask  = RES_BIT_SLOT(src0_s)
                                  | ((mode == AVK_SWIGLU_SWIGLU || mode == AVK_SWIGLU_SIGMOID_MUL || mode == 5U)
                                     ? RES_BIT_SLOT(src1_s) : 0U);
            const uint32_t wmask  = RES_BIT_SLOT(dst_s);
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
            /* Elementwise post-attention gates use the projected Q scratch,
             * not the optional external gate buffer. Width is N, not K. */
            if (mode == AVK_SWIGLU_SIGMOID_MUL &&
                (N > ctx->slot_width[src0_s] || N > ctx->slot_width[src1_s] ||
                 (slot_w[src0_s] && slot_w[src0_s] != N) || (slot_w[src1_s] && slot_w[src1_s] != N))) return -2;
            struct {
                uint32_t M, N, src0_off, src1_off, dst_off, mode;
            } sp = {
                m_tokens, N,
                ctx->slot_off[src0_s], ctx->slot_off[src1_s], ctx->slot_off[dst_s],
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
            return -6;
        }
    }

    if (ctx->has_timestamps) {
        ctx->fn.CmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->qpool, 1);
    }

    AVK_CHECK(ctx->fn.EndCommandBuffer(ctx->cmd));
    AVK_CHECK(ctx->fn.ResetFences(ctx->device, 1, &ctx->fence));

    VkSubmitInfo si = {
        .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers    = &ctx->cmd,
    };
    AVK_CHECK(ctx->fn.QueueSubmit(ctx->queue, 1, &si, ctx->fence));
    AVK_CHECK(ctx->fn.WaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX));
    if (ctx->dn_writes) ctx->dn_next_pos = pos + m_tokens;

    if (ctx->has_timestamps) {
        uint64_t ts[2] = {0, 0};
        if (ctx->fn.GetQueryPoolResults(ctx->device, ctx->qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            uint64_t delta = ts[1] - ts[0];
            if (ctx->ts_valid_bits > 0U && ctx->ts_valid_bits < 64U) {
                delta &= ((1ULL << ctx->ts_valid_bits) - 1ULL);
            }
            const double ns = (double)delta * (double)ctx->props.limits.timestampPeriod;
            ctx->last_gpu_ns = (ns > 0.0) ? (uint64_t)ns : 0ULL;
        }
    }

    invalidate_buf(ctx, &ctx->slots_buf);
    memcpy(x_out, slots_ptr + ctx->slot_off[AVK_SLOT_X], io_bytes);
    return 0;
}

int32_t avk_step(uint64_t handle, const float *x_in, float *x_out,
                 uint32_t pos, uint32_t m_tokens) {
    avk_ctx_t *ctx = (avk_ctx_t *)(uintptr_t)handle;
    if (!ctx || !x_in || !x_out || m_tokens == 0U || m_tokens > AVK_MAX_TOKENS) return -1;
    return avk_step_core(ctx, x_in, x_out, pos, NULL, NULL, m_tokens);
}

int32_t avk_step_multi_seq(uint64_t handle, const float *x_in, float *x_out,
                           const uint32_t *seq_base, const uint32_t *seq_pos, uint32_t m_tokens) {
    avk_ctx_t *ctx = (avk_ctx_t *)(uintptr_t)handle;
    if (!ctx || !x_in || !x_out || !seq_base || !seq_pos ||
        m_tokens == 0U || m_tokens > AVK_MAX_TOKENS) return -1;
    return avk_step_core(ctx, x_in, x_out, 0U, seq_base, seq_pos, m_tokens);
}
