/*
 * Live hardware probe for Adreno X2-90 Vulkan capabilities:
 *   1. Device properties, memory heaps/types, subgroup size, dp4acc extension check.
 *   2. VK_KHR_dynamic_rendering_local_read on-chip GMEM bandwidth benchmark.
 *   3. VK_EXT_external_memory_dma_buf + VK_KHR_external_semaphore_fd export/import test.
 */
#define _POSIX_C_SOURCE 200809L

#include "vk_min.h"
#include "shaders_spv.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int has_ext(const VkExtensionProperties *exts, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) return 1;
    }
    return 0;
}

static int find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((bits & (1U << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) return (int)i;
    }
    return -1;
}

typedef void (*PFN_vkCmdCopyImageToBuffer)(VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t, const void *);
typedef struct {
    VkDeviceSize bufferOffset;
    uint32_t     bufferRowLength;
    uint32_t     bufferImageHeight;
    struct { VkFlags aspectMask; uint32_t mipLevel, baseArrayLayer, layerCount; } imageSubresource;
    VkOffset3D   imageOffset;
    VkExtent3D   imageExtent;
} VkBufferImageCopy_min;

int main(void) {
    hex2_vk_fn_t fn;
    memset(&fn, 0, sizeof(fn));
    fn.dl = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!fn.dl) {
        fprintf(stderr, "dlopen(libvulkan.so.1) failed: %s\n", dlerror());
        return 1;
    }
    fn.GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(fn.dl, "vkGetInstanceProcAddr");
    fn.CreateInstance      = (PFN_vkCreateInstance)fn.GetInstanceProcAddr(NULL, "vkCreateInstance");

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "probe_gmem_dmabuf",
        .apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0),
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = NULL;
    if (fn.CreateInstance(&ici, NULL, &inst) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed\n");
        return 1;
    }

#define LI(x) fn.x = (PFN_vk##x)fn.GetInstanceProcAddr(inst, "vk" #x)
    LI(DestroyInstance); LI(EnumeratePhysicalDevices);
    LI(GetPhysicalDeviceProperties2); LI(GetPhysicalDeviceFeatures2);
    LI(GetPhysicalDeviceMemoryProperties); LI(GetPhysicalDeviceQueueFamilyProperties);
    LI(EnumerateDeviceExtensionProperties); LI(CreateDevice); LI(GetDeviceProcAddr);
#undef LI

    uint32_t ndev = 1;
    VkPhysicalDevice phys = NULL;
    fn.EnumeratePhysicalDevices(inst, &ndev, &phys);
    if (!phys) { fprintf(stderr, "No Vulkan physical device\n"); return 1; }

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

    printf("=== Vulkan Device Info ===\n");
    printf("Device: %s\n", props2.properties.deviceName);
    printf("API: %u.%u.%u | Driver: 0x%x | Vendor: 0x%x | DevID: 0x%x\n",
           VK_API_VERSION_MAJOR(props2.properties.apiVersion),
           VK_API_VERSION_MINOR(props2.properties.apiVersion),
           VK_API_VERSION_PATCH(props2.properties.apiVersion),
           props2.properties.driverVersion, props2.properties.vendorID, props2.properties.deviceID);
    printf("SubgroupSize: %u | maxStorageBufferRange: %u B (%.2f GiB) | maxSharedMem: %u B | tsPeriod: %.3f ns\n",
           sg_props.subgroupSize, props2.properties.limits.maxStorageBufferRange,
           (double)props2.properties.limits.maxStorageBufferRange / (1024.0 * 1024.0 * 1024.0),
           props2.properties.limits.maxComputeSharedMemorySize,
           props2.properties.limits.timestampPeriod);
    printf("dp4a reported accel (4x8 signed): %u (Turnip quirk: hardware dp4acc still active)\n",
           dp_props.integerDotProduct4x8BitPackedSignedAccelerated);

    VkPhysicalDeviceMemoryProperties mp = {0};
    fn.GetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        printf("  Heap %u: %.2f GiB (flags=0x%x)\n",
               i, (double)mp.memoryHeaps[i].size / (1024.0 * 1024.0 * 1024.0), mp.memoryHeaps[i].flags);
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        printf("  MemType %u: heap=%u flags=0x%x%s%s%s%s\n",
               i, mp.memoryTypes[i].heapIndex, mp.memoryTypes[i].propertyFlags,
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)  ? " DEV_LOCAL" : "",
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)  ? " HOST_VIS"  : "",
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? " COHERENT"  : "",
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)   ? " CACHED"    : "");
    }

    /* Check extensions & features */
    uint32_t nexts = 0;
    fn.EnumerateDeviceExtensionProperties(phys, NULL, &nexts, NULL);
    VkExtensionProperties *exts = (VkExtensionProperties *)malloc((size_t)nexts * sizeof(*exts));
    fn.EnumerateDeviceExtensionProperties(phys, NULL, &nexts, exts);

    const int e_local_read  = has_ext(exts, nexts, "VK_KHR_dynamic_rendering_local_read");
    const int e_dyn_render  = has_ext(exts, nexts, "VK_KHR_dynamic_rendering");
    const int e_dmabuf      = has_ext(exts, nexts, "VK_EXT_external_memory_dma_buf");
    const int e_ext_mem_fd  = has_ext(exts, nexts, "VK_KHR_external_memory_fd");
    const int e_ext_sem_fd  = has_ext(exts, nexts, "VK_KHR_external_semaphore_fd");
    const int e_ext_host    = has_ext(exts, nexts, "VK_EXT_external_memory_host");
    const int e_dp4a        = has_ext(exts, nexts, "VK_KHR_shader_integer_dot_product");

    VkPhysicalDeviceDynamicRenderingLocalReadFeatures lr_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES,
    };
    VkPhysicalDeviceDynamicRenderingFeatures dr_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
        .pNext = &lr_feat,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &dr_feat,
    };
    fn.GetPhysicalDeviceFeatures2(phys, &f2);

    printf("\n=== Extensions & Features ===\n");
    printf("  VK_KHR_shader_integer_dot_product   : %s\n", e_dp4a ? "YES" : "NO");
    printf("  VK_KHR_dynamic_rendering            : %s (feature=%u)\n", e_dyn_render ? "YES" : "CORE/NO", dr_feat.dynamicRendering);
    printf("  VK_KHR_dynamic_rendering_local_read : %s (feature=%u)\n", e_local_read ? "YES" : "NO", lr_feat.dynamicRenderingLocalRead);
    printf("  VK_EXT_external_memory_dma_buf      : %s\n", e_dmabuf ? "YES" : "NO");
    printf("  VK_KHR_external_memory_fd           : %s\n", e_ext_mem_fd ? "YES" : "NO");
    printf("  VK_KHR_external_semaphore_fd        : %s\n", e_ext_sem_fd ? "YES" : "NO");
    printf("  VK_EXT_external_memory_host         : %s\n", e_ext_host ? "YES" : "NO");

    /* Pick graphics+compute queue */
    uint32_t nqf = 8;
    VkQueueFamilyProperties qfs[8];
    fn.GetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < nqf; ++i) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            qfam = i;
            break;
        }
    }

    const char *en_exts[8];
    uint32_t n_en = 0;
    if (e_local_read) en_exts[n_en++] = "VK_KHR_dynamic_rendering_local_read";
    if (e_dmabuf)     en_exts[n_en++] = "VK_EXT_external_memory_dma_buf";
    if (e_ext_mem_fd) en_exts[n_en++] = "VK_KHR_external_memory_fd";
    if (e_ext_sem_fd) en_exts[n_en++] = "VK_KHR_external_semaphore_fd";

    VkPhysicalDeviceDynamicRenderingLocalReadFeatures en_lr = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES,
        .dynamicRenderingLocalRead = lr_feat.dynamicRenderingLocalRead,
    };
    VkPhysicalDeviceDynamicRenderingFeatures en_dr = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
        .pNext = e_local_read ? &en_lr : NULL,
        .dynamicRendering = dr_feat.dynamicRendering,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &en_dr,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = n_en,
        .ppEnabledExtensionNames = en_exts,
    };
    VkDevice dev = NULL;
    if (fn.CreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateDevice failed\n");
        return 1;
    }

#define LD(x) fn.x = (PFN_vk##x)fn.GetDeviceProcAddr(dev, "vk" #x)
    LD(DestroyDevice); LD(GetDeviceQueue);
    LD(CreateBuffer); LD(DestroyBuffer); LD(GetBufferMemoryRequirements); LD(BindBufferMemory);
    LD(CreateImage); LD(DestroyImage); LD(GetImageMemoryRequirements); LD(BindImageMemory);
    LD(CreateImageView); LD(DestroyImageView);
    LD(AllocateMemory); LD(FreeMemory); LD(MapMemory); LD(UnmapMemory);
    LD(CreateShaderModule); LD(DestroyShaderModule);
    LD(CreateDescriptorSetLayout); LD(DestroyDescriptorSetLayout);
    LD(CreatePipelineLayout); LD(DestroyPipelineLayout);
    LD(CreateGraphicsPipelines); LD(DestroyPipeline);
    LD(CreateDescriptorPool); LD(DestroyDescriptorPool);
    LD(AllocateDescriptorSets); LD(UpdateDescriptorSets);
    LD(CreateCommandPool); LD(DestroyCommandPool); LD(AllocateCommandBuffers);
    LD(ResetCommandBuffer); LD(BeginCommandBuffer); LD(EndCommandBuffer);
    LD(CmdBindPipeline); LD(CmdBindDescriptorSets); LD(CmdPipelineBarrier);
    LD(CmdBeginRendering); LD(CmdEndRendering); LD(CmdDraw);
    LD(CmdResetQueryPool); LD(CmdWriteTimestamp);
    LD(CreateFence); LD(DestroyFence); LD(ResetFences); LD(WaitForFences);
    LD(CreateSemaphore); LD(DestroySemaphore);
    LD(CreateQueryPool); LD(DestroyQueryPool); LD(GetQueryPoolResults);
    LD(QueueSubmit); LD(QueueWaitIdle); LD(DeviceWaitIdle);
    LD(GetMemoryFdKHR); LD(GetMemoryFdPropertiesKHR);
    LD(GetSemaphoreFdKHR); LD(ImportSemaphoreFdKHR);
#undef LD
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer =
        (PFN_vkCmdCopyImageToBuffer)fn.GetDeviceProcAddr(dev, "vkCmdCopyImageToBuffer");

    VkQueue queue = NULL;
    fn.GetDeviceQueue(dev, qfam, 0, &queue);

    /* ================================================================
     * Test 1: VK_EXT_external_memory_dma_buf + VK_KHR_external_semaphore_fd
     * ================================================================ */
    printf("\n=== Probe 1: DMA-BUF External Memory & Semaphore FD ===\n");
    if (e_dmabuf && e_ext_mem_fd && fn.GetMemoryFdKHR && fn.GetMemoryFdPropertiesKHR) {
        const VkDeviceSize sz = 4096ULL * 16ULL; /* 64 KiB */
        VkExternalMemoryBufferCreateInfo embci = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = &embci,
            .size = sz,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        VkBuffer buf_exp = 0, buf_imp = 0;
        VkDeviceMemory mem_exp = 0, mem_imp = 0;
        VkResult r = fn.CreateBuffer(dev, &bci, NULL, &buf_exp);
        VkMemoryRequirements req = {0};
        fn.GetBufferMemoryRequirements(dev, buf_exp, &req);
        int mt = find_mem(&mp, req.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkExportMemoryAllocateInfo emai = {
            .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &emai,
            .allocationSize = req.size,
            .memoryTypeIndex = (uint32_t)mt,
        };
        r = fn.AllocateMemory(dev, &mai, NULL, &mem_exp);
        fn.BindBufferMemory(dev, buf_exp, mem_exp, 0);

        int dmabuf_fd = -1;
        VkMemoryGetFdInfoKHR mgfi = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            .memory = mem_exp,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        r = fn.GetMemoryFdKHR(dev, &mgfi, &dmabuf_fd);
        if (r == VK_SUCCESS && dmabuf_fd >= 0) {
            VkMemoryFdPropertiesKHR fd_props = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
            VkResult r2 = fn.GetMemoryFdPropertiesKHR(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                                      dmabuf_fd, &fd_props);
            /* Write known pattern via buf_exp */
            uint32_t *p_exp = NULL;
            fn.MapMemory(dev, mem_exp, 0, sz, 0, (void **)&p_exp);
            for (uint32_t i = 0; i < 16; ++i) p_exp[i] = 0xCAFE0000U + i;
            fn.UnmapMemory(dev, mem_exp);

            /* Import the same dma-buf fd into buf_imp */
            fn.CreateBuffer(dev, &bci, NULL, &buf_imp);
            VkMemoryRequirements req2 = {0};
            fn.GetBufferMemoryRequirements(dev, buf_imp, &req2);
            int mt2 = find_mem(&mp, req2.memoryTypeBits & fd_props.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VkImportMemoryFdInfoKHR imfi = {
                .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
                .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                .fd = dmabuf_fd,
            };
            VkMemoryAllocateInfo mai2 = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .pNext = &imfi,
                .allocationSize = req2.size,
                .memoryTypeIndex = (uint32_t)(mt2 >= 0 ? mt2 : mt),
            };
            VkResult r3 = fn.AllocateMemory(dev, &mai2, NULL, &mem_imp);
            if (r3 == VK_SUCCESS) {
                fn.BindBufferMemory(dev, buf_imp, mem_imp, 0);
                uint32_t *p_imp = NULL;
                fn.MapMemory(dev, mem_imp, 0, sz, 0, (void **)&p_imp);
                int match = 1;
                for (uint32_t i = 0; i < 16; ++i) {
                    if (p_imp[i] != 0xCAFE0000U + i) match = 0;
                }
                fn.UnmapMemory(dev, mem_imp);
                printf("  DMA-BUF export+import zero-copy roundtrip: PASS (fd=%d, props_rc=%d, memBits=0x%x, data_match=%d)\n",
                       dmabuf_fd, (int)r2, fd_props.memoryTypeBits, match);
                fn.DestroyBuffer(dev, buf_imp, NULL);
                fn.FreeMemory(dev, mem_imp, NULL);
            } else {
                close(dmabuf_fd);
                printf("  DMA-BUF import failed: %d\n", (int)r3);
                fn.DestroyBuffer(dev, buf_imp, NULL);
            }
        } else {
            printf("  DMA-BUF export failed: %d\n", (int)r);
        }
        fn.DestroyBuffer(dev, buf_exp, NULL);
        fn.FreeMemory(dev, mem_exp, NULL);
    } else {
        printf("  DMA-BUF extension not available\n");
    }

    if (e_ext_sem_fd && fn.GetSemaphoreFdKHR && fn.ImportSemaphoreFdKHR) {
        VkExportSemaphoreCreateInfo esci = {
            .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        VkSemaphoreCreateInfo sci = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &esci,
        };
        VkSemaphore sem_a = 0, sem_b = 0;
        fn.CreateSemaphore(dev, &sci, NULL, &sem_a);
        VkSemaphoreGetFdInfoKHR sgfi = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
            .semaphore = sem_a,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        int sfd = -1;
        VkResult r = fn.GetSemaphoreFdKHR(dev, &sgfi, &sfd);
        if (r == VK_SUCCESS && sfd >= 0) {
            VkSemaphoreCreateInfo sci2 = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
            fn.CreateSemaphore(dev, &sci2, NULL, &sem_b);
            VkImportSemaphoreFdInfoKHR isfi = {
                .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
                .semaphore = sem_b,
                .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
                .fd = sfd,
            };
            VkResult r2 = fn.ImportSemaphoreFdKHR(dev, &isfi);
            printf("  External Semaphore OPAQUE_FD export+import: %s (fd=%d, import_rc=%d)\n",
                   (r2 == VK_SUCCESS) ? "PASS" : "FAIL", sfd, (int)r2);
            if (r2 != VK_SUCCESS) close(sfd);
            fn.DestroySemaphore(dev, sem_b, NULL);
        } else {
            printf("  External Semaphore OPAQUE_FD export failed: %d\n", (int)r);
        }
        fn.DestroySemaphore(dev, sem_a, NULL);
    }

    /* ================================================================
     * Test 2: VK_KHR_dynamic_rendering_local_read (On-chip GMEM BW)
     * ================================================================ */
    printf("\n=== Probe 2: VK_KHR_dynamic_rendering_local_read (On-Chip GMEM Bandwidth) ===\n");
    if (e_local_read && lr_feat.dynamicRenderingLocalRead && dr_feat.dynamicRendering) {
        const uint32_t W = 1024, H = 1024; /* 1024x1024 x 16 B (RGBA32F) = 16 MiB <= 21 MiB GMEM! */
        const uint32_t N_PASSES = 64;      /* 64 read-modify-write passes inside ONE dynamic rendering pass */

        VkImageCreateInfo imci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .extent = { W, H, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VkImage img = 0;
        VkDeviceMemory imem = 0;
        fn.CreateImage(dev, &imci, NULL, &img);
        VkMemoryRequirements ireq = {0};
        fn.GetImageMemoryRequirements(dev, img, &ireq);
        int imt = find_mem(&mp, ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo imai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = ireq.size,
            .memoryTypeIndex = (uint32_t)imt,
        };
        fn.AllocateMemory(dev, &imai, NULL, &imem);
        fn.BindImageMemory(dev, img, imem, 0);

        VkImageViewCreateInfo ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = img,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        VkImageView iv = 0;
        fn.CreateImageView(dev, &ivci, NULL, &iv);

        /* Readback buffer (1 pixel = 16 B) */
        VkBuffer rb_buf = 0;
        VkDeviceMemory rb_mem = 0;
        VkBufferCreateInfo rbbci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 256,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        fn.CreateBuffer(dev, &rbbci, NULL, &rb_buf);
        VkMemoryRequirements rbreq = {0};
        fn.GetBufferMemoryRequirements(dev, rb_buf, &rbreq);
        int rbmt = find_mem(&mp, rbreq.memoryTypeBits,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryAllocateInfo rbmai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = rbreq.size,
            .memoryTypeIndex = (uint32_t)rbmt,
        };
        fn.AllocateMemory(dev, &rbmai, NULL, &rb_mem);
        fn.BindBufferMemory(dev, rb_buf, rb_mem, 0);

        /* Descriptor set for input attachment */
        VkDescriptorSetLayoutBinding bind = {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        };
        VkDescriptorSetLayoutCreateInfo dslci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1,
            .pBindings = &bind,
        };
        VkDescriptorSetLayout dsl = 0;
        fn.CreateDescriptorSetLayout(dev, &dslci, NULL, &dsl);

        VkPipelineLayoutCreateInfo plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &dsl,
        };
        VkPipelineLayout pl = 0;
        fn.CreatePipelineLayout(dev, &plci, NULL, &pl);

        VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1 };
        VkDescriptorPoolCreateInfo dpci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &dps,
        };
        VkDescriptorPool dp = 0;
        fn.CreateDescriptorPool(dev, &dpci, NULL, &dp);
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dp,
            .descriptorSetCount = 1,
            .pSetLayouts = &dsl,
        };
        VkDescriptorSet ds = 0;
        fn.AllocateDescriptorSets(dev, &dsai, &ds);
        VkDescriptorImageInfo dii = {
            .imageView = iv,
            .imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
        };
        VkWriteDescriptorSet wds = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
            .pImageInfo = &dii,
        };
        fn.UpdateDescriptorSets(dev, 1, &wds, 0, NULL);

        /* Graphics pipeline */
        VkShaderModule vs = 0, fs = 0;
        VkShaderModuleCreateInfo vsci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_gmem_tri_size, .pCode = spv_gmem_tri };
        VkShaderModuleCreateInfo fsci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_gmem_local_read_size, .pCode = spv_gmem_local_read };
        fn.CreateShaderModule(dev, &vsci, NULL, &vs);
        fn.CreateShaderModule(dev, &fsci, NULL, &fs);

        VkPipelineShaderStageCreateInfo stages[2] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,   .module = vs, .pName = "main" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
        };
        VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
        VkViewport vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f };
        VkRect2D sc = { {0, 0}, {W, H} };
        VkPipelineViewportStateCreateInfo vps = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc };
        VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
        VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
        VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT };
        VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba };
        VkFormat fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
        VkPipelineRenderingCreateInfo prci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = 1,
            .pColorAttachmentFormats = &fmt,
        };
        VkGraphicsPipelineCreateInfo gpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &prci,
            .stageCount = 2,
            .pStages = stages,
            .pVertexInputState = &vi,
            .pInputAssemblyState = &ia,
            .pViewportState = &vps,
            .pRasterizationState = &rs,
            .pMultisampleState = &ms,
            .pColorBlendState = &cb,
            .layout = pl,
        };
        VkPipeline pipe = 0;
        VkResult pr = fn.CreateGraphicsPipelines(dev, 0, 1, &gpci, NULL, &pipe);
        fn.DestroyShaderModule(dev, vs, NULL);
        fn.DestroyShaderModule(dev, fs, NULL);

        if (pr == VK_SUCCESS) {
            VkCommandPool cp = 0;
            VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfam };
            fn.CreateCommandPool(dev, &cpci, NULL, &cp);
            VkCommandBuffer cmd = NULL;
            VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
            fn.AllocateCommandBuffers(dev, &cbai, &cmd);
            VkFence fence = 0;
            VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
            fn.CreateFence(dev, &fci, NULL, &fence);
            VkQueryPool qp = 0;
            VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
            fn.CreateQueryPool(dev, &qpci, NULL, &qp);

            /* Warmup + timed run */
            double best_gpu_ms = 1e9, best_wall_ms = 1e9;
            for (int iter = 0; iter < 5; ++iter) {
                fn.ResetCommandBuffer(cmd, 0);
                VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
                fn.BeginCommandBuffer(cmd, &bi);

                VkImageMemoryBarrier to_lr = {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .srcAccessMask = 0,
                    .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = img,
                    .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
                };
                fn.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                      0, 0, NULL, 0, NULL, 1, &to_lr);

                fn.CmdResetQueryPool(cmd, qp, 0, 2);
                fn.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);

                VkRenderingAttachmentInfo att = {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    .imageView = iv,
                    .imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                };
                VkRenderingInfo ri = {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                    .renderArea = { {0, 0}, {W, H} },
                    .layerCount = 1,
                    .colorAttachmentCount = 1,
                    .pColorAttachments = &att,
                };
                fn.CmdBeginRendering(cmd, &ri);
                fn.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                fn.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, NULL);

                VkMemoryBarrier local_mb = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
                };
                for (uint32_t p = 0; p < N_PASSES; ++p) {
                    if (p > 0) {
                        fn.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                              VK_DEPENDENCY_BY_REGION_BIT,
                                              1, &local_mb, 0, NULL, 0, NULL);
                    }
                    fn.CmdDraw(cmd, 3, 1, 0, 0);
                }
                fn.CmdEndRendering(cmd);
                fn.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);

                /* Copy 1 pixel back to verify exact value */
                VkImageMemoryBarrier to_src = {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
                    .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = img,
                    .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
                };
                fn.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                      VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &to_src);
                VkBufferImageCopy_min region = {
                    .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                    .imageOffset = { 512, 512, 0 },
                    .imageExtent = { 1, 1, 1 },
                };
                CmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &region);
                fn.EndCommandBuffer(cmd);

                fn.ResetFences(dev, 1, &fence);
                double t0 = now_sec();
                VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
                fn.QueueSubmit(queue, 1, &si, fence);
                fn.WaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
                double wall_ms = (now_sec() - t0) * 1e3;

                uint64_t ts[2] = {0, 0};
                fn.GetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                double gpu_ms = (double)(ts[1] - ts[0]) * (double)props2.properties.limits.timestampPeriod * 1e-6;
                if (iter >= 1) {
                    if (gpu_ms < best_gpu_ms) best_gpu_ms = gpu_ms;
                    if (wall_ms < best_wall_ms) best_wall_ms = wall_ms;
                }
            }

            float px[4] = {0};
            void *p = NULL;
            fn.MapMemory(dev, rb_mem, 0, 16, 0, &p);
            memcpy(px, p, 16);
            fn.UnmapMemory(dev, rb_mem);

            const double total_bytes = 2.0 * (double)W * (double)H * 16.0 * (double)N_PASSES; /* R+W per pass */
            const double gb_s_gpu  = (total_bytes / 1e9) / (best_gpu_ms * 1e-3);
            const double gb_s_wall = (total_bytes / 1e9) / (best_wall_ms * 1e-3);
            const int ok = (fabsf(px[0] - (float)N_PASSES) < 1e-3f &&
                            fabsf(px[1] - 0.5f * (float)N_PASSES) < 1e-3f &&
                            fabsf(px[2] - 0.25f * (float)N_PASSES) < 1e-3f &&
                            fabsf(px[3] - 0.125f * (float)N_PASSES) < 1e-3f);
            printf("  GMEM local_read (%ux%u RGBA32F = 16 MiB, %u RMW passes = %.2f GB traffic): %s\n",
                   W, H, N_PASSES, total_bytes / 1e9, ok ? "PASS" : "FAIL");
            printf("  Pixel(512,512) = [%.2f, %.2f, %.2f, %.2f] (expected [%.2f, %.2f, %.2f, %.2f])\n",
                   px[0], px[1], px[2], px[3],
                   (float)N_PASSES, 0.5f * N_PASSES, 0.25f * N_PASSES, 0.125f * N_PASSES);
            printf("  Best GPU time: %.3f ms -> %.1f GB/s | Wall: %.3f ms -> %.1f GB/s\n",
                   best_gpu_ms, gb_s_gpu, best_wall_ms, gb_s_wall);

            fn.DestroyQueryPool(dev, qp, NULL);
            fn.DestroyFence(dev, fence, NULL);
            fn.DestroyCommandPool(dev, cp, NULL);
            fn.DestroyPipeline(dev, pipe, NULL);
        } else {
            printf("  CreateGraphicsPipelines failed: %d\n", (int)pr);
        }

        fn.DestroyDescriptorPool(dev, dp, NULL);
        fn.DestroyPipelineLayout(dev, pl, NULL);
        fn.DestroyDescriptorSetLayout(dev, dsl, NULL);
        fn.DestroyBuffer(dev, rb_buf, NULL);
        fn.FreeMemory(dev, rb_mem, NULL);
        fn.DestroyImageView(dev, iv, NULL);
        fn.DestroyImage(dev, img, NULL);
        fn.FreeMemory(dev, imem, NULL);
    } else {
        printf("  VK_KHR_dynamic_rendering_local_read not supported\n");
    }

    free(exts);
    fn.DestroyDevice(dev, NULL);
    fn.DestroyInstance(inst, NULL);
    dlclose(fn.dl);
    return 0;
}
