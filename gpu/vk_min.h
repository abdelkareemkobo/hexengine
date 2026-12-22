/*
 * Minimal self-contained Khronos Vulkan 1.0 - 1.4 C ABI definitions and
 * dynamic libvulkan.so.1 loader (zero external /usr/include/vulkan deps).
 */
#ifndef HEX2_VK_MIN_H
#define HEX2_VK_MIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef uint64_t VkDeviceAddress;
typedef uint32_t VkSampleMask;

#define VK_TRUE  1U
#define VK_FALSE 0U
#define VK_NULL_HANDLE 0ULL
#define VK_WHOLE_SIZE (~0ULL)
#define VK_QUEUE_FAMILY_IGNORED (~0U)
#define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256U
#define VK_UUID_SIZE 16U
#define VK_MAX_MEMORY_TYPES 32U
#define VK_MAX_MEMORY_HEAPS 16U
#define VK_MAX_EXTENSION_NAME_SIZE 256U

#define VK_MAKE_API_VERSION(variant, major, minor, patch) \
    ((((uint32_t)(variant)) << 29) | (((uint32_t)(major)) << 22) | (((uint32_t)(minor)) << 12) | ((uint32_t)(patch)))
#define VK_API_VERSION_MAJOR(v) (((uint32_t)(v) >> 22) & 0x7FU)
#define VK_API_VERSION_MINOR(v) (((uint32_t)(v) >> 12) & 0x3FFU)
#define VK_API_VERSION_PATCH(v) ((uint32_t)(v) & 0xFFFU)

/* Dispatchable handles */
typedef struct VkInstance_T       *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T         *VkDevice;
typedef struct VkQueue_T          *VkQueue;
typedef struct VkCommandBuffer_T  *VkCommandBuffer;

/* Non-dispatchable 64-bit handles */
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkBuffer;
typedef uint64_t VkImage;
typedef uint64_t VkImageView;
typedef uint64_t VkShaderModule;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkSemaphore;
typedef uint64_t VkQueryPool;
typedef uint64_t VkRenderPass;
typedef uint64_t VkSampler;

typedef enum VkResult {
    VK_SUCCESS                      = 0,
    VK_NOT_READY                    = 1,
    VK_TIMEOUT                      = 2,
    VK_INCOMPLETE                   = 5,
    VK_ERROR_OUT_OF_HOST_MEMORY     = -1,
    VK_ERROR_OUT_OF_DEVICE_MEMORY   = -2,
    VK_ERROR_INITIALIZATION_FAILED  = -3,
    VK_ERROR_DEVICE_LOST            = -4,
    VK_ERROR_MEMORY_MAP_FAILED      = -5,
    VK_ERROR_EXTENSION_NOT_PRESENT  = -7,
    VK_ERROR_FEATURE_NOT_PRESENT    = -8,
    VK_ERROR_INCOMPATIBLE_DRIVER    = -9,
    VK_ERROR_INVALID_EXTERNAL_HANDLE = -1000072003,
} VkResult;

typedef enum VkStructureType {
    VK_STRUCTURE_TYPE_APPLICATION_INFO                                      = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO                                  = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO                              = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO                                    = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO                                           = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO                                  = 5,
    VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE                                   = 6,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO                                     = 8,
    VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO                                 = 9,
    VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO                                = 11,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO                                    = 12,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO                                     = 14,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO                                = 15,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO                             = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO                     = 18,
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO               = 19,
    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO             = 20,
    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO                   = 22,
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO              = 23,
    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO                = 24,
    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO                = 26,
    VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO                    = 27,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO                         = 28,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO                          = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO                           = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO                     = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO                           = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO                          = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET                                  = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO                              = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO                          = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO                             = 42,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER                                 = 44,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER                                  = 45,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER                                        = 46,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2                            = 1000059000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2                          = 1000059001,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO                    = 1000072001,
    VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO                           = 1000072002,
    VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR                             = 1000074000,
    VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR                              = 1000074001,
    VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR                                = 1000074002,
    VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO                          = 1000077000,
    VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR                          = 1000079000,
    VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR                             = 1000079001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES                   = 1000094000,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO                        = 1000127001,
    VK_STRUCTURE_TYPE_RENDERING_INFO                                        = 1000044000,
    VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO                             = 1000044001,
    VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO                        = 1000044002,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES            = 1000044003,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES = 1000232000,
    VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO                    = 1000232001,
    VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO                 = 1000232002,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES   = 1000280000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES = 1000280001,
} VkStructureType;

typedef enum VkPhysicalDeviceType {
    VK_PHYSICAL_DEVICE_TYPE_OTHER          = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU   = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU    = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU            = 4,
} VkPhysicalDeviceType;

typedef enum VkFormat {
    VK_FORMAT_UNDEFINED            = 0,
    VK_FORMAT_R8G8B8A8_UNORM       = 37,
    VK_FORMAT_R16G16B16A16_SFLOAT  = 97,
    VK_FORMAT_R32G32B32A32_SFLOAT  = 109,
} VkFormat;

typedef enum VkImageType {
    VK_IMAGE_TYPE_1D = 0,
    VK_IMAGE_TYPE_2D = 1,
    VK_IMAGE_TYPE_3D = 2,
} VkImageType;

typedef enum VkImageTiling {
    VK_IMAGE_TILING_OPTIMAL = 0,
    VK_IMAGE_TILING_LINEAR  = 1,
} VkImageTiling;

typedef enum VkImageLayout {
    VK_IMAGE_LAYOUT_UNDEFINED                        = 0,
    VK_IMAGE_LAYOUT_GENERAL                          = 1,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL         = 2,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL         = 5,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL             = 6,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL             = 7,
    VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ             = 1000232000,
} VkImageLayout;

typedef enum VkImageViewType {
    VK_IMAGE_VIEW_TYPE_2D = 1,
} VkImageViewType;

typedef enum VkComponentSwizzle {
    VK_COMPONENT_SWIZZLE_IDENTITY = 0,
} VkComponentSwizzle;

typedef enum VkSharingMode {
    VK_SHARING_MODE_EXCLUSIVE  = 0,
    VK_SHARING_MODE_CONCURRENT = 1,
} VkSharingMode;

typedef enum VkDescriptorType {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER   = 6,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER   = 7,
    VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT = 10,
} VkDescriptorType;

typedef enum VkCommandBufferLevel {
    VK_COMMAND_BUFFER_LEVEL_PRIMARY   = 0,
    VK_COMMAND_BUFFER_LEVEL_SECONDARY = 1,
} VkCommandBufferLevel;

typedef enum VkPipelineBindPoint {
    VK_PIPELINE_BIND_POINT_GRAPHICS = 0,
    VK_PIPELINE_BIND_POINT_COMPUTE  = 1,
} VkPipelineBindPoint;

typedef enum VkQueryType {
    VK_QUERY_TYPE_TIMESTAMP = 2,
} VkQueryType;

typedef enum VkPrimitiveTopology {
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST = 3,
} VkPrimitiveTopology;

typedef enum VkPolygonMode {
    VK_POLYGON_MODE_FILL = 0,
} VkPolygonMode;

typedef enum VkFrontFace {
    VK_FRONT_FACE_COUNTER_CLOCKWISE = 0,
} VkFrontFace;

typedef enum VkAttachmentLoadOp {
    VK_ATTACHMENT_LOAD_OP_LOAD      = 0,
    VK_ATTACHMENT_LOAD_OP_CLEAR     = 1,
    VK_ATTACHMENT_LOAD_OP_DONT_CARE = 2,
} VkAttachmentLoadOp;

typedef enum VkAttachmentStoreOp {
    VK_ATTACHMENT_STORE_OP_STORE     = 0,
    VK_ATTACHMENT_STORE_OP_DONT_CARE = 1,
} VkAttachmentStoreOp;

/* Bitmasks */
#define VK_QUEUE_GRAPHICS_BIT 0x00000001U
#define VK_QUEUE_COMPUTE_BIT  0x00000002U
#define VK_QUEUE_TRANSFER_BIT 0x00000004U

#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT  0x00000001U
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT  0x00000002U
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004U
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT   0x00000008U

#define VK_MEMORY_HEAP_DEVICE_LOCAL_BIT      0x00000001U

#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT     0x00000001U
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT     0x00000002U
#define VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT   0x00000010U
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT   0x00000020U

#define VK_IMAGE_USAGE_TRANSFER_SRC_BIT      0x00000001U
#define VK_IMAGE_USAGE_TRANSFER_DST_BIT      0x00000002U
#define VK_IMAGE_USAGE_SAMPLED_BIT           0x00000004U
#define VK_IMAGE_USAGE_STORAGE_BIT           0x00000008U
#define VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT  0x00000010U
#define VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT  0x00000080U

#define VK_IMAGE_ASPECT_COLOR_BIT            0x00000001U
#define VK_SAMPLE_COUNT_1_BIT                0x00000001U

#define VK_SHADER_STAGE_VERTEX_BIT           0x00000001U
#define VK_SHADER_STAGE_FRAGMENT_BIT         0x00000010U
#define VK_SHADER_STAGE_COMPUTE_BIT          0x00000020U
#define VK_SHADER_STAGE_ALL                  0x7FFFFFFFU

#define VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT            0x00000001U
#define VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT        0x00000080U
#define VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT 0x00000400U
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT         0x00000800U
#define VK_PIPELINE_STAGE_TRANSFER_BIT               0x00001000U
#define VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT         0x00002000U
#define VK_PIPELINE_STAGE_ALL_COMMANDS_BIT           0x00010000U

#define VK_ACCESS_INPUT_ATTACHMENT_READ_BIT          0x00000010U
#define VK_ACCESS_SHADER_READ_BIT                    0x00000020U
#define VK_ACCESS_SHADER_WRITE_BIT                   0x00000040U
#define VK_ACCESS_COLOR_ATTACHMENT_READ_BIT          0x00000080U
#define VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT         0x00000100U
#define VK_ACCESS_TRANSFER_READ_BIT                  0x00000800U
#define VK_ACCESS_TRANSFER_WRITE_BIT                 0x00001000U

#define VK_DEPENDENCY_BY_REGION_BIT                  0x00000001U

#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x00000002U
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT     0x00000001U
#define VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT 0x00000001U

#define VK_QUERY_RESULT_64_BIT   0x00000001U
#define VK_QUERY_RESULT_WAIT_BIT 0x00000002U

#define VK_COLOR_COMPONENT_R_BIT 0x00000001U
#define VK_COLOR_COMPONENT_G_BIT 0x00000002U
#define VK_COLOR_COMPONENT_B_BIT 0x00000004U
#define VK_COLOR_COMPONENT_A_BIT 0x00000008U

#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT 0x00000001U
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT 0x00000200U
#define VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT 0x00000001U
#define VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT   0x00000010U

#define VK_SUBGROUP_FEATURE_BASIC_BIT      0x00000001U
#define VK_SUBGROUP_FEATURE_VOTE_BIT       0x00000002U
#define VK_SUBGROUP_FEATURE_ARITHMETIC_BIT 0x00000004U
#define VK_SUBGROUP_FEATURE_BALLOT_BIT     0x00000008U
#define VK_SUBGROUP_FEATURE_SHUFFLE_BIT    0x00000010U

/* Structures */
typedef struct VkApplicationInfo {
    VkStructureType sType;
    const void     *pNext;
    const char     *pApplicationName;
    uint32_t        applicationVersion;
    const char     *pEngineName;
    uint32_t        engineVersion;
    uint32_t        apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
    VkStructureType          sType;
    const void              *pNext;
    VkFlags                  flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char *const       *ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char *const       *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct VkExtensionProperties {
    char     extensionName[VK_MAX_EXTENSION_NAME_SIZE];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct VkPhysicalDeviceLimits {
    uint32_t     maxImageDimension1D;
    uint32_t     maxImageDimension2D;
    uint32_t     maxImageDimension3D;
    uint32_t     maxImageDimensionCube;
    uint32_t     maxImageArrayLayers;
    uint32_t     maxTexelBufferElements;
    uint32_t     maxUniformBufferRange;
    uint32_t     maxStorageBufferRange;
    uint32_t     maxPushConstantsSize;
    uint32_t     maxMemoryAllocationCount;
    uint32_t     maxSamplerAllocationCount;
    VkDeviceSize bufferImageGranularity;
    VkDeviceSize sparseAddressSpaceSize;
    uint32_t     maxBoundDescriptorSets;
    uint32_t     maxPerStageDescriptorSamplers;
    uint32_t     maxPerStageDescriptorUniformBuffers;
    uint32_t     maxPerStageDescriptorStorageBuffers;
    uint32_t     maxPerStageDescriptorSampledImages;
    uint32_t     maxPerStageDescriptorStorageImages;
    uint32_t     maxPerStageDescriptorInputAttachments;
    uint32_t     maxPerStageResources;
    uint32_t     maxDescriptorSetSamplers;
    uint32_t     maxDescriptorSetUniformBuffers;
    uint32_t     maxDescriptorSetUniformBuffersDynamic;
    uint32_t     maxDescriptorSetStorageBuffers;
    uint32_t     maxDescriptorSetStorageBuffersDynamic;
    uint32_t     maxDescriptorSetSampledImages;
    uint32_t     maxDescriptorSetStorageImages;
    uint32_t     maxDescriptorSetInputAttachments;
    uint32_t     maxVertexInputAttributes;
    uint32_t     maxVertexInputBindings;
    uint32_t     maxVertexInputAttributeOffset;
    uint32_t     maxVertexInputBindingStride;
    uint32_t     maxVertexOutputComponents;
    uint32_t     maxTessellationGenerationLevel;
    uint32_t     maxTessellationPatchSize;
    uint32_t     maxTessellationControlPerVertexInputComponents;
    uint32_t     maxTessellationControlPerVertexOutputComponents;
    uint32_t     maxTessellationControlPerPatchOutputComponents;
    uint32_t     maxTessellationControlTotalOutputComponents;
    uint32_t     maxTessellationEvaluationInputComponents;
    uint32_t     maxTessellationEvaluationOutputComponents;
    uint32_t     maxGeometryShaderInvocations;
    uint32_t     maxGeometryInputComponents;
    uint32_t     maxGeometryOutputComponents;
    uint32_t     maxGeometryOutputVertices;
    uint32_t     maxGeometryTotalOutputComponents;
    uint32_t     maxFragmentInputComponents;
    uint32_t     maxFragmentOutputAttachments;
    uint32_t     maxFragmentDualSrcAttachments;
    uint32_t     maxFragmentCombinedOutputResources;
    uint32_t     maxComputeSharedMemorySize;
    uint32_t     maxComputeWorkGroupCount[3];
    uint32_t     maxComputeWorkGroupInvocations;
    uint32_t     maxComputeWorkGroupSize[3];
    uint32_t     subPixelPrecisionBits;
    uint32_t     subTexelPrecisionBits;
    uint32_t     mipmapPrecisionBits;
    uint32_t     maxDrawIndexedIndexValue;
    uint32_t     maxDrawIndirectCount;
    float        maxSamplerLodBias;
    float        maxSamplerAnisotropy;
    uint32_t     maxViewports;
    uint32_t     maxViewportDimensions[2];
    float        viewportBoundsRange[2];
    uint32_t     viewportSubPixelBits;
    size_t       minMemoryMapAlignment;
    VkDeviceSize minTexelBufferOffsetAlignment;
    VkDeviceSize minUniformBufferOffsetAlignment;
    VkDeviceSize minStorageBufferOffsetAlignment;
    int32_t      minTexelOffset;
    uint32_t     maxTexelOffset;
    int32_t      minTexelGatherOffset;
    uint32_t     maxTexelGatherOffset;
    float        minInterpolationOffset;
    float        maxInterpolationOffset;
    uint32_t     subPixelInterpolationOffsetBits;
    uint32_t     maxFramebufferWidth;
    uint32_t     maxFramebufferHeight;
    uint32_t     maxFramebufferLayers;
    VkFlags      framebufferColorSampleCounts;
    VkFlags      framebufferDepthSampleCounts;
    VkFlags      framebufferStencilSampleCounts;
    VkFlags      framebufferNoAttachmentsSampleCounts;
    uint32_t     maxColorAttachments;
    VkFlags      sampledImageColorSampleCounts;
    VkFlags      sampledImageIntegerSampleCounts;
    VkFlags      sampledImageDepthSampleCounts;
    VkFlags      sampledImageStencilSampleCounts;
    VkFlags      storageImageSampleCounts;
    uint32_t     maxSampleMaskWords;
    VkBool32     timestampComputeAndGraphics;
    float        timestampPeriod;
    uint32_t     maxClipDistances;
    uint32_t     maxCullDistances;
    uint32_t     maxCombinedClipAndCullDistances;
    uint32_t     discreteQueuePriorities;
    float        pointSizeRange[2];
    float        lineWidthRange[2];
    float        pointSizeGranularity;
    float        lineWidthGranularity;
    VkBool32     strictLines;
    VkBool32     standardSampleLocations;
    VkDeviceSize optimalBufferCopyOffsetAlignment;
    VkDeviceSize optimalBufferCopyRowPitchAlignment;
    VkDeviceSize nonCoherentAtomSize;
} VkPhysicalDeviceLimits;

typedef struct VkPhysicalDeviceSparseProperties {
    VkBool32 residencyStandard2DBlockShape;
    VkBool32 residencyStandard2DMultisampleBlockShape;
    VkBool32 residencyStandard3DBlockShape;
    VkBool32 residencyAlignedMipSize;
    VkBool32 residencyNonResidentStrict;
} VkPhysicalDeviceSparseProperties;

typedef struct VkPhysicalDeviceProperties {
    uint32_t                         apiVersion;
    uint32_t                         driverVersion;
    uint32_t                         vendorID;
    uint32_t                         deviceID;
    VkPhysicalDeviceType             deviceType;
    char                             deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t                          pipelineCacheUUID[VK_UUID_SIZE];
    VkPhysicalDeviceLimits           limits;
    VkPhysicalDeviceSparseProperties sparseProperties;
} VkPhysicalDeviceProperties;

typedef struct VkPhysicalDeviceProperties2 {
    VkStructureType            sType;
    void                      *pNext;
    VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

typedef struct VkPhysicalDeviceSubgroupProperties {
    VkStructureType sType;
    void           *pNext;
    uint32_t        subgroupSize;
    VkFlags         supportedStages;
    VkFlags         supportedOperations;
    VkBool32        quadOperationsInAllStages;
} VkPhysicalDeviceSubgroupProperties;

typedef struct VkPhysicalDeviceShaderIntegerDotProductProperties {
    VkStructureType sType;
    void           *pNext;
    VkBool32        integerDotProduct8BitUnsignedAccelerated;
    VkBool32        integerDotProduct8BitSignedAccelerated;
    VkBool32        integerDotProduct8BitMixedSignednessAccelerated;
    VkBool32        integerDotProduct4x8BitPackedUnsignedAccelerated;
    VkBool32        integerDotProduct4x8BitPackedSignedAccelerated;
    VkBool32        integerDotProduct4x8BitPackedMixedSignednessAccelerated;
    VkBool32        integerDotProduct16BitUnsignedAccelerated;
    VkBool32        integerDotProduct16BitSignedAccelerated;
    VkBool32        integerDotProduct16BitMixedSignednessAccelerated;
    VkBool32        integerDotProduct32BitUnsignedAccelerated;
    VkBool32        integerDotProduct32BitSignedAccelerated;
    VkBool32        integerDotProduct32BitMixedSignednessAccelerated;
    VkBool32        integerDotProduct64BitUnsignedAccelerated;
    VkBool32        integerDotProduct64BitSignedAccelerated;
    VkBool32        integerDotProduct64BitMixedSignednessAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating8BitUnsignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating8BitSignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating16BitUnsignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating16BitSignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating32BitUnsignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating32BitSignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating64BitUnsignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating64BitSignedAccelerated;
    VkBool32        integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated;
} VkPhysicalDeviceShaderIntegerDotProductProperties;

typedef struct VkPhysicalDeviceFeatures {
    VkBool32 f[55]; /* 55 VkBool32 fields in Vulkan 1.0 */
} VkPhysicalDeviceFeatures;

typedef struct VkPhysicalDeviceFeatures2 {
    VkStructureType          sType;
    void                    *pNext;
    VkPhysicalDeviceFeatures features;
} VkPhysicalDeviceFeatures2;

typedef struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    VkStructureType sType;
    void           *pNext;
    VkBool32        shaderIntegerDotProduct;
} VkPhysicalDeviceShaderIntegerDotProductFeatures;

typedef struct VkPhysicalDeviceDynamicRenderingFeatures {
    VkStructureType sType;
    void           *pNext;
    VkBool32        dynamicRendering;
} VkPhysicalDeviceDynamicRenderingFeatures;

typedef struct VkPhysicalDeviceDynamicRenderingLocalReadFeatures {
    VkStructureType sType;
    void           *pNext;
    VkBool32        dynamicRenderingLocalRead;
} VkPhysicalDeviceDynamicRenderingLocalReadFeatures;

typedef struct VkExtent3D { uint32_t width, height, depth; } VkExtent3D;
typedef struct VkExtent2D { uint32_t width, height; } VkExtent2D;
typedef struct VkOffset2D { int32_t  x, y; } VkOffset2D;
typedef struct VkOffset3D { int32_t  x, y, z; } VkOffset3D;
typedef struct VkRect2D   { VkOffset2D offset; VkExtent2D extent; } VkRect2D;
typedef struct VkViewport { float x, y, width, height, minDepth, maxDepth; } VkViewport;

typedef struct VkQueueFamilyProperties {
    VkFlags    queueFlags;
    uint32_t   queueCount;
    uint32_t   timestampValidBits;
    VkExtent3D minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct VkMemoryType {
    VkFlags  propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags      flags;
} VkMemoryHeap;

typedef struct VkPhysicalDeviceMemoryProperties {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
    uint32_t        queueCount;
    const float    *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkDeviceCreateInfo {
    VkStructureType                 sType;
    const void                     *pNext;
    VkFlags                         flags;
    uint32_t                        queueCreateInfoCount;
    const VkDeviceQueueCreateInfo  *pQueueCreateInfos;
    uint32_t                        enabledLayerCount;
    const char *const              *ppEnabledLayerNames;
    uint32_t                        enabledExtensionCount;
    const char *const              *ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct VkBufferCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    VkDeviceSize    size;
    VkFlags         usage;
    VkSharingMode   sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkExternalMemoryBufferCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         handleTypes;
} VkExternalMemoryBufferCreateInfo;

typedef struct VkExportMemoryAllocateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         handleTypes;
} VkExportMemoryAllocateInfo;

typedef struct VkImportMemoryFdInfoKHR {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         handleType;
    int             fd;
} VkImportMemoryFdInfoKHR;

typedef struct VkMemoryGetFdInfoKHR {
    VkStructureType sType;
    const void     *pNext;
    VkDeviceMemory  memory;
    VkFlags         handleType;
} VkMemoryGetFdInfoKHR;

typedef struct VkMemoryFdPropertiesKHR {
    VkStructureType sType;
    void           *pNext;
    uint32_t        memoryTypeBits;
} VkMemoryFdPropertiesKHR;

typedef struct VkMemoryDedicatedAllocateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkImage         image;
    VkBuffer        buffer;
} VkMemoryDedicatedAllocateInfo;

typedef struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
} VkMemoryRequirements;

typedef struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkDeviceSize    allocationSize;
    uint32_t        memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkMappedMemoryRange {
    VkStructureType sType;
    const void     *pNext;
    VkDeviceMemory  memory;
    VkDeviceSize    offset;
    VkDeviceSize    size;
} VkMappedMemoryRange;

typedef struct VkImageCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    VkImageType     imageType;
    VkFormat        format;
    VkExtent3D      extent;
    uint32_t        mipLevels;
    uint32_t        arrayLayers;
    VkFlags         samples;
    VkImageTiling   tiling;
    VkFlags         usage;
    VkSharingMode   sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
    VkImageLayout   initialLayout;
} VkImageCreateInfo;

typedef struct VkComponentMapping {
    VkComponentSwizzle r, g, b, a;
} VkComponentMapping;

typedef struct VkImageSubresourceRange {
    VkFlags  aspectMask;
    uint32_t baseMipLevel;
    uint32_t levelCount;
    uint32_t baseArrayLayer;
    uint32_t layerCount;
} VkImageSubresourceRange;

typedef struct VkImageViewCreateInfo {
    VkStructureType         sType;
    const void             *pNext;
    VkFlags                 flags;
    VkImage                 image;
    VkImageViewType         viewType;
    VkFormat                format;
    VkComponentMapping      components;
    VkImageSubresourceRange subresourceRange;
} VkImageViewCreateInfo;

typedef struct VkShaderModuleCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    size_t          codeSize;
    const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct VkSpecializationMapEntry {
    uint32_t constantID;
    uint32_t offset;
    size_t   size;
} VkSpecializationMapEntry;

typedef struct VkSpecializationInfo {
    uint32_t                        mapEntryCount;
    const VkSpecializationMapEntry *pMapEntries;
    size_t                          dataSize;
    const void                     *pData;
} VkSpecializationInfo;

typedef struct VkPipelineShaderStageCreateInfo {
    VkStructureType             sType;
    const void                 *pNext;
    VkFlags                     flags;
    VkFlags                     stage;
    VkShaderModule              module;
    const char                 *pName;
    const VkSpecializationInfo *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct VkDescriptorSetLayoutBinding {
    uint32_t         binding;
    VkDescriptorType descriptorType;
    uint32_t         descriptorCount;
    VkFlags          stageFlags;
    const VkSampler *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType                     sType;
    const void                         *pNext;
    VkFlags                             flags;
    uint32_t                            bindingCount;
    const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct VkPushConstantRange {
    VkFlags  stageFlags;
    uint32_t offset;
    uint32_t size;
} VkPushConstantRange;

typedef struct VkPipelineLayoutCreateInfo {
    VkStructureType              sType;
    const void                  *pNext;
    VkFlags                      flags;
    uint32_t                     setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t                     pushConstantRangeCount;
    const VkPushConstantRange   *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct VkComputePipelineCreateInfo {
    VkStructureType                 sType;
    const void                     *pNext;
    VkFlags                         flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    int32_t                         basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct VkDescriptorPoolSize {
    VkDescriptorType type;
    uint32_t         descriptorCount;
} VkDescriptorPoolSize;

typedef struct VkDescriptorPoolCreateInfo {
    VkStructureType             sType;
    const void                 *pNext;
    VkFlags                     flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct VkDescriptorSetAllocateInfo {
    VkStructureType              sType;
    const void                  *pNext;
    VkDescriptorPool             descriptorPool;
    uint32_t                     descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct VkDescriptorBufferInfo {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct VkDescriptorImageInfo {
    VkSampler     sampler;
    VkImageView   imageView;
    VkImageLayout imageLayout;
} VkDescriptorImageInfo;

typedef struct VkWriteDescriptorSet {
    VkStructureType               sType;
    const void                   *pNext;
    VkDescriptorSet               dstSet;
    uint32_t                      dstBinding;
    uint32_t                      dstArrayElement;
    uint32_t                      descriptorCount;
    VkDescriptorType              descriptorType;
    const VkDescriptorImageInfo  *pImageInfo;
    const VkDescriptorBufferInfo *pBufferInfo;
    const void                   *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct VkCommandPoolCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct VkCommandBufferAllocateInfo {
    VkStructureType      sType;
    const void          *pNext;
    VkCommandPool        commandPool;
    VkCommandBufferLevel level;
    uint32_t             commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct VkCommandBufferBeginInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    const void     *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct VkMemoryBarrier {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         srcAccessMask;
    VkFlags         dstAccessMask;
} VkMemoryBarrier;

typedef struct VkBufferMemoryBarrier {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         srcAccessMask;
    VkFlags         dstAccessMask;
    uint32_t        srcQueueFamilyIndex;
    uint32_t        dstQueueFamilyIndex;
    VkBuffer        buffer;
    VkDeviceSize    offset;
    VkDeviceSize    size;
} VkBufferMemoryBarrier;

typedef struct VkImageMemoryBarrier {
    VkStructureType         sType;
    const void             *pNext;
    VkFlags                 srcAccessMask;
    VkFlags                 dstAccessMask;
    VkImageLayout           oldLayout;
    VkImageLayout           newLayout;
    uint32_t                srcQueueFamilyIndex;
    uint32_t                dstQueueFamilyIndex;
    VkImage                 image;
    VkImageSubresourceRange subresourceRange;
} VkImageMemoryBarrier;

typedef struct VkFenceCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
} VkFenceCreateInfo;

typedef struct VkSemaphoreCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
} VkSemaphoreCreateInfo;

typedef struct VkExportSemaphoreCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         handleTypes;
} VkExportSemaphoreCreateInfo;

typedef struct VkSemaphoreGetFdInfoKHR {
    VkStructureType sType;
    const void     *pNext;
    VkSemaphore     semaphore;
    VkFlags         handleType;
} VkSemaphoreGetFdInfoKHR;

typedef struct VkImportSemaphoreFdInfoKHR {
    VkStructureType sType;
    const void     *pNext;
    VkSemaphore     semaphore;
    VkFlags         flags;
    VkFlags         handleType;
    int             fd;
} VkImportSemaphoreFdInfoKHR;

typedef struct VkQueryPoolCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    VkQueryType     queryType;
    uint32_t        queryCount;
    VkFlags         pipelineStatistics;
} VkQueryPoolCreateInfo;

typedef struct VkSubmitInfo {
    VkStructureType        sType;
    const void            *pNext;
    uint32_t               waitSemaphoreCount;
    const VkSemaphore     *pWaitSemaphores;
    const VkFlags         *pWaitDstStageMask;
    uint32_t               commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t               signalSemaphoreCount;
    const VkSemaphore     *pSignalSemaphores;
} VkSubmitInfo;

/* Graphics / Dynamic Rendering / Local Read structs (for GMEM probe) */
typedef union VkClearColorValue {
    float    float32[4];
    int32_t  int32[4];
    uint32_t uint32[4];
} VkClearColorValue;

typedef struct VkClearDepthStencilValue {
    float    depth;
    uint32_t stencil;
} VkClearDepthStencilValue;

typedef union VkClearValue {
    VkClearColorValue        color;
    VkClearDepthStencilValue depthStencil;
} VkClearValue;

typedef struct VkRenderingAttachmentInfo {
    VkStructureType     sType;
    const void         *pNext;
    VkImageView         imageView;
    VkImageLayout       imageLayout;
    VkFlags             resolveMode;
    VkImageView         resolveImageView;
    VkImageLayout       resolveImageLayout;
    VkAttachmentLoadOp  loadOp;
    VkAttachmentStoreOp storeOp;
    VkClearValue        clearValue;
} VkRenderingAttachmentInfo;

typedef struct VkRenderingInfo {
    VkStructureType                  sType;
    const void                      *pNext;
    VkFlags                          flags;
    VkRect2D                         renderArea;
    uint32_t                         layerCount;
    uint32_t                         viewMask;
    uint32_t                         colorAttachmentCount;
    const VkRenderingAttachmentInfo *pColorAttachments;
    const VkRenderingAttachmentInfo *pDepthAttachment;
    const VkRenderingAttachmentInfo *pStencilAttachment;
} VkRenderingInfo;

typedef struct VkPipelineRenderingCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    uint32_t        viewMask;
    uint32_t        colorAttachmentCount;
    const VkFormat *pColorAttachmentFormats;
    VkFormat        depthAttachmentFormat;
    VkFormat        stencilAttachmentFormat;
} VkPipelineRenderingCreateInfo;

typedef struct VkRenderingAttachmentLocationInfo {
    VkStructureType sType;
    const void     *pNext;
    uint32_t        colorAttachmentCount;
    const uint32_t *pColorAttachmentLocations;
} VkRenderingAttachmentLocationInfo;

typedef struct VkRenderingInputAttachmentIndexInfo {
    VkStructureType sType;
    const void     *pNext;
    uint32_t        colorAttachmentCount;
    const uint32_t *pColorAttachmentInputIndices;
    const uint32_t *pDepthInputAttachmentIndex;
    const uint32_t *pStencilInputAttachmentIndex;
} VkRenderingInputAttachmentIndexInfo;

typedef struct VkPipelineVertexInputStateCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    uint32_t        vertexBindingDescriptionCount;
    const void     *pVertexBindingDescriptions;
    uint32_t        vertexAttributeDescriptionCount;
    const void     *pVertexAttributeDescriptions;
} VkPipelineVertexInputStateCreateInfo;

typedef struct VkPipelineInputAssemblyStateCreateInfo {
    VkStructureType     sType;
    const void         *pNext;
    VkFlags             flags;
    VkPrimitiveTopology topology;
    VkBool32            primitiveRestartEnable;
} VkPipelineInputAssemblyStateCreateInfo;

typedef struct VkPipelineViewportStateCreateInfo {
    VkStructureType   sType;
    const void       *pNext;
    VkFlags           flags;
    uint32_t          viewportCount;
    const VkViewport *pViewports;
    uint32_t          scissorCount;
    const VkRect2D   *pScissors;
} VkPipelineViewportStateCreateInfo;

typedef struct VkPipelineRasterizationStateCreateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    VkBool32        depthClampEnable;
    VkBool32        rasterizerDiscardEnable;
    VkPolygonMode   polygonMode;
    VkFlags         cullMode;
    VkFrontFace     frontFace;
    VkBool32        depthBiasEnable;
    float           depthBiasConstantFactor;
    float           depthBiasClamp;
    float           depthBiasSlopeFactor;
    float           lineWidth;
} VkPipelineRasterizationStateCreateInfo;

typedef struct VkPipelineMultisampleStateCreateInfo {
    VkStructureType     sType;
    const void         *pNext;
    VkFlags             flags;
    VkFlags             rasterizationSamples;
    VkBool32            sampleShadingEnable;
    float               minSampleShading;
    const VkSampleMask *pSampleMask;
    VkBool32            alphaToCoverageEnable;
    VkBool32            alphaToOneEnable;
} VkPipelineMultisampleStateCreateInfo;

typedef struct VkPipelineColorBlendAttachmentState {
    VkBool32 blendEnable;
    uint32_t srcColorBlendFactor;
    uint32_t dstColorBlendFactor;
    uint32_t colorBlendOp;
    uint32_t srcAlphaBlendFactor;
    uint32_t dstAlphaBlendFactor;
    uint32_t alphaBlendOp;
    VkFlags  colorWriteMask;
} VkPipelineColorBlendAttachmentState;

typedef struct VkPipelineColorBlendStateCreateInfo {
    VkStructureType                            sType;
    const void                                *pNext;
    VkFlags                                    flags;
    VkBool32                                   logicOpEnable;
    uint32_t                                   logicOp;
    uint32_t                                   attachmentCount;
    const VkPipelineColorBlendAttachmentState *pAttachments;
    float                                      blendConstants[4];
} VkPipelineColorBlendStateCreateInfo;

typedef struct VkGraphicsPipelineCreateInfo {
    VkStructureType                               sType;
    const void                                   *pNext;
    VkFlags                                       flags;
    uint32_t                                      stageCount;
    const VkPipelineShaderStageCreateInfo        *pStages;
    const VkPipelineVertexInputStateCreateInfo   *pVertexInputState;
    const VkPipelineInputAssemblyStateCreateInfo *pInputAssemblyState;
    const void                                   *pTessellationState;
    const VkPipelineViewportStateCreateInfo      *pViewportState;
    const VkPipelineRasterizationStateCreateInfo *pRasterizationState;
    const VkPipelineMultisampleStateCreateInfo   *pMultisampleState;
    const void                                   *pDepthStencilState;
    const VkPipelineColorBlendStateCreateInfo    *pColorBlendState;
    const void                                   *pDynamicState;
    VkPipelineLayout                              layout;
    VkRenderPass                                  renderPass;
    uint32_t                                      subpass;
    VkPipeline                                    basePipelineHandle;
    int32_t                                       basePipelineIndex;
} VkGraphicsPipelineCreateInfo;

/* Function pointer typedefs */
typedef void (*PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef PFN_vkVoidFunction (*PFN_vkGetDeviceProcAddr)(VkDevice, const char *);

typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void     (*PFN_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void     (*PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
typedef void     (*PFN_vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
typedef void     (*PFN_vkGetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2 *);
typedef void     (*PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef void     (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef VkResult (*PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char *, uint32_t *, VkExtensionProperties *);
typedef VkResult (*PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
typedef void     (*PFN_vkDestroyDevice)(VkDevice, const void *);
typedef void     (*PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);

typedef VkResult (*PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
typedef void     (*PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
typedef void     (*PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (*PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*PFN_vkCreateImage)(VkDevice, const VkImageCreateInfo *, const void *, VkImage *);
typedef void     (*PFN_vkDestroyImage)(VkDevice, VkImage, const void *);
typedef void     (*PFN_vkGetImageMemoryRequirements)(VkDevice, VkImage, VkMemoryRequirements *);
typedef VkResult (*PFN_vkBindImageMemory)(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*PFN_vkCreateImageView)(VkDevice, const VkImageViewCreateInfo *, const void *, VkImageView *);
typedef void     (*PFN_vkDestroyImageView)(VkDevice, VkImageView, const void *);
typedef VkResult (*PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
typedef void     (*PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
typedef VkResult (*PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
typedef void     (*PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (*PFN_vkFlushMappedMemoryRanges)(VkDevice, uint32_t, const VkMappedMemoryRange *);
typedef VkResult (*PFN_vkInvalidateMappedMemoryRanges)(VkDevice, uint32_t, const VkMappedMemoryRange *);

typedef VkResult (*PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
typedef void     (*PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void *);
typedef VkResult (*PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
typedef void     (*PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void *);
typedef VkResult (*PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
typedef void     (*PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void *);
typedef VkResult (*PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
typedef VkResult (*PFN_vkCreateGraphicsPipelines)(VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo *, const void *, VkPipeline *);
typedef void     (*PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const void *);
typedef VkResult (*PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
typedef void     (*PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void *);
typedef VkResult (*PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
typedef void     (*PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);

typedef VkResult (*PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
typedef void     (*PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void *);
typedef VkResult (*PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef VkResult (*PFN_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
typedef VkResult (*PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (*PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef void     (*PFN_vkCmdBindPipeline)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
typedef void     (*PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
typedef void     (*PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
typedef void     (*PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void     (*PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const VkBufferMemoryBarrier *, uint32_t, const VkImageMemoryBarrier *);
typedef void     (*PFN_vkCmdResetQueryPool)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t);
typedef void     (*PFN_vkCmdWriteTimestamp)(VkCommandBuffer, VkFlags, VkQueryPool, uint32_t);
typedef void     (*PFN_vkCmdBeginRendering)(VkCommandBuffer, const VkRenderingInfo *);
typedef void     (*PFN_vkCmdEndRendering)(VkCommandBuffer);
typedef void     (*PFN_vkCmdDraw)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void     (*PFN_vkCmdSetRenderingAttachmentLocationsKHR)(VkCommandBuffer, const VkRenderingAttachmentLocationInfo *);
typedef void     (*PFN_vkCmdSetRenderingInputAttachmentIndicesKHR)(VkCommandBuffer, const VkRenderingInputAttachmentIndexInfo *);

typedef VkResult (*PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
typedef void     (*PFN_vkDestroyFence)(VkDevice, VkFence, const void *);
typedef VkResult (*PFN_vkResetFences)(VkDevice, uint32_t, const VkFence *);
typedef VkResult (*PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
typedef VkResult (*PFN_vkCreateSemaphore)(VkDevice, const VkSemaphoreCreateInfo *, const void *, VkSemaphore *);
typedef void     (*PFN_vkDestroySemaphore)(VkDevice, VkSemaphore, const void *);
typedef VkResult (*PFN_vkCreateQueryPool)(VkDevice, const VkQueryPoolCreateInfo *, const void *, VkQueryPool *);
typedef void     (*PFN_vkDestroyQueryPool)(VkDevice, VkQueryPool, const void *);
typedef VkResult (*PFN_vkGetQueryPoolResults)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void *, VkDeviceSize, VkFlags);
typedef VkResult (*PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
typedef VkResult (*PFN_vkQueueWaitIdle)(VkQueue);
typedef VkResult (*PFN_vkDeviceWaitIdle)(VkDevice);

typedef VkResult (*PFN_vkGetMemoryFdKHR)(VkDevice, const VkMemoryGetFdInfoKHR *, int *);
typedef VkResult (*PFN_vkGetMemoryFdPropertiesKHR)(VkDevice, VkFlags, int, VkMemoryFdPropertiesKHR *);
typedef VkResult (*PFN_vkGetSemaphoreFdKHR)(VkDevice, const VkSemaphoreGetFdInfoKHR *, int *);
typedef VkResult (*PFN_vkImportSemaphoreFdKHR)(VkDevice, const VkImportSemaphoreFdInfoKHR *);

/* Dynamic loader dispatch table */
typedef struct hex2_vk_fn {
    void *dl;
    PFN_vkGetInstanceProcAddr                    GetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr                      GetDeviceProcAddr;
    PFN_vkCreateInstance                         CreateInstance;
    PFN_vkDestroyInstance                        DestroyInstance;
    PFN_vkEnumeratePhysicalDevices               EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties            GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2           GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2             GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceMemoryProperties      GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkEnumerateDeviceExtensionProperties     EnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice                           CreateDevice;
    PFN_vkDestroyDevice                          DestroyDevice;
    PFN_vkGetDeviceQueue                         GetDeviceQueue;

    PFN_vkCreateBuffer                           CreateBuffer;
    PFN_vkDestroyBuffer                          DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements            GetBufferMemoryRequirements;
    PFN_vkBindBufferMemory                       BindBufferMemory;
    PFN_vkCreateImage                            CreateImage;
    PFN_vkDestroyImage                           DestroyImage;
    PFN_vkGetImageMemoryRequirements             GetImageMemoryRequirements;
    PFN_vkBindImageMemory                        BindImageMemory;
    PFN_vkCreateImageView                        CreateImageView;
    PFN_vkDestroyImageView                       DestroyImageView;
    PFN_vkAllocateMemory                         AllocateMemory;
    PFN_vkFreeMemory                             FreeMemory;
    PFN_vkMapMemory                              MapMemory;
    PFN_vkUnmapMemory                            UnmapMemory;
    PFN_vkFlushMappedMemoryRanges                FlushMappedMemoryRanges;
    PFN_vkInvalidateMappedMemoryRanges           InvalidateMappedMemoryRanges;

    PFN_vkCreateShaderModule                     CreateShaderModule;
    PFN_vkDestroyShaderModule                    DestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout              CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout             DestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout                   CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout                  DestroyPipelineLayout;
    PFN_vkCreateComputePipelines                 CreateComputePipelines;
    PFN_vkCreateGraphicsPipelines                CreateGraphicsPipelines;
    PFN_vkDestroyPipeline                        DestroyPipeline;
    PFN_vkCreateDescriptorPool                   CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool                  DestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets                 AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets                   UpdateDescriptorSets;

    PFN_vkCreateCommandPool                      CreateCommandPool;
    PFN_vkDestroyCommandPool                     DestroyCommandPool;
    PFN_vkAllocateCommandBuffers                 AllocateCommandBuffers;
    PFN_vkResetCommandBuffer                     ResetCommandBuffer;
    PFN_vkBeginCommandBuffer                     BeginCommandBuffer;
    PFN_vkEndCommandBuffer                       EndCommandBuffer;
    PFN_vkCmdBindPipeline                        CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets                  CmdBindDescriptorSets;
    PFN_vkCmdPushConstants                       CmdPushConstants;
    PFN_vkCmdDispatch                            CmdDispatch;
    PFN_vkCmdPipelineBarrier                     CmdPipelineBarrier;
    PFN_vkCmdResetQueryPool                      CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp                      CmdWriteTimestamp;
    PFN_vkCmdBeginRendering                      CmdBeginRendering;
    PFN_vkCmdEndRendering                        CmdEndRendering;
    PFN_vkCmdDraw                                CmdDraw;
    PFN_vkCmdSetRenderingAttachmentLocationsKHR      CmdSetRenderingAttachmentLocationsKHR;
    PFN_vkCmdSetRenderingInputAttachmentIndicesKHR   CmdSetRenderingInputAttachmentIndicesKHR;

    PFN_vkCreateFence                            CreateFence;
    PFN_vkDestroyFence                           DestroyFence;
    PFN_vkResetFences                            ResetFences;
    PFN_vkWaitForFences                          WaitForFences;
    PFN_vkCreateSemaphore                        CreateSemaphore;
    PFN_vkDestroySemaphore                       DestroySemaphore;
    PFN_vkCreateQueryPool                        CreateQueryPool;
    PFN_vkDestroyQueryPool                       DestroyQueryPool;
    PFN_vkGetQueryPoolResults                    GetQueryPoolResults;
    PFN_vkQueueSubmit                            QueueSubmit;
    PFN_vkQueueWaitIdle                          QueueWaitIdle;
    PFN_vkDeviceWaitIdle                         DeviceWaitIdle;

    PFN_vkGetMemoryFdKHR                         GetMemoryFdKHR;
    PFN_vkGetMemoryFdPropertiesKHR               GetMemoryFdPropertiesKHR;
    PFN_vkGetSemaphoreFdKHR                      GetSemaphoreFdKHR;
    PFN_vkImportSemaphoreFdKHR                   ImportSemaphoreFdKHR;
} hex2_vk_fn_t;

#ifdef __cplusplus
}
#endif

#endif /* HEX2_VK_MIN_H */
