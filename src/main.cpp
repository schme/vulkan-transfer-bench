#include <vulkan/vulkan.h>

#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>
#include <vulkan/vulkan_core.h>

/// TODO: Pinned memory
/// TODO: Plot by buffer size

enum class TransferType {
    Memory,
    Pinned,
};

struct BenchmarkConfig {
    uint32_t buffer_size = 128ULL << 20;
    uint32_t iterations = 32;
    TransferType type = TransferType::Memory;
};

struct BenchmarkResult {
    double host_to_device_time = 0.0f;
    double device_to_host_time = 0.0f;
};

struct Gpu {
    VkPhysicalDevice physicalDevice = nullptr;
    VkPhysicalDeviceProperties properties = {};
    VkDevice device = nullptr;
    VkQueue queue = nullptr;
    VkCommandPool pool = nullptr;
    // for benchmarks
    VkDeviceMemory stagingMem = nullptr;
    VkDeviceMemory cachedMem = nullptr;
    VkDeviceMemory deviceMem = nullptr;
    VkDeviceMemory pinnedMem = nullptr;
    VkBuffer stagingBuf = nullptr;
    VkBuffer cachedBuf = nullptr;
    VkBuffer deviceBuf = nullptr;
    VkBuffer pinnedBuf = nullptr;
};

// ---------- helpers ----------
VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT *, void *) {

    return VK_FALSE;
}

const char *getGpuTypeName(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_OTHER:
        return "Other";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        return "Integrated GPU";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        return "Discrete GPU";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        return "Virtual GPU";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
        return "CPU";
    default:
        return "Invalid Type";
    }
    return "Invalid Type";
}

uint32_t findMemory(VkPhysicalDevice phy, uint32_t typeBits,
                    VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(phy, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
        if ((typeBits & (1u << i)) &&
            (mem.memoryTypes[i].propertyFlags & props) == props)
            return i;
    return std::numeric_limits<uint32_t>::max();
}

VkBuffer createBuffer(VkDevice dev, VkDeviceSize size,
                      VkBufferUsageFlags usage) {
    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = size;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf;
    vkCreateBuffer(dev, &ci, nullptr, &buf);
    return buf;
}

VkDeviceMemory allocateMem(VkDevice dev, VkPhysicalDevice phy, VkBuffer buf,
                           VkMemoryPropertyFlags props) {
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    uint32_t idx = findMemory(phy, req.memoryTypeBits, props);

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = idx;
    VkDeviceMemory mem;
    vkAllocateMemory(dev, &ai, nullptr, &mem);
    vkBindBufferMemory(dev, buf, mem, 0);
    return mem;
}

double benchCopy(VkDevice dev, VkCommandPool pool, VkQueue queue, VkBuffer src,
                 VkBuffer dst, VkDeviceSize size) {
    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    vkAllocateCommandBuffers(dev, &ai, &cmd);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy region{};
    region.size = size;
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    auto t0 = std::chrono::steady_clock::now();
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    auto t1 = std::chrono::steady_clock::now();

    vkFreeCommandBuffers(dev, pool, 1, &cmd);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

Gpu initGpu(VkPhysicalDevice phy, uint32_t buffer_size) {
    Gpu gpu = {};
    gpu.physicalDevice = phy;

    // properties with lots of nice info
    vkGetPhysicalDeviceProperties(phy, &gpu.properties);

    // logical device
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi{};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qi.queueFamilyIndex = 0; // assume family 0 supports transfer
    qi.queueCount = 1;
    qi.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qi;

    vkCreateDevice(phy, &dci, nullptr, &gpu.device);
    vkGetDeviceQueue(gpu.device, 0, 0, &gpu.queue);

    // command pool
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;

    vkCreateCommandPool(gpu.device, &pci, nullptr, &gpu.pool);

    // buffers
    gpu.stagingBuf = createBuffer(gpu.device, buffer_size,
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    gpu.stagingMem = allocateMem(gpu.device, phy, gpu.stagingBuf,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    gpu.deviceBuf = createBuffer(gpu.device, buffer_size,
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    gpu.deviceMem = allocateMem(gpu.device, phy, gpu.deviceBuf,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    gpu.cachedBuf = createBuffer(gpu.device, buffer_size,
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    gpu.cachedMem = allocateMem(gpu.device, phy, gpu.cachedBuf,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT);

    gpu.pinnedBuf = createBuffer(gpu.device, buffer_size,
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    gpu.pinnedMem = allocateMem(gpu.device, phy, gpu.pinnedBuf,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    return gpu;
}

void cleanupGpu(Gpu &gpu) {

    vkDestroyBuffer(gpu.device, gpu.stagingBuf, nullptr);
    vkDestroyBuffer(gpu.device, gpu.deviceBuf, nullptr);
    vkDestroyBuffer(gpu.device, gpu.cachedBuf, nullptr);
    vkDestroyBuffer(gpu.device, gpu.pinnedBuf, nullptr);
    vkFreeMemory(gpu.device, gpu.stagingMem, nullptr);
    vkFreeMemory(gpu.device, gpu.deviceMem, nullptr);
    vkFreeMemory(gpu.device, gpu.cachedMem, nullptr);
    vkFreeMemory(gpu.device, gpu.pinnedMem, nullptr);
    vkDestroyCommandPool(gpu.device, gpu.pool, nullptr);
    vkDestroyDevice(gpu.device, nullptr);
}

void reportBenchmark(const BenchmarkResult &result, const Gpu &gpu,
                     BenchmarkConfig config) {

    const double gib = static_cast<double>(config.buffer_size) / (1 << 30);
    std::cout << "Device: " << gpu.properties.deviceName << std::endl;
    std::cout << "Buffer size : " << config.buffer_size / (1 << 20) << " MiB\n";
    std::cout << "Iterations  : " << config.iterations << "\n";
    std::cout << "H->D average : "
              << (gib / (result.host_to_device_time * 1e-3)) << " GiB/s\n";
    std::cout << "H->D avg transfer time: " << result.host_to_device_time
              << "ms" << std::endl;
    std::cout << "D->H average : "
              << (gib / (result.device_to_host_time * 1e-3)) << " GiB/s\n";
    std::cout << "D->H avg transfer time: " << result.device_to_host_time
              << "ms" << std::endl;
    std::cout << std::endl;
}

BenchmarkResult runStagedBenchmark(Gpu &gpu, BenchmarkConfig config) {

    // fill staging buffer
    void *mapped;
    vkMapMemory(gpu.device, gpu.stagingMem, 0, config.buffer_size, 0, &mapped);
    std::memset(mapped, 0xAB, config.buffer_size);
    vkUnmapMemory(gpu.device, gpu.stagingMem);

    // warm-up, probably not significant
    benchCopy(gpu.device, gpu.pool, gpu.queue, gpu.stagingBuf, gpu.deviceBuf,
              config.buffer_size);

    // ---- benchmark host->device ----
    double tH2D = 0.0;
    for (uint32_t i = 0; i < config.iterations; ++i)
        tH2D += benchCopy(gpu.device, gpu.pool, gpu.queue, gpu.stagingBuf,
                          gpu.deviceBuf, config.buffer_size);
    tH2D /= config.iterations;

    // ---- benchmark device->host ----
    double tD2H = 0.0;
    for (uint32_t i = 0; i < config.iterations; ++i)
        tD2H += benchCopy(gpu.device, gpu.pool, gpu.queue, gpu.deviceBuf,
                          gpu.stagingBuf, config.buffer_size);
    tD2H /= config.iterations;

    return {tH2D, tD2H};
}

BenchmarkResult runCachedBenchmark(Gpu &gpu, BenchmarkConfig config) {

    // fill staging buffer
    void *mapped;
    vkMapMemory(gpu.device, gpu.cachedMem, 0, config.buffer_size, 0, &mapped);
    std::memset(mapped, 0xAB, config.buffer_size);
    vkUnmapMemory(gpu.device, gpu.cachedMem);

    // warm-up, probably not significant
    benchCopy(gpu.device, gpu.pool, gpu.queue, gpu.cachedBuf, gpu.deviceBuf,
              config.buffer_size);

    // ---- benchmark host->device ----
    double tH2D = 0.0;
    for (uint32_t i = 0; i < config.iterations; ++i)
        tH2D += benchCopy(gpu.device, gpu.pool, gpu.queue, gpu.cachedBuf,
                          gpu.pinnedBuf, config.buffer_size);
    tH2D /= config.iterations;

    // ---- benchmark device->host ----
    double tD2H = 0.0;
    for (uint32_t i = 0; i < config.iterations; ++i)
        tD2H += benchCopy(gpu.device, gpu.pool, gpu.queue, gpu.pinnedBuf,
                          gpu.cachedBuf, config.buffer_size);
    tD2H /= config.iterations;

    return {tH2D, tD2H};
}

auto main() -> int {

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "VulkanTransferBench";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance inst;
    vkCreateInstance(&ici, nullptr, &inst);

    std::cout << "Starting benchmark." << std::endl;

    // physical devices
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);

    std::cout << "Found " << n << " gpus." << std::endl;
    std::vector<VkPhysicalDevice> vulkanPhysicalDevices(n);

    vkEnumeratePhysicalDevices(inst, &n, vulkanPhysicalDevices.data());

    // for each physical device, add initialize and add details
    std::vector<Gpu> gpus;

    BenchmarkConfig config = {};

    uint32_t counter = 0;
    for (const auto phy : vulkanPhysicalDevices) {
        gpus.emplace_back(initGpu(phy, config.buffer_size));

        const Gpu &gpu = gpus.back();

        std::cout << "Device: [" << counter << "] " << gpu.properties.deviceName
                  << " (" << getGpuTypeName(gpu.properties.deviceType) << ")"
                  << std::endl;
        counter++;
    }
    std::cout << "-------------------" << std::endl;

    for (auto &gpu : gpus) {
        std::cout << "Running staged benchmark" << std::endl;
        BenchmarkResult res = runStagedBenchmark(gpu, config);
        reportBenchmark(res, gpu, config);

        std::cout << "Running cached benchmark" << std::endl;
        res = runCachedBenchmark(gpu, config);
        reportBenchmark(res, gpu, config);

        std::cout << "--------------------" << std::endl;
    }

    for (auto gpu : gpus) {
        cleanupGpu(gpu);
    }
    vkDestroyInstance(inst, nullptr);
    return 0;
}
