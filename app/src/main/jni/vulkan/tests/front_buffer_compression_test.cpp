// Host test with Vulkan headers only. Run from vulkan/ with
// c++ -std=c++17 tests/front_buffer_compression_test.cpp -o /tmp/front-buffer && /tmp/front-buffer
#include "../front_buffer_compression.h"

#include <cassert>
#include <cstring>
#include <initializer_list>

using vkr::FrontBufferCompression;

static void bothFeaturesAreRequired() {
    static VkBool32 image, swapchain;
    for (image = 0; image <= 1; ++image) {
        for (swapchain = 0; swapchain <= 1; ++swapchain) {
            FrontBufferCompression control;
            control.query([](VkPhysicalDevice, VkPhysicalDeviceFeatures2* features) {
                assert(features->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
                auto* images = static_cast<VkPhysicalDeviceImageCompressionControlFeaturesEXT*>(features->pNext);
                assert(images->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT);
                auto* chains = static_cast<VkPhysicalDeviceImageCompressionControlSwapchainFeaturesEXT*>(images->pNext);
                assert(chains->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_SWAPCHAIN_FEATURES_EXT);
                images->imageCompressionControl = image;
                chains->imageCompressionControlSwapchain = swapchain;
            }, VK_NULL_HANDLE);
            assert(control.enabled == (image && swapchain));
        }
    }
}

static void createSwapchain(bool enabled, VkPresentModeKHR mode, VkResult first, VkResult retry = VK_SUCCESS) {
    FrontBufferCompression compression;
    compression.enabled = enabled;
    VkImageFormatListCreateInfo formats {VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    VkSwapchainCreateInfoKHR info {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.pNext = &formats;
    info.oldSwapchain = reinterpret_cast<VkSwapchainKHR>(1);
    info.imageFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    info.presentMode = mode;
    info.minImageCount = mode == VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR ? 1 : 5;
    const bool request = enabled && mode == VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR;
    int calls = 0, refusals = 0;
    const auto create = [&](const VkSwapchainCreateInfoKHR& attempt) {
        assert(attempt.presentMode == mode && attempt.minImageCount == info.minImageCount);
        assert(attempt.imageFormat == info.imageFormat);
        assert(attempt.oldSwapchain == (calls ? VK_NULL_HANDLE : info.oldSwapchain));
        if (request && calls == 0) {
            const auto* control = static_cast<const VkImageCompressionControlEXT*>(attempt.pNext);
            assert(control->sType == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT);
            assert(control->flags == VK_IMAGE_COMPRESSION_DISABLED_EXT && control->pNext == &formats);
            assert(!control->pFixedRateFlags && !control->compressionControlPlaneCount);
        } else {
            assert(attempt.pNext == &formats);
        }
        return ++calls == 1 ? first : retry;
    };
    const VkResult result = compression.create(info, create, [&](VkResult error) {
        assert(error == first && calls == 1);
        ++refusals;
    });
    const bool fallback = request && first != VK_SUCCESS && first != VK_ERROR_DEVICE_LOST;
    assert(calls == (fallback ? 2 : 1) && refusals == (fallback ? 1 : 0));
    assert(result == (fallback ? retry : first));
}

static void onlyReportDisabledWhenConfirmed() {
    static VkImageCompressionFlagsEXT flags;
    const auto query = [](VkDevice, VkImage, const VkImageSubresource2EXT* subresource, VkSubresourceLayout2EXT* layout) {
        assert(subresource->imageSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT);
        auto* properties = static_cast<VkImageCompressionPropertiesEXT*>(layout->pNext);
        assert(properties->sType == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT);
        properties->imageCompressionFlags = flags;
    };
    FrontBufferCompression compression;
    auto state = [&] { return compression.reported(query, VK_NULL_HANDLE, VK_NULL_HANDLE); };
    flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
    assert(!strcmp(state(), "unknown"));
    compression.enabled = true;
    assert(!strcmp(compression.reported(nullptr, VK_NULL_HANDLE, VK_NULL_HANDLE), "unknown"));
    assert(!strcmp(state(), "disabled"));
    flags = VK_IMAGE_COMPRESSION_DEFAULT_EXT;
    assert(strstr(state(), "default"));
    flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
    assert(!strcmp(state(), "fixed rate"));
}

int main() {
    bothFeaturesAreRequired();
    for (auto mode : {VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR}) {
        createSwapchain(true, mode, VK_ERROR_INITIALIZATION_FAILED);
    }
    constexpr auto shared = VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR;
    createSwapchain(false, shared, VK_ERROR_INITIALIZATION_FAILED);
    createSwapchain(true, shared, VK_SUCCESS);
    createSwapchain(true, shared, VK_ERROR_DEVICE_LOST);
    createSwapchain(true, shared, VK_ERROR_FORMAT_NOT_SUPPORTED);
    createSwapchain(true, shared, VK_ERROR_INITIALIZATION_FAILED, VK_ERROR_OUT_OF_DATE_KHR);
    onlyReportDisabledWhenConfirmed();
}
