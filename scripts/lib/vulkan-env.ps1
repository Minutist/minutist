# Dot-source before building any `-Features vulkan` target. Sets VULKAN_SDK
# and extends PATH/LIB so glslc/vulkan-shaders-gen and the linker can find it
# (a build that skips this fails or falls back silently, the gap this file
# fixes once for every script instead of per-copy).
$env:VULKAN_SDK = 'C:\VulkanSDK\1.4.341.1'
$env:PATH      += ";$env:VULKAN_SDK\Bin"
$env:LIB       += ";$env:VULKAN_SDK\Lib"
