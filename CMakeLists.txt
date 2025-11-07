cmake_minimum_required(VERSION 3.19)
project(vulkan-transfer-bench CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_compile_definitions(VK_ENABLE_BETA_EXTENSIONS)

add_executable(vulkan-transfer-bench
    src/main.cpp
)

target_link_libraries(vulkan-transfer-bench PRIVATE
  vulkan
)

target_compile_options(vulkan-transfer-bench PRIVATE -Wall -Wextra)
