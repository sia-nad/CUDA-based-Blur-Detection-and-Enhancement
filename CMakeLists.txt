cmake_minimum_required(VERSION 3.18)

project(cuda_blur LANGUAGES C CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 60 70 75 80 86 89)

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math -O3")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(cuda_blur
    src/main.cu
    src/blur_detection.cu
    src/image_enhancement.cu
    src/utils.cu
    cpu_reference/cpu_blur_detection.c
    cpu_reference/cpu_image_enhancement.c
)

set_target_properties(cuda_blur PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

if (WIN32)
    target_link_libraries(cuda_blur PRIVATE cudart)
else()
    target_link_libraries(cuda_blur PRIVATE cudart m)
endif()
