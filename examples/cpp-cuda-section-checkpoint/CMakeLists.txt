# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    project(cpp-cuda-section-checkpoint LANGUAGES CXX CUDA)
    include(CTest)
    find_package(CUDAToolkit REQUIRED)
    find_package(PerfectHash CONFIG REQUIRED)
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT TARGET PerfectHash::PerfectHashCuda)
    message(FATAL_ERROR "Use a Linux PerfectHash SDK with CUDA and nvCOMP enabled")
endif()

# The executable and the SDK share one CUDA runtime when linked dynamically.
# An older minor runtime can lack APIs used by the installed solver and decoder.
get_target_property(sdk_cuda PerfectHash::PerfectHashCuda PERFECTHASH_CUDA_VERSION)
get_target_property(sdk_static_cudart PerfectHash::PerfectHashCuda
                    PERFECTHASH_CUDA_STATIC_RUNTIME)
if(NOT sdk_static_cudart)
    string(REGEX MATCH "^[0-9]+" sdk_major "${sdk_cuda}")
    if(NOT sdk_major STREQUAL "${CUDAToolkit_VERSION_MAJOR}" OR
       CUDAToolkit_VERSION VERSION_LESS sdk_cuda)
        message(FATAL_ERROR "PerfectHashCuda requires CUDA ${sdk_cuda} or a newer "
            "minor version of the same CUDA major")
    endif()
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_path(NVCOMP_INCLUDE_DIR nvcomp/bitcomp.h
    PATH_SUFFIXES libnvcomp5-dev-cuda-${CUDAToolkit_VERSION_MAJOR} REQUIRED)
find_library(NVCOMP_LIBRARY NAMES nvcomp libnvcomp.so.5
    PATH_SUFFIXES libnvcomp5-cuda-${CUDAToolkit_VERSION_MAJOR} REQUIRED)

set(example cpp-cuda-section-checkpoint)
add_executable(${example} main.cpp checkpoint.cpp table.cu kernels.cu)
target_compile_features(${example} PRIVATE cxx_std_17 cuda_std_17)
target_include_directories(${example} PRIVATE "${NVCOMP_INCLUDE_DIR}")
target_link_libraries(${example} PRIVATE PerfectHash::PerfectHashCuda
    CUDA::cudart OpenMP::OpenMP_CXX "${NVCOMP_LIBRARY}")
set_target_properties(${example} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
set_property(TARGET ${example} APPEND PROPERTY BUILD_RPATH
    "$<TARGET_FILE_DIR:CUDA::cudart>")

if(BUILD_TESTING)
    add_test(NAME ${example}.roundtrip COMMAND ${example} --self-test)
    set_tests_properties(${example}.roundtrip PROPERTIES
        LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()
