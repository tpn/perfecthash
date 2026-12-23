# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(cpp-cuda-rawdog-ptx-star-join LANGUAGES CXX CUDA)
include(CTest)
find_package(CUDAToolkit REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)
if(NOT TARGET PerfectHash::PerfectHashCuda)
    message(FATAL_ERROR "Build the PerfectHash SDK with PERFECTHASH_USE_CUDA=ON")
endif()

add_executable(star-join main.cu)
set_target_properties(star-join PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
    CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(star-join PRIVATE PerfectHash::PerfectHashOnlineCore
    CUDA::cudart CUDA::cuda_driver CUDA::nvrtc)
if(UNIX)
    set_property(TARGET star-join APPEND PROPERTY BUILD_RPATH
        "$<TARGET_FILE_DIR:CUDA::cudart>")
endif()
if(CUCO_ROOT)
    target_include_directories(star-join PRIVATE "${CUCO_ROOT}/include")
    target_compile_definitions(star-join PRIVATE STAR_WITH_CUCO)
    target_compile_options(star-join PRIVATE $<$<CUDA_COMPILER_ID:NVIDIA>:--extended-lambda>)
endif()

if(BUILD_TESTING)
    set(hit_trial first)
    set(half_trial warm)
    set(filter_trial profile)
    foreach(size 4096 2097152)
        foreach(mode hit half filter)
            add_test(NAME star_${size}_${mode}
                COMMAND star-join 1000003 ${size} ${mode} 2 ${${mode}_trial})
            set_tests_properties(star_${size}_${mode} PROPERTIES
                ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=1"
                LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77)
        endforeach()
    endforeach()
endif()
