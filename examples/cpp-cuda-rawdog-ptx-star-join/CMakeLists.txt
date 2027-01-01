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
    function(add_star_join_test name facts size mode trial)
        add_test(NAME ${name}
            COMMAND star-join ${facts} ${size} ${mode} 2 ${trial} compare)
        set_tests_properties(${name} PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=1"
            LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77)
    endfunction()

    foreach(size 4096 2097152)
        add_star_join_test(star_${size}_hit 1000003 ${size} hit first)
        add_star_join_test(star_${size}_half 1000003 ${size} half warm)
        add_star_join_test(star_${size}_filter 1000003 ${size} filter profile)
    endforeach()

    # Exercise partial tiles and several producer buffer rotations.
    add_star_join_test(star_one 1 4096 uniform1 first)
    add_star_join_test(star_tile_tail 1025 4096 uniform5 first)
    add_star_join_test(star_sparse 1000033 4096 uniform1 first)
    add_star_join_test(star_clustered 2000003 2097152 clustered25 first)
    add_star_join_test(star_clustered_half 1000001 4096 clustered50 first)
    add_star_join_test(star_dense 1000001 4096 uniform100 first)

    # Compact payloads start at 2^22 facts for 4096-key dimensions.
    add_star_join_test(star_4096_below_compact_half 4194303 4096 half warm)
    add_star_join_test(star_4096_compact_hit 4194304 4096 hit first)
    add_star_join_test(star_4096_compact_half 4194304 4096 half warm)
    add_star_join_test(star_4096_compact_filter 4194304 4096 filter profile)
    add_star_join_test(star_4096_compact_half_tail 4194305 4096 half warm)
endif()
