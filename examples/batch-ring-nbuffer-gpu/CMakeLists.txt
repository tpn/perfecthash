# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(batch-ring-nbuffer-gpu LANGUAGES CXX)
include(CTest)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)

add_library(batch_table STATIC table.cpp)
target_link_libraries(batch_table PUBLIC PerfectHash::PerfectHashOnlineCore
                                         Threads::Threads)
add_library(batch_scatter STATIC scatter.cpp)
set(arch "${CMAKE_SYSTEM_PROCESSOR}")
if(MSVC)
    set(arch "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
elseif(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(arch "${CMAKE_OSX_ARCHITECTURES}")
endif()
set(BATCH_NBUF_ISA BASE CACHE STRING "Scatter ISA: BASE, AVX2 or AVX512")
set_property(CACHE BATCH_NBUF_ISA PROPERTY STRINGS BASE AVX2 AVX512)
if(arch MATCHES "^(x86_64|AMD64|X64|x64|amd64)$")
    if(BATCH_NBUF_ISA STREQUAL "AVX512")
        if(MSVC)
            target_compile_options(batch_scatter PRIVATE /arch:AVX512)
            if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_compile_options(batch_scatter PRIVATE
                    /clang:-mavx512vpopcntdq)
            else()
                target_compile_definitions(batch_scatter PRIVATE NBUF_VPOPCNTDQ=1)
            endif()
        else()
            target_compile_options(batch_scatter PRIVATE
                -mavx2 -mpopcnt -mavx512f -mavx512cd -mavx512vpopcntdq)
        endif()
    elseif(BATCH_NBUF_ISA STREQUAL "AVX2")
        if(MSVC)
            target_compile_options(batch_scatter PRIVATE /arch:AVX2)
        else()
            target_compile_options(batch_scatter PRIVATE -mavx2 -mpopcnt)
        endif()
    elseif(NOT BATCH_NBUF_ISA STREQUAL "BASE")
        message(FATAL_ERROR "Select BASE, AVX2 or AVX512")
    endif()
elseif(NOT arch MATCHES "^(aarch64|ARM64|arm64)$" OR
       NOT BATCH_NBUF_ISA STREQUAL "BASE")
    message(FATAL_ERROR "Select x86-64 or a single ARM64 target with BASE")
endif()

add_executable(batch_nbuffer main.cpp)
target_link_libraries(batch_nbuffer PRIVATE batch_table batch_scatter)
if(BUILD_TESTING)
    add_executable(ring_nbuffer_tests ring_tests.cpp)
    target_link_libraries(ring_nbuffer_tests PRIVATE batch_table batch_scatter)
    add_executable(batch_scatter_parity_tests scatter_tests.cpp)
    target_link_libraries(batch_scatter_parity_tests PRIVATE batch_scatter)
    add_test(NAME ring_nbuffer_tests COMMAND ring_nbuffer_tests)
    add_test(NAME batch_scatter_parity_tests COMMAND batch_scatter_parity_tests)
    add_test(NAME batch_nbuffer_smoke COMMAND batch_nbuffer --keys 8063
             --events 16393 --chunk 257 --epoch-chunks 7 --repeats 1)
    add_test(NAME batch_nbuffer_replay COMMAND ${CMAKE_COMMAND}
             -DPROGRAM=$<TARGET_FILE:batch_nbuffer>
             -P "${CMAKE_CURRENT_SOURCE_DIR}/ReplayTest.cmake")
    set_tests_properties(ring_nbuffer_tests batch_scatter_parity_tests
                         batch_nbuffer_smoke batch_nbuffer_replay
                         PROPERTIES TIMEOUT 180)
endif()

# Auto-detect only with a CUDA SDK. OFF also works on a CPU-only build host.
if(NOT DEFINED BATCH_NBUF_ENABLE_CUDA AND DEFINED ENABLE_CUDA)
    set(BATCH_NBUF_ENABLE_CUDA "${ENABLE_CUDA}")
endif()
if(TARGET PerfectHash::PerfectHashCuda AND
   (NOT DEFINED BATCH_NBUF_ENABLE_CUDA OR BATCH_NBUF_ENABLE_CUDA))
    include(CheckLanguage)
    check_language(CUDA)
endif()
set(default_cuda OFF)
if(TARGET PerfectHash::PerfectHashCuda AND CMAKE_CUDA_COMPILER)
    set(default_cuda ON)
endif()
option(BATCH_NBUF_ENABLE_CUDA "Build CUDA analytics and PTX replay" ${default_cuda})
if(BATCH_NBUF_ENABLE_CUDA)
    if(NOT TARGET PerfectHash::PerfectHashCuda)
        message(FATAL_ERROR "Install PerfectHash with PERFECTHASH_USE_CUDA=ON")
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    get_target_property(solver_version PerfectHash::PerfectHashCuda
                        PERFECTHASH_CUDA_VERSION)
    get_target_property(solver_static_cudart PerfectHash::PerfectHashCuda
                        PERFECTHASH_CUDA_STATIC_RUNTIME)
    if(solver_version AND NOT solver_static_cudart)
        string(REGEX MATCH "^[0-9]+" solver_major "${solver_version}")
        if(NOT CUDAToolkit_VERSION_MAJOR EQUAL solver_major OR
           CUDAToolkit_VERSION VERSION_LESS solver_version)
            message(FATAL_ERROR
                "PerfectHashCuda requires CUDA ${solver_version} or a "
                "newer minor version of the same CUDA major.")
        endif()
    endif()
    add_executable(gpu_nbuffer gpu.cu)
    set_target_properties(gpu_nbuffer PROPERTIES CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
    target_link_libraries(gpu_nbuffer PRIVATE batch_table batch_scatter
        PerfectHash::PerfectHashCuda CUDA::cudart CUDA::cuda_driver)
    if(UNIX)
        set_property(TARGET gpu_nbuffer APPEND PROPERTY BUILD_RPATH
                     "$<TARGET_FILE_DIR:CUDA::cudart>")
    endif()
    if(MSVC)
        target_compile_options(gpu_nbuffer PRIVATE
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-Zc:preprocessor>)
    endif()
    if(BUILD_TESTING)
        add_test(NAME gpu_nbuffer_tests COMMAND gpu_nbuffer --test)
        set_tests_properties(gpu_nbuffer_tests PROPERTIES LABELS cuda
            SKIP_RETURN_CODE 77 RESOURCE_LOCK cuda_gpu TIMEOUT 300)
    endif()
endif()

if(WIN32)
    # Refresh SDK DLLs even if only the installed SDK has changed.
    set(dlls "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
    if(TARGET PerfectHash::PerfectHashCuda)
        list(APPEND dlls "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
    endif()
    set(bin_dir "$<TARGET_FILE_DIR:batch_nbuffer>")
    add_custom_target(stage_batch_runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "${bin_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${dlls} "${bin_dir}"
        DEPENDS ${dlls} VERBATIM)
    add_dependencies(batch_table stage_batch_runtime)
endif()
