# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(wide-keys LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)

option(WIDE_KEYS_ABSL "Compare with Abseil and XXH3" OFF)
option(WIDE_KEYS_CUDA "Benchmark device_view128 and cuco" OFF)

add_executable(wide-cpu cpu.cpp)
target_compile_features(wide-cpu PRIVATE cxx_std_17)
target_link_libraries(wide-cpu PRIVATE PerfectHash::PerfectHashOnlineCore)
if(WIDE_KEYS_ABSL)
    find_package(absl CONFIG REQUIRED)
    find_path(XXHASH_PATH xxhash.h REQUIRED)
    target_include_directories(wide-cpu PRIVATE "${XXHASH_PATH}")
    target_compile_definitions(wide-cpu PRIVATE PH_BENCH_ABSL)
    target_link_libraries(wide-cpu PRIVATE absl::flat_hash_map)
endif()
if(BUILD_TESTING)
    add_test(NAME wide.cpu COMMAND wide-cpu)
endif()

if(WIDE_KEYS_CUDA)
    enable_language(CUDA)
    find_path(CUCO_PATH cuco/static_set.cuh HINTS "${CUCO_ROOT}/include" REQUIRED)
    add_executable(wide-gpu gpu.cu)
    set_target_properties(wide-gpu PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_features(wide-gpu PRIVATE cuda_std_17)
    target_compile_options(wide-gpu PRIVATE
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>)
    target_include_directories(wide-gpu PRIVATE "${CUCO_PATH}")
    target_link_libraries(wide-gpu PRIVATE PerfectHash::PerfectHashOnlineCore
                                           PerfectHash::PerfectHashCuda)
    if(BUILD_TESTING)
        add_test(NAME wide.gpu COMMAND wide-gpu)
    endif()
endif()

if(WIN32)
    set(runtime_files "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
    if(WIDE_KEYS_CUDA)
        find_package(CUDAToolkit REQUIRED)
        if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            target_compile_options(wide-gpu PRIVATE -Xcompiler=/Zc:preprocessor)
        endif()
        set(runtime_name "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll")
        if(CUDAToolkit_VERSION_MAJOR EQUAL 11)
            set(runtime_name "cudart64_110.dll")
        endif()
        set(runtime_arch x64)
        if(MSVC_CXX_ARCHITECTURE_ID STREQUAL "ARM64" OR
           (NOT MSVC_CXX_ARCHITECTURE_ID AND
            CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$"))
            set(runtime_arch arm64)
        endif()
        find_file(WIDE_CUDART_DLL "${runtime_name}" REQUIRED NO_DEFAULT_PATH
            PATHS "${CUDAToolkit_BIN_DIR}/${runtime_arch}" "${CUDAToolkit_BIN_DIR}")
        list(APPEND runtime_files "$<TARGET_FILE:PerfectHash::PerfectHashCuda>"
             "${WIDE_CUDART_DLL}")
    endif()
    # Both executables use the same output directory.
    add_custom_target(wide-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:wide-cpu>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${runtime_files} "$<TARGET_FILE_DIR:wide-cpu>"
        DEPENDS ${runtime_files}
        VERBATIM)
    add_dependencies(wide-cpu wide-runtime)
    if(WIDE_KEYS_CUDA)
        add_dependencies(wide-gpu wide-runtime)
    endif()
endif()
