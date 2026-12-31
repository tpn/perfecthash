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
    find_package(Python3 3.7 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME wide.exhaustion
                 COMMAND "${Python3_EXECUTABLE}"
                         "${CMAKE_CURRENT_SOURCE_DIR}/check_exhaustion.py"
                         "$<TARGET_FILE:wide-cpu>")
        set_tests_properties(wide.exhaustion PROPERTIES TIMEOUT 120)
    endif()
endif()

if(WIDE_KEYS_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    get_target_property(solver_version PerfectHash::PerfectHashCuda
                        PERFECTHASH_CUDA_VERSION)
    get_target_property(solver_static_cudart PerfectHash::PerfectHashCuda
                        PERFECTHASH_CUDA_STATIC_RUNTIME)
    if(solver_version)
        if(NOT solver_static_cudart)
            include(CheckCudaVersion.cmake)
        endif()
        if(BUILD_TESTING)
            # Exercise the shared-runtime check, and a solver requiring
            # the next minor version of the selected toolkit.
            math(EXPR next_minor "${CUDAToolkit_VERSION_MINOR} + 1")
            set(newer "${CUDAToolkit_VERSION_MAJOR}.${next_minor}")
            set(checked_versions "${newer}")
            if(NOT solver_static_cudart)
                list(PREPEND checked_versions "${solver_version}")
            endif()
            foreach(version IN LISTS checked_versions)
                add_test(NAME wide.cuda-version.${version}
                    COMMAND "${CMAKE_COMMAND}"
                        "-Dsolver_version=${version}"
                        "-DCUDAToolkit_VERSION=${CUDAToolkit_VERSION}"
                        "-DCUDAToolkit_VERSION_MAJOR=${CUDAToolkit_VERSION_MAJOR}"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/CheckCudaVersion.cmake")
            endforeach()
            set_tests_properties(wide.cuda-version.${newer} PROPERTIES
                PASS_REGULAR_EXPRESSION "PerfectHashCuda requires CUDA")
        endif()
    endif()
    if(CUCO_ROOT)
        set(CUCO_PATH "${CUCO_ROOT}/include")
        if(NOT EXISTS "${CUCO_PATH}/cuco/static_set.cuh")
            message(FATAL_ERROR "Missing ${CUCO_PATH}/cuco/static_set.cuh")
        endif()
    else()
        find_path(CUCO_PATH cuco/static_set.cuh REQUIRED)
    endif()
    add_executable(wide-gpu gpu.cu)
    set_target_properties(wide-gpu PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_features(wide-gpu PRIVATE cuda_std_17)
    target_compile_options(wide-gpu PRIVATE
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>)
    target_include_directories(wide-gpu PRIVATE "${CUCO_PATH}")
    if(CCCL_ROOT)
        foreach(header cub/cub/cub.cuh thrust/thrust/iterator/counting_iterator.h
                       libcudacxx/include/cuda/std/cstddef)
            if(NOT EXISTS "${CCCL_ROOT}/${header}")
                message(FATAL_ERROR "Missing ${CCCL_ROOT}/${header}")
            endif()
        endforeach()
        target_include_directories(wide-gpu BEFORE PRIVATE
            "${CCCL_ROOT}/cub" "${CCCL_ROOT}/thrust"
            "${CCCL_ROOT}/libcudacxx/include")
    endif()
    target_link_libraries(wide-gpu PRIVATE PerfectHash::PerfectHashOnlineCore
                                           PerfectHash::PerfectHashCuda)
    if(UNIX)
        set_property(TARGET wide-gpu APPEND PROPERTY BUILD_RPATH
                     "$<TARGET_FILE_DIR:CUDA::cudart>")
    endif()
    if(BUILD_TESTING)
        add_test(NAME wide.gpu COMMAND wide-gpu)
        set_tests_properties(wide.gpu PROPERTIES RESOURCE_LOCK wide_gpu)
        if(Python3_Interpreter_FOUND)
            add_test(NAME wide.gpu.exhaustion
                     COMMAND "${Python3_EXECUTABLE}"
                             "${CMAKE_CURRENT_SOURCE_DIR}/check_exhaustion.py"
                             --gpu "$<TARGET_FILE:wide-gpu>")
            set_tests_properties(wide.gpu.exhaustion PROPERTIES
                RESOURCE_LOCK wide_gpu TIMEOUT 120)
        endif()
    endif()
endif()

if(WIN32)
    set(runtime_files "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
    if(WIDE_KEYS_CUDA)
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
        unset(WIDE_CUDART_DLL CACHE)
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
