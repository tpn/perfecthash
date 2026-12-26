# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(cuda-dictionary-microbench LANGUAGES CXX CUDA)
include(CTest)
find_package(CUDAToolkit 11.3 REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)

if(NOT TARGET PerfectHash::PerfectHashCuda)
    message(FATAL_ERROR "Rebuild the SDK with PERFECTHASH_USE_CUDA=ON")
endif()
include(CheckCXXSourceCompiles)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_REQUIRED_LIBRARIES PerfectHash::PerfectHashCuda CUDA::cudart)
unset(HAVE_DICTIONARY_SDK CACHE)
check_cxx_source_compiles([=[
    #include <PerfectHash/PerfectHashCudaDeviceView.cuh>
    int main() {
        auto volatile create = &PhOnlineJitCreateTableFromDeviceKeys64Ex;
        return !create;
    }
]=] HAVE_DICTIONARY_SDK)
if(NOT HAVE_DICTIONARY_SDK)
    message(FATAL_ERROR "Install a CUDA SDK with PerfectHashCudaDeviceView.cuh "
        "and PhOnlineJitCreateTableFromDeviceKeys64Ex")
endif()

set(app cuda-dictionary-microbench)
add_executable(${app} main.cu)
target_link_libraries(${app} PRIVATE PerfectHash::PerfectHashOnlineCore
    PerfectHash::PerfectHashCuda CUDA::cudart)
set_target_properties(${app} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
    CUDA_RUNTIME_LIBRARY Shared)
target_compile_options(${app} PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false>
    $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<CONFIG:Release,RelWithDebInfo>>:-lineinfo>)
if(MSVC)
    target_compile_options(${app} PRIVATE
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=/fp:precise,-Zc:preprocessor>)
else()
    target_compile_options(${app} PRIVATE
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-ffp-contract=off>
        $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-ffp-contract=off>)
endif()
if(UNIX)
    set_property(TARGET ${app} APPEND PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")
endif()
if(WIN32)
    add_custom_command(TARGET ${app} POST_BUILD COMMAND ${CMAKE_COMMAND} -E
        copy_if_different "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
        "$<TARGET_FILE:PerfectHash::PerfectHashCuda>" "$<TARGET_FILE_DIR:${app}>")
endif()

set(CUCO_ROOT "" CACHE PATH "Optional local cuCollections checkout")
set(CCCL_ROOT "" CACHE PATH "Optional CCCL checkout for cuCollections")
if(CUCO_ROOT)
    if(NOT EXISTS "${CUCO_ROOT}/include/cuco/static_map.cuh")
        message(FATAL_ERROR "Missing cuco/static_map.cuh under CUCO_ROOT/include")
    endif()
    target_include_directories(${app} PRIVATE "${CUCO_ROOT}/include")
    target_compile_definitions(${app} PRIVATE WITH_CUCO)
    target_compile_options(${app} PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>)
    if(CCCL_ROOT)
        foreach(header cub/cub/cub.cuh thrust/thrust/iterator/counting_iterator.h
                       libcudacxx/include/cuda/std/cstddef)
            if(NOT EXISTS "${CCCL_ROOT}/${header}")
                message(FATAL_ERROR "Missing ${CCCL_ROOT}/${header}")
            endif()
        endforeach()
        target_include_directories(${app} BEFORE PRIVATE "${CCCL_ROOT}/cub"
            "${CCCL_ROOT}/thrust" "${CCCL_ROOT}/libcudacxx/include")
    endif()
endif()

if(BUILD_TESTING)
    add_test(NAME dictionary.check COMMAND ${app} --check --options-roots 4
        --queries 8193 --miss 50 --zipf --repeats 1)
    add_test(NAME dictionary.smoke COMMAND ${app} --method packed --equities
        --queries 4096 --repeats 2)
    set_tests_properties(dictionary.check dictionary.smoke PROPERTIES
        ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0"
        SKIP_RETURN_CODE 77 LABELS cuda RESOURCE_LOCK cuda_gpu TIMEOUT 180)
endif()
