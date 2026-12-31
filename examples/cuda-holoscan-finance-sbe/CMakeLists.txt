# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(cuda-holoscan-finance-sbe LANGUAGES CXX CUDA)
include(CTest)
find_package(CUDAToolkit 11.3 REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)
option(PH_HOLOSCAN_WITH_SDK "Build Holoscan SDK Operator target" OFF)
set(CUCO_ROOT "" CACHE PATH "Optional cuCollections source directory")

if(NOT TARGET PerfectHash::PerfectHashCuda)
    message(FATAL_ERROR "Use a PerfectHash SDK built with PERFECTHASH_USE_CUDA=ON")
endif()
get_target_property(sdk_cuda PerfectHash::PerfectHashCuda PERFECTHASH_CUDA_VERSION)
get_target_property(sdk_static_cudart PerfectHash::PerfectHashCuda
                    PERFECTHASH_CUDA_STATIC_RUNTIME)
if(NOT sdk_cuda OR sdk_cuda VERSION_LESS 11.2)
    message(FATAL_ERROR "Build the PerfectHash SDK with CUDA 11.2+ for stream-ordered allocation")
endif()
if(NOT sdk_static_cudart)
    string(REGEX MATCH "^[0-9]+" sdk_major "${sdk_cuda}")
    if(NOT sdk_major STREQUAL "${CUDAToolkit_VERSION_MAJOR}" OR
       CUDAToolkit_VERSION VERSION_LESS sdk_cuda)
        message(FATAL_ERROR "Use a compatible CUDA toolkit for SDK ${sdk_cuda}")
    endif()
endif()
include(CheckSourceCompiles)
set(CMAKE_REQUIRED_LIBRARIES PerfectHash::PerfectHashCuda CUDA::cudart)
unset(PH_SBE_DEVICE_API CACHE)
check_source_compiles(CXX [=[
    #include <PerfectHash/PerfectHashOnlineJit.h>
    #if !__has_include(<PerfectHash/PerfectHashCudaDeviceView.cuh>)
    #error Missing device view
    #endif
    int main() {
        auto volatile create = &PhOnlineJitCreateTableFromDeviceKeys64Ex;
        auto volatile query = &PhOnlineJitGetCudaDeviceTable;
        auto volatile release = &PhOnlineJitReleaseCudaTable;
        return !(create && query && release);
    }
]=] PH_SBE_DEVICE_API)
if(NOT PH_SBE_DEVICE_API)
    message(FATAL_ERROR "Rebuild the CUDA SDK with the device-key API and PerfectHashCudaDeviceView.cuh")
endif()

add_library(sbe_pipeline STATIC sbe_router_pipeline.cu)
target_include_directories(sbe_pipeline PUBLIC include)
target_link_libraries(sbe_pipeline PUBLIC PerfectHash::PerfectHashCuda CUDA::cudart)
target_compile_features(sbe_pipeline PUBLIC cxx_std_17 PRIVATE cuda_std_17)
set_target_properties(sbe_pipeline PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_compile_options(sbe_pipeline PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
if(MSVC)
    target_compile_options(sbe_pipeline PRIVATE -Xcompiler=/Zc:preprocessor)
endif()
if(CUCO_ROOT)
    if(NOT EXISTS "${CUCO_ROOT}/include/cuco/static_map.cuh")
        message(FATAL_ERROR "CUCO_ROOT must contain include/cuco/static_map.cuh")
    endif()
    target_include_directories(sbe_pipeline PRIVATE "${CUCO_ROOT}/include")
    target_compile_definitions(sbe_pipeline PUBLIC PH_WITH_CUCO)
    target_compile_options(sbe_pipeline PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
endif()

add_executable(finance_sbe main.cpp benchmark.cpp validation.cpp reference.cpp)
target_link_libraries(finance_sbe PRIVATE sbe_pipeline)
if(MSVC)
    target_compile_options(finance_sbe PRIVATE /fp:precise)
else()
    target_compile_options(finance_sbe PRIVATE -ffp-contract=off)
endif()

if(PH_HOLOSCAN_WITH_SDK)
    find_package(holoscan 5 CONFIG REQUIRED)
    add_library(holoscan_sbe INTERFACE)
    target_link_libraries(holoscan_sbe INTERFACE sbe_pipeline holoscan::core)
    target_compile_features(holoscan_sbe INTERFACE cxx_std_20)
    if(BUILD_TESTING)
        add_executable(holoscan_sbe_smoke sdk_smoke.cpp)
        target_link_libraries(holoscan_sbe_smoke PRIVATE holoscan_sbe holoscan::testing)
    endif()
endif()

if(WIN32)
    set(runtime "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
    set(runtime_name "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll")
    if(CUDAToolkit_VERSION_MAJOR EQUAL 11)
        set(runtime_name "cudart64_110.dll")
    endif()
    set(runtime_arch x64)
    if(MSVC_CXX_ARCHITECTURE_ID STREQUAL "ARM64" OR
       (NOT MSVC_CXX_ARCHITECTURE_ID AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$"))
        set(runtime_arch arm64)
    endif()
    foreach(dir IN ITEMS "${CUDAToolkit_BIN_DIR}/${runtime_arch}"
                         "${CUDAToolkit_BIN_DIR}")
        set(dll "${dir}/${runtime_name}")
        if(EXISTS "${dll}")
            list(APPEND runtime "${dll}")
            break()
        endif()
    endforeach()
    add_custom_target(sbe_runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:finance_sbe>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${runtime} "$<TARGET_FILE_DIR:finance_sbe>"
        DEPENDS ${runtime} VERBATIM)
    add_dependencies(finance_sbe sbe_runtime)
elseif(UNIX)
    set_property(TARGET finance_sbe APPEND PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")
endif()

if(BUILD_TESTING)
    function(sbe_test name)
        add_test(NAME ${name} COMMAND ${ARGN})
        set_tests_properties(${name} PROPERTIES LABELS cuda RESOURCE_LOCK cuda_gpu
            SKIP_RETURN_CODE 77 TIMEOUT 180)
    endfunction()
    sbe_test(sbe.equities finance_sbe --test)
    sbe_test(sbe.options finance_sbe --test --options-roots 4)
    if(PH_HOLOSCAN_WITH_SDK)
        sbe_test(sbe.operator holoscan_sbe_smoke)
    endif()
endif()
