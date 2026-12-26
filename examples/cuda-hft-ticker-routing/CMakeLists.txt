# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

project(cuda-hft-ticker-routing LANGUAGES CXX CUDA)
include(CTest)
find_package(CUDAToolkit 11.3 REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)

if(NOT TARGET PerfectHash::PerfectHashCuda)
    message(FATAL_ERROR "Use a PerfectHash SDK built with PERFECTHASH_USE_CUDA=ON")
endif()

# A newer SDK can import symbols missing from an older toolkit DLL
# even within the same CUDA major version.
get_target_property(sdk_cuda PerfectHash::PerfectHashCuda PERFECTHASH_CUDA_VERSION)
string(REGEX MATCH "^[0-9]+" sdk_major "${sdk_cuda}")
if(NOT sdk_major STREQUAL "${CUDAToolkit_VERSION_MAJOR}" OR
   CUDAToolkit_VERSION VERSION_LESS sdk_cuda OR sdk_cuda VERSION_LESS 11.2)
    message(FATAL_ERROR "Use a compatible CUDA toolkit for the SDK (${sdk_cuda})")
endif()

function(check_hft_sdk target config)
    # Older CUDA-enabled SDKs exposed the solver without the device-key API.
    include(CheckSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
    set(CMAKE_CXX_STANDARD 17)
    set(runtime CUDA::cudart)
    get_target_property(runtime_alias CUDA::cudart ALIASED_TARGET)
    if(runtime_alias)
        set(runtime "${runtime_alias}")
    endif()
    set(CMAKE_REQUIRED_LIBRARIES "${target}" "${runtime}")
    unset(PH_HFT_HAS_DEVICE_KEYS CACHE)
    check_source_compiles(CXX [=[
        #include <PerfectHash/PerfectHashOnlineJit.h>
        #if !__has_include(<PerfectHash/PerfectHashCudaDeviceView.cuh>)
        #error Missing device view
        #endif
        int main() {
            auto volatile Create = &PhOnlineJitCreateTableFromDeviceKeys64Ex;
            auto volatile Query = &PhOnlineJitGetCudaDeviceTable;
            auto volatile Release = &PhOnlineJitReleaseCudaTable;
            return !(Create && Query && Release);
        }
    ]=] PH_HFT_HAS_DEVICE_KEYS)
    cmake_pop_check_state()
    if(NOT PH_HFT_HAS_DEVICE_KEYS)
        message(FATAL_ERROR "The HFT example requires PerfectHashCudaDeviceView.cuh "
            "and a linkable PerfectHashCuda device-key API. Rebuild the CUDA SDK.")
    endif()
    if(WIN32)
        # Query the imported target so CMake applies its configuration map.
        set(location LOCATION)
        if(NOT config STREQUAL "")
            string(TOUPPER "LOCATION_${config}" location)
        endif()
        get_target_property(dll "${target}" "${location}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${dll}")
        ph_check_device_dll("${dll}" valid)
        if(NOT valid)
            message(FATAL_ERROR "Cannot verify device-key exports in ${dll}. "
                "Use a matching CUDA SDK and dumpbin or objdump.")
        endif()
    endif()
endfunction()

if(WIN32)
    include(cmake/CheckDeviceDll.cmake)
endif()
if(CMAKE_CONFIGURATION_TYPES)
    foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
        check_hft_sdk(PerfectHash::PerfectHashCuda "${config}")
    endforeach()
else()
    check_hft_sdk(PerfectHash::PerfectHashCuda "${CMAKE_BUILD_TYPE}")
endif()

# Check the system-scope operations used on both sides of the mapped ring.
include(CheckSourceCompiles)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED YES)
unset(PH_HFT_HAS_ATOMIC_REF CACHE)
check_source_compiles(CUDA [=[
    #include <cuda/atomic>
    #include <cstdint>
    __host__ __device__ void transfer(std::uint64_t &value) {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system> ref(value);
        ref.store(ref.load(cuda::std::memory_order_acquire),
                  cuda::std::memory_order_release);
    }
    int main() { return 0; }
]=] PH_HFT_HAS_ATOMIC_REF)
if(NOT PH_HFT_HAS_ATOMIC_REF)
    message(FATAL_ERROR "Use a CUDA toolkit with system-scope cuda::atomic_ref")
endif()

set(example cuda-hft-check)
add_executable(${example} src/main.cu)
target_link_libraries(${example} PRIVATE PerfectHash::PerfectHashCuda
    PerfectHash::PerfectHashOnlineCore CUDA::cudart)
target_compile_options(${example} PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false>
    $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-ffp-contract=off>)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    if(MSVC)
        target_compile_options(${example} PRIVATE -Xcompiler=/fp:precise)
    else()
        target_compile_options(${example} PRIVATE -Xcompiler=-ffp-contract=off)
    endif()
endif()
set_target_properties(${example} PROPERTIES
    CUDA_RUNTIME_LIBRARY Shared
)

if(UNIX)
    # nvcc treats its toolkit library directory as implicit. A separate
    # toolkit can be outside the system dynamic loader search path.
    set_property(TARGET ${example} APPEND PROPERTY BUILD_RPATH
        "$<TARGET_FILE_DIR:CUDA::cudart>")
endif()

if(CUCO_ROOT)
    # Recheck the requested checkout on every configure, including switches
    # between cuCollections revisions in the same build directory.
    if(NOT EXISTS "${CUCO_ROOT}/include/cuco/static_map.cuh")
        message(FATAL_ERROR "Missing ${CUCO_ROOT}/include/cuco/static_map.cuh")
    endif()
    target_include_directories(${example} PRIVATE "${CUCO_ROOT}/include")
    target_compile_definitions(${example} PRIVATE HFT_WITH_CUCO)
    target_compile_options(${example} PRIVATE
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>)
    if(CCCL_ROOT)
        foreach(header cub/cub/cub.cuh thrust/thrust/iterator/counting_iterator.h
                       libcudacxx/include/cuda/std/cstddef)
            if(NOT EXISTS "${CCCL_ROOT}/${header}")
                message(FATAL_ERROR "Missing ${CCCL_ROOT}/${header}")
            endif()
        endforeach()
        target_include_directories(${example} BEFORE PRIVATE
            "${CCCL_ROOT}/cub" "${CCCL_ROOT}/thrust"
            "${CCCL_ROOT}/libcudacxx/include")
    endif()
endif()

if(WIN32)
    target_compile_definitions(${example} PRIVATE NOMINMAX)
    if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(${example} PRIVATE -Xcompiler=/Zc:preprocessor)
    endif()
    set(runtime_files "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
    list(APPEND runtime_files "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
    set(runtime_name "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll")
    if(CUDAToolkit_VERSION_MAJOR EQUAL 11)
        set(runtime_name "cudart64_110.dll")
    endif()
    set(runtime_arch x64)
    if(MSVC_CXX_ARCHITECTURE_ID STREQUAL "ARM64" OR
       (NOT MSVC_CXX_ARCHITECTURE_ID AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$"))
        set(runtime_arch arm64)
    endif()
    foreach(dir IN ITEMS "${CUDAToolkit_BIN_DIR}/${runtime_arch}" "${CUDAToolkit_BIN_DIR}")
        if(EXISTS "${dir}/${runtime_name}")
            list(APPEND runtime_files "${dir}/${runtime_name}")
            break()
        endif()
    endforeach()
    # Restore a removed or updated DLL even when no relink is needed.
    add_custom_target(${example}-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${example}>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${runtime_files} "$<TARGET_FILE_DIR:${example}>"
        DEPENDS ${runtime_files}
        VERBATIM)
    add_dependencies(${example} ${example}-runtime)
endif()

if(BUILD_TESTING)
    add_test(NAME cuda-hft-check COMMAND ${example} --options-roots 100)
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    set(smoke ${example})
    if(Python3_Interpreter_FOUND)
        set(smoke "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_csv.py"
            "$<TARGET_FILE:${example}>")
    endif()
    add_test(NAME cuda-hft-bench-smoke COMMAND ${smoke}
        --batch --options-roots 10 --probes 4097 --repeats 1)
    add_test(NAME cuda-hft-packet-smoke COMMAND ${smoke}
        --packets --options-roots 10 --packet-count 1027)
    set_tests_properties(cuda-hft-check cuda-hft-bench-smoke cuda-hft-packet-smoke PROPERTIES
        ENVIRONMENT "CUDA_LAUNCH_BLOCKING=0"
        LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()
