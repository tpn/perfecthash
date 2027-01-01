# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    project(cpp-cuda-device-view-join-remap LANGUAGES CXX CUDA)
    include(CTest)
    find_package(CUDAToolkit 11.3 REQUIRED)
    find_package(PerfectHash CONFIG REQUIRED)
endif()

if(NOT TARGET PerfectHash::PerfectHashCuda)
    message(FATAL_ERROR "Use a PerfectHash SDK built with PERFECTHASH_USE_CUDA=ON")
endif()

function(check_join_sdk target config)
    # Older CUDA-enabled SDKs exposed the solver without the device-key API.
    include(CheckSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
    if(CMAKE_CXX_COMPILER_LOADED)
        set(language CXX)
        set(CMAKE_CXX_STANDARD 17)
    else()
        # An embedding C and CUDA project may have no host C++ target.
        set(language CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    endif()
    set(runtime CUDA::cudart)
    get_target_property(runtime_alias CUDA::cudart ALIASED_TARGET)
    if(runtime_alias)
        set(runtime "${runtime_alias}")
    endif()
    set(CMAKE_REQUIRED_LIBRARIES "${target}" "${runtime}")
    unset(PH_JOIN_HAS_DEVICE_KEYS CACHE)
    check_source_compiles(${language} [=[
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
    ]=] PH_JOIN_HAS_DEVICE_KEYS)
    cmake_pop_check_state()
    if(NOT PH_JOIN_HAS_DEVICE_KEYS)
        message(FATAL_ERROR "The join example requires PerfectHashCudaDeviceView.cuh "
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

get_target_property(_join_imported PerfectHash::PerfectHashCuda IMPORTED)
if(_join_imported)
    get_target_property(_join_sdk PerfectHash::PerfectHashCuda ALIASED_TARGET)
    if(NOT _join_sdk)
        set(_join_sdk PerfectHash::PerfectHashCuda)
    endif()
    if(WIN32)
        include("${CMAKE_CURRENT_LIST_DIR}/cmake/CheckDeviceDll.cmake")
    endif()
    if(CMAKE_CONFIGURATION_TYPES)
        foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
            check_join_sdk("${_join_sdk}" "${config}")
        endforeach()
    else()
        check_join_sdk("${_join_sdk}" "${CMAKE_BUILD_TYPE}")
    endif()
endif()

set(example cpp-cuda-device-view-join-remap)
add_executable(${example} src/main.cu)
target_link_libraries(${example} PRIVATE PerfectHash::PerfectHashCuda CUDA::cudart)
set_target_properties(${example} PROPERTIES
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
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
    foreach(header static_map.cuh static_set.cuh)
        if(NOT EXISTS "${CUCO_ROOT}/include/cuco/${header}")
            message(FATAL_ERROR "Missing ${CUCO_ROOT}/include/cuco/${header}")
        endif()
    endforeach()
    target_include_directories(${example} PRIVATE "${CUCO_ROOT}/include")
    target_compile_definitions(${example} PRIVATE JOIN_WITH_CUCO)
    target_compile_options(${example} PRIVATE
        $<$<CUDA_COMPILER_ID:NVIDIA>:--extended-lambda>)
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
    if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(${example} PRIVATE -Xcompiler=/Zc:preprocessor)
    endif()
    set(runtime_files "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
    # Parent builds manage the toolkit runtime for their executables.
    if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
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
    endif()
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
    add_test(NAME perfecthash.cuda.join_remap
        COMMAND ${example} --keys 4096 --probes 8193 --dense --repeats 1)
    add_test(NAME perfecthash.cuda.join_remap_global
        COMMAND ${example} --keys 101 --probes 257 --hit-rate 0 --stage global --repeats 1)
    add_test(NAME perfecthash.cuda.join_remap_shared
        COMMAND ${example} --keys 4096 --probes 4111 --stage shared --hit-rate 100 --repeats 1)
    add_test(NAME perfecthash.cuda.join_remap_partitions
        COMMAND ${example} --keys 4096 --probes 65537 --op join --zipf
            --method sweep --window 8193 --partitions 32 --repeats 1)
    add_test(NAME perfecthash.cuda.join_remap_bulk
        COMMAND ${example} --keys 4096 --probes 65537 --op remap --hit-rate 100
            --method bulk --partitions 64 --repeats 1)
    set(join_tests perfecthash.cuda.join_remap_partitions
        perfecthash.cuda.join_remap_bulk perfecthash.cuda.join_remap perfecthash.cuda.join_remap_global
        perfecthash.cuda.join_remap_shared)
    find_package(Python3 3.7 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME perfecthash.cuda.join_remap_columns
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_columns.py"
                    "$<TARGET_FILE:${example}>" $<$<BOOL:${CUCO_ROOT}>:--cuco>)
        list(APPEND join_tests perfecthash.cuda.join_remap_columns)
    endif()
    set_tests_properties(${join_tests} PROPERTIES
        LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()
