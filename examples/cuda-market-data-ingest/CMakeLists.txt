# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(cuda-market-data-ingest LANGUAGES CXX)
include(CTest)
include(CheckLanguage)
include(CheckCXXSymbolExists)
find_package(PerfectHash CONFIG REQUIRED)
find_package(Threads REQUIRED)

option(PH_INGEST_WITH_IBVERBS "Enable optional libibverbs RoCE zero-copy transport" OFF)
check_language(CUDA)
set(cuda_default OFF)
if(CMAKE_CUDA_COMPILER)
    set(cuda_default ON)
endif()
option(PH_INGEST_CUDA "Build CompactPilot GPU routing" ${cuda_default})
if(PH_INGEST_CUDA)
    if(NOT TARGET PerfectHash::PerfectHashCuda)
        message(FATAL_ERROR "Install a PerfectHash SDK with PERFECTHASH_USE_CUDA=ON or set PH_INGEST_CUDA=OFF")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit 11.3 REQUIRED)
    get_target_property(sdk_cuda PerfectHash::PerfectHashCuda PERFECTHASH_CUDA_VERSION)
    get_target_property(sdk_static_cudart PerfectHash::PerfectHashCuda
                        PERFECTHASH_CUDA_STATIC_RUNTIME)
    string(REGEX MATCH "^[0-9]+" sdk_major "${sdk_cuda}")
    if(NOT sdk_cuda OR sdk_cuda VERSION_LESS 11.2 OR
       (NOT sdk_static_cudart AND
        (NOT sdk_major STREQUAL "${CUDAToolkit_VERSION_MAJOR}" OR
         CUDAToolkit_VERSION VERSION_LESS sdk_cuda)))
        message(FATAL_ERROR "Use an SDK built with CUDA >= 11.2 and a matching toolkit "
            "(same major, at least the SDK minor). SDK=${sdk_cuda}, toolkit=${CUDAToolkit_VERSION}")
    endif()
endif()

set(app cuda-market-data-ingest)
add_executable(${app} main.cpp udp.cpp)
target_compile_features(${app} PRIVATE cxx_std_17)
target_link_libraries(${app} PRIVATE Threads::Threads)

if(MSVC)
    target_compile_options(${app} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/fp:precise>)
else()
    target_compile_options(${app} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()
if(WIN32)
    target_compile_definitions(${app} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(${app} PRIVATE ws2_32 iphlpapi)
else()
    check_cxx_symbol_exists(recvmmsg sys/socket.h HAVE_RECVMMSG)
    check_cxx_symbol_exists(sendmmsg sys/socket.h HAVE_SENDMMSG)
    foreach(symbol HAVE_RECVMMSG HAVE_SENDMMSG)
        if(${symbol})
            target_compile_definitions(${app} PRIVATE ${symbol})
        endif()
    endforeach()
endif()

if(PH_INGEST_CUDA)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_LIBRARIES PerfectHash::PerfectHashCuda CUDA::cudart)
    unset(PH_INGEST_HAS_API CACHE)
    check_cxx_source_compiles([=[
        #include <PerfectHash/PerfectHashOnlineJit.h>
        #if !__has_include(<PerfectHash/PerfectHashCudaDeviceView.cuh>)
        #error Missing CUDA device view
        #endif
        int main() {
            auto volatile create = &PhOnlineJitCreateTableFromDeviceKeys64Ex;
            auto volatile query = &PhOnlineJitGetCudaDeviceTable;
            auto volatile release = &PhOnlineJitReleaseCudaTable;
            return !(create && query && release);
        }
    ]=] PH_INGEST_HAS_API)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(NOT PH_INGEST_HAS_API)
        message(FATAL_ERROR "Rebuild the SDK with the CompactPilot CUDA device-key API and device view")
    endif()

    target_sources(${app} PRIVATE router.cu)
    target_compile_definitions(${app} PRIVATE PH_INGEST_CUDA)
    target_link_libraries(${app} PRIVATE PerfectHash::PerfectHashCuda CUDA::cudart)
    set_target_properties(${app} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
        CUDA_RUNTIME_LIBRARY Shared)
    target_compile_options(${app} PRIVATE
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false>)
    if(WIN32)
        if(MSVC)
            target_compile_options(${app} PRIVATE
                $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=/Zc:preprocessor>)
        endif()
        set(dlls "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
        set(runtime "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll")
        if(CUDAToolkit_VERSION_MAJOR EQUAL 11)
            set(runtime cudart64_110.dll)
        endif()
        set(arch x64)
        if(MSVC_CXX_ARCHITECTURE_ID STREQUAL "ARM64" OR
           (NOT MSVC_CXX_ARCHITECTURE_ID AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$"))
            set(arch arm64)
        endif()
        set(runtime_found OFF)
        foreach(dir IN ITEMS "${CUDAToolkit_BIN_DIR}/${arch}" "${CUDAToolkit_BIN_DIR}")
            if(EXISTS "${dir}/${runtime}")
                list(APPEND dlls "${dir}/${runtime}")
                set(runtime_found ON)
                break()
            endif()
        endforeach()
        if(NOT runtime_found)
            message(WARNING "Cannot stage ${runtime}. Ensure it is on PATH before running the example or CTest.")
        endif()
        add_custom_target(stage-ingest-runtime
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${app}>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${dlls} "$<TARGET_FILE_DIR:${app}>"
            DEPENDS ${dlls} VERBATIM)
        add_dependencies(${app} stage-ingest-runtime)
    else()
        set_property(TARGET ${app} APPEND PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")
    endif()
else()
    message(STATUS "Host-only ingest checks and UDP sender. GPU tests disabled.")
endif()

if(PH_INGEST_WITH_IBVERBS)
    if(NOT PH_INGEST_CUDA OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "The RoCE example requires Linux and PH_INGEST_CUDA=ON")
    endif()
    find_path(verbs_include infiniband/mlx5dv.h REQUIRED)
    find_library(verbs_library ibverbs REQUIRED)
    find_library(mlx5_library mlx5 REQUIRED)
    target_compile_definitions(${app} PRIVATE PH_INGEST_WITH_IBVERBS)
    target_include_directories(${app} PRIVATE "${verbs_include}")
    target_sources(${app} PRIVATE verbs.cpp)
    target_link_libraries(${app} PRIVATE ${verbs_library} ${mlx5_library} CUDA::cuda_driver)
endif()

if(BUILD_TESTING)
    add_test(NAME ingest.host COMMAND ${app} host-test)
    if(PH_INGEST_CUDA)
        set(modes device-ring udp-pinned)
        if(PH_INGEST_WITH_IBVERBS)
            list(APPEND modes ibverbs-ud)
        endif()
        foreach(mode IN LISTS modes)
            foreach(entries 1 60)
                add_test(NAME ingest.${mode}.${entries} COMMAND ${app}
                    ${mode} --test --options-roots 4 --entries ${entries})
                set_tests_properties(ingest.${mode}.${entries} PROPERTIES
                    LABELS cuda SKIP_RETURN_CODE 77 RESOURCE_LOCK cuda_gpu TIMEOUT 30)
            endforeach()
        endforeach()
    endif()
endif()
