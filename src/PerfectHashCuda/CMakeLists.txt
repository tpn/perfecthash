# Copyright (c) 2023 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

set(target PerfectHashCuda)

################################################################################
# Source groups
################################################################################
set(Header_Files
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/no_sal2.h"
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashAlgebraicCuda.h"
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashCuda.h"
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashCudaDecompression.h"
    "Coverage.cuh"
    "../PerfectHash/CuLocality.h"
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashCudaLocality.h"
    "DecompressionPrivate.cuh"
    "Graph.cuh"
    "Link64.cuh"
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashCudaLink64.h"
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashCudaLink64Contraction.h"
    "Link64Private.cuh"
    "PilotMphfCuda.cuh"
    "Threshold2Bitset.cuh"
)
source_group("Header Files" FILES ${Header_Files})

set(Source_Files
    "Coverage.cu"
    "Decompression.cu"
    "Graph.cu"
)
source_group("Source Files" FILES ${Source_Files})

set(Resource_Files
    "PerfectHashCuda.def"
    "PerfectHashCuda.rc"
)
source_group("Resource Files" FILES ${Resource_Files})

set(ALL_FILES
    ${Header_Files}
    ${Source_Files}
)

if(WIN32)
    list(
        APPEND ALL_FILES
        ${Resource_Files}
    )
endif()

set(_ph_cuda_static_runtime FALSE)
set(_ph_cuda_runtime_library Shared)
set(_ph_nvcc_cudart_mode shared)
if(PERFECTHASH_STATIC_CUDART AND TARGET CUDA::cudart_static)
    set(_ph_cuda_static_runtime TRUE)
    set(_ph_cuda_runtime_library Static)
    set(_ph_nvcc_cudart_mode static)
endif()

set(_ph_cuda_fatbin_compile_options)
set(_ph_cuda_fatbin_link_options)
if(PERFECTHASH_CUDA_COMPRESS_FATBIN AND CMAKE_CUDA_COMPILER_ID MATCHES "NVIDIA")
    list(APPEND _ph_cuda_fatbin_compile_options
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-all>")
    list(APPEND _ph_cuda_fatbin_link_options
        "$<DEVICE_LINK:-Xfatbin=-compress-all>")
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        list(APPEND _ph_cuda_fatbin_compile_options
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-mode=size>")
        list(APPEND _ph_cuda_fatbin_link_options
            "$<DEVICE_LINK:-Xfatbin=-compress-mode=size>")
    endif()
endif()

# The graph kernels need relocatable device code for dynamic parallelism.
# Keep the self-contained pilot kernels in their own device image so a
# pilot-only build does not initialize the graph device runtime.
add_library(PerfectHashCudaPilot OBJECT PilotMphfCuda.cu)
perfecthash_apply_cuda_settings(PerfectHashCudaPilot)
if(PERFECTHASH_IS_LINUX)
    target_compile_definitions(PerfectHashCudaPilot PRIVATE
        PH_CUDA_PILOT_LOCALITY _PERFECT_HASH_INTERNAL_BUILD
        _PERFECT_HASH_CUDA_INTERNAL_BUILD)
endif()
set_target_properties(PerfectHashCudaPilot PROPERTIES
    CUDA_RUNTIME_LIBRARY "${_ph_cuda_runtime_library}"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
    POSITION_INDEPENDENT_CODE ON
)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(PerfectHashCudaPilot PRIVATE
        $<$<CONFIG:Debug>:-G>
        $<$<NOT:$<CONFIG:Debug>>:-lineinfo>
        ${_ph_cuda_fatbin_compile_options}
    )
endif()

add_library(PerfectHashCudaContraction OBJECT FixedSeed1Contraction.cu)
perfecthash_apply_cuda_settings(PerfectHashCudaContraction)
target_compile_definitions(
    PerfectHashCudaContraction
    PRIVATE
    "_PERFECT_HASH_CUDA_INTERNAL_BUILD"
    "_PERFECT_HASH_INTERNAL_BUILD"
)
set_target_properties(PerfectHashCudaContraction PROPERTIES
    CUDA_RUNTIME_LIBRARY "${_ph_cuda_runtime_library}"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
    POSITION_INDEPENDENT_CODE ON
)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(PerfectHashCudaContraction PRIVATE
        $<$<CONFIG:Debug>:-G>
        $<$<NOT:$<CONFIG:Debug>>:-lineinfo>
        ${_ph_cuda_fatbin_compile_options}
    )
endif()

# The Link64 solver is self-contained too.  Apart from the graph kernels
# it runs without the graph device runtime, and the sanitizer tools that
# do not support dynamic parallelism can instrument it.  Without
# separable compilation each source is a device image of its own, and a
# process loads an image on its first launch from it at a cost that grows
# with the number of kernels.  So the build and resolve kernels every
# solve needs are kept apart from the optional ones.
add_library(PerfectHashCudaLink64 OBJECT
    Link64.cu Link64Contraction.cu Link64Extra.cu)
perfecthash_apply_cuda_settings(PerfectHashCudaLink64)
set_target_properties(PerfectHashCudaLink64 PROPERTIES
    CUDA_RUNTIME_LIBRARY "${_ph_cuda_runtime_library}"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
    POSITION_INDEPENDENT_CODE ON
)
target_compile_definitions(PerfectHashCudaLink64 PRIVATE
    _PERFECT_HASH_CUDA_INTERNAL_BUILD
    _PERFECT_HASH_INTERNAL_BUILD
    $<$<CONFIG:Debug>:_DEBUG>
    $<$<NOT:$<CONFIG:Debug>>:NDEBUG>
)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(PerfectHashCudaLink64 PRIVATE
        -Wno-deprecated-gpu-targets
        -maxrregcount=0
        --restrict
        --ptxas-options=-v
        $<$<CONFIG:Debug>:-G>
        ${_ph_cuda_fatbin_compile_options}
    )
endif()

# The locality helpers are plain C.  They declare the few driver types
# they need and resolve the driver by name at run time, so they compile
# without the CUDA toolkit headers and the nvcc options used below.
add_library(PerfectHashCudaLocality OBJECT CuLocality.c)
perfecthash_apply_common_definitions(PerfectHashCudaLocality)
target_include_directories(PerfectHashCudaLocality PRIVATE
    "${PERFECTHASH_ROOT_DIR}/include")
set_target_properties(PerfectHashCudaLocality PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
if(NOT MSVC)
    target_compile_options(PerfectHashCudaLocality PRIVATE
        -Wall -Wextra -Werror=declaration-after-statement)
endif()

add_library(${target} SHARED ${ALL_FILES}
    $<TARGET_OBJECTS:PerfectHashCudaPilot>
    $<TARGET_OBJECTS:PerfectHashCudaContraction>
    $<TARGET_OBJECTS:PerfectHashCudaLink64>
    $<TARGET_OBJECTS:PerfectHashCudaLocality>)

# The algebraic solvers are independent of the graph device runtime.
add_library(PerfectHashCudaAlgebraic OBJECT AlgebraicCuda.cu)
perfecthash_apply_cuda_settings(PerfectHashCudaAlgebraic)
target_compile_definitions(PerfectHashCudaAlgebraic PRIVATE
    _PERFECT_HASH_CUDA_INTERNAL_BUILD _PERFECT_HASH_INTERNAL_BUILD)
set_target_properties(PerfectHashCudaAlgebraic PROPERTIES
    CUDA_RUNTIME_LIBRARY "${_ph_cuda_runtime_library}"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
    POSITION_INDEPENDENT_CODE ON
)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(PerfectHashCudaAlgebraic PRIVATE
        -maxrregcount=32
        $<$<CONFIG:Debug>:-G>
        $<$<NOT:$<CONFIG:Debug>>:-lineinfo>
        ${_ph_cuda_fatbin_compile_options}
    )
endif()
target_sources(${target} PRIVATE $<TARGET_OBJECTS:PerfectHashCudaAlgebraic>)
target_link_libraries(${target} PRIVATE PerfectHashAlgebraic)

option(PERFECTHASH_USE_NVCOMP "Enable optional nvCOMP 5.3 SM decompression" OFF)
if(PERFECTHASH_USE_NVCOMP)
    if(NOT PERFECTHASH_IS_LINUX)
        message(FATAL_ERROR "PERFECTHASH_USE_NVCOMP requires Linux")
    endif()
    find_path(NVCOMP_INCLUDE_DIR nvcomp/ans.h
        PATH_SUFFIXES libnvcomp5-dev-cuda-${CUDAToolkit_VERSION_MAJOR}
        REQUIRED)
    target_include_directories(${target} PRIVATE "${NVCOMP_INCLUDE_DIR}")
    target_compile_definitions(${target} PRIVATE PERFECTHASH_USE_NVCOMP)
    target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
endif()

# These libraries resolve the constructor dynamically. A targeted online
# build must still produce its runtime plugin, without linking against it.
foreach(consumer IN ITEMS PerfectHashOnline PerfectHashOnlineStatic
                          PerfectHashOnlineCore PerfectHashOnlineCoreStatic)
    add_dependencies(${consumer} ${target})
endforeach()

# A shared CUDA runtime from an older minor version can lack required
# exports even when the library name matches.
set_property(TARGET ${target} PROPERTY PERFECTHASH_CUDA_VERSION
    "${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")
set_property(TARGET ${target} PROPERTY PERFECTHASH_CUDA_STATIC_RUNTIME
    "${_ph_cuda_static_runtime}")
set_property(TARGET ${target} APPEND PROPERTY EXPORT_PROPERTIES
    PERFECTHASH_CUDA_VERSION PERFECTHASH_CUDA_STATIC_RUNTIME)

if(WIN32 AND (NOT _ph_cuda_static_runtime OR PERFECTHASH_ENABLE_TESTS)
   AND CUDAToolkit_BIN_DIR AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    # The Windows plugin loader resolves dependencies beside the DLL.
    # Stage the matching shared runtime in the build tree for clients
    # that do not import CUDA. Installed clients supply their own runtime.
    set(runtime_name "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll")
    if(CUDAToolkit_VERSION_MAJOR EQUAL 11)
        set(runtime_name "cudart64_110.dll")
    endif()
    if(MSVC_CXX_ARCHITECTURE_ID STREQUAL "ARM64" OR
       (NOT MSVC_CXX_ARCHITECTURE_ID AND PERFECTHASH_ARCH_ARM64))
        set(runtime_arch arm64)
    else()
        set(runtime_arch x64)
    endif()
    set(runtime_dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    if(CMAKE_CONFIGURATION_TYPES)
        string(APPEND runtime_dir "/$<CONFIG>")
    endif()
    set(runtime_output "${runtime_dir}/${runtime_name}")
    foreach(directory IN ITEMS
            "${CUDAToolkit_BIN_DIR}/${runtime_arch}" "${CUDAToolkit_BIN_DIR}")
        set(runtime_source "${directory}/${runtime_name}")
        if(EXISTS "${runtime_source}")
            add_custom_command(OUTPUT "${runtime_output}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${runtime_dir}"
                COMMAND ${CMAKE_COMMAND} -E copy
                    "${runtime_source}" "${runtime_output}"
                DEPENDS "${runtime_source}"
                VERBATIM)
            add_custom_target(PerfectHashCudaRuntime DEPENDS "${runtime_output}")
            add_dependencies(${target} PerfectHashCudaRuntime)
            break()
        endif()
    endforeach()
elseif(PERFECTHASH_IS_LINUX)
    if(_ph_cuda_static_runtime)
        set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH "$ORIGIN")
        set_property(TARGET ${target} PROPERTY INSTALL_RPATH "$ORIGIN")
        target_link_options(${target} PRIVATE "LINKER:--exclude-libs,ALL")
    else()
        # CMake can drop the CUDA compiler's implicit link directories.
        # Resolve the runtime even when the caller has no CUDA dependencies.
        set_property(TARGET ${target} APPEND PROPERTY INSTALL_RPATH
            "$<TARGET_FILE_DIR:CUDA::cudart>")
        set_property(TARGET ${target} PROPERTY BUILD_WITH_INSTALL_RPATH TRUE)
    endif()

    # With a static archive, dlopen runs from the consuming binary. Only
    # an imported plugin requires the package namespace.
    foreach(archive IN ITEMS PerfectHashOnlineStatic PerfectHashOnlineCoreStatic)
        target_link_options(${archive} INTERFACE
            "$<BUILD_INTERFACE:LINKER:-rpath,$<TARGET_FILE_DIR:PerfectHashCuda>>"
            "$<INSTALL_INTERFACE:LINKER:-rpath,$<TARGET_FILE_DIR:PerfectHash::PerfectHashCuda>>")
    endforeach()
endif()

set_target_properties(${target}
   PROPERTIES
       CUDA_RUNTIME_LIBRARY "${_ph_cuda_runtime_library}"
       CUDA_SEPARABLE_COMPILATION ON
       CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

################################################################################
# Target
################################################################################

perfecthash_apply_cuda_settings(${target})

find_package(Threads REQUIRED)
target_link_libraries(${target} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

################################################################################
# Output shared library name
################################################################################
set_target_properties(${target} PROPERTIES
    OUTPUT_NAME "PerfectHashCuda"
)
################################################################################
# Compile definitions
################################################################################
target_compile_definitions(
    ${target}
    PRIVATE
    "_PERFECT_HASH_CUDA_INTERNAL_BUILD"
    "_PERFECT_HASH_INTERNAL_BUILD"
)

################################################################################
# Compile and link options
################################################################################
if(CMAKE_CUDA_COMPILER_ID MATCHES NVIDIA)
    option(PERFECTHASH_CUDA_SOLVER_LINEINFO
        "Include profiling line information and PTX source in Release CUDA graph kernels"
        OFF)

    # Keep the solver image small on first use. Select by configuration
    # so multi-config generators can still profile RelWithDebInfo builds.
    if(PERFECTHASH_CUDA_SOLVER_LINEINFO)
        set(lineinfo_configs "$<NOT:$<CONFIG:Debug>>")
    else()
        set(lineinfo_configs "$<NOT:$<CONFIG:Debug,Release>>")
    endif()

    target_compile_options(
        ${target}
        PRIVATE
        --extended-lambda
        -Wno-deprecated-gpu-targets
        -v
        -rdc=true
        -cudart ${_ph_nvcc_cudart_mode}
        -maxrregcount=0
        --restrict
        --ptxas-options=-v
        --machine 64
        --forward-unknown-opts
        ${_ph_cuda_fatbin_compile_options}
    )
    if(_ph_cuda_fatbin_link_options)
        target_link_options(
            ${target}
            PRIVATE
            ${_ph_cuda_fatbin_link_options}
        )
    endif()
    target_compile_options(
        ${target}
        PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-g;-G;--source-in-ptx>"
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,${lineinfo_configs}>:--source-in-ptx;-lineinfo>"
    )

    target_compile_definitions(
        ${target}
        PRIVATE
        $<$<CONFIG:Debug>:_DEBUG>
        $<$<NOT:$<CONFIG:Debug>>:NDEBUG>
    )
endif()

################################################################################
# Dependencies
################################################################################
if(CUDAToolkit_FOUND)
    if(_ph_cuda_static_runtime)
        target_link_libraries(${target} PRIVATE CUDA::cudart_static)
    else()
        target_link_libraries(${target} PRIVATE CUDA::cudart)
    endif()
    if(TARGET CUDA::cudadevrt)
        target_link_libraries(${target} PRIVATE CUDA::cudadevrt)
    endif()
endif()

#  vim:set ts=8 sw=4 sts=4 tw=80 expandtab syntax=cmake                        :
