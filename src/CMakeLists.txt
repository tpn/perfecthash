# Copyright (c) 2023 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.20)

    if(WIN32 AND NOT DEFINED CMAKE_SYSTEM_VERSION)
        set(CMAKE_SYSTEM_VERSION 10.0 CACHE STRING "" FORCE)
    endif()

    set(PERFECTHASH_FALLBACK_VERSION "1.0.0")
    set(
        PERFECTHASH_VERSION_OVERRIDE
        ""
        CACHE STRING
        "Override PerfectHash project version (for release automation)."
    )
    include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/PerfectHashVersion.cmake")
    perfecthash_resolve_version(
        SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.."
        FALLBACK_VERSION "${PERFECTHASH_FALLBACK_VERSION}"
        OVERRIDE "${PERFECTHASH_VERSION_OVERRIDE}"
        OUT_VERSION PERFECTHASH_PROJECT_VERSION
        OUT_SOURCE PERFECTHASH_PROJECT_VERSION_SOURCE
        OUT_SEMVER PERFECTHASH_PROJECT_SEMVER
        OUT_RELEASE_VERSION PERFECTHASH_RELEASE_VERSION
        OUT_IS_PRERELEASE PERFECTHASH_VERSION_IS_PRERELEASE
        OUT_GIT_TAG PERFECTHASH_GIT_TAG
        OUT_GIT_SHA PERFECTHASH_GIT_SHA
        OUT_GIT_DIRTY PERFECTHASH_GIT_DIRTY
    )

    project(
        PerfectHash
        VERSION ${PERFECTHASH_PROJECT_VERSION}
        LANGUAGES C CXX
    )

    message(
        STATUS
        "PerfectHash version: ${PROJECT_VERSION} "
        "(source: ${PERFECTHASH_PROJECT_VERSION_SOURCE}, semver: ${PERFECTHASH_PROJECT_SEMVER})"
    )

    list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../cmake")
    include(PerfectHashProject)
    include(PerfectHashTargets)
endif()

# PerfectHashVersion.rc supplies both Windows resources and native CSV rows.
# A VERSIONINFO tuple always contains four integers.
set(ph_version "${PROJECT_VERSION_MAJOR},${PROJECT_VERSION_MINOR}")
foreach(part IN ITEMS PATCH TWEAK)
    if(PROJECT_VERSION_${part})
        string(APPEND ph_version ",${PROJECT_VERSION_${part}}")
    else()
        string(APPEND ph_version ",0")
    endif()
endforeach()
add_compile_definitions(
    "$<$<COMPILE_LANGUAGE:C,CXX,RC>:VER_FILEVERSION=${ph_version}>"
    "$<$<COMPILE_LANGUAGE:C,CXX,RC>:VER_FILEVERSION_STR=\"v${PERFECTHASH_RELEASE_VERSION}\">"
)
if(PERFECTHASH_VERSION_IS_PRERELEASE)
    add_compile_definitions("$<$<COMPILE_LANGUAGE:C,CXX,RC>:PERFECTHASH_VERSION_IS_PRERELEASE>")
endif()

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# Ninja does not discover ml64 INCLUDE dependencies.
set(PERFECTHASH_MASM_INCLUDES
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHash.inc"
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashMasm.inc"
)

if(PERFECTHASH_ENABLE_PENTER)
    add_subdirectory(FunctionHook)
endif()
if(PERFECTHASH_ARCH_X86_64)
    add_subdirectory(PerfectHashAsm)
endif()
add_subdirectory(PerfectHash)
if(MSVC)
    # The DLL's SEH trampoline has no destination until RtlInitialize.
    # A static client must use its own CRT even before opening a context.
    foreach(archive IN ITEMS PerfectHashOnlineStatic PerfectHashOnlineCoreStatic)
        target_compile_definitions(${archive} PRIVATE
            __C_specific_handler=${archive}SpecificHandler)
    endforeach()
endif()
perfecthash_add_sdk_subdirectory(PhString)
perfecthash_add_sdk_subdirectory(PhDict)
# The bundled Rust core stages only a subset of the SDK sources.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashAlgebraic/CMakeLists.txt")
    perfecthash_add_sdk_subdirectory(PerfectHashAlgebraic)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/PhTelemetry/CMakeLists.txt")
    perfecthash_add_sdk_subdirectory(PhTelemetry)
    # The indirect-call shim defines the same hooks as Clang's compiler-rt.
    if(TARGET PerfectHashIcallPgo AND CMAKE_C_COMPILER_ID MATCHES "Clang")
        set_property(TARGET PerfectHashIcallPgo PROPERTY PERFECTHASH_SKIP_COVERAGE ON)
    endif()
endif()
perfecthash_native_arch_option(ph_sdk_arch)
if(ph_sdk_arch)
    target_compile_options(PhString PRIVATE "${ph_sdk_arch}")
    target_compile_options(PhDict PRIVATE "${ph_sdk_arch}")
endif()
if(NOT PERFECTHASH_IS_TOP_LEVEL_PROJECT AND NOT PERFECTHASH_ENABLE_INSTALL)
    set_target_properties(PhString PhDict PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()
if(PERFECTHASH_BUILD_EXES)
    add_subdirectory(PerfectHashCreateExe)
    add_subdirectory(PerfectHashBulkCreateExe)
    add_subdirectory(PerfectHashR11)
    add_executable(PerfectHashLut6
        PerfectHashLut6/Main.cpp
        PerfectHashLut6/Index.cpp
        PerfectHashLut6/Split.cpp
    )
    target_include_directories(PerfectHashLut6 PRIVATE "${PERFECTHASH_ROOT_DIR}/include")
    if(APPLE)
        # Conda-forge libc++ rejects the floating-point declarations in
        # <charconv> on macOS 14 even though we only parse integer seeds.
        target_compile_definitions(PerfectHashLut6 PRIVATE _LIBCPP_DISABLE_AVAILABILITY)
    endif()
endif()

if(PERFECTHASH_HAS_CUDA)
    add_subdirectory(PerfectHashCuda)
    if(PERFECTHASH_ENABLE_COVERAGE)
        # Link instrumented host objects with the C++ compiler's runtime.
        set_property(TARGET PerfectHashCuda PROPERTY LINKER_LANGUAGE CXX)
    endif()
endif()

if(WIN32)
    # N.B. PerfectHashResources is defined in PerfectHash's CMakeLists.txt.
    add_dependencies(PerfectHash PerfectHashResources)
    if(TARGET FunctionHook)
        add_dependencies(FunctionHook PerfectHashResources)
    endif()
    if(TARGET PerfectHashCreateExe)
        add_dependencies(PerfectHashCreateExe PerfectHashResources)
    endif()
    if(TARGET PerfectHashR11)
        add_dependencies(PerfectHashR11 PerfectHashResources)
        if(TARGET PerfectHashCudaRuntime AND
           NOT (PERFECTHASH_STATIC_CUDART AND TARGET CUDA::cudart_static))
            add_dependencies(PerfectHashR11 PerfectHashCudaRuntime)
        endif()
    endif()
    if(TARGET PerfectHashBulkCreateExe)
        add_dependencies(PerfectHashBulkCreateExe PerfectHashResources)
    endif()
    if(PERFECTHASH_HAS_CUDA)
        add_dependencies(PerfectHashCuda PerfectHashResources)
    endif()
endif()

if(PERFECTHASH_HAS_CUDA)
    add_dependencies(PerfectHash PerfectHashCuda)
endif()

#  vim:set ts=8 sw=4 sts=4 tw=80 expandtab syntax=cmake                        :
