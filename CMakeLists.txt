# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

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

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/PerfectHashVersion.cmake")
perfecthash_resolve_version(
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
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

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(PerfectHashProject)
include(PerfectHashTargets)
include(PerfectHashMsvcAnalyze)
if(PERFECTHASH_ENABLE_TESTS)
    include(CTest)
endif()
include(CMakePackageConfigHelpers)

if(PERFECTHASH_IS_TOP_LEVEL_PROJECT AND CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(
        CMAKE_INSTALL_PREFIX
        "${CMAKE_SOURCE_DIR}/install"
        CACHE PATH "Default install prefix." FORCE
    )
endif()

add_subdirectory(src)

function(perfecthash_add_namespace_alias target_name)
    if(NOT TARGET "${target_name}")
        return()
    endif()
    if(TARGET "PerfectHash::${target_name}")
        return()
    endif()
    get_target_property(target_type "${target_name}" TYPE)
    if(target_type STREQUAL "EXECUTABLE")
        add_executable("PerfectHash::${target_name}" ALIAS "${target_name}")
    else()
        add_library("PerfectHash::${target_name}" ALIAS "${target_name}")
    endif()
endfunction()

set(PERFECTHASH_EXPORT_TARGETS PhString PhDict
    PerfectHashOnlineCore PerfectHashOnlineCoreStatic)
if(PERFECTHASH_ENABLE_INSTALL)
    # Online profiles otherwise build the archive only on explicit request.
    set_property(TARGET PerfectHashOnlineCoreStatic PROPERTY EXCLUDE_FROM_ALL FALSE)
endif()
if(TARGET PerfectHashAlgebraic)
    list(APPEND PERFECTHASH_EXPORT_TARGETS PerfectHashAlgebraic)
endif()
if(TARGET PhTelemetry)
    list(APPEND PERFECTHASH_EXPORT_TARGETS PhTelemetry PerfectHashTelemetry)
endif()
if(TARGET PerfectHashHookShim)
    list(APPEND PERFECTHASH_EXPORT_TARGETS PerfectHashHookShim PerfectHashIcallPgo)
endif()
if(PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "full")
    list(APPEND PERFECTHASH_EXPORT_TARGETS PerfectHashOnline PerfectHashOnlineStatic)
    if(PERFECTHASH_BUILD_EXES)
        list(APPEND PERFECTHASH_EXPORT_TARGETS
            PerfectHashCreateExe PerfectHashBulkCreateExe PerfectHashLut6
            PerfectHashR11)
    endif()
endif()
# PerfectHashLLVM currently links to PerfectHash.
if(NOT PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-rawdog-jit")
    list(APPEND PERFECTHASH_EXPORT_TARGETS PerfectHash)
    if(TARGET PerfectHashLLVM)
        list(APPEND PERFECTHASH_EXPORT_TARGETS PerfectHashLLVM)
    endif()
endif()
if(TARGET PerfectHashAsm)
    list(APPEND PERFECTHASH_EXPORT_TARGETS PerfectHashAsm)
endif()
if(TARGET PerfectHashCuda)
    list(APPEND PERFECTHASH_EXPORT_TARGETS PerfectHashCuda)
endif()
if(TARGET FunctionHook)
    list(APPEND PERFECTHASH_EXPORT_TARGETS FunctionHook)
endif()
list(REMOVE_DUPLICATES PERFECTHASH_EXPORT_TARGETS)

foreach(perfecthash_export_target ${PERFECTHASH_EXPORT_TARGETS})
    perfecthash_add_namespace_alias("${perfecthash_export_target}")
    if(PERFECTHASH_ENABLE_COVERAGE)
        # External clients linking instrumented archives need the runtime too.
        get_target_property(ph_type "${perfecthash_export_target}" TYPE)
        if(ph_type STREQUAL "STATIC_LIBRARY" AND
           NOT perfecthash_export_target STREQUAL "PerfectHashAsm")
            target_link_options("${perfecthash_export_target}" INTERFACE
                "${PERFECTHASH_COVERAGE_LINK_FLAGS}")
        endif()
    endif()
endforeach()

foreach(tool IN ITEMS PerfectHashCreate PerfectHashBulkCreate)
    if(TARGET ${tool}Exe AND NOT TARGET PerfectHash::${tool})
        add_executable(PerfectHash::${tool} ALIAS ${tool}Exe)
    endif()
endforeach()

if(PERFECTHASH_ENABLE_TESTS AND BUILD_TESTING)
    add_subdirectory(tests)
endif()

set(
    PERFECTHASH_INSTALL_CMAKEDIR
    "${CMAKE_INSTALL_LIBDIR}/cmake/PerfectHash"
    CACHE PATH
    "Install path for PerfectHash CMake package files."
)

if(PERFECTHASH_ENABLE_INSTALL)
    # A parent that included GNUInstallDirs can pass down its own
    # documentation directory. Keep its LICENSE separate from ours.
    if(PERFECTHASH_IS_TOP_LEVEL_PROJECT)
        set(_perfecthash_docdir "${CMAKE_INSTALL_DOCDIR}")
    else()
        set(_perfecthash_docdir "${CMAKE_INSTALL_DATAROOTDIR}/doc/PerfectHash")
    endif()
    install(FILES LICENSE THIRD-PARTY-NOTICES.md DESTINATION "${_perfecthash_docdir}")
    install(DIRECTORY "${PERFECTHASH_ROOT_DIR}/include/"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        PATTERN "PerfectHashEvents.h" EXCLUDE
    )

    # Isolate MSVC exports by configuration. Keep plugins next to their
    # hosts and static archives separate from identically named imports.
    set(ph_config_dir "")
    if(MSVC)
        set(ph_config_dir "/$<CONFIG>")
        # Two configurations may have identical file timestamps. Do not
        # let the flat installation retain a mix of both runtimes.
        install(CODE [[
            set(_ph_install_always "$ENV{CMAKE_INSTALL_ALWAYS}")
            set(ENV{CMAKE_INSTALL_ALWAYS} 1)
        ]])
    endif()
    set(ph_config_only PhString PhDict PhTelemetry)
    if(MSVC AND NOT PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "full")
        # Preserve the online SDK's DLL search paths for Rust clients.
        # The static assembly companion still replaces the CRT memset.
        list(APPEND ph_config_only PerfectHashOnlineCoreStatic)
    endif()
    foreach(ph_install_target IN LISTS PERFECTHASH_EXPORT_TARGETS)
        set(ph_archive_dir "${CMAKE_INSTALL_LIBDIR}")
        if(NOT MSVC AND ph_install_target STREQUAL "PhString")
            # Preserve the standalone package layout. Debug iterators can
            # change the ABI of the std::vector accepted by PhString.
            string(APPEND ph_archive_dir "/PhString/$<CONFIG>")
        elseif(ph_install_target STREQUAL "PerfectHashOnlineCoreStatic" AND
               ph_install_target IN_LIST ph_config_only)
            string(APPEND ph_archive_dir "/PerfectHashOnlineCoreStatic")
        elseif(MSVC AND (ph_install_target STREQUAL "PerfectHashOnlineStatic" OR
                         ph_install_target STREQUAL "PerfectHashOnlineCoreStatic"))
            # These archives share their names with the DLL import libraries.
            string(APPEND ph_archive_dir "/static")
        endif()
        if(MSVC AND NOT ph_install_target IN_LIST ph_config_only)
            # Preserve the existing flat SDK for standalone find modules,
            # command-line tools and Python wheel staging. CMake consumers
            # use only the configuration-specific export below.
            install(
                TARGETS ${ph_install_target}
                RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
                LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
                ARCHIVE DESTINATION "${ph_archive_dir}"
            )
        endif()
        install(
            TARGETS ${ph_install_target}
            EXPORT PerfectHashTargets
            RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}${ph_config_dir}"
            LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}${ph_config_dir}"
            ARCHIVE DESTINATION "${ph_archive_dir}${ph_config_dir}"
        )
    endforeach()
    if(MSVC)
        install(CODE [[
            set(ENV{CMAKE_INSTALL_ALWAYS} "${_ph_install_always}")
            unset(_ph_install_always)
        ]])
    endif()

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PerfectHashConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashConfig.cmake"
        INSTALL_DESTINATION "${PERFECTHASH_INSTALL_CMAKEDIR}"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )

    install(
        FILES
            "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashConfig.cmake"
            "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashConfigVersion.cmake"
        DESTINATION "${PERFECTHASH_INSTALL_CMAKEDIR}"
    )
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PhStringConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/PhStringConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/PhString"
        PATH_VARS PERFECTHASH_INSTALL_CMAKEDIR
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/PhStringConfig.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/PhString")
    install(
        EXPORT PerfectHashTargets
        NAMESPACE PerfectHash::
        FILE PerfectHashTargets.cmake
        DESTINATION "${PERFECTHASH_INSTALL_CMAKEDIR}"
    )

endif()
