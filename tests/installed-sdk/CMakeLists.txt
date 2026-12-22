# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(InstalledSDK LANGUAGES C)
enable_testing()

function(stage_sdk_runtime first)
    if(WIN32)
        add_custom_target(installed-sdk-runtime
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${first}>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
                "$<TARGET_FILE_DIR:${first}>" VERBATIM)
        foreach(client IN LISTS ARGV)
            add_dependencies(${client} installed-sdk-runtime)
            target_compile_definitions(${client} PRIVATE
                "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:PH_SDK_EXPECT_RELEASE>"
                "$<$<CONFIG:Debug>:PH_SDK_EXPECT_DEBUG>")
        endforeach()
    endif()
endfunction()

if(NOT CMAKE_CXX_COMPILER_LOADED)
    find_package(PhString CONFIG QUIET)
    if(PhString_FOUND OR NOT PhString_NOT_FOUND_MESSAGE MATCHES "Enable C")
        message(FATAL_ERROR "PhString should diagnose missing C++ support")
    endif()
    if(PH_SDK_CORE_ONLY)
        find_package(PerfectHash CONFIG REQUIRED)
        add_executable(shared-core SharedCore.c)
        target_link_libraries(shared-core PRIVATE PerfectHash::PerfectHashOnlineCore)
        stage_sdk_runtime(shared-core)
        add_test(NAME shared-core COMMAND shared-core)
        return()
    endif()
    if(PH_SDK_C_ONLY)
        find_package(PerfectHash CONFIG REQUIRED)
        add_executable(dictionary-c ../PhDict/TestC.c)
        target_compile_definitions(dictionary-c PRIVATE PH_DICT_STANDALONE)
        target_link_libraries(dictionary-c PRIVATE PerfectHash::PhDict)
        stage_sdk_runtime(dictionary-c)
        add_test(NAME dictionary-c COMMAND dictionary-c)
        set_tests_properties(dictionary-c PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
        return()
    endif()
    enable_language(CXX)

    # PhString should find the SDK next to it even with an older package
    # earlier in the search path.
    set(other "${CMAKE_CURRENT_BINARY_DIR}/other")
    file(WRITE "${other}/lib/cmake/PerfectHash/PerfectHashConfig.cmake"
        [[message(FATAL_ERROR "PhString selected an unrelated SDK")]])
    list(PREPEND CMAKE_PREFIX_PATH "${other}")
endif()

# Exercise compatibility discovery first in a standalone build.
find_package(PhString CONFIG REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)
if(NOT TARGET PhString::PhString)
    message(FATAL_ERROR "Missing PhString compatibility alias")
endif()

# Reuse the API tests with only the installed include and link interfaces.
foreach(sdk PhString PhDict)
    add_executable(installed-${sdk} ../${sdk}/Test.cpp)
    target_link_libraries(installed-${sdk} PRIVATE PerfectHash::${sdk})
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # Pull the archive into a shared object to check PIC.
        add_library(installed-${sdk}-c SHARED ../${sdk}/TestC.c)
        set_target_properties(installed-${sdk}-c PROPERTIES C_VISIBILITY_PRESET default)
        if(sdk STREQUAL "PhString")
            target_link_libraries(installed-${sdk}-c PRIVATE PhString::PhString)
        else()
            target_link_libraries(installed-${sdk}-c PRIVATE PerfectHash::PhDict)
        endif()
        target_link_libraries(installed-${sdk} PRIVATE installed-${sdk}-c)
    else()
        target_sources(installed-${sdk} PRIVATE ../${sdk}/TestC.c)
    endif()
    add_test(NAME installed-${sdk} COMMAND installed-${sdk})
endforeach()

set_tests_properties(installed-PhDict PROPERTIES
    ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
stage_sdk_runtime(installed-PhDict installed-PhString)
