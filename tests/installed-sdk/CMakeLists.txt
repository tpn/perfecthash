# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(InstalledSDK LANGUAGES C)
enable_testing()

function(check_component component target)
    if(NOT DEFINED PerfectHash_${component}_FOUND OR
       (TARGET PerfectHash::${target} AND NOT PerfectHash_${component}_FOUND) OR
       (NOT TARGET PerfectHash::${target} AND PerfectHash_${component}_FOUND))
        message(FATAL_ERROR "Component ${component} disagrees with target ${target}")
    endif()
endfunction()

macro(find_sdk)
    # Full-history builds can still resolve the previous major's Git tag.
    find_package(PerfectHash CONFIG REQUIRED)
    if(PerfectHash_VERSION_MAJOR EQUAL 1)
        find_package(PerfectHash 1.0 CONFIG REQUIRED COMPONENTS OnlineCore)
        find_package(PerfectHash 1.0 CONFIG REQUIRED OPTIONAL_COMPONENTS LLVM CUDA)
    endif()
    if(NOT PERFECTHASH_VERSION_SEMVER OR NOT PERFECTHASH_RELEASE_VERSION OR
       NOT DEFINED PERFECTHASH_VERSION_IS_PRERELEASE)
        message(FATAL_ERROR "Missing SDK version metadata")
    endif()

    # COMPONENTS are required. Omit package-level REQUIRED to inspect failure.
    find_package(PerfectHash CONFIG QUIET COMPONENTS NonExistentComponent)
    if(PerfectHash_FOUND OR NOT DEFINED PerfectHash_NonExistentComponent_FOUND
       OR PerfectHash_NonExistentComponent_FOUND)
        message(FATAL_ERROR "Unknown required component should reject the SDK")
    endif()

    find_package(PerfectHash CONFIG REQUIRED COMPONENTS
        OnlineCore PerfectHashOnlineCore PerfectHashOnlineCoreStatic
        String PhString Dict PhDict Algebraic Telemetry PhTelemetry
        OPTIONAL_COMPONENTS LLVM CUDA Cuda Full Online Tools CLI RawDog
            PerfectHashCreate PerfectHashBulkCreate)
    check_component(LLVM PerfectHashLLVM)
    check_component(CUDA PerfectHashCuda)
    check_component(Cuda PerfectHashCuda)
    check_component(Full PerfectHash)
    check_component(Online PerfectHashOnline)
    check_component(Tools PerfectHashCreateExe)
    check_component(CLI PerfectHashCreateExe)
    foreach(tool IN ITEMS PerfectHashCreate PerfectHashBulkCreate)
        check_component(${tool} ${tool}Exe)
        if(TARGET PerfectHash::${tool}Exe)
            get_target_property(original PerfectHash::${tool} ALIASED_TARGET)
            if(NOT original STREQUAL "PerfectHash::${tool}Exe")
                message(FATAL_ERROR "Missing executable alias for ${tool}Exe")
            endif()
        endif()
    endforeach()
endmacro()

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

function(add_static_clients)
    add_executable(static-core SharedCore.c)
    target_link_libraries(static-core PRIVATE PerfectHash::PerfectHashOnlineCoreStatic)
    add_test(NAME static-core COMMAND static-core)
    if((MSVC OR CMAKE_SYSTEM_NAME STREQUAL "Linux") AND
       TARGET PerfectHash::PerfectHashOnlineStatic)
        add_executable(static-online SharedCore.c)
        target_link_libraries(static-online PRIVATE PerfectHash::PerfectHashOnlineStatic)
        add_test(NAME static-online COMMAND static-online)
    endif()
endfunction()

if(NOT CMAKE_CXX_COMPILER_LOADED)
    find_package(PhString CONFIG QUIET)
    if(PhString_FOUND OR NOT PhString_NOT_FOUND_MESSAGE MATCHES "Enable C")
        message(FATAL_ERROR "PhString should diagnose missing C++ support")
    endif()
    if(PH_SDK_CORE_ONLY)
        find_sdk()
        add_executable(shared-core SharedCore.c)
        target_link_libraries(shared-core PRIVATE PerfectHash::PerfectHashOnlineCore)
        stage_sdk_runtime(shared-core)
        add_test(NAME shared-core COMMAND shared-core)
        return()
    endif()
    if(PH_SDK_C_ONLY)
        find_sdk()
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # Keep the C linker even though the archives include a C++ thread pool.
            add_static_clients()
        endif()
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
find_sdk()
if(NOT TARGET PhString::PhString)
    message(FATAL_ERROR "Missing PhString compatibility alias")
endif()

add_static_clients()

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
