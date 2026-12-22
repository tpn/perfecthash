# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(InstalledSDK LANGUAGES C CXX)
enable_testing()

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

if(WIN32)
    add_custom_target(installed-sdk-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:installed-PhDict>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
            "$<TARGET_FILE_DIR:installed-PhDict>" VERBATIM)
    add_dependencies(installed-PhString installed-sdk-runtime)
    add_dependencies(installed-PhDict installed-sdk-runtime)
endif()
