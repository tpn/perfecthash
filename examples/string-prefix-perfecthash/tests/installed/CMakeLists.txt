# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(ph_string_consumer LANGUAGES C CXX)
find_package(PhString CONFIG REQUIRED)
include(CTest)

# No source-tree include paths or explicit SDK links.
add_executable(consumer ../../src/Test.cpp)
target_link_libraries(consumer PRIVATE PhString::PhString)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Pull the installed archive into a shared library to catch missing PIC.
    add_library(consumer-c SHARED ../../src/TestC.c)
    set_target_properties(consumer-c PROPERTIES C_VISIBILITY_PRESET default)
    target_link_libraries(consumer-c PRIVATE PhString::PhString)
    target_link_libraries(consumer PRIVATE consumer-c)
else()
    target_sources(consumer PRIVATE ../../src/TestC.c)
endif()
if(WIN32)
    get_target_property(core_type PerfectHash::PerfectHashOnlineCore TYPE)
    if(core_type STREQUAL "SHARED_LIBRARY")
        add_custom_target(consumer-runtime
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "$<TARGET_FILE_DIR:consumer>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
                "$<TARGET_FILE_DIR:consumer>" VERBATIM)
        add_dependencies(consumer consumer-runtime)
    endif()
endif()
add_test(NAME installed-phstring COMMAND consumer)
