# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(ph_string_consumer LANGUAGES C CXX)
find_package(PhString CONFIG REQUIRED)
include(CTest)

# No source-tree include paths or explicit SDK links.
add_executable(consumer ../../src/Test.cpp ../../src/TestC.c)
target_link_libraries(consumer PRIVATE PhString::PhString)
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
