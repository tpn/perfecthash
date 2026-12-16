# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(persistent-columnar-and-elf LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)

if(NOT UNIX OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "This mmap example requires a 64-bit POSIX platform")
endif()

option(PH_TEST_COLUMNAR "Exercise Parquet and Arrow IPC with PyArrow" OFF)

function(dictionary_target name source)
    add_executable(${name} ${source})
    target_compile_features(${name} PRIVATE cxx_std_17)
    target_link_libraries(${name} PRIVATE PerfectHash::PerfectHashOnlineCore)
endfunction()

dictionary_target(dictionary dictionary.cpp)
if(BUILD_TESTING)
    dictionary_target(dictionary-test test.cpp)
    add_test(NAME dictionary.format COMMAND dictionary-test)
    if(PH_TEST_COLUMNAR)
        find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
        add_test(NAME dictionary.columnar COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/test_columnar.py" $<TARGET_FILE:dictionary>)
    endif()
endif()
