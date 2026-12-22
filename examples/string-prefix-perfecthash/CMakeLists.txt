# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(string-prefix-perfecthash LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)

option(PH_STRING_ABSL "Compare exact lookup with Abseil" OFF)
option(PH_STRING_NTFS "Compare gperf and Frozen on the 16 NTFS keys" OFF)
if(BUILD_TESTING)
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        set(query_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_queries.py")
        add_test(NAME string-queries COMMAND "${Python3_EXECUTABLE}" -I
            "${query_tests}")
        if(NOT CMAKE_CROSSCOMPILING)
            set(driver_tests QueryTest.test_nested QueryTest.test_exact)
            if(PH_STRING_ABSL)
                list(APPEND driver_tests --absl)
            endif()
            if(PH_STRING_NTFS)
                list(APPEND driver_tests --ntfs)
            endif()
            add_test(NAME string-driver COMMAND "${Python3_EXECUTABLE}" -I
                "${query_tests}" --benchmark "$<TARGET_FILE:string-bench>"
                ${driver_tests})
        endif()
    endif()
endif()

add_executable(string-bench src/Benchmark.cpp)
target_link_libraries(string-bench PRIVATE PerfectHash::PhString)
if(MINGW)
    target_link_options(string-bench PRIVATE -municode)
endif()
if(PH_STRING_ABSL)
    find_package(absl CONFIG REQUIRED)
    target_compile_definitions(string-bench PRIVATE PH_USE_ABSL)
    target_link_libraries(string-bench PRIVATE absl::flat_hash_map)
endif()

if(PH_STRING_NTFS)
    find_program(GPERF gperf REQUIRED)
    find_path(FROZEN_INCLUDE frozen/unordered_map.h REQUIRED)
    set(table "${CMAKE_CURRENT_BINARY_DIR}/Ntfs.hpp")
    add_custom_command(OUTPUT "${table}"
        COMMAND "${GPERF}" "--output-file=${table}"
            "${CMAKE_CURRENT_SOURCE_DIR}/controls/ntfs.gperf"
        DEPENDS controls/ntfs.gperf VERBATIM)
    target_sources(string-bench PRIVATE "${table}")
    target_include_directories(string-bench PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
        "${FROZEN_INCLUDE}")
    target_compile_definitions(string-bench PRIVATE PH_USE_NTFS)
endif()

if(WIN32)
    add_custom_target(string-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory
            "$<TARGET_FILE_DIR:string-bench>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
            "$<TARGET_FILE_DIR:string-bench>" VERBATIM)
    add_dependencies(string-bench string-runtime)
endif()
