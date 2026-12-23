# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(phone-prefix-perfecthash LANGUAGES C CXX)

include(CTest)
find_package(PerfectHash CONFIG REQUIRED)

add_executable(phone-prefix PhonePrefix.cpp)
target_link_libraries(phone-prefix PRIVATE PerfectHash::PhString)
if(WIN32)
    add_custom_target(phone-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:phone-prefix>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
            "$<TARGET_FILE_DIR:phone-prefix>" VERBATIM)
    add_dependencies(phone-prefix phone-runtime)
endif()
if(BUILD_TESTING)
    add_test(NAME phone-prefix-routes COMMAND phone-prefix)
    add_test(NAME phone-prefix-invalid COMMAND phone-prefix 1200555010x)
    set_tests_properties(phone-prefix-invalid PROPERTIES WILL_FAIL TRUE)
endif()

option(PHONE_BENCHMARK "Build the Linux libphonenumber comparison" OFF)
if(PHONE_BENCHMARK)
    add_subdirectory(bench)
    if(BUILD_TESTING)
        find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
        add_test(NAME phone-prefix-rows COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/bench/run.py"
            "$<TARGET_FILE_DIR:phone-bench>" --check)
        add_test(NAME phone-prefix-report COMMAND "${Python3_EXECUTABLE}"
            -B "${CMAKE_CURRENT_SOURCE_DIR}/bench/test_report.py")
    endif()
endif()
