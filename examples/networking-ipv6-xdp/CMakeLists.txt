# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(networking-ipv6-xdp LANGUAGES CXX)
include(CTest)

add_executable(route-check route_check.cpp)
target_compile_features(route-check PRIVATE cxx_std_17)

if(BUILD_TESTING)
    find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
    add_test(NAME route-boundaries COMMAND route-check)
    add_test(NAME route-extraction
             COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_rib.py"
                     --checker ${CMAKE_CROSSCOMPILING_EMULATOR}
                     "$<TARGET_FILE:route-check>")
endif()
