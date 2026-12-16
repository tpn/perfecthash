# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(string-prefix-perfecthash LANGUAGES C CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)

add_library(PhString STATIC src/PhString.cpp)
target_compile_features(PhString PUBLIC cxx_std_17)
target_include_directories(PhString PUBLIC include)
target_link_libraries(PhString PUBLIC PerfectHash::PerfectHashOnlineCore)

if(BUILD_TESTING)
    add_executable(string-tests src/Test.cpp src/TestC.c)
    target_link_libraries(string-tests PRIVATE PhString)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
        target_compile_options(string-tests PRIVATE
            $<$<COMPILE_LANGUAGE:C>:-Werror=declaration-after-statement>)
    endif()
    add_test(NAME string-prefix COMMAND string-tests)
endif()
