# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(hft-ticker-routing LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)

function(router_target name source)
    add_executable(${name} ${source})
    target_compile_features(${name} PRIVATE cxx_std_17)
    target_link_libraries(${name} PRIVATE PerfectHash::PerfectHashOnlineCore)
    if(WIN32)
        add_custom_command(TARGET ${name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
                "$<TARGET_FILE_DIR:${name}>")
    endif()
endfunction()

router_target(hft-check check.cpp)
if(BUILD_TESTING)
    add_test(NAME hft-check COMMAND hft-check)
    set_tests_properties(hft-check PROPERTIES TIMEOUT 120)
endif()
