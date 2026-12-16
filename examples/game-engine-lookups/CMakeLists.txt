# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(game-engine-lookups LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)

option(GAME_ABSL "Add the absl::flat_hash_map baseline" OFF)
option(GAME_TEST_RAWDOG "Exercise native scalar compilation in CTest" OFF)
add_executable(game-cpu cpu.cpp)
target_compile_features(game-cpu PRIVATE cxx_std_17)
target_link_libraries(game-cpu PRIVATE PerfectHash::PerfectHashOnlineCore)
if(GAME_ABSL)
    find_package(absl CONFIG REQUIRED)
    target_compile_definitions(game-cpu PRIVATE GAME_ABSL)
    target_link_libraries(game-cpu PRIVATE absl::flat_hash_map)
endif()

if(BUILD_TESTING)
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME game.crossover COMMAND "${Python3_EXECUTABLE}" -B
                 "${CMAKE_CURRENT_SOURCE_DIR}/test_crossover.py")
    endif()
    foreach(rate IN ITEMS 0 50 100)
        add_test(NAME game.cpu.miss${rate}
                 COMMAND game-cpu 10001 20003 ${rate} 1)
        set_tests_properties(game.cpu.miss${rate} PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
    endforeach()
    if(GAME_TEST_RAWDOG)
        add_test(NAME game.cpu.rawdog
                 COMMAND game-cpu 10000 20003 5 1 --rawdog-jit)
        set_tests_properties(game.cpu.rawdog PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
    endif()
    function(check_rejection name count cuda diagnostic)
        add_test(NAME game.cpu.${name} COMMAND "${CMAKE_COMMAND}"
            "-DBENCH=$<TARGET_FILE:game-cpu>" "-DCOUNT=${count}"
            "-DDIAGNOSTIC=${diagnostic}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_rejection.cmake")
        set_tests_properties(game.cpu.${name} PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=${cuda}")
    endfunction()
    check_rejection(cuda_env 10000 1 "unset PERFECT_HASH_PILOT_CUDA")
    check_rejection(invalid 0 0 "out of range: 0")
endif()
