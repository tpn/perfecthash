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
    find_package(Python3 3.7 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME hft-reuse COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/test_reuse.py")
    endif()
endif()

router_target(hft-emit emit.cpp)
option(HFT_RTL "Run a Verilator scoreboard in CTest" OFF)
if(BUILD_TESTING AND HFT_RTL)
    if(VERILATOR_EXECUTABLE)
        set(VERILATOR "${VERILATOR_EXECUTABLE}")
    else()
        find_program(VERILATOR verilator REQUIRED)
    endif()
    set(snapshot "${CMAKE_CURRENT_BINARY_DIR}/snapshot")
    file(MAKE_DIRECTORY "${snapshot}")
    add_test(NAME hft-emit COMMAND hft-emit)
    set_tests_properties(hft-emit PROPERTIES WORKING_DIRECTORY "${snapshot}"
        FIXTURES_SETUP emitted)
    add_test(NAME hft-compile COMMAND "${VERILATOR}" --cc --exe --build -Wall
        --top-module router "${CMAKE_CURRENT_SOURCE_DIR}/router.sv"
        "${CMAKE_CURRENT_SOURCE_DIR}/testbench.cpp")
    set_tests_properties(hft-compile PROPERTIES WORKING_DIRECTORY "${snapshot}"
        FIXTURES_REQUIRED emitted FIXTURES_SETUP simulated)
    add_test(NAME hft-sim COMMAND "${snapshot}/obj_dir/Vrouter")
    set_tests_properties(hft-sim PROPERTIES WORKING_DIRECTORY "${snapshot}"
        FIXTURES_REQUIRED simulated)

    # Force the all-zero key to select the first padded tag (slot 10000).
    # A tag-only comparison would incorrectly report a hit here.
    set(padding "${CMAKE_CURRENT_BINARY_DIR}/padding")
    file(MAKE_DIRECTORY "${padding}")
    file(WRITE "${padding}/left.hex" "2710\n")
    file(WRITE "${padding}/right.hex" "0\n")
    file(WRITE "${padding}/tags.hex" "@2710 0\n")
    add_test(NAME hft-padding COMMAND "${snapshot}/obj_dir/Vrouter" --padding)
    set_tests_properties(hft-padding PROPERTIES WORKING_DIRECTORY "${padding}"
        FIXTURES_REQUIRED simulated)

    # Both tag widths consume the same pilot solve. Keep Verilator's
    # model directories separate so CTest can run the builds concurrently.
    foreach(kind IN ITEMS reload pilot)
        router_target(hft-${kind}-emit ${kind}_emit.cpp)
        file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${kind}")
        add_test(NAME hft-${kind}-emit COMMAND hft-${kind}-emit)
        set_tests_properties(hft-${kind}-emit PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${kind}"
            FIXTURES_SETUP ${kind}_image)
    endforeach()

    function(router_sim kind name)
        set(dir "${CMAKE_CURRENT_BINARY_DIR}/${kind}")
        set(top "${kind}_router")
        set(sources ${kind}_memory.sv ${kind}_mul.sv ${top}.sv ${kind}_test.cpp)
        set(sim_args)
        if(kind STREQUAL "pilot")
            # Check the expected model width independently of the RTL port.
            string(REGEX REPLACE "^pilot" "" sim_args "${name}")
            list(APPEND sources pilot_delay.sv pilot_mul64.sv)
        else()
            list(APPEND sources reload_lane.sv)
        endif()
        list(TRANSFORM sources PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
        add_test(NAME hft-${name}-build COMMAND "${VERILATOR}"
            --cc --exe --build --build-jobs 4 --language 1800-2012 -Wall
            --Mdir "obj_${name}" --top-module "${top}" -CFLAGS -std=c++17
            ${ARGN} ${sources})
        set_tests_properties(hft-${name}-build PROPERTIES
            WORKING_DIRECTORY "${dir}" FIXTURES_SETUP ${name}_model)
        add_test(NAME hft-${name}-sim
            COMMAND "${dir}/obj_${name}/V${top}${CMAKE_EXECUTABLE_SUFFIX}" ${sim_args})
        set_tests_properties(hft-${name}-sim PROPERTIES
            WORKING_DIRECTORY "${dir}"
            FIXTURES_REQUIRED "${kind}_image;${name}_model" TIMEOUT 600)
    endfunction()

    router_sim(reload reload)
    router_sim(reload reload-distributed "-GBANK1_RAM_STYLE=\"distributed\"")
    router_sim(pilot pilot8 -GTAG_BITS=8)
    router_sim(pilot pilot16 -GTAG_BITS=16)
endif()

option(HFT_BENCH "Build the Linux latency benchmark" OFF)
if(HFT_BENCH)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "hft-bench requires Linux affinity and perf events")
    endif()
    find_package(Threads REQUIRED)
    find_package(absl CONFIG REQUIRED)
    find_package(hdr_histogram CONFIG REQUIRED)
    find_path(DENSE_INCLUDE ankerl/unordered_dense.h REQUIRED)
    find_path(ROBIN_INCLUDE tsl/robin_map.h REQUIRED)
    router_target(hft-bench bench.cpp)
    target_include_directories(hft-bench SYSTEM PRIVATE ${DENSE_INCLUDE} ${ROBIN_INCLUDE})
    target_link_libraries(hft-bench PRIVATE absl::flat_hash_map
        hdr_histogram::hdr_histogram_static)
    if(BUILD_TESTING)
        # CTest owns the target launch when an emulator is configured.
        # This preserves generator expressions and the active CMP0158 policy.
        if(Python3_Interpreter_FOUND AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
            add_test(NAME hft-bench-check COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/test_bench.py" "$<TARGET_FILE:hft-bench>")
            add_test(NAME hft-paired COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/test_paired.py" "$<TARGET_FILE:hft-bench>")
        else()
            add_test(NAME hft-paired COMMAND hft-bench --paired auto 1000 7 10)
            add_test(NAME hft-bench-check COMMAND hft-bench auto 1000 7 10 4294967296)
        endif()
        set_tests_properties(hft-bench-check hft-paired PROPERTIES TIMEOUT 180)
    endif()
endif()
