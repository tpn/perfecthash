# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(llvm-clang-phase-study LANGUAGES C CXX)
include(CTest)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
find_package(Threads REQUIRED)
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
find_package(PerfectHash CONFIG REQUIRED)
set(runtime PerfectHash::PerfectHashOnlineCore)
option(PH_PHASE_CUDA "Build the CUDA reducer and enable GPU tests" OFF)
option(PH_PHASE_PORTABLE "Use compiler callbacks on Linux x86-64" OFF)

set(arch "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(arch "${CMAKE_OSX_ARCHITECTURES}")
elseif(MSVC)
    set(arch "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
endif()
if(arch MATCHES "^(x86_64|X64|AMD64|amd64|x64)$")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT PH_PHASE_PORTABLE)
        enable_language(ASM)
        set(stub fentry.S)
    endif()
elseif(NOT arch MATCHES "^(aarch64|arm64|ARM64)$")
    message(FATAL_ERROR "Select one x86-64 or ARM64 architecture")
endif()

add_library(lookup STATIC lookup.cpp)
set_target_properties(lookup PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(lookup PUBLIC ${runtime} Threads::Threads)
add_executable(clang_phase_bench bench.cpp)
target_link_libraries(clang_phase_bench PRIVATE lookup)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE)
    add_library(ph_fentry_profiler SHARED profiler.cpp ${stub})
    target_link_libraries(ph_fentry_profiler PRIVATE lookup)
endif()
if(WIN32)
    add_custom_target(stage ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:clang_phase_bench>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:${runtime}>"
                "$<TARGET_FILE_DIR:clang_phase_bench>" VERBATIM)
    add_dependencies(clang_phase_bench stage)
endif()
configure_file(analyze_llvm_phases.py clang_phase_analyzer COPYONLY
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE
                     WORLD_READ WORLD_EXECUTE)

if(PH_PHASE_CUDA)
    enable_language(CUDA)
    add_executable(phase_reduce reduce.cu)
    set_target_properties(phase_reduce PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
endif()

if(BUILD_TESTING)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}")
    set(data "${CMAKE_CURRENT_BINARY_DIR}/fixture")
    set(plan "${data}/plan")
    add_test(NAME generate COMMAND Python3::Interpreter "${src}/fixture.py" "${data}")
    set_tests_properties(generate PROPERTIES FIXTURES_SETUP input)
    add_test(NAME cluster COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_BINARY_DIR}/clang_phase_analyzer" "${data}" --out "${plan}")
    set_tests_properties(cluster PROPERTIES FIXTURES_REQUIRED input FIXTURES_SETUP trained)
    add_test(NAME replay COMMAND clang_phase_bench "${data}" --plan "${plan}"
             --events --attempts 12)
    add_test(NAME histogram COMMAND clang_phase_bench "${data}" --plan "${plan}"
             --method ph-phase-switched --samples 0 --attempts 12)
    add_test(NAME sampled COMMAND clang_phase_bench "${data}"
             --method hash-open-addr --samples 512)
    set_tests_properties(sampled PROPERTIES PASS_REGULAR_EXPRESSION
        "replay,hash-open-addr,.*histogram,25,12288,")
    set_tests_properties(replay histogram sampled PROPERTIES FIXTURES_REQUIRED trained)

    add_executable(producers producers.cpp profiler.cpp)
    target_link_libraries(producers PRIVATE lookup)
    add_test(NAME rotations COMMAND Python3::Interpreter -B "${src}/test.py"
        "${data}" "$<TARGET_FILE:producers>" "$<TARGET_FILE:clang_phase_bench>")
    set_tests_properties(rotations PROPERTIES FIXTURES_REQUIRED trained)
    if(PH_PHASE_CUDA)
        add_test(NAME reduce COMMAND phase_reduce "${data}")
        add_test(NAME gpu COMMAND clang_phase_bench "${data}"
                 --plan "${plan}" --events --gpu)
        set_tests_properties(reduce gpu PROPERTIES FIXTURES_REQUIRED trained RUN_SERIAL TRUE)
    endif()
    if(TARGET ph_fentry_profiler)
        add_executable(entry_probe probe.cpp)
        if(stub)
            target_compile_options(entry_probe PRIVATE -pg -mfentry
                "$<$<CXX_COMPILER_ID:GNU>:-fno-ipa-ra>")
            set(mode fentry)
        else()
            target_compile_options(entry_probe PRIVATE -finstrument-functions -fno-inline)
            set(mode functions)
        endif()
        target_link_libraries(entry_probe PRIVATE ph_fentry_profiler)
        add_test(NAME hook COMMAND Python3::Interpreter -B "${src}/test.py"
            "${data}" "$<TARGET_FILE:entry_probe>" ${mode})
        set_tests_properties(hook PROPERTIES FIXTURES_REQUIRED input)
    endif()
endif()
