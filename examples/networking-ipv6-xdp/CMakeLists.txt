# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(networking-ipv6-xdp LANGUAGES CXX)
include(CTest)

add_executable(route-check route_check.cpp)
target_compile_features(route-check PRIVATE cxx_std_17)
if(MINGW)
    target_link_options(route-check PRIVATE -municode)
endif()

if(BUILD_TESTING)
    find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
    add_test(NAME route-boundaries COMMAND route-check)
    # Mirror CTest's executable prefix for subprocesses started by Python.
    function(test_prefix target result)
        set(prefix "")
        set(properties TEST_LAUNCHER)
        if(POLICY CMP0158)
            cmake_policy(GET CMP0158 emulator_policy)
        endif()
        if(CMAKE_CROSSCOMPILING OR NOT emulator_policy STREQUAL "NEW")
            list(APPEND properties CROSSCOMPILING_EMULATOR)
        endif()
        foreach(property IN LISTS properties)
            set(value "$<TARGET_GENEX_EVAL:${target},$<TARGET_PROPERTY:${target},${property}>>")
            string(APPEND prefix "$<$<NOT:$<STREQUAL:${value},>>:${value};>")
        endforeach()
        set(${result} "${prefix}" PARENT_SCOPE)
    endfunction()
    test_prefix(route-check launcher)
    add_test(NAME route-extraction
             COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_rib.py"
                     --checker
                     "${launcher}$<TARGET_FILE:route-check>"
             COMMAND_EXPAND_LISTS)
endif()

option(NETWORKING_TEST_XDP "Compile and replay XDP fixtures on Linux" OFF)
if(NETWORKING_TEST_XDP)
    if(CMAKE_CROSSCOMPILING OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
       NOT CMAKE_CXX_BYTE_ORDER STREQUAL "LITTLE_ENDIAN" OR
       NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "Offline XDP tests require native little-endian 64-bit Linux")
    endif()
    find_package(PerfectHash CONFIG REQUIRED)
    find_package(ubpf CONFIG REQUIRED)
    add_executable(emit-ipv4 emit.cpp)
    target_compile_features(emit-ipv4 PRIVATE cxx_std_17)
    target_link_libraries(emit-ipv4 PRIVATE PerfectHash::PerfectHashOnlineCore)
    add_executable(replay-ipv4 replay.cpp)
    target_compile_features(replay-ipv4 PRIVATE cxx_std_17)
    target_link_libraries(replay-ipv4 PRIVATE ubpf::ubpf)

    if(BUILD_TESTING)
        # Distribution and local Clang builds can have different backends.
        if(DEFINED BPF_CLANG)
            set(candidates "${BPF_CLANG}")
        else()
            find_program(default_clang NAMES clang)
            find_program(versioned_clang NAMES clang-18)
            set(candidates "${default_clang}" "${versioned_clang}")
        endif()
        set(bpf_status "missing")
        foreach(compiler IN LISTS candidates)
            execute_process(COMMAND "${compiler}" -target bpf -O2 -x c -c
                                    /dev/null -o /dev/null
                            RESULT_VARIABLE bpf_status ERROR_QUIET)
            if(bpf_status STREQUAL "0")
                set(BPF_CLANG "${compiler}")
                break()
            endif()
        endforeach()
        if(NOT bpf_status STREQUAL "0")
            message(FATAL_ERROR "Set BPF_CLANG to Clang with the BPF target")
        endif()
        find_program(BPF_OBJDUMP NAMES llvm-objdump llvm-objdump-18 REQUIRED)
        find_program(BPF_OBJCOPY NAMES llvm-objcopy llvm-objcopy-18 REQUIRED)
        find_path(BPF_INCLUDE bpf/bpf_helpers.h REQUIRED)
        find_path(ARCH_INCLUDE asm/types.h REQUIRED)
        add_test(NAME synthetic-rules COMMAND "${Python3_EXECUTABLE}" -B
                 "${CMAKE_CURRENT_SOURCE_DIR}/test_rules.py")
        test_prefix(emit-ipv4 emitter)
        test_prefix(replay-ipv4 interpreter)
        set(emit "${emitter}$<TARGET_FILE:emit-ipv4>")
        set(replay "${interpreter}$<TARGET_FILE:replay-ipv4>")
        function(add_xdp_replay name input)
            add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" -B
                     "${CMAKE_CURRENT_SOURCE_DIR}/check_bpf.py"
                     "${BPF_CLANG}" "${BPF_OBJDUMP}" "${BPF_OBJCOPY}"
                     "${BPF_INCLUDE}" "${ARCH_INCLUDE}" "${input}"
                     "--emit=$<JOIN:${emit},;--emit=>"
                     "--replay=$<JOIN:${replay},;--replay=>"
                     COMMAND_EXPAND_LISTS)
        endfunction()
        add_xdp_replay(offline-xdp synthetic)
        set_tests_properties(offline-xdp PROPERTIES TIMEOUT 300)

        set(NETWORKING_IPV4_KEYS "" CACHE FILEPATH "Optional additional IPv4 fixture")
        if(NETWORKING_IPV4_KEYS)
            add_xdp_replay(extra-xdp "${NETWORKING_IPV4_KEYS}")
            set_tests_properties(extra-xdp PROPERTIES TIMEOUT 600)
        endif()
    endif()
endif()
