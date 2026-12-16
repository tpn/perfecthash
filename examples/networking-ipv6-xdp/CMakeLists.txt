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
        # Keep user overrides distinct from discovery. A build tree can
        # outlive a system LLVM installation or switch compilers.
        function(resolve_tool result override hint)
            if(NOT "${override}" STREQUAL "" AND
               NOT "${override}" MATCHES "(^|-)NOTFOUND$")
                if(override MATCHES "/")
                    get_filename_component(path "${override}" ABSOLUTE
                                           BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
                    set(${result} "${path}" PARENT_SCOPE)
                    return()
                endif()
                set(ARGN "${override}")
            endif()
            find_program(networking_tool NAMES ${ARGN} HINTS "${hint}")
            set(${result} "${networking_tool}" PARENT_SCOPE)
            unset(networking_tool CACHE)
        endfunction()

        set(names clang clang-23 clang-22 clang-21 clang-20 clang-19
                  clang-18 clang-17 clang-16 clang-15 clang-14)
        if(DEFINED BPF_CLANG AND NOT BPF_CLANG STREQUAL "" AND
           NOT BPF_CLANG MATCHES "(^|-)NOTFOUND$")
            string(REPLACE ";" "\;" names "${BPF_CLANG}")
        endif()
        set(probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/networking-bpf")
        file(WRITE "${probe}.c" [=[/*++
Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0
--*/

int
Probe(
    void
    )
{
    return 0;
}
]=])
        set(found_tools FALSE)
        foreach(name IN LISTS names)
            resolve_tool(compiler "${name}" "")
            if(NOT compiler)
                continue()
            endif()
            file(REMOVE "${probe}.o" "${probe}.bin")
            execute_process(COMMAND "${compiler}" -target bpf -O2 -x c -c
                                    "${probe}.c" -o "${probe}.o"
                            RESULT_VARIABLE status ERROR_QUIET)
            if(NOT status STREQUAL "0" OR NOT EXISTS "${probe}.o")
                continue()
            endif()
            get_filename_component(dir "${compiler}" DIRECTORY)
            execute_process(COMMAND "${compiler}" --version OUTPUT_VARIABLE version)
            string(REGEX MATCH "clang version ([0-9]+)" matched "${version}")
            set(major "${CMAKE_MATCH_1}")
            resolve_tool(dump "${BPF_OBJDUMP}" "${dir}"
                         llvm-objdump-${major} llvm-objdump)
            resolve_tool(copy "${BPF_OBJCOPY}" "${dir}"
                         llvm-objcopy-${major} llvm-objcopy)
            if(NOT dump OR NOT copy)
                continue()
            endif()
            execute_process(COMMAND "${dump}" -dr "${probe}.o"
                            RESULT_VARIABLE dump_status OUTPUT_VARIABLE listing
                            ERROR_QUIET)
            execute_process(COMMAND "${copy}" --dump-section ".text=${probe}.bin"
                                    "${probe}.o"
                            RESULT_VARIABLE copy_status OUTPUT_QUIET ERROR_QUIET)
            if(dump_status STREQUAL "0" AND listing MATCHES "exit" AND
               copy_status STREQUAL "0" AND EXISTS "${probe}.bin")
                set(found_tools TRUE)
                break()
            endif()
        endforeach()
        if(NOT found_tools)
            message(FATAL_ERROR "Need BPF_CLANG with the BPF target, BPF_OBJDUMP and BPF_OBJCOPY")
        endif()
        find_path(BPF_INCLUDE bpf/bpf_helpers.h REQUIRED)
        find_path(ARCH_INCLUDE asm/types.h REQUIRED)
        add_test(NAME synthetic-rules COMMAND "${Python3_EXECUTABLE}" -B
                 "${CMAKE_CURRENT_SOURCE_DIR}/test_rules.py")
        test_prefix(emit-ipv4 emitter)
        test_prefix(replay-ipv4 interpreter)
        set(emit "${emitter}$<TARGET_FILE:emit-ipv4>")
        set(replay "${interpreter}$<TARGET_FILE:replay-ipv4>")
        function(add_xdp_replay name input)
            # Expand only the launcher lists, never a literal path separator.
            foreach(arg IN ITEMS compiler dump copy BPF_INCLUDE ARCH_INCLUDE input)
                string(REPLACE ";" "\;" ${arg} "${${arg}}")
            endforeach()
            add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" -B
                     "${CMAKE_CURRENT_SOURCE_DIR}/check_bpf.py"
                     "${compiler}" "${dump}" "${copy}"
                     "${BPF_INCLUDE}" "${ARCH_INCLUDE}" "${input}"
                     "--emit=$<JOIN:${emit},;--emit=>"
                     "--replay=$<JOIN:${replay},;--replay=>"
                     COMMAND_EXPAND_LISTS)
        endfunction()
        add_xdp_replay(offline-xdp --synthetic)
        set_tests_properties(offline-xdp PROPERTIES TIMEOUT 300)

        set(NETWORKING_IPV4_KEYS "" CACHE FILEPATH "Optional additional IPv4 fixture")
        if(NOT NETWORKING_IPV4_KEYS STREQUAL "")
            add_xdp_replay(extra-xdp "--keys=${NETWORKING_IPV4_KEYS}")
            set_tests_properties(extra-xdp PROPERTIES TIMEOUT 600)
        endif()
    endif()
endif()
