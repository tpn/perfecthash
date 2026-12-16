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
    # Pass each property as a single argument. COMMAND_EXPAND_LISTS would
    # split literal paths and discard empty elements on older versions.
    if(POLICY CMP0158)
        cmake_policy(GET CMP0158 emulator_policy)
    endif()
    if(POLICY CMP0178)
        cmake_policy(GET CMP0178 empty_policy)
    endif()
    set(keep_empty "$<STREQUAL:${empty_policy},NEW>")
    function(test_command target prefix)
        set(launcher "")
        set(emulator "")
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.29)
            set(launcher "$<TARGET_GENEX_EVAL:${target},$<TARGET_PROPERTY:${target},TEST_LAUNCHER>>")
        endif()
        if(CMAKE_CROSSCOMPILING OR NOT emulator_policy STREQUAL "NEW")
            set(emulator "$<TARGET_PROPERTY:${target},CROSSCOMPILING_EMULATOR>")
            if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.29)
                set(emulator "$<TARGET_GENEX_EVAL:${target},${emulator}>")
            endif()
        endif()
        set(${prefix}_launcher "${launcher}" PARENT_SCOPE)
        set(${prefix}_emulator "${emulator}" PARENT_SCOPE)
    endfunction()
    add_test(NAME launcher-arguments
             COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_commands.py"
                     [=[wrapper;--begin-replay-ipv4;path with spaces\]=] "" emit
                     "" [=[env;;PH_TEST=1;--tag=a\;b;[x;y]]=] replay)
    test_command(route-check route)
    add_test(NAME route-extraction
             COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_rib.py"
                     --commands "${keep_empty}" "${route_launcher}" "${route_emulator}"
                     "$<TARGET_FILE:route-check>")
endif()

option(NETWORKING_TEST_XDP "Compile and replay XDP fixtures on Linux" OFF)
if(NETWORKING_TEST_XDP)
    if(CMAKE_CROSSCOMPILING OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
       NOT CMAKE_CXX_BYTE_ORDER STREQUAL "LITTLE_ENDIAN" OR
       NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "Offline XDP tests require native little-endian 64-bit Linux")
    endif()
    find_package(PerfectHash CONFIG REQUIRED)
    if(NOT TARGET PerfectHash::PerfectHashOnlineCore)
        message(FATAL_ERROR "Install the online SDK from this checkout (see README.md)")
    endif()
    try_compile(sdk_compatible "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/sdk-check"
                "${CMAKE_CURRENT_SOURCE_DIR}/emit.cpp" CXX_STANDARD 17
                LINK_LIBRARIES PerfectHash::PerfectHashOnlineCore
                OUTPUT_VARIABLE sdk_log)
    if(NOT sdk_compatible)
        message(FATAL_ERROR "Cannot build emit-ipv4 with the selected PerfectHash SDK. "
                "Install the SDK from this checkout (see README.md).\n${sdk_log}")
    endif()
    find_package(ubpf CONFIG REQUIRED)
    add_executable(emit-ipv4 emit.cpp)
    target_compile_features(emit-ipv4 PRIVATE cxx_std_17)
    target_link_libraries(emit-ipv4 PRIVATE PerfectHash::PerfectHashOnlineCore)
    add_executable(replay-ipv4 replay.cpp)
    target_compile_features(replay-ipv4 PRIVATE cxx_std_17)
    target_link_libraries(replay-ipv4 PRIVATE ubpf::ubpf)

    if(BUILD_TESTING)
        # Prefer tools next to Clang. Consider later copies of the same
        # name too, since the first installation may omit BPF support.
        function(tool_candidates result override hint)
            if(NOT "${override}" STREQUAL "" AND
               NOT "${override}" MATCHES "(^|-)NOTFOUND$")
                if(override MATCHES "/")
                    get_filename_component(path "${override}" ABSOLUTE
                                           BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
                    string(REPLACE ";" "\;" path "${path}")
                    set(${result} "${path}" PARENT_SCOPE)
                    return()
                endif()
                string(REPLACE ";" "\;" ARGN "${override}")
            endif()
            # A missing individual name is expected even in required mode.
            set(CMAKE_FIND_REQUIRED FALSE)
            set(candidates "")
            if(hint)
                foreach(name IN LISTS ARGN)
                    if(EXISTS "${hint}/${name}")
                        string(REPLACE ";" "\;" path "${hint}/${name}")
                        list(APPEND candidates "${path}")
                    endif()
                endforeach()
            endif()
            set(ignored "${CMAKE_IGNORE_PATH}")
            foreach(name IN LISTS ARGN)
                set(CMAKE_IGNORE_PATH "${ignored}")
                while(TRUE)
                    find_program(networking_tool NAMES "${name}")
                    set(path "${networking_tool}")
                    unset(networking_tool CACHE)
                    if(NOT path)
                        break()
                    endif()
                    get_filename_component(location "${path}" DIRECTORY)
                    if(location IN_LIST CMAKE_IGNORE_PATH)
                        break()
                    endif()
                    string(REPLACE ";" "\;" location "${location}")
                    list(APPEND CMAKE_IGNORE_PATH "${location}")
                    if(NOT path IN_LIST candidates)
                        string(REPLACE ";" "\;" path "${path}")
                        list(APPEND candidates "${path}")
                    endif()
                endwhile()
            endforeach()
            set(${result} "${candidates}" PARENT_SCOPE)
        endfunction()

        tool_candidates(compilers "${BPF_CLANG}" ""
                        clang clang-23 clang-22 clang-21 clang-20 clang-19
                        clang-18 clang-17 clang-16 clang-15 clang-14)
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
        foreach(clang IN LISTS compilers)
            file(REMOVE "${probe}.o" "${probe}.bin")
            execute_process(COMMAND "${clang}" -target bpf -O2 -x c -c
                                    "${probe}.c" -o "${probe}.o"
                            RESULT_VARIABLE status ERROR_QUIET)
            if(NOT status STREQUAL "0" OR NOT EXISTS "${probe}.o")
                continue()
            endif()
            get_filename_component(dir "${clang}" DIRECTORY)
            execute_process(COMMAND "${clang}" --version OUTPUT_VARIABLE version)
            string(REGEX MATCH "clang version ([0-9]+)" matched "${version}")
            set(major "${CMAKE_MATCH_1}")
            tool_candidates(dumps "${BPF_OBJDUMP}" "${dir}"
                            llvm-objdump-${major} llvm-objdump)
            set(dump "")
            foreach(candidate IN LISTS dumps)
                execute_process(COMMAND "${candidate}" -dr "${probe}.o"
                                RESULT_VARIABLE status
                                OUTPUT_VARIABLE listing ERROR_QUIET)
                if(status STREQUAL "0" AND
                   listing MATCHES "[\r\n][ \t]*[0-9a-fA-F]+:[^\r\n]*[ \t]exit[ \t]*[\r\n]")
                    set(dump "${candidate}")
                    break()
                endif()
            endforeach()
            if(NOT dump)
                continue()
            endif()
            tool_candidates(copies "${BPF_OBJCOPY}" "${dir}"
                            llvm-objcopy-${major} llvm-objcopy)
            foreach(objcopy IN LISTS copies)
                file(REMOVE "${probe}.bin")
                execute_process(COMMAND "${objcopy}" --dump-section
                                ".text=${probe}.bin" "${probe}.o"
                                RESULT_VARIABLE status OUTPUT_QUIET ERROR_QUIET)
                if(status STREQUAL "0" AND EXISTS "${probe}.bin")
                    file(SIZE "${probe}.bin" bytes)
                    if(bytes GREATER 0)
                        set(compiler "${clang}")
                        set(copy "${objcopy}")
                        set(found_tools TRUE)
                        break()
                    endif()
                endif()
            endforeach()
            if(found_tools)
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
        test_command(emit-ipv4 emit)
        test_command(replay-ipv4 replay)
        function(add_xdp_replay name input)
            add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" -B
                     "${CMAKE_CURRENT_SOURCE_DIR}/check_bpf.py"
                     "${compiler}" "${dump}" "${copy}"
                     "${BPF_INCLUDE}" "${ARCH_INCLUDE}" "${input}"
                     --commands "${keep_empty}"
                     "${emit_launcher}" "${emit_emulator}" "$<TARGET_FILE:emit-ipv4>"
                     "${replay_launcher}" "${replay_emulator}" "$<TARGET_FILE:replay-ipv4>")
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
