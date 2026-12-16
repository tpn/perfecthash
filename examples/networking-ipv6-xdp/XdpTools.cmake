# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Keep explicit paths separate from discovery. Reconfigure from scratch
# when an installation moves or a compiler changes.
function(xdp_header result header)
    if(NOT "${${result}}" STREQUAL "" AND NOT "${${result}}" MATCHES "(^|-)NOTFOUND$")
        get_filename_component(root "${${result}}" ABSOLUTE
                               BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
    else()
        # A native compiler can find headers through its own sysroot
        # even if CMake cannot. Test builds need a path for BPF Clang.
        set(CMAKE_FIND_REQUIRED FALSE)
        find_path(xdp_include "${header}")
        set(root "${xdp_include}")
        unset(xdp_include CACHE)
        if(NOT root)
            if(BUILD_TESTING)
                message(FATAL_ERROR "Missing ${header}. Set ${result} to its include root")
            endif()
            set(${result} "" PARENT_SCOPE)
            return()
        endif()
    endif()
    if(NOT EXISTS "${root}/${header}" OR IS_DIRECTORY "${root}/${header}")
        message(FATAL_ERROR "Invalid ${result}. Missing ${root}/${header}")
    endif()
    set(${result} "${root}" PARENT_SCOPE)
endfunction()

# Report failed candidates only if discovery exhausts all options.
function(xdp_failure path reason detail)
    set_property(DIRECTORY APPEND_STRING PROPERTY NETWORKING_XDP_ERRORS
                 "\n${path}: ${reason}\n${detail}")
endfunction()

# A successful compiler probe also supplies the two compatible object tools.
function(xdp_probe tool path)
    set(valid FALSE PARENT_SCOPE)
    if(tool STREQUAL "clang")
        file(REMOVE "${probe}.o")
        execute_process(COMMAND "${path}" -target bpf -O2 -g -Wall -Werror
                                -Werror=declaration-after-statement
                                -I "${ARCH_INCLUDE}" -I "${BPF_INCLUDE}"
                                -include "${probe}.h" -c "${classifier}" -o "${probe}.o"
                        RESULT_VARIABLE status ERROR_VARIABLE detail)
        if(NOT status STREQUAL "0" OR NOT EXISTS "${probe}.o")
            xdp_failure("${path}" "classifier compilation failed (${status})" "${detail}")
            return()
        endif()
        get_filename_component(dir "${path}" DIRECTORY)
        execute_process(COMMAND "${path}" --version OUTPUT_VARIABLE version ERROR_QUIET)
        string(REGEX MATCH "clang version ([0-9]+)" matched "${version}")
        set(major "${CMAKE_MATCH_1}")
        xdp_find(dump llvm-objdump "${BPF_OBJDUMP}" "${dir}")
        if(NOT dump)
            return()
        endif()
        xdp_find(copy llvm-objcopy "${BPF_OBJCOPY}" "${dir}")
        if(NOT copy)
            return()
        endif()
        set(dump "${dump}" PARENT_SCOPE)
        set(copy "${copy}" PARENT_SCOPE)
    elseif(tool STREQUAL "llvm-objdump")
        execute_process(COMMAND "${path}" -dr "${probe}.o"
                        RESULT_VARIABLE status OUTPUT_VARIABLE listing ERROR_VARIABLE detail)
        if(NOT status STREQUAL "0" OR NOT
           listing MATCHES "[\r\n][ \t]*[0-9a-fA-F]+:[^\r\n]*[ \t]exit[ \t]*[\r\n]")
            xdp_failure("${path}" "missing XDP disassembly (${status})" "${detail}")
            return()
        endif()
    else()
        file(REMOVE "${probe}.bin")
        execute_process(COMMAND "${path}" --dump-section "xdp=${probe}.bin" "${probe}.o"
                        RESULT_VARIABLE status OUTPUT_QUIET ERROR_VARIABLE detail)
        if(NOT status STREQUAL "0" OR NOT EXISTS "${probe}.bin")
            xdp_failure("${path}" "XDP extraction failed (${status})" "${detail}")
            return()
        endif()
        file(SIZE "${probe}.bin" bytes)
        if(NOT bytes)
            xdp_failure("${path}" "empty XDP section" "${detail}")
            return()
        endif()
    endif()
    set(valid TRUE PARENT_SCOPE)
endfunction()

# Probe one path at a time. Paths need not be representable as list elements.
# Exclusions for failed candidates apply only to this name and this search.
function(xdp_search result tool name hint)
    set(CMAKE_FIND_REQUIRED FALSE)
    set(ignored "${CMAKE_IGNORE_PATH}")
    while(TRUE)
        if(hint)
            find_program(xdp_candidate NAMES "${name}" PATHS "${hint}" NO_DEFAULT_PATH)
        else()
            find_program(xdp_candidate NAMES "${name}")
        endif()
        set(path "${xdp_candidate}")
        unset(xdp_candidate CACHE)
        if(NOT path)
            return()
        endif()
        string(SHA256 id "${tool}:${path}")
        if(seen_${id})
            return()
        endif()
        set(seen_${id} TRUE)
        set(rejected "${CMAKE_IGNORE_PATH}")
        set(CMAKE_IGNORE_PATH "${ignored}")
        xdp_probe("${tool}" "${path}")
        if(valid)
            set(${result} "${path}" PARENT_SCOPE)
            if(tool STREQUAL "clang")
                set(dump "${dump}" PARENT_SCOPE)
                set(copy "${copy}" PARENT_SCOPE)
            endif()
            return()
        endif()
        get_filename_component(location "${path}" DIRECTORY)
        string(REPLACE ";" "\;" location "${location}")
        set(CMAKE_IGNORE_PATH "${rejected}")
        list(APPEND CMAKE_IGNORE_PATH "${location}")
    endwhile()
endfunction()

function(xdp_find result tool override hint)
    set(found "")
    if(NOT "${override}" STREQUAL "" AND NOT "${override}" MATCHES "(^|-)NOTFOUND$")
        if(override MATCHES "/")
            get_filename_component(path "${override}" ABSOLUTE
                                   BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
            xdp_probe("${tool}" "${path}")
            if(valid)
                set(found "${path}")
            endif()
            set(names "")
        else()
            string(REPLACE ";" "\;" names "${override}")
        endif()
    else()
        set(names "${tool}")
        if(major AND NOT tool STREQUAL "clang")
            list(PREPEND names "${tool}-${major}")
        endif()
        foreach(number IN ITEMS 23 22 21 20 19 18 17 16 15 14)
            if(NOT "${tool}-${number}" IN_LIST names)
                list(APPEND names "${tool}-${number}")
            endif()
        endforeach()
    endif()
    if(hint)
        foreach(name IN LISTS names)
            xdp_search(found "${tool}" "${name}" "${hint}")
            if(found)
                break()
            endif()
        endforeach()
    endif()
    if(NOT found)
        foreach(name IN LISTS names)
            xdp_search(found "${tool}" "${name}" "")
            if(found)
                break()
            endif()
        endforeach()
    endif()
    if(NOT found)
        xdp_failure("${tool}" "no usable executable" "Override: '${override}'")
    endif()
    set(${result} "${found}" PARENT_SCOPE)
    if(found AND tool STREQUAL "clang")
        set(dump "${dump}" PARENT_SCOPE)
        set(copy "${copy}" PARENT_SCOPE)
    endif()
endfunction()

# Older UAPI headers can compile without declaring the XDP ABI.
function(xdp_native_check result root)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_REQUIRED_LIBRARIES ubpf::ubpf)
    set(CMAKE_CXX_STANDARD 17)
    if(root)
        # Pass the include as a target property. A plain try_compile
        # include list splits paths containing literal semicolons.
        add_library(networking-arch-headers INTERFACE IMPORTED)
        string(REPLACE ";" "\;" path "${root}")
        string(REPLACE "$<" "$<1:$><" path "${path}")
        set_property(TARGET networking-arch-headers PROPERTY
                     INTERFACE_INCLUDE_DIRECTORIES "${path}")
        list(APPEND CMAKE_REQUIRED_LIBRARIES networking-arch-headers)
    endif()
    unset(NETWORKING_HAS_XDP_ABI CACHE)
    check_cxx_source_compiles([=[
        #include <ubpf.h>
        #include <linux/bpf.h>
        int main() {
            xdp_md Context{};
            return Context.data == Context.data_end ? XDP_PASS : XDP_DROP;
        }
    ]=] NETWORKING_HAS_XDP_ABI)
    cmake_pop_check_state()
    set(${result} "${NETWORKING_HAS_XDP_ABI}" PARENT_SCOPE)
endfunction()

# An explicit root applies to both compilers. Otherwise prefer the
# native compiler's own headers when they provide the required ABI.
set(native_ready FALSE)
if("${ARCH_INCLUDE}" STREQUAL "" OR "${ARCH_INCLUDE}" MATCHES "(^|-)NOTFOUND$")
    xdp_native_check(native_ready "")
endif()
if(BUILD_TESTING OR NOT native_ready)
    xdp_header(ARCH_INCLUDE asm/types.h)
endif()
if(NOT native_ready)
    if(ARCH_INCLUDE)
        xdp_native_check(native_ready "${ARCH_INCLUDE}")
    endif()
    if(NOT native_ready)
        message(FATAL_ERROR "replay-ipv4 needs Linux UAPI headers with xdp_md, "
                "XDP_PASS and XDP_DROP. Check ARCH_INCLUDE.")
    endif()
    target_link_libraries(replay-ipv4 PRIVATE networking-arch-headers)
endif()
if(NOT BUILD_TESTING)
    return()
endif()

xdp_header(BPF_INCLUDE bpf/bpf_helpers.h)
set(probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/networking-bpf")
# Exercise the same headers, map declaration and XDP section as replay.
# These constants describe a small CompactPilot layout for compilation only.
set(classifier "${CMAKE_CURRENT_LIST_DIR}/classifier.bpf.c")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${classifier}")
file(WRITE "${probe}.h" [=[/*++
Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0
--*/
#define USE_PILOT 1U
#define RULE_COUNT 1001U
#define INDEX_WORDS 81U
#define SEED_ONE 3947884424U
#define SEED_TWO 3127504016U
#define PARTS 1U
#define BUCKETS 279U
#define SLOTS 1012U
#define REMAPS 11U
]=])
xdp_find(compiler clang "${BPF_CLANG}" "")
if(NOT compiler)
    get_property(errors DIRECTORY PROPERTY NETWORKING_XDP_ERRORS)
    message(FATAL_ERROR "Need BPF_CLANG with the BPF target, BPF_OBJDUMP and BPF_OBJCOPY"
            "${errors}")
endif()
