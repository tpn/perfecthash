# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Keep explicit paths separate from discovery. Reconfigure from scratch
# when an installation moves or a compiler changes.
function(xdp_header result header)
    if(NOT "${${result}}" STREQUAL "" AND NOT "${${result}}" MATCHES "(^|-)NOTFOUND$")
        get_filename_component(root "${${result}}" ABSOLUTE
                               BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
    else()
        # A compiler sysroot or the selected UAPI tree can already
        # supply asm/types.h without a separate architecture root.
        set(CMAKE_FIND_REQUIRED FALSE)
        find_path(xdp_include "${header}")
        set(root "${xdp_include}")
        unset(xdp_include CACHE)
        if(NOT root)
            if(result STREQUAL "BPF_INCLUDE" OR result STREQUAL "BPF_UAPI_INCLUDE")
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
                                -iquote "${BPF_INCLUDE}" ${uapi_flags} ${arch_flags}
                                -include "${probe}.h" -c "${classifier}" -o "${probe}.o"
                        RESULT_VARIABLE status ERROR_VARIABLE detail)
        if(NOT status STREQUAL "0" OR NOT EXISTS "${probe}.o")
            xdp_failure("${path}" "classifier compilation failed (${status})" "${detail}")
            return()
        endif()
        get_filename_component(dir "${path}" DIRECTORY)
        get_filename_component(real "${path}" REALPATH)
        get_filename_component(resolved "${real}" DIRECTORY)
        if(resolved STREQUAL dir)
            set(resolved "")
        endif()
        execute_process(COMMAND "${path}" --version OUTPUT_VARIABLE version ERROR_QUIET)
        string(REGEX MATCH "clang version ([0-9]+)" matched "${version}")
        set(major "${CMAKE_MATCH_1}")
        xdp_find(dump llvm-objdump "${BPF_OBJDUMP}" "${dir}" "${resolved}")
        if(NOT dump)
            return()
        endif()
        xdp_find(copy llvm-objcopy "${BPF_OBJCOPY}" "${dir}" "${resolved}")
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

# CMake 3.25+ can reject a specific executable across all search roots.
function(xdp_unseen result candidate)
    string(SHA256 id "${tool}:${candidate}")
    if(seen_${id})
        set(${result} FALSE PARENT_SCOPE)
    endif()
endfunction()

# Older find_program has no validator. A directory containing a stray
# bracket cannot be combined with other exclusions in a CMake list.
# Filter rejected tools out of POSIX PATH without splitting on semicolons.
function(xdp_legacy_path result name)
    set(rest "$ENV{PATH}:")
    set(filtered "")
    set(separator "")
    while(NOT rest STREQUAL "")
        string(FIND "${rest}" ":" end)
        string(SUBSTRING "${rest}" 0 ${end} entry)
        math(EXPR next "${end} + 1")
        string(SUBSTRING "${rest}" ${next} -1 rest)
        # Compare the resolved executable, including any CMake sysroot.
        # A bare PATH entry can name a different file on the build host.
        find_program(xdp_entry NAMES "${name}" PATHS "${entry}" NO_DEFAULT_PATH
                     ${ARGN})
        set(path "${xdp_entry}")
        unset(xdp_entry CACHE)
        string(SHA256 id "${tool}:${path}")
        if(entry STREQUAL "" OR NOT seen_${id})
            string(APPEND filtered "${separator}${entry}")
            set(separator ":")
        endif()
    endwhile()
    set(${result} "${filtered}" PARENT_SCOPE)
endfunction()

# Exclusions apply only to this name and this search. Probe each path once
# even if it appears in more than one CMake or environment search root.
function(xdp_search result tool name hint)
    set(CMAKE_FIND_REQUIRED FALSE)
    set(ignored "${CMAKE_IGNORE_PATH}")
    set(validator "")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
        set(validator VALIDATOR xdp_unseen)
    endif()
    set(original "$ENV{PATH}")
    set(search "${original}")
    set(path_only FALSE)
    while(TRUE)
        if(path_only)
            xdp_legacy_path(search "${name}" ${ARGN})
            set(ENV{PATH} "${search}")
            find_program(xdp_candidate NAMES "${name}" PATHS ENV PATH NO_DEFAULT_PATH
                         ${ARGN})
            set(ENV{PATH} "${original}")
        elseif(hint)
            find_program(xdp_candidate NAMES "${name}" PATHS "${hint}" NO_DEFAULT_PATH
                         ${validator} ${ARGN})
        elseif(validator OR search STREQUAL original)
            find_program(xdp_candidate NAMES "${name}" ${validator} ${ARGN})
        else()
            set(ENV{PATH} "${search}")
            find_program(xdp_candidate NAMES "${name}" ${ARGN})
            set(ENV{PATH} "${original}")
        endif()
        set(path "${xdp_candidate}")
        unset(xdp_candidate CACHE)
        if(NOT path)
            return()
        endif()
        string(SHA256 id "${tool}:${path}")
        if(NOT seen_${id})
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
            set(CMAKE_IGNORE_PATH "${rejected}")
            if(validator OR path_only)
                continue()
            endif()
            if(NOT hint AND path MATCHES "[][]")
                xdp_legacy_path(filtered "${name}" ${ARGN})
                if(NOT filtered STREQUAL search)
                    set(search "${filtered}")
                    continue()
                endif()
            endif()
        endif()
        # A filtered PATH entry can also be a CMake search root.
        if(validator OR path_only)
            return()
        endif()
        if(excluded_${id})
            # Several unbalanced CMake roots cannot be excluded together.
            # Keep the caller's exclusions and try the remaining PATH tools.
            if(hint OR (DEFINED CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH
                        AND NOT CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH))
                return()
            endif()
            set(CMAKE_IGNORE_PATH "${ignored}")
            set(path_only TRUE)
            continue()
        endif()
        set(excluded_${id} TRUE)
        get_filename_component(location "${path}" DIRECTORY)
        string(REPLACE ";" "\;" location "${location}")
        # Keep any unbalanced final entry at the end of the list.
        string(REGEX REPLACE "[^[]" "" opens "${location}")
        string(REGEX REPLACE "[^]]" "" closes "${location}")
        string(LENGTH "${opens}" left)
        string(LENGTH "${closes}" right)
        if(NOT left EQUAL right)
            list(APPEND CMAKE_IGNORE_PATH "${location}")
        else()
            list(PREPEND CMAKE_IGNORE_PATH "${location}")
        endif()
    endwhile()
endfunction()

function(xdp_find result tool override hint resolved)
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
    # Search beside the configured compiler, then its symlink target,
    # then on the normal CMake search path (the first empty hint).
    foreach(location IN ITEMS "${hint}" "${resolved}" "")
        foreach(name IN LISTS names)
            xdp_search(found "${tool}" "${name}" "${location}")
            # Legacy exclusions can hide both the rooted and host copies
            # of a tool. Retry the host only when the caller allows both.
            if(NOT found AND CMAKE_VERSION VERSION_LESS 3.25 AND
               (CMAKE_FIND_ROOT_PATH OR CMAKE_SYSROOT OR CMAKE_SYSROOT_COMPILE OR
                CMAKE_SYSROOT_LINK) AND
               (NOT CMAKE_FIND_ROOT_PATH_MODE_PROGRAM OR
                CMAKE_FIND_ROOT_PATH_MODE_PROGRAM STREQUAL "BOTH"))
                xdp_search(found "${tool}" "${name}" "${location}"
                           NO_CMAKE_FIND_ROOT_PATH)
            endif()
            if(found)
                break()
            endif()
        endforeach()
        if(found OR NOT location)
            break()
        endif()
    endforeach()
    if(NOT found)
        xdp_failure("${tool}" "no usable executable" "Override: '${override}'")
    endif()
    set(${result} "${found}" PARENT_SCOPE)
    if(found AND tool STREQUAL "clang")
        set(dump "${dump}" PARENT_SCOPE)
        set(copy "${copy}" PARENT_SCOPE)
    endif()
endfunction()

# Check the actual replay source with the same SDK and include order.
function(xdp_native_check result root)
    set(libraries ubpf::ubpf)
    if(root)
        # Pass the include as a target property. A plain try_compile
        # include list splits paths containing literal semicolons.
        add_library(networking-arch-headers INTERFACE IMPORTED)
        string(REPLACE ";" "\;" path "${root}")
        string(REPLACE "$<" "$<1:$><" path "${path}")
        set_property(TARGET networking-arch-headers PROPERTY
                     INTERFACE_INCLUDE_DIRECTORIES "${path}")
        list(APPEND libraries networking-arch-headers)
    endif()
    networking_check_build(can_replay log "${CMAKE_CURRENT_SOURCE_DIR}/replay.cpp"
                           ${libraries})
    set(${result} "${can_replay}" PARENT_SCOPE)
    set(replay_log "${log}" PARENT_SCOPE)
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
        message(FATAL_ERROR "replay-ipv4 needs uBPF and Linux UAPI headers with "
                "xdp_md, XDP_PASS and XDP_DROP. Check the uBPF SDK and ARCH_INCLUDE.\n"
                "${replay_log}")
    endif()
    target_link_libraries(replay-ipv4 PRIVATE networking-arch-headers)
endif()
if(NOT BUILD_TESTING)
    return()
endif()

xdp_header(BPF_INCLUDE bpf/bpf_helpers.h)
set(arch_flags "")
if(ARCH_INCLUDE)
    string(REPLACE ";" "\;" arch "${ARCH_INCLUDE}")
    set(arch_flags "-I;${arch}")
endif()
set(uapi_flags "")
if(NOT "${BPF_UAPI_INCLUDE}" STREQUAL "" AND
   NOT "${BPF_UAPI_INCLUDE}" MATCHES "(^|-)NOTFOUND$")
    xdp_header(BPF_UAPI_INCLUDE linux/bpf.h)
    string(REPLACE ";" "\;" uapi "${BPF_UAPI_INCLUDE}")
    set(uapi_flags "-I;${uapi}")
else()
    set(BPF_UAPI_INCLUDE "")
endif()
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
xdp_find(compiler clang "${BPF_CLANG}" "" "")
if(NOT compiler)
    get_property(errors DIRECTORY PROPERTY NETWORKING_XDP_ERRORS)
    message(FATAL_ERROR "Need BPF_CLANG with the BPF target, BPF_OBJDUMP and BPF_OBJCOPY"
            "${errors}")
endif()
