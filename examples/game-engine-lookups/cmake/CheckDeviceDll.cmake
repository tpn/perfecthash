# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Resolve the tool during configuration, even for a source-built DLL.
function(ph_find_inspectors)
    # Each inspector is optional even when the caller requires finds.
    set(CMAKE_FIND_REQUIRED FALSE)
    get_filename_component(linker_dir "${CMAKE_LINKER}" DIRECTORY)
    if(CMAKE_SCRIPT_MODE_FILE AND configured_dumpbin)
        # The original linker directory can point back to the configured tool.
        find_program(_ph_dumpbin NAMES dumpbin PATHS "${linker_dir}")
        # CMAKE_PROGRAM_PATH in the build environment can mask the shell tool.
        find_program(_ph_shell_dumpbin NAMES dumpbin PATHS ENV PATH NO_DEFAULT_PATH)
        if(_ph_shell_dumpbin STREQUAL configured_dumpbin)
            set(_ph_shell_dumpbin "")
        endif()
    else()
        if(NOT EXISTS "${_ph_dumpbin}")
            unset(_ph_dumpbin CACHE)
        endif()
        find_program(_ph_dumpbin NAMES dumpbin HINTS "${linker_dir}")
    endif()

    # Honor toolchain and CMake program search paths independently of PATH.
    foreach(name IN ITEMS llvm_objdump objdump)
        if(NOT EXISTS "${_ph_${name}}")
            unset(_ph_${name} CACHE)
        endif()
    endforeach()
    find_program(_ph_llvm_objdump NAMES llvm-objdump)
    find_program(_ph_objdump NAMES objdump)
    foreach(name IN ITEMS _ph_dumpbin _ph_shell_dumpbin _ph_llvm_objdump _ph_objdump)
        set(${name} "${${name}}" PARENT_SCOPE)
    endforeach()
endfunction()
ph_find_inspectors()

# GNU and LLVM use different headings. Imports in adjacent sections
# must never satisfy an export check, regardless of their order.
function(ph_objdump_exports text result)
    string(REPLACE "\r" "" text "${text}")
    string(FIND "${text}" "[Ordinal/Name Pointer] Table" start)
    if(start EQUAL -1)
        string(FIND "${text}" "Export Table:" start)
    endif()
    if(start EQUAL -1)
        set(${result} "" PARENT_SCOPE)
        return()
    endif()
    string(SUBSTRING "${text}" ${start} -1 table)
    string(FIND "${table}" "\n\n" end)
    string(SUBSTRING "${table}" 0 ${end} table)
    set(${result} "${table}" PARENT_SCOPE)
endfunction()

# dumpbin /dependents emits plain dependency names. objdump -p
# prefixes each name with "DLL Name:". A static runtime has no entry.
function(ph_cudart_dependencies text result)
    string(TOLOWER "${text}" text)
    # Do not turn arbitrary paths in the inspector banner into CMake
    # list entries. Double newlines so adjacent matches share no bytes.
    string(REPLACE "\n" "\n\n" text "${text}")
    string(REGEX MATCHALL
        "\n[ \t]*(dll name:[ \t]*)?cudart64_[0-9]+[.]dll[ \t\r]*\n"
        lines "\n${text}\n")
    set(names "")
    foreach(line IN LISTS lines)
        string(REGEX MATCH "cudart64_[0-9]+[.]dll" name "${line}")
        list(APPEND names "${name}")
    endforeach()
    set(${result} "${names}" PARENT_SCOPE)
endfunction()

# Linking against a current import library cannot detect a stale DLL.
# Inspect the export table without loading the DLL on the build host.
function(ph_check_exports dll result)
    set(${result} FALSE PARENT_SCOPE)
    set(status 1)
    # At build time try the configured tool first. A different developer
    # shell may have a working dumpbin even if the first one no longer runs.
    set(previous "")
    foreach(candidate IN ITEMS configured_dumpbin _ph_dumpbin _ph_shell_dumpbin)
        set(inspector "${${candidate}}")
        if(NOT inspector STREQUAL previous AND EXISTS "${inspector}")
            set(previous "${inspector}")
            execute_process(COMMAND "${inspector}" /nologo /exports /dependents "${dll}"
                OUTPUT_VARIABLE exports RESULT_VARIABLE status ERROR_QUIET)
            if(status STREQUAL "0")
                break()
            endif()
        endif()
    endforeach()
    set(using_objdump FALSE)
    if(NOT status STREQUAL "0")
        # A configured host-only inspector may not support PE. Try
        # the configured and discovered tools, then search PATH.
        # Keep paths as individual arguments even if they contain '['.
        foreach(tool IN ITEMS "${CMAKE_OBJDUMP}" "${configured_llvm_objdump}"
                "${configured_objdump}" "${_ph_llvm_objdump}" "${_ph_objdump}"
                llvm-objdump objdump)
            if(NOT tool)
                continue()
            endif()
            string(SHA256 id "${tool}")
            if(tried_${id})
                continue()
            endif()
            set(tried_${id} TRUE)
            execute_process(COMMAND "${CMAKE_COMMAND}" -E env LC_ALL=C
                "${tool}" -p "${dll}"
                OUTPUT_VARIABLE exports RESULT_VARIABLE status ERROR_QUIET)
            if(status STREQUAL "0")
                ph_objdump_exports("${exports}" table)
                if(NOT table STREQUAL "")
                    set(using_objdump TRUE)
                    break()
                endif()
                set(status 1)
            endif()
        endforeach()
    endif()
    if(NOT status STREQUAL "0")
        message(STATUS "Cannot inspect ${dll} using dumpbin or objdump.")
        return()
    endif()
    ph_cudart_dependencies("${exports}" imports)
    set(ph_cudart_imports "${imports}" PARENT_SCOPE)
    if(using_objdump)
        set(exports "${table}")
    endif()
    foreach(symbol IN LISTS ARGN)
        if(NOT exports MATCHES "[ \t]${symbol}([ \t\r\n]|$)")
            return()
        endif()
    endforeach()
    set(${result} TRUE PARENT_SCOPE)
endfunction()
