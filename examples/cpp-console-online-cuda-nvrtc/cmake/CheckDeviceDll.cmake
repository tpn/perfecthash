# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Resolve the tool during configuration, even for a source-built DLL.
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

# Linking against a current import library cannot detect a stale DLL.
# Inspect the export table without loading the DLL on the build host.
function(ph_check_dll_exports dll result runtime)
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
            set(report "${exports}")
            if(status STREQUAL "0")
                break()
            endif()
        endif()
    endforeach()
    if(NOT status STREQUAL "0" AND CMAKE_OBJDUMP)
        execute_process(COMMAND "${CMAKE_COMMAND}" -E env LC_ALL=C
            "${CMAKE_OBJDUMP}" -p "${dll}"
            OUTPUT_VARIABLE exports RESULT_VARIABLE status ERROR_QUIET)
        set(report "${exports}")
        # GNU and LLVM objdump also list PE imports before the exports.
        string(FIND "${exports}" "[Ordinal/Name Pointer] Table" start)
        if(start EQUAL -1)
            string(FIND "${exports}" "Export Table:" start)
        endif()
        if(start GREATER_EQUAL 0)
            string(SUBSTRING "${exports}" ${start} -1 exports)
        else()
            set(exports "")
        endif()
    endif()
    if(NOT status STREQUAL "0")
        message(STATUS "Cannot inspect ${dll} using dumpbin or objdump.")
        return()
    endif()
    foreach(symbol IN LISTS ARGN)
        if(NOT exports MATCHES "[ \t]${symbol}([ \t\r\n]|$)")
            return()
        endif()
    endforeach()
    if(runtime)
        # dumpbin lists plain names. Both objdump variants prefix DLL Name.
        string(TOLOWER "${report}" report)
        string(REGEX MATCH "[\r\n][ \t]*(dll name:[ \t]*)?(cudart64_[0-9]+[.]dll)[ \t]*[\r\n]"
            matched "${report}")
        set(${runtime} "${CMAKE_MATCH_2}" PARENT_SCOPE)
    endif()
    set(${result} TRUE PARENT_SCOPE)
endfunction()

# The optional third argument receives the solver's CUDA runtime DLL name.
macro(ph_check_device_dll dll result)
    ph_check_dll_exports("${dll}" "${result}" "${ARGN}"
        PhOnlineJitCreateTableFromDeviceKeys64Ex
        PhOnlineJitGetCudaDeviceTable PhOnlineJitReleaseCudaTable)
endmacro()
