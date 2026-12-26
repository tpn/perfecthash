# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Resolve the tool during configuration, even for a source-built DLL.
get_filename_component(linker_dir "${CMAKE_LINKER}" DIRECTORY)
if(NOT EXISTS "${_ph_dumpbin}")
    unset(_ph_dumpbin CACHE)
endif()
find_program(_ph_dumpbin NAMES dumpbin HINTS "${linker_dir}")

# Linking against a current import library cannot detect a stale DLL.
# Inspect the export table without loading the DLL on the build host.
function(ph_check_device_dll dll result)
    set(${result} FALSE PARENT_SCOPE)
    set(status 1)
    if(_ph_dumpbin)
        execute_process(COMMAND "${_ph_dumpbin}" /nologo /exports "${dll}"
            OUTPUT_VARIABLE exports RESULT_VARIABLE status ERROR_QUIET)
    endif()
    if(NOT status STREQUAL "0" AND CMAKE_OBJDUMP)
        execute_process(COMMAND "${CMAKE_COMMAND}" -E env LC_ALL=C
            "${CMAKE_OBJDUMP}" -p "${dll}"
            OUTPUT_VARIABLE exports RESULT_VARIABLE status ERROR_QUIET)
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
    foreach(symbol IN ITEMS PhOnlineJitCreateTableFromDeviceKeys64Ex
                            PhOnlineJitGetCudaDeviceTable PhOnlineJitReleaseCudaTable)
        if(NOT exports MATCHES "[ \t]${symbol}([ \t\r\n]|$)")
            return()
        endif()
    endforeach()
    set(${result} TRUE PARENT_SCOPE)
endfunction()
