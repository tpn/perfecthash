# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Resolve aliases consistently at configure time and after generator
# expressions expand. Windows can enable case sensitivity per directory.
function(ph_same_runtime left right result)
    file(REAL_PATH "${left}" first)
    file(REAL_PATH "${right}" second)
    set(same FALSE)
    if(first STREQUAL second)
        set(same TRUE)
    elseif(CMAKE_HOST_WIN32)
        string(TOLOWER "${first}" lower_first)
        string(TOLOWER "${second}" lower_second)
        if(lower_first STREQUAL lower_second)
            execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${first}" "${second}"
                RESULT_VARIABLE status)
            if(status STREQUAL "0")
                set(same TRUE)
            endif()
        endif()
    endif()
    set(${result} "${same}" PARENT_SCOPE)
endfunction()

# Use the solver checker's configured tools for the online library too.
# Only exports count. The objdump report can also contain imported names.
function(ph_check_ptx_dll dll result reusable)
    set(${result} FALSE PARENT_SCOPE)
    set(${reusable} FALSE PARENT_SCOPE)
    set(status 1)
    foreach(inspector IN ITEMS "${configured_dumpbin}" "${_ph_dumpbin}" "${_ph_shell_dumpbin}")
        if(EXISTS "${inspector}")
            execute_process(COMMAND "${inspector}" /nologo /exports "${dll}"
                OUTPUT_VARIABLE exports RESULT_VARIABLE status ERROR_QUIET)
            if(status STREQUAL "0")
                break()
            endif()
        endif()
    endforeach()
    if(NOT status STREQUAL "0" AND CMAKE_OBJDUMP)
        execute_process(COMMAND "${CMAKE_COMMAND}" -E env LC_ALL=C
            "${CMAKE_OBJDUMP}" -p "${dll}"
            OUTPUT_VARIABLE exports RESULT_VARIABLE status ERROR_QUIET)
        string(FIND "${exports}" "[Ordinal/Name Pointer] Table" start)
        if(start EQUAL -1)
            string(FIND "${exports}" "Export Table:" start)
        endif()
        if(start EQUAL -1)
            set(status 1)
        else()
            string(SUBSTRING "${exports}" ${start} -1 exports)
        endif()
    endif()
    if(NOT status STREQUAL "0")
        message(STATUS "Cannot inspect ${dll} using dumpbin or objdump.")
        return()
    endif()
    if(exports MATCHES "[ \t]PhOnlineJitGetCudaPtxEx([ \t\r\n]|$)" AND
       exports MATCHES "[ \t]PhOnlineJitFreeCudaPtx([ \t\r\n]|$)")
        set(${result} TRUE PARENT_SCOPE)
        if(exports MATCHES "[ \t]PhOnlineJitGetCudaPtxSupportedFlags([ \t\r\n]|$)")
            set(${reusable} TRUE PARENT_SCOPE)
        endif()
    endif()
endfunction()
