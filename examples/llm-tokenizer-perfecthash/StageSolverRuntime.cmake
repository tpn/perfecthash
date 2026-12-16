# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)

# The optional solver may use a different CUDA major from the consumer.
# Follow the CUDA console's fallback order. A configured tool can disappear
# or fail when the developer changes shells between configure and build.
find_program(linker_dumpbin NAMES dumpbin PATHS "${linker_dir}" NO_DEFAULT_PATH)
find_program(shell_dumpbin NAMES dumpbin PATHS ENV PATH NO_DEFAULT_PATH)
set(tools "${configured_dumpbin}" "${linker_dumpbin}" "${shell_dumpbin}")
list(REMOVE_DUPLICATES tools)
set(status 1)
foreach(tool IN LISTS tools)
    if(EXISTS "${tool}")
        execute_process(COMMAND "${tool}" /nologo /dependents "${solver}"
            OUTPUT_VARIABLE report RESULT_VARIABLE status ERROR_QUIET)
        if(status STREQUAL "0")
            break()
        endif()
    endif()
endforeach()
if(NOT status STREQUAL "0")
    find_program(shell_objdump NAMES objdump PATHS ENV PATH NO_DEFAULT_PATH)
    find_program(llvm_objdump NAMES llvm-objdump PATHS ENV PATH NO_DEFAULT_PATH)
    foreach(tool IN ITEMS "${objdump}" "${shell_objdump}" "${llvm_objdump}")
        if(EXISTS "${tool}")
            execute_process(COMMAND "${CMAKE_COMMAND}" -E env LC_ALL=C
                "${tool}" -p "${solver}"
                OUTPUT_VARIABLE report RESULT_VARIABLE status ERROR_QUIET)
            if(status STREQUAL "0")
                break()
            endif()
        endif()
    endforeach()
endif()
if(NOT status STREQUAL "0")
    message(STATUS "Cannot inspect ${solver}. For ordered mode, provide "
        "any additional CUDA runtime DLL beside the extension.")
    return()
endif()

string(TOLOWER "${report}" report)
string(REGEX MATCH "[\r\n][ \t]*(dll name:[ \t]*)?(cudart64_[0-9]+[.]dll)[ \t]*[\r\n]"
    matched "${report}")
set(name "${CMAKE_MATCH_2}")
if(name AND NOT name STREQUAL startup)
    get_filename_component(directory "${solver}" DIRECTORY)
    find_file(runtime NAMES "${name}" PATHS "${directory}" "${toolkit}" ENV PATH
        NO_DEFAULT_PATH)
    if(runtime)
        execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${runtime}" "${out}" COMMAND_ERROR_IS_FATAL ANY)
    else()
        message(STATUS "For ordered mode, place ${name} beside the extension.")
    endif()
endif()
