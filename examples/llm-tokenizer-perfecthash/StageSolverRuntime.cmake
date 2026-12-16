# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)

# The optional solver may use a different CUDA major from the consumer.
# Follow the CUDA console's fallback order. A configured tool can disappear
# or fail when the developer changes shells between configure and build.
# Try each distinct path. A stale copy can shadow a usable inspector
# further down PATH, even after configure-time discovery succeeds.
# Split before constructing a list. One stale PATH entry with an unmatched
# bracket would otherwise absorb every subsequent directory.
file(TO_CMAKE_PATH "$ENV{PATH}" native_paths)
set(remaining "${native_paths};")
set(search_path "")
while(NOT remaining STREQUAL "")
    string(FIND "${remaining}" ";" end)
    string(SUBSTRING "${remaining}" 0 ${end} entry)
    math(EXPR next "${end} + 1")
    string(SUBSTRING "${remaining}" ${next} -1 remaining)
    set(probe "${entry};next")
    list(LENGTH probe fields)
    if(fields EQUAL 2)
        list(APPEND search_path "${entry}")
    endif()
endwhile()
function(inspectors result configured)
    set(paths "${configured}")
    foreach(directory IN ITEMS "${linker_dir}" ${search_path})
        if(NOT directory STREQUAL "")
            get_filename_component(directory "${directory}" ABSOLUTE)
            foreach(name IN LISTS ARGN)
                unset(program CACHE)
                find_program(program NAMES "${name}" PATHS "${directory}"
                    NO_DEFAULT_PATH)
                if(program)
                    list(APPEND paths "${program}")
                endif()
            endforeach()
        endif()
    endforeach()
    list(REMOVE_DUPLICATES paths)
    set(${result} "${paths}" PARENT_SCOPE)
endfunction()

inspectors(tools "${configured_dumpbin}" dumpbin)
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
    inspectors(tools "${objdump}" objdump llvm-objdump)
    foreach(tool IN LISTS tools)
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
    include("${CMAKE_CURRENT_LIST_DIR}/RuntimeMachine.cmake")
    foreach(dir IN ITEMS "${directory}" "${toolkit}" ${search_path})
        if(dir STREQUAL "")
            continue()
        endif()
        get_filename_component(runtime "${dir}/${name}" ABSOLUTE)
        runtime_matches("${runtime}" "${arch}" compatible)
        if(compatible)
            execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${runtime}" "${out}" COMMAND_ERROR_IS_FATAL ANY)
            return()
        endif()
    endforeach()
    message(STATUS "For ordered mode, place ${arch} ${name} beside the extension.")
endif()
