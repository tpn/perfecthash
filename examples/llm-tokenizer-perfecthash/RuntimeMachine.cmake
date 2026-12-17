# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Inspect PE headers without loading a target DLL on the build host.
function(runtime_matches dll arch result)
    set(${result} FALSE PARENT_SCOPE)
    if(NOT EXISTS "${dll}" OR IS_DIRECTORY "${dll}")
        return()
    endif()
    file(READ "${dll}" magic LIMIT 2 HEX)
    if(NOT magic STREQUAL "4d5a")
        return()
    endif()
    file(READ "${dll}" offset OFFSET 60 LIMIT 4 HEX)
    if(NOT offset MATCHES "^(..)(..)(..)(..)$")
        return()
    endif()
    math(EXPR pe "0x${CMAKE_MATCH_4}${CMAKE_MATCH_3}${CMAKE_MATCH_2}${CMAKE_MATCH_1}")
    file(SIZE "${dll}" size)
    if(pe GREATER_EQUAL size)
        return()
    endif()
    file(READ "${dll}" signature OFFSET ${pe} LIMIT 6 HEX)
    if((arch STREQUAL "x64" AND signature STREQUAL "504500006486") OR
       (arch STREQUAL "arm64" AND signature STREQUAL "5045000064aa"))
        set(${result} TRUE PARENT_SCOPE)
    endif()
endfunction()

# find_file passes the caller's variables into the validator.
function(validate_runtime accepted file)
    runtime_matches("${file}" "${arch}" compatible)
    set(${accepted} "${compatible}" PARENT_SCOPE)
endfunction()

# Respect toolchain roots and ignored directories during discovery.
# A stale runtime may shadow a compatible one in the toolkit bin directory.
function(find_toolkit_runtime name arch result)
    set(${result} "" PARENT_SCOPE)
    set(CMAKE_FIND_REQUIRED FALSE)
    set(filter_args "")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
        set(filter_args VALIDATOR validate_runtime)
    endif()
    foreach(directory IN ITEMS
            "${CUDAToolkit_BIN_DIR}/${arch}" "${CUDAToolkit_BIN_DIR}")
        unset(bpe_candidate CACHE)
        find_file(bpe_candidate NAMES "${name}" PATHS "${directory}"
            NO_DEFAULT_PATH ${filter_args})
        set(candidate "${bpe_candidate}")
        unset(bpe_candidate CACHE)
        runtime_matches("${candidate}" "${arch}" compatible)
        if(compatible)
            set(${result} "${candidate}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

# Keep each argument quoted through command generation. Storing a complete
# command in a CMake list can join arguments after a bracketed tool path.
function(stage_solver_runtime target solver out arch startup dll)
    get_filename_component(linker_dir "${CMAKE_LINKER}" DIRECTORY)
    get_filename_component(toolkit "${dll}" DIRECTORY)
    set(CMAKE_FIND_REQUIRED FALSE)
    find_program(dumpbin NAMES dumpbin HINTS "${linker_dir}")
    add_custom_command(TARGET "${target}" POST_BUILD
        COMMAND "${CMAKE_COMMAND}"
            "-Dsolver=${solver}" "-Dout=${out}" "-Darch=${arch}"
            "-Dstartup=${startup}" "-Dtoolkit=${toolkit}"
            "-Dconfigured_dumpbin=${dumpbin}" "-Dlinker_dir=${linker_dir}"
            "-Dobjdump=${CMAKE_OBJDUMP}"
            -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/StageSolverRuntime.cmake"
        VERBATIM)
endfunction()
