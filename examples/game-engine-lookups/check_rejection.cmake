# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

function(expect_rejection program)
    execute_process(COMMAND ${EMULATOR} "${program}" "${COUNT}" 5 0 1 ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT "${result}" STREQUAL "1" OR NOT "${output}" STREQUAL ""
       OR NOT error MATCHES "${DIAGNOSTIC}")
        message(FATAL_ERROR
            "Expected '${DIAGNOSTIC}' from ${program}, got ${result} ${output} ${error}")
    endif()
endfunction()

if(DEFINED FACTORY_CORE)
    if(NOT NM)
        find_program(factory_nm NAMES nm llvm-nm REQUIRED)
        set(NM "${factory_nm}")
    endif()
    execute_process(COMMAND "${NM}" -D --defined-only "${FACTORY_CORE}"
        OUTPUT_VARIABLE exports COMMAND_ERROR_IS_FATAL ANY)
    if(NOT exports MATCHES " PhOnlineJitOpen")
        message(FATAL_ERROR "Cannot inspect exports in ${FACTORY_CORE}")
    endif()
    if(NOT exports MATCHES " PerfectHashDllGetClassObject")
        # The executable's aborting stub should be harmless here.
        execute_process(COMMAND "${BENCH}" "${COUNT}" 5 0 1
            RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
        if(NOT "${result}" STREQUAL "0" OR NOT output MATCHES "shader128")
            message(FATAL_ERROR "Hidden factory failed with ${result} ${output} ${error}")
        endif()
        return()
    endif()
endif()

if(NOT DEFINED CORE)
    expect_rejection("${BENCH}" ${EXTRA})
    return()
endif()

function(check_core program)
    set(DIAGNOSTIC "RawDog requires the configured SDK runtime")
    expect_rejection("${program}" --rawdog-jit)
    set(DIAGNOSTIC "Shader requires the configured SDK runtime")
    expect_rejection("${program}")
endfunction()

configure_file("${CORE}" "${OTHER}" COPYONLY)
check_core("${BENCH}")
# Exercise the actual client when its RUNPATH allows loader overrides.
if(READELF)
    execute_process(COMMAND "${READELF}" -d "${CLIENT}"
        OUTPUT_VARIABLE dynamic COMMAND_ERROR_IS_FATAL ANY)
    if(dynamic MATCHES "[(]RUNPATH[)]")
        get_filename_component(directory "${OTHER}" DIRECTORY)
        if(NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
            string(APPEND directory ":$ENV{LD_LIBRARY_PATH}")
        endif()
        set(ENV{LD_LIBRARY_PATH} "${directory}")
        message(STATUS "Testing the game-cpu RUNPATH override")
        check_core("${CLIENT}")
    endif()
endif()
