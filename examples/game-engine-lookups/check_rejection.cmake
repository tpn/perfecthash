# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

if(DEFINED CORE)
    set(directory "${CMAKE_CURRENT_BINARY_DIR}/alternate-runtime")
    file(MAKE_DIRECTORY "${directory}")
    configure_file("${CORE}" "${directory}/${SONAME}" COPYONLY)
    set(ENV{LD_LIBRARY_PATH} "${directory}:$ENV{LD_LIBRARY_PATH}")
    set(native --rawdog-jit)
endif()
execute_process(COMMAND ${EMULATOR} "${BENCH}" "${COUNT}" 5 0 1 ${native}
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT "${result}" STREQUAL "1" OR NOT "${output}" STREQUAL ""
   OR NOT error MATCHES "${DIAGNOSTIC}")
    message(FATAL_ERROR "Expected rejection '${DIAGNOSTIC}', got ${result} ${output} ${error}")
endif()
