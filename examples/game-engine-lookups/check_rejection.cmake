# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

execute_process(COMMAND ${EMULATOR} "${BENCH}" "${COUNT}" 5 0 1
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT "${result}" STREQUAL "1" OR NOT "${output}" STREQUAL ""
   OR NOT error MATCHES "${DIAGNOSTIC}")
    message(FATAL_ERROR "Expected rejection '${DIAGNOSTIC}', got ${result} ${output} ${error}")
endif()
