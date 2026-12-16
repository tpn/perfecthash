# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# A CSV match alone would hide failures from methods run later.
execute_process(COMMAND ${EMULATOR} "${EXE}" "${MODE}" "${ARG}" ${EXTRA}
    RESULT_VARIABLE status OUTPUT_VARIABLE csv ERROR_VARIABLE diagnostic)
if(NOT status STREQUAL "${CODE}" OR
   (CODE EQUAL 0 AND NOT csv MATCHES "${EXPECT}") OR
   (CODE EQUAL 1 AND NOT diagnostic MATCHES "${EXPECT}"))
    message(FATAL_ERROR "Exit ${status}\n${csv}\n${diagnostic}")
endif()

# Each aligned cuco slot has an 8-byte key, 4-byte row and 4-byte pad.
if(CODE EQUAL 0 AND csv MATCHES "cuco,assembly,[0-9]+,[0-9]+,0,0,([0-9]+),([0-9]+),")
    if(NOT CMAKE_MATCH_1 STREQUAL CMAKE_MATCH_2)
        message(FATAL_ERROR "cuco routing and padding must match key bytes\n${csv}")
    endif()
endif()
