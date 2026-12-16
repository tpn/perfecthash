# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# A CSV match alone would hide failures from methods run later.
execute_process(COMMAND "${EXE}" "${MODE}" "${ARG}"
    RESULT_VARIABLE status OUTPUT_VARIABLE csv ERROR_VARIABLE diagnostic)
if(NOT status STREQUAL "${CODE}" OR
   (CODE EQUAL 0 AND NOT csv MATCHES "${EXPECT}") OR
   (CODE EQUAL 1 AND NOT diagnostic MATCHES "${EXPECT}"))
    message(FATAL_ERROR "Exit ${status}\n${csv}\n${diagnostic}")
endif()
