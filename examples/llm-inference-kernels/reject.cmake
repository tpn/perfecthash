# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

execute_process(COMMAND "${PROGRAM}" ${ARGS}
                RESULT_VARIABLE status ERROR_VARIABLE diagnostic)
string(STRIP "${diagnostic}" diagnostic)
if(NOT status STREQUAL "1" OR NOT diagnostic STREQUAL EXPECTED)
    message(FATAL_ERROR "Unexpected result ${status} for ${ARGS}: ${diagnostic}")
endif()
