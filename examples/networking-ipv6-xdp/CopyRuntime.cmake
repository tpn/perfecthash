# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

# Checkers may share their runtime directory. Serialize only this short
# copy step and keep its lock in the build tree, outside the SDK.
file(LOCK "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/networking-runtime.lock"
     GUARD PROCESS TIMEOUT 120)
file(MAKE_DIRECTORY "${destination}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                        "${source}" "${destination}"
                COMMAND_ERROR_IS_FATAL ANY)
