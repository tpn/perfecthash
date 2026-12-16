# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

# Check the expanded input list without needing a Windows loader or GPU.
string(RANDOM LENGTH 16 id)
set(root "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/staging-${id}")
file(MAKE_DIRECTORY "${root}/alias" "${root}/other")
set(core "${root}/Core.dll")
set(alias "${root}/alias/Core.dll")
set(other "${root}/other/CORE.DLL")
file(WRITE "${core}" "verified")
file(WRITE "${other}" "old")
file(CREATE_LINK "${core}" "${alias}" SYMBOLIC RESULT status)
if(NOT status STREQUAL "0")
    # Creating symlinks can require additional privileges on Windows.
    set(alias "${root}/alias/../Core.dll")
endif()
file(WRITE "${root}/record.cmake" [=[
file(WRITE "${CMAKE_CURRENT_LIST_DIR}/result" "${files}")
]=])
set(script "${CMAKE_CURRENT_LIST_DIR}/StageSolver.cmake")
execute_process(COMMAND "${CMAKE_COMMAND}" "-Dfiles=;${core};;${alias};"
    "-Dsolver=" "-Dstage=${root}/record.cmake" -P "${script}"
    COMMAND_ERROR_IS_FATAL ANY)
file(READ "${root}/result" staged)
if(NOT staged STREQUAL core)
    message(FATAL_ERROR "Expected only ${core}, got ${staged}")
endif()
file(REMOVE "${root}/result")
execute_process(COMMAND "${CMAKE_COMMAND}" "-Dfiles=${core};${other}"
    "-Dsolver=" "-Dstage=${root}/record.cmake" -P "${script}"
    RESULT_VARIABLE status ERROR_VARIABLE errors)
file(READ "${core}" original)
file(READ "${other}" alternate)
if(status STREQUAL "0" OR NOT errors MATCHES "Conflicting runtime sources" OR
   EXISTS "${root}/result" OR NOT original STREQUAL "verified" OR NOT alternate STREQUAL "old")
    message(FATAL_ERROR "Expected rejection before staging. ${errors}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" "-Dfiles=${other}"
    "-Dsolver=" "-Dptx_runtime=;${other};" "-Drequire_reusable=ON"
    "-Dstage=${root}/record.cmake" -P "${script}"
    RESULT_VARIABLE status ERROR_VARIABLE errors)
if(status STREQUAL "0" OR NOT errors MATCHES "Cannot verify the required PTX exports" OR
   NOT errors MATCHES "CORE[.]DLL" OR
   EXISTS "${root}/result")
    message(FATAL_ERROR "Expected rejection of the invalid PTX runtime. ${errors}")
endif()
file(REMOVE_RECURSE "${root}")
