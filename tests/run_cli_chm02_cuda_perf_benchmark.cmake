# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

if(NOT DEFINED TEST_EXE)
  message(FATAL_ERROR "TEST_EXE is required")
endif()
if(NOT DEFINED TEST_KEYS)
  message(FATAL_ERROR "TEST_KEYS is required")
endif()
if(NOT DEFINED TEST_OUTPUT)
  message(FATAL_ERROR "TEST_OUTPUT is required")
endif()
if(NOT DEFINED TEST_PYTHON)
  message(FATAL_ERROR "TEST_PYTHON is required")
endif()

file(TO_NATIVE_PATH "${TEST_EXE}" test_exe_native)
file(TO_NATIVE_PATH "${TEST_OUTPUT}" test_output_native)
file(REMOVE_RECURSE "${test_output_native}")
file(MAKE_DIRECTORY "${test_output_native}")
include("${CMAKE_CURRENT_LIST_DIR}/copy_cli_test_keys.cmake")

file(TO_NATIVE_PATH "${TEST_OUTPUT}/results.jsonl" report)
set(test_args
  Chm02
  Mulshrolate2RX
  And
  1
  --CuConcurrency=1
  --FixedAttempts=2
  --Seeds=0x36B166E3,0x059700B5,0x1C080110
  --NoFileIo
  "--JsonOutput=${report}"
  --SkipTestAfterCreate
)

execute_process(
  COMMAND "${test_exe_native}" "${test_keys_native}" "${test_output_native}" ${test_args}
  RESULT_VARIABLE result
  OUTPUT_VARIABLE stdout
  ERROR_VARIABLE stderr
)

if(NOT result EQUAL 0)
  message(STATUS "stdout: ${stdout}")
  message(STATUS "stderr: ${stderr}")
  message(FATAL_ERROR "Command failed with exit code ${result}")
endif()

execute_process(
  COMMAND "${TEST_PYTHON}" -c [=[
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    row, = map(json.loads, stream)
assert row["table_create_result"] == "S_OK", row
for name in ("cu_add_keys_microseconds", "cu_is_acyclic_microseconds",
             "cu_assign_microseconds", "cu_verify_microseconds"):
    assert type(row[name]) is int and row[name] >= 0, (name, row[name])
assert row["cu_verify_microseconds"] > 0, "GPU verification took zero microseconds"
]=] "${report}"
  COMMAND_ERROR_IS_FATAL ANY
)
