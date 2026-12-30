# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

if(NOT DEFINED TEST_EXE)
  message(FATAL_ERROR "TEST_EXE is required")
endif()
if(NOT DEFINED TEST_OUTPUT)
  message(FATAL_ERROR "TEST_OUTPUT is required")
endif()
if(NOT DEFINED TEST_PYTHON)
  message(FATAL_ERROR "TEST_PYTHON is required")
endif()
if(NOT DEFINED TEST_MODE_FLAG)
  message(FATAL_ERROR "TEST_MODE_FLAG is required")
endif()

if(NOT DEFINED TEST_CARGO)
  set(TEST_CARGO "")
endif()
if(NOT DEFINED TEST_KEY_COUNT)
  set(TEST_KEY_COUNT 32769)
endif()
if(NOT DEFINED TEST_HASH)
  set(TEST_HASH "Mulshrolate4RX")
endif()

file(REMOVE_RECURSE "${TEST_OUTPUT}")
file(MAKE_DIRECTORY "${TEST_OUTPUT}")

if(TEST_EXPECT_ASYMMETRIC)
  set(keys_file "${TEST_OUTPUT}/Asym.keys")
else()
  set(keys_file "${TEST_OUTPUT}/ZB${TEST_KEY_COUNT}.keys")
  set(TEST_KEY_BYTES 4)
endif()
if(TEST_KEY_BYTES EQUAL 8)
  string(APPEND TEST_MODE_FLAG "|--KeySizeInBytes=8")
endif()
set(gen_script "${TEST_OUTPUT}/generate_keys.py")

file(WRITE "${gen_script}"
"import struct\n"
"from pathlib import Path\n"
"keys = [0]\n"
"i = 1\n"
"while len(keys) < ${TEST_KEY_COUNT}:\n"
"    k = ((i * 2654435761) ^ 0x5A5A5A5A) & 0xFFFFFFFF\n"
"    if k != 0 and k != 0xFFFFFFFF:\n"
"        keys.append(k)\n"
"    i += 1\n"
"keys.sort()\n"
"fmt = '<I'\n"
"if ${TEST_KEY_BYTES} == 8:\n"
"    fmt = '<Q'\n"
"    keys = [((v >> 16) << 40) | (v & 0xffff) for v in keys]\n"
"Path(r'''${keys_file}''').write_bytes(b''.join(struct.pack(fmt, v) for v in keys))\n"
)

execute_process(
  COMMAND "${TEST_PYTHON}" "${gen_script}"
  RESULT_VARIABLE gen_res
  OUTPUT_VARIABLE gen_out
  ERROR_VARIABLE gen_err
)
if(NOT gen_res EQUAL 0)
  message(STATUS "stdout: ${gen_out}")
  message(STATUS "stderr: ${gen_err}")
  message(FATAL_ERROR "Failed to generate ${TEST_KEY_COUNT} keys including zero (exit ${gen_res})")
endif()

if(TEST_EXPECT_ASSIGNED32)
  string(APPEND TEST_MODE_FLAG "|--DoNotTryUseHash16Impl")
endif()

set(codegen_args
  "-DTEST_EXE=${TEST_EXE}"
  "-DTEST_KEYS=${keys_file}"
  "-DTEST_OUTPUT=${TEST_OUTPUT}/cg"
  "-DTEST_ARGS=Chm01|${TEST_HASH}|And|4"
  "-DTEST_FLAGS=--Quiet|${TEST_MODE_FLAG}"
  "-DTEST_EXPECT_ASYMMETRIC=${TEST_EXPECT_ASYMMETRIC}"
  "-DTEST_BATCH_ONLY=${TEST_BATCH_ONLY}"
  "-DTEST_CUDA_CACHE=${TEST_CUDA_CACHE}"
  "-DTEST_EXPECT_ASSIGNED32=${TEST_EXPECT_ASSIGNED32}"
  "-DTEST_PYTHON=${TEST_PYTHON}"
  "-DTEST_CARGO=${TEST_CARGO}"
  "-DTEST_VERILATOR=${TEST_VERILATOR}"
  "-DTEST_VERILATOR_ROOT=${TEST_VERILATOR_ROOT}"
  "-DTEST_CROSSCOMPILING=${TEST_CROSSCOMPILING}"
  "-DTEST_CROSSCOMPILING_EMULATOR=${TEST_CROSSCOMPILING_EMULATOR}"
  "-DTEST_CXX_COMPILER=${TEST_CXX_COMPILER}"
  "-DTEST_CXX_COMPILER_ARG1=${TEST_CXX_COMPILER_ARG1}"
  "-DTEST_DIRECT64=${TEST_DIRECT64}"
  "-DTEST_HASH=${TEST_HASH}"
)
if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
  list(APPEND codegen_args "-DTEST_BUILD_CONFIG=${TEST_BUILD_CONFIG}")
endif()
if(TEST_EXPECT_ASSIGNED16)
  list(APPEND codegen_args "-DTEST_EXPECT_ASSIGNED16=ON")
endif()
if(TEST_EXPECT_ASSIGNED16_HYBRID)
  list(APPEND codegen_args "-DTEST_EXPECT_ASSIGNED16_HYBRID=ON")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" ${codegen_args}
          -P "${CMAKE_CURRENT_LIST_DIR}/run_cli_codegen_test.cmake"
  RESULT_VARIABLE res
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err
)
if(NOT res EQUAL 0)
  message(STATUS "stdout: ${out}")
  message(STATUS "stderr: ${err}")
  message(FATAL_ERROR "run_cli_codegen_test failed for ${TEST_MODE_FLAG} (exit ${res})")
elseif(out MATCHES "PH_CTEST_SKIPPED:|Cargo unavailable")
  message(STATUS "${out}")
endif()
