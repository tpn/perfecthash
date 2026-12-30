# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

if(NOT DEFINED TEST_EXE)
  message(FATAL_ERROR "TEST_EXE is required")
endif()
if(NOT DEFINED TEST_KEYS AND NOT DEFINED TEST_KEY_MODE)
  message(FATAL_ERROR "TEST_KEYS is required")
endif()
if(NOT DEFINED TEST_OUTPUT)
  message(FATAL_ERROR "TEST_OUTPUT is required")
endif()
if(NOT DEFINED TEST_PYTHON)
  message(FATAL_ERROR "TEST_PYTHON is required")
endif()

if(NOT DEFINED TEST_CARGO)
  set(TEST_CARGO "")
endif()

function(require_file path)
  if(NOT EXISTS "${path}")
    message(FATAL_ERROR "Expected file not found: ${path}")
  endif()
endfunction()

function(require_glob pattern label)
  file(GLOB matches "${pattern}")
  list(LENGTH matches match_count)
  if(match_count LESS 1)
    message(FATAL_ERROR "Expected ${label} matching ${pattern} not found")
  endif()
endfunction()

set(emu_cmd "")
if(TEST_CROSSCOMPILING)
  if(NOT TEST_CROSSCOMPILING_EMULATOR)
    message(STATUS "PH_CTEST_SKIPPED: cross-compiling without CMAKE_CROSSCOMPILING_EMULATOR")
    return()
  endif()
  string(REPLACE "|" ";" emu_cmd "${TEST_CROSSCOMPILING_EMULATOR}")
endif()

file(TO_NATIVE_PATH "${TEST_EXE}" test_exe_native)
file(TO_NATIVE_PATH "${TEST_OUTPUT}" test_output_native)

set(args_list "")
set(flags_list "")

if(DEFINED TEST_ARGS)
  string(REPLACE "|" ";" args_list "${TEST_ARGS}")
endif()
if(DEFINED TEST_FLAGS)
  string(REPLACE "|" ";" flags_list "${TEST_FLAGS}")
endif()

file(REMOVE_RECURSE "${test_output_native}")
file(MAKE_DIRECTORY "${test_output_native}")
if(DEFINED TEST_KEY_MODE)
  if(TEST_KEY_MODE STREQUAL "unsorted")
    set(input "${TEST_OUTPUT}/K.keys")
  else()
    set(input "${TEST_OUTPUT}/K.txt")
  endif()
  file(TO_NATIVE_PATH "${input}" test_keys_native)
  execute_process(
    COMMAND "${TEST_PYTHON}" -c [=[
import sys
from pathlib import Path

mode, path, flags = sys.argv[1:]
if mode == "unsorted":
    # The standalone self-test must accept the stored binary key order.
    import struct
    Path(path).write_bytes(struct.pack("<5I", 4, 1, 3, 2, 5))
    sys.exit(0)
if mode == "full_byte":
    # Exhaust every possible input so the self-test cannot find a miss.
    keys = list(range(256))
elif mode in ("byte", "short"):
    keys = [1, 7, 33, 45, 89, 123, 200, 255 if mode == "byte" else 65535]
elif mode == "downsized":
    # Non-contiguous mask, high bits necessary for uniqueness.
    # For FastRange the union has more than 32 bits set, but only
    # the nine varying bits are needed to identify these keys.
    fixed = 1 << 61
    if "--UseFastRange" in flags:
        fixed = ((1 << 62) - (1 << 22)) & ~(3 << 40)
    keys = [fixed | ((i >> 7) << 40) | ((i & 127) << 9) | 3
            for i in range(1, 258)]
elif mode == "native":
    # Repeated low words ensure that truncating to uint32_t cannot work.
    keys = [(i * 0x9e3779b97f4a7c15) & ((1 << 64) - 1) for i in range(1, 257)]
    keys.append(keys[0] ^ (1 << 43))
    if "--UseBipartiteGraph" in flags or "--UseFastRange" in flags:
        # A common linear seed expansion mapped both keys to zero.
        keys.extend([0, 0xF1DE83E19937733D])
else:
    raise ValueError(mode)
Path(path).write_text("".join(f"0x{k:X} # {k}\n" for k in reversed(keys)))
]=] "${TEST_KEY_MODE}" "${input}" "${TEST_FLAGS}"
    COMMAND_ERROR_IS_FATAL ANY
  )
else()
  include("${CMAKE_CURRENT_LIST_DIR}/copy_cli_test_keys.cmake")
endif()

execute_process(
  COMMAND ${emu_cmd} "${test_exe_native}" "${test_keys_native}"
          "${test_output_native}" ${args_list} ${flags_list}
  RESULT_VARIABLE result
  OUTPUT_VARIABLE stdout
  ERROR_VARIABLE stderr
)

if(NOT result EQUAL 0)
  message(STATUS "stdout: ${stdout}")
  message(STATUS "stderr: ${stderr}")
  message(FATAL_ERROR "Command failed with exit code ${result}")
endif()

if(TEST_EXPECT_FIXED_ELEMENTS)
  execute_process(
    COMMAND "${TEST_PYTHON}" -c [=[
import csv, glob, sys
paths = glob.glob(sys.argv[1] + '/PerfectHashTableCreate*.csv')
with open(paths[0], newline='') as stream:
    row = list(csv.DictReader(stream))[-1]
assert int(row['NumberOfVertices']) == 131072, row
assert row['UsedAssigned16'] == 'N', row
]=] "${TEST_OUTPUT}"
    RESULT_VARIABLE dimensions_result
  )
  if(NOT dimensions_result EQUAL 0)
    message(FATAL_ERROR "Expected fixed 32-bit graph storage")
  endif()
endif()

if(TEST_EXPECT_ASSIGNED16)
  execute_process(
    COMMAND "${TEST_PYTHON}" -c [=[
import csv, glob, sys
paths = glob.glob(sys.argv[1] + '/PerfectHashTableCreate*.csv')
with open(paths[0], newline='') as stream:
    row = list(csv.DictReader(stream))[-1]
assert row['UsedAssigned16'] == 'Y', row
assert int(row['NumberOfVertices']) <= 65536, row
]=] "${TEST_OUTPUT}"
    RESULT_VARIABLE assigned16_result
  )
  if(NOT assigned16_result EQUAL 0)
    message(FATAL_ERROR "Expected 16-bit Assigned graph (UsedAssigned16 == Y and NumberOfVertices <= 65536)")
  endif()
endif()

if(TEST_EXPECT_ASSIGNED16_HYBRID)
  execute_process(
    COMMAND "${TEST_PYTHON}" -c [=[
import csv, glob, sys
paths = glob.glob(sys.argv[1] + '/PerfectHashTableCreate*.csv')
with open(paths[0], newline='') as stream:
    row = list(csv.DictReader(stream))[-1]
assert row['UsedAssigned16'] == 'Y', row
assert int(row['NumberOfVertices']) > 65536, row
]=] "${TEST_OUTPUT}"
    RESULT_VARIABLE assigned16_hybrid_result
  )
  if(NOT assigned16_hybrid_result EQUAL 0)
    message(FATAL_ERROR "Expected hybrid 16-bit Assigned table (UsedAssigned16 == Y and NumberOfVertices > 65536)")
  endif()
endif()

file(GLOB cmake_lists "${test_output_native}/*/CMakeLists.txt")
list(LENGTH cmake_lists cmake_lists_count)
if(cmake_lists_count LESS 1)
  message(FATAL_ERROR "No generated CMakeLists.txt under ${TEST_OUTPUT}")
endif()

list(GET cmake_lists 0 gen_cmake)
get_filename_component(gen_dir "${gen_cmake}" DIRECTORY)

file(READ "${gen_cmake}" cmake_text)
string(REGEX MATCH "project\\(([^)]+)\\)" _project_match "${cmake_text}")
if(NOT CMAKE_MATCH_1)
  message(FATAL_ERROR "Failed to find project() name in ${gen_cmake}")
endif()

set(table_name "${CMAKE_MATCH_1}")

set(configure_options
    "-DCMAKE_PROJECT_${table_name}_INCLUDE=${CMAKE_CURRENT_LIST_DIR}/cli_unity.cmake")
if(CMAKE_HOST_WIN32)
  # Avoid injecting /W3 alongside the standalone targets' /W4.
  list(APPEND configure_options "-DCMAKE_POLICY_DEFAULT_CMP0092=NEW")
endif()
if(DEFINED TEST_KEY_MODE)
  # Compare the narrow and projected outputs against the sorted text.
  # Only the projected case needs separate BMI2 and GPU execution.
  if(TEST_KEY_MODE STREQUAL "downsized" AND
     table_name MATCHES "_MultiplyShiftRX_" AND TEST_FLAGS MATCHES "--UseFastRange")
    set(check_text_outputs TRUE)
    list(APPEND configure_options "-DCHECK_PROJECTED_TEXT=ON")
  else()
    list(APPEND configure_options "-DCMAKE_CUDA_COMPILER=NOTFOUND")
    if(TEST_KEY_MODE STREQUAL "byte" OR TEST_KEY_MODE STREQUAL "short")
      set(check_text_outputs TRUE)
    endif()
  endif()
  if(check_text_outputs)
    list(APPEND configure_options "-DCHECK_TEXT_OUTPUTS=ON")
    execute_process(
      COMMAND "${TEST_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/check_text_codegen.py"
              "${input}" "${gen_dir}" "${table_name}" "${TEST_CARGO}"
      COMMAND_ERROR_IS_FATAL ANY
    )
  endif()
  list(FIND flags_list "--IndexOnly" index_only)
  if(NOT index_only EQUAL -1)
    # Both full tables expose the same keys. Only the native sibling
    # needs a 64-bit working key. Its directory has a Native64 suffix.
    list(REMOVE_ITEM flags_list "--IndexOnly")
    foreach(prefix F N)
      set(full_input "${TEST_OUTPUT}/${prefix}.txt")
      configure_file("${input}" "${full_input}" COPYONLY)
      file(TO_NATIVE_PATH "${full_input}" full_keys)
      if(prefix STREQUAL "N")
        list(APPEND flags_list "--DisableImplicitKeyDownsizing")
      endif()
      execute_process(
        COMMAND ${emu_cmd} "${test_exe_native}" "${full_keys}" "${test_output_native}"
                ${args_list} ${flags_list}
        COMMAND_ERROR_IS_FATAL ANY
      )
    endforeach()
    list(APPEND configure_options "-DCHECK_MIXED_HEADERS=ON")
  endif()
  if(TEST_KEY_MODE STREQUAL "full_byte")
    file(STRINGS "${gen_dir}/${table_name}_Unity.c" count_line
         REGEX "^#define NUMBER_OF_KEYS 256u$" LIMIT_COUNT 1)
    if(NOT count_line)
      message(FATAL_ERROR "Expected the entire 256-key byte domain")
    endif()
  endif()
  set(original_unsorted ULONG)
  set(original_byte BYTE)
  set(original_full_byte BYTE)
  set(original_short USHORT)
  set(original_downsized ULONGLONG)
  set(original_native ULONGLONG)
  set(working ULONG)
  if(TEST_KEY_MODE STREQUAL "native")
    set(working ULONGLONG)
  endif()
  set(value_type ULONG)
  list(FIND flags_list "--ValueSizeInBytes=8" wide_values)
  if(NOT wide_values EQUAL -1)
    set(value_type ULONGLONG)
  endif()
  file(READ "${gen_dir}/${table_name}_Types.h" types)
  if(NOT types MATCHES "typedef ${original_${TEST_KEY_MODE}} CPHKEY;" OR
     NOT types MATCHES "typedef ${working} CPHDKEY;" OR
     NOT types MATCHES "typedef ${value_type} CPHVALUE;")
    message(FATAL_ERROR "Incorrect C key or value widths for ${TEST_KEY_MODE}")
  endif()

  # With two copies of a long table name the complete Types header can
  # exceed one 4 KiB page. Keep the long paths out of Windows builds.
  if(TEST_KEY_MODE STREQUAL "unsorted" AND CMAKE_HOST_UNIX AND NOT TEST_CROSSCOMPILING)
    string(REPEAT "K" 175 stem)
    set(long_keys "${TEST_OUTPUT}/${stem}.keys")
    configure_file("${input}" "${long_keys}" COPYONLY)
    execute_process(
      COMMAND "${test_exe_native}" "${long_keys}" "${test_output_native}"
              ${args_list} ${flags_list}
      COMMAND_ERROR_IS_FATAL ANY
    )
    string(REPLACE "K_Chm01" "${stem}_Chm01" long_name "${table_name}")
    string(TOUPPER "${table_name}" upper)
    string(TOUPPER "${long_name}" long_upper)
    string(REPLACE "${upper}" "${long_upper}" expected "${types}")
    file(READ "${TEST_OUTPUT}/${long_name}/${long_name}_Types.h" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "Incomplete Types header for a long table name")
    endif()
  endif()
endif()

set(build_dir "${test_output_native}/_build")
file(MAKE_DIRECTORY "${build_dir}")

# Only the generator runs under the emulator. The generated tests use the
# host's default toolchain, even when the parent exports cross compilers.
if(TEST_CROSSCOMPILING)
  foreach(var IN ITEMS CC CXX CFLAGS CXXFLAGS LDFLAGS CMAKE_TOOLCHAIN_FILE)
    unset(ENV{${var}})
  endforeach()
endif()

set(sv_config_args "")
if(TEST_CUDA_CACHE)
  list(APPEND sv_config_args -C "${TEST_CUDA_CACHE}")
endif()
if(TEST_VERILATOR)
  list(APPEND sv_config_args "-DVERILATOR_EXECUTABLE=${TEST_VERILATOR}")
  if(TEST_VERILATOR_ROOT)
    set(ENV{VERILATOR_ROOT} "${TEST_VERILATOR_ROOT}")
  endif()
  if(TEST_CXX_COMPILER AND NOT TEST_CROSSCOMPILING)
    list(APPEND sv_config_args "-DCMAKE_CXX_COMPILER=${TEST_CXX_COMPILER}")
    if(TEST_CXX_COMPILER_ARG1)
      list(APPEND sv_config_args "-DCMAKE_CXX_COMPILER_ARG1=${TEST_CXX_COMPILER_ARG1}")
    endif()
  endif()
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -S "${gen_dir}" -B "${build_dir}" ${configure_options} ${sv_config_args}
  RESULT_VARIABLE result
  OUTPUT_VARIABLE stdout
  ERROR_VARIABLE stderr
)

if(NOT result EQUAL 0)
  message(STATUS "stdout: ${stdout}")
  message(STATUS "stderr: ${stderr}")
  message(FATAL_ERROR "CMake configure failed with exit code ${result}")
endif()

set(build_command "${CMAKE_COMMAND}" --build "${build_dir}")
if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
  list(APPEND build_command --config "${TEST_BUILD_CONFIG}")
endif()

# Exercise the prefetch threshold without compiling every large table copy.
if(TEST_BATCH_ONLY)
  set(target "CppHeaderOnlyTest_${table_name}")
  execute_process(COMMAND ${build_command} --target "${target}"
                  COMMAND_ERROR_IS_FATAL ANY)
  find_program(batch_test "${target}" PATHS "${build_dir}" "${build_dir}/${TEST_BUILD_CONFIG}"
               NO_DEFAULT_PATH REQUIRED)
  execute_process(COMMAND "${batch_test}" COMMAND_ERROR_IS_FATAL ANY)
  return()
endif()

if(DEFINED TEST_KEY_MODE AND NOT check_text_outputs)
  list(APPEND build_command --target SelfTest OmitKeys CheckUnity
       "Test_${table_name}" "Unity_${table_name}"
       "BenchmarkIndex_${table_name}")
  if(index_only EQUAL -1)
    list(APPEND build_command "BenchmarkFull_${table_name}")
  else()
    list(APPEND build_command CheckBsearch CheckFullFirst CheckTypesFirst
         CheckExplicit CheckRepeated)
  endif()
endif()

execute_process(
  COMMAND ${build_command}
  RESULT_VARIABLE result
  OUTPUT_VARIABLE stdout
  ERROR_VARIABLE stderr
)

if(NOT result EQUAL 0)
  message(STATUS "stdout: ${stdout}")
  message(STATUS "stderr: ${stderr}")
  message(FATAL_ERROR "CMake build failed with exit code ${result}")
endif()

set(unity_tests "${build_dir}/unity-${TEST_BUILD_CONFIG}.txt")
if(NOT EXISTS "${unity_tests}")
  # A single-config child can inherit a different CMAKE_BUILD_TYPE.
  file(GLOB unity_tests "${build_dir}/unity-*.txt")
  list(LENGTH unity_tests manifest_count)
  if(NOT manifest_count EQUAL 1)
    message(FATAL_ERROR "No unique Unity test manifest in ${build_dir}")
  endif()
endif()
file(STRINGS "${unity_tests}" executables)
foreach(exe IN LISTS executables)
  execute_process(COMMAND "${exe}" TIMEOUT 60 COMMAND_ERROR_IS_FATAL ANY)
endforeach()

require_file("${test_output_native}/CompiledPerfectHash.h")
require_file("${test_output_native}/CompiledPerfectHashMacroGlue.h")
require_file("${test_output_native}/CompiledPerfectHash.props")
require_file("${test_output_native}/no_sal2.h")
require_glob("${test_output_native}/PerfectHashTableCreate*.csv"
             "PerfectHash CSV output")

require_file("${gen_dir}/${table_name}.c")
require_file("${gen_dir}/${table_name}.h")
require_file("${gen_dir}/${table_name}.cpp")
file(READ "${CMAKE_CURRENT_LIST_DIR}/../include/PerfectHash/no_sal2.h" expected_sal)
file(READ "${test_output_native}/no_sal2.h" generated_sal)
file(READ "${gen_dir}/${table_name}.cpp" unity_source)
string(FIND "${unity_source}" "${expected_sal}" sal_offset)
if(NOT generated_sal STREQUAL expected_sal OR sal_offset EQUAL -1)
  message(FATAL_ERROR "Generated SAL definitions differ from no_sal2.h")
endif()
file(READ "${CMAKE_CURRENT_LIST_DIR}/../include/PerfectHash/CompiledPerfectHashMacroGlue.h" glue)
file(READ "${test_output_native}/CompiledPerfectHashMacroGlue.h" generated_glue)
string(FIND "${generated_glue}" "${glue}" header_offset)
string(FIND "${unity_source}" "${glue}" unity_offset)
if(header_offset EQUAL -1 OR unity_offset EQUAL -1)
  message(FATAL_ERROR "Generated macro glue differs from CompiledPerfectHashMacroGlue.h")
endif()
require_file("${gen_dir}/${table_name}.def")
require_file("${gen_dir}/${table_name}.pht1")
require_file("${gen_dir}/${table_name}.sln")
require_file("${gen_dir}/${table_name}_StdAfx.c")
require_file("${gen_dir}/${table_name}_StdAfx.h")
require_file("${gen_dir}/${table_name}_Support.c")
require_file("${gen_dir}/${table_name}_Support.h")
require_file("${gen_dir}/${table_name}_TableData.c")
require_file("${gen_dir}/${table_name}_TableValues.c")
require_file("${gen_dir}/${table_name}_Keys.c")
require_file("${gen_dir}/${table_name}_Types.h")
require_file("${gen_dir}/${table_name}_Test.c")
require_file("${gen_dir}/${table_name}_TestExe.c")
require_file("${gen_dir}/${table_name}_BenchmarkIndex.c")
require_file("${gen_dir}/${table_name}_BenchmarkIndexExe.c")
require_file("${gen_dir}/${table_name}_BenchmarkFull.c")
require_file("${gen_dir}/${table_name}_BenchmarkFullExe.c")
if(NOT TEST_KEY_MODE STREQUAL "native")
  require_file("${gen_dir}/${table_name}_CppHeaderOnlyTest.cpp")
  require_file("${gen_dir}/${table_name}_CppHeaderOnly.hpp")
  require_file("${gen_dir}/${table_name}_Python.py")
  require_file("${gen_dir}/${table_name}_RustLib.rs")
  require_file("${gen_dir}/${table_name}_RustTest.rs")
  require_file("${gen_dir}/${table_name}_RustBench.rs")
  require_file("${gen_dir}/Cargo.toml")
  require_file("${gen_dir}/${table_name}.cu")
  require_file("${gen_dir}/${table_name}.sv")
  require_file("${gen_dir}/${table_name}_SvTest.cpp")
elseif(EXISTS "${gen_dir}/${table_name}.sv" OR
       EXISTS "${gen_dir}/${table_name}_SvTest.cpp" OR
       cmake_text MATCHES "SvLint_|SvTest_")
  message(FATAL_ERROR "Native C tables must omit unsupported RTL artifacts")
endif()

if(TEST_TUNED_OUTPUT)
  # Pin the TABLE_INFO_ON_DISK offsets independently of the loader. Generated
  # tests check lookups below. Also compare every assignment, even unused ones.
  execute_process(
    COMMAND "${TEST_PYTHON}" -c [=[
import pathlib, re, struct, sys

base = sys.argv[1]
info = pathlib.Path(base + '.pht1:Info').read_bytes()
count, = struct.unpack_from('<I', info, 104)
seeds = struct.unpack_from(f'<{count}I', info, 108)
width, = struct.unpack_from('<I', info, 140)
size, = struct.unpack_from('<Q', info, 56)
data = struct.unpack(f'<{size}' + {2: 'H', 4: 'I'}[width],
                     pathlib.Path(base + '.pht1').read_bytes())

def words(text):
    return tuple(int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', text))

for suffix, seed_field, array_field in [
    ('_TableData.c', '_Seeds[', '_TableData['),
    ('_CppHeaderOnly.hpp', ' seed1 = ', ' table_data = '),
    ('_RustLib.rs', 'const SEEDS:', 'const TABLE_DATA:'),
]:
    text = pathlib.Path(base + suffix).read_text()
    actual = words(text.split(seed_field, 1)[1].split(array_field, 1)[0])
    if actual[:count] != seeds:
        raise SystemExit('Saved seeds disagree with ' + suffix)
    actual = words(text.split(array_field, 1)[1].split(';\n', 1)[0])
    if actual != data:
        raise SystemExit('Saved assignments disagree with ' + suffix)
]=] "${gen_dir}/${table_name}"
    RESULT_VARIABLE tuned_result
  )
  if(NOT tuned_result EQUAL 0)
    message(FATAL_ERROR "Inconsistent tuned table output")
  endif()
endif()

require_file("${gen_dir}/Makefile")
require_file("${gen_dir}/main.mk")
require_glob("${gen_dir}/*.vcxproj" "Visual Studio projects")
require_glob("${gen_dir}/*_Lib.mk" "Lib makefile fragment")
require_glob("${gen_dir}/*_So.mk" "Shared object makefile fragment")
require_glob("${gen_dir}/*_Test.mk" "Test makefile fragment")
require_glob("${gen_dir}/*_BenchmarkFull.mk" "BenchmarkFull makefile fragment")
require_glob("${gen_dir}/*_BenchmarkIndex.mk" "BenchmarkIndex makefile fragment")

# Check the embedded template even on hosts without GNU Make.
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E compare_files "${gen_dir}/Makefile"
          "${CMAKE_CURRENT_LIST_DIR}/../src/CompiledPerfectHashTable/Makefile"
  COMMAND_ERROR_IS_FATAL ANY
)

if(TEST_DIRECT_MAKE AND NOT CMAKE_HOST_WIN32)
  # Exercise the generated Makefile itself, independently of CMake's generator.
  find_program(gnu_make NAMES gmake make REQUIRED)
  find_program(archiver NAMES ar llvm-ar REQUIRED)
  set(products lib${table_name}.so lib${table_name}.a
               Test_${table_name} BenchmarkIndex_${table_name})
  set(full_products ${products} BenchmarkFull_${table_name})
  set(make_command "${CMAKE_COMMAND}" -E env --unset=BUILD_DIR --unset=TARGET_DIR
                   "${gnu_make}" -j2)

  function(run_make directory)
    execute_process(
      COMMAND ${make_command} ${ARGN}
      WORKING_DIRECTORY "${directory}"
      COMMAND_ERROR_IS_FATAL ANY
    )
  endfunction()

  function(run_table_test directory)
    set(library_path "${directory}")
    if(NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
      string(APPEND library_path ":$ENV{LD_LIBRARY_PATH}")
    endif()
    execute_process(
      COMMAND "${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=${library_path}"
              "./Test_${table_name}"
      WORKING_DIRECTORY "${directory}"
      COMMAND_ERROR_IS_FATAL ANY
    )
  endfunction()

  function(check_clean directory)
    foreach(product IN LISTS full_products)
      if(EXISTS "${directory}/${product}")
        message(FATAL_ERROR "make clean left ${product}")
      endif()
    endforeach()
    file(GLOB_RECURSE leftovers "${directory}/*.o" "${directory}/*.d")
    if(leftovers)
      message(FATAL_ERROR "make clean left ${leftovers}")
    endif()
  endfunction()

  run_make("${gen_dir}")
  foreach(product IN LISTS full_products)
    require_file("${gen_dir}/${product}")
  endforeach()
  # Empty overrides must resolve to the same paths as the defaults.
  run_make("${gen_dir}" -q BUILD_DIR= TARGET_DIR=)
  run_table_test("${gen_dir}")
  # Overriding an internal variable must not redirect cleanup.
  file(WRITE "${gen_dir}/unrelated.o" "")
  run_make("${gen_dir}" clean objdir=.)
  require_file("${gen_dir}/unrelated.o")
  file(REMOVE "${gen_dir}/unrelated.o")
  check_clean("${gen_dir}")

  # Regenerate a full table in place as index-only without cleaning first.
  # The two builds also exercise a shared output and intermediate directory.
  set(regen_output "${test_output_native}/regenerate")
  set(regen_dir "${regen_output}/${table_name}")
  set(target_dir "${regen_dir}/build")
  set(make_dirs BUILD_DIR=build TARGET_DIR=build)
  file(MAKE_DIRECTORY "${regen_output}")
  foreach(mode IN ITEMS "" "--IndexOnly")
    execute_process(
      COMMAND ${emu_cmd} "${test_exe_native}" "${test_keys_native}" "${regen_output}"
              ${args_list} --Quiet --TableElements=262144 ${mode}
      COMMAND_ERROR_IS_FATAL ANY
    )
    run_make("${regen_dir}" ${make_dirs})
    foreach(product IN LISTS products)
      require_file("${target_dir}/${product}")
    endforeach()
    run_table_test("${target_dir}")
    execute_process(
      COMMAND "${archiver}" t "${target_dir}/lib${table_name}.a"
      OUTPUT_VARIABLE members
      COMMAND_ERROR_IS_FATAL ANY
    )
    if(mode STREQUAL "")
      require_file("${target_dir}/BenchmarkFull_${table_name}")
      if(NOT members MATCHES "_TableValues[.]o")
        message(FATAL_ERROR "Full archive is missing table values")
      endif()
    elseif(EXISTS "${target_dir}/BenchmarkFull_${table_name}")
      message(FATAL_ERROR "Index-only build retained the full benchmark")
    elseif(members MATCHES "_TableValues[.]o")
      message(FATAL_ERROR "Index-only archive retained table values")
    endif()
  endforeach()
  run_make("${regen_dir}" ${make_dirs} clean)
  check_clean("${target_dir}")
endif()

if(TEST_EXPECT_ASYMMETRIC)
  # Check the generated layout independently of the index implementation.
  execute_process(
    COMMAND "${TEST_PYTHON}" -c [=[
import runpy, sys
from pathlib import Path
t = runpy.run_path(sys.argv[1])
m1, m2 = t["BANK1_ELEMENTS"], t["BANK2_ELEMENTS"]
assert 0 < m1 < m2 and m1 + m2 == t["NUMBER_OF_TABLE_ELEMENTS"]
assert t["KEY_SIZE_BYTES"] == 4
assert t["ORIGINAL_KEY_SIZE_BYTES"] == (8 if "--KeySizeInBytes=8" in sys.argv[2] else 4)
width = 4 if "--DoNotTryUseHash16Impl" in sys.argv[2] else 2
assert t["INDEX_MASK"] == (1 << (8 * width)) - 1
if m1 * width > 32768:
    assert (m1 * width) % 4096 == 2112
rtl = Path(sys.argv[3]).read_text()
for field, value in (("BANK1_ELEMENTS", m1), ("BANK2_ELEMENTS", m2), ("DATA_BITS", 8 * width)):
    assert f" {field} = {value};" in rtl, field
]=] "${gen_dir}/${table_name}_Python.py" "${TEST_FLAGS}" "${gen_dir}/${table_name}.sv"
    COMMAND_ERROR_IS_FATAL ANY
  )
endif()

if(NOT DEFINED TEST_KEY_MODE)
  # Exercise the RTL contract even when the HDL tools are absent.
  file(READ "${gen_dir}/${table_name}.sv" sv_text)
  set(sv_required "module ${table_name}" CHECK_KEY LATENCY_CYCLES
                  USING_ASSIGNED16 BANK1_ELEMENTS BANK2_ELEMENTS)
  if(TEST_EXPECT_ASYMMETRIC OR TEST_FLAGS MATCHES "--Use(BipartiteGraph|FastRange)")
    list(APPEND sv_required tag_rom bank1_data bank2_data PH_RELOADABLE)
  else()
    list(APPEND sv_required tag_rom table_data)
  endif()
  if(TEST_EXPECT_ASYMMETRIC)
    list(APPEND sv_required "SUPPORTED = 1'b1" "USING_FASTRANGE = 1'b1"
         HASH_MASK1 HASH_MASK2 LUTRAM_MAX_ELEMENTS)
    file(READ "${gen_dir}/${table_name}_SvTest.cpp" scoreboard)
    if(NOT scoreboard MATCHES "Table::kSupported" OR NOT scoreboard MATCHES "Table::index")
      message(FATAL_ERROR "Expected asymmetric RTL checks against the C++ lookup")
    endif()
  endif()
  if(TEST_EXPECT_ASSIGNED32)
    list(APPEND sv_required "USING_ASSIGNED16 = 1'b0" "DATA_BITS = 32")
  endif()
  foreach(field IN LISTS sv_required)
    string(FIND "${sv_text}" "${field}" position)
    if(position EQUAL -1)
      message(FATAL_ERROR "Missing '${field}' in ${table_name}.sv")
    endif()
  endforeach()
  unset(sv_text)

  if(TEST_VERILATOR)
    set(sv_targets "SvLint_${table_name}")
    if(NOT TEST_CROSSCOMPILING)
      list(APPEND sv_targets "SvTest_${table_name}")
    endif()
    execute_process(
      COMMAND ${build_command} --target ${sv_targets}
      COMMAND_ERROR_IS_FATAL ANY
    )

    # Replay offline And and asymmetric solves through the AXI loader in
    # the online HFT example. The generated project already checked the
    # compiler, make and path prerequisites for the static model.
    if(TEST_HASH STREQUAL "MultiplyShiftRX" AND NOT TEST_CROSSCOMPILING AND
       NOT TEST_CXX_COMPILER_ARG1 AND
       ((TEST_EXPECT_ASYMMETRIC AND TEST_EXPECT_ASSIGNED16) OR
        TEST_FLAGS MATCHES "--UseBipartiteGraph") AND
       EXISTS "${build_dir}/sv_obj/VPerfectHashSv")
      set(hft "${CMAKE_CURRENT_LIST_DIR}/../examples/hft-ticker-routing")
      set(model "${build_dir}/sv_reload")
      load_cache("${build_dir}" READ_WITH_PREFIX replay_
                 CMAKE_CXX_COMPILER SV_CXX_STANDARD_FLAG SV_MAKE)
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "MAKE=${replay_SV_MAKE}"
                "${TEST_VERILATOR}" --cc --exe --build --build-jobs 4 -Wall
                --language 1800-2012 --top-module "${table_name}"
                --prefix Vreload_router --Mdir "${model}" -DPH_RELOADABLE
                "-I${hft}" "${gen_dir}/${table_name}.sv"
                "${hft}/reload_lane.sv" "${hft}/reload_mul.sv"
                "${hft}/reload_memory.sv" "${hft}/reload_test.cpp"
                -MAKEFLAGS "CXX=${replay_CMAKE_CXX_COMPILER}"
                -MAKEFLAGS "LINK=${replay_CMAKE_CXX_COMPILER}"
                -CFLAGS "${replay_SV_CXX_STANDARD_FLAG}"
        COMMAND_ERROR_IS_FATAL ANY)

      function(replay_image source name)
        execute_process(
          COMMAND "${replay_CMAKE_CXX_COMPILER}" "${replay_SV_CXX_STANDARD_FLAG}"
                  -DPH_RELOAD_IMAGE "${source}" -o "${build_dir}/sv_export"
          COMMAND_ERROR_IS_FATAL ANY)
        execute_process(
          COMMAND "${build_dir}/sv_export" OUTPUT_FILE "${build_dir}/${name}.txt"
          COMMAND_ERROR_IS_FATAL ANY)
        execute_process(
          COMMAND "${model}/Vreload_router" --image "${build_dir}/${name}.txt"
          COMMAND_ERROR_IS_FATAL ANY)
      endfunction()
      replay_image("${gen_dir}/${table_name}_SvTest.cpp" reload)
      if(TEST_FLAGS MATCHES "--UseBipartiteGraph")
        # The 64-bit singleton zero key has an empty downsize bitmap.
        set(zero "${build_dir}/singleton")
        file(MAKE_DIRECTORY "${zero}")
        execute_process(
          COMMAND "${TEST_PYTHON}" -c "import sys; sys.stdout.buffer.write(bytes(8))"
          OUTPUT_FILE "${zero}/Zero.keys" COMMAND_ERROR_IS_FATAL ANY)
        execute_process(
          COMMAND "${TEST_EXE}" "${zero}/Zero.keys" "${zero}"
                  Chm01 MultiplyShiftRX And 1 --UseBipartiteGraph
                  --KeySizeInBytes=8 --Quiet
          COMMAND_ERROR_IS_FATAL ANY)
        file(GLOB singleton "${zero}/*/*_SvTest.cpp")
        replay_image("${singleton}" zero)
      endif()
    endif()

    # Exercise native 64-bit inputs with pre-solved graphs. Keep the CLI
    # project's files intact for the remaining software tests.
    if(TEST_DIRECT64 AND NOT TEST_CROSSCOMPILING)
      set(direct_dir "${test_output_native}/d64")
      file(COPY "${gen_dir}/" DESTINATION "${direct_dir}")
      execute_process(
        COMMAND "${TEST_DIRECT64}" "${TEST_HASH}" "${table_name}"
        WORKING_DIRECTORY "${direct_dir}"
        COMMAND_ERROR_IS_FATAL ANY
      )
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -S "${direct_dir}" -B "${direct_dir}/b" ${sv_config_args}
        COMMAND_ERROR_IS_FATAL ANY
      )
      execute_process(
        COMMAND "${CMAKE_COMMAND}" --build "${direct_dir}/b" --target ${sv_targets}
        COMMAND_ERROR_IS_FATAL ANY
      )
    endif()
  endif()
elseif(NOT TEST_KEY_MODE STREQUAL "native" AND
       NOT TEST_KEY_MODE STREQUAL "unsorted")
  set(sv_width_byte 8)
  set(sv_width_full_byte 8)
  set(sv_width_short 16)
  set(sv_width_downsized 64)
  execute_process(
    COMMAND "${TEST_PYTHON}" -c [=[
import re, sys
from pathlib import Path

keys = sorted(int(line.split()[0], 0) for line in Path(sys.argv[1]).read_text().splitlines())
tags = re.findall(r"tag_rom\[\d+\] = (\d+)'h([0-9a-fA-F]+);", Path(sys.argv[2]).read_text())
assert [(int(bits), int(val, 16)) for bits, val in tags] == [(int(sys.argv[3]), k) for k in keys]
]=] "${input}" "${gen_dir}/${table_name}.sv" "${sv_width_${TEST_KEY_MODE}}"
    COMMAND_ERROR_IS_FATAL ANY
  )
endif()

if(NOT CMAKE_HOST_WIN32 AND NOT DEFINED TEST_KEY_MODE)
  set(make_build_dir "${test_output_native}/_build_make")
  file(MAKE_DIRECTORY "${make_build_dir}")

  set(make_config_args "")
  if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
    list(APPEND make_config_args "-DCMAKE_BUILD_TYPE=${TEST_BUILD_CONFIG}")
  endif()

  execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${gen_dir}" -B "${make_build_dir}"
            -G "Unix Makefiles" ${make_config_args}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
  )

  if(NOT result EQUAL 0)
    message(STATUS "stdout: ${stdout}")
    message(STATUS "stderr: ${stderr}")
    message(FATAL_ERROR "Unix Makefiles configure failed with exit code ${result}")
  endif()

  execute_process(
    COMMAND "${CMAKE_COMMAND}" --build "${make_build_dir}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
  )

  if(NOT result EQUAL 0)
    message(STATUS "stdout: ${stdout}")
    message(STATUS "stderr: ${stderr}")
    message(FATAL_ERROR "Unix Makefiles build failed with exit code ${result}")
  endif()
endif()

set(test_exe_name "Test_${table_name}")
set(cpp_header_test_name "CppHeaderOnlyTest_${table_name}")
set(cuda_test_name "CudaTest_${table_name}")

set(candidate_paths
  "${build_dir}/${test_exe_name}"
  "${build_dir}/${test_exe_name}.exe"
)

if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
  list(APPEND candidate_paths
    "${build_dir}/${TEST_BUILD_CONFIG}/${test_exe_name}"
    "${build_dir}/${TEST_BUILD_CONFIG}/${test_exe_name}.exe"
  )
endif()

set(test_exe_path "")
foreach(candidate IN LISTS candidate_paths)
  if(EXISTS "${candidate}")
    set(test_exe_path "${candidate}")
    break()
  endif()
endforeach()

if(test_exe_path STREQUAL "")
  message(FATAL_ERROR "Failed to locate test executable for ${test_exe_name}")
endif()

execute_process(
  COMMAND "${test_exe_path}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE stdout
  ERROR_VARIABLE stderr
)

if(NOT result EQUAL 0)
  message(STATUS "stdout: ${stdout}")
  message(STATUS "stderr: ${stderr}")
  message(FATAL_ERROR "Generated test executable failed with exit code ${result}")
endif()

if(DEFINED TEST_KEY_MODE AND NOT check_text_outputs)
  return()
endif()

set(cpp_header_test_path "")
set(cpp_candidate_paths
  "${build_dir}/${cpp_header_test_name}"
  "${build_dir}/${cpp_header_test_name}.exe"
)

if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
  list(APPEND cpp_candidate_paths
    "${build_dir}/${TEST_BUILD_CONFIG}/${cpp_header_test_name}"
    "${build_dir}/${TEST_BUILD_CONFIG}/${cpp_header_test_name}.exe"
  )
endif()

foreach(candidate IN LISTS cpp_candidate_paths)
  if(EXISTS "${candidate}")
    set(cpp_header_test_path "${candidate}")
    break()
  endif()
endforeach()

if(cpp_header_test_path STREQUAL "")
  message(FATAL_ERROR "Failed to locate C++ header-only test executable for ${cpp_header_test_name}")
endif()

execute_process(
  COMMAND "${cpp_header_test_path}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE stdout
  ERROR_VARIABLE stderr
)

if(NOT result EQUAL 0)
  message(STATUS "stdout: ${stdout}")
  message(STATUS "stderr: ${stderr}")
  message(FATAL_ERROR "C++ header-only test failed with exit code ${result}")
endif()

set(cuda_test_path "")
set(cuda_candidate_paths
  "${build_dir}/${cuda_test_name}"
  "${build_dir}/${cuda_test_name}.exe"
)

if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
  list(APPEND cuda_candidate_paths
    "${build_dir}/${TEST_BUILD_CONFIG}/${cuda_test_name}"
    "${build_dir}/${TEST_BUILD_CONFIG}/${cuda_test_name}.exe"
  )
endif()

foreach(candidate IN LISTS cuda_candidate_paths)
  if(EXISTS "${candidate}")
    set(cuda_test_path "${candidate}")
    break()
  endif()
endforeach()

if(TEST_CUDA_CACHE AND cuda_test_path STREQUAL "")
  message(FATAL_ERROR "Missing generated CUDA test for ${table_name}")
endif()
if(NOT cuda_test_path STREQUAL "")
  # Toolkit-only hosts can compile the generated test and verify its
  # embedded keys. Only run the kernels when the driver sees a device.
  execute_process(
    COMMAND "${TEST_PYTHON}" -B -c [=[
from check_cuda_device_selection import visible_devices
raise SystemExit(0 if visible_devices() else 77)
]=]
    WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}"
    RESULT_VARIABLE probe
  )
  if(probe EQUAL 77)
    message(STATUS "No visible CUDA device, skipping generated GPU execution")
    set(cuda_test_path "")
  elseif(NOT probe EQUAL 0)
    message(FATAL_ERROR "CUDA device probe failed (${probe})")
  endif()
endif()

if(NOT cuda_test_path STREQUAL "")
  execute_process(
    COMMAND "${cuda_test_path}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
  )

  if(NOT result EQUAL 0 OR (TEST_EXPECT_ASYMMETRIC AND NOT stdout MATCHES "^ok"))
    message(STATUS "stdout: ${stdout}")
    message(STATUS "stderr: ${stderr}")
    message(FATAL_ERROR "CUDA test failed with exit code ${result}")
  endif()
endif()

if(check_text_outputs)
  # The independent fixture already exercised Python and optional Rust.
  return()
endif()

file(GLOB test_python "${gen_dir}/test_*.py")
list(LENGTH test_python test_python_count)
if(test_python_count LESS 1)
  message(FATAL_ERROR "No generated test_*.py files under ${gen_dir}")
endif()

foreach(test_file IN LISTS test_python)
  execute_process(
    COMMAND "${TEST_PYTHON}" "${test_file}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
  )
  if(NOT result EQUAL 0)
    message(STATUS "stdout: ${stdout}")
    message(STATUS "stderr: ${stderr}")
    message(FATAL_ERROR "Python test failed with exit code ${result}")
  endif()
endforeach()

if(NOT TEST_CARGO AND TEST_EXPECT_ASYMMETRIC)
  message(STATUS "Cargo unavailable, skipping generated Rust tests")
elseif(NOT TEST_CARGO)
  message(FATAL_ERROR "Cargo.toml present but TEST_CARGO is empty")
else()
  file(READ "${gen_dir}/${table_name}_RustLib.rs" rust_lib_text)
  if(TEST_EXPECT_ASSIGNED16 OR TEST_EXPECT_ASSIGNED16_HYBRID)
    string(FIND "${rust_lib_text}" "pub type TableDataType = u16;" u16_pos)
    if(u16_pos EQUAL -1)
      message(FATAL_ERROR
              "Expected 'pub type TableDataType = u16;' in ${gen_dir}/${table_name}_RustLib.rs")
    endif()
  endif()
  foreach(inline_sig
          "#[inline]\nfn extract_bits64("
          "#[inline]\nfn downsize_key("
          "#[inline]\nfn rotr32("
          "#[inline]\npub fn index(")
    string(FIND "${rust_lib_text}" "${inline_sig}" inline_pos)
    if(inline_pos EQUAL -1)
      message(FATAL_ERROR
              "Expected cross-crate #[inline] signature '${inline_sig}' in ${gen_dir}/${table_name}_RustLib.rs")
    endif()
  endforeach()

  execute_process(
    COMMAND "${TEST_CARGO}" test --quiet
    WORKING_DIRECTORY "${gen_dir}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
  )
  if(NOT result EQUAL 0)
    message(STATUS "stdout: ${stdout}")
    message(STATUS "stderr: ${stderr}")
    message(FATAL_ERROR "Cargo test failed with exit code ${result}")
  endif()

  execute_process(
    COMMAND "${TEST_CARGO}" run --quiet --release --bin rust_test
    WORKING_DIRECTORY "${gen_dir}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
  )
  if(NOT result EQUAL 0)
    message(STATUS "stdout: ${stdout}")
    message(STATUS "stderr: ${stderr}")
    message(FATAL_ERROR "Cargo rust_test failed with exit code ${result}")
  endif()

  execute_process(
    COMMAND "${TEST_CARGO}" run --quiet --bin rust_bench --release
    WORKING_DIRECTORY "${gen_dir}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
  )
  if(NOT result EQUAL 0)
    message(STATUS "stdout: ${stdout}")
    message(STATUS "stderr: ${stderr}")
    message(FATAL_ERROR "Cargo rust_bench failed with exit code ${result}")
  endif()
endif()
