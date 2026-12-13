if(NOT DEFINED TEST_EXE)
  message(FATAL_ERROR "TEST_EXE is required")
endif()
if(NOT DEFINED TEST_OUTPUT)
  message(FATAL_ERROR "TEST_OUTPUT is required")
endif()
if(NOT DEFINED TEST_PYTHON)
  message(FATAL_ERROR "TEST_PYTHON is required")
endif()

if(NOT DEFINED TEST_TARGET_ARCH)
  set(TEST_TARGET_ARCH "unknown")
endif()
if(NOT DEFINED TEST_TARGET_SYSTEM_NAME)
  set(TEST_TARGET_SYSTEM_NAME "${CMAKE_HOST_SYSTEM_NAME}")
endif()
if(NOT DEFINED TEST_CROSSCOMPILING)
  set(TEST_CROSSCOMPILING FALSE)
endif()
if(NOT DEFINED TEST_CROSSCOMPILING_EMULATOR)
  set(TEST_CROSSCOMPILING_EMULATOR "")
endif()

set(emu_cmd "")
if(TEST_CROSSCOMPILING)
  if(NOT TEST_CROSSCOMPILING_EMULATOR STREQUAL "")
    string(REPLACE "|" ";" emu_cmd "${TEST_CROSSCOMPILING_EMULATOR}")
  else()
    message(STATUS
            "PH_CTEST_SKIPPED: cross-compiling without "
            "CMAKE_CROSSCOMPILING_EMULATOR")
    return()
  endif()
endif()

file(REMOVE_RECURSE "${TEST_OUTPUT}")
file(MAKE_DIRECTORY "${TEST_OUTPUT}")

set(keys_file "${TEST_OUTPUT}/SparseDownsized64_1024.8.keys")
set(gen_script "${TEST_OUTPUT}/generate_sparse64_keys.py")

file(WRITE "${gen_script}"
"import struct\n"
"from pathlib import Path\n"
"keys = []\n"
"for i in range(1, 1025):\n"
"    lo = i & 0xFF\n"
"    mid = (i >> 8) & 0xF\n"
"    k = (1 << 61) | (mid << 36) | (lo << 7) | 0x4\n"
"    keys.append(k)\n"
"keys.sort()\n"
"assert len(set(keys)) == 1024\n"
"Path(r'''${keys_file}''').write_bytes(b''.join(struct.pack('<Q', v) for v in keys))\n"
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
  message(FATAL_ERROR "Failed to generate sparse 64-bit keys (exit ${gen_res})")
endif()

set(codegen_dir "${TEST_OUTPUT}/codegen")
file(MAKE_DIRECTORY "${codegen_dir}")

set(test_exe_cli "${TEST_EXE}")
set(keys_file_cli "${keys_file}")
set(codegen_dir_cli "${codegen_dir}")
if(CMAKE_HOST_WIN32)
  string(REPLACE "/" "\\" test_exe_cli "${test_exe_cli}")
  string(REPLACE "/" "\\" keys_file_cli "${keys_file_cli}")
  string(REPLACE "/" "\\" codegen_dir_cli "${codegen_dir_cli}")
endif()

execute_process(
  COMMAND ${emu_cmd} "${test_exe_cli}" "${keys_file_cli}" "${codegen_dir_cli}"
          Chm01 Mulshrolate3RX And 1 --Quiet --KeySizeInBytes=8
  RESULT_VARIABLE create_res
  OUTPUT_VARIABLE create_out
  ERROR_VARIABLE create_err
)
if(NOT create_res EQUAL 0)
  message(STATUS "stdout: ${create_out}")
  message(STATUS "stderr: ${create_err}")
  message(FATAL_ERROR "PerfectHashCreate failed on downsized 64-bit fixture (exit ${create_res})")
endif()

file(GLOB gen_cmakes "${codegen_dir}/*/CMakeLists.txt")
list(LENGTH gen_cmakes gen_cmake_count)
if(gen_cmake_count LESS 1)
  message(FATAL_ERROR "No generated CMakeLists.txt under ${codegen_dir}")
endif()
list(GET gen_cmakes 0 gen_cmake)
get_filename_component(gen_dir "${gen_cmake}" DIRECTORY)

file(READ "${gen_cmake}" gen_cmake_text)
string(REGEX MATCH "project\\(([^)]+)\\)" _proj_match "${gen_cmake_text}")
if(NOT CMAKE_MATCH_1)
  message(FATAL_ERROR "Failed to parse project() name from ${gen_cmake}")
endif()
set(table_name "${CMAKE_MATCH_1}")

set(gen_hpp "${gen_dir}/${table_name}_CppHeaderOnly.hpp")
if(NOT EXISTS "${gen_hpp}")
  message(FATAL_ERROR "Expected generated header not found: ${gen_hpp}")
endif()

file(READ "${gen_hpp}" hpp_text)
foreach(expected_token
        "index_from_downsized("
        "downsize_key_fast("
        "namespace isa_sve2_bitperm"
        "namespace isa_bmi2"
        "namespace isa_portable")
  string(FIND "${hpp_text}" "${expected_token}" tok_pos)
  if(tok_pos EQUAL -1)
    message(FATAL_ERROR "Expected '${expected_token}' in downsized 64-bit header ${gen_hpp}")
  endif()
endforeach()

set(init_cache_file "${TEST_OUTPUT}/nested_init_cache.cmake")
file(WRITE "${init_cache_file}"
  "set(CMAKE_CUDA_COMPILER \"NOTFOUND\" CACHE FILEPATH \"\" FORCE)\n"
  "set(CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit ON CACHE BOOL \"\" FORCE)\n"
)
if(DEFINED TEST_TOOLCHAIN_VARS_FILE AND EXISTS "${TEST_TOOLCHAIN_VARS_FILE}")
  file(READ "${TEST_TOOLCHAIN_VARS_FILE}" tc_vars_content)
  file(APPEND "${init_cache_file}" "${tc_vars_content}\n")
endif()
if(DEFINED TEST_OSX_ARCHITECTURES AND NOT TEST_OSX_ARCHITECTURES STREQUAL "")
  string(REPLACE "|" ";" osx_arch_list "${TEST_OSX_ARCHITECTURES}")
  file(APPEND "${init_cache_file}"
    "set(CMAKE_OSX_ARCHITECTURES \"${osx_arch_list}\" CACHE STRING \"\" FORCE)\n"
  )
endif()
if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
  if(TEST_GENERATOR MATCHES "Visual Studio|Xcode|Multi-Config")
    set(multi_cfgs Debug Release RelWithDebInfo MinSizeRel "${TEST_BUILD_CONFIG}")
    list(REMOVE_DUPLICATES multi_cfgs)
    file(APPEND "${init_cache_file}"
      "if(NOT DEFINED CMAKE_CONFIGURATION_TYPES OR CMAKE_CONFIGURATION_TYPES STREQUAL \"\")\n"
      "  set(CMAKE_CONFIGURATION_TYPES \"${multi_cfgs}\" CACHE STRING \"\" FORCE)\n"
      "else()\n"
      "  list(FIND CMAKE_CONFIGURATION_TYPES \"${TEST_BUILD_CONFIG}\" _ph_cfg_find_idx)\n"
      "  if(_ph_cfg_find_idx EQUAL -1)\n"
      "    set(CMAKE_CONFIGURATION_TYPES \"\${CMAKE_CONFIGURATION_TYPES};${TEST_BUILD_CONFIG}\" CACHE STRING \"\" FORCE)\n"
      "  endif()\n"
      "  unset(_ph_cfg_find_idx)\n"
      "endif()\n"
    )
  else()
    file(APPEND "${init_cache_file}"
      "set(CMAKE_BUILD_TYPE \"${TEST_BUILD_CONFIG}\" CACHE STRING \"\" FORCE)\n"
    )
  endif()
endif()

set(sub_cmake_args -C "${init_cache_file}")
if(DEFINED TEST_GENERATOR_TOOLSET AND NOT TEST_GENERATOR_TOOLSET STREQUAL "")
  list(PREPEND sub_cmake_args -T "${TEST_GENERATOR_TOOLSET}")
endif()
if(DEFINED TEST_GENERATOR_PLATFORM AND NOT TEST_GENERATOR_PLATFORM STREQUAL "")
  list(PREPEND sub_cmake_args -A "${TEST_GENERATOR_PLATFORM}")
endif()
if(DEFINED TEST_GENERATOR AND NOT TEST_GENERATOR STREQUAL "")
  list(PREPEND sub_cmake_args -G "${TEST_GENERATOR}")
endif()
if(DEFINED TEST_MAKE_PROGRAM AND NOT TEST_MAKE_PROGRAM STREQUAL "")
  list(APPEND sub_cmake_args "-DCMAKE_MAKE_PROGRAM=${TEST_MAKE_PROGRAM}")
endif()
if(DEFINED TEST_TOOLCHAIN_FILE AND NOT TEST_TOOLCHAIN_FILE STREQUAL "")
  list(APPEND sub_cmake_args "-DCMAKE_TOOLCHAIN_FILE=${TEST_TOOLCHAIN_FILE}")
endif()
if(DEFINED TEST_C_COMPILER AND NOT TEST_C_COMPILER STREQUAL "")
  list(APPEND sub_cmake_args "-DCMAKE_C_COMPILER=${TEST_C_COMPILER}")
endif()
if(DEFINED TEST_CXX_COMPILER AND NOT TEST_CXX_COMPILER STREQUAL "")
  list(APPEND sub_cmake_args "-DCMAKE_CXX_COMPILER=${TEST_CXX_COMPILER}")
endif()
if(DEFINED TEST_C_COMPILER_TARGET AND NOT TEST_C_COMPILER_TARGET STREQUAL "")
  list(APPEND sub_cmake_args "-DCMAKE_C_COMPILER_TARGET=${TEST_C_COMPILER_TARGET}")
endif()
if(DEFINED TEST_CXX_COMPILER_TARGET AND NOT TEST_CXX_COMPILER_TARGET STREQUAL "")
  list(APPEND sub_cmake_args "-DCMAKE_CXX_COMPILER_TARGET=${TEST_CXX_COMPILER_TARGET}")
endif()
if(DEFINED TEST_SYSROOT AND NOT TEST_SYSROOT STREQUAL "")
  list(APPEND sub_cmake_args "-DCMAKE_SYSROOT=${TEST_SYSROOT}")
endif()
if(DEFINED TEST_SYSROOT_COMPILE AND NOT TEST_SYSROOT_COMPILE STREQUAL "")
  list(APPEND sub_cmake_args "-DCMAKE_SYSROOT_COMPILE=${TEST_SYSROOT_COMPILE}")
endif()
if(DEFINED TEST_SYSROOT_LINK AND NOT TEST_SYSROOT_LINK STREQUAL "")
  list(APPEND sub_cmake_args "-DCMAKE_SYSROOT_LINK=${TEST_SYSROOT_LINK}")
endif()

# 1. Build CPU-only generated C & C++ targets (Test_<table_name> and CppHeaderOnlyTest_${table_name}).
set(c_build_dir "${TEST_OUTPUT}/_build_cpu")
file(MAKE_DIRECTORY "${c_build_dir}")
file(TO_CMAKE_PATH "${c_build_dir}" c_build_dir_cmake)
set(cpu_targets_hook "${TEST_OUTPUT}/record_cpu_targets.cmake")
file(WRITE "${cpu_targets_hook}"
  "file(GENERATE OUTPUT \"${c_build_dir_cmake}/target_paths_$<CONFIG>.cmake\" CONTENT\n"
  "[=======[\n"
  "set(_PH_TARGET_EXE_Test_${table_name} [=====[$<TARGET_FILE:Test_${table_name}>]=====])\n"
  "set(_PH_TARGET_EXE_BenchmarkIndex_${table_name} [=====[$<TARGET_FILE:BenchmarkIndex_${table_name}>]=====])\n"
  "set(_PH_TARGET_EXE_CppHeaderOnlyTest_${table_name} [=====[$<TARGET_FILE:CppHeaderOnlyTest_${table_name}>]=====])\n"
  "]=======])\n"
)
execute_process(
  COMMAND "${CMAKE_COMMAND}" -S "${gen_dir}" -B "${c_build_dir}"
          "-DCMAKE_PROJECT_${table_name}_INCLUDE=${cpu_targets_hook}" ${sub_cmake_args}
  RESULT_VARIABLE cfg_res
  OUTPUT_VARIABLE cfg_out
  ERROR_VARIABLE cfg_err
)
if(NOT cfg_res EQUAL 0)
  message(STATUS "stdout: ${cfg_out}")
  message(STATUS "stderr: ${cfg_err}")
  message(FATAL_ERROR "Generated CPU project CMake configure failed (exit ${cfg_res})")
endif()

set(c_build_cmd "${CMAKE_COMMAND}" --build "${c_build_dir}"
                --target "Test_${table_name}" "BenchmarkIndex_${table_name}" "CppHeaderOnlyTest_${table_name}")
if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
  list(APPEND c_build_cmd --config "${TEST_BUILD_CONFIG}")
endif()
execute_process(
  COMMAND ${c_build_cmd}
  RESULT_VARIABLE bld_res
  OUTPUT_VARIABLE bld_out
  ERROR_VARIABLE bld_err
)
if(NOT bld_res EQUAL 0)
  message(STATUS "stdout: ${bld_out}")
  message(STATUS "stderr: ${bld_err}")
  message(FATAL_ERROR "Generated CPU project build failed (exit ${bld_res})")
endif()
if(EXISTS "${c_build_dir}/target_paths_${TEST_BUILD_CONFIG}.cmake")
  include("${c_build_dir}/target_paths_${TEST_BUILD_CONFIG}.cmake")
elseif(EXISTS "${c_build_dir}/target_paths_.cmake")
  include("${c_build_dir}/target_paths_.cmake")
endif()

function(find_built_exe out_var root_dir base_name)
  if(DEFINED "_PH_TARGET_EXE_${base_name}" AND
     EXISTS "${_PH_TARGET_EXE_${base_name}}" AND
     NOT IS_DIRECTORY "${_PH_TARGET_EXE_${base_name}}")
    set(${out_var} "${_PH_TARGET_EXE_${base_name}}" PARENT_SCOPE)
    return()
  endif()
  set(candidates
    "${root_dir}/${base_name}"
    "${root_dir}/${base_name}.exe"
    "${root_dir}/bin/${base_name}"
    "${root_dir}/bin/${base_name}.exe"
  )
  if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
    list(APPEND candidates
      "${root_dir}/${TEST_BUILD_CONFIG}/${base_name}"
      "${root_dir}/${TEST_BUILD_CONFIG}/${base_name}.exe"
      "${root_dir}/bin/${TEST_BUILD_CONFIG}/${base_name}"
      "${root_dir}/bin/${TEST_BUILD_CONFIG}/${base_name}.exe"
      "${root_dir}/${TEST_BUILD_CONFIG}/bin/${base_name}"
      "${root_dir}/${TEST_BUILD_CONFIG}/bin/${base_name}.exe"
    )
  endif()
  foreach(cand IN LISTS candidates)
    if(EXISTS "${cand}" AND NOT IS_DIRECTORY "${cand}")
      set(${out_var} "${cand}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  file(GLOB_RECURSE glob_hits LIST_DIRECTORIES false
    "${root_dir}/${base_name}"
    "${root_dir}/${base_name}.exe"
  )
  foreach(cand IN LISTS glob_hits)
    if(NOT cand MATCHES "/CMakeFiles/" AND EXISTS "${cand}")
      set(${out_var} "${cand}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  message(FATAL_ERROR "Built executable '${base_name}' not found under ${root_dir}")
endfunction()

# 2. Build ISA probe + standalone-intrinsic-gated C & C++ accelerated parity targets.
set(isa_src_dir "${TEST_OUTPUT}/isa_subproj")
set(isa_bld_dir "${TEST_OUTPUT}/_build_isa")
file(MAKE_DIRECTORY "${isa_src_dir}" "${isa_bld_dir}")

file(WRITE "${isa_src_dir}/probe_host_isa.cpp"
"#include <cstdio>\n"
"#if (defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64)) && defined(_MSC_VER) && !defined(__clang__)\n"
"#include <intrin.h>\n"
"#elif defined(__linux__) && (defined(__aarch64__) || defined(__arm64__))\n"
"#include <asm/hwcap.h>\n"
"#include <sys/auxv.h>\n"
"#ifndef AT_HWCAP\n"
"#define AT_HWCAP 16\n"
"#endif\n"
"#ifndef AT_HWCAP2\n"
"#define AT_HWCAP2 26\n"
"#endif\n"
"#ifndef HWCAP_SVE\n"
"#define HWCAP_SVE (1UL << 22)\n"
"#endif\n"
"#ifndef HWCAP2_SVEBITPERM\n"
"#define HWCAP2_SVEBITPERM (1UL << 4)\n"
"#endif\n"
"#elif defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))\n"
"#ifndef WIN32_LEAN_AND_MEAN\n"
"#define WIN32_LEAN_AND_MEAN\n"
"#endif\n"
"#include <windows.h>\n"
"#endif\n\n"
"int main() {\n"
"    int has_bmi2 = 0;\n"
"    int has_avx2 = 0;\n"
"    int has_sve2_bitperm = 0;\n"
"#if (defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64))\n"
"#if defined(__GNUC__) || defined(__clang__)\n"
"    __builtin_cpu_init();\n"
"    has_bmi2 = (__builtin_cpu_supports(\"bmi2\") != 0) ? 1 : 0;\n"
"    has_avx2 = (__builtin_cpu_supports(\"avx2\") != 0) ? 1 : 0;\n"
"#elif defined(_MSC_VER)\n"
"    int info[4] = {0, 0, 0, 0};\n"
"    __cpuid(info, 0);\n"
"    if (info[0] >= 7) {\n"
"        int leaf1[4] = {0, 0, 0, 0};\n"
"        __cpuid(leaf1, 1);\n"
"        const bool osxsave = ((leaf1[2] & (1 << 27)) != 0);\n"
"        const bool ymm_ok = osxsave && ((_xgetbv(0) & 0x6) == 0x6);\n"
"        __cpuidex(info, 7, 0);\n"
"        has_bmi2 = ((info[1] & (1 << 8)) != 0) ? 1 : 0;\n"
"        has_avx2 = (ymm_ok && ((info[1] & (1 << 5)) != 0)) ? 1 : 0;\n"
"    }\n"
"#endif\n"
"#elif defined(__linux__) && (defined(__aarch64__) || defined(__arm64__)) && \\\n"
"    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))\n"
"    const unsigned long hw1 = getauxval(AT_HWCAP);\n"
"    const unsigned long hw2 = getauxval(AT_HWCAP2);\n"
"    if ((hw1 & HWCAP_SVE) != 0 && (hw2 & HWCAP2_SVEBITPERM) != 0) {\n"
"        has_sve2_bitperm = 1;\n"
"    }\n"
"#elif defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))\n"
"    if (IsProcessorFeaturePresent(46) != 0 &&\n"
"        IsProcessorFeaturePresent(47) != 0 &&\n"
"        IsProcessorFeaturePresent(51) != 0) {\n"
"        has_sve2_bitperm = 1;\n"
"    }\n"
"#endif\n"
"    std::printf(\"bmi2=%d avx2=%d sve2_bitperm=%d\\n\", has_bmi2, has_avx2, has_sve2_bitperm);\n"
"    return 0;\n"
"}\n"
)

file(WRITE "${isa_src_dir}/parity_driver.cpp"
"#include \"${table_name}_CppHeaderOnly.hpp\"\n"
"#include <cstdint>\n"
"#include <cstdio>\n"
"#include <vector>\n\n"
"int main(int argc, char** argv) {\n"
"    namespace tbl = perfecthash::generated::${table_name};\n"
"    static_assert(tbl::kSupported, \"Expected downsized64 table kSupported\");\n"
"#ifdef PH_REQUIRE_ISA_NS\n"
"    namespace active_isa = tbl::PH_REQUIRE_ISA_NS;\n"
"#else\n"
"    namespace active_isa = tbl::isa_portable;\n"
"#endif\n"
"    (void)&active_isa::index;\n"
"    std::vector<std::uint8_t> seen(static_cast<std::size_t>(tbl::index_mask) + 1u, 0u);\n"
"    FILE* out = (argc > 1) ? std::fopen(argv[1], \"wb\") : nullptr;\n"
"    if (argc > 1 && !out) {\n"
"        return 2;\n"
"    }\n"
"    for (auto key : tbl::keys) {\n"
"        const auto u64 = static_cast<std::uint64_t>(key);\n"
"        const auto slow_ds = tbl::downsize_key(u64);\n"
"        const auto fast_ds = active_isa::downsize_key_fast(u64);\n"
"        if (fast_ds != slow_ds) {\n"
"            if (out) std::fclose(out);\n"
"            return 3;\n"
"        }\n"
"        const std::uint32_t idx = active_isa::index(key);\n"
"        if (idx != tbl::index(key) || idx >= seen.size() || seen[idx] != 0u) {\n"
"            if (out) std::fclose(out);\n"
"            return 4;\n"
"        }\n"
"        seen[idx] = 1u;\n"
"        if (out && std::fwrite(&idx, sizeof(idx), 1u, out) != 1u) {\n"
"            std::fclose(out);\n"
"            return 5;\n"
"        }\n"
"    }\n"
"    if (out) {\n"
"        std::fclose(out);\n"
"    }\n"
"    return 0;\n"
"}\n"
)

file(WRITE "${isa_src_dir}/shared_wrapper.hpp"
"#pragma once\n"
"#include \"${table_name}_CppHeaderOnly.hpp\"\n"
"inline std::uint32_t ph_shared_wrapper_index(std::uint64_t k) {\n"
"    return perfecthash::generated::${table_name}::index(k);\n"
"}\n"
)

file(WRITE "${isa_src_dir}/tu_accel.cpp"
"#include \"shared_wrapper.hpp\"\n"
"namespace tbl_acc = perfecthash::generated::${table_name};\n"
"extern \"C\" const void* ph_accel_wrapper_fn() {\n"
"    return reinterpret_cast<const void*>(&ph_shared_wrapper_index);\n"
"}\n"
"extern \"C\" const void* ph_accel_default_index_fn() {\n"
"    return reinterpret_cast<const void*>(&tbl_acc::index);\n"
"}\n"
"extern \"C\" const void* ph_accel_downsize_fn() {\n"
"    return reinterpret_cast<const void*>(&tbl_acc::PH_ACCEL_ISA_NS::downsize_key_fast);\n"
"}\n"
"extern \"C\" const void* ph_accel_index_fn() {\n"
"    return reinterpret_cast<const void*>(&tbl_acc::PH_ACCEL_ISA_NS::index);\n"
"}\n"
"extern \"C\" std::uint32_t ph_call_accel(std::uint64_t k) {\n"
"    return tbl_acc::PH_ACCEL_ISA_NS::index(k);\n"
"}\n"
)

file(WRITE "${isa_src_dir}/tu_base.cpp"
"#include \"shared_wrapper.hpp\"\n"
"extern \"C\" const void* ph_accel_wrapper_fn();\n"
"extern \"C\" const void* ph_accel_default_index_fn();\n"
"extern \"C\" const void* ph_accel_downsize_fn();\n"
"extern \"C\" const void* ph_accel_index_fn();\n"
"extern \"C\" std::uint32_t ph_call_accel(std::uint64_t k);\n"
"int main(int argc, char** argv) {\n"
"    const bool run_accel = (argc > 1 && argv[1][0] == '1');\n"
"    namespace tbl = perfecthash::generated::${table_name};\n"
"    if (reinterpret_cast<const void*>(&ph_shared_wrapper_index) != ph_accel_wrapper_fn()) {\n"
"        return 6;\n"
"    }\n"
"    if (reinterpret_cast<const void*>(&tbl::index) != ph_accel_default_index_fn()) {\n"
"        return 7;\n"
"    }\n"
"    if (reinterpret_cast<const void*>(&tbl::isa_portable::downsize_key_fast) == ph_accel_downsize_fn()) {\n"
"        return 4;\n"
"    }\n"
"    if (reinterpret_cast<const void*>(&tbl::isa_portable::index) == ph_accel_index_fn()) {\n"
"        return 5;\n"
"    }\n"
"    for (auto k : tbl::keys) {\n"
"        const auto u64 = static_cast<std::uint64_t>(k);\n"
"        if (tbl::isa_portable::downsize_key_fast(u64) != tbl::downsize_key(u64)) {\n"
"            return 2;\n"
"        }\n"
"        const std::uint32_t base_idx = tbl::index(k);\n"
"        if (ph_shared_wrapper_index(u64) != base_idx) {\n"
"            return 8;\n"
"        }\n"
"        if (run_accel && ph_call_accel(u64) != base_idx) {\n"
"            return 3;\n"
"        }\n"
"    }\n"
"    return 0;\n"
"}\n"
)

file(WRITE "${isa_src_dir}/c_parity_driver.c"
"#include \"${table_name}_StdAfx.h\"\n"
"#include <stdint.h>\n"
"#include <stdio.h>\n"
"#include <string.h>\n\n"
"#define PH_EXPAND_STR_INNER(X) #X\n"
"#define PH_EXPAND_STR(X) PH_EXPAND_STR_INNER(X)\n"
"#if defined(PH_EXPECT_C_BASELINE)\n"
"typedef char PH_VERIFY_C_BASE_SELECTED[\n"
"    (sizeof(PH_EXPAND_STR(ExtractBits64)) == sizeof(\"ExtractBits64_C\")) ? 1 : -1];\n"
"#elif defined(PH_EXPECT_C_ACCEL) && (defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64))\n"
"typedef char PH_VERIFY_C_ACCEL_SELECTED[\n"
"    (sizeof(PH_EXPAND_STR(ExtractBits64)) == sizeof(\"ExtractBits64Sve2BitPerm\")) ? 1 : -1];\n"
"#elif defined(PH_EXPECT_C_ACCEL) && (defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64))\n"
"typedef char PH_VERIFY_C_ACCEL_SELECTED[\n"
"    (sizeof(PH_EXPAND_STR(ExtractBits64)) == sizeof(\"_pext_u64\")) ? 1 : -1];\n"
"#endif\n\n"
"int main(int Argc, char **Argv) {\n"
"    FILE *KeysStream;\n"
"    FILE *OutStream;\n"
"    uint64_t Key;\n"
"    uint32_t IndexValue;\n"
"    size_t Count;\n\n"
"#if defined(PH_EXPECT_C_BASELINE)\n"
"    if (strcmp(PH_EXPAND_STR(ExtractBits64), \"ExtractBits64_C\") != 0) {\n"
"        return 9;\n"
"    }\n"
"#elif defined(PH_EXPECT_C_ACCEL) && (defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64))\n"
"    if (strcmp(PH_EXPAND_STR(ExtractBits64), \"ExtractBits64Sve2BitPerm\") != 0) {\n"
"        return 7;\n"
"    }\n"
"#elif defined(PH_EXPECT_C_ACCEL) && (defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64))\n"
"    if (strcmp(PH_EXPAND_STR(ExtractBits64), \"_pext_u64\") != 0) {\n"
"        return 8;\n"
"    }\n"
"#endif\n"
"    if (Argc < 3) {\n"
"        return 2;\n"
"    }\n"
"    KeysStream = fopen(Argv[1], \"rb\");\n"
"    if (!KeysStream) {\n"
"        return 3;\n"
"    }\n"
"    OutStream = fopen(Argv[2], \"wb\");\n"
"    if (!OutStream) {\n"
"        fclose(KeysStream);\n"
"        return 4;\n"
"    }\n"
"    for (Count = 0; Count < 1024u; Count++) {\n"
"        if (fread(&Key, sizeof(Key), 1u, KeysStream) != 1u) {\n"
"            fclose(OutStream);\n"
"            fclose(KeysStream);\n"
"            return 5;\n"
"        }\n"
"        IndexValue = (uint32_t)CompiledPerfectHash_${table_name}_Index((CPHKEY)Key);\n"
"        if (fwrite(&IndexValue, sizeof(IndexValue), 1u, OutStream) != 1u) {\n"
"            fclose(OutStream);\n"
"            fclose(KeysStream);\n"
"            return 6;\n"
"        }\n"
"    }\n"
"    fclose(OutStream);\n"
"    fclose(KeysStream);\n"
"    return 0;\n"
"}\n"
)

file(TO_CMAKE_PATH "${gen_dir}" gen_dir_cmake)
file(TO_CMAKE_PATH "${codegen_dir}" codegen_dir_cmake)

file(TO_CMAKE_PATH "${init_cache_file}" init_cache_cmake)

file(WRITE "${isa_src_dir}/CMakeLists.txt"
"cmake_minimum_required(VERSION 3.20)\n"
"project(PhDownsize64IsaTest LANGUAGES C CXX)\n"
"set(CMAKE_CXX_STANDARD 17)\n"
"set(CMAKE_CXX_STANDARD_REQUIRED ON)\n"
"include_directories(\"${codegen_dir_cmake}\" \"${gen_dir_cmake}\")\n\n"
"add_executable(probe_host_isa probe_host_isa.cpp)\n\n"
"set(BASE_FLAGS \"\")\n"
"set(ACCEL_FLAGS \"\")\n"
"set(ACCEL_ISA_NS \"\")\n"
"set(STANDALONE_PROBE_SRC \"\")\n"
"if(PH_TARGET_ARCH STREQUAL \"x86_64\")\n"
"    set(ACCEL_ISA_NS \"isa_bmi2\")\n"
"    if(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES \"Clang\")\n"
"        set(BASE_FLAGS \"-mno-bmi2\")\n"
"        set(ACCEL_FLAGS \"-mbmi2\")\n"
"    elseif(CMAKE_CXX_COMPILER_ID MATCHES \"GNU|Clang\")\n"
"        set(BASE_FLAGS \"-mno-bmi2\")\n"
"        set(ACCEL_FLAGS \"-mbmi2\")\n"
"    elseif(MSVC)\n"
"        foreach(_flag_var CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_DEBUG CMAKE_CXX_FLAGS_RELEASE CMAKE_CXX_FLAGS_RELWITHDEBINFO CMAKE_CXX_FLAGS_MINSIZEREL)\n"
"            if(DEFINED \${_flag_var})\n"
"                string(REGEX REPLACE \"(^|[ ])[/-]arch:AVX[^ ]*\" \"\" \${_flag_var} \"\${\${_flag_var}}\")\n"
"            endif()\n"
"        endforeach()\n"
"        if(DEFINED PH_TEST_CONFIG AND NOT PH_TEST_CONFIG STREQUAL \"\")\n"
"            string(TOUPPER \"\${PH_TEST_CONFIG}\" _ph_active_cfg_up)\n"
"            if(DEFINED CMAKE_CXX_FLAGS_\${_ph_active_cfg_up})\n"
"                string(REGEX REPLACE \"(^|[ ])[/-]arch:AVX[^ ]*\" \"\" CMAKE_CXX_FLAGS_\${_ph_active_cfg_up} \"\${CMAKE_CXX_FLAGS_\${_ph_active_cfg_up}}\")\n"
"            endif()\n"
"        endif()\n"
"        set(ACCEL_FLAGS \"/arch:AVX2\")\n"
"    endif()\n"
"    set(STANDALONE_PROBE_SRC \"#include <immintrin.h>\\n#if !(defined(__BMI2__) || (defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__)))\\n#error BMI2 macro not active\\n#endif\\nint main(void){return (int)_pext_u64(3ULL,1ULL);}\\n\")\n"
"elseif(PH_TARGET_ARCH STREQUAL \"arm64\" AND NOT APPLE)\n"
"    if(NOT MSVC AND CMAKE_CXX_COMPILER_ID MATCHES \"GNU|Clang\")\n"
"        set(ACCEL_ISA_NS \"isa_sve2_bitperm\")\n"
"        set(BASE_FLAGS \"-mcpu=generic;-march=armv8-a\")\n"
"        set(ACCEL_FLAGS \"-march=armv8-a+sve2-bitperm\")\n"
"        set(STANDALONE_PROBE_SRC \"#include <arm_sve.h>\\n#if !defined(__ARM_FEATURE_SVE2_BITPERM)\\n#error SVE2 BitPerm macro not active\\n#endif\\nint main(void){svuint64_t v=svdup_n_u64(1ULL);return (int)svlastb_u64(svptrue_pat_b64(SV_VL1),svbext_n_u64(v,1ULL));}\\n\")\n"
"    elseif(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL \"Clang\")\n"
"        set(ACCEL_ISA_NS \"isa_sve2_bitperm\")\n"
"        if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL \"MSVC\")\n"
"            set(BASE_FLAGS \"/clang:-mcpu=generic;/clang:-march=armv8-a\")\n"
"            set(ACCEL_FLAGS \"/clang:-march=armv8-a+sve2-bitperm\")\n"
"        else()\n"
"            set(BASE_FLAGS \"-mcpu=generic;-march=armv8-a\")\n"
"            set(ACCEL_FLAGS \"-march=armv8-a+sve2-bitperm\")\n"
"        endif()\n"
"        set(STANDALONE_PROBE_SRC \"#include <arm_sve.h>\\n#if !defined(__ARM_FEATURE_SVE2_BITPERM)\\n#error SVE2 BitPerm macro not active\\n#endif\\nint main(void){svuint64_t v=svdup_n_u64(1ULL);return (int)svlastb_u64(svptrue_pat_b64(SV_VL1),svbext_n_u64(v,1ULL));}\\n\")\n"
"    elseif(MSVC)\n"
"        set(ACCEL_ISA_NS \"isa_sve2_bitperm\")\n"
"        set(BASE_FLAGS \"/DPH_ENABLE_MSVC_ARM64_SVE2_BITPERM=0\")\n"
"        set(ACCEL_FLAGS \"/DPH_ENABLE_MSVC_ARM64_SVE2_BITPERM=1\")\n"
"        set(STANDALONE_PROBE_SRC \"#include <arm_sve.h>\\n#if !defined(PH_ENABLE_MSVC_ARM64_SVE2_BITPERM) || !((0 - PH_ENABLE_MSVC_ARM64_SVE2_BITPERM - 1) == 1 || (PH_ENABLE_MSVC_ARM64_SVE2_BITPERM + 0) != 0)\\n#error MSVC SVE2 BitPerm macro not active\\n#endif\\nint main(void){svuint64_t v=svdup_n_u64(1ULL);return (int)svlastb_u64(svptrue_pat_b64(SV_VL1),svbext_n_u64(v,1ULL));}\\n\")\n"
"    endif()\n"
"endif()\n\n"
"add_executable(cpp_parity_baseline parity_driver.cpp)\n"
"if(PH_TARGET_ARCH STREQUAL \"x86_64\" OR PH_TARGET_ARCH STREQUAL \"arm64\")\n"
"    target_compile_definitions(cpp_parity_baseline PRIVATE PH_REQUIRE_ISA_NS=isa_portable)\n"
"endif()\n"
"if(NOT BASE_FLAGS STREQUAL \"\")\n"
"    target_compile_options(cpp_parity_baseline PRIVATE \${BASE_FLAGS})\n"
"endif()\n\n"
"if(DEFINED PH_TEST_CONFIG AND NOT PH_TEST_CONFIG STREQUAL \"\")\n"
"    set(CMAKE_TRY_COMPILE_CONFIGURATION \"\${PH_TEST_CONFIG}\")\n"
"endif()\n\n"
"if(PH_TARGET_ARCH STREQUAL \"arm64\" AND NOT APPLE AND NOT BASE_FLAGS STREQUAL \"\")\n"
"    set(_neg_dir \"\${CMAKE_CURRENT_BINARY_DIR}/neg_base_probe\")\n"
"    file(MAKE_DIRECTORY \"\${_neg_dir}/src\")\n"
"    file(WRITE \"\${_neg_dir}/src/neg.cpp\" \"#include \\\"${table_name}_CppHeaderOnly.hpp\\\"\\nint main(){return (int)perfecthash::generated::${table_name}::isa_sve2_bitperm::index(0);}\\n\")\n"
"    file(WRITE \"\${_neg_dir}/src/CMakeLists.txt\"\n"
"        \"cmake_minimum_required(VERSION 3.20)\\n\"\n"
"        \"include(\\\"${init_cache_cmake}\\\")\\n\"\n"
"        \"project(PhNegBaseProbe LANGUAGES CXX)\\n\"\n"
"        \"set(CMAKE_CXX_STANDARD 17)\\n\"\n"
"        \"set(CMAKE_CXX_STANDARD_REQUIRED ON)\\n\"\n"
"        \"include_directories(\\\"${codegen_dir_cmake}\\\" \\\"${gen_dir_cmake}\\\")\\n\"\n"
"        \"add_library(neg_cxx OBJECT neg.cpp)\\n\"\n"
"        \"target_compile_options(neg_cxx PRIVATE \${BASE_FLAGS})\\n\"\n"
"    )\n"
"    cmake_policy(PUSH)\n"
"    if(POLICY CMP0137)\n"
"        cmake_policy(SET CMP0137 NEW)\n"
"    endif()\n"
"    try_compile(BASE_EXPOSES_SVE2_NS \"\${_neg_dir}/bld\" \"\${_neg_dir}/src\" PhNegBaseProbe neg_cxx)\n"
"    cmake_policy(POP)\n"
"    if(BASE_EXPOSES_SVE2_NS)\n"
"        message(FATAL_ERROR \"Baseline ARM64 C++ header build unexpectedly exposed isa_sve2_bitperm under BASE_FLAGS=\${BASE_FLAGS}\")\n"
"    endif()\n"
"endif()\n\n"
"if(NOT (WIN32 AND PH_TARGET_ARCH STREQUAL \"x86_64\"))\n"
"    add_executable(c_parity_baseline\n"
"        c_parity_driver.c\n"
"        \"${gen_dir_cmake}/${table_name}.c\"\n"
"        \"${gen_dir_cmake}/${table_name}_Keys.c\"\n"
"        \"${gen_dir_cmake}/${table_name}_TableValues.c\"\n"
"        \"${gen_dir_cmake}/${table_name}_TableData.c\"\n"
"        \"${gen_dir_cmake}/${table_name}_StdAfx.c\"\n"
"    )\n"
"    if(NOT BASE_FLAGS STREQUAL \"\")\n"
"        target_compile_definitions(c_parity_baseline PRIVATE PH_EXPECT_C_BASELINE=1)\n"
"        target_compile_options(c_parity_baseline PRIVATE \${BASE_FLAGS})\n"
"    endif()\n"
"endif()\n\n"
"set(BUILT_ACCEL_CXX 0)\n"
"set(BUILT_MIXED_ISA 0)\n"
"set(BUILT_ACCEL_C 0)\n"
"if(NOT ACCEL_FLAGS STREQUAL \"\" AND NOT STANDALONE_PROBE_SRC STREQUAL \"\")\n"
"    set(_probe_dir \"\${CMAKE_CURRENT_BINARY_DIR}/accel_probe\")\n"
"    file(MAKE_DIRECTORY \"\${_probe_dir}/src\")\n"
"    file(WRITE \"\${_probe_dir}/src/probe.c\" \"\${STANDALONE_PROBE_SRC}\")\n"
"    file(WRITE \"\${_probe_dir}/src/probe.cpp\" \"\${STANDALONE_PROBE_SRC}\")\n"
"    file(WRITE \"\${_probe_dir}/src/CMakeLists.txt\"\n"
"        \"cmake_minimum_required(VERSION 3.20)\\n\"\n"
"        \"include(\\\"${init_cache_cmake}\\\")\\n\"\n"
"        \"project(PhIsaAccelProbe LANGUAGES C CXX)\\n\"\n"
"        \"add_library(probe_c OBJECT probe.c)\\n\"\n"
"        \"target_compile_options(probe_c PRIVATE \${ACCEL_FLAGS})\\n\"\n"
"        \"add_library(probe_cxx OBJECT probe.cpp)\\n\"\n"
"        \"target_compile_options(probe_cxx PRIVATE \${ACCEL_FLAGS})\\n\"\n"
"    )\n"
"    cmake_policy(PUSH)\n"
"    if(POLICY CMP0137)\n"
"        cmake_policy(SET CMP0137 NEW)\n"
"    endif()\n"
"    try_compile(C_SUPPORTS_ACCEL_INTRINSIC \"\${_probe_dir}/bld_c\" \"\${_probe_dir}/src\" PhIsaAccelProbe probe_c)\n"
"    try_compile(CXX_SUPPORTS_ACCEL_INTRINSIC \"\${_probe_dir}/bld_cxx\" \"\${_probe_dir}/src\" PhIsaAccelProbe probe_cxx)\n"
"    cmake_policy(POP)\n"
"    if(CXX_SUPPORTS_ACCEL_INTRINSIC)\n"
"        set(BUILT_ACCEL_CXX 1)\n"
"        add_executable(cpp_parity_accel parity_driver.cpp)\n"
"        target_compile_definitions(cpp_parity_accel PRIVATE PH_REQUIRE_ISA_NS=\${ACCEL_ISA_NS})\n"
"        target_compile_options(cpp_parity_accel PRIVATE \${ACCEL_FLAGS})\n"
"        if(NOT MSVC AND CMAKE_CXX_COMPILER_ID MATCHES \"GNU|Clang\")\n"
"            set(BUILT_MIXED_ISA 1)\n"
"            add_executable(cpp_mixed_isa_o0 tu_accel.cpp tu_base.cpp)\n"
"            target_compile_definitions(cpp_mixed_isa_o0 PRIVATE PH_ACCEL_ISA_NS=\${ACCEL_ISA_NS})\n"
"            target_compile_options(cpp_mixed_isa_o0 PRIVATE -O0 -U_FORTIFY_SOURCE -save-temps=obj)\n"
"            set_source_files_properties(tu_accel.cpp PROPERTIES COMPILE_OPTIONS \"\${ACCEL_FLAGS}\")\n"
"            if(NOT BASE_FLAGS STREQUAL \"\")\n"
"                set_source_files_properties(tu_base.cpp PROPERTIES COMPILE_OPTIONS \"\${BASE_FLAGS}\")\n"
"            endif()\n"
"        endif()\n"
"    endif()\n"
"    if(C_SUPPORTS_ACCEL_INTRINSIC)\n"
"        set(BUILT_ACCEL_C 1)\n"
"        add_executable(c_parity_accel\n"
"            c_parity_driver.c\n"
"            \"${gen_dir_cmake}/${table_name}.c\"\n"
"            \"${gen_dir_cmake}/${table_name}_Keys.c\"\n"
"            \"${gen_dir_cmake}/${table_name}_TableValues.c\"\n"
"            \"${gen_dir_cmake}/${table_name}_TableData.c\"\n"
"            \"${gen_dir_cmake}/${table_name}_StdAfx.c\"\n"
"        )\n"
"        target_compile_definitions(c_parity_accel PRIVATE PH_EXPECT_C_ACCEL=1)\n"
"        target_compile_options(c_parity_accel PRIVATE \${ACCEL_FLAGS})\n"
"    endif()\n"
"endif()\n"
"set(USED_MSVC_AVX2 0)\n"
"if(ACCEL_FLAGS STREQUAL \"/arch:AVX2\")\n"
"    set(USED_MSVC_AVX2 1)\n"
"endif()\n"
"file(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/built_accel_cxx.txt\" \"\${BUILT_ACCEL_CXX}\")\n"
"file(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/built_mixed_isa.txt\" \"\${BUILT_MIXED_ISA}\")\n"
"file(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/built_accel_c.txt\" \"\${BUILT_ACCEL_C}\")\n"
"file(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/used_msvc_avx2.txt\" \"\${USED_MSVC_AVX2}\")\n"
"string(CONCAT _isa_paths_content\n"
"    \"set(_PH_TARGET_EXE_probe_host_isa [=====[$<TARGET_FILE:probe_host_isa>]=====])\\n\"\n"
"    \"set(_PH_TARGET_EXE_cpp_parity_baseline [=====[$<TARGET_FILE:cpp_parity_baseline>]=====])\\n\"\n"
")\n"
"if(TARGET cpp_parity_accel)\n"
"    string(APPEND _isa_paths_content \"set(_PH_TARGET_EXE_cpp_parity_accel [=====[$<TARGET_FILE:cpp_parity_accel>]=====])\\n\")\n"
"endif()\n"
"if(TARGET cpp_mixed_isa_o0)\n"
"    string(APPEND _isa_paths_content \"set(_PH_TARGET_EXE_cpp_mixed_isa_o0 [=====[$<TARGET_FILE:cpp_mixed_isa_o0>]=====])\\n\")\n"
"endif()\n"
"if(TARGET c_parity_baseline)\n"
"    string(APPEND _isa_paths_content \"set(_PH_TARGET_EXE_c_parity_baseline [=====[$<TARGET_FILE:c_parity_baseline>]=====])\\n\")\n"
"endif()\n"
"if(TARGET c_parity_accel)\n"
"    string(APPEND _isa_paths_content \"set(_PH_TARGET_EXE_c_parity_accel [=====[$<TARGET_FILE:c_parity_accel>]=====])\\n\")\n"
"endif()\n"
"file(GENERATE OUTPUT \"\${CMAKE_CURRENT_BINARY_DIR}/target_paths_$<CONFIG>.cmake\" CONTENT \"\${_isa_paths_content}\")\n"
)

execute_process(
  COMMAND "${CMAKE_COMMAND}" -S "${isa_src_dir}" -B "${isa_bld_dir}"
          "-DPH_TARGET_ARCH=${TEST_TARGET_ARCH}"
          "-DPH_TEST_CONFIG=${TEST_BUILD_CONFIG}" ${sub_cmake_args}
  RESULT_VARIABLE isa_cfg_res
  OUTPUT_VARIABLE isa_cfg_out
  ERROR_VARIABLE isa_cfg_err
)
if(NOT isa_cfg_res EQUAL 0)
  message(STATUS "stdout: ${isa_cfg_out}")
  message(STATUS "stderr: ${isa_cfg_err}")
  message(FATAL_ERROR "ISA parity subproject configure failed (exit ${isa_cfg_res})")
endif()

set(isa_bld_cmd "${CMAKE_COMMAND}" --build "${isa_bld_dir}")
if(DEFINED TEST_BUILD_CONFIG AND NOT TEST_BUILD_CONFIG STREQUAL "")
  list(APPEND isa_bld_cmd --config "${TEST_BUILD_CONFIG}")
endif()
execute_process(
  COMMAND ${isa_bld_cmd}
  RESULT_VARIABLE isa_bld_res
  OUTPUT_VARIABLE isa_bld_out
  ERROR_VARIABLE isa_bld_err
)
if(NOT isa_bld_res EQUAL 0)
  message(STATUS "stdout: ${isa_bld_out}")
  message(STATUS "stderr: ${isa_bld_err}")
  message(FATAL_ERROR "ISA parity subproject build failed (exit ${isa_bld_res})")
endif()
if(EXISTS "${isa_bld_dir}/target_paths_${TEST_BUILD_CONFIG}.cmake")
  include("${isa_bld_dir}/target_paths_${TEST_BUILD_CONFIG}.cmake")
elseif(EXISTS "${isa_bld_dir}/target_paths_.cmake")
  include("${isa_bld_dir}/target_paths_.cmake")
endif()

file(READ "${isa_bld_dir}/built_accel_cxx.txt" built_accel_cxx)
string(STRIP "${built_accel_cxx}" built_accel_cxx)
file(READ "${isa_bld_dir}/built_mixed_isa.txt" built_mixed_isa)
string(STRIP "${built_mixed_isa}" built_mixed_isa)
file(READ "${isa_bld_dir}/built_accel_c.txt" built_accel_c)
string(STRIP "${built_accel_c}" built_accel_c)
file(READ "${isa_bld_dir}/used_msvc_avx2.txt" used_msvc_avx2)
string(STRIP "${used_msvc_avx2}" used_msvc_avx2)

if(TEST_REQUIRE_ACCEL_BUILD)
  if(NOT built_accel_cxx STREQUAL "1" OR NOT built_accel_c STREQUAL "1")
    message(FATAL_ERROR
      "TEST_REQUIRE_ACCEL_BUILD=1 requires both accelerated C++ and C parity "
      "targets to compile (built_accel_cxx=${built_accel_cxx}, "
      "built_accel_c=${built_accel_c})"
    )
  endif()
endif()

if(built_mixed_isa STREQUAL "1")
  set(odr_check_py "${TEST_OUTPUT}/verify_odr_preproc.py")
  file(WRITE "${odr_check_py}"
"import re\n"
"import sys\n"
"from pathlib import Path\n\n"
"bld = Path(sys.argv[1])\n"
"acc_ii = sorted(bld.rglob('*tu_accel*.ii'))\n"
"bas_ii = sorted(bld.rglob('*tu_base*.ii'))\n"
"if not acc_ii or not bas_ii:\n"
"    sys.stderr.write(f'Missing preprocessed .ii files under {bld}\\n')\n"
"    sys.exit(2)\n\n"
"def clean_pp(path: Path) -> str:\n"
"    lines = [\n"
"        ln for ln in path.read_text(encoding='utf-8', errors='replace').splitlines()\n"
"        if not ln.lstrip().startswith('#')\n"
"    ]\n"
"    return ' '.join(' '.join(lines).split())\n\n"
"def extract_balanced_block(src: str, start_pos: int) -> str:\n"
"    brace_open = src.find('{', start_pos)\n"
"    if brace_open < 0:\n"
"        raise RuntimeError('Opening brace not found')\n"
"    depth = 0\n"
"    for idx in range(brace_open, len(src)):\n"
"        ch = src[idx]\n"
"        if ch == '{':\n"
"            depth += 1\n"
"        elif ch == '}':\n"
"            depth -= 1\n"
"            if depth == 0:\n"
"                return src[start_pos:idx + 1]\n"
"    raise RuntimeError('Unbalanced braces in preprocessed output')\n\n"
"def extract_shared_api(src: str) -> str:\n"
"    m_ext = re.search(r'constexpr\\s+[\\w:]+\\s+extract_bits64\\s*\\(', src)\n"
"    m_isa = re.search(r'namespace\\s+isa_portable\\s*\\{', src)\n"
"    m_wrp = re.search(r'inline\\s+[\\w:]+\\s+ph_shared_wrapper_index\\s*\\(', src)\n"
"    if not m_ext or not m_isa or not m_wrp:\n"
"        raise RuntimeError('Expected generated C++ symbols missing from preprocessed TU')\n"
"    isa_block = extract_balanced_block(src, m_isa.start())\n"
"    isa_end = m_isa.start() + len(isa_block)\n"
"    wrp_block = extract_balanced_block(src, m_wrp.start())\n"
"    return src[m_ext.start():isa_end] + ' || ' + wrp_block\n\n"
"acc_api = extract_shared_api(clean_pp(acc_ii[0]))\n"
"bas_api = extract_shared_api(clean_pp(bas_ii[0]))\n"
"if acc_api != bas_api:\n"
"    sys.stderr.write('ODR mismatch: preprocessed public index()/portable definitions differ between accelerated and baseline TUs\\n')\n"
"    sys.exit(3)\n"
"for forbidden in ('_pext_u64', '__builtin_ia32_pext', 'svbext'):\n"
"    if forbidden in acc_api:\n"
"        sys.stderr.write(f'Forbidden ISA intrinsic {forbidden} found in portable public C++ definitions\\n')\n"
"        sys.exit(4)\n"
  )
  execute_process(
    COMMAND "${TEST_PYTHON}" "${odr_check_py}" "${isa_bld_dir}"
    RESULT_VARIABLE odr_res
    OUTPUT_VARIABLE odr_out
    ERROR_VARIABLE odr_err
  )
  if(NOT odr_res EQUAL 0)
    message(STATUS "stdout: ${odr_out}")
    message(STATUS "stderr: ${odr_err}")
    message(FATAL_ERROR "Preprocessed mixed-ISA ODR equivalence check failed (exit ${odr_res})")
  endif()
endif()

find_built_exe(probe_isa_exe "${isa_bld_dir}" "probe_host_isa")
execute_process(
  COMMAND ${emu_cmd} "${probe_isa_exe}"
  RESULT_VARIABLE probe_res
  OUTPUT_VARIABLE probe_out
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT probe_res EQUAL 0)
  message(FATAL_ERROR "probe_host_isa failed (exit ${probe_res})")
endif()

set(runtime_has_bmi2 FALSE)
set(runtime_has_avx2 FALSE)
set(runtime_has_sve2_bitperm FALSE)
if(probe_out MATCHES "bmi2=1")
  set(runtime_has_bmi2 TRUE)
endif()
if(probe_out MATCHES "avx2=1")
  set(runtime_has_avx2 TRUE)
endif()
if(probe_out MATCHES "sve2_bitperm=1")
  set(runtime_has_sve2_bitperm TRUE)
endif()

find_built_exe(cpp_hdr_exe "${c_build_dir}" "CppHeaderOnlyTest_${table_name}")
execute_process(
  COMMAND ${emu_cmd} "${cpp_hdr_exe}"
  RESULT_VARIABLE run_res
  OUTPUT_VARIABLE run_out
  ERROR_VARIABLE run_err
)
if(NOT run_res EQUAL 0)
  message(STATUS "stdout: ${run_out}")
  message(STATUS "stderr: ${run_err}")
  message(FATAL_ERROR "Generated C++ header-only test failed (exit ${run_res})")
endif()

set(can_run_c_test TRUE)
if(TEST_TARGET_SYSTEM_NAME STREQUAL "Windows" AND
   TEST_TARGET_ARCH STREQUAL "x86_64" AND
   NOT runtime_has_bmi2)
  set(can_run_c_test FALSE)
endif()
if(can_run_c_test)
  find_built_exe(c_test_exe "${c_build_dir}" "Test_${table_name}")
  execute_process(
    COMMAND ${emu_cmd} "${c_test_exe}"
    RESULT_VARIABLE run_res
    OUTPUT_VARIABLE run_out
    ERROR_VARIABLE run_err
  )
  if(NOT run_res EQUAL 0)
    message(STATUS "stdout: ${run_out}")
    message(STATUS "stderr: ${run_err}")
    message(FATAL_ERROR "Generated C test failed (exit ${run_res})")
  endif()
  find_built_exe(c_bench_exe "${c_build_dir}" "BenchmarkIndex_${table_name}")
  execute_process(
    COMMAND ${emu_cmd} "${c_bench_exe}"
    RESULT_VARIABLE bench_res
    OUTPUT_VARIABLE bench_out
    ERROR_VARIABLE bench_err
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(NOT bench_res MATCHES "^-?[0-9]+$")
    message(STATUS "stdout: ${bench_out}")
    message(STATUS "stderr: ${bench_err}")
    message(FATAL_ERROR "Generated C BenchmarkIndex crashed or failed to execute (${bench_res})")
  endif()
  if(TEST_TARGET_SYSTEM_NAME STREQUAL "Windows")
    if(bench_res EQUAL -1 OR bench_res STREQUAL "4294967295")
      message(FATAL_ERROR "Generated Windows BenchmarkIndex worker returned failure sentinel (${bench_res})")
    endif()
  else()
    if(NOT bench_out MATCHES "^-?[0-9]+$" OR bench_out STREQUAL "-1")
      message(STATUS "stdout: ${bench_out}")
      message(STATUS "stderr: ${bench_err}")
      message(FATAL_ERROR "Generated POSIX BenchmarkIndex reported invalid cycle count (${bench_out}, exit ${bench_res})")
    endif()
  endif()
endif()

find_built_exe(base_parity_exe "${isa_bld_dir}" "cpp_parity_baseline")
set(base_idx_bin "${TEST_OUTPUT}/baseline_indices.bin")
execute_process(
  COMMAND ${emu_cmd} "${base_parity_exe}" "${base_idx_bin}"
  RESULT_VARIABLE base_run_res
)
if(NOT base_run_res EQUAL 0)
  message(FATAL_ERROR "cpp_parity_baseline failed per-key downsize/index check (exit ${base_run_res})")
endif()

if(NOT (TEST_TARGET_SYSTEM_NAME STREQUAL "Windows" AND TEST_TARGET_ARCH STREQUAL "x86_64"))
  find_built_exe(c_base_exe "${isa_bld_dir}" "c_parity_baseline")
  set(c_base_idx_bin "${TEST_OUTPUT}/c_base_indices.bin")
  execute_process(
    COMMAND ${emu_cmd} "${c_base_exe}" "${keys_file}" "${c_base_idx_bin}"
    RESULT_VARIABLE c_base_res
    OUTPUT_VARIABLE c_base_out
    ERROR_VARIABLE c_base_err
  )
  if(NOT c_base_res EQUAL 0)
    message(STATUS "stdout: ${c_base_out}")
    message(STATUS "stderr: ${c_base_err}")
    message(FATAL_ERROR "c_parity_baseline failed baseline C header lookup check (exit ${c_base_res})")
  endif()
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E compare_files "${base_idx_bin}" "${c_base_idx_bin}"
    RESULT_VARIABLE c_base_cmp_res
  )
  if(NOT c_base_cmp_res EQUAL 0)
    message(FATAL_ERROR "Per-key index mismatch between portable C++ baseline and baseline C header build")
  endif()
endif()

set(hw_supports_accel FALSE)
if(TEST_TARGET_ARCH STREQUAL "x86_64" AND runtime_has_bmi2)
  if(used_msvc_avx2 STREQUAL "1")
    if(runtime_has_avx2)
      set(hw_supports_accel TRUE)
    endif()
  else()
    set(hw_supports_accel TRUE)
  endif()
elseif(TEST_TARGET_ARCH STREQUAL "arm64" AND runtime_has_sve2_bitperm)
  set(hw_supports_accel TRUE)
endif()

if(hw_supports_accel AND built_accel_cxx STREQUAL "1")
  find_built_exe(accel_parity_exe "${isa_bld_dir}" "cpp_parity_accel")
  set(accel_idx_bin "${TEST_OUTPUT}/accel_indices.bin")
  execute_process(
    COMMAND ${emu_cmd} "${accel_parity_exe}" "${accel_idx_bin}"
    RESULT_VARIABLE accel_run_res
  )
  if(NOT accel_run_res EQUAL 0)
    message(FATAL_ERROR "cpp_parity_accel failed per-key downsize/index check (exit ${accel_run_res})")
  endif()

  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E compare_files "${base_idx_bin}" "${accel_idx_bin}"
    RESULT_VARIABLE cmp_res
  )
  if(NOT cmp_res EQUAL 0)
    message(FATAL_ERROR "Per-key index mismatch between baseline and accelerated C++ header builds")
  endif()

  if(built_mixed_isa STREQUAL "1")
    find_built_exe(mixed_exe "${isa_bld_dir}" "cpp_mixed_isa_o0")
    execute_process(
      COMMAND ${emu_cmd} "${mixed_exe}" "1"
      RESULT_VARIABLE mixed_res
    )
    if(NOT mixed_res EQUAL 0)
      message(FATAL_ERROR "cpp_mixed_isa_o0 failed mixed-ISA shared-wrapper/parity check (exit ${mixed_res})")
    endif()
  endif()
endif()

if(hw_supports_accel AND built_accel_c STREQUAL "1")
  find_built_exe(c_accel_exe "${isa_bld_dir}" "c_parity_accel")
  set(c_accel_idx_bin "${TEST_OUTPUT}/c_accel_indices.bin")
  execute_process(
    COMMAND ${emu_cmd} "${c_accel_exe}" "${keys_file}" "${c_accel_idx_bin}"
    RESULT_VARIABLE c_accel_res
    OUTPUT_VARIABLE c_accel_out
    ERROR_VARIABLE c_accel_err
  )
  if(NOT c_accel_res EQUAL 0)
    message(STATUS "stdout: ${c_accel_out}")
    message(STATUS "stderr: ${c_accel_err}")
    message(FATAL_ERROR "c_parity_accel failed accelerated C header lookup check (exit ${c_accel_res})")
  endif()

  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E compare_files "${base_idx_bin}" "${c_accel_idx_bin}"
    RESULT_VARIABLE c_cmp_res
  )
  if(NOT c_cmp_res EQUAL 0)
    message(FATAL_ERROR "Per-key index mismatch between portable C++ baseline and accelerated C header build")
  endif()
endif()
