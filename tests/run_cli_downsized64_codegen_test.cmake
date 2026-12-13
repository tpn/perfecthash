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

file(WRITE "${isa_src_dir}/cph_worker_pin_test.c"
"#include \"${table_name}_Support.h\"\n"
"#include <stdio.h>\n"
"#include <stdlib.h>\n\n"
"#if defined(_WIN32) && defined(_M_ARM64)\n"
"typedef LONG (__stdcall *PCPH_NT_QUERY_INFORMATION_THREAD)(\n"
"    PVOID ThreadHandle,\n"
"    ULONG ThreadInformationClass,\n"
"    PVOID ThreadInformation,\n"
"    ULONG ThreadInformationLength,\n"
"    PULONG ReturnLength\n"
"    );\n\n"
"static USHORT CphObservedGroup = 0xFFFFu;\n"
"static BYTE CphObservedLogicalProcessor = 0xFFu;\n"
"static uintptr_t CphObservedMask = 0u;\n"
"static ULONG CphObservedQosControlMask = 0u;\n"
"static ULONG CphObservedQosStateMask = 0u;\n"
"static ULONG CphObservedQosStatus = 0xC0000002u;\n"
"static ULONG CphObservedQosRetLen = 0u;\n"
"static BOOL CphObservedQosKnown = 0;\n"
"static BOOL CphObservedValid = 0;\n\n"
"static ULONG CPHCALLTYPE CphRecordWorkerPlacement(ULONG Seconds)\n"
"{\n"
"    const PVOID CurThread = (PVOID)(intptr_t)-2;\n"
"    PVOID K32 = GetModuleHandleA(\"kernel32.dll\");\n"
"    PVOID Ntdll = GetModuleHandleA(\"ntdll.dll\");\n"
"    PCPH_GET_THREAD_GROUP_AFFINITY GetGaFn = 0;\n"
"    PCPH_GET_CURRENT_PROCESSOR_NUMBER_EX GetProcExFn = 0;\n"
"    PCPH_NT_QUERY_INFORMATION_THREAD NtQueryThreadFn = 0;\n"
"    CPH_GROUP_AFFINITY Ga = { 0 };\n"
"    CPH_PROCESSOR_NUMBER Pn = { 0 };\n"
"    CPH_POWER_THROTTLING_STATE Qos = { 1u, 0u, 0u };\n"
"    ULONG QosRetLen = 0u;\n"
"    (void)Seconds;\n"
"    if (!K32) {\n"
"        K32 = GetModuleHandleA(\"KernelBase.dll\");\n"
"    }\n"
"    if (!K32) {\n"
"        return (ULONG)-1;\n"
"    }\n"
"#ifdef _MSC_VER\n"
"#pragma warning(push)\n"
"#pragma warning(disable: 4191)\n"
"#endif\n"
"    GetGaFn = (PCPH_GET_THREAD_GROUP_AFFINITY)GetProcAddress(\n"
"        K32, \"GetThreadGroupAffinity\");\n"
"    GetProcExFn = (PCPH_GET_CURRENT_PROCESSOR_NUMBER_EX)GetProcAddress(\n"
"        K32, \"GetCurrentProcessorNumberEx\");\n"
"    if (Ntdll) {\n"
"        NtQueryThreadFn = (PCPH_NT_QUERY_INFORMATION_THREAD)GetProcAddress(\n"
"            Ntdll, \"NtQueryInformationThread\");\n"
"    }\n"
"#ifdef _MSC_VER\n"
"#pragma warning(pop)\n"
"#endif\n"
"    if (!GetGaFn || !GetProcExFn || !GetGaFn(CurThread, &Ga)) {\n"
"        return (ULONG)-1;\n"
"    }\n"
"    if (Ga.Mask == 0u || (Ga.Mask & (Ga.Mask - 1u)) != 0u) {\n"
"        return (ULONG)-1;\n"
"    }\n"
"    GetProcExFn(&Pn);\n"
"    if (Pn.Group != Ga.Group || Pn.Number >= 64u ||\n"
"        (((uintptr_t)1 << Pn.Number) != Ga.Mask)) {\n"
"        return (ULONG)-1;\n"
"    }\n"
"    /* ThreadPowerThrottlingState (49) */\n"
"    if (NtQueryThreadFn) {\n"
"        LONG NtRc = NtQueryThreadFn(\n"
"            CurThread, 49u, &Qos, (ULONG)sizeof(Qos), &QosRetLen);\n"
"        CphObservedQosStatus = (ULONG)NtRc;\n"
"        CphObservedQosRetLen = QosRetLen;\n"
"        if (NtRc == 0 && QosRetLen == (ULONG)sizeof(Qos)) {\n"
"            CphObservedQosControlMask = Qos.ControlMask;\n"
"            CphObservedQosStateMask = Qos.StateMask;\n"
"            CphObservedQosKnown = 1;\n"
"        }\n"
"    }\n"
"    CphObservedGroup = Pn.Group;\n"
"    CphObservedLogicalProcessor = Pn.Number;\n"
"    CphObservedMask = Ga.Mask;\n"
"    CphObservedValid = 1;\n"
"    return 77u;\n"
"}\n\n"
"int main(int Argc, char **Argv)\n"
"{\n"
"    const PVOID CurThread = (PVOID)(intptr_t)-2;\n"
"    PVOID K32 = GetModuleHandleA(\"kernel32.dll\");\n"
"    PCPH_GET_THREAD_GROUP_AFFINITY GetGaFn = 0;\n"
"    PCPH_SET_THREAD_GROUP_AFFINITY SetGaFn = 0;\n"
"    CPH_GROUP_AFFINITY InitGa = { 0 };\n"
"    CPH_GROUP_AFFINITY CallerPin = { 0 };\n"
"    CPH_GROUP_AFFINITY CallerAfter = { 0 };\n"
"    BOOL HasInitGa = 0;\n"
"    BOOL PinnedCaller = 0;\n"
"    FILE *ReportStream = 0;\n"
"    ULONG Rc;\n"
"    if (!K32) {\n"
"        K32 = GetModuleHandleA(\"KernelBase.dll\");\n"
"    }\n"
"    if (K32) {\n"
"#ifdef _MSC_VER\n"
"#pragma warning(push)\n"
"#pragma warning(disable: 4191)\n"
"#endif\n"
"        GetGaFn = (PCPH_GET_THREAD_GROUP_AFFINITY)GetProcAddress(\n"
"            K32, \"GetThreadGroupAffinity\");\n"
"        SetGaFn = (PCPH_SET_THREAD_GROUP_AFFINITY)GetProcAddress(\n"
"            K32, \"SetThreadGroupAffinity\");\n"
"#ifdef _MSC_VER\n"
"#pragma warning(pop)\n"
"#endif\n"
"    }\n"
"    if (GetGaFn && GetGaFn(CurThread, &InitGa) && InitGa.Mask != 0u) {\n"
"        HasInitGa = 1;\n"
"    }\n"
"    if (Argc >= 3 && Argv[1][0] != '-' && SetGaFn && GetGaFn && HasInitGa) {\n"
"        unsigned ReqGroup = (unsigned)strtoul(Argv[1], NULL, 10);\n"
"        unsigned ReqLp = (unsigned)strtoul(Argv[2], NULL, 10);\n"
"        if (ReqLp >= 64u) {\n"
"            return 3;\n"
"        }\n"
"        if (InitGa.Group == (USHORT)ReqGroup) {\n"
"            CallerPin.Group = (USHORT)ReqGroup;\n"
"            CallerPin.Mask = (uintptr_t)1 << ReqLp;\n"
"            if (!SetGaFn(CurThread, &CallerPin, 0)) {\n"
"                return 4;\n"
"            }\n"
"            PinnedCaller = 1;\n"
"        }\n"
"    }\n"
"    Rc = CphRunCycleBenchmark(CphRecordWorkerPlacement, 0u);\n"
"    if (Rc == (ULONG)-1 || Rc != 77u || !CphObservedValid) {\n"
"        return 2;\n"
"    }\n"
"    if (PinnedCaller) {\n"
"        if (!GetGaFn(CurThread, &CallerAfter) ||\n"
"            CallerAfter.Group != CallerPin.Group ||\n"
"            CallerAfter.Mask != CallerPin.Mask) {\n"
"            return 5;\n"
"        }\n"
"    }\n"
"    if (Argc >= 4 && Argv[3] && Argv[3][0] != '\\0') {\n"
"        ReportStream = fopen(Argv[3], \"wb\");\n"
"        if (!ReportStream) {\n"
"            return 6;\n"
"        }\n"
"        fprintf(ReportStream,\n"
"                \"init_group=%u group=%u lp=%u mask=0x%llx qos_known=%u qos_status=0x%08lx qos_retlen=%lu qos_ctrl=%lu qos_state=%lu\\n\",\n"
"                HasInitGa ? (unsigned)InitGa.Group : 0u,\n"
"                (unsigned)CphObservedGroup,\n"
"                (unsigned)CphObservedLogicalProcessor,\n"
"                (unsigned long long)CphObservedMask,\n"
"                CphObservedQosKnown ? 1u : 0u,\n"
"                (unsigned long)CphObservedQosStatus,\n"
"                (unsigned long)CphObservedQosRetLen,\n"
"                (unsigned long)CphObservedQosControlMask,\n"
"                (unsigned long)CphObservedQosStateMask);\n"
"        fclose(ReportStream);\n"
"    }\n"
"    printf(\"init_group=%u group=%u lp=%u mask=0x%llx qos_known=%u qos_status=0x%08lx qos_retlen=%lu qos_ctrl=%lu qos_state=%lu\\n\",\n"
"           HasInitGa ? (unsigned)InitGa.Group : 0u,\n"
"           (unsigned)CphObservedGroup,\n"
"           (unsigned)CphObservedLogicalProcessor,\n"
"           (unsigned long long)CphObservedMask,\n"
"           CphObservedQosKnown ? 1u : 0u,\n"
"           (unsigned long)CphObservedQosStatus,\n"
"           (unsigned long)CphObservedQosRetLen,\n"
"           (unsigned long)CphObservedQosControlMask,\n"
"           (unsigned long)CphObservedQosStateMask);\n"
"    return 0;\n"
"}\n"
"#else\n"
"int main(void) { return 0; }\n"
"#endif\n"
)

file(WRITE "${isa_src_dir}/win_bench_launcher.c"
"#ifdef _WIN32\n"
"#include <Windows.h>\n"
"#include <shellapi.h>\n"
"#include <stdio.h>\n"
"#include <string.h>\n"
"#include <wchar.h>\n\n"
"int\n"
"main(\n"
"    void\n"
"    )\n"
"{\n"
"    int WideArgc = 0;\n"
"    LPWSTR *WideArgv;\n"
"    SIZE_T PathLen;\n"
"    WCHAR *CmdLine;\n"
"    STARTUPINFOW StartupInfo;\n"
"    PROCESS_INFORMATION ProcessInfo;\n"
"    BOOL Created;\n"
"    DWORD WaitResult;\n"
"    DWORD ExitCode = 0xFFFFFFFFu;\n"
"    DWORD LastError;\n\n"
"    WideArgv = CommandLineToArgvW(GetCommandLineW(), &WideArgc);\n"
"    if (!WideArgv || WideArgc < 2 || !WideArgv[1] || WideArgv[1][0] == L'\\0') {\n"
"        if (WideArgv) {\n"
"            LocalFree(WideArgv);\n"
"        }\n"
"        return 2;\n"
"    }\n"
"    PathLen = wcslen(WideArgv[1]);\n"
"    CmdLine = (WCHAR *)HeapAlloc(\n"
"        GetProcessHeap(), 0u, (PathLen + 3u) * sizeof(WCHAR));\n"
"    if (!CmdLine) {\n"
"        LocalFree(WideArgv);\n"
"        return 2;\n"
"    }\n"
"    CmdLine[0] = L'\"';\n"
"    memcpy(CmdLine + 1, WideArgv[1], PathLen * sizeof(WCHAR));\n"
"    CmdLine[PathLen + 1] = L'\"';\n"
"    CmdLine[PathLen + 2] = L'\\0';\n"
"    ZeroMemory(&StartupInfo, sizeof(StartupInfo));\n"
"    StartupInfo.cb = (DWORD)sizeof(StartupInfo);\n"
"    ZeroMemory(&ProcessInfo, sizeof(ProcessInfo));\n"
"    Created = CreateProcessW(\n"
"        WideArgv[1],\n"
"        CmdLine,\n"
"        NULL,\n"
"        NULL,\n"
"        FALSE,\n"
"        0u,\n"
"        NULL,\n"
"        NULL,\n"
"        &StartupInfo,\n"
"        &ProcessInfo);\n"
"    LastError = GetLastError();\n"
"    HeapFree(GetProcessHeap(), 0u, CmdLine);\n"
"    LocalFree(WideArgv);\n"
"    if (!Created) {\n"
"        fprintf(stderr, \"CreateProcessW failed (%lu)\\n\", (unsigned long)LastError);\n"
"        return 3;\n"
"    }\n"
"    WaitResult = WaitForSingleObject(ProcessInfo.hProcess, 120000u);\n"
"    if (WaitResult != WAIT_OBJECT_0) {\n"
"        TerminateProcess(ProcessInfo.hProcess, 95u);\n"
"        WaitForSingleObject(ProcessInfo.hProcess, 5000u);\n"
"        CloseHandle(ProcessInfo.hThread);\n"
"        CloseHandle(ProcessInfo.hProcess);\n"
"        fprintf(stderr, \"WaitForSingleObject failed (%lu)\\n\", (unsigned long)WaitResult);\n"
"        return 4;\n"
"    }\n"
"    if (!GetExitCodeProcess(ProcessInfo.hProcess, &ExitCode)) {\n"
"        LastError = GetLastError();\n"
"        CloseHandle(ProcessInfo.hThread);\n"
"        CloseHandle(ProcessInfo.hProcess);\n"
"        fprintf(stderr, \"GetExitCodeProcess failed (%lu)\\n\", (unsigned long)LastError);\n"
"        return 5;\n"
"    }\n"
"    CloseHandle(ProcessInfo.hThread);\n"
"    CloseHandle(ProcessInfo.hProcess);\n"
"    if (ExitCode == 0xFFFFFFFFu ||\n"
"        (ExitCode & 0xC0000000u) == 0xC0000000u ||\n"
"        (ExitCode & 0xF0000000u) == 0x80000000u) {\n"
"        fprintf(stderr, \"BenchmarkIndex failed with status 0x%08lx\\n\", (unsigned long)ExitCode);\n"
"        return 1;\n"
"    }\n"
"    printf(\"%lu\\n\", (unsigned long)ExitCode);\n"
"    return 0;\n"
"}\n"
"#else\n"
"int main(void) { return 0; }\n"
"#endif\n"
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
"add_executable(probe_host_isa probe_host_isa.cpp)\n"
"if(WIN32)\n"
"    add_executable(win_bench_launcher win_bench_launcher.c)\n"
"    target_link_libraries(win_bench_launcher PRIVATE shell32)\n"
"endif()\n"
"if(WIN32 AND PH_TARGET_ARCH STREQUAL \"arm64\")\n"
"    add_executable(cph_worker_pin_test cph_worker_pin_test.c)\n"
"endif()\n\n"
"set(ACCEL_ISA_NS \"\")\n"
"if(PH_TARGET_ARCH STREQUAL \"x86_64\")\n"
"    set(ACCEL_ISA_NS \"isa_bmi2\")\n"
"elseif(PH_TARGET_ARCH STREQUAL \"arm64\" AND NOT APPLE)\n"
"    set(ACCEL_ISA_NS \"isa_sve2_bitperm\")\n"
"endif()\n\n"
"macro(_ph_select_lang_isa_flags _lang _cid _fe _out_base _out_accel _out_probe _out_msvc_avx2)\n"
"    set(\${_out_base} \"\")\n"
"    set(\${_out_accel} \"\")\n"
"    set(\${_out_probe} \"\")\n"
"    set(\${_out_msvc_avx2} 0)\n"
"    if(PH_TARGET_ARCH STREQUAL \"x86_64\")\n"
"        if(\"\${_cid}\" MATCHES \"GNU|Clang\")\n"
"            set(\${_out_base} \"-mno-bmi2\")\n"
"            set(\${_out_accel} \"-mbmi2\")\n"
"            set(\${_out_probe} \"#include <immintrin.h>\\n#if !defined(__BMI2__)\\n#error BMI2 macro not active\\n#endif\\nint main(void){return (int)_pext_u64(3ULL,1ULL);}\\n\")\n"
"        elseif(\"\${_cid}\" STREQUAL \"MSVC\")\n"
"            foreach(_flag_var CMAKE_\${_lang}_FLAGS CMAKE_\${_lang}_FLAGS_DEBUG CMAKE_\${_lang}_FLAGS_RELEASE CMAKE_\${_lang}_FLAGS_RELWITHDEBINFO CMAKE_\${_lang}_FLAGS_MINSIZEREL)\n"
"                if(DEFINED \${_flag_var})\n"
"                    string(REGEX REPLACE \"(^|[ ])[/-]arch:AVX[^ ]*\" \"\" \${_flag_var} \"\${\${_flag_var}}\")\n"
"                endif()\n"
"            endforeach()\n"
"            if(DEFINED PH_TEST_CONFIG AND NOT PH_TEST_CONFIG STREQUAL \"\")\n"
"                string(TOUPPER \"\${PH_TEST_CONFIG}\" _ph_active_cfg_up)\n"
"                if(DEFINED CMAKE_\${_lang}_FLAGS_\${_ph_active_cfg_up})\n"
"                    string(REGEX REPLACE \"(^|[ ])[/-]arch:AVX[^ ]*\" \"\" CMAKE_\${_lang}_FLAGS_\${_ph_active_cfg_up} \"\${CMAKE_\${_lang}_FLAGS_\${_ph_active_cfg_up}}\")\n"
"                endif()\n"
"            endif()\n"
"            set(\${_out_accel} \"/arch:AVX2\")\n"
"            set(\${_out_msvc_avx2} 1)\n"
"            set(\${_out_probe} \"#include <immintrin.h>\\n#if !(defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__))\\n#error MSVC AVX2/BMI2 macro not active\\n#endif\\nint main(void){return (int)_pext_u64(3ULL,1ULL);}\\n\")\n"
"        endif()\n"
"    elseif(PH_TARGET_ARCH STREQUAL \"arm64\" AND NOT APPLE)\n"
"        if(\"\${_cid}\" MATCHES \"GNU|Clang\")\n"
"            if(\"\${_fe}\" STREQUAL \"MSVC\")\n"
"                set(\${_out_base} \"/clang:-mcpu=generic;/clang:-march=armv8-a\")\n"
"                set(\${_out_accel} \"/clang:-march=armv8-a+sve2-bitperm\")\n"
"            else()\n"
"                set(\${_out_base} \"-mcpu=generic;-march=armv8-a\")\n"
"                set(\${_out_accel} \"-march=armv8-a+sve2-bitperm\")\n"
"            endif()\n"
"            set(\${_out_probe} \"#include <arm_sve.h>\\n#if !defined(__ARM_FEATURE_SVE2_BITPERM)\\n#error SVE2 BitPerm macro not active\\n#endif\\nint main(void){svuint64_t v=svdup_n_u64(1ULL);return (int)svlastb_u64(svptrue_pat_b64(SV_VL1),svbext_n_u64(v,1ULL));}\\n\")\n"
"        elseif(\"\${_cid}\" STREQUAL \"MSVC\")\n"
"            set(\${_out_base} \"/DPH_ENABLE_MSVC_ARM64_SVE2_BITPERM=0\")\n"
"            set(\${_out_accel} \"/DPH_ENABLE_MSVC_ARM64_SVE2_BITPERM=1\")\n"
"            set(\${_out_probe} \"#include <arm_sve.h>\\n#if !defined(PH_ENABLE_MSVC_ARM64_SVE2_BITPERM) || !((0 - PH_ENABLE_MSVC_ARM64_SVE2_BITPERM - 1) == 1 || (PH_ENABLE_MSVC_ARM64_SVE2_BITPERM + 0) != 0)\\n#error MSVC SVE2 BitPerm macro not active\\n#endif\\nint main(void){svuint64_t v=svdup_n_u64(1ULL);return (int)svlastb_u64(svptrue_pat_b64(SV_VL1),svbext_n_u64(v,1ULL));}\\n\")\n"
"        endif()\n"
"    endif()\n"
"endmacro()\n\n"
"_ph_select_lang_isa_flags(CXX \"\${CMAKE_CXX_COMPILER_ID}\" \"\${CMAKE_CXX_COMPILER_FRONTEND_VARIANT}\" CXX_BASE_FLAGS CXX_ACCEL_FLAGS CXX_PROBE_SRC USED_MSVC_AVX2_CXX)\n"
"_ph_select_lang_isa_flags(C \"\${CMAKE_C_COMPILER_ID}\" \"\${CMAKE_C_COMPILER_FRONTEND_VARIANT}\" C_BASE_FLAGS C_ACCEL_FLAGS C_PROBE_SRC USED_MSVC_AVX2_C)\n\n"
"add_executable(cpp_parity_baseline parity_driver.cpp)\n"
"if(PH_TARGET_ARCH STREQUAL \"x86_64\" OR PH_TARGET_ARCH STREQUAL \"arm64\")\n"
"    target_compile_definitions(cpp_parity_baseline PRIVATE PH_REQUIRE_ISA_NS=isa_portable)\n"
"endif()\n"
"if(NOT CXX_BASE_FLAGS STREQUAL \"\")\n"
"    target_compile_options(cpp_parity_baseline PRIVATE \${CXX_BASE_FLAGS})\n"
"endif()\n\n"
"if(DEFINED PH_TEST_CONFIG AND NOT PH_TEST_CONFIG STREQUAL \"\")\n"
"    set(CMAKE_TRY_COMPILE_CONFIGURATION \"\${PH_TEST_CONFIG}\")\n"
"endif()\n\n"
"if(PH_TARGET_ARCH STREQUAL \"arm64\" AND NOT APPLE AND NOT CXX_BASE_FLAGS STREQUAL \"\")\n"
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
"        \"target_compile_options(neg_cxx PRIVATE \${CXX_BASE_FLAGS})\\n\"\n"
"    )\n"
"    cmake_policy(PUSH)\n"
"    if(POLICY CMP0137)\n"
"        cmake_policy(SET CMP0137 NEW)\n"
"    endif()\n"
"    try_compile(BASE_EXPOSES_SVE2_NS \"\${_neg_dir}/bld\" \"\${_neg_dir}/src\" PhNegBaseProbe neg_cxx)\n"
"    cmake_policy(POP)\n"
"    if(BASE_EXPOSES_SVE2_NS)\n"
"        message(FATAL_ERROR \"Baseline ARM64 C++ header build unexpectedly exposed isa_sve2_bitperm under CXX_BASE_FLAGS=\${CXX_BASE_FLAGS}\")\n"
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
"    if(NOT C_BASE_FLAGS STREQUAL \"\")\n"
"        target_compile_definitions(c_parity_baseline PRIVATE PH_EXPECT_C_BASELINE=1)\n"
"        target_compile_options(c_parity_baseline PRIVATE \${C_BASE_FLAGS})\n"
"    endif()\n"
"endif()\n\n"
"set(BUILT_ACCEL_CXX 0)\n"
"set(BUILT_MIXED_ISA 0)\n"
"set(BUILT_ACCEL_C 0)\n"
"set(CXX_SUPPORTS_ACCEL_INTRINSIC FALSE)\n"
"set(C_SUPPORTS_ACCEL_INTRINSIC FALSE)\n"
"if(NOT CXX_ACCEL_FLAGS STREQUAL \"\" AND NOT CXX_PROBE_SRC STREQUAL \"\")\n"
"    set(_probe_cxx_dir \"\${CMAKE_CURRENT_BINARY_DIR}/accel_probe_cxx\")\n"
"    file(MAKE_DIRECTORY \"\${_probe_cxx_dir}/src\")\n"
"    file(WRITE \"\${_probe_cxx_dir}/src/probe.cpp\" \"\${CXX_PROBE_SRC}\")\n"
"    file(WRITE \"\${_probe_cxx_dir}/src/CMakeLists.txt\"\n"
"        \"cmake_minimum_required(VERSION 3.20)\\n\"\n"
"        \"include(\\\"${init_cache_cmake}\\\")\\n\"\n"
"        \"project(PhIsaAccelProbeCxx LANGUAGES CXX)\\n\"\n"
"        \"add_library(probe_cxx OBJECT probe.cpp)\\n\"\n"
"        \"target_compile_options(probe_cxx PRIVATE \${CXX_ACCEL_FLAGS})\\n\"\n"
"    )\n"
"    cmake_policy(PUSH)\n"
"    if(POLICY CMP0137)\n"
"        cmake_policy(SET CMP0137 NEW)\n"
"    endif()\n"
"    try_compile(CXX_SUPPORTS_ACCEL_INTRINSIC \"\${_probe_cxx_dir}/bld\" \"\${_probe_cxx_dir}/src\" PhIsaAccelProbeCxx probe_cxx)\n"
"    cmake_policy(POP)\n"
"endif()\n"
"if(NOT C_ACCEL_FLAGS STREQUAL \"\" AND NOT C_PROBE_SRC STREQUAL \"\")\n"
"    set(_probe_c_dir \"\${CMAKE_CURRENT_BINARY_DIR}/accel_probe_c\")\n"
"    file(MAKE_DIRECTORY \"\${_probe_c_dir}/src\")\n"
"    file(WRITE \"\${_probe_c_dir}/src/probe.c\" \"\${C_PROBE_SRC}\")\n"
"    file(WRITE \"\${_probe_c_dir}/src/CMakeLists.txt\"\n"
"        \"cmake_minimum_required(VERSION 3.20)\\n\"\n"
"        \"include(\\\"${init_cache_cmake}\\\")\\n\"\n"
"        \"project(PhIsaAccelProbeC LANGUAGES C)\\n\"\n"
"        \"add_library(probe_c OBJECT probe.c)\\n\"\n"
"        \"target_compile_options(probe_c PRIVATE \${C_ACCEL_FLAGS})\\n\"\n"
"    )\n"
"    cmake_policy(PUSH)\n"
"    if(POLICY CMP0137)\n"
"        cmake_policy(SET CMP0137 NEW)\n"
"    endif()\n"
"    try_compile(C_SUPPORTS_ACCEL_INTRINSIC \"\${_probe_c_dir}/bld\" \"\${_probe_c_dir}/src\" PhIsaAccelProbeC probe_c)\n"
"    cmake_policy(POP)\n"
"endif()\n"
"if(CXX_SUPPORTS_ACCEL_INTRINSIC)\n"
"    set(BUILT_ACCEL_CXX 1)\n"
"    add_executable(cpp_parity_accel parity_driver.cpp)\n"
"    target_compile_definitions(cpp_parity_accel PRIVATE PH_REQUIRE_ISA_NS=\${ACCEL_ISA_NS})\n"
"    target_compile_options(cpp_parity_accel PRIVATE \${CXX_ACCEL_FLAGS})\n"
"    if(NOT \"\${CMAKE_CXX_COMPILER_FRONTEND_VARIANT}\" STREQUAL \"MSVC\" AND CMAKE_CXX_COMPILER_ID MATCHES \"GNU|Clang\")\n"
"        set(BUILT_MIXED_ISA 1)\n"
"        add_executable(cpp_mixed_isa_o0 tu_accel.cpp tu_base.cpp)\n"
"        target_compile_definitions(cpp_mixed_isa_o0 PRIVATE PH_ACCEL_ISA_NS=\${ACCEL_ISA_NS})\n"
"        target_compile_options(cpp_mixed_isa_o0 PRIVATE -O0 -U_FORTIFY_SOURCE -save-temps=obj)\n"
"        set_source_files_properties(tu_accel.cpp PROPERTIES COMPILE_OPTIONS \"\${CXX_ACCEL_FLAGS}\")\n"
"        if(NOT CXX_BASE_FLAGS STREQUAL \"\")\n"
"            set_source_files_properties(tu_base.cpp PROPERTIES COMPILE_OPTIONS \"\${CXX_BASE_FLAGS}\")\n"
"        endif()\n"
"    endif()\n"
"endif()\n"
"if(C_SUPPORTS_ACCEL_INTRINSIC)\n"
"    set(BUILT_ACCEL_C 1)\n"
"    add_executable(c_parity_accel\n"
"        c_parity_driver.c\n"
"        \"${gen_dir_cmake}/${table_name}.c\"\n"
"        \"${gen_dir_cmake}/${table_name}_Keys.c\"\n"
"        \"${gen_dir_cmake}/${table_name}_TableValues.c\"\n"
"        \"${gen_dir_cmake}/${table_name}_TableData.c\"\n"
"        \"${gen_dir_cmake}/${table_name}_StdAfx.c\"\n"
"    )\n"
"    target_compile_definitions(c_parity_accel PRIVATE PH_EXPECT_C_ACCEL=1)\n"
"    target_compile_options(c_parity_accel PRIVATE \${C_ACCEL_FLAGS})\n"
"endif()\n"
"file(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/built_accel_cxx.txt\" \"\${BUILT_ACCEL_CXX}\")\n"
"file(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/built_mixed_isa.txt\" \"\${BUILT_MIXED_ISA}\")\n"
"file(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/built_accel_c.txt\" \"\${BUILT_ACCEL_C}\")\n"
"file(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/used_msvc_avx2.txt\" \"\${USED_MSVC_AVX2_CXX}\")\n"
"file(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/used_msvc_avx2_c.txt\" \"\${USED_MSVC_AVX2_C}\")\n"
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
"if(TARGET cph_worker_pin_test)\n"
"    string(APPEND _isa_paths_content \"set(_PH_TARGET_EXE_cph_worker_pin_test [=====[$<TARGET_FILE:cph_worker_pin_test>]=====])\\n\")\n"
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
file(READ "${isa_bld_dir}/used_msvc_avx2_c.txt" used_msvc_avx2_c)
string(STRIP "${used_msvc_avx2_c}" used_msvc_avx2_c)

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
  if(TEST_TARGET_SYSTEM_NAME STREQUAL "Windows")
    find_built_exe(win_bench_launcher_exe "${isa_bld_dir}" "win_bench_launcher")
    execute_process(
      COMMAND ${emu_cmd} "${win_bench_launcher_exe}" "${c_bench_exe}"
      RESULT_VARIABLE bench_res
      OUTPUT_VARIABLE bench_out
      ERROR_VARIABLE bench_err
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT bench_res EQUAL 0 OR NOT bench_out MATCHES "^[0-9]+$" OR bench_out STREQUAL "4294967295")
      message(STATUS "stdout: ${bench_out}")
      message(STATUS "stderr: ${bench_err}")
      message(FATAL_ERROR "Generated Windows BenchmarkIndex failed or returned failure sentinel (exit ${bench_res}, cycles '${bench_out}')")
    endif()
    if(TEST_TARGET_ARCH STREQUAL "arm64" AND NOT emu_cmd)
      find_built_exe(cph_worker_exe "${isa_bld_dir}" "cph_worker_pin_test")
      set(cph_worker_py "${TEST_OUTPUT}/verify_cph_worker_pin.py")
      file(WRITE "${cph_worker_py}"
"import ctypes\n"
"import json\n"
"import os\n"
"import re\n"
"import struct\n"
"import subprocess\n"
"import sys\n"
"import tempfile\n\n"
"def query_own_group_cpus(all_groups=False):\n"
"    k32 = ctypes.WinDLL('kernel32', use_last_error=True)\n"
"    get_sets = getattr(k32, 'GetSystemCpuSetInformation', None)\n"
"    if get_sets is None:\n"
"        return None\n"
"    cur_proc = ctypes.c_void_p(-1)\n"
"    cur_thread = ctypes.c_void_p(-2)\n"
"    ptr_bits = ctypes.sizeof(ctypes.c_size_t) * 8\n"
"    class GA(ctypes.Structure):\n"
"        _fields_ = [('Mask', ctypes.c_size_t), ('Group', ctypes.c_uint16), ('Reserved', ctypes.c_uint16 * 3)]\n"
"    own_group = 0\n"
"    get_tga = getattr(k32, 'GetThreadGroupAffinity', None)\n"
"    if get_tga is not None:\n"
"        get_tga.argtypes = [ctypes.c_void_p, ctypes.POINTER(GA)]\n"
"        get_tga.restype = ctypes.c_int\n"
"        ga = GA()\n"
"        if get_tga(cur_thread, ctypes.byref(ga)) and ga.Mask:\n"
"            own_group = int(ga.Group)\n"
"    proc_groups = set()\n"
"    get_pga = getattr(k32, 'GetProcessGroupAffinity', None)\n"
"    if get_pga is not None:\n"
"        get_pga.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16)]\n"
"        get_pga.restype = ctypes.c_int\n"
"        gc = ctypes.c_uint16(64)\n"
"        garr = (ctypes.c_uint16 * 64)()\n"
"        if get_pga(cur_proc, ctypes.byref(gc), garr) and gc.value > 0:\n"
"            proc_groups = {int(garr[i]) for i in range(gc.value)}\n"
"            if own_group not in proc_groups:\n"
"                own_group = min(proc_groups)\n"
"    proc_sets = set()\n"
"    get_def = getattr(k32, 'GetProcessDefaultCpuSets', None)\n"
"    if get_def is not None:\n"
"        get_def.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]\n"
"        get_def.restype = ctypes.c_int\n"
"        req = ctypes.c_uint32(0)\n"
"        ok = get_def(cur_proc, None, 0, ctypes.byref(req))\n"
"        if (ok or ctypes.get_last_error() == 122) and req.value > 0:\n"
"            arr = (ctypes.c_uint32 * req.value)()\n"
"            ret = ctypes.c_uint32(0)\n"
"            if get_def(cur_proc, arr, req.value, ctypes.byref(ret)):\n"
"                proc_sets = {int(arr[i]) for i in range(ret.value)}\n"
"    pm = ctypes.c_size_t(0)\n"
"    sm = ctypes.c_size_t(0)\n"
"    k32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]\n"
"    k32.GetProcessAffinityMask.restype = ctypes.c_int\n"
"    has_pm = bool(k32.GetProcessAffinityMask(cur_proc, ctypes.byref(pm), ctypes.byref(sm)))\n"
"    sg_restricted = len(proc_groups) <= 1 and has_pm and pm.value != 0 and pm.value != sm.value\n"
"    get_sets.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_uint32]\n"
"    get_sets.restype = ctypes.c_int\n"
"    need = ctypes.c_uint32(0)\n"
"    get_sets(None, 0, ctypes.byref(need), cur_proc, 0)\n"
"    sz_err = ctypes.get_last_error()\n"
"    if need.value == 0:\n"
"        raise RuntimeError(f'GetSystemCpuSetInformation size query returned 0 (err={sz_err})')\n"
"    bsz = int(need.value)\n"
"    raw = b''\n"
"    for _ in range(4):\n"
"        buf = ctypes.create_string_buffer(bsz)\n"
"        ret_b = ctypes.c_uint32(0)\n"
"        if get_sets(buf, bsz, ctypes.byref(ret_b), cur_proc, 0):\n"
"            if ret_b.value == 0:\n"
"                raise RuntimeError('GetSystemCpuSetInformation returned 0 bytes')\n"
"            raw = buf.raw[:ret_b.value]\n"
"            break\n"
"        q_err = ctypes.get_last_error()\n"
"        if q_err == 122 and ret_b.value > bsz:\n"
"            bsz = int(ret_b.value)\n"
"            continue\n"
"        raise RuntimeError(f'GetSystemCpuSetInformation data query failed (err={q_err}, bsz={bsz}, ret={ret_b.value})')\n"
"    else:\n"
"        raise RuntimeError(f'GetSystemCpuSetInformation exhausted retries (bsz={bsz})')\n"
"    cpus = []\n"
"    off = 0\n"
"    while off + 32 <= len(raw):\n"
"        sz, etype, eid, grp = struct.unpack_from('<IIIH', raw, off)\n"
"        if sz == 0 or off + sz > len(raw):\n"
"            break\n"
"        if etype == 0:\n"
"            lp, _c, _l, _n, eff, flg, sch = struct.unpack_from('<BBBBBBB', raw, off + 14)\n"
"            grp_ok = (not proc_groups or grp in proc_groups) if all_groups else (grp == own_group)\n"
"            msk_ok = (\n"
"                (not sg_restricted or (grp == own_group and (pm.value & (1 << lp)) != 0))\n"
"                if all_groups\n"
"                else (not has_pm or pm.value == 0 or (pm.value & (1 << lp)) != 0)\n"
"            )\n"
"            if (\n"
"                grp_ok\n"
"                and lp < ptr_bits\n"
"                and not ((flg & 0x2) != 0 and (flg & 0x4) == 0)\n"
"                and (not proc_sets or eid in proc_sets)\n"
"                and msk_ok\n"
"            ):\n"
"                cpus.append((grp, lp, eff, sch, int(eid)))\n"
"        off += sz\n"
"    return own_group, cpus\n\n"
"def launch_verified_probe_child(k32, cmd, own_grp, mask_bits, set_ids, keep_qos, cpuset_only=False):\n"
"    class GA(ctypes.Structure):\n"
"        _fields_ = [('Mask', ctypes.c_size_t), ('Group', ctypes.c_uint16), ('Reserved', ctypes.c_uint16 * 3)]\n"
"    class SI(ctypes.Structure):\n"
"        _fields_ = [\n"
"            ('cb', ctypes.c_uint32), ('lpReserved', ctypes.c_wchar_p), ('lpDesktop', ctypes.c_wchar_p),\n"
"            ('lpTitle', ctypes.c_wchar_p), ('dwX', ctypes.c_uint32), ('dwY', ctypes.c_uint32),\n"
"            ('dwXSize', ctypes.c_uint32), ('dwYSize', ctypes.c_uint32), ('dwXCountChars', ctypes.c_uint32),\n"
"            ('dwYCountChars', ctypes.c_uint32), ('dwFillAttribute', ctypes.c_uint32), ('dwFlags', ctypes.c_uint32),\n"
"            ('wShowWindow', ctypes.c_uint16), ('cbReserved2', ctypes.c_uint16), ('lpReserved2', ctypes.c_void_p),\n"
"            ('hStdInput', ctypes.c_void_p), ('hStdOutput', ctypes.c_void_p), ('hStdError', ctypes.c_void_p),\n"
"        ]\n"
"    class PI(ctypes.Structure):\n"
"        _fields_ = [('hProcess', ctypes.c_void_p), ('hThread', ctypes.c_void_p), ('dwProcessId', ctypes.c_uint32), ('dwThreadId', ctypes.c_uint32)]\n"
"    k32.CreateProcessW.argtypes = [\n"
"        ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,\n"
"        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.POINTER(SI), ctypes.POINTER(PI),\n"
"    ]\n"
"    k32.CreateProcessW.restype = ctypes.c_int\n"
"    k32.SetEnvironmentVariableW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]\n"
"    k32.SetEnvironmentVariableW.restype = ctypes.c_int\n"
"    k32.SetThreadGroupAffinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(GA), ctypes.POINTER(GA)]\n"
"    k32.SetThreadGroupAffinity.restype = ctypes.c_int\n"
"    k32.GetThreadGroupAffinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(GA)]\n"
"    k32.GetThreadGroupAffinity.restype = ctypes.c_int\n"
"    k32.ResumeThread.argtypes = [ctypes.c_void_p]\n"
"    k32.ResumeThread.restype = ctypes.c_uint32\n"
"    k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]\n"
"    k32.TerminateProcess.restype = ctypes.c_int\n"
"    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]\n"
"    k32.WaitForSingleObject.restype = ctypes.c_uint32\n"
"    k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]\n"
"    k32.GetExitCodeProcess.restype = ctypes.c_int\n"
"    k32.CloseHandle.argtypes = [ctypes.c_void_p]\n"
"    k32.CloseHandle.restype = ctypes.c_int\n"
"    def abort_pi(p_obj, code):\n"
"        k32.TerminateProcess(p_obj.hProcess, code)\n"
"        k32.WaitForSingleObject(p_obj.hProcess, 5000)\n"
"        k32.CloseHandle(p_obj.hThread)\n"
"        k32.CloseHandle(p_obj.hProcess)\n"
"    k32.SetEnvironmentVariableW('PERFECT_HASH_KEEP_OS_QOS', '1' if keep_qos else None)\n"
"    try:\n"
"        si = SI()\n"
"        si.cb = ctypes.sizeof(SI)\n"
"        pi = PI()\n"
"        cbuf = ctypes.create_unicode_buffer(subprocess.list2cmdline(cmd))\n"
"        if not k32.CreateProcessW(None, cbuf, None, None, False, 0x08000004, None, None, ctypes.byref(si), ctypes.byref(pi)):\n"
"            return 97, f'CreateProcessW failed (err={ctypes.get_last_error()})'\n"
"        set_def = getattr(k32, 'SetProcessDefaultCpuSets', None)\n"
"        get_def = getattr(k32, 'GetProcessDefaultCpuSets', None)\n"
"        if cpuset_only and (set_def is None or get_def is None or not set_ids):\n"
"            abort_pi(pi, 93)\n"
"            return 93, 'SetProcessDefaultCpuSets unavailable for cpuset_only mode'\n"
"        if set_def is not None and get_def is not None and set_ids:\n"
"            set_def.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]\n"
"            set_def.restype = ctypes.c_int\n"
"            get_def.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]\n"
"            get_def.restype = ctypes.c_int\n"
"            ns = len(set_ids)\n"
"            in_s = (ctypes.c_uint32 * ns)(*set_ids)\n"
"            out_s = (ctypes.c_uint32 * (ns + 4))()\n"
"            req_s = ctypes.c_uint32(0)\n"
"            ok_s = bool(set_def(pi.hProcess, in_s, ns))\n"
"            ok_g = bool(get_def(pi.hProcess, out_s, ns + 4, ctypes.byref(req_s)))\n"
"            got_s = {int(out_s[i]) for i in range(req_s.value)} if ok_g else set()\n"
"            if not ok_s or not ok_g or got_s != set(set_ids):\n"
"                abort_pi(pi, 93)\n"
"                return 93, f'SetProcessDefaultCpuSets failed: ok_s={ok_s}, ok_g={ok_g}, got={sorted(got_s)}'\n"
"        if not cpuset_only:\n"
"            req_ga = GA(mask_bits, own_grp, (0, 0, 0))\n"
"            obs_ga = GA()\n"
"            ok_t = bool(k32.SetThreadGroupAffinity(pi.hThread, ctypes.byref(req_ga), None))\n"
"            ok_r = bool(k32.GetThreadGroupAffinity(pi.hThread, ctypes.byref(obs_ga)))\n"
"            if not ok_t or not ok_r or int(obs_ga.Group) != own_grp or int(obs_ga.Mask) != mask_bits:\n"
"                abort_pi(pi, 99)\n"
"                return 99, f'ThreadGroupAffinity bind/verify failed: got=({obs_ga.Group}, 0x{obs_ga.Mask:x})'\n"
"        if k32.ResumeThread(pi.hThread) == 0xFFFFFFFF:\n"
"            r_err = ctypes.get_last_error()\n"
"            abort_pi(pi, 96)\n"
"            return 96, f'ResumeThread failed (err={r_err})'\n"
"        w_rc = k32.WaitForSingleObject(pi.hProcess, 40000)\n"
"        if w_rc != 0:\n"
"            abort_pi(pi, 95)\n"
"            return 95, f'WaitForSingleObject timed out/failed ({w_rc})'\n"
"        ec = ctypes.c_uint32(1)\n"
"        k32.GetExitCodeProcess(pi.hProcess, ctypes.byref(ec))\n"
"        k32.CloseHandle(pi.hThread)\n"
"        k32.CloseHandle(pi.hProcess)\n"
"        return int(ec.value), None\n"
"    finally:\n"
"        k32.SetEnvironmentVariableW('PERFECT_HASH_KEEP_OS_QOS', None)\n\n"
"def run_helper_mode(mode, exe_path):\n"
"    k32 = ctypes.WinDLL('kernel32', use_last_error=True)\n"
"    cpuset_only = mode == 'cpuset_only_exclude_fastest'\n"
"    if cpuset_only and (\n"
"        getattr(k32, 'SetProcessDefaultCpuSets', None) is None\n"
"        or getattr(k32, 'GetProcessDefaultCpuSets', None) is None\n"
"    ):\n"
"        print(json.dumps({'skipped': True, 'mode': mode, 'reason': 'no_process_default_cpu_sets'}))\n"
"        return 0\n"
"    info = query_own_group_cpus(all_groups=cpuset_only)\n"
"    if info is None or not info[1]:\n"
"        sys.stderr.write(f'GetSystemCpuSetInformation unavailable or empty for {mode}\\n')\n"
"        return 92\n"
"    own_grp, gcpus = info\n"
"    if mode in ('full', 'keep_qos'):\n"
"        sel = list(gcpus)\n"
"    elif mode == 'exclude_fastest':\n"
"        if len(gcpus) < 2:\n"
"            print(json.dumps({'skipped': True, 'mode': mode, 'reason': 'fewer_than_2_cpus'}))\n"
"            return 0\n"
"        top = max(gcpus, key=lambda e: (e[2], e[3], e[0], e[1]))\n"
"        sel = [e for e in gcpus if (e[0], e[1]) != (top[0], top[1])]\n"
"    elif mode == 'cpuset_only_exclude_fastest':\n"
"        if len(gcpus) < 2:\n"
"            print(json.dumps({'skipped': True, 'mode': mode, 'reason': 'fewer_than_2_cpus'}))\n"
"            return 0\n"
"        tiers = sorted({(e[2], e[3]) for e in gcpus})\n"
"        if len(tiers) >= 2:\n"
"            sel = [e for e in gcpus if (e[2], e[3]) != tiers[-1]]\n"
"        else:\n"
"            sel = [min(gcpus, key=lambda e: (e[2], e[3], e[0], e[1]))]\n"
"    elif mode == 'mixed_class':\n"
"        if len(gcpus) < 2:\n"
"            print(json.dumps({'skipped': True, 'mode': mode, 'reason': 'fewer_than_2_cpus'}))\n"
"            return 0\n"
"        top = max(gcpus, key=lambda e: (e[2], e[3], e[0], e[1]))\n"
"        excl = [e for e in gcpus if (e[0], e[1]) != (top[0], top[1])]\n"
"        pair = []\n"
"        for pool in (excl, gcpus):\n"
"            for pe in pool:\n"
"                for le in pool:\n"
"                    if (pe[2], pe[3]) > (le[2], le[3]) and le[1] > pe[1]:\n"
"                        pair = [le, pe]\n"
"                        break\n"
"                if pair:\n"
"                    break\n"
"            if not pair:\n"
"                for pe in pool:\n"
"                    for le in pool:\n"
"                        if (pe[2], pe[3]) > (le[2], le[3]):\n"
"                            pair = [le, pe]\n"
"                            break\n"
"                    if pair:\n"
"                        break\n"
"            if pair:\n"
"                break\n"
"        if not pair:\n"
"            print(json.dumps({'skipped': True, 'mode': mode, 'reason': 'homogeneous_cpu_classes'}))\n"
"            return 0\n"
"        sel = pair\n"
"    else:\n"
"        return 94\n"
"    mask_bits = 0 if cpuset_only else sum(1 << e[1] for e in sel)\n"
"    set_ids = [e[4] for e in sel]\n"
"    active_grps = 1\n"
"    get_grp = getattr(k32, 'GetActiveProcessorGroupCount', None)\n"
"    if get_grp is not None:\n"
"        get_grp.argtypes = []\n"
"        get_grp.restype = ctypes.c_uint16\n"
"        active_grps = max(1, int(get_grp()))\n"
"    if active_grps == 1 and not cpuset_only:\n"
"        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]\n"
"        k32.SetProcessAffinityMask.restype = ctypes.c_int\n"
"        if not k32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(mask_bits)):\n"
"            return 98\n"
"    class PTS(ctypes.Structure):\n"
"        _fields_ = [('Version', ctypes.c_uint32), ('ControlMask', ctypes.c_uint32), ('StateMask', ctypes.c_uint32)]\n"
"    set_pi = getattr(k32, 'SetProcessInformation', None)\n"
"    if set_pi is not None:\n"
"        set_pi.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]\n"
"        set_pi.restype = ctypes.c_int\n"
"        z = PTS(1, 0, 0)\n"
"        set_pi(ctypes.c_void_p(-1), 4, ctypes.byref(z), ctypes.sizeof(z))\n"
"    worst = min(sel, key=lambda e: (e[2], e[3], e[0], e[1]))\n"
"    best_tier = max((e[2], e[3]) for e in sel)\n"
"    best_gps_lps = [(e[0], e[1]) for e in sel if (e[2], e[3]) == best_tier]\n"
"    best_lps = [e[1] for e in sel if (e[2], e[3]) == best_tier]\n"
"    with tempfile.TemporaryDirectory() as td:\n"
"        rep_path = os.path.join(td, 'worker_report.txt')\n"
"        child_args = (\n"
"            [exe_path, '-', '-', rep_path]\n"
"            if cpuset_only\n"
"            else [exe_path, str(worst[0]), str(worst[1]), rep_path]\n"
"        )\n"
"        rc, lerr = launch_verified_probe_child(\n"
"            k32,\n"
"            child_args,\n"
"            own_grp,\n"
"            mask_bits,\n"
"            set_ids,\n"
"            mode == 'keep_qos',\n"
"            cpuset_only=cpuset_only,\n"
"        )\n"
"        if lerr is not None:\n"
"            sys.stderr.write(f'cph_worker_pin_test ({mode}) launch failed ({rc}): {lerr}\\n')\n"
"            return rc\n"
"        if rc != 0 or not os.path.exists(rep_path):\n"
"            sys.stderr.write(f'cph_worker_pin_test ({mode}) failed ({rc})\\n')\n"
"            return 3\n"
"        with open(rep_path, 'r', encoding='utf-8') as rfh:\n"
"            rep_txt = rfh.read()\n"
"    m = re.search(\n"
"        r'init_group=(\\d+)\\s+group=(\\d+)\\s+lp=(\\d+)\\s+mask=0x([0-9a-fA-F]+)\\s+qos_known=(\\d+)\\s+qos_status=0x([0-9a-fA-F]+)\\s+qos_retlen=(\\d+)\\s+qos_ctrl=(\\d+)\\s+qos_state=(\\d+)',\n"
"        rep_txt,\n"
"    )\n"
"    if not m:\n"
"        sys.stderr.write(f'Missing worker telemetry ({mode}): {rep_txt}\\n')\n"
"        return 4\n"
"    if not cpuset_only and int(m.group(1)) != own_grp:\n"
"        sys.stderr.write(f'Unexpected child init_group={m.group(1)} vs {own_grp}\\n')\n"
"        return 8\n"
"    obs_g, obs_lp = int(m.group(2)), int(m.group(3))\n"
"    obs_mask = int(m.group(4), 16)\n"
"    obs_qk = int(m.group(5))\n"
"    obs_qst = int(m.group(6), 16)\n"
"    obs_qrl = int(m.group(7))\n"
"    obs_qc, obs_qs = int(m.group(8)), int(m.group(9))\n"
"    if obs_mask != (1 << obs_lp):\n"
"        sys.stderr.write(\n"
"            f'Generated worker ({mode}) thread mask 0x{obs_mask:x} '\n"
"            f'did not single-pin lp={obs_lp}\\n'\n"
"        )\n"
"        return 5\n"
"    if (obs_g, obs_lp) not in best_gps_lps:\n"
"        sys.stderr.write(\n"
"            f'Generated worker ({mode}) picked (group={obs_g}, lp={obs_lp}), '\n"
"            f'expected one of best tier {best_gps_lps} (all={sel})\\n'\n"
"        )\n"
"        return 5\n"
"    qos_skip_reason = None\n"
"    if obs_qk == 1:\n"
"        if mode == 'keep_qos':\n"
"            if (obs_qc & 1) != 0:\n"
"                sys.stderr.write(f'Expected PERFECT_HASH_KEEP_OS_QOS=1 to skip HighQoS, got ctrl={obs_qc}\\n')\n"
"                return 6\n"
"        else:\n"
"            if (obs_qc & 1) != 1 or (obs_qs & 1) != 0:\n"
"                sys.stderr.write(f'Expected worker HighQoS (1, 0), got ({obs_qc}, {obs_qs})\\n')\n"
"                return 7\n"
"    else:\n"
"        unsupported_nt = {0xC0000002, 0xC0000003, 0xC00000BB}\n"
"        if obs_qst not in unsupported_nt:\n"
"            sys.stderr.write(\n"
"                f'Unexpected NtQueryInformationThread(49) failure ({mode}): '\n"
"                f'status=0x{obs_qst:08x}, retlen={obs_qrl}\\n'\n"
"            )\n"
"            return 13\n"
"        qos_skip_reason = f'unsupported_thread_qos_readback_ntstatus_0x{obs_qst:08x}'\n"
"    out_rec = {\n"
"        'skipped': False,\n"
"        'mode': mode,\n"
"        'group': obs_g,\n"
"        'lp': obs_lp,\n"
"        'best_lps': best_lps,\n"
"        'qos_known': bool(obs_qk),\n"
"    }\n"
"    if qos_skip_reason is not None:\n"
"        out_rec['qos_skipped'] = True\n"
"        out_rec['qos_skip_reason'] = qos_skip_reason\n"
"    print(json.dumps(out_rec))\n"
"    return 0\n\n"
"def main():\n"
"    if len(sys.argv) >= 4 and sys.argv[1] == '--child':\n"
"        sys.exit(run_helper_mode(sys.argv[2], sys.argv[3]))\n"
"    exe_path = sys.argv[1]\n"
"    require_qos = (\n"
"        (len(sys.argv) >= 3 and sys.argv[2] in ('1', 'ON', 'TRUE', 'True'))\n"
"        or os.environ.get('PERFECTHASH_TEST_REQUIRE_WIN_QOS_READBACK') == '1'\n"
"    )\n"
"    required_modes = {'full', 'keep_qos'}\n"
"    for mode in ('full', 'exclude_fastest', 'cpuset_only_exclude_fastest', 'mixed_class', 'keep_qos'):\n"
"        p = subprocess.run(\n"
"            [sys.executable, os.path.abspath(__file__), '--child', mode, exe_path],\n"
"            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60,\n"
"        )\n"
"        if p.returncode != 0:\n"
"            sys.stderr.write(f'Mode {mode} failed ({p.returncode}):\\n{p.stdout}\\n')\n"
"            sys.exit(p.returncode)\n"
"        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]\n"
"        if not lines:\n"
"            sys.stderr.write(f'Mode {mode} produced no JSON result\\n')\n"
"            sys.exit(10)\n"
"        try:\n"
"            res = json.loads(lines[-1])\n"
"        except ValueError:\n"
"            sys.stderr.write(f'Mode {mode} produced invalid JSON:\\n{p.stdout}\\n')\n"
"            sys.exit(11)\n"
"        if res.get('skipped'):\n"
"            if mode in required_modes:\n"
"                sys.stderr.write(f'Required worker mode {mode} unexpectedly skipped: {res}\\n')\n"
"                sys.exit(9)\n"
"            if not res.get('reason'):\n"
"                sys.stderr.write(f'Skipped worker mode {mode} missing reason: {res}\\n')\n"
"                sys.exit(12)\n"
"        elif not res.get('qos_known'):\n"
"            if require_qos and mode in required_modes:\n"
"                sys.stderr.write(\n"
"                    f'Required Windows ARM64 CI gate mode {mode} did not observe '\n"
"                    f'worker thread QoS readback: {res}\\n'\n"
"                )\n"
"                sys.exit(14)\n"
"            if not (res.get('qos_skipped') and res.get('qos_skip_reason')):\n"
"                sys.stderr.write(f'Worker mode {mode} omitted QoS readback without skip reason: {res}\\n')\n"
"                sys.exit(15)\n"
"            print(f'CAPABILITY_SKIP ({mode}): {res[\"qos_skip_reason\"]}')\n\n"
"if __name__ == '__main__':\n"
"    main()\n"
      )
      execute_process(
        COMMAND "${TEST_PYTHON}" "${cph_worker_py}" "${cph_worker_exe}"
        RESULT_VARIABLE cph_pin_res
        OUTPUT_VARIABLE cph_pin_out
        ERROR_VARIABLE cph_pin_err
      )
      if(NOT cph_pin_res EQUAL 0)
        message(STATUS "stdout: ${cph_pin_out}")
        message(STATUS "stderr: ${cph_pin_err}")
        message(FATAL_ERROR "Generated Windows ARM64 benchmark worker P-core/QoS check failed (exit ${cph_pin_res})")
      elseif(NOT "${cph_pin_out}" STREQUAL "")
        string(STRIP "${cph_pin_out}" cph_pin_out_stripped)
        if(NOT "${cph_pin_out_stripped}" STREQUAL "")
          message(STATUS "${cph_pin_out_stripped}")
        endif()
      endif()
    endif()
  else()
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

set(hw_supports_accel_cxx FALSE)
set(hw_supports_accel_c FALSE)
if(TEST_TARGET_ARCH STREQUAL "x86_64" AND runtime_has_bmi2)
  if(NOT used_msvc_avx2 STREQUAL "1" OR runtime_has_avx2)
    set(hw_supports_accel_cxx TRUE)
  endif()
  if(NOT used_msvc_avx2_c STREQUAL "1" OR runtime_has_avx2)
    set(hw_supports_accel_c TRUE)
  endif()
elseif(TEST_TARGET_ARCH STREQUAL "arm64" AND runtime_has_sve2_bitperm)
  set(hw_supports_accel_cxx TRUE)
  set(hw_supports_accel_c TRUE)
endif()

if(hw_supports_accel_cxx AND built_accel_cxx STREQUAL "1")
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

if(hw_supports_accel_c AND built_accel_c STREQUAL "1")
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
