/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <array>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef PH_WINDOWS
#include <limits.h>
#include <pthread.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <pthread/qos.h>
#endif
#endif

#include <PerfectHash/PerfectHash.h>
#include <PerfectHash/PerfectHashCliQos.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHashOnlineJitPrivate.h>
#include <PerfectHash/PerfectHashPcoreSelect.h>
#include <PerfectHash/PilotMphf.h>
#define PH_RTL_CACHE_ONLY
#include <PerfectHash/Rtl.h>
#undef PH_RTL_CACHE_ONLY

#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif

namespace {

struct PerfectHashTableShim {
  PPERFECT_HASH_TABLE_VTBL Vtbl;
};

constexpr int kUnsupportedCompareWidth = 3;

bool ParseCcd(const char *value, std::string *mode) {
  *mode = value;
  return *mode == "auto" || *mode == "vcache" || *mode == "freq";
}

uint64_t CcdWorkingSet(const std::string &mode, uint64_t bytes) {
  return mode == "vcache" ? UINT64_MAX : (mode == "freq" ? 0 : bytes);
}

struct BenchmarkOptions {
  std::string ccd = "auto";
  uint64_t lookup_bytes = 0;
  size_t key_count = 100000;
  size_t iterations = 5;
  size_t loops = 50;
  uint64_t seed = 0x4b1d5d73ULL;
  bool jit = true;
  enum class JitBackend {
    Auto,
    Llvm,
    RawDog,
  };
  JitBackend jit_backend = JitBackend::Auto;
  bool index32x2 = false;
  bool index32x4 = false;
  bool index32x8 = false;
  bool index32x16 = false;
  bool jit_vector_index32x2 = false;
  bool jit_vector_index32x4 = false;
  bool jit_vector_index32x8 = false;
  PERFECT_HASH_JIT_MAX_ISA_ID jit_max_isa = PerfectHashJitMaxIsaAuto;
  bool compare_isa = false;
  bool compare_backends = false;
  bool compare_backends_process = false;
  bool process_child = false;
  size_t process_iterations = 3;
  bool allow_assigned16 = false;
  bool bipartite = false;
  bool fast_range = false;
  bool compact_pilot = false;
  bool prefetch_batch = false;
  bool index_batch = false;
  bool preset_hologramworld_msr = false;
  std::array<bool, 3> explicit_seed_set = {};
  bool explicit_hash_set = false;
  bool explicit_graph_impl_set = false;
  bool no_std_map_baselines = false;
  std::string keys_file;
  bool use_keys_file = false;
  std::array<ULONG, 8> seeds = {};
  size_t seed_count = 0;
  bool seed3_byte1_set = false;
  bool seed3_byte2_set = false;
  ULONG seed3_byte1 = 0;
  ULONG seed3_byte2 = 0;
  uint64_t fixed_attempts = 0;
  bool use_fixed_attempts = false;
  uint64_t max_solve_time = 0;
  bool use_max_solve_time = false;
  PERFECT_HASH_HASH_FUNCTION_ID hash_function_id =
      PerfectHashHashMultiplyShiftRFunctionId;
  std::string hash_function_name = "MultiplyShiftR";
  ULONG graph_impl = 3;
  bool keep_os_qos = false;
  bool pin_pcore = false;
  bool pin_cpu_set = false;
  uint32_t pin_cpu = 0;
};

struct BenchmarkResult {
  std::string lookup_cpu;
  size_t key_count = 0;
  double sort_ms = 0.0;
  double table_create_ms = 0.0;
  double jit_compile_ms = 0.0;
  double unordered_build_ms = 0.0;
  double ordered_build_ms = 0.0;
  double lookup_ph_ms = 0.0;
  double lookup_ph_ns = 0.0;
  double lookup_unordered_ms = 0.0;
  double lookup_unordered_ns = 0.0;
  double lookup_ordered_ms = 0.0;
  double lookup_ordered_ns = 0.0;
  bool jit = false;
  PERFECT_HASH_JIT_MAX_ISA_ID jit_max_isa = PerfectHashJitMaxIsaAuto;
  bool index32x2 = false;
  bool index32x4 = false;
  bool index32x8 = false;
  bool index32x16 = false;
  bool index32x16_available = true;
  bool index32x8_vector = false;
  ULONG assigned_element_bits = 0;
  std::string jit_target_cpu;
  std::string jit_target_features;
};

bool StartsWith(const char *value, const char *prefix) {
  return std::strncmp(value, prefix, std::strlen(prefix)) == 0;
}

bool ParseUnsigned(const char *value, uint64_t *out) {
  if (!value || !out) {
    return false;
  }

  char *end = nullptr;
  unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || (end && *end != '\0')) {
    return false;
  }

  *out = static_cast<uint64_t>(parsed);
  return true;
}

struct MemoryDevices {
  std::string type;
  std::string speed;

  static void Record(std::string &field, const std::string &value) {
    if (!value.empty() && value != "Unknown") {
      field = field.empty() || field == value ? value : "mixed";
    }
  }

  // SMBIOS Type 17. Skip empty slots and report configured transfer rates,
  // never the module's advertised maximum (Speed, offset 0x15).
  void ReadSmbios(const uint8_t *data, size_t size) {
    while (size >= 4 && data[0] != 127) {
      size_t len = data[1];
      if (len < 4 || len > size) {
        break;
      }
      if (data[0] == 17 && len >= 0x13 && (data[12] || data[13])) {
        static const char *const names[] = {
            "DDR3", "", "DDR4", "LPDDR", "LPDDR2", "LPDDR3", "LPDDR4", "",
            "HBM", "HBM2", "DDR5", "LPDDR5", "HBM3", "MRDIMM", "LPDDR6"};
        const unsigned id = data[0x12];
        if (id >= 0x18 && id - 0x18 < sizeof(names) / sizeof(names[0])) {
          Record(type, names[id - 0x18]);
        }
        if (len >= 0x22) {
          uint32_t rate = data[0x20] | (uint32_t{data[0x21]} << 8);
          if (rate == 0xffff) {
            rate = 0;
            if (len >= 0x5c) {
              std::memcpy(&rate, data + 0x58, sizeof(rate));
            }
          }
          if (rate && rate <= 0x7fffffff) {
            Record(speed, std::to_string(rate) + " MT/s");
          }
        }
      }
      // The variable-length string area ends with two NUL bytes.
      while (len + 1 < size && (data[len] || data[len + 1])) {
        ++len;
      }
      if (len + 1 >= size) {
        break;
      }
      data += len + 2;
      size -= len + 2;
    }
  }
};

std::string DescribeSystemRam() {
  MemoryDevices devices;
  uint64_t bytes = 0;
#ifdef PH_WINDOWS
  MEMORYSTATUSEX status = {};
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status)) {
    bytes = status.ullTotalPhys;
  }
  constexpr DWORD provider = 0x52534d42;  // RSMB
  const UINT size = GetSystemFirmwareTable(provider, 0, nullptr, 0);
  if (size >= 8) {
    std::vector<uint8_t> buf(size);
    if (GetSystemFirmwareTable(provider, 0, buf.data(), size) == size) {
      uint32_t length = 0;
      std::memcpy(&length, buf.data() + 4, sizeof(length));
      if (length <= size - 8) {
        devices.ReadSmbios(buf.data() + 8, length);
      }
    }
  }
#elif defined(_SC_PHYS_PAGES)
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long page_size = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page_size > 0) {
    bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
  }
#endif
#ifdef __linux__
  std::ifstream dmi("/sys/firmware/dmi/tables/DMI", std::ios::binary);
  if (dmi) {
    std::ostringstream table;
    table << dmi.rdbuf();
    const auto buf = table.str();
    devices.ReadSmbios(reinterpret_cast<const uint8_t *>(buf.data()),
                       buf.size());
  } else {
    // udev may publish memory device attributes even when raw DMI is private.
    std::ifstream udev("/run/udev/data/+dmi:id");
    std::string line;
    while (std::getline(udev, line)) {
      constexpr std::string_view prefix = "E:MEMORY_DEVICE_";
      if (line.compare(0, prefix.size(), prefix) != 0) {
        continue;
      }
      const auto pos = line.find_first_not_of("0123456789", prefix.size());
      if (pos == std::string::npos || pos == prefix.size()) {
        continue;
      }
      const auto eq = line.find('=', pos);
      if (eq == std::string::npos) {
        continue;
      }
      const auto attr = line.substr(pos, eq - pos);
      if (attr == "_TYPE") {
        devices.Record(devices.type, line.substr(eq + 1));
      } else if (attr == "_CONFIGURED_SPEED_MTS") {
        uint64_t rate = 0;
        if (ParseUnsigned(line.c_str() + eq + 1, &rate) &&
            rate && rate <= 0x7fffffff) {
          devices.Record(devices.speed, std::to_string(rate) + " MT/s");
        }
      }
    }
  }
#endif
  std::ostringstream out;
  if (bytes) {
    out << std::fixed << std::setprecision(1)
        << static_cast<double>(bytes) / 1073741824.0 << " GiB";
  } else {
    out << "capacity unknown";
  }
  out << ", " << (devices.type.empty() ? "type unknown" : devices.type)
      << ", configured "
      << (devices.speed.empty() ? "speed unknown" : devices.speed);
  return out.str();
}

bool ParseDecimalCpuId(const char *value, uint32_t *out) {
  if (!value || !out || *value == '\0') {
    return false;
  }
  for (const char *p = value; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      return false;
    }
  }
  errno = 0;
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (errno != 0 || end == value || (end && *end != '\0') ||
      parsed > 0x7fffffffULL) {
    return false;
  }
  *out = static_cast<uint32_t>(parsed);
  return true;
}

bool ParseUlongAuto(const char *value, ULONG *out) {
  if (!value || !out) {
    return false;
  }

  char *end = nullptr;
  unsigned long long parsed = std::strtoull(value, &end, 0);
  if (end == value || (end && *end != '\0') || parsed > 0xffffffffULL) {
    return false;
  }

  *out = static_cast<ULONG>(parsed);
  return true;
}

std::string ToLower(std::string_view value) {
  std::string lowered(value);
  for (char &ch : lowered) {
    if (ch >= 'A' && ch <= 'Z') {
      ch = static_cast<char>(ch - 'A' + 'a');
    }
  }
  return lowered;
}

bool ParseHashFunction(std::string_view value,
                       PERFECT_HASH_HASH_FUNCTION_ID *id,
                       std::string *name) {
  if (!id || !name) {
    return false;
  }

  std::string lowered = ToLower(value);

  if (lowered == "multiplyshiftr" || lowered == "msr") {
    *id = PerfectHashHashMultiplyShiftRFunctionId;
    *name = "MultiplyShiftR";
    return true;
  }

  if (lowered == "multiplyshiftrx" || lowered == "msrx") {
    *id = PerfectHashHashMultiplyShiftRXFunctionId;
    *name = "MultiplyShiftRX";
    return true;
  }

  if (lowered == "mulshrolate2rx" || lowered == "msrol2rx") {
    *id = PerfectHashHashMulshrolate2RXFunctionId;
    *name = "Mulshrolate2RX";
    return true;
  }

  if (lowered == "mulshrolate4rx" || lowered == "msrol4rx") {
    *id = PerfectHashHashMulshrolate4RXFunctionId;
    *name = "Mulshrolate4RX";
    return true;
  }

  if (lowered == "xorshiftmultiplyrx" || lowered == "xsmrx") {
    *id = PerfectHashHashXorShiftMultiplyRXFunctionId;
    *name = "XorShiftMultiplyRX";
    return true;
  }

  if (lowered == "multiplyxorshiftmultiplyrx" || lowered == "mxsmrx") {
    *id = PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId;
    *name = "MultiplyXorShiftMultiplyRX";
    return true;
  }

  return false;
}

bool ShouldKeepOsQos(bool keep_os_qos_flag);

bool ValidatePinningArguments(bool pin_pcore,
                              bool pin_cpu_set,
                              bool keep_os_qos,
                              std::string *error_out) {
  if (pin_pcore && pin_cpu_set) {
    if (error_out) {
      *error_out = "--pin-pcore and --pin-cpu are mutually exclusive.";
    }
    return false;
  }
#if defined(__APPLE__)
  if (pin_cpu_set) {
    if (error_out) {
      *error_out =
          "Explicit --pin-cpu is not supported on macOS (use --pin-pcore).";
    }
    return false;
  }
  if (pin_pcore && ShouldKeepOsQos(keep_os_qos)) {
    if (error_out) {
      *error_out =
          "--pin-pcore cannot be combined with --keep-os-qos or "
          "PERFECT_HASH_KEEP_OS_QOS on macOS because P-core steering uses "
          "thread QoS.";
    }
    return false;
  }
#elif !defined(PH_WINDOWS) && !defined(__linux__)
  (void)keep_os_qos;
  if (pin_pcore || pin_cpu_set) {
    if (error_out) {
      *error_out = pin_cpu_set
                       ? "--pin-cpu is not supported on this platform."
                       : "--pin-pcore is not supported on this platform.";
    }
    return false;
  }
#else
  (void)keep_os_qos;
#endif
  return true;
}

bool ParseArguments(int argc, char **argv, BenchmarkOptions *options) {
  if (!options) {
    return false;
  }

  for (int index = 1; index < argc; ++index) {
    const char *arg = argv[index];
    if (!arg) {
      continue;
    }

    if (std::strcmp(arg, "--help") == 0) {
      return false;
    }

    if (StartsWith(arg, "--keys=")) {
      uint64_t value = 0;
      if (!ParseUnsigned(arg + 7, &value)) {
        return false;
      }
      options->key_count = static_cast<size_t>(value);
      continue;
    }

    if (StartsWith(arg, "--iterations=")) {
      uint64_t value = 0;
      if (!ParseUnsigned(arg + 13, &value)) {
        return false;
      }
      options->iterations = static_cast<size_t>(value);
      continue;
    }

    if (StartsWith(arg, "--loops=")) {
      uint64_t value = 0;
      if (!ParseUnsigned(arg + 8, &value)) {
        return false;
      }
      options->loops = static_cast<size_t>(value);
      continue;
    }

    if (StartsWith(arg, "--seed=")) {
      uint64_t value = 0;
      if (!ParseUnsigned(arg + 7, &value)) {
        return false;
      }
      options->seed = value;
      continue;
    }

    if (StartsWith(arg, "--keys-file=")) {
      options->keys_file = arg + 12;
      options->use_keys_file = true;
      continue;
    }

    if (StartsWith(arg, "--seed1=")) {
      ULONG value = 0;
      if (!ParseUlongAuto(arg + 8, &value)) {
        return false;
      }
      options->seeds[0] = value;
      options->explicit_seed_set[0] = true;
      options->seed_count = std::max(options->seed_count, size_t{1});
      continue;
    }

    if (StartsWith(arg, "--seed2=")) {
      ULONG value = 0;
      if (!ParseUlongAuto(arg + 8, &value)) {
        return false;
      }
      options->seeds[1] = value;
      options->explicit_seed_set[1] = true;
      options->seed_count = std::max(options->seed_count, size_t{2});
      continue;
    }

    if (StartsWith(arg, "--seed3=")) {
      ULONG value = 0;
      if (!ParseUlongAuto(arg + 8, &value)) {
        return false;
      }
      options->seeds[2] = value;
      options->explicit_seed_set[2] = true;
      options->seed_count = std::max(options->seed_count, size_t{3});
      continue;
    }

    if (StartsWith(arg, "--seed3-byte1=")) {
      ULONG value = 0;
      if (!ParseUlongAuto(arg + 14, &value) || value > 0xff) {
        return false;
      }
      options->seed3_byte1 = value;
      options->seed3_byte1_set = true;
      continue;
    }

    if (StartsWith(arg, "--seed3-byte2=")) {
      ULONG value = 0;
      if (!ParseUlongAuto(arg + 14, &value) || value > 0xff) {
        return false;
      }
      options->seed3_byte2 = value;
      options->seed3_byte2_set = true;
      continue;
    }

    if (StartsWith(arg, "--hash=")) {
      std::string_view value = arg + 7;
      if (!ParseHashFunction(value,
                             &options->hash_function_id,
                             &options->hash_function_name)) {
        return false;
      }
      options->explicit_hash_set = true;
      continue;
    }

    if (StartsWith(arg, "--preset=")) {
      std::string_view value = arg + 9;
      std::string preset = ToLower(value);
      if (preset == "hologramworld-msr" ||
          preset == "hologramworld-31016-msr") {
        options->preset_hologramworld_msr = true;
        options->keys_file = "keys/HologramWorld-31016.keys";
        options->use_keys_file = true;
        if (!options->explicit_hash_set) {
          options->hash_function_id = PerfectHashHashMultiplyShiftRFunctionId;
          options->hash_function_name = "MultiplyShiftR";
        }
        continue;
      }
      return false;
    }

    if (StartsWith(arg, "--graph-impl=")) {
      uint64_t value = 0;
      if (!ParseUnsigned(arg + 13, &value) || value > 0xffffffffULL) {
        return false;
      }
      options->graph_impl = static_cast<ULONG>(value);
      options->explicit_graph_impl_set = true;
      continue;
    }

    if (StartsWith(arg, "--fixed-attempts=")) {
      uint64_t value = 0;
      if (!ParseUnsigned(arg + 17, &value)) {
        return false;
      }
      options->fixed_attempts = value;
      options->use_fixed_attempts = true;
      continue;
    }

    if (StartsWith(arg, "--max-solve-time=")) {
      uint64_t value = 0;
      if (!ParseUnsigned(arg + 17, &value)) {
        return false;
      }
      options->max_solve_time = value;
      options->use_max_solve_time = true;
      continue;
    }

    if (std::strcmp(arg, "--compare-isa") == 0) {
      options->compare_isa = true;
      continue;
    }

    if (std::strcmp(arg, "--compare-backends") == 0) {
      options->compare_backends = true;
      continue;
    }

    if (std::strcmp(arg, "--compare-backends-process") == 0) {
      options->compare_backends_process = true;
      continue;
    }

    if (std::strcmp(arg, "--process-child") == 0) {
      options->process_child = true;
      continue;
    }

    if (StartsWith(arg, "--process-iterations=")) {
      uint64_t value = 0;
      if (!ParseUnsigned(arg + 21, &value)) {
        return false;
      }
      options->process_iterations = static_cast<size_t>(value);
      continue;
    }

    if (std::strcmp(arg, "--no-std-map-baselines") == 0) {
      options->no_std_map_baselines = true;
      continue;
    }

    if (std::strcmp(arg, "--allow-assigned16") == 0) {
      options->allow_assigned16 = true;
      continue;
    }

    if (std::strcmp(arg, "--bipartite") == 0) {
      options->bipartite = true;
      continue;
    }

    if (std::strcmp(arg, "--fast-range") == 0 ||
        std::strcmp(arg, "--fastrange") == 0) {
      options->fast_range = true;
      continue;
    }

    if (std::strcmp(arg, "--compact-pilot") == 0) {
      options->compact_pilot = true;
      continue;
    }

    if (std::strcmp(arg, "--prefetch-batch") == 0) {
      options->prefetch_batch = true;
      continue;
    }

    if (std::strcmp(arg, "--index-batch") == 0) {
      options->index_batch = true;
      continue;
    }

    if (std::strcmp(arg, "--no-jit") == 0) {
      options->jit = false;
      continue;
    }

    if (StartsWith(arg, "--jit-backend=")) {
      const char *value = arg + 14;
      if (std::strcmp(value, "auto") == 0 ||
          std::strcmp(value, "Auto") == 0) {
        options->jit_backend = BenchmarkOptions::JitBackend::Auto;
        continue;
      }
      if (std::strcmp(value, "llvm") == 0 ||
          std::strcmp(value, "Llvm") == 0 ||
          std::strcmp(value, "LLVM") == 0) {
        options->jit_backend = BenchmarkOptions::JitBackend::Llvm;
        continue;
      }
      if (std::strcmp(value, "rawdog") == 0 ||
          std::strcmp(value, "RawDog") == 0 ||
          std::strcmp(value, "RAWDOG") == 0) {
        options->jit_backend = BenchmarkOptions::JitBackend::RawDog;
        continue;
      }
      return false;
    }

    if (StartsWith(arg, "--jit-max-isa=")) {
      const char *value = arg + 14;
      if (std::strcmp(value, "auto") == 0 ||
          std::strcmp(value, "Auto") == 0) {
        options->jit_max_isa = PerfectHashJitMaxIsaAuto;
        continue;
      }
      if (std::strcmp(value, "avx") == 0 ||
          std::strcmp(value, "Avx") == 0) {
        options->jit_max_isa = PerfectHashJitMaxIsaAvx;
        continue;
      }
      if (std::strcmp(value, "avx2") == 0 ||
          std::strcmp(value, "Avx2") == 0) {
        options->jit_max_isa = PerfectHashJitMaxIsaAvx2;
        continue;
      }
      if (std::strcmp(value, "avx512") == 0 ||
          std::strcmp(value, "Avx512") == 0) {
        options->jit_max_isa = PerfectHashJitMaxIsaAvx512;
        continue;
      }
      if (std::strcmp(value, "neon") == 0 ||
          std::strcmp(value, "Neon") == 0) {
        options->jit_max_isa = PerfectHashJitMaxIsaNeon;
        continue;
      }
      if (std::strcmp(value, "sve") == 0 ||
          std::strcmp(value, "Sve") == 0) {
        options->jit_max_isa = PerfectHashJitMaxIsaSve;
        continue;
      }
      if (std::strcmp(value, "sve2") == 0 ||
          std::strcmp(value, "Sve2") == 0) {
        options->jit_max_isa = PerfectHashJitMaxIsaSve2;
        continue;
      }
      return false;
    }

    if (std::strcmp(arg, "--index2") == 0 ||
        std::strcmp(arg, "--index32x2") == 0) {
      options->index32x2 = true;
      continue;
    }

    if (std::strcmp(arg, "--index4") == 0 ||
        std::strcmp(arg, "--index32x4") == 0) {
      options->index32x4 = true;
      continue;
    }

    if (std::strcmp(arg, "--index8") == 0 ||
        std::strcmp(arg, "--index32x8") == 0) {
      options->index32x8 = true;
      continue;
    }

    if (std::strcmp(arg, "--index16") == 0 ||
        std::strcmp(arg, "--index32x16") == 0) {
      options->index32x16 = true;
      continue;
    }

    if (std::strcmp(arg, "--jit-vector-index2") == 0 ||
        std::strcmp(arg, "--jit-vector-index32x2") == 0) {
      options->jit_vector_index32x2 = true;
      options->index32x2 = true;
      continue;
    }

    if (std::strcmp(arg, "--jit-vector-index4") == 0 ||
        std::strcmp(arg, "--jit-vector-index32x4") == 0) {
      options->jit_vector_index32x4 = true;
      options->index32x4 = true;
      continue;
    }

    if (std::strcmp(arg, "--jit-vector-index8") == 0 ||
        std::strcmp(arg, "--jit-vector-index32x8") == 0) {
      options->jit_vector_index32x8 = true;
      options->index32x8 = true;
      continue;
    }

    if (std::strcmp(arg, "--keep-os-qos") == 0) {
      options->keep_os_qos = true;
      continue;
    }

    if (std::strcmp(arg, "--pin-pcore") == 0) {
      options->pin_pcore = true;
      continue;
    }

    if (StartsWith(arg, "--ccd=")) {
      if (!ParseCcd(arg + 6, &options->ccd)) {
        return false;
      }
      continue;
    }

    if (StartsWith(arg, "--pin-cpu=")) {
      uint32_t cpu_id = 0;
      if (!ParseDecimalCpuId(arg + 10, &cpu_id)) {
        return false;
      }
      options->pin_cpu = cpu_id;
      options->pin_cpu_set = true;
      continue;
    }

    return false;
  }

  {
    std::string pin_arg_err;
    if (!ValidatePinningArguments(options->pin_pcore,
                                  options->pin_cpu_set,
                                  options->keep_os_qos,
                                  &pin_arg_err)) {
      std::cerr << pin_arg_err << "\n";
      return false;
    }
  }

  if (options->preset_hologramworld_msr && !options->bipartite &&
      !options->fast_range && !options->compact_pilot &&
      options->hash_function_id == PerfectHashHashMultiplyShiftRFunctionId) {
    const std::array<ULONG, 3> preset_seeds =
        options->allow_assigned16
            ? std::array<ULONG, 3>{0x41AD0EDFu, 0x5F8D672Du, 0x0D09u}
            : std::array<ULONG, 3>{0xD5557D96u, 0x37BC1058u, 0x1010u};
    for (size_t i = 0; i < preset_seeds.size(); ++i) {
      if (!options->explicit_seed_set[i]) {
        options->seeds[i] = preset_seeds[i];
      }
    }
    options->seed_count = std::max(options->seed_count, size_t{3});
  }

  return true;
}

void ApplySeed3Bytes(BenchmarkOptions *options) {
  if (!options) {
    return;
  }

  if ((options->seed3_byte1_set || options->seed3_byte2_set) &&
      !options->explicit_seed_set[2]) {
    const ULONG byte1 = options->seed3_byte1_set
                            ? (options->seed3_byte1 & 0xffu)
                            : (options->seeds[2] & 0xffu);
    const ULONG byte2 = options->seed3_byte2_set
                            ? (options->seed3_byte2 & 0xffu)
                            : ((options->seeds[2] >> 8) & 0xffu);
    options->seeds[2] =
        (options->seeds[2] & ~0xffffu) | byte1 | (byte2 << 8);
    options->seed_count = std::max(options->seed_count, size_t{3});
  }
}

void NormalizeVectorOptions(BenchmarkOptions *options) {
  if (!options) {
    return;
  }

  if (options->index32x16) {
    options->index32x2 = false;
    options->index32x4 = false;
    options->index32x8 = false;
  }
  if (options->index32x8) {
    options->index32x2 = false;
    options->index32x4 = false;
  }
  if (options->index32x4) {
    options->index32x2 = false;
  }
}

void PrintUsage(const char *exe) {
  std::cout << "Usage: " << (exe ? exe : "perfecthash_benchmarks")
            << " [--keys=N] [--iterations=N] [--loops=N] [--seed=N]"
            << " [--keys-file=PATH]"
            << " [--seed1=VALUE] [--seed2=VALUE] [--seed3=VALUE]"
            << " [--seed3-byte1=VALUE] [--seed3-byte2=VALUE]"
            << " [--hash=MultiplyShiftR|MultiplyShiftRX"
            << "|Mulshrolate2RX|Mulshrolate4RX"
            << "|XorShiftMultiplyRX|MultiplyXorShiftMultiplyRX]"
            << " [--preset=hologramworld-msr]"
            << " [--graph-impl=N]"
            << " [--fixed-attempts=N] [--max-solve-time=N]"
            << " [--compare-isa] [--compare-backends]"
            << " [--compare-backends-process] [--process-iterations=N]"
            << " [--no-jit] [--jit-backend=auto|llvm|rawdog]"
            << " [--jit-max-isa=auto|avx|avx2|avx512|neon|sve|sve2]"
            << " [--no-std-map-baselines]"
            << " [--allow-assigned16]"
            << " [--bipartite] [--fast-range] [--compact-pilot]"
            << " [--prefetch-batch] [--index-batch]"
            << " [--index32x2] [--index32x4] [--index32x8] [--index32x16]"
            << " [--jit-vector-index32x2] [--jit-vector-index32x4]"
            << " [--jit-vector-index32x8]"
            << " [--pin-pcore] [--pin-cpu=N] [--ccd=auto|vcache|freq]"
            << " [--keep-os-qos]\n"
            << "On asymmetric L3, auto prefers the larger slice for tables "
               "exceeding L2, the smaller slice otherwise. --pin-cpu wins.\n"
#if defined(PH_HAS_GBENCH)
            << "Google Benchmark runs multiple table sizes on one worker. "
               "Use --ccd=vcache or --ccd=freq to choose one slice per run.\n"
#endif
            << "Note: --pin-pcore and --pin-cpu=N run lookups, JIT "
               "compilation, std::unordered_map/std::map baselines, and "
               "single-worker --compact-pilot solves on a dedicated worker "
               "thread (hard CPU affinity on Linux/Windows; "
               "QOS_CLASS_USER_INTERACTIVE P-core scheduling preference on "
               "macOS for --pin-pcore) while leaving multi-worker table "
               "solves unpinned.\n";
}

const char *JitMaxIsaToString(PERFECT_HASH_JIT_MAX_ISA_ID value) {
  switch (value) {
    case PerfectHashJitMaxIsaAuto:
      return "auto";
    case PerfectHashJitMaxIsaAvx:
      return "avx";
    case PerfectHashJitMaxIsaAvx2:
      return "avx2";
    case PerfectHashJitMaxIsaAvx512:
      return "avx512";
    case PerfectHashJitMaxIsaNeon:
      return "neon";
    case PerfectHashJitMaxIsaSve:
      return "sve";
    case PerfectHashJitMaxIsaSve2:
      return "sve2";
    default:
      return "unknown";
  }
}

const char *JitBackendToString(BenchmarkOptions::JitBackend backend) {
  switch (backend) {
    case BenchmarkOptions::JitBackend::Auto:
      return "auto";
    case BenchmarkOptions::JitBackend::Llvm:
      return "llvm";
    case BenchmarkOptions::JitBackend::RawDog:
      return "rawdog";
  }
  return "unknown";
}

std::vector<ULONG> BuildKeys(size_t count, uint64_t seed) {
  std::vector<ULONG> keys;
  keys.reserve(count);

  std::unordered_set<ULONG> seen;
  seen.reserve(count * 2);

  std::mt19937_64 rng(seed);
  while (keys.size() < count) {
    ULONG value = static_cast<ULONG>(rng());
    if (value == 0) {
      continue;
    }

    if (seen.insert(value).second) {
      keys.push_back(value);
    }
  }

  return keys;
}

template <typename Fn>
double MeasureMillis(Fn &&fn) {
  auto start = std::chrono::steady_clock::now();
  fn();
  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double, std::milli> elapsed = end - start;
  return elapsed.count();
}

std::string ResolveKeysFilePath(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  if (file) {
    return path;
  }
#ifdef PERFECTHASH_TEST_ROOT_DIR
  if (!path.empty() && path[0] != '/' &&
      (path.size() < 2 || path[1] != ':')) {
    std::string candidate = std::string(PERFECTHASH_TEST_ROOT_DIR) + "/" + path;
    std::ifstream fallback(candidate, std::ios::binary);
    if (fallback) {
      return candidate;
    }
  }
#endif
  return path;
}

bool MapHashFunctionToOnlineJit(PERFECT_HASH_HASH_FUNCTION_ID id,
                                PH_ONLINE_JIT_HASH_FUNCTION *out) {
  if (!out) {
    return false;
  }
#define PH_BENCH_MAP_ONLINE_JIT_HASH_CASE(Name) \
  case PerfectHashHash##Name##FunctionId:       \
    *out = PhOnlineJitHash##Name;               \
    return true;
  switch (id) {
    PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(
        PH_BENCH_MAP_ONLINE_JIT_HASH_CASE);
    default:
      return false;
  }
#undef PH_BENCH_MAP_ONLINE_JIT_HASH_CASE
}

bool LoadKeysFromFile(const std::string &path, std::vector<ULONG> *keys) {
  if (!keys) {
    return false;
  }

  std::ifstream file(ResolveKeysFilePath(path),
                     std::ios::binary | std::ios::ate);
  if (!file) {
    return false;
  }

  std::streamsize size = file.tellg();
  if (size <= 0 || (size % static_cast<std::streamsize>(sizeof(ULONG))) != 0) {
    return false;
  }

  keys->resize(static_cast<size_t>(size / sizeof(ULONG)));
  file.seekg(0, std::ios::beg);
  if (!file.read(reinterpret_cast<char *>(keys->data()), size)) {
    return false;
  }

  return true;
}

std::string GetExecutablePath(const char *argv0) {
#ifndef PH_WINDOWS
#if defined(__APPLE__)
  uint32_t size = 0;
  if (_NSGetExecutablePath(nullptr, &size) != 0 && size > 0) {
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) == 0) {
      path.resize(std::strlen(path.c_str()));
      return path;
    }
  }
#else
  char pathBuffer[PATH_MAX] = {};
  ssize_t length = readlink("/proc/self/exe",
                            pathBuffer,
                            static_cast<size_t>(PATH_MAX) - 1);
  if (length > 0) {
    pathBuffer[length] = '\0';
    return std::string(pathBuffer);
  }
#endif
#endif
  return argv0 ? std::string(argv0) : std::string("perfecthash_benchmarks");
}

void AppendUnsignedArg(std::vector<std::string> *args,
                       const char *name,
                       uint64_t value) {
  if (!args || !name) {
    return;
  }
  args->emplace_back(std::string(name) + "=" + std::to_string(value));
}

void AppendUlongArg(std::vector<std::string> *args,
                    const char *name,
                    ULONG value) {
  AppendUnsignedArg(args, name, static_cast<uint64_t>(value));
}

std::vector<std::string> BuildChildArgs(const BenchmarkOptions &options,
                                        const std::string &exe) {
  std::vector<std::string> args;
  args.reserve(32);
  args.push_back(exe);
  args.push_back("--process-child");

  AppendUnsignedArg(&args, "--keys", options.key_count);
  AppendUnsignedArg(&args, "--iterations", options.iterations);
  AppendUnsignedArg(&args, "--loops", options.loops);
  AppendUnsignedArg(&args, "--seed", options.seed);

  if (options.use_keys_file) {
    args.emplace_back(std::string("--keys-file=") + options.keys_file);
  }

  if (!options.hash_function_name.empty() &&
      (!options.compact_pilot || options.explicit_hash_set)) {
    args.emplace_back(std::string("--hash=") + options.hash_function_name);
  }

  if (!options.compact_pilot || options.explicit_graph_impl_set) {
    AppendUnsignedArg(&args, "--graph-impl", options.graph_impl);
  }

  if (options.seed_count > 0) {
    AppendUlongArg(&args, "--seed1", options.seeds[0]);
  }
  if (options.seed_count > 1) {
    AppendUlongArg(&args, "--seed2", options.seeds[1]);
  }
  if (options.seed_count > 2) {
    AppendUlongArg(&args, "--seed3", options.seeds[2]);
  } else {
    if (options.seed3_byte1_set) {
      AppendUlongArg(&args, "--seed3-byte1", options.seed3_byte1);
    }
    if (options.seed3_byte2_set) {
      AppendUlongArg(&args, "--seed3-byte2", options.seed3_byte2);
    }
  }

  if (options.use_fixed_attempts) {
    AppendUnsignedArg(&args, "--fixed-attempts", options.fixed_attempts);
  }
  if (options.use_max_solve_time) {
    AppendUnsignedArg(&args, "--max-solve-time", options.max_solve_time);
  }

  args.emplace_back(std::string("--jit-max-isa=") +
                    JitMaxIsaToString(options.jit_max_isa));

  if (options.allow_assigned16) {
    args.emplace_back("--allow-assigned16");
  }
  if (options.bipartite) {
    args.emplace_back("--bipartite");
  }
  if (options.fast_range) {
    args.emplace_back("--fast-range");
  }
  if (options.compact_pilot) {
    args.emplace_back("--compact-pilot");
  }
  if (options.prefetch_batch) {
    args.emplace_back("--prefetch-batch");
  }
  if (options.index_batch) {
    args.emplace_back("--index-batch");
  }

  if (options.index32x2) {
    args.emplace_back("--index32x2");
  }
  if (options.index32x4) {
    args.emplace_back("--index32x4");
  }
  if (options.index32x8) {
    args.emplace_back("--index32x8");
  }
  if (options.index32x16) {
    args.emplace_back("--index32x16");
  }
  if (options.jit_vector_index32x2) {
    args.emplace_back("--jit-vector-index32x2");
  }
  if (options.jit_vector_index32x4) {
    args.emplace_back("--jit-vector-index32x4");
  }
  if (options.jit_vector_index32x8) {
    args.emplace_back("--jit-vector-index32x8");
  }

  if (options.no_std_map_baselines) {
    args.emplace_back("--no-std-map-baselines");
  }

  if (!options.jit) {
    args.emplace_back("--no-jit");
  }

  if (options.keep_os_qos) {
    args.emplace_back("--keep-os-qos");
  }
  if (options.pin_pcore) {
    args.emplace_back("--pin-pcore");
  }
  args.emplace_back("--ccd=" + options.ccd);
  if (options.pin_cpu_set) {
    AppendUnsignedArg(&args, "--pin-cpu", options.pin_cpu);
  }

  return args;
}

int RunChildProcess(const std::vector<std::string> &args,
                    double *elapsed_ms) {
#ifdef PH_WINDOWS
  (void)args;
  (void)elapsed_ms;
  std::cerr << "Process-based benchmarks are not supported on Windows.\n";
  return 1;
#else
  if (args.empty()) {
    std::cerr << "Process benchmark args empty.\n";
    return 1;
  }

  std::vector<char *> argv;
  argv.reserve(args.size() + 1);
  for (const auto &arg : args) {
    argv.push_back(const_cast<char *>(arg.c_str()));
  }
  argv.push_back(nullptr);

  auto start = std::chrono::steady_clock::now();
  pid_t pid = fork();
  if (pid == 0) {
    execv(argv[0], argv.data());
    execvp(argv[0], argv.data());
    _exit(127);
  }
  if (pid < 0) {
    std::cerr << "Failed to fork benchmark process.\n";
    return 1;
  }

  int status = 0;
  if (waitpid(pid, &status, 0) < 0) {
    std::cerr << "Failed to wait for benchmark process.\n";
    return 1;
  }
  auto end = std::chrono::steady_clock::now();

  if (elapsed_ms) {
    std::chrono::duration<double, std::milli> elapsed = end - start;
    *elapsed_ms = elapsed.count();
  }

  if (!WIFEXITED(status)) {
    std::cerr << "Benchmark process terminated unexpectedly.\n";
    return 1;
  }

  int exit_code = WEXITSTATUS(status);
  if (exit_code != 0) {
    std::cerr << "Benchmark process exited with code " << exit_code << ".\n";
    return exit_code;
  }

  return 0;
#endif
}

bool ShouldKeepOsQos(bool keep_os_qos_flag) {
  if (keep_os_qos_flag) {
    return true;
  }
#ifdef PH_WINDOWS
  char env_buf[16] = {};
  const DWORD env_len = GetEnvironmentVariableA(
      "PERFECT_HASH_KEEP_OS_QOS", env_buf, static_cast<DWORD>(sizeof(env_buf)));
  return env_len > 0 && !(env_len == 1 && env_buf[0] == '0');
#else
  const char *env_keep = std::getenv("PERFECT_HASH_KEEP_OS_QOS");
  return env_keep && env_keep[0] != '\0' &&
         !(env_keep[0] == '0' && env_keep[1] == '\0');
#endif
}

void ConfigureBenchmarkExecutionQos(bool keep_os_qos) {
  if (ShouldKeepOsQos(keep_os_qos)) {
    return;
  }

#ifdef PH_WINDOWS
  PhEnableCliExecutionSpeedHighQos();
#endif
}

#if defined(__linux__)
bool TryReadLinuxSysfsUint64(const std::string &path, uint64_t *val_out) {
  if (!val_out) {
    return false;
  }
  std::ifstream f(path);
  if (!f) {
    return false;
  }
  uint64_t val = 0;
  if (!(f >> val)) {
    return false;
  }
  *val_out = val;
  return true;
}

std::string TrimAsciiWhitespace(std::string_view sv) {
  size_t b = 0;
  while (b < sv.size() &&
         (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) {
    ++b;
  }
  size_t e = sv.size();
  while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' ||
                   sv[e - 1] == '\n')) {
    --e;
  }
  return std::string(sv.substr(b, e - b));
}

bool TryReadLinuxSysfsString(const std::string &path, std::string *val_out) {
  if (!val_out) {
    return false;
  }
  std::ifstream f(path);
  if (!f) {
    return false;
  }
  std::string line;
  if (!std::getline(f, line)) {
    return false;
  }
  *val_out = TrimAsciiWhitespace(line);
  return !val_out->empty();
}

bool TryParseLinuxCpuListFile(const std::string &path,
                              std::unordered_set<int> *cpus_out) {
  if (!cpus_out) {
    return false;
  }
  std::string line;
  if (!TryReadLinuxSysfsString(path, &line)) {
    return false;
  }
  bool any_parsed = false;
  size_t pos = 0;
  while (pos < line.size()) {
    size_t comma = line.find(',', pos);
    std::string token = TrimAsciiWhitespace(
        comma == std::string::npos
            ? std::string_view(line).substr(pos)
            : std::string_view(line).substr(pos, comma - pos));
    if (!token.empty()) {
      size_t dash = token.find('-');
      uint64_t lo = 0;
      uint64_t hi = 0;
      if (dash == std::string::npos) {
        if (!ParseUnsigned(token.c_str(), &lo) || lo > 1048576ULL) {
          return false;
        }
        hi = lo;
      } else {
        std::string lo_s = token.substr(0, dash);
        std::string hi_s = token.substr(dash + 1);
        if (!ParseUnsigned(lo_s.c_str(), &lo) ||
            !ParseUnsigned(hi_s.c_str(), &hi) || lo > hi || hi > 1048576ULL) {
          return false;
        }
      }
      for (uint64_t c = lo; c <= hi; ++c) {
        cpus_out->insert(static_cast<int>(c));
      }
      any_parsed = true;
    }
    if (comma == std::string::npos) {
      break;
    }
    pos = comma + 1;
  }
  return any_parsed;
}

bool ContainsWhitespaceToken(std::string_view text, std::string_view needle) {
  size_t i = 0;
  while (i < text.size()) {
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) {
      ++i;
    }
    size_t start = i;
    while (i < text.size() && text[i] != ' ' && text[i] != '\t') {
      ++i;
    }
    if (i > start && text.substr(start, i - start) == needle) {
      return true;
    }
  }
  return false;
}

bool IsLinuxAllowedCpuSetHomogeneousFromProcCpuinfo(
    const std::vector<int> &allowed_cpus, bool asymmetric_l3) {
  if (allowed_cpus.size() <= 1) {
    return true;
  }
  {
    std::string dummy;
    if (TryReadLinuxSysfsString("/sys/devices/cpu_atom/cpus", &dummy) ||
        TryReadLinuxSysfsString("/sys/devices/cpu_lowpower/cpus", &dummy)) {
      return false;
    }
  }

  std::ifstream f("/proc/cpuinfo");
  if (!f) {
    return false;
  }

  std::unordered_set<int> allowed_set(allowed_cpus.begin(), allowed_cpus.end());
  std::unordered_map<int, std::string> sig_by_cpu;

  int cur_proc = -1;
  std::string vendor_id;
  std::string cpu_family;
  std::string model;
  std::string arm_impl;
  std::string arm_arch;
  std::string arm_variant;
  std::string arm_part;
  std::string riscv_isa;
  std::string riscv_uarch;
  bool saw_hybrid_flag = false;

  auto flush_stanza = [&]() -> bool {
    if (cur_proc >= 0 && allowed_set.count(cur_proc) != 0) {
      if (saw_hybrid_flag) {
        return false;
      }
      const bool has_x86_id = !vendor_id.empty() && !model.empty();
      const bool has_arm_id = !arm_impl.empty() && !arm_part.empty();
      const bool has_riscv_id = !riscv_isa.empty() || !riscv_uarch.empty();
      if (!has_x86_id && !has_arm_id && !has_riscv_id) {
        return false;
      }
      const std::string cache_base =
          "/sys/devices/system/cpu/cpu" + std::to_string(cur_proc) + "/cache";
      std::string l2_size;
      std::string l3_size;
      (void)TryReadLinuxSysfsString(cache_base + "/index2/size", &l2_size);
      // An asymmetric L3 can span cores of the same type.
      if (!asymmetric_l3) {
        (void)TryReadLinuxSysfsString(cache_base + "/index3/size", &l3_size);
      }

      std::string sig = vendor_id + "|" + cpu_family + "|" + model + "|" +
                        arm_impl + "|" + arm_arch + "|" + arm_variant + "|" +
                        arm_part + "|" + riscv_isa + "|" + riscv_uarch + "|" +
                        l2_size + "|" + l3_size;
      sig_by_cpu[cur_proc] = std::move(sig);
    }
    cur_proc = -1;
    vendor_id.clear();
    cpu_family.clear();
    model.clear();
    arm_impl.clear();
    arm_arch.clear();
    arm_variant.clear();
    arm_part.clear();
    riscv_isa.clear();
    riscv_uarch.clear();
    saw_hybrid_flag = false;
    return true;
  };

  std::string line;
  while (std::getline(f, line)) {
    std::string trimmed = TrimAsciiWhitespace(line);
    if (trimmed.empty()) {
      if (!flush_stanza()) {
        return false;
      }
      continue;
    }
    size_t colon = line.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    std::string key =
        TrimAsciiWhitespace(std::string_view(line).substr(0, colon));
    std::string val =
        TrimAsciiWhitespace(std::string_view(line).substr(colon + 1));
    if (key == "processor") {
      if (cur_proc >= 0) {
        if (!flush_stanza()) {
          return false;
        }
      }
      uint64_t p = 0;
      if (ParseUnsigned(val.c_str(), &p) && p <= 1048576ULL) {
        cur_proc = static_cast<int>(p);
      } else {
        cur_proc = -1;
      }
    } else if (key == "vendor_id") {
      vendor_id = std::move(val);
    } else if (key == "cpu family") {
      cpu_family = std::move(val);
    } else if (key == "model") {
      model = std::move(val);
    } else if (key == "CPU implementer") {
      arm_impl = std::move(val);
    } else if (key == "CPU architecture") {
      arm_arch = std::move(val);
    } else if (key == "CPU variant") {
      arm_variant = std::move(val);
    } else if (key == "CPU part") {
      arm_part = std::move(val);
    } else if (key == "isa") {
      riscv_isa = std::move(val);
    } else if (key == "uarch") {
      riscv_uarch = std::move(val);
    } else if (key == "flags" || key == "Features") {
      if (ContainsWhitespaceToken(val, "hybrid")) {
        saw_hybrid_flag = true;
      }
    }
  }
  if (!flush_stanza()) {
    return false;
  }

  if (sig_by_cpu.size() != allowed_set.size()) {
    return false;
  }
  const std::string &ref_sig = sig_by_cpu[allowed_cpus.front()];
  for (int cpu : allowed_cpus) {
    auto it = sig_by_cpu.find(cpu);
    if (it == sig_by_cpu.end() || it->second != ref_sig) {
      return false;
    }
  }
  return true;
}

#if defined(__x86_64__) || defined(__i386__)
// AMD reports heterogeneous cores at the topology level that contains
// both types. Different boost clocks alone on X3D do not imply a hybrid.
constexpr unsigned kAmdExtendedTopology = 0x80000026u;

bool HasAmdHybridCores() {
  if (__get_cpuid_max(0x80000000u, nullptr) < kAmdExtendedTopology) {
    return false;
  }
  for (unsigned level = 0; level < 4; ++level) {
    unsigned eax, ebx, ecx, edx;
    __cpuid_count(kAmdExtendedTopology, level, eax, ebx, ecx, edx);
    if (!(ebx & 0xffffu)) {
      break;
    }
    if (eax & (1u << 30)) {
      return true;
    }
  }
  return false;
}

bool QueryX86HybridCpuSupport(bool *can_query_native_model_id_out) {
  if (can_query_native_model_id_out) {
    *can_query_native_model_id_out = false;
  }
  const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf < 7u) {
    return false;
  }
  unsigned int eax = 0;
  unsigned int ebx = 0;
  unsigned int ecx = 0;
  unsigned int edx = 0;
  if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
    return false;
  }
  const bool is_hybrid = (edx & (1u << 15)) != 0u;
  if (is_hybrid && can_query_native_model_id_out) {
    *can_query_native_model_id_out = (max_leaf >= 0x1au);
  }
  return is_hybrid;
}
#endif

struct LinuxCpuMask {
  cpu_set_t *ptr = nullptr;
  size_t bytes = 0;
  int num_cpus = 0;

  LinuxCpuMask() = default;
  ~LinuxCpuMask() { Reset(); }
  LinuxCpuMask(const LinuxCpuMask &) = delete;
  LinuxCpuMask &operator=(const LinuxCpuMask &) = delete;

  bool Allocate(int cpus) {
    Reset();
    ptr = CPU_ALLOC(cpus);
    if (!ptr) {
      return false;
    }
    num_cpus = cpus;
    bytes = CPU_ALLOC_SIZE(cpus);
    CPU_ZERO_S(bytes, ptr);
    return true;
  }

  bool CopyFrom(const LinuxCpuMask &other) {
    if (!other.ptr || other.num_cpus <= 0) {
      Reset();
      return false;
    }
    if (!Allocate(other.num_cpus)) {
      return false;
    }
    std::memcpy(ptr, other.ptr, bytes);
    return true;
  }

  void Reset() {
    if (ptr) {
      CPU_FREE(ptr);
      ptr = nullptr;
      bytes = 0;
      num_cpus = 0;
    }
  }
};

bool QueryLinuxThreadAffinity(LinuxCpuMask *mask_out) {
  if (!mask_out) {
    return false;
  }
  for (int cpus = 1024; cpus <= 1048576; cpus *= 2) {
    if (!mask_out->Allocate(cpus)) {
      return false;
    }
    if (sched_getaffinity(0, mask_out->bytes, mask_out->ptr) == 0) {
      return true;
    }
    if (errno != EINVAL) {
      mask_out->Reset();
      return false;
    }
  }
  mask_out->Reset();
  return false;
}
#endif

struct CacheInventory {
  RTL_CACHE_TOPOLOGY topology{};
  std::vector<RTL_PROCESSOR_CACHE> processors;

  CacheInventory() {
#ifdef PH_WINDOWS
    processors.resize(static_cast<size_t>(GetActiveProcessorGroupCount()) * 64);
#elif defined(__linux__)
    LinuxCpuMask mask;
    if (QueryLinuxThreadAffinity(&mask)) {
      processors.resize(static_cast<size_t>(mask.num_cpus));
    }
#endif
    PhRtlQueryCacheTopology(&topology, processors.data(), processors.size());
  }

  RTL_PROCESSOR_CACHE At(size_t number, size_t group = 0) const {
    const size_t index = group * 64 + number;
    return index < processors.size() ? processors[index] : RTL_PROCESSOR_CACHE{};
  }

  bool asymmetric() const { return RtlHasAsymmetricL3Cache(&topology) != 0; }
};

const CacheInventory &CpuCaches() {
  static const CacheInventory caches;
  return caches;
}

std::string DescribeLookupCpu(bool pinned) {
  const auto &caches = CpuCaches();
  const auto &summary = caches.topology;
  RTL_PROCESSOR_CACHE cache{};
  std::ostringstream out;
#ifdef __APPLE__
  out << (pinned ? "P-core QoS preference, CPU " : "Sampled CPU ");
#else
  out << (pinned ? "Pinned CPU " : "Sampled CPU ");
#endif
#ifdef PH_WINDOWS
  PROCESSOR_NUMBER cpu{};
  GetCurrentProcessorNumberEx(&cpu);
  cache = caches.At(cpu.Number, cpu.Group);
  out << cpu.Group << ":" << static_cast<unsigned>(cpu.Number);
#elif defined(__linux__)
  const int cpu = sched_getcpu();
  if (cpu >= 0) {
    cache = caches.At(static_cast<size_t>(cpu));
    out << cpu;
  } else {
    out << "unknown";
  }
#else
  out << "unknown";
#endif
  auto capacity = [&](const char *name, ULONG bytes) {
    out << ", " << name << " ";
    if (bytes >= 1048576 && bytes % 1048576 == 0) {
      out << bytes / 1048576 << " MiB";
    } else if (bytes) {
      out << bytes / 1024 << " KiB";
    } else {
      out << "unknown";
    }
  };
  capacity("L1d", cache.L1Data);
  capacity("L2", cache.L2);
  capacity("L3 slice", cache.L3);
  if (caches.asymmetric()) {
    out << " [asymmetric L3: " << summary.L3MinSliceSizeInBytes / 1048576.0
        << ".." << summary.L3MaxSliceSizeInBytes / 1048576.0 << " MiB]";
  }
  return out.str();
}

struct PinnedWorkerAffinitySnapshot {
#if defined(__linux__)
  LinuxCpuMask initial_mask;
  LinuxCpuMask pinned_mask;
  pthread_t worker_tid{};
  bool valid = false;
#endif
};

#ifdef PH_WINDOWS
struct WinCpuSetEntry {
  ULONG Size;
  ULONG Type;
  ULONG Id;
  USHORT Group;
  BYTE LogicalProcessorIndex;
  BYTE CoreIndex;
  BYTE LastLevelCacheIndex;
  BYTE NumaNodeIndex;
  BYTE EfficiencyClass;
  BYTE AllFlags;
  BYTE SchedulingClass;
  BYTE Reserved[3];
  ULONGLONG AllocationTag;
};

struct WinProcessorNumber {
  WORD Group;
  BYTE Number;
  BYTE Reserved;
};
static_assert(sizeof(WinProcessorNumber) == 4, "PROCESSOR_NUMBER ABI mismatch");

constexpr unsigned kWinAffinityBits =
    static_cast<unsigned>(sizeof(KAFFINITY) * 8u);
constexpr unsigned kWinDwordPtrBits =
    static_cast<unsigned>(sizeof(DWORD_PTR) * 8u);

bool QueryWindowsSystemCpuSetBuffer(std::vector<BYTE> *buffer_out,
                                    ULONG *bytes_out,
                                    bool *has_api_out,
                                    std::string *error_out) {
  if (buffer_out) {
    buffer_out->clear();
  }
  if (bytes_out) {
    *bytes_out = 0;
  }
  if (has_api_out) {
    *has_api_out = false;
  }
  using GetSystemCpuSetInformationFn =
      BOOL(WINAPI *)(PVOID, ULONG, PULONG, HANDLE, ULONG);

  HMODULE kernel_mod = GetModuleHandleW(L"kernel32.dll");
  if (!kernel_mod) {
    kernel_mod = GetModuleHandleW(L"KernelBase.dll");
  }
  if (!kernel_mod) {
    if (error_out) {
      *error_out = "Unable to resolve kernel32.dll for CPU pinning.";
    }
    return false;
  }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4191)
#endif
  auto get_cpu_sets = reinterpret_cast<GetSystemCpuSetInformationFn>(
      GetProcAddress(kernel_mod, "GetSystemCpuSetInformation"));
#ifdef _MSC_VER
#pragma warning(pop)
#endif

  if (!get_cpu_sets) {
    return true;
  }
  if (has_api_out) {
    *has_api_out = true;
  }

  ULONG buf_bytes = 0;
  (void)get_cpu_sets(nullptr, 0, &buf_bytes, GetCurrentProcess(), 0);
  std::vector<BYTE> local_buf;
  bool have_cpu_sets = false;
  for (int attempt = 0; attempt < 4 && buf_bytes > 0; ++attempt) {
    local_buf.resize(buf_bytes);
    ULONG returned_bytes = 0;
    if (get_cpu_sets(local_buf.data(),
                     buf_bytes,
                     &returned_bytes,
                     GetCurrentProcess(),
                     0)) {
      buf_bytes = returned_bytes;
      have_cpu_sets = true;
      break;
    }
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || returned_bytes == 0) {
      break;
    }
    buf_bytes = returned_bytes;
  }

  if (!have_cpu_sets || buf_bytes == 0) {
    if (error_out) {
      *error_out = "GetSystemCpuSetInformation failed on Windows.";
    }
    return false;
  }

  local_buf.resize(buf_bytes);
  if (buffer_out) {
    *buffer_out = std::move(local_buf);
  }
  if (bytes_out) {
    *bytes_out = buf_bytes;
  }
  return true;
}
#endif

struct BenchmarkCallerCpuPolicy {
#ifdef PH_WINDOWS
  std::vector<ULONG> thread_set_ids;
  std::vector<ULONG> process_set_ids;
  std::vector<USHORT> process_groups;
  std::vector<BYTE> cpu_set_buffer;
  GROUP_AFFINITY caller_ga{};
  DWORD_PTR proc_mask = 0;
  DWORD_PTR sys_mask = 0;
  WORD active_group_count = 1;
  bool has_cpu_sets_api = false;
  bool has_caller_ga = false;
  bool caller_group_bound = false;
  bool has_proc_mask = false;
  bool query_failed = false;
  std::string query_error;
#endif
};

BenchmarkCallerCpuPolicy CaptureCallerCpuPolicy() {
  BenchmarkCallerCpuPolicy policy;
#ifdef PH_WINDOWS
  using GetProcessDefaultCpuSetsFn =
      BOOL(WINAPI *)(HANDLE, PULONG, ULONG, PULONG);
  using GetThreadSelectedCpuSetsFn =
      BOOL(WINAPI *)(HANDLE, PULONG, ULONG, PULONG);
  using GetProcessGroupAffinityFn = BOOL(WINAPI *)(HANDLE, PUSHORT, PUSHORT);
  using GetThreadGroupAffinityFn = BOOL(WINAPI *)(HANDLE, PGROUP_AFFINITY);
  using GetActiveProcessorGroupCountFn = WORD(WINAPI *)();
  using GetThreadIdealProcessorExFn =
      BOOL(WINAPI *)(HANDLE, WinProcessorNumber *);
  using SetThreadIdealProcessorExFn = BOOL(WINAPI *)(
      HANDLE, const WinProcessorNumber *, WinProcessorNumber *);

  HMODULE kernel_mod = GetModuleHandleW(L"kernel32.dll");
  if (!kernel_mod) {
    kernel_mod = GetModuleHandleW(L"KernelBase.dll");
  }
  if (!kernel_mod) {
    policy.query_failed = true;
    policy.query_error = "Unable to resolve kernel32.dll for CPU pinning.";
    return policy;
  }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4191)
#endif
  auto get_default_sets = reinterpret_cast<GetProcessDefaultCpuSetsFn>(
      GetProcAddress(kernel_mod, "GetProcessDefaultCpuSets"));
  auto get_thread_sets = reinterpret_cast<GetThreadSelectedCpuSetsFn>(
      GetProcAddress(kernel_mod, "GetThreadSelectedCpuSets"));
  auto get_proc_groups = reinterpret_cast<GetProcessGroupAffinityFn>(
      GetProcAddress(kernel_mod, "GetProcessGroupAffinity"));
  auto get_thread_ga = reinterpret_cast<GetThreadGroupAffinityFn>(
      GetProcAddress(kernel_mod, "GetThreadGroupAffinity"));
  auto get_active_groups = reinterpret_cast<GetActiveProcessorGroupCountFn>(
      GetProcAddress(kernel_mod, "GetActiveProcessorGroupCount"));
  auto get_ideal_proc = reinterpret_cast<GetThreadIdealProcessorExFn>(
      GetProcAddress(kernel_mod, "GetThreadIdealProcessorEx"));
  auto set_ideal_proc = reinterpret_cast<SetThreadIdealProcessorExFn>(
      GetProcAddress(kernel_mod, "SetThreadIdealProcessorEx"));
#ifdef _MSC_VER
#pragma warning(pop)
#endif

  if (get_active_groups) {
    const WORD groups = get_active_groups();
    if (groups > 0) {
      policy.active_group_count = groups;
    }
  }

  if (get_thread_sets) {
    ULONG required_ids = 0;
    if (!get_thread_sets(GetCurrentThread(), nullptr, 0, &required_ids)) {
      if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        policy.query_failed = true;
        policy.query_error = "GetThreadSelectedCpuSets size query failed.";
        return policy;
      }
    }
    for (int attempt = 0; attempt < 4 && required_ids > 0; ++attempt) {
      policy.thread_set_ids.resize(required_ids);
      ULONG returned_ids = 0;
      if (get_thread_sets(GetCurrentThread(),
                          policy.thread_set_ids.data(),
                          required_ids,
                          &returned_ids)) {
        policy.thread_set_ids.resize(returned_ids);
        required_ids = 0;
        break;
      }
      if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || returned_ids == 0) {
        policy.query_failed = true;
        policy.query_error = "GetThreadSelectedCpuSets query failed.";
        return policy;
      }
      required_ids = returned_ids;
    }
    if (required_ids > 0) {
      policy.query_failed = true;
      policy.query_error = "GetThreadSelectedCpuSets retry limit exceeded.";
      return policy;
    }
  }

  if (get_default_sets) {
    ULONG required_ids = 0;
    if (!get_default_sets(GetCurrentProcess(), nullptr, 0, &required_ids)) {
      if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        policy.query_failed = true;
        policy.query_error = "GetProcessDefaultCpuSets size query failed.";
        return policy;
      }
    }
    for (int attempt = 0; attempt < 4 && required_ids > 0; ++attempt) {
      policy.process_set_ids.resize(required_ids);
      ULONG returned_ids = 0;
      if (get_default_sets(GetCurrentProcess(),
                           policy.process_set_ids.data(),
                           required_ids,
                           &returned_ids)) {
        policy.process_set_ids.resize(returned_ids);
        required_ids = 0;
        break;
      }
      if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || returned_ids == 0) {
        policy.query_failed = true;
        policy.query_error = "GetProcessDefaultCpuSets query failed.";
        return policy;
      }
      required_ids = returned_ids;
    }
    if (required_ids > 0) {
      policy.query_failed = true;
      policy.query_error = "GetProcessDefaultCpuSets retry limit exceeded.";
      return policy;
    }
  }

  if (get_proc_groups) {
    USHORT group_count = 0;
    if (!get_proc_groups(GetCurrentProcess(), &group_count, nullptr)) {
      if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        policy.query_failed = true;
        policy.query_error = "GetProcessGroupAffinity size query failed.";
        return policy;
      }
    }
    for (int attempt = 0; attempt < 4 && group_count > 0; ++attempt) {
      policy.process_groups.resize(group_count);
      USHORT cap = group_count;
      if (get_proc_groups(
              GetCurrentProcess(), &cap, policy.process_groups.data())) {
        policy.process_groups.resize(cap);
        group_count = 0;
        break;
      }
      if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || cap == 0) {
        policy.query_failed = true;
        policy.query_error = "GetProcessGroupAffinity query failed.";
        return policy;
      }
      group_count = cap;
    }
    if (group_count > 0) {
      policy.query_failed = true;
      policy.query_error = "GetProcessGroupAffinity retry limit exceeded.";
      return policy;
    }
  }

  if (get_thread_ga) {
    if (get_thread_ga(GetCurrentThread(), &policy.caller_ga) == 0 ||
        policy.caller_ga.Mask == 0) {
      policy.query_failed = true;
      policy.query_error = "GetThreadGroupAffinity query failed.";
      return policy;
    }
    policy.has_caller_ga = true;
  }

  if (GetProcessAffinityMask(
          GetCurrentProcess(), &policy.proc_mask, &policy.sys_mask) != 0) {
    policy.has_proc_mask = true;
  } else if (policy.active_group_count <= 1 &&
             policy.process_groups.size() <= 1) {
    policy.query_failed = true;
    policy.query_error = "GetProcessAffinityMask query failed.";
    return policy;
  }

  ULONG cpu_set_bytes = 0;
  if (!QueryWindowsSystemCpuSetBuffer(&policy.cpu_set_buffer,
                                      &cpu_set_bytes,
                                      &policy.has_cpu_sets_api,
                                      &policy.query_error)) {
    policy.query_failed = true;
    return policy;
  }

  if (policy.has_cpu_sets_api && policy.has_caller_ga &&
      policy.caller_ga.Mask != 0 && cpu_set_bytes > 0) {
    std::unordered_map<USHORT, KAFFINITY> full_group_masks;
    bool have_other_group_probe = false;
    WinProcessorNumber probe_proc{};
    const std::vector<ULONG> &effective_set_ids =
        !policy.thread_set_ids.empty() ? policy.thread_set_ids
                                       : policy.process_set_ids;

    ULONG scan_off = 0;
    while (scan_off + sizeof(WinCpuSetEntry) <= cpu_set_bytes) {
      const auto *entry = reinterpret_cast<const WinCpuSetEntry *>(
          policy.cpu_set_buffer.data() + scan_off);
      if (entry->Size == 0 || scan_off + entry->Size > cpu_set_bytes) {
        break;
      }
      if (entry->Type == 0 &&
          entry->LogicalProcessorIndex < kWinAffinityBits) {
        full_group_masks[entry->Group] |=
            (static_cast<KAFFINITY>(1) << entry->LogicalProcessorIndex);
        if (!have_other_group_probe &&
            entry->Group != policy.caller_ga.Group) {
          bool other_ok = true;
          if ((entry->AllFlags & 0x2u) != 0u &&
              (entry->AllFlags & 0x4u) == 0u) {
            other_ok = false;
          }
          if (other_ok && !effective_set_ids.empty()) {
            other_ok = std::find(effective_set_ids.begin(),
                                 effective_set_ids.end(),
                                 entry->Id) != effective_set_ids.end();
          }
          if (other_ok && !policy.process_groups.empty()) {
            other_ok = std::find(policy.process_groups.begin(),
                                 policy.process_groups.end(),
                                 entry->Group) != policy.process_groups.end();
          }
          if (other_ok) {
            probe_proc.Group = entry->Group;
            probe_proc.Number = entry->LogicalProcessorIndex;
            probe_proc.Reserved = 0;
            have_other_group_probe = true;
          }
        }
      }
      scan_off += entry->Size;
    }

    const auto fg_it = full_group_masks.find(policy.caller_ga.Group);
    const KAFFINITY full_caller_group_mask =
        (fg_it != full_group_masks.end()) ? fg_it->second : 0;
    if (full_caller_group_mask != 0 &&
        (policy.caller_ga.Mask & full_caller_group_mask) !=
            full_caller_group_mask) {
      policy.caller_group_bound = true;
    } else if (have_other_group_probe) {
      // On multi-group Windows 11 systems, GetThreadGroupAffinity reports a
      // full single-group mask both for unrestricted threads and for threads
      // explicitly bound to one full group via SetThreadGroupAffinity. Probe
      // KTHREAD.UserAffinity via SetThreadIdealProcessorEx across groups and
      // restore the original ideal processor immediately if permitted.
      WinProcessorNumber orig_ideal{};
      if (!get_ideal_proc || !set_ideal_proc ||
          !get_ideal_proc(GetCurrentThread(), &orig_ideal)) {
        policy.caller_group_bound = true;
      } else if (orig_ideal.Group == policy.caller_ga.Group) {
        if (set_ideal_proc(GetCurrentThread(), &probe_proc, nullptr)) {
          if (!set_ideal_proc(GetCurrentThread(), &orig_ideal, nullptr)) {
            policy.query_failed = true;
            policy.query_error =
                "Failed to restore caller thread ideal processor on Windows.";
            return policy;
          }
        } else {
          policy.caller_group_bound = true;
        }
      }
    }
  }
#endif
  return policy;
}

#ifdef PH_WINDOWS
using WinPermittedCpu = PH_WIN_PERMITTED_CPU;

bool EnumeratePermittedWindowsCpus(const BenchmarkCallerCpuPolicy &policy,
                                   std::vector<WinPermittedCpu> *out,
                                   bool *has_cpu_sets_api_out,
                                   std::string *error_out) {
  if (out) {
    out->clear();
  }
  if (has_cpu_sets_api_out) {
    *has_cpu_sets_api_out = false;
  }
  if (policy.query_failed) {
    if (error_out) {
      *error_out = policy.query_error;
    }
    return false;
  }

  if (!policy.has_cpu_sets_api) {
    return true;
  }
  if (has_cpu_sets_api_out) {
    *has_cpu_sets_api_out = true;
  }

  const ULONG buf_bytes = static_cast<ULONG>(policy.cpu_set_buffer.size());
  if (buf_bytes == 0) {
    if (error_out) {
      *error_out = "GetSystemCpuSetInformation failed on Windows.";
    }
    return false;
  }

  const bool single_group_proc_restricted =
      policy.has_proc_mask && policy.proc_mask != 0 &&
      policy.proc_mask != policy.sys_mask;
  const std::vector<ULONG> &effective_set_ids =
      !policy.thread_set_ids.empty() ? policy.thread_set_ids
                                     : policy.process_set_ids;

  uint32_t flat_idx = 0;
  ULONG off = 0;
  while (off + sizeof(WinCpuSetEntry) <= buf_bytes) {
    const auto *entry = reinterpret_cast<const WinCpuSetEntry *>(
        policy.cpu_set_buffer.data() + off);
    if (entry->Size == 0 || off + entry->Size > buf_bytes) {
      break;
    }
    if (entry->Type == 0) {
      const uint32_t cur_flat = flat_idx++;
      bool permitted = (entry->LogicalProcessorIndex < kWinAffinityBits);
      if (permitted && (entry->AllFlags & 0x2u) != 0u &&
          (entry->AllFlags & 0x4u) == 0u) {
        permitted = false;
      }
      if (permitted && !effective_set_ids.empty()) {
        permitted = std::find(effective_set_ids.begin(),
                              effective_set_ids.end(),
                              entry->Id) != effective_set_ids.end();
      }
      if (permitted && !policy.process_groups.empty()) {
        permitted = std::find(policy.process_groups.begin(),
                              policy.process_groups.end(),
                              entry->Group) != policy.process_groups.end();
      }
      if (permitted && policy.caller_group_bound) {
        if (entry->Group != policy.caller_ga.Group ||
            (policy.caller_ga.Mask &
             (static_cast<KAFFINITY>(1) << entry->LogicalProcessorIndex)) ==
                0) {
          permitted = false;
        }
      }
      if (permitted && single_group_proc_restricted) {
        const USHORT allowed_group = policy.has_caller_ga
                                         ? policy.caller_ga.Group
                                         : static_cast<USHORT>(0);
        if (entry->Group != allowed_group ||
            entry->LogicalProcessorIndex >= kWinDwordPtrBits ||
            (policy.proc_mask &
             (static_cast<DWORD_PTR>(1) << entry->LogicalProcessorIndex)) ==
                0) {
          permitted = false;
        }
      }
      if (permitted && out) {
        out->push_back({cur_flat,
                        entry->Group,
                        entry->LogicalProcessorIndex,
                        entry->EfficiencyClass,
                        entry->SchedulingClass});
      }
    }
    off += entry->Size;
  }
  return true;
}
#endif

bool PinCurrentWorkerThread(const BenchmarkCallerCpuPolicy &policy,
                            bool pin_pcore,
                            bool pin_cpu_set,
                            uint32_t pin_cpu,
                            bool keep_os_qos,
                            uint64_t working_set,
                            PinnedWorkerAffinitySnapshot *snapshot_out,
                            std::string *error_out) {
  (void)working_set;
  if (!pin_pcore && !pin_cpu_set) {
    return true;
  }
  if (!ValidatePinningArguments(pin_pcore, pin_cpu_set, keep_os_qos, error_out)) {
    return false;
  }

#ifdef PH_WINDOWS
  (void)keep_os_qos;
  (void)snapshot_out;
  using SetThreadGroupAffinityFn =
      BOOL(WINAPI *)(HANDLE, const GROUP_AFFINITY *, PGROUP_AFFINITY);

  HMODULE kernel_mod = GetModuleHandleW(L"kernel32.dll");
  if (!kernel_mod) {
    kernel_mod = GetModuleHandleW(L"KernelBase.dll");
  }
  if (!kernel_mod) {
    if (error_out) {
      *error_out = "Unable to resolve kernel32.dll for CPU pinning.";
    }
    return false;
  }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4191)
#endif
  auto set_thread_ga = reinterpret_cast<SetThreadGroupAffinityFn>(
      GetProcAddress(kernel_mod, "SetThreadGroupAffinity"));
#ifdef _MSC_VER
#pragma warning(pop)
#endif

  std::vector<WinPermittedCpu> candidates;
  bool has_cpu_sets_api = false;
  if (!EnumeratePermittedWindowsCpus(
          policy, &candidates, &has_cpu_sets_api, error_out)) {
    return false;
  }

  if (has_cpu_sets_api) {
    if (!set_thread_ga) {
      if (error_out) {
        *error_out = "SetThreadGroupAffinity unavailable on Windows.";
      }
      return false;
    }

    const WinPermittedCpu *chosen = nullptr;
    if (pin_cpu_set) {
      for (const auto &c : candidates) {
        if (c.FlatIndex == pin_cpu) {
          chosen = &c;
          break;
        }
      }
      if (!chosen) {
        if (error_out) {
          *error_out =
              "Requested --pin-cpu=" + std::to_string(pin_cpu) +
              " is out of range or excluded by process/thread affinity.";
        }
        return false;
      }
    } else if (!candidates.empty() && CpuCaches().asymmetric()) {
      const auto &caches = CpuCaches();
      std::vector<RTL_AFFINITY_CANDIDATE> ranked;
      for (const auto &cpu : candidates) {
        ranked.push_back({cpu.Efficiency, cpu.Scheduling, cpu.Group, cpu.LpIndex,
                          caches.At(cpu.LpIndex, cpu.Group).L3, TRUE});
      }
      const auto *best = RtlSelectPreferredAffinityForWorkingSet(
          &caches.topology, ranked.data(), ranked.size(), working_set);
      if (best) {
        chosen = &candidates[static_cast<size_t>(best - ranked.data())];
      }
    } else if (!candidates.empty()) {
      chosen = PhSelectBestWindowsPcore(candidates.data(), candidates.size());
    }

    if (!chosen) {
      if (error_out) {
        *error_out =
            "Unable to select a permitted performance core on Windows.";
      }
      return false;
    }

    GROUP_AFFINITY target_ga{};
    target_ga.Group = chosen->Group;
    target_ga.Mask = static_cast<KAFFINITY>(1) << chosen->LpIndex;
    if (!set_thread_ga(GetCurrentThread(), &target_ga, nullptr)) {
      if (error_out) {
        *error_out = "SetThreadGroupAffinity failed.";
      }
      return false;
    }
    return true;
  }

  const bool single_group_unrestricted_cpu_sets =
      policy.active_group_count == 1 && policy.thread_set_ids.empty() &&
      policy.process_set_ids.empty() &&
      (policy.process_groups.empty() ||
       (policy.process_groups.size() == 1 && policy.process_groups[0] == 0)) &&
      (!policy.has_caller_ga || policy.caller_ga.Group == 0);
  if (pin_cpu_set && single_group_unrestricted_cpu_sets) {
    const bool in_mask_range =
        pin_cpu < kWinDwordPtrBits && pin_cpu < kWinAffinityBits;
    const DWORD_PTR target_mask =
        in_mask_range ? (static_cast<DWORD_PTR>(1) << pin_cpu) : 0;
    const bool caller_allows =
        !policy.has_caller_ga || policy.caller_ga.Mask == 0 ||
        (policy.caller_ga.Mask & static_cast<KAFFINITY>(target_mask)) != 0;
    const bool proc_allows =
        !policy.has_proc_mask || policy.proc_mask == 0 ||
        (policy.proc_mask & target_mask) != 0;
    if (!in_mask_range || !caller_allows || !proc_allows ||
        !SetThreadAffinityMask(GetCurrentThread(), target_mask)) {
      if (error_out) {
        *error_out = "SetThreadAffinityMask failed for --pin-cpu=" +
                     std::to_string(pin_cpu) + ".";
      }
      return false;
    }
    return true;
  }

  if (error_out) {
    *error_out =
        "Unable to select or pin a permitted performance core on Windows.";
  }
  return false;

#elif defined(__linux__)
  (void)policy;
  (void)keep_os_qos;
  LinuxCpuMask allowed_mask;
  if (!QueryLinuxThreadAffinity(&allowed_mask)) {
    if (error_out) {
      *error_out = "sched_getaffinity failed.";
    }
    return false;
  }

  int chosen_cpu = -1;
  if (pin_cpu_set) {
    if (pin_cpu >= static_cast<uint32_t>(allowed_mask.num_cpus) ||
        !CPU_ISSET_S(static_cast<int>(pin_cpu),
                     allowed_mask.bytes,
                     allowed_mask.ptr)) {
      if (error_out) {
        *error_out = "Requested --pin-cpu=" + std::to_string(pin_cpu) +
                     " is out of range or excluded by current cpuset.";
      }
      return false;
    }
    chosen_cpu = static_cast<int>(pin_cpu);
  } else {
    std::vector<int> allowed_cpus;
    for (int cpu = 0; cpu < allowed_mask.num_cpus; ++cpu) {
      if (CPU_ISSET_S(cpu, allowed_mask.bytes, allowed_mask.ptr)) {
        allowed_cpus.push_back(cpu);
      }
    }
    if (allowed_cpus.empty()) {
      if (error_out) {
        *error_out = "No permitted logical CPU found for pinning.";
      }
      return false;
    }
    if (allowed_cpus.size() == 1) {
      chosen_cpu = allowed_cpus.front();
    } else {
      std::unordered_set<int> core_cpus;
      std::unordered_set<int> atom_cpus;
      std::unordered_set<int> lowpower_cpus;
      const bool have_core_list =
          TryParseLinuxCpuListFile("/sys/devices/cpu_core/cpus", &core_cpus);
      const bool have_atom_list =
          TryParseLinuxCpuListFile("/sys/devices/cpu_atom/cpus", &atom_cpus);
      const bool have_lowpower_list = TryParseLinuxCpuListFile(
          "/sys/devices/cpu_lowpower/cpus", &lowpower_cpus);
      const bool have_pmu_core_types =
          have_core_list || have_atom_list || have_lowpower_list;

      const auto &caches = CpuCaches();
      std::unordered_map<int, int> cpuid_tiers;
      bool have_cpuid_types = false;
      bool amd = false;
      bool known_x86_hybrid = false;
#if defined(__x86_64__) || defined(__i386__)
      bool can_query_cpuid_0x1a = false;
      known_x86_hybrid = QueryX86HybridCpuSupport(&can_query_cpuid_0x1a);
      if (caches.asymmetric()) {
        unsigned eax, ebx, ecx, edx;
        amd = __get_cpuid(0, &eax, &ebx, &ecx, &edx) &&
              ebx == signature_AMD_ebx && ecx == signature_AMD_ecx &&
              edx == signature_AMD_edx;
      }
      const bool amd_hybrid = amd && HasAmdHybridCores();
      known_x86_hybrid = known_x86_hybrid || amd_hybrid;
      if (!have_pmu_core_types && (amd_hybrid || can_query_cpuid_0x1a)) {
        LinuxCpuMask probe_mask;
        if (probe_mask.Allocate(allowed_mask.num_cpus)) {
          bool all_probed = true;
          for (int cpu : allowed_cpus) {
            CPU_ZERO_S(probe_mask.bytes, probe_mask.ptr);
            CPU_SET_S(cpu, probe_mask.bytes, probe_mask.ptr);
            if (sched_setaffinity(0, probe_mask.bytes, probe_mask.ptr) != 0) {
              all_probed = false;
              break;
            }
            unsigned int eax = 0;
            unsigned int ebx = 0;
            unsigned int ecx = 0;
            unsigned int edx = 0;
            if (amd_hybrid) {
              __cpuid_count(kAmdExtendedTopology, 0, eax, ebx, ecx, edx);
              // AMD core types 0, 1 and 2 are performance, efficiency
              // and low power, respectively.
              const unsigned type = ebx >> 28;
              if (!(ebx & 0xffffu) || type > 2u) {
                all_probed = false;
                break;
              }
              cpuid_tiers[cpu] = 3 - static_cast<int>(type);
              continue;
            }
            __cpuid_count(0x1a, 0, eax, ebx, ecx, edx);
            const unsigned int native_type = (eax >> 24) & 0xffu;
            if (native_type == 0u) {
              all_probed = false;
              break;
            }
            cpuid_tiers[cpu] =
                (native_type == 0x40u) ? 3 : (native_type == 0x20u ? 1 : 2);
          }
          if (sched_setaffinity(0, allowed_mask.bytes, allowed_mask.ptr) != 0) {
            all_probed = false;
          }
          have_cpuid_types = all_probed && !cpuid_tiers.empty();
        }
      }
#endif

      std::vector<PH_LINUX_PCORE_CANDIDATE> candidates;
      candidates.reserve(allowed_cpus.size());

      bool all_have_cap = true;
      bool all_have_freq = true;
      bool all_have_cppc = true;
      uint64_t min_cap = UINT64_MAX;
      uint64_t max_cap = 0;
      uint64_t min_freq = UINT64_MAX;
      uint64_t max_freq = 0;
      uint64_t min_cppc = UINT64_MAX;
      uint64_t max_cppc = 0;

      for (int cpu : allowed_cpus) {
        int type_tier = 0;
        if (have_pmu_core_types) {
          if (core_cpus.count(cpu) != 0) {
            type_tier = 3;
          } else if (atom_cpus.count(cpu) != 0) {
            type_tier = 1;
          } else if (lowpower_cpus.count(cpu) != 0) {
            type_tier = 0;
          } else {
            type_tier = 2;
          }
        } else if (have_cpuid_types) {
          type_tier = cpuid_tiers[cpu];
        }

        const std::string base =
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        uint64_t cap = 0;
        uint64_t freq = 0;
        uint64_t cppc = 0;
        if (TryReadLinuxSysfsUint64(base + "/cpu_capacity", &cap)) {
          min_cap = std::min(min_cap, cap);
          max_cap = std::max(max_cap, cap);
        } else {
          all_have_cap = false;
        }
        if (TryReadLinuxSysfsUint64(
                base + "/cpufreq/cpuinfo_max_freq", &freq)) {
          min_freq = std::min(min_freq, freq);
          max_freq = std::max(max_freq, freq);
        } else {
          all_have_freq = false;
        }
        if (TryReadLinuxSysfsUint64(
                base + "/acpi_cppc/highest_perf", &cppc)) {
          min_cppc = std::min(min_cppc, cppc);
          max_cppc = std::max(max_cppc, cppc);
        } else {
          all_have_cppc = false;
        }
        candidates.push_back({cpu, type_tier, cap, freq, cppc});
      }

      const bool has_distinct_capacity = all_have_cap && (min_cap != max_cap);
      const bool has_distinct_freq = all_have_freq && (min_freq != max_freq);
      const bool has_distinct_cppc = all_have_cppc && (min_cppc != max_cppc);
      const bool has_distinguishing_topology =
          have_pmu_core_types || have_cpuid_types || has_distinct_capacity ||
          has_distinct_freq || has_distinct_cppc;
      if (!has_distinguishing_topology &&
          (known_x86_hybrid ||
           !IsLinuxAllowedCpuSetHomogeneousFromProcCpuinfo(
               allowed_cpus, caches.asymmetric()))) {
        if (error_out) {
          *error_out =
              "Unable to determine performance core on Linux without "
              "core-type or frequency/capacity topology (use --pin-cpu=N).";
        }
        return false;
      }

      if (caches.asymmetric()) {
        // Prefer explicit PMU/CPUID types, then OS tiers. Homogeneous
        // AMD cores stay in the same class across both X3D chiplets.
        const bool use_os_tiers = !have_pmu_core_types && !have_cpuid_types &&
                                  (!amd || known_x86_hybrid);
        std::vector<RTL_AFFINITY_CANDIDATE> ranked;
        for (const auto &cpu : candidates) {
          uint64_t tier = static_cast<uint64_t>(cpu.TypeTier);
          if (use_os_tiers) {
            tier = has_distinct_capacity ? cpu.Capacity
                   : has_distinct_freq   ? cpu.MaxFreq
                   : has_distinct_cppc   ? cpu.HighestPerf : 0;
          }
          const auto number = static_cast<ULONG>(cpu.Cpu);
          ranked.push_back({tier, all_have_cppc ? cpu.HighestPerf : 0,
                            0, number, caches.At(number).L3, TRUE});
        }
        const auto *best = RtlSelectPreferredAffinityForWorkingSet(
            &caches.topology, ranked.data(), ranked.size(), working_set);
        chosen_cpu = best ? static_cast<int>(best->Number) : -1;
      } else {
        const auto *best = PhSelectBestLinuxPcore(
            candidates.data(), candidates.size(), all_have_cap, all_have_freq,
            all_have_cppc);
        chosen_cpu = best ? best->Cpu : -1;
      }
    }
  }

  if (chosen_cpu < 0) {
    if (error_out) {
      *error_out = "No permitted logical CPU found for pinning.";
    }
    return false;
  }

  LinuxCpuMask target_mask;
  if (!target_mask.Allocate(allowed_mask.num_cpus)) {
    if (error_out) {
      *error_out = "Unable to allocate CPU affinity mask.";
    }
    return false;
  }
  CPU_SET_S(chosen_cpu, target_mask.bytes, target_mask.ptr);
  if (sched_setaffinity(0, target_mask.bytes, target_mask.ptr) != 0) {
    if (error_out) {
      *error_out = "sched_setaffinity failed.";
    }
    return false;
  }
  if (snapshot_out) {
    if (!snapshot_out->initial_mask.CopyFrom(allowed_mask) ||
        !snapshot_out->pinned_mask.CopyFrom(target_mask)) {
      if (error_out) {
        *error_out = "Unable to snapshot CPU affinity masks.";
      }
      return false;
    }
    snapshot_out->worker_tid = pthread_self();
    snapshot_out->valid = true;
  }
  return true;

#elif defined(__APPLE__)
  (void)policy;
  (void)keep_os_qos;
  (void)snapshot_out;
  if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) != 0) {
    if (error_out) {
      *error_out = "pthread_set_qos_class_self_np failed on macOS.";
    }
    return false;
  }
  return true;

#else
  (void)policy;
  (void)keep_os_qos;
  (void)snapshot_out;
  if (error_out) {
    *error_out = pin_cpu_set
                     ? "--pin-cpu is not supported on this platform."
                     : "--pin-pcore is not supported on this platform.";
  }
  return false;
#endif
}

class PlatformThread8MiB {
 public:
  PlatformThread8MiB() = default;
  ~PlatformThread8MiB() { Join(); }
  PlatformThread8MiB(const PlatformThread8MiB &) = delete;
  PlatformThread8MiB &operator=(const PlatformThread8MiB &) = delete;

  bool Start(std::function<void()> fn, std::string *error_out) {
    Join();
    fn_ = std::move(fn);
#ifdef PH_WINDOWS
    try {
      thread_ = std::thread([this]() { fn_(); });
    } catch (const std::exception &ex) {
      if (error_out) {
        *error_out = std::string("std::thread creation failed: ") + ex.what();
      }
      return false;
    }
    started_ = true;
    return true;
#else
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
      if (error_out) {
        *error_out = "pthread_attr_init failed.";
      }
      return false;
    }
    constexpr size_t kMinStackBytes = 8u * 1024u * 1024u;
    size_t cur_stack = 0;
    if (pthread_attr_getstacksize(&attr, &cur_stack) == 0 &&
        cur_stack < kMinStackBytes) {
      (void)pthread_attr_setstacksize(&attr, kMinStackBytes);
    }
    auto entry = [](void *arg) -> void * {
      auto *self = static_cast<PlatformThread8MiB *>(arg);
      self->fn_();
      return nullptr;
    };
    const int rc = pthread_create(&tid_, &attr, entry, this);
    (void)pthread_attr_destroy(&attr);
    if (rc != 0) {
      if (error_out) {
        *error_out = "pthread_create failed.";
      }
      return false;
    }
    started_ = true;
    return true;
#endif
  }

  void Join() {
    if (!started_) {
      return;
    }
#ifdef PH_WINDOWS
    if (thread_.joinable()) {
      thread_.join();
    }
#else
    (void)pthread_join(tid_, nullptr);
#endif
    started_ = false;
  }

 private:
  std::function<void()> fn_;
  bool started_ = false;
#ifdef PH_WINDOWS
  std::thread thread_;
#else
  pthread_t tid_{};
#endif
};

class PinnedBenchmarkExecutor {
 public:
  PinnedBenchmarkExecutor() = default;
  ~PinnedBenchmarkExecutor() { Stop(); }
  PinnedBenchmarkExecutor(const PinnedBenchmarkExecutor &) = delete;
  PinnedBenchmarkExecutor &operator=(const PinnedBenchmarkExecutor &) = delete;

  bool Start(const BenchmarkCallerCpuPolicy &policy,
             bool pin_pcore,
             bool pin_cpu_set,
             uint32_t pin_cpu,
             bool keep_os_qos,
             std::string *error_out,
             uint64_t working_set = 0) {
    Stop();
    if (!pin_pcore && !pin_cpu_set) {
      return true;
    }
    bool init_done = false;
    bool init_ok = false;
    std::string init_err;
    if (!worker_.Start(
            [this,
             policy,
             pin_pcore,
             pin_cpu_set,
             pin_cpu,
             keep_os_qos,
             working_set,
             &init_done,
             &init_ok,
             &init_err]() {
              const bool ok = PinCurrentWorkerThread(policy,
                                                     pin_pcore,
                                                     pin_cpu_set,
                                                     pin_cpu,
                                                     keep_os_qos,
                                                     working_set,
                                                     nullptr,
                                                     &init_err);
              {
                std::lock_guard<std::mutex> lock(mu_);
                init_ok = ok;
                init_done = true;
              }
              cv_.notify_all();
              if (!ok) {
                return;
              }
              std::unique_lock<std::mutex> lock(mu_);
              while (true) {
                cv_.wait(lock,
                         [this]() { return has_task_ || stop_requested_; });
                if (has_task_) {
                  const std::function<void()> *fn = task_;
                  task_ = nullptr;
                  has_task_ = false;
                  lock.unlock();
                  (*fn)();
                  lock.lock();
                  task_done_ = true;
                  cv_.notify_all();
                } else if (stop_requested_) {
                  break;
                }
              }
            },
            error_out)) {
      return false;
    }

    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&]() { return init_done; });
    }
    if (!init_ok) {
      worker_.Join();
      if (error_out) {
        *error_out = init_err;
      }
      return false;
    }
    active_ = true;
    return true;
  }

  void Stop() {
    if (active_) {
      {
        std::lock_guard<std::mutex> lock(mu_);
        stop_requested_ = true;
      }
      cv_.notify_all();
    }
    worker_.Join();
    active_ = false;
    stop_requested_ = false;
    has_task_ = false;
    task_done_ = false;
    task_ = nullptr;
  }

  bool IsActive() const { return active_; }

  void Execute(const std::function<void()> &fn) {
    if (!active_) {
      fn();
      return;
    }
    std::unique_lock<std::mutex> lock(mu_);
    task_ = &fn;
    task_done_ = false;
    has_task_ = true;
    cv_.notify_all();
    cv_.wait(lock, [this]() { return task_done_; });
  }

 private:
  PlatformThread8MiB worker_;
  std::mutex mu_;
  std::condition_variable cv_;
  const std::function<void()> *task_ = nullptr;
  bool has_task_ = false;
  bool task_done_ = false;
  bool stop_requested_ = false;
  bool active_ = false;
};

PinnedBenchmarkExecutor *g_pinned_benchmark_executor = nullptr;

#ifdef PH_WINDOWS
int QueryWindowsPinnedThreadHardAffinity(int *first_cpu_out,
                                         std::string *error_out = nullptr) {
  if (first_cpu_out) {
    *first_cpu_out = -1;
  }
  if (error_out) {
    error_out->clear();
  }
  using GetThreadGroupAffinityFn = BOOL(WINAPI *)(HANDLE, PGROUP_AFFINITY);
  using GetActiveProcessorGroupCountFn = WORD(WINAPI *)();

  HMODULE kernel_mod = GetModuleHandleW(L"kernel32.dll");
  if (!kernel_mod) {
    kernel_mod = GetModuleHandleW(L"KernelBase.dll");
  }
  if (!kernel_mod) {
    if (error_out) {
      *error_out =
          "Failed to resolve kernel32.dll for pinned worker affinity query.";
    }
    return -1;
  }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4191)
#endif
  auto get_thread_ga = reinterpret_cast<GetThreadGroupAffinityFn>(
      GetProcAddress(kernel_mod, "GetThreadGroupAffinity"));
  auto get_active_groups = reinterpret_cast<GetActiveProcessorGroupCountFn>(
      GetProcAddress(kernel_mod, "GetActiveProcessorGroupCount"));
#ifdef _MSC_VER
#pragma warning(pop)
#endif

  if (!get_thread_ga) {
    if (error_out) {
      *error_out =
          "GetThreadGroupAffinity is unavailable on pinned benchmark worker.";
    }
    return -1;
  }
  GROUP_AFFINITY ga{};
  if (!get_thread_ga(GetCurrentThread(), &ga) || ga.Mask == 0) {
    if (error_out) {
      *error_out =
          "GetThreadGroupAffinity failed on pinned benchmark worker.";
    }
    return -1;
  }

  int count = 0;
  int first_lp = -1;
  for (unsigned bit = 0; bit < kWinAffinityBits; ++bit) {
    if ((ga.Mask & (static_cast<KAFFINITY>(1) << bit)) != 0) {
      if (count == 0) {
        first_lp = static_cast<int>(bit);
      }
      ++count;
    }
  }
  if (count <= 0 || first_lp < 0) {
    if (error_out) {
      *error_out =
          "Pinned benchmark worker reported an empty group affinity mask.";
    }
    return -1;
  }

  std::vector<BYTE> buffer;
  ULONG buf_bytes = 0;
  bool has_cpu_sets_api = false;
  std::string cpu_set_err;
  if (!QueryWindowsSystemCpuSetBuffer(
          &buffer, &buf_bytes, &has_cpu_sets_api, &cpu_set_err)) {
    if (error_out) {
      *error_out = cpu_set_err.empty()
                       ? "GetSystemCpuSetInformation failed on pinned worker."
                       : cpu_set_err;
    }
    return -1;
  }
  if (has_cpu_sets_api) {
    uint32_t flat_idx = 0;
    int mapped_flat = -1;
    ULONG off = 0;
    while (off + sizeof(WinCpuSetEntry) <= buf_bytes) {
      const auto *entry =
          reinterpret_cast<const WinCpuSetEntry *>(buffer.data() + off);
      if (entry->Size == 0 || off + entry->Size > buf_bytes) {
        break;
      }
      if (entry->Type == 0) {
        const uint32_t cur_flat = flat_idx++;
        if (entry->LogicalProcessorIndex < kWinAffinityBits &&
            mapped_flat < 0 && entry->Group == ga.Group &&
            static_cast<int>(entry->LogicalProcessorIndex) == first_lp) {
          mapped_flat = static_cast<int>(cur_flat);
        }
      }
      off += entry->Size;
    }
    if (mapped_flat < 0) {
      if (error_out) {
        *error_out =
            "Failed to map pinned worker group/LP to Windows CPU-set index.";
      }
      return -1;
    }
    if (first_cpu_out) {
      *first_cpu_out = mapped_flat;
    }
    return count;
  }

  const WORD active_groups = get_active_groups ? get_active_groups() : 1;
  if (active_groups <= 1 && ga.Group == 0) {
    if (first_cpu_out) {
      *first_cpu_out = first_lp;
    }
    return count;
  }
  if (error_out) {
    *error_out =
        "Unable to map multi-group pinned worker affinity without CPU sets.";
  }
  return -1;
}
#endif

void RecordPinnedGBenchErrorIfActive(const std::string &error_msg);

int QueryCurrentThreadEligibleCpuCount(bool pinned_thread,
                                       int *first_cpu_out,
                                       std::string *error_out = nullptr) {
  if (first_cpu_out) {
    *first_cpu_out = -1;
  }
  if (error_out) {
    error_out->clear();
  }
#if defined(__linux__)
  (void)pinned_thread;
  LinuxCpuMask mask;
  if (!QueryLinuxThreadAffinity(&mask)) {
    const std::string err = "Failed to query Linux thread CPU affinity.";
    RecordPinnedGBenchErrorIfActive(err);
    if (error_out) {
      *error_out = err;
    }
    return -1;
  }
  int count = 0;
  for (int cpu = 0; cpu < mask.num_cpus; ++cpu) {
    if (CPU_ISSET_S(cpu, mask.bytes, mask.ptr)) {
      if (count == 0 && first_cpu_out) {
        *first_cpu_out = cpu;
      }
      ++count;
    }
  }
  return count;
#elif defined(PH_WINDOWS)
  if (pinned_thread) {
    std::string pinned_err;
    const int count =
        QueryWindowsPinnedThreadHardAffinity(first_cpu_out, &pinned_err);
    if (count < 0) {
      if (pinned_err.empty()) {
        pinned_err = "Failed to query Windows pinned worker thread affinity.";
      }
      RecordPinnedGBenchErrorIfActive(pinned_err);
      if (error_out) {
        *error_out = pinned_err;
      }
    }
    return count;
  }
  const BenchmarkCallerCpuPolicy current_policy = CaptureCallerCpuPolicy();
  if (current_policy.query_failed) {
    RecordPinnedGBenchErrorIfActive(current_policy.query_error);
    if (error_out) {
      *error_out = current_policy.query_error;
    }
    return -1;
  }
  std::vector<WinPermittedCpu> candidates;
  bool has_cpu_sets_api = false;
  std::string enum_err;
  if (!EnumeratePermittedWindowsCpus(
          current_policy, &candidates, &has_cpu_sets_api, &enum_err)) {
    if (!enum_err.empty()) {
      RecordPinnedGBenchErrorIfActive(enum_err);
      if (error_out) {
        *error_out = enum_err;
      }
    }
    return -1;
  }
  if (has_cpu_sets_api) {
    if (candidates.empty()) {
      return -1;
    }
    if (first_cpu_out) {
      *first_cpu_out = static_cast<int>(candidates.front().FlatIndex);
    }
    return static_cast<int>(candidates.size());
  }
  if (current_policy.active_group_count == 1 &&
      (!current_policy.has_caller_ga || current_policy.caller_ga.Group == 0)) {
    KAFFINITY mask = 0;
    if (current_policy.has_proc_mask && current_policy.proc_mask != 0 &&
        current_policy.has_caller_ga && current_policy.caller_ga.Mask != 0) {
      mask = static_cast<KAFFINITY>(current_policy.proc_mask) &
             current_policy.caller_ga.Mask;
    } else if (current_policy.has_proc_mask && current_policy.proc_mask != 0) {
      mask = static_cast<KAFFINITY>(current_policy.proc_mask);
    } else if (current_policy.has_caller_ga) {
      mask = current_policy.caller_ga.Mask;
    }
    if (mask != 0) {
      int count = 0;
      for (unsigned bit = 0; bit < kWinAffinityBits; ++bit) {
        if ((mask & (static_cast<KAFFINITY>(1) << bit)) != 0) {
          if (count == 0 && first_cpu_out) {
            *first_cpu_out = static_cast<int>(bit);
          }
          ++count;
        }
      }
      return count;
    }
  }
  return -1;
#else
  (void)pinned_thread;
  return -1;
#endif
}

int QuerySolveCallerEligibleCpuCount(bool pinned_inline_solve,
                                     std::string *error_out = nullptr) {
  if (pinned_inline_solve) {
    return QueryCurrentThreadEligibleCpuCount(true, nullptr, error_out);
  }
#if defined(__linux__) || defined(PH_WINDOWS)
  return QueryCurrentThreadEligibleCpuCount(false, nullptr, error_out);
#else
  if (error_out) {
    error_out->clear();
  }
  return -1;
#endif
}

uint32_t EffectiveCompactPilotWorkers(size_t key_count,
                                      uint32_t requested_concurrency) {
  return PhPilotResolveEffectiveWorkers(static_cast<uint64_t>(key_count),
                                        requested_concurrency);
}

template <typename Fn>
bool RunOnPinnedBenchmarkWorker(const BenchmarkOptions &options,
                                std::string *error_out,
                                Fn &&fn) {
  if (!options.pin_pcore && !options.pin_cpu_set) {
    fn();
    return true;
  }
  if (g_pinned_benchmark_executor && g_pinned_benchmark_executor->IsActive()) {
    g_pinned_benchmark_executor->Execute([&]() { fn(); });
    return true;
  }
  PinnedBenchmarkExecutor local_executor;
  if (!local_executor.Start(CaptureCallerCpuPolicy(),
                            options.pin_pcore,
                            options.pin_cpu_set,
                            options.pin_cpu,
                            options.keep_os_qos,
                            error_out,
                            CcdWorkingSet(options.ccd, options.lookup_bytes))) {
    return false;
  }
  local_executor.Execute([&]() { fn(); });
  return true;
}

int RunBenchmark(const BenchmarkOptions &base,
                 BenchmarkResult *result,
                 bool verbose) {
  BenchmarkOptions options = base;
  ApplySeed3Bytes(&options);
  NormalizeVectorOptions(&options);

  if (options.compact_pilot && (options.bipartite || options.fast_range)) {
    std::cerr << "--compact-pilot cannot be combined with --bipartite or "
                 "--fast-range.\n";
    return 1;
  }

  if (options.compact_pilot) {
    const bool has_explicit_seeds =
        options.explicit_seed_set[0] || options.explicit_seed_set[1] ||
        options.explicit_seed_set[2] || options.seed3_byte1_set ||
        options.seed3_byte2_set;
    const bool has_jit_vector_flag =
        options.jit_vector_index32x2 || options.jit_vector_index32x4 ||
        options.jit_vector_index32x8;
    if (options.explicit_hash_set || options.explicit_graph_impl_set ||
        has_explicit_seeds || options.use_fixed_attempts ||
        options.use_max_solve_time || options.allow_assigned16 ||
        has_jit_vector_flag) {
      std::cerr << "--compact-pilot does not support CHM solver or JIT vector "
                   "controls (--hash, --graph-impl, --seed*, --fixed-attempts, "
                   "--max-solve-time, --allow-assigned16, "
                   "--jit-vector-index32x*).\n";
      return 1;
    }
    options.jit = false;
  } else if (options.prefetch_batch) {
    options.jit = false;
  } else if ((options.bipartite || options.fast_range) &&
             options.jit_backend == BenchmarkOptions::JitBackend::Auto) {
    options.jit_backend = BenchmarkOptions::JitBackend::RawDog;
  }

#ifndef PH_HAS_LLVM
  if (options.jit &&
      options.jit_backend != BenchmarkOptions::JitBackend::RawDog &&
      verbose) {
    std::cout << "LLVM support disabled; JIT benchmarks skipped.\n";
  }
  if (options.jit_backend != BenchmarkOptions::JitBackend::RawDog) {
    options.jit = false;
  }
#endif
#ifndef PH_HAS_RAWDOG_JIT
  if (options.jit &&
      options.jit_backend == BenchmarkOptions::JitBackend::RawDog &&
      verbose) {
    std::cout << "RawDog support disabled; JIT benchmarks skipped.\n";
  }

  if (options.jit_backend == BenchmarkOptions::JitBackend::RawDog) {
    options.jit = false;
  }
#endif

  if (!options.compact_pilot && options.jit &&
      options.jit_backend == BenchmarkOptions::JitBackend::RawDog) {
    const bool wants_vector =
        options.index32x4 || options.index32x8 || options.index32x16 ||
        options.jit_vector_index32x4 || options.jit_vector_index32x8;
    const bool wants_unsupported =
        options.index32x2 || options.jit_vector_index32x2;
    if (wants_unsupported) {
      std::cerr << "RawDog JIT only supports Index32(), Index32x4, "
                   "Index32x8, and Index32x16.\n";
      return 1;
    }
    if (wants_vector &&
        !IsGoodPerfectHashHashFunctionId(options.hash_function_id)) {
      std::cerr << "RawDog vector JIT only supports MultiplyShiftR, "
                   "MultiplyShiftRX, Mulshrolate2RX, Mulshrolate4RX, "
                   "XorShiftMultiplyRX, and MultiplyXorShiftMultiplyRX.\n";
      return 1;
    }
  }

  std::vector<ULONG> keys;
  if (options.use_keys_file) {
    if (!LoadKeysFromFile(options.keys_file, &keys)) {
      std::cerr << "Failed to load keys file: " << options.keys_file << "\n";
      return 1;
    }
  } else {
    keys = BuildKeys(options.key_count, options.seed);
  }
  auto sorted_keys = keys;
  double sortMs = MeasureMillis([&]() {
    std::sort(sorted_keys.begin(), sorted_keys.end());
  });

  if (verbose) {
    std::cout << "PerfectHash benchmarks\n";
    std::cout << "  Keys:       " << keys.size() << "\n";
    if (options.use_keys_file) {
      std::cout << "  Keys file:  " << options.keys_file << "\n";
    }
    if (options.compact_pilot) {
      std::cout << "  Algorithm:  PilotMphf (SplitMix64 8-bit pilots)\n";
    } else {
      std::cout << "  Hash:       " << options.hash_function_name << "\n";
      std::cout << "  Graph Impl: " << options.graph_impl << "\n";
    }
    std::cout << "  Iterations: " << options.iterations << "\n";
    std::cout << "  Loops:      " << options.loops << "\n";
    std::cout << "  JIT:        " << (options.jit ? "on" : "off") << "\n";
    if (!options.compact_pilot && !options.prefetch_batch) {
      std::cout << "  JIT Backend: " << JitBackendToString(options.jit_backend)
                << "\n";
      std::cout << "  JIT Max ISA: " << JitMaxIsaToString(options.jit_max_isa)
                << "\n";
    }
    if (options.seed_count > 0) {
      std::cout << "  Seeds:      ";
      for (size_t i = 0; i < options.seed_count; ++i) {
        std::cout << "0x" << std::hex << options.seeds[i] << std::dec;
        if (i + 1 < options.seed_count) {
          std::cout << ",";
        }
      }
      std::cout << "\n";
    }
    if (options.use_fixed_attempts) {
      std::cout << "  Fixed Attempts: " << options.fixed_attempts << "\n";
    }
    if (options.use_max_solve_time) {
      std::cout << "  Max Solve Time: " << options.max_solve_time << "s\n";
    }
    std::cout << "  Index32x2:  " << (options.index32x2 ? "on" : "off")
              << "\n";
    std::cout << "  Index32x4:  " << (options.index32x4 ? "on" : "off")
              << "\n";
    std::cout << "  Index32x8:  " << (options.index32x8 ? "on" : "off")
              << "\n";
    std::cout << "  Index32x16: " << (options.index32x16 ? "on" : "off")
              << "\n";
    std::cout << "  JIT Vec32x2: "
              << (options.jit_vector_index32x2 ? "on" : "off") << "\n";
    std::cout << "  JIT Vec32x4: "
              << (options.jit_vector_index32x4 ? "on" : "off") << "\n";
    std::cout << "  JIT Vec32x8: "
              << (options.jit_vector_index32x8 ? "on" : "off") << "\n";
    std::cout << "  Allow Assigned16: "
              << (options.allow_assigned16 ? "on" : "off") << "\n";
    std::cout << "  Bipartite:  "
              << ((options.bipartite || options.fast_range) ? "on" : "off")
              << "\n";
    std::cout << "  FastRange:  " << (options.fast_range ? "on" : "off")
              << "\n";
    std::cout << "  Compact Pilot: " << (options.compact_pilot ? "on" : "off")
              << "\n";
    std::cout << "  Prefetch Batch: " << (options.prefetch_batch ? "on" : "off")
              << "\n";
    std::cout << "  Index Batch: " << (options.index_batch ? "on" : "off")
              << "\n";
    std::cout.flush();
  }

  // Defer automatic pinning until the solved table's actual byte count is
  // known. In particular, CompactPilot includes both buckets and remap data.
  auto prepare_lookup = [&](uint64_t bytes) {
    options.lookup_bytes = bytes;
    if (!options.pin_cpu_set && CpuCaches().asymmetric()) {
      options.pin_pcore = true;
    }
  };
  const auto ram = verbose ? DescribeSystemRam() : std::string{};
  auto report_lookup = [&]() {
    const auto cpu = DescribeLookupCpu(options.pin_cpu_set || options.pin_pcore);
    if (verbose) {
      std::cout << "  " << cpu << "\n"
                << "  Table:      " << options.lookup_bytes << " bytes"
                << " (ccd=" << (options.pin_cpu_set ? "explicit CPU" : options.ccd)
                << ")\n"
                << "  RAM:        " << ram << "\n";
    }
    if (result) {
      result->lookup_cpu = cpu;
    }
  };

  if (options.compact_pilot) {
    PH_ONLINE_JIT_HASH_FUNCTION onlineHash = PhOnlineJitHashMultiplyShiftR;
    if (!MapHashFunctionToOnlineJit(options.hash_function_id, &onlineHash)) {
      std::cerr << "Unsupported hash function for --compact-pilot.\n";
      return 1;
    }

    PH_ONLINE_JIT_CONTEXT *jitCtx = nullptr;
    int32_t hr = PhOnlineJitOpen(&jitCtx);
    if (hr < 0 || !jitCtx) {
      std::cerr << "PhOnlineJitOpen failed: 0x" << std::hex
                << static_cast<unsigned>(hr) << std::dec << "\n";
      return 1;
    }

    PH_ONLINE_JIT_TABLE *jitTable = nullptr;
    const uint32_t createFlags =
        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED |
        PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT;
    const bool inlineSingleWorkerPilot =
        EffectiveCompactPilotWorkers(sorted_keys.size(), 0u) <= 1u;
    int solveCallerEligibleCpus = -1;
    double tableCreateMs = 0.0;
    std::string solve_pin_err;
    if (inlineSingleWorkerPilot && (options.pin_pcore || options.pin_cpu_set)) {
      std::string inline_solve_aff_err;
      if (!RunOnPinnedBenchmarkWorker(
              options,
              &solve_pin_err,
              [&]() {
                tableCreateMs = MeasureMillis([&]() {
                  hr = PhOnlineJitCreateTable32Ex(
                      jitCtx,
                      onlineHash,
                      reinterpret_cast<const uint32_t *>(sorted_keys.data()),
                      sorted_keys.size(),
                      createFlags,
                      &jitTable);
                });
                if (verbose && hr >= 0 && jitTable) {
                  solveCallerEligibleCpus =
                      QuerySolveCallerEligibleCpuCount(true,
                                                       &inline_solve_aff_err);
                }
              })) {
        std::cerr << solve_pin_err << "\n";
        PhOnlineJitClose(jitCtx);
        return 1;
      }
      if (!inline_solve_aff_err.empty()) {
        std::cerr << inline_solve_aff_err << "\n";
        if (jitTable) {
          PhOnlineJitReleaseTable(jitTable);
        }
        PhOnlineJitClose(jitCtx);
        return 1;
      }
    } else {
      std::string solve_affinity_err;
      tableCreateMs = MeasureMillis([&]() {
        hr = PhOnlineJitCreateTable32Ex(
            jitCtx,
            onlineHash,
            reinterpret_cast<const uint32_t *>(sorted_keys.data()),
            sorted_keys.size(),
            createFlags,
            &jitTable);
      });
      if (verbose && (options.pin_pcore || options.pin_cpu_set) && hr >= 0 &&
          jitTable) {
        solveCallerEligibleCpus =
            QuerySolveCallerEligibleCpuCount(false, &solve_affinity_err);
      }
      if (!solve_affinity_err.empty()) {
        std::cerr << solve_affinity_err << "\n";
        if (jitTable) {
          PhOnlineJitReleaseTable(jitTable);
        }
        PhOnlineJitClose(jitCtx);
        return 1;
      }
    }

    if (hr < 0 || !jitTable) {
      std::cerr << "PhOnlineJitCreateTable32Ex(CompactPilot) failed: 0x"
                << std::hex << static_cast<unsigned>(hr) << std::dec << "\n";
      PhOnlineJitClose(jitCtx);
      return 1;
    }

    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    if (PhOnlineJitGetTableMetrics(jitTable, &metrics) < 0) {
      std::cerr << "Unable to query CompactPilot table size.\n";
      PhOnlineJitReleaseTable(jitTable);
      PhOnlineJitClose(jitCtx);
      return 1;
    }
    prepare_lookup(metrics.TableDataSizeInBytes);
    int lookupEligibleCpus = -1;
    int lookupPinnedCpu = -1;

    std::unordered_map<ULONG, ULONG> unordered;
    double unorderedBuildMs = 0.0;
    std::map<ULONG, ULONG> ordered;
    double orderedBuildMs = 0.0;

    volatile ULONG sink = 0;
    double perfectHashTotal = 0.0;
    double unorderedTotal = 0.0;
    double orderedTotal = 0.0;

    std::string pin_err;
    std::string pilot_lookup_aff_err;
    if (!RunOnPinnedBenchmarkWorker(
            options,
            &pin_err,
            [&]() {
              report_lookup();
              if (verbose && (options.pin_pcore || options.pin_cpu_set)) {
                lookupEligibleCpus = QueryCurrentThreadEligibleCpuCount(
                    true, &lookupPinnedCpu, &pilot_lookup_aff_err);
                if (!pilot_lookup_aff_err.empty()) {
                  return;
                }
              }
              if (!options.no_std_map_baselines) {
                unorderedBuildMs = MeasureMillis([&]() {
                  unordered.reserve(keys.size());
                  for (size_t i = 0; i < keys.size(); ++i) {
                    unordered.emplace(keys[i], static_cast<ULONG>(i));
                  }
                });
                orderedBuildMs = MeasureMillis([&]() {
                  for (size_t i = 0; i < keys.size(); ++i) {
                    ordered.emplace(keys[i], static_cast<ULONG>(i));
                  }
                });
              }
              std::vector<uint32_t> batch_outputs(
                  (options.index_batch || options.prefetch_batch) ? keys.size()
                                                                  : 1u,
                  0u);
              const auto *keys_u32 =
                  reinterpret_cast<const uint32_t *>(keys.data());

              auto perfectHashLookup = [&]() {
                if (options.prefetch_batch) {
                  for (size_t loop = 0; loop < options.loops; ++loop) {
                    PhOnlineJitIndex32BatchPrefetch(
                        jitTable, keys_u32, keys.size(), batch_outputs.data());
                    if (!keys.empty()) {
                      sink ^= static_cast<ULONG>(
                          batch_outputs[loop % keys.size()] ^
                          batch_outputs[keys.size() - 1u]);
                    }
                  }
                  return;
                }

                if (options.index_batch) {
                  for (size_t loop = 0; loop < options.loops; ++loop) {
                    PhOnlineJitIndex32Batch(
                        jitTable, keys_u32, keys.size(), batch_outputs.data());
                    if (!keys.empty()) {
                      sink ^= static_cast<ULONG>(
                          batch_outputs[loop % keys.size()] ^
                          batch_outputs[keys.size() - 1u]);
                    }
                  }
                  return;
                }

                if (options.index32x2 || options.index32x4 ||
                    options.index32x8 || options.index32x16) {
                  const size_t width =
                      options.index32x16 ? 16u :
                      options.index32x8  ? 8u  :
                      options.index32x4  ? 4u  : 2u;
                  uint32_t outChunk[16] = {};
                  for (size_t loop = 0; loop < options.loops; ++loop) {
                    const size_t limit = keys.size() - (keys.size() % width);
                    for (size_t i = 0; i < limit; i += width) {
                      if (width == 16u) {
                        PhOnlineJitIndex32x16(jitTable, keys_u32 + i, outChunk);
                      } else if (width == 8u) {
                        PhOnlineJitIndex32x8(jitTable, keys_u32 + i, outChunk);
                      } else if (width == 4u) {
                        PhOnlineJitIndex32x4(jitTable, keys_u32 + i, outChunk);
                      } else {
                        PhOnlineJitIndex32x2(jitTable, keys_u32 + i, outChunk);
                      }
                      for (size_t lane = 0; lane < width; ++lane) {
                        sink ^= static_cast<ULONG>(outChunk[lane]);
                      }
                    }
                    for (size_t i = limit; i < keys.size(); ++i) {
                      uint32_t idx = 0;
                      PhOnlineJitIndex32(jitTable, keys_u32[i], &idx);
                      sink ^= static_cast<ULONG>(idx);
                    }
                  }
                  return;
                }

                for (size_t loop = 0; loop < options.loops; ++loop) {
                  for (size_t i = 0; i < keys.size(); ++i) {
                    uint32_t idx = 0;
                    PhOnlineJitIndex32(jitTable, keys_u32[i], &idx);
                    sink ^= static_cast<ULONG>(idx);
                  }
                }
              };

              auto unorderedLookup = [&]() {
                if (options.no_std_map_baselines) {
                  return;
                }
                for (size_t loop = 0; loop < options.loops; ++loop) {
                  for (ULONG key : keys) {
                    auto it = unordered.find(key);
                    if (it != unordered.end()) {
                      sink ^= it->second;
                    }
                  }
                }
              };

              auto orderedLookup = [&]() {
                if (options.no_std_map_baselines) {
                  return;
                }
                for (size_t loop = 0; loop < options.loops; ++loop) {
                  for (ULONG key : keys) {
                    auto it = ordered.find(key);
                    if (it != ordered.end()) {
                      sink ^= it->second;
                    }
                  }
                }
              };

              perfectHashLookup();
              unorderedLookup();
              orderedLookup();

              for (size_t iteration = 0; iteration < options.iterations;
                   ++iteration) {
                perfectHashTotal += MeasureMillis(perfectHashLookup);
                unorderedTotal += MeasureMillis(unorderedLookup);
                orderedTotal += MeasureMillis(orderedLookup);
              }
            })) {
      std::cerr << pin_err << "\n";
      PhOnlineJitReleaseTable(jitTable);
      PhOnlineJitClose(jitCtx);
      return 1;
    }
    if (!pilot_lookup_aff_err.empty()) {
      std::cerr << pilot_lookup_aff_err << "\n";
      PhOnlineJitReleaseTable(jitTable);
      PhOnlineJitClose(jitCtx);
      return 1;
    }

    const double perfectHashAvg = perfectHashTotal / options.iterations;
    const double unorderedAvg = unorderedTotal / options.iterations;
    const double orderedAvg = orderedTotal / options.iterations;
    double perCallPhNs = 0.0;
    double perCallUnorderedNs = 0.0;
    double perCallOrderedNs = 0.0;
    if (options.loops > 0 && !keys.empty()) {
      const double totalOps = static_cast<double>(keys.size()) *
                              static_cast<double>(options.loops);
      perCallPhNs = (perfectHashAvg * 1e6) / totalOps;
      if (!options.no_std_map_baselines) {
        perCallUnorderedNs = (unorderedAvg * 1e6) / totalOps;
        perCallOrderedNs = (orderedAvg * 1e6) / totalOps;
      }
    }

    if (verbose) {
      std::cout << "Key sort time:           " << sortMs << " ms\n";
      std::cout << "Build time (PerfectHash): " << tableCreateMs << " ms\n";
      if (options.no_std_map_baselines) {
        std::cout << "Build time (unordered_map): n/a\n";
        std::cout << "Build time (map): n/a\n";
      } else {
        std::cout << "Build time (unordered_map): " << unorderedBuildMs << " ms\n";
        std::cout << "Build time (map): " << orderedBuildMs << " ms\n";
      }
      std::cout << "Lookup avg (PerfectHash): " << perfectHashAvg << " ms";
      if (perCallPhNs > 0.0) {
        std::cout << " (" << std::fixed << std::setprecision(1)
                  << perCallPhNs << " ns/op)" << std::defaultfloat;
      }
      std::cout << "\n";
      if (options.no_std_map_baselines) {
        std::cout << "Lookup avg (unordered_map): n/a\n";
        std::cout << "Lookup avg (map): n/a\n";
      } else {
        std::cout << "Lookup avg (unordered_map): " << unorderedAvg << " ms";
        if (perCallUnorderedNs > 0.0) {
          std::cout << " (" << std::fixed << std::setprecision(1)
                    << perCallUnorderedNs << " ns/op)" << std::defaultfloat;
        }
        std::cout << "\n";
        std::cout << "Lookup avg (map): " << orderedAvg << " ms";
        if (perCallOrderedNs > 0.0) {
          std::cout << " (" << std::fixed << std::setprecision(1)
                    << perCallOrderedNs << " ns/op)" << std::defaultfloat;
        }
        std::cout << "\n";
      }
      std::cout << "Assigned element bits:   8\n";
      if (solveCallerEligibleCpus > 0) {
        std::cout << "Solve caller eligible CPUs: " << solveCallerEligibleCpus
                  << "\n";
      }
      if (lookupEligibleCpus > 0) {
        std::cout << "Lookup eligible CPUs:    " << lookupEligibleCpus
                  << " (cpu " << lookupPinnedCpu << ")\n";
      }
#if defined(__APPLE__)
      if (options.pin_pcore) {
        std::cout << "Lookup worker QoS hint:  QOS_CLASS_USER_INTERACTIVE "
                     "(macOS P-core scheduling preference, non-binding)\n";
      }
#endif
      if (sink == 0) {
        std::cout << "Sink: 0\n";
      }
    }

    PhOnlineJitReleaseTable(jitTable);
    PhOnlineJitClose(jitCtx);

    if (result) {
      result->key_count = keys.size();
      result->sort_ms = sortMs;
      result->table_create_ms = tableCreateMs;
      result->jit_compile_ms = 0.0;
      result->unordered_build_ms = unorderedBuildMs;
      result->ordered_build_ms = orderedBuildMs;
      result->lookup_ph_ms = perfectHashAvg;
      result->lookup_ph_ns = perCallPhNs;
      result->lookup_unordered_ms = unorderedAvg;
      result->lookup_unordered_ns = perCallUnorderedNs;
      result->lookup_ordered_ms = orderedAvg;
      result->lookup_ordered_ns = perCallOrderedNs;
      result->jit = false;
      result->jit_max_isa = options.jit_max_isa;
      result->index32x2 = options.index32x2;
      result->index32x4 = options.index32x4;
      result->index32x8 = options.index32x8;
      result->index32x16 = options.index32x16;
      result->index32x16_available = true;
      result->assigned_element_bits = 8u;
    }
    return 0;
  }

  PICLASSFACTORY classFactory = nullptr;
  PPERFECT_HASH_ONLINE online = nullptr;
  PPERFECT_HASH_PRINT_ERROR printError = nullptr;
  PPERFECT_HASH_PRINT_MESSAGE printMessage = nullptr;
  HMODULE module = nullptr;

  HRESULT resultValue = PerfectHashBootstrap(
      &classFactory, &printError, &printMessage, &module);
  if (resultValue < 0) {
    std::cerr << "PerfectHashBootstrap failed: 0x" << std::hex
              << static_cast<unsigned>(resultValue) << std::dec << "\n";
    return 1;
  }

  resultValue = classFactory->Vtbl->CreateInstance(
      classFactory,
      nullptr,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_ONLINE,
#else
      &IID_PERFECT_HASH_ONLINE,
#endif
      reinterpret_cast<void **>(&online));

  if (resultValue < 0) {
    std::cerr << "CreateInstance(Online) failed: 0x" << std::hex
              << static_cast<unsigned>(resultValue) << std::dec << "\n";
    classFactory->Vtbl->Release(classFactory);
#ifdef PH_WINDOWS
    if (module) {
      FreeLibrary(module);
    }
#endif
    return 1;
  }

  PERFECT_HASH_TABLE_CREATE_FLAGS tableFlags = {0};
  tableFlags.NoFileIo = TRUE;
  tableFlags.Quiet = TRUE;
  tableFlags.DoNotTryUseHash16Impl = options.allow_assigned16 ? FALSE : TRUE;
  if (options.fast_range) {
    tableFlags.UseBipartiteGraph = TRUE;
    tableFlags.UseFastRange = TRUE;
  } else if (options.bipartite) {
    tableFlags.UseBipartiteGraph = TRUE;
  }

  PPERFECT_HASH_TABLE table = nullptr;
  std::vector<PERFECT_HASH_TABLE_CREATE_PARAMETER> table_params;
  PERFECT_HASH_TABLE_CREATE_PARAMETERS tableCreateParams = {};
  PPERFECT_HASH_TABLE_CREATE_PARAMETERS tableCreateParamsPtr = nullptr;

  {
    PERFECT_HASH_TABLE_CREATE_PARAMETER param = {};
    param.Id = TableCreateParameterGraphImplId;
    param.AsULong = options.graph_impl;
    table_params.push_back(param);
  }

  if (options.seed_count > 0) {
    PERFECT_HASH_TABLE_CREATE_PARAMETER param = {};
    param.Id = TableCreateParameterSeedsId;
    param.AsValueArray.Values = options.seeds.data();
    param.AsValueArray.NumberOfValues =
        static_cast<ULONG>(options.seed_count);
    param.AsValueArray.ValueSizeInBytes = sizeof(ULONG);
    table_params.push_back(param);
  }

  if (options.use_fixed_attempts) {
    PERFECT_HASH_TABLE_CREATE_PARAMETER param = {};
    param.Id = TableCreateParameterFixedAttemptsId;
    param.AsULong = static_cast<ULONG>(options.fixed_attempts);
    table_params.push_back(param);
  }

  if (options.use_max_solve_time) {
    PERFECT_HASH_TABLE_CREATE_PARAMETER param = {};
    param.Id = TableCreateParameterMaxSolveTimeInSecondsId;
    param.AsULong = static_cast<ULONG>(options.max_solve_time);
    table_params.push_back(param);
  }

  if (!table_params.empty()) {
    tableCreateParams.SizeOfStruct = sizeof(tableCreateParams);
    tableCreateParams.NumberOfElements =
        static_cast<ULONG>(table_params.size());
    tableCreateParams.Params = table_params.data();
    tableCreateParamsPtr = &tableCreateParams;
  }

  double tableCreateMs = MeasureMillis([&]() {
    resultValue = online->Vtbl->CreateTableFromKeys(
        online,
        PerfectHashChm01AlgorithmId,
        options.hash_function_id,
        PerfectHashAndMaskFunctionId,
        sizeof(ULONG),
        static_cast<ULONGLONG>(sorted_keys.size()),
        const_cast<ULONG *>(sorted_keys.data()),
        nullptr,
        &tableFlags,
        tableCreateParamsPtr,
        &table);
  });

  if (resultValue < 0 || !table) {
    std::cerr << "CreateTableFromKeys failed: 0x" << std::hex
              << static_cast<unsigned>(resultValue) << std::dec << "\n";
    online->Vtbl->Release(online);
    classFactory->Vtbl->Release(classFactory);
#ifdef PH_WINDOWS
    if (module) {
      FreeLibrary(module);
    }
#endif
    // A distinct exit code lets runners distinguish timeout from setup errors.
    return resultValue == PH_E_SOLVE_TIMEOUT_EXPIRED ? 2 : 1;
  }

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PH_ONLINE_JIT_TABLE_METRICS metrics{};
  if (PhOnlineGetRawTableMetrics(table, &metrics) < 0) {
    std::cerr << "Unable to query CHM table size.\n";
    shim->Vtbl->Release(table);
    online->Vtbl->Release(online);
    classFactory->Vtbl->Release(classFactory);
#ifdef PH_WINDOWS
    if (module) {
      FreeLibrary(module);
    }
#endif
    return 1;
  }
  prepare_lookup(metrics.NumberOfTableElements * metrics.AssignedElementSizeInBytes);
  const ULONG assignedElementBits = metrics.AssignedElementSizeInBytes * 8u;

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  if (options.index32x2) {
    compileFlags.JitIndex32x2 = TRUE;
  }
  if (options.index32x4) {
    compileFlags.JitIndex32x4 = TRUE;
  }
  if (options.index32x8) {
    compileFlags.JitIndex32x8 = TRUE;
  }
  if (options.index32x16) {
    compileFlags.JitIndex32x16 = TRUE;
  }
  if (options.jit_vector_index32x2) {
    compileFlags.JitVectorIndex32x2 = TRUE;
  }
  if (options.jit_vector_index32x4) {
    compileFlags.JitVectorIndex32x4 = TRUE;
  }
  if (options.jit_vector_index32x8) {
    compileFlags.JitVectorIndex32x8 = TRUE;
  }
  switch (options.jit_backend) {
    case BenchmarkOptions::JitBackend::Llvm:
      compileFlags.JitBackendLlvm = TRUE;
      break;
    case BenchmarkOptions::JitBackend::RawDog:
      compileFlags.JitBackendRawDog = TRUE;
      break;
    case BenchmarkOptions::JitBackend::Auto:
#ifdef PH_HAS_RAWDOG_JIT
      if (options.bipartite || options.fast_range) {
        compileFlags.JitBackendRawDog = TRUE;
      }
#endif
      break;
  }
  compileFlags.JitMaxIsa = options.jit_max_isa;
  const bool compareWidth = options.compare_isa &&
      (options.index32x4 || options.index32x8 || options.index32x16);
  compileFlags.JitRequireRequestedWidth = compareWidth;

  std::string solve_affinity_err;
  const int solveCallerEligibleCpus =
      (verbose && (options.pin_pcore || options.pin_cpu_set))
          ? QuerySolveCallerEligibleCpuCount(false, &solve_affinity_err)
          : -1;
  if (!solve_affinity_err.empty()) {
    std::cerr << solve_affinity_err << "\n";
    shim->Vtbl->Release(table);
    online->Vtbl->Release(online);
    classFactory->Vtbl->Release(classFactory);
#ifdef PH_WINDOWS
    if (module) {
      FreeLibrary(module);
    }
#endif
    return 1;
  }
  int lookupEligibleCpus = -1;
  int lookupPinnedCpu = -1;

  std::unordered_map<ULONG, ULONG> unordered;
  double unorderedBuildMs = 0.0;
  std::map<ULONG, ULONG> ordered;
  double orderedBuildMs = 0.0;

  double jitCompileMs = 0.0;
  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  bool index32x16_available = true;
  volatile ULONG sink = 0;
  double perfectHashTotal = 0.0;
  double unorderedTotal = 0.0;
  double orderedTotal = 0.0;
  int worker_rc = 0;
  std::string pin_err;

  const bool pin_ok = RunOnPinnedBenchmarkWorker(
      options,
      &pin_err,
      [&]() {
        report_lookup();
        if (verbose && (options.pin_pcore || options.pin_cpu_set)) {
          std::string lookup_aff_err;
          lookupEligibleCpus = QueryCurrentThreadEligibleCpuCount(
              true, &lookupPinnedCpu, &lookup_aff_err);
          if (!lookup_aff_err.empty()) {
            std::cerr << lookup_aff_err << "\n";
            worker_rc = 1;
            return;
          }
        }

        if (options.jit) {
          jitCompileMs = MeasureMillis([&]() {
            resultValue =
                online->Vtbl->CompileTable(online, table, &compileFlags);
          });

          if (resultValue < 0) {
            const bool unsupported =
                options.compare_isa && resultValue == PH_E_NOT_IMPLEMENTED;
            if (!unsupported) {
              std::cerr << "CompileTable failed: 0x" << std::hex
                        << static_cast<unsigned>(resultValue) << std::dec
                        << "\n";
            }
            worker_rc = unsupported ? kUnsupportedCompareWidth : 1;
            return;
          }
        }

        if (!options.no_std_map_baselines) {
          unorderedBuildMs = MeasureMillis([&]() {
            unordered.reserve(keys.size());
            for (size_t i = 0; i < keys.size(); ++i) {
              unordered.emplace(keys[i], static_cast<ULONG>(i));
            }
          });

          orderedBuildMs = MeasureMillis([&]() {
            for (size_t i = 0; i < keys.size(); ++i) {
              ordered.emplace(keys[i], static_cast<ULONG>(i));
            }
          });
        }

        if (options.jit) {
          resultValue = shim->Vtbl->QueryInterface(
              table,
#ifdef PH_WINDOWS
              IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
              &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
              reinterpret_cast<void **>(&jitInterface));
          if (resultValue < 0 || !jitInterface) {
            jitInterface = nullptr;
          }
        }

        if (jitInterface) {
          PERFECT_HASH_TABLE_JIT_INFO info = {0};
          resultValue = jitInterface->Vtbl->GetInfo(jitInterface, &info);
          if (resultValue >= 0) {
            const char *cpu = info.TargetCpu[0] ? info.TargetCpu : "<default>";
            const char *features =
                info.TargetFeatures[0] ? info.TargetFeatures : "<default>";
            if (verbose) {
              const auto &flags = info.Flags;
              std::cout << "  Active JIT backend: "
                        << (flags.BackendLlvm
                                ? "llvm"
                                : flags.BackendRawDog ? "rawdog" : "unknown")
                        << "\n";
              std::cout << "  JIT compiled widths:"
                        << (flags.Index32Compiled ? " 1" : "")
                        << (flags.Index32x2Compiled ? " 2" : "")
                        << (flags.Index32x4Compiled ? " 4" : "")
                        << (flags.Index32x8Compiled ? " 8" : "")
                        << (flags.Index32x16Compiled ? " 16" : "") << "\n";
              std::cout << "  JIT vector widths:"
                        << (flags.Index32x2Vector ? " 2" : "")
                        << (flags.Index32x4Vector ? " 4" : "")
                        << (flags.Index32x8Vector ? " 8" : "")
                        << (flags.Index32x16Vector ? " 16" : "") << "\n";
              std::cout << "  JIT Target CPU: " << cpu << "\n";
              std::cout << "  JIT Target Features: " << features << "\n";
            }
            if (result) {
              result->index32x8_vector = info.Flags.Index32x8Vector;
              result->jit_target_cpu = cpu;
              result->jit_target_features = features;
            }
            if (options.index32x16 && !info.Flags.Index32x16Compiled) {
              index32x16_available = false;
              if (verbose) {
                std::cout
                    << "  JIT Index32x16 unavailable; falling back to scalar.\n";
              }
              options.index32x16 = false;
            }
          }
        }

        std::vector<uint32_t> batch_outputs(
            (options.index_batch || options.prefetch_batch) ? keys.size() : 1u,
            0u);
        PH_ONLINE_JIT_TABLE onlineJitWrapper = {};
        onlineJitWrapper.Table = table;
        onlineJitWrapper.CompiledVectorWidth =
            options.index32x16 ? 16u :
            options.index32x8  ? 8u  :
            options.index32x4  ? 4u  :
            options.index32x2  ? 2u  : 1u;
        onlineJitWrapper.UsePrefetchBatch =
            options.prefetch_batch ? TRUE : FALSE;

        auto perfectHashLookup = [&]() {
          if (options.prefetch_batch) {
            const auto *keys_u32 =
                reinterpret_cast<const uint32_t *>(keys.data());
            for (size_t loop = 0; loop < options.loops; ++loop) {
              PhOnlineJitIndex32BatchPrefetch(&onlineJitWrapper,
                                              keys_u32,
                                              keys.size(),
                                              batch_outputs.data());
              if (!keys.empty()) {
                sink ^= static_cast<ULONG>(
                    batch_outputs[loop % keys.size()] ^
                    batch_outputs[keys.size() - 1u]);
              }
            }
            return;
          }

          if (options.index_batch) {
            const auto *keys_u32 =
                reinterpret_cast<const uint32_t *>(keys.data());
            for (size_t loop = 0; loop < options.loops; ++loop) {
              PhOnlineJitIndex32Batch(&onlineJitWrapper,
                                      keys_u32,
                                      keys.size(),
                                      batch_outputs.data());
              if (!keys.empty()) {
                sink ^= static_cast<ULONG>(
                    batch_outputs[loop % keys.size()] ^
                    batch_outputs[keys.size() - 1u]);
              }
            }
            return;
          }

          if (options.jit && jitInterface &&
              (options.index32x2 || options.index32x4 ||
               options.index32x8 || options.index32x16)) {
            if (options.index32x16) {
              for (size_t loop = 0; loop < options.loops; ++loop) {
                size_t limit = keys.size() - (keys.size() % 16);
                if (jitInterface->Vtbl->Index32x16Ptr != nullptr) {
                  ULONG out16[16];
                  for (size_t i = 0; i < limit; i += 16) {
                    jitInterface->Vtbl->Index32x16Ptr(
                        jitInterface, &keys[i], out16);
                    for (size_t lane = 0; lane < 16; ++lane) {
                      sink ^= out16[lane];
                    }
                  }
                } else {
                  for (size_t i = 0; i < limit; i += 16) {
                    ULONG index1 = 0;
                    ULONG index2 = 0;
                    ULONG index3 = 0;
                    ULONG index4 = 0;
                    ULONG index5 = 0;
                    ULONG index6 = 0;
                    ULONG index7 = 0;
                    ULONG index8 = 0;
                    ULONG index9 = 0;
                    ULONG index10 = 0;
                    ULONG index11 = 0;
                    ULONG index12 = 0;
                    ULONG index13 = 0;
                    ULONG index14 = 0;
                    ULONG index15 = 0;
                    ULONG index16 = 0;
                    jitInterface->Vtbl->Index32x16(jitInterface,
                                                   keys[i],
                                                   keys[i + 1],
                                                   keys[i + 2],
                                                   keys[i + 3],
                                                   keys[i + 4],
                                                   keys[i + 5],
                                                   keys[i + 6],
                                                   keys[i + 7],
                                                   keys[i + 8],
                                                   keys[i + 9],
                                                   keys[i + 10],
                                                   keys[i + 11],
                                                   keys[i + 12],
                                                   keys[i + 13],
                                                   keys[i + 14],
                                                   keys[i + 15],
                                                   &index1,
                                                   &index2,
                                                   &index3,
                                                   &index4,
                                                   &index5,
                                                   &index6,
                                                   &index7,
                                                   &index8,
                                                   &index9,
                                                   &index10,
                                                   &index11,
                                                   &index12,
                                                   &index13,
                                                   &index14,
                                                   &index15,
                                                   &index16);
                    sink ^= index1 ^ index2 ^ index3 ^ index4 ^
                            index5 ^ index6 ^ index7 ^ index8 ^
                            index9 ^ index10 ^ index11 ^ index12 ^
                            index13 ^ index14 ^ index15 ^ index16;
                  }
                }
                for (size_t i = limit; i < keys.size(); ++i) {
                  ULONG index = 0;
                  jitInterface->Vtbl->Index32(jitInterface, keys[i], &index);
                  sink ^= index;
                }
              }
            } else if (options.index32x8) {
              for (size_t loop = 0; loop < options.loops; ++loop) {
                size_t limit = keys.size() - (keys.size() % 8);
                for (size_t i = 0; i < limit; i += 8) {
                  ULONG index1 = 0;
                  ULONG index2 = 0;
                  ULONG index3 = 0;
                  ULONG index4 = 0;
                  ULONG index5 = 0;
                  ULONG index6 = 0;
                  ULONG index7 = 0;
                  ULONG index8 = 0;
                  jitInterface->Vtbl->Index32x8(jitInterface,
                                                keys[i],
                                                keys[i + 1],
                                                keys[i + 2],
                                                keys[i + 3],
                                                keys[i + 4],
                                                keys[i + 5],
                                                keys[i + 6],
                                                keys[i + 7],
                                                &index1,
                                                &index2,
                                                &index3,
                                                &index4,
                                                &index5,
                                                &index6,
                                                &index7,
                                                &index8);
                  sink ^= index1 ^ index2 ^ index3 ^ index4 ^
                          index5 ^ index6 ^ index7 ^ index8;
                }
                for (size_t i = limit; i < keys.size(); ++i) {
                  ULONG index = 0;
                  jitInterface->Vtbl->Index32(jitInterface, keys[i], &index);
                  sink ^= index;
                }
              }
            } else if (options.index32x4) {
              for (size_t loop = 0; loop < options.loops; ++loop) {
                size_t limit = keys.size() - (keys.size() % 4);
                for (size_t i = 0; i < limit; i += 4) {
                  ULONG index1 = 0;
                  ULONG index2 = 0;
                  ULONG index3 = 0;
                  ULONG index4 = 0;
                  jitInterface->Vtbl->Index32x4(jitInterface,
                                                keys[i],
                                                keys[i + 1],
                                                keys[i + 2],
                                                keys[i + 3],
                                                &index1,
                                                &index2,
                                                &index3,
                                                &index4);
                  sink ^= index1 ^ index2 ^ index3 ^ index4;
                }
                for (size_t i = limit; i < keys.size(); ++i) {
                  ULONG index = 0;
                  jitInterface->Vtbl->Index32(jitInterface, keys[i], &index);
                  sink ^= index;
                }
              }
            } else {
              for (size_t loop = 0; loop < options.loops; ++loop) {
                size_t limit = keys.size() - (keys.size() % 2);
                for (size_t i = 0; i < limit; i += 2) {
                  ULONG index1 = 0;
                  ULONG index2 = 0;
                  jitInterface->Vtbl->Index32x2(jitInterface,
                                                keys[i],
                                                keys[i + 1],
                                                &index1,
                                                &index2);
                  sink ^= index1 ^ index2;
                }
                for (size_t i = limit; i < keys.size(); ++i) {
                  ULONG index = 0;
                  jitInterface->Vtbl->Index32(jitInterface, keys[i], &index);
                  sink ^= index;
                }
              }
            }

            return;
          }

          for (size_t loop = 0; loop < options.loops; ++loop) {
            for (ULONG key : keys) {
              ULONG index = 0;
              shim->Vtbl->Index(table, key, &index);
              sink ^= index;
            }
          }
        };

        auto unorderedLookup = [&]() {
          if (options.no_std_map_baselines) {
            return;
          }
          for (size_t loop = 0; loop < options.loops; ++loop) {
            for (ULONG key : keys) {
              auto it = unordered.find(key);
              if (it != unordered.end()) {
                sink ^= it->second;
              }
            }
          }
        };

        auto orderedLookup = [&]() {
          if (options.no_std_map_baselines) {
            return;
          }
          for (size_t loop = 0; loop < options.loops; ++loop) {
            for (ULONG key : keys) {
              auto it = ordered.find(key);
              if (it != ordered.end()) {
                sink ^= it->second;
              }
            }
          }
        };

        perfectHashLookup();
        unorderedLookup();
        orderedLookup();

        for (size_t iteration = 0; iteration < options.iterations;
             ++iteration) {
          perfectHashTotal += MeasureMillis(perfectHashLookup);
          unorderedTotal += MeasureMillis(unorderedLookup);
          orderedTotal += MeasureMillis(orderedLookup);
        }
      });

  if (!pin_ok || worker_rc != 0) {
    if (!pin_ok) {
      std::cerr << pin_err << "\n";
    }
    if (jitInterface) {
      jitInterface->Vtbl->Release(jitInterface);
    }
    shim->Vtbl->Release(table);
    online->Vtbl->Release(online);
    classFactory->Vtbl->Release(classFactory);
#ifdef PH_WINDOWS
    if (module) {
      FreeLibrary(module);
    }
#endif
    return !pin_ok ? 1 : worker_rc;
  }

  double perfectHashAvg = perfectHashTotal / options.iterations;
  double unorderedAvg = unorderedTotal / options.iterations;
  double orderedAvg = orderedTotal / options.iterations;
  double perCallPhNs = 0.0;
  double perCallUnorderedNs = 0.0;
  double perCallOrderedNs = 0.0;
  if (options.loops > 0 && !keys.empty()) {
    double totalOps = static_cast<double>(keys.size()) *
                      static_cast<double>(options.loops);
    perCallPhNs = (perfectHashAvg * 1e6) / totalOps;
    if (!options.no_std_map_baselines) {
      perCallUnorderedNs = (unorderedAvg * 1e6) / totalOps;
      perCallOrderedNs = (orderedAvg * 1e6) / totalOps;
    }
  }

  if (verbose) {
    std::cout << "Key sort time:           " << sortMs << " ms\n";
    std::cout << "Build time (PerfectHash): " << tableCreateMs << " ms\n";
    if (options.no_std_map_baselines) {
      std::cout << "Build time (unordered_map): n/a\n";
      std::cout << "Build time (map): n/a\n";
    } else {
      std::cout << "Build time (unordered_map): " << unorderedBuildMs << " ms\n";
      std::cout << "Build time (map): " << orderedBuildMs << " ms\n";
    }
    if (options.jit) {
      std::cout << "JIT compile time:        " << jitCompileMs << " ms\n";
    }

    std::cout << "Lookup avg (PerfectHash): " << perfectHashAvg << " ms";
    if (perCallPhNs > 0.0) {
      std::cout << " (" << std::fixed << std::setprecision(1)
                << perCallPhNs << " ns/op)" << std::defaultfloat;
    }
    std::cout << "\n";
    if (options.no_std_map_baselines) {
      std::cout << "Lookup avg (unordered_map): n/a\n";
      std::cout << "Lookup avg (map): n/a\n";
    } else {
      std::cout << "Lookup avg (unordered_map): " << unorderedAvg << " ms";
      if (perCallUnorderedNs > 0.0) {
        std::cout << " (" << std::fixed << std::setprecision(1)
                  << perCallUnorderedNs << " ns/op)" << std::defaultfloat;
      }
      std::cout << "\n";
      std::cout << "Lookup avg (map): " << orderedAvg << " ms";
      if (perCallOrderedNs > 0.0) {
        std::cout << " (" << std::fixed << std::setprecision(1)
                  << perCallOrderedNs << " ns/op)" << std::defaultfloat;
      }
      std::cout << "\n";
    }
    if (assignedElementBits) {
      std::cout << "Assigned element bits:   " << assignedElementBits << "\n";
    }
    if (solveCallerEligibleCpus > 0) {
      std::cout << "Solve caller eligible CPUs: " << solveCallerEligibleCpus
                << "\n";
    }
    if (lookupEligibleCpus > 0) {
      std::cout << "Lookup eligible CPUs:    " << lookupEligibleCpus
                << " (cpu " << lookupPinnedCpu << ")\n";
    }
#if defined(__APPLE__)
    if (options.pin_pcore) {
      std::cout << "Lookup worker QoS hint:  QOS_CLASS_USER_INTERACTIVE "
                   "(macOS P-core scheduling preference, non-binding)\n";
    }
#endif
  }

  if (jitInterface) {
    jitInterface->Vtbl->Release(jitInterface);
  }

  shim->Vtbl->Release(table);
  online->Vtbl->Release(online);
  classFactory->Vtbl->Release(classFactory);

#ifdef PH_WINDOWS
  if (module) {
    FreeLibrary(module);
  }
#endif

  if (sink == 0 && verbose) {
    std::cout << "Sink: 0\n";
  }

  if (result) {
    result->key_count = keys.size();
    result->sort_ms = sortMs;
    result->table_create_ms = tableCreateMs;
    result->jit_compile_ms = jitCompileMs;
    result->unordered_build_ms = unorderedBuildMs;
    result->ordered_build_ms = orderedBuildMs;
    result->lookup_ph_ms = perfectHashAvg;
    result->lookup_ph_ns = perCallPhNs;
    result->lookup_unordered_ms = unorderedAvg;
    result->lookup_unordered_ns = perCallUnorderedNs;
    result->lookup_ordered_ms = orderedAvg;
    result->lookup_ordered_ns = perCallOrderedNs;
    result->jit = options.jit;
    result->jit_max_isa = options.jit_max_isa;
    result->index32x2 = options.index32x2;
    result->index32x4 = options.index32x4;
    result->index32x8 = options.index32x8;
    result->index32x16 = options.index32x16;
    result->index32x16_available = index32x16_available;
    result->assigned_element_bits = assignedElementBits;
  }

  return 0;
}

int RunCompare(const BenchmarkOptions &base) {
  BenchmarkOptions options = base;
  ApplySeed3Bytes(&options);

  const bool nativeOnlyCompare =
      options.compact_pilot || (options.prefetch_batch && !options.index_batch);
#if !defined(PH_HAS_LLVM) && !defined(PH_HAS_RAWDOG_JIT)
  if (!nativeOnlyCompare) {
    if (options.jit) {
      std::cout << "JIT support disabled; JIT benchmarks skipped.\n";
    }
    options.jit = false;
  }
#endif

  if (options.jit_backend != BenchmarkOptions::JitBackend::Auto) {
    std::cerr << "--compare-isa ignores --jit-backend.\n";
  }

  if (!nativeOnlyCompare && !options.jit) {
    std::cerr << "--compare-isa requires JIT support.\n";
    return 1;
  }

  BenchmarkOptions templateOptions = options;
  templateOptions.index32x2 = false;
  templateOptions.index32x4 = false;
  templateOptions.index32x8 = false;
  templateOptions.index32x16 = false;
  templateOptions.jit_vector_index32x2 = false;
  templateOptions.jit_vector_index32x4 = false;
  templateOptions.jit_vector_index32x8 = false;

  const PERFECT_HASH_CPU_ARCH_ID cpuArch = PerfectHashGetCurrentCpuArch();
  const bool arm64Compare = (cpuArch == PerfectHashArm64CpuArchId);

  auto isArmIsa = [](PERFECT_HASH_JIT_MAX_ISA_ID isa) -> bool {
    switch (isa) {
      case PerfectHashJitMaxIsaNeon:
      case PerfectHashJitMaxIsaSve:
      case PerfectHashJitMaxIsaSve2:
        return true;
      default:
        return false;
    }
  };

  auto isX86Isa = [](PERFECT_HASH_JIT_MAX_ISA_ID isa) -> bool {
    switch (isa) {
      case PerfectHashJitMaxIsaAvx:
      case PerfectHashJitMaxIsaAvx2:
      case PerfectHashJitMaxIsaAvx512:
        return true;
      default:
        return false;
    }
  };

  auto isaRank = [&](PERFECT_HASH_JIT_MAX_ISA_ID isa) -> int {
    if (arm64Compare) {
      switch (isa) {
        case PerfectHashJitMaxIsaNeon:
          return 1;
        case PerfectHashJitMaxIsaSve:
          return 2;
        case PerfectHashJitMaxIsaSve2:
          return 3;
        default:
          return 0;
      }
    }
    switch (isa) {
      case PerfectHashJitMaxIsaAvx:
        return 1;
      case PerfectHashJitMaxIsaAvx2:
        return 2;
      case PerfectHashJitMaxIsaAvx512:
        return 3;
      default:
        return 0;
    }
  };

  auto isaInFamily = [&](PERFECT_HASH_JIT_MAX_ISA_ID isa) -> bool {
    return arm64Compare ? isArmIsa(isa) : isX86Isa(isa);
  };

  auto isaAllowed = [&](PERFECT_HASH_JIT_MAX_ISA_ID isa) -> bool {
    if (!isaInFamily(isa)) {
      return false;
    }
    if (options.jit_max_isa == PerfectHashJitMaxIsaAuto) {
      return true;
    }
    if (!isaInFamily(options.jit_max_isa)) {
      return false;
    }
    return isaRank(isa) <= isaRank(options.jit_max_isa);
  };

  struct CompareEntry {
    const char *label = nullptr;
    const char *backend_label = nullptr;
    const char *isa_label = nullptr;
    const char *index_label = nullptr;
    BenchmarkOptions options;
    BenchmarkResult result;
  };

  std::vector<CompareEntry> entries;
  entries.reserve(12);

  auto addNativeEntry = [&](const char *modeLabel,
                            const char *indexLabel,
                            bool prefetchBatch,
                            bool indexBatch) {
    CompareEntry entry;
    entry.label = modeLabel;
    entry.backend_label = "native";
    entry.isa_label = "none";
    entry.index_label = indexLabel;
    entry.options = templateOptions;
    entry.options.jit = false;
    entry.options.jit_backend = BenchmarkOptions::JitBackend::Auto;
    entry.options.jit_max_isa = PerfectHashJitMaxIsaAuto;
    entry.options.prefetch_batch = prefetchBatch;
    entry.options.index_batch = indexBatch;
    entries.push_back(entry);
  };

  auto addEntry = [&](const char *label,
                      const char *backendLabel,
                      const char *indexLabel,
                      BenchmarkOptions::JitBackend backend,
                      PERFECT_HASH_JIT_MAX_ISA_ID isa,
                      bool x4,
                      bool x8,
                      bool x16,
                      bool jitVectorX4,
                      bool jitVectorX8) {
    CompareEntry entry;
    entry.label = label;
    entry.backend_label = backendLabel;
    entry.index_label = indexLabel;
    entry.options = templateOptions;
    entry.options.prefetch_batch = false;
    entry.options.jit_backend = backend;
    entry.options.jit_max_isa = isa;
    entry.options.index32x4 = x4;
    entry.options.index32x8 = x8;
    entry.options.index32x16 = x16;
    entry.options.jit_vector_index32x4 = jitVectorX4;
    entry.options.jit_vector_index32x8 = jitVectorX8;
    entries.push_back(entry);
  };

  if (options.compact_pilot) {
    std::cout << "Skipping JIT backends for --compact-pilot (native C lookup)\n";
    if (options.prefetch_batch) {
      addNativeEntry("prefetch", "batch", true, false);
    } else if (options.index_batch) {
      addNativeEntry("batch", "batch", false, true);
    } else {
      addNativeEntry("scalar", "x1", false, false);
    }
  } else {
    if (options.prefetch_batch) {
      addNativeEntry("prefetch", "batch", true, false);
      if (!options.index_batch) {
        std::cout << "Skipping JIT backends for --prefetch-batch without "
                     "--index-batch (native C lookup)\n";
      }
    }

    if (!options.prefetch_batch || options.index_batch) {
      const PERFECT_HASH_JIT_MAX_ISA_ID defaultScalarIsa =
          arm64Compare ? PerfectHashJitMaxIsaNeon : PerfectHashJitMaxIsaAvx;
      const bool incompatibleCap =
          options.jit_max_isa != PerfectHashJitMaxIsaAuto &&
          !isaInFamily(options.jit_max_isa);
      if (incompatibleCap) {
        std::cerr << "--compare-isa: --jit-max-isa="
                  << JitMaxIsaToString(options.jit_max_isa)
                  << " is incompatible with this architecture; using "
                  << JitMaxIsaToString(defaultScalarIsa)
                  << " scalar baseline only.\n";
      }
      PERFECT_HASH_JIT_MAX_ISA_ID scalarIsa =
          options.jit_max_isa == PerfectHashJitMaxIsaAuto ? defaultScalarIsa
                                                          : options.jit_max_isa;
      if (!isaInFamily(scalarIsa)) {
        scalarIsa = defaultScalarIsa;
      }

#ifdef PH_HAS_LLVM
      const bool llvm_supported = !options.bipartite && !options.fast_range;
#else
      const bool llvm_supported = false;
#endif
      if (llvm_supported) {
        addEntry("scalar",
                 "llvm",
                 "x1",
                 BenchmarkOptions::JitBackend::Llvm,
                 scalarIsa,
                 false,
                 false,
                 false,
                 false,
                 false);

        if (arm64Compare) {
          if (isaAllowed(PerfectHashJitMaxIsaNeon)) {
            addEntry("neon",
                     "llvm",
                     "x4",
                     BenchmarkOptions::JitBackend::Llvm,
                     PerfectHashJitMaxIsaNeon,
                     true,
                     false,
                     false,
                     true,
                     false);
            addEntry("neon",
                     "llvm",
                     "x8",
                     BenchmarkOptions::JitBackend::Llvm,
                     PerfectHashJitMaxIsaNeon,
                     false,
                     true,
                     false,
                     false,
                     true);
            addEntry("neon", "llvm", "x16", BenchmarkOptions::JitBackend::Llvm,
                     PerfectHashJitMaxIsaNeon, false, false, true, false, false);
          }

          if (isaAllowed(PerfectHashJitMaxIsaSve)) {
            addEntry("sve",
                     "llvm",
                     "x8",
                     BenchmarkOptions::JitBackend::Llvm,
                     PerfectHashJitMaxIsaSve,
                     false,
                     true,
                     false,
                     false,
                     true);
          }

          if (isaAllowed(PerfectHashJitMaxIsaSve2)) {
            addEntry("sve2",
                     "llvm",
                     "x8",
                     BenchmarkOptions::JitBackend::Llvm,
                     PerfectHashJitMaxIsaSve2,
                     false,
                     true,
                     false,
                     false,
                     true);
          }
        } else {
          if (isaAllowed(PerfectHashJitMaxIsaAvx)) {
            addEntry("avx",
                     "llvm",
                     "x4",
                     BenchmarkOptions::JitBackend::Llvm,
                     PerfectHashJitMaxIsaAvx,
                     true,
                     false,
                     false,
                     true,
                     false);
          }

          if (isaAllowed(PerfectHashJitMaxIsaAvx2)) {
            addEntry("avx2",
                     "llvm",
                     "x8",
                     BenchmarkOptions::JitBackend::Llvm,
                     PerfectHashJitMaxIsaAvx2,
                     false,
                     true,
                     false,
                     false,
                     true);
          }

          if (isaAllowed(PerfectHashJitMaxIsaAvx512)) {
            addEntry("avx512",
                     "llvm",
                     "x16",
                     BenchmarkOptions::JitBackend::Llvm,
                     PerfectHashJitMaxIsaAvx512,
                     false,
                     false,
                     true,
                     false,
                     false);
          }
        }
      } else {
        std::cout
            << "Skipping unsupported llvm backend for requested table mode\n";
      }

#if defined(PH_HAS_RAWDOG_JIT)
      const bool rawdog_vector_supported =
          IsGoodPerfectHashHashFunctionId(options.hash_function_id);

      if (!arm64Compare || rawdog_vector_supported) {
        addEntry("scalar", "rawdog", "x1", BenchmarkOptions::JitBackend::RawDog,
                 scalarIsa, false, false, false, false, false);
      }

      if (rawdog_vector_supported) {
        if (arm64Compare) {
          if (isaAllowed(PerfectHashJitMaxIsaNeon)) {
            addEntry("batch",
                     "rawdog",
                     "x4",
                     BenchmarkOptions::JitBackend::RawDog,
                     PerfectHashJitMaxIsaNeon,
                     true,
                     false,
                     false,
                     false,
                     false);
            addEntry("batch",
                     "rawdog",
                     "x8",
                     BenchmarkOptions::JitBackend::RawDog,
                     PerfectHashJitMaxIsaNeon,
                     false,
                     true,
                     false,
                     false,
                     false);
            addEntry("batch", "rawdog", "x16",
                     BenchmarkOptions::JitBackend::RawDog,
                     PerfectHashJitMaxIsaNeon, false, false, true, false, false);
          }
        } else {
          if (isaAllowed(PerfectHashJitMaxIsaAvx)) {
            addEntry("avx",
                     "rawdog",
                     "x4",
                     BenchmarkOptions::JitBackend::RawDog,
                     PerfectHashJitMaxIsaAvx,
                     true,
                     false,
                     false,
                     true,
                     false);
          }

          if (isaAllowed(PerfectHashJitMaxIsaAvx2)) {
            addEntry("avx2",
                     "rawdog",
                     "x8",
                     BenchmarkOptions::JitBackend::RawDog,
                     PerfectHashJitMaxIsaAvx2,
                     false,
                     true,
                     false,
                     false,
                     true);
          }

          if (isaAllowed(PerfectHashJitMaxIsaAvx512)) {
            addEntry("avx512",
                     "rawdog",
                     "x16",
                     BenchmarkOptions::JitBackend::RawDog,
                     PerfectHashJitMaxIsaAvx512,
                     false,
                     false,
                     true,
                     false,
                     false);
          }
        }
      }
#endif
    }
  }

  for (auto it = entries.begin(); it != entries.end();) {
    auto &entry = *it;
    int runResult = RunBenchmark(entry.options, &entry.result, false);
    if (runResult == kUnsupportedCompareWidth) {
      std::cout << "Skipping unsupported " << entry.backend_label << " "
                << JitMaxIsaToString(entry.options.jit_max_isa) << " "
                << entry.index_label << "\n";
      it = entries.erase(it);
      continue;
    }
    if (runResult != 0) {
      std::cerr << "Compare entry failed: backend="
                << (entry.backend_label ? entry.backend_label : "unknown")
                << " mode=" << (entry.label ? entry.label : "unknown")
                << " isa=" << JitMaxIsaToString(entry.options.jit_max_isa)
                << " index=" << (entry.index_label ? entry.index_label : "x1")
                << "\n";
      return runResult;
    }
    if (arm64Compare && entry.options.jit_backend == BenchmarkOptions::JitBackend::RawDog &&
        entry.options.index32x8 && entry.result.index32x8_vector) {
      entry.label = "neon";
    }
    ++it;
  }

  if (entries.empty()) {
    std::cerr << "No supported comparison entries available.\n";
    return 1;
  }

  const BenchmarkResult &baseline = entries.front().result;
  std::cout << "PerfectHash benchmark comparison\n";
  std::cout << "  Keys:       " << baseline.key_count << "\n";
  if (!baseline.lookup_cpu.empty()) {
    std::cout << "  " << baseline.lookup_cpu << "\n";
  }
  std::cout << "  RAM:        " << DescribeSystemRam() << "\n";
  if (options.use_keys_file) {
    std::cout << "  Keys file:  " << options.keys_file << "\n";
  }
  std::cout << "  Hash:       " << options.hash_function_name << "\n";
  std::cout << "  Graph Impl: " << options.graph_impl << "\n";
  std::cout << "  Iterations: " << options.iterations << "\n";
  std::cout << "  Loops:      " << options.loops << "\n";
  if (baseline.assigned_element_bits) {
    std::cout << "  Assigned bits: " << baseline.assigned_element_bits << "\n";
  }
  std::cout << "  JIT Max ISA cap: "
            << JitMaxIsaToString(options.jit_max_isa) << "\n";
  if (options.seed_count > 0) {
    std::cout << "  Seeds:      ";
    for (size_t i = 0; i < options.seed_count; ++i) {
      std::cout << "0x" << std::hex << options.seeds[i] << std::dec;
      if (i + 1 < options.seed_count) {
        std::cout << ",";
      }
    }
    std::cout << "\n";
  }
  if (options.use_fixed_attempts) {
    std::cout << "  Fixed Attempts: " << options.fixed_attempts << "\n";
  }
  if (options.use_max_solve_time) {
    std::cout << "  Max Solve Time: " << options.max_solve_time << "s\n";
  }
  if (!baseline.jit_target_cpu.empty()) {
    std::cout << "  JIT Target CPU: " << baseline.jit_target_cpu << "\n";
  }
  if (!baseline.jit_target_features.empty()) {
    std::cout << "  JIT Target Features: " << baseline.jit_target_features << "\n";
  }

  std::unordered_map<std::string, const BenchmarkResult *> llvm_results;
  llvm_results.reserve(entries.size());

  auto build_key = [&](const CompareEntry &entry) {
    std::string key(JitMaxIsaToString(entry.options.jit_max_isa));
    key.push_back('|');
    key.append(entry.index_label ? entry.index_label : "x1");
    return key;
  };

  for (const auto &entry : entries) {
    if (entry.backend_label &&
        std::strcmp(entry.backend_label, "llvm") == 0) {
      llvm_results.emplace(build_key(entry), &entry.result);
    }
  }

  std::cout << "Comparison summary (PerfectHash lookup avg, ms)\n";
  std::cout << std::left << std::setw(10) << "Backend"
            << std::setw(10) << "Mode"
            << std::setw(8) << "ISA cap"
            << std::setw(8) << "Index"
            << std::right << std::setw(12) << "Avg ms"
            << std::setw(12) << "ns/op"
            << std::setw(12) << "Speedup"
            << std::setw(8) << "Delta"
            << std::setw(16) << "vsLLVM\n";

  std::cout << std::fixed;
  for (const auto &entry : entries) {
    const BenchmarkResult &res = entry.result;
    double baselineMs = baseline.lookup_ph_ms;
    double speedup = baselineMs > 0.0 ? (baselineMs / res.lookup_ph_ms) : 0.0;
    double improvement = baselineMs > 0.0
                             ? (1.0 - (res.lookup_ph_ms / baselineMs)) * 100.0
                             : 0.0;
    std::ostringstream delta_oss;
    delta_oss << std::fixed << std::showpos << std::setprecision(1)
              << improvement << "%" << std::noshowpos;
    std::string delta_str = delta_oss.str();
    std::string vs_llvm = "--";
    if (entry.backend_label &&
        std::strcmp(entry.backend_label, "rawdog") == 0) {
      auto found = llvm_results.find(build_key(entry));
      if (found != llvm_results.end() && found->second) {
        double llvm_ms = found->second->lookup_ph_ms;
        double speedup = llvm_ms > 0.0 ? (llvm_ms / res.lookup_ph_ms) : 0.0;
        double improvement =
            llvm_ms > 0.0 ? (1.0 - (res.lookup_ph_ms / llvm_ms)) * 100.0 : 0.0;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << speedup << "x "
            << std::showpos << std::setprecision(1) << improvement << "%"
            << std::noshowpos;
        vs_llvm = oss.str();
      }
    }

    const char *isaStr = entry.isa_label
                             ? entry.isa_label
                             : JitMaxIsaToString(entry.options.jit_max_isa);
    std::cout << std::left << std::setw(10)
              << (entry.backend_label ? entry.backend_label : "unknown")
              << std::setw(10) << entry.label
              << std::setw(8) << isaStr
              << std::setw(8) << entry.index_label
              << std::right << std::setw(12) << std::setprecision(2)
              << res.lookup_ph_ms
              << std::setw(12) << std::setprecision(1) << res.lookup_ph_ns
              << std::setw(11) << std::setprecision(2) << speedup << "x"
              << std::setw(8) << delta_str
              << std::setw(16) << vs_llvm << "\n";
  }
  std::cout << std::defaultfloat;

  if (!options.no_std_map_baselines) {
    double baselineMs = baseline.lookup_ph_ms;
    double unorderedSpeedup =
        baselineMs > 0.0 ? (baselineMs / baseline.lookup_unordered_ms) : 0.0;
    double orderedSpeedup =
        baselineMs > 0.0 ? (baselineMs / baseline.lookup_ordered_ms) : 0.0;
    std::cout << "Reference lookup avg (ms)\n";
    std::cout << "  unordered_map: " << baseline.lookup_unordered_ms << " ms ("
              << std::fixed << std::setprecision(2) << unorderedSpeedup << "x)\n";
    std::cout << "  map:           " << baseline.lookup_ordered_ms << " ms ("
              << std::fixed << std::setprecision(2) << orderedSpeedup << "x)\n";
    std::cout << std::defaultfloat;
  }

  for (const auto &entry : entries) {
    if (entry.options.index32x16 && !entry.result.index32x16_available) {
      std::cout << "Note: x16 unavailable; fell back to scalar.\n";
      break;
    }
  }

  return 0;
}

int RunBackendCompare(const BenchmarkOptions &base) {
  BenchmarkOptions options = base;
  ApplySeed3Bytes(&options);

#ifndef PH_HAS_LLVM
  std::cout << "LLVM support disabled; backend compare skipped.\n";
  return 1;
#endif

#ifndef PH_HAS_RAWDOG_JIT
  std::cout << "RawDog support disabled; backend compare skipped.\n";
  return 1;
#endif

  const bool nativeOnlyBackendCompare =
      options.compact_pilot || (options.prefetch_batch && !options.index_batch);
  if (!nativeOnlyBackendCompare && !options.jit) {
    std::cerr << "--compare-backends requires JIT support.\n";
    return 1;
  }

  if (options.jit_backend != BenchmarkOptions::JitBackend::Auto) {
    std::cerr << "--compare-backends ignores --jit-backend.\n";
  }

  BenchmarkOptions templateOptions = options;
  templateOptions.index32x2 = false;
  templateOptions.index32x4 = false;
  templateOptions.index32x8 = false;
  templateOptions.index32x16 = false;
  templateOptions.jit_vector_index32x2 = false;
  templateOptions.jit_vector_index32x4 = false;
  templateOptions.jit_vector_index32x8 = false;

  struct BackendEntry {
    const char *label = nullptr;
    BenchmarkOptions options;
    BenchmarkResult result;
  };

  std::vector<BackendEntry> entries;
  entries.reserve(3);

  if (options.compact_pilot) {
    std::cout << "Skipping JIT backends for --compact-pilot (native C lookup)\n";
    BackendEntry nativeEntry;
    nativeEntry.label = "native";
    nativeEntry.options = templateOptions;
    nativeEntry.options.jit = false;
    entries.push_back(nativeEntry);
  } else {
    if (options.prefetch_batch) {
      BackendEntry nativePrefetch;
      nativePrefetch.label = "native";
      nativePrefetch.options = templateOptions;
      nativePrefetch.options.jit = false;
      nativePrefetch.options.prefetch_batch = true;
      nativePrefetch.options.index_batch = false;
      entries.push_back(nativePrefetch);
      if (!options.index_batch) {
        std::cout << "Skipping JIT backends for --prefetch-batch without "
                     "--index-batch (native C lookup)\n";
      }
    }

    if (!options.prefetch_batch || options.index_batch) {
      const bool llvm_supported = !options.bipartite && !options.fast_range;
      if (llvm_supported) {
        BackendEntry llvm;
        llvm.label = "llvm";
        llvm.options = templateOptions;
        llvm.options.prefetch_batch = false;
        llvm.options.jit_backend = BenchmarkOptions::JitBackend::Llvm;
        entries.push_back(llvm);
      } else {
        std::cout
            << "Skipping unsupported llvm backend for requested table mode\n";
      }

      BackendEntry rawdog;
      rawdog.label = "rawdog";
      rawdog.options = templateOptions;
      rawdog.options.prefetch_batch = false;
      rawdog.options.jit_backend = BenchmarkOptions::JitBackend::RawDog;
      entries.push_back(rawdog);
    }
  }

  for (auto &entry : entries) {
    int runResult = RunBenchmark(entry.options, &entry.result, false);
    if (runResult != 0) {
      return runResult;
    }
  }

  if (entries.empty()) {
    std::cerr << "No supported comparison entries available.\n";
    return 1;
  }

  const BenchmarkResult &baseline = entries.front().result;
  std::cout << "PerfectHash JIT backend comparison\n";
  std::cout << "  Keys:       " << baseline.key_count << "\n";
  if (!baseline.lookup_cpu.empty()) {
    std::cout << "  " << baseline.lookup_cpu << "\n";
  }
  std::cout << "  RAM:        " << DescribeSystemRam() << "\n";
  if (options.use_keys_file) {
    std::cout << "  Keys file:  " << options.keys_file << "\n";
  }
  std::cout << "  Hash:       " << options.hash_function_name << "\n";
  std::cout << "  Graph Impl: " << options.graph_impl << "\n";
  std::cout << "  Iterations: " << options.iterations << "\n";
  std::cout << "  Loops:      " << options.loops << "\n";
  if (baseline.assigned_element_bits) {
    std::cout << "  Assigned bits: " << baseline.assigned_element_bits << "\n";
  }
  if (options.seed_count > 0) {
    std::cout << "  Seeds:      ";
    for (size_t i = 0; i < options.seed_count; ++i) {
      std::cout << "0x" << std::hex << options.seeds[i] << std::dec;
      if (i + 1 < options.seed_count) {
        std::cout << ",";
      }
    }
    std::cout << "\n";
  }
  if (options.use_fixed_attempts) {
    std::cout << "  Fixed Attempts: " << options.fixed_attempts << "\n";
  }
  if (options.use_max_solve_time) {
    std::cout << "  Max Solve Time: " << options.max_solve_time << "s\n";
  }

  std::cout << "Backend summary (PerfectHash)\n";
  std::cout << std::left << std::setw(10) << "Backend"
            << std::right << std::setw(14) << "JIT ms"
            << std::setw(14) << "Lookup ms"
            << std::setw(12) << "ns/op"
            << std::setw(12) << "Speedup"
            << " Delta\n";

  std::cout << std::fixed;
  for (const auto &entry : entries) {
    const BenchmarkResult &res = entry.result;
    double baselineMs = baseline.lookup_ph_ms;
    double speedup = baselineMs > 0.0 ? (baselineMs / res.lookup_ph_ms) : 0.0;
    double improvement = baselineMs > 0.0
                             ? (1.0 - (res.lookup_ph_ms / baselineMs)) * 100.0
                             : 0.0;
    std::cout << std::left << std::setw(10) << entry.label
              << std::right << std::setw(14) << std::setprecision(2)
              << res.jit_compile_ms
              << std::setw(14) << std::setprecision(2)
              << res.lookup_ph_ms
              << std::setw(12) << std::setprecision(1) << res.lookup_ph_ns
              << std::setw(11) << std::setprecision(2) << speedup << "x"
              << " " << std::showpos << std::setprecision(1) << improvement
              << "%" << std::noshowpos << "\n";
  }
  std::cout << std::defaultfloat;

  return 0;
}

int RunBackendCompareProcess(const BenchmarkOptions &base, const char *argv0) {
  BenchmarkOptions options = base;
  ApplySeed3Bytes(&options);

#ifdef PH_WINDOWS
  std::cout << "Process-based backend compare unsupported on Windows.\n";
  return 1;
#endif

#ifndef PH_HAS_LLVM
  std::cout << "LLVM support disabled; backend compare skipped.\n";
  return 1;
#endif

#ifndef PH_HAS_RAWDOG_JIT
  std::cout << "RawDog support disabled; backend compare skipped.\n";
  return 1;
#endif

  const bool nativeOnlyProcessCompare =
      options.compact_pilot || (options.prefetch_batch && !options.index_batch);
  if (!nativeOnlyProcessCompare && !options.jit) {
    std::cerr << "--compare-backends-process requires JIT support.\n";
    return 1;
  }

  if (options.process_iterations == 0) {
    std::cerr << "--process-iterations must be > 0.\n";
    return 1;
  }

  if (options.jit_backend != BenchmarkOptions::JitBackend::Auto) {
    std::cerr << "--compare-backends-process ignores --jit-backend.\n";
  }

  BenchmarkOptions templateOptions = options;
  templateOptions.index32x2 = false;
  templateOptions.index32x4 = false;
  templateOptions.index32x8 = false;
  templateOptions.index32x16 = false;
  templateOptions.jit_vector_index32x2 = false;
  templateOptions.jit_vector_index32x4 = false;
  templateOptions.jit_vector_index32x8 = false;
  templateOptions.compare_backends = false;
  templateOptions.compare_backends_process = false;
  templateOptions.compare_isa = false;
  templateOptions.process_child = false;

  std::string exe = GetExecutablePath(argv0);

  struct BackendEntry {
    const char *label = nullptr;
    BenchmarkOptions options;
    double avg_ms = 0.0;
  };

  std::vector<BackendEntry> entries;
  entries.reserve(3);
  if (options.compact_pilot) {
    std::cout << "Skipping JIT backends for --compact-pilot (native C lookup)\n";
    BenchmarkOptions nativeOpts = templateOptions;
    nativeOpts.jit = false;
    entries.push_back({"native", nativeOpts, 0.0});
  } else {
    if (options.prefetch_batch) {
      BenchmarkOptions nativePrefetch = templateOptions;
      nativePrefetch.jit = false;
      nativePrefetch.prefetch_batch = true;
      nativePrefetch.index_batch = false;
      entries.push_back({"native", nativePrefetch, 0.0});
      if (!options.index_batch) {
        std::cout << "Skipping JIT backends for --prefetch-batch without "
                     "--index-batch (native C lookup)\n";
      }
    }
    if (!options.prefetch_batch || options.index_batch) {
      const bool llvm_supported = !options.bipartite && !options.fast_range;
      if (llvm_supported) {
        BenchmarkOptions llvmOpts = templateOptions;
        llvmOpts.prefetch_batch = false;
        llvmOpts.jit_backend = BenchmarkOptions::JitBackend::Llvm;
        entries.push_back({"llvm", llvmOpts, 0.0});
      } else {
        std::cout
            << "Skipping unsupported llvm backend for requested table mode\n";
      }
      BenchmarkOptions rawdogOpts = templateOptions;
      rawdogOpts.prefetch_batch = false;
      rawdogOpts.jit_backend = BenchmarkOptions::JitBackend::RawDog;
      entries.push_back({"rawdog", rawdogOpts, 0.0});
    }
  }

  for (auto &entry : entries) {
    std::vector<std::string> args = BuildChildArgs(entry.options, exe);
    if (entry.options.jit) {
      args.emplace_back(std::string("--jit-backend=") +
                        JitBackendToString(entry.options.jit_backend));
    }

    double total_ms = 0.0;
    for (size_t i = 0; i < options.process_iterations; ++i) {
      double elapsed_ms = 0.0;
      int runResult = RunChildProcess(args, &elapsed_ms);
      if (runResult != 0) {
        return runResult;
      }
      total_ms += elapsed_ms;
    }
    entry.avg_ms = total_ms / static_cast<double>(options.process_iterations);
  }

  size_t key_count = options.key_count;
  if (options.use_keys_file) {
    std::ifstream file(ResolveKeysFilePath(options.keys_file),
                       std::ios::binary | std::ios::ate);
    if (file) {
      std::streamsize size = file.tellg();
      if (size > 0 &&
          (size % static_cast<std::streamsize>(sizeof(ULONG))) == 0) {
        key_count = static_cast<size_t>(size / sizeof(ULONG));
      }
    }
  }

  if (entries.empty()) {
    std::cerr << "No supported backend entries available.\n";
    return 1;
  }

  const BackendEntry &baseline = entries.front();
  std::cout << "PerfectHash JIT backend process comparison\n";
  std::cout << "  Keys:       " << key_count << "\n";
  if (options.use_keys_file) {
    std::cout << "  Keys file:  " << options.keys_file << "\n";
  }
  std::cout << "  Hash:       " << options.hash_function_name << "\n";
  std::cout << "  Graph Impl: " << options.graph_impl << "\n";
  std::cout << "  Iterations: " << options.iterations << "\n";
  std::cout << "  Loops:      " << options.loops << "\n";
  std::cout << "  Proc iters: " << options.process_iterations << "\n";
  if (options.seed_count > 0) {
    std::cout << "  Seeds:      ";
    for (size_t i = 0; i < options.seed_count; ++i) {
      std::cout << "0x" << std::hex << options.seeds[i] << std::dec;
      if (i + 1 < options.seed_count) {
        std::cout << ",";
      }
    }
    std::cout << "\n";
  }
  if (options.use_fixed_attempts) {
    std::cout << "  Fixed Attempts: " << options.fixed_attempts << "\n";
  }
  if (options.use_max_solve_time) {
    std::cout << "  Max Solve Time: " << options.max_solve_time << "s\n";
  }

  std::cout << "Backend process summary (avg wall time, ms)\n";
  std::cout << std::left << std::setw(10) << "Backend"
            << std::right << std::setw(14) << "Avg ms"
            << std::setw(12) << "Speedup"
            << " Delta\n";

  std::cout << std::fixed;
  for (const auto &entry : entries) {
    double baselineMs = baseline.avg_ms;
    double speedup = baselineMs > 0.0 ? (baselineMs / entry.avg_ms) : 0.0;
    double improvement =
        baselineMs > 0.0 ? (1.0 - (entry.avg_ms / baselineMs)) * 100.0 : 0.0;
    std::cout << std::left << std::setw(10) << entry.label
              << std::right << std::setw(14) << std::setprecision(2)
              << entry.avg_ms
              << std::setw(11) << std::setprecision(2) << speedup << "x"
              << " " << std::showpos << std::setprecision(1) << improvement
              << "%" << std::noshowpos << "\n";
  }
  std::cout << std::defaultfloat;

  return 0;
}

#if defined(PH_HAS_GBENCH)
struct GBenchPinningState {
  PinnedWorkerAffinitySnapshot snapshot;
#if defined(__linux__)
  int unpin_depth = 0;
#endif
#if defined(PH_WINDOWS) || defined(__APPLE__)
  std::thread::id worker_thread_id;
  std::mutex dispatch_mu;
  std::condition_variable dispatch_cv;
  const std::function<void()> *pending_task = nullptr;
  bool has_pending_task = false;
  bool pending_task_done = false;
  bool worker_finished = false;
#endif
  std::mutex err_mu;
  std::string sticky_error;
};

GBenchPinningState *g_gbench_pinning_state = nullptr;

void RecordPinnedGBenchErrorIfActive(const std::string &error_msg) {
  GBenchPinningState *st = g_gbench_pinning_state;
  if (!st || error_msg.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(st->err_mu);
  if (st->sticky_error.empty()) {
    st->sticky_error = error_msg;
  }
}
#else
void RecordPinnedGBenchErrorIfActive(const std::string &error_msg) {
  (void)error_msg;
}
#endif

} // namespace

#if defined(PH_HAS_GBENCH)
int RunGoogleBenchmarks(int argc, char **argv);

uint32_t PhBenchEffectiveCompactPilotWorkers(size_t key_count,
                                             uint32_t requested_concurrency) {
  return EffectiveCompactPilotWorkers(key_count, requested_concurrency);
}

void PhBenchRunOnOriginalSolveThread(bool uses_solver_workers,
                                     const std::function<void()> &fn) {
  if (!uses_solver_workers) {
    fn();
    return;
  }
#if defined(__linux__)
  GBenchPinningState *st = g_gbench_pinning_state;
  if (!st || !st->snapshot.valid ||
      !pthread_equal(pthread_self(), st->snapshot.worker_tid)) {
    fn();
    return;
  }
  if (st->unpin_depth == 0) {
    if (sched_setaffinity(0,
                          st->snapshot.initial_mask.bytes,
                          st->snapshot.initial_mask.ptr) != 0) {
      std::lock_guard<std::mutex> lock(st->err_mu);
      if (st->sticky_error.empty()) {
        st->sticky_error =
            "sched_setaffinity failed while unpinning solve benchmark.";
      }
      return;
    }
  }
  ++st->unpin_depth;
  struct LinuxUnpinRestoreGuard {
    GBenchPinningState *state;
    ~LinuxUnpinRestoreGuard() {
      if (state->unpin_depth <= 0) {
        return;
      }
      --state->unpin_depth;
      if (state->unpin_depth == 0) {
        if (sched_setaffinity(0,
                              state->snapshot.pinned_mask.bytes,
                              state->snapshot.pinned_mask.ptr) != 0) {
          std::lock_guard<std::mutex> lock(state->err_mu);
          if (state->sticky_error.empty()) {
            state->sticky_error =
                "sched_setaffinity failed while restoring pinned benchmark "
                "CPU.";
          }
        }
      }
    }
  } restore_guard{st};
  fn();
#elif defined(PH_WINDOWS) || defined(__APPLE__)
  GBenchPinningState *st = g_gbench_pinning_state;
  if (!st || std::this_thread::get_id() != st->worker_thread_id) {
    fn();
    return;
  }
  std::unique_lock<std::mutex> lock(st->dispatch_mu);
  st->pending_task = &fn;
  st->pending_task_done = false;
  st->has_pending_task = true;
  st->dispatch_cv.notify_all();
  st->dispatch_cv.wait(lock, [st]() { return st->pending_task_done; });
#else
  fn();
#endif
}

bool PhBenchHasPinningError(std::string *error_out) {
  GBenchPinningState *st = g_gbench_pinning_state;
  if (!st) {
    return false;
  }
  std::lock_guard<std::mutex> lock(st->err_mu);
  if (st->sticky_error.empty()) {
    return false;
  }
  if (error_out) {
    *error_out = st->sticky_error;
  }
  return true;
}

bool PhBenchIsPinnedGBenchActive() {
  return g_gbench_pinning_state != nullptr;
}

int PhBenchQuerySolveCallerEligibleCpus(bool pinned_inline_solve) {
  return QuerySolveCallerEligibleCpuCount(pinned_inline_solve);
}

int PhBenchQueryPinnedLookupCpus(int *first_cpu_out) {
  return QueryCurrentThreadEligibleCpuCount(true, first_cpu_out);
}
#endif

int main(int argc, char **argv) {
  bool gbench_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (!argv[i]) {
      continue;
    }
    if (std::strcmp(argv[i], "--gbench") == 0 ||
        std::strncmp(argv[i], "--benchmark_", 12) == 0) {
      gbench_mode = true;
      break;
    }
  }

  if (gbench_mode) {
#if defined(PH_HAS_GBENCH)
    std::string gbench_ccd;
    bool gbench_keep_os_qos = false;
    bool gbench_pin_pcore = false;
    bool gbench_pin_cpu_set = false;
    uint32_t gbench_pin_cpu = 0;
    std::vector<char *> gbenchArgv;
    gbenchArgv.reserve(static_cast<size_t>(argc));
    if (argc > 0) {
      gbenchArgv.push_back(argv[0]);
    }
    for (int j = 1; j < argc; ++j) {
      if (!argv[j]) {
        continue;
      }
      if (std::strcmp(argv[j], "--gbench") == 0) {
        continue;
      }
      if (std::strcmp(argv[j], "--keep-os-qos") == 0) {
        gbench_keep_os_qos = true;
        continue;
      }
      if (std::strcmp(argv[j], "--pin-pcore") == 0) {
        gbench_pin_pcore = true;
        continue;
      }
      if (StartsWith(argv[j], "--ccd=")) {
        if (!ParseCcd(argv[j] + 6, &gbench_ccd)) {
          PrintUsage(argv[0]);
          return 1;
        }
        continue;
      }
      if (StartsWith(argv[j], "--pin-cpu=")) {
        uint32_t cpu_id = 0;
        if (!ParseDecimalCpuId(argv[j] + 10, &cpu_id)) {
          PrintUsage(argv ? argv[0] : nullptr);
          return 1;
        }
        gbench_pin_cpu = cpu_id;
        gbench_pin_cpu_set = true;
        continue;
      }
      gbenchArgv.push_back(argv[j]);
    }

    {
      std::string pin_arg_err;
      if (!ValidatePinningArguments(gbench_pin_pcore,
                                    gbench_pin_cpu_set,
                                    gbench_keep_os_qos,
                                    &pin_arg_err)) {
        std::cerr << pin_arg_err << "\n";
        return 1;
      }
    }

    ConfigureBenchmarkExecutionQos(gbench_keep_os_qos);
    int gbenchArgc = static_cast<int>(gbenchArgv.size());
    // Google Benchmark runs many different table sizes on one worker.
    // Honor explicit slice requests without guessing a common table size.
    if (!gbench_pin_cpu_set && !gbench_ccd.empty() && CpuCaches().asymmetric()) {
      if (gbench_ccd == "auto") {
        std::cerr << "--ccd=auto requires a single table. Use --ccd=vcache "
                     "or --ccd=freq for a Google Benchmark run.\n";
        return 1;
      }
      gbench_pin_pcore = true;
    }
    if (!gbench_pin_pcore && !gbench_pin_cpu_set) {
      return RunGoogleBenchmarks(gbenchArgc, gbenchArgv.data());
    }

    const BenchmarkCallerCpuPolicy caller_policy = CaptureCallerCpuPolicy();
#ifdef PH_WINDOWS
    if (caller_policy.query_failed) {
      std::cerr << caller_policy.query_error << "\n";
      return 1;
    }
#endif
    GBenchPinningState pinning_state;
    g_gbench_pinning_state = &pinning_state;
    bool pin_ok = false;
    std::string pin_err;
    int rc = 1;
    PlatformThread8MiB gbench_worker;
    if (!gbench_worker.Start(
            [&]() {
#if defined(PH_WINDOWS) || defined(__APPLE__)
              struct WorkerDoneGuard {
                GBenchPinningState *state;
                ~WorkerDoneGuard() {
                  {
                    std::lock_guard<std::mutex> lock(state->dispatch_mu);
                    state->worker_finished = true;
                  }
                  state->dispatch_cv.notify_all();
                }
              } done_guard{&pinning_state};
              pinning_state.worker_thread_id = std::this_thread::get_id();
#endif
              if (!PinCurrentWorkerThread(caller_policy,
                                          gbench_pin_pcore,
                                          gbench_pin_cpu_set,
                                          gbench_pin_cpu,
                                          gbench_keep_os_qos,
                                          CcdWorkingSet(gbench_ccd, 0),
                                          &pinning_state.snapshot,
                                          &pin_err)) {
                return;
              }
              pin_ok = true;
              rc = RunGoogleBenchmarks(gbenchArgc, gbenchArgv.data());
            },
            &pin_err)) {
      g_gbench_pinning_state = nullptr;
      std::cerr << pin_err << "\n";
      return 1;
    }
#if defined(PH_WINDOWS) || defined(__APPLE__)
    {
      std::unique_lock<std::mutex> lock(pinning_state.dispatch_mu);
      while (true) {
        pinning_state.dispatch_cv.wait(lock, [&]() {
          return pinning_state.has_pending_task ||
                 pinning_state.worker_finished;
        });
        if (pinning_state.has_pending_task) {
          const std::function<void()> *fn = pinning_state.pending_task;
          pinning_state.pending_task = nullptr;
          pinning_state.has_pending_task = false;
          lock.unlock();
          (*fn)();
          lock.lock();
          pinning_state.pending_task_done = true;
          pinning_state.dispatch_cv.notify_all();
        } else if (pinning_state.worker_finished) {
          break;
        }
      }
    }
#endif
    gbench_worker.Join();
    g_gbench_pinning_state = nullptr;
    if (!pin_ok) {
      std::cerr << pin_err << "\n";
      return 1;
    }
    if (!pinning_state.sticky_error.empty()) {
      std::cerr << pinning_state.sticky_error << "\n";
      return 1;
    }
    return rc;
#else
    std::cerr << "Google Benchmark support was disabled at build time "
                 "(-DPERFECTHASH_ENABLE_GBENCH=OFF).\n";
    return 1;
#endif
  }

  BenchmarkOptions options;
  if (!ParseArguments(argc, argv, &options)) {
    PrintUsage(argv ? argv[0] : nullptr);
    return 1;
  }

  if (options.compare_backends_process &&
      (options.compare_isa || options.compare_backends)) {
    std::cerr << "--compare-backends-process is mutually exclusive with "
                 "--compare-isa and --compare-backends.\n";
    return 1;
  }
  if (options.compare_backends && options.compare_isa) {
    std::cerr << "--compare-isa and --compare-backends are mutually "
                 "exclusive.\n";
    return 1;
  }

  ConfigureBenchmarkExecutionQos(options.keep_os_qos);

  if (options.compare_backends_process) {
    return RunBackendCompareProcess(options, argv ? argv[0] : nullptr);
  }

  PinnedBenchmarkExecutor pinned_executor;
  struct ScopedExecutorBinding {
    explicit ScopedExecutorBinding(PinnedBenchmarkExecutor *exec) {
      g_pinned_benchmark_executor = exec;
    }
    ~ScopedExecutorBinding() { g_pinned_benchmark_executor = nullptr; }
  };

  BenchmarkCallerCpuPolicy standalone_caller_policy;
  if (options.pin_cpu_set || (options.pin_pcore && !CpuCaches().asymmetric())) {
    standalone_caller_policy = CaptureCallerCpuPolicy();
#ifdef PH_WINDOWS
    if (standalone_caller_policy.query_failed) {
      std::cerr << standalone_caller_policy.query_error << "\n";
      return 1;
    }
#endif
    std::string pin_err;
    if (!pinned_executor.Start(standalone_caller_policy,
                               options.pin_pcore,
                               options.pin_cpu_set,
                               options.pin_cpu,
                               options.keep_os_qos,
                               &pin_err)) {
      std::cerr << pin_err << "\n";
      return 1;
    }
  }
  ScopedExecutorBinding executor_binding(
      pinned_executor.IsActive() ? &pinned_executor : nullptr);

  if (options.process_child) {
    return RunBenchmark(options, nullptr, false);
  }

  if (options.compare_backends) {
    return RunBackendCompare(options);
  }

  if (options.compare_isa) {
    return RunCompare(options);
  }

  return RunBenchmark(options, nullptr, true);
}
