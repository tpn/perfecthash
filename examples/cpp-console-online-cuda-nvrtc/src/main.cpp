#include <PerfectHash/PerfectHashOnlineJit.h>

#include <cuda.h>
#include <cuda_runtime_api.h>
#ifdef PH_ONLINE_CUDA_ENABLE_NVRTC
#include <nvJitLink.h>
#include <nvrtc.h>
#endif

#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

#ifdef PH_ONLINE_CUDA_ENABLE_AOT
#include <PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh>

cudaError_t PrepareAot(perfecthash::cuda::PLAN&,
                       const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR&,
                       size_t, bool, bool, int);
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using steady_clock = std::chrono::steady_clock;

std::string to_hex(std::uint32_t value)
{
  std::ostringstream stream;
  stream << "0x" << std::uppercase << std::hex << value;
  return stream.str();
}

bool succeeded(std::int32_t hr) { return hr >= 0; }

bool is_supported_hash_name(std::string const& name)
{
  return (name == "multiplyshiftr" ||
          name == "multiplyshiftrx" ||
          name == "mulshrolate2rx" ||
#ifdef PH_ONLINE_CUDA_HAS_XOR_SHIFT_MULTIPLY
          name == "xorshiftmultiplyrx" ||
          name == "multiplyxorshiftmultiplyrx" ||
#endif
          name == "mulshrolate4rx");
}

PH_ONLINE_JIT_HASH_FUNCTION parse_hash_function(std::string const& name)
{
  if (name == "multiplyshiftr") { return PhOnlineJitHashMultiplyShiftR; }
  if (name == "multiplyshiftrx") { return PhOnlineJitHashMultiplyShiftRX; }
  if (name == "mulshrolate2rx") { return PhOnlineJitHashMulshrolate2RX; }
  if (name == "mulshrolate4rx") { return PhOnlineJitHashMulshrolate4RX; }
#ifdef PH_ONLINE_CUDA_HAS_XOR_SHIFT_MULTIPLY
  if (name == "xorshiftmultiplyrx") { return PhOnlineJitHashXorShiftMultiplyRX; }
  if (name == "multiplyxorshiftmultiplyrx") { return PhOnlineJitHashMultiplyXorShiftMultiplyRX; }
#endif
  return PhOnlineJitHashMulshrolate4RX;
}

enum class compile_mode { ptx, lto, aot, rawdog_ptx, rawdog_ptx_reusable, rawdog_cubin };

bool reusable_kernel(compile_mode mode)
{
  return mode == compile_mode::rawdog_ptx_reusable || mode == compile_mode::rawdog_cubin;
}

enum class lookup_mode {
  direct,
  smem,
  twophase_smem,
  twophase_smem_coalesced,
  split,
  warpcache,
  blocksort
};
enum class table_load_mode { generic, readonly };
enum class l2_persist_mode { off, auto_guard, on };

compile_mode parse_compile_mode(std::string const& name)
{
  if (name == "ptx") { return compile_mode::ptx; }
  if (name == "lto") { return compile_mode::lto; }
  if (name == "aot") { return compile_mode::aot; }
  if (name == "rawdog-ptx") { return compile_mode::rawdog_ptx; }
  if (name == "rawdog-ptx-reusable") { return compile_mode::rawdog_ptx_reusable; }
  if (name == "rawdog-cubin") { return compile_mode::rawdog_cubin; }
  return compile_mode::ptx;
}

char const* compile_mode_to_string(compile_mode mode)
{
  switch (mode) {
    case compile_mode::ptx: return "ptx";
    case compile_mode::lto: return "lto";
    case compile_mode::aot: return "aot";
    case compile_mode::rawdog_ptx: return "rawdog-ptx";
    case compile_mode::rawdog_ptx_reusable: return "rawdog-ptx-reusable";
    case compile_mode::rawdog_cubin: return "rawdog-cubin";
  }
  return "unknown";
}

bool is_supported_backend_name(std::string const& name)
{
  return (name == "none" || name == "auto" || name == "rawdog-jit" ||
          name == "llvm-jit");
}

PH_ONLINE_JIT_BACKEND parse_backend(std::string const& name)
{
  if (name == "rawdog-jit") { return PhOnlineJitBackendRawDogJit; }
  if (name == "llvm-jit") { return PhOnlineJitBackendLlvmJit; }
  if (name == "auto") { return PhOnlineJitBackendAuto; }
  return PhOnlineJitBackendRawDogJit;
}

char const* backend_to_string(PH_ONLINE_JIT_BACKEND backend)
{
  switch (backend) {
    case PhOnlineJitBackendAuto: return "auto";
    case PhOnlineJitBackendRawDogJit: return "rawdog-jit";
    case PhOnlineJitBackendLlvmJit: return "llvm-jit";
  }
  return "unknown";
}

void preload_llvm_runtime_library(std::string const& backend_name)
{
#if !defined(_WIN32) && defined(PH_ONLINE_JIT_LLVM_LIBRARY_PATH)
  if (backend_name == "llvm-jit" || backend_name == "auto") {
    void* handle = dlopen(PH_ONLINE_JIT_LLVM_LIBRARY_PATH, RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
      std::cerr << "Warning: unable to preload LLVM runtime from "
                << PH_ONLINE_JIT_LLVM_LIBRARY_PATH << ": " << dlerror() << "\n";
    }
  }
#else
  (void)backend_name;
#endif
}

bool is_supported_lookup_mode_name(std::string const& name)
{
  return (name == "direct" || name == "smem" ||
          name == "twophase-smem" || name == "twophase-smem-coalesced" ||
          name == "split" || name == "warpcache" || name == "blocksort");
}

lookup_mode parse_lookup_mode(std::string const& name)
{
  if (name == "direct") { return lookup_mode::direct; }
  if (name == "smem") { return lookup_mode::smem; }
  if (name == "twophase-smem") { return lookup_mode::twophase_smem; }
  if (name == "twophase-smem-coalesced") { return lookup_mode::twophase_smem_coalesced; }
  if (name == "split") { return lookup_mode::split; }
  if (name == "warpcache") { return lookup_mode::warpcache; }
  if (name == "blocksort") { return lookup_mode::blocksort; }
  return lookup_mode::direct;
}

char const* lookup_mode_to_string(lookup_mode mode)
{
  switch (mode) {
    case lookup_mode::direct: return "direct";
    case lookup_mode::smem: return "smem";
    case lookup_mode::twophase_smem: return "twophase-smem";
    case lookup_mode::twophase_smem_coalesced: return "twophase-smem-coalesced";
    case lookup_mode::split: return "split";
    case lookup_mode::warpcache: return "warpcache";
    case lookup_mode::blocksort: return "blocksort";
  }
  return "unknown";
}

table_load_mode parse_table_load_mode(std::string const& name)
{
  if (name == "generic") { return table_load_mode::generic; }
  if (name == "readonly") { return table_load_mode::readonly; }
  return table_load_mode::generic;
}

char const* table_load_mode_to_string(table_load_mode mode)
{
  switch (mode) {
    case table_load_mode::generic: return "generic";
    case table_load_mode::readonly: return "readonly";
  }
  return "unknown";
}

bool is_supported_l2_persist_name(std::string const& name)
{
  return (name == "off" || name == "auto" || name == "on");
}

l2_persist_mode parse_l2_persist_mode(std::string const& name)
{
  if (name == "auto") { return l2_persist_mode::auto_guard; }
  if (name == "on") { return l2_persist_mode::on; }
  return l2_persist_mode::off;
}

char const* l2_persist_mode_to_string(l2_persist_mode mode)
{
  switch (mode) {
    case l2_persist_mode::off: return "off";
    case l2_persist_mode::auto_guard: return "auto";
    case l2_persist_mode::on: return "on";
  }
  return "unknown";
}

struct options {
  std::string hash_name = "mulshrolate4rx";
  std::string compile_mode_name;
  std::string lookup_mode_name = "direct";
  std::string table_load_mode_name;
  std::string l2_persist_name = "off";
  std::string cpu_backend_name = "none";
  std::string keys_file;
  std::string probe_keys_file;
  std::string source_out_path;
  std::string cubin_path;
  int emit_only_sm = 0;
  int device_ordinal = 0;
  int build_threads = 0;
  int initial_resizes = 0;
  int items_per_thread = 4;
  int threads = 128;
  int cpu_vector_width = 16;
  int iterations = 10;
  int warmup = 2;
  std::optional<std::uint64_t> rng_seed;
  std::uint64_t synthetic_keys = 0;
  std::uint64_t probe_count = 0;
  std::uint64_t max_keys = 0;
  std::uint64_t max_probe_keys = 0;
  std::size_t l2_flush_mb = 0;
  bool has_synthetic_keys = false;
  bool has_probe_count = false;
  bool cuda_solve = false;
  bool no_table_resize = false;
  bool cuda_pilot = false;
  int attempts_before_resize = 0;
  bool compact_pilot = false;
  bool fastrange = false;
  bool bipartite = false;
  bool stream_io = false;
  bool dump_fragment = false;
  bool csv = false;
  bool csv_header = false;
  bool cpu_strict_vector_width = false;
  bool analyze_slot_reuse = false;
  bool analysis_only = false;
  bool embed_table_data = false;
  bool verify = true;
};

// Capture the identity of a disk file without following its name again.
// Pipes and devices such as /dev/stdout need no truncation.
struct file_identity {
  std::uint64_t volume;
  std::uint64_t index;

  void reject_alias(file_identity const& input) const
  {
    if (volume == input.volume && index == input.index) {
      throw std::runtime_error("--source-out must be separate from the key and probe files");
    }
  }
};

#if defined(_WIN32)
file_identity disk_identity(HANDLE handle)
{
  BY_HANDLE_FILE_INFORMATION info{};
  if (!GetFileInformationByHandle(handle, &info)) {
    throw std::runtime_error("Cannot identify --source-out or input file");
  }
  return {info.dwVolumeSerialNumber,
          (std::uint64_t{info.nFileIndexHigh} << 32) | info.nFileIndexLow};
}
#endif

struct benchmark_result {
  std::optional<file_identity> build_file;
  std::optional<file_identity> probe_file;
  std::string key_source;
  std::string probe_source;
  std::string hash_name;
  std::string table_variant;
  std::string device_name;
  std::string cpu_backend_requested;
  std::string cpu_backend_effective;
  std::string cpu_key_mode;
  compile_mode mode = compile_mode::ptx;
  lookup_mode lookup = lookup_mode::direct;
  table_load_mode table_load = table_load_mode::generic;
  l2_persist_mode l2_persist_requested = l2_persist_mode::off;
  bool l2_persist_active = false;
  std::size_t l2_persist_window_bytes = 0;
  std::size_t l2_cache_bytes = 0;
  std::size_t l2_persist_max_bytes = 0;
  std::size_t l2_flush_mb = 0;
  bool stream_io = false;
  bool compact_pilot = false;
  bool fastrange = false;
  bool bipartite = false;
  int device_ordinal = 0;
  int items_per_thread = 0;
  int threads = 0;
  int blocks = 0;
  int warmup = 0;
  int iterations = 0;
  int cpu_vector_requested = 0;
  int cpu_vector_effective = 0;
  int major = 0;
  int minor = 0;
  std::size_t dynamic_smem_bytes = 0;
  std::uint32_t twophase_partitions = 0;
  bool embedded_table_data = false;
  bool cpu_enabled = false;
  bool cpu_strict_vector_width = false;
  bool cpu_jit_enabled = false;
  bool slot_reuse_analyzed = false;
  std::size_t key_count = 0;
  std::size_t key_bytes = 0;
  std::size_t probe_key_count = 0;
  std::size_t probe_key_bytes = 0;
  std::size_t table_data_bytes = 0;
  std::size_t table_data_elements = 0;
  std::size_t fragment_bytes = 0;
  std::size_t combined_bytes = 0;
  std::size_t image_bytes = 0;
  std::uint32_t table_data_element_size = 0;
  std::int32_t cpu_compile_hr = 0;
  std::size_t host_rss_before_build_bytes = 0;
  std::size_t host_rss_after_build_bytes = 0;
  std::size_t host_rss_delta_bytes = 0;
  std::size_t host_peak_rss_bytes = 0;
  std::size_t vram_explicit_bytes = 0;
  std::size_t vram_total_bytes = 0;
  double build_ms = 0.0;
  double build_input_ms = 0.0;
  std::uint32_t attempts_before_resize = 0;
  double table_export_ms = 0.0;
  double emit_ms = 0.0;
  double compose_ms = 0.0;
  double compile_ms = 0.0;
  double link_ms = 0.0;
  double module_load_ms = 0.0;
  double kernel_setup_ms = 0.0;
  double membership_setup_ms = 0.0;
  double aot_cached_setup_ms = 0.0;
  double alloc_ms = 0.0;
  double h2d_ms = 0.0;
  double table_h2d_ms = 0.0;
  double cpu_compile_ms = 0.0;
  double cpu_lookup_avg_ms = 0.0;
  double cpu_lookup_min_ms = 0.0;
  double cpu_lookup_max_ms = 0.0;
  double cpu_lookup_ns_per_key = 0.0;
  double slot_compute_avg_ms = 0.0;
  double slot_gather_avg_ms = 0.0;
  double warp_unique_requests_avg = 0.0;
  double warp_duplicate_ratio = 0.0;
  double block_unique_requests_avg = 0.0;
  double block_duplicate_ratio = 0.0;
  double kernel_avg_ms = 0.0;
  double kernel_min_ms = 0.0;
  double kernel_max_ms = 0.0;
  double gpu_lookup_ns_per_key = 0.0;
  double gpu_lookup_gkeys_per_sec = 0.0;
  double slot_compute_ns_per_key = 0.0;
  double slot_gather_ns_per_key = 0.0;
  double d2h_ms = 0.0;
  double verify_ms = 0.0;
  std::uint32_t index_min = 0;
  std::uint32_t index_max = 0;
  std::size_t index_span = 0;
};

void print_usage(char const* argv0)
{
  std::cout
    << "Usage: " << argv0
    << " [--keys-file <path>] [--synthetic-keys <N>] [--probe-keys-file <path>] [--probe-count <N>]\n"
       "       [--max-keys <N>] [--max-probe-keys <N>] [--hash <name>]\n"
#if defined(PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR) && \
    (defined(PH_ONLINE_CUDA_ENABLE_NVRTC) || defined(PH_ONLINE_CUDA_ENABLE_AOT))
       "       [--cuda-pilot]\n"
#endif
       "       [--compact-pilot|--cuda-solve] [--cuda-attempts-before-resize <N>]\n"
       "       [--fastrange] [--bipartite] [--build-threads <N>] [--rng-seed <N>]\n"
       "       [--no-table-resize | --initial-resizes <N>]\n"
       "       [--items-per-thread <N>] [--threads <N>] [--iterations <N>]\n"
       "       [--warmup <N>] [--device <ordinal>] [--compile-mode <"
#ifdef PH_ONLINE_CUDA_ENABLE_NVRTC
       "ptx|lto"
#ifdef PH_ONLINE_CUDA_HAS_RAWDOG_PTX
       "|rawdog-ptx"
#endif
#else
       "rawdog-ptx"
#endif
#ifdef PH_ONLINE_CUDA_HAS_REUSABLE_PTX
       "|rawdog-ptx-reusable|rawdog-cubin"
#endif
#ifdef PH_ONLINE_CUDA_ENABLE_AOT
       "|aot"
#endif
       ">]\n"
       "       [--lookup-mode <direct|smem|twophase-smem|twophase-smem-coalesced|split|warpcache|blocksort>]\n"
       "       [--table-load-mode <generic|readonly>] [--l2-persist <off|auto|on>] [--l2-flush-mb <N>] [--stream-io]\n"
       "       [--cpu-backend <none|rawdog-jit|llvm-jit|auto>]\n"
       "       [--cpu-vector-width <1|2|4|8|16>] [--cpu-strict-vector-width <0|1>]\n"
       "       [--analyze-slot-reuse] [--analysis-only]\n"
       "       [--dump-fragment] [--source-out <path>] [--embed-table-data]\n"
#ifdef PH_ONLINE_CUDA_HAS_REUSABLE_PTX
       "       [--emit-only-sm <N> | --cubin <path>]\n"
#endif
       "       [--csv] [--csv-header]\n"
       "       [--no-verify]\n";
  std::cout << "Hash names: multiplyshiftr, multiplyshiftrx, mulshrolate2rx,\n";
  std::cout << "            mulshrolate4rx"
#ifdef PH_ONLINE_CUDA_HAS_XOR_SHIFT_MULTIPLY
               ", xorshiftmultiplyrx,\n            multiplyxorshiftmultiplyrx"
#endif
               "\n";
}

double elapsed_ms(steady_clock::time_point start, steady_clock::time_point end)
{
  return std::chrono::duration<double, std::milli>(end - start).count();
}

std::string format_bytes(std::size_t bytes)
{
  static constexpr char const* suffixes[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  double value = static_cast<double>(bytes);
  std::size_t suffix_index = 0;
  while (value >= 1024.0 && suffix_index < (std::size(suffixes) - 1)) {
    value /= 1024.0;
    ++suffix_index;
  }

  std::ostringstream stream;
  stream << std::fixed << std::setprecision(suffix_index == 0 ? 0 : 2)
         << value << suffixes[suffix_index];
  return stream.str();
}

std::string csv_escape(std::string const& value)
{
  std::string escaped = "\"";
  escaped.reserve(value.size() + 2);
  for (char c : value) {
    if (c == '"') { escaped += "\"\""; }
    else { escaped.push_back(c); }
  }
  escaped.push_back('"');
  return escaped;
}

std::string cu_result_to_string(CUresult result)
{
  char const* name = nullptr;
  char const* desc = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &desc);
  std::ostringstream stream;
  stream << (name ? name : "CUDA_ERROR") << ": " << (desc ? desc : "unknown");
  return stream.str();
}

#ifdef PH_ONLINE_CUDA_ENABLE_NVRTC
std::string nvrtc_result_to_string(nvrtcResult result)
{
  return nvrtcGetErrorString(result);
}

std::string nvjitlink_result_to_string(nvJitLinkResult result)
{
  std::ostringstream stream;
  stream << "nvJitLink(" << static_cast<int>(result) << ")";
  return stream.str();
}
#endif

void throw_if_bad(CUresult result, char const* what)
{
  if (result != CUDA_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed: " +
                             cu_result_to_string(result));
  }
}

void throw_if_bad(cudaError_t result, char const* what)
{
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(what) + " failed: " +
                             cudaGetErrorString(result));
  }
}

void throw_if_bad(std::int32_t hr, char const* what)
{
  if (!succeeded(hr)) {
    throw std::runtime_error(std::string(what) + " failed: " +
                             to_hex(static_cast<std::uint32_t>(hr)));
  }
}

#ifdef PH_ONLINE_CUDA_ENABLE_NVRTC
std::string get_nvrtc_log(nvrtcProgram program)
{
  std::size_t log_size = 0;
  if (nvrtcGetProgramLogSize(program, &log_size) != NVRTC_SUCCESS || log_size == 0) {
    return {};
  }
  std::string log(log_size, '\0');
  if (nvrtcGetProgramLog(program, log.data()) != NVRTC_SUCCESS) { return {}; }
  return log;
}

std::string get_nvjitlink_log(nvJitLinkHandle handle, bool error_log)
{
  std::size_t log_size = 0;
  nvJitLinkResult result =
    error_log ? nvJitLinkGetErrorLogSize(handle, &log_size)
              : nvJitLinkGetInfoLogSize(handle, &log_size);
  if (result != NVJITLINK_SUCCESS || log_size == 0) { return {}; }
  std::string log(log_size, '\0');
  result = error_log ? nvJitLinkGetErrorLog(handle, log.data())
                     : nvJitLinkGetInfoLog(handle, log.data());
  if (result != NVJITLINK_SUCCESS) { return {}; }
  return log;
}
#endif

std::uint64_t splitmix64_bijection(std::uint64_t x)
{
  x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27u)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31u);
}

std::vector<std::uint64_t> make_sample_keys()
{
  std::vector<std::uint64_t> keys;
  keys.reserve(64);
  constexpr std::uint64_t high_bits = (1ULL << 40);
  for (std::uint64_t key : {1ull,  3ull,  5ull,  7ull,  11ull, 13ull, 17ull, 19ull,
                            23ull, 29ull, 31ull, 37ull, 41ull, 43ull, 47ull, 53ull,
                            59ull, 61ull, 67ull, 71ull, 73ull, 79ull, 83ull, 89ull,
                            97ull, 101ull, 103ull, 107ull, 109ull, 113ull, 127ull, 131ull,
                            137ull, 139ull, 149ull, 151ull, 157ull, 163ull, 167ull, 173ull,
                            179ull, 181ull, 191ull, 193ull, 197ull, 199ull, 211ull, 223ull,
                            227ull, 229ull, 233ull, 239ull, 241ull, 251ull, 257ull, 263ull,
                            269ull, 271ull, 277ull, 281ull, 283ull, 293ull, 307ull, 311ull}) {
    keys.push_back(high_bits | key);
  }
  return keys;
}

constexpr std::uint64_t kMaxChm01BuildKeys = 2000000000ULL;
constexpr std::uint64_t kMaxPilotBuildKeys = 0xFFFFFFFFULL;
constexpr std::uint64_t kMaxTwophaseProbeKeys =
  static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) / 2ull;
constexpr std::uint64_t kMaxAddressableKeys =
  static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(std::uint64_t));

std::vector<std::uint64_t> make_synthetic_keys(std::uint64_t count, bool full_width_64)
{
  if (count == 0) {
    throw std::runtime_error("synthetic-keys must be > 0");
  }
  const std::uint64_t max_keys = full_width_64 ? kMaxPilotBuildKeys : kMaxChm01BuildKeys;
  if (count > max_keys || count > kMaxAddressableKeys) {
    throw std::runtime_error(full_width_64
      ? "synthetic-keys exceeds PerfectHash PilotMphf maximum key count (2^32 - 1)"
      : "synthetic-keys exceeds PerfectHash CHM01 maximum key count (2,000,000,000)");
  }

  std::vector<std::uint64_t> keys(static_cast<std::size_t>(count));
  if (full_width_64) {
    for (std::uint64_t i = 0; i < count; ++i) {
      keys[static_cast<std::size_t>(i)] = splitmix64_bijection(i + 0x9e3779b97f4a7c15ULL);
    }
  } else {
    unsigned active_bits = 1u;
    while ((1ULL << active_bits) <= count && active_bits < 32u) {
      ++active_bits;
    }
    const unsigned lo_bits = active_bits / 2u;
    const unsigned hi_bits = active_bits - lo_bits;
    const std::uint32_t lo_mask = (1u << lo_bits) - 1u;
    const std::uint32_t hi_mask = (1u << hi_bits) - 1u;

    auto permute_within_bits = [&](std::uint32_t x) -> std::uint32_t {
      std::uint32_t l = x & lo_mask;
      std::uint32_t r = (x >> lo_bits) & hi_mask;
      for (unsigned round = 0u; round < 4u; ++round) {
        std::uint32_t f_r = (r * 0x9e3779b1u + round * 0x85ebca6bu);
        f_r ^= f_r >> 11u;
        l = (l ^ f_r) & lo_mask;
        std::uint32_t f_l = (l * 0xc2b2ae35u + round * 0x27d4eb2fu);
        f_l ^= f_l >> 9u;
        r = (r ^ f_l) & hi_mask;
      }
      return l | (r << lo_bits);
    };

    const std::uint32_t zero_replacement = permute_within_bits(0u);
    for (std::uint64_t i = 0; i < count; ++i) {
      std::uint32_t v = permute_within_bits(static_cast<std::uint32_t>(i + 1u));
      if (v == 0u) {
        v = zero_replacement;
      }
      // Split the minimal active bit budget across two non-adjacent bit-runs
      // inside a 64-bit key so CHM01 exercises lossless 64-to-32 downsizing
      // without triggering exhaustive C(32, k) subset-mask searches at large N.
      const std::uint64_t lo_part = static_cast<std::uint64_t>(v & lo_mask) << 4u;
      const std::uint64_t hi_part = static_cast<std::uint64_t>((v >> lo_bits) & hi_mask) << 36u;
      keys[static_cast<std::size_t>(i)] = hi_part | lo_part;
    }
  }
  return keys;
}

std::vector<std::uint64_t> make_random_member_probes(std::vector<std::uint64_t> const& build_keys,
                                                     std::uint64_t probe_count)
{
  if (probe_count > kMaxAddressableKeys) {
    throw std::runtime_error("probe-count exceeds addressable key capacity");
  }
  std::vector<std::uint64_t> probes(static_cast<std::size_t>(probe_count));
  const std::uint64_t n = static_cast<std::uint64_t>(build_keys.size());
  for (std::uint64_t i = 0; i < probe_count; ++i) {
    const std::uint64_t r = splitmix64_bijection(i + 0x517cc1b727220a95ULL);
    probes[static_cast<std::size_t>(i)] = build_keys[static_cast<std::size_t>(r % n)];
  }
  return probes;
}

std::vector<std::uint64_t> load_keys_file(std::string const& path,
                                          std::uint64_t max_keys,
                                          std::uint64_t hard_limit_keys,
                                          char const* hard_limit_error,
                                          std::optional<file_identity>& identity)
{
  // Record the identity of the file we actually read. A symlink can point
  // at a different snapshot by the time the solver returns.
  auto close = [](std::FILE* file) { std::fclose(file); };
  std::unique_ptr<std::FILE, decltype(close)> input(std::fopen(path.c_str(), "rb"), close);
  if (!input) {
    throw std::runtime_error("Unable to open keys file: " + path);
  }

#if defined(_WIN32)
  auto const handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(input.get())));
  LARGE_INTEGER length{};
  if (!GetFileSizeEx(handle, &length) || length.QuadPart < 0) {
    throw std::runtime_error("Unable to determine keys file size: " + path);
  }
  auto const size = static_cast<std::uint64_t>(length.QuadPart);
  identity = disk_identity(handle);
#else
  struct stat info{};
  if (fstat(fileno(input.get()), &info) || !S_ISREG(info.st_mode) || info.st_size < 0) {
    throw std::runtime_error("Unable to determine keys file size: " + path);
  }
  auto const size = static_cast<std::uint64_t>(info.st_size);
  identity = file_identity{static_cast<std::uint64_t>(info.st_dev),
                           static_cast<std::uint64_t>(info.st_ino)};
#endif
  if ((size % sizeof(std::uint64_t)) != 0) {
    throw std::runtime_error("Keys file size is not a multiple of 8 bytes: " + path);
  }

  auto const available_keys = size / sizeof(std::uint64_t);
  auto const keys_to_read =
    (max_keys != 0 && max_keys < available_keys) ? max_keys : available_keys;
  if (keys_to_read > hard_limit_keys || keys_to_read > kMaxAddressableKeys) {
    throw std::runtime_error(hard_limit_error);
  }

  std::vector<std::uint64_t> keys(static_cast<std::size_t>(keys_to_read));
  if (!keys.empty() &&
      std::fread(keys.data(), sizeof(std::uint64_t), keys.size(), input.get()) != keys.size()) {
    throw std::runtime_error("Unable to read keys file contents: " + path);
  }

  return keys;
}

double ns_per_key(double milliseconds, std::size_t key_count)
{
  if (key_count == 0) { return 0.0; }
  return (milliseconds * 1'000'000.0) / static_cast<double>(key_count);
}

double gkeys_per_sec(double milliseconds, std::size_t key_count)
{
  if (milliseconds <= 0.0 || key_count == 0) { return 0.0; }
  return (static_cast<double>(key_count) / (milliseconds * 1e-3)) / 1e9;
}

std::size_t current_rss_bytes()
{
#if defined(__linux__)
  long page_size = sysconf(_SC_PAGESIZE);
  std::ifstream input("/proc/self/statm");
  std::size_t total_pages = 0;
  std::size_t resident_pages = 0;
  if (input >> total_pages >> resident_pages) {
    return resident_pages * static_cast<std::size_t>(page_size);
  }
#endif
  return 0;
}

std::size_t peak_rss_bytes()
{
#if !defined(_WIN32)
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
    return static_cast<std::size_t>(usage.ru_maxrss);
#else
    return static_cast<std::size_t>(usage.ru_maxrss) * 1024ull;
#endif
  }
#endif
  return 0;
}

std::uint64_t extract_bits64(std::uint64_t value, std::uint64_t bitmap)
{
  std::uint64_t result = 0;
  std::uint64_t out_bit = 0;
  while (bitmap != 0) {
    auto const lsb = bitmap & (~bitmap + 1);
    if ((value & lsb) != 0) {
      result |= (1ULL << out_bit);
    }
    bitmap ^= lsb;
    ++out_bit;
  }
  return result;
}

std::uint64_t mask_from_bits(std::uint32_t bits)
{
  return (bits >= 64u) ? std::numeric_limits<std::uint64_t>::max()
                       : ((1ULL << bits) - 1ULL);
}

std::uint32_t downsize_key64(std::uint64_t key, PH_ONLINE_JIT_TABLE_INFO const& info)
{
  auto const original_key_mask = mask_from_bits(info.OriginalKeySizeInBytes * 8u);
  auto const key_mask = mask_from_bits(info.KeySizeInBytes * 8u);
  key &= original_key_mask;
  if (info.DownsizeBitmap != 0) {
    return static_cast<std::uint32_t>(extract_bits64(key, info.DownsizeBitmap) & key_mask);
  }
  return static_cast<std::uint32_t>(key & key_mask);
}

std::uint32_t rotr32_host(std::uint32_t value, std::uint32_t shift)
{
  shift &= 31u;
  if (shift == 0u) { return value; }
  return (value >> shift) | (value << (32u - shift));
}

std::uint32_t fast_range32_host(std::uint32_t value, std::uint32_t range)
{
  return static_cast<std::uint32_t>(
    (static_cast<std::uint64_t>(value) * static_cast<std::uint64_t>(range)) >> 32u);
}

struct host_slot_pair {
  std::uint32_t first = 0;
  std::uint32_t second = 0;
};

host_slot_pair slot_pair_from_key_host(std::uint64_t key,
                                       PH_ONLINE_JIT_HASH_FUNCTION hash_function,
                                       PH_ONLINE_JIT_TABLE_INFO const& info,
                                       bool fastrange,
                                       std::uint32_t second_offset)
{
  auto const downsized = downsize_key64(key, info);
  auto const seed1 = static_cast<std::uint64_t>(info.Seed1);
  auto const seed2 = static_cast<std::uint64_t>(info.Seed2);
  auto const seed4 = static_cast<std::uint64_t>(info.Seed4);
  auto const seed5 = static_cast<std::uint64_t>(info.Seed5);
  auto const seed3_byte1 = (info.Seed3 & 0xffu);
  auto const seed3_byte2 = ((info.Seed3 >> 8u) & 0xffu);
  auto const seed3_byte3 = ((info.Seed3 >> 16u) & 0xffu);

  if (fastrange) {
    auto const d32 = static_cast<std::uint32_t>(downsized);
    auto const s1 = static_cast<std::uint32_t>(seed1);
    auto const s2 = static_cast<std::uint32_t>(seed2);
    auto const s4 = static_cast<std::uint32_t>(seed4);
    auto const s5 = static_cast<std::uint32_t>(seed5);
    std::uint32_t u1 = 0;
    std::uint32_t u2 = 0;
    switch (hash_function) {
      case PhOnlineJitHashMultiplyShiftR:
        u1 = rotr32_host(d32 * s1, seed3_byte1);
        u2 = rotr32_host(d32 * s2, seed3_byte2);
        break;
      case PhOnlineJitHashMultiplyShiftRX:
        u1 = d32 * s1;
        u2 = d32 * s2;
        break;
      case PhOnlineJitHashMulshrolate2RX:
        u1 = rotr32_host(d32 * s1, seed3_byte2);
        u2 = rotr32_host(d32 * s2, seed3_byte3);
        break;
      case PhOnlineJitHashMulshrolate4RX:
        u1 = rotr32_host(d32 * s1, seed3_byte2) * s4;
        u2 = rotr32_host(d32 * s2, seed3_byte3) * s5;
        break;
#ifdef PH_ONLINE_CUDA_HAS_XOR_SHIFT_MULTIPLY
      case PhOnlineJitHashXorShiftMultiplyRX:
        u1 = (d32 ^ (d32 >> (seed3_byte2 & 31u))) * s1;
        u2 = (d32 ^ (d32 >> (seed3_byte3 & 31u))) * s2;
        break;
      case PhOnlineJitHashMultiplyXorShiftMultiplyRX: {
        auto const t1 = d32 * s1;
        auto const t2 = d32 * s2;
        u1 = (t1 ^ (t1 >> (seed3_byte2 & 31u))) * s4;
        u2 = (t2 ^ (t2 >> (seed3_byte3 & 31u))) * s5;
        break;
      }
#endif
      default:
        throw std::runtime_error("Unsupported FastRange hash function for host slot analysis");
    }
    return {fast_range32_host(u1, info.HashMask),
            second_offset + fast_range32_host(u2, info.HashMask)};
  }

  auto const downsized32 = static_cast<std::uint32_t>(downsized);
  auto const seed1_32 = static_cast<std::uint32_t>(seed1);
  auto const seed2_32 = static_cast<std::uint32_t>(seed2);
  auto const seed4_32 = static_cast<std::uint32_t>(seed4);
  auto const seed5_32 = static_cast<std::uint32_t>(seed5);

  switch (hash_function) {
    case PhOnlineJitHashMultiplyShiftR: {
      auto const vertex1 = (downsized32 * seed1_32) >> seed3_byte1;
      auto const vertex2 = (downsized32 * seed2_32) >> seed3_byte2;
      return {static_cast<std::uint32_t>(vertex1 & info.HashMask),
              second_offset + static_cast<std::uint32_t>(vertex2 & info.HashMask)};
    }
    case PhOnlineJitHashMultiplyShiftRX: {
      auto const vertex1 = (downsized32 * seed1_32) >> seed3_byte1;
      auto const vertex2 = (downsized32 * seed2_32) >> seed3_byte1;
      return {vertex1, second_offset + vertex2};
    }
    case PhOnlineJitHashMulshrolate2RX: {
      auto vertex1 = rotr32_host(downsized32 * seed1_32, seed3_byte2);
      vertex1 >>= seed3_byte1;
      auto vertex2 = rotr32_host(downsized32 * seed2_32, seed3_byte3);
      vertex2 >>= seed3_byte1;
      return {vertex1, second_offset + vertex2};
    }
    case PhOnlineJitHashMulshrolate4RX: {
      auto vertex1 = rotr32_host(downsized32 * seed1_32, seed3_byte2);
      vertex1 = vertex1 * seed4_32;
      vertex1 >>= seed3_byte1;
      auto vertex2 = rotr32_host(downsized32 * seed2_32, seed3_byte3);
      vertex2 = vertex2 * seed5_32;
      vertex2 >>= seed3_byte1;
      return {vertex1, second_offset + vertex2};
    }
#ifdef PH_ONLINE_CUDA_HAS_XOR_SHIFT_MULTIPLY
    case PhOnlineJitHashXorShiftMultiplyRX: {
      auto const vertex1 =
          ((downsized32 ^ (downsized32 >> (seed3_byte2 & 31u))) * seed1_32) >>
          seed3_byte1;
      auto const vertex2 =
          ((downsized32 ^ (downsized32 >> (seed3_byte3 & 31u))) * seed2_32) >>
          seed3_byte1;
      return {vertex1, second_offset + vertex2};
    }
    case PhOnlineJitHashMultiplyXorShiftMultiplyRX: {
      auto const t1 = downsized32 * seed1_32;
      auto const t2 = downsized32 * seed2_32;
      auto const vertex1 =
          ((t1 ^ (t1 >> (seed3_byte2 & 31u))) * seed4_32) >> seed3_byte1;
      auto const vertex2 =
          ((t2 ^ (t2 >> (seed3_byte3 & 31u))) * seed5_32) >> seed3_byte1;
      return {vertex1, second_offset + vertex2};
    }
#endif
  }

  throw std::runtime_error("Unsupported hash function for host slot analysis");
}

struct tile_reuse_stats {
  double unique_requests_avg = 0.0;
  double duplicate_ratio = 0.0;
};

tile_reuse_stats analyze_slot_reuse_for_tile(std::vector<std::uint64_t> const& keys,
                                             PH_ONLINE_JIT_HASH_FUNCTION hash_function,
                                             PH_ONLINE_JIT_TABLE_INFO const& info,
                                             bool fastrange,
                                             std::uint32_t second_offset,
                                             std::size_t block_threads,
                                             std::size_t group_threads,
                                             std::size_t items_per_thread)
{
  tile_reuse_stats stats;
  if (keys.empty() || block_threads == 0 || group_threads == 0 || items_per_thread == 0) {
    return stats;
  }

  auto const keys_per_block_tile = block_threads * items_per_thread;
  std::vector<std::uint32_t> requests;
  requests.reserve(group_threads * items_per_thread * 2u);

  std::size_t total_groups = 0;
  std::size_t total_requests = 0;
  std::size_t total_unique = 0;

  for (std::size_t base = 0; base < keys.size(); base += keys_per_block_tile) {
    auto const limit = std::min(base + keys_per_block_tile, keys.size());
    // Match warp-striped coalesced block tile ordering (`base + item * block_threads + tid`),
    // grouping threads into sub-tiles of `group_threads` (32 for warps, `block_threads` for CTA).
    for (std::size_t group_start = 0; group_start < block_threads; group_start += group_threads) {
      requests.clear();
      auto const group_end = std::min(group_start + group_threads, block_threads);
      for (std::size_t tid = group_start; tid < group_end; ++tid) {
        for (std::size_t item = 0; item < items_per_thread; ++item) {
          const std::size_t idx = base + item * block_threads + tid;
          if (idx < limit) {
            auto const slots =
              slot_pair_from_key_host(keys[idx], hash_function, info, fastrange, second_offset);
            requests.push_back(slots.first);
            requests.push_back(slots.second);
          }
        }
      }
      if (requests.empty()) {
        continue;
      }
      std::sort(requests.begin(), requests.end());
      auto const unique_end = std::unique(requests.begin(), requests.end());
      auto const unique_count = static_cast<std::size_t>(unique_end - requests.begin());
      total_groups += 1;
      total_requests += requests.size();
      total_unique += unique_count;
    }
  }

  if (total_groups != 0) {
    stats.unique_requests_avg = static_cast<double>(total_unique) /
                                static_cast<double>(total_groups);
  }
  if (total_requests != 0) {
    stats.duplicate_ratio = 1.0 -
      (static_cast<double>(total_unique) / static_cast<double>(total_requests));
  }

  return stats;
}

struct twophase_plan {
  std::uint32_t part_shift = 0;
  std::uint32_t part_elems = 0;
  std::uint32_t part_mask = 0;
  std::uint32_t num_parts = 0;
  std::size_t part_smem_bytes = 0;
  std::uint32_t ctas_per_part = 1;
};

twophase_plan make_twophase_plan(std::size_t number_of_table_elements,
                                 std::uint32_t element_size_bytes,
                                 std::size_t max_optin_smem_bytes,
                                 int num_sms)
{
  if (number_of_table_elements == 0 || element_size_bytes == 0) {
    throw std::runtime_error("Invalid table dimensions for twophase-smem");
  }
  const std::size_t target_part_bytes = std::min<std::size_t>(65536u, max_optin_smem_bytes);
  const std::size_t max_elems = target_part_bytes / static_cast<std::size_t>(element_size_bytes);
  if (max_elems == 0) {
    throw std::runtime_error("Device shared memory too small for twophase-smem partition");
  }

  std::uint32_t shift = 0;
  while ((std::size_t{1} << (shift + 1u)) <= max_elems && shift < 28u) {
    ++shift;
  }
  while (shift > 4u && (std::size_t{1} << shift) > number_of_table_elements) {
    --shift;
  }

  twophase_plan plan{};
  plan.part_shift = shift;
  plan.part_elems = static_cast<std::uint32_t>(1u << shift);
  plan.part_mask = plan.part_elems - 1u;
  plan.num_parts = static_cast<std::uint32_t>(
    (number_of_table_elements + static_cast<std::size_t>(plan.part_elems) - 1u) /
    static_cast<std::size_t>(plan.part_elems));
  plan.part_smem_bytes =
    (static_cast<std::size_t>(plan.part_elems) * static_cast<std::size_t>(element_size_bytes) + 7u) &
    ~std::size_t{7u};

  const std::uint32_t target_ctas =
    static_cast<std::uint32_t>(std::max(1, num_sms * 2));
  plan.ctas_per_part =
    (plan.num_parts < target_ctas)
      ? ((target_ctas + plan.num_parts - 1u) / plan.num_parts)
      : 1u;
  return plan;
}

[[maybe_unused]]
std::string compose_translation_unit(std::string const& fragment,
                                     int items_per_thread,
                                     int threads_per_block,
                                     bool embed_table_data,
                                     bool validate_membership,
                                     bool compact_pilot,
                                     bool cuda_pilot,
                                     bool stream_io,
                                     lookup_mode mode,
                                     table_load_mode table_load,
                                     twophase_plan const& tp_plan)
{
  if (compact_pilot &&
      (mode == lookup_mode::twophase_smem ||
       mode == lookup_mode::twophase_smem_coalesced ||
       mode == lookup_mode::split ||
       mode == lookup_mode::warpcache ||
       mode == lookup_mode::blocksort)) {
    throw std::runtime_error(
      "--compact-pilot supports lookup-mode=direct and lookup-mode=smem");
  }
  if (validate_membership &&
      (mode == lookup_mode::split ||
       mode == lookup_mode::warpcache ||
       mode == lookup_mode::blocksort ||
       mode == lookup_mode::twophase_smem_coalesced)) {
    throw std::runtime_error(
      "External --probe-keys-file membership validation is supported for lookup-mode=direct, smem, and twophase-smem");
  }

  std::ostringstream source;
  source << fragment << "\n";
  source << R"(
namespace perfecthash::consumer {
namespace generated = perfecthash::generated::online_jit_table;

__device__ __forceinline__ uint32_t load_table_value(
  const generated::table_data_type* table_data,
  size_t index)
{
)";
  if (table_load == table_load_mode::readonly) {
    source << R"(#if defined(__CUDA_ARCH__)
  return static_cast<uint32_t>(__ldg(table_data + index));
#else
  return static_cast<uint32_t>(table_data[index]);
#endif
)";
  } else {
    source << R"(  return static_cast<uint32_t>(table_data[index]);
)";
  }
  source << "}\n\n";

  if (stream_io) {
    source << R"(
__device__ __forceinline__ uint32_t load_probe_key(const uint32_t* ptr)
{
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint64_t load_probe_key(const uint64_t* ptr)
{
#if defined(__CUDA_ARCH__)
  uint64_t v;
  asm("ld.global.cs.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ void store_probe_index(uint32_t* ptr, uint32_t value)
{
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cs.u32 [%0], %1;" : : "l"(ptr), "r"(value) : "memory");
#else
  *ptr = value;
#endif
}
)";
  } else {
    source << R"(
template <typename KeyT>
__device__ __forceinline__ KeyT load_probe_key(const KeyT* ptr)
{
  return *ptr;
}

__device__ __forceinline__ void store_probe_index(uint32_t* ptr, uint32_t value)
{
  *ptr = value;
}
)";
  }

  source << R"(
__device__ __forceinline__ uint32_t finalize_member_index(
  uint32_t candidate,
  generated::original_key_type key,
  const generated::original_key_type* ordered_build_keys,
  size_t build_key_count)
{
)";
  if (validate_membership) {
    source << R"(  return (static_cast<size_t>(candidate) < build_key_count &&
          ordered_build_keys[candidate] == key)
           ? candidate
           : 0xFFFFFFFFu;
)";
  } else {
    source << R"(  (void)key;
  (void)ordered_build_keys;
  (void)build_key_count;
  return candidate;
)";
  }
  source << "}\n";

  if (cuda_pilot) {
    // The device-key API returns a borrowed view, without a host table
    // for PhOnlineJitGetCudaSourceEx. Compile the SDK's lookup directly.
    source << R"(
} // namespace perfecthash::consumer

extern "C" __global__ void )"
           << (mode == lookup_mode::smem ? "smem_probe_kernel" : "probe_kernel")
           << R"((const uint64_t* keys,
  perfecthash::cuda::static_mphf_ref<uint64_t> index,
  const uint64_t* ordered_keys, uint32_t* out, size_t count)
{
  using namespace perfecthash::consumer;
  constexpr unsigned Items = )" << items_per_thread << R"(;
)";
    if (mode == lookup_mode::smem) {
      source << R"(
  extern __shared__ uint32_t storage[];
  uint32_t bytes;
  asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(bytes));
  if (!index.load_to_smem(storage, bytes)) { return; }
  auto const view = index.make_smem_view(storage);
)";
    } else {
      source << "  auto const& view = index;\n";
    }
    source << R"(
  size_t const tile = size_t(blockDim.x) * Items;
  for (size_t base = blockIdx.x * tile + threadIdx.x; base < count;
       base += gridDim.x * tile) {
    uint64_t input[Items]{};
    uint32_t slots[Items];
#pragma unroll
    for (unsigned item = 0; item < Items; ++item) {
      size_t const offset = base + item * size_t(blockDim.x);
      if (offset < count) { input[item] = load_probe_key(keys + offset); }
    }
    view.lookup_tile(input, slots);
#pragma unroll
    for (unsigned item = 0; item < Items; ++item) {
      size_t const offset = base + item * size_t(blockDim.x);
      if (offset < count) {
        store_probe_index(out + offset, finalize_member_index(
          slots[item], input[item], ordered_keys, index.Count));
      }
    }
  }
}
)";
    return source.str();
  }

  if (compact_pilot) {
    source << R"(
template <int ITEMS_PER_THREAD>
__device__ __forceinline__ void direct_probe_full_tile(
  const generated::original_key_type (&input)[ITEMS_PER_THREAD],
  const generated::table_data_type* table_data,
  const generated::original_key_type* ordered_build_keys,
  size_t build_key_count,
  uint32_t (&output)[ITEMS_PER_THREAD])
{
  generated::pilot_bucket_info_type info[ITEMS_PER_THREAD];
  unsigned char pilots[ITEMS_PER_THREAD];
#pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    info[item] = generated::pilot_bucket_from_key(input[item]);
  }
#pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    pilots[item] = static_cast<unsigned char>(
      load_table_value(table_data, generated::remap_bytes + info[item].global_bucket));
  }
#pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
)";
    if (table_load == table_load_mode::readonly) {
      source << "    const uint32_t idx = generated::pilot_finalize_slot_global(info[item], pilots[item], table_data);\n";
    } else {
      source << "    const uint32_t idx = generated::pilot_finalize_slot(info[item], pilots[item], table_data);\n";
    }
    source << R"(    output[item] = finalize_member_index(idx, input[item], ordered_build_keys, build_key_count);
  }
}

__device__ __forceinline__ uint32_t direct_probe_scalar(
  generated::original_key_type key,
  const generated::table_data_type* table_data,
  const generated::original_key_type* ordered_build_keys,
  size_t build_key_count)
{
)";
    if (table_load == table_load_mode::readonly) {
      source << "  const uint32_t idx = generated::index_from_key_global(key, table_data);\n";
    } else {
      source << "  const uint32_t idx = generated::index_from_key(key, table_data);\n";
    }
    source << R"(  return finalize_member_index(idx, key, ordered_build_keys, build_key_count);
}
)";
  } else {
    source << R"(
template <int ITEMS_PER_THREAD>
__device__ __forceinline__ void direct_probe_full_tile(
  const generated::original_key_type (&input)[ITEMS_PER_THREAD],
  const generated::table_data_type* table_data,
  const generated::original_key_type* ordered_build_keys,
  size_t build_key_count,
  uint32_t (&output)[ITEMS_PER_THREAD])
{
  generated::slot_pair_type slots[ITEMS_PER_THREAD];
#pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    slots[item] = generated::slot_pair_from_key(input[item]);
  }
#pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    if (slots[item].first >= generated::number_of_table_elements ||
        slots[item].second >= generated::number_of_table_elements) {
      output[item] = 0xFFFFFFFFu;
      continue;
    }
    const uint32_t value_low = load_table_value(table_data, slots[item].first);
    const uint32_t value_high = load_table_value(table_data, slots[item].second);
    const uint32_t idx = static_cast<uint32_t>((value_low + value_high) & generated::index_mask);
    output[item] = finalize_member_index(idx, input[item], ordered_build_keys, build_key_count);
  }
}

__device__ __forceinline__ uint32_t direct_probe_scalar(
  generated::original_key_type key,
  const generated::table_data_type* table_data,
  const generated::original_key_type* ordered_build_keys,
  size_t build_key_count)
{
  const generated::slot_pair_type slots = generated::slot_pair_from_key(key);
  if (slots.first >= generated::number_of_table_elements ||
      slots.second >= generated::number_of_table_elements) {
    return 0xFFFFFFFFu;
  }
  const uint32_t value_low = load_table_value(table_data, slots.first);
  const uint32_t value_high = load_table_value(table_data, slots.second);
  const uint32_t idx = static_cast<uint32_t>((value_low + value_high) & generated::index_mask);
  return finalize_member_index(idx, key, ordered_build_keys, build_key_count);
}
)";
    if (mode == lookup_mode::warpcache) {
      source << R"(
__device__ __forceinline__ uint32_t warp_cached_load(
  const generated::table_data_type* table_data,
  uint32_t slot)
{
  const unsigned active = __activemask();
  const unsigned match = __match_any_sync(active, slot);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int leader = __ffs(static_cast<int>(match)) - 1;
  uint32_t value = 0;
  if (lane == leader) {
    value = load_table_value(table_data, slot);
  }
  return __shfl_sync(active, value, leader);
}

template <int ITEMS_PER_THREAD>
__device__ __forceinline__ void warp_cached_probe_tile(
  const generated::original_key_type (&input)[ITEMS_PER_THREAD],
  const bool (&valid)[ITEMS_PER_THREAD],
  const generated::table_data_type* table_data,
  uint32_t (&output)[ITEMS_PER_THREAD])
{
  generated::slot_pair_type slots[ITEMS_PER_THREAD];
#pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    if (valid[item]) {
      slots[item] = generated::slot_pair_from_key(input[item]);
    }
  }
#pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    if (!valid[item]) {
      output[item] = 0;
      continue;
    }
    if (slots[item].first >= generated::number_of_table_elements ||
        slots[item].second >= generated::number_of_table_elements) {
      output[item] = 0xFFFFFFFFu;
      continue;
    }
    const uint32_t value_low = warp_cached_load(table_data, slots[item].first);
    const uint32_t value_high = warp_cached_load(table_data, slots[item].second);
    output[item] = static_cast<uint32_t>((value_low + value_high) & generated::index_mask);
  }
}
)";
    }
    source << R"(
template <int ITEMS_PER_THREAD>
__device__ __forceinline__ void compute_slot_tile(
  const generated::original_key_type (&input)[ITEMS_PER_THREAD],
  const bool (&valid)[ITEMS_PER_THREAD],
  uint32_t (&slot1)[ITEMS_PER_THREAD],
  uint32_t (&slot2)[ITEMS_PER_THREAD])
{
#pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    if (!valid[item]) {
      slot1[item] = 0;
      slot2[item] = 0;
      continue;
    }
    const generated::slot_pair_type slots = generated::slot_pair_from_key(input[item]);
    slot1[item] = slots.first;
    slot2[item] = slots.second;
  }
}

template <int ITEMS_PER_THREAD>
__device__ __forceinline__ void gather_tile(
  const uint32_t (&slot1)[ITEMS_PER_THREAD],
  const uint32_t (&slot2)[ITEMS_PER_THREAD],
  const bool (&valid)[ITEMS_PER_THREAD],
  const generated::table_data_type* table_data,
  uint32_t (&output)[ITEMS_PER_THREAD])
{
#pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    if (!valid[item]) {
      output[item] = 0;
      continue;
    }
    if (slot1[item] >= generated::number_of_table_elements ||
        slot2[item] >= generated::number_of_table_elements) {
      output[item] = 0xFFFFFFFFu;
      continue;
    }
    const uint32_t value_low = load_table_value(table_data, slot1[item]);
    const uint32_t value_high = load_table_value(table_data, slot2[item]);
    output[item] = static_cast<uint32_t>((value_low + value_high) & generated::index_mask);
  }
}

__device__ __forceinline__ void swap_request(
  uint32_t& slot_a,
  uint32_t& slot_b,
  uint32_t& dest_a,
  uint32_t& dest_b)
{
  const uint32_t slot_tmp = slot_a;
  slot_a = slot_b;
  slot_b = slot_tmp;
  const uint32_t dest_tmp = dest_a;
  dest_a = dest_b;
  dest_b = dest_tmp;
}

__device__ __forceinline__ uint32_t warp_atomic_inc(uint32_t* counters, uint32_t bucket)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  const unsigned active = __activemask();
  const unsigned match = __match_any_sync(active, bucket);
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int leader = __ffs(static_cast<int>(match)) - 1;
  uint32_t base = 0u;
  if (lane == leader) {
    base = atomicAdd(&counters[bucket], static_cast<uint32_t>(__popc(match)));
  }
  base = __shfl_sync(active, base, leader);
  const unsigned lower_mask = (1u << lane) - 1u;
  return base + static_cast<uint32_t>(__popc(match & lower_mask));
#else
  return atomicAdd(&counters[bucket], 1u);
#endif
}
)";
  }

  source << "\n}  // namespace perfecthash::consumer\n";

  auto const emit_table_ptr_expr = embed_table_data
    ? std::string{"generated::table_data"}
    : std::string{"table_data"};
  auto const emit_member_args_expr = validate_membership
    ? std::string{"ordered_build_keys, build_key_count"}
    : std::string{"nullptr, 0"};

  if (mode == lookup_mode::direct) {
    source << R"(
extern "C" __global__ void probe_kernel(
  const perfecthash::generated::online_jit_table::original_key_type* keys,
)";
    if (validate_membership) {
      source << R"(  const perfecthash::generated::online_jit_table::original_key_type* ordered_build_keys,
  size_t build_key_count,
)";
    }
    if (!embed_table_data) {
      source << R"(  const perfecthash::generated::online_jit_table::table_data_type* table_data,
)";
    }
    source << R"(  uint32_t* out,
  size_t count)
{
  namespace generated = perfecthash::generated::online_jit_table;
  constexpr int ITEMS = )" << items_per_thread << R"(;
  const size_t block_threads = static_cast<size_t>(blockDim.x);
  const size_t flat_tid = static_cast<size_t>(threadIdx.x);
  const size_t tile_items = block_threads * static_cast<size_t>(ITEMS);
  const size_t full_tiles = count / tile_items;
  const size_t total_tiles = full_tiles + ((count % tile_items) != 0u ? 1u : 0u);
  const size_t grid_blocks = static_cast<size_t>(gridDim.x);
  size_t tile_idx = static_cast<size_t>(blockIdx.x);

  while (tile_idx < total_tiles) {
    const size_t tile_base = tile_idx * tile_items;
    if (tile_idx < full_tiles) {
      generated::original_key_type local_keys[ITEMS];
      uint32_t local_out[ITEMS];
#pragma unroll
      for (int item = 0; item < ITEMS; ++item) {
        const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
        local_keys[item] = perfecthash::consumer::load_probe_key(keys + idx);
      }
      perfecthash::consumer::direct_probe_full_tile<ITEMS>(
        local_keys, )" << emit_table_ptr_expr << ", " << emit_member_args_expr << R"(, local_out);
#pragma unroll
      for (int item = 0; item < ITEMS; ++item) {
        const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
        perfecthash::consumer::store_probe_index(out + idx, local_out[item]);
      }
    } else {
      const size_t tile_rem = count - tile_base;
#pragma unroll
      for (int item = 0; item < ITEMS; ++item) {
        const size_t item_offset = static_cast<size_t>(item) * block_threads + flat_tid;
        if (item_offset < tile_rem) {
          const size_t idx = tile_base + item_offset;
          const auto key = perfecthash::consumer::load_probe_key(keys + idx);
          const uint32_t res = perfecthash::consumer::direct_probe_scalar(
            key, )" << emit_table_ptr_expr << ", " << emit_member_args_expr << R"();
          perfecthash::consumer::store_probe_index(out + idx, res);
        }
      }
    }
    if (total_tiles - tile_idx <= grid_blocks) { break; }
    tile_idx += grid_blocks;
  }
}
)";
  } else if (mode == lookup_mode::smem) {
    source << R"(
extern "C" __global__ void smem_probe_kernel(
  const perfecthash::generated::online_jit_table::original_key_type* keys,
)";
    if (validate_membership) {
      source << R"(  const perfecthash::generated::online_jit_table::original_key_type* ordered_build_keys,
  size_t build_key_count,
)";
    }
    if (!embed_table_data) {
      source << R"(  const perfecthash::generated::online_jit_table::table_data_type* table_data,
)";
    }
    source << R"(  uint32_t* out,
  size_t count)
{
  namespace generated = perfecthash::generated::online_jit_table;
  constexpr int ITEMS = )" << items_per_thread << R"(;
  const size_t block_threads = static_cast<size_t>(blockDim.x);
  const size_t flat_tid = static_cast<size_t>(threadIdx.x);
  const size_t tile_items = block_threads * static_cast<size_t>(ITEMS);
  const size_t full_tiles = count / tile_items;
  const size_t total_tiles = full_tiles + ((count % tile_items) != 0u ? 1u : 0u);
  const size_t grid_blocks = static_cast<size_t>(gridDim.x);
  size_t tile_idx = static_cast<size_t>(blockIdx.x);
  if (tile_idx >= total_tiles) { return; }

  if (generated::dynamic_smem_size_bytes() < generated::required_smem_bytes) {
    while (tile_idx < total_tiles) {
      const size_t tile_base = tile_idx * tile_items;
      const size_t tile_rem = (tile_idx < full_tiles) ? tile_items : (count - tile_base);
      for (int item = 0; item < ITEMS; ++item) {
        const size_t item_offset = static_cast<size_t>(item) * block_threads + flat_tid;
        if (item_offset < tile_rem) {
          perfecthash::consumer::store_probe_index(out + tile_base + item_offset, 0xFFFFFFFFu);
        }
      }
      if (total_tiles - tile_idx <= grid_blocks) { break; }
      tile_idx += grid_blocks;
    }
    return;
  }

  extern __shared__ uint64_t ph_smem_u64[];
  generated::table_data_type* smem_table =
    reinterpret_cast<generated::table_data_type*>(ph_smem_u64);
)";
    if (table_load == table_load_mode::readonly) {
      source << "  generated::load_table_to_smem(smem_table, " << emit_table_ptr_expr << ");\n";
    } else {
      source << R"(  for (size_t i = flat_tid; i < generated::number_of_table_elements; i += block_threads) {
    smem_table[i] = ()" << emit_table_ptr_expr << R"()[i];
  }
  __syncthreads();
)";
    }
    source << R"(
  while (tile_idx < total_tiles) {
    const size_t tile_base = tile_idx * tile_items;
    if (tile_idx < full_tiles) {
      generated::original_key_type local_keys[ITEMS];
#pragma unroll
      for (int item = 0; item < ITEMS; ++item) {
        const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
        local_keys[item] = perfecthash::consumer::load_probe_key(keys + idx);
      }
#pragma unroll
      for (int item = 0; item < ITEMS; ++item) {
        const uint32_t candidate = generated::index_from_key_smem(local_keys[item], smem_table);
        const uint32_t final_idx = perfecthash::consumer::finalize_member_index(
          candidate, local_keys[item], )" << emit_member_args_expr << R"();
        const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
        perfecthash::consumer::store_probe_index(out + idx, final_idx);
      }
    } else {
      const size_t tile_rem = count - tile_base;
#pragma unroll
      for (int item = 0; item < ITEMS; ++item) {
        const size_t item_offset = static_cast<size_t>(item) * block_threads + flat_tid;
        if (item_offset < tile_rem) {
          const size_t idx = tile_base + item_offset;
          const auto key = perfecthash::consumer::load_probe_key(keys + idx);
          const uint32_t candidate = generated::index_from_key_smem(key, smem_table);
          const uint32_t final_idx = perfecthash::consumer::finalize_member_index(
            candidate, key, )" << emit_member_args_expr << R"();
          perfecthash::consumer::store_probe_index(out + idx, final_idx);
        }
      }
    }
    if (total_tiles - tile_idx <= grid_blocks) { break; }
    tile_idx += grid_blocks;
  }
}
)";
  } else if (mode == lookup_mode::twophase_smem ||
             mode == lookup_mode::twophase_smem_coalesced) {
    bool const coalesced_out = (mode == lookup_mode::twophase_smem_coalesced);
    bool const use_smem_hist = (tp_plan.num_parts <= 2048u);
    source << R"(
extern "C" __global__ void twophase_count_kernel(
  const perfecthash::generated::online_jit_table::original_key_type* keys,
  uint32_t* part_counts,
  size_t count)
{
  namespace generated = perfecthash::generated::online_jit_table;
  constexpr uint32_t PART_SHIFT = )" << tp_plan.part_shift << R"(u;
  constexpr uint32_t NUM_PARTS = )" << tp_plan.num_parts << R"(u;
)";
    if (use_smem_hist) {
      source << R"(  __shared__ uint32_t local_hist[NUM_PARTS];
  for (uint32_t p = threadIdx.x; p < NUM_PARTS; p += blockDim.x) {
    local_hist[p] = 0u;
  }
  __syncthreads();
)";
    }
    source << R"(  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count;
       idx += stride) {
    const auto key = perfecthash::consumer::load_probe_key(keys + idx);
    const generated::slot_pair_type slots = generated::slot_pair_from_key(key);
    if (slots.first < generated::number_of_table_elements &&
        slots.second < generated::number_of_table_elements) {
      const uint32_t p1 = slots.first >> PART_SHIFT;
      const uint32_t p2 = slots.second >> PART_SHIFT;
)";
    if (use_smem_hist) {
      source << R"(      atomicAdd(&local_hist[p1], 1u);
      atomicAdd(&local_hist[p2], 1u);
)";
    } else {
      source << R"(      perfecthash::consumer::warp_atomic_inc(part_counts, p1);
      perfecthash::consumer::warp_atomic_inc(part_counts, p2);
)";
    }
    source << "    }\n  }\n";
    if (use_smem_hist) {
      source << R"(  __syncthreads();
  for (uint32_t p = threadIdx.x; p < NUM_PARTS; p += blockDim.x) {
    const uint32_t c = local_hist[p];
    if (c != 0u) {
      atomicAdd(&part_counts[p], c);
    }
  }
)";
    }
    source << R"(}

extern "C" __global__ void twophase_scan_kernel(
  const uint32_t* part_counts,
  uint32_t* part_offsets,
  uint32_t* part_cursors,
  uint32_t num_parts)
{
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    uint32_t running = 0u;
    for (uint32_t p = 0u; p < num_parts; ++p) {
      part_offsets[p] = running;
      part_cursors[p] = running;
      running += part_counts[p];
    }
    part_offsets[num_parts] = running;
  }
}

extern "C" __global__ void twophase_scatter_kernel(
  const perfecthash::generated::online_jit_table::original_key_type* keys,
  uint32_t* part_cursors,
  uint32_t* binned_local_slot,
  uint32_t* binned_orig_idx,
  uint32_t* out_invalid_flags,
  size_t count)
{
  namespace generated = perfecthash::generated::online_jit_table;
  constexpr uint32_t PART_SHIFT = )" << tp_plan.part_shift << R"(u;
  constexpr uint32_t PART_MASK = )" << tp_plan.part_mask << R"(u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count;
       idx += stride) {
    const auto key = perfecthash::consumer::load_probe_key(keys + idx);
    const generated::slot_pair_type slots = generated::slot_pair_from_key(key);
    if (slots.first >= generated::number_of_table_elements ||
        slots.second >= generated::number_of_table_elements) {
      if (out_invalid_flags != nullptr) {
        out_invalid_flags[idx] = 1u;
      }
      continue;
    }
    const uint32_t p1 = slots.first >> PART_SHIFT;
    const uint32_t p2 = slots.second >> PART_SHIFT;
    const uint32_t dst1 = perfecthash::consumer::warp_atomic_inc(part_cursors, p1);
    const uint32_t dst2 = perfecthash::consumer::warp_atomic_inc(part_cursors, p2);
    binned_local_slot[dst1] = slots.first & PART_MASK;
    binned_orig_idx[dst1] = static_cast<uint32_t>(idx);
    binned_local_slot[dst2] = slots.second & PART_MASK;
    binned_orig_idx[dst2] = static_cast<uint32_t>(idx);
  }
}

extern "C" __global__ void twophase_probe_smem_kernel(
)";
    if (!embed_table_data) {
      source << "  const perfecthash::generated::online_jit_table::table_data_type* table_data,\n";
    }
    source << R"(  const uint32_t* part_offsets,
  const uint32_t* binned_local_slot,
  const uint32_t* binned_orig_idx,
  uint32_t* out_target)
{
  namespace generated = perfecthash::generated::online_jit_table;
  constexpr uint32_t PART_ELEMS = )" << tp_plan.part_elems << R"(u;
  constexpr uint32_t NUM_PARTS = )" << tp_plan.num_parts << R"(u;
  constexpr uint32_t CTAS_PER_PART = )" << tp_plan.ctas_per_part << R"(u;

  const uint32_t part_id = blockIdx.x / CTAS_PER_PART;
  const uint32_t sub_id = blockIdx.x % CTAS_PER_PART;
  if (part_id >= NUM_PARTS) { return; }

  const size_t part_begin = static_cast<size_t>(part_offsets[part_id]);
  const size_t part_end = static_cast<size_t>(part_offsets[part_id + 1u]);
  if (part_begin >= part_end) { return; }

  const size_t total_part_reqs = part_end - part_begin;
  const size_t slice_size =
    (total_part_reqs + static_cast<size_t>(CTAS_PER_PART) - 1u) /
    static_cast<size_t>(CTAS_PER_PART);
  const size_t slice_begin = part_begin + static_cast<size_t>(sub_id) * slice_size;
  if (slice_begin >= part_end) { return; }
  const size_t slice_end =
    (part_end - slice_begin > slice_size) ? (slice_begin + slice_size) : part_end;

  extern __shared__ uint64_t ph_part_smem_u64[];
  generated::table_data_type* smem_part =
    reinterpret_cast<generated::table_data_type*>(ph_part_smem_u64);

  const size_t table_offset = static_cast<size_t>(part_id) * static_cast<size_t>(PART_ELEMS);
  const size_t valid_elems =
    (table_offset < generated::number_of_table_elements)
      ? ((generated::number_of_table_elements - table_offset < PART_ELEMS)
           ? (generated::number_of_table_elements - table_offset)
           : static_cast<size_t>(PART_ELEMS))
      : 0u;

  for (size_t i = threadIdx.x; i < valid_elems; i += blockDim.x) {
    smem_part[i] = static_cast<generated::table_data_type>(
      perfecthash::consumer::load_table_value()" << emit_table_ptr_expr << R"(, table_offset + i));
  }
  __syncthreads();

  for (size_t r = slice_begin + static_cast<size_t>(threadIdx.x);
       r < slice_end;
       r += static_cast<size_t>(blockDim.x)) {
    const uint32_t local_slot = binned_local_slot[r];
    const uint32_t val = static_cast<uint32_t>(smem_part[local_slot]);
)";
    if (coalesced_out) {
      source << R"(    (void)binned_orig_idx;
    perfecthash::consumer::store_probe_index(out_target + r, val);
)";
    } else {
      source << R"(    const uint32_t orig = binned_orig_idx[r];
    atomicAdd(&out_target[orig], val);
)";
    }
    source << R"(  }
}

extern "C" __global__ void twophase_finalize_kernel(
  const perfecthash::generated::online_jit_table::original_key_type* keys,
  const uint32_t* out_invalid_flags,
)";
    if (validate_membership) {
      source << R"(  const perfecthash::generated::online_jit_table::original_key_type* ordered_build_keys,
  size_t build_key_count,
)";
    }
    source << R"(  uint32_t* out,
  size_t count)
{
  namespace generated = perfecthash::generated::online_jit_table;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count;
       idx += stride) {
    if (out_invalid_flags != nullptr && out_invalid_flags[idx] != 0u) {
      perfecthash::consumer::store_probe_index(out + idx, 0xFFFFFFFFu);
      continue;
    }
    const uint32_t candidate = static_cast<uint32_t>(out[idx] & generated::index_mask);
)";
    if (validate_membership) {
      source << R"(    const auto key = perfecthash::consumer::load_probe_key(keys + idx);
    perfecthash::consumer::store_probe_index(
      out + idx,
      perfecthash::consumer::finalize_member_index(
        candidate, key, ordered_build_keys, build_key_count));
)";
    } else {
      source << R"(    (void)keys;
    perfecthash::consumer::store_probe_index(out + idx, candidate);
)";
    }
    source << R"(  }
}
)";
  } else if (mode == lookup_mode::split) {
    source << R"(
extern "C" __global__ void compute_slots_kernel(
  const perfecthash::generated::online_jit_table::original_key_type* keys,
  uint32_t* slot1_out,
  uint32_t* slot2_out,
  size_t count)
{
  namespace generated = perfecthash::generated::online_jit_table;
  constexpr int ITEMS = )" << items_per_thread << R"(;
  if (count == 0) { return; }
  const size_t block_threads = static_cast<size_t>(blockDim.x);
  const size_t flat_tid = static_cast<size_t>(threadIdx.x);
  const size_t tile_items = block_threads * static_cast<size_t>(ITEMS);
  const size_t grid_blocks = static_cast<size_t>(gridDim.x);
  const size_t total_tiles = 1u + ((count - 1u) / tile_items);

  for (size_t tile_idx = static_cast<size_t>(blockIdx.x);
       tile_idx < total_tiles; ) {
    const size_t tile_base = tile_idx * tile_items;
    generated::original_key_type local_keys[ITEMS] = {};
    bool local_valid[ITEMS] = {};
    uint32_t local_slot1[ITEMS] = {};
    uint32_t local_slot2[ITEMS] = {};

#pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
      const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
      if (idx < count) {
        local_keys[item] = perfecthash::consumer::load_probe_key(keys + idx);
        local_valid[item] = true;
      }
    }

    perfecthash::consumer::compute_slot_tile<ITEMS>(local_keys, local_valid, local_slot1, local_slot2);

#pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
      const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
      if (idx < count) {
        slot1_out[idx] = local_slot1[item];
        slot2_out[idx] = local_slot2[item];
      }
    }
    if (total_tiles - tile_idx <= grid_blocks) { break; }
    tile_idx += grid_blocks;
  }
}

extern "C" __global__ void gather_kernel(
  const uint32_t* slot1_in,
  const uint32_t* slot2_in,
)";
    if (!embed_table_data) {
      source << R"(  const perfecthash::generated::online_jit_table::table_data_type* table_data,
)";
    }
    source << R"(  uint32_t* out,
  size_t count)
{
  namespace generated = perfecthash::generated::online_jit_table;
  constexpr int ITEMS = )" << items_per_thread << R"(;
  if (count == 0) { return; }
  const size_t block_threads = static_cast<size_t>(blockDim.x);
  const size_t flat_tid = static_cast<size_t>(threadIdx.x);
  const size_t tile_items = block_threads * static_cast<size_t>(ITEMS);
  const size_t grid_blocks = static_cast<size_t>(gridDim.x);
  const size_t total_tiles = 1u + ((count - 1u) / tile_items);

  for (size_t tile_idx = static_cast<size_t>(blockIdx.x);
       tile_idx < total_tiles; ) {
    const size_t tile_base = tile_idx * tile_items;
    uint32_t local_slot1[ITEMS] = {};
    uint32_t local_slot2[ITEMS] = {};
    bool local_valid[ITEMS] = {};
    uint32_t local_out[ITEMS] = {};

#pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
      const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
      if (idx < count) {
        local_slot1[item] = slot1_in[idx];
        local_slot2[item] = slot2_in[idx];
        local_valid[item] = true;
      }
    }

    perfecthash::consumer::gather_tile<ITEMS>(
      local_slot1, local_slot2, local_valid, )" << emit_table_ptr_expr << R"(, local_out);

#pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
      const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
      if (idx < count) {
        perfecthash::consumer::store_probe_index(out + idx, local_out[item]);
      }
    }
    if (total_tiles - tile_idx <= grid_blocks) { break; }
    tile_idx += grid_blocks;
  }
}
)";
  } else if (mode == lookup_mode::warpcache) {
    source << R"(
extern "C" __global__ void warpcache_probe_kernel(
  const perfecthash::generated::online_jit_table::original_key_type* keys,
)";
    if (!embed_table_data) {
      source << R"(  const perfecthash::generated::online_jit_table::table_data_type* table_data,
)";
    }
    source << R"(  uint32_t* out,
  size_t count)
{
  namespace generated = perfecthash::generated::online_jit_table;
  constexpr int ITEMS = )" << items_per_thread << R"(;
  if (count == 0) { return; }
  const size_t block_threads = static_cast<size_t>(blockDim.x);
  const size_t flat_tid = static_cast<size_t>(threadIdx.x);
  const size_t tile_items = block_threads * static_cast<size_t>(ITEMS);
  const size_t grid_blocks = static_cast<size_t>(gridDim.x);
  const size_t total_tiles = 1u + ((count - 1u) / tile_items);

  for (size_t tile_idx = static_cast<size_t>(blockIdx.x);
       tile_idx < total_tiles; ) {
    const size_t tile_base = tile_idx * tile_items;
    generated::original_key_type local_keys[ITEMS] = {};
    bool local_valid[ITEMS] = {};
    uint32_t local_out[ITEMS] = {};

#pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
      const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
      if (idx < count) {
        local_keys[item] = perfecthash::consumer::load_probe_key(keys + idx);
        local_valid[item] = true;
      }
    }

    perfecthash::consumer::warp_cached_probe_tile<ITEMS>(
      local_keys, local_valid, )" << emit_table_ptr_expr << R"(, local_out);

#pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
      const size_t idx = tile_base + static_cast<size_t>(item) * block_threads + flat_tid;
      if (idx < count) {
        perfecthash::consumer::store_probe_index(out + idx, local_out[item]);
      }
    }
    if (total_tiles - tile_idx <= grid_blocks) { break; }
    tile_idx += grid_blocks;
  }
}
)";
  } else {
    source << R"(
extern "C" __global__ void blocksort_probe_kernel(
  const perfecthash::generated::online_jit_table::original_key_type* keys,
)";
    if (!embed_table_data) {
      source << R"(  const perfecthash::generated::online_jit_table::table_data_type* table_data,
)";
    }
    source << R"(  uint32_t* out,
  size_t count)
{
  namespace generated = perfecthash::generated::online_jit_table;
  constexpr int ITEMS = )" << items_per_thread << R"(;
  constexpr int THREADS = )" << threads_per_block << R"(;
  constexpr int TOTAL_ITEMS = THREADS * ITEMS;
  constexpr int TOTAL_REQUESTS = TOTAL_ITEMS * 2;
  constexpr uint32_t INVALID_SLOT = 0xFFFFFFFFu;
  if (count == 0) { return; }

  __shared__ uint32_t shared_slots[TOTAL_REQUESTS];
  __shared__ uint32_t shared_dests[TOTAL_REQUESTS];
  __shared__ uint32_t shared_values[TOTAL_REQUESTS];
  __shared__ uint32_t shared_partials[TOTAL_REQUESTS];

  const uint32_t tid = threadIdx.x;
  const size_t grid_blocks = static_cast<size_t>(gridDim.x);
  const size_t total_tiles = 1u + ((count - 1u) / static_cast<size_t>(TOTAL_ITEMS));

  for (size_t tile_idx = static_cast<size_t>(blockIdx.x);
       tile_idx < total_tiles; ) {
    const size_t block_base = tile_idx * static_cast<size_t>(TOTAL_ITEMS);

#pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
      const uint32_t tile_offset = static_cast<uint32_t>(item) * THREADS + tid;
      const size_t global_idx = block_base + static_cast<size_t>(tile_offset);
      const uint32_t request_base = tile_offset * 2u;
      if (global_idx < count) {
        const auto key = perfecthash::consumer::load_probe_key(keys + global_idx);
        const generated::slot_pair_type slots = generated::slot_pair_from_key(key);
        shared_slots[request_base] = slots.first;
        shared_slots[request_base + 1] = slots.second;
        shared_dests[request_base] = request_base;
        shared_dests[request_base + 1] = request_base + 1u;
        shared_values[request_base] = 0;
        shared_values[request_base + 1] = 0;
        shared_partials[request_base] = 0;
        shared_partials[request_base + 1] = 0;
      } else {
        shared_slots[request_base] = INVALID_SLOT;
        shared_slots[request_base + 1] = INVALID_SLOT;
        shared_dests[request_base] = request_base;
        shared_dests[request_base + 1] = request_base + 1u;
        shared_values[request_base] = 0;
        shared_values[request_base + 1] = 0;
        shared_partials[request_base] = 0;
        shared_partials[request_base + 1] = 0;
      }
    }
    __syncthreads();

    for (uint32_t k = 2; k <= TOTAL_REQUESTS; k <<= 1) {
      for (uint32_t j = k >> 1; j > 0; j >>= 1) {
        for (uint32_t i = tid; i < TOTAL_REQUESTS; i += THREADS) {
          const uint32_t ixj = i ^ j;
          if (ixj > i) {
            const bool i_invalid = (shared_slots[i] == INVALID_SLOT);
            const bool ixj_invalid = (shared_slots[ixj] == INVALID_SLOT);
            const bool ascending = ((i & k) == 0);
            bool should_swap = false;
            if (i_invalid != ixj_invalid) {
              should_swap = i_invalid && !ixj_invalid;
            } else if (!i_invalid) {
              should_swap =
                ascending ? (shared_slots[i] > shared_slots[ixj])
                          : (shared_slots[i] < shared_slots[ixj]);
            }
            if (should_swap) {
              perfecthash::consumer::swap_request(shared_slots[i],
                                                  shared_slots[ixj],
                                                  shared_dests[i],
                                                  shared_dests[ixj]);
            }
          }
        }
        __syncthreads();
      }
    }

    for (uint32_t i = tid; i < TOTAL_REQUESTS; i += THREADS) {
      const uint32_t slot = shared_slots[i];
      if (slot != INVALID_SLOT && (i == 0 || shared_slots[i - 1] != slot)) {
        shared_values[i] =
          perfecthash::consumer::load_table_value()" << emit_table_ptr_expr << R"(, slot);
      }
    }
    __syncthreads();

    for (uint32_t i = tid; i < TOTAL_REQUESTS; i += THREADS) {
      const uint32_t slot = shared_slots[i];
      if (slot != INVALID_SLOT && i > 0 && shared_slots[i - 1] == slot) {
        uint32_t first = i - 1;
        while (first > 0 && shared_slots[first - 1] == slot) {
          --first;
        }
        shared_values[i] = shared_values[first];
      }
    }
    __syncthreads();

    for (uint32_t i = tid; i < TOTAL_REQUESTS; i += THREADS) {
      const uint32_t slot = shared_slots[i];
      if (slot != INVALID_SLOT) {
        shared_partials[shared_dests[i]] = shared_values[i];
      }
    }
    __syncthreads();

#pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
      const uint32_t tile_offset = static_cast<uint32_t>(item) * THREADS + tid;
      const uint32_t output_base = tile_offset * 2u;
      const size_t global_idx = block_base + static_cast<size_t>(tile_offset);
      if (global_idx < count) {
        const uint32_t value_low = shared_partials[output_base];
        const uint32_t value_high = shared_partials[output_base + 1u];
        perfecthash::consumer::store_probe_index(
          out + global_idx,
          static_cast<uint32_t>((value_low + value_high) & generated::index_mask));
      }
    }
    if (total_tiles - tile_idx <= grid_blocks) { break; }
    __syncthreads();
    tile_idx += grid_blocks;
  }
}
)";
  }

  return source.str();
}

#ifdef PH_ONLINE_CUDA_ENABLE_NVRTC
nvrtcProgram create_nvrtc_program(std::string const& source, char const* name, bool device_view)
{
  nvrtcProgram program{};
  // Preserve toolkit headers. Supply only missing C headers and the
  // type traits used by the device-view fragment.
  char const* names[3];
  char const* headers[3];
  int count = 0;
  auto add = [&](char const* path, char const* text) {
    names[count] = path;
    headers[count++] = text;
  };
#ifdef PH_NVRTC_NEEDS_STDDEF
  add("stddef.h", "#include <cuda/std/cstddef>\nusing cuda::std::size_t;\n");
#endif
#ifdef PH_NVRTC_NEEDS_STDINT
  add("stdint.h",
      "#include <cuda/std/cstdint>\nusing cuda::std::uint8_t;\nusing cuda::std::uint16_t;\n"
      "using cuda::std::uint32_t;\nusing cuda::std::uint64_t;\n"
      "using cuda::std::int32_t;\nusing cuda::std::uintptr_t;\n");
#endif
  if (device_view) {
    add("type_traits",
        "#include <cuda/std/type_traits>\n"
        "namespace perfecthash::cuda { namespace std = ::cuda::std; }\n");
  }
  auto create_result =
    nvrtcCreateProgram(&program, source.c_str(), name, count,
                       count ? headers : nullptr, count ? names : nullptr);
  if (create_result != NVRTC_SUCCESS) {
    throw std::runtime_error("nvrtcCreateProgram failed: " +
                             nvrtc_result_to_string(create_result));
  }
  return program;
}

constexpr char toolkit_include[] = "--include-path=" PH_CUDA_INCLUDE_DIR;

std::string compile_to_ptx(std::string const& source, int major, int minor, bool device_view)
{
  auto program = create_nvrtc_program(source, "perfecthash_online_nvrtc.cu", device_view);
  std::string arch = "--gpu-architecture=compute_" + std::to_string(major) + std::to_string(minor);

  std::vector<char const*> options{
    "--std=c++17",
    "--device-as-default-execution-space",
    arch.c_str(),
    toolkit_include,
#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
    "--include-path=" PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR,
#endif
#ifdef PH_NVRTC_CCCL_INCLUDE_DIR
    "--include-path=" PH_NVRTC_CCCL_INCLUDE_DIR,
#endif
  };

  auto compile_result =
    nvrtcCompileProgram(program, static_cast<int>(options.size()), options.data());
  auto const log = get_nvrtc_log(program);
  if (!log.empty()) { std::cerr << log; }
  if (compile_result != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&program);
    throw std::runtime_error("nvrtcCompileProgram failed: " +
                             nvrtc_result_to_string(compile_result));
  }

  std::size_t ptx_size = 0;
  if (nvrtcGetPTXSize(program, &ptx_size) != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&program);
    throw std::runtime_error("nvrtcGetPTXSize failed");
  }

  std::string ptx(ptx_size, '\0');
  if (nvrtcGetPTX(program, ptx.data()) != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&program);
    throw std::runtime_error("nvrtcGetPTX failed");
  }

  nvrtcDestroyProgram(&program);
  return ptx;
}

std::vector<char> compile_to_ltoir(std::string const& source, int major, int minor, bool device_view)
{
  auto program = create_nvrtc_program(source, "perfecthash_online_nvrtc_lto.cu", device_view);
  std::string arch = "--gpu-architecture=compute_" + std::to_string(major) + std::to_string(minor);

  std::vector<char const*> options{
    "--std=c++17",
    "--device-as-default-execution-space",
    "--dlink-time-opt",
    "--gen-opt-lto",
    arch.c_str(),
    toolkit_include,
#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
    "--include-path=" PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR,
#endif
#ifdef PH_NVRTC_CCCL_INCLUDE_DIR
    "--include-path=" PH_NVRTC_CCCL_INCLUDE_DIR,
#endif
  };

  auto compile_result =
    nvrtcCompileProgram(program, static_cast<int>(options.size()), options.data());
  auto const log = get_nvrtc_log(program);
  if (!log.empty()) { std::cerr << log; }
  if (compile_result != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&program);
    throw std::runtime_error("nvrtcCompileProgram failed: " +
                             nvrtc_result_to_string(compile_result));
  }

  std::size_t ir_size = 0;
  if (nvrtcGetLTOIRSize(program, &ir_size) != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&program);
    throw std::runtime_error("nvrtcGetLTOIRSize failed");
  }

  std::vector<char> ir(ir_size);
  if (nvrtcGetLTOIR(program, ir.data()) != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&program);
    throw std::runtime_error("nvrtcGetLTOIR failed");
  }

  nvrtcDestroyProgram(&program);
  return ir;
}

std::vector<char> link_ltoir_to_cubin(std::vector<char> const& ir, int major, int minor)
{
  nvJitLinkHandle handle{};
  std::string arch = "-arch=sm_" + std::to_string(major) + std::to_string(minor);
  std::vector<char const*> options{
    arch.c_str(),
    "-lto",
  };

  auto result = nvJitLinkCreate(&handle,
                                static_cast<uint32_t>(options.size()),
                                options.data());
  if (result != NVJITLINK_SUCCESS) {
    throw std::runtime_error("nvJitLinkCreate failed: " +
                             nvjitlink_result_to_string(result));
  }

  result = nvJitLinkAddData(handle,
                            NVJITLINK_INPUT_LTOIR,
                            ir.data(),
                            ir.size(),
                            "perfecthash_online_nvrtc_lto");
  if (result != NVJITLINK_SUCCESS) {
    auto const error_log = get_nvjitlink_log(handle, true);
    nvJitLinkDestroy(&handle);
    throw std::runtime_error("nvJitLinkAddData failed: " +
                             nvjitlink_result_to_string(result) +
                             (error_log.empty() ? std::string{} : (": " + error_log)));
  }

  result = nvJitLinkComplete(handle);
  auto const info_log = get_nvjitlink_log(handle, false);
  auto const error_log = get_nvjitlink_log(handle, true);
  if (!info_log.empty()) { std::cerr << info_log; }
  if (!error_log.empty()) { std::cerr << error_log; }
  if (result != NVJITLINK_SUCCESS) {
    nvJitLinkDestroy(&handle);
    throw std::runtime_error("nvJitLinkComplete failed: " +
                             nvjitlink_result_to_string(result));
  }

  std::size_t cubin_size = 0;
  result = nvJitLinkGetLinkedCubinSize(handle, &cubin_size);
  if (result != NVJITLINK_SUCCESS) {
    nvJitLinkDestroy(&handle);
    throw std::runtime_error("nvJitLinkGetLinkedCubinSize failed: " +
                             nvjitlink_result_to_string(result));
  }

  std::vector<char> cubin(cubin_size);
  result = nvJitLinkGetLinkedCubin(handle, cubin.data());
  nvJitLinkDestroy(&handle);
  if (result != NVJITLINK_SUCCESS) {
    throw std::runtime_error("nvJitLinkGetLinkedCubin failed: " +
                             nvjitlink_result_to_string(result));
  }

  return cubin;
}
#endif

struct ph_context_handle {
  PH_ONLINE_JIT_CONTEXT* value = nullptr;
  ~ph_context_handle()
  {
    if (value != nullptr) { PhOnlineJitClose(value); }
  }
};

struct ph_table_handle {
  PH_ONLINE_JIT_TABLE* value = nullptr;
  ~ph_table_handle()
  {
    if (value != nullptr) { PhOnlineJitReleaseTable(value); }
  }
};

struct cuda_source_handle {
  char* value = nullptr;
  ~cuda_source_handle()
  {
    if (value != nullptr) { PhOnlineJitFreeCudaSource(value); }
  }
};

struct table_data_handle {
  void* value = nullptr;
  ~table_data_handle()
  {
    if (value != nullptr) { PhOnlineJitFreeCudaTableData(value); }
  }
};

struct primary_context_handle {
  CUdevice device{};
  bool retained = false;
  ~primary_context_handle()
  {
    if (retained) { cuDevicePrimaryCtxRelease(device); }
  }
};

struct module_handle {
  CUmodule value{};
  ~module_handle()
  {
    if (value != nullptr) { cuModuleUnload(value); }
  }
};

struct device_memory {
  CUdeviceptr value{};
  ~device_memory()
  {
    if (value != 0) { cuMemFree(value); }
  }
};

struct event_handle {
  CUevent value{};
  ~event_handle()
  {
    if (value != nullptr) { cuEventDestroy(value); }
  }
};

struct stream_handle {
  CUstream value{};
  bool persist_configured = false;
  bool persist_limit_modified = false;
  std::size_t previous_persist_limit = 0u;
  ~stream_handle()
  {
    if (value != nullptr) {
      if (persist_configured) {
        CUstreamAttrValue reset_attr{};
        reset_attr.accessPolicyWindow.num_bytes = 0;
        cuStreamSetAttribute(value, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &reset_attr);
        cudaCtxResetPersistingL2Cache();
      }
      if (persist_limit_modified) {
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, previous_persist_limit);
      }
      cuStreamDestroy(value);
    }
  }
};

#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
struct cuda_table_handle {
  PH_ONLINE_JIT_CUDA_TABLE* value = nullptr;
  CUstream stream{};

#if defined(_WIN32)
  HMODULE module = nullptr;
#else
  void* module = nullptr;
#endif
  decltype(&PhOnlineJitCreateTableFromDeviceKeys64Ex) create = nullptr;
  decltype(&PhOnlineJitGetCudaDeviceTable) query = nullptr;
  decltype(&PhOnlineJitReleaseCudaTable) destroy = nullptr;

  void load()
  {
#if defined(_WIN32)
    std::wstring path(32768, L'\0');
    auto const size = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!size || size >= path.size()) {
      throw std::runtime_error("Cannot locate the executable for --cuda-pilot");
    }
    path.resize(size);
    auto const slash = path.find_last_of(L"/\\");
    if (slash == std::wstring::npos) {
      throw std::runtime_error("Cannot locate the directory for the CUDA solver DLL");
    }
    path.resize(slash + 1);
#ifdef PH_ONLINE_CUDA_SOLVER_DLL
    path += PH_ONLINE_CUDA_SOLVER_DLL;
#else
    path += L"PerfectHashCuda.dll";
#endif
    // Use the same dependency search as LoadPilotCudaModule in the SDK.
    module = LoadLibraryExW(path.c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!module) {
      auto const error = GetLastError();
      if (error == ERROR_PROC_NOT_FOUND) {
        throw std::runtime_error("Missing solver dependency entry point for --cuda-pilot. "
                                 "Use a CUDA runtime DLL new enough for both the benchmark "
                                 "and solver when they import the same DLL name.");
      }
      throw std::runtime_error("Cannot load the CUDA solver DLL for --cuda-pilot (Win32 " +
                               std::to_string(error) + "). Check the staged DLL and place the "
                               "SDK's CUDA runtime DLL beside the executable.");
    }
    auto symbol = [&](const char* name) { return GetProcAddress(module, name); };
#else
    module = dlopen(PH_ONLINE_CUDA_SOLVER_PATH, RTLD_NOW | RTLD_LOCAL);
    if (!module) {
      throw std::runtime_error(std::string("Cannot load the CUDA solver for --cuda-pilot: ") +
                               dlerror());
    }
    auto symbol = [&](const char* name) { return dlsym(module, name); };
#endif
    create = reinterpret_cast<decltype(create)>(symbol("PhOnlineJitCreateTableFromDeviceKeys64Ex"));
    query = reinterpret_cast<decltype(query)>(symbol("PhOnlineJitGetCudaDeviceTable"));
    destroy = reinterpret_cast<decltype(destroy)>(symbol("PhOnlineJitReleaseCudaTable"));
    if (!create || !query || !destroy) {
      throw std::runtime_error("The CUDA solver lacks the device-key API for --cuda-pilot");
    }
  }

  void release()
  {
    auto const status = destroy(value, stream);
    // E_RELEASE consumes the handle. Other failures allow a retry.
    if (status == 0 || status == PH_ONLINE_JIT_CUDA_E_RELEASE) { value = nullptr; }
    throw_if_bad(status, "PhOnlineJitReleaseCudaTable");
    throw_if_bad(cuStreamSynchronize(stream), "cuStreamSynchronize(release)");
  }

  ~cuda_table_handle()
  {
    if (value) {
      destroy(value, stream);
      cuStreamSynchronize(stream);
    }
#if defined(_WIN32)
    if (module) { FreeLibrary(module); }
#else
    if (module) { dlclose(module); }
#endif
  }
};
#endif

struct timing_stats {
  double avg = 0.0;
  double min = 0.0;
  double max = 0.0;
};

timing_stats summarize_timings(std::vector<double> const& timings)
{
  timing_stats stats;
  if (timings.empty()) { return stats; }

  auto const [min_it, max_it] = std::minmax_element(timings.begin(), timings.end());
  double total = 0.0;
  for (double value : timings) { total += value; }
  stats.avg = total / static_cast<double>(timings.size());
  stats.min = *min_it;
  stats.max = *max_it;
  return stats;
}

void maybe_flush_l2(CUstream stream,
                    CUdeviceptr flush_src,
                    CUdeviceptr flush_dst,
                    std::size_t flush_bytes)
{
  if (flush_bytes != 0 && flush_src != 0 && flush_dst != 0) {
    throw_if_bad(cuMemcpyDtoDAsync(flush_dst, flush_src, flush_bytes, stream),
                 "cuMemcpyDtoDAsync(l2_flush)");
    throw_if_bad(cuStreamSynchronize(stream), "cuStreamSynchronize(l2_flush)");
  }
}

template <typename Launch>
std::vector<double> time_probes(Launch launch,
                                CUstream stream,
                                int warmup,
                                int iterations,
                                CUdeviceptr flush_src,
                                CUdeviceptr flush_dst,
                                std::size_t flush_bytes)
{
  event_handle start_event;
  event_handle stop_event;
  throw_if_bad(cuEventCreate(&start_event.value, CU_EVENT_DEFAULT), "cuEventCreate(start)");
  throw_if_bad(cuEventCreate(&stop_event.value, CU_EVENT_DEFAULT), "cuEventCreate(stop)");

  for (int iteration = 0; iteration < warmup; ++iteration) {
    launch();
    throw_if_bad(cuStreamSynchronize(stream), "cuStreamSynchronize(warmup)");
  }

  std::vector<double> timings;
  timings.reserve(static_cast<std::size_t>(iterations));
  for (int iteration = 0; iteration < iterations; ++iteration) {
    maybe_flush_l2(stream, flush_src, flush_dst, flush_bytes);
    throw_if_bad(cuEventRecord(start_event.value, stream), "cuEventRecord(start)");
    launch();
    throw_if_bad(cuEventRecord(stop_event.value, stream), "cuEventRecord(stop)");
    throw_if_bad(cuEventSynchronize(stop_event.value), "cuEventSynchronize(stop)");

    float kernel_ms = 0.0f;
    throw_if_bad(cuEventElapsedTime(&kernel_ms, start_event.value, stop_event.value),
                 "cuEventElapsedTime");
    timings.push_back(static_cast<double>(kernel_ms));
  }

  return timings;
}

std::vector<double> run_probe_iterations(CUfunction function,
                                         CUstream stream,
                                         void** params,
                                         int blocks,
                                         int threads,
                                         unsigned int dynamic_smem_bytes,
                                         int warmup,
                                         int iterations,
                                         CUdeviceptr flush_src,
                                         CUdeviceptr flush_dst,
                                         std::size_t flush_bytes)
{
  auto launch = [&] {
    throw_if_bad(cuLaunchKernel(function, blocks, 1, 1, threads, 1, 1,
                                dynamic_smem_bytes, stream, params, nullptr),
                 "cuLaunchKernel");
  };
  return time_probes(launch, stream, warmup, iterations, flush_src, flush_dst, flush_bytes);
}

struct split_timing_stats {
  timing_stats total;
  timing_stats compute;
  timing_stats gather;
};

split_timing_stats run_split_probe_iterations(CUfunction compute_function,
                                              void** compute_params,
                                              CUfunction gather_function,
                                              void** gather_params,
                                              CUstream stream,
                                              int blocks,
                                              int threads,
                                              int warmup,
                                              int iterations,
                                              CUdeviceptr flush_src,
                                              CUdeviceptr flush_dst,
                                              std::size_t flush_bytes)
{
  event_handle start_event;
  event_handle compute_stop_event;
  event_handle stop_event;
  throw_if_bad(cuEventCreate(&start_event.value, CU_EVENT_DEFAULT), "cuEventCreate(start)");
  throw_if_bad(cuEventCreate(&compute_stop_event.value, CU_EVENT_DEFAULT), "cuEventCreate(compute stop)");
  throw_if_bad(cuEventCreate(&stop_event.value, CU_EVENT_DEFAULT), "cuEventCreate(stop)");

  for (int iteration = 0; iteration < warmup; ++iteration) {
    throw_if_bad(cuLaunchKernel(compute_function,
                                static_cast<unsigned>(blocks),
                                1,
                                1,
                                static_cast<unsigned>(threads),
                                1,
                                1,
                                0,
                                stream,
                                compute_params,
                                nullptr),
                 "cuLaunchKernel(split warmup compute)");
    throw_if_bad(cuLaunchKernel(gather_function,
                                static_cast<unsigned>(blocks),
                                1,
                                1,
                                static_cast<unsigned>(threads),
                                1,
                                1,
                                0,
                                stream,
                                gather_params,
                                nullptr),
                 "cuLaunchKernel(split warmup gather)");
    throw_if_bad(cuStreamSynchronize(stream), "cuStreamSynchronize(split warmup)");
  }

  std::vector<double> total_timings;
  std::vector<double> compute_timings;
  std::vector<double> gather_timings;
  total_timings.reserve(static_cast<std::size_t>(iterations));
  compute_timings.reserve(static_cast<std::size_t>(iterations));
  gather_timings.reserve(static_cast<std::size_t>(iterations));
  for (int iteration = 0; iteration < iterations; ++iteration) {
    maybe_flush_l2(stream, flush_src, flush_dst, flush_bytes);
    throw_if_bad(cuEventRecord(start_event.value, stream), "cuEventRecord(split start)");
    throw_if_bad(cuLaunchKernel(compute_function,
                                static_cast<unsigned>(blocks),
                                1,
                                1,
                                static_cast<unsigned>(threads),
                                1,
                                1,
                                0,
                                stream,
                                compute_params,
                                nullptr),
                 "cuLaunchKernel(split compute)");
    throw_if_bad(cuEventRecord(compute_stop_event.value, stream), "cuEventRecord(split compute stop)");
    throw_if_bad(cuLaunchKernel(gather_function,
                                static_cast<unsigned>(blocks),
                                1,
                                1,
                                static_cast<unsigned>(threads),
                                1,
                                1,
                                0,
                                stream,
                                gather_params,
                                nullptr),
                 "cuLaunchKernel(split gather)");
    throw_if_bad(cuEventRecord(stop_event.value, stream), "cuEventRecord(split stop)");
    throw_if_bad(cuEventSynchronize(stop_event.value), "cuEventSynchronize(split stop)");

    float total_ms = 0.0f;
    float compute_ms = 0.0f;
    float gather_ms = 0.0f;
    throw_if_bad(cuEventElapsedTime(&total_ms, start_event.value, stop_event.value),
                 "cuEventElapsedTime(split total)");
    throw_if_bad(cuEventElapsedTime(&compute_ms, start_event.value, compute_stop_event.value),
                 "cuEventElapsedTime(split compute)");
    throw_if_bad(cuEventElapsedTime(&gather_ms, compute_stop_event.value, stop_event.value),
                 "cuEventElapsedTime(split gather)");
    total_timings.push_back(static_cast<double>(total_ms));
    compute_timings.push_back(static_cast<double>(compute_ms));
    gather_timings.push_back(static_cast<double>(gather_ms));
  }

  split_timing_stats stats;
  stats.total = summarize_timings(total_timings);
  stats.compute = summarize_timings(compute_timings);
  stats.gather = summarize_timings(gather_timings);
  return stats;
}

split_timing_stats run_twophase_iterations(CUfunction count_fn,
                                           void** count_params,
                                           CUfunction scan_fn,
                                           void** scan_params,
                                           CUfunction scatter_fn,
                                           void** scatter_params,
                                           CUfunction probe_smem_fn,
                                           void** probe_smem_params,
                                           CUfunction finalize_fn,
                                           void** finalize_params,
                                           bool run_finalize,
                                           bool zero_out_accum,
                                           CUdeviceptr d_part_counts,
                                           std::uint32_t num_parts,
                                           CUdeviceptr d_out_accum,
                                           CUdeviceptr d_invalid_flags,
                                           std::size_t probe_count,
                                           CUstream stream,
                                           int phase1_blocks,
                                           int phase2_blocks,
                                           int threads,
                                           unsigned int part_smem_bytes,
                                           int warmup,
                                           int iterations,
                                           CUdeviceptr flush_src,
                                           CUdeviceptr flush_dst,
                                           std::size_t flush_bytes)
{
  event_handle start_event;
  event_handle phase1_stop_event;
  event_handle stop_event;
  throw_if_bad(cuEventCreate(&start_event.value, CU_EVENT_DEFAULT), "cuEventCreate(tp start)");
  throw_if_bad(cuEventCreate(&phase1_stop_event.value, CU_EVENT_DEFAULT), "cuEventCreate(tp phase1)");
  throw_if_bad(cuEventCreate(&stop_event.value, CU_EVENT_DEFAULT), "cuEventCreate(tp stop)");

  auto launch_once = [&](bool record_events) {
    if (record_events) {
      throw_if_bad(cuEventRecord(start_event.value, stream), "cuEventRecord(tp start)");
    }
    throw_if_bad(cuMemsetD32Async(d_part_counts, 0u, num_parts, stream),
                 "cuMemsetD32Async(part_counts)");
    if (zero_out_accum) {
      throw_if_bad(cuMemsetD32Async(d_out_accum, 0u, probe_count, stream),
                   "cuMemsetD32Async(out_accum)");
    }
    if (d_invalid_flags != 0) {
      throw_if_bad(cuMemsetD32Async(d_invalid_flags, 0u, probe_count, stream),
                   "cuMemsetD32Async(invalid_flags)");
    }
    throw_if_bad(cuLaunchKernel(count_fn,
                                static_cast<unsigned>(phase1_blocks), 1, 1,
                                static_cast<unsigned>(threads), 1, 1,
                                0, stream, count_params, nullptr),
                 "cuLaunchKernel(twophase_count)");
    throw_if_bad(cuLaunchKernel(scan_fn,
                                1u, 1, 1,
                                1u, 1, 1,
                                0, stream, scan_params, nullptr),
                 "cuLaunchKernel(twophase_scan)");
    throw_if_bad(cuLaunchKernel(scatter_fn,
                                static_cast<unsigned>(phase1_blocks), 1, 1,
                                static_cast<unsigned>(threads), 1, 1,
                                0, stream, scatter_params, nullptr),
                 "cuLaunchKernel(twophase_scatter)");
    if (record_events) {
      throw_if_bad(cuEventRecord(phase1_stop_event.value, stream), "cuEventRecord(tp phase1)");
    }
    throw_if_bad(cuLaunchKernel(probe_smem_fn,
                                static_cast<unsigned>(phase2_blocks), 1, 1,
                                static_cast<unsigned>(threads), 1, 1,
                                part_smem_bytes, stream, probe_smem_params, nullptr),
                 "cuLaunchKernel(twophase_probe_smem)");
    if (run_finalize) {
      throw_if_bad(cuLaunchKernel(finalize_fn,
                                  static_cast<unsigned>(phase1_blocks), 1, 1,
                                  static_cast<unsigned>(threads), 1, 1,
                                  0, stream, finalize_params, nullptr),
                   "cuLaunchKernel(twophase_finalize)");
    }
    if (record_events) {
      throw_if_bad(cuEventRecord(stop_event.value, stream), "cuEventRecord(tp stop)");
    }
  };

  for (int iteration = 0; iteration < warmup; ++iteration) {
    launch_once(false);
    throw_if_bad(cuStreamSynchronize(stream), "cuStreamSynchronize(tp warmup)");
  }

  std::vector<double> total_timings;
  std::vector<double> phase1_timings;
  std::vector<double> phase2_timings;
  total_timings.reserve(static_cast<std::size_t>(iterations));
  phase1_timings.reserve(static_cast<std::size_t>(iterations));
  phase2_timings.reserve(static_cast<std::size_t>(iterations));

  for (int iteration = 0; iteration < iterations; ++iteration) {
    maybe_flush_l2(stream, flush_src, flush_dst, flush_bytes);
    launch_once(true);
    throw_if_bad(cuEventSynchronize(stop_event.value), "cuEventSynchronize(tp stop)");

    float total_ms = 0.0f;
    float p1_ms = 0.0f;
    float p2_ms = 0.0f;
    throw_if_bad(cuEventElapsedTime(&total_ms, start_event.value, stop_event.value),
                 "cuEventElapsedTime(tp total)");
    throw_if_bad(cuEventElapsedTime(&p1_ms, start_event.value, phase1_stop_event.value),
                 "cuEventElapsedTime(tp phase1)");
    throw_if_bad(cuEventElapsedTime(&p2_ms, phase1_stop_event.value, stop_event.value),
                 "cuEventElapsedTime(tp phase2)");
    total_timings.push_back(static_cast<double>(total_ms));
    phase1_timings.push_back(static_cast<double>(p1_ms));
    phase2_timings.push_back(static_cast<double>(p2_ms));
  }

  split_timing_stats stats;
  stats.total = summarize_timings(total_timings);
  stats.compute = summarize_timings(phase1_timings);
  stats.gather = summarize_timings(phase2_timings);
  return stats;
}

void apply_cpu_membership_filter(std::vector<std::uint64_t> const& probe_keys,
                                 std::vector<std::uint64_t> const& ordered_build_keys,
                                 std::vector<std::uint32_t>* indexes)
{
  auto* out = indexes->data();
  const std::size_t n_build = ordered_build_keys.size();
  for (std::size_t i = 0; i < probe_keys.size(); ++i) {
    const std::uint32_t cand = out[i];
    out[i] = (static_cast<std::size_t>(cand) < n_build &&
              ordered_build_keys[cand] == probe_keys[i])
               ? cand
               : 0xFFFFFFFFu;
  }
}

void run_cpu_bulk_index64_once(PH_ONLINE_JIT_TABLE* table,
                               std::vector<std::uint64_t> const& keys64,
                               bool use_prefetch,
                               bool validate_membership,
                               std::vector<std::uint64_t> const& ordered_build_keys,
                               std::vector<std::uint32_t>* indexes)
{
  if (indexes == nullptr) {
    throw std::runtime_error("indexes output cannot be null");
  }
  indexes->resize(keys64.size());
  if (use_prefetch) {
    throw_if_bad(PhOnlineJitIndex64BatchPrefetch(table,
                                                 keys64.data(),
                                                 keys64.size(),
                                                 indexes->data()),
                 "PhOnlineJitIndex64BatchPrefetch");
  } else {
    throw_if_bad(PhOnlineJitIndex64Batch(table,
                                         keys64.data(),
                                         keys64.size(),
                                         indexes->data()),
                 "PhOnlineJitIndex64Batch");
  }
  if (validate_membership) {
    apply_cpu_membership_filter(keys64, ordered_build_keys, indexes);
  }
}

timing_stats benchmark_cpu_lookup64(PH_ONLINE_JIT_TABLE* table,
                                    std::vector<std::uint64_t> const& keys64,
                                    bool use_prefetch,
                                    bool validate_membership,
                                    std::vector<std::uint64_t> const& ordered_build_keys,
                                    int warmup,
                                    int iterations,
                                    std::vector<std::uint32_t>* last_indexes)
{
  for (int iteration = 0; iteration < warmup; ++iteration) {
    run_cpu_bulk_index64_once(
      table, keys64, use_prefetch, validate_membership, ordered_build_keys, last_indexes);
  }

  std::vector<double> timings;
  timings.reserve(static_cast<std::size_t>(iterations));
  for (int iteration = 0; iteration < iterations; ++iteration) {
    auto const start = steady_clock::now();
    run_cpu_bulk_index64_once(
      table, keys64, use_prefetch, validate_membership, ordered_build_keys, last_indexes);
    auto const stop = steady_clock::now();
    timings.push_back(elapsed_ms(start, stop));
  }

  return summarize_timings(timings);
}

std::vector<std::uint64_t> make_ordered_build_keys(PH_ONLINE_JIT_TABLE* table,
                                                   std::vector<std::uint64_t> const& build_keys)
{
  std::vector<std::uint32_t> build_slots(build_keys.size());
  throw_if_bad(PhOnlineJitIndex64BatchPrefetch(table,
                                               build_keys.data(),
                                               build_keys.size(),
                                               build_slots.data()),
               "PhOnlineJitIndex64BatchPrefetch(build_keys)");

  std::vector<std::uint64_t> ordered(build_keys.size());
  std::vector<std::uint8_t> seen(build_keys.size(), 0u);
  for (std::size_t i = 0; i < build_keys.size(); ++i) {
    const std::size_t slot = static_cast<std::size_t>(build_slots[i]);
    if (slot >= build_keys.size()) {
      throw std::runtime_error("Build key mapped outside [0, N) at index " + std::to_string(i));
    }
    if (seen[slot] != 0u) {
      throw std::runtime_error("Duplicate MPHF slot detected on build keys at slot " +
                               std::to_string(slot));
    }
    seen[slot] = 1u;
    ordered[slot] = build_keys[i];
  }
  return ordered;
}

void verify_indexes(std::vector<std::uint32_t> const& indexes,
                    std::vector<std::uint64_t> const& ordered_build_keys,
                    std::vector<std::uint64_t> const& probe_keys,
                    bool validate_membership,
                    benchmark_result* result)
{
  if (indexes.empty()) { return; }
  if (indexes.size() != probe_keys.size()) {
    throw std::runtime_error("Verification indexes must match probe stream length");
  }

  if (!validate_membership) {
    auto const [min_it, max_it] = std::minmax_element(indexes.begin(), indexes.end());
    result->index_min = *min_it;
    result->index_max = *max_it;
    result->index_span = static_cast<std::size_t>(result->index_max) + 1;

    for (std::size_t i = 0; i < indexes.size(); ++i) {
      auto const index = indexes[i];
      if (static_cast<std::size_t>(index) >= ordered_build_keys.size()) {
        throw std::runtime_error("Out-of-range index detected at position " + std::to_string(i));
      }
      if (ordered_build_keys[static_cast<std::size_t>(index)] != probe_keys[i]) {
        throw std::runtime_error("Key mismatch detected at position " + std::to_string(i));
      }
    }
  } else {
    std::vector<std::pair<std::uint64_t, std::uint32_t>> key_to_slot;
    key_to_slot.reserve(ordered_build_keys.size());
    for (std::size_t slot = 0; slot < ordered_build_keys.size(); ++slot) {
      key_to_slot.emplace_back(ordered_build_keys[slot], static_cast<std::uint32_t>(slot));
    }
    std::sort(key_to_slot.begin(), key_to_slot.end(), [](auto const& a, auto const& b) {
      return a.first < b.first;
    });

    std::uint32_t min_index = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t max_index = 0;
    bool saw_hit = false;
    for (std::size_t i = 0; i < probe_keys.size(); ++i) {
      const std::uint64_t probe = probe_keys[i];
      auto const it = std::lower_bound(
        key_to_slot.begin(),
        key_to_slot.end(),
        probe,
        [](auto const& entry, std::uint64_t key) { return entry.first < key; });
      const std::uint32_t expected =
        (it != key_to_slot.end() && it->first == probe) ? it->second : 0xFFFFFFFFu;
      if (indexes[i] != expected) {
        throw std::runtime_error("Membership verification failed at probe index " +
                                 std::to_string(i));
      }
      if (expected != 0xFFFFFFFFu) {
        min_index = std::min(min_index, expected);
        max_index = std::max(max_index, expected);
        saw_hit = true;
      }
    }
    if (saw_hit) {
      result->index_min = min_index;
      result->index_max = max_index;
      result->index_span = static_cast<std::size_t>(max_index) + 1u;
    }
  }
}

void print_csv_header()
{
  std::cout
    << "key_source,key_count,key_bytes,probe_source,probe_key_count,probe_key_bytes,table_variant,table_data_bytes,table_data_elements,"
       "table_data_element_size,embed_table_data,hash,mode,lookup_mode,table_load_mode,l2_persist_req,l2_persist_active,stream_io,device_ordinal,device_name,"
       "arch,items_per_thread,threads,blocks,dynamic_smem_bytes,twophase_partitions,warmup,iterations,cpu_backend_req,"
       "cpu_backend_eff,cpu_vector_req,cpu_vector_eff,cpu_strict,cpu_key_mode,"
       "cpu_compile_hr,cpu_compile_ms,cpu_lookup_avg_ms,cpu_lookup_min_ms,"
       "cpu_lookup_max_ms,cpu_lookup_ns_per_key,fragment_bytes,combined_bytes,image_bytes,"
       "host_rss_before_build_bytes,host_rss_after_build_bytes,host_rss_delta_bytes,host_peak_rss_bytes,"
       "vram_explicit_bytes,vram_total_bytes,build_ms,table_export_ms,emit_ms,compose_ms,compile_ms,link_ms,module_load_ms,alloc_ms,h2d_ms,table_h2d_ms,"
       "slot_compute_avg_ms,slot_gather_avg_ms,kernel_avg_ms,kernel_min_ms,kernel_max_ms,d2h_ms,verify_ms,index_min,"
       "index_max,index_span,slot_compute_ns_per_key,slot_gather_ns_per_key,gpu_lookup_ns_per_key,gpu_lookup_gkeys_per_sec,"
       "warp_unique_requests_avg,warp_duplicate_ratio,block_unique_requests_avg,block_duplicate_ratio,"
       "kernel_setup_ms,membership_setup_ms,aot_cached_setup_ms,build_input_ms,cuda_attempts_before_resize\n";
}

void print_csv_row(benchmark_result const& result)
{
  std::cout << csv_escape(result.key_source) << ','
            << result.key_count << ','
            << result.key_bytes << ','
            << csv_escape(result.probe_source) << ','
            << result.probe_key_count << ','
            << result.probe_key_bytes << ','
            << csv_escape(result.table_variant) << ','
            << result.table_data_bytes << ','
            << result.table_data_elements << ','
            << result.table_data_element_size << ','
            << (result.embedded_table_data ? 1 : 0) << ','
            << csv_escape(result.hash_name) << ','
            << csv_escape(compile_mode_to_string(result.mode)) << ','
            << csv_escape(lookup_mode_to_string(result.lookup)) << ','
            << csv_escape(table_load_mode_to_string(result.table_load)) << ','
            << csv_escape(l2_persist_mode_to_string(result.l2_persist_requested)) << ','
            << (result.l2_persist_active ? 1 : 0) << ','
            << (result.stream_io ? 1 : 0) << ','
            << result.device_ordinal << ','
            << csv_escape(result.device_name) << ','
            << csv_escape("compute_" + std::to_string(result.major) +
                          std::to_string(result.minor)) << ','
            << result.items_per_thread << ','
            << result.threads << ','
            << result.blocks << ','
            << result.dynamic_smem_bytes << ','
            << result.twophase_partitions << ','
            << result.warmup << ','
            << result.iterations << ','
            << csv_escape(result.cpu_backend_requested) << ','
            << csv_escape(result.cpu_backend_effective) << ','
            << result.cpu_vector_requested << ','
            << result.cpu_vector_effective << ','
            << (result.cpu_strict_vector_width ? 1 : 0) << ','
            << csv_escape(result.cpu_key_mode) << ','
            << csv_escape(to_hex(static_cast<std::uint32_t>(result.cpu_compile_hr))) << ','
            << result.cpu_compile_ms << ','
            << result.cpu_lookup_avg_ms << ','
            << result.cpu_lookup_min_ms << ','
            << result.cpu_lookup_max_ms << ','
            << result.cpu_lookup_ns_per_key << ','
            << result.fragment_bytes << ','
            << result.combined_bytes << ','
            << result.image_bytes << ','
            << result.host_rss_before_build_bytes << ','
            << result.host_rss_after_build_bytes << ','
            << result.host_rss_delta_bytes << ','
            << result.host_peak_rss_bytes << ','
            << result.vram_explicit_bytes << ','
            << result.vram_total_bytes << ','
            << std::fixed << std::setprecision(6)
            << result.build_ms << ','
            << result.table_export_ms << ','
            << result.emit_ms << ','
            << result.compose_ms << ','
            << result.compile_ms << ','
            << result.link_ms << ','
            << result.module_load_ms << ','
            << result.alloc_ms << ','
            << result.h2d_ms << ','
            << result.table_h2d_ms << ','
            << result.slot_compute_avg_ms << ','
            << result.slot_gather_avg_ms << ','
            << result.kernel_avg_ms << ','
            << result.kernel_min_ms << ','
            << result.kernel_max_ms << ','
            << result.d2h_ms << ','
            << result.verify_ms << ','
            << result.index_min << ','
            << result.index_max << ','
            << result.index_span << ','
            << result.slot_compute_ns_per_key << ','
            << result.slot_gather_ns_per_key << ','
            << result.gpu_lookup_ns_per_key << ','
            << result.gpu_lookup_gkeys_per_sec << ','
            << result.warp_unique_requests_avg << ','
            << result.warp_duplicate_ratio << ','
            << result.block_unique_requests_avg << ','
            << result.block_duplicate_ratio << ','
            << result.kernel_setup_ms << ','
            << result.membership_setup_ms << ','
            << result.aot_cached_setup_ms << ','
            << result.build_input_ms << ','
            << result.attempts_before_resize << '\n';
}

void print_human_summary(benchmark_result const& result)
{
  std::cout << "Keys: " << result.key_count << " (" << format_bytes(result.key_bytes)
            << ") from " << result.key_source << "\n";
  std::cout << "Probe: " << result.probe_key_count << " (" << format_bytes(result.probe_key_bytes)
            << ") from " << result.probe_source << "\n";
  std::cout << "Table data (" << result.table_variant << "): " << result.table_data_elements
            << " elements x " << result.table_data_element_size
            << " bytes = " << format_bytes(result.table_data_bytes)
            << " (" << std::fixed << std::setprecision(2)
            << (result.key_count > 0
                  ? (static_cast<double>(result.table_data_bytes) * 8.0 /
                     static_cast<double>(result.key_count))
                  : 0.0)
            << " bits/key), embedded=" << (result.embedded_table_data ? "yes" : "no") << "\n";
  std::cout << "Config: hash=" << result.hash_name
            << ", mode=" << compile_mode_to_string(result.mode)
            << ", lookup=" << lookup_mode_to_string(result.lookup)
            << ", table-load=" << table_load_mode_to_string(result.table_load)
            << ", l2-persist=" << l2_persist_mode_to_string(result.l2_persist_requested)
            << " (active=" << (result.l2_persist_active ? "yes" : "no")
            << ", window=" << format_bytes(result.l2_persist_window_bytes)
            << ", l2=" << format_bytes(result.l2_cache_bytes)
            << ", persist-max=" << format_bytes(result.l2_persist_max_bytes) << ")"
            << ", stream-io=" << (result.stream_io ? "yes" : "no")
            << ", device=" << result.device_ordinal << " (" << result.device_name << ")"
            << ", arch=compute_" << result.major << result.minor
            << ", items/thread=" << result.items_per_thread
            << ", threads/block=" << result.threads
            << ", blocks=" << result.blocks
            << ", dyn-smem=" << format_bytes(result.dynamic_smem_bytes);
  if (result.twophase_partitions != 0) {
    std::cout << ", twophase-parts=" << result.twophase_partitions;
  }
  std::cout << ", warmup=" << result.warmup
            << ", iterations=" << result.iterations << "\n";
  if (result.cpu_enabled) {
    std::cout << "CPU: backend=" << result.cpu_backend_requested
              << " -> " << result.cpu_backend_effective
              << ", vector=" << result.cpu_vector_requested
              << " -> " << result.cpu_vector_effective
              << ", strict=" << (result.cpu_strict_vector_width ? 1 : 0)
              << ", key-mode=" << result.cpu_key_mode << "\n";
  }
  if (result.attempts_before_resize) {
    std::cout << "Chm02 attempts before resize: " << result.attempts_before_resize << "\n";
  }
  std::cout << "Sizes: fragment=" << result.fragment_bytes
            << " bytes, combined=" << result.combined_bytes
            << " bytes, image=" << result.image_bytes << " bytes\n";
  std::cout << "Memory: host_rss_before_build=" << result.host_rss_before_build_bytes
            << " bytes, host_rss_after_build=" << result.host_rss_after_build_bytes
            << " bytes, host_rss_delta=" << result.host_rss_delta_bytes
            << " bytes, host_peak_rss=" << result.host_peak_rss_bytes
            << " bytes, vram_explicit=" << result.vram_explicit_bytes
            << " bytes, vram_total=" << result.vram_total_bytes << " bytes\n";
  std::cout << std::fixed << std::setprecision(3)
            << "Timings (ms): build=" << result.build_ms
            << ", build_input=" << result.build_input_ms
            << ", table_export=" << result.table_export_ms
            << ", emit=" << result.emit_ms
            << ", compose=" << result.compose_ms
            << ", cpu_compile=" << result.cpu_compile_ms
            << ", cpu_lookup_avg=" << result.cpu_lookup_avg_ms
            << ", compile=" << result.compile_ms
            << ", link=" << result.link_ms
            << ", module_load=" << result.module_load_ms
            << ", kernel_setup=" << result.kernel_setup_ms
            << ", membership_setup=" << result.membership_setup_ms
            << ", aot_cached_setup=" << result.aot_cached_setup_ms
            << ", alloc=" << result.alloc_ms
            << ", h2d=" << result.h2d_ms
            << ", table_h2d=" << result.table_h2d_ms
            << ", phase1/compute=" << result.slot_compute_avg_ms
            << ", phase2/gather=" << result.slot_gather_avg_ms
            << ", kernel_avg=" << result.kernel_avg_ms
            << ", kernel_min=" << result.kernel_min_ms
            << ", kernel_max=" << result.kernel_max_ms
            << ", d2h=" << result.d2h_ms
            << ", verify=" << result.verify_ms << "\n";
  std::cout << "Throughput: gpu=" << std::setprecision(3) << result.gpu_lookup_ns_per_key
            << " ns/key (" << result.gpu_lookup_gkeys_per_sec << " Gkeys/s)";
  if (result.lookup == lookup_mode::split ||
      result.lookup == lookup_mode::twophase_smem ||
      result.lookup == lookup_mode::twophase_smem_coalesced) {
    std::cout << " [phase1=" << result.slot_compute_ns_per_key
              << " ns/key, phase2=" << result.slot_gather_ns_per_key
              << " ns/key (" << gkeys_per_sec(result.slot_gather_avg_ms, result.probe_key_count)
              << " Gkeys/s)";
    if (result.lookup == lookup_mode::twophase_smem_coalesced) {
      std::cout << "; coalesced half-value partition gather, pair reduction excluded";
    }
    std::cout << "]";
  }
  if (result.cpu_enabled) {
    std::cout << ", cpu=" << result.cpu_lookup_ns_per_key << " ns/key ("
              << gkeys_per_sec(result.cpu_lookup_avg_ms, result.probe_key_count) << " Gkeys/s)";
  }
  std::cout << "\n";
  if (result.slot_reuse_analyzed) {
    std::cout << "Slot reuse: warp unique avg=" << result.warp_unique_requests_avg
              << ", warp duplicate ratio=" << result.warp_duplicate_ratio
              << ", block unique avg=" << result.block_unique_requests_avg
              << ", block duplicate ratio=" << result.block_duplicate_ratio << "\n";
  }
  if (result.index_span != 0) {
    double const load_factor =
      static_cast<double>(result.key_count) / static_cast<double>(result.index_span);
    std::cout << "Index range: min=" << result.index_min
              << ", max=" << result.index_max
              << ", span=" << result.index_span
              << ", load-factor=" << std::setprecision(6) << load_factor << "\n";
  }
}

std::string require_arg_value(int argc, char** argv, int* index, char const* flag)
{
  if (*index + 1 >= argc) {
    throw std::runtime_error(std::string("Missing value for ") + flag);
  }
  std::string value = argv[*index + 1];
  if (value.empty() || value == "-h" || value.rfind("--", 0) == 0) {
    throw std::runtime_error(std::string("Missing value for ") + flag);
  }
  *index += 1;
  return value;
}

int parse_i32_arg(std::string const& text, char const* flag)
{
  if (text.empty()) {
    throw std::runtime_error(std::string("Invalid integer value for ") + flag + ": " + text);
  }
  int val = 0;
  auto const [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), val, 10);
  if (ec != std::errc{} || ptr != text.data() + text.size()) {
    throw std::runtime_error(std::string("Invalid integer value for ") + flag + ": " + text);
  }
  return val;
}

std::uint64_t parse_u64_arg(std::string const& text, char const* flag)
{
  if (text.empty()) {
    throw std::runtime_error(std::string("Invalid unsigned integer value for ") + flag + ": " + text);
  }
  std::uint64_t val = 0;
  auto const [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), val, 10);
  if (ec != std::errc{} || ptr != text.data() + text.size()) {
    throw std::runtime_error(std::string("Invalid unsigned integer value for ") + flag + ": " + text);
  }
  return val;
}

options parse_args(int argc, char** argv)
{
  options opts;
  bool chm_options_specified = false;
  bool compile_mode_specified = false;

  for (int index = 1; index < argc; ++index) {
    std::string arg = argv[index];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    }
    if (arg == "--hash") {
      chm_options_specified = true;
      opts.hash_name = require_arg_value(argc, argv, &index, "--hash");
      continue;
    }
    if (arg == "--compact-pilot") {
      opts.compact_pilot = true;
      continue;
    }
    if (arg == "--cuda-pilot") {
      opts.cuda_pilot = true;
      opts.compact_pilot = true;
      continue;
    }
    if (arg == "--cuda-attempts-before-resize") {
      opts.attempts_before_resize = parse_i32_arg(
        require_arg_value(argc, argv, &index, arg.c_str()), arg.c_str());
      if (opts.attempts_before_resize <= 0) {
        throw std::runtime_error("--cuda-attempts-before-resize must be > 0");
      }
      continue;
    }
    if (arg == "--cuda-solve") {
      opts.cuda_solve = true;
      continue;
    }
    if (arg == "--fastrange") {
      opts.fastrange = true;
      continue;
    }
    if (arg == "--bipartite") {
      opts.bipartite = true;
      continue;
    }
    if (arg == "--rng-seed") {
      chm_options_specified = true;
      opts.rng_seed = parse_u64_arg(
        require_arg_value(argc, argv, &index, "--rng-seed"), "--rng-seed");
      continue;
    }
    if (arg == "--build-threads") {
      chm_options_specified = true;
      opts.build_threads = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--build-threads"), "--build-threads");
      continue;
    }
    if (arg == "--no-table-resize") {
      opts.no_table_resize = true;
      continue;
    }
    if (arg == "--initial-resizes") {
      chm_options_specified = true;
      opts.initial_resizes = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--initial-resizes"), "--initial-resizes");
      continue;
    }
    if (arg == "--synthetic-keys") {
      opts.synthetic_keys = parse_u64_arg(
        require_arg_value(argc, argv, &index, "--synthetic-keys"), "--synthetic-keys");
      opts.has_synthetic_keys = true;
      continue;
    }
    if (arg == "--probe-count") {
      opts.probe_count = parse_u64_arg(
        require_arg_value(argc, argv, &index, "--probe-count"), "--probe-count");
      opts.has_probe_count = true;
      continue;
    }
    if (arg == "--items-per-thread") {
      opts.items_per_thread = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--items-per-thread"), "--items-per-thread");
      continue;
    }
    if (arg == "--threads") {
      opts.threads = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--threads"), "--threads");
      continue;
    }
    if (arg == "--iterations") {
      opts.iterations = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--iterations"), "--iterations");
      continue;
    }
    if (arg == "--warmup") {
      opts.warmup = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--warmup"), "--warmup");
      continue;
    }
    if (arg == "--compile-mode") {
      compile_mode_specified = true;
      opts.compile_mode_name = require_arg_value(argc, argv, &index, "--compile-mode");
      continue;
    }
    if (arg == "--lookup-mode") {
      opts.lookup_mode_name = require_arg_value(argc, argv, &index, "--lookup-mode");
      continue;
    }
    if (arg == "--table-load-mode") {
      opts.table_load_mode_name = require_arg_value(argc, argv, &index, "--table-load-mode");
      continue;
    }
    if (arg == "--l2-persist") {
      opts.l2_persist_name = require_arg_value(argc, argv, &index, "--l2-persist");
      continue;
    }
    if (arg == "--l2-flush-mb") {
      auto const mb = parse_u64_arg(
        require_arg_value(argc, argv, &index, "--l2-flush-mb"), "--l2-flush-mb");
      if (mb > static_cast<std::uint64_t>(
                 std::numeric_limits<std::size_t>::max() / (2ull * 1024ull * 1024ull))) {
        throw std::runtime_error("--l2-flush-mb overflows addressable byte count");
      }
      opts.l2_flush_mb = static_cast<std::size_t>(mb);
      continue;
    }
    if (arg == "--stream-io") {
      opts.stream_io = true;
      continue;
    }
    if (arg == "--cpu-backend") {
      opts.cpu_backend_name = require_arg_value(argc, argv, &index, "--cpu-backend");
      continue;
    }
    if (arg == "--cpu-vector-width") {
      opts.cpu_vector_width = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--cpu-vector-width"), "--cpu-vector-width");
      continue;
    }
    if (arg == "--cpu-strict-vector-width") {
      int const strict_val = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--cpu-strict-vector-width"),
        "--cpu-strict-vector-width");
      if (strict_val != 0 && strict_val != 1) {
        throw std::runtime_error("cpu-strict-vector-width must be 0 or 1");
      }
      opts.cpu_strict_vector_width = (strict_val != 0);
      continue;
    }
    if (arg == "--analyze-slot-reuse") {
      opts.analyze_slot_reuse = true;
      continue;
    }
    if (arg == "--analysis-only") {
      opts.analyze_slot_reuse = true;
      opts.analysis_only = true;
      continue;
    }
    if (arg == "--device") {
      opts.device_ordinal = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--device"), "--device");
      continue;
    }
    if (arg == "--keys-file") {
      opts.keys_file = require_arg_value(argc, argv, &index, "--keys-file");
      continue;
    }
    if (arg == "--probe-keys-file") {
      opts.probe_keys_file = require_arg_value(argc, argv, &index, "--probe-keys-file");
      continue;
    }
    if (arg == "--max-keys") {
      opts.max_keys = parse_u64_arg(
        require_arg_value(argc, argv, &index, "--max-keys"), "--max-keys");
      continue;
    }
    if (arg == "--max-probe-keys") {
      opts.max_probe_keys = parse_u64_arg(
        require_arg_value(argc, argv, &index, "--max-probe-keys"), "--max-probe-keys");
      continue;
    }
    if (arg == "--dump-fragment") {
      opts.dump_fragment = true;
      continue;
    }
    if (arg == "--cubin") {
      opts.cubin_path = require_arg_value(argc, argv, &index, "--cubin");
      continue;
    }
    if (arg == "--emit-only-sm") {
      opts.emit_only_sm = parse_i32_arg(
        require_arg_value(argc, argv, &index, "--emit-only-sm"), "--emit-only-sm");
      if (opts.emit_only_sm <= 0) { throw std::runtime_error("--emit-only-sm must be positive"); }
      continue;
    }
    if (arg == "--source-out") {
      opts.source_out_path = require_arg_value(argc, argv, &index, "--source-out");
      continue;
    }
    if (arg == "--csv") {
      opts.csv = true;
      continue;
    }
    if (arg == "--csv-header") {
      opts.csv = true;
      opts.csv_header = true;
      continue;
    }
    if (arg == "--embed-table-data") {
      opts.embed_table_data = true;
      continue;
    }
    if (arg == "--no-verify") {
      opts.verify = false;
      continue;
    }

    std::ostringstream message;
    message << "Unknown argument: " << arg;
    throw std::runtime_error(message.str());
  }

  if (!is_supported_hash_name(opts.hash_name)) {
    throw std::runtime_error("Unsupported hash: " + opts.hash_name);
  }
  if (opts.no_table_resize) {
    if (opts.compact_pilot || opts.initial_resizes != 0) {
      throw std::runtime_error("--no-table-resize requires CHM and zero initial resizes");
    }
#ifndef PH_ONLINE_JIT_CREATE_FLAG_NO_TABLE_RESIZE
    throw std::runtime_error("This PerfectHash SDK does not support --no-table-resize");
#endif
  }
  if (!opts.cuda_solve && opts.attempts_before_resize) {
    throw std::runtime_error("--cuda-attempts-before-resize requires --cuda-solve");
  }
  if (!compile_mode_specified) {
#ifdef PH_ONLINE_CUDA_ENABLE_NVRTC
    opts.compile_mode_name = "ptx";
#else
    opts.compile_mode_name = opts.cuda_pilot ? "aot" : "rawdog-ptx";
#endif
  }
  if (opts.cuda_pilot) {
#if !defined(PH_ONLINE_CUDA_ENABLE_NVRTC) && !defined(PH_ONLINE_CUDA_ENABLE_AOT)
    throw std::runtime_error("--cuda-pilot requires a build with NVRTC or AOT lookup");
#elif !defined(PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR)
    throw std::runtime_error("--cuda-pilot requires an SDK with the PerfectHashCuda device-key API");
#endif
    if (opts.cuda_solve || chm_options_specified) {
      throw std::runtime_error("--cuda-pilot has its own solver and does not accept "
                               "--cuda-solve, --hash, --build-threads, --rng-seed or --initial-resizes");
    }
    if (opts.embed_table_data || opts.cpu_backend_name != "none") {
      throw std::runtime_error("--cuda-pilot keeps the table on device and requires detached "
                               "data and --cpu-backend none");
    }
    if (!opts.table_load_mode_name.empty() && opts.table_load_mode_name != "readonly") {
      throw std::runtime_error("--cuda-pilot requires --table-load-mode readonly");
    }
    opts.table_load_mode_name = "readonly";
  }
  if (opts.cuda_solve && opts.compact_pilot) {
    throw std::runtime_error("--cuda-solve cannot be combined with --compact-pilot");
  }
  auto const mode = parse_compile_mode(opts.compile_mode_name);
  bool const rawdog = mode == compile_mode::rawdog_ptx || reusable_kernel(mode);
#ifndef PH_ONLINE_CUDA_HAS_REUSABLE_PTX
  if (reusable_kernel(mode)) {
    throw std::runtime_error("This SDK does not support parameterized PTX kernels");
  }
#endif
  if (mode == compile_mode::rawdog_cubin) {
    if (opts.cubin_path.empty() || !opts.source_out_path.empty() ||
        opts.dump_fragment || opts.analysis_only) {
      throw std::runtime_error("rawdog-cubin requires --cubin and excludes --source-out, "
                               "--dump-fragment and --analysis-only");
    }
  } else if (!opts.cubin_path.empty()) {
    throw std::runtime_error("--cubin requires --compile-mode rawdog-cubin");
  }
  if (opts.emit_only_sm &&
      (mode != compile_mode::rawdog_ptx_reusable || opts.source_out_path.empty() ||
       opts.cuda_solve || opts.analyze_slot_reuse || opts.csv || opts.cpu_backend_name != "none")) {
    throw std::runtime_error("--emit-only-sm requires rawdog-ptx-reusable, --source-out, "
                             "a CPU solver and no analysis, CPU benchmark or CSV options");
  }
  if (opts.emit_only_sm && opts.compact_pilot) {
    auto const gpu = std::getenv("PERFECT_HASH_PILOT_CUDA");
    if (gpu && std::strcmp(gpu, "1") == 0) {
      throw std::runtime_error("Set PERFECT_HASH_PILOT_CUDA=0 for offline CompactPilot emission");
    }
  }
  if (opts.table_load_mode_name.empty()) {
    opts.table_load_mode_name = (opts.compile_mode_name == "aot" || rawdog) ? "readonly" : "generic";
  }
  if (rawdog) {
#ifndef PH_ONLINE_CUDA_HAS_RAWDOG_PTX
    throw std::runtime_error("--compile-mode rawdog-ptx requires an SDK with PhOnlineJitGetCudaPtxEx");
#else
    if (opts.cuda_pilot || opts.embed_table_data || opts.table_load_mode_name != "readonly") {
      throw std::runtime_error("RawDog CUDA lookup requires a host table with detached data "
                               "and --table-load-mode readonly");
    }
    if (opts.lookup_mode_name != "direct" && opts.lookup_mode_name != "smem") {
      throw std::runtime_error("RawDog CUDA lookup supports --lookup-mode direct or smem");
    }
    if (opts.items_per_thread != 1 && opts.items_per_thread != 2 &&
        opts.items_per_thread != 4 && opts.items_per_thread != 8) {
      throw std::runtime_error("RawDog CUDA lookup requires --items-per-thread 1, 2, 4 or 8");
    }
#endif
  } else if (opts.compile_mode_name == "aot") {
#ifndef PH_ONLINE_CUDA_ENABLE_AOT
    throw std::runtime_error("Rebuild with -DPH_ONLINE_CUDA_ENABLE_AOT=ON for --compile-mode aot");
#else
    if (opts.lookup_mode_name != "direct" && opts.lookup_mode_name != "smem") {
      throw std::runtime_error("--compile-mode aot supports --lookup-mode direct or smem");
    }
    if (opts.embed_table_data || opts.dump_fragment || !opts.source_out_path.empty()) {
      throw std::runtime_error("--compile-mode aot uses detached data and generates no CUDA source");
    }
    if (opts.items_per_thread != 4 || opts.table_load_mode_name != "readonly") {
      throw std::runtime_error("--compile-mode aot requires --items-per-thread 4 and --table-load-mode readonly");
    }
#endif
  } else if (opts.compile_mode_name != "ptx" && opts.compile_mode_name != "lto") {
    throw std::runtime_error("Unsupported compile mode: " + opts.compile_mode_name);
#ifndef PH_ONLINE_CUDA_ENABLE_NVRTC
  } else {
    throw std::runtime_error("Rebuild with -DPH_ONLINE_CUDA_ENABLE_NVRTC=ON for ptx or lto");
#endif
  }
  if (!is_supported_lookup_mode_name(opts.lookup_mode_name)) {
    throw std::runtime_error("Unsupported lookup mode: " + opts.lookup_mode_name);
  }
  if (opts.table_load_mode_name != "generic" &&
      opts.table_load_mode_name != "readonly") {
    throw std::runtime_error("Unsupported table-load mode: " + opts.table_load_mode_name);
  }
  if (!is_supported_l2_persist_name(opts.l2_persist_name)) {
    throw std::runtime_error("Unsupported l2-persist mode: " + opts.l2_persist_name);
  }
  if (!is_supported_backend_name(opts.cpu_backend_name)) {
    throw std::runtime_error("Unsupported CPU backend: " + opts.cpu_backend_name);
  }
  if (opts.has_synthetic_keys && opts.synthetic_keys == 0) {
    throw std::runtime_error("synthetic-keys must be > 0");
  }
  if (opts.has_probe_count && opts.probe_count == 0) {
    throw std::runtime_error("probe-count must be > 0");
  }
  if (opts.compact_pilot &&
      opts.lookup_mode_name != "direct" &&
      opts.lookup_mode_name != "smem") {
    throw std::runtime_error(
      "--compact-pilot supports --lookup-mode direct or smem; other modes apply to two-slot CHM01 tables");
  }
  const std::uint64_t max_synth_keys =
    opts.compact_pilot ? kMaxPilotBuildKeys : kMaxChm01BuildKeys;
  if (opts.has_synthetic_keys &&
      (opts.synthetic_keys > max_synth_keys || opts.synthetic_keys > kMaxAddressableKeys)) {
    throw std::runtime_error(opts.compact_pilot
      ? "synthetic-keys exceeds PerfectHash PilotMphf maximum key count (2^32 - 1)"
      : "synthetic-keys exceeds PerfectHash CHM01 maximum key count (2,000,000,000)");
  }
  if ((opts.lookup_mode_name == "twophase-smem" ||
       opts.lookup_mode_name == "twophase-smem-coalesced") &&
      opts.has_probe_count &&
      opts.probe_count > kMaxTwophaseProbeKeys) {
    throw std::runtime_error("twophase-smem supports up to 2^31 - 1 probe keys per batch");
  }
  if (opts.has_probe_count && opts.probe_count > kMaxAddressableKeys) {
    throw std::runtime_error("probe-count exceeds addressable key capacity");
  }
  if (!opts.keys_file.empty() && opts.has_synthetic_keys) {
    throw std::runtime_error("Specify either --keys-file or --synthetic-keys, not both");
  }
  if (!opts.probe_keys_file.empty() && opts.has_probe_count) {
    throw std::runtime_error("Specify either --probe-keys-file or --probe-count, not both");
  }
  if (opts.compact_pilot && (opts.fastrange || opts.bipartite)) {
    throw std::runtime_error("--compact-pilot cannot be combined with --fastrange or --bipartite");
  }
  if (opts.compact_pilot && opts.analyze_slot_reuse) {
    throw std::runtime_error("--analyze-slot-reuse applies only to two-slot CHM01 tables");
  }
  if (opts.cpu_vector_width != 1 && opts.cpu_vector_width != 2 &&
      opts.cpu_vector_width != 4 && opts.cpu_vector_width != 8 &&
      opts.cpu_vector_width != 16) {
    throw std::runtime_error("cpu-vector-width must be one of 1,2,4,8,16");
  }
  if (opts.device_ordinal < 0) {
    throw std::runtime_error("device must be >= 0");
  }
  if (opts.items_per_thread <= 0) {
    throw std::runtime_error("items-per-thread must be > 0");
  }
  if (opts.threads <= 0) {
    throw std::runtime_error("threads must be > 0");
  }
  if (opts.iterations <= 0) {
    throw std::runtime_error("iterations must be > 0");
  }
  if (opts.warmup < 0) {
    throw std::runtime_error("warmup must be >= 0");
  }
  if (opts.build_threads < 0) {
    throw std::runtime_error("build-threads must be >= 0");
  }
  if (opts.initial_resizes < 0) {
    throw std::runtime_error("initial-resizes must be >= 0");
  }

  return opts;
}

std::string describe_table_variant(options const& opts, benchmark_result const& result)
{
  if (opts.cuda_pilot) { return "pilot-mphf-cuda"; }
  if (opts.compact_pilot) { return "pilot-mphf"; }
  std::string const algorithm = opts.cuda_solve ? "chm02" : "chm01";
  if (result.fastrange) { return algorithm + "-bipartite-fastrange"; }
  if (result.bipartite) { return algorithm + "-bipartite-and"; }
  return algorithm + "-and";
}

// Resolve the leaf separately when a symlink points at a missing file.
// A pipe or a runtime-only path may have no canonical name on this host.
std::filesystem::path source_path(std::filesystem::path path)
{
  namespace fs = std::filesystem;
  std::error_code error;
  path = fs::absolute(path);
  for (int depth = 0; !fs::exists(path, error) && fs::is_symlink(path, error); ++depth) {
    if (depth == 40) { throw std::runtime_error("Too many symlinks in source paths"); }
    path = path.parent_path() / fs::read_symlink(path);
  }
  auto const resolved = fs::weakly_canonical(path, error);
  return error ? path.lexically_normal() : resolved;
}

void prepare_source_file(std::FILE* file, options const& opts, benchmark_result const& result)
{
#if defined(_WIN32)
  auto const fd = _fileno(file);
  auto const handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
  if (GetFileType(handle) != FILE_TYPE_DISK) { return; }
  auto const output = disk_identity(handle);
#else
  auto const fd = fileno(file);
  struct stat status{};
  if (fstat(fd, &status)) { throw std::runtime_error("Cannot inspect --source-out"); }
  if (!S_ISREG(status.st_mode)) { return; }
  file_identity const output{static_cast<std::uint64_t>(status.st_dev),
                             static_cast<std::uint64_t>(status.st_ino)};
#endif
  if (result.build_file) { output.reject_alias(*result.build_file); }
  if (result.probe_file) { output.reject_alias(*result.probe_file); }
  // Also protect the files currently named by the command line. Only
  // offline membership allows a missing probe, never an inspection error.
  for (auto const* input : {&opts.keys_file, &opts.probe_keys_file}) {
    if (input->empty()) { continue; }
    bool const optional = opts.emit_only_sm && input == &opts.probe_keys_file;
#if defined(_WIN32)
    auto const raw = CreateFileW(std::filesystem::path(*input).c_str(), 0,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                 nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (raw == INVALID_HANDLE_VALUE) {
      auto const code = GetLastError();
      if (optional && (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND)) {
        continue;
      }
      throw std::runtime_error("Cannot inspect input for --source-out");
    }
    std::unique_ptr<void, decltype(&CloseHandle)> owner(raw, CloseHandle);
    auto const key = disk_identity(raw);
#else
    if (stat(input->c_str(), &status)) {
      if (optional && (errno == ENOENT || errno == ENOTDIR)) { continue; }
      throw std::runtime_error("Cannot inspect input for --source-out");
    }
    file_identity const key{static_cast<std::uint64_t>(status.st_dev),
                            static_cast<std::uint64_t>(status.st_ino)};
#endif
    output.reject_alias(key);
  }
#if defined(_WIN32)
  auto const error = _chsize_s(fd, 0);
#else
  auto const error = ftruncate(fd, 0);
#endif
  if (error) { throw std::runtime_error("Cannot truncate --source-out file"); }
}

void write_source(options const& opts, benchmark_result const& result, std::string_view source)
{
  if (opts.source_out_path.empty()) { return; }
  // Reserve names even for a probe file available only on the target.
  namespace fs = std::filesystem;
  fs::path const output(opts.source_out_path);
  auto const destination = source_path(output);
  for (auto const* input : {&opts.keys_file, &opts.probe_keys_file}) {
    if (input->empty()) { continue; }
    std::error_code error;
    auto const path = source_path(*input);
    bool same = path == destination;
#if defined(_WIN32)
    if (!fs::exists(path, error) && !fs::exists(destination, error)) {
      same = _wcsicmp(path.c_str(), destination.c_str()) == 0;
    }
#endif
    if (same || fs::equivalent(output, *input, error)) {
      throw std::runtime_error("--source-out must be separate from the key and probe files");
    }
  }

  // Append mode creates a missing file and preserves the contents of an
  // existing one until we have checked the actual open handle.
#if defined(_WIN32)
  auto const raw = _wfopen(output.c_str(), L"ab");
#else
  auto const raw = std::fopen(output.c_str(), "ab");
#endif
  if (!raw) {
    throw std::runtime_error("Failed to open --source-out file: " + opts.source_out_path);
  }
  auto close = [](std::FILE* file) { std::fclose(file); };
  std::unique_ptr<std::FILE, decltype(close)> out(raw, close);
  prepare_source_file(out.get(), opts, result);
  auto const written = std::fwrite(source.data(), 1, source.size(), out.get());
  if (std::fclose(out.release()) || written != source.size()) {
    throw std::runtime_error("Failed to write --source-out file: " + opts.source_out_path);
  }
}

#ifdef PH_ONLINE_CUDA_HAS_REUSABLE_PTX
// Match precompile.py. Use trusted packages only. CRC-32 detects accidental
// corruption, and the exact PTX comparison guards the descriptor and kernel ABI.
std::vector<char> read_cubin(std::string const& path, std::string_view expected_ptx)
{
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) { throw std::runtime_error("Cannot open --cubin file: " + path); }
  auto const size = file.tellg();
  file.seekg(0);
  unsigned char header[20];
  if (!file.read(reinterpret_cast<char*>(header), sizeof(header)) ||
      std::memcmp(header, "PHCUBIN1", 8) != 0) {
    throw std::runtime_error("Expected a cubin package from precompile.py");
  }
  auto u32 = [&](int offset) {
    return std::uint32_t(header[offset]) | (std::uint32_t(header[offset + 1]) << 8) |
           (std::uint32_t(header[offset + 2]) << 16) | (std::uint32_t(header[offset + 3]) << 24);
  };
  auto const source_size = u32(8);
  auto const cubin_size = u32(12);
  if (!source_size || source_size > 1024 * 1024 || cubin_size < 64 ||
      cubin_size > 16 * 1024 * 1024 ||
      size != std::streamoff(sizeof(header) + source_size + cubin_size)) {
    throw std::runtime_error("Invalid cubin package length");
  }

  std::string source(source_size, '\0');
  std::vector<char> cubin(cubin_size);
  if (!file.read(source.data(), source_size) || !file.read(cubin.data(), cubin_size) ||
      std::memcmp(cubin.data(), "\x7f" "ELF", 4) != 0) {
    throw std::runtime_error("Missing native cubin in package");
  }
  static constexpr auto table = [] {
    std::array<std::uint32_t, 256> entries{};
    for (std::uint32_t i = 0; i < entries.size(); ++i) {
      auto value = i;
      for (int bit = 0; bit < 8; ++bit) {
        value = (value >> 1) ^ ((value & 1) ? 0xedb88320u : 0u);
      }
      entries[i] = value;
    }
    return entries;
  }();
  std::uint32_t crc = 0xffffffffu;
  auto update = [&](std::string_view bytes) {
    for (unsigned char c : bytes) { crc = table[(crc ^ c) & 255u] ^ (crc >> 8); }
  };
  update(source);
  update({cubin.data(), cubin.size()});
  if (~crc != u32(16)) { throw std::runtime_error("Corrupt cubin package"); }
  if (source != expected_ptx) {
    throw std::runtime_error("Cubin package does not match the current PTX, shape or device SM");
  }
  return cubin;
}
#endif

void load_module(void const* image, benchmark_result& result, module_handle& module)
{
  auto module_load_start = steady_clock::now();
  throw_if_bad(cuModuleLoadDataEx(&module.value, image, 0, nullptr, nullptr),
               "cuModuleLoadDataEx");
  auto module_load_stop = steady_clock::now();
  result.module_load_ms = elapsed_ms(module_load_start, module_load_stop);
}

#ifdef PH_ONLINE_CUDA_HAS_RAWDOG_PTX
using ptx_image = std::unique_ptr<char, decltype(&PhOnlineJitFreeCudaPtx)>;

ptx_image emit_rawdog_ptx(options const& opts, PH_ONLINE_JIT_TABLE* table, benchmark_result& result)
{
  PH_ONLINE_JIT_CUDA_PTX_OPTIONS ptx{};
  ptx.SizeOfStruct = sizeof(ptx);
  ptx.TargetSmMajor = result.major;
  ptx.TargetSmMinor = result.minor;
  ptx.ItemsPerThread = opts.items_per_thread;
#ifdef PH_ONLINE_CUDA_HAS_REUSABLE_PTX
  if (reusable_kernel(result.mode)) {
    ptx.Flags |= PH_ONLINE_JIT_CUDA_PTX_FLAG_PARAMETERIZED;
    if (result.lookup == lookup_mode::direct) { ptx.Flags |= PH_ONLINE_JIT_CUDA_PTX_FLAG_DIRECT_ONLY; }
  }
#endif
  if (opts.stream_io) { ptx.Flags |= PH_ONLINE_JIT_CUDA_PTX_FLAG_STREAM_IO; }
  if (!opts.probe_keys_file.empty()) { ptx.Flags |= PH_ONLINE_JIT_CUDA_PTX_FLAG_CHECK_MEMBERSHIP; }

  char* text = nullptr;
  auto const start = steady_clock::now();
  auto status = PhOnlineJitGetCudaPtxEx(table, &ptx, &text, &result.fragment_bytes);
  if (status == PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT && result.major >= 8 &&
      !opts.emit_only_sm && result.mode != compile_mode::rawdog_cubin) {
    // A newer device can support PTX even if this SDK predates its SM name.
    ptx.TargetSmMajor = 8;
    ptx.TargetSmMinor = 0;
    status = PhOnlineJitGetCudaPtxEx(table, &ptx, &text, &result.fragment_bytes);
  }
  throw_if_bad(status, "PhOnlineJitGetCudaPtxEx");
  result.emit_ms = elapsed_ms(start, steady_clock::now());
  ptx_image image(text, PhOnlineJitFreeCudaPtx);
  result.combined_bytes = result.fragment_bytes;
  result.image_bytes = result.fragment_bytes + 1; // PTX images include the terminating NUL.
  if (opts.dump_fragment) { std::cout << image.get() << "\n"; }
  write_source(opts, result, {image.get(), result.fragment_bytes});
  return image;
}
#endif

#ifdef PH_ONLINE_CUDA_ENABLE_NVRTC
void load_nvrtc_module(options const& opts,
                       PH_ONLINE_JIT_TABLE* table,
                       twophase_plan const& tp_plan,
                       benchmark_result& result,
                       module_handle& module)
{
  cuda_source_handle fragment;
  auto emit_start = steady_clock::now();
  std::string fragment_source;
  if (opts.cuda_pilot) {
    fragment_source = R"(
#include <PerfectHashCudaDeviceView.cuh>
namespace perfecthash::generated::online_jit_table {
using original_key_type = uint64_t;
using table_data_type = uint8_t;
}
)";
    result.fragment_bytes = fragment_source.size();
  } else {
    auto source_flags = PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_KERNELS;
    if (!opts.embed_table_data) {
      source_flags |= PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA;
    }
    throw_if_bad(PhOnlineJitGetCudaSourceEx(table,
                                            source_flags,
                                            &fragment.value,
                                            &result.fragment_bytes),
                 "PhOnlineJitGetCudaSourceEx");
  }
  auto emit_stop = steady_clock::now();
  result.emit_ms = elapsed_ms(emit_start, emit_stop);

  if (!opts.cuda_pilot) { fragment_source.assign(fragment.value, result.fragment_bytes); }
  if (opts.dump_fragment) { std::cout << fragment_source << "\n"; }

  auto compose_start = steady_clock::now();
  std::string combined_source =
    compose_translation_unit(fragment_source,
                             opts.items_per_thread,
                             opts.threads,
                             opts.embed_table_data,
                             !opts.probe_keys_file.empty(),
                             opts.compact_pilot,
                             opts.cuda_pilot,
                             opts.stream_io,
                             result.lookup,
                             result.table_load,
                             tp_plan);
  auto compose_stop = steady_clock::now();
  result.compose_ms = elapsed_ms(compose_start, compose_stop);
  result.combined_bytes = combined_source.size();

  write_source(opts, result, combined_source);

  std::string ptx;
  std::vector<char> cubin;
  if (result.mode == compile_mode::ptx) {
    auto compile_start = steady_clock::now();
    ptx = compile_to_ptx(combined_source, result.major, result.minor, opts.cuda_pilot);
    auto compile_stop = steady_clock::now();
    result.compile_ms = elapsed_ms(compile_start, compile_stop);
    result.image_bytes = ptx.size();
  } else {
    auto compile_start = steady_clock::now();
    auto ir = compile_to_ltoir(combined_source, result.major, result.minor, opts.cuda_pilot);
    auto compile_stop = steady_clock::now();
    result.compile_ms = elapsed_ms(compile_start, compile_stop);

    auto link_start = steady_clock::now();
    cubin = link_ltoir_to_cubin(ir, result.major, result.minor);
    auto link_stop = steady_clock::now();
    result.link_ms = elapsed_ms(link_start, link_stop);
    result.image_bytes = cubin.size();
  }

  void const* image = (result.mode == compile_mode::ptx)
    ? static_cast<void const*>(ptx.data())
    : static_cast<void const*>(cubin.data());
  load_module(image, result, module);
}
#endif

benchmark_result run_benchmark(options const& opts)
{
  benchmark_result result;
  auto const selected_hash = parse_hash_function(opts.hash_name);
  result.hash_name = opts.cuda_pilot ? "pilot-mphf" : opts.hash_name;
  result.mode = parse_compile_mode(opts.compile_mode_name);
  result.lookup = parse_lookup_mode(opts.lookup_mode_name);
  result.table_load = parse_table_load_mode(opts.table_load_mode_name);
  result.l2_persist_requested = parse_l2_persist_mode(opts.l2_persist_name);
  result.l2_flush_mb = opts.l2_flush_mb;
  result.stream_io = opts.stream_io;
  result.compact_pilot = opts.compact_pilot;
  result.fastrange = opts.fastrange;
  result.bipartite = opts.bipartite || opts.fastrange;
  result.device_ordinal = opts.device_ordinal;
  result.items_per_thread = opts.items_per_thread;
  result.threads = opts.threads;
  result.warmup = opts.warmup;
  result.iterations = opts.iterations;
  result.embedded_table_data = opts.embed_table_data;
  result.cpu_enabled = (opts.cpu_backend_name != "none");
  result.cpu_backend_requested = opts.cpu_backend_name;
  result.cpu_vector_requested = opts.cpu_vector_width;
  result.cpu_strict_vector_width = opts.cpu_strict_vector_width;
  if (result.cpu_enabled && opts.compact_pilot) {
    if (opts.cpu_backend_name != "auto") {
      throw std::runtime_error(
        "--compact-pilot CPU baseline only supports --cpu-backend auto (software-prefetched PilotMphf batch)");
    }
    if (opts.cpu_strict_vector_width && opts.cpu_vector_width != 1) {
      throw std::runtime_error(
        "--compact-pilot CPU baseline uses scalar software-prefetched batching (effective vector width 1)");
    }
  }
  if (result.cpu_enabled && !opts.compact_pilot &&
      opts.cpu_backend_name == "rawdog-jit" && opts.cpu_vector_width == 2) {
    throw std::runtime_error("cpu-backend=rawdog-jit does not support cpu-vector-width=2");
  }
  if (opts.embed_table_data && result.l2_persist_requested == l2_persist_mode::on) {
    throw std::runtime_error("--l2-persist on requires detached global table storage (omit --embed-table-data)");
  }
  bool const validate_membership = !opts.probe_keys_file.empty();

  if (result.lookup == lookup_mode::blocksort) {
    auto const total_requests =
      static_cast<std::size_t>(opts.threads) *
      static_cast<std::size_t>(opts.items_per_thread) * 2u;
    if (total_requests == 0 || (total_requests & (total_requests - 1u)) != 0) {
      throw std::runtime_error(
        "blocksort lookup mode requires threads * items_per_thread * 2 to be a power of two");
    }
  }

  const std::uint64_t max_build_keys =
    opts.compact_pilot ? kMaxPilotBuildKeys : kMaxChm01BuildKeys;
  char const* const max_build_keys_error = opts.compact_pilot
    ? "Build key count exceeds PerfectHash PilotMphf maximum (2^32 - 1)"
    : "Build key count exceeds PerfectHash CHM01 maximum (2,000,000,000)";
  const bool is_twophase_lookup =
    (result.lookup == lookup_mode::twophase_smem ||
     result.lookup == lookup_mode::twophase_smem_coalesced);
  const std::uint64_t max_probe_keys_limit =
    is_twophase_lookup ? kMaxTwophaseProbeKeys : kMaxAddressableKeys;
  char const* const max_probe_keys_error = is_twophase_lookup
    ? "twophase-smem supports up to 2^31 - 1 probe keys per batch"
    : "Probe key count exceeds addressable key capacity";

  std::vector<std::uint64_t> build_keys;
  if (opts.synthetic_keys != 0) {
    build_keys = make_synthetic_keys(opts.synthetic_keys, opts.compact_pilot);
    result.key_source =
      (opts.compact_pilot ? "synthetic-full64:" : "synthetic-bitrun64:") +
      std::to_string(opts.synthetic_keys);
  } else if (!opts.keys_file.empty()) {
    build_keys = load_keys_file(
      opts.keys_file, opts.max_keys, max_build_keys, max_build_keys_error, result.build_file);
    result.key_source = opts.keys_file;
  } else {
    build_keys = make_sample_keys();
    result.key_source = "built-in-sample";
  }

  if (build_keys.empty()) {
    throw std::runtime_error("No keys available to benchmark");
  }
  if (opts.synthetic_keys == 0) {
    auto sorted_build_keys = build_keys;
    std::sort(sorted_build_keys.begin(), sorted_build_keys.end());
    if (std::adjacent_find(sorted_build_keys.begin(), sorted_build_keys.end()) !=
        sorted_build_keys.end()) {
      throw std::runtime_error("Build keys must be unique for the PerfectHash benchmark");
    }
  }
  result.key_count = build_keys.size();
  result.key_bytes = build_keys.size() * sizeof(std::uint64_t);

  std::vector<std::uint64_t> probe_keys;
  if (opts.emit_only_sm) {
    // Offline emission needs the target and membership flag only. The
    // probe stream may exist exclusively on the machine running lookup.
    result.major = opts.emit_only_sm / 10;
    result.minor = opts.emit_only_sm % 10;
  } else if (!opts.probe_keys_file.empty()) {
    probe_keys = load_keys_file(opts.probe_keys_file,
                                opts.max_probe_keys,
                                max_probe_keys_limit,
                                max_probe_keys_error,
                                result.probe_file);
    result.probe_source = opts.probe_keys_file;
  } else if (opts.probe_count != 0) {
    if (opts.probe_count > max_probe_keys_limit) {
      throw std::runtime_error(max_probe_keys_error);
    }
    probe_keys = make_random_member_probes(build_keys, opts.probe_count);
    result.probe_source = "random-member-probes:" + std::to_string(opts.probe_count);
  } else {
    const std::size_t implicit_probe_count =
      (opts.max_probe_keys > 0 && build_keys.size() > opts.max_probe_keys)
        ? static_cast<std::size_t>(opts.max_probe_keys)
        : build_keys.size();
    if (static_cast<std::uint64_t>(implicit_probe_count) > max_probe_keys_limit) {
      throw std::runtime_error(max_probe_keys_error);
    }
    probe_keys.assign(build_keys.begin(),
                      build_keys.begin() + static_cast<std::ptrdiff_t>(implicit_probe_count));
    result.probe_source = result.key_source;
  }

  if (!opts.emit_only_sm && probe_keys.empty()) {
    throw std::runtime_error("No probe keys available to benchmark");
  }
  if (is_twophase_lookup && probe_keys.size() > static_cast<std::size_t>(kMaxTwophaseProbeKeys)) {
    throw std::runtime_error("twophase-smem supports up to 2^31 - 1 probe keys per batch");
  }

  result.probe_key_count = probe_keys.size();
  result.probe_key_bytes = probe_keys.size() * sizeof(std::uint64_t);
  // GPU solvers and lookup share the caller's primary context. Keep
  // driver and caller context initialization outside the build timer.
  CUdevice device{};
  if ((!opts.analysis_only && !opts.emit_only_sm) || opts.cuda_solve) {
    throw_if_bad(cuInit(0), "cuInit");
    throw_if_bad(cuDeviceGet(&device, opts.device_ordinal), "cuDeviceGet");
  }
  primary_context_handle primary_context;
  CUcontext cu_context{};
  std::size_t free_before_gpu = 0;
  std::size_t total_gpu_mem = 0;
  auto const activate = [&] {
    throw_if_bad(cuDevicePrimaryCtxRetain(&cu_context, device), "cuDevicePrimaryCtxRetain");
    primary_context.device = device;
    primary_context.retained = true;
    throw_if_bad(cuCtxSetCurrent(cu_context), "cuCtxSetCurrent");
    throw_if_bad(cuCtxSynchronize(), "cuCtxSynchronize(before meminfo)");
    throw_if_bad(cudaMemGetInfo(&free_before_gpu, &total_gpu_mem), "cudaMemGetInfo(before)");
  };
  if (opts.cuda_pilot) {
    activate();
  } else if (opts.cuda_solve) {
    // A legacy Chm02 SDK creates a private context, which cannot coexist
    // with a retained primary context in exclusive-process mode. Let the
    // solver own the first context in that mode, even with a newer SDK.
    int mode{};
    throw_if_bad(cuDeviceGetAttribute(&mode, CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, device),
                 "cuDeviceGetAttribute(COMPUTE_MODE)");
    if (mode != CU_COMPUTEMODE_EXCLUSIVE_PROCESS) { activate(); }
  }

  stream_handle stream;
#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
  cuda_table_handle device_table;
  PH_ONLINE_JIT_CUDA_DEVICE_TABLE snapshot{};
  perfecthash::cuda::static_mphf_ref<std::uint64_t> device_index{};
#endif
#if defined(PH_ONLINE_CUDA_ENABLE_AOT) || defined(PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR) || \
    defined(PH_ONLINE_CUDA_HAS_REUSABLE_PTX)
  PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR descriptor{};
#endif
  ph_context_handle context;
  ph_table_handle table;
  table_data_handle table_data;
  PH_ONLINE_JIT_TABLE_INFO cpu_table_info{};

  result.host_rss_before_build_bytes = current_rss_bytes();
#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
  if (opts.cuda_pilot) {
    device_table.load();
    throw_if_bad(cuStreamCreate(&stream.value, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    device_table.stream = stream.value;
    // The example reads host files. Time this one-off staging separately
    // so a caller with an existing device column can omit it.
    device_memory input;
    auto const input_start = steady_clock::now();
    throw_if_bad(cuMemAlloc(&input.value, result.key_bytes), "cuMemAlloc(build_keys)");
    throw_if_bad(cudaMemcpyAsync(reinterpret_cast<void*>(input.value), build_keys.data(),
                                 result.key_bytes, cudaMemcpyHostToDevice, stream.value),
                 "cudaMemcpyAsync(build_keys)");
    throw_if_bad(cuStreamSynchronize(stream.value), "cuStreamSynchronize(build_keys)");
    result.build_input_ms = elapsed_ms(input_start, steady_clock::now());

    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS build{};
    build.SizeOfStruct = sizeof(build);
    build.Stream = stream.value;
    if (validate_membership) { build.Flags |= PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS; }
    if (opts.verify) { build.Flags |= PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID; }
    auto const start = steady_clock::now();
    throw_if_bad(device_table.create(
                   reinterpret_cast<const std::uint64_t*>(input.value), result.key_count,
                   &build, &device_table.value),
                 "PhOnlineJitCreateTableFromDeviceKeys64Ex");
    throw_if_bad(cuStreamSynchronize(stream.value), "cuStreamSynchronize(build)");
    result.build_ms = elapsed_ms(start, steady_clock::now());

    auto const export_start = steady_clock::now();
    snapshot.SizeOfStruct = sizeof(snapshot);
    throw_if_bad(device_table.query(device_table.value, &snapshot),
                 "PhOnlineJitGetCudaDeviceTable");
    descriptor = snapshot.Descriptor;
    if (!decltype(device_index)::make(device_index, snapshot) ||
        device_index.Count != result.key_count ||
        (validate_membership && !snapshot.OrderedKeys) || (opts.verify && !snapshot.SlotToRowId)) {
      throw std::runtime_error("Invalid CUDA pilot table");
    }
    result.table_data_bytes = descriptor.TableDataSizeInBytes;
    result.table_data_elements = descriptor.Info.NumberOfTableElements;
    result.table_data_element_size = descriptor.Info.AssignedElementSizeInBytes;
    result.table_export_ms = elapsed_ms(export_start, steady_clock::now());
  } else
#endif
  {
    std::uint32_t create_flags = 0u;
    if (opts.compact_pilot) {
      create_flags |= PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT;
    }
    if (opts.fastrange) {
      create_flags |= PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE | PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE;
    } else if (opts.bipartite) {
      create_flags |= PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE;
    }

    auto build_start = steady_clock::now();
    throw_if_bad(PhOnlineJitOpen(&context.value), "PhOnlineJitOpen");
    if (opts.rng_seed) {
      throw_if_bad(PhOnlineJitSetDeterministicRngSeed(context.value, *opts.rng_seed, 1u),
                   "PhOnlineJitSetDeterministicRngSeed");
    }
    if (opts.cuda_solve) {
#ifdef PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE
      create_flags |= PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE;
      auto const workers = static_cast<std::uint32_t>(std::max(1, opts.build_threads));
#ifdef PH_ONLINE_JIT_CUDA_DEFAULT_ATTEMPTS_BEFORE_RESIZE
      constexpr auto default_attempts = PH_ONLINE_JIT_CUDA_DEFAULT_ATTEMPTS_BEFORE_RESIZE;
#else
      constexpr auto default_attempts = 128u; // Early Chm02 SDKs lack the public constant.
#endif
      result.attempts_before_resize = opts.attempts_before_resize
        ? static_cast<std::uint32_t>(opts.attempts_before_resize)
        : default_attempts;
      throw_if_bad(
          PhOnlineJitSetCudaSolveOptions(
              context.value, opts.device_ordinal, workers, result.attempts_before_resize),
          "PhOnlineJitSetCudaSolveOptions");
#else
      throw std::runtime_error("This PerfectHash SDK does not support --cuda-solve");
#endif
    } else {
      std::uint32_t const effective_build_threads =
        (opts.build_threads > 0)
          ? static_cast<std::uint32_t>(opts.build_threads)
          : std::min<std::uint32_t>(
              16u,
              std::max<std::uint32_t>(1u, std::thread::hardware_concurrency()));
      throw_if_bad(PhOnlineJitSetMaxConcurrency(context.value, effective_build_threads),
                   "PhOnlineJitSetMaxConcurrency");
    }
#ifdef PH_ONLINE_JIT_CREATE_FLAG_NO_TABLE_RESIZE
    if (opts.no_table_resize) {
      create_flags |= PH_ONLINE_JIT_CREATE_FLAG_NO_TABLE_RESIZE;
    }
#endif
    if (opts.initial_resizes > 0) {
      throw_if_bad(PhOnlineJitSetCreateSeeds(
                     context.value,
                     static_cast<std::uint32_t>(opts.initial_resizes),
                     nullptr,
                     0u),
                   "PhOnlineJitSetCreateSeeds");
    }
    throw_if_bad(PhOnlineJitCreateTable64Ex(context.value,
                                            selected_hash,
                                            build_keys.data(),
                                            static_cast<std::uint64_t>(build_keys.size()),
                                            create_flags,
                                            &table.value),
                 "PhOnlineJitCreateTable64Ex");
    throw_if_bad(PhOnlineJitGetTableInfo(table.value, &cpu_table_info),
                 "PhOnlineJitGetTableInfo");
    auto build_stop = steady_clock::now();
    result.build_ms = elapsed_ms(build_start, build_stop);
  }
#ifdef PH_ONLINE_CUDA_HAS_REUSABLE_PTX
  if (opts.emit_only_sm) {
    emit_rawdog_ptx(opts, table.value, result);
    return result;
  }
#endif
  result.host_rss_after_build_bytes = current_rss_bytes();
  result.host_rss_delta_bytes =
    (result.host_rss_after_build_bytes >= result.host_rss_before_build_bytes)
      ? (result.host_rss_after_build_bytes - result.host_rss_before_build_bytes)
      : 0;
  result.host_peak_rss_bytes = peak_rss_bytes();

  // The solver can select a bipartite graph when projection introduces
  // zero. Report the graph that was built and analyze its actual vertices.
  std::uint32_t second_offset = 0;
#ifdef PH_ONLINE_JIT_CUDA_DOWNSIZE_WIDE
  if (!opts.cuda_pilot && !opts.compact_pilot) {
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR graph{};
    graph.SizeOfStruct = sizeof(graph);
    throw_if_bad(PhOnlineJitGetCudaTableDescriptor(table.value, &graph),
                 "PhOnlineJitGetCudaTableDescriptor");
    result.fastrange = (graph.Flags & PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE) != 0;
    result.bipartite = (graph.Flags & PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE) != 0;
    second_offset = graph.SecondOffset;
  }
#else
  if (result.bipartite) {
    second_offset = cpu_table_info.HashMask + (result.fastrange ? 0u : 1u);
  }
#endif
  result.table_variant = describe_table_variant(opts, result);

  if (opts.analyze_slot_reuse) {
    auto const table_hash = static_cast<PH_ONLINE_JIT_HASH_FUNCTION>(cpu_table_info.HashFunctionId);
    auto const warp_stats =
      analyze_slot_reuse_for_tile(probe_keys,
                                  table_hash,
                                  cpu_table_info,
                                  result.fastrange,
                                  second_offset,
                                  static_cast<std::size_t>(opts.threads),
                                  32u,
                                  static_cast<std::size_t>(opts.items_per_thread));
    auto const block_stats =
      analyze_slot_reuse_for_tile(probe_keys,
                                  table_hash,
                                  cpu_table_info,
                                  result.fastrange,
                                  second_offset,
                                  static_cast<std::size_t>(opts.threads),
                                  static_cast<std::size_t>(opts.threads),
                                  static_cast<std::size_t>(opts.items_per_thread));
    result.slot_reuse_analyzed = true;
    result.warp_unique_requests_avg = warp_stats.unique_requests_avg;
    result.warp_duplicate_ratio = warp_stats.duplicate_ratio;
    result.block_unique_requests_avg = block_stats.unique_requests_avg;
    result.block_duplicate_ratio = block_stats.duplicate_ratio;
  }

  if (opts.analysis_only) {
    result.cpu_enabled = false;
    return result;
  }

  std::vector<std::uint64_t> ordered_build_keys;
  if (!opts.cuda_pilot && (opts.verify || validate_membership)) {
    auto const start = steady_clock::now();
    ordered_build_keys = make_ordered_build_keys(table.value, build_keys);
    if (validate_membership) {
      result.membership_setup_ms = elapsed_ms(start, steady_clock::now());
    }
  }

  std::vector<std::uint32_t> cached_cpu_indexes;
  if (result.cpu_enabled) {
    if (opts.compact_pilot) {
      result.cpu_compile_hr = 0;
      result.cpu_compile_ms = 0.0;
      result.cpu_jit_enabled = true;
      result.cpu_backend_effective = "pilot-prefetch";
      result.cpu_vector_effective = 1;
      result.cpu_key_mode = "full64-prefetch";
      auto const cpu_stats =
        benchmark_cpu_lookup64(table.value,
                               probe_keys,
                               true,
                               validate_membership,
                               ordered_build_keys,
                               opts.warmup,
                               opts.iterations,
                               &cached_cpu_indexes);
      result.cpu_lookup_avg_ms = cpu_stats.avg;
      result.cpu_lookup_min_ms = cpu_stats.min;
      result.cpu_lookup_max_ms = cpu_stats.max;
      result.cpu_lookup_ns_per_key = ns_per_key(result.cpu_lookup_avg_ms, result.probe_key_count);
    } else {
      if (cpu_table_info.KeySizeInBytes > 4) {
        throw std::runtime_error(
          "CPU CHM01 bulk-index benchmark requires a table downsized to 32-bit keys");
      }
      if (cpu_table_info.OriginalKeySizeInBytes > 4 && cpu_table_info.DownsizeBitmap == 0) {
        throw std::runtime_error(
          "CPU bulk-index benchmark requires a lossless 64-to-32 downsizing transform");
      }

      preload_llvm_runtime_library(opts.cpu_backend_name);

      PH_ONLINE_JIT_BACKEND effective_backend = PhOnlineJitBackendAuto;
      std::uint32_t effective_vector_width = 0;
      std::uint32_t compile_flags =
        opts.cpu_strict_vector_width ? PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH : 0;

      auto cpu_compile_start = steady_clock::now();
      result.cpu_compile_hr = PhOnlineJitCompileTableEx(context.value,
                                                        table.value,
                                                        parse_backend(opts.cpu_backend_name),
                                                        static_cast<std::uint32_t>(opts.cpu_vector_width),
                                                        PhOnlineJitMaxIsaAuto,
                                                        compile_flags,
                                                        &effective_backend,
                                                        &effective_vector_width);
      auto cpu_compile_stop = steady_clock::now();
      result.cpu_compile_ms = elapsed_ms(cpu_compile_start, cpu_compile_stop);
      throw_if_bad(result.cpu_compile_hr, "PhOnlineJitCompileTableEx");

      result.cpu_jit_enabled = true;
      result.cpu_backend_effective = backend_to_string(effective_backend);
      result.cpu_vector_effective = static_cast<int>(effective_vector_width == 0 ? 1 : effective_vector_width);
      result.cpu_key_mode = "batch64-downsized32";

      auto const cpu_stats =
        benchmark_cpu_lookup64(table.value,
                               probe_keys,
                               false,
                               validate_membership,
                               ordered_build_keys,
                               opts.warmup,
                               opts.iterations,
                               &cached_cpu_indexes);
      result.cpu_lookup_avg_ms = cpu_stats.avg;
      result.cpu_lookup_min_ms = cpu_stats.min;
      result.cpu_lookup_max_ms = cpu_stats.max;
      result.cpu_lookup_ns_per_key = ns_per_key(result.cpu_lookup_avg_ms, result.probe_key_count);
    }
  }

  if (!opts.cuda_pilot && !opts.embed_table_data) {
    auto table_export_start = steady_clock::now();
#if defined(PH_ONLINE_CUDA_ENABLE_AOT) || defined(PH_ONLINE_CUDA_HAS_REUSABLE_PTX)
    if (result.mode == compile_mode::aot || reusable_kernel(result.mode)) {
      descriptor.SizeOfStruct = sizeof(descriptor);
      throw_if_bad(PhOnlineJitGetCudaTableDescriptor(table.value, &descriptor),
                   "PhOnlineJitGetCudaTableDescriptor");
    }
#endif
    throw_if_bad(PhOnlineJitGetCudaTableData(table.value,
                                             &table_data.value,
                                             &result.table_data_bytes,
                                             &result.table_data_element_size,
                                             &result.table_data_elements),
                 "PhOnlineJitGetCudaTableData");
    auto table_export_stop = steady_clock::now();
    result.table_export_ms = elapsed_ms(table_export_start, table_export_stop);
  } else if (opts.embed_table_data) {
    result.table_data_bytes =
      static_cast<std::size_t>(cpu_table_info.NumberOfTableElements) *
      static_cast<std::size_t>(cpu_table_info.AssignedElementSizeInBytes);
    result.table_data_elements = static_cast<std::size_t>(cpu_table_info.NumberOfTableElements);
    result.table_data_element_size = cpu_table_info.AssignedElementSizeInBytes;
  }

  char device_name[128] = {};
  throw_if_bad(cuDeviceGetName(device_name, static_cast<int>(sizeof(device_name)), device),
               "cuDeviceGetName");
  result.device_name = device_name;
  throw_if_bad(cuDeviceGetAttribute(&result.major,
                                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                    device),
               "cuDeviceGetAttribute(major)");
  throw_if_bad(cuDeviceGetAttribute(&result.minor,
                                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                    device),
               "cuDeviceGetAttribute(minor)");

  int max_smem_default = 0;
  int max_smem_optin = 0;
  int num_sms = 1;
  int l2_cache_size = 0;
  int l2_persist_max = 0;
  int l2_window_max = 0;
  throw_if_bad(cuDeviceGetAttribute(&max_smem_default,
                                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                                    device),
               "cuDeviceGetAttribute(max_smem_default)");
  throw_if_bad(cuDeviceGetAttribute(&max_smem_optin,
                                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                                    device),
               "cuDeviceGetAttribute(max_smem_optin)");
  throw_if_bad(cuDeviceGetAttribute(&num_sms,
                                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                    device),
               "cuDeviceGetAttribute(multiprocessor_count)");
  throw_if_bad(cuDeviceGetAttribute(&l2_cache_size,
                                    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                                    device),
               "cuDeviceGetAttribute(l2_cache_size)");
  cuDeviceGetAttribute(&l2_persist_max,
                       CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                       device);
  cuDeviceGetAttribute(&l2_window_max,
                       CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
                       device);
  result.l2_cache_bytes = l2_cache_size > 0 ? static_cast<std::size_t>(l2_cache_size) : 0u;
  result.l2_persist_max_bytes = l2_persist_max > 0 ? static_cast<std::size_t>(l2_persist_max) : 0u;
  const std::size_t max_access_window_bytes =
    l2_window_max > 0 ? static_cast<std::size_t>(l2_window_max) : 0u;
  const std::size_t effective_max_smem =
    static_cast<std::size_t>(std::max(max_smem_default, max_smem_optin));

  if (result.lookup == lookup_mode::warpcache && result.major < 7) {
    throw std::runtime_error("lookup-mode=warpcache requires compute capability 7.0 or newer");
  }
  if (result.lookup == lookup_mode::blocksort) {
    auto const shared_bytes =
      static_cast<std::size_t>(opts.threads) *
      static_cast<std::size_t>(opts.items_per_thread) * 2u *
      sizeof(std::uint32_t) * 4u;
    if (shared_bytes > static_cast<std::size_t>(max_smem_default)) {
      throw std::runtime_error(
        "blocksort lookup mode exceeds the device shared-memory-per-block limit");
    }
  }
  if (result.lookup == lookup_mode::smem) {
    const std::size_t required_smem = (result.table_data_bytes + 7u) & ~std::size_t{7u};
    if (required_smem > effective_max_smem) {
      std::ostringstream msg;
      msg << "lookup-mode=smem requires " << format_bytes(required_smem)
          << " dynamic shared memory, exceeding device opt-in limit "
          << format_bytes(effective_max_smem)
          << " (use --lookup-mode direct)";
      throw std::runtime_error(msg.str());
    }
    result.dynamic_smem_bytes = required_smem;
  }

  twophase_plan tp_plan{};
  if (result.lookup == lookup_mode::twophase_smem ||
      result.lookup == lookup_mode::twophase_smem_coalesced) {
    if (opts.compact_pilot) {
      throw std::runtime_error("twophase-smem applies to two-slot CHM01 tables");
    }
    tp_plan = make_twophase_plan(result.table_data_elements,
                                 result.table_data_element_size,
                                 effective_max_smem,
                                 num_sms);
    result.dynamic_smem_bytes = tp_plan.part_smem_bytes;
    result.twophase_partitions = tp_plan.num_parts;
  }

  if (!primary_context.retained) { activate(); }
  else { throw_if_bad(cuCtxSetCurrent(cu_context), "cuCtxSetCurrent(lookup)"); }

  module_handle module;
  bool const rawdog = result.mode == compile_mode::rawdog_ptx || reusable_kernel(result.mode);
#ifdef PH_ONLINE_CUDA_HAS_RAWDOG_PTX
  if (rawdog) {
    auto ptx = emit_rawdog_ptx(opts, table.value, result);
#ifdef PH_ONLINE_CUDA_HAS_REUSABLE_PTX
    if (result.mode == compile_mode::rawdog_cubin) {
      auto const start = steady_clock::now();
      auto const image = read_cubin(opts.cubin_path, {ptx.get(), result.fragment_bytes});
      result.compose_ms = elapsed_ms(start, steady_clock::now());
      result.image_bytes = image.size();
      load_module(image.data(), result, module);
    } else
#endif
    {
      load_module(ptx.get(), result, module);
    }
  }
#endif
#ifdef PH_ONLINE_CUDA_ENABLE_NVRTC
  if (result.mode == compile_mode::ptx || result.mode == compile_mode::lto) {
    load_nvrtc_module(opts, table.value, tp_plan, result, module);
  }
#endif

  CUfunction direct_function{};
  CUfunction smem_function{};
  CUfunction compute_slots_function{};
  CUfunction gather_function{};
  CUfunction warpcache_function{};
  CUfunction blocksort_function{};
  CUfunction tp_count_function{};
  CUfunction tp_scan_function{};
  CUfunction tp_scatter_function{};
  CUfunction tp_probe_smem_function{};
  CUfunction tp_finalize_function{};

  auto const setup_start = steady_clock::now();
  const std::size_t tile_items =
    static_cast<std::size_t>(opts.threads) * static_cast<std::size_t>(opts.items_per_thread);
  const std::size_t total_tiles = 1u + (probe_keys.size() - 1u) / tile_items;
  result.blocks = static_cast<int>(
    std::min<std::size_t>(total_tiles, static_cast<std::size_t>(std::numeric_limits<int>::max())));

#ifdef PH_ONLINE_CUDA_ENABLE_AOT
  perfecthash::cuda::PLAN plan{};
  auto const prepare_aot = [&]() {
    throw_if_bad(PrepareAot(plan, descriptor, probe_keys.size(),
                            result.lookup == lookup_mode::smem, opts.stream_io, opts.threads),
                 "PrepareAot");
    // Account for CUDA lazy loading before the first untimed warmup.
    cudaFuncAttributes attributes{};
    throw_if_bad(cudaFuncGetAttributes(&attributes, plan.Kernel),
                 "cudaFuncGetAttributes(AOT)");
    result.blocks = plan.Blocks;
    result.dynamic_smem_bytes = plan.SharedBytes;
  };
  if (result.mode == compile_mode::aot) {
    prepare_aot();
  } else
#endif
  if (result.lookup == lookup_mode::direct) {
    auto const name = rawdog ? "ph_index_kernel" : "probe_kernel";
    throw_if_bad(cuModuleGetFunction(&direct_function, module.value, name),
                 "cuModuleGetFunction(direct)");
  } else if (result.lookup == lookup_mode::smem) {
    auto const name = rawdog ? "ph_index_smem_kernel" : "smem_probe_kernel";
    throw_if_bad(cuModuleGetFunction(&smem_function, module.value, name),
                 "cuModuleGetFunction(smem)");
    if (result.dynamic_smem_bytes > static_cast<std::size_t>(max_smem_default)) {
      throw_if_bad(cuFuncSetAttribute(smem_function,
                                      CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      static_cast<int>(result.dynamic_smem_bytes)),
                   "cuFuncSetAttribute(smem)");
    }
    int max_blocks_per_sm = 1;
    if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,
                                                    smem_function,
                                                    opts.threads,
                                                    result.dynamic_smem_bytes) == CUDA_SUCCESS &&
        max_blocks_per_sm > 0) {
      const std::size_t persistent_wave =
        static_cast<std::size_t>(num_sms) * static_cast<std::size_t>(max_blocks_per_sm);
      result.blocks = static_cast<int>(std::max<std::size_t>(
        1u, std::min<std::size_t>(total_tiles, persistent_wave)));
    }
  } else if (result.lookup == lookup_mode::twophase_smem ||
             result.lookup == lookup_mode::twophase_smem_coalesced) {
    throw_if_bad(cuModuleGetFunction(&tp_count_function, module.value, "twophase_count_kernel"),
                 "cuModuleGetFunction(twophase_count_kernel)");
    throw_if_bad(cuModuleGetFunction(&tp_scan_function, module.value, "twophase_scan_kernel"),
                 "cuModuleGetFunction(twophase_scan_kernel)");
    throw_if_bad(cuModuleGetFunction(&tp_scatter_function, module.value, "twophase_scatter_kernel"),
                 "cuModuleGetFunction(twophase_scatter_kernel)");
    throw_if_bad(cuModuleGetFunction(&tp_probe_smem_function, module.value, "twophase_probe_smem_kernel"),
                 "cuModuleGetFunction(twophase_probe_smem_kernel)");
    throw_if_bad(cuModuleGetFunction(&tp_finalize_function, module.value, "twophase_finalize_kernel"),
                 "cuModuleGetFunction(twophase_finalize_kernel)");
    if (result.dynamic_smem_bytes > static_cast<std::size_t>(max_smem_default)) {
      throw_if_bad(cuFuncSetAttribute(tp_probe_smem_function,
                                      CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      static_cast<int>(result.dynamic_smem_bytes)),
                   "cuFuncSetAttribute(twophase_probe_smem_kernel)");
    }
  } else if (result.lookup == lookup_mode::split) {
    throw_if_bad(cuModuleGetFunction(&compute_slots_function, module.value, "compute_slots_kernel"),
                 "cuModuleGetFunction(compute_slots_kernel)");
    throw_if_bad(cuModuleGetFunction(&gather_function, module.value, "gather_kernel"),
                 "cuModuleGetFunction(gather_kernel)");
  } else if (result.lookup == lookup_mode::warpcache) {
    throw_if_bad(cuModuleGetFunction(&warpcache_function, module.value, "warpcache_probe_kernel"),
                 "cuModuleGetFunction(warpcache_probe_kernel)");
  } else {
    throw_if_bad(cuModuleGetFunction(&blocksort_function, module.value, "blocksort_probe_kernel"),
                 "cuModuleGetFunction(blocksort_probe_kernel)");
  }

  if (result.mode == compile_mode::rawdog_cubin) {
    int sm = 0;
    auto const kernel = result.lookup == lookup_mode::direct ? direct_function : smem_function;
    throw_if_bad(cuFuncGetAttribute(&sm, CU_FUNC_ATTRIBUTE_BINARY_VERSION, kernel),
                 "cuFuncGetAttribute(binary_version)");
    if (sm != result.major * 10 + result.minor) {
      throw std::runtime_error("Precompiled kernel SM does not match the device");
    }
  }
  result.kernel_setup_ms = elapsed_ms(setup_start, steady_clock::now());
#ifdef PH_ONLINE_CUDA_ENABLE_AOT
  if (result.mode == compile_mode::aot) {
    // Later tables can reuse the same kernel in this CUDA context.
    auto const cached_start = steady_clock::now();
    prepare_aot();
    result.aot_cached_setup_ms = elapsed_ms(cached_start, steady_clock::now());
  }
#endif

  device_memory d_keys;
  device_memory ordered_storage;
  device_memory table_storage;
  CUdeviceptr d_ordered_build_keys = 0;
  CUdeviceptr d_table = 0;
  device_memory d_slot1;
  device_memory d_slot2;
  device_memory d_indexes;
  device_memory d_tp_part_counts;
  device_memory d_tp_part_offsets;
  device_memory d_tp_part_cursors;
  device_memory d_tp_binned_local_slot;
  device_memory d_tp_binned_orig_idx;
  device_memory d_tp_coalesced_vals;
  device_memory d_tp_invalid_flags;
  device_memory d_flush_src;
  device_memory d_flush_dst;

  const std::size_t flush_bytes = opts.l2_flush_mb * 1024ull * 1024ull;
  auto alloc_start = steady_clock::now();
  throw_if_bad(cuMemAlloc(&d_keys.value, result.probe_key_bytes), "cuMemAlloc(keys)");
#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
  if (opts.cuda_pilot) {
    d_table = reinterpret_cast<CUdeviceptr>(snapshot.TableData);
    d_ordered_build_keys = reinterpret_cast<CUdeviceptr>(snapshot.OrderedKeys);
  } else
#endif
  {
    if (validate_membership) {
      throw_if_bad(cuMemAlloc(&ordered_storage.value, result.key_bytes),
                   "cuMemAlloc(ordered_build_keys)");
      d_ordered_build_keys = ordered_storage.value;
    }
    if (!opts.embed_table_data) {
      throw_if_bad(cuMemAlloc(&table_storage.value, std::max<std::size_t>(result.table_data_bytes, 16u)),
                   "cuMemAlloc(table)");
      d_table = table_storage.value;
    }
  }
  if (result.lookup == lookup_mode::split) {
    throw_if_bad(cuMemAlloc(&d_slot1.value, probe_keys.size() * sizeof(std::uint32_t)),
                 "cuMemAlloc(slot1)");
    throw_if_bad(cuMemAlloc(&d_slot2.value, probe_keys.size() * sizeof(std::uint32_t)),
                 "cuMemAlloc(slot2)");
  }
  std::size_t tp_extra_bytes = 0u;
  if (result.lookup == lookup_mode::twophase_smem ||
      result.lookup == lookup_mode::twophase_smem_coalesced) {
    const std::size_t half_reqs = probe_keys.size() * 2u;
    throw_if_bad(cuMemAlloc(&d_tp_part_counts.value, tp_plan.num_parts * sizeof(std::uint32_t)),
                 "cuMemAlloc(tp_part_counts)");
    throw_if_bad(cuMemAlloc(&d_tp_part_offsets.value, (tp_plan.num_parts + 1u) * sizeof(std::uint32_t)),
                 "cuMemAlloc(tp_part_offsets)");
    throw_if_bad(cuMemAlloc(&d_tp_part_cursors.value, tp_plan.num_parts * sizeof(std::uint32_t)),
                 "cuMemAlloc(tp_part_cursors)");
    throw_if_bad(cuMemAlloc(&d_tp_binned_local_slot.value, half_reqs * sizeof(std::uint32_t)),
                 "cuMemAlloc(tp_binned_local_slot)");
    throw_if_bad(cuMemAlloc(&d_tp_binned_orig_idx.value, half_reqs * sizeof(std::uint32_t)),
                 "cuMemAlloc(tp_binned_orig_idx)");
    tp_extra_bytes += (3u * tp_plan.num_parts + 1u + 2u * half_reqs) * sizeof(std::uint32_t);
    if (result.lookup == lookup_mode::twophase_smem_coalesced) {
      throw_if_bad(cuMemAlloc(&d_tp_coalesced_vals.value, half_reqs * sizeof(std::uint32_t)),
                   "cuMemAlloc(tp_coalesced_vals)");
      tp_extra_bytes += half_reqs * sizeof(std::uint32_t);
    } else if (validate_membership) {
      throw_if_bad(cuMemAlloc(&d_tp_invalid_flags.value, probe_keys.size() * sizeof(std::uint32_t)),
                   "cuMemAlloc(tp_invalid_flags)");
      tp_extra_bytes += probe_keys.size() * sizeof(std::uint32_t);
    }
  }
  if (flush_bytes != 0) {
    throw_if_bad(cuMemAlloc(&d_flush_src.value, flush_bytes), "cuMemAlloc(flush_src)");
    throw_if_bad(cuMemAlloc(&d_flush_dst.value, flush_bytes), "cuMemAlloc(flush_dst)");
    throw_if_bad(cuMemsetD32(d_flush_src.value, 0xA5A5A5A5u, flush_bytes / sizeof(std::uint32_t)),
                 "cuMemsetD32(flush_src)");
  }
  throw_if_bad(cuMemAlloc(&d_indexes.value, probe_keys.size() * sizeof(std::uint32_t)),
               "cuMemAlloc(indexes)");
  auto alloc_stop = steady_clock::now();
  result.alloc_ms = elapsed_ms(alloc_start, alloc_stop);
  result.vram_explicit_bytes = result.probe_key_bytes +
                               (validate_membership ? result.key_bytes : 0) +
                               (opts.cuda_pilot && opts.verify ? result.key_count * sizeof(std::uint32_t) : 0) +
                               (!opts.embed_table_data ? result.table_data_bytes : 0) +
                               (probe_keys.size() * sizeof(std::uint32_t)) +
                               ((result.lookup == lookup_mode::split)
                                  ? (probe_keys.size() * sizeof(std::uint32_t) * 2u)
                                  : 0u) +
                               tp_extra_bytes +
                               (flush_bytes * 2u);

  auto h2d_start = steady_clock::now();
  // Pageable copies may return after staging. Finish each transfer before
  // charging the next one so probe upload doesn't inflate per-table setup.
  throw_if_bad(cuMemcpyHtoD(d_keys.value, probe_keys.data(), result.probe_key_bytes), "cuMemcpyHtoD");
  throw_if_bad(cuStreamSynchronize(nullptr), "cuStreamSynchronize(keys)");
  if (ordered_storage.value) {
    auto const start = steady_clock::now();
    throw_if_bad(cuMemcpyHtoD(d_ordered_build_keys,
                              ordered_build_keys.data(),
                              result.key_bytes),
                 "cuMemcpyHtoD(ordered_build_keys)");
    throw_if_bad(cuStreamSynchronize(nullptr), "cuStreamSynchronize(ordered_build_keys)");
    result.membership_setup_ms += elapsed_ms(start, steady_clock::now());
  }
  if (table_storage.value) {
    auto table_h2d_start = steady_clock::now();
    throw_if_bad(cuMemcpyHtoD(d_table,
                              table_data.value,
                              result.table_data_bytes),
                 "cuMemcpyHtoD(table)");
    throw_if_bad(cuStreamSynchronize(nullptr), "cuStreamSynchronize(table)");
    auto table_h2d_stop = steady_clock::now();
    result.table_h2d_ms = elapsed_ms(table_h2d_start, table_h2d_stop);
  }
  auto h2d_stop = steady_clock::now();
  result.h2d_ms = elapsed_ms(h2d_start, h2d_stop);

  if (!stream.value) {
    throw_if_bad(cuStreamCreate(&stream.value, CU_STREAM_DEFAULT), "cuStreamCreate");
  }

  if (result.l2_persist_requested != l2_persist_mode::off) {
    if (result.l2_persist_requested == l2_persist_mode::on &&
        (opts.embed_table_data || result.l2_persist_max_bytes == 0 ||
         max_access_window_bytes == 0 || result.table_data_bytes == 0)) {
      throw std::runtime_error(
        "--l2-persist on requested, but device persisting L2 or detached table window is unavailable");
    }
    if (!opts.embed_table_data && result.l2_persist_max_bytes > 0 &&
        max_access_window_bytes > 0 && result.table_data_bytes > 0) {
      const std::size_t hw_cap = std::min(result.l2_persist_max_bytes, max_access_window_bytes);
      const std::size_t safe_auto_cap = std::min(hw_cap, (result.l2_cache_bytes * 3u) / 4u);
      const bool should_enable =
        (result.l2_persist_requested == l2_persist_mode::on) ||
        (result.l2_persist_requested == l2_persist_mode::auto_guard &&
         result.table_data_bytes <= safe_auto_cap);
      if (should_enable) {
        const std::size_t window_bytes = std::min(result.table_data_bytes, hw_cap);
        const std::size_t limit_bytes = std::min(window_bytes, result.l2_persist_max_bytes);
        std::size_t prev_persist_limit = 0u;
        cudaError_t const prev_err =
          cudaDeviceGetLimit(&prev_persist_limit, cudaLimitPersistingL2CacheSize);
        if (prev_err != cudaSuccess) {
          if (result.l2_persist_requested == l2_persist_mode::on) {
            throw std::runtime_error("cudaDeviceGetLimit(cudaLimitPersistingL2CacheSize) failed: " +
                                     std::string(cudaGetErrorString(prev_err)));
          }
        } else {
          cudaError_t const limit_err =
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit_bytes);
          if (limit_err != cudaSuccess) {
            if (result.l2_persist_requested == l2_persist_mode::on) {
              throw std::runtime_error("cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize) failed: " +
                                       std::string(cudaGetErrorString(limit_err)));
            }
          } else {
            stream.previous_persist_limit = prev_persist_limit;
            stream.persist_limit_modified = true;
            std::size_t effective_persist_limit = 0u;
            cudaError_t const eff_err =
              cudaDeviceGetLimit(&effective_persist_limit, cudaLimitPersistingL2CacheSize);
            if (eff_err != cudaSuccess || effective_persist_limit == 0u) {
              if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prev_persist_limit) ==
                  cudaSuccess) {
                stream.persist_limit_modified = false;
              }
              if (result.l2_persist_requested == l2_persist_mode::on) {
                throw std::runtime_error(
                  "--l2-persist on requested, but effective cudaLimitPersistingL2CacheSize is 0");
              }
            } else {
              const std::size_t effective_window_bytes =
                std::min(window_bytes, effective_persist_limit);
              CUstreamAttrValue attr{};
              attr.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(d_table);
              attr.accessPolicyWindow.num_bytes = effective_window_bytes;
              attr.accessPolicyWindow.hitRatio = 1.0f;
              attr.accessPolicyWindow.hitProp = CU_ACCESS_PROPERTY_PERSISTING;
              attr.accessPolicyWindow.missProp = CU_ACCESS_PROPERTY_STREAMING;
              CUresult const stream_err = cuStreamSetAttribute(
                stream.value, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr);
              if (stream_err == CUDA_SUCCESS) {
                stream.persist_configured = true;
                result.l2_persist_active = true;
                result.l2_persist_window_bytes = effective_window_bytes;
              } else {
                cudaCtxResetPersistingL2Cache();
                if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prev_persist_limit) ==
                    cudaSuccess) {
                  stream.persist_limit_modified = false;
                }
                if (result.l2_persist_requested == l2_persist_mode::on) {
                  throw_if_bad(stream_err, "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)");
                }
              }
            }
          }
        }
      }
    }
  }

  std::size_t count = probe_keys.size();
  std::size_t build_key_count = build_keys.size();
#ifdef PH_ONLINE_CUDA_ENABLE_AOT
  if (result.mode == compile_mode::aot) {
    auto launch = [&] {
      throw_if_bad(perfecthash::cuda::Launch(
                     plan,
                     reinterpret_cast<const void*>(d_table),
                     reinterpret_cast<const void*>(d_keys.value),
                     reinterpret_cast<std::uint32_t*>(d_indexes.value),
                     reinterpret_cast<const void*>(d_ordered_build_keys),
                     stream.value),
                   "Launch(AOT)");
    };
    auto const stats = summarize_timings(time_probes(
      launch, stream.value, opts.warmup, opts.iterations,
      d_flush_src.value, d_flush_dst.value, flush_bytes));
    result.kernel_avg_ms = stats.avg;
    result.kernel_min_ms = stats.min;
    result.kernel_max_ms = stats.max;
  } else
#endif
  if (result.lookup == lookup_mode::direct || result.lookup == lookup_mode::smem) {
    CUfunction fn = (result.lookup == lookup_mode::smem) ? smem_function : direct_function;
    unsigned int dyn_smem =
      (result.lookup == lookup_mode::smem)
        ? static_cast<unsigned int>(result.dynamic_smem_bytes)
        : 0u;
    void* embedded_params_no_check[] = {&d_keys.value, &d_indexes.value, &count};
    void* embedded_params_check[] = {
      &d_keys.value, &d_ordered_build_keys, &build_key_count, &d_indexes.value, &count};
    void* detached_params_no_check[] = {&d_keys.value, &d_table, &d_indexes.value, &count};
    void* detached_params_check[] = {
      &d_keys.value, &d_ordered_build_keys, &build_key_count, &d_table, &d_indexes.value, &count};
    auto params = opts.embed_table_data
      ? (validate_membership ? embedded_params_check : embedded_params_no_check)
      : (validate_membership ? detached_params_check : detached_params_no_check);
#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
    void* device_params[] = {
      &d_keys.value, &device_index, &d_ordered_build_keys, &d_indexes.value, &count};
    if (opts.cuda_pilot) { params = device_params; }
#endif
    std::uint64_t rawdog_count = count;
    void* rawdog_params[] = {
      &d_keys.value, &d_indexes.value, &rawdog_count, &d_table, &d_ordered_build_keys, nullptr};
#ifdef PH_ONLINE_CUDA_HAS_REUSABLE_PTX
    // The descriptor follows the optional ordered keys and is passed by value.
    if (reusable_kernel(result.mode)) { rawdog_params[validate_membership ? 5 : 4] = &descriptor; }
#endif
    if (rawdog) { params = rawdog_params; }
    auto kernel_timings = run_probe_iterations(
      fn,
      stream.value,
      params,
      result.blocks,
      opts.threads,
      dyn_smem,
      opts.warmup,
      opts.iterations,
      d_flush_src.value,
      d_flush_dst.value,
      flush_bytes);
    auto const stats = summarize_timings(kernel_timings);
    result.kernel_avg_ms = stats.avg;
    result.kernel_min_ms = stats.min;
    result.kernel_max_ms = stats.max;
  } else if (result.lookup == lookup_mode::twophase_smem ||
             result.lookup == lookup_mode::twophase_smem_coalesced) {
    const bool coalesced_out = (result.lookup == lookup_mode::twophase_smem_coalesced);
    const int phase1_blocks = static_cast<int>(std::max<std::size_t>(
      1u,
      std::min<std::size_t>((probe_keys.size() + static_cast<std::size_t>(opts.threads) - 1u) /
                              static_cast<std::size_t>(opts.threads),
                            static_cast<std::size_t>(num_sms * 8))));
    const int phase2_blocks = static_cast<int>(tp_plan.num_parts * tp_plan.ctas_per_part);
    result.blocks = phase2_blocks;

    std::uint32_t num_parts_arg = tp_plan.num_parts;
    CUdeviceptr invalid_ptr = d_tp_invalid_flags.value;
    CUdeviceptr phase2_out_ptr = coalesced_out ? d_tp_coalesced_vals.value : d_indexes.value;

    void* count_params[] = {&d_keys.value, &d_tp_part_counts.value, &count};
    void* scan_params[] = {
      &d_tp_part_counts.value, &d_tp_part_offsets.value, &d_tp_part_cursors.value, &num_parts_arg};
    void* scatter_params[] = {
      &d_keys.value, &d_tp_part_cursors.value, &d_tp_binned_local_slot.value,
      &d_tp_binned_orig_idx.value, &invalid_ptr, &count};
    void* probe_embedded_params[] = {
      &d_tp_part_offsets.value, &d_tp_binned_local_slot.value, &d_tp_binned_orig_idx.value, &phase2_out_ptr};
    void* probe_detached_params[] = {
      &d_table, &d_tp_part_offsets.value, &d_tp_binned_local_slot.value,
      &d_tp_binned_orig_idx.value, &phase2_out_ptr};
    void* finalize_no_check_params[] = {&d_keys.value, &invalid_ptr, &d_indexes.value, &count};
    void* finalize_check_params[] = {
      &d_keys.value, &invalid_ptr, &d_ordered_build_keys, &build_key_count, &d_indexes.value, &count};

    const bool need_finalize =
      !coalesced_out && (validate_membership || cpu_table_info.IndexMask != 0xFFFFFFFFu);

    auto const tp_stats = run_twophase_iterations(
      tp_count_function,
      count_params,
      tp_scan_function,
      scan_params,
      tp_scatter_function,
      scatter_params,
      tp_probe_smem_function,
      opts.embed_table_data ? probe_embedded_params : probe_detached_params,
      tp_finalize_function,
      validate_membership ? finalize_check_params : finalize_no_check_params,
      need_finalize,
      !coalesced_out,
      d_tp_part_counts.value,
      tp_plan.num_parts,
      d_indexes.value,
      invalid_ptr,
      probe_keys.size(),
      stream.value,
      phase1_blocks,
      phase2_blocks,
      opts.threads,
      static_cast<unsigned int>(tp_plan.part_smem_bytes),
      opts.warmup,
      opts.iterations,
      d_flush_src.value,
      d_flush_dst.value,
      flush_bytes);
    result.slot_compute_avg_ms = tp_stats.compute.avg;
    result.slot_gather_avg_ms = tp_stats.gather.avg;
    result.kernel_avg_ms = tp_stats.total.avg;
    result.kernel_min_ms = tp_stats.total.min;
    result.kernel_max_ms = tp_stats.total.max;
  } else if (result.lookup == lookup_mode::split) {
    void* compute_params[] = {&d_keys.value, &d_slot1.value, &d_slot2.value, &count};
    void* gather_embedded_params[] = {&d_slot1.value, &d_slot2.value, &d_indexes.value, &count};
    void* gather_detached_params[] = {
      &d_slot1.value, &d_slot2.value, &d_table, &d_indexes.value, &count};
    auto const split_stats = run_split_probe_iterations(
      compute_slots_function,
      compute_params,
      gather_function,
      opts.embed_table_data ? gather_embedded_params : gather_detached_params,
      stream.value,
      result.blocks,
      opts.threads,
      opts.warmup,
      opts.iterations,
      d_flush_src.value,
      d_flush_dst.value,
      flush_bytes);
    result.slot_compute_avg_ms = split_stats.compute.avg;
    result.slot_gather_avg_ms = split_stats.gather.avg;
    result.kernel_avg_ms = split_stats.total.avg;
    result.kernel_min_ms = split_stats.total.min;
    result.kernel_max_ms = split_stats.total.max;
  } else if (result.lookup == lookup_mode::warpcache) {
    void* embedded_params[] = {&d_keys.value, &d_indexes.value, &count};
    void* detached_params[] = {&d_keys.value, &d_table, &d_indexes.value, &count};
    auto kernel_timings = run_probe_iterations(
      warpcache_function,
      stream.value,
      opts.embed_table_data ? embedded_params : detached_params,
      result.blocks,
      opts.threads,
      0u,
      opts.warmup,
      opts.iterations,
      d_flush_src.value,
      d_flush_dst.value,
      flush_bytes);
    auto const stats = summarize_timings(kernel_timings);
    result.kernel_avg_ms = stats.avg;
    result.kernel_min_ms = stats.min;
    result.kernel_max_ms = stats.max;
  } else {
    void* embedded_params[] = {&d_keys.value, &d_indexes.value, &count};
    void* detached_params[] = {&d_keys.value, &d_table, &d_indexes.value, &count};
    auto kernel_timings = run_probe_iterations(
      blocksort_function,
      stream.value,
      opts.embed_table_data ? embedded_params : detached_params,
      result.blocks,
      opts.threads,
      0u,
      opts.warmup,
      opts.iterations,
      d_flush_src.value,
      d_flush_dst.value,
      flush_bytes);
    auto const stats = summarize_timings(kernel_timings);
    result.kernel_avg_ms = stats.avg;
    result.kernel_min_ms = stats.min;
    result.kernel_max_ms = stats.max;
  }

  std::vector<std::uint32_t> indexes(probe_keys.size(), 0u);
  auto d2h_start = steady_clock::now();
  if (result.lookup == lookup_mode::twophase_smem_coalesced) {
    if (opts.verify) {
      const std::size_t half_reqs = probe_keys.size() * 2u;
      std::vector<std::uint32_t> h_vals(half_reqs);
      std::vector<std::uint32_t> h_orig(half_reqs);
      throw_if_bad(cuMemcpyDtoH(h_vals.data(),
                                d_tp_coalesced_vals.value,
                                half_reqs * sizeof(std::uint32_t)),
                   "cuMemcpyDtoH(tp_coalesced_vals)");
      throw_if_bad(cuMemcpyDtoH(h_orig.data(),
                                d_tp_binned_orig_idx.value,
                                half_reqs * sizeof(std::uint32_t)),
                   "cuMemcpyDtoH(tp_binned_orig_idx)");
      for (std::size_t r = 0; r < half_reqs; ++r) {
        const std::size_t orig = static_cast<std::size_t>(h_orig[r]);
        if (orig >= indexes.size()) {
          throw std::runtime_error("twophase-smem-coalesced produced out-of-range orig_idx");
        }
        indexes[orig] += h_vals[r];
      }
      for (std::size_t i = 0; i < indexes.size(); ++i) {
        indexes[i] &= cpu_table_info.IndexMask;
      }
    }
  } else {
    throw_if_bad(cuMemcpyDtoH(indexes.data(),
                              d_indexes.value,
                              indexes.size() * sizeof(std::uint32_t)),
                 "cuMemcpyDtoH");
  }
  auto d2h_stop = steady_clock::now();
  result.d2h_ms = elapsed_ms(d2h_start, d2h_stop);

  result.slot_compute_ns_per_key = ns_per_key(result.slot_compute_avg_ms, result.probe_key_count);
  result.slot_gather_ns_per_key = ns_per_key(result.slot_gather_avg_ms, result.probe_key_count);
  result.gpu_lookup_ns_per_key = ns_per_key(result.kernel_avg_ms, result.probe_key_count);
  result.gpu_lookup_gkeys_per_sec = gkeys_per_sec(result.kernel_avg_ms, result.probe_key_count);
  std::size_t free_after_gpu = 0;
  throw_if_bad(cuCtxSynchronize(), "cuCtxSynchronize(after meminfo)");
  throw_if_bad(cudaMemGetInfo(&free_after_gpu, &total_gpu_mem), "cudaMemGetInfo(after)");
  result.vram_total_bytes =
    (free_before_gpu >= free_after_gpu) ? (free_before_gpu - free_after_gpu) : 0;

  if (opts.verify) {
    auto verify_start = steady_clock::now();
#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
    if (opts.cuda_pilot) {
      // Independently reconstruct the membership oracle from the original
      // keys and row permutation. Never download the table or ordered keys.
      std::vector<std::uint32_t> rows(result.key_count);
      throw_if_bad(cudaMemcpyAsync(rows.data(), snapshot.SlotToRowId,
                                   rows.size() * sizeof(rows[0]), cudaMemcpyDeviceToHost,
                                   stream.value), "cudaMemcpyAsync(slot_to_row)");
      throw_if_bad(cuStreamSynchronize(stream.value), "cuStreamSynchronize(slot_to_row)");
      ordered_build_keys.reserve(rows.size());
      std::vector<bool> seen(rows.size());
      for (auto row : rows) {
        if (row >= rows.size() || seen[row]) {
          throw std::runtime_error("Invalid CUDA pilot slot-to-row permutation");
        }
        seen[row] = true;
        ordered_build_keys.push_back(build_keys[row]);
      }
    }
#endif
    verify_indexes(indexes,
                   ordered_build_keys,
                   probe_keys,
                   validate_membership,
                   &result);
    auto verify_stop = steady_clock::now();
    result.verify_ms = elapsed_ms(verify_start, verify_stop);
  }

  if (opts.verify && result.cpu_enabled) {
    if (cached_cpu_indexes.size() != probe_keys.size()) {
      run_cpu_bulk_index64_once(table.value,
                                probe_keys,
                                opts.compact_pilot,
                                validate_membership,
                                ordered_build_keys,
                                &cached_cpu_indexes);
    }
    if (cached_cpu_indexes != indexes) {
      throw std::runtime_error("CPU and GPU index outputs differed");
    }
  }

#ifdef PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR
  if (opts.cuda_pilot) { device_table.release(); }
#endif
  return result;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    auto const opts = parse_args(argc, argv);
#ifdef PH_ONLINE_JIT_HASH_ABI_VERSION
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
      throw std::runtime_error("PerfectHash headers and library use different hash ABIs");
    }
#endif
    auto const result = run_benchmark(opts);
    if (opts.emit_only_sm) { return 0; }
    if (opts.csv_header) { print_csv_header(); }
    if (opts.csv) { print_csv_row(result); }
    else { print_human_summary(result); }
    return 0;
  } catch (std::exception const& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
