/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#include "OnlineJitFlagWord.hpp"

#include <PerfectHash/PerfectHashOnlineJit.h>

#include <cuda.h>
#include <nvrtc.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

int ProbeAotImage(bool *Compatible);
void VerifyAot(const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &Descriptor,
               const void *Table, const void *Keys, const void *OrderedKeys,
               uint32_t *Out, const std::vector<uint32_t> &Expected,
               bool FitsShared, const char *Label);

namespace {

constexpr int kSkipReturnCode = 77;

struct CudaDriverApi {
  bool has_aot_image = false;
#ifdef _WIN32
  HMODULE handle = nullptr;
#else
  void *handle = nullptr;
#endif

  CUresult(CUDAAPI *cuInit)(unsigned int) = nullptr;
  CUresult(CUDAAPI *cuGetErrorName)(CUresult, const char **) = nullptr;
  CUresult(CUDAAPI *cuGetErrorString)(CUresult, const char **) = nullptr;
  CUresult(CUDAAPI *cuDeviceGetCount)(int *) = nullptr;
  CUresult(CUDAAPI *cuDeviceGet)(CUdevice *, int) = nullptr;
  CUresult(CUDAAPI *cuDeviceGetAttribute)(int *, CUdevice_attribute, CUdevice) =
      nullptr;
  CUresult(CUDAAPI *cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice) = nullptr;
  CUresult(CUDAAPI *cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
  CUresult(CUDAAPI *cuCtxGetCurrent)(CUcontext *) = nullptr;
  CUresult(CUDAAPI *cuCtxSetCurrent)(CUcontext) = nullptr;
  CUresult(CUDAAPI *cuCtxSynchronize)(void) = nullptr;
  CUresult(CUDAAPI *cuModuleLoadData)(CUmodule *, const void *) = nullptr;
  CUresult(CUDAAPI *cuModuleUnload)(CUmodule) = nullptr;
  CUresult(CUDAAPI *cuModuleGetFunction)(CUfunction *,
                                         CUmodule,
                                         const char *) = nullptr;
  CUresult(CUDAAPI *cuFuncSetAttribute)(CUfunction,
                                        CUfunction_attribute,
                                        int) = nullptr;
  CUresult(CUDAAPI *cuMemAlloc)(CUdeviceptr *, size_t) = nullptr;
  CUresult(CUDAAPI *cuMemFree)(CUdeviceptr) = nullptr;
  CUresult(CUDAAPI *cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = nullptr;
  CUresult(CUDAAPI *cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = nullptr;
  CUresult(CUDAAPI *cuMemsetD32)(CUdeviceptr, unsigned int, size_t) = nullptr;
  CUresult(CUDAAPI *cuLaunchKernel)(CUfunction,
                                    unsigned int,
                                    unsigned int,
                                    unsigned int,
                                    unsigned int,
                                    unsigned int,
                                    unsigned int,
                                    unsigned int,
                                    CUstream,
                                    void **,
                                    void **) = nullptr;

  ~CudaDriverApi() {
    if (handle != nullptr) {
#ifdef _WIN32
      FreeLibrary(handle);
#else
      dlclose(handle);
#endif
    }
  }

  void *LookupRaw(const char *primary, const char *fallback = nullptr) const {
#ifdef _WIN32
    void *sym = reinterpret_cast<void *>(GetProcAddress(handle, primary));
    if (sym == nullptr && fallback != nullptr) {
      sym = reinterpret_cast<void *>(GetProcAddress(handle, fallback));
    }
    return sym;
#else
    void *sym = dlsym(handle, primary);
    if (sym == nullptr && fallback != nullptr) {
      sym = dlsym(handle, fallback);
    }
    return sym;
#endif
  }

  template <typename FnPtr>
  bool Bind(FnPtr *slot, const char *primary, const char *fallback = nullptr) {
    void *raw = LookupRaw(primary, fallback);
    if (raw == nullptr) {
      std::fprintf(stderr, "Missing CUDA driver symbol: %s\n", primary);
      return false;
    }
    *slot = reinterpret_cast<FnPtr>(raw);
    return true;
  }

  bool Load() {
#ifdef _WIN32
    handle = LoadLibraryA("nvcuda.dll");
#else
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
    if (handle == nullptr) {
      return false;
    }
    return Bind(&cuInit, "cuInit") &&
           Bind(&cuGetErrorName, "cuGetErrorName") &&
           Bind(&cuGetErrorString, "cuGetErrorString") &&
           Bind(&cuDeviceGetCount, "cuDeviceGetCount") &&
           Bind(&cuDeviceGet, "cuDeviceGet") &&
           Bind(&cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
           Bind(&cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
           Bind(&cuDevicePrimaryCtxRelease,
                "cuDevicePrimaryCtxRelease_v2",
                "cuDevicePrimaryCtxRelease") &&
           Bind(&cuCtxGetCurrent, "cuCtxGetCurrent") &&
           Bind(&cuCtxSetCurrent, "cuCtxSetCurrent") &&
           Bind(&cuCtxSynchronize, "cuCtxSynchronize") &&
           Bind(&cuModuleLoadData, "cuModuleLoadData") &&
           Bind(&cuModuleUnload, "cuModuleUnload") &&
           Bind(&cuModuleGetFunction, "cuModuleGetFunction") &&
           Bind(&cuFuncSetAttribute, "cuFuncSetAttribute") &&
           Bind(&cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc") &&
           Bind(&cuMemFree, "cuMemFree_v2", "cuMemFree") &&
           Bind(&cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD") &&
           Bind(&cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH") &&
           Bind(&cuMemsetD32, "cuMemsetD32_v2", "cuMemsetD32") &&
           Bind(&cuLaunchKernel, "cuLaunchKernel");
  }
};

bool ShouldSkipCudaStatus(CUresult res) {
  return res == CUDA_ERROR_NO_DEVICE ||
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 11010)
         res == CUDA_ERROR_STUB_LIBRARY ||
#endif
         res == CUDA_ERROR_NOT_INITIALIZED;
}

void CheckCu(const CudaDriverApi &cu, CUresult res, const char *what) {
  if (res != CUDA_SUCCESS) {
    const char *name = nullptr;
    const char *desc = nullptr;
    if (cu.cuGetErrorName != nullptr) {
      cu.cuGetErrorName(res, &name);
    }
    if (cu.cuGetErrorString != nullptr) {
      cu.cuGetErrorString(res, &desc);
    }
    std::fprintf(stderr,
                 "CUDA driver error in %s: %s (%s)\n",
                 what,
                 name ? name : "unknown",
                 desc ? desc : "no description");
    std::exit(1);
  }
}

void CheckNvrtc(nvrtcResult res, const char *what) {
  if (res != NVRTC_SUCCESS) {
    std::fprintf(stderr,
                 "NVRTC error in %s: %s\n",
                 what,
                 nvrtcGetErrorString(res));
    std::exit(1);
  }
}

#ifdef PH_TEST_CCCL_INCLUDE
void CheckNvrtcHeaders() {
  const char *source = R"cuda(
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh>

extern "C" __global__ void CheckFlags(
    const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Descriptor,
    int *Result)
{
    *Result = IsValidPhOnlineJitCreateFlags(&Descriptor->Flags) &&
              perfecthash::cuda::static_mphf_ref<uint32_t>::valid(*Descriptor);
}
)cuda";
  const char *options[] = {"--std=c++17", "-I" PH_TEST_INCLUDE,
                           "-I" PH_TEST_CCCL_INCLUDE};
  nvrtcProgram program = nullptr;
  CheckNvrtc(nvrtcCreateProgram(&program, source, "flags.cu", 0, nullptr, nullptr),
             "nvrtcCreateProgram(headers)");
  const auto result = nvrtcCompileProgram(program, 3, options);
  if (result != NVRTC_SUCCESS) {
    size_t size = 0;
    CheckNvrtc(nvrtcGetProgramLogSize(program, &size), "header log size");
    std::string log(size, '\0');
    CheckNvrtc(nvrtcGetProgramLog(program, log.data()), "header log");
    std::fprintf(stderr, "%s\n", log.c_str());
  }
  CheckNvrtc(nvrtcDestroyProgram(&program), "nvrtcDestroyProgram(headers)");
  CheckNvrtc(result, "nvrtcCompileProgram(headers)");
}
#endif

int SelectDefaultHeadlessNvrtcArch() {
#if defined(PH_NVRTC_HAS_ARCH_QUERY)
  int num_archs = 0;
  if (nvrtcGetNumSupportedArchs(&num_archs) == NVRTC_SUCCESS && num_archs > 0) {
    std::vector<int> archs(static_cast<size_t>(num_archs), 0);
    if (nvrtcGetSupportedArchs(archs.data()) == NVRTC_SUCCESS) {
      const int min_arch = *std::min_element(archs.begin(), archs.end());
      if (min_arch > 0) {
        return min_arch;
      }
    }
  }
#endif
  return 75;
}

int SelectNvrtcTargetArch(int device_major, int device_minor) {
  const int device_arch = device_major * 10 + device_minor;
#if defined(PH_NVRTC_HAS_ARCH_QUERY)
  int num_archs = 0;
  if (nvrtcGetNumSupportedArchs(&num_archs) == NVRTC_SUCCESS && num_archs > 0) {
    std::vector<int> archs(static_cast<size_t>(num_archs), 0);
    if (nvrtcGetSupportedArchs(archs.data()) == NVRTC_SUCCESS) {
      int best = 0;
      for (int arch : archs) {
        if (arch <= device_arch && arch > best) {
          best = arch;
        }
      }
      return best;
    }
  }
#endif
  // Fallback for CUDA 11.0 / 11.1 (which lack nvrtcGetSupportedArchs and
  // support up to compute_80): pick the highest known CUDA 11.0 target at or
  // below the device capability, or 0 to skip cleanly.
  const int kLegacyTargets[] = {80, 75, 70, 60, 52, 50, 37, 35};
  for (int arch : kLegacyTargets) {
    if (arch <= device_arch) {
      return arch;
    }
  }
  return 0;
}

struct CompiledPtx {
  std::string ptx;
  std::string index_symbol;
  std::string smem_symbol;
};

CompiledPtx CompileJitCudaSourceToPtx(const std::string &base_source,
                                      bool omit_table_data,
                                      int target_arch) {
  std::string source = base_source;
  source +=
      "\nextern \"C\" __global__ void test_generic_smem_caller_kernel(\n"
      "    const perfecthash::generated::online_jit_table::original_key_type* keys,\n";
  if (omit_table_data) {
    source +=
        "    const perfecthash::generated::online_jit_table::table_data_type* table_data,\n";
  }
  source +=
      "    uint32_t* out,\n"
      "    size_t count) {\n"
      "    namespace gen = perfecthash::generated::online_jit_table;\n"
      "    extern __shared__ uint64_t caller_smem_raw[];\n"
      "    auto* smem_tbl = reinterpret_cast<gen::table_data_type*>(caller_smem_raw);\n";
  if (omit_table_data) {
    source += "    gen::load_table_to_smem(smem_tbl, table_data);\n";
  } else {
    source += "    gen::load_table_to_smem(smem_tbl, gen::table_data);\n";
  }
  source +=
      "    const size_t block_threads =\n"
      "        static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockDim.y);\n"
      "    const size_t flat_tid =\n"
      "        static_cast<size_t>(threadIdx.y) * static_cast<size_t>(blockDim.x) +\n"
      "        static_cast<size_t>(threadIdx.x);\n"
      "    for (size_t idx = static_cast<size_t>(blockIdx.x) * block_threads + flat_tid;\n"
      "         idx < count;\n"
      "         idx += static_cast<size_t>(gridDim.x) * block_threads) {\n"
      "        out[idx] = gen::index_from_key(keys[idx], smem_tbl);\n"
      "    }\n"
      "}\n";

  if (omit_table_data) {
    source += R"cuda(
namespace ph = perfecthash::generated::online_jit_table;
extern "C" __global__ void test_membership(
    const ph::original_key_type *keys, const ph::table_data_type *table,
    const ph::original_key_type *ordered, uint32_t *out, size_t count, int smem) {
    extern __shared__ uint64_t storage[];
    auto *local = reinterpret_cast<ph::table_data_type *>(storage);
    if (smem) {
        ph::load_table_to_smem(local, table);
    }
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const auto key = keys[i];
        const auto slot = smem ? ph::index_from_key_smem(key, local)
                               : ph::index_from_key_global(key, table);
        out[i] = slot < ph::number_of_keys && ordered[slot] == key
                     ? slot : 0xFFFFFFFFu;
    }
}
)cuda";
  }

  // 1. Also verify NVRTC composition when the consumer supplies an LP64
  // `<stdint.h>` virtual header defining `uint64_t` as `unsigned long`.
  {
    const std::string lp64_source = "#include <stdint.h>\n" + source;
    const char *lp64_hdr_name = "stdint.h";
    const char *lp64_hdr_src = "#pragma once\nusing uint64_t = unsigned long;\n";
    nvrtcProgram lp64_prog = nullptr;
    CheckNvrtc(nvrtcCreateProgram(&lp64_prog,
                                  lp64_source.c_str(),
                                  "online_jit_cuda_lp64_stdint_test.cu",
                                  1,
                                  &lp64_hdr_src,
                                  &lp64_hdr_name),
               "nvrtcCreateProgram(lp64 stdint.h)");
    const std::string lp64_arch_opt =
        "--gpu-architecture=compute_" + std::to_string(target_arch);
    const char *lp64_opts[] = {
        "--std=c++17",
        "--device-as-default-execution-space",
        lp64_arch_opt.c_str(),
    };
    const nvrtcResult lp64_res = nvrtcCompileProgram(lp64_prog, 3, lp64_opts);
    if (lp64_res != NVRTC_SUCCESS) {
      size_t lp64_log_size = 0;
      nvrtcGetProgramLogSize(lp64_prog, &lp64_log_size);
      std::string lp64_log(lp64_log_size, '\0');
      if (lp64_log_size > 1) {
        nvrtcGetProgramLog(lp64_prog, lp64_log.data());
      }
      std::fprintf(stderr,
                   "LP64 virtual stdint.h NVRTC compile log:\n%s\n",
                   lp64_log.c_str());
    }
    CheckNvrtc(lp64_res, "nvrtcCompileProgram(lp64 stdint.h)");
    CheckNvrtc(nvrtcDestroyProgram(&lp64_prog),
               "nvrtcDestroyProgram(lp64 stdint.h)");
  }

  // 2. Verify standalone NVRTC compilation with zero virtual headers!
  nvrtcProgram prog = nullptr;
  CheckNvrtc(nvrtcCreateProgram(&prog,
                                source.c_str(),
                                "online_jit_cuda_runtime_test.cu",
                                0,
                                nullptr,
                                nullptr),
             "nvrtcCreateProgram");

  const char *kIndexExpr =
      "perfecthash::generated::online_jit_table::index_kernel";
  const char *kSmemExpr =
      "perfecthash::generated::online_jit_table::index_smem_kernel";
  CheckNvrtc(nvrtcAddNameExpression(prog, kIndexExpr),
             "nvrtcAddNameExpression(index_kernel)");
  CheckNvrtc(nvrtcAddNameExpression(prog, kSmemExpr),
             "nvrtcAddNameExpression(index_smem_kernel)");

  const std::string arch_opt =
      "--gpu-architecture=compute_" + std::to_string(target_arch);
  const char *opts[] = {
      "--std=c++17",
      "--device-as-default-execution-space",
      arch_opt.c_str(),
  };

  const nvrtcResult compile_res = nvrtcCompileProgram(prog, 3, opts);
  size_t log_size = 0;
  nvrtcGetProgramLogSize(prog, &log_size);
  if (log_size > 1) {
    std::string log(log_size, '\0');
    nvrtcGetProgramLog(prog, log.data());
    if (compile_res != NVRTC_SUCCESS) {
      std::fprintf(stderr, "NVRTC compile log:\n%s\n", log.c_str());
    }
  }
  CheckNvrtc(compile_res, "nvrtcCompileProgram");

  size_t ptx_size = 0;
  CheckNvrtc(nvrtcGetPTXSize(prog, &ptx_size), "nvrtcGetPTXSize");
  CompiledPtx result;
  result.ptx.resize(ptx_size, '\0');
  CheckNvrtc(nvrtcGetPTX(prog, result.ptx.data()), "nvrtcGetPTX");

  const char *lowered_index = nullptr;
  const char *lowered_smem = nullptr;
  CheckNvrtc(nvrtcGetLoweredName(prog, kIndexExpr, &lowered_index),
             "nvrtcGetLoweredName(index_kernel)");
  CheckNvrtc(nvrtcGetLoweredName(prog, kSmemExpr, &lowered_smem),
             "nvrtcGetLoweredName(index_smem_kernel)");
  result.index_symbol = lowered_index;
  result.smem_symbol = lowered_smem;

  CheckNvrtc(nvrtcDestroyProgram(&prog), "nvrtcDestroyProgram");
  return result;
}

#ifndef _WIN32
template <typename KeyT>
void RunCompilerSmokeChecks(PH_ONLINE_JIT_TABLE *table,
                            const std::vector<KeyT> &keys,
                            const std::vector<uint32_t> &expected) {
  namespace fs = std::filesystem;
  std::string tmpl =
      (fs::temp_directory_path() / "ph_cuda_emit_smoke_XXXXXX").string();
  std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
  tmpl_buf.push_back('\0');
  char *made = ::mkdtemp(tmpl_buf.data());
  if (made == nullptr) {
    std::fprintf(stderr, "mkdtemp failed for compiler smoke checks\n");
    std::exit(1);
  }
  const fs::path temp_dir(made);

#if defined(PH_TEST_CXX_COMPILER)
  if (fs::exists(PH_TEST_CXX_COMPILER)) {
    // Emit host-compatible fragment WITH embedded table_data, compile under
    // strict ISO C++17 (`-std=c++17 -pedantic-errors`), and execute the binary
    // to verify host C++ `index_from_key` matches `PhOnlineJitIndex*Batch`!
    char *raw_src = nullptr;
    size_t src_size = 0;
    PH_ONLINE_JIT_CUDA_SOURCE_FLAGS source_flags{};
    source_flags.OmitKernels = 1;
    if (PhOnlineJitGetCudaSourceEx(
            table,
            &source_flags,
            &raw_src,
            &src_size) < 0 ||
        raw_src == nullptr) {
      std::fprintf(stderr, "PhOnlineJitGetCudaSourceEx(host smoke) failed\n");
      fs::remove_all(temp_dir);
      std::exit(1);
    }
    std::string host_tu(raw_src, src_size);
    PhOnlineJitFreeCudaSource(raw_src);

    host_tu += "\nint main() {\n";
    host_tu += "  namespace gen = perfecthash::generated::online_jit_table;\n";
    host_tu += "  const gen::original_key_type kKeys[] = {\n";
    for (size_t i = 0; i < keys.size(); ++i) {
      host_tu += "    static_cast<gen::original_key_type>(" +
                 std::to_string(static_cast<unsigned long long>(keys[i])) +
                 "ULL),\n";
    }
    host_tu += "  };\n";
    host_tu += "  const uint32_t kExpected[] = {\n";
    for (size_t i = 0; i < expected.size(); ++i) {
      host_tu += "    " + std::to_string(expected[i]) + "u,\n";
    }
    host_tu += "  };\n";
    host_tu += "  for (size_t i = 0; i < " + std::to_string(keys.size()) +
               "u; ++i) {\n";
    host_tu += "    if (gen::index_from_key(kKeys[i], gen::table_data) != "
               "kExpected[i]) {\n";
    host_tu += "      return 1;\n";
    host_tu += "    }\n";
    host_tu += "  }\n";
    host_tu += "  return 0;\n";
    host_tu += "}\n";

    const fs::path cpp_path = temp_dir / "host_fragment_exec_check.cpp";
    const fs::path bin_path = temp_dir / "host_fragment_exec_check";
    {
      std::ofstream out(cpp_path, std::ios::binary);
      out.write(host_tu.data(), static_cast<std::streamsize>(host_tu.size()));
    }

    const std::string compile_cmd =
        "\"" + std::string(PH_TEST_CXX_COMPILER) +
        "\" -std=c++17 -pedantic-errors -Wall -Wextra \"" + cpp_path.string() +
        "\" -o \"" + bin_path.string() + "\"";
    int rc = std::system(compile_cmd.c_str());
    if (rc != 0) {
      std::fprintf(stderr,
                   "Strict ISO C++17 compile check failed (rc=%d): %s\n",
                   rc,
                   compile_cmd.c_str());
      fs::remove_all(temp_dir);
      std::exit(1);
    }

    const std::string run_cmd = "\"" + bin_path.string() + "\"";
    rc = std::system(run_cmd.c_str());
    if (rc != 0) {
      std::fprintf(stderr,
                   "Host C++17 index_from_key execution mismatch (rc=%d)\n",
                   rc);
      fs::remove_all(temp_dir);
      std::exit(1);
    }

    // Also verify `OmitKernels and OmitTableData` external-table fragment
    // compiles under `-std=c++17 -pedantic-errors -Wall -Wextra` AND executes
    // `index_from_key` against exported `PhOnlineJitGetCudaTableData` (placed
    // at an intentionally 1-byte-unaligned offset for byte-addressed PilotMphf
    // tables).
    char *raw_ext_src = nullptr;
    size_t ext_src_size = 0;
    source_flags.OmitTableData = 1;
    if (PhOnlineJitGetCudaSourceEx(
            table,
            &source_flags,
            &raw_ext_src,
            &ext_src_size) < 0 ||
        raw_ext_src == nullptr) {
      std::fprintf(stderr,
                   "PhOnlineJitGetCudaSourceEx(host external smoke) failed\n");
      fs::remove_all(temp_dir);
      std::exit(1);
    }
    std::string ext_tu(raw_ext_src, ext_src_size);
    PhOnlineJitFreeCudaSource(raw_ext_src);

    void *host_tbl_raw = nullptr;
    size_t host_tbl_bytes = 0;
    uint32_t host_elem_size = 0;
    size_t host_elem_count = 0;
    if (PhOnlineJitGetCudaTableData(table,
                                    &host_tbl_raw,
                                    &host_tbl_bytes,
                                    &host_elem_size,
                                    &host_elem_count) < 0 ||
        host_tbl_raw == nullptr) {
      std::fprintf(stderr,
                   "PhOnlineJitGetCudaTableData(host external smoke) failed\n");
      fs::remove_all(temp_dir);
      std::exit(1);
    }
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        host_tbl_guard(host_tbl_raw, &PhOnlineJitFreeCudaTableData);

    const auto *tbl_bytes_ptr = static_cast<const uint8_t *>(host_tbl_raw);
    ext_tu = "#include <cstring>\n" + ext_tu;
    ext_tu += "\nint main() {\n";
    ext_tu += "  namespace gen = perfecthash::generated::online_jit_table;\n";
    ext_tu += "  alignas(8) const unsigned char kRawBytes[" +
              std::to_string(host_tbl_bytes + 8u) + "] = {\n    0xFFu,\n";
    for (size_t i = 0; i < host_tbl_bytes; ++i) {
      ext_tu += "    " + std::to_string(static_cast<unsigned>(tbl_bytes_ptr[i])) +
                "u,\n";
    }
    ext_tu += "  };\n";
    if (host_elem_size == 1u) {
      ext_tu += "  const gen::table_data_type* tbl = kRawBytes + 1u;\n";
    } else {
      ext_tu += "  gen::table_data_type aligned_copy["
                "gen::number_of_table_elements];\n";
      ext_tu += "  std::memcpy(aligned_copy, kRawBytes + 1u, "
                "sizeof(aligned_copy));\n";
      ext_tu += "  const gen::table_data_type* tbl = aligned_copy;\n";
    }
    ext_tu += "  const gen::original_key_type kKeys[] = {\n";
    for (size_t i = 0; i < keys.size(); ++i) {
      ext_tu += "    static_cast<gen::original_key_type>(" +
                std::to_string(static_cast<unsigned long long>(keys[i])) +
                "ULL),\n";
    }
    ext_tu += "  };\n";
    ext_tu += "  const uint32_t kExpected[] = {\n";
    for (size_t i = 0; i < expected.size(); ++i) {
      ext_tu += "    " + std::to_string(expected[i]) + "u,\n";
    }
    ext_tu += "  };\n";
    ext_tu += "  for (size_t i = 0; i < " + std::to_string(keys.size()) +
              "u; ++i) {\n";
    ext_tu += "    if (gen::index_from_key(kKeys[i], tbl) != kExpected[i]) {\n";
    ext_tu += "      return 1;\n";
    ext_tu += "    }\n";
    ext_tu += "  }\n";
    ext_tu += "  return 0;\n";
    ext_tu += "}\n";

    const fs::path ext_cpp_path =
        temp_dir / "host_external_fragment_exec_check.cpp";
    const fs::path ext_bin_path =
        temp_dir / "host_external_fragment_exec_check";
    {
      std::ofstream out(ext_cpp_path, std::ios::binary);
      out.write(ext_tu.data(), static_cast<std::streamsize>(ext_tu.size()));
    }
    const std::string ext_compile_cmd =
        "\"" + std::string(PH_TEST_CXX_COMPILER) +
        "\" -std=c++17 -pedantic-errors -Wall -Wextra \"" +
        ext_cpp_path.string() + "\" -o \"" + ext_bin_path.string() + "\"";
    rc = std::system(ext_compile_cmd.c_str());
    if (rc != 0) {
      std::fprintf(
          stderr,
          "Strict ISO C++17 external-table compile check failed (rc=%d): %s\n",
          rc,
          ext_compile_cmd.c_str());
      fs::remove_all(temp_dir);
      std::exit(1);
    }
    const std::string ext_run_cmd = "\"" + ext_bin_path.string() + "\"";
    rc = std::system(ext_run_cmd.c_str());
    if (rc != 0) {
      std::fprintf(
          stderr,
          "Host C++17 external-table index_from_key mismatch (rc=%d)\n",
          rc);
      fs::remove_all(temp_dir);
      std::exit(1);
    }
  }
#endif

#if defined(PH_TEST_NVCC_COMPILER)
  if (fs::exists(PH_TEST_NVCC_COMPILER)) {
    char *raw_src = nullptr;
    size_t src_size = 0;
    if (PhOnlineJitGetCudaSourceEx(table, nullptr, &raw_src, &src_size) < 0 ||
        raw_src == nullptr) {
      std::fprintf(stderr, "PhOnlineJitGetCudaSourceEx(nvcc smoke) failed\n");
      fs::remove_all(temp_dir);
      std::exit(1);
    }
    const fs::path cu_path = temp_dir / "embedded_default_check.cu";
    const fs::path obj_path = temp_dir / "embedded_default_check.o";
    const fs::path const_ptx_path = temp_dir / "embedded_constant_check.ptx";
    {
      std::ofstream out(cu_path, std::ios::binary);
      out.write(raw_src, static_cast<std::streamsize>(src_size));
    }
    PhOnlineJitFreeCudaSource(raw_src);

    const int headless_arch = SelectDefaultHeadlessNvrtcArch();
    const std::string cmd =
        "\"" + std::string(PH_TEST_NVCC_COMPILER) +
        "\" -std=c++17 -arch=compute_" + std::to_string(headless_arch) +
        " -code=compute_" + std::to_string(headless_arch) + " -c \"" +
        cu_path.string() + "\" -o \"" + obj_path.string() + "\"";
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
      std::fprintf(stderr,
                   "NVCC embedded-table compile check failed (rc=%d): %s\n",
                   rc,
                   cmd.c_str());
      fs::remove_all(temp_dir);
      std::exit(1);
    }

    // Also verify `-DPERFECTHASH_CUDA_TABLE_STORAGE="static __constant__"`
    // compiles cleanly to PTX and emits zero `ld.global.nc` (`__ldg`) loads
    // against `.const` storage!
    const std::string const_cmd =
        "\"" + std::string(PH_TEST_NVCC_COMPILER) +
        "\" -std=c++17 -DPERFECTHASH_CUDA_TABLE_STORAGE=\"static __constant__\""
        " -arch=compute_" +
        std::to_string(headless_arch) + " -ptx \"" + cu_path.string() +
        "\" -o \"" + const_ptx_path.string() + "\"";
    rc = std::system(const_cmd.c_str());
    if (rc != 0) {
      std::fprintf(
          stderr,
          "NVCC static __constant__ compile check failed (rc=%d): %s\n",
          rc,
          const_cmd.c_str());
      fs::remove_all(temp_dir);
      std::exit(1);
    }
    std::ifstream ptx_in(const_ptx_path, std::ios::binary);
    const std::string const_ptx((std::istreambuf_iterator<char>(ptx_in)),
                                std::istreambuf_iterator<char>());
    if (const_ptx.find(".const") == std::string::npos ||
        const_ptx.find("ld.global.nc") != std::string::npos) {
      std::fprintf(stderr,
                   "NVCC static __constant__ PTX emitted invalid ld.global.nc "
                   "or omitted .const table_data\n");
      fs::remove_all(temp_dir);
      std::exit(1);
    }
  }
#endif

  fs::remove_all(temp_dir);
}
#endif

struct LoadedModule {
  const CudaDriverApi *cu = nullptr;
  CUmodule module = nullptr;
  CUfunction index_fn = nullptr;
  CUfunction smem_fn = nullptr;
  CUfunction generic_smem_caller_fn = nullptr;

  ~LoadedModule() {
    if (cu != nullptr && module != nullptr) {
      cu->cuModuleUnload(module);
    }
  }
};

template <typename KeyT>
void VerifyTableOnGpu(const CudaDriverApi &cu,
                      PH_ONLINE_JIT_TABLE *table,
                      const std::vector<KeyT> &probe_keys,
                      const std::vector<uint32_t> &expected,
                      bool omit_table_data,
                      int target_arch,
                      int max_smem_default,
                      int max_smem_optin,
                      const char *expected_source_token,
                      const char *case_label,
                      bool probes_are_build_keys = false) {
  std::fprintf(stderr, "Testing %s\n", case_label);
  PH_ONLINE_JIT_CUDA_SOURCE_FLAGS src_flags{};
  src_flags.OmitTableData = omit_table_data;
  char *raw_src = nullptr;
  size_t src_size = 0;
  if (PhOnlineJitGetCudaSourceEx(table, &src_flags, &raw_src, &src_size) < 0 ||
      raw_src == nullptr) {
    std::fprintf(stderr,
                 "PhOnlineJitGetCudaSourceEx failed for %s\n",
                 case_label);
    std::exit(1);
  }
  std::string cuda_source(raw_src, src_size);
  PhOnlineJitFreeCudaSource(raw_src);

  if (expected_source_token != nullptr &&
      cuda_source.find(expected_source_token) == std::string::npos) {
    std::fprintf(stderr,
                 "[%s] missing expected emitted source token '%s'\n",
                 case_label,
                 expected_source_token);
    std::exit(1);
  }

  void *host_table_data = nullptr;
  size_t table_bytes = 0;
  uint32_t elem_size = 0;
  size_t elem_count = 0;
  if (PhOnlineJitGetCudaTableData(table,
                                  &host_table_data,
                                  &table_bytes,
                                  &elem_size,
                                  &elem_count) < 0) {
    std::fprintf(stderr,
                 "PhOnlineJitGetCudaTableData failed for %s\n",
                 case_label);
    std::exit(1);
  }
  std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)> table_guard(
      host_table_data, &PhOnlineJitFreeCudaTableData);

  const CompiledPtx compiled =
      CompileJitCudaSourceToPtx(cuda_source, omit_table_data, target_arch);

  LoadedModule mod;
  mod.cu = &cu;
  CheckCu(cu,
          cu.cuModuleLoadData(&mod.module, compiled.ptx.data()),
          "cuModuleLoadData");
  CheckCu(cu,
          cu.cuModuleGetFunction(
              &mod.index_fn, mod.module, compiled.index_symbol.c_str()),
          "cuModuleGetFunction(index_kernel)");
  CheckCu(cu,
          cu.cuModuleGetFunction(
              &mod.smem_fn, mod.module, compiled.smem_symbol.c_str()),
          "cuModuleGetFunction(index_smem_kernel)");
  CheckCu(cu,
          cu.cuModuleGetFunction(&mod.generic_smem_caller_fn,
                                 mod.module,
                                 "test_generic_smem_caller_kernel"),
          "cuModuleGetFunction(test_generic_smem_caller_kernel)");

  const size_t count = probe_keys.size();
  const size_t keys_bytes = count * sizeof(KeyT);
  const size_t out_bytes = count * sizeof(uint32_t);

  CUdeviceptr d_keys = 0;
  CUdeviceptr d_table = 0;
  CUdeviceptr d_out = 0;
  CheckCu(cu, cu.cuMemAlloc(&d_keys, keys_bytes), "cuMemAlloc(d_keys)");
  CheckCu(cu, cu.cuMemAlloc(&d_out, out_bytes), "cuMemAlloc(d_out)");
  CheckCu(cu,
          cu.cuMemcpyHtoD(d_keys, probe_keys.data(), keys_bytes),
          "cuMemcpyHtoD(d_keys)");
  if (omit_table_data && table_bytes > 0) {
    CheckCu(cu, cu.cuMemAlloc(&d_table, table_bytes), "cuMemAlloc(d_table)");
    CheckCu(cu,
            cu.cuMemcpyHtoD(d_table, host_table_data, table_bytes),
            "cuMemcpyHtoD(d_table)");
  }

  const unsigned int threads = 128u;
  const unsigned int blocks = 2u;
  size_t count_arg = count;

  CheckCu(cu, cu.cuMemsetD32(d_out, 0xDEADBEEFu, count), "cuMemsetD32(index)");
  if (omit_table_data) {
    void *args[] = {&d_keys, &d_table, &d_out, &count_arg};
    CheckCu(cu,
            cu.cuLaunchKernel(mod.index_fn,
                              blocks, 1, 1,
                              threads, 1, 1,
                              0, nullptr, args, nullptr),
            "cuLaunchKernel(index_fn, external)");
  } else {
    void *args[] = {&d_keys, &d_out, &count_arg};
    CheckCu(cu,
            cu.cuLaunchKernel(mod.index_fn,
                              blocks, 1, 1,
                              threads, 1, 1,
                              0, nullptr, args, nullptr),
            "cuLaunchKernel(index_fn, embedded)");
  }
  CheckCu(cu, cu.cuCtxSynchronize(), "cuCtxSynchronize(index_fn)");

  std::vector<uint32_t> actual(count, 0xFFFFFFFFu);
  CheckCu(cu,
          cu.cuMemcpyDtoH(actual.data(), d_out, out_bytes),
          "cuMemcpyDtoH(index_fn)");
  for (size_t i = 0; i < count; ++i) {
    if (actual[i] != expected[i]) {
      std::fprintf(stderr,
                   "[%s] index_kernel mismatch at %zu: got %u expected %u\n",
                   case_label,
                   i,
                   actual[i],
                   expected[i]);
      std::exit(1);
    }
  }

  // Exercise multi-dimensional grid & block flattening (`flat_bid`/`flat_tid`)
  // in `index_kernel` via a 2D grid (`2 x 2 x 1`) and 3D block (`32 x 2 x 2`).
  CheckCu(cu,
          cu.cuMemsetD32(d_out, 0xDEADBEEFu, count),
          "cuMemsetD32(index_3d)");
  if (omit_table_data) {
    void *args[] = {&d_keys, &d_table, &d_out, &count_arg};
    CheckCu(cu,
            cu.cuLaunchKernel(mod.index_fn,
                              2u, 2u, 1u,
                              32u, 2u, 2u,
                              0, nullptr, args, nullptr),
            "cuLaunchKernel(index_fn 3D, external)");
  } else {
    void *args[] = {&d_keys, &d_out, &count_arg};
    CheckCu(cu,
            cu.cuLaunchKernel(mod.index_fn,
                              2u, 2u, 1u,
                              32u, 2u, 2u,
                              0, nullptr, args, nullptr),
            "cuLaunchKernel(index_fn 3D, embedded)");
  }
  CheckCu(cu, cu.cuCtxSynchronize(), "cuCtxSynchronize(index_fn 3D)");
  std::fill(actual.begin(), actual.end(), 0xFFFFFFFFu);
  CheckCu(cu,
          cu.cuMemcpyDtoH(actual.data(), d_out, out_bytes),
          "cuMemcpyDtoH(index_fn 3D)");
  for (size_t i = 0; i < count; ++i) {
    if (actual[i] != expected[i]) {
      std::fprintf(
          stderr,
          "[%s] index_kernel(3D grid/block) mismatch at %zu: got %u expected %u\n",
          case_label,
          i,
          actual[i],
          expected[i]);
      std::exit(1);
    }
  }

  const size_t smem_alloc = (table_bytes + 7u) & ~static_cast<size_t>(7u);
  const size_t smem_limit = static_cast<size_t>(
      (std::max)(max_smem_default, max_smem_optin));
  if (table_bytes > 0 && smem_alloc <= smem_limit) {
    if (smem_alloc > static_cast<size_t>(max_smem_default)) {
      CheckCu(cu,
              cu.cuFuncSetAttribute(
                  mod.smem_fn,
                  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                  static_cast<int>(smem_alloc)),
              "cuFuncSetAttribute(smem_fn)");
      CheckCu(cu,
              cu.cuFuncSetAttribute(
                  mod.generic_smem_caller_fn,
                  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                  static_cast<int>(smem_alloc)),
              "cuFuncSetAttribute(generic_smem_caller_fn)");
    }

    // 1. Verify under-allocated (`0` and `required_smem_bytes - 4u`) dynamic
    // shared memory launches safely write 0xFFFFFFFFu without out-of-bounds
    // shared-memory writes.
    const unsigned int kUnderAllocSizes[] = {
        0u,
        (smem_alloc >= 4u) ? static_cast<unsigned int>(smem_alloc - 4u) : 0u,
    };
    for (unsigned int under_bytes : kUnderAllocSizes) {
      CheckCu(cu,
              cu.cuMemsetD32(d_out, 0x12345678u, count),
              "cuMemsetD32(smem_under)");
      if (omit_table_data) {
        void *args[] = {&d_keys, &d_table, &d_out, &count_arg};
        CheckCu(cu,
                cu.cuLaunchKernel(mod.smem_fn,
                                  2u, 1, 1,
                                  threads, 1, 1,
                                  under_bytes, nullptr, args, nullptr),
                "cuLaunchKernel(smem_fn, under-alloc guard)");
      } else {
        void *args[] = {&d_keys, &d_out, &count_arg};
        CheckCu(cu,
                cu.cuLaunchKernel(mod.smem_fn,
                                  2u, 1, 1,
                                  threads, 1, 1,
                                  under_bytes, nullptr, args, nullptr),
                "cuLaunchKernel(smem_fn, under-alloc guard)");
      }
      CheckCu(cu,
              cu.cuCtxSynchronize(),
              "cuCtxSynchronize(smem_fn under-alloc guard)");
      CheckCu(cu,
              cu.cuMemcpyDtoH(actual.data(), d_out, out_bytes),
              "cuMemcpyDtoH(smem_fn under-alloc guard)");
      for (size_t i = 0; i < count; ++i) {
        if (actual[i] != 0xFFFFFFFFu) {
          std::fprintf(
              stderr,
              "[%s] under-alloc (%u < %zu) smem guard failed at %zu: got 0x%08x\n",
              case_label,
              under_bytes,
              smem_alloc,
              i,
              actual[i]);
          std::exit(1);
        }
      }
    }

    // 2. Verify compact grid-stride (2 blocks), over-provisioned idle-CTA
    // early-exit (8 blocks), and multi-dimensional 3D grid/block (`2x2x1` grid,
    // `32x2x2` CTA) launches, refilling d_out with sentinel BEFORE EACH launch.
    const unsigned int kGridConfigs[][6] = {
        {2u, 1u, 1u, threads, 1u, 1u},
        {8u, 1u, 1u, threads, 1u, 1u},
        {2u, 2u, 1u, 32u, 2u, 2u},
    };
    for (const auto &cfg : kGridConfigs) {
      CheckCu(cu,
              cu.cuMemsetD32(d_out, 0xCAFEBABEu, count),
              "cuMemsetD32(smem)");
      if (omit_table_data) {
        void *args[] = {&d_keys, &d_table, &d_out, &count_arg};
        CheckCu(cu,
                cu.cuLaunchKernel(mod.smem_fn,
                                  cfg[0], cfg[1], cfg[2],
                                  cfg[3], cfg[4], cfg[5],
                                  static_cast<unsigned int>(smem_alloc),
                                  nullptr, args, nullptr),
                "cuLaunchKernel(smem_fn, external)");
      } else {
        void *args[] = {&d_keys, &d_out, &count_arg};
        CheckCu(cu,
                cu.cuLaunchKernel(mod.smem_fn,
                                  cfg[0], cfg[1], cfg[2],
                                  cfg[3], cfg[4], cfg[5],
                                  static_cast<unsigned int>(smem_alloc),
                                  nullptr, args, nullptr),
                "cuLaunchKernel(smem_fn, embedded)");
      }
      CheckCu(cu, cu.cuCtxSynchronize(), "cuCtxSynchronize(smem_fn)");

      std::fill(actual.begin(), actual.end(), 0xFFFFFFFFu);
      CheckCu(cu,
              cu.cuMemcpyDtoH(actual.data(), d_out, out_bytes),
              "cuMemcpyDtoH(smem_fn)");
      for (size_t i = 0; i < count; ++i) {
        if (actual[i] != expected[i]) {
          std::fprintf(
              stderr,
              "[%s] index_smem_kernel(grid=%ux%ux%u) mismatch at %zu: got %u expected %u\n",
              case_label,
              cfg[0],
              cfg[1],
              cfg[2],
              i,
              actual[i],
              expected[i]);
          std::exit(1);
        }
      }
    }

    // 3. Verify 2D CTA (dim3(32, 4, 1)) staging via `load_table_to_smem` +
    // generic `index_from_key(key, smem_tbl)` caller.
    CheckCu(cu,
            cu.cuMemsetD32(d_out, 0xFEEDFACEu, count),
            "cuMemsetD32(generic_smem_caller)");
    if (omit_table_data) {
      void *args[] = {&d_keys, &d_table, &d_out, &count_arg};
      CheckCu(cu,
              cu.cuLaunchKernel(mod.generic_smem_caller_fn,
                                4u, 1, 1,
                                32u, 4u, 1,
                                static_cast<unsigned int>(smem_alloc),
                                nullptr, args, nullptr),
              "cuLaunchKernel(generic_smem_caller_fn, external)");
    } else {
      void *args[] = {&d_keys, &d_out, &count_arg};
      CheckCu(cu,
              cu.cuLaunchKernel(mod.generic_smem_caller_fn,
                                4u, 1, 1,
                                32u, 4u, 1,
                                static_cast<unsigned int>(smem_alloc),
                                nullptr, args, nullptr),
              "cuLaunchKernel(generic_smem_caller_fn, embedded)");
    }
    CheckCu(cu,
            cu.cuCtxSynchronize(),
            "cuCtxSynchronize(generic_smem_caller_fn)");
    std::fill(actual.begin(), actual.end(), 0xFFFFFFFFu);
    CheckCu(cu,
            cu.cuMemcpyDtoH(actual.data(), d_out, out_bytes),
            "cuMemcpyDtoH(generic_smem_caller_fn)");
    for (size_t i = 0; i < count; ++i) {
      if (actual[i] != expected[i]) {
        std::fprintf(
            stderr,
            "[%s] generic_smem_caller_fn(2D block) mismatch at %zu: got %u expected %u\n",
            case_label,
            i,
            actual[i],
            expected[i]);
        std::exit(1);
      }
    }
  }

  // Verify count == 0 launches do not touch d_out, and for byte-addressed
  // external PilotMphf tables (elem_size == 1u) verify intentionally unaligned
  // `d_unaligned + 1` external pointers execute cleanly without alignment faults.
  {
    size_t zero_count = 0u;
    CheckCu(cu, cu.cuMemsetD32(d_out, 0xA5A5A5A5u, 1u), "cuMemsetD32(zero)");
    if (omit_table_data) {
      void *args[] = {&d_keys, &d_table, &d_out, &zero_count};
      CheckCu(cu,
              cu.cuLaunchKernel(mod.index_fn,
                                blocks, 1, 1,
                                threads, 1, 1,
                                0, nullptr, args, nullptr),
              "cuLaunchKernel(index_fn, count=0)");
    } else {
      void *args[] = {&d_keys, &d_out, &zero_count};
      CheckCu(cu,
              cu.cuLaunchKernel(mod.index_fn,
                                blocks, 1, 1,
                                threads, 1, 1,
                                0, nullptr, args, nullptr),
              "cuLaunchKernel(index_fn, count=0)");
    }
    CheckCu(cu, cu.cuCtxSynchronize(), "cuCtxSynchronize(count=0)");
    if (table_bytes > 0 && smem_alloc <= smem_limit) {
      if (omit_table_data) {
        void *args[] = {&d_keys, &d_table, &d_out, &zero_count};
        CheckCu(cu,
                cu.cuLaunchKernel(mod.smem_fn,
                                  blocks, 1, 1,
                                  threads, 1, 1,
                                  static_cast<unsigned int>(smem_alloc),
                                  nullptr, args, nullptr),
                "cuLaunchKernel(smem_fn, count=0)");
      } else {
        void *args[] = {&d_keys, &d_out, &zero_count};
        CheckCu(cu,
                cu.cuLaunchKernel(mod.smem_fn,
                                  blocks, 1, 1,
                                  threads, 1, 1,
                                  static_cast<unsigned int>(smem_alloc),
                                  nullptr, args, nullptr),
                "cuLaunchKernel(smem_fn, count=0)");
      }
      CheckCu(cu, cu.cuCtxSynchronize(), "cuCtxSynchronize(smem count=0)");
    }
    uint32_t sentinel = 0u;
    CheckCu(cu,
            cu.cuMemcpyDtoH(&sentinel, d_out, sizeof(uint32_t)),
            "cuMemcpyDtoH(count=0)");
    if (sentinel != 0xA5A5A5A5u) {
      std::fprintf(stderr, "[%s] count=0 overwrote output!\n", case_label);
      std::exit(1);
    }
  }

  if (omit_table_data && elem_size == 1u && table_bytes > 0) {
    CUdeviceptr d_unaligned_raw = 0;
    CheckCu(cu,
            cu.cuMemAlloc(&d_unaligned_raw, table_bytes + 16u),
            "cuMemAlloc(d_unaligned_raw)");
    CUdeviceptr d_unaligned = d_unaligned_raw + 1u;
    CheckCu(cu,
            cu.cuMemcpyHtoD(d_unaligned, host_table_data, table_bytes),
            "cuMemcpyHtoD(d_unaligned)");
    CheckCu(cu,
            cu.cuMemsetD32(d_out, 0xDEADBEEFu, count),
            "cuMemsetD32(unaligned)");
    void *args[] = {&d_keys, &d_unaligned, &d_out, &count_arg};
    CheckCu(cu,
            cu.cuLaunchKernel(mod.index_fn,
                              blocks, 1, 1,
                              threads, 1, 1,
                              0, nullptr, args, nullptr),
            "cuLaunchKernel(index_fn, unaligned)");
    CheckCu(cu, cu.cuCtxSynchronize(), "cuCtxSynchronize(unaligned)");
    std::fill(actual.begin(), actual.end(), 0xFFFFFFFFu);
    CheckCu(cu,
            cu.cuMemcpyDtoH(actual.data(), d_out, out_bytes),
            "cuMemcpyDtoH(unaligned)");
    for (size_t i = 0; i < count; ++i) {
      if (actual[i] != expected[i]) {
        std::fprintf(
            stderr,
            "[%s] unaligned external table mismatch at %zu: got %u expected %u\n",
            case_label,
            i,
            actual[i],
            expected[i]);
        std::exit(1);
      }
    }
    CheckCu(cu, cu.cuMemFree(d_unaligned_raw), "cuMemFree(d_unaligned_raw)");
  }

  if (omit_table_data) {
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR descriptor{};
    descriptor.SizeOfStruct = sizeof(descriptor);
    if (PhOnlineJitGetCudaTableDescriptor(table, &descriptor) < 0 ||
        descriptor.TableDataSizeInBytes != table_bytes ||
        descriptor.Info.OriginalKeySizeInBytes != sizeof(KeyT)) {
      std::fprintf(stderr, "[%s] bad CUDA descriptor\n", case_label);
      std::exit(1);
    }
    auto verify_aot = [&](CUdeviceptr ordered, const std::vector<uint32_t> &want) {
      if (!cu.has_aot_image) {
        return;
      }
      VerifyAot(descriptor, reinterpret_cast<const void *>(d_table),
                reinterpret_cast<const void *>(d_keys),
                reinterpret_cast<const void *>(ordered),
                reinterpret_cast<uint32_t *>(d_out), want,
                smem_alloc <= smem_limit, case_label);
    };
    if (!probes_are_build_keys) {
      verify_aot(0, expected);
    } else {
      // Only members have defined perfect hash indices. Use the CPU bijection
      // to construct the ordered keys. Keep misses out of the CPU index API.
      std::vector<KeyT> ordered(count);
      std::vector<bool> seen(count);
      for (size_t i = 0; i < count; ++i) {
        if (expected[i] >= count || seen[expected[i]]) {
          std::fprintf(stderr, "[%s] invalid CPU permutation\n", case_label);
          std::exit(1);
        }
        seen[expected[i]] = true;
        ordered[expected[i]] = probe_keys[i];
      }
      CUdeviceptr d_ordered = 0;
      CheckCu(cu, cu.cuMemAlloc(&d_ordered, keys_bytes), "alloc ordered");
      CheckCu(cu, cu.cuMemcpyHtoD(d_ordered, ordered.data(), keys_bytes),
              "upload ordered");
      verify_aot(d_ordered, expected);

      // Flipping the top bit gives nonmembers in these fixtures. Downsized
      // keys then alias a member after extraction of the downsize bitmap.
      auto mixed = probe_keys;
      auto want = expected;
      for (size_t i = 1; i < count; i += 2) {
        mixed[i] ^= KeyT{1} << (sizeof(KeyT) * 8 - 1);
        want[i] = UINT32_MAX;
      }
      CheckCu(cu, cu.cuMemcpyHtoD(d_keys, mixed.data(), keys_bytes), "upload mixed");
      CUfunction filter = nullptr;
      CheckCu(cu, cu.cuModuleGetFunction(&filter, mod.module, "test_membership"),
              "cuModuleGetFunction(test_membership)");
      for (int smem : {0, 1}) {
        if (smem && smem_alloc > smem_limit) {
          continue;
        }
        if (smem && smem_alloc > static_cast<size_t>(max_smem_default)) {
          CheckCu(cu, cu.cuFuncSetAttribute(filter,
                  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                  static_cast<int>(smem_alloc)), "opt in membership smem");
        }
        void *args[] = {&d_keys, &d_table, &d_ordered, &d_out, &count_arg, &smem};
        CheckCu(cu, cu.cuMemsetD32(d_out, 0xBADu, count), "clear mixed");
        CheckCu(cu, cu.cuLaunchKernel(filter, blocks, 1, 1, threads, 1, 1,
                smem ? static_cast<unsigned>(smem_alloc) : 0u, nullptr, args,
                nullptr), "launch membership");
        CheckCu(cu, cu.cuMemcpyDtoH(actual.data(), d_out, out_bytes), "read mixed");
        if (actual != want) {
          std::fprintf(stderr, "[%s] mixed PTX mismatch smem=%d\n", case_label, smem);
          std::exit(1);
        }
      }
      verify_aot(d_ordered, want);
      CheckCu(cu, cu.cuMemFree(d_ordered), "free ordered");
    }
  }

  if (d_table != 0) {
    CheckCu(cu, cu.cuMemFree(d_table), "cuMemFree(d_table)");
  }
  CheckCu(cu, cu.cuMemFree(d_out), "cuMemFree(d_out)");
  CheckCu(cu, cu.cuMemFree(d_keys), "cuMemFree(d_keys)");
}

}  // namespace

int main() {
#ifdef PH_TEST_CCCL_INCLUDE
  CheckNvrtcHeaders();
#endif
  PH_ONLINE_JIT_CONTEXT *raw_ph_ctx = nullptr;
  if (PhOnlineJitOpen(&raw_ph_ctx) < 0 || raw_ph_ctx == nullptr) {
    std::fprintf(stderr, "PhOnlineJitOpen failed\n");
    return 1;
  }
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)> ph_ctx(
      raw_ph_ctx, &PhOnlineJitClose);

  PH_ONLINE_JIT_CREATE_FLAGS pilot{};
  pilot.CompactPilot = 1;
  PH_ONLINE_JIT_CREATE_FLAGS sorted{};
  sorted.SortKeys = 1;
  auto split = sorted;
  split.Bipartite = 1;
  auto fast = sorted;
  fast.FastRange = 1;
  auto wide = fast;
  wide.NoAssigned16 = 1;

  // Always run headless NVRTC PTX, NVCC embedded-table, and plain C++17
  // compile checks first so toolkit-only build hosts get compile coverage
  // even when no NVIDIA driver/device is installed.
  {
    std::vector<uint32_t> smoke_keys;
    for (uint32_t i = 1; i <= 64; ++i) {
      smoke_keys.push_back(i * 2654435761u);
    }
    PH_ONLINE_JIT_TABLE *raw_smoke = nullptr;
    if (PhOnlineJitCreateTable32Ex(ph_ctx.get(),
                                   PhOnlineJitHashMulshrolate4RX,
                                   smoke_keys.data(),
                                   smoke_keys.size(),
                                   &sorted,
                                   &raw_smoke) < 0) {
      std::fprintf(stderr, "PhOnlineJitCreateTable32Ex(smoke) failed\n");
      return 1;
    }
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        smoke_tbl(raw_smoke, &PhOnlineJitReleaseTable);

    char *raw_src = nullptr;
    size_t src_size = 0;
    if (PhOnlineJitGetCudaSourceEx(smoke_tbl.get(), nullptr, &raw_src, &src_size) <
            0 ||
        raw_src == nullptr) {
      std::fprintf(stderr, "PhOnlineJitGetCudaSourceEx(smoke) failed\n");
      return 1;
    }
    std::string smoke_src(raw_src, src_size);
    PhOnlineJitFreeCudaSource(raw_src);

    (void)CompileJitCudaSourceToPtx(
        smoke_src, false, SelectDefaultHeadlessNvrtcArch());
#ifndef _WIN32
    std::vector<uint32_t> smoke_expected(smoke_keys.size(), 0xFFFFFFFFu);
    if (PhOnlineJitIndex32Batch(smoke_tbl.get(),
                                smoke_keys.data(),
                                smoke_keys.size(),
                                smoke_expected.data()) < 0) {
      std::fprintf(stderr, "PhOnlineJitIndex32Batch(smoke) failed\n");
      return 1;
    }
    RunCompilerSmokeChecks(smoke_tbl.get(), smoke_keys, smoke_expected);
#endif

    // Also run headless NVRTC, NVCC embedded-table, and plain C++17 checks on
    // a full-width 64-bit PilotMphf table.
    std::vector<uint64_t> pilot_smoke_keys;
    pilot_smoke_keys.push_back(0ULL);
    pilot_smoke_keys.push_back(0xFFFFFFFFFFFFFFFFULL);
    for (uint64_t i = 1; pilot_smoke_keys.size() < 128; ++i) {
      uint64_t v = i * 0x9E3779B97F4A7C15ULL;
      v ^= v >> 30u;
      v *= 0xBF58476D1CE4E5B9ULL;
      v ^= v >> 31u;
      if (v != 0ULL && v != 0xFFFFFFFFFFFFFFFFULL) {
        pilot_smoke_keys.push_back(v);
      }
    }
    PH_ONLINE_JIT_TABLE *raw_pilot_smoke = nullptr;
    if (PhOnlineJitCreateTable64Ex(ph_ctx.get(),
                                   PhOnlineJitHashMulshrolate4RX,
                                   pilot_smoke_keys.data(),
                                   pilot_smoke_keys.size(),
                                   &pilot,
                                   &raw_pilot_smoke) < 0) {
      std::fprintf(stderr, "PhOnlineJitCreateTable64Ex(pilot smoke) failed\n");
      return 1;
    }
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        pilot_smoke_tbl(raw_pilot_smoke, &PhOnlineJitReleaseTable);

    char *raw_pilot_src = nullptr;
    size_t pilot_src_size = 0;
    if (PhOnlineJitGetCudaSourceEx(
            pilot_smoke_tbl.get(), nullptr, &raw_pilot_src, &pilot_src_size) < 0 ||
        raw_pilot_src == nullptr) {
      std::fprintf(stderr, "PhOnlineJitGetCudaSourceEx(pilot smoke) failed\n");
      return 1;
    }
    std::string pilot_smoke_src(raw_pilot_src, pilot_src_size);
    PhOnlineJitFreeCudaSource(raw_pilot_src);

    (void)CompileJitCudaSourceToPtx(
        pilot_smoke_src, false, SelectDefaultHeadlessNvrtcArch());
#ifndef _WIN32
    std::vector<uint32_t> pilot_smoke_expected(pilot_smoke_keys.size(),
                                               0xFFFFFFFFu);
    if (PhOnlineJitIndex64Batch(pilot_smoke_tbl.get(),
                                pilot_smoke_keys.data(),
                                pilot_smoke_keys.size(),
                                pilot_smoke_expected.data()) < 0) {
      std::fprintf(stderr, "PhOnlineJitIndex64Batch(pilot smoke) failed\n");
      return 1;
    }
    RunCompilerSmokeChecks(
        pilot_smoke_tbl.get(), pilot_smoke_keys, pilot_smoke_expected);
#endif
  }

  CudaDriverApi cu;
  if (!cu.Load()) {
    std::printf(
        "Headless NVRTC/NVCC/C++17 compile checks passed; skipping GPU runtime (CUDA driver library unavailable).\n");
    return kSkipReturnCode;
  }

  const CUresult init_res = cu.cuInit(0);
  if (init_res != CUDA_SUCCESS) {
    if (ShouldSkipCudaStatus(init_res)) {
      std::printf(
          "Headless compile checks passed; skipping GPU runtime (no CUDA device).\n");
      return kSkipReturnCode;
    }
    CheckCu(cu, init_res, "cuInit");
  }

  int device_count = 0;
  const CUresult count_res = cu.cuDeviceGetCount(&device_count);
  if (count_res != CUDA_SUCCESS) {
    if (ShouldSkipCudaStatus(count_res)) {
      std::printf(
          "Headless compile checks passed; skipping GPU runtime (no CUDA device).\n");
      return kSkipReturnCode;
    }
    CheckCu(cu, count_res, "cuDeviceGetCount");
  }
  if (device_count <= 0) {
    std::printf(
        "Headless compile checks passed; skipping GPU runtime (device_count == 0).\n");
    return kSkipReturnCode;
  }

  // Prefer a device that can run the solver and both lookup paths. An
  // explicit real-only build need not contain an image for device zero.
  int ordinal = -1;
  int target_arch = 0;
  bool can_solve = false;
  CUdevice device = 0;
  CUcontext cu_ctx = nullptr;
  for (int index = 0; index < device_count; ++index) {
    CUdevice candidate = 0;
    int candidate_major = 0;
    int minor = 0;
    int mode = 0;
    CheckCu(cu, cu.cuDeviceGet(&candidate, index), "cuDeviceGet");
    CheckCu(cu, cu.cuDeviceGetAttribute(
                    &mode, CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, candidate),
            "CU_DEVICE_ATTRIBUTE_COMPUTE_MODE");
    if (mode == CU_COMPUTEMODE_PROHIBITED) {
      continue;
    }
    CheckCu(cu, cu.cuDeviceGetAttribute(
                    &candidate_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    candidate),
            "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR");
    CheckCu(cu, cu.cuDeviceGetAttribute(
                    &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, candidate),
            "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR");
    const int arch = SelectNvrtcTargetArch(candidate_major, minor);
    if (arch <= 0) {
      continue;
    }

    CUcontext ctx = nullptr;
    // An exclusive GPU can run lookup alone if another process does
    // not already own it. Keep looking for a device that can run both.
    const auto retain = cu.cuDevicePrimaryCtxRetain(&ctx, candidate);
    if (retain == CUDA_ERROR_DEVICE_UNAVAILABLE ||
        retain == CUDA_ERROR_CONTEXT_ALREADY_IN_USE) {
      continue;
    }
    CheckCu(cu, retain, "cuDevicePrimaryCtxRetain");
    CheckCu(cu, cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    bool image = false;
    const int status = ProbeAotImage(&image);
    if (status != 0) {
      CheckCu(cu, cu.cuCtxSetCurrent(cu_ctx), "cuCtxSetCurrent");
      CheckCu(cu, cu.cuDevicePrimaryCtxRelease(candidate),
              "cuDevicePrimaryCtxRelease");
      if (status == kSkipReturnCode) {
        continue;
      }
      if (cu_ctx) {
        CheckCu(cu, cu.cuDevicePrimaryCtxRelease(device),
                "cuDevicePrimaryCtxRelease");
      }
      return status;
    }
    // Parity holds the lookup primary context throughout the solve.
    const bool solver = image && candidate_major >= 7 &&
                        mode == CU_COMPUTEMODE_DEFAULT;
    if (ordinal < 0 || (image && !cu.has_aot_image) || solver) {
      if (cu_ctx) {
        CheckCu(cu, cu.cuDevicePrimaryCtxRelease(device),
                "cuDevicePrimaryCtxRelease");
      }
      ordinal = index;
      device = candidate;
      can_solve = solver;
      target_arch = arch;
      cu_ctx = ctx;
      cu.has_aot_image = image;
      if (can_solve) {
        break;
      }
    } else {
      CheckCu(cu, cu.cuCtxSetCurrent(cu_ctx), "cuCtxSetCurrent");
      CheckCu(cu, cu.cuDevicePrimaryCtxRelease(candidate),
              "cuDevicePrimaryCtxRelease");
    }
  }
  if (ordinal < 0) {
    std::printf("Skipping GPU runtime: no usable device supported by NVRTC.\n");
    return kSkipReturnCode;
  }
  if (!cu.has_aot_image) {
    std::printf("No compatible AOT image. Testing PTX only.\n");
  } else if (can_solve && ordinal != 0) {
    if (PhOnlineJitSetCudaSolveOptions(
            ph_ctx.get(), ordinal, 1,
            PH_ONLINE_JIT_CUDA_DEFAULT_MAX_SOLVE_ATTEMPTS) < 0) {
      std::fprintf(stderr, "Failed to select solver device %d\n", ordinal);
      CheckCu(cu, cu.cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
      return 1;
    }
    std::printf("Testing Chm02 and AOT on device %d.\n", ordinal);
  }

  int max_smem_default = 0;
  int max_smem_optin = 0;
  CheckCu(cu,
          cu.cuDeviceGetAttribute(
              &max_smem_default,
              CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
              device),
          "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK");
  CheckCu(cu,
          cu.cuDeviceGetAttribute(
              &max_smem_optin,
              CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
              device),
          "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN");

  // 1. 32-bit tables across PowerOfTwo, Bipartite, FastRange, Assigned16 & Assigned32.
  {
    std::vector<uint32_t> keys32;
    keys32.reserve(512);
    for (uint32_t i = 1; i <= 512; ++i) {
      keys32.push_back((i * 2654435761u) ^ 0xA5A55A5Au);
    }
    std::vector<uint32_t> probes32;
    probes32.reserve(2597);
    for (size_t i = 0; i < 2597; ++i) {
      probes32.push_back(keys32[(i * 37u) % keys32.size()]);
    }

    const PH_ONLINE_JIT_CREATE_FLAGS kModes[] = {sorted, split, fast, wide};
    for (size_t m = 0; m < 4; ++m) {
      PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
      if (PhOnlineJitCreateTable32Ex(ph_ctx.get(),
                                     PhOnlineJitHashMulshrolate4RX,
                                     keys32.data(),
                                     keys32.size(),
                                     &kModes[m],
                                     &raw_tbl) < 0) {
        std::fprintf(stderr, "PhOnlineJitCreateTable32Ex failed mode=%zu\n", m);
        return 1;
      }
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          tbl(raw_tbl, &PhOnlineJitReleaseTable);

      std::vector<uint32_t> expected(probes32.size(), 0xFFFFFFFFu);
      if (PhOnlineJitIndex32Batch(
              tbl.get(), probes32.data(), probes32.size(), expected.data()) < 0) {
        std::fprintf(stderr, "PhOnlineJitIndex32Batch failed\n");
        return 1;
      }

      const std::string label_ext = "chm32_mode" + std::to_string(m) + "_ext";
      const std::string label_emb = "chm32_mode" + std::to_string(m) + "_emb";
      VerifyTableOnGpu(cu,
                       tbl.get(),
                       probes32,
                       expected,
                       true,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "return static_cast<key_type>(key & key_mask);",
                       label_ext.c_str());
      VerifyTableOnGpu(cu,
                       tbl.get(),
                       probes32,
                       expected,
                       false,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "return static_cast<key_type>(key & key_mask);",
                       label_emb.c_str());
    }

    // Verify XorShiftMultiplyRX and MultiplyXorShiftMultiplyRX across Classic
    // and FastRange modes on GPU NVRTC runtime.
    const PH_ONLINE_JIT_HASH_FUNCTION kNewHashes[] = {
        PhOnlineJitHashXorShiftMultiplyRX,
        PhOnlineJitHashMultiplyXorShiftMultiplyRX,
    };
    const PH_ONLINE_JIT_CREATE_FLAGS kNewHashModes[] = {sorted, fast};
    for (size_t h = 0; h < 2; ++h) {
      for (size_t m = 0; m < 2; ++m) {
        PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
        if (PhOnlineJitCreateTable32Ex(ph_ctx.get(),
                                       kNewHashes[h],
                                       keys32.data(),
                                       keys32.size(),
                                       &kNewHashModes[m],
                                       &raw_tbl) < 0) {
          std::fprintf(stderr,
                       "PhOnlineJitCreateTable32Ex(new_hash=%zu,m=%zu) failed\n",
                       h,
                       m);
          return 1;
        }
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            tbl(raw_tbl, &PhOnlineJitReleaseTable);

        std::vector<uint32_t> expected(probes32.size(), 0xFFFFFFFFu);
        if (PhOnlineJitIndex32Batch(
                tbl.get(), probes32.data(), probes32.size(), expected.data()) <
            0) {
          std::fprintf(stderr, "PhOnlineJitIndex32Batch(new_hash) failed\n");
          return 1;
        }

        const std::string label =
            "chm32_xshash" + std::to_string(h) + "_m" + std::to_string(m);
        VerifyTableOnGpu(cu,
                         tbl.get(),
                         probes32,
                         expected,
                         true,
                         target_arch,
                         max_smem_default,
                         max_smem_optin,
                         "return static_cast<key_type>(key & key_mask);",
                         label.c_str());
      }
    }
  }

  // 2. Downsized 64-bit table with <= 8 contiguous runs (3 separate bit-runs).
  {
    std::vector<uint64_t> keys64_runs;
    for (uint64_t i = 1; i <= 320; ++i) {
      const uint64_t r0 = (i & 0x7ULL) << 4u;
      const uint64_t r1 = ((i >> 3u) & 0x1FULL) << 22u;
      const uint64_t r2 = ((i * 13ULL) & 0xFFULL) << 48u;
      keys64_runs.push_back((1ULL << 62u) | r2 | r1 | r0);
    }
    std::sort(keys64_runs.begin(), keys64_runs.end());
    keys64_runs.erase(std::unique(keys64_runs.begin(), keys64_runs.end()),
                      keys64_runs.end());

    // Keep the random cases and replay a specific SM120 FastRange failure.
    // A shift of 23 is wider than the downsized key, so the first XOR
    // disappears and ptxas can miscompile the following high multiply.
    const uint32_t seeds[] = {0x7EFEA947u, 0xC649CF69u, 0x0C031700u};
    const struct {
      PH_ONLINE_JIT_HASH_FUNCTION hash;
      bool replay;
    } cases[] = {
        {PhOnlineJitHashMulshrolate4RX, false},
        {PhOnlineJitHashXorShiftMultiplyRX, false},
        {PhOnlineJitHashXorShiftMultiplyRX, true},
    };
    for (const auto &cfg : cases) {
      if (cfg.replay &&
          PhOnlineJitSetCreateSeeds(ph_ctx.get(), seeds, 3u) < 0) {
        std::fprintf(stderr, "Failed to set FastRange regression seeds\n");
        return 1;
      }
      PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
      PH_ONLINE_JIT_CREATE_FLAGS keys_sorted{};
      keys_sorted.KeysAreSorted = 1;
      keys_sorted.FastRange = 1;
      if (PhOnlineJitCreateTable64Ex(ph_ctx.get(),
                                     cfg.hash,
                                     keys64_runs.data(),
                                     keys64_runs.size(),
                                     &keys_sorted,
                                     &raw_tbl) < 0) {
        std::fprintf(stderr, "PhOnlineJitCreateTable64Ex(runs) failed\n");
        return 1;
      }
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          tbl(raw_tbl, &PhOnlineJitReleaseTable);

      if (cfg.replay &&
          PhOnlineJitSetCreateSeeds(ph_ctx.get(), nullptr, 0u) < 0) {
        std::fprintf(stderr, "Failed to clear FastRange regression seeds\n");
        return 1;
      }

      PH_ONLINE_JIT_TABLE_INFO info = {};
      if (PhOnlineJitGetTableInfo(tbl.get(), &info) < 0 ||
          info.DownsizeBitmap == 0ULL) {
        std::fprintf(stderr,
                     "Expected non-zero DownsizeBitmap for bit-runs case\n");
        return 1;
      }
      // Only the middle bytes of Seed3 supply shifts to this hash.
      constexpr uint32_t shift_mask = 0x00FFFF00u;
      if (cfg.replay &&
          (info.Seed1 != seeds[0] || info.Seed2 != seeds[1] ||
           (info.Seed3 & shift_mask) != (seeds[2] & shift_mask) ||
           info.HashMask != 288u)) {
        std::fprintf(stderr, "Unexpected FastRange replay parameters\n");
        return 1;
      }

      std::vector<uint64_t> probes;
      probes.reserve(2597);
      for (size_t i = 0; i < 2597; ++i) {
        probes.push_back(keys64_runs[(i * 29u) % keys64_runs.size()]);
      }
      std::vector<uint32_t> expected(probes.size(), 0xFFFFFFFFu);
      if (PhOnlineJitIndex64Batch(
              tbl.get(), probes.data(), probes.size(), expected.data()) < 0) {
        std::fprintf(stderr, "PhOnlineJitIndex64Batch(runs) failed\n");
        return 1;
      }
      VerifyTableOnGpu(cu,
                       tbl.get(),
                       probes,
                       expected,
                       true,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "uint64_t result =",
                       cfg.replay ? "chm64_replay_ext" : "chm64_bitruns_ext");
      VerifyTableOnGpu(cu,
                       tbl.get(),
                       probes,
                       expected,
                       false,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "uint64_t result =",
                       cfg.replay ? "chm64_replay_emb" : "chm64_bitruns_emb");
    }
  }

  // 3. Downsized 64-bit table with > 8 scattered runs (12 non-adjacent bits ->
  // 6-stage parallel-prefix PEXT path).
  {
    auto spread12 = [](uint32_t v) -> uint64_t {
      uint64_t out = (1ULL << 60u);
      for (unsigned b = 0; b < 12u; ++b) {
        if ((v >> b) & 1u) {
          out |= (1ULL << (b * 4u));
        }
      }
      return out;
    };
    std::vector<uint64_t> keys64_pext;
    for (uint32_t i = 1; i <= 400; ++i) {
      keys64_pext.push_back(spread12((i * 97u) & 0xFFFu));
    }
    std::sort(keys64_pext.begin(), keys64_pext.end());
    keys64_pext.erase(std::unique(keys64_pext.begin(), keys64_pext.end()),
                      keys64_pext.end());

    PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
    PH_ONLINE_JIT_CREATE_FLAGS keys_sorted{};
    keys_sorted.KeysAreSorted = 1;
    keys_sorted.Bipartite = 1;
    if (PhOnlineJitCreateTable64Ex(ph_ctx.get(),
                                   PhOnlineJitHashMulshrolate4RX,
                                   keys64_pext.data(),
                                   keys64_pext.size(),
                                   &keys_sorted,
                                   &raw_tbl) < 0) {
      std::fprintf(stderr, "PhOnlineJitCreateTable64Ex(pext) failed\n");
      return 1;
    }
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)> tbl(
        raw_tbl, &PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_TABLE_INFO info = {};
    if (PhOnlineJitGetTableInfo(tbl.get(), &info) < 0 ||
        info.DownsizeBitmap == 0ULL) {
      std::fprintf(stderr,
                   "Expected non-zero DownsizeBitmap for 6-stage PEXT case\n");
      return 1;
    }

    std::vector<uint64_t> probes;
    probes.reserve(2597);
    for (size_t i = 0; i < 2597; ++i) {
      probes.push_back(keys64_pext[(i * 41u) % keys64_pext.size()]);
    }
    std::vector<uint32_t> expected(probes.size(), 0xFFFFFFFFu);
    if (PhOnlineJitIndex64Batch(
            tbl.get(), probes.data(), probes.size(), expected.data()) < 0) {
      std::fprintf(stderr, "PhOnlineJitIndex64Batch(pext) failed\n");
      return 1;
    }
    VerifyTableOnGpu(cu,
                     tbl.get(),
                     probes,
                     expected,
                     true,
                     target_arch,
                     max_smem_default,
                     max_smem_optin,
                     "x = (x ^ t) | (t >>",
                     "chm64_pext6stage_ext");
    VerifyTableOnGpu(cu,
                     tbl.get(),
                     probes,
                     expected,
                     false,
                     target_arch,
                     max_smem_default,
                     max_smem_optin,
                     "x = (x ^ t) | (t >>",
                     "chm64_pext6stage_emb");
  }

  // 4. 32-bit PilotMphf (including literal key 0 and UINT32_MAX).
  {
    std::vector<uint32_t> pilot32_keys;
    pilot32_keys.reserve(1024);
    pilot32_keys.push_back(0u);
    pilot32_keys.push_back(0xFFFFFFFFu);
    for (uint32_t i = 1; pilot32_keys.size() < 1024; ++i) {
      const uint32_t k = (i * 2654435761u) ^ 0x3C6EF372u;
      if (k != 0u && k != 0xFFFFFFFFu) {
        pilot32_keys.push_back(k);
      }
    }

    PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
    if (PhOnlineJitCreateTable32Ex(ph_ctx.get(),
                                   PhOnlineJitHashMulshrolate4RX,
                                   pilot32_keys.data(),
                                   pilot32_keys.size(),
                                   &pilot,
                                   &raw_tbl) < 0) {
      std::fprintf(stderr, "PhOnlineJitCreateTable32Ex(pilot32) failed\n");
      return 1;
    }
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)> tbl(
        raw_tbl, &PhOnlineJitReleaseTable);

    std::vector<uint32_t> probes;
    probes.reserve(3119);
    for (size_t i = 0; i < 3119; ++i) {
      probes.push_back(pilot32_keys[(i * 43u) % pilot32_keys.size()]);
    }
    std::vector<uint32_t> expected(probes.size(), 0xFFFFFFFFu);
    if (PhOnlineJitIndex32Batch(
            tbl.get(), probes.data(), probes.size(), expected.data()) < 0) {
      std::fprintf(stderr, "PhOnlineJitIndex32Batch(pilot32) failed\n");
      return 1;
    }
    VerifyTableOnGpu(cu,
                     tbl.get(),
                     probes,
                     expected,
                     true,
                     target_arch,
                     max_smem_default,
                     max_smem_optin,
                     "__umul64hi(a, coeff)",
                     "pilot32_ext");
    VerifyTableOnGpu(cu,
                     tbl.get(),
                     probes,
                     expected,
                     false,
                     target_arch,
                     max_smem_default,
                     max_smem_optin,
                     "__umul64hi(a, coeff)",
                     "pilot32_emb");
  }

  // 5. Full-width non-downsized 64-bit PilotMphf:
  //    - Single-part N=2048 (embedded & external)
  //    - Multi-part N=262,144 (NumParts == 2, ~85 KiB packed Remap+Pilots ->
  //      exercises multi-part shard routing, overflow-hole remap loads, and
  //      opt-in dynamic CTA smem lookup across all 262,144 keys!).
  {
    auto mix64 = [](uint64_t x) -> uint64_t {
      x ^= x >> 30u;
      x *= 0xBF58476D1CE4E5B9ULL;
      x ^= x >> 27u;
      x *= 0x94D049BB133111EBULL;
      x ^= x >> 31u;
      return x;
    };
    std::vector<uint64_t> master64;
    master64.reserve(262144);
    master64.push_back(0ULL);
    master64.push_back(0xFFFFFFFFFFFFFFFFULL);
    for (uint64_t i = 1; master64.size() < 262144; ++i) {
      const uint64_t k = mix64(i);
      if (k != 0ULL && k != 0xFFFFFFFFFFFFFFFFULL) {
        master64.push_back(k);
      }
    }

    // Single-part N=2048 (both external and embedded).
    {
      PH_ONLINE_JIT_TABLE *raw_t2k = nullptr;
      if (PhOnlineJitCreateTable64Ex(ph_ctx.get(),
                                     PhOnlineJitHashMulshrolate4RX,
                                     master64.data(),
                                     2048,
                                     &pilot,
                                     &raw_t2k) < 0) {
        std::fprintf(stderr, "PhOnlineJitCreateTable64Ex(pilot64_2k) failed\n");
        return 1;
      }
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          t2k(raw_t2k, &PhOnlineJitReleaseTable);

      std::vector<uint64_t> probes(master64.begin(), master64.begin() + 2048);
      for (size_t i = 0; i < 777; ++i) {
        probes.push_back(master64[(i * 53u) % 2048]);
      }
      std::vector<uint32_t> expected(probes.size(), 0xFFFFFFFFu);
      if (PhOnlineJitIndex64Batch(
              t2k.get(), probes.data(), probes.size(), expected.data()) < 0) {
        std::fprintf(stderr, "PhOnlineJitIndex64Batch(pilot64_2k) failed\n");
        return 1;
      }
      VerifyTableOnGpu(cu,
                       t2k.get(),
                       probes,
                       expected,
                       true,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "inline constexpr uint32_t algorithm_id = 100u;",
                       "pilot64_2k_ext");
      VerifyTableOnGpu(cu,
                       t2k.get(),
                       probes,
                       expected,
                       false,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "inline constexpr uint32_t algorithm_id = 100u;",
                       "pilot64_2k_emb");
    }

    // Multi-part N=262,144 (NumParts == 2, ~85 KiB packed Remap+Pilots,
    // exercises all 262,144 keys including overflow remap slots in both global
    // and opt-in dynamic CTA smem!).
    {
      (void)PhOnlineJitSetMaxConcurrency(ph_ctx.get(), 4u);
      PH_ONLINE_JIT_TABLE *raw_t256k = nullptr;
      if (PhOnlineJitCreateTable64Ex(ph_ctx.get(),
                                     PhOnlineJitHashMulshrolate4RX,
                                     master64.data(),
                                     master64.size(),
                                     &pilot,
                                     &raw_t256k) < 0) {
        std::fprintf(stderr, "PhOnlineJitCreateTable64Ex(pilot64_256k) failed\n");
        return 1;
      }
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          t256k(raw_t256k, &PhOnlineJitReleaseTable);

      std::vector<uint32_t> expected(master64.size(), 0xFFFFFFFFu);
      if (PhOnlineJitIndex64Batch(
              t256k.get(), master64.data(), master64.size(), expected.data()) <
          0) {
        std::fprintf(stderr, "PhOnlineJitIndex64Batch(pilot64_256k) failed\n");
        return 1;
      }
      VerifyTableOnGpu(cu,
                       t256k.get(),
                       master64,
                       expected,
                       true,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "if constexpr (num_parts == 1u)",
                       "pilot64_256k_multipart_ext",
                       true);
      VerifyTableOnGpu(cu,
                       t256k.get(),
                       master64,
                       expected,
                       false,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "if constexpr (num_parts == 1u)",
                       "pilot64_256k_multipart_emb");
    }
  }

  // Exercise the same table with CPU, generated PTX and precompiled CUDA
  // lookups. The odd count crosses an entire 128 x 4 tile by one item.
  {
    std::vector<uint32_t> keys32;
    std::vector<uint64_t> runs, scattered, full;
    for (uint32_t i = 0; i < 513; ++i) {
      const auto value = (i * 2654435761u) & 0x7FFFFFFFu;
      keys32.push_back(value);
      runs.push_back((uint64_t{value & 0xFFFF0000u} << 32) | (value & 0xFFFFu));
      uint64_t spread = 0;
      for (unsigned bit = 0; bit < 31; ++bit) {
        spread |= uint64_t{(value >> bit) & 1u} << (2u * bit);
      }
      scattered.push_back(spread);
      full.push_back((uint64_t{value} << 32) | (i * 0x85EBCA6Bu));
    }

    auto verify = [&](const auto &keys, PH_ONLINE_JIT_HASH_FUNCTION hash,
                      const PH_ONLINE_JIT_CREATE_FLAGS &flags, uint32_t downsize,
                      uint32_t run_count = 0,
                      const std::vector<PH_KEY128> *pairs = nullptr) {
      using Key = typename std::decay_t<decltype(keys)>::value_type;
      PH_ONLINE_JIT_TABLE *raw = nullptr;
      const auto label = "hash=" + std::to_string(hash) +
                         " flags=" + std::to_string(FlagWord(flags)) +
                         " width=" + std::to_string(sizeof(Key)) +
                         " downsize=" + std::to_string(downsize) +
                         " runs=" + std::to_string(run_count);
      int32_t hr;
      if (pairs) {
        hr = PhOnlineJitCreateTable128Ex(ph_ctx.get(), hash, pairs->data(),
                                         pairs->size(), &flags, &raw);
      } else if constexpr (sizeof(Key) == 4) {
        hr = PhOnlineJitCreateTable32Ex(ph_ctx.get(), hash, keys.data(),
                                        keys.size(), &flags, &raw);
      } else {
        hr = PhOnlineJitCreateTable64Ex(ph_ctx.get(), hash, keys.data(),
                                        keys.size(), &flags, &raw);
      }
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          table(raw, &PhOnlineJitReleaseTable);
      PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR descriptor{};
      descriptor.SizeOfStruct = sizeof(descriptor);
      if (hr < 0 || !raw ||
          PhOnlineJitGetCudaTableDescriptor(raw, &descriptor) < 0 ||
          descriptor.Info.HashFunctionId != hash ||
          descriptor.DownsizeMode != downsize ||
          descriptor.RunCount != run_count) {
        std::fprintf(stderr, "[%s] create/descriptor failed hr=0x%08x\n",
                     label.c_str(), static_cast<uint32_t>(hr));
        std::exit(1);
      }
      std::vector<uint32_t> expected(keys.size());
      if (pairs) {
        hr = PhOnlineJitFind128Batch(raw, pairs->data(), pairs->size(),
                                     expected.data());
      } else if constexpr (sizeof(Key) == 4) {
        hr = PhOnlineJitIndex32Batch(raw, keys.data(), keys.size(), expected.data());
      } else {
        hr = PhOnlineJitIndex64Batch(raw, keys.data(), keys.size(), expected.data());
      }
      if (hr < 0) {
        std::fprintf(stderr, "[%s] CPU lookup failed\n", label.c_str());
        std::exit(1);
      }
      auto check_context = [&]() {
        CUcontext current = nullptr;
        CheckCu(cu, cu.cuCtxGetCurrent(&current), "cuCtxGetCurrent");
        if (current != cu_ctx) {
          std::fprintf(stderr, "[%s] caller CUDA context changed\n", label.c_str());
          std::exit(1);
        }
      };
      check_context();
      VerifyTableOnGpu(cu, raw, keys, expected, true, target_arch,
                       max_smem_default, max_smem_optin, nullptr, label.c_str(), true);
      table.reset();
      check_context();
    };

    // Zero is a self-loop in the non-bipartite graph.
    auto nonzero = keys32;
    nonzero[0] = 1;
    // The single zero key has no bits to extract, even at 64-bit width.
    verify(std::vector<uint64_t>{0}, PhOnlineJitHashMulshrolate4RX,
           split,
           PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS, 0);
    // Separate the 31 source bits into contiguous runs with gaps of
    // eight bits. The two-run fixture below covers every hash.
    for (unsigned count : {1u, 3u, 4u}) {
      std::vector<uint64_t> packed;
      for (auto key : nonzero) {
        uint64_t value = 0;
        for (unsigned bit = 0; bit < 31; ++bit) {
          const unsigned shift = 8 * (1 + bit * count / 31);
          value |= uint64_t{(key >> bit) & 1u} << (bit + shift);
        }
        packed.push_back(value);
      }
      verify(packed, PhOnlineJitHashMulshrolate4RX, sorted,
             PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS, count);
    }
    // NVRTC kernels consume the projected 32-bit words. Use the original
    // pairs for the CPU oracle, including bits from both 64-bit halves.
    std::vector<PH_KEY128> pairs;
    for (auto key : keys32) {
      pairs.push_back({uint64_t(key & 0xffffu) << 32, uint64_t(key >> 16) << 32});
    }
    std::vector<uint32_t> projected(pairs.size());
    PH_DOWNSIZE_PLAN128 plan{};
    if (PhDownsizeKeys128(ph_ctx.get(), pairs.data(), pairs.size(), 32, &plan,
                          projected.data()) < 0) {
      return 1;
    }
    for (auto hash : {PhOnlineJitHashMultiplyShiftR, PhOnlineJitHashMultiplyShiftRX,
                      PhOnlineJitHashMulshrolate2RX, PhOnlineJitHashMulshrolate4RX,
                      PhOnlineJitHashXorShiftMultiplyRX,
                      PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
      for (auto solve : {false, true}) {
        if (solve && !can_solve) {
          continue;
        }
        auto mode = sorted;
        mode.CudaSolve = solve;
        verify(nonzero, hash, mode, PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE);
        mode.Bipartite = 1;
        verify(runs, hash, mode, PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS, 2);
        mode.Bipartite = 0;
        mode.FastRange = 1;
        if (solve) {
          verify(keys32, hash, mode, PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE);
        }
        mode.NoAssigned16 = 1;
        verify(scattered, hash, mode, PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX, 31);
      }
      if (PhOnlineJitSetFastRangeOptions(ph_ctx.get(), 0.5, 2.5, 0) < 0) {
        return 1;
      }
      for (bool width : {false, true}) {
        auto mode = sorted;
        mode.NoAssigned16 = width;
        verify(keys32, hash, mode, PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE);
        verify(runs, hash, mode, PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS, 2);
        verify(projected, hash, mode, PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE,
               0, &pairs);
      }
      if (PhOnlineJitSetFastRangeOptions(ph_ctx.get(), 0, 0, 0) < 0) {
        return 1;
      }
      verify(keys32, hash, pilot, PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE);
      verify(full, hash, pilot, PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE);
    }
  }

  CheckCu(cu, cu.cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
  if (!cu.has_aot_image) {
    std::printf("PTX checks passed. Skipping precompiled GPU tests.\n");
    return kSkipReturnCode;
  }
  std::printf("ok\n");
  return 0;
}
