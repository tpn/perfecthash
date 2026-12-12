#include <PerfectHash/PerfectHashOnlineJit.h>

#include <cuda.h>
#include <nvrtc.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kSkipReturnCode = 77;

bool ShouldSkipCudaStatus(CUresult res) {
  return res == CUDA_ERROR_NO_DEVICE ||
         res == CUDA_ERROR_STUB_LIBRARY ||
         res == CUDA_ERROR_NOT_INITIALIZED;
}

void CheckCu(CUresult res, const char *what) {
  if (res != CUDA_SUCCESS) {
    const char *name = nullptr;
    const char *desc = nullptr;
    cuGetErrorName(res, &name);
    cuGetErrorString(res, &desc);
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

int SelectNvrtcTargetArch(int device_major, int device_minor) {
  const int device_arch = device_major * 10 + device_minor;
  int num_archs = 0;
  if (nvrtcGetNumSupportedArchs(&num_archs) != NVRTC_SUCCESS ||
      num_archs <= 0) {
    return device_arch;
  }
  std::vector<int> archs(static_cast<size_t>(num_archs), 0);
  if (nvrtcGetSupportedArchs(archs.data()) != NVRTC_SUCCESS) {
    return device_arch;
  }
  int best = 0;
  for (int arch : archs) {
    if (arch <= device_arch && arch > best) {
      best = arch;
    }
  }
  return (best > 0) ? best : archs.front();
}

struct CompiledModule {
  CUmodule module = nullptr;
  CUfunction index_fn = nullptr;
  CUfunction smem_fn = nullptr;
  CUfunction generic_smem_caller_fn = nullptr;

  ~CompiledModule() {
    if (module != nullptr) {
      cuModuleUnload(module);
    }
  }
};

void CompileJitCudaSource(const std::string &base_source,
                          bool omit_table_data,
                          int target_arch,
                          CompiledModule *out) {
  // Append an explicit caller kernel that stages the table into __shared__
  // memory using a 2D CTA and invokes generic `index_from_key(key, smem_ptr)`
  // directly (regression guard ensuring `index_from_key` never emits
  // `ld.global.nc` on shared-memory pointers).
  std::string source = base_source;
  source += "\nextern \"C\" __global__ void test_generic_smem_caller_kernel(\n"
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

  const char *header_names[] = {"stddef.h", "stdint.h"};
  const char *header_sources[] = {
      "using size_t = decltype(sizeof(0));\n",
      "using uint8_t = unsigned char;\n"
      "using uint16_t = unsigned short;\n"
      "using uint32_t = unsigned int;\n"
      "using uint64_t = unsigned long long;\n",
  };

  nvrtcProgram prog = nullptr;
  CheckNvrtc(nvrtcCreateProgram(&prog,
                                source.c_str(),
                                "online_jit_cuda_runtime_test.cu",
                                2,
                                header_sources,
                                header_names),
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
  std::string ptx(ptx_size, '\0');
  CheckNvrtc(nvrtcGetPTX(prog, ptx.data()), "nvrtcGetPTX");

  const char *lowered_index = nullptr;
  const char *lowered_smem = nullptr;
  CheckNvrtc(nvrtcGetLoweredName(prog, kIndexExpr, &lowered_index),
             "nvrtcGetLoweredName(index_kernel)");
  CheckNvrtc(nvrtcGetLoweredName(prog, kSmemExpr, &lowered_smem),
             "nvrtcGetLoweredName(index_smem_kernel)");
  const std::string index_symbol = lowered_index;
  const std::string smem_symbol = lowered_smem;

  CheckNvrtc(nvrtcDestroyProgram(&prog), "nvrtcDestroyProgram");

  CheckCu(cuModuleLoadData(&out->module, ptx.data()), "cuModuleLoadData");
  CheckCu(cuModuleGetFunction(&out->index_fn, out->module, index_symbol.c_str()),
          "cuModuleGetFunction(index_kernel)");
  CheckCu(cuModuleGetFunction(&out->smem_fn, out->module, smem_symbol.c_str()),
          "cuModuleGetFunction(index_smem_kernel)");
  CheckCu(cuModuleGetFunction(&out->generic_smem_caller_fn,
                              out->module,
                              "test_generic_smem_caller_kernel"),
          "cuModuleGetFunction(test_generic_smem_caller_kernel)");
}

template <typename KeyT>
void VerifyTableOnGpu(PH_ONLINE_JIT_TABLE *table,
                      const std::vector<KeyT> &probe_keys,
                      const std::vector<uint32_t> &expected,
                      bool omit_table_data,
                      int target_arch,
                      int max_smem_default,
                      int max_smem_optin,
                      const char *expected_source_token,
                      const char *case_label) {
  const uint32_t src_flags =
      omit_table_data ? PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA : 0u;
  char *raw_src = nullptr;
  size_t src_size = 0;
  if (PhOnlineJitGetCudaSourceEx(table, src_flags, &raw_src, &src_size) < 0 ||
      raw_src == nullptr) {
    std::fprintf(stderr, "PhOnlineJitGetCudaSourceEx failed for %s\n", case_label);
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
    std::fprintf(stderr, "PhOnlineJitGetCudaTableData failed for %s\n", case_label);
    std::exit(1);
  }
  std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)> table_guard(
      host_table_data, &PhOnlineJitFreeCudaTableData);

  CompiledModule mod;
  CompileJitCudaSource(cuda_source, omit_table_data, target_arch, &mod);

  const size_t count = probe_keys.size();
  const size_t keys_bytes = count * sizeof(KeyT);
  const size_t out_bytes = count * sizeof(uint32_t);

  CUdeviceptr d_keys = 0;
  CUdeviceptr d_table = 0;
  CUdeviceptr d_out = 0;
  CheckCu(cuMemAlloc(&d_keys, keys_bytes), "cuMemAlloc(d_keys)");
  CheckCu(cuMemAlloc(&d_out, out_bytes), "cuMemAlloc(d_out)");
  CheckCu(cuMemcpyHtoD(d_keys, probe_keys.data(), keys_bytes),
          "cuMemcpyHtoD(d_keys)");
  if (omit_table_data && table_bytes > 0) {
    CheckCu(cuMemAlloc(&d_table, table_bytes), "cuMemAlloc(d_table)");
    CheckCu(cuMemcpyHtoD(d_table, host_table_data, table_bytes),
            "cuMemcpyHtoD(d_table)");
  }

  const unsigned int threads = 128u;
  const unsigned int blocks = 2u;
  size_t count_arg = count;

  CheckCu(cuMemsetD32(d_out, 0xDEADBEEFu, count), "cuMemsetD32(index)");
  if (omit_table_data) {
    void *args[] = {&d_keys, &d_table, &d_out, &count_arg};
    CheckCu(cuLaunchKernel(mod.index_fn,
                           blocks, 1, 1,
                           threads, 1, 1,
                           0, nullptr, args, nullptr),
            "cuLaunchKernel(index_fn, external)");
  } else {
    void *args[] = {&d_keys, &d_out, &count_arg};
    CheckCu(cuLaunchKernel(mod.index_fn,
                           blocks, 1, 1,
                           threads, 1, 1,
                           0, nullptr, args, nullptr),
            "cuLaunchKernel(index_fn, embedded)");
  }
  CheckCu(cuCtxSynchronize(), "cuCtxSynchronize(index_fn)");

  std::vector<uint32_t> actual(count, 0xFFFFFFFFu);
  CheckCu(cuMemcpyDtoH(actual.data(), d_out, out_bytes),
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

  const size_t smem_alloc = (table_bytes + 7u) & ~static_cast<size_t>(7u);
  const size_t smem_limit = static_cast<size_t>(
      std::max(max_smem_default, max_smem_optin));
  if (table_bytes > 0 && smem_alloc <= smem_limit) {
    if (smem_alloc > static_cast<size_t>(max_smem_default)) {
      CheckCu(cuFuncSetAttribute(
                  mod.smem_fn,
                  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                  static_cast<int>(smem_alloc)),
              "cuFuncSetAttribute(smem_fn)");
      CheckCu(cuFuncSetAttribute(
                  mod.generic_smem_caller_fn,
                  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                  static_cast<int>(smem_alloc)),
              "cuFuncSetAttribute(generic_smem_caller_fn)");
    }

    // 1. Verify under-allocated (0-byte) dynamic shared memory launch safely
    // writes 0xFFFFFFFFu without out-of-bounds shared-memory writes.
    CheckCu(cuMemsetD32(d_out, 0x12345678u, count), "cuMemsetD32(smem_zero)");
    if (omit_table_data) {
      void *args[] = {&d_keys, &d_table, &d_out, &count_arg};
      CheckCu(cuLaunchKernel(mod.smem_fn,
                             2u, 1, 1,
                             threads, 1, 1,
                             0u, nullptr, args, nullptr),
              "cuLaunchKernel(smem_fn, 0-byte guard)");
    } else {
      void *args[] = {&d_keys, &d_out, &count_arg};
      CheckCu(cuLaunchKernel(mod.smem_fn,
                             2u, 1, 1,
                             threads, 1, 1,
                             0u, nullptr, args, nullptr),
              "cuLaunchKernel(smem_fn, 0-byte guard)");
    }
    CheckCu(cuCtxSynchronize(), "cuCtxSynchronize(smem_fn 0-byte guard)");
    CheckCu(cuMemcpyDtoH(actual.data(), d_out, out_bytes),
            "cuMemcpyDtoH(smem_fn 0-byte guard)");
    for (size_t i = 0; i < count; ++i) {
      if (actual[i] != 0xFFFFFFFFu) {
        std::fprintf(stderr,
                     "[%s] 0-byte smem guard failed at %zu: got 0x%08x\n",
                     case_label,
                     i,
                     actual[i]);
        std::exit(1);
      }
    }

    // 2. Verify both compact grid-stride (2 blocks) and over-provisioned
    // idle-CTA early-exit (8 blocks) launches, refilling d_out with sentinel
    // BEFORE EACH launch so no pass can inherit prior results.
    for (unsigned int smem_blocks : {2u, 8u}) {
      CheckCu(cuMemsetD32(d_out, 0xCAFEBABEu, count), "cuMemsetD32(smem)");
      if (omit_table_data) {
        void *args[] = {&d_keys, &d_table, &d_out, &count_arg};
        CheckCu(cuLaunchKernel(mod.smem_fn,
                               smem_blocks, 1, 1,
                               threads, 1, 1,
                               static_cast<unsigned int>(smem_alloc),
                               nullptr, args, nullptr),
                "cuLaunchKernel(smem_fn, external)");
      } else {
        void *args[] = {&d_keys, &d_out, &count_arg};
        CheckCu(cuLaunchKernel(mod.smem_fn,
                               smem_blocks, 1, 1,
                               threads, 1, 1,
                               static_cast<unsigned int>(smem_alloc),
                               nullptr, args, nullptr),
                "cuLaunchKernel(smem_fn, embedded)");
      }
      CheckCu(cuCtxSynchronize(), "cuCtxSynchronize(smem_fn)");

      std::fill(actual.begin(), actual.end(), 0xFFFFFFFFu);
      CheckCu(cuMemcpyDtoH(actual.data(), d_out, out_bytes),
              "cuMemcpyDtoH(smem_fn)");
      for (size_t i = 0; i < count; ++i) {
        if (actual[i] != expected[i]) {
          std::fprintf(
              stderr,
              "[%s] index_smem_kernel(blocks=%u) mismatch at %zu: got %u expected %u\n",
              case_label,
              smem_blocks,
              i,
              actual[i],
              expected[i]);
          std::exit(1);
        }
      }
    }

    // 3. Verify 2D CTA (dim3(32, 4, 1)) staging via `load_table_to_smem` +
    // generic `index_from_key(key, smem_tbl)` caller.
    CheckCu(cuMemsetD32(d_out, 0xFEEDFACEu, count),
            "cuMemsetD32(generic_smem_caller)");
    if (omit_table_data) {
      void *args[] = {&d_keys, &d_table, &d_out, &count_arg};
      CheckCu(cuLaunchKernel(mod.generic_smem_caller_fn,
                             4u, 1, 1,
                             32u, 4u, 1,
                             static_cast<unsigned int>(smem_alloc),
                             nullptr, args, nullptr),
              "cuLaunchKernel(generic_smem_caller_fn, external)");
    } else {
      void *args[] = {&d_keys, &d_out, &count_arg};
      CheckCu(cuLaunchKernel(mod.generic_smem_caller_fn,
                             4u, 1, 1,
                             32u, 4u, 1,
                             static_cast<unsigned int>(smem_alloc),
                             nullptr, args, nullptr),
              "cuLaunchKernel(generic_smem_caller_fn, embedded)");
    }
    CheckCu(cuCtxSynchronize(), "cuCtxSynchronize(generic_smem_caller_fn)");
    std::fill(actual.begin(), actual.end(), 0xFFFFFFFFu);
    CheckCu(cuMemcpyDtoH(actual.data(), d_out, out_bytes),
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

  if (d_table != 0) {
    CheckCu(cuMemFree(d_table), "cuMemFree(d_table)");
  }
  CheckCu(cuMemFree(d_out), "cuMemFree(d_out)");
  CheckCu(cuMemFree(d_keys), "cuMemFree(d_keys)");
}

}  // namespace

int main() {
  const CUresult init_res = cuInit(0);
  if (init_res != CUDA_SUCCESS) {
    if (ShouldSkipCudaStatus(init_res)) {
      std::printf("Skipping CUDA NVRTC runtime test: no CUDA driver/device.\n");
      return kSkipReturnCode;
    }
    CheckCu(init_res, "cuInit");
  }

  int device_count = 0;
  const CUresult count_res = cuDeviceGetCount(&device_count);
  if (count_res != CUDA_SUCCESS) {
    if (ShouldSkipCudaStatus(count_res)) {
      std::printf("Skipping CUDA NVRTC runtime test: no CUDA device.\n");
      return kSkipReturnCode;
    }
    CheckCu(count_res, "cuDeviceGetCount");
  }
  if (device_count <= 0) {
    std::printf("Skipping CUDA NVRTC runtime test: device_count == 0.\n");
    return kSkipReturnCode;
  }

  CUdevice device = 0;
  CheckCu(cuDeviceGet(&device, 0), "cuDeviceGet");
  int major = 0;
  int minor = 0;
  int max_smem_default = 0;
  int max_smem_optin = 0;
  CheckCu(cuDeviceGetAttribute(
              &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
          "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR");
  CheckCu(cuDeviceGetAttribute(
              &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
          "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR");
  CheckCu(cuDeviceGetAttribute(
              &max_smem_default,
              CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
              device),
          "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK");
  CheckCu(cuDeviceGetAttribute(
              &max_smem_optin,
              CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
              device),
          "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN");

  const int target_arch = SelectNvrtcTargetArch(major, minor);

  CUcontext cu_ctx = nullptr;
  CheckCu(cuDevicePrimaryCtxRetain(&cu_ctx, device),
          "cuDevicePrimaryCtxRetain");
  CheckCu(cuCtxSetCurrent(cu_ctx), "cuCtxSetCurrent");

  PH_ONLINE_JIT_CONTEXT *raw_ph_ctx = nullptr;
  if (PhOnlineJitOpen(&raw_ph_ctx) < 0 || raw_ph_ctx == nullptr) {
    std::fprintf(stderr, "PhOnlineJitOpen failed\n");
    return 1;
  }
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)> ph_ctx(
      raw_ph_ctx, &PhOnlineJitClose);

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

    const uint32_t kModes[] = {
        PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS,
        PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS | PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE,
        PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS | PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE,
        PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS |
            PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE |
            PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16,
    };
    for (size_t m = 0; m < 4; ++m) {
      PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
      if (PhOnlineJitCreateTable32Ex(ph_ctx.get(),
                                     PhOnlineJitHashMulshrolate4RX,
                                     keys32.data(),
                                     keys32.size(),
                                     kModes[m],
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
      VerifyTableOnGpu(tbl.get(),
                       probes32,
                       expected,
                       true,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "return static_cast<key_type>(key & key_mask);",
                       label_ext.c_str());
      VerifyTableOnGpu(tbl.get(),
                       probes32,
                       expected,
                       false,
                       target_arch,
                       max_smem_default,
                       max_smem_optin,
                       "return static_cast<key_type>(key & key_mask);",
                       label_emb.c_str());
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

    PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
    if (PhOnlineJitCreateTable64Ex(ph_ctx.get(),
                                   PhOnlineJitHashMulshrolate3RX,
                                   keys64_runs.data(),
                                   keys64_runs.size(),
                                   PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED |
                                       PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE,
                                   &raw_tbl) < 0) {
      std::fprintf(stderr, "PhOnlineJitCreateTable64Ex(runs) failed\n");
      return 1;
    }
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)> tbl(
        raw_tbl, &PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_TABLE_INFO info = {};
    if (PhOnlineJitGetTableInfo(tbl.get(), &info) < 0 ||
        info.DownsizeBitmap == 0ULL) {
      std::fprintf(stderr, "Expected non-zero DownsizeBitmap for bit-runs case\n");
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
    VerifyTableOnGpu(tbl.get(),
                     probes,
                     expected,
                     true,
                     target_arch,
                     max_smem_default,
                     max_smem_optin,
                     "uint64_t result =",
                     "chm64_bitruns_ext");
    VerifyTableOnGpu(tbl.get(),
                     probes,
                     expected,
                     false,
                     target_arch,
                     max_smem_default,
                     max_smem_optin,
                     "uint64_t result =",
                     "chm64_bitruns_emb");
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
    if (PhOnlineJitCreateTable64Ex(ph_ctx.get(),
                                   PhOnlineJitHashMulshrolate4RX,
                                   keys64_pext.data(),
                                   keys64_pext.size(),
                                   PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED |
                                       PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE,
                                   &raw_tbl) < 0) {
      std::fprintf(stderr, "PhOnlineJitCreateTable64Ex(pext) failed\n");
      return 1;
    }
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)> tbl(
        raw_tbl, &PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_TABLE_INFO info = {};
    if (PhOnlineJitGetTableInfo(tbl.get(), &info) < 0 ||
        info.DownsizeBitmap == 0ULL) {
      std::fprintf(stderr, "Expected non-zero DownsizeBitmap for 6-stage PEXT case\n");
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
    VerifyTableOnGpu(tbl.get(),
                     probes,
                     expected,
                     true,
                     target_arch,
                     max_smem_default,
                     max_smem_optin,
                     "x = (x ^ t) | (t >>",
                     "chm64_pext6stage_ext");
    VerifyTableOnGpu(tbl.get(),
                     probes,
                     expected,
                     false,
                     target_arch,
                     max_smem_default,
                     max_smem_optin,
                     "x = (x ^ t) | (t >>",
                     "chm64_pext6stage_emb");
  }

  CheckCu(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
  std::printf("ok\n");
  return 0;
}
