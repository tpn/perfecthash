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

struct CompiledModule {
  CUmodule module = nullptr;
  CUfunction index_fn = nullptr;
  CUfunction smem_fn = nullptr;

  ~CompiledModule() {
    if (module != nullptr) {
      cuModuleUnload(module);
    }
  }
};

void CompileJitCudaSource(const std::string &source,
                          int major,
                          int minor,
                          CompiledModule *out) {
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
      "--gpu-architecture=compute_" + std::to_string(major) +
      std::to_string(minor);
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
}

template <typename KeyT>
void VerifyTableOnGpu(PH_ONLINE_JIT_TABLE *table,
                      const std::vector<KeyT> &probe_keys,
                      const std::vector<uint32_t> &expected,
                      bool omit_table_data,
                      int major,
                      int minor,
                      int max_smem_default,
                      int max_smem_optin,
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
  CompileJitCudaSource(cuda_source, major, minor, &mod);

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

  // Exercise grid-stride loop AND partial tail tile by launching a deliberately
  // compact grid (2 blocks of 128 threads = 1024 items/step for >2500 probes).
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
    }
    CheckCu(cuMemsetD32(d_out, 0xCAFEBABEu, count), "cuMemsetD32(smem)");
    // Launch extra blocks (8 blocks * 128 * 8 = 8192 > count) on odd iterations
    // and compact grid-stride blocks (2 blocks) on even iterations so both
    // grid-stride looping and block-uniform idle-CTA early exit are verified.
    for (unsigned int smem_blocks : {2u, 8u}) {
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
  }

  if (d_table != 0) {
    CheckCu(cuMemFree(d_table), "cuMemFree(d_table)");
  }
  CheckCu(cuMemFree(d_out), "cuMemFree(d_out)");
  CheckCu(cuMemFree(d_keys), "cuMemFree(d_keys)");
}

}  // namespace

int main() {
  if (cuInit(0) != CUDA_SUCCESS) {
    std::printf("Skipping CUDA NVRTC runtime test: cuInit failed.\n");
    return kSkipReturnCode;
  }
  int device_count = 0;
  if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count <= 0) {
    std::printf("Skipping CUDA NVRTC runtime test: no CUDA device present.\n");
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
                       major,
                       minor,
                       max_smem_default,
                       max_smem_optin,
                       label_ext.c_str());
      VerifyTableOnGpu(tbl.get(),
                       probes32,
                       expected,
                       false,
                       major,
                       minor,
                       max_smem_default,
                       max_smem_optin,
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
                     major,
                     minor,
                     max_smem_default,
                     max_smem_optin,
                     "chm64_bitruns_ext");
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
                     major,
                     minor,
                     max_smem_default,
                     max_smem_optin,
                     "chm64_pext6stage_ext");
  }

  CheckCu(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
  std::printf("ok\n");
  return 0;
}
