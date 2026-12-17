// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

namespace game {

// Look up the loaded definition. Taking a function address in the
// executable can identify a local PLT entry instead of the shared object.
inline void RequireRuntime(const char *Symbol, const char *Expected,
                           const char *Backend)
{
    Dl_info Info{};
    std::error_code Error;
    const auto Address = dlsym(RTLD_DEFAULT, Symbol);
    if (!Address || !dladdr(Address, &Info) || !Info.dli_fname ||
        !std::filesystem::equivalent(Info.dli_fname, Expected, Error)) {
        throw std::runtime_error(std::string(Backend) +
                                 " requires the configured SDK runtime for " +
                                 Symbol + " (expected " + Expected + ", got " +
                                 (Info.dli_fname ? Info.dli_fname : "missing") + ")");
    }
}

inline void RequireContextRuntime(const char *Expected, const char *Backend)
{
    RequireRuntime("PhOnlineJitOpen", Expected, Backend);
    RequireRuntime("PhOnlineJitClose", Expected, Backend);
    // A hidden factory binds internally even when another library
    // exports the same name. Inspect the loaded core first, excluding
    // names that dlsym on its handle finds in a dependency.
    constexpr auto Factory = "PerfectHashDllGetClassObject";
    auto Core = dlopen(Expected, RTLD_LAZY | RTLD_NOLOAD);
    if (!Core) {
        throw std::runtime_error(std::string("Cannot inspect ") + Expected);
    }
    Dl_info Info{};
    std::error_code Error;
    const auto Address = dlsym(Core, Factory);
    const bool Exported = Address && dladdr(Address, &Info) && Info.dli_fname &&
        std::filesystem::equivalent(Info.dli_fname, Expected, Error);
    dlclose(Core);
    if (Exported) {
        RequireRuntime(Factory, Expected, Backend);
    }
}

#ifdef GAME_CUDART_PATH
// A matching SDK can still load another toolkit's runtime via RUNPATH.
// Validate the allocator and version-specific API before creating a table.
inline void RequireCudaRuntime()
{
    RequireRuntime("cudaRuntimeGetVersion", GAME_CUDART_PATH, "CUDA");
    RequireRuntime("cudaMallocAsync", GAME_CUDART_PATH, "CUDA");
    RequireRuntime("cudaFreeAsync", GAME_CUDART_PATH, "CUDA");
#ifdef GAME_STREAM_GET_DEVICE
    RequireRuntime("cudaStreamGetDevice", GAME_CUDART_PATH, "CUDA");
#endif
}
#endif

} // namespace game
