// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cstdint>
#include <fstream>
#include <string_view>
#include <thread>
#include <vector>
#ifdef __linux__
#include <link.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

extern "C" void __cyg_profile_func_enter(void*, void*);

int main(int argc, char** argv) {
    uint32_t keys[65536];
    if ((argc != 2 && argc != 3) || !std::ifstream(argv[1], std::ios::binary).read(
            reinterpret_cast<char*>(keys), sizeof(keys))) {
        return 1;
    }
    uintptr_t bias = 0;
#ifdef __linux__
    dl_iterate_phdr([](dl_phdr_info* image, size_t, void* p) {
        *static_cast<uintptr_t*>(p) = image->dlpi_addr;
        return 1;
    }, &bias);
#elif defined(__APPLE__)
    bias = reinterpret_cast<uintptr_t>(_dyld_get_image_header(0));
#endif
    if (argc == 3) {
        if (std::string_view(argv[2]) != "sequence") {
            return 1;
        }
        // Run through two complete ring capacities and a partial chunk.
        for (size_t i = 0; i < 8201; ++i) {
            auto key = keys[(i * 17) % 65536];
            __cyg_profile_func_enter(reinterpret_cast<void*>(bias + key), nullptr);
        }
        return 0;
    }
    std::vector<std::thread> workers;
    for (int id = 0; id < 3; ++id) {
        workers.emplace_back([&, id] {
            for (int p = 0; p < 6; ++p) {
                for (int i = 0; i < 32771; ++i) {
                    auto key = keys[128 + p * 2048 + (i + id) % 128];
                    __cyg_profile_func_enter(reinterpret_cast<void*>(bias + key), nullptr);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
}
