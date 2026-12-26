// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "alu.cuh"
#include "lookup.cuh"
#ifdef WITH_CUCO
#include "map.cuh"
#endif
#include <charconv>
#include <iomanip>

namespace bench {

Options opt;
unsigned rows = 0;

void report(const std::string& method, unsigned items, size_t operations,
            double ms, double cycles, size_t bytes, uint64_t digest) {
    ++rows;
    const bool memory = bytes || ms < 0;
    const auto status = ms < 0 ? "N/A" : profile ? "profile" : "event";
    std::cout << method << ',' << items << ',' << (memory ? opt.n : 0) << ','
              << operations << ',' << (memory ? opt.percent : 0) << ','
              << (memory ? (opt.zipf ? "zipf" : "uniform") : "-") << ','
              << (ms < 0 ? 0 : profile ? profile : opt.repeats) << ','
              << bytes << ',' << status << ',';
    if (ms > 0 && !profile) {
        std::cout << ms << ',' << operations / (ms * 1e6) << ',' << cycles;
    } else {
        std::cout << ",,";
    }
    std::cout << ',' << digest << std::endl;
}

void parse(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) {
                throw std::invalid_argument("missing value for " + arg);
            }
            return argv[i];
        };
        auto number = [&](unsigned min, unsigned max) {
            const auto s = value();
            unsigned n;
            const auto end = s.data() + s.size();
            auto result = std::from_chars(s.data(), end, n);
            if (result.ec != std::errc{} || result.ptr != end || n < min || n > max) {
                throw std::invalid_argument("bad value for " + arg);
            }
            return n;
        };
        if (arg == "--method") {
            opt.method = value();
        } else if (arg == "--queries") {
            opt.queries = number(1, 64000000);
        } else if (arg == "--repeats") {
            opt.repeats = number(1, 10000);
        } else if (arg == "--miss") {
            opt.percent = number(0, 100);
        } else if (arg == "--items") {
            opt.items = number(1, 8);
            if (opt.items & (opt.items - 1)) {
                throw std::invalid_argument("items must be 1, 2, 4 or 8");
            }
        } else if (arg == "--equities") {
            opt.n = 10000;
            opt.equities = true;
        } else if (arg == "--keys" || arg == "--options-roots") {
            opt.n = arg == "--keys" ? number(1000, 8000000) : 1000 * number(1, 8000);
            opt.equities = false;
        } else if (arg == "--zipf") {
            opt.zipf = true;
        } else if (arg == "--check") {
            opt.check = true;
        } else if (arg == "--profile") {
            profile = 1;
        } else if (arg == "--profile-batch") {
            profile = number(1, 1024);
        } else {
            throw std::invalid_argument("unknown argument " + arg);
        }
    }
}

void memory() {
    Fixture fixture(opt);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    Workload w(opt, fixture, stream);
    w.tile<1>();
    w.tile<2>();
    w.tile<4>();
    w.tile<8>();
#ifdef WITH_CUCO
    run_map(w, 5);
    run_map(w, 8);
#endif
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (!rows) {
        throw std::invalid_argument("no matching method/items in this build");
    }
}

} // namespace bench

int main(int argc, char** argv) try {
    using namespace bench;
    parse(argc, argv);
    int devices = 0;
    const auto rc = cudaGetDeviceCount(&devices);
    if (rc == cudaErrorInsufficientDriver || rc == cudaErrorNoDevice ||
        (rc == cudaSuccess && !devices)) {
        std::cerr << "No CUDA device or insufficient driver\n";
        return 77;
    }
    CUDA_CHECK(rc);
    int pools;
    CUDA_CHECK(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, 0));
    if (!pools) {
        std::cerr << "Stream-ordered pools unavailable\n";
        return 77;
    }
    std::cout << std::setprecision(9)
              << "method,items,keys,operations,miss_pct,distribution,launches,table_bytes,"
                 "status,ms,gops,cycles_per_step,digest\n";
    run_alu(opt.method, opt.repeats);
    if (!rows || opt.method == "all") {
        memory();
    }
    if (!std::cout.flush()) {
        throw std::runtime_error("cannot write CSV");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
