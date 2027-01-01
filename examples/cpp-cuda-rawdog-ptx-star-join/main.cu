/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    main.cu

Abstract:

    Compare an operator pipeline and two ways to compile a three-way
    dimension lookup, filter and reduction for the same resident facts.

--*/

#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using View = perfecthash::cuda::device_view<unsigned>;
using Totals = std::array<unsigned long long, 2>;
constexpr unsigned threads = 256;
constexpr unsigned small_size = 4096;
unsigned blocks;

double elapsed(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check(cudaError_t status)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void driver(CUresult status)
{
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(message ? message : "CUDA driver error");
    }
}

void ph(int32_t status)
{
    if (status != 0) {
        throw std::runtime_error("PerfectHash status " + std::to_string(status));
    }
}

template<class T>
struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count = 0)
    {
        if (count) {
            check(cudaMalloc(&data, count * sizeof(T)));
        }
    }
    void upload(const T* input, size_t count)
    {
        check(cudaMalloc(&data, count * sizeof(T)));
        check(cudaMemcpy(data, input, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
};

struct Query {
    const unsigned* keys[3];
    unsigned count, threshold;
    unsigned long long* result;
};

struct Dimension {
    View view;
    const uint2* payload;
};

#include "pipeline.cuh"

// Only the first dimension needs a category. Keep the three arrays
// together and reuse their addresses across module reloads.
struct CompactPayload {
    unsigned first[small_size];
    unsigned short amount[2][small_size];
};

static_assert(sizeof(CompactPayload) == 32 * 1024);

bool use_compact(unsigned size, unsigned count, bool fits)
{
    return size == small_size && count >= (1u << 22) && fits;
}

// A uniform pointer check keeps one scatter kernel to load on first use.
// Checked probes retain the original key.
__global__ void scatter(Dimension d, const unsigned* keys, const uint2* payload,
                        unsigned* ordered, uint2* values,
                        CompactPayload* compact, unsigned dim)
{
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < d.view.Index.Count) {
        unsigned slot = d.view.lookup(keys[row]);
        ordered[slot] = keys[row];
        const uint2 value = payload[row];
        values[slot] = value;
        if (compact) {
            if (dim == 0) {
                compact->first[slot] = (value.x << 16) | value.y;
            } else {
                compact->amount[dim - 1][slot] = static_cast<unsigned short>(value.y);
            }
        }
    }
}

struct Table {
    PH_ONLINE_JIT_TABLE* handle = nullptr;
    Buffer<unsigned char> index;
    Buffer<unsigned> ordered;
    Buffer<uint2> values;
    Dimension dim{};

    void build(PH_ONLINE_JIT_CONTEXT* context, unsigned size, const unsigned* host)
    {
        PH_ONLINE_JIT_CREATE_FLAGS flags{};
        flags.CompactPilot = 1;
        flags.KeysAreSorted = 1;
        ph(PhOnlineJitCreateTable32Ex(context, PhOnlineJitHashMultiplyShiftR,
            host, size, &flags, &handle));
        PH_ONLINE_JIT_CUDA_DEVICE_TABLE snapshot{};
        snapshot.SizeOfStruct = sizeof(snapshot);
        snapshot.Descriptor.SizeOfStruct = sizeof(snapshot.Descriptor);
        ph(PhOnlineJitGetCudaTableDescriptor(handle, &snapshot.Descriptor));
        void* packed = nullptr;
        size_t bytes = 0;
        ph(PhOnlineJitGetCudaTableData(handle, &packed, &bytes, nullptr, nullptr));
        std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
            owner(packed, PhOnlineJitFreeCudaTableData);
        index.upload(static_cast<unsigned char*>(packed), bytes);
        check(cudaMalloc(&ordered.data, size * sizeof(unsigned)));
        check(cudaMalloc(&values.data, size * sizeof(uint2)));
        snapshot.TableData = index.data;
        snapshot.OrderedKeys = ordered.data;
        if (!View::make(dim.view, snapshot)) {
            throw std::runtime_error("invalid CompactPilot descriptor");
        }
        dim.payload = values.data;
    }

    void order(const unsigned* keys, const uint2* payload,
               CompactPayload* compact, unsigned id)
    {
        const unsigned grid = (dim.view.Index.Count + threads - 1) / threads;
        scatter<<<grid, threads>>>(dim, keys, payload, ordered.data,
                                   values.data, compact, id);
        check(cudaGetLastError());
    }

    ~Table() { PhOnlineJitReleaseTable(handle); }
};

#include "nvrtc.hpp"
#include "rawdog.hpp"

struct Module {
    CUmodule module{};
    CUfunction kernel{};
    unsigned grid = blocks;
    double emit_ms = 0, codegen_ms = 0;

    void compile(const Table* tables, bool stage, bool raw,
                 const cudaDeviceProp& props, unsigned count,
                 const CompactPayload* compact)
    {
        const auto start = Clock::now();
        const int target = props.major >= 8 ? 80 : (props.minor >= 5 ? 75 : 70);
        auto ptx = raw ? rawdog_ptx(tables, stage, compact, target)
                       : nvrtc_ptx(tables, stage, target);
        emit_ms = elapsed(start);
        char log[4096]{};
        CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* args[] = {log, reinterpret_cast<void*>(sizeof(log))};
        auto status = cuModuleLoadDataEx(&module, ptx.c_str(), 2, options, args);
        if (status != CUDA_SUCCESS) {
            std::cerr << log << '\n';
            driver(status);
        }
        driver(cuModuleGetFunction(&kernel, module, raw ? "RawDogStar" : "NvrtcStar"));
        if (raw && compact) {
            // The shared partition competes with the payloads for L1.
            // Apply the preference before sizing one resident wave.
            if (stage && props.major == 12 && props.minor == 0) {
                driver(cuFuncSetAttribute(kernel,
                    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 25));
            }
            int active = 0;
            driver(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &active, kernel, threads, 0));
            if (!active) {
                throw std::runtime_error("no resident block for star join");
            }
            grid = active * props.multiProcessorCount;
        }
        if (raw && tables[0].dim.view.Index.Count == small_size) {
            grid = std::min(grid, (count + threads - 1) / threads);
        }
        codegen_ms = elapsed(start);
    }

    void run(Query q)
    {
        void* args[] = {&q.keys[0], &q.keys[1], &q.keys[2],
                        &q.count, &q.threshold, &q.result};
        driver(cuLaunchKernel(kernel, grid, 1, 1, threads, 1, 1, 0, nullptr,
                              args, nullptr));
    }

    ~Module() { if (module) { cuModuleUnload(module); } }
};

struct Event {
    cudaEvent_t event{};
    Event() { check(cudaEventCreate(&event)); }
    ~Event() { cudaEventDestroy(event); }
};

// A deterministic sparse domain. A miss changes just the low two bits.
unsigned key(unsigned row, unsigned dim) { return 4 * row + dim; }

uint2 payload(unsigned row, unsigned dim, unsigned categories)
{
    return {row % categories, 1 + ((row * 31337u + dim * 127u) % 65535)};
}

struct Data {
    std::vector<unsigned> host[3];
    Buffer<unsigned> build[3], facts[3];
    Buffer<uint2> values[3];
    Buffer<unsigned long long> result{2};
    Query query{};
    Totals expected{};
    bool fits = true;

    Data(unsigned n, unsigned size, unsigned categories, unsigned threshold,
         bool clustered, bool half)
    {
        query.count = n;
        query.threshold = threshold;
        query.result = result.data;
        std::vector<unsigned> column(n);
        std::vector<uint2> data(size);
        unsigned rng = 42;
        for (unsigned d = 0; d < 3; ++d) {
            host[d].resize(size);
            for (unsigned j = 0; j < size; ++j) {
                host[d][j] = key(j, d);
                data[j] = payload(j, d, categories);
                if (size == small_size && (data[j].x | data[j].y) > USHRT_MAX) {
                    fits = false;
                }
            }
            build[d].upload(host[d].data(), size);
            values[d].upload(data.data(), size);
            for (unsigned i = 0; i < n; ++i) {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                unsigned row = rng % size;
                // Permute each hundred rows or group categories into runs
                // of 10,000 rows. Keep the original ten-category inputs.
                const unsigned category = clustered ? (i / 10000) % 100 :
                    (categories == 100 ? (i * 37) % 100 : i % 10);
                if (!d) {
                    const unsigned choices = 1 + (size - 1 - category) / categories;
                    row = categories * (rng % choices) + category;
                }
                const bool miss = half && (i % 2 == 1);
                column[i] = key(row, miss && i % 3 == d ? 3 : d);
                if (!miss && category < query.threshold) {
                    expected[0] += d == 0;
                    expected[1] += data[row].y;
                }
            }
            facts[d].upload(column.data(), n);
            query.keys[d] = facts[d].data;
        }
        check(cudaDeviceSynchronize());
    }
};

unsigned number(const std::string& text, unsigned limit)
{
    unsigned n = 0;
    const auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !n || n > limit) {
        throw std::invalid_argument("invalid size or repeat count: " + text);
    }
    return n;
}

// First positive K with extra < K * saving for this and all larger K.
constexpr double crossover(double extra, double saving)
{
    if (saving <= 0) {
        return saving == 0 && extra < 0 ? 1 : 0;
    }
    return std::max(1.0, std::floor(extra / saving) + 1);
}

static_assert(crossover(-1, 0) == 1 && crossover(0, 0) == 0 && crossover(1, 0) == 0);

int main(int argc, char** argv) try
{
    if (argc < 5 || argc > 7) {
        throw std::invalid_argument(
            "star-join FACTS (4096|2097152) "
            "(hit|half|filter|uniformN|clusteredN) REPEATS "
            "[first|warm|profile] [compare]");
    }
    const unsigned n = number(argv[1], 100000000);
    const unsigned size = number(argv[2], 2097152);
    const std::string mode = argv[3];
    const unsigned repeats = number(argv[4], 1000);
    const std::string option = argc >= 6 ? argv[5] : "first";
    const bool compare = argc == 7;
    const bool clustered = mode.compare(0, 9, "clustered") == 0;
    const bool uniform = mode.compare(0, 7, "uniform") == 0;
    if ((compare && std::string(argv[6]) != "compare") ||
        (size != small_size && size != 2097152) ||
        (mode != "hit" && mode != "half" && mode != "filter" &&
         !uniform && !clustered) ||
        (option != "first" && option != "warm" && option != "profile")) {
        throw std::invalid_argument("invalid dimension, mode or option");
    }
    const unsigned categories = clustered || uniform ? 100 : 10;
    const unsigned threshold = categories == 100 ?
        number(mode.substr(clustered ? 9 : 7), 100) : (mode == "filter" ? 1 : 10);
    const char* solver = std::getenv("PERFECT_HASH_PILOT_CUDA");
    if (!solver || std::string(solver) != "1") {
        throw std::runtime_error("set PERFECT_HASH_PILOT_CUDA=1 for GPU construction");
    }
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        throw std::runtime_error("PerfectHash hash ABI mismatch");
    }
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
#if CUDART_VERSION >= 11010
        status == cudaErrorStubLibrary ||
#endif
        (status == cudaSuccess && !devices)) {
        return 77;
    }
    check(status);
    driver(cuInit(0));
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0));
    if (props.major < 7 ||
        (CUDART_VERSION >= 13000 && props.major == 7 && props.minor < 5)) {
        return 77;
    }
    blocks = 8 * props.multiProcessorCount;
    const bool stage = size == small_size;
    Data input(n, size, categories, threshold, clustered, mode == "half");
    const Query q = input.query;
    auto start = Clock::now();
    // Reserve one extra pair for the survivor count and tile cursor.
    Pipeline pipeline(n + compare);
    const double scratch_ms = elapsed(start);
    Event begin, end;
    PH_ONLINE_JIT_CONTEXT* ctx = nullptr;
    ph(PhOnlineJitOpen(&ctx));
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        context(ctx, PhOnlineJitClose);
    Table tables[3];
    Dimension dims[3];
    start = Clock::now();
    const bool project = use_compact(size, q.count, input.fits);
    for (unsigned i = 0; i < 3; ++i) {
        tables[i].build(ctx, size, input.host[i].data());
        dims[i] = tables[i].dim;
        if (!project) {
            tables[i].order(input.build[i].data, input.values[i].data, nullptr, i);
        }
    }
    // Allocate last so the extra storage does not shift the other
    // methods' hot arrays to different cache locations.
    Buffer<CompactPayload> compact(project ? 1 : 0);
    if (project) {
        for (unsigned i = 0; i < 3; ++i) {
            tables[i].order(input.build[i].data, input.values[i].data,
                            compact.data, i);
        }
    }
    check(cudaDeviceSynchronize());
    const double build_ms = elapsed(start);

    std::cout << std::setprecision(9)
              << "facts,dimension,mode,trial,method,dim_build_ms,scratch_ms,emit_ms,"
                 "query_codegen_ms,first_exec_ms,ad_hoc_total_ms,kernel_exec_ms,"
                 "k_vs_view,hits,sum\n";
    double view_ms = 0;
    auto measure = [&](const char* name, double setup, double scratch, double emit,
                       double codegen, auto run) {
        auto verify = [&] {
            Totals actual{};
            check(cudaMemcpy(actual.data(), q.result, sizeof(actual), cudaMemcpyDeviceToHost));
            if (actual != input.expected) {
                std::cerr << name << " got " << actual[0] << ", " << actual[1]
                          << " expected " << input.expected[0] << ", "
                          << input.expected[1] << '\n';
                throw std::runtime_error("aggregate mismatch");
            }
        };
        const auto first = Clock::now();
        check(cudaMemset(q.result, 0, sizeof(Totals)));
        run();
        check(cudaDeviceSynchronize());
        const double first_ms = elapsed(first);
        verify();
        std::vector<float> samples(repeats);
        for (auto& ms : samples) {
            check(cudaMemset(q.result, 0, sizeof(Totals)));
            if (option == "profile") { check(cudaProfilerStart()); }
            check(cudaEventRecord(begin.event));
            run();
            check(cudaEventRecord(end.event));
            check(cudaEventSynchronize(end.event));
            if (option == "profile") { check(cudaProfilerStop()); }
            check(cudaEventElapsedTime(&ms, begin.event, end.event));
            verify();
        }
        std::sort(samples.begin(), samples.end());
        const double kernel = (samples[(repeats - 1) / 2] + samples[repeats / 2]) / 2.0;
        if (std::string(name) == "view") { view_ms = kernel; }
        const double extra = (setup - build_ms) + (scratch - scratch_ms) + codegen;
        const double k = crossover(extra, view_ms - kernel);
        std::cout << n << ',' << size << ',' << mode << ',' << option << ','
                  << name << ',' << setup << ',' << scratch << ',' << emit << ',' << codegen << ','
                  << first_ms << ',' << setup + scratch + codegen + first_ms << ','
                  << kernel << ',' << k << ',' << input.expected[0] << ','
                  << input.expected[1] << std::endl;
    };
    measure("view", build_ms, scratch_ms, 0, 0, [&] { pipeline.run(q, dims, stage); });
#ifdef STAR_WITH_CUCO
    const unsigned* keys[] = {input.build[0].data, input.build[1].data, input.build[2].data};
    const uint2* values[] = {input.values[0].data, input.values[1].data, input.values[2].data};
    start = Clock::now();
    Maps maps(size, keys, values);
    check(cudaDeviceSynchronize());
    measure("cuco", elapsed(start), scratch_ms, 0, 0, [&] { pipeline.run(q, maps); });
#endif
    for (bool raw : {true, false}) {
        if (option == "warm") {
            Module prime;
            prime.compile(tables, stage, raw, props, q.count, compact.data);
        }
        Module compiled;
        compiled.compile(tables, stage, raw, props, q.count, compact.data);
        measure(raw ? "ptx" : "nvrtc", build_ms, 0, compiled.emit_ms,
                compiled.codegen_ms, [&] { compiled.run(q); });
    }
    if (compare) {
        start = Clock::now();
        Packed packed(pipeline.rows.data, n, props);
        const double packed_ms = scratch_ms + elapsed(start);
        measure("packed", build_ms, packed_ms, 0, 0,
                [&] { packed.run(q, dims, stage, false); });
        if (packed.pdl) {
            measure(packed.steal ? "stream-clc" : "stream-atomic",
                    build_ms, packed_ms, 0, 0,
                    [&] { packed.run(q, dims, stage, true); });
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
