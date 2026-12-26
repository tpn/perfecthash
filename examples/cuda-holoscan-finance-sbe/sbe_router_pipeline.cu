// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "sbe_router_pipeline.hpp"
#include "bars.cuh"
#include "router.cuh"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace sbe {
namespace {

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    operator cudaStream_t() const { return value; }
};

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
    operator cudaEvent_t() const { return value; }
};

unsigned blocks(uint32_t n) {
    return 1 + (n - 1) / THREADS;
}

__global__ void gather(Books books, const uint32_t* ids, uint32_t n, State* dest) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const auto id = ids[i];
        dest[i] = books.pending[id].flags ? books.states[id] : State{};
    }
}

__global__ void unpack(Columns c, uint32_t n, Observation* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = c.load(i);
    }
}

__global__ void replace(Books books, const uint32_t* ids, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        books.states[ids[i]] = State{};
    }
}

} // namespace

struct Pipeline::Impl {
    Stream stream;
    Event start, parsed, routed, done;
    std::vector<uint64_t> keys;
    uint32_t capacity;
    uint64_t midnight;
    Unknown policy;
    std::unique_ptr<Router> router;

    Storage storage;
    std::unique_ptr<DeviceBuffer<Candidate>> staging;
    DeviceBuffer<Packet> packets;
    DeviceBuffer<Totals> totals{1};
    DeviceBuffer<State> states;
    DeviceBuffer<Pending> pending;
    DeviceBuffer<uint32_t> active, count{1}, touched, touched_count{1};
    Books books;
    std::vector<Packet> meta;
    Totals used{};
    uint64_t expected = 0, last_time = 0, boundary = 0;
    uint32_t closed = 0, active_bound = 0;

    Impl(const std::vector<uint64_t>& directory, uint32_t n, uint64_t day, Unknown mode)
        : keys(directory), capacity(n), midnight(day), policy(mode),
          router(std::make_unique<Router>(keys, stream)), storage(n * MAX_ENTRIES),
          packets(n), states(keys.size()), pending(keys.size()), active(keys.size()),
          touched(std::min(keys.size(), size_t(n) * MAX_ENTRIES)),
          books{states.get(), pending.get(), active.get(), count.get(),
                touched.get(), touched_count.get()} {
        meta.reserve(n);
    }

    template<class T>
    void download(T* host, const T* device, size_t n) const {
        check(cudaMemcpyAsync(host, device, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }

    void flush(uint32_t begin, uint32_t end) {
        if (begin >= end) {
            return;
        }
        active_bound = uint32_t(std::min(keys.size(), size_t(active_bound) + (end-begin)));
        check(cudaMemsetAsync(touched_count.get(), 0, sizeof(uint32_t), stream));
        scatter<<<blocks(end-begin), THREADS, 0, stream>>>(
            books, packets.get(), storage.columns, begin, end);
        check(cudaGetLastError());
        apply<<<blocks(std::min(active_bound, end-begin)), THREADS, 0, stream>>>(
            books, packets.get(), storage.columns);
        check(cudaGetLastError());
    }

    void progress(uint64_t time, bool gap, Report& report) {
        if (!boundary && !gap) {
            boundary = (time / BAR_NS + 1) * BAR_NS;
        }
        const auto steps = gap || time < boundary ? 0u :
                           uint32_t((time - boundary) / BAR_NS + 1);
        if (active_bound && (gap || steps)) {
            advance<<<blocks(active_bound), THREADS, 0, stream>>>(
                books, gap, boundary, closed, steps);
            check(cudaGetLastError());
        }
        closed += steps;
        report.bars += steps;
        boundary += steps * BAR_NS;
    }

    // The host schedules contiguous same-bar ranges, reading only packet
    // summaries plus the times of packets that straddle a boundary.
    void schedule(Report& report) {
        uint32_t begin = 0, end = 0;
        for (uint32_t i = 0; i < meta.size(); ++i) {
            auto& p = meta[i];
            const uint32_t pos = i * MAX_ENTRIES;
            if (p.rejected || (p.count && p.seq < expected) ||
                (p.kept && p.first < last_time)) {
                flush(begin, end);
                begin = pos + MAX_ENTRIES;
                p.rejected = true;
                ++report.rejected_packets;
                continue;
            }
            if (!p.count) {
                continue;
            }
            if (expected && p.seq > expected) {
                flush(begin, end);
                begin = pos;
                progress(0, true, report);
                ++report.gaps;
            }
            expected = p.seq + p.count;
            if (!p.kept) {
                continue;
            }
            if (p.first >= boundary) {
                flush(begin, end);
                begin = pos;
                progress(p.first, false, report);
            }
            if (p.last >= boundary) {
                uint64_t times[MAX_ENTRIES];
                download(times, storage.columns.time + p.offset, p.kept);
                for (uint32_t j = 1; j < p.kept; ++j) {
                    if (times[j] >= boundary) {
                        flush(begin, pos + j);
                        begin = pos + j;
                        progress(times[j], false, report);
                    }
                }
            }
            end = pos + p.kept;
            last_time = p.last;
            report.observations += p.kept;
        }
        flush(begin, end);
    }

    template<class Map>
    void launch(const uint8_t* slots, const uint32_t* lens, uint32_t n,
                Map map, bool separate) {
        const auto grid = (n + WARPS - 1) / WARPS;
        if (separate) {
            decode<true><<<grid, THREADS, 0, stream>>>(
                slots, lens, n, midnight, uint32_t(keys.size()), policy, map,
                staging->get(), packets.get(), storage.columns, totals.get());
            check(cudaGetLastError());
            check(cudaEventRecord(parsed, stream));
            lookup<<<grid, THREADS, 0, stream>>>(map, staging->get(), n, packets.get(),
                                                storage.columns, totals.get(), policy);
        } else {
            decode<false><<<grid, THREADS, 0, stream>>>(
                slots, lens, n, midnight, uint32_t(keys.size()), policy, map,
                nullptr, packets.get(), storage.columns, totals.get());
        }
        check(cudaGetLastError());
    }
};

Pipeline::Pipeline(const std::vector<uint64_t>& keys, uint32_t capacity,
                   uint64_t midnight_ns, Unknown policy) {
    if (keys.empty() || keys.size() > UINT32_MAX || !capacity ||
        capacity > UINT32_MAX / MAX_ENTRIES ||
        midnight_ns > UINT64_MAX - DAY_NS - BAR_NS) {
        throw std::invalid_argument("Invalid session limits");
    }
    impl = std::make_unique<Impl>(keys, capacity, midnight_ns, policy);
    reset();
}

Pipeline::~Pipeline() = default;

void Pipeline::reset() {
    auto& x = *impl;
    check(cudaMemsetAsync(x.pending.get(), 0, x.keys.size() * sizeof(Pending), x.stream));
    check(cudaMemsetAsync(x.count.get(), 0, sizeof(uint32_t), x.stream));
    check(cudaStreamSynchronize(x.stream));
    x.meta.clear();
    x.used = {};
    x.expected = x.last_time = x.boundary = 0;
    x.closed = x.active_bound = 0;
}

void Pipeline::reload(const std::vector<uint64_t>& keys) {
    auto& x = *impl;
    if (keys.size() != x.keys.size()) {
        throw std::invalid_argument("Reload requires the same directory capacity");
    }
    std::vector<uint32_t> changed;
    std::unordered_set<uint64_t> retired;
    for (uint32_t i = 0; i < keys.size(); ++i) {
        if (keys[i] != x.keys[i]) {
            changed.push_back(i);
            retired.insert(x.keys[i]);
        }
    }
    for (auto i : changed) {
        if (retired.count(keys[i])) {
            throw std::invalid_argument("Reload moved an existing book");
        }
    }
    auto next = std::make_unique<Router>(keys, x.stream);
    if (!changed.empty()) {
        DeviceBuffer<uint32_t> ids(changed.size());
        check(cudaMemcpyAsync(ids.get(), changed.data(), changed.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, x.stream));
        replace<<<blocks(uint32_t(changed.size())), THREADS, 0, x.stream>>>(
            x.books, ids.get(), uint32_t(changed.size()));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(x.stream));
    }
    x.router = std::move(next);
    x.keys = keys;
    x.meta.clear();
    x.used = {};
}

Report Pipeline::run(const uint8_t* slots, const uint32_t* lengths, uint32_t n,
                     Method method) {
    auto& x = *impl;
    if (n > x.capacity || (n && (!slots || !lengths))) {
        throw std::invalid_argument("Invalid device batch");
    }
    x.meta.resize(n);
    x.used = {};
    Report report{};
    if (!n) {
        return report;
    }
    if (method == Method::TwoStage && !x.staging) {
        x.staging = std::make_unique<DeviceBuffer<Candidate>>(x.capacity * MAX_ENTRIES);
    }
    check(cudaEventRecord(x.start, x.stream));
    check(cudaMemsetAsync(x.totals.get(), 0, sizeof(Totals), x.stream));
    if (method == Method::Cuco) {
#ifdef PH_WITH_CUCO
        x.launch(slots, lengths, n, x.router->cuco(), false);
#else
        throw std::invalid_argument("Set CUCO_ROOT to use cuCollections");
#endif
    } else {
        x.launch(slots, lengths, n, x.router->pilot(), method == Method::TwoStage);
    }
    check(cudaEventRecord(x.routed, x.stream));
    check(cudaMemcpyAsync(&x.used, x.totals.get(), sizeof(Totals),
                          cudaMemcpyDeviceToHost, x.stream));
    x.download(x.meta.data(), x.packets.get(), n);
    report.unknown_symbol_drops = x.used.drops;
    x.schedule(report);
    check(cudaEventRecord(x.done, x.stream));
    check(cudaEventSynchronize(x.done));
    check(cudaEventElapsedTime(&report.decode_ms, x.start, x.routed));
    if (method == Method::TwoStage) {
        check(cudaEventElapsedTime(&report.lookup_ms, x.parsed, x.routed));
    }
    check(cudaEventElapsedTime(&report.analytics_ms, x.routed, x.done));
    return report;
}

std::vector<State> Pipeline::snapshot(const std::vector<uint32_t>& ids) const {
    auto& x = *impl;
    if (ids.empty()) {
        return {};
    }
    if (ids.size() > UINT32_MAX ||
        std::any_of(ids.begin(), ids.end(), [&](auto id) { return id >= x.keys.size(); })) {
        throw std::invalid_argument("Invalid snapshot request");
    }
    const auto n = uint32_t(ids.size());
    DeviceBuffer<uint32_t> input(n);
    DeviceBuffer<State> output(n);
    std::vector<State> result(n);
    check(cudaMemcpyAsync(input.get(), ids.data(), n * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, x.stream));
    gather<<<blocks(n), THREADS, 0, x.stream>>>(x.books, input.get(), n, output.get());
    check(cudaGetLastError());
    x.download(result.data(), output.get(), n);
    return result;
}

std::vector<Observation> Pipeline::decoded() const {
    auto& x = *impl;
    if (!x.used.rows) {
        return {};
    }
    DeviceBuffer<Observation> output(x.used.rows);
    unpack<<<blocks(x.used.rows), THREADS, 0, x.stream>>>(
        x.storage.columns, x.used.rows, output.get());
    check(cudaGetLastError());
    std::vector<Observation> raw(x.used.rows), result;
    x.download(raw.data(), output.get(), raw.size());
    result.reserve(raw.size());
    for (const auto& p : x.meta) {
        if (!p.rejected) {
            const auto first = raw.begin() + p.offset;
            result.insert(result.end(), first, first + p.kept);
        }
    }
    return result;
}

} // namespace sbe
