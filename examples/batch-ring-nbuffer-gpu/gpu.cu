// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "gpu_analytics.hpp"
#include "ring.hpp"
#include "scatter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <iostream>
#include <thread>

namespace nbuf {

using Clock = std::chrono::steady_clock;

struct Config {
    int keys = 262144, events = 1048576, epochs = 16, chunk = 4096;
    bool test = false;
    Method method = Method::Scalar;
};

constexpr int slots = 4;
constexpr int change = 2;

// The reference is built before capture using known ordinals. In direct
// mode neither the producer nor the consumer ever hashes or counts on CPU.
struct Phase {
    std::vector<uint32_t> rvas, counts;
    std::vector<uint64_t> hottest;
    Metrics against[3]{};
};

int phase(int epoch) {
    return epoch < 0 ? 2 : int(epoch >= change);
}

std::array<Phase, 3> traces(const std::vector<uint32_t>& keys, int events) {
    std::array<Phase, 3> phases;
    for (auto& p : phases) {
        p.counts.resize(keys.size());
    }
    for (int id = 0; id < 2; ++id) {
        auto& p = phases[id];
        p.rvas.reserve(events);
        for (uint32_t i = 0; i < uint32_t(events); ++i) {
            const size_t cold = uint64_t(i * 2654435761u) * keys.size() >> 32;
            const size_t hot = id * (keys.size() / 2) + (i / 16) % top_k;
            const auto j = (i % 4) ? hot : cold;
            p.rvas.push_back(keys[j]);
            ++p.counts[j];
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            p.hottest.push_back(rank_key(p.counts[i], keys[i]));
        }
        std::partial_sort(p.hottest.begin(), p.hottest.begin() + top_k,
                          p.hottest.end(), std::greater<uint64_t>());
        p.hottest.resize(top_k);
    }
    for (auto& p : phases) {
        for (int lag = 0; lag < 3; ++lag) {
            Metrics& m = p.against[lag];
            double dot = 0, aa = 0, bb = 0;
            for (size_t i = 0; i < keys.size(); ++i) {
                const double a = p.counts[i], b = phases[lag].counts[i];
                m.total += p.counts[i];
                m.l1 += uint64_t(std::abs(a - b));
                if (a) {
                    m.entropy -= a / events * std::log2(a / events);
                }
                dot += a * b;
                aa += a * a;
                bb += b * b;
            }
            m.cosine = aa && bb ? dot / std::sqrt(aa * bb) : 0;
        }
    }
    return phases;
}

void verify(const Phase& expected, const Metrics* metrics, const uint64_t* top,
            const uint32_t* counts, int banks, int epoch) {
    if (counts && !std::equal(expected.counts.begin(), expected.counts.end(), counts)) {
        throw std::runtime_error("GPU histogram mismatch");
    }
    if (!std::equal(expected.hottest.begin(), expected.hottest.end(), top)) {
        throw std::runtime_error("GPU top-K mismatch");
    }
    for (int lag = 1; lag < banks; ++lag) {
        const Metrics& ref = expected.against[phase(epoch - lag)];
        const Metrics& got = metrics[lag - 1];
        if (ref.total != got.total || ref.l1 != got.l1 ||
            !(std::abs(ref.cosine - got.cosine) < 1e-8) ||
            !(std::abs(ref.entropy - got.entropy) < 1e-8)) {
            throw std::runtime_error("GPU history mismatch");
        }
    }
}

// Issue one DMA per reservation and retain its slot through completion.
// Reap the oldest transfer when no further input can be reserved.
struct Uploads {
    Event done[slots];
    size_t issued = 0, retired = 0;

    void submit(uint32_t* dst, const uint32_t* src, size_t n, cudaStream_t stream) {
        check(cudaMemcpyAsync(dst, src, n * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream));
        done[issued++ % slots].record(stream);
    }

    void retire(Ring& ring) {
        if (retired < issued) {
            check(cudaEventSynchronize(done[retired++ % slots].handle));
            ring.release();
        } else {
            std::this_thread::yield();
        }
    }
};

void run(Config c, int banks, const std::vector<uint32_t>& keys,
         const std::array<Phase, 3>& samples, const Table& original,
         const Direct* direct) {
    const size_t bytes = keys.size() * sizeof(uint32_t);
    auto ring_data = pinned<uint32_t>(slots * c.chunk);
    Ring ring(c.chunk, slots, ring_data.get());
    Banks queue(banks);
    auto host = pinned<uint32_t>(direct ? 0 : banks * c.keys);
    uint32_t* mapped = nullptr;
    if (host) {
        check(cudaHostGetDevicePointer(&mapped, host.get(), 0));
        std::fill_n(host.get(), banks * c.keys, 0u);
    }
    auto hist = device<uint32_t>(banks * c.keys);
    auto raw = device<uint32_t>(direct ? c.events : 0);
    auto metrics = pinned<Metrics>(banks - 1);
    auto top = pinned<uint64_t>(top_k);
    auto oracle = pinned<uint32_t>(c.test ? c.keys : 0);
    Analytics analytics(keys, banks);
    Event start[8], ready[8], begin, end;
    Uploads uploads;
    Stream input, analysis;

    // Pin both generations through join. Publish scalar and batch entry
    // points as one immutable object, and take one snapshot per epoch.
    std::atomic<const Table*> active{&original};
    std::unique_ptr<Table> replacement;
    int updated_epochs = 0;
    double input_ms = 0, analytics_ms = 0, rebuild_ms = 0;
    Metrics drift{};
    uint32_t hottest = 0;
    std::atomic<bool> stop{false};
    std::exception_ptr error;

    Scatter scatter(direct ? Method::Scalar : c.method, c.keys, c.chunk);

    auto produce = [&] {
        for (int epoch = 0; epoch < c.epochs; ++epoch) {
            for (auto rva : samples[phase(epoch)].rvas) {
                while (!ring.try_push(rva)) {
                    if (stop.load()) {
                        return;
                    }
                    std::this_thread::yield();
                }
            }
            ring.flush();
        }
    };

    auto consume = [&] {
        std::vector<uint32_t> indices(direct ? 0 : c.chunk);
        const auto stream = input.handle;
        for (int epoch = 0; epoch < c.epochs; ++epoch) {
            const auto bank = queue.active();
            const auto table = active.load(std::memory_order_acquire);
            updated_epochs += table != &original;
            auto counts = hist.get() + bank * c.keys;
            auto cpu = direct ? nullptr : host.get() + bank * c.keys;
            if (direct) {
                check(cudaMemsetAsync(counts, 0, bytes, stream));
            }
            size_t offset = 0;
            while (offset < size_t(c.events)) {
                const uint32_t* data;
                const auto n = ring.peek(data);
                if (!n) {
                    if (stop.load()) {
                        return;
                    }
                    uploads.retire(ring);
                    continue;
                }
                if (direct) {
                    uploads.submit(raw.get() + offset, data, n, stream);
                } else {
                    table->batch(data, n, indices.data());
                    ring.release();
                    scatter.update(cpu, indices.data(), n);
                }
                offset += n;
            }
            if (!direct) {
                scatter.finish(cpu);
            }
            start[bank].record(stream);
            if (direct) {
                direct->launch(raw.get(), c.events, counts, stream);
            } else {
                check(cudaMemcpyAsync(counts, cpu, bytes, cudaMemcpyHostToDevice, stream));
            }
            ready[bank].record(stream);
            while (!queue.try_flip()) {
                if (stop.load()) {
                    return;
                }
                std::this_thread::yield();
            }
        }
        while (uploads.retired < uploads.issued) {
            uploads.retire(ring);
        }
    };

    auto analyze = [&] {
        const auto stream = analysis.handle;
        int stable = 0;
        for (int epoch = 0; epoch < c.epochs; ++epoch) {
            size_t bank;
            while (!queue.ready(bank)) {
                if (stop.load()) {
                    return;
                }
                std::this_thread::yield();
            }
            check(cudaStreamWaitEvent(stream, ready[bank].handle, 0));
            begin.record(stream);
            if (!direct) {
                check(cudaMemsetAsync(mapped + bank * c.keys, 0, bytes, stream));
            }
            auto counts = hist.get() + bank * c.keys;
            analytics.submit(counts, c.events, int(bank), metrics.get(), top.get(), stream);
            end.record(stream);
            if (c.test) {
                check(cudaMemcpyAsync(oracle.get(), counts, bytes,
                                      cudaMemcpyDeviceToHost, stream));
            }
            check(cudaStreamSynchronize(stream));
            input_ms += ready[bank].elapsed(start[bank]);
            analytics_ms += end.elapsed(begin);
            queue.recycle(bank);
            verify(samples[phase(epoch)], metrics.get(), top.get(),
                   oracle.get(), banks, epoch);

            // Dwell is measured from observed similarities, independent of
            // the synthetic phase schedule. Retain just one replacement.
            const bool drifted = stable >= 2 && metrics[0].cosine < 0.5;
            stable = metrics[0].cosine >= 0.9 ? stable + 1 : 1;
            if (drifted) {
                drift = metrics[0];
                hottest = ~uint32_t(top[0]);
                if (!direct && !replacement) {
                    std::vector<uint32_t> subset;
                    for (int i = 0; i < top_k; ++i) {
                        subset.push_back(~uint32_t(top[i]));
                    }
                    std::sort(subset.begin(), subset.end());
                    const auto t = Clock::now();
                    replacement = std::make_unique<Table>(keys, subset);
                    active.store(replacement.get(), std::memory_order_release);
                    rebuild_ms = std::chrono::duration<double, std::milli>(
                        Clock::now() - t).count();
                }
            }
        }
    };

    const auto t = Clock::now();
    std::thread worker;
    std::thread producer(produce);
    std::exception_ptr worker_error;
    try {
        worker = std::thread([&] {
            try {
                analyze();
            } catch (...) {
                worker_error = std::current_exception();
                stop.store(true);
            }
        });
        consume();
    } catch (...) {
        error = std::current_exception();
        stop.store(true);
    }
    producer.join();
    if (worker.joinable()) {
        worker.join();
    }
    const auto seconds = std::chrono::duration<double>(Clock::now() - t).count();
    if (error || worker_error) {
        std::rethrow_exception(error ? error : worker_error);
    }
    if (!drift.total || (!direct && !updated_epochs)) {
        throw std::runtime_error("phase change or publication missed");
    }
    const double events = double(c.epochs) * c.events;
    std::cout << (direct ? "ptx" : "host") << ',' << c.keys << ',' << c.events
              << ',' << c.chunk << ',' << banks << ',' << c.epochs << ','
              << events / seconds / 1e6 << ',' << input_ms * 1000 / c.epochs
              << ',' << (direct && input_ms ? events / input_ms / 1e6 : 0)
              << ',' << analytics_ms * 1000 / c.epochs << ',' << rebuild_ms
              << ',' << (replacement ? replacement->compile_us() : 0)
              << ',' << updated_epochs << ',' << drift.cosine << ',' << drift.l1
              << ',' << drift.entropy << ',' << hottest << ','
              << (direct ? "warp" : name(c.method)) << '\n';
}

Config parse(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--test") {
        return {8063, 8209, 12, 1024, true};
    }
    Config c;
    for (int i = 1; i < argc; i += 2) {
        const std::string arg(argv[i]);
        if (i + 1 == argc) {
            throw std::invalid_argument("expected an integer after " + arg);
        }
        const std::string text(argv[i + 1]);
        if (arg == "--method") {
            c.method = parse_method(text);
            continue;
        }
        size_t end;
        const int n = std::stoi(text, &end);
        if (end != text.size()) {
            throw std::invalid_argument("expected integer");
        }
        if (arg == "--keys") {
            c.keys = n;
        } else if (arg == "--events") {
            c.events = n;
        } else if (arg == "--epochs") {
            c.epochs = n;
        } else if (arg == "--chunk") {
            c.chunk = n;
        } else {
            throw std::invalid_argument("unknown option " + arg);
        }
    }
    if (c.keys < 256 || c.keys > 1048576 || c.events < 256 || c.events > 16777216 ||
        c.epochs < 12 || c.epochs > 100000 || c.chunk < 1 || c.chunk > 8192) {
        throw std::invalid_argument("expected --keys 256..1048576 --events 256..16777216 "
                                    "--epochs 12..100000 --chunk 1..8192");
    }
    return c;
}

void sweep(Config c) {
    std::vector<uint32_t> keys(c.keys);
    for (uint32_t i = 0; i < keys.size(); ++i) {
        keys[i] = (i + 1) * 37223641u;
    }
    std::sort(keys.begin(), keys.end());
    const auto samples = traces(keys, c.events);
    const Table table(keys);
    const Direct direct(table);
    size_t index = c.keys > 65536 ? 3 : 0;
    for (int banks : {2, 4, 8}) {
        if (c.test) {
            c.method = methods[index++];
        }
        run(c, banks, keys, samples, table, nullptr);
        run(c, banks, keys, samples, table, &direct);
    }
}

}  // namespace nbuf

int main(int argc, char** argv) try {
    using namespace nbuf;
    const auto c = parse(argc, argv);
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (c.test && (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
                   (status == cudaSuccess && !devices))) {
        std::cerr << "Skipping CUDA tests without a usable device\n";
        return 77;
    }
    check(status);
    int major = 0;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (major < 8) {
        std::cerr << "RawDog PTX requires compute capability 8.0 or later\n";
        return c.test ? 77 : 1;
    }
    check(cudaSetDevice(0));
    // Create the primary context before loading the PTX driver module.
    check(cudaFree(nullptr));
    std::cout << "mode,keys,events_per_epoch,chunk,banks,epochs,Mevents_s,"
                 "h2d_or_kernel_us,ptx_Gevents_s,analytics_us,rebuild_ms,"
                 "compile_us,updated_epochs,cosine,l1,entropy,top_rva,method\n";
    sweep(c);
    if (c.test) {
        // Cover 32-bit Assigned elements and a non-vector-aligned chunk.
        sweep({65539, 16511, 12, 257, true});
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
