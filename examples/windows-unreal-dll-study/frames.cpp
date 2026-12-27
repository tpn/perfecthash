// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "frames.hpp"
#include "gpu.hpp"
#include "placement.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>

using Counts = std::vector<uint32_t>;

Frame::Frame(const Domain& data, const Options& opt)
    : sites(opt.threads), oracle(data.flat.size()) {}

void Frame::add(const Domain& data, unsigned thread, uint32_t ordinal)
{
    if (count == UINT32_MAX) throw std::runtime_error("frame too large");
    sites[thread].push_back(data.leaves.empty() ? data.flat[ordinal] : data.leaves[ordinal]);
    ++oracle[ordinal];
    ++count;
}

Frame simulate(const Domain& data, const Options& opt, unsigned frame)
{
    Frame input(data, opt);
    std::mt19937 rng(157 + frame);
    const auto size = static_cast<uint32_t>(data.flat.size());
    const auto phase = uint64_t(frame) * 4 / opt.frames;
    for (unsigned i = 0; i < opt.events; ++i) {
        // Each lifecycle phase has a new hot set plus scattered cold calls.
        // Inject a concentrated burst at the start of the collection phase.
        auto slot = rng() % size;
        if (i % 5) slot = (phase * size / 4 + rng() % 512) % size;
        if (frame == (3 * opt.frames + 3) / 4 && i % 3 == 0) slot = size - 1;
        input.add(data, i % opt.threads, static_cast<uint32_t>(slot));
    }
    return input;
}

#ifdef STUDY_HOOKS
using Callback = void (*)(uint64_t);
extern "C" __declspec(dllimport) unsigned Game(unsigned, Callback);
extern "C" __declspec(dllimport) unsigned Render(unsigned, Callback);

static void invoke(unsigned leaf, Callback callback)
{
    (leaf < 1024 ? Game : Render)(leaf % 1024, callback);
}

static thread_local uint64_t Site;
static thread_local unsigned Calls;
#endif

void discover_hooks(Domain& data)
{
#ifdef STUDY_HOOKS
    std::map<uint64_t, unsigned> ids;
    for (unsigned id = 0; id < 2048; ++id) {
        Calls = 0;
        invoke(id, [](uint64_t site) { Site = site; ++Calls; });
        if (Calls != 1 || !ids.emplace(Site, id).second) {
            throw std::runtime_error("expected one distinct /Gh site per leaf");
        }
    }
    for (const auto& pair : ids) {
        HMODULE image;
        auto site = pair.first;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(site), &image)) {
            throw std::runtime_error("cannot resolve hook image");
        }
        auto base = reinterpret_cast<uint64_t>(image);
        if (data.modules.empty() || data.modules.back().base != base) {
            data.modules.push_back({base, 0, {}});
        }
        auto& m = data.modules.back();
        m.keys.push_back(static_cast<uint32_t>(site - base));
        m.size = m.keys.back() + 1;
        data.flat.push_back(site);
        data.leaves.push_back(pair.second);
    }
    if (data.modules.size() != 2) throw std::runtime_error("expected two DLLs");
#else
    (void)data;
    throw std::runtime_error("/Gh harness requires MSVC x64");
#endif
}

namespace {

constexpr unsigned capacity = 512;
struct alignas(64) Chunk {
    std::atomic<bool> ready{false};
    bool last = false;
    unsigned used = 0;
    uint64_t sites[capacity];
};

struct Ring {
    std::array<Chunk, 4> chunks;
    alignas(64) unsigned head = 0;
    uint64_t stalls = 0;
    double push_ns = 0;
    alignas(64) unsigned tail = 0;
    bool done = false;

    // The producer owns the next chunk until release. Backpressure only
    // occurs on a full ring. There is one final marker even for idle threads.
    bool publish(bool last, const std::atomic<bool>& stop)
    {
        auto& chunk = chunks[head++ % chunks.size()];
        chunk.last = last;
        chunk.ready.store(true, std::memory_order_release);
        if (last) return true;
        auto& next = chunks[head % chunks.size()];
        while (next.ready.load(std::memory_order_acquire)) {
            if (stop.load()) return false;
            ++stalls;
            std::this_thread::yield();
        }
        return true;
    }

    bool push(uint64_t site, const std::atomic<bool>& stop)
    {
        auto& chunk = chunks[head % chunks.size()];
        chunk.sites[chunk.used++] = site;
        return chunk.used < capacity || publish(false, stop);
    }
};

#ifdef STUDY_HOOKS
thread_local Ring* Target;
thread_local std::atomic<bool>* Cancel;

void on_site(uint64_t site) noexcept
{
    // Return through the instrumented leaf before exiting the producer.
    if (!Target->push(site, *Cancel)) Target = nullptr;
}
#endif

// Partition a chunk by 16 KiB counter tile before incrementing. Repeated
// ordinals in a tile are updated serially by the sole consumer.
class Scatter {
    Counts offsets;
    std::array<uint32_t, capacity> slots{}, sorted{};
public:
    explicit Scatter(size_t keys) : offsets((keys + 4095) / 4096 + 1) {}

    void add(const Lookup& lookup, const Chunk& chunk, Counts& bank)
    {
        if (!chunk.used) return;
        lookup.batch(chunk.sites, chunk.used, slots.data());
        std::fill(offsets.begin(), offsets.end(), 0);
        for (unsigned i = 0; i < chunk.used; ++i) {
            if (slots[i] >= bank.size()) throw std::runtime_error("bad batch slot");
            ++offsets[(slots[i] >> 12) + 1];
        }
        for (size_t i = 1; i < offsets.size(); ++i) offsets[i] += offsets[i - 1];
        for (unsigned i = 0; i < chunk.used; ++i) {
            sorted[offsets[slots[i] >> 12]++] = slots[i];
        }
        for (unsigned i = 0; i < chunk.used; ++i) ++bank[sorted[i]];
    }
};

class Producers {
    const Options& opt;
    std::vector<Ring> rings;
    std::vector<std::thread> workers;
    std::mutex lock;
    std::condition_variable changed;
    unsigned generation = 0;
    std::atomic<bool> stop{false};
    std::exception_ptr failure;
    std::vector<VAs> sites;
    Scatter scatter;

    void cancel()
    {
        {
            std::lock_guard<std::mutex> guard(lock);
            stop.store(true);
        }
        changed.notify_all();
        for (auto& worker : workers) worker.join();
    }

    void produce(unsigned id, uint64_t mask)
    try {
        Pin pin(mask);
        auto& ring = rings[id];
#ifdef STUDY_HOOKS
        Target = &ring;
        Cancel = &stop;
#endif
        for (unsigned seen = 0;;) {
            {
                std::unique_lock<std::mutex> guard(lock);
                changed.wait(guard, [&] { return seen != generation || stop.load(); });
                if (stop.load()) return;
                seen = generation;
            }
            auto start = Clock::now();
#ifdef STUDY_HOOKS
            if (opt.hooks) {
                for (auto leaf : sites[id]) {
                    invoke(static_cast<unsigned>(leaf), on_site);
                    if (!Target) return;
                }
            } else
#endif
            {
                for (auto site : sites[id]) {
                    if (!ring.push(site, stop)) return;
                }
            }
            ring.push_ns += std::chrono::duration<double, std::nano>(
                Clock::now() - start).count();
            ring.publish(true, stop);
        }
    } catch (...) {
        std::lock_guard<std::mutex> guard(lock);
        failure = std::current_exception();
        stop.store(true);
    }

public:
    Producers(const Options& options, size_t keys, uint64_t mask)
        : opt(options), rings(opt.threads), scatter(keys)
    {
        try {
            for (unsigned i = 0; i < opt.threads; ++i) {
                workers.emplace_back(&Producers::produce, this, i, mask);
            }
        } catch (...) {
            cancel();
            throw;
        }
    }

    ~Producers() { cancel(); }

    void drain(Frame& input, const Lookup& lookup, Counts& bank)
    {
        {
            std::lock_guard<std::mutex> guard(lock);
            sites.swap(input.sites);
            ++generation;
        }
        changed.notify_all();
        unsigned remaining = opt.threads;
        for (auto& ring : rings) ring.done = false;
        while (remaining) {
            if (stop.load()) {
                std::lock_guard<std::mutex> guard(lock);
                std::rethrow_exception(failure);
            }
            bool active = false;
            for (auto& ring : rings) {
                if (ring.done) continue;
                auto& chunk = ring.chunks[ring.tail % ring.chunks.size()];
                if (!chunk.ready.load(std::memory_order_acquire)) continue;
                scatter.add(lookup, chunk, bank);
                active = true;
                if (chunk.last) {
                    ring.done = true;
                    --remaining;
                }
                ++ring.tail;
                chunk.used = 0;
                chunk.ready.store(false, std::memory_order_release);
            }
            if (!active) std::this_thread::yield();
        }
    }

    void report(uint64_t events)
    {
        double ns = 0;
        uint64_t stalls = 0;
        for (auto& ring : rings) {
            ns += ring.push_ns;
            stalls += ring.stalls;
        }
        std::cout << " producer_ns=" << ns / events << " yields=" << stalls;
    }
};

class Reference {
    Counts previous;
    std::vector<double> mean;
public:
    explicit Reference(size_t size) : previous(size), mean(size) {}

    FrameAnalysis analyze(const Counts& bank)
    {
        FrameAnalysis result;
        result.Top.fill(UINT32_MAX);
        double xx = 0, yy = 0, xy = 0;
        for (uint32_t id = 0; id < bank.size(); ++id) {
            const double x = bank[id], y = previous[id];
            xx += x * x;
            yy += y * y;
            xy += x * y;
            previous[id] = bank[id];
            double delta = x - mean[id];
            mean[id] = std::fma(2.0 / 61.0, delta, mean[id]);
            if (delta <= result.Delta.back()) continue;
            size_t pos = result.Top.size() - 1;
            while (pos && delta > result.Delta[pos - 1]) {
                result.Delta[pos] = result.Delta[pos - 1];
                result.Top[pos] = result.Top[pos - 1];
                --pos;
            }
            result.Delta[pos] = delta;
            result.Top[pos] = id;
        }
        if (xx && yy) result.Cosine = xy / std::sqrt(xx * yy);
        return result;
    }
};

} // namespace

Sample parse_sample(const std::string& line)
{
    Sample sample{};
    std::istringstream record(line);
    std::string extra;
    if (!(record >> sample.frame >> sample.tid >> sample.pc) || (record >> extra) ||
        sample.frame >= 1000000 || line.find('-') != std::string::npos) {
        throw std::runtime_error("malformed sample");
    }
    return sample;
}

void run_frames(const Domain& data, const Options& opt, const Lookup& lookup,
                std::istream* samples)
{
    const auto size = static_cast<uint32_t>(data.flat.size());
    std::vector<Counts> banks(opt.banks, Counts(size));
    Reference reference(size);
    std::vector<FrameAnalysis> analysis(opt.banks);
    std::vector<unsigned> totals(opt.banks);
    std::vector<double> drain_times(opt.banks);
    unsigned submitted = 0, collected = 0, updates = 0;
    uint64_t events = 0, misses = 0;
    double drain_us = 0, worst_us = 0;
#ifdef STUDY_CUDA
    std::unique_ptr<Gpu> gpu;
    if (opt.gpu) gpu = std::make_unique<Gpu>(size, opt.banks, opt.chm02);
    auto publish = [&](const FrameAnalysis& result) {
        if (result.SubsetSize) {
            ++updates;
            std::cout << "subset_size=" << result.SubsetSize
                      << " update_us=" << result.SubsetUs << '\n';
        }
    };
#endif
    bool previous_active = false;
    auto collect = [&]() {
        const auto& expected = analysis[collected % opt.banks];
        auto result = expected;
#ifdef STUDY_CUDA
        if (gpu) {
            result = gpu->Collect(collected);
            if (result.Top != expected.Top || result.Delta != expected.Delta ||
                !(std::abs(result.Cosine - expected.Cosine) < 1e-10)) {
                throw std::runtime_error("GPU analysis mismatch");
            }
            publish(result);
        }
#endif
        const auto count = totals[collected % opt.banks];
        const bool active = count != 0;
        const bool change = active && previous_active && result.Cosine < 0.5;
        previous_active = active;
        std::cout << "frame=" << collected << " cosine=" << result.Cosine
                  << " change=" << change << " count=" << count
                  << " drain_us=" << drain_times[collected % opt.banks]
                  << " spike=" << result.Delta[0] << " copy_us=" << result.CopyUs
                  << " gpu_us=" << result.AnalyzeUs << " hits=" << result.Hits
                  << " top=";
        for (size_t i = 0; i < result.Top.size() && result.Top[i] != UINT32_MAX; ++i) {
            if (i) std::cout << ',';
            std::cout << result.Top[i] << '/' << result.Delta[i];
        }
        std::cout << '\n';
        ++collected;
    };
    Placement placement(opt.consumer);
    Producers producers(opt, size, placement.producers);
    Pin pin(placement.consumer);
    auto epoch = Clock::now();
    unsigned late = 0;
    auto tick = [&](Frame input) {
        if (opt.hz) {
            std::this_thread::sleep_until(epoch +
                std::chrono::nanoseconds(1000000000ull * submitted / opt.hz));
        }
        // The previous generation leaves a bank only once the device
        // completion event has fired. Only this thread advances the epoch.
        if (submitted - collected == opt.banks) collect();
        unsigned slot = submitted % opt.banks;
        auto& bank = banks[slot];
        std::fill(bank.begin(), bank.end(), 0);
        auto begin = Clock::now();
        producers.drain(input, lookup, bank);
        auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
        totals[slot] = input.count;
        drain_times[slot] = elapsed;
        drain_us += elapsed;
        worst_us = std::max(worst_us, elapsed);
        if (bank != input.oracle) throw std::runtime_error("frame histogram mismatch");
        events += input.count;
#ifdef STUDY_CUDA
        if (gpu) gpu->Submit(submitted, bank.data());
#endif
        analysis[slot] = reference.analyze(bank);
        ++submitted;
        if (opt.hz && Clock::now() - epoch >
                std::chrono::nanoseconds(1000000000ull * submitted / opt.hz)) {
            ++late;
        }
    };

    if (samples) {
        Frame frame(data, opt);
        std::map<uint32_t, unsigned> threads;
        std::string line;
        while (std::getline(*samples, line)) {
            auto [number, tid, pc] = parse_sample(line);
            if (number < submitted) throw std::runtime_error("unordered sample");
            while (number > submitted) {
                tick(std::move(frame));
                frame = Frame(data, opt);
            }
            const auto slot = data.resolve(pc);
            if (slot == UINT32_MAX) {
                ++misses;
            } else {
                auto owner = threads.emplace(tid, unsigned(threads.size() % opt.threads));
                frame.add(data, owner.first->second, slot);
            }
        }
        if (!samples->eof() || (!events && !frame.count)) {
            throw std::runtime_error("no usable samples or input error");
        }
        tick(std::move(frame));
    } else {
        for (unsigned i = 0; i < opt.frames; ++i) tick(simulate(data, opt, i));
    }
    while (collected < submitted) collect();
#ifdef STUDY_CUDA
    if (gpu) publish(gpu->Finish());
#endif
    if (opt.chm02 && !updates) throw std::runtime_error("no GPU subset published");
    std::cout << "frames=" << submitted << " events=" << events << " misses=" << misses
              << " drain_us=" << drain_us / submitted << " max_drain_us=" << worst_us
              << " Mevents_s=" << events / drain_us << " updates=" << updates
              << " hz=" << opt.hz << " late=" << late
              << " producer_mask=" << placement.producers
              << " consumer_mask=" << placement.consumer << " L3_MiB=" << placement.cache_mib;
    producers.report(events);
    std::cout << std::endl;
}
