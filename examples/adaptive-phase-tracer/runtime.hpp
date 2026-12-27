// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tables.hpp"
#include <atomic>
#include <chrono>
#include <thread>

namespace adaptive {

using Clock = std::chrono::steady_clock;
using Entry = PH_ONLINE_JIT_INDEX32_FN;
using Counts = std::vector<uint64_t>;
constexpr unsigned stride = 1024;
static_assert(std::atomic<Entry>::is_always_lock_free &&
              sizeof(std::atomic<Entry>) == 8);
static_assert(std::atomic<uint64_t>::is_always_lock_free);

struct Sample {
    uint32_t key;
    Clock::time_point time;
};

// One producer and one consumer. A full ring loses a sample, never a hit.
class Ring {
public:
    static constexpr unsigned capacity = 4096;

    bool push(Sample sample) noexcept
    {
        auto pos = head.load(std::memory_order_relaxed);
        // Reuse the producer's last observation until all those free slots
        // have been filled. Refreshing on every hit bounces the tail line.
        if (pos - oldest == capacity) {
            oldest = tail.load(std::memory_order_acquire);
            if (pos - oldest == capacity) {
                return false;
            }
        }
        samples[pos % capacity] = sample;
        head.store(pos + 1, std::memory_order_release);
        return true;
    }

    bool pop(Sample &sample) noexcept
    {
        auto pos = tail.load(std::memory_order_relaxed);
        if (pos == head.load(std::memory_order_acquire)) {
            return false;
        }
        sample = samples[pos % capacity];
        tail.store(pos + 1, std::memory_order_release);
        return true;
    }

private:
    alignas(64) uint64_t oldest = 0;
    alignas(64) std::atomic<uint64_t> head{0};
    alignas(64) std::atomic<uint64_t> tail{0};
    alignas(64) Sample samples[capacity];
};

struct Dispatch {
    std::atomic<Entry> active;
    std::atomic<uint64_t> epoch{0};
};

// Register one Reader per thread before starting the manager. Each thread
// keeps its own pointer to its slot. finish() is terminal for that reader.
struct Reader {
    explicit Reader(size_t size) : counters(size) {}

    uint32_t hit(Dispatch &dispatch, uint32_t key) noexcept
    {
        auto index = dispatch.active.load(std::memory_order_acquire)(key);
        ++counters[index];
        if ((++tick & (stride - 1)) == 0) {
            sample(dispatch, key);
        }
        return index;
    }

    void finish() noexcept { seen.store(UINT64_MAX, std::memory_order_release); }
    bool done() const { return seen.load(std::memory_order_acquire) == UINT64_MAX; }

    Counts counters;
    uint64_t tick = 0;
    uint64_t dropped = 0;
    alignas(64) std::atomic<uint64_t> seen{0};
    Ring ring;

private:
    void sample(Dispatch &dispatch, uint32_t key) noexcept
    {
        auto epoch = dispatch.epoch.load(std::memory_order_acquire);
        if (epoch != seen.load(std::memory_order_relaxed)) {
            seen.store(epoch, std::memory_order_release);
        }
        if (!ring.push({key, Clock::now()})) {
            ++dropped;
        }
    }
};

// The manager is the only writer. Cached tables outlive the readers, so
// switching between two of them needs just the store to active. Temporary
// tables belong to this publisher, which must also outlive all readers.
class Publisher {
public:
    Publisher(Dispatch &dispatch, std::vector<Reader *> slots)
        : dispatch(dispatch), slots(std::move(slots)) {}

    void cached(const Table &table) { publish(table.fn); }

    void replace(std::unique_ptr<Table> next)
    {
        publish(next->fn);
        current = std::move(next);
    }

    uint64_t retired = 0;

private:
    void publish(Entry next)
    {
        dispatch.active.store(next, std::memory_order_release);
        if (!current) {
            return;
        }
        // Publish the epoch AFTER the function. Once a reader acknowledges
        // this epoch its previous call has returned and its next acquire of
        // active must see this store or a later one. Only the writer waits.
        auto target = dispatch.epoch.load(std::memory_order_relaxed) + 1;
        dispatch.epoch.store(target, std::memory_order_release);
        for (auto *slot : slots) {
            while (slot->seen.load(std::memory_order_acquire) < target) {
                std::this_thread::yield();
            }
        }
        current.reset();
        ++retired;
    }

    Dispatch &dispatch;
    std::vector<Reader *> slots;
    std::unique_ptr<Table> current;
};

} // namespace adaptive
