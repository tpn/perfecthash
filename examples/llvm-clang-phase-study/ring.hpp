// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>
#include <thread>

namespace study {

// One writer and one reader. Unsigned cursor distances are bounded by
// capacity even across wrap. Never drop events when the consumer stalls.
class Ring {
public:
    static constexpr uint32_t chunk = 64;

    void push(uint32_t value) {
        while (head - observed == capacity) {
            observed = read.load(std::memory_order_acquire);
            if (head - observed == capacity) {
                std::this_thread::yield();
            }
        }
        data[head++ % capacity] = value;
        written.store(head, std::memory_order_release);
        if (head % chunk == 0) {
            published.store(head, std::memory_order_release);
        }
    }

    uint32_t snapshot() const {
        return written.load(std::memory_order_acquire);
    }

    // Capture a precise producer boundary before draining an epoch. Only
    // the reader calls popUntil, with an outstanding snapshot of this ring.
    uint32_t popUntil(uint32_t* out, uint32_t end) {
        uint32_t n = end - tail;
        if (n > chunk) {
            n = chunk;
        }
        for (uint32_t i = 0; i < n; ++i) {
            out[i] = data[tail++ % capacity];
        }
        if (n) {
            read.store(tail, std::memory_order_release);
        }
        return n;
    }

    // Poll a separate cache line once per chunk. The exact write cursor
    // is shared only for epoch cuts and the final partial chunk. A cut
    // can leave tail up to chunk-1 events ahead of published.
    uint32_t popChunk(uint32_t* out) {
        auto ready = published.load(std::memory_order_acquire) - tail;
        if (ready < chunk || ready > capacity) {
            return 0;
        }
        return popUntil(out, tail + chunk);
    }

private:
    static constexpr uint32_t capacity = 4096;
    alignas(64) uint32_t data[capacity];
    alignas(64) std::atomic<uint32_t> written{0};
    uint32_t head = 0, observed = 0;
    alignas(64) std::atomic<uint32_t> published{0};
    alignas(64) std::atomic<uint32_t> read{0};
    uint32_t tail = 0;
};

} // namespace study
