// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nbuf {

static_assert(std::atomic<size_t>::is_always_lock_free);

// One producer and one reader. Only chunk boundaries touch shared metadata.
// The reader may keep several chunks in flight, e.g. until DMA completes.
class Ring {
public:
    Ring(size_t chunk, size_t slots, uint32_t* external = nullptr)
        : chunk_(chunk), slots_(slots) {
        if (!chunk || !slots || slots > SIZE_MAX / chunk / sizeof(uint32_t)) {
            throw std::invalid_argument("invalid ring dimensions");
        }
        if (!external) {
            storage_.resize(chunk * slots);
            external = storage_.data();
        }
        data_ = external;
        lengths_.resize(slots);
    }

    // A failed push leaves the event with the caller. Retry for lossless capture.
    bool try_push(uint32_t rva) noexcept {
        if (!used_) {
            if (written_ - released_.load(std::memory_order_acquire) == slots_) {
                return false;
            }
            current_ = data_ + (written_ % slots_) * chunk_;
        }
        current_[used_++] = rva;
        if (used_ == chunk_) {
            flush();
        }
        return true;
    }

    void flush() noexcept {
        if (used_) {
            lengths_[written_ % slots_] = used_;
            used_ = 0;
            published_.store(++written_, std::memory_order_release);
        }
    }

    // Each successful peek reserves the next chunk until its FIFO release.
    size_t peek(const uint32_t*& data) noexcept {
        if (read_ == published_.load(std::memory_order_acquire)) {
            return 0;
        }
        const auto slot = read_++ % slots_;
        data = data_ + slot * chunk_;
        return lengths_[slot];
    }

    void release() noexcept {
        released_.store(++returned_, std::memory_order_release);
    }

private:
    const size_t chunk_, slots_;
    std::vector<uint32_t> storage_;
    std::vector<size_t> lengths_;
    uint32_t* data_;
    alignas(64) size_t written_ = 0, used_ = 0;
    uint32_t* current_ = nullptr;
    alignas(64) std::atomic<size_t> published_{0};
    alignas(64) size_t read_ = 0, returned_ = 0;
    alignas(64) std::atomic<size_t> released_{0};
};

// One aggregator is the *only* writer, even with many producer threads.
// Flip between batches after completing any pending reductions. The release
// store both advances the active bank and hands the old one to the analyzer.
class Banks {
public:
    explicit Banks(size_t count) : count_(count) {
        if (count < 2 || count > 8) {
            throw std::invalid_argument("expected 2 to 8 banks");
        }
    }

    size_t active() const noexcept {
        return active_.load(std::memory_order_acquire);
    }

    bool try_flip() noexcept {
        const auto next = (active() + 1) % count_;
        if (next == oldest_.load(std::memory_order_acquire)) {
            return false;
        }
        active_.store(next, std::memory_order_release);
        return true;
    }

    // Analyzer only. Recycle in the same order, after clearing the bank.
    bool ready(size_t& index) noexcept {
        if (read_ == active()) {
            return false;
        }
        index = read_;
        read_ = (read_ + 1) % count_;
        return true;
    }

    void recycle(size_t index) noexcept {
        oldest_.store((index + 1) % count_, std::memory_order_release);
    }

private:
    const size_t count_;
    alignas(64) std::atomic<size_t> active_{0};
    alignas(64) std::atomic<size_t> oldest_{0};
    size_t read_ = 0;
};

}  // namespace nbuf
