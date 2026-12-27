// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ring.hpp"
#include "scatter.hpp"
#include "table.hpp"

#include <algorithm>
#include <exception>
#include <functional>
#include <thread>

namespace nbuf {

using Words = std::vector<uint32_t>;

// The aggregator visits rings round-robin. Epoch boundaries refer to consumed
// chunks, so they cannot cut through a writer's scatter or partial reduction.
class Pipeline {
public:
    using Inspect = std::function<void(const Words&, size_t)>;

    Pipeline(const Table& table, Method method, size_t keys, size_t chunk,
             size_t count, size_t epoch_chunks, Inspect inspect = {})
        : table_(table), scatter_(method, keys, chunk), indices_(chunk),
          banks_(count), counters_(count, Words(keys)), totals_(keys),
          epoch_chunks_(epoch_chunks), inspect_(std::move(inspect)) {
        if (!epoch_chunks || epoch_chunks > UINT32_MAX / chunk) {
            throw std::invalid_argument("epoch exceeds 32-bit counters");
        }
    }

    // Single run. The caller owns the rings and supplies the exact population.
    void start(const std::vector<Ring*>& inputs, size_t events,
               std::function<void()> pin = {}) {
        if (!events || events > UINT32_MAX || inputs.empty()) {
            throw std::invalid_argument("invalid population");
        }
        analyzer_ = std::thread([this, events] {
            try {
                analyze(events);
            } catch (...) {
                analyzer_error_ = std::current_exception();
                cancel();
            }
        });
        worker_ = std::thread([this, inputs, events, pin] {
            try {
                if (pin) {
                    pin();
                }
                ready_.store(true, std::memory_order_release);
                aggregate(inputs, events);
            } catch (...) {
                worker_error_ = std::current_exception();
                cancel();
            }
        });
        while (!ready_.load(std::memory_order_acquire) && !cancelled()) {
            std::this_thread::yield();
        }
    }

    const Words& join() {
        worker_.join();
        analyzer_.join();
        if (worker_error_) {
            std::rethrow_exception(worker_error_);
        }
        if (analyzer_error_) {
            std::rethrow_exception(analyzer_error_);
        }
        return totals_;
    }

    void cancel() { cancelled_.store(true, std::memory_order_release); }
    bool cancelled() const { return cancelled_.load(std::memory_order_acquire); }

    ~Pipeline() {
        cancel();
        if (worker_.joinable()) {
            worker_.join();
        }
        if (analyzer_.joinable()) {
            analyzer_.join();
        }
    }

private:
    void aggregate(const std::vector<Ring*>& inputs, size_t remaining) {
        size_t next = 0, chunks = 0, population = 0;
        while (remaining && !cancelled()) {
            auto& ring = *inputs[next];
            next = (next + 1) % inputs.size();
            const uint32_t* data;
            const size_t count = ring.peek(data);
            if (!count) {
                std::this_thread::yield();
                continue;
            }
            if (count > indices_.size() || count > remaining) {
                throw std::runtime_error("unexpected chunk length");
            }
            table_.batch(data, count, indices_.data());
            ring.release();
            const size_t b = banks_.active();
            auto* counters = counters_[b].data();
            scatter_.update(counters, indices_.data(), count);
            population += count;
            remaining -= count;
            if (++chunks == epoch_chunks_ || !remaining) {
                scatter_.finish(counters);
                populations_[b] = population;
                while (!banks_.try_flip() && !cancelled()) {
                    std::this_thread::yield();
                }
                chunks = population = 0;
            }
        }
    }

    void analyze(size_t remaining) {
        while (remaining && !cancelled()) {
            size_t b;
            if (!banks_.ready(b)) {
                std::this_thread::yield();
                continue;
            }
            auto& values = counters_[b];
            if (inspect_) {
                inspect_(values, populations_[b]);
            }
            for (size_t i = 0; i < values.size(); ++i) {
                totals_[i] += values[i];
                values[i] = 0;
            }
            remaining -= populations_[b];
            banks_.recycle(b);
        }
    }

    const Table& table_;
    Scatter scatter_;
    Words indices_;
    Banks banks_;
    std::vector<Words> counters_;
    Words totals_;
    size_t epoch_chunks_;
    size_t populations_[8]{};
    Inspect inspect_;
    std::atomic<bool> ready_{false}, cancelled_{false};
    std::thread analyzer_, worker_;
    std::exception_ptr analyzer_error_, worker_error_;
};

}  // namespace nbuf
