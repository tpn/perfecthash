// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "pipeline.hpp"

#include <future>
#include <iostream>
#include <numeric>

using namespace nbuf;

static void require(bool pass) {
    if (!pass) {
        throw std::runtime_error("ring or epoch invariant failed");
    }
}

static void boundaries() {
    uint32_t external[6]{};
    Ring ring(3, 2, external);
    const uint32_t *first, *second;
    require(!ring.peek(first));
    require(ring.try_push(10) && !ring.peek(first));
    ring.flush();
    require(ring.peek(first) == 1 && first == external && first[0] == 10);
    require(ring.try_push(20) && ring.try_push(21) && ring.try_push(22));
    require(ring.peek(second) == 3 && second[2] == 22);
    require(!ring.try_push(30) && first[0] == 10);
    ring.release();
    require(ring.try_push(30) && second[0] == 20);
    ring.flush();
    ring.release();
    require(ring.peek(first) == 1 && first[0] == 30);
    ring.release();

    for (size_t count = 2; count <= 8; ++count) {
        Banks banks(count);
        for (size_t i = 0; i < 1000; ++i) {
            size_t b;
            for (size_t j = 1; j < count; ++j) {
                require(banks.try_flip());
            }
            require(!banks.try_flip());
            for (size_t j = 0; j < count - 1; ++j) {
                require(banks.ready(b) && b == (i * (count - 1) + j) % count);
            }
            require(!banks.ready(b) && !banks.try_flip());
            for (size_t j = 0; j < count - 1; ++j) {
                banks.recycle((i * (count - 1) + j) % count);
            }
        }
    }
}

// One ring with alternating single-key runs gives every epoch a distinct
// signature. Hold the analyzer back and end with a partial chunk and epoch.
static void ordered(const Table& table, const Words& keys, size_t banks) {
    constexpr size_t chunk = 17;
    constexpr size_t events = chunk * 3 * 129 + 7;
    size_t next = 0;
    bool matched = true;
    Ring ring(chunk, 2);
    Pipeline pipeline(table, Method::Banks, keys.size(), chunk, banks, 3,
        [&](const Words& values, size_t count) {
            const size_t epoch = next / (chunk * 3);
            const size_t length = std::min(events - next, chunk * 3);
            Words expected(keys.size());
            expected[epoch] = uint32_t(length);
            matched = matched && count == length && values == expected;
            next += count;
            std::this_thread::yield();
        });
    pipeline.start({&ring}, events);
    for (size_t i = 0; i < events; ++i) {
        while (!ring.try_push(keys[i / (chunk * 3)])) {
            if (pipeline.cancelled()) {
                pipeline.join();
            }
            std::this_thread::yield();
        }
    }
    ring.flush();
    pipeline.join();
    require(matched && next == events);
}

static void stress(const Table& table, const Words& keys, size_t threads,
                   size_t count, Method method) {
    // Two passes over the image plus a producer-specific final ordinal.
    // Check the base counts per epoch and each producer's total at drain.
    const size_t chunk = keys.size() * 2 + 1;
    constexpr size_t per_producer = 31;
    const size_t chunks = threads * per_producer;
    std::vector<std::unique_ptr<Ring>> rings;
    std::vector<Ring*> inputs;
    for (size_t i = 0; i < threads; ++i) {
        rings.emplace_back(std::make_unique<Ring>(chunk, 2));
        inputs.push_back(rings.back().get());
    }
    size_t epochs = 0;
    Pipeline pipeline(table, method, keys.size(), chunk, count, 7,
        [&](const Words& values, size_t events) {
            require(events == chunk * std::min<size_t>(7, chunks - epochs * 7));
            const size_t base = (events / chunk) * 2;
            size_t extra = 0;
            for (size_t i = 0; i < values.size(); ++i) {
                require(values[i] >= base && (i < threads || values[i] == base));
                extra += values[i] - base;
            }
            require(extra == events / chunk);
            ++epochs;
        });
    pipeline.start(inputs, chunks * chunk);
    std::vector<std::thread> producers;
    // Block during thread creation. Spinning 32 readers on a common
    // start flag can starve its store under ThreadSanitizer.
    std::promise<void> start;
    const auto go = start.get_future().share();
    try {
        for (size_t i = 0; i < threads; ++i) {
            producers.emplace_back([&, i, go] {
                go.wait();
                for (size_t j = 0; j < chunk * per_producer; ++j) {
                    const size_t offset = j % chunk;
                    const auto key = offset == chunk - 1 ? keys[i] :
                                     keys[(i + offset) % keys.size()];
                    while (!inputs[i]->try_push(key)) {
                        if (pipeline.cancelled()) {
                            return;
                        }
                        std::this_thread::yield();
                    }
                }
            });
        }
    } catch (...) {
        pipeline.cancel();
        start.set_value();
        for (auto& producer : producers) {
            producer.join();
        }
        throw;
    }
    start.set_value();
    for (auto& producer : producers) {
        producer.join();
    }
    Words expected(keys.size(), uint32_t(chunks * 2));
    for (size_t i = 0; i < threads; ++i) {
        expected[i] += per_producer;
    }
    require(pipeline.join() == expected);
    require(epochs == (chunks + 6) / 7);
}

int main() try {
    boundaries();
    Words keys(257);
    std::iota(keys.begin(), keys.end(), 1024);
    Table table(keys);
    for (size_t count : {2, 4, 8}) {
        ordered(table, keys, count);
    }
    for (auto method : methods) {
        for (size_t count : {2, 4, 8}) {
            for (size_t threads : {16, 32}) {
                stress(table, keys, threads, count, method);
            }
        }
    }
    std::cout << "verified all rotations and per-epoch histograms\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
