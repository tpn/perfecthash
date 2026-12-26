// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "holoscan_perfecthash_sbe_op.hpp"
#include "cuda_utils.cuh"

#include <holoscan/testing/operator_test_harness.hpp>

#include <array>
#include <cstring>
#include <iostream>
#include <numeric>

template<class T>
std::shared_ptr<const T> upload(const T* source, size_t count) {
    auto buffer = std::make_shared<sbe::DeviceBuffer<T>>(count);
    sbe::check(cudaMemcpy(buffer->get(), source, count * sizeof(T),
                          cudaMemcpyHostToDevice));
    sbe::check(cudaStreamSynchronize(nullptr));
    return {buffer, buffer->get()};
}

int main() try {
    if (!sbe::available()) {
        return 77;
    }

    auto config = std::make_shared<sbe::SbeConfig>();
    config->keys.resize(1000);
    std::iota(config->keys.begin(), config->keys.end(), uint64_t{1});
    config->capacity = 1;
    config->books = {999, 0};

    // A v1 sparse quote for the last directory entry.
    std::array<uint8_t, sbe::SLOT_BYTES> slot{};
    auto put = [&](size_t offset, auto value) {
        std::memcpy(slot.data() + offset, &value, sizeof(value));
    };
    put(0, uint16_t{12});
    put(2, uint16_t{1});
    put(4, uint16_t{18502});
    put(6, uint16_t{1});
    put(8, uint64_t{1});
    put(20, uint16_t{56});
    put(22, uint16_t{1});
    put(24, uint64_t{123});
    put(32, int64_t{999900});
    put(40, int64_t{1000100});
    put(48, INT64_MIN);
    put(56, uint32_t{1});
    put(60, uint32_t{2});
    put(64, UINT32_MAX);
    put(68, uint16_t{65535});
    put(70, uint8_t{1});
    put(71, uint8_t{255});
    put(72, config->keys.back());

    const uint32_t length = 80;
    auto batch = std::make_shared<sbe::DeviceBatch>();
    batch->slots = upload(slot.data(), slot.size());
    batch->lengths = upload(&length, 1);
    batch->count = 1;

    auto graph = holoscan::testing::create_operator_test<sbe::PerfectHashSbeOp>(
        config, [batch](uint64_t token) { return token == 41 ? batch : nullptr; });
    graph.push("packets", uint64_t{41});
    graph.capture<uint64_t>("results");
    auto result = graph.run();
    if (!result.ok()) {
        throw std::runtime_error(result.describe_failure());
    }
    if (result.value<uint64_t>("results") != 41 ||
        batch->report.observations != 1 || batch->report.rejected_packets ||
        batch->states.size() != 2 || batch->states[0].quote_time != 123 ||
        batch->states[0].mid != 100.0 || batch->states[1].quote_time != 0) {
        throw std::runtime_error("unexpected SBE operator result");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
