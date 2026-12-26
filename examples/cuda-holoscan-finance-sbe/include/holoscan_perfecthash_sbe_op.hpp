// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sbe_router_pipeline.hpp"

#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>

#include <functional>
#include <stdexcept>
#include <utility>

namespace sbe {

// A same-process ring owns this record until the sink consumes its token.
// Aliasing shared_ptrs can hold a single lease on both device arrays.
struct DeviceBatch {
    std::shared_ptr<const uint8_t> slots;     // count * SLOT_BYTES, ready
    std::shared_ptr<const uint32_t> lengths;  // count elements, ready
    uint32_t count = 0;
    Report report;
    std::vector<State> states;
};

struct SbeConfig {
    std::vector<uint64_t> keys;
    uint32_t capacity = 0;
    uint64_t midnight_ns = 0;
    Unknown policy = Unknown::RejectPacket;
    std::vector<uint32_t> books;  // snapshot order
};

// Holoscan 5 scalar ports carry opaque ring tokens. Connect a single ordered
// source and sink, with the ring's CUDA device current through start/stop.
// The ring must grant exclusive use per token and reclaim outstanding records
// on graph failure. An emit failure is terminal because run advances state.
class PerfectHashSbeOp final : public holoscan::Operator<> {
public:
    using Acquire = std::function<std::shared_ptr<DeviceBatch>(uint64_t)>;

    PerfectHashSbeOp(std::shared_ptr<const SbeConfig> config, Acquire acquire)
        : config_(std::move(config)), acquire_(std::move(acquire)) {
        if (!config_ || !acquire_) {
            throw std::invalid_argument("missing SBE configuration or ring");
        }
        for (auto book : config_->books) {
            if (book >= config_->keys.size()) {
                throw std::invalid_argument("snapshot book outside directory");
            }
        }
    }

    holoscan::Input<uint64_t> packets;
    holoscan::Output<uint64_t> results;

    void setup(holoscan::OperatorSpec& spec) override {
        spec.input(packets, "packets");
        spec.output(results, "results");
    }

    void start() override {
        pipeline_ = std::make_unique<Pipeline>(config_->keys, config_->capacity,
                                               config_->midnight_ns, config_->policy);
    }

    holoscan::expected<void, holoscan::Error>
    compute(holoscan::ExecutionContext&) override {
        auto token = packets.receive();
        if (!token) {
            return holoscan::make_unexpected(std::move(token).error());
        }
        try {
            auto batch = acquire_(token->data);
            if (!batch || !batch->slots || !batch->lengths ||
                !batch->count || batch->count > config_->capacity) {
                throw std::invalid_argument("invalid SBE ring batch");
            }
            batch->report = pipeline_->run(batch->slots.get(), batch->lengths.get(),
                                           batch->count);
            batch->states = pipeline_->snapshot(config_->books);
        } catch (const std::exception& error) {
            return holoscan::make_unexpected(
                holoscan::Error{holoscan::ErrorCode::kFailure, error.what()});
        }
        return results.emit(std::move(*token));
    }

    void stop() override { pipeline_.reset(); }

private:
    std::shared_ptr<const SbeConfig> config_;
    Acquire acquire_;
    std::unique_ptr<Pipeline> pipeline_;
};

} // namespace sbe
