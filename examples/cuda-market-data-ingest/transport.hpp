// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "wire.hpp"
#include <array>
#include <memory>
#include <stdexcept>
#include <string>

namespace ingest {

using Address = std::array<uint8_t, 32>;
struct Unavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One owner per endpoint, except that a connected UD feed sender may
// run send() on a separate thread. Only that thread touches its TX
// queue, completions and staging. The caller owns poll() and release()
// and joins the sender before teardown. Poll returns a contiguous run
// starting at head. Release only after the GPU or host has finished reading.
struct Transport {
    const Slot* device = nullptr; // GPU receiver
    const Slot* host = nullptr;   // CPU echo receiver
    unsigned head = 0;
    unsigned mtu = 0;
    int rcvbuf = 0, sndbuf = 0; // UDP socket defaults, in bytes
    const char* mem_mode = "host";

    virtual ~Transport() = default;
    virtual Address address() const = 0;
    virtual void connect(const Address& peer) = 0;
    virtual unsigned poll(Descriptor* desc, unsigned limit) = 0;
    virtual void release(unsigned count) = 0;
    // Retire completed sends on idle polls and wait for outstanding ones
    // before reporting results. Synchronous transports need neither step.
    virtual void progress() {}
    virtual void drain() {}
    // Submit equally sized packets up to the endpoint limit, bytes at offset 0.
    // Source storage can be reused on return.
    virtual void send(const Slot* packets, unsigned count, unsigned bytes) = 0;
};

// Bind a numeric IPv4 address, port 0 selects an ephemeral port.
// address() returns the bound port in the first two bytes (big endian).
// Use the supplied peer IP and the port passed to connect().
std::unique_ptr<Transport> udp(const std::string& local, uint16_t port,
                               const std::string& peer_ip, bool gpu_rx);

#ifdef PH_INGEST_WITH_IBVERBS
void test_discovery();
// Empty local IP selects an active local RoCE IPv4 GID for loopback.
std::unique_ptr<Transport> verbs(const std::string& local, bool gpu_rx);
#endif

} // namespace ingest
