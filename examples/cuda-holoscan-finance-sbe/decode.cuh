// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sbe_router_pipeline.hpp"
#include "cuda_utils.cuh"
#include <cstring>

namespace sbe {

constexpr unsigned FULL = 0xffffffffu;
constexpr unsigned THREADS = 128;
constexpr unsigned WARPS = THREADS / 32;

// Physical ranges are allocated in warp completion order. Packet::offset
// restores wire order without a separate prefix scan.
struct Packet {
    uint64_t seq, first, last;
    uint32_t count, offset, kept;
    uint32_t rejected;
};

struct Totals {
    uint32_t rows, drops;
};

struct Flags {
    uint8_t kind, status;
    uint16_t valid;
};

struct Columns {
    uint64_t *seq, *time;
    uint32_t* book;
    Flags* flags;
    double *bid, *ask, *last, *bid_size, *ask_size, *qty;

    __device__ void store(uint32_t i, const Observation& o) const {
        seq[i] = o.wire_seq;
        time[i] = o.time;
        book[i] = o.book;
        flags[i] = {o.kind, o.status, o.valid_quote};
        bid[i] = o.bid;
        ask[i] = o.ask;
        last[i] = o.last;
        bid_size[i] = o.bid_size;
        ask_size[i] = o.ask_size;
        qty[i] = o.qty;
    }

    __device__ Observation load(uint32_t i) const {
        const auto f = flags[i];
        return {seq[i], time[i], book[i], f.kind, f.status, f.valid,
                bid[i], ask[i], last[i], bid_size[i], ask_size[i], qty[i]};
    }
};

struct Storage {
    DeviceBuffer<uint64_t> stamps;
    DeviceBuffer<uint32_t> books;
    DeviceBuffer<Flags> flags;
    DeviceBuffer<double> fields;
    Columns columns;

    explicit Storage(size_t n)
        : stamps(2*n), books(n), flags(n), fields(6*n),
          columns{stamps.get(), stamps.get()+n, books.get(), flags.get(),
                  fields.get(), fields.get()+n, fields.get()+2*n,
                  fields.get()+3*n, fields.get()+4*n, fields.get()+5*n} {}
};

// CUDA devices are little-endian. Use fixed-size copies so external byte
// buffers need no type punning or special alignment beyond the slot stride.
template<class T>
__device__ T read(const uint8_t* p) {
    T value;
    memcpy(&value, p, sizeof(value));
    return value;
}

__device__ double price(int64_t value) {
    return value == INT64_MIN ? missing : double(value) / 10000.0;
}

__device__ double size_field(const uint8_t* p) {
    const auto value = read<uint32_t>(p);
    return value == UINT32_MAX ? missing : double(value);
}

__device__ bool spread_ok(int64_t bid, int64_t ask) {
    if (bid <= 0 || ask < bid) {
        return false;
    }
#if defined(__SIZEOF_INT128__) && (__CUDACC_VER_MAJOR__ > 11 || __CUDACC_VER_MINOR__ >= 6)
    return 200 * __int128(ask - bid) <= __int128(ask) + bid;
#else
    return uint64_t(ask - bid) <= (uint64_t(ask) + uint64_t(bid)) / 200;
#endif
}

struct Candidate {
    Observation obs;
    uint64_t key;
};

__device__ bool parse(const uint8_t* e, uint32_t stride, bool sparse,
                      uint64_t midnight, uint32_t books, unsigned lane,
                      uint64_t seq, Candidate& item) {
    auto& o = item.obs;
    o.wire_seq = seq + lane;
    o.time = read<uint64_t>(e);
    o.kind = e[46];
    o.status = e[47];
    o.book = read<uint16_t>(e+44);
    item.key = sparse ? read<uint64_t>(e+48) : 0;
    if (o.time < midnight || o.time - midnight >= DAY_NS ||
        (lane && o.time < read<uint64_t>(e-stride)) ||
        o.kind < 1 || o.kind > 3 ||
        (o.status != 2 && o.status != 17 && (o.kind == 3 || o.status != 255)) ||
        (sparse ? (o.book != UINT16_MAX || item.key == UINT64_MAX)
                : (o.book == UINT16_MAX || o.book >= books))) {
        return false;
    }

    const bool quote = o.kind == 1, trade = o.kind == 2;
    const auto bid = read<int64_t>(e+8), ask = read<int64_t>(e+16);
    o.bid = quote ? price(bid) : missing;
    o.ask = quote ? price(ask) : missing;
    o.last = trade ? price(read<int64_t>(e+24)) : missing;
    o.bid_size = quote ? size_field(e+32) : missing;
    o.ask_size = quote ? size_field(e+36) : missing;
    o.qty = trade ? size_field(e+40) : missing;
    o.valid_quote = quote && o.status != 2 && o.bid_size > 0 &&
                    o.ask_size > 0 && spread_ok(bid, ask);
    return true;
}

template<class Map>
__device__ void route(Map map, Candidate item, Packet p, Packet* result,
                      Columns out, Totals* totals, Unknown policy) {
    const unsigned lane = threadIdx.x % 32;
    auto& o = item.obs;
    if (lane < p.count && o.book == UINT16_MAX) {
        o.book = map.find(item.key);
    }
    const unsigned keep = __ballot_sync(FULL, lane < p.count && o.book != UINT32_MAX);
    p.kept = __popc(keep);
    if (p.kept != p.count && policy == Unknown::RejectPacket) {
        p.rejected = true;
        p.kept = 0;
    }
    if (p.kept) {
        p.first = __shfl_sync(FULL, o.time, __ffs(keep)-1);
        p.last = __shfl_sync(FULL, o.time, 31-__clz(keep));
        if (!lane) {
            p.offset = atomicAdd(&totals->rows, p.kept);
        }
        p.offset = __shfl_sync(FULL, p.offset, 0);
        if (keep & (1u << lane)) {
            out.store(p.offset + __popc(keep & ((1u << lane)-1)), o);
        }
    }
    if (!lane) {
        if (!p.rejected && p.kept != p.count) {
            atomicAdd(&totals->drops, p.count - p.kept);
        }
        *result = p;
    }
}

template<bool Separate, class Map>
__global__ void decode(const uint8_t* slots, const uint32_t* lengths, uint32_t n,
                       uint64_t midnight, uint32_t books, Unknown policy, Map map,
                       Candidate* staging, Packet* packets, Columns out, Totals* totals) {
    const uint32_t i = blockIdx.x * WARPS + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    if (i >= n) {
        return;
    }
    const auto len = lengths[i];
    const auto d = slots + size_t(i) * SLOT_BYTES;
    Packet p{};
    Candidate item{};
    p.rejected = len < 24 || len > SLOT_BYTES;
    if (!p.rejected) {
        const bool sparse = read<uint16_t>(d+6) != 0;
        const uint32_t stride = read<uint16_t>(d+20);
        p.seq = read<uint64_t>(d+8);
        p.count = read<uint16_t>(d+22);
        p.rejected = read<uint16_t>(d) != 12 || read<uint16_t>(d+2) != 1 ||
                     read<uint16_t>(d+4) != 18502 ||
                     (sparse ? stride < 56 || (stride & 7) : stride != 48) ||
                     p.count > MAX_ENTRIES || 24u + p.count * stride != len ||
                     (p.count && (!p.seq || p.seq > INT64_MAX - p.count));
        if (!p.rejected) {
            const bool bad = lane < p.count &&
                !parse(d + 24 + lane * stride, stride, sparse, midnight,
                       books, lane, p.seq, item);
            p.rejected = __ballot_sync(FULL, bad) != 0;
        }
    }
    if (p.rejected || !p.count || Separate) {
        if (!lane) {
            packets[i] = p;
        }
        if (Separate && !p.rejected && lane < p.count) {
            staging[i * MAX_ENTRIES + lane] = item;
        }
        return;
    }
    route(map, item, p, packets+i, out, totals, policy);
}

template<class Map>
__global__ void lookup(Map map, const Candidate* staging, uint32_t n,
                       Packet* packets, Columns out, Totals* totals, Unknown policy) {
    const uint32_t i = blockIdx.x * WARPS + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    if (i >= n) {
        return;
    }
    const auto p = packets[i];
    __syncwarp(FULL);  // Finish every read before route replaces this packet.
    if (!p.rejected && p.count) {
        Candidate item{};
        if (lane < p.count) {
            item = staging[i * MAX_ENTRIES + lane];
        }
        route(map, item, p, packets+i, out, totals, policy);
    }
}

} // namespace sbe
