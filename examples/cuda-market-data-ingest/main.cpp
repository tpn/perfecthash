// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "feed.hpp"
#include "router.hpp"
#include "transport.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>

#ifdef PH_INGEST_WITH_IBVERBS
#include <cuda_runtime_api.h>
#include <memory>
#include <new>
#endif

namespace ingest {
namespace {

constexpr uint64_t second = 1'000'000'000;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Trial {
    std::string mode, role = "loop", local = "127.0.0.1", peer = "127.0.0.1";
    Feed feed{30, 1500};
    unsigned packets = 32768, rate = 0, burst = socket_batch, port = 0;
    bool test = false;
    bool dedicated = false;

    // After 32 directory passes the hit permutation advances by 31
    // passes and the miss probes by one. Align this cycle to packets.
    unsigned templates() const {
        const unsigned cycle = 32000 * feed.roots;
        return std::min(sequences(), cycle / std::gcd(cycle, feed.entries));
    }

    // Test deliberately drops sequence 17 even on a perfect link.
    unsigned sequences() const { return packets + unsigned(test); }
    unsigned seq(unsigned i) const { return i + unsigned(test && i >= 17); }
};

Trial parse(int argc, char** argv) {
    require(argc >= 2, "Expected device-ring, udp-pinned, ibverbs-ud or host-test");
    Trial t;
    t.mode = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--test") {
            t.test = true;
            continue;
        }
        if (arg == "--dedicated-sender") {
            t.dedicated = true;
            continue;
        }
        require(++i < argc, "Missing value");
        const std::string value = argv[i];
        if (arg == "--role") t.role = value;
        else if (arg == "--local") t.local = value;
        else if (arg == "--peer") t.peer = value;
        else {
            unsigned n = 0;
            const auto end = value.data() + value.size();
            const auto r = std::from_chars(value.data(), end, n);
            require(r.ec == std::errc{} && r.ptr == end, "Invalid integer");
            if (arg == "--entries") t.feed.entries = n;
            else if (arg == "--options-roots") t.feed.roots = n;
            else if (arg == "--packets") t.packets = n;
            else if (arg == "--pps") t.rate = n;
            else if (arg == "--burst") t.burst = n;
            else if (arg == "--port") t.port = n;
            else throw std::invalid_argument("Unknown argument " + arg);
        }
    }
    require(t.mode == "device-ring" || t.mode == "udp-pinned" ||
            t.mode == "ibverbs-ud" || t.mode == "host-test", "Unknown mode");
    if (t.role == "loop") {
        require(!t.port && t.local == "127.0.0.1" && t.peer == t.local,
                "Loopback uses ephemeral ports on 127.0.0.1");
    } else {
        require((t.role == "send" || t.role == "receive") &&
                t.port >= 18500 && t.port <= 65534 && t.local != t.peer &&
                (t.mode == "udp-pinned" || t.mode == "ibverbs-ud") && !t.test,
                "Specify send/receive, distinct IPv4 addresses and a high port");
    }
    require(!t.dedicated || (t.mode == "ibverbs-ud" && t.role == "send" && t.rate),
            "--dedicated-sender requires ibverbs-ud --role send and nonzero --pps");
    if (t.test) {
        t.packets = (t.mode == "ibverbs-ud" ? ud_ring_size : ring_size) + 7;
        t.burst = 7; // Cross the ring boundary within a burst.
        t.rate = 0;
    }
    require(t.feed.entries && t.feed.entries <= max_entries &&
            t.feed.roots && t.feed.roots <= 1500 &&
            t.burst && t.burst <= socket_batch && t.packets &&
            (t.packets <= 250000 || (t.mode == "ibverbs-ud" &&
             t.packets <= 22000000 && t.rate)) &&
            (!t.rate || t.packets <= 4ull * t.rate), "Out of bounds or trial exceeds 4 s");
    require(size_t(t.templates()) * t.feed.entries <= 48000000,
            "Too many keys to precompute for this feed");
    return t;
}

template<class T>
void control_send(Transport& control, const T& value) {
    Slot slot;
    static_assert(sizeof(value) <= slot_bytes);
    std::memcpy(slot.bytes, &value, sizeof(value));
    control.send(&slot, 1, sizeof(value));
}

template<class T>
bool control_poll(Transport& control, T& value) {
    Descriptor d;
    if (!control.poll(&d, 1)) return false;
    require(d.payload_len == sizeof(value), "Bad control datagram");
    std::memcpy(&value, control.host[control.head].bytes, sizeof(value));
    control.release(1);
    return true;
}

struct Link {
    std::unique_ptr<Transport> control, data;

    Link(const Trial& t, bool receiver)
        : control(udp(t.local, uint16_t(t.port), t.peer, false)) {
        if (t.mode == "ibverbs-ud") {
#ifdef PH_INGEST_WITH_IBVERBS
            data = verbs(t.port ? t.local : "", receiver);
#else
            throw std::invalid_argument("Build with PH_INGEST_WITH_IBVERBS=ON");
#endif
        } else {
            data = udp(t.local, t.port ? uint16_t(t.port + 1) : 0, t.peer, receiver);
        }
    }

    // One setup exchange over UDP. Both remote endpoints bind the same
    // control port. Loopback passes independently assigned ports directly.
    void start(const Trial& t, const Address& control_peer) {
        control->connect(control_peer);
        struct Setup {
            Address address;
            uint32_t signature, ud, packets, entries, roots;
        };
        Setup own{data->address(), magic, t.mode == "ibverbs-ud",
                  t.packets, t.feed.entries, t.feed.roots}, other{};
        const auto timeout = now_ns() + 3 * second;
        if (t.role == "send") control_send(*control, own);
        else if (t.role == "receive") std::cerr << "READY\n";
        while (!control_poll(*control, other)) {
            require(now_ns() < timeout, "Setup timeout");
        }
        require(other.signature == magic && other.ud == own.ud &&
                other.packets == own.packets && other.entries == own.entries &&
                other.roots == own.roots, "Trial mismatch");
        data->connect(other.address);
        if (t.role != "send") control_send(*control, own);
    }
};

double mpps(uint64_t count, double ns) {
    return double(count) * 1000 / ns;
}

unsigned echo_bytes(unsigned entries) {
    return sizeof(Header) + entries * sizeof(uint32_t);
}

// The last burst owns its full pacing interval. Count a slower submission
// in full too, but never charge subsequent echo polling to the sender.
uint64_t send_interval(uint64_t completion_ns, unsigned packets, unsigned rate) {
    return rate ? std::max(completion_ns, second * packets / rate) : completion_ns;
}

// One TX worker owns staging, submission and send completions. The caller
// owns the receive queue and may see an echo before send() returns.
class DedicatedSender {
    const Trial& trial;
    std::vector<std::atomic<uint64_t>> stamps;
    std::atomic<bool> cancel{false};
    std::future<uint64_t> worker;

public:
    explicit DedicatedSender(const Trial& t)
        : trial(t), stamps(t.dedicated ? (t.packets + t.burst - 1) / t.burst : 0) {
        for (auto& stamp : stamps) stamp.store(0, std::memory_order_relaxed);
    }

    ~DedicatedSender() {
        // Stop pacing on an echo error. Join before releasing any storage.
        if (worker.valid()) {
            cancel.store(true, std::memory_order_relaxed);
            worker.wait();
        }
    }

    template<class Submit>
    void start(uint64_t deadline, Submit submit) {
        worker = std::async(std::launch::async, [this, deadline, submit] {
            const auto epoch = now_ns();
            auto wait_until = [&](uint64_t due) {
                for (;;) {
                    const auto now = now_ns();
                    require(now < deadline, "Send trial timeout");
                    require(!cancel.load(std::memory_order_relaxed),
                            "UD sender stopped");
                    if (now >= due) return now;
                }
            };
            unsigned first = 0;
            for (auto& stamp : stamps) {
                const auto count = std::min(trial.burst, trial.packets - first);
                const auto now = wait_until(epoch + second * first / trial.rate);
                stamp.store(now, std::memory_order_release);
                submit(first, count);
                first += count;
            }
            const auto ns = send_interval(now_ns() - epoch, first, trial.rate);
            wait_until(epoch + ns);
            return ns;
        });
    }

    uint64_t timestamp(unsigned seq) const {
        return stamps[seq / trial.burst].load(std::memory_order_acquire);
    }

    bool finished(uint64_t& ns) {
        const auto status = worker.wait_for(std::chrono::seconds(0));
        if (status != std::future_status::ready) {
            return false;
        }
        ns = worker.get();
        return true;
    }
};

// Timestamp each submitted burst and match replies by sequence. The peer
// returns every BookId, including misses, only after stream completion.
std::string send_trial(Trial t, Link& link, const Address& control_peer) {
    auto& tx = *link.data;
    const bool ud = t.mode == "ibverbs-ud";
    const auto bytes = payload_bytes(t.feed.entries);
    const unsigned period = t.templates();
    std::vector<Slot> packets(ud ? t.burst : t.packets);
    std::vector<uint8_t> pattern(ud ? size_t(period) * bytes : 0);
    std::vector<uint32_t> expected(ud ? size_t(period) * t.feed.entries : 0);
    std::vector<uint64_t> sent(t.dedicated ? 0 : t.sequences()), rtt(t.packets);
    rtt.clear();
    Sequence replies(t.sequences());
    if (ud) {
        for (unsigned seq = 0; seq < period; ++seq) {
            Slot slot;
            t.feed.write(slot, seq);
            std::memcpy(pattern.data() + size_t(seq) * bytes, &slot, bytes);
            for (unsigned j = 0; j < t.feed.entries; ++j) {
                expected[size_t(seq) * t.feed.entries + j] = t.feed.book(seq, j);
            }
        }
    } else {
        for (unsigned i = 0; i < t.packets; ++i) t.feed.write(packets[i], t.seq(i));
    }
    auto submit = [&](unsigned first, unsigned count) {
        if (ud) {
            for (unsigned i = 0; i < count; ++i) {
                const uint32_t seq = t.seq(first + i);
                const auto offset = size_t(seq % period) * bytes;
                std::memcpy(&packets[i], pattern.data() + offset, bytes);
                std::memcpy(packets[i].bytes, &seq, sizeof(seq));
            }
        }
        tx.send(packets.data() + (ud ? 0 : first), count, bytes);
    };
    DedicatedSender sender(t);
    // The peer starts its five seconds before we get its setup reply
    // and needs 100 ms of idle time if a packet is lost. Bound setup
    // and the duration send too, but keep both out of the rate.
    const auto receive_deadline = now_ns() + 5 * second;
    auto deadline = receive_deadline - second / 10;
    link.start(t, control_peer);

    const auto start = now_ns();
    unsigned offered = 0;
    uint64_t elapsed = 0, stop = deadline;
    bool announced = false;
    if (t.dedicated) sender.start(deadline, submit);
    while (true) {
        const auto now = now_ns();
        require(now < deadline, "Send trial timeout");
        if (t.dedicated) {
            if (!announced && sender.finished(elapsed)) offered = t.packets;
        } else if (offered < t.packets && (!t.test || replies.unique == offered) &&
                   (!t.rate || now - start >= second * offered / t.rate)) {
            const auto count = std::min(t.burst, t.packets - offered);
            for (unsigned i = 0; i < count; ++i) sent[t.seq(offered + i)] = now;
            submit(offered, count);
            offered += count;
            if (offered == t.packets) {
                elapsed = send_interval(now_ns() - start, offered, t.rate);
            }
        }
        if (offered == t.packets && !announced &&
            (t.dedicated || now_ns() - start >= elapsed)) {
            // The final submit or worker handoff can cross the deadline.
            require(now_ns() < deadline, "Send trial timeout");
            control_send(*link.control, elapsed);
            require(now_ns() < deadline, "Send trial timeout");
            announced = true;
            deadline = receive_deadline + second; // Drain echoes only.
            stop = now_ns() + second / 4;
        }

        Descriptor desc[batch_size];
        const auto n = tx.poll(desc, batch_size);
        for (unsigned i = 0; i < n; ++i) {
            const auto* p = tx.host[tx.head + i].bytes + desc[i].payload_offset;
            Header h;
            require(desc[i].payload_len == echo_bytes(t.feed.entries), "Bad echo length");
            std::memcpy(&h, p, sizeof(h));
            require(h.signature == magic && h.entry_count == t.feed.entries &&
                    h.seq_num < t.sequences(), "Bad echo header");
            const auto when = t.dedicated ? sender.timestamp(h.seq_num)
                                          : sent[h.seq_num];
            require(when && when <= desc[i].rx_timestamp_ns, "Bad echo timestamp");
            if (ud) {
                const auto* want = expected.data() + size_t(h.seq_num % period) * h.entry_count;
                require(!std::memcmp(want, p + sizeof(h), h.entry_count * sizeof(uint32_t)),
                        "Returned BookId mismatch");
            } else {
                uint32_t books[max_entries];
                std::memcpy(books, p + sizeof(h), h.entry_count * sizeof(uint32_t));
                t.feed.verify(h.seq_num, books);
            }
            if (replies.record(h.seq_num)) {
                rtt.push_back(desc[i].rx_timestamp_ns - when);
            }
        }
        if (n) {
            tx.release(n);
            if (announced) stop = now_ns() + second / 4;
        }
        if (announced && (replies.unique == offered || now_ns() >= stop)) break;
    }
    require(!rtt.empty(), "No verified echoes");
    if (t.test) require(replies.gaps() == 1 && !replies.duplicates, "Echo gap check");
    std::ostringstream out;
    out << std::fixed << std::setprecision(6)
        << "sent=" << offered << " target_pps=" << t.rate
        << " send_ns=" << elapsed
        << " offered_mpps=" << mpps(offered, double(elapsed))
        << " echoes=" << replies.unique << " echo_duplicates=" << replies.duplicates;
    for (const auto p : {500u, 990u, 999u}) {
        const auto rank = (p * uint64_t(rtt.size()) + 999) / 1000 - 1;
        auto nth = rtt.begin() + size_t(rank);
        std::nth_element(rtt.begin(), nth, rtt.end());
        const double us = *nth / 1000.0;
        const char* label = p == 500 ? "50" : p == 990 ? "99" : "99.9";
        out << " rtt_p" << label << "_us=" << us
            << " half_rtt_p" << label << "_us=" << us / 2;
    }
    if (tx.sndbuf) out << " sender_sndbuf=" << tx.sndbuf << " sender_rcvbuf=" << tx.rcvbuf;
    return out.str();
}

// Exercise the worker and partial last burst without an RDMA device.
void test_dedicated_sender() {
    Trial t;
    t.dedicated = true;
    t.packets = 129;
    t.rate = 1'000'000;
    unsigned offered = 0;
    uint64_t ns = 0;
    DedicatedSender sender(t);
    require(!sender.timestamp(0), "Unexpected initial timestamp");
    sender.start(now_ns() + 6 * second, [&](unsigned first, unsigned count) {
        require(first == offered && count == (first == 128 ? 1u : 64u),
                "Incorrect UD burst");
        require(sender.timestamp(first) &&
                sender.timestamp(first) == sender.timestamp(first + count - 1),
                "Unpublished UD burst");
        offered += count;
    });
    while (!sender.finished(ns)) {}
    require(offered == t.packets && ns >= second * t.packets / t.rate,
            "Incomplete paced send");

    DedicatedSender expired(t);
    expired.start(now_ns(), [](unsigned, unsigned) {
        throw std::logic_error("Submitted after deadline");
    });
    bool timed_out = false;
    try {
        while (!expired.finished(ns)) {}
    } catch (const std::runtime_error& e) {
        timed_out = std::string(e.what()) == "Send trial timeout";
    }
    require(timed_out, "Expired sender did not time out");

    DedicatedSender failed(t);
    failed.start(now_ns() + 6 * second, [](unsigned, unsigned) {
        throw std::logic_error("Injected send error");
    });
    try {
        while (!failed.finished(ns)) {}
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error("Lost sender error");
}

void host_test() {
    test_dedicated_sender();
    require(send_interval(500, 64, 10000) == 6'400'000, "Final pacing interval");
    require(send_interval(7'000'000, 64, 10000) == 7'000'000, "Slow submission");
    require(send_interval(500, 64, 0) == 500, "Unpaced submission");
#ifdef PH_INGEST_WITH_IBVERBS
    test_discovery();
#endif
    // Check an unaligned packet cycle against literal generation, including
    // the last entries before wrap and both hit and miss probes after it.
    Trial trial;
    trial.feed = {30, 1};
    trial.packets = 10000;
    require(trial.templates() == 3200, "Template period");
    for (uint32_t seq = 0; seq < trial.packets; ++seq) {
        Slot a, b;
        const uint32_t index = seq % trial.templates();
        trial.feed.write(a, index);
        std::memcpy(a.bytes, &seq, sizeof(uint32_t));
        trial.feed.write(b, seq);
        require(!std::memcmp(&a, &b, payload_bytes(trial.feed.entries)),
                "Template key mismatch");
        uint32_t books[max_entries];
        for (unsigned j = 0; j < trial.feed.entries; ++j) {
            books[j] = trial.feed.book(index, j);
        }
        trial.feed.verify(seq, books);
    }
    // Check the rolling verifier against the scalar generator. Sequence 1
    // at width 31 starts on a miss, then resumes with the next hit.
    for (Feed f : {Feed{31, 1}, Feed{33, 4}, Feed{max_entries, 1500}}) {
        for (uint32_t seq : {0u, 1u, 31u, 0xffffffffu}) {
            uint32_t books[max_entries];
            for (unsigned i = 0; i < f.entries; ++i) books[i] = f.book(seq, i);
            f.verify(seq, books);
            for (unsigned i = 0; i < f.entries; ++i) {
                books[i] ^= 1;
                bool rejected = false;
                try {
                    f.verify(seq, books);
                } catch (const std::runtime_error&) {
                    rejected = true;
                }
                require(rejected, "Corrupt BookId accepted");
                books[i] ^= 1;
            }
        }
    }
    Sequence ids(6);
    for (unsigned id : {3, 2, 0, 4, 2}) ids.record(id);
    require(ids.gaps() == 2 && ids.duplicates == 1, "Sequence tracking");
    auto a = udp("127.0.0.1", 0, "127.0.0.1", false);
    auto b = udp("127.0.0.1", 0, "127.0.0.1", false);
    a->connect(b->address());
    b->connect(a->address());
    Slot batch[8]{};
    Feed feed{max_entries, 1500};
    for (unsigned i = 0; i < 8; ++i) feed.write(batch[i], i);
    a->send(batch, 8, payload_bytes(feed.entries));
    const auto timeout = now_ns() + second;
    for (unsigned i = 0; i < 8; ++i) {
        Descriptor d;
        while (!b->poll(&d, 1)) require(now_ns() < timeout, "Host UDP timeout");
        require(d.payload_len == payload_bytes(feed.entries) && !d.payload_offset &&
                !std::memcmp(&batch[i], b->host + b->head, d.payload_len), "Host UDP");
        b->release(1);
    }
}

#ifdef PH_INGEST_CUDA
void check_route(const Feed& feed, const Result& result) {
    const auto& d = result.desc;
    require(d.status == Status::routed && d.entry_count == feed.entries,
            "Packet rejected or wrong entry count");
    feed.verify(d.seq_num, result.books);
}

#ifdef PH_INGEST_WITH_IBVERBS
// Transport tests drain seven packets at a time. Exercise the mapped GPU
// path at the UD limit without relying on a particular CQ poll size.
void test_ud_batches(const Trial& t, Router& router) {
    constexpr unsigned slots = 257;
    void *raw = nullptr, *alias = nullptr;
    auto error = cudaHostAlloc(&raw, slots * sizeof(Slot), cudaHostAllocMapped);
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    std::unique_ptr<void, decltype(&cudaFreeHost)> storage(raw, cudaFreeHost);
    error = cudaHostGetDevicePointer(&alias, raw, 0);
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    auto* ring = new (raw) Slot[slots]{};
    const auto* device = static_cast<const Slot*>(alias);
    std::vector<Descriptor> desc(slots);
    const auto length = uint16_t(payload_bytes(t.feed.entries));
    for (unsigned i = 0; i < slots; ++i) {
        t.feed.write(ring[i], t.seq(i), 40);
        desc[i] = {now_ns(), 0, 40, length, 0, Status::ready};
    }
    std::vector<Result> out(slots);
    for (unsigned count : {129u, 256u}) {
        router.route(device, desc.data(), out.data(), count);
        for (unsigned i = 0; i < count; ++i) {
            require(out[i].desc.seq_num == t.seq(i), "UD batch sequence");
            check_route(t.feed, out[i]);
        }
        require(out[count].desc.status == Status::ready, "UD batch overrun");
    }
    try {
        router.route(device, desc.data(), out.data(), slots);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Oversized UD batch accepted");
}
#endif

void device_trial(const Trial& t, Router& router) {
    std::vector<Slot> packets(t.packets);
    std::vector<Descriptor> desc(t.packets);
    std::vector<Result> results(t.packets);
    for (uint16_t offset : {0, 40, 42}) {
        const auto length = uint16_t(payload_bytes(t.feed.entries));
        const unsigned repeats = t.test ? 1 : 64;
        for (unsigned i = 0; i < t.packets; ++i) {
            t.feed.write(packets[i], t.seq(i), offset);
            desc[i] = {now_ns(), 0, offset, length, 0, Status::ready};
        }
        const auto ns = router.ceiling_ns(packets.data(), desc.data(), results.data(),
                                          t.packets, repeats);
        Sequence seen(t.sequences());
        for (unsigned i = 0; i < t.packets; ++i) {
            const auto& d = results[i].desc;
            require(d.seq_num == t.seq(i) && d.payload_offset == offset &&
                    d.payload_len == length && d.rx_timestamp_ns == desc[i].rx_timestamp_ns,
                    "Descriptor mismatch");
            seen.record(d.seq_num);
            check_route(t.feed, results[i]);
        }
        require(seen.gaps() == unsigned(t.test), "Device gap check");
        const double rate = mpps(uint64_t(t.packets) * repeats, ns);
        std::cout << "offset=" << offset << " mem_mode=device"
                  << " slots=" << t.packets << " repeats=" << repeats
                  << " mpps=" << rate << " mlookups_s=" << rate * t.feed.entries
                  << " gaps=" << seen.gaps() << '\n';
    }
    if (t.test) {
#ifdef PH_INGEST_WITH_IBVERBS
        test_ud_batches(t, router);
#endif
        // A payload ending exactly at the last byte is valid.
        desc[7].payload_offset = uint16_t(slot_bytes - desc[7].payload_len);
        t.feed.write(packets[7], t.seq(7), desc[7].payload_offset);
        desc[0].payload_offset = slot_bytes - 1;
        desc[1].payload_len--;
        desc[2].payload_len = 7;
        desc[3].status = Status::invalid;
        // Keep lengths consistent to exercise the independent count guard.
        const Header bad[] = {{4, uint16_t(t.feed.entries), 0},
                              {5, max_entries + 1, magic}, {6, 0, magic}};
        for (const auto& h : bad) {
            auto& d = desc[h.seq_num];
            d.payload_len = uint16_t(payload_bytes(h.entry_count));
            std::memcpy(packets[h.seq_num].bytes + d.payload_offset, &h, sizeof(h));
        }
        router.ceiling_ns(packets.data(), desc.data(), results.data(), 8, 1);
        require(results[7].desc.seq_num == t.seq(7), "End-of-slot sequence");
        check_route(t.feed, results[7]);
        for (unsigned i = 0; i < 7; ++i) {
            require(results[i].desc.status == Status::invalid, "Malformed slot accepted");
        }
    }
}

void receive_trial(const Trial& t, Router& router, Link& link, const Address& peer) {
    auto& rx = *link.data;
    Sequence seen(t.sequences());
    const auto limit = t.mode == "ibverbs-ud" ? route_batch_size : socket_batch;
    // Allocate once before setup. The wider UD echo batch alone is 512 KiB.
    std::vector<Descriptor> desc(limit);
    std::vector<Result> out(limit);
    std::vector<Slot> echo(limit);
    link.start(t, peer);
    const auto deadline = now_ns() + 5 * second;
    uint64_t first = 0, last = 0, elapsed = 0, stop = deadline;
    for (;;) {
        const auto now = now_ns();
        require(now < deadline, "Receive trial timeout");
        const auto n = rx.poll(desc.data(), limit);
        if (!n) {
            rx.progress();
            // Read the sender duration only when the data queue is empty.
            // Allow the control datagram to overtake the last data burst.
            if (!elapsed && control_poll(*link.control, elapsed)) {
                require(elapsed && elapsed <= 5 * second, "Invalid sender duration");
                stop = now + second / 10;
            }
            if (elapsed && (seen.unique == t.packets || now >= stop)) break;
            continue;
        }
        if (!first) first = desc[0].rx_timestamp_ns;
        router.route(rx.device + rx.head, desc.data(), out.data(), n);
        last = now_ns();
        rx.release(n);
        for (unsigned i = 0; i < n; ++i) {
            check_route(t.feed, out[i]);
            const auto& d = out[i].desc;
            require(!t.test || d.seq_num != 17, "Missing sequence unexpectedly received");
            seen.record(d.seq_num);
            const Header h{d.seq_num, d.entry_count, magic};
            std::memcpy(echo[i].bytes, &h, sizeof(h));
            std::memcpy(echo[i].bytes + sizeof(h), out[i].books,
                        d.entry_count * sizeof(uint32_t));
        }
        rx.send(echo.data(), n, echo_bytes(t.feed.entries));
        if (elapsed) stop = now_ns() + second / 10;
    }

    // Also retire the last bank when missing packets end the trial on idle.
    rx.drain();
    if (t.test) require(seen.gaps() == 1 && !seen.duplicates, "Receive gap check");
    const unsigned lost = t.packets - seen.unique;
    const double rate = mpps(seen.unique, double(std::max(elapsed, last - first)));
    std::cout << "mem_mode=" << rx.mem_mode << " mtu=" << rx.mtu
              << " interface_mtu=" << link.control->mtu
              << " received=" << seen.unique << " duplicates=" << seen.duplicates
              << " gaps=" << seen.gaps() << " loss_pct=" << lost * 100.0 / t.packets
              << " route_window_ns=" << (last - first)
              << " achieved_mpps=" << rate
              << " mlookups_s=" << rate * t.feed.entries
              << " payload_gbps=" << rate * payload_bytes(t.feed.entries) * .008;
    if (rx.rcvbuf) {
        std::cout << " receiver_rcvbuf=" << rx.rcvbuf << " receiver_sndbuf=" << rx.sndbuf;
    }
    std::cout << '\n';
    require(seen.unique, "No packets routed");
}
#endif

void run(const Trial& t) {
    if (t.mode == "host-test") return host_test();
    std::cout << std::fixed << std::setprecision(6) << "mode=" << t.mode
              << " role=" << t.role << " options=" << 1000 * t.feed.roots
              << " entries=" << t.feed.entries;
    if (t.role != "receive" && t.mode != "device-ring") {
        std::cout << " burst=" << t.burst;
        if (t.dedicated) std::cout << " dedicated_sender=1";
    }
    std::cout << '\n';
    if (t.role == "send") {
        Link sender(t, false);
        std::cout << send_trial(t, sender, sender.control->address()) << '\n';
        return;
    }
#ifdef PH_INGEST_CUDA
    if (!gpu_available()) throw Unavailable("CUDA device with memory pools required");
    Router router(directory(t.feed.roots));
    if (t.mode == "device-ring") return device_trial(t, router);

    // Resolve any lazy kernel loading before the sender starts its clock.
    Slot probe{};
    t.feed.write(probe, 0);
    Descriptor desc{now_ns(), 0, 0, uint16_t(payload_bytes(t.feed.entries)),
                    0, Status::ready};
    Result result{};
    router.ceiling_ns(&probe, &desc, &result, 1, 1);
    check_route(t.feed, result);

    Link receiver(t, true);
    if (t.role == "receive") {
        receive_trial(t, router, receiver, receiver.control->address());
    } else {
        Link sender(t, false);
        Trial remote = t;
        remote.role = "send";
        const Address a = receiver.control->address(), b = sender.control->address();
        auto stats = std::async(std::launch::async, [&] { return send_trial(remote, sender, a); });
        try {
            receive_trial(t, router, receiver, b);
        } catch (...) {
            // A sender failure can also cause the receiver to time out.
            try {
                stats.get();
            } catch (const std::exception& e) {
                std::cerr << "Loopback sender failed. " << e.what() << '\n';
            }
            throw;
        }
        std::cout << stats.get() << '\n';
    }
#else
    throw std::invalid_argument("Build with PH_INGEST_CUDA=ON for GPU routing");
#endif
}

} // namespace
} // namespace ingest

int main(int argc, char** argv) {
    try {
        const uint16_t endian = 1;
        ingest::require(*reinterpret_cast<const unsigned char*>(&endian) == 1,
                        "This wire format requires little-endian hosts");
        ingest::run(ingest::parse(argc, argv));
    } catch (const ingest::Unavailable& error) {
        std::cerr << error.what() << '\n';
        return 77;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
