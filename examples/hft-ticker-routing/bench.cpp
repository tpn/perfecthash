// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "baselines.hpp"
#include "pilot.hpp"
#include "timers.hpp"
#include <hdr_histogram.h>
#include <charconv>
#include <iostream>
#include <numeric>
#include <random>
#include <type_traits>

using namespace hft;

struct Probe {
    Key key;
    Book expected;
    unsigned address;
};

struct Trace {
    std::vector<Probe> probes;
    unsigned misses = 0;
    std::uint64_t sum = 0;

    Trace(const Keys& keys, bool options, unsigned n, unsigned seed, unsigned rate) {
        std::mt19937 rng(seed);
        std::vector<Book> rank(keys.size());
        std::iota(rank.begin(), rank.end(), 0);
        std::shuffle(rank.begin(), rank.end(), rng);
        std::vector<double> weights;
        for (std::size_t i = 1; i <= keys.size(); ++i) weights.push_back(1.0 / i);
        std::discrete_distribution<unsigned> zipf(weights.begin(), weights.end());
        probes.reserve(n);
        while (probes.size() < n) {
            const auto book = rank[zipf(rng)];
            for (unsigned burst = 1 + rng() % 4; burst && probes.size() < n; --burst) {
                const bool absent = rng() % 100 < rate;
                // Mix projection aliases with ordinary, valid nonmembers.
                const bool alias = rng() & 1;
                Key key = keys[book];
                if (absent) {
                    if (options) {
                        key += alias ? 1 : 500;
                    } else {
                        key ^= Key{'A' ^ ' '} << 32;
                        if (!alias) key = (key & ~Key{255}) | 'Z';
                    }
                }
                const auto want = absent ? miss : book;
                probes.push_back({key, want, static_cast<unsigned>(rng())});
                misses += absent;
                sum += want;
            }
        }
    }
};

class Histogram {
    hdr_histogram* data = nullptr;
public:
    Histogram() {
        if (hdr_init(1, 1LL << 44, 3, &data)) throw std::runtime_error("histogram");
    }
    Histogram(const Histogram&) = delete;
    ~Histogram() { hdr_close(data); }
    void record(std::uint64_t ticks) {
        if (ticks > (1ULL << 44) || !hdr_record_value(data, ticks)) {
            throw std::runtime_error("counter overflow");
        }
    }
    auto at(double p) const { return hdr_value_at_percentile(data, p); }
};

// Four pseudo-random level/risk counter updates between adjacent lookups.
// The 64 MiB working set is local to the pinned thread.
struct Pressure {
    std::vector<Key> words;
    explicit Pressure(bool active) : words(active ? 1 << 23 : 0) {}
    void touch(unsigned address) {
        if (words.empty()) return;
        for (int i = 0; i < 4; ++i) {
            address = address * 1664525U + 1013904223U;
            ++words[address >> 9];
        }
        asm volatile("" ::: "memory");
    }
};

// A packet is timed as one unit. A dependent single-message stream stores
// key[i] XOR expected[i-1], so the actual previous result unlocks the key.
struct Paired {
    Trace& trace;
    unsigned seed;
    std::uint64_t directory_ns, setup, jit;
    std::size_t index, bytes, key_count;

    void xor_previous() {
        Book previous = 0;
        for (auto& q : trace.probes) {
            q.key ^= previous;
            previous = q.expected;
        }
    }

    template<std::size_t Width, bool Dependent, bool Hints = false, class Route>
    void test(const char* name, const Route& route) {
        static_assert(!Dependent || Width == 1);
        if constexpr (Dependent) xor_previous();
        for (bool active : {false, true}) {
            Pressure book(active);
            Histogram hist;
            auto replay = [&](auto sample) {
                constexpr bool timed = decltype(sample)::value;
                std::uint64_t sum = 0;
                Book previous = 0;
                // The CLI requires a whole number of packets.
                for (std::size_t pos = 0; pos < trace.probes.size(); pos += Width) {
                    const auto* q = trace.probes.data() + pos;
                    std::array<Key, Width> input;
                    std::array<Book, Width> output;
                    for (std::size_t i = 0; i < Width; ++i) {
                        book.touch(q[i].address);
                        input[i] = q[i].key;
                    }

                    std::uint64_t start = 0;
                    if constexpr (timed) {
                        if constexpr (Width == 1) {
                            asm volatile("" :: "r"(input[0]) : "memory");
                            start = stamp();
                            asm volatile("" : "+r"(input[0]) : "r"(start) : "memory");
                        } else {
                            asm volatile("" :: "m"(input) : "memory");
                            start = stamp();
                            asm volatile("" : "+m"(input) : "r"(start) : "memory");
                        }
                    }
                    if constexpr (Dependent) input[0] ^= previous;
                    if constexpr (Hints) {
                        route.packet(input.data(), output.data(), Width);
                    } else {
                        for (std::size_t i = 0; i < Width; ++i) {
                            output[i] = route(input[i]);
                        }
                    }
                    if constexpr (Dependent) {
                        previous = output[0];
                        // Keep the dependency even after checking the result.
                        asm volatile("" : "+r"(previous));
                    }
                    if constexpr (timed) {
                        if constexpr (Width > 1) {
                            asm volatile("" :: "m"(output) : "memory");
                        }
                        const auto end = stamp(output[0]);
                        hist.record(end - start);
                        for (std::size_t i = 0; i < Width; ++i) {
                            if (output[i] != q[i].expected) {
                                throw std::runtime_error("paired probe mismatch");
                            }
                        }
                    } else {
                        for (auto id : output) sum += id;
                    }
                }
                return sum;
            };
            if (replay(std::false_type{}) != trace.sum) {
                throw std::runtime_error("paired warmup mismatch");
            }
            const auto start = now_ns();
            const auto sum = replay(std::false_type{});
            const auto elapsed = now_ns() - start;
            if (sum != trace.sum) throw std::runtime_error("paired pass mismatch");

            Histogram empty;
            for (unsigned i = 0; i < 10000; ++i) {
                const auto begin = stamp();
                empty.record(stamp() - begin);
            }
            replay(std::true_type{});
            const auto mode = Width > 1 ? "packet8" :
                              Dependent ? "dependent" : "independent";
            std::cout << "options," << name << ',' << seed << ',' << key_count << ','
                      << trace.probes.size() << ',' << trace.misses << ','
                      << book.words.size() * sizeof(Key) << ',' << directory_ns
                      << ',' << setup << ',' << jit << ',' << index << ',' << bytes
                      << ',' << elapsed << ',' << timer() << ',' << empty.at(50)
                      << ',' << mode << ',' << hist.at(50) << ',' << hist.at(99)
                      << ',' << hist.at(99.9) << ',' << hist.at(99.99) << std::endl;
        }
        if constexpr (Dependent) xor_previous();
    }
};

struct Run {
    const Keys& keys;
    Trace& trace;
    unsigned seed;
    std::uint64_t l2;
    bool options;
    std::uint64_t directory_ns;
    bool paired;

    template<class Route>
    void measure(const char* name, const Route& route, std::uint64_t setup,
                 std::size_t bytes, std::size_t index = 0, std::uint64_t jit = 0) {
        for (Book i = 0; i < keys.size(); ++i) {
            if (route(keys[i]) != i) throw std::runtime_error("book mismatch");
        }
        if (paired) {
            Paired trial{trace, seed, directory_ns, setup, jit, index, bytes, keys.size()};
            trial.test<1, false>(name, route);
            trial.test<1, true>(name, route);
            trial.test<packet_size, false>(name, route);
            if constexpr (std::is_same_v<Route, InlinePilot<PackedSlots>>) {
                trial.test<packet_size, false, true>("Prefetch8", route);
            }
            return;
        }
        for (bool active : {false, true}) {
            Pressure book(active);
            auto pass = [&] {
                std::uint64_t sum = 0;
                for (const auto& q : trace.probes) {
                    book.touch(q.address);
                    sum += route(q.key);
                }
                return sum;
            };
            if (pass() != trace.sum) throw std::runtime_error("warmup mismatch");
            const auto start = now_ns();
            const auto sum = pass();
            const auto elapsed = now_ns() - start;
            if (sum != trace.sum) throw std::runtime_error("pass mismatch");

            // Calibrate after warmup on the same core at each condition.
            Histogram empty;
            for (unsigned i = 0; i < 10000; ++i) {
                const auto begin = stamp();
                empty.record(stamp() - begin);
            }
            Histogram hist;
            for (const auto& q : trace.probes) {
                book.touch(q.address);
                auto key = q.key;
                // Fetch the input first, then release it to the inlined
                // lookup only after the opening timestamp is available.
                asm volatile("" :: "r"(key) : "memory");
                const auto begin = stamp();
                asm volatile("" : "+r"(key) : "r"(begin) : "memory");
                const auto result = route(key);
                const auto end = stamp(result);
                if (result != q.expected) throw std::runtime_error("probe mismatch");
                hist.record(end - begin);
            }

            // Only the independent pass includes updates in its timing. Sample
            // counters in another replay to avoid perturbing the latency run.
            auto count = [&](unsigned type, std::uint64_t config) {
                Counter event(type, config);
                if (!event.start()) return std::string("NA");
                const auto value = pass();
                const auto result = event.stop();
                if (value != trace.sum) throw std::runtime_error("counter pass mismatch");
                return result;
            };
            const auto l1 = count(PERF_TYPE_HW_CACHE, read_misses(PERF_COUNT_HW_CACHE_L1D));
            const auto ll = count(PERF_TYPE_HW_CACHE, read_misses(PERF_COUNT_HW_CACHE_LL));
            const auto mid = l2 ? count(PERF_TYPE_RAW, l2) : "NA";
            std::cout << (options ? "options" : "equity") << ',' << name << ','
                      << seed << ',' << keys.size() << ',' << trace.probes.size()
                      << ',' << trace.misses << ',' << book.words.size() * sizeof(Key)
                      << ',' << directory_ns << ',' << setup << ',' << jit << ','
                      << index << ',' << bytes << ',' << elapsed << ',' << timer()
                      << ',' << empty.at(50);
            for (double p : {50., 90., 99., 99.9, 99.99, 99.999, 99.9999, 100.}) {
                std::cout << ',' << hist.at(p);
            }
            std::cout << ',' << l1 << ',' << l2 << ',' << mid << ',' << ll << std::endl;
        }
    }

    template<class Route, class... Args>
    void baseline(const char* name, Args... args) {
        if (retained) throw std::runtime_error("map allocator imbalance");
        const auto begin = now_ns();
        Route route(keys, args...);
        const auto setup = now_ns() - begin;
        measure(name, route, setup, route.bytes());
    }

    void perfect(bool pilot) {
        const auto begin = now_ns();
        Router route(keys, options, pilot);
        const auto compiled = now_ns();
        route.compile();
        const auto end = now_ns();
        PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
        d.SizeOfStruct = sizeof(d);
        check(PhOnlineJitGetCudaTableDescriptor(route.handle(), &d), "descriptor");
        const auto index = d.TableDataSizeInBytes;
        // RawDog retains an extra padded copy for 16-bit assignments.
        const auto padding = d.Info.AssignedElementSizeInBytes == 2 ? index + 4 : 0;
        // Chm01 reserves a values array even though we use our own books.
        // The pilot solver reserves at least one remap element.
        const auto extra = pilot ? (d.RemapCount == 0 ? 1ULL : 0ULL) :
                                   d.Info.NumberOfTableElements;
        const auto total = index + padding + extra * sizeof(std::uint32_t) +
                           keys.size() * (sizeof(Key) + sizeof(Book));
        measure(pilot ? "CompactPilot" : "Chm01", route, end - begin,
                total, index, end - compiled);
    }

    template<class Slots>
    void inlined(const char* name) {
        const auto start = now_ns();
        InlinePilot<Slots> route(keys);
        const auto setup = now_ns() - start;
        measure(name, route, setup, route.bytes(), route.index_bytes());
    }

    void all() {
        // Rotate case order across independently seeded runs.
        const unsigned cases = paired ? 6 : 7;
        const unsigned first = paired ? (seed / 3) % cases : seed % cases;
        for (unsigned i = 0; i < cases; ++i) {
            switch ((first + i) % cases) {
            case 0: perfect(false); break;
            case 1: perfect(true); break;
            case 2:
                if (paired) inlined<SplitSlots>("InlineSplit");
                else baseline<Dictionary<Flat>>("absl");
                break;
            case 3:
                if (paired) inlined<PackedSlots>("InlinePacked");
                else baseline<Dictionary<Dense>>("ankerl");
                break;
            case 4: baseline<Dictionary<Robin>>("robin"); break;
            case 5:
                if (!paired) {
                    baseline<Sorted>("binary");
                    break;
                }
                [[fallthrough]];
            case 6:
#if defined(__x86_64__)
                if (__builtin_cpu_supports("bmi2")) baseline<Direct>("PEXT", options);
#endif
                break;
            }
        }
    }
};

template<class T = unsigned>
static T number(std::string_view text) {
    T value;
    auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::invalid_argument("expected unsigned decimal");
    }
    return value;
}

int main(int argc, char** argv) try {
    const bool paired = argc > 1 && std::string_view(argv[1]) == "--paired";
    if (paired) { --argc; ++argv; }
    if (argc != 5 && (paired || argc != 6)) {
        throw std::invalid_argument(
            "hft-bench CPU PROBES SEED MISS_PERCENT [L2_RAW]\n"
            "hft-bench --paired CPU PROBES SEED MISS_PERCENT");
    }
    const auto n = number(argv[2]), seed = number(argv[3]), rate = number(argv[4]);
    const auto l2 = argc == 6 ? number<std::uint64_t>(argv[5]) : 0;
    if (!n || n > 100000000 || rate > 100) throw std::invalid_argument("trace limits");
    if (paired && n % packet_size) {
        throw std::invalid_argument("paired probe count must be divisible by eight");
    }
    pin(std::string_view(argv[1]) == "auto" ? unsigned(sched_getcpu()) :
        number(argv[1]));
    std::cout << "directory,router,seed,keys,queries,misses,pressure_bytes,directory_ns,"
                 "setup_ns,jit_ns,index_bytes,total_bytes,pass_ns,timer,empty_p50,";
    if (paired) std::cout << "mode,p50,p99,p999,p9999\n";
    else std::cout << "p50,p90,p99,p999,p9999,p99999,p999999,max,l1d_miss,l2_config,"
                 "l2_miss,llc_miss\n";
    for (bool options : {false, true}) {
        if (paired && !options) continue;
        const auto start = now_ns();
        const auto keys = directory(options);
        const auto elapsed = now_ns() - start;
        Trace trace(keys, options, n, seed, rate);
        Run run{keys, trace, seed, l2, options, elapsed, paired};
        run.all();
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
