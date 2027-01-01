// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "lookups.hpp"
#include "unwind_hash.hpp"

#include <PerfectHash/PerfectHashOnlineJit.h>

#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace {
using Context = PH_ONLINE_JIT_CONTEXT;
using Table = PH_ONLINE_JIT_TABLE;
using Handle = std::unique_ptr<Table, decltype(&PhOnlineJitReleaseTable)>;
constexpr uint32_t unsupported = 0xe0040230u;
constexpr uint32_t best_exhausted = 0xe0040081u;
constexpr auto hash_id = PhOnlineJitHashXorShiftMultiplyRX;
constexpr auto coverage = PhOnlineJitBestCoverageLowestCacheLinesForKeysSubset;
constexpr uint64_t page_mask = ~uint64_t{65535};

void check(int32_t result, const char* operation) {
    if (result != 0) {
        std::ostringstream error;
        error << operation << " failed (0x" << std::hex
              << static_cast<uint32_t>(result) << ')';
        throw std::runtime_error(error.str());
    }
}

bool has_bmi2() {
#if defined(_MSC_VER) && defined(_M_X64)
    int regs[4];
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 8)) != 0;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("bmi2");
#else
    return false;
#endif
}

unsigned bits(uint64_t mask) {
    unsigned n = 0;
    while (mask) {
        ++n;
        mask &= mask - 1;
    }
    return n;
}

// Keeping the highest differing bit of each adjacent pair preserves order
// under parallel bit extraction. The library may keep extra bits as well.
unsigned critical_bits(const std::vector<uint64_t>& keys) {
    uint64_t mask = 0;
    for (size_t i = 1; i < keys.size(); ++i) {
        uint64_t diff = keys[i - 1] ^ keys[i];
        for (unsigned shift = 1; shift < 64; shift <<= 1) {
            diff |= diff >> shift;
        }
        mask |= diff ^ (diff >> 1);
    }
    return bits(mask);
}

// The loop trip count depends only on array size. The conditional update
// lets optimizing compilers use a conditional move for the search step.
template<class T>
uint32_t predecessor(const std::vector<T>& sorted, T key) {
    size_t pos = 0;
    for (size_t n = sorted.size(); n > 1; n -= n / 2) {
        const size_t probe = pos + n / 2;
        pos = sorted[probe] <= key ? probe : pos;
    }
    return static_cast<uint32_t>(pos);
}

uint32_t index64(Table* table, uint64_t key) {
    uint32_t slot;
    check(PhOnlineJitIndex64(table, key, &slot), "Index64");
    return slot;
}

struct Builder {
    std::unique_ptr<Context, decltype(&PhOnlineJitClose)> context{
        nullptr, PhOnlineJitClose};
    PH_ONLINE_JIT_CREATE_FLAGS flags{};
    uint64_t bytes = 0, attempts = 0;
    uint32_t min_width = 16;
    unsigned projected = 0;
    unsigned portable = 0;

    Builder(bool pilot, unsigned preset, bool large_pages) {
        Context* raw = nullptr;
        if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
            throw std::runtime_error("OnlineJit ABI mismatch");
        }
        check(PhOnlineJitOpen(&raw), "Open");
        context.reset(raw);
        check(PhOnlineJitSetMaxConcurrency(raw, 1), "Concurrency");
        check(PhOnlineJitSetDeterministicRngSeed(raw, 50903, 1), "Seed");
        flags.KeysAreSorted = 1;
        flags.LargePages = large_pages;
        flags.DisableLargePages = !large_pages;
        if (pilot) {
            flags.CompactPilot = 1;
        } else {
            flags.FastRange = 1;
            const auto bank = preset == 1 ? PhOnlineJitFastRangePresetL1
                                          : PhOnlineJitFastRangePresetL2;
            check(PhOnlineJitSetFastRangeOptions(raw, 0, 0, bank), "FastRange");
        }
    }

    Handle compile(Table* raw) {
        Handle table(raw, PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_TABLE_INFO info{};
        PH_ONLINE_JIT_TABLE_METRICS metrics{};
        check(PhOnlineJitGetTableInfo(raw, &info), "TableInfo");
        check(PhOnlineJitGetTableMetrics(raw, &metrics), "TableMetrics");
        bytes += metrics.TableDataSizeInBytes;
        attempts += metrics.NumberOfAttempts;
        if (info.DownsizeBitmap) {
            projected = bits(info.DownsizeBitmap);
        }

        // A successful strict D32 request guarantees the native prefetch
        // pipeline. CHM negotiates the widest supported logical batch.
        const bool pilot = flags.CompactPilot;
        PH_ONLINE_JIT_COMPILE_FLAGS options{};
        options.DeepPrefetchBatch = pilot;
        options.StrictVectorWidth = pilot;
        uint32_t width = 0;
        auto backend = PhOnlineJitBackendAuto;
        const auto result = PhOnlineJitCompileTableEx(
            context.get(), raw, PhOnlineJitBackendRawDogJit, 16,
            PhOnlineJitMaxIsaAuto, &options, &backend, &width);
        if (static_cast<uint32_t>(result) == unsupported) {
            ++portable;
            width = 1;
        } else {
            check(result, "CompileTableEx");
            if (backend != PhOnlineJitBackendRawDogJit ||
                (pilot && width != 16)) {
                throw std::runtime_error("Unexpected JIT dispatch");
            }
        }
        min_width = std::min(min_width, width);
        return table;
    }

    template<class T>
    Handle build(const std::vector<T>& keys, const std::vector<T>& subset) {
        Table* raw = nullptr;
        auto* ctx = context.get();
        check(PhOnlineJitClearBestGraphOptions(ctx), "ClearBestGraph");
        int32_t result = 0;
        PH_ONLINE_JIT_BEST_GRAPH_FLAGS fixed{};
        fixed.FixedAttempts = 1;
        for (auto budget : {32u, 256u}) {
            if constexpr (sizeof(T) == 4) {
                if (!subset.empty()) {
                    check(PhOnlineJitSetBestGraphOptions32(
                        ctx, coverage, budget, &fixed,
                        subset.data(), subset.size()),
                        "BestGraph32");
                }
                result = PhOnlineJitCreateTable32Ex(
                    ctx, hash_id, keys.data(), keys.size(), &flags, &raw);
            } else {
                if (!subset.empty()) {
                    check(PhOnlineJitSetBestGraphOptions64(
                        ctx, coverage, budget, &fixed,
                        subset.data(), subset.size()),
                        "BestGraph64");
                }
                result = PhOnlineJitCreateTable64Ex(
                    ctx, hash_id, keys.data(), keys.size(), &flags, &raw);
                if (static_cast<uint32_t>(result) == unsupported) {
                    return Handle(nullptr, PhOnlineJitReleaseTable);
                }
            }
            if (static_cast<uint32_t>(result) != best_exhausted) {
                break;
            }
            attempts += budget;
        }
        check(result, "CreateTable");
        return compile(raw);
    }
};
}  // namespace

const char* method_name(Method method) {
    switch (method) {
    case Method::Pdata: return "pdata-two-level-bsearch";
    case Method::Flat: return "flat-va64-bsearch";
    case Method::Rva32: return "ph-two-level-rva32";
    case Method::Downsize64: return "ph-unified-downsize64";
    case Method::CompactPilot: return "ph-unified-compactpilot";
    }
    throw std::invalid_argument("Unknown method");
}

struct Lookup::Impl {
    Method method;
    const std::vector<Module>& modules;
    const std::vector<uint64_t>& flat;
    std::vector<uint32_t> offsets;
    std::unique_ptr<Builder> builder;
    Handle unified{nullptr, PhOnlineJitReleaseTable};
    std::vector<Handle> per_module;
    std::vector<uint32_t> owners, remap;
    std::string description;

    Impl(Method m, const std::vector<Module>& images,
         const std::vector<uint64_t>& keys)
        : method(m), modules(images), flat(keys) {}

    uint32_t owner(uint64_t va) const {
        const auto end = std::upper_bound(
            modules.begin(), modules.end(), va,
            [](uint64_t key, const Module& image) { return key < image.base; });
        return static_cast<uint32_t>(end - modules.begin() - 1);
    }

    // The first hash indexes occupied Windows allocation granules. This
    // requires no per-image alignment stronger than the normal 64 KiB.
    void dispatch() {
        if (modules.size() == 1) {
            return;
        }
        std::vector<uint64_t> pages;
        for (uint32_t id = 0; id < modules.size(); ++id) {
            const auto& image = modules[id];
            for (auto rva : image.keys) {
                const auto page = (image.base + rva) & page_mask;
                if (pages.empty() || page != pages.back()) {
                    pages.push_back(page);
                    owners.push_back(id);
                } else if (owners.back() != id) {
                    // A custom layout shares a granule. Use range dispatch.
                    owners.clear();
                    return;
                }
            }
        }
        unified = builder->build(pages, {});
        if (!unified) {
            owners.clear();
        }
    }

    void batch_rva(const uint64_t* keys, uint32_t n, uint32_t* out) const;
};

Lookup::Lookup(Method method, const std::vector<Module>& modules,
               const std::vector<uint64_t>& flat,
               const std::vector<uint64_t>& subset, unsigned preset,
               bool large_pages)
    : impl(std::make_unique<Impl>(method, modules, flat)) {
    if (modules.empty() || flat.empty() || flat.size() > UINT32_MAX ||
        (preset != 1 && preset != 2)) {
        throw std::invalid_argument("Invalid lookup domain or preset");
    }
    auto& state = *impl;
    std::ostringstream info;
    if (method == Method::Pdata || method == Method::Rva32) {
        uint32_t offset = 0;
        for (const auto& module : modules) {
            state.offsets.push_back(offset);
            offset += static_cast<uint32_t>(module.keys.size());
        }
    }
    if (method == Method::Pdata || method == Method::Flat) {
        const size_t width = method == Method::Pdata ? 4 : 8;
        info << "key_bytes=" << flat.size() * width;
        state.description = info.str();
        return;
    }

    const bool pilot = method == Method::CompactPilot;
    state.builder = std::make_unique<Builder>(pilot, preset, large_pages);
    auto& builder = *state.builder;
    if (method == Method::Rva32) {
        state.dispatch();
        info << "dispatch=" << (modules.size() == 1 ? "single" :
                                state.unified ? "downsize64" : "range")
             << " pages=" << state.owners.size();
        auto probe = subset.begin();
        for (const auto& module : modules) {
            std::vector<uint32_t> local;
            while (probe != subset.end() && *probe - module.base < module.size) {
                local.push_back(static_cast<uint32_t>(*probe++ - module.base));
            }
            state.per_module.push_back(builder.build(module.keys, local));
        }
    } else if (pilot) {
        state.unified = builder.build(flat, {});
        if (!state.unified) {
            throw std::runtime_error("CompactPilot creation unsupported");
        }
        // Pilot slots are a permutation. Charge its inverse to both memory
        // and lookup time so the histogram has identical IDs on every path.
        std::vector<uint32_t> slots(flat.size());
        check(PhOnlineJitIndex64Batch(state.unified.get(), flat.data(),
                                     flat.size(), slots.data()), "Pilot slots");
        state.remap.resize(flat.size(), UINT32_MAX);
        for (uint32_t i = 0; i < slots.size(); ++i) {
            if (slots[i] >= flat.size() || state.remap[slots[i]] != UINT32_MAX) {
                throw std::runtime_error("Invalid pilot permutation");
            }
            state.remap[slots[i]] = i;
        }
        info << "d32=" << !builder.portable;
    } else {
        state.unified = builder.build(flat, subset);
        info << "critical_bits=" << critical_bits(flat);
        if (!state.unified) {
            state.description = info.str() + " status=downsize-unsupported";
            return;
        }
    }

    if (!pilot) {
        info << " preset=L" << preset << " subset=" << subset.size()
             << " downsize_bits=" << builder.projected
             << " cpu_bmi2=" << has_bmi2();
    }
    info << " large_pages_requested=" << large_pages
         << " table_bytes=" << builder.bytes
         << " aux_bytes=" << (state.owners.size() + state.remap.size() +
                              state.offsets.size()) * sizeof(uint32_t)
         << " attempts=" << builder.attempts
         << " rawdog_tables=" << (state.per_module.size() +
                                  bool(state.unified) - builder.portable)
         << " portable_tables=" << builder.portable
         << " min_batch_width=" << builder.min_width;
    state.description = info.str();
}

Lookup::~Lookup() = default;

bool Lookup::available() const {
    return impl->method != Method::Downsize64 || bool(impl->unified);
}

std::string Lookup::report() const {
    return impl->description;
}

uint32_t Lookup::scalar(uint64_t va) const {
    const auto& s = *impl;
    switch (s.method) {
    case Method::Flat:
        return predecessor(s.flat, va);
    case Method::Pdata: {
        const auto id = s.owner(va);
        const auto& m = s.modules[id];
        return s.offsets[id] + predecessor(m.keys, uint32_t(va - m.base));
    }
    case Method::Rva32: {
        const auto id = s.unified ?
            s.owners[index64(s.unified.get(), va & page_mask)] :
            (s.modules.size() == 1 ? 0u : s.owner(va));
        uint32_t slot;
        check(PhOnlineJitIndex32(s.per_module[id].get(),
                                 uint32_t(va - s.modules[id].base), &slot),
              "Index32");
        return s.offsets[id] + slot;
    }
    case Method::Downsize64:
        return index64(s.unified.get(), va);
    case Method::CompactPilot:
        return s.remap[index64(s.unified.get(), va)];
    }
    throw std::invalid_argument("Unknown method");
}

void Lookup::Impl::batch_rva(const uint64_t* keys, uint32_t n,
                             uint32_t* out) const {
    // Group each chunk by module, then scatter the results back to trace
    // order. Per-thread storage keeps the read-only tables shareable.
    constexpr uint32_t chunk = 2048;
    uint64_t pages[chunk];
    uint32_t rvas[chunk], positions[chunk], slots[chunk];
    // A monolithic image needs only subtraction, with no scatter or
    // global ordinal adjustment.
    if (modules.size() == 1) {
        while (n) {
            const uint32_t count = std::min(n, chunk);
            for (uint32_t i = 0; i < count; ++i) {
                rvas[i] = uint32_t(keys[i] - modules[0].base);
            }
            check(PhOnlineJitIndex32Batch(per_module[0].get(), rvas, count, out),
                  "RVA batch");
            keys += count;
            out += count;
            n -= count;
        }
        return;
    }
    thread_local std::vector<uint32_t> starts;
    while (n) {
        const uint32_t count = std::min(n, chunk);
        if (unified) {
            for (uint32_t i = 0; i < count; ++i) {
                pages[i] = keys[i] & page_mask;
            }
            check(PhOnlineJitIndex64Batch(unified.get(), pages, count, out),
                  "Module batch");
            for (uint32_t i = 0; i < count; ++i) {
                out[i] = owners[out[i]];
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                out[i] = owner(keys[i]);
            }
        }

        starts.assign(modules.size() + 1, 0);
        for (uint32_t i = 0; i < count; ++i) {
            ++starts[out[i]];
        }
        for (size_t id = 1; id < starts.size(); ++id) {
            starts[id] += starts[id - 1];
        }
        for (uint32_t i = count; i != 0; --i) {
            const auto id = out[i - 1];
            const auto pos = --starts[id];
            positions[pos] = i - 1;
            rvas[pos] = uint32_t(keys[i - 1] - modules[id].base);
        }
        for (size_t id = 0; id < modules.size(); ++id) {
            const auto first = starts[id];
            const auto end = starts[id + 1];
            if (first == end) {
                continue;
            }
            check(PhOnlineJitIndex32Batch(per_module[id].get(), rvas + first,
                                         end - first, slots), "RVA batch");
            for (auto j = first; j < end; ++j) {
                out[positions[j]] = offsets[id] + slots[j - first];
            }
        }
        keys += count;
        out += count;
        n -= count;
    }
}

void Lookup::batch(const uint64_t* keys, uint32_t count, uint32_t* out) const {
    const auto& s = *impl;
    if (s.method == Method::Rva32) {
        s.batch_rva(keys, count, out);
    } else if (s.unified) {
        check(PhOnlineJitIndex64Batch(s.unified.get(), keys, count, out),
              "Index64Batch");
        if (!s.remap.empty()) {
            for (uint32_t i = 0; i < count; ++i) {
                out[i] = s.remap[out[i]];
            }
        }
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            out[i] = scalar(keys[i]);
        }
    }
}

// The unwind study requires compiled probes for every measured hash.
unwind::Hash unwind::pilot(const std::vector<uint64_t>& keys)
{
    Builder builder(true, 1, false);
    auto table = builder.build(keys, {});
    if (!table) {
        throw std::runtime_error("CompactPilot required");
    }
    if (builder.portable) {
        // The deep prefetch schedule requires AVX2 on x64. Keep the
        // ordinary JIT and the SSE2 leaf available on older processors.
        check(PhOnlineJitCompileTable(builder.context.get(), table.get(),
                                      PhOnlineJitBackendRawDogJit, 16,
                                      PhOnlineJitMaxIsaAuto), "RawDog pilot");
        std::cout << "pilot_schedule=standard keys=" << keys.size() << '\n';
    }
    return table;
}

unwind::Hash unwind::fast_range(const std::vector<uint32_t>& keys)
{
    Builder builder(false, 1, false);
    auto table = builder.build(keys, {});
    if (builder.portable) {
        throw std::runtime_error("RawDog FastRange required");
    }
    return table;
}
