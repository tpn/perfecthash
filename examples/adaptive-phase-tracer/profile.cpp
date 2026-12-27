// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "profile.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace adaptive {

static void require(bool ok, const char *message)
{
    if (!ok) {
        throw std::runtime_error(message);
    }
}

Keys readKeys(const std::string &path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::streamoff bytes = file.tellg();
    require(bytes > 0 && bytes <= 4 * 1048576 && bytes % 4 == 0,
            "expected 1..1048576 little-endian uint32 keys");
    Keys keys(bytes / 4);
    file.seekg(0);
    require(file.read(reinterpret_cast<char *>(keys.data()), bytes) &&
            std::adjacent_find(keys.begin(), keys.end(), std::greater_equal<>()) == keys.end(),
            "expected sorted unique keys");
    return keys;
}

static uint64_t checksum(const void *data, size_t size)
{
    auto bytes = static_cast<const uint8_t *>(data);
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < size; ++i) {
        hash = (hash ^ bytes[i]) * 1099511628211ull;
    }
    return hash;
}

Trace readTrace(const std::string &path, const Keys &keys)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::streamoff bytes = file.tellg();
    require(bytes > 0 && bytes % 6 == 0 && bytes / 6 <= UINT32_MAX,
            "missing, empty, oversized or partial <IH trace");
    std::unordered_map<uint32_t, size_t> index;
    for (size_t i = 0; i < keys.size(); ++i) {
        index.emplace(keys[i], i);
    }
    Trace trace;
    trace.events.resize(bytes / 6);
    trace.hits.resize(keys.size());
    file.seekg(0);
    // Fixed temporal windows are independent of the captured window IDs.
    char block[6 * windowCalls];
    size_t cursor = 0;
    while (bytes) {
        auto n = std::min<std::streamoff>(bytes, sizeof(block));
        require(bool(file.read(block, n)), "short trace read");
        for (int pos = 0; pos < n; pos += 6) {
            uint32_t key;
            std::memcpy(&key, block + pos, 4);
            auto it = index.find(key);
            require(it != index.end(), "trace contains an RVA outside the key domain");
            ++trace.hits[it->second];
            trace.events[cursor++] = key;
        }
        bytes -= n;
    }
    trace.fingerprint = checksum(trace.events.data(), cursor * 4);
    return trace;
}

Keys hottest(const Keys &keys, const Counts &hits)
{
    std::vector<size_t> rank(keys.size());
    std::iota(rank.begin(), rank.end(), size_t{0});
    auto end = rank.begin() + (keys.size() + 49) / 50;
    std::partial_sort(rank.begin(), end, rank.end(), [&](size_t a, size_t b) {
        return hits[a] == hits[b] ? a < b : hits[a] > hits[b];
    });
    Keys result;
    for (auto it = rank.begin(); it != end && hits[*it]; ++it) {
        result.push_back(keys[*it]);
    }
    std::sort(result.begin(), result.end());
    return result;
}

namespace {
struct Window {
    std::vector<std::pair<size_t, unsigned>> bins;
    double length = 0;

    double cosine(const std::vector<double> &unit) const
    {
        double score = 0;
        for (auto [index, n] : bins) {
            score += unit[index] * n;
        }
        return score / length;
    }
};

// Spherical k-means. Start with the first window and repeatedly add the
// least similar window. Keep each seed in its cluster on exact ties.
std::vector<unsigned> cluster(const std::vector<Window> &windows, size_t size,
                              unsigned k)
{
    using Center = std::vector<double>;
    std::vector<Center> centers(k, Center(size));
    std::vector<unsigned> labels(windows.size(), k);
    std::vector<double> nearest(windows.size(), -1);
    for (unsigned c = 0; c < k; ++c) {
        auto seed = std::min_element(nearest.begin(), nearest.end()) - nearest.begin();
        labels[seed] = c;
        nearest[seed] = 2;
        for (auto [index, n] : windows[seed].bins) {
            centers[c][index] = n / windows[seed].length;
        }
        for (size_t i = 0; i < windows.size(); ++i) {
            nearest[i] = std::max(nearest[i], windows[i].cosine(centers[c]));
        }
    }
    for (unsigned pass = 0; pass < 20; ++pass) {
        bool changed = false;
        std::vector<size_t> counts(k);
        std::vector<double> scores(windows.size());
        for (size_t i = 0; i < windows.size(); ++i) {
            unsigned best = labels[i];
            double score = best == k ? -1 : windows[i].cosine(centers[best]);
            for (unsigned c = 0; c < k; ++c) {
                double candidate = windows[i].cosine(centers[c]);
                if (candidate > score) {
                    score = candidate;
                    best = c;
                }
            }
            changed |= best != labels[i];
            labels[i] = best;
            scores[i] = score;
            ++counts[best];
        }
        for (unsigned c = 0; c < k; ++c) {
            if (!counts[c]) {
                size_t donor = 0;
                double worst = 2;
                for (size_t i = 0; i < windows.size(); ++i) {
                    if (counts[labels[i]] > 1 && scores[i] < worst) {
                        donor = i;
                        worst = scores[i];
                    }
                }
                --counts[labels[donor]];
                labels[donor] = c;
                ++counts[c];
            }
            std::fill(centers[c].begin(), centers[c].end(), 0);
        }
        if (!changed) {
            break;
        }
        for (size_t i = 0; i < windows.size(); ++i) {
            for (auto [index, n] : windows[i].bins) {
                centers[labels[i]][index] += n / windows[i].length;
            }
        }
        for (auto &center : centers) {
            auto length = std::sqrt(std::inner_product(center.begin(), center.end(),
                                                      center.begin(), 0.0));
            for (auto &x : center) {
                x /= length;
            }
        }
    }
    return labels;
}
} // namespace

void Profile::train(const Keys &keys, const Trace &trace, unsigned k, unsigned attempts)
{
    require(tables.empty() && subsets.empty(), "profile already in use");
    require(k >= 2 && k <= 6, "expected 2..6 phases");
    fingerprint = trace.fingerprint;
    size_t count = (trace.events.size() + windowCalls - 1) / windowCalls;
    require(count >= k, "need at least K windows to fit a profile");
    std::vector<Window> windows(count);
    std::vector<Observation> observations(count);
    std::unordered_map<uint32_t, size_t> index;
    for (size_t i = 0; i < keys.size(); ++i) {
        index.emplace(keys[i], i);
    }
    std::vector<unsigned> hits(keys.size());
    for (size_t i = 0; i < count; ++i) {
        auto &w = windows[i];
        auto &obs = observations[i];
        // Nominal replay rate. Live inference measures the producer rate.
        obs.callsPerSecond = 4e8;
        size_t end = std::min(trace.events.size(), (i + 1) * windowCalls);
        for (size_t j = i * windowCalls; j < end; ++j) {
            auto key = trace.events[j];
            auto id = index.at(key);
            if (hits[id]++ == 0) {
                w.bins.emplace_back(id, 0);
            }
            if ((j + 1) % stride == 0) {
                ++obs.counts[bucket(key)];
            }
        }
        for (auto &[id, n] : w.bins) {
            n = hits[id];
            w.length += double(n) * n;
            hits[id] = 0;
        }
        w.length = std::sqrt(w.length);
    }
    labels = cluster(windows, keys.size(), k);
    router.train(observations, labels, k, windowCalls);
    for (unsigned phase = 0; phase < k; ++phase) {
        Counts total(keys.size());
        for (size_t i = 0; i < count; ++i) {
            if (labels[i] == phase) {
                for (auto [id, n] : windows[i].bins) {
                    total[id] += n;
                }
            }
        }
        subsets.push_back(hottest(keys, total));
        auto start = Clock::now();
        tables.push_back(build(keys, Mode::Subset, subsets.back(), attempts));
        buildNs += std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    }
    buildNs /= k;
}

// Versioned local cache for the same build and architecture. Store the key
// domain, profile, trained model and graph seeds. Never persist addresses.
static constexpr uint64_t version = 0x5048504841534502ull;

void Profile::save(const std::string &path, const Keys &keys, unsigned attempts) const
{
    std::string bytes;
    auto put = [&](const auto &value) {
        static_assert(std::is_trivially_copyable_v<std::decay_t<decltype(value)>>);
        bytes.append(reinterpret_cast<const char *>(&value), sizeof(value));
    };
    auto list = [&](const auto &items) {
        put(uint32_t(items.size()));
        bytes.append(reinterpret_cast<const char *>(items.data()),
                     items.size() * sizeof(items[0]));
    };
    put(version);
    put(attempts);
    put(unsigned(tables.size()));
    put(fingerprint);
    put(buildNs);
    put(router);
    list(keys);
    list(labels);
    for (size_t i = 0; i < tables.size(); ++i) {
        put(tables[i]->seeds);
        list(subsets[i]);
    }
    put(checksum(bytes.data(), bytes.size()));
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), bytes.size());
    out.close();
    require(bool(out), "failed writing phase cache");
}

void Profile::load(const std::string &path, const Keys &keys, unsigned k, unsigned attempts)
{
    require(tables.empty() && subsets.empty(), "profile already in use");
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    std::streamoff size = in.tellg();
    require(size > 8 && size <= 16 * 1024 * 1024, "invalid phase cache size");
    in.seekg(0);
    std::string bytes(size - 8, 0);
    uint64_t expected;
    require(in.read(bytes.data(), bytes.size()) &&
            in.read(reinterpret_cast<char *>(&expected), sizeof(expected)) &&
            checksum(bytes.data(), bytes.size()) == expected, "phase cache checksum mismatch");
    size_t pos = 0;
    auto read = [&](void *dst, size_t n) {
        require(n <= bytes.size() - pos, "truncated phase cache");
        std::memcpy(dst, bytes.data() + pos, n);
        pos += n;
    };
    auto get = [&](auto &value) { read(&value, sizeof(value)); };
    auto list = [&](auto &items, size_t limit) {
        uint32_t n;
        get(n);
        require(n && n <= limit, "invalid phase cache length");
        items.resize(n);
        read(items.data(), n * sizeof(items[0]));
    };
    uint64_t format;
    unsigned draws, count;
    get(format);
    get(draws);
    get(count);
    require(format == version && draws == attempts && count == k, "phase cache settings differ");
    get(fingerprint);
    get(buildNs);
    get(router);
    require(router.valid(k, windowCalls) && std::isfinite(buildNs) && buildNs > 0,
            "invalid cached model");
    router.reset();
    Keys domain;
    list(domain, keys.size());
    require(domain == keys, "phase cache belongs to a different image");
    list(labels, UINT32_MAX / windowCalls + 1);
    require(*std::max_element(labels.begin(), labels.end()) < k, "invalid cached phase");
    subsets.resize(k);
    for (auto &hot : subsets) {
        Seeds seeds;
        get(seeds);
        list(hot, (keys.size() + 49) / 50);
        tables.push_back(build(keys, Mode::Subset, hot, attempts, &seeds));
    }
    require(pos == bytes.size(), "unexpected phase cache data");
}

} // namespace adaptive
