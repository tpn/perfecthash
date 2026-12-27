// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "profile.hpp"
#include <algorithm>
#include <future>

namespace adaptive {

using Batch = std::array<uint32_t, samplesPerWindow>;

inline double coverage(const Batch &batch, const Keys &subset)
{
    unsigned hits = 0;
    for (auto key : batch) {
        hits += std::binary_search(subset.begin(), subset.end(), key);
    }
    return double(hits) / batch.size();
}

// Space-Saving with periodic decay so old bursts eventually leave the set.
class HeavyHitters {
    struct Bin {
        uint32_t key = 0;
        unsigned count = 0;
    };
    std::array<Bin, 32> bins{};
    unsigned ticks = 0;
    size_t limit;

public:
    explicit HeavyHitters(size_t domain) : limit((domain + 49) / 50) {}

    void add(uint32_t key)
    {
        if (++ticks % 64 == 0) {
            for (auto &bin : bins) {
                bin.count /= 2;
            }
        }
        auto *least = bins.data();
        for (auto &bin : bins) {
            if (bin.key == key) {
                ++bin.count;
                return;
            }
            if (bin.count < least->count) {
                least = &bin;
            }
        }
        least->key = key;
        ++least->count;
    }

    Keys top() const
    {
        auto sorted = bins;
        std::sort(sorted.begin(), sorted.end(), [](auto a, auto b) {
            return a.count > b.count;
        });
        Keys result;
        for (auto bin : sorted) {
            if (!bin.count || result.size() == limit) {
                break;
            }
            result.push_back(bin.key);
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    // Measure coverage of the full current set, even if the solve started
    // with fewer distinct keys than we have now.
    bool coveredBy(const Keys &subset, const Batch &batch, double tau) const
    {
        // A recently cached phase can fill the entire last window while
        // keys from the previous phase still dominate the history.
        if (coverage(batch, subset) < tau) {
            return false;
        }
        auto now = top();
        unsigned overlap = 0;
        for (auto key : now) {
            overlap += std::binary_search(subset.begin(), subset.end(), key);
        }
        return overlap >= tau * now.size();
    }
};

struct Policy {
    bool neural;
    unsigned attempts;
    double tau;
    double savingNs;

    bool profitable(uint64_t dwell, double callsPerSecond, double costNs) const
    {
        // Calls served by the current graph while the solver runs cannot
        // benefit from a replacement.
        double remaining = dwell - callsPerSecond * 1e-9 * costNs;
        return callsPerSecond > 0 && remaining * savingNs > costNs;
    }
};

struct Statistics {
    uint64_t samples = 0, windows = 0, swaps = 0, novel = 0, gated = 0;
    uint64_t rebuilt = 0, late = 0, stale = 0, predictedCalls = 0;
    double solveNs = 0;
};

// One manager for a replay stream. The reader never waits for a solve.
// All publishing, model state and handle ownership stay on this side.
class Controller {
public:
    Controller(const Keys &keys, Profile &profile, Policy policy,
               Dispatch &dispatch, Reader &reader)
        : keys(keys), profile(profile), policy(policy), reader(reader),
          publisher(dispatch, {&reader}), active(profile.labels.front()),
          costNs(profile.buildNs), heavy(keys.size()) {}

    void run()
    {
        Sample sample;
        auto last = Clock::now();
        Observation obs{};
        Batch batch;
        while (!reader.done()) {
            if (!reader.ring.pop(sample)) {
                std::this_thread::yield();
                continue;
            }
            batch[stats.samples % batch.size()] = sample.key;
            ++obs.counts[bucket(sample.key)];
            heavy.add(sample.key);
            if (++stats.samples % batch.size()) {
                continue;
            }
            double seconds = std::chrono::duration<double>(sample.time - last).count();
            obs.callsPerSecond = seconds > 0 ? windowCalls / seconds : 0;
            last = sample.time;
            ++stats.windows;
            Prediction prediction{};
            if (policy.neural) {
                prediction = profile.router.predict(obs);
                stats.predictedCalls += prediction.dwellCalls;
            }
            bool cached = policy.neural && prediction.phase < profile.tables.size();
            if (pending.valid() &&
                pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                complete(!cached, batch);
                if (reader.done()) {
                    break;
                }
            }
            if (policy.neural) {
                if (cached) {
                    select(prediction.phase);
                } else {
                    ++stats.novel;
                    if (policy.profitable(prediction.dwellCalls,
                                          obs.callsPerSecond, costNs)) {
                        rebuild(batch);
                    } else {
                        ++stats.gated;
                    }
                }
            } else {
                drift(batch, obs.counts);
            }
            obs = {};
        }
        while (reader.ring.pop(sample)) {
            ++stats.samples;
        }
        if (pending.valid()) {
            complete(false, batch);
        }
    }

    Statistics stats;

private:
    void select(unsigned phase)
    {
        if (phase != active) {
            publisher.cached(*profile.tables[phase]);
            active = phase;
            ++stats.swaps;
        }
    }

    struct Result {
        std::unique_ptr<Table> table;
        double ns;
    };

    const Keys &activeSubset() const
    {
        return active < profile.subsets.size() ? profile.subsets[active] : dynamicSubset;
    }

    // At most one outstanding solve. Keep consuming samples and serving
    // cached predictions while the solver owns its private context.
    void rebuild(const Batch &batch)
    {
        if (reader.done() || pending.valid() || stats.windows < retryAt) {
            return;
        }
        requested = heavy.top();
        // A sustained Novel prediction can outlive the solve. Searching
        // again with the same subset and RNG seed would give the same table.
        if (requested == activeSubset() ||
            coverage(batch, requested) < policy.tau ||
            (policy.neural && active == profile.tables.size() &&
             heavy.coveredBy(dynamicSubset, batch, policy.tau))) {
            return;
        }
        pending = std::async(std::launch::async, [this] {
            auto start = Clock::now();
            auto table = build(keys, Mode::Subset, requested, policy.attempts);
            auto ns = std::chrono::duration<double, std::nano>(Clock::now() - start);
            return Result{std::move(table), ns.count()};
        });
    }

    void complete(bool wanted, const Batch &batch)
    {
        auto result = pending.get();
        costNs = result.ns;
        stats.solveNs += costNs;
        ++stats.rebuilt;
        if (reader.done()) {
            ++stats.late;
            return;
        }
        // Keep serving cached phases while backing off stale solves.
        if (!wanted || !heavy.coveredBy(requested, batch, policy.tau)) {
            ++stats.stale;
            retryAt = stats.windows + delay;
            delay = std::min(2u * delay, 64u);
            return;
        }
        delay = 4;
        publisher.replace(std::move(result.table));
        dynamicSubset = std::move(requested);
        misses = 0;
        active = unsigned(profile.tables.size());
        ++stats.swaps;
    }

    void drift(const Batch &batch, const Sketch &sketch)
    {
        if (coverage(batch, activeSubset()) >= policy.tau) {
            misses = 0;
            return;
        }
        if (++misses < 2) {
            return;
        }
        misses = 0;
        unsigned best = 0;
        double score = -1;
        for (unsigned i = 0; i < profile.subsets.size(); ++i) {
            // Exact coverage decides eligibility. Break ties with sketch mass.
            auto &hot = profile.subsets[i];
            double covered = coverage(batch, hot);
            if (covered < policy.tau) {
                continue;
            }
            uint64_t mask = 0;
            unsigned mass = 0;
            for (auto key : hot) {
                mask |= uint64_t{1} << bucket(key);
            }
            for (unsigned b = 0; b < 64; ++b) {
                if ((mask >> b) & 1) {
                    mass += sketch[b];
                }
            }
            double rank = covered * (batch.size() + 1) + double(mass) / batch.size();
            if (rank > score) {
                best = i;
                score = rank;
            }
        }
        if (score >= 0) {
            select(best);
        } else {
            ++stats.novel;
            rebuild(batch);
        }
    }

    const Keys &keys;
    Profile &profile;
    Policy policy;
    Reader &reader;
    Publisher publisher;
    unsigned active;
    double costNs;
    HeavyHitters heavy;
    Keys dynamicSubset;
    unsigned misses = 0;
    uint64_t retryAt = 0;
    unsigned delay = 4;
    Keys requested;
    std::future<Result> pending;
};

} // namespace adaptive
