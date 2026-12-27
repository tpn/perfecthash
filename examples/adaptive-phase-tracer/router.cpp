// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "router.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace adaptive {
namespace {

constexpr float clip = 4.0f;

uint8_t quantize(float fraction)
{
    return static_cast<uint8_t>(127 * std::clamp(fraction, 0.0f, 1.0f) + 0.5f);
}

template<size_t N, class Row>
float evaluate(const std::array<uint8_t, N> &input, const Row &row)
{
    int dot = 0;
#if defined(__AVX2__)
    if constexpr (N % 32 == 0) {
        // Each signed pair lies in [-32512,32258] for inputs in [0,127].
        __m256i sum = _mm256_setzero_si256();
        for (size_t j = 0; j < N; j += 32) {
            auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&input[j]));
            auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&row.weights[j]));
            auto pairs = _mm256_maddubs_epi16(x, w);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
        auto a = _mm_add_epi32(_mm256_castsi256_si128(sum),
                               _mm256_extracti128_si256(sum, 1));
        a = _mm_add_epi32(a, _mm_srli_si128(a, 8));
        dot = _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_srli_si128(a, 4)));
    } else
#endif
    {
        dot = std::inner_product(input.begin(), input.end(), row.weights.begin(), 0);
    }
    return static_cast<float>(dot) * row.scale + row.bias;
}

// The floating point network exists only while fitting the trace.
template<size_t N>
struct Neuron {
    std::array<float, N> weights{};
    float bias = 0;

    float forward(const std::array<float, N> &x) const
    {
        return std::inner_product(x.begin(), x.end(), weights.begin(), bias);
    }

    void update(const std::array<float, N> &x, float step)
    {
        bias -= step;
        for (size_t j = 0; j < N; ++j) {
            weights[j] -= step * x[j];
        }
    }

    template<class Row>
    void pack(Row &row, float inputRange) const
    {
        float peak = 0.00001f;
        for (float w : weights) {
            peak = std::max(peak, std::abs(w));
        }
        for (size_t j = 0; j < N; ++j) {
            row.weights[j] = static_cast<int8_t>(std::round(127 * weights[j] / peak));
        }
        row.bias = bias;
        row.scale = (peak / 127) * (inputRange / 127);
    }
};
} // namespace

void Router::observe(const Observation &observation)
{
    std::array<float, 8> squares{};
    uint64_t sum = 0;
    for (size_t j = 0; j < 64; ++j) {
        float n = static_cast<float>(observation.counts[j]);
        squares[j % 8] += n * n;
        sum += observation.counts[j];
    }
    float total = static_cast<float>(sum);
    float norm = std::accumulate(squares.begin(), squares.end(), 0.0f);

    // L2 normalization preserves the relative shape even for sparse samples.
    const float scale = 127 / std::sqrt(std::max(norm, 1.0f));
    std::memmove(features.data(), features.data() + 64, 3 * 64);
    for (size_t j = 0; j < 64; ++j) {
        float x = scale * static_cast<float>(observation.counts[j]);
        auto current = static_cast<uint8_t>(x + 0.5f);
        features[192 + j] = current;
        features[256 + j] = static_cast<uint8_t>(std::abs(current - features[128 + j]));
    }
    features[320] = norm ? quantize(std::log2(total * total / norm) / 6) : 0;
    double rate = observation.callsPerSecond;
    features[321] = rate > 0 ? quantize(static_cast<float>(1 / (1 + 4e8 / rate))) : 0;
}

void Router::train(const std::vector<Observation> &observations,
                   const std::vector<unsigned> &labels,
                   unsigned phases, unsigned windowCalls)
{
    const size_t n = observations.size();
    if (!n || labels.size() != n || phases < 2 || phases > 6 || !windowCalls ||
        std::any_of(labels.begin(), labels.end(), [=](unsigned p) { return p >= phases; })) {
        throw std::invalid_argument("invalid router training trace or phase count");
    }
    k = phases;
    calls = windowCalls;

    // Predict the next window and its remaining run length. Wrap the final
    // transition for repeated batches, capping a constant run at one batch.
    std::vector<size_t> dwell(n, 1);
    for (size_t i = n - 1; i > 0; --i) {
        if (labels[i] == labels[i - 1]) {
            dwell[i - 1] += dwell[i];
        }
    }
    if (labels.front() == labels.back() && dwell.front() < n) {
        for (size_t i = n; i > 0 && labels[i - 1] == labels.front(); --i) {
            dwell[i - 1] += dwell.front();
        }
    }
    const auto longest = *std::max_element(dwell.begin(), dwell.end());
    horizon = std::min(31.0f, std::log2(static_cast<float>(longest)));
    std::vector<Features> samples;
    samples.reserve(n);
    reset();
    for (const auto &observation : observations) {
        observe(observation);
        samples.push_back(features);
    }
    reset();

    std::mt19937 random(42);
    std::array<Neuron<352>, 8> a;
    std::array<Neuron<8>, 8> b;
    std::uniform_real_distribution<float> init(-0.25f, 0.25f);
    for (auto &unit : a) {
        unit.bias = 0.4f;
        for (auto &w : unit.weights) {
            w = init(random);
        }
    }
    // SGD with softmax cross-entropy and squared error on log2 dwell.
    // Shift all five bucket vectors together in synthetic Novel examples.
    // Preserve their dwell target. The secondary loss carries weight 0.4.
    const size_t steps = std::clamp<size_t>(n * 30, 12000, 120000);
    std::uniform_int_distribution<size_t> pick(0, n - 1);
    for (size_t step = 0; step < steps; ++step) {
        size_t i = pick(random);
        size_t next = (i + 1) % n;
        size_t shift = step % 5 == 0 ? (random() % 63 + 1) : 0;
        unsigned label = shift ? k : labels[next];
        std::array<float, 352> x;
        for (size_t j = 0; j < x.size(); ++j) {
            size_t source = j < 320 ? (j & ~size_t(63)) + ((j + shift) & 63) : j;
            x[j] = samples[i][source] / 127.0f;
        }
        std::array<float, 8> y, gradient{};
        for (size_t j = 0; j < 8; ++j) {
            y[j] = std::clamp(a[j].forward(x), 0.0f, clip);
        }
        for (unsigned j = 0; j <= k; ++j) {
            gradient[j] = b[j].forward(y);
        }
        float peak = *std::max_element(gradient.begin(), gradient.begin() + k + 1);
        float sum = 0;
        for (unsigned j = 0; j <= k; ++j) {
            gradient[j] = std::exp(gradient[j] - peak);
            sum += gradient[j];
        }
        for (unsigned j = 0; j <= k; ++j) {
            gradient[j] = gradient[j] / sum - (j == label);
        }
        float target = std::log2(static_cast<float>(dwell[next])) / std::max(1.0f, horizon);
        gradient[7] = 0.4f * (b[7].forward(y) - target);
        float rate = 0.03f - 0.028f * static_cast<float>(step) / static_cast<float>(steps);
        for (size_t j = 0; j < 8; ++j) {
            if (y[j] > 0 && y[j] < clip) {
                float g = 0;
                for (size_t m = 0; m < 8; ++m) {
                    g += b[m].weights[j] * gradient[m];
                }
                a[j].update(x, rate * g);
            }
        }
        for (size_t j = 0; j < 8; ++j) {
            b[j].update(y, rate * gradient[j]);
        }
    }
    // An untimed trace has a constant rate feature. Fold its contribution
    // into the bias so the unidentifiable slope cannot affect live scores.
    auto rate = samples.front()[321];
    bool fixed = std::all_of(samples.begin(), samples.end(),
                             [rate](const auto &x) { return x[321] == rate; });
    for (size_t j = 0; j < 8; ++j) {
        if (fixed) {
            a[j].bias += a[j].weights[321] * (rate / 127.0f);
            a[j].weights[321] = 0;
        }
        a[j].pack(hidden[j], 1);
        b[j].pack(output[j], clip);
    }
}

Prediction Router::predict(const Observation &observation)
{
    if (k < 2 || k > 6) {
        throw std::logic_error("untrained router");
    }
    observe(observation);
    std::array<uint8_t, 8> y;
    for (size_t j = 0; j < 8; ++j) {
        y[j] = quantize(evaluate(features, hidden[j]) / clip);
    }
    unsigned phase = 0;
    float best = evaluate(y, output[0]);
    for (unsigned j = 1; j <= k; ++j) {
        float score = evaluate(y, output[j]);
        if (score > best) {
            best = score;
            phase = j;
        }
    }
    float remaining = std::clamp(evaluate(y, output[7]), 0.0f, 1.0f);
    double windows = std::exp2(static_cast<double>(remaining * horizon));
    return {phase, static_cast<uint64_t>(calls * windows)};
}

bool Router::valid(unsigned phases, unsigned windowCalls) const noexcept
{
    auto sane = [](const auto &row) {
        return row.scale > 0 && row.scale <= 1 && std::abs(row.bias) <= 1000;
    };
    return k == phases && k >= 2 && k <= 6 && calls && calls == windowCalls &&
        horizon >= 0 && horizon <= 31 &&
        std::all_of(features.begin(), features.end(), [](uint8_t x) { return x <= 127; }) &&
        std::all_of(hidden.begin(), hidden.end(), sane) &&
        std::all_of(output.begin(), output.end(), sane);
}
} // namespace adaptive
