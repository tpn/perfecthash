// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>

namespace sbe {

// System libm and CUDA log can round differently. Reduce x = m * 2^e
// about 1, then evaluate log(m) = 2 atanh((m-1)/(m+1)) in the same
// order on both processors. |z| <= 0.172, tail after z^25 < 2e-22.
// Input comes from two finite, strictly positive PriceNULL4 midpoints.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double natural_log(double x) {
    int exponent;
    double m = frexp(x, &exponent);
    if (m < 0x1.6a09e667f3bcdp-1) {
        m *= 2.0;
        --exponent;
    }
    const double z = (m - 1.0) / (m + 1.0);
    const double square = z * z;
    double series = 1.0 / 25.0;
    for (int i = 23; i >= 3; i -= 2) {
        series = 1.0 / i + square * series;
    }
    // Split ln(2) so the leading product is exact.
    return exponent * 0x1.62e42fep-1 +
           (2.0 * z + (exponent * 0x1.f473de6af278fp-30 + 2.0 * z * square * series));
}

} // namespace sbe
