// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include <cstdarg>

__attribute__((noinline))
double combine(int a, int b, int c, int d, int e, int f, ...) {
    va_list args;
    va_start(args, f);
    double total = a + 2*b + 3*c + 4*d + 5*e + 6*f;
    for (int i = 1; i <= 8; ++i) {
        total += i * va_arg(args, double);
    }
    va_end(args);
    return total;
}

int main() {
    for (int i = 0; i < 1001; ++i) {
        if (combine(i, 2, 3, 4, 5, 6, 1., 2., 3., 4., 5., 6., 7., 8.) !=
            i + 90 + 204) {
            return 1;
        }
    }
    return 0;
}
