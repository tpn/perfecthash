// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "restore.hpp"
#include <initializer_list>

int main()
{
    int context, foreign;
    for (int failures : {0, 1, 2}) {
        int *current = &context;
        int calls = 0;
        auto pop = [&](int **out) {
            if (++calls <= failures) {
                return 1;
            }
            *out = current;
            current = nullptr;
            return 0;
        };
        int queries = 0;
        auto get = [&](int **out) {
            if (++queries == 1) {
                return 1;
            }
            *out = current;
            return 0;
        };
        auto clear = [&](int *value) { current = value; };
        const bool ok = bpe::restore(&context, pop, get, clear);
        if (ok != (failures == 0) || current || calls != (failures ? 2 : 1)) {
            return 1;
        }
    }

    int *current = nullptr;
    auto push = [&](int *value) { current = value; return 1; };
    auto undo = [&](int **out) { *out = current; current = nullptr; return 0; };
    auto query = [&](int **out) { *out = current; return 0; };
    if (bpe::borrow(&context, push, undo, query, [](int *) {}) || current) {
        return 1;
    }

    int calls = 0;
    auto pop = [&](int **) { ++calls; return 1; };
    auto get = [&](int **out) { *out = &foreign; return 0; };
    auto clear = [&](int *) { ++calls; };
    if (bpe::restore(&context, pop, get, clear) || calls != 1) {
        return 1;
    }
}
