# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
from time import perf_counter_ns


def timed(fn):
    start = perf_counter_ns()
    result = fn()
    return (perf_counter_ns() - start) / 1e6, result
