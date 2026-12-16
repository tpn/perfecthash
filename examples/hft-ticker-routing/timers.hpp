// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <cpuid.h>
#include <x86intrin.h>
#endif

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace hft {

inline std::uint64_t now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

inline void pin(unsigned cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (cpu >= CPU_SETSIZE) throw std::invalid_argument("invalid CPU");
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set)) throw std::runtime_error("affinity");
#if defined(__x86_64__)
    unsigned a, b, c, d;
    if (!__get_cpuid(0x80000001, &a, &b, &c, &d) || !(d & (1U << 27))) {
        throw std::runtime_error("RDTSCP unavailable");
    }
#endif
}

// Keep the returned book live across the closing timestamp. Report the
// raw interval including the fences. ARM's virtual counter is not a PMU.
inline std::uint64_t stamp(unsigned dependency = 0) {
    asm volatile("" :: "r"(dependency) : "memory");
#if defined(__x86_64__)
    unsigned aux;
    _mm_lfence();
    const auto t = __rdtscp(&aux);
    _mm_lfence();
#elif defined(__aarch64__)
    std::uint64_t t;
    asm volatile("dsb ishld; isb; mrs %0,cntvct_el0; isb" : "=r"(t) :: "memory");
#else
#error "Use the Linux benchmark on x86-64 or ARM64"
#endif
    asm volatile("" ::: "memory");
    return t;
}

inline std::string timer() {
#if defined(__x86_64__)
    return "tsc";
#else
    std::uint64_t hz;
    asm volatile("mrs %0,cntfrq_el0" : "=r"(hz));
    return "cntvct_" + std::to_string(hz);
#endif
}

class Counter {
    int fd = -1;
public:
    Counter(unsigned type, std::uint64_t config) {
        perf_event_attr attr{};
        attr.size = sizeof(attr);
        attr.type = type;
        attr.config = config;
        attr.disabled = 1;
        attr.pinned = 1;
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        fd = int(syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0));
    }
    Counter(const Counter&) = delete;
    ~Counter() { if (fd >= 0) close(fd); }

    void start() {
        if (fd >= 0 && ioctl(fd, PERF_EVENT_IOC_ENABLE, 0)) {
            close(fd);
            fd = -1;
        }
    }

    std::string stop() {
        struct { std::uint64_t value, enabled, running; } result{};
        if (fd < 0 || ioctl(fd, PERF_EVENT_IOC_DISABLE, 0) ||
            read(fd, &result, sizeof(result)) != sizeof(result) ||
            !result.running || result.running != result.enabled) return "NA";
        return std::to_string(result.value);
    }
};

constexpr unsigned read_misses(unsigned id) {
    return id | (PERF_COUNT_HW_CACHE_OP_READ << 8) |
           (PERF_COUNT_HW_CACHE_RESULT_MISS << 16);
}

} // namespace hft
