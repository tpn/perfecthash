// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

using Node = uint32_t (*)(uint32_t);
extern Node Bank0[], Bank1[], Bank2[], Bank3[];
using Callback = void (*)(uint32_t);

#if defined(_WIN32) && defined(hooked_workload_EXPORTS)
#define WORKLOAD_API __declspec(dllexport)
#elif defined(_WIN32)
#define WORKLOAD_API __declspec(dllimport)
#else
#define WORKLOAD_API
#endif

enum class Workload { Bank, Sqlite, Mixed };
WORKLOAD_API void SetHook(Callback callback, bool floatingPoint);
WORKLOAD_API uint32_t RunWorkload(Workload workload, Callback nextPhase);
