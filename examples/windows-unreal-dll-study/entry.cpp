// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

// This file is compiled without /Gh. Only the integer leaves use the hook.
#include <cstdint>
#include <array>

using Callback = void (*)(uint64_t);
static thread_local Callback Record;
extern "C" const std::array<unsigned (*)(), 1024> Leaves;

extern "C" void OnEntry(uint64_t site)
{
    Record(site);
}

extern "C" __declspec(dllexport) unsigned RUN(unsigned id, Callback record)
{
    Record = record;
    return Leaves[id]();
}
