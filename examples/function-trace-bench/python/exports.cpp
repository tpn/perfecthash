// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

// Linked into python312.dll with the uninstrumented MASM trampoline.
#include <cstdint>

#pragma comment(linker, "/export:_penter")
extern "C" {
__declspec(dllexport) uintptr_t HookBaseVa;
__declspec(dllexport) uintptr_t HookSize;
__declspec(dllexport) void (*HookCallback)(uint32_t);
}
