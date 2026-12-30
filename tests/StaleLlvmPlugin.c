/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

// Model a plugin with the V2 index ABI but no V2 hash JIT entry points
// (partial miss), or an older pre-V2 plugin with only unversioned entry points
// (full miss). Both must be rejected.

#ifdef _WIN32
#define PH_PLUGIN_EXPORT __declspec(dllexport)
#else
#define PH_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

PH_PLUGIN_EXPORT
int
PerfectHashTableCompileJit(
    void *Table,
    void *CompileFlags
    )
{
    (void)Table;
    (void)CompileFlags;
    return -1;
}

PH_PLUGIN_EXPORT
int
PerfectHashTableJitRundown(
    void *Table
    )
{
    (void)Table;
    return -1;
}

#if defined(PH_TEST_UNVERSIONED_LLVM)
PH_PLUGIN_EXPORT
int
PerfectHashTableCompileHashJit(void *Table, void *CompileFlags)
{
    return PerfectHashTableCompileJit(Table, CompileFlags);
}

PH_PLUGIN_EXPORT
void
PerfectHashTableHashJitRundown(void *Table)
{
    (void)Table;
}
#endif
