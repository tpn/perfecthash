/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PhDict.h>
#if PH_DICT_LAYOUT_BYTEPACKED != 5u
#error The installed SDK must expose the version 3 PhDict layout.
#endif
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

static int CheckLoadedPlugin(const char *path)
{
    static const char *entries[][2] = {
        {"PerfectHashTableCompileJit", "PerfectHashTableCompileJitV2"},
        {"PerfectHashTableJitRundown", "PerfectHashTableJitRundownV2"},
        {"PerfectHashTableCompileHashJit", "PerfectHashTableCompileHashJitV2"},
        {"PerfectHashTableHashJitRundown", "PerfectHashTableHashJitRundownV2"},
    };
#ifdef _WIN32
    HMODULE plugin = GetModuleHandleA(path);
#define HAS_EXPORT(name) (GetProcAddress(plugin, (name)) != NULL)
#else
    void *plugin = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
#define HAS_EXPORT(name) (dlsym(plugin, (name)) != NULL)
#endif
    int valid = 1;
    if (!plugin) {
        fprintf(stderr, "The expected installed plugin was not loaded: %s\n", path);
        return 0;
    }
    for (unsigned i = 0; i < sizeof(entries) / sizeof(entries[0]); ++i) {
        if (HAS_EXPORT(entries[i][0]) || !HAS_EXPORT(entries[i][1])) {
            fprintf(stderr, "Expected only the versioned export %s in %s\n", entries[i][1], path);
            valid = 0;
        }
    }
#undef HAS_EXPORT
#ifndef _WIN32
    dlclose(plugin);
#endif
    return valid;
}

static
int
CheckIndex128(
    PH_ONLINE_JIT_CONTEXT *Context
    )
{
    const PH_KEY128 Keys[] = {
        {0, 0}, {UINT64_MAX, 0}, {0, UINT64_MAX}, {UINT64_MAX, UINT64_MAX}
    };
    PH_ONLINE_JIT_TABLE *Table = NULL;
    uint32_t Batch[4];
    uint32_t Index;
    uint32_t Slot;
    uint32_t Found;
    int Valid = 0;

    if (PhOnlineJitCreateTable128(Context, PhOnlineJitHashMultiplyShiftRX,
                                  Keys, 4, &Table) < 0 ||
        PhOnlineJitIndex128Batch(Table, Keys, 4, Batch) < 0) {
        goto End;
    }
    for (Index = 0; Index < 4; Index++) {
        if (PhOnlineJitIndex128(Table, Keys[Index], &Slot) < 0 ||
            PhOnlineJitFind128(Table, Keys[Index], &Found) < 0 ||
            Slot != Index || Slot != Batch[Index] || Slot != Found) {
            goto End;
        }
    }
    Valid = 1;

End:
    PhOnlineJitReleaseTable(Table);
    return Valid;
}

static
int
CheckOutputs32(
    PH_ONLINE_JIT_CONTEXT *Context
    )
{
    const uint32_t Keys[] = {1, 3, 5, 7};
    const uint64_t Wide[] = {1ULL << 40, 3ULL << 40, 5ULL << 40, 7ULL << 40};
    const uint32_t Values[] = {0, 42, UINT32_MAX, 42};
    PH_ONLINE_JIT_CREATE_FLAGS Flags = { 0 };
    const PH_ONLINE_JIT_HASH_FUNCTION Hash = PhOnlineJitHashMultiplyShiftRX;
    PH_ONLINE_JIT_TABLE *Small = NULL;
    PH_ONLINE_JIT_TABLE *Large = NULL;
    const uint32_t *Labels = NULL;
    size_t Count = 0;
    uint32_t Value;
    uint32_t Batch[4];
    int Valid;

    Flags.KeysAreSorted = 1;
    Flags.FastRange = 1;
    Valid = PhOnlineJitSetMaxConcurrency(Context, 1) == 0 &&
            PhOnlineJitCreateTable32WithOutputs32(
                Context, Hash, Keys, 4, &Flags, Values, &Small) == 0 &&
            PhOnlineJitCreateTable64WithOutputs32(
                Context, Hash, Wide, 4, &Flags, Values, &Large) == 0 &&
            PhOnlineJitGetOutputLabels32(Small, &Labels, &Count) == 0 &&
            Labels && Count &&
            PhOnlineJitGetOutput32(Large, Wide[2], &Value) == 0 &&
            Value == UINT32_MAX &&
            PhOnlineJitGetOutput32BatchForKeys32(Small, Keys, 4, Batch) == 0 &&
            memcmp(Values, Batch, sizeof(Batch)) == 0 &&
            PhOnlineJitGetOutput32BatchForKeys64(Large, Wide, 4, Batch) == 0 &&
            memcmp(Values, Batch, sizeof(Batch)) == 0;
    PhOnlineJitReleaseTable(Large);
    PhOnlineJitReleaseTable(Small);
    return Valid;
}

int main(int argc, char **argv)
{
    const uint32_t keys[16] = {1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
    const PH_ONLINE_JIT_BACKEND backends[] = {PhOnlineJitBackendRawDogJit, PhOnlineJitBackendLlvmJit};
    PH_ONLINE_JIT_CONTEXT *context = NULL;
    PH_ONLINE_JIT_TABLE *table = NULL;
    uint32_t native[16], batch[16];
    int result = 1;

#ifdef _WIN32
    DWORD hostTls = TlsAlloc();
    if (hostTls == TLS_OUT_OF_INDEXES) {
        return 1;
    }
    if (!TlsSetValue(hostTls, argv)) {
        TlsFree(hostTls);
        return 1;
    }
#endif
    if (argc != 2 ||
        PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION ||
        PhOnlineJitOpen(&context) < 0 ||
        PhOnlineJitCreateTable32(context, PhOnlineJitHashMultiplyShiftR, keys, 16, &table) < 0) {
        fputs("Could not create the installed Core test table\n", stderr);
        goto done;
    }
    for (unsigned i = 0; i < 16; ++i) {
        if (PhOnlineJitIndex32(table, keys[i], &native[i]) < 0) {
            fputs("Native lookup failed\n", stderr);
            goto done;
        }
    }
    for (unsigned i = 0; i < sizeof(backends) / sizeof(backends[0]); ++i) {
        PH_ONLINE_JIT_BACKEND active = PhOnlineJitBackendAuto;
        uint32_t width = 0;
        PH_ONLINE_JIT_COMPILE_FLAGS Flags = { 0 };
        int32_t status;

        Flags.StrictVectorWidth = 1;
        status = PhOnlineJitCompileTableEx(
            context, table, backends[i], 16, PhOnlineJitMaxIsaAuto,
            &Flags, &active, &width);
        if (status < 0 || active != backends[i] || width != 16) {
            fprintf(stderr, "Backend %d returned %#x, active backend %d, width %u\n",
                    (int)backends[i], (unsigned)status, (int)active, (unsigned)width);
            goto done;
        }
        if (PhOnlineJitIndex32x16(table, keys, batch) < 0 || memcmp(batch, native, sizeof(native))) {
            fprintf(stderr, "Backend %d x16 lookup failed or disagreed with native\n", (int)active);
            goto done;
        }
    }
    if (!CheckLoadedPlugin(argv[1])) {
        goto done;
    }
    if (!CheckIndex128(context)) {
        fputs("Installed Core 128-bit lookup failed\n", stderr);
        goto done;
    }
    if (!CheckOutputs32(context)) {
        fputs("Installed Core 32-bit output lookup failed\n", stderr);
        goto done;
    }
    result = 0;
done:
    PhOnlineJitReleaseTable(table);
    PhOnlineJitClose(context);
#ifdef _WIN32
    if (TlsGetValue(hostTls) != argv) {
        fputs("Client thread-local state changed during JIT lookup\n", stderr);
        result = 1;
    }
    TlsFree(hostTls);
#endif
    return result;
}
