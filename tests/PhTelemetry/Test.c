/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Test.c

Abstract:

    SDK lookup, cache, mapped format and concurrent producer tests.

--*/

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif
#include <PerfectHash/PhTelemetry.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(Expression)                           \
    do {                                            \
        if (!(Expression)) {                        \
            fprintf(stderr, "Line %d failed: %s\n", \
                    __LINE__, #Expression);         \
            return 1;                               \
        }                                           \
    } while (0)

#define PH_TEST_PATH "sample.phscope"
#define PH_TEST_COPY_PATH PH_TEST_PATH ".copy"

#define PH_TEST_LANES 513

static
int
CheckContaining(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_reads_(Count) const uint64_t *Pcs,
    _In_reads_(Count) const uint32_t *Expected,
    _In_ size_t Count
    )
{
    uint32_t Results[PH_TEST_LANES];
    size_t Lane;

    CHECK(Count <= PH_TEST_LANES);
    memset(Results, 0xcc, sizeof(Results));
    CHECK(!PhTelemetryResolveContainingBatch64(Index, Pcs, Count, Results));
    for (Lane = 0; Lane < Count; Lane++) {
        CHECK(Results[Lane] == Expected[Lane]);
        CHECK(PhTelemetryResolveContainingFunction64(Index, Pcs[Lane]) ==
              Expected[Lane]);
    }
    return 0;
}

static
int
TestSpans(
    void
    )
{
    PPH_TELEMETRY_INDEX Index;
    PH_TELEMETRY_SYMBOLS Symbols = {0};
    uint64_t Last = UINT64_MAX - 7;
    uint32_t First = 0x1000;
    uint32_t Only = 0;
    uint32_t Sizes[] = { 0x40000, 8, 16 };
    uint64_t Narrow[PH_TEST_LANES];
    uint32_t NarrowHits[PH_TEST_LANES];
    uint32_t Lane;
    const uint64_t Keys[] = { 0x1000, 0x2100, 0x30002 };
    const uint64_t Pcs[] = {
        0x2000, 0x2107, 0x2108, 0x20000, 0x30000, 0x30002, 0x30012,
        0x40fff, 0x41000, 0x41001
    };
    const uint32_t Hits[] = { 0, 1, 0, 0, 0, 2, 0, 0, 0, UINT32_MAX };
    uint32_t Result;

    Symbols.NumberOfFunctions = 1;
    CHECK(!PhTelemetryCreateIndex64(&Last, &Symbols, &Index));
    CHECK(!PhTelemetryResolveContainingBatch64(Index, NULL, 0, NULL));
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhTelemetryResolveContainingBatch64(NULL, NULL, 0, NULL) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhTelemetryResolveContainingBatch64(Index, NULL, 1, &Result) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhTelemetryResolveContainingBatch64(Index, &Last, 1, NULL) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    Last = UINT64_MAX;
    CHECK(!CheckContaining(Index, &Last, &Only, 1));
    CHECK(!PhTelemetryLookupBatch64(Index, &Last, 1, &Result));
    CHECK(Result == PH_TELEMETRY_INVALID_ORDINAL);
    PhTelemetryCloseIndex(Index);

    //
    // A single range covers exactly 64 pages. Mix high bits into some
    // page numbers that would otherwise match after narrowing.
    //

    for (Lane = 0; Lane < PH_TEST_LANES; Lane++) {
        Narrow[Lane] = (Lane % 66) * 4096 + 4095;
        if (Lane % 3 == 1) {
            Narrow[Lane] += UINT64_C(1) << 44;
        }
        NarrowHits[Lane] = Narrow[Lane] >= First && Narrow[Lane] < 0x41000 ?
                           0 : UINT32_MAX;
    }
    Symbols.ByteSizes = Sizes;
    CHECK(!PhTelemetryCreateIndex32(&First, &Symbols, &Index));
    CHECK(!CheckContaining(Index, Narrow, NarrowHits, PH_TEST_LANES));
    CHECK(!PhTelemetryLookupBatch32(Index, &First, 1, &Result));
    CHECK(Result == 0);
    PhTelemetryCloseIndex(Index);

    //
    // One extra byte spans 65 pages. Probe empty and occupied pages.
    //

    Sizes[0]++;
    Symbols.NumberOfFunctions = 3;
    CHECK(!PhTelemetryCreateIndex64(Keys, &Symbols, &Index));
    CHECK(!CheckContaining(Index, Pcs, Hits, 10));
    PhTelemetryCloseIndex(Index);

    //
    // A giant without nesting needs a coarse predecessor but no
    // enclosing links. Earlier equal ends must prefer the later start.
    //

    {
        const uint64_t Starts[] = { 0x1fff0, 0x20010, 0x30000, 0x31000 };
        const uint32_t Lengths[] = { 48, 16, 1, 0x40001 };
        const uint64_t Queries[] = {
            0x20000, 0x20010, 0x20020, 0x30001, 0x40000, 0x71000, 0x71001
        };
        const uint32_t Expected[] = { 0, 1, UINT32_MAX, UINT32_MAX, 3, 3,
                                      UINT32_MAX };

        Symbols.NumberOfFunctions = 4;
        Symbols.ByteSizes = Lengths;
        CHECK(!PhTelemetryCreateIndex64(Starts, &Symbols, &Index));
        CHECK(!CheckContaining(Index, Queries, Expected, 7));
        PhTelemetryCloseIndex(Index);
    }
    return 0;
}

static
int
TestIndex(
    void
    )
{
    PH_TELEMETRY_SYMBOLS Symbols = {0};
    const uint32_t Rvas[] = { 0, 1, 0x10000, UINT32_MAX };
    uint64_t Keys[] = { 0, 0x1fffc, 0x20002, UINT64_MAX };
    uint32_t Sizes[] = { 8, 8192, 16, 1 };
    uint64_t Query[] = { UINT64_MAX, 0, 0x1fffc, 0x20001, 0x20002 };
    const uint64_t Narrow[] = {
        0, 16, 17, 0x10001, UINT64_C(0x100000000), UINT64_MAX
    };
    const uint32_t NarrowHits[] = { 0, 1, UINT32_MAX, 2, 3, UINT32_MAX };
    const uint64_t Pcs[] = {
        0x1fffb, 0x20000, 0x20002, 0x20011, 0x20012, 0x21000, 0x21ffb,
        0x21ffc, UINT64_MAX
    };
    const uint32_t Hits[] = { UINT32_MAX, 1, 2, 2, 1, 1, 1, UINT32_MAX, 3 };
    uint32_t Results[5];
    uint32_t Hit;
    uint32_t Lane;
    PPH_TELEMETRY_INDEX Index;

    Symbols.NumberOfFunctions = 4;
    CHECK(!PhTelemetryCreateIndex32(Rvas, &Symbols, &Index));
    CHECK(!PhTelemetryLookupBatch32(Index, Rvas, 4, Results));
    for (Lane = 0; Lane < 4; Lane++) {
        CHECK(Results[Lane] == Lane);
    }
    CHECK(!PhTelemetryLookupBatch64(Index, Query, 5, Results));
    CHECK(Results[0] == UINT32_MAX && Results[1] == 0);
    CHECK(!CheckContaining(Index, Narrow, NarrowHits, 6));
    PhTelemetryCloseIndex(Index);

    Symbols.ByteSizes = Sizes;
    CHECK(!PhTelemetryOpenOrCreateCachedIndex64(
        Keys, &Symbols, "sample", ".", &Hit, &Index
    ));
    PhTelemetryCloseIndex(Index);
    CHECK(!PhTelemetryOpenOrCreateCachedIndex64(
        Keys, &Symbols, "sample", ".", &Hit, &Index
    ));
    CHECK(Hit);
    CHECK(!PhTelemetryLookupBatch64(Index, Query, 5, Results));
    CHECK(Results[0] == 3 && Results[1] == 0 && Results[2] == 1);
    CHECK(Results[3] == UINT32_MAX && Results[4] == 2);
    CHECK(!CheckContaining(Index, Pcs, Hits, 9));
    PhTelemetryCloseIndex(Index);

    Keys[0] = 1;
    CHECK(!PhTelemetryOpenOrCreateCachedIndex64(
        Keys, &Symbols, "sample", ".", &Hit, &Index
    ));
    CHECK(!Hit);
    PhTelemetryCloseIndex(Index);

    //
    // A regular file in place of a directory prevents cache publication.
    //

    {
        FILE *File = fopen(PH_TEST_PATH, "wb");

        CHECK(File && !fclose(File));
        CHECK(!PhTelemetryOpenOrCreateCachedIndex64(
            Keys, &Symbols, "sample", PH_TEST_PATH, &Hit, &Index
        ));
        CHECK(!Hit && Index);
        PhTelemetryCloseIndex(Index);
        CHECK(!remove(PH_TEST_PATH));
    }
    Keys[0] = Keys[1];
    CHECK(PhTelemetryCreateIndex64(Keys, &Symbols, &Index) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(!Index);
    return 0;
}

#define PH_TEST_MODULES 600
#define PH_TEST_FUNCTIONS (8 * PH_TEST_MODULES)

typedef struct _PH_TEST_READER {
    PCPH_TELEMETRY_INDEX Index;
    const uint64_t *Keys;
    uint32_t Seed;
    int Failed;
} PH_TEST_READER, *PPH_TEST_READER;
typedef const PH_TEST_READER *PCPH_TEST_READER;

static
uint32_t
NextRandom(
    _Inout_ uint32_t *State
    )
{
    *State ^= *State << 13;
    *State ^= *State >> 17;
    *State ^= *State << 5;
    return *State;
}

//
// Each 64-byte slot contains 48 bytes of code and 16 bytes of padding.
// Check four independent streams of 64 x 513 PCs against that layout.
//

static
#ifdef _WIN32
DWORD
WINAPI
#else
void *
#endif
ReadRanges(
    _Inout_ void *Argument
    )
{
    PPH_TEST_READER Reader = Argument;
    uint64_t Pcs[PH_TEST_LANES];
    uint32_t Expected[PH_TEST_LANES];
    uint32_t Batch;
    uint32_t Lane;
    uint32_t Ordinal;
    uint32_t Offset;

    for (Batch = 0; Batch < 64; Batch++) {
        for (Lane = 0; Lane < PH_TEST_LANES; Lane++) {
            Ordinal = NextRandom(&Reader->Seed) % PH_TEST_FUNCTIONS;
            Offset = NextRandom(&Reader->Seed) % 64;
            Pcs[Lane] = Reader->Keys[Ordinal] + Offset;
            Expected[Lane] = Offset < 48 ? Ordinal : UINT32_MAX;
        }
        if (CheckContaining(Reader->Index, Pcs, Expected, PH_TEST_LANES)) {
            Reader->Failed = 1;
            break;
        }
    }
    return 0;
}

static
int
TestReaders(
    void
    )
{
#ifdef _WIN32
    HANDLE Threads[4];
#else
    pthread_t Threads[4];
#endif
    PH_TEST_READER Readers[4] = {0};
    PH_TELEMETRY_SYMBOLS Symbols = {0};
    PPH_TELEMETRY_INDEX Index;
    static uint64_t Keys[PH_TEST_FUNCTIONS];
    static uint32_t Sizes[PH_TEST_FUNCTIONS];
    static uint32_t Modules[PH_TEST_FUNCTIONS];
    uint32_t Seed = 42;
    uint32_t Started;
    int Failed = 0;
    uint32_t Module;
    uint32_t Lane;
    uint32_t Ordinal;
    uint64_t Base;

    //
    // Randomize each image within a separate 64 GiB region.
    //

    for (Module = 0; Module < PH_TEST_MODULES; Module++) {
        Base = ((uint64_t)(Module + 1) << 36) +
               ((uint64_t)(NextRandom(&Seed) % 0xfffff) << 16);
        for (Lane = 0; Lane < 8; Lane++) {
            Ordinal = 8 * Module + Lane;
            Modules[Ordinal] = Module;
            Keys[Ordinal] = Base + 0xfff0 + Lane * 64;
            Sizes[Ordinal] = 48;
        }
    }
    Symbols.NumberOfFunctions = PH_TEST_FUNCTIONS;
    Symbols.NumberOfModules = PH_TEST_MODULES;
    Symbols.ModuleIndices = Modules;
    Symbols.ByteSizes = Sizes;
    CHECK(!PhTelemetryCreateIndex64(Keys, &Symbols, &Index));
    for (Lane = 0; Lane < 4; Lane++) {
        Readers[Lane].Index = Index;
        Readers[Lane].Keys = Keys;
        Readers[Lane].Seed = Lane + 1;
#ifdef _WIN32
        Threads[Lane] = CreateThread(NULL, 0, ReadRanges, &Readers[Lane],
                                     0, NULL);
        if (!Threads[Lane]) {
            break;
        }
#else
        if (pthread_create(&Threads[Lane], NULL, ReadRanges, &Readers[Lane])) {
            break;
        }
#endif
    }
    Started = Lane;
    for (Lane = 0; Lane < Started; Lane++) {
#ifdef _WIN32
        CHECK(WaitForSingleObject(Threads[Lane], INFINITE) == WAIT_OBJECT_0);
        CHECK(CloseHandle(Threads[Lane]));
#else
        CHECK(!pthread_join(Threads[Lane], NULL));
#endif
        Failed |= Readers[Lane].Failed;
    }
    PhTelemetryCloseIndex(Index);
    CHECK(Started == 4 && !Failed);
    return 0;
}

static
int
TestScopeFlags(
    _In_ PPH_TELEMETRY_INDEX Index
    )
{
    PH_SCOPE_FLAGS Flags = { 0 };
    PPH_TELEMETRY_SESSION Session;
    PH_SCOPE_VIEW View;
    PH_SCOPE_HEADER Header;

    //
    // Check the v1 wire values independently of the compiler's bitfield
    // layout. Each assignment adds one bit to the preceding word.
    //

    CHECK(IsValidPhScopeFlags(&Flags));
    Flags.LbrSampled = 1;
    CHECK(Flags.AsULong == 1);
    Flags.ExactHook = 1;
    CHECK(Flags.AsULong == 3);
    Flags.PmuIpSampled = 1;
    CHECK(Flags.AsULong == 7);
    Flags.MultiModule64 = 1;
    CHECK(Flags.AsULong == 15);
    Flags.Synthetic = 1;
    CHECK(Flags.AsULong == 31);
    Flags.PssSampled = 1;
    CHECK(Flags.AsULong == 63);
    Flags.DurationRdtsc = 1;
    CHECK(Flags.AsULong == 127 && IsValidPhScopeFlags(&Flags));

    Flags.Unused = 1;
    CHECK(!IsValidPhScopeFlags(&Flags));
    CHECK(PhTelemetrySessionCreate(Index, 2, 10, &Flags, &Session) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(!Session);

    Flags.Unused = 0;
    CHECK(!PhTelemetrySessionCreate(Index, 2, 10, &Flags, &Session));
    Flags.AsULong = 0;
    CHECK(!PhTelemetrySessionWriteScopeFile(Session, PH_TEST_PATH, 0));
    PhTelemetrySessionClose(Session);
    CHECK(!PhTelemetryReadScopeFile(PH_TEST_PATH, &View));
    Header = *View.Header;
    CHECK(Header.Flags.AsULong == 127);

    //
    // Direct v1 file I/O preserves flags from other writers. A session
    // still rejects unknown bits in a mapped header.
    //

    Header.Flags.AsULong |= UINT32_C(0x80000000);
    CHECK(!PhTelemetryWriteScopeFile(PH_TEST_COPY_PATH,
                                     &Header,
                                     View.Modules,
                                     View.Functions,
                                     NULL,
                                     NULL,
                                     View.Strings));
    PhTelemetryCloseScopeFile(&View);
    CHECK(!PhTelemetryReadScopeFile(PH_TEST_COPY_PATH, &View));
    CHECK(View.Header->Flags.AsULong == Header.Flags.AsULong);
    CHECK(PhTelemetrySessionCreate(Index, 2, 10, &View.Header->Flags,
                                   &Session) == PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(!Session);
    PhTelemetryCloseScopeFile(&View);
    CHECK(!remove(PH_TEST_COPY_PATH));
    CHECK(!remove(PH_TEST_PATH));
    return 0;
}

static
int
TestEpochs(
    _In_ PPH_TELEMETRY_INDEX Index
    )
{
    PPH_TELEMETRY_SESSION Session;
    PH_SCOPE_EPOCH_META Meta;
    PH_TELEMETRY_SPIKE Spikes[4];
    uint32_t Written;
    uint32_t Counts[4];
    uint32_t Encoding;
    uint32_t Epoch;
    PH_SCOPE_VIEW View;
    PH_SCOPE_HEADER Bad;
    FILE *File;

    CHECK(PhTelemetrySessionCreate(Index, 9, 10, NULL, &Session) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(!PhTelemetrySessionCreate(Index, 2, 10, NULL, &Session));
    CHECK(!PhTelemetrySessionPushVa64(Session, 0xfff));
    CHECK(!PhTelemetrySessionPushVa64(Session, 0x1001));
    CHECK(!PhTelemetrySessionPushVa64(Session, 0xdeadbeef));
    CHECK(!PhTelemetrySessionRotateEpoch(Session, 0, 9, 3));
    CHECK(!PhTelemetrySessionPollEpoch(Session, 0, &Meta, Counts, 4));
    CHECK(Meta.TotalEvents == 2 && Meta.ActiveFunctions == 2);
    CHECK(Meta.ActivePages4K == 3 && Meta.IdealPackedPages4K == 2);
    CHECK(Meta.PhaseId == 3 && Meta.EntropyBits == 1);
    CHECK(Meta.AdjacentCosine == 0 && Meta.TopSpikeOrdinal == 0);
    CHECK(!PhTelemetrySessionRotateEpoch(Session, 10, 10, 0));
    CHECK(!PhTelemetrySessionPushVa64(Session, 0xfff));
    CHECK(!PhTelemetrySessionRotateEpoch(Session, 20, 12, 0));
    CHECK(!PhTelemetrySessionPollEpoch(Session, 2, &Meta, Counts, 4));
    CHECK(fabs(Meta.AdjacentCosine - sqrt(0.5)) < 0.00001);
    CHECK(!PhTelemetryGetEpochTopSpikes(Session, 2, Spikes, 4, &Written));
    CHECK(Written == 1 && Spikes[0].Ordinal == 0);
    CHECK(fabs(Spikes[0].Delta - (1.0 - 118.0 / 3721.0)) < 0.00001);

    for (Encoding = 0; Encoding < 2; Encoding++) {
        CHECK(!PhTelemetrySessionWriteScopeFile(Session, PH_TEST_PATH,
                                                Encoding));
        CHECK(!PhTelemetryReadScopeFile(PH_TEST_PATH, &View));
        CHECK(!View.Header->Flags.AsULong);
        CHECK(View.Header->NumberOfEpochs == 3);
        CHECK(View.Header->EpochEncoding == Encoding);
        CHECK(View.Epochs[1].TotalEvents == 0);
        CHECK(View.Epochs[2].DataRelOffset == (Encoding ? 16 : 32));
        CHECK(View.Data[0] == (Encoding ? 0u : 1u));
        CHECK(!strcmp(View.Strings + View.Functions[0].SymbolStringOffset,
                      "first"));
        Bad = *View.Header;
        PhTelemetryCloseScopeFile(&View);
        Bad.StringsOffset = UINT64_MAX - 63;
        File = fopen(PH_TEST_PATH, "r+b");
        CHECK(File && fwrite(&Bad, sizeof(Bad), 1, File) == 1);
        CHECK(!fclose(File));
        CHECK(PhTelemetryReadScopeFile(PH_TEST_PATH, &View) ==
              PH_TELEMETRY_INVALID_IMAGE);
        CHECK(!View.Header);
    }
    CHECK(!remove(PH_TEST_PATH));

    //
    // Decay the EMA for ordinal 1 until its delta rounds to the same
    // float as the delta for ordinal 3. The exact ordering must survive.
    //

    for (Epoch = 3; Epoch < 512; Epoch++) {
        CHECK(!PhTelemetrySessionRotateEpoch(Session, Epoch * 10, 10, 0));
    }
    CHECK(!PhTelemetrySessionPushVa64(Session, 0x1001));
    CHECK(!PhTelemetrySessionPushVa64(Session, 0x7fff00001111));
    CHECK(!PhTelemetrySessionRotateEpoch(Session, Epoch * 10, 10, 0));
    CHECK(!PhTelemetrySessionPollEpoch(Session, Epoch, &Meta, Counts, 4));
    CHECK(Meta.TopSpikeOrdinal == 3);
    CHECK(!PhTelemetryGetEpochTopSpikes(Session, Epoch, Spikes, 2, &Written));
    CHECK(Written == 2 && Spikes[0].Delta == Spikes[1].Delta);
    CHECK(Spikes[0].Ordinal == Meta.TopSpikeOrdinal && Spikes[1].Ordinal == 1);
    CHECK(!PhTelemetryGetEpochTopSpikes(Session, Epoch, Spikes, 1, &Written));
    CHECK(Written == 1 && Spikes[0].Ordinal == Meta.TopSpikeOrdinal);
    PhTelemetrySessionClose(Session);
    return 0;
}

#ifndef _WIN32
static
void *
Producer(
    _In_ void *Argument
    )
{
    uint64_t Events[1025];
    uint32_t Lane;

    for (Lane = 0; Lane < 1025; Lane++) {
        Events[Lane] = 0xfff;
    }
    for (Lane = 0; Lane < 64; Lane++) {
        if (PhTelemetrySessionPushBatch64(Argument, Events, 1025)) {
            return Argument;
        }
    }
    return NULL;
}

static
int
TestProducers(
    _In_ PPH_TELEMETRY_INDEX Index
    )
{
    pthread_t Threads[16];
    PPH_TELEMETRY_SESSION Session;
    PH_SCOPE_EPOCH_META Meta;
    uint32_t Counts[4];
    uint32_t Lane;
    uint64_t Total = 0;
    void *Result;

    CHECK(!PhTelemetrySessionCreate(Index, 8, 100, NULL, &Session));
    for (Lane = 0; Lane < 16; Lane++) {
        CHECK(!pthread_create(Threads + Lane, NULL, Producer, Session));
    }
    for (Lane = 0; Lane < 16; Lane++) {
        CHECK(!PhTelemetrySessionRotateEpoch(Session, Lane, 1, 0));
        CHECK(!pthread_join(Threads[Lane], &Result) && !Result);
    }
    CHECK(!PhTelemetrySessionRotateEpoch(Session, 16, 1, 0));
    for (Lane = 0; Lane <= 16; Lane++) {
        CHECK(!PhTelemetrySessionPollEpoch(Session, Lane, &Meta, Counts, 4));
        CHECK(Meta.TotalEvents == Counts[0]);
        Total += Meta.TotalEvents;
    }
    CHECK(Total == 16 * 64 * 1025);
    PhTelemetrySessionClose(Session);
    return 0;
}
#endif

int
main(
    void
    )
{
    PPH_TELEMETRY_INDEX Index;
    PH_TELEMETRY_SYMBOLS Symbols = {0};
    uint64_t Keys[] = { 0xfff, 0x1001, 0x200000000, 0x7fff00001111 };
    uint32_t Sizes[] = { 2, 4096, 16, 32 };
    const char *Names[] = { "first", "second", "third", "fourth" };

    CHECK(!TestIndex());
    CHECK(!TestSpans());
    CHECK(!TestReaders());
    Symbols.NumberOfFunctions = 4;
    Symbols.ByteSizes = Sizes;
    Symbols.Symbols = Names;
    CHECK(!PhTelemetryCreateIndex64(Keys, &Symbols, &Index));
    CHECK(!TestScopeFlags(Index));
    CHECK(!TestEpochs(Index));
#ifndef _WIN32
    CHECK(!TestProducers(Index));
#endif
    PhTelemetryCloseIndex(Index);
    return 0;
}
