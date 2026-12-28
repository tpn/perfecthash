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

#define CHECK(Expression)                                             \
    do {                                                              \
        if (!(Expression)) {                                          \
            fprintf(stderr, "Line %d failed: %s\n",                    \
                    __LINE__, #Expression);                           \
            return 1;                                                 \
        }                                                             \
    } while (0)

#define PH_TEST_PATH "sample.phscope"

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
    CHECK(PhTelemetryResolveContainingFunction64(Index, 0x20000) == 1);
    CHECK(PhTelemetryResolveContainingFunction64(Index, 0x20002) == 2);
    CHECK(PhTelemetryResolveContainingFunction64(Index, 0x20012) == 1);
    CHECK(PhTelemetryResolveContainingFunction64(Index, 0x21ffc) ==
          PH_TELEMETRY_INVALID_ORDINAL);
    CHECK(PhTelemetryResolveContainingFunction64(Index, UINT64_MAX) == 3);
    PhTelemetryCloseIndex(Index);

    Keys[0] = 1;
    CHECK(!PhTelemetryOpenOrCreateCachedIndex64(
        Keys, &Symbols, "sample", ".", &Hit, &Index
    ));
    CHECK(!Hit);
    PhTelemetryCloseIndex(Index);
    // A regular file in place of a directory prevents cache publication.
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

    CHECK(PhTelemetrySessionCreate(Index, 9, 10, 0, &Session) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(!PhTelemetrySessionCreate(Index, 2, 10, 0, &Session));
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

    CHECK(!PhTelemetrySessionCreate(Index, 8, 100, 0, &Session));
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
    Symbols.NumberOfFunctions = 4;
    Symbols.ByteSizes = Sizes;
    Symbols.Symbols = Names;
    CHECK(!PhTelemetryCreateIndex64(Keys, &Symbols, &Index));
    CHECK(!TestEpochs(Index));
#ifndef _WIN32
    CHECK(!TestProducers(Index));
#endif
    PhTelemetryCloseIndex(Index);
    return 0;
}
