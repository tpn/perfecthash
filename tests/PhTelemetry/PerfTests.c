/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfTests.c

Abstract:

    Exercise Linux perf.data decoding without hardware or perf privileges.

--*/

#include "../../src/PhTelemetry/PhTelemetryInternal.h"
#include <linux/perf_event.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PERF_SAMPLE_BRANCH_HW_INDEX
#define PERF_SAMPLE_BRANCH_HW_INDEX (1ULL << 17)
#endif

#define CHECK(Expression)                                  \
    do {                                                   \
        if (!(Expression)) {                               \
            fprintf(stderr, "Failed line %d\n", __LINE__); \
            return 1;                                      \
        }                                                  \
    } while (0)

#define PH_TEST_FILE "PhTelemetryTest.data"
#define PH_TEST_REPEATS 513
#define PH_TEST_RECORDS (4 * PH_TEST_REPEATS)

typedef const struct perf_event_attr *PCPERF_EVENT_ATTR;

typedef struct _PH_TEST_MMAP {
    struct perf_event_header Header;
    uint32_t Pid;
    uint32_t Tid;
    uint64_t Address;
    uint64_t Length;
    uint64_t FileOffset;
    uint64_t Extra[4];
    char Filename[16];
    uint64_t TidPair;
    uint64_t Time;
    uint64_t Id;
} PH_TEST_MMAP, *PPH_TEST_MMAP;
typedef const PH_TEST_MMAP *PCPH_TEST_MMAP;

typedef struct _PH_TEST_FORK {
    struct perf_event_header Header;
    uint32_t Pid;
    uint32_t Parent;
    uint32_t Tid;
    uint32_t ParentTid;
    uint64_t Time;
    uint64_t TidPair;
    uint64_t Timestamp;
    uint64_t Id;
} PH_TEST_FORK, *PPH_TEST_FORK;
typedef const PH_TEST_FORK *PCPH_TEST_FORK;

typedef struct _PH_TEST_SAMPLE {
    struct perf_event_header Header;
    uint64_t Id;
    uint64_t Ip;
    uint32_t Pid;
    uint32_t Tid;
    uint64_t Time;
    uint64_t ChainLength;
    uint64_t Caller;
    uint32_t RawSize;
    uint32_t Raw;
    uint64_t Count;
    uint64_t HardwareIndex;
    uint64_t Branches[6][3];
} PH_TEST_SAMPLE, *PPH_TEST_SAMPLE;
typedef const PH_TEST_SAMPLE *PCPH_TEST_SAMPLE;

static
int
WriteHeader(
    _In_ FILE *File,
    _In_ PCPERF_EVENT_ATTR Attr,
    _In_ size_t Size
    )
{
    uint64_t Ids[2] = { 0 };
    uint64_t Header[13] = { 0 };

    memcpy(Header, "PERFILE2", 8);
    Header[1] = sizeof(Header);
    Header[2] = sizeof(*Attr) + sizeof(Ids);
    Header[3] = sizeof(Header);
    Header[4] = Header[2];
    Header[5] = Header[3] + Header[4];
    Header[6] = Size;
    CHECK(fwrite(Header, sizeof(Header), 1, File) == 1);
    CHECK(fwrite(Attr, sizeof(*Attr), 1, File) == 1);
    CHECK(fwrite(Ids, sizeof(Ids), 1, File) == 1);
    return 0;
}

static
int
TestRecordTypes(
    _Inout_ PPH_TELEMETRY_SESSION Session
    )
{
    FILE *File;
    struct perf_event_attr Attr = { 0 };
    struct perf_event_header Record = { 0 };
    PH_TEST_MMAP Map = { 0 };
    PPH_TELEMETRY_EDGE Edges;
    uint64_t Count;
    uint64_t Ip = 0x70000001;
    const uint32_t Types[] = { 0, 81, 83 };
    uint32_t Index;

    //
    // Distinguish an empty capture from either format of compressed data.
    //

    Attr.size = sizeof(Attr);
    Attr.sample_type = PERF_SAMPLE_IP;
    for (Index = 0; Index < 3; Index++) {
        Record.type = Types[Index];
        Record.size = sizeof(Record);
        File = fopen(PH_TEST_FILE, "wb");
        CHECK(File);
        CHECK(!WriteHeader(File, &Attr, Index ? sizeof(Record) : 0));
        if (Index) {
            CHECK(fwrite(&Record, sizeof(Record), 1, File) == 1);
        }
        CHECK(!fclose(File));
        CHECK(PhTelemetryIngestPerfDataFile(Session, PH_TEST_FILE, NULL, 1,
                                             &Edges, &Count) ==
              (Index ? PH_TELEMETRY_NOT_IMPLEMENTED : 0));
        CHECK(!Edges && !Count);
    }

    //
    // Two processes map different offsets. The sample has no PID.
    //

    Map.Header.type = PERF_RECORD_MMAP2;
    Map.Header.size = offsetof(PH_TEST_MMAP, TidPair);
    Map.Pid = 42;
    Map.Address = 0x70000000;
    Map.Length = 0x1000;
    Map.FileOffset = 0x2000;
    memcpy(Map.Filename, "/test/image", sizeof("/test/image"));
    Record.type = PERF_RECORD_SAMPLE;
    Record.size = sizeof(Record) + sizeof(Ip);
    File = fopen(PH_TEST_FILE, "wb");
    CHECK(File);
    CHECK(!WriteHeader(File, &Attr, 2 * Map.Header.size + Record.size));
    CHECK(fwrite(&Map, Map.Header.size, 1, File) == 1);
    Map.Pid = 43;
    Map.FileOffset = 0x1000;
    CHECK(fwrite(&Map, Map.Header.size, 1, File) == 1);
    CHECK(fwrite(&Record, sizeof(Record), 1, File) == 1);
    CHECK(fwrite(&Ip, sizeof(Ip), 1, File) == 1);
    CHECK(!fclose(File));
    CHECK(PhTelemetryIngestPerfDataFile(Session, PH_TEST_FILE, "image", 1,
                                         &Edges, &Count) ==
          PH_TELEMETRY_NOT_IMPLEMENTED);
    CHECK(!Edges && !Count);
    return 0;
}

//
// Record a later sample first, as can happen with per-CPU buffers. Split
// the same edge across workers. Map another process at the same address.
//

static
int
WriteCapture(
    _In_ int Branches,
    _In_ int Malformed
    )
{
    FILE *File;
    struct perf_event_attr Attr = { 0 };
    PH_TEST_MMAP Map = { 0 };
    PH_TEST_FORK Fork = { 0 };
    PH_TEST_SAMPLE Sample = { 0 };
    uint32_t Index;

    Attr.size = sizeof(Attr);
    Attr.sample_id_all = 1;
    Attr.sample_type = PERF_SAMPLE_IDENTIFIER | PERF_SAMPLE_IP |
                       PERF_SAMPLE_TID | PERF_SAMPLE_TIME;
    Sample.Header.type = PERF_RECORD_SAMPLE;
    Sample.Header.size = offsetof(PH_TEST_SAMPLE, ChainLength);
    Fork.Header.type = PERF_RECORD_FORK;
    Fork.Header.size = sizeof(Fork);
    Fork.Pid = Fork.Tid = 44;
    Fork.Parent = Fork.ParentTid = 42;
    Fork.Time = Fork.Timestamp = 3;
    Sample.Pid = Fork.Pid;
    if (Branches) {
        Attr.sample_type |= PERF_SAMPLE_BRANCH_STACK | PERF_SAMPLE_CALLCHAIN |
                            PERF_SAMPLE_RAW;
        Attr.branch_sample_type = PERF_SAMPLE_BRANCH_HW_INDEX;
        Sample.Header.size = sizeof(Sample);
        Sample.ChainLength = 1;
        Sample.RawSize = 4;
        Sample.Branches[0][0] = 0x70000003;
        Sample.Branches[0][1] = 0x70000042;
        Sample.Branches[0][2] = 1;
        Sample.Branches[1][0] = 0x70000003;
        Sample.Branches[1][1] = 0x70000042;
        Sample.Branches[2][0] = 0x80000000;
        Sample.Branches[2][1] = 0x70000000;

        //
        // Padding on either end of a branch must not shift the remaining
        // lanes. The final edge crosses back from a straddling function.
        //

        Sample.Branches[3][0] = 0x70000003;
        Sample.Branches[3][1] = 0x70000010;
        Sample.Branches[4][0] = 0x70000020;
        Sample.Branches[4][1] = 0x70001001;
        Sample.Branches[5][0] = 0x70001000;
        Sample.Branches[5][1] = 0x70000040;
    }
    Map.Header.type = PERF_RECORD_MMAP2;
    Map.Header.size = sizeof(Map);
    Map.Pid = 42;
    Map.Time = 1;
    Map.Address = 0x70000000;
    Map.Length = 0x2000;
    Map.FileOffset = 0x1000;
    memcpy(Map.Filename, "/test/image", sizeof("/test/image"));

    File = fopen(PH_TEST_FILE, "wb");
    CHECK(File);
    CHECK(!WriteHeader(File, &Attr, 4 * sizeof(Map) + sizeof(Fork) +
                       400 * Sample.Header.size));
    for (Index = 0; Index < 400; Index++) {
        Sample.Time = Index % 2 ? 10 : 210;
        Sample.Count = Index % 2 ? 1 : 6;
        Sample.Ip = Index % 2 ? 0x70000001 :
                    Index % 4 ? 0x70001001 : 0x70000010;
        if (Malformed && Index == 399) {
            Sample.Count = UINT64_MAX;
        }
        CHECK(fwrite(&Sample, Sample.Header.size, 1, File) == 1);
    }

    //
    // Earlier mapping events arrived via another CPU buffer.
    //

    CHECK(fwrite(&Map, sizeof(Map), 1, File) == 1);
    CHECK(fwrite(&Fork, sizeof(Fork), 1, File) == 1);

    //
    // Parent remaps after fork must not apply to the child's samples.
    //

    Map.Time = 5;
    Map.FileOffset = 0x2000;
    CHECK(fwrite(&Map, sizeof(Map), 1, File) == 1);
    Map.Pid = 43;
    CHECK(fwrite(&Map, sizeof(Map), 1, File) == 1);

    //
    // A later child remap at the same time must not apply retroactively.
    //

    Map.Pid = Sample.Pid;
    Map.Time = 210;
    CHECK(fwrite(&Map, sizeof(Map), 1, File) == 1);
    CHECK(fclose(File) == 0);
    return 0;
}

//
// Exercise a live poll without perf privileges. The first record crosses
// the ring boundary. Subsequent records cover padding, an interior PC,
// an expired inner function and its exact entry, in that order.
//

static
int
TestPoll(
    void
    )
{
    uint64_t Entries[] = { 0x1000, 0x1ffc, 0x2002 };
    uint32_t Sizes[] = { 16, 0x2000, 16 };
    uint64_t Pcs[] = { 0x1010, 0x1001, 0x2012, 0x2002 };
    uint64_t Vas[PH_TEST_RECORDS];
    PH_TELEMETRY_SYMBOLS Symbols = { 0 };
    PPH_TELEMETRY_INDEX Index;
    PPH_TELEMETRY_SESSION Session;
    PPH_TELEMETRY_CAPTURE Capture;
    struct perf_event_mmap_page *Page;
    struct perf_event_header Header = { 0 };
    PH_SCOPE_EPOCH_META Meta;
    uint32_t Counts[3];
    uint64_t Events;
    uint8_t *Data;
    uint32_t Lane;
    struct perf_event_attr Attr = { 0 };
    PPH_TELEMETRY_EDGE Edges;
    FILE *File;

    Symbols.NumberOfFunctions = 3;
    Symbols.ByteSizes = Sizes;
    CHECK(!PhTelemetryCreateIndex64(Entries, &Symbols, &Index));
    CHECK(!PhTelemetrySessionCreate(Index, 2, 100, NULL, &Session));
    Capture = calloc(1, sizeof(*Capture) + sizeof(PH_PERF_RING));
    CHECK(Capture);
    Capture->Session = Session;
    Capture->PageSize = 4096;
    Capture->SampleType = PERF_SAMPLE_IP;
    Capture->Count = 1;
    Page = calloc(1 + PH_PERF_PAGES, Capture->PageSize);
    CHECK(Page);
    Capture->Rings[0].Page = Page;
    Header.type = PERF_RECORD_SAMPLE;
    Header.size = sizeof(Header) + sizeof(*Pcs);
    Data = (uint8_t *)Page + Capture->PageSize;
    Page->data_tail = PH_PERF_PAGES * Capture->PageSize - sizeof(Header);
    memcpy(Data + Page->data_tail, &Header, sizeof(Header));
    memcpy(Data, Pcs, sizeof(*Pcs));
    Page->data_head = Page->data_tail + Header.size;
    CHECK(PhTelemetryPollLinuxPerfCapture(NULL, &Events) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(PhTelemetryPollLinuxPerfCapture(Capture, NULL) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(!PhTelemetryPollLinuxPerfCapture(Capture, &Events));
    CHECK(!Events && Page->data_tail == Page->data_head);

    //
    // Mix sampled PCs with the same VAs through the entry-only ring.
    // Cross both a full ring and a partial final sample batch.
    //

    Data += sizeof(*Pcs);
    for (Lane = 0; Lane < PH_TEST_RECORDS; Lane++) {
        Vas[Lane] = Pcs[Lane % 4];
        memcpy(Data + Lane * Header.size, &Header, sizeof(Header));
        memcpy(Data + Lane * Header.size + sizeof(Header), Vas + Lane,
               sizeof(*Vas));
    }
    Page->data_head += PH_TEST_RECORDS * Header.size;
    CHECK(!PhTelemetrySessionPushBatch64(Session, Vas, PH_TEST_RECORDS));
    CHECK(!PhTelemetryPollLinuxPerfCapture(Capture, &Events));
    CHECK(Events == 3 * PH_TEST_REPEATS);
    CHECK(Page->data_tail == Page->data_head);
    CHECK(!PhTelemetrySessionRotateEpoch(Session, 0, 100, 0));
    CHECK(!PhTelemetrySessionPollEpoch(Session, 0, &Meta, Counts, 3));
    CHECK(Meta.TotalEvents == PH_TEST_RECORDS);
    CHECK(Counts[0] == PH_TEST_REPEATS && Counts[1] == PH_TEST_REPEATS);
    CHECK(Counts[2] == 2 * PH_TEST_REPEATS);

    //
    // Replay the same untimed records. Only an explicit rotation
    // publishes the new epoch, even with a nonzero session period.
    //

    Attr.size = sizeof(Attr);
    Attr.sample_type = Capture->SampleType;
    File = fopen(PH_TEST_FILE, "wb");
    CHECK(File);
    CHECK(!WriteHeader(File, &Attr, PH_TEST_RECORDS * Header.size));
    CHECK(fwrite(Data, Header.size, PH_TEST_RECORDS, File) == PH_TEST_RECORDS);
    CHECK(!fclose(File));
    CHECK(!PhTelemetryIngestPerfDataFile(Session, PH_TEST_FILE, NULL, 3,
                                         &Edges, &Events));
    CHECK(!Edges && !Events);
    CHECK(PhTelemetrySessionPollEpoch(Session, 1, &Meta, Counts, 3) ==
          PH_TELEMETRY_NO_EPOCH);
    CHECK(!PhTelemetrySessionRotateEpoch(Session, 100, 100, 0));
    CHECK(!PhTelemetrySessionPollEpoch(Session, 1, &Meta, Counts, 3));
    CHECK(Meta.TotalEvents == 3 * PH_TEST_REPEATS);
    CHECK(Counts[0] == PH_TEST_REPEATS && Counts[1] == PH_TEST_REPEATS);
    CHECK(Counts[2] == PH_TEST_REPEATS);
    free(Page);
    free(Capture);
    PhTelemetrySessionClose(Session);
    PhTelemetryCloseIndex(Index);
    return 0;
}

int
main(
    void
    )
{
    PH_TELEMETRY_SYMBOLS Symbols = { 0 };
    PPH_TELEMETRY_INDEX Index;
    PPH_TELEMETRY_SESSION Session;
    PPH_TELEMETRY_EDGE Edges;
    PPH_TELEMETRY_CAPTURE Capture;
    PH_SCOPE_EPOCH_META Meta;
    uint64_t Count;
    uint64_t Vas[] = { 0x1000, 0x1040, 0x1ffc };
    uint32_t Counts[3];
    PH_SCOPE_FLAGS Flags = { 0 };
    PH_SCOPE_VIEW View;

    Symbols.NumberOfFunctions = 3;
    Symbols.NumberOfModules = 1;
    CHECK(!PhTelemetryCreateIndex64(Vas, &Symbols, &Index));
    Flags.Synthetic = 1;
    CHECK(!PhTelemetrySessionCreate(Index, 2, 100, &Flags, &Session));
    CHECK(PhTelemetryStartLinuxPerfCapture(Session, 0, 1, 0,
                                           &Capture, NULL) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(PhTelemetryStartLinuxPerfCapture(Session, -1, 0, 0,
                                           &Capture, &Flags) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(!Capture && !Flags.AsULong);
    CHECK(!TestRecordTypes(Session));
    CHECK(!WriteCapture(1, 1));
    CHECK(PhTelemetryIngestPerfDataFile(Session, PH_TEST_FILE, "image", 4,
                                         &Edges, &Count) ==
          PH_TELEMETRY_INVALID_IMAGE);
    CHECK(!Edges && !Count);
    CHECK(!WriteCapture(1, 0));
    CHECK(PhTelemetryIngestPerfDataFile(Session, PH_TEST_FILE,
                                         PH_TEST_FILE "/absent", 1,
                                         &Edges, &Count) ==
          PH_TELEMETRY_IO_ERROR);
    CHECK(PhTelemetryIngestPerfDataFile(Session, PH_TEST_FILE,
                                         "./" PH_TEST_FILE, 1,
                                         &Edges, &Count) ==
          PH_TELEMETRY_INVALID_IMAGE);
    CHECK(!PhTelemetryIngestPerfDataFile(Session, PH_TEST_FILE, "image", 4,
                                          &Edges, &Count));
    CHECK(Count == 2);
    CHECK(Edges->SrcFuncOrdinal == 0 && Edges->SrcOffset == 3);
    CHECK(Edges->DstFuncOrdinal == 1 && Edges->DstOffset == 2);
    CHECK(Edges->Count == 600 && Edges->Mispredicts == 400);
    CHECK(Edges[1].SrcFuncOrdinal == 2 && Edges[1].SrcOffset == 4);
    CHECK(Edges[1].DstFuncOrdinal == 1 && !Edges[1].DstOffset);
    CHECK(Edges[1].Count == 200 && !Edges[1].Mispredicts);
    PhTelemetryFreeEdges(Edges);
    CHECK(!PhTelemetrySessionPollEpoch(Session, 0, &Meta, Counts, 3));
    CHECK(Meta.StartNs == 0 && Meta.TotalEvents == 200 && Counts[1] == 200);
    CHECK(!PhTelemetrySessionPollEpoch(Session, 1, &Meta, Counts, 3));
    CHECK(Meta.StartNs == 200 && Meta.TotalEvents == 1000);
    CHECK(Counts[0] == 200 && Counts[1] == 600 && Counts[2] == 200);
    CHECK(!PhTelemetrySessionWriteScopeFile(Session, PH_TEST_FILE, 0));
    CHECK(!PhTelemetryReadScopeFile(PH_TEST_FILE, &View));
    CHECK(View.Header->Flags.LbrSampled && View.Header->Flags.Synthetic);
    PhTelemetryCloseScopeFile(&View);
    PhTelemetrySessionClose(Session);

    CHECK(!PhTelemetrySessionCreate(Index, 2, 100, NULL, &Session));
    CHECK(!WriteCapture(0, 0));
    CHECK(!PhTelemetryIngestPerfDataFile(Session, PH_TEST_FILE, "image", 1,
                                          &Edges, &Count));
    CHECK(!Edges && !Count);
    CHECK(!PhTelemetrySessionPollEpoch(Session, 0, &Meta, Counts, 3));
    CHECK(Meta.StartNs == 0 && Meta.TotalEvents == 200 && Counts[0] == 200);
    CHECK(!PhTelemetrySessionPollEpoch(Session, 1, &Meta, Counts, 3));
    CHECK(Meta.StartNs == 200 && Meta.TotalEvents == 100 && Counts[2] == 100);
    CHECK(!PhTelemetrySessionWriteScopeFile(Session, PH_TEST_FILE, 0));
    CHECK(!PhTelemetryReadScopeFile(PH_TEST_FILE, &View));
    CHECK(View.Header->Flags.PmuIpSampled && !View.Header->Flags.LbrSampled);
    PhTelemetryCloseScopeFile(&View);
    PhTelemetrySessionClose(Session);
    PhTelemetryCloseIndex(Index);
    CHECK(!TestPoll());
    CHECK(!remove(PH_TEST_FILE));
    return 0;
}
