/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Perf.c

Abstract:

    Linux hardware branch sampling and parallel perf.data ingestion.

--*/

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "PhTelemetryInternal.h"
#include <stdlib.h>

#ifdef __linux__

#include <elf.h>
#include <errno.h>
#include <limits.h>
#include <linux/perf_event.h>
#include <pthread.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef PERF_SAMPLE_BRANCH_HW_INDEX
#define PERF_SAMPLE_BRANCH_HW_INDEX (1ULL << 17)
#endif

//
// User-space perf records are outside the kernel perf_event.h enum.
//

#define PH_PERF_RECORD_COMPRESSED  81u
#define PH_PERF_RECORD_COMPRESSED2 83u

#define PH_PERF_BATCH 256
#define PH_PERF_PAGES 64
#define PH_PERF_MAX_WORKERS 64

typedef struct _PH_PERF_RING {
    int Fd;
    struct perf_event_mmap_page *Page;
} PH_PERF_RING, *PPH_PERF_RING;
typedef const PH_PERF_RING *PCPH_PERF_RING;

struct _PH_TELEMETRY_CAPTURE {
    PPH_TELEMETRY_SESSION Session;
    size_t PageSize;
    uint64_t SampleType;
    uint32_t Count;
    uint8_t Scratch[UINT16_MAX];
    PH_PERF_RING Rings[];
};

typedef struct _PH_PERF_MAP {
    const uint8_t *Record;
    uint64_t Time;
    uint64_t Start;
    uint64_t Size;
    uint64_t Offset;
    uint32_t Pid;
    uint32_t Parent;
    int Match;
} PH_PERF_MAP, *PPH_PERF_MAP;
typedef const PH_PERF_MAP *PCPH_PERF_MAP;

typedef struct _PH_PERF_INPUT {
    PCPH_TELEMETRY_INDEX Index;
    uint64_t SampleType;
    uint64_t BranchType;
    int SampleIdAll;
    const char *Module;
    PPH_PERF_MAP Maps;
    size_t MapCount;
} PH_PERF_INPUT, *PPH_PERF_INPUT;
typedef const PH_PERF_INPUT *PCPH_PERF_INPUT;

typedef struct _PH_PERF_SAMPLE {
    const uint8_t *Record;
    uint64_t Time;
    uint32_t Hits;
} PH_PERF_SAMPLE, *PPH_PERF_SAMPLE;
typedef const PH_PERF_SAMPLE *PCPH_PERF_SAMPLE;

typedef struct _PH_PERF_WORKER {
    PCPH_PERF_INPUT Input;
    PPH_PERF_SAMPLE Begin;
    PPH_PERF_SAMPLE End;
    PPH_PERF_SAMPLE Samples[PH_PERF_BATCH];
    uint32_t *Ordinals;
    size_t Spaces;
    PPH_TELEMETRY_SESSION Session;
    size_t EventCount;
    PPH_TELEMETRY_EDGE Edges;
    size_t Capacity;
    size_t Count;
    size_t Used;
    uint64_t Targets[PH_PERF_BATCH];
    uint64_t Sources[PH_PERF_BATCH];
    uint8_t Flags[PH_PERF_BATCH];
    pthread_t Thread;
    int32_t Result;
} PH_PERF_WORKER, *PPH_PERF_WORKER;
typedef const PH_PERF_WORKER *PCPH_PERF_WORKER;

//
// The file can have arbitrary alignment. Load kernel fields by byte offset.
//

static
uint64_t
PhPerfWord(
    _In_reads_bytes_(8) const uint8_t *Bytes
    )
{
    uint64_t Word;

    memcpy(&Word, Bytes, sizeof(Word));
    return Word;
}

static
uint32_t
PhPerfDword(
    _In_reads_bytes_(4) const uint8_t *Bytes
    )
{
    uint32_t Word;

    memcpy(&Word, Bytes, sizeof(Word));
    return Word;
}

static
int
PhCompareEdges(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    PCPH_TELEMETRY_EDGE A = Left;
    PCPH_TELEMETRY_EDGE B = Right;

    if (A->SrcFuncOrdinal != B->SrcFuncOrdinal) {
        return (A->SrcFuncOrdinal < B->SrcFuncOrdinal) ? -1 : 1;
    }
    if (A->SrcOffset != B->SrcOffset) {
        return (A->SrcOffset < B->SrcOffset) ? -1 : 1;
    }
    if (A->DstFuncOrdinal != B->DstFuncOrdinal) {
        return (A->DstFuncOrdinal < B->DstFuncOrdinal) ? -1 : 1;
    }
    return (A->DstOffset > B->DstOffset) - (A->DstOffset < B->DstOffset);
}

static
void
PhFoldEdge(
    _Inout_ PPH_PERF_WORKER Worker,
    _In_ PCPH_TELEMETRY_EDGE Edge
    )
{
    PPH_TELEMETRY_EDGE Slot;
    size_t Mask = Worker->Capacity - 1;
    size_t Hash;

    Hash = Edge->SrcFuncOrdinal;
    Hash = Hash * 16777619u ^ Edge->SrcOffset;
    Hash = Hash * 16777619u ^ Edge->DstFuncOrdinal;
    Hash = Hash * 16777619u ^ Edge->DstOffset;
    for (;;) {
        Slot = Worker->Edges + (Hash++ & Mask);
        if (!Slot->Count) {
            *Slot = *Edge;
            Worker->Count++;
            return;
        }
        if (PhCompareEdges(Slot, Edge) == 0) {
            Slot->Count += Edge->Count;
            Slot->Mispredicts += Edge->Mispredicts;
            return;
        }
    }
}

static
int32_t
PhGrowEdges(
    _Inout_ PPH_PERF_WORKER Worker
    )
{
    size_t Capacity = Worker->Capacity;
    PPH_TELEMETRY_EDGE Old = Worker->Edges;
    PPH_TELEMETRY_EDGE New;
    size_t Index;

    if (Capacity > SIZE_MAX / sizeof(*New) / 2) {
        return PH_TELEMETRY_OVERFLOW;
    }
    New = calloc(Capacity ? 2 * Capacity : 256, sizeof(*New));
    if (!New) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    Worker->Edges = New;
    Worker->Capacity = Capacity ? 2 * Capacity : 256;
    Worker->Count = 0;
    for (Index = 0; Index < Capacity; Index++) {
        if (Old[Index].Count) {
            PhFoldEdge(Worker, Old + Index);
        }
    }
    free(Old);
    return PH_TELEMETRY_SUCCESS;
}

//
// Disjoint worker hash tables contain only distinct observed edges. Flatten
// and sort these once, so ordering and totals are independent of scheduling.
//

static
int32_t
PhMergeEdges(
    _In_reads_(Count) PPH_PERF_WORKER Workers,
    _In_ size_t Count,
    _Out_ PPH_TELEMETRY_EDGE *Edges,
    _Out_ uint64_t *EdgeCount
    )
{
    PPH_TELEMETRY_EDGE Array;
    PPH_PERF_WORKER Worker;
    size_t Index;
    size_t Slot;
    size_t Size = 0;
    size_t Used = 0;

    for (Index = 0; Index < Count; Index++) {
        if (Workers[Index].Count > SIZE_MAX / sizeof(*Array) - Size) {
            return PH_TELEMETRY_OVERFLOW;
        }
        Size += Workers[Index].Count;
    }
    if (!Size) {
        return PH_TELEMETRY_SUCCESS;
    }
    Array = malloc(Size * sizeof(*Array));
    if (!Array) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    for (Index = 0; Index < Count; Index++) {
        Worker = Workers + Index;
        for (Slot = 0; Slot < Worker->Capacity; Slot++) {
            if (Worker->Edges[Slot].Count) {
                Array[Used++] = Worker->Edges[Slot];
            }
        }
    }
    qsort(Array, Size, sizeof(*Array), PhCompareEdges);
    Used = 0;
    for (Index = 0; Index < Size; Index++) {
        if (Used && !PhCompareEdges(Array + Used - 1, Array + Index)) {
            Array[Used - 1].Count += Array[Index].Count;
            Array[Used - 1].Mispredicts += Array[Index].Mispredicts;
        } else {
            Array[Used++] = Array[Index];
        }
    }
    *Edges = Array;
    *EdgeCount = Used;
    return PH_TELEMETRY_SUCCESS;
}

//
// Live capture publishes directly. File workers stage ordinals by sample,
// so only the chronological replay mutates the caller's session.
//

static
int32_t
PhFlushBatch(
    _Inout_ PPH_PERF_WORKER Worker
    )
{
    PCPH_TELEMETRY_INDEX Index = Worker->Input->Index;
    PH_TELEMETRY_EDGE Edge;
    uint32_t Ordinals[PH_PERF_BATCH];
    uint64_t Pcs[2 * PH_PERF_BATCH];
    uint32_t Resolved[2 * PH_PERF_BATCH];
    size_t Pending = 0;
    size_t Lane = 0;
    uint32_t *New;
    uint32_t Dst;
    uint32_t Src;
    size_t Count = 0;
    size_t Slot;
    int32_t Result;

    if (!Worker->Used) {
        return PH_TELEMETRY_SUCCESS;
    }
    Result = PhTelemetryLookupBatch64(Index, Worker->Targets, Worker->Used,
                                      Ordinals);
    if (Result) {
        return Result;
    }

    //
    // Only file ingestion sets Flags for mapped branch sources. Pack
    // these and missed targets in sample order. Consume both results
    // even when the destination falls in padding.
    //

    for (Slot = 0; Slot < Worker->Used; Slot++) {
        if (Ordinals[Slot] == PH_TELEMETRY_INVALID_ORDINAL) {
            Pcs[Pending++] = Worker->Targets[Slot];
        }
        if (Worker->Flags[Slot]) {
            Pcs[Pending++] = Worker->Sources[Slot];
        }
    }
    if (Pending) {
        Result = PhTelemetryResolveContainingBatch64(Index, Pcs, Pending,
                                                      Resolved);
        if (Result) {
            return Result;
        }
    }
    for (Slot = 0; Slot < Worker->Used; Slot++) {
        Dst = Ordinals[Slot];
        if (Dst == PH_TELEMETRY_INVALID_ORDINAL) {
            Dst = Resolved[Lane++];
        }
        Src = Worker->Flags[Slot] ? Resolved[Lane++] :
                                    PH_TELEMETRY_INVALID_ORDINAL;
        if (Dst == PH_TELEMETRY_INVALID_ORDINAL) {
            continue;
        }
        if (Worker->Session) {
            Worker->Targets[Count++] = Index->Functions[Dst].EntryVa;
            continue;
        }
        if (Worker->EventCount == Worker->Spaces) {
            if (Worker->Spaces > SIZE_MAX / sizeof(*New) / 2) {
                return PH_TELEMETRY_OVERFLOW;
            }
            Worker->Spaces = Worker->Spaces ? 2 * Worker->Spaces : 1024;
            New = realloc(Worker->Ordinals, Worker->Spaces * sizeof(*New));
            if (!New) {
                return PH_TELEMETRY_NO_MEMORY;
            }
            Worker->Ordinals = New;
        }
        Worker->Ordinals[Worker->EventCount++] = Dst;
        Worker->Samples[Slot]->Hits++;
        if (Src == PH_TELEMETRY_INVALID_ORDINAL) {
            continue;
        }
        if (Worker->Count >= Worker->Capacity / 2) {
            Result = PhGrowEdges(Worker);
            if (Result) {
                return Result;
            }
        }
        Edge.SrcFuncOrdinal = Src;
        Edge.SrcOffset = (uint32_t)(Worker->Sources[Slot] -
                                    Index->Functions[Src].EntryVa);
        Edge.DstFuncOrdinal = Dst;
        Edge.DstOffset = (uint32_t)(Worker->Targets[Slot] -
                                    Index->Functions[Dst].EntryVa);
        Edge.Count = 1;
        Edge.Mispredicts = Worker->Flags[Slot] & 1;
        PhFoldEdge(Worker, &Edge);
    }
    Worker->Used = 0;
    if (Count) {
        Result = PhTelemetrySessionPushBatch64(Worker->Session,
                                               Worker->Targets, Count);
        Worker->EventCount += Count;
    }
    return Result;
}

static
int
PhMapAddress(
    _In_ PCPH_PERF_INPUT Input,
    _In_ PCPH_PERF_SAMPLE Sample,
    _In_ uint32_t Pid,
    _Inout_ uint64_t *Pc
    )
{
    PCPH_PERF_MAP Map;
    size_t Index;
    uint64_t Relative;

    if (!Input->Module) {
        return 1;
    }
    for (Index = Input->MapCount; Index; Index--) {
        Map = &Input->Maps[Index - 1];
        if (((Input->SampleType & PERF_SAMPLE_TID) && Map->Pid != Pid) ||
            Map->Time > Sample->Time ||
            ((!Input->SampleIdAll || Map->Time == Sample->Time) &&
             Map->Record >= Sample->Record)) {
            continue;
        }
        //
        // Walking backward past a fork switches to the parent's mappings
        // as of that instant. Later remaps in the parent are already past.
        //
        if (Map->Parent) {
            Pid = Map->Parent;
            continue;
        }
        Relative = *Pc - Map->Start;
        if (Relative < Map->Size) {
            if (!Map->Match || Relative > UINT64_MAX - Map->Offset) {
                return 0;
            }
            *Pc = Relative + Map->Offset;
            return 1;
        }
    }
    return 0;
}

//
// The fixed fields follow the order in PERF_RECORD_SAMPLE. Optional
// variable-length fields after the branch array need no decoding.
//

static
int32_t
PhDecodeSample(
    _Inout_ PPH_PERF_WORKER Worker,
    _Inout_ PPH_PERF_SAMPLE Sample,
    _In_ size_t Size
    )
{
    PCPH_PERF_INPUT Input = Worker->Input;
    const uint8_t *Record = Sample->Record;
    uint64_t Type = Input->SampleType;
    int Branch = (Type & PERF_SAMPLE_BRANCH_STACK) != 0;
    uint64_t Ip = 0;
    uint64_t From;
    uint64_t To;
    uint64_t Count = 1;
    uint32_t Pid = 0;
    size_t Offset = 8;
    size_t Slot;
    uint64_t Index;
    int32_t Result;

    if (Type & PERF_SAMPLE_IDENTIFIER) {
        Offset += 8;
    }
    if (Type & PERF_SAMPLE_IP) {
        if (Offset + 8 > Size) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        Ip = PhPerfWord(Record + Offset);
        Offset += 8;
    }
    if (Type & PERF_SAMPLE_TID) {
        if (Offset + 8 > Size) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        Pid = PhPerfDword(Record + Offset);
        Offset += 8;
    }
    Offset += 8 * __builtin_popcountll(Type &
        (PERF_SAMPLE_TIME | PERF_SAMPLE_ADDR | PERF_SAMPLE_ID |
         PERF_SAMPLE_STREAM_ID | PERF_SAMPLE_CPU | PERF_SAMPLE_PERIOD));
    if (Offset > Size) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    if (Branch) {
        if (Type & PERF_SAMPLE_CALLCHAIN) {
            if (Offset + 8 > Size) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            Count = PhPerfWord(Record + Offset);
            Offset += 8;
            if (Count > (Size - Offset) / 8) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            Offset += Count * 8;
        }
        if (Type & PERF_SAMPLE_RAW) {
            if (Offset + 4 > Size) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            Count = PhPerfDword(Record + Offset);
            if (Count > Size - Offset - 4) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            Offset += Count + 4;
        }
        if (Offset + 8 > Size) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        Count = PhPerfWord(Record + Offset);
        Offset += 8;
        if (Input->BranchType & PERF_SAMPLE_BRANCH_HW_INDEX) {
            Offset += 8;
        }
        if (Offset > Size || Count > (Size - Offset) / 24) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
    }

    for (Index = 0; Index < Count; Index++, Offset += 24) {
        To = Branch ? PhPerfWord(Record + Offset + 8) : Ip;
        if (!PhMapAddress(Input, Sample, Pid, &To)) {
            continue;
        }
        Slot = Worker->Used++;
        Worker->Samples[Slot] = Sample;
        Worker->Targets[Slot] = To;
        Worker->Flags[Slot] = 0;
        if (Branch && !Worker->Session) {
            From = PhPerfWord(Record + Offset);
            if (PhMapAddress(Input, Sample, Pid, &From)) {
                Worker->Sources[Slot] = From;
                Worker->Flags[Slot] = 2 | (Record[Offset + 16] & 1);
            }
        }
        if (Worker->Used == PH_PERF_BATCH) {
            Result = PhFlushBatch(Worker);
            if (Result) {
                return Result;
            }
        }
    }
    return PH_TELEMETRY_SUCCESS;
}

static
void *
PhParseSamples(
    _Inout_ void *Context
    )
{
    PPH_PERF_WORKER Worker = Context;
    PPH_PERF_SAMPLE Sample;
    struct perf_event_header Header;

    for (Sample = Worker->Begin; Sample < Worker->End; Sample++) {
        memcpy(&Header, Sample->Record, sizeof(Header));
        Worker->Result = PhDecodeSample(Worker, Sample, Header.size);
        if (Worker->Result) {
            return NULL;
        }
    }
    Worker->Result = PhFlushBatch(Worker);
    return NULL;
}

static
int32_t
PhReplay(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_reads_(Count) PCPH_PERF_WORKER Workers,
    _In_ uint32_t Count
    )
{
    PCPH_PERF_WORKER Worker;
    PCPH_PERF_SAMPLE Sample;
    PCPH_TELEMETRY_INDEX Index = Workers->Input->Index;
    uint64_t Period = PhTelemetrySessionPeriod(Session);
    uint64_t Vas[PH_PERF_BATCH];
    uint64_t Base = Workers->Begin->Time;
    uint64_t Start = 0;
    uint64_t Time;
    int Active = 0;
    size_t Used = 0;
    uint32_t Thread;
    uint32_t Hit;
    size_t Offset;
    uint32_t Ordinal;
    int32_t Result;

    if (!(Workers->Input->SampleType & PERF_SAMPLE_TIME)) {
        Period = 0;
    }
    for (Thread = 0; Thread < Count; Thread++) {
        Worker = Workers + Thread;
        Offset = 0;
        for (Sample = Worker->Begin; Sample < Worker->End; Sample++) {
            if (!Sample->Hits) {
                continue;
            }
            Time = Sample->Time - Base;
            if (Period && Time - Start >= Period) {
                if (Used) {
                    Result = PhTelemetrySessionPushBatch64(Session, Vas, Used);
                    if (Result) {
                        return Result;
                    }
                    Used = 0;
                }
                if (Active) {
                    Result = PhTelemetrySessionRotateEpoch(Session, Start,
                                                           Period, 0);
                    if (Result) {
                        return Result;
                    }
                }
                Start = Time - (Time % Period);
            }
            Active = 1;
            for (Hit = 0; Hit < Sample->Hits; Hit++) {
                Ordinal = Worker->Ordinals[Offset++];
                Vas[Used++] = Index->Functions[Ordinal].EntryVa;
                if (Used == PH_PERF_BATCH) {
                    Result = PhTelemetrySessionPushBatch64(Session, Vas, Used);
                    if (Result) {
                        return Result;
                    }
                    Used = 0;
                }
            }
        }
    }
    if (Used) {
        Result = PhTelemetrySessionPushBatch64(Session, Vas, Used);
        if (Result) {
            return Result;
        }
    }
    if (Period && Active) {
        return PhTelemetrySessionRotateEpoch(Session, Start, Period, 0);
    }
    return PH_TELEMETRY_SUCCESS;
}

static
int
PhCompareTimes(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    PCPH_PERF_SAMPLE A = Left;
    PCPH_PERF_SAMPLE B = Right;

    return (A->Time > B->Time) - (A->Time < B->Time);
}

static
int
PhCompareMapTimes(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    PCPH_PERF_MAP A = Left;
    PCPH_PERF_MAP B = Right;

    if (A->Time == B->Time) {
        return (A->Record > B->Record) - (A->Record < B->Record);
    }
    return (A->Time > B->Time) - (A->Time < B->Time);
}

static
int
PhValidModule(
    _In_reads_bytes_(Size) const uint8_t *Image,
    _In_ size_t Size
    )
{
    Elf64_Ehdr Header;
    Elf64_Phdr Segment;
    size_t Index;
    int Executable = 0;

    if (Size < sizeof(Header)) {
        return 0;
    }
    memcpy(&Header, Image, sizeof(Header));
    if (memcmp(Header.e_ident, ELFMAG, SELFMAG) ||
        Header.e_ident[EI_CLASS] != ELFCLASS64 ||
        Header.e_ident[EI_DATA] != ELFDATA2LSB ||
        (Header.e_type != ET_EXEC && Header.e_type != ET_DYN) ||
        Header.e_phentsize != sizeof(Segment) || Header.e_phoff > Size ||
        Header.e_phnum > (Size - Header.e_phoff) / sizeof(Segment)) {
        return 0;
    }
    for (Index = 0; Index < Header.e_phnum; Index++) {
        memcpy(&Segment, Image + Header.e_phoff + Index * sizeof(Segment),
               sizeof(Segment));
        if (Segment.p_type == PT_LOAD && (Segment.p_flags & PF_X)) {
            if (Segment.p_offset > Size ||
                Segment.p_filesz > Size - Segment.p_offset ||
                Segment.p_filesz > Segment.p_memsz ||
                Segment.p_memsz > UINT64_MAX - Segment.p_vaddr) {
                return 0;
            }
            Executable |= Segment.p_filesz != 0;
        }
    }
    return Executable;
}

//
// Translate only executable PT_LOAD mappings in a validated local image.
// A segment's start may have been rounded down to a page boundary.
//

static
int
PhLinkAddress(
    _In_ const uint8_t *Image,
    _Inout_ PPH_PERF_MAP Map
    )
{
    Elf64_Ehdr Header;
    Elf64_Phdr Segment;
    size_t Index;
    uint64_t Gap;

    memcpy(&Header, Image, sizeof(Header));
    for (Index = 0; Index < Header.e_phnum; Index++) {
        memcpy(&Segment, Image + Header.e_phoff + Index * sizeof(Segment),
               sizeof(Segment));
        if (Segment.p_type != PT_LOAD || !(Segment.p_flags & PF_X) ||
            !Segment.p_filesz) {
            continue;
        }
        if (Map->Offset < Segment.p_offset) {
            Gap = Segment.p_offset - Map->Offset;
            if (Gap >= Map->Size || Gap > Segment.p_vaddr) {
                continue;
            }
            Map->Offset = Segment.p_vaddr - Gap;
            return 1;
        }
        Gap = Map->Offset - Segment.p_offset;
        if (Gap < Segment.p_filesz) {
            Map->Offset = Segment.p_vaddr + Gap;
            return 1;
        }
    }
    return 0;
}

static
int32_t
PhCollectRecords(
    _Inout_ PPH_PERF_INPUT Input,
    _In_reads_bytes_(Length) const uint8_t *Data,
    _In_ size_t Length,
    _In_opt_ const void *Image,
    _Out_ PPH_PERF_SAMPLE *Samples,
    _Out_ size_t *Count
    )
{
    struct perf_event_header Header;
    const char *Name;
    const char *Slash;
    size_t Field;
    PPH_PERF_SAMPLE Sample;
    PPH_PERF_MAP Map;
    size_t Slots = 0;
    size_t MapSlots = 0;
    uint64_t Type = Input->SampleType;
    size_t TimeOffset;
    size_t Trailer = 0;
    size_t TrailerTime = (Type & PERF_SAMPLE_TID) ? 8 : 0;
    int Sorted = 1;
    int Fork;

    TimeOffset = 8 + 8 * __builtin_popcountll(Type &
        (PERF_SAMPLE_IDENTIFIER | PERF_SAMPLE_IP | PERF_SAMPLE_TID));

    //
    // CPU buffers may be written to disk in a different order from their
    // timestamps. Read the sample_id trailer for non-sample records too.
    //

    if (Input->SampleIdAll) {
        Trailer = 8 * __builtin_popcountll(Type &
            (PERF_SAMPLE_IDENTIFIER | PERF_SAMPLE_TID | PERF_SAMPLE_TIME |
             PERF_SAMPLE_ID | PERF_SAMPLE_STREAM_ID | PERF_SAMPLE_CPU));
    }

    while (Length) {
        if (Length < sizeof(Header)) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        memcpy(&Header, Data, sizeof(Header));
        if (Header.size < sizeof(Header) || Header.size > Length) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        if (Header.type == PH_PERF_RECORD_COMPRESSED ||
            Header.type == PH_PERF_RECORD_COMPRESSED2) {
            return PH_TELEMETRY_NOT_IMPLEMENTED;
        }
        if (Header.type == PERF_RECORD_SAMPLE) {
            if (*Count == Slots) {
                if (Slots > SIZE_MAX / sizeof(*Sample) / 2) {
                    return PH_TELEMETRY_OVERFLOW;
                }
                Slots = Slots ? 2 * Slots : 1024;
                Sample = realloc(*Samples, Slots * sizeof(*Sample));
                if (!Sample) {
                    return PH_TELEMETRY_NO_MEMORY;
                }
                *Samples = Sample;
            }
            Sample = *Samples + *Count;
            Sample->Record = Data;
            Sample->Hits = 0;
            Sample->Time = 0;
            if (Type & PERF_SAMPLE_TIME) {
                if (Header.size < TimeOffset + 8) {
                    return PH_TELEMETRY_INVALID_IMAGE;
                }
                Sample->Time = PhPerfWord(Data + TimeOffset);
                if (*Count && Sample[-1].Time > Sample->Time) {
                    Sorted = 0;
                }
            }
            (*Count)++;
        } else if (Header.type == PERF_RECORD_MMAP ||
                   Header.type == PERF_RECORD_MMAP2 ||
                   Header.type == PERF_RECORD_FORK) {
            Fork = Header.type == PERF_RECORD_FORK;
            Field = Header.type == PERF_RECORD_MMAP ? 40 : 72;
            if (Fork) {
                if (Header.size < 32 + Trailer) {
                    return PH_TELEMETRY_INVALID_IMAGE;
                }
            } else if (Header.size <= Field + Trailer ||
                       !memchr(Data + Field, 0,
                               Header.size - Field - Trailer)) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            if (Input->Module &&
                (!Fork || (PhPerfDword(Data + 12) &&
                           PhPerfDword(Data + 8) != PhPerfDword(Data + 12)))) {
                if (Input->MapCount == MapSlots) {
                    if (MapSlots > SIZE_MAX / sizeof(*Map) / 2) {
                        return PH_TELEMETRY_OVERFLOW;
                    }
                    MapSlots = MapSlots ? 2 * MapSlots : 32;
                    Map = realloc(Input->Maps, MapSlots * sizeof(*Map));
                    if (!Map) {
                        return PH_TELEMETRY_NO_MEMORY;
                    }
                    Input->Maps = Map;
                }
                Map = Input->Maps + Input->MapCount++;
                Map->Record = Data;
                Map->Time = 0;
                if (Trailer) {
                    Map->Time = PhPerfWord(Data + Header.size - Trailer +
                                           TrailerTime);
                }
                Map->Pid = PhPerfDword(Data + 8);
                Map->Parent = Fork ? PhPerfDword(Data + 12) : 0;

                //
                // Without sample PIDs we can only resolve one process.
                //

                if (!(Type & PERF_SAMPLE_TID) &&
                    (Fork || Map->Pid != Input->Maps[0].Pid)) {
                    return PH_TELEMETRY_NOT_IMPLEMENTED;
                }
                if (!Fork) {
                    Name = (const char *)(Data + Field);
                    Slash = strrchr(Name, '/');
                    if (Slash && !strchr(Input->Module, '/')) {
                        Name = Slash + 1;
                    }
                    Map->Match = !strcmp(Input->Module, Name);
                    Map->Start = PhPerfWord(Data + 16);
                    Map->Size = PhPerfWord(Data + 24);
                    Map->Offset = PhPerfWord(Data + 32);
                    if (Map->Match && Image) {
                        Map->Match = PhLinkAddress(Image, Map);
                    }
                }
            }
        }
        Length -= Header.size;
        Data += Header.size;
    }
    if (Trailer && Input->MapCount > 1) {
        qsort(Input->Maps, Input->MapCount, sizeof(*Map), PhCompareMapTimes);
    }
    if (!Sorted) {
        qsort(*Samples, *Count, sizeof(**Samples), PhCompareTimes);
    }
    return PH_TELEMETRY_SUCCESS;
}

//
// Regular seekable perf.data files use file sections and an array of
// perf_event_attr records, each followed by a section of event IDs.
// Require a common layout for all events before decoding any samples.
//

static
int32_t
PhReadHeader(
    _Inout_ PPH_PERF_INPUT Input,
    _In_reads_bytes_(Size) const uint8_t *Base,
    _In_ size_t Size,
    _Out_ const uint8_t **Data,
    _Out_ size_t *Length
    )
{
    uint64_t Offset;
    uint64_t Bytes;
    uint64_t Stride;
    uint64_t Header;
    uint64_t Type;
    uint64_t Branch;
    uint32_t Attr;
    int Timed;
    int First = 1;

    if (Size < 72 || memcmp(Base, "PERFILE2", 8)) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    Header = PhPerfWord(Base + 8);
    Stride = PhPerfWord(Base + 16);
    Offset = PhPerfWord(Base + 24);
    Bytes = PhPerfWord(Base + 32);
    if (Header < 72 || Offset < Header || Offset > Size ||
        Bytes > Size - Offset || !Bytes || Stride < 80 || Bytes % Stride) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    for (; Bytes; Offset += Stride, Bytes -= Stride) {
        Attr = PhPerfDword(Base + Offset + 4);
        if (Attr < 64 || Attr > Stride - 16) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        Type = PhPerfWord(Base + Offset + 24);
        Timed = (Type & PERF_SAMPLE_TIME) &&
                (PhPerfWord(Base + Offset + 40) & (1ULL << 18));
        Branch = Attr >= 80 ? PhPerfWord(Base + Offset + 72) : 0;
        if (!(Type & (PERF_SAMPLE_IP | PERF_SAMPLE_BRANCH_STACK)) ||
            (Type & PERF_SAMPLE_READ) ||
            (!First && (Input->SampleType != Type ||
                        Input->SampleIdAll != Timed ||
                        Input->BranchType != Branch))) {
            return PH_TELEMETRY_NOT_IMPLEMENTED;
        }
        Input->SampleType = Type;
        Input->SampleIdAll = Timed;
        Input->BranchType = Branch;
        First = 0;
    }
    Bytes = PhPerfWord(Base + 48);
    if (PhPerfWord(Base + 40) < Offset) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    Offset = PhPerfWord(Base + 40);
    if (Offset > Size || Bytes > Size - Offset) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    *Data = Base + Offset;
    *Length = Bytes;
    return PH_TELEMETRY_SUCCESS;
}

static
uint32_t
PhSampleFlags(
    _In_ uint64_t Type
    )
{
    return (Type & PERF_SAMPLE_BRANCH_STACK) ? PH_SCOPE_FLAG_LBR_SAMPLED :
                                              PH_SCOPE_FLAG_PMU_IP_SAMPLED;
}

#endif

int32_t
PhTelemetryIngestPerfDataFile(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_z_ const char *Path,
    _In_opt_ const char *ModulePath,
    _In_ uint32_t Workers,
    _Out_ PPH_TELEMETRY_EDGE *Edges,
    _Out_ uint64_t *EdgeCount
    )
{
#ifdef __linux__
    PH_PERF_INPUT Input = { 0 };
    PPH_PERF_WORKER Pool = NULL;
    PPH_PERF_SAMPLE Samples = NULL;
    const void *Base;
    const void *Image = NULL;
    const uint8_t *Data;
    size_t ImageSize = 0;
    size_t Length;
    size_t Size;
    size_t Count = 0;
    size_t Start = 0;
    uint32_t Index;
    int32_t Result;
    char *Absolute = NULL;

    if (!Edges || !EdgeCount) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *Edges = NULL;
    *EdgeCount = 0;
    if (!Session || !Path || Workers > PH_PERF_MAX_WORKERS ||
        (ModulePath && !*ModulePath)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    Result = PhMapFile(Path, &Base, &Size);
    if (Result) {
        return Result;
    }
    Result = PhReadHeader(&Input, Base, Size, &Data, &Length);
    if (Result) {
        goto Cleanup;
    }
    Input.Index = PhTelemetrySessionIndex(Session);
    if (ModulePath) {
        if (strchr(ModulePath, '/')) {
            Absolute = realpath(ModulePath, NULL);
        }
        Input.Module = Absolute ? Absolute : ModulePath;
        Result = PhMapFile(ModulePath, &Image, &ImageSize);
        if (Result) {
            Image = NULL;
            if (strchr(ModulePath, '/') || Result != PH_TELEMETRY_IO_ERROR ||
                errno != ENOENT) {
                goto Cleanup;
            }
        } else if (!PhValidModule(Image, ImageSize)) {
            Result = PH_TELEMETRY_INVALID_IMAGE;
            goto Cleanup;
        }
    }
    Result = PhCollectRecords(&Input, Data, Length, Image, &Samples, &Count);
    if (Result || !Count) {
        goto Cleanup;
    }

    Workers = Workers ? Workers : 1;
    if (Workers > Count) {
        Workers = (uint32_t)Count;
    }
    Pool = calloc(Workers, sizeof(*Pool));
    if (!Pool) {
        Result = PH_TELEMETRY_NO_MEMORY;
        goto Cleanup;
    }
    for (Index = 0; Index < Workers; Index++) {
        Pool[Index].Input = &Input;
        Pool[Index].Begin = Samples + Start;
        Start += (Count - Start) / (Workers - Index);
        Pool[Index].End = Samples + Start;
        if (Index && pthread_create(&Pool[Index].Thread, NULL,
                                    PhParseSamples, Pool + Index)) {
            Result = PH_TELEMETRY_IO_ERROR;
            Workers = Index;
            break;
        }
    }
    if (!Result) {
        PhParseSamples(Pool);
    }
    for (Index = 0; Index < Workers; Index++) {
        if (Index) {
            pthread_join(Pool[Index].Thread, NULL);
        }
        if (Pool[Index].Result) {
            Result = Pool[Index].Result;
        }
    }
    if (!Result) {
        Result = PhMergeEdges(Pool, Workers, Edges, EdgeCount);
    }
    if (!Result) {
        PhTelemetrySessionSetFlags(Session, PhSampleFlags(Input.SampleType));
        Result = PhReplay(Session, Pool, Workers);
        if (Result) {
            free(*Edges);
            *Edges = NULL;
            *EdgeCount = 0;
        }
    }

Cleanup:
    if (Pool) {
        for (Index = 0; Index < Workers; Index++) {
            free(Pool[Index].Edges);
            free(Pool[Index].Ordinals);
        }
        free(Pool);
    }
    free(Samples);
    free(Input.Maps);
    free(Absolute);
    if (Image) {
        PhUnmapFile(Image, ImageSize);
    }
    PhUnmapFile(Base, Size);
    return Result;
#else
    (void)Session;
    (void)Path;
    (void)ModulePath;
    (void)Workers;
    (void)Edges;
    (void)EdgeCount;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
#endif
}

void
PhTelemetryFreeEdges(
    _In_opt_ PPH_TELEMETRY_EDGE Edges
    )
{
    free(Edges);
}

void
PhTelemetryStopLinuxPerfCapture(
    _In_opt_ PPH_TELEMETRY_CAPTURE Capture
    )
{
#ifdef __linux__
    PPH_PERF_RING Ring;

    if (!Capture) {
        return;
    }
    while (Capture->Count) {
        Ring = &Capture->Rings[--Capture->Count];
        ioctl(Ring->Fd, PERF_EVENT_IOC_DISABLE, 0);
        munmap(Ring->Page, (1 + PH_PERF_PAGES) * Capture->PageSize);
        close(Ring->Fd);
    }
    free(Capture);
#else
    (void)Capture;
#endif
}

int32_t
PhTelemetryStartLinuxPerfCapture(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ int32_t Pid,
    _In_ uint64_t SamplePeriod,
    _In_ uint32_t Inherit,
    _Out_ PPH_TELEMETRY_CAPTURE *Capture,
    _Out_ uint32_t *Flags
    )
{
#ifdef __linux__
    static const uint64_t Modes[] = {
        PERF_SAMPLE_BRANCH_USER | PERF_SAMPLE_BRANCH_ANY_CALL,
        PERF_SAMPLE_BRANCH_USER | PERF_SAMPLE_BRANCH_ANY,
        0
    };
    struct perf_event_attr Attr = { 0 };
    PPH_TELEMETRY_CAPTURE Handle;
    PPH_PERF_RING Ring;
    long PageSize = sysconf(_SC_PAGESIZE);
    long Cpus = Inherit ? sysconf(_SC_NPROCESSORS_CONF) : 1;
    size_t Mode;
    int Cpu;
    int Error = ENODEV;

    if (!Capture || !Flags) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *Capture = NULL;
    *Flags = 0;
    if (!Session || Pid < 0 || !SamplePeriod || Inherit > 1) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    if (Cpus <= 0 || Cpus > INT_MAX || PageSize <= 0) {
        return PH_TELEMETRY_IO_ERROR;
    }
    Attr.size = sizeof(Attr);
    Attr.type = PERF_TYPE_HARDWARE;
    Attr.config = PERF_COUNT_HW_CPU_CYCLES;
    Attr.sample_period = SamplePeriod;
    Attr.inherit = Inherit;
    Attr.exclude_kernel = 1;
    Attr.exclude_hv = 1;
    Attr.disabled = 1;

    //
    // Linux disallows mmap for inherited events with cpu == -1. Use one
    // ring per CPU in that case and skip offline CPUs.
    //

    for (Mode = 0; Mode < sizeof(Modes) / sizeof(Modes[0]); Mode++) {
        Attr.sample_type = PERF_SAMPLE_IP;
        Attr.branch_sample_type = Modes[Mode];
        if (Modes[Mode]) {
            Attr.sample_type |= PERF_SAMPLE_BRANCH_STACK;
        }
        Handle = calloc(1, sizeof(*Handle) + Cpus * sizeof(*Ring));
        if (!Handle) {
            return PH_TELEMETRY_NO_MEMORY;
        }
        Handle->Session = Session;
        Handle->PageSize = PageSize;
        Handle->SampleType = Attr.sample_type;
        for (Cpu = 0; Cpu < Cpus; Cpu++) {
            Ring = &Handle->Rings[Handle->Count];
            Ring->Fd = (int)syscall(SYS_perf_event_open, &Attr, Pid,
                                    Inherit ? Cpu : -1, -1,
                                    PERF_FLAG_FD_CLOEXEC);
            if (Ring->Fd < 0) {
                Error = errno;
                if (Inherit && Error == ENODEV) {
                    continue;
                }
                break;
            }
            Ring->Page = mmap(NULL, PageSize * (1 + PH_PERF_PAGES),
                              PROT_READ | PROT_WRITE, MAP_SHARED, Ring->Fd, 0);
            if (Ring->Page == MAP_FAILED) {
                Error = errno;
                close(Ring->Fd);
                break;
            }
            Handle->Count++;
            if (ioctl(Ring->Fd, PERF_EVENT_IOC_ENABLE, 0)) {
                Error = errno;
                break;
            }
        }
        if (Cpu == Cpus && Handle->Count) {
            *Capture = Handle;
            *Flags = PhSampleFlags(Attr.sample_type);
            PhTelemetrySessionSetFlags(Session, *Flags);
            return PH_TELEMETRY_SUCCESS;
        }
        PhTelemetryStopLinuxPerfCapture(Handle);
    }
    errno = Error;
    return PH_TELEMETRY_IO_ERROR;
#else
    (void)Session;
    (void)Pid;
    (void)SamplePeriod;
    (void)Inherit;
    (void)Capture;
    (void)Flags;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
#endif
}

#ifdef __linux__
static
void
PhCopyRing(
    _In_reads_bytes_(Size) const uint8_t *Ring,
    _In_ size_t Size,
    _In_ uint64_t Tail,
    _Out_writes_bytes_(Count) void *Destination,
    _In_ size_t Count
    )
{
    size_t Offset = Tail & (Size - 1);
    size_t Contiguous = Size - Offset;

    if (Count <= Contiguous) {
        memcpy(Destination, Ring + Offset, Count);
    } else {
        memcpy(Destination, Ring + Offset, Contiguous);
        memcpy((uint8_t *)Destination + Contiguous, Ring, Count - Contiguous);
    }
}
#endif

int32_t
PhTelemetryPollLinuxPerfCapture(
    _Inout_ PPH_TELEMETRY_CAPTURE Capture,
    _Out_ uint64_t *Events
    )
{
#ifdef __linux__
    PH_PERF_WORKER Worker = { 0 };
    PH_PERF_INPUT Input = { 0 };
    PH_PERF_SAMPLE Sample = { 0 };
    struct perf_event_mmap_page *Page;
    struct perf_event_header Header;
    const uint8_t *Ring;
    size_t Size;
    uint32_t Index;
    uint64_t Head;
    uint64_t Tail;
    int32_t Result = PH_TELEMETRY_SUCCESS;

    if (!Capture || !Events) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *Events = 0;
    Input.Index = PhTelemetrySessionIndex(Capture->Session);
    Input.SampleType = Capture->SampleType;
    Worker.Input = &Input;
    Worker.Session = Capture->Session;
    Sample.Record = Capture->Scratch;
    Size = Capture->PageSize * PH_PERF_PAGES;
    for (Index = 0; Index < Capture->Count; Index++) {
        Page = Capture->Rings[Index].Page;
        Ring = (const uint8_t *)Page + Capture->PageSize;
        Head = __atomic_load_n(&Page->data_head, __ATOMIC_ACQUIRE);
        Tail = __atomic_load_n(&Page->data_tail, __ATOMIC_RELAXED);
        while (Head != Tail) {
            if (Head - Tail > Size || Head - Tail < sizeof(Header)) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            PhCopyRing(Ring, Size, Tail, &Header, sizeof(Header));
            if (Header.size < sizeof(Header) || Header.size > Head - Tail) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            if (Header.type == PERF_RECORD_SAMPLE) {
                PhCopyRing(Ring, Size, Tail, Capture->Scratch, Header.size);
                Result = PhDecodeSample(&Worker, &Sample, Header.size);
            }
            Tail += Header.size;
            if (Result) {
                break;
            }
        }
        __atomic_store_n(&Page->data_tail, Tail, __ATOMIC_RELEASE);
        if (Result) {
            break;
        }
    }
    if (!Result) {
        Result = PhFlushBatch(&Worker);
    }
    *Events = Worker.EventCount;
    return Result;
#else
    (void)Capture;
    (void)Events;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
#endif
}
