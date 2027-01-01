/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Session.c

Abstract:

    Per-producer SPSC rings, synchronous draining and sparse epoch history.

--*/

#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#else
#include <pthread.h>
#include <stdatomic.h>
#endif
#include "PhTelemetryInternal.h"
#include <stdlib.h>
#include <string.h>

#define PH_RING_SIZE 2048
#ifdef _WIN32
typedef volatile LONG PH_CURSOR;
#define PH_ALIGNED __declspec(align(64))
#define PH_LOCK(Session) AcquireSRWLockExclusive(&(Session)->Lock)
#define PH_UNLOCK(Session) ReleaseSRWLockExclusive(&(Session)->Lock)
#define PH_READ(Cursor) ((uint32_t)InterlockedCompareExchange(&(Cursor), 0, 0))
#define PH_PUBLISH(Cursor, Value) InterlockedExchange(&(Cursor), (LONG)(Value))
#else
typedef _Atomic uint32_t PH_CURSOR;
#define PH_ALIGNED _Alignas(64)
#define PH_LOCK(Session) pthread_mutex_lock(&(Session)->Lock)
#define PH_UNLOCK(Session) pthread_mutex_unlock(&(Session)->Lock)
#define PH_READ(Cursor) atomic_load_explicit(&(Cursor), memory_order_acquire)
#define PH_PUBLISH(Cursor, Value)                                   \
    atomic_store_explicit(&(Cursor), (Value), memory_order_release)
#endif

typedef struct _PH_RING PH_RING, *PPH_RING;
typedef const PH_RING *PCPH_RING;

struct _PH_RING {
    PH_ALIGNED PH_CURSOR Head;
    PH_ALIGNED PH_CURSOR Tail;
    PPH_RING Next;
    PH_ALIGNED uint64_t Vas[PH_RING_SIZE];
};

struct _PH_TELEMETRY_SESSION {
#ifdef _WIN32
    SRWLOCK Lock;
    DWORD Key;
#else
    pthread_mutex_t Lock;
    pthread_key_t Key;
#endif
    PPH_RING Rings;
    PPH_TELEMETRY_INDEX Index;
    PH_SCOPE_HEADER Header;
    uint32_t Buffers;
    uint32_t Current;
    int Saturated;
    uint32_t *Counts[8];
    uint32_t *Previous;
    double *Ema;
    double *Deltas;
    _Field_size_part_(Capacity, Header.NumberOfEpochs)
    PPH_RETIRED_EPOCH History;
    size_t Capacity;
};

PPH_TELEMETRY_INDEX
PhTelemetrySessionIndex(
    _In_ PPH_TELEMETRY_SESSION Session
    )
{
    return Session->Index;
}

uint64_t
PhTelemetrySessionPeriod(
    _In_ PPH_TELEMETRY_SESSION Session
    )
{
    return Session->Header.EpochPeriodNs;
}

void
PhTelemetrySessionSetFlags(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ PCPH_SCOPE_FLAGS Flags
    )
{
    PH_LOCK(Session);
    Session->Header.Flags.AsULong |= Flags->AsULong;
    PH_UNLOCK(Session);
}

static
void
PhFreeRetiredEpoch(
    _In_ PCPH_RETIRED_EPOCH Epoch
    )
{
    free(Epoch->Pairs);
    free(Epoch->Deltas);
}

void
PhTelemetrySessionClose(
    _In_opt_ PPH_TELEMETRY_SESSION Session
    )
{
    uint32_t Index;
    PPH_RING Ring;

    if (!Session) {
        return;
    }
#ifdef _WIN32
    TlsFree(Session->Key);
#else
    pthread_key_delete(Session->Key);
    pthread_mutex_destroy(&Session->Lock);
#endif
    while (Session->Rings) {
        Ring = Session->Rings;
        Session->Rings = Ring->Next;
#ifdef _WIN32
        _aligned_free(Ring);
#else
        free(Ring);
#endif
    }
    for (Index = 0; Index < Session->Header.NumberOfEpochs; Index++) {
        PhFreeRetiredEpoch(&Session->History[Index]);
    }
    for (Index = 0; Index < Session->Buffers; Index++) {
        free(Session->Counts[Index]);
    }
    free(Session->History);
    free(Session->Ema);
    free(Session->Deltas);
    free(Session);
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetrySessionCreate(
    _In_ PPH_TELEMETRY_INDEX Index,
    _In_ uint32_t Buffers,
    _In_ uint64_t EpochPeriodNs,
    _In_opt_ PCPH_SCOPE_FLAGS Flags,
    _Out_ PPH_TELEMETRY_SESSION *Session
    )
{
    PPH_TELEMETRY_SESSION NewSession;
    uint32_t Buffer;
    uint32_t Count;

    if (!Session) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *Session = NULL;
    if (!Index || Buffers < 2 || Buffers > 8 ||
        (Flags && !IsValidPhScopeFlags(Flags))) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    NewSession = calloc(1, sizeof(*NewSession));
    if (!NewSession) {
        return PH_TELEMETRY_NO_MEMORY;
    }
#ifdef _WIN32
    InitializeSRWLock(&NewSession->Lock);
    NewSession->Key = TlsAlloc();
    if (NewSession->Key == TLS_OUT_OF_INDEXES) {
        free(NewSession);
        return PH_TELEMETRY_NO_MEMORY;
    }
#else
    if (pthread_mutex_init(&NewSession->Lock, NULL)) {
        free(NewSession);
        return PH_TELEMETRY_NO_MEMORY;
    }
    if (pthread_key_create(&NewSession->Key, NULL)) {
        pthread_mutex_destroy(&NewSession->Lock);
        free(NewSession);
        return PH_TELEMETRY_NO_MEMORY;
    }
#endif
    Count = Index->NumberOfFunctions;
    NewSession->Index = Index;
    NewSession->Buffers = Buffers;
    NewSession->Header.NumberOfFunctions = Count;
    NewSession->Header.NumberOfModules = Index->NumberOfModules;
    NewSession->Header.StringsSize = Index->StringsSize;
    NewSession->Header.EpochPeriodNs = EpochPeriodNs;
    if (Flags) {
        NewSession->Header.Flags = *Flags;
    }
    if (Index->NumberOfModules > 1) {
        NewSession->Header.Flags.MultiModule64 = 1;
    }
#if defined(__x86_64__) || defined(_M_X64)
    NewSession->Header.TargetArch = 1;
#elif defined(__aarch64__) || defined(_M_ARM64)
    NewSession->Header.TargetArch = 2;
#endif
    for (Buffer = 0; Buffer < Buffers; Buffer++) {
        NewSession->Counts[Buffer] = calloc(Count, sizeof(uint32_t));
        if (!NewSession->Counts[Buffer]) {
            goto Error;
        }
    }
    NewSession->Ema = calloc(Count, sizeof(double));
    NewSession->Deltas = calloc(Count, sizeof(double));
    if (!NewSession->Ema || !NewSession->Deltas) {
        goto Error;
    }
    *Session = NewSession;
    return PH_TELEMETRY_SUCCESS;

Error:
    PhTelemetrySessionClose(NewSession);
    return PH_TELEMETRY_NO_MEMORY;
}

//
// Each producer registers once per session. The session owns its ring
// even after thread exit so the consumer can observe the last partial
// chunk. Only registration, synchronous full-ring drains and consumer
// operations acquire the session lock.
//

static
PPH_RING
PhProducer(
    _Inout_ PPH_TELEMETRY_SESSION Session
    )
{
    PPH_RING Ring;

#ifdef _WIN32
    Ring = TlsGetValue(Session->Key);
    if (Ring) {
        return Ring;
    }
    Ring = _aligned_malloc(sizeof(*Ring), 64);
    if (!Ring || !TlsSetValue(Session->Key, Ring)) {
        _aligned_free(Ring);
        return NULL;
    }
    Ring->Head = Ring->Tail = 0;
#else
    Ring = pthread_getspecific(Session->Key);
    if (Ring) {
        return Ring;
    }
    Ring = aligned_alloc(64, sizeof(*Ring));
    if (!Ring || pthread_setspecific(Session->Key, Ring)) {
        free(Ring);
        return NULL;
    }
    atomic_init(&Ring->Head, 0);
    atomic_init(&Ring->Tail, 0);
#endif
    PH_LOCK(Session);
    Ring->Next = Session->Rings;
    Session->Rings = Ring;
    PH_UNLOCK(Session);
    return Ring;
}

static
inline
void
PhIncrement(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _Inout_ uint32_t *Counts,
    _In_ uint32_t Ordinal
    )
{
    if (Ordinal != PH_TELEMETRY_INVALID_ORDINAL) {
        if (Counts[Ordinal] == UINT32_MAX) {
            Session->Saturated = 1;
        } else {
            Counts[Ordinal]++;
        }
    }
}

#ifdef __linux__

//
// Perf has already resolved these ordinals against the session index.
// Hold the rotation lock while selecting and updating the current bank.
// Live capture passes at most 256 targets per reduction. File replay
// has exclusive use of the session and can reduce a whole epoch slice.
//

size_t
PhTelemetrySessionCountOrdinals(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_reads_(Count) const uint32_t *Ordinals,
    _In_ size_t Count
    )
{
    uint32_t *Counts;
    size_t Hits = 0;
    size_t Lane;

    PH_LOCK(Session);
    Counts = Session->Counts[Session->Current];
    for (Lane = 0; Lane < Count; Lane++) {
        PhIncrement(Session, Counts, Ordinals[Lane]);
        Hits += Ordinals[Lane] != PH_TELEMETRY_INVALID_ORDINAL;
    }
    PH_UNLOCK(Session);
    return Hits;
}

#endif

static
int32_t
PhDrain(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _Inout_ PPH_RING Ring
    )
{
    uint32_t Ordinals[PH_RING_SIZE];
    uint32_t Tail = PH_READ(Ring->Tail);
    uint32_t Head = PH_READ(Ring->Head);
    uint32_t *Counts = Session->Counts[Session->Current];
    uint32_t Offset;
    uint32_t Count;
    uint32_t Lane;
    int32_t Status;

    while (Tail != Head) {
        Offset = Tail % PH_RING_SIZE;
        Count = Head - Tail;
        if (Count > PH_RING_SIZE - Offset) {
            Count = PH_RING_SIZE - Offset;
        }
        Status = PhTelemetryLookupBatch64(
            Session->Index, Ring->Vas + Offset, Count, Ordinals
        );
        if (Status) {
            return Status;
        }
        //
        // Increment each lane separately. Consecutive lanes can alias.
        //
        for (Lane = 0; Lane + 4 <= Count; Lane += 4) {
            PhIncrement(Session, Counts, Ordinals[Lane]);
            PhIncrement(Session, Counts, Ordinals[Lane + 1]);
            PhIncrement(Session, Counts, Ordinals[Lane + 2]);
            PhIncrement(Session, Counts, Ordinals[Lane + 3]);
        }
        for (; Lane < Count; Lane++) {
            PhIncrement(Session, Counts, Ordinals[Lane]);
        }
        Tail += Count;
        PH_PUBLISH(Ring->Tail, Tail);
    }
    return PH_TELEMETRY_SUCCESS;
}

int32_t
PhTelemetrySessionPushBatch64(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_reads_(Count) const uint64_t *Vas,
    _In_ size_t Count
    )
{
    PPH_RING Ring;
    uint32_t Head;
    uint32_t Free;
    uint32_t Offset;
    uint32_t Length;
    int32_t Status;

    if (!Session || (Count && !Vas)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    if (!Count) {
        return PH_TELEMETRY_SUCCESS;
    }
    Ring = PhProducer(Session);
    if (!Ring) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    Head = PH_READ(Ring->Head);
    while (Count) {
        Free = PH_RING_SIZE - (Head - PH_READ(Ring->Tail));
        if (!Free) {
            PH_LOCK(Session);
            Status = PhDrain(Session, Ring);
            PH_UNLOCK(Session);
            if (Status) {
                return Status;
            }
            continue;
        }
        Offset = Head % PH_RING_SIZE;
        Length = Count < Free ? (uint32_t)Count : Free;
        if (Length > PH_RING_SIZE - Offset) {
            Length = PH_RING_SIZE - Offset;
        }
        memcpy(Ring->Vas + Offset, Vas, Length * sizeof(*Vas));
        Head += Length;
        PH_PUBLISH(Ring->Head, Head);
        Count -= Length;
        Vas += Length;
    }
    return PH_TELEMETRY_SUCCESS;
}

int32_t
PhTelemetrySessionPushVa64(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint64_t Va
    )
{
    return PhTelemetrySessionPushBatch64(Session, &Va, 1);
}

static
int32_t
PhRetire(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint64_t StartNs,
    _In_ uint64_t DurationNs,
    _In_ uint32_t PhaseId
    )
{
    PH_RETIRED_EPOCH Epoch = {0};
    PPH_RETIRED_EPOCH History;
    uint32_t Number = Session->Header.NumberOfEpochs;
    uint32_t Count = Session->Index->NumberOfFunctions;
    uint32_t *Counts = Session->Counts[Session->Current];
    uint32_t Active = 0;
    uint32_t Index;
    size_t Capacity;
    int32_t Status;
    PPH_RING Ring;

    if (Number == UINT32_MAX) {
        return PH_TELEMETRY_OVERFLOW;
    }
    if (Number == Session->Capacity) {
        Capacity = Number ? (size_t)Number * 2 : 16;
        if (Capacity > SIZE_MAX / sizeof(*History)) {
            return PH_TELEMETRY_OVERFLOW;
        }
        History = realloc(Session->History, Capacity * sizeof(*History));
        if (!History) {
            return PH_TELEMETRY_NO_MEMORY;
        }
        Session->History = History;
        Session->Capacity = Capacity;
    }
    for (Ring = Session->Rings; Ring; Ring = Ring->Next) {
        Status = PhDrain(Session, Ring);
        if (Status) {
            return Status;
        }
    }
    for (Index = 0; Index < Count; Index++) {
        Active += Counts[Index] != 0;
    }
    if (Active) {
        Epoch.Pairs = calloc(Active, 2 * sizeof(uint32_t));
        Epoch.Deltas = calloc(Active, sizeof(double));
        if (!Epoch.Pairs || !Epoch.Deltas) {
            Status = PH_TELEMETRY_NO_MEMORY;
            goto Error;
        }
    }
    Epoch.Meta.StartNs = StartNs;
    Epoch.Meta.DurationNs = DurationNs;
    Epoch.Meta.PhaseId = PhaseId;
    Epoch.Meta.RecordCount = Count;
    Status = PhComputeEpoch(Session->Index->Functions, Count, Counts,
                            Session->Previous, Session->Ema, Session->Deltas,
                            &Epoch.Meta);
    if (Status) {
        goto Error;
    }
    if (Active) {
        uint32_t *Pair = Epoch.Pairs;
        double *Delta = Epoch.Deltas;

        for (Index = 0; Index < Count; Index++) {
            if (Counts[Index]) {
                *Pair++ = Index;
                *Pair++ = Counts[Index];
                *Delta++ = Session->Deltas[Index];
            }
        }
        Session->Previous = Counts;
        Session->Current = (Session->Current + 1) % Session->Buffers;
        memset(Session->Counts[Session->Current], 0, Count * sizeof(*Counts));
    }
    Session->History[Number] = Epoch;
    Session->Header.NumberOfEpochs++;
    if (Session->Saturated) {
        Session->Saturated = 0;
        return PH_TELEMETRY_OVERFLOW;
    }
    return PH_TELEMETRY_SUCCESS;

Error:
    PhFreeRetiredEpoch(&Epoch);
    return Status;
}

int32_t
PhTelemetrySessionRotateEpoch(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint64_t StartNs,
    _In_ uint64_t DurationNs,
    _In_ uint32_t PhaseId
    )
{
    int32_t Status;

    if (!Session) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    PH_LOCK(Session);
    Status = PhRetire(Session, StartNs, DurationNs, PhaseId);
    PH_UNLOCK(Session);
    return Status;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetrySessionPollEpoch(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint32_t Epoch,
    _Out_ PPH_SCOPE_EPOCH_META Meta,
    _Out_writes_to_(Capacity, Meta->RecordCount) uint32_t *Counts,
    _In_ size_t Capacity
    )
{
    uint32_t Index;
    const uint32_t *Pair;

    if (!Session || !Meta || !Counts ||
        Capacity < Session->Index->NumberOfFunctions) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    PH_LOCK(Session);
    if (Epoch >= Session->Header.NumberOfEpochs) {
        PH_UNLOCK(Session);
        return PH_TELEMETRY_NO_EPOCH;
    }
    *Meta = Session->History[Epoch].Meta;
    Pair = Session->History[Epoch].Pairs;
    PH_UNLOCK(Session);
    memset(Counts, 0, Session->Index->NumberOfFunctions * sizeof(*Counts));
    for (Index = 0; Index < Meta->ActiveFunctions; Index++, Pair += 2) {
        Counts[*Pair] = Pair[1];
    }
    return PH_TELEMETRY_SUCCESS;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryGetEpochTopSpikes(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint32_t Epoch,
    _Out_writes_to_(Capacity, *Written) PPH_TELEMETRY_SPIKE Spikes,
    _In_ uint32_t Capacity,
    _Out_ uint32_t *Written
    )
{
    PH_RETIRED_EPOCH Snapshot;
    uint32_t Index;
    uint32_t Position;
    uint32_t Count = 0;
    double Delta;

    if (!Session || !Written || (Capacity && !Spikes)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *Written = 0;
    PH_LOCK(Session);
    if (Epoch >= Session->Header.NumberOfEpochs) {
        PH_UNLOCK(Session);
        return PH_TELEMETRY_NO_EPOCH;
    }
    Snapshot = Session->History[Epoch];
    PH_UNLOCK(Session);

    //
    // Rank sparse indices at the same precision as PhComputeEpoch.
    // Convert to public ordinals and floats only after selection.
    //
    for (Index = 0; Index < Snapshot.Meta.ActiveFunctions; Index++) {
        Delta = Snapshot.Deltas[Index];
        if (Delta <= 0) {
            continue;
        }
        Position = Count;
        while (Position &&
               Snapshot.Deltas[Spikes[Position - 1].Ordinal] < Delta) {
            if (Position < Capacity) {
                Spikes[Position].Ordinal = Spikes[Position - 1].Ordinal;
            }
            Position--;
        }
        if (Position < Capacity) {
            Spikes[Position].Ordinal = Index;
            Count += Count < Capacity;
        }
    }
    for (Position = 0; Position < Count; Position++) {
        Index = Spikes[Position].Ordinal;
        Spikes[Position].Ordinal = Snapshot.Pairs[2 * (size_t)Index];
        Spikes[Position].Delta = (float)Snapshot.Deltas[Index];
    }
    *Written = Count;
    return PH_TELEMETRY_SUCCESS;
}

int32_t
PhTelemetrySessionWriteScopeFile(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_z_ const char *Path,
    _In_ uint32_t Encoding
    )
{
    PH_SCOPE_HEADER Header;
    int32_t Status;

    if (!Session || !Path || Encoding > 1) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    PH_LOCK(Session);
    Header = Session->Header;
    Header.EpochEncoding = Encoding;
    Status = PhWriteRetired(Path, &Header, Session->Index, Session->History);
    PH_UNLOCK(Session);
    return Status;
}
