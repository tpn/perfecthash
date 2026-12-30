/*++

Copyright (c) 2018 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/


#ifndef CPH_INDEX_ONLY

//
// Compiled Lookup, Insert, Delete and InterlockedIncrement require a key
// from the original set. They use Index without a bounds branch. A miss
// can alias another key or access memory beyond the values array. Check
// membership externally before passing untrusted keys to these routines.
//

DECLARE_LOOKUP_ROUTINE()
{
    CPHINDEX Index;

    Index = INDEX_ROUTINE(Key);
    return TABLE_VALUES[Index];
}

DECLARE_INSERT_ROUTINE()
{
    CPHINDEX Index;
    CPHVALUE Previous;

    Index = INDEX_ROUTINE(Key);
    Previous = TABLE_VALUES[Index];
    TABLE_VALUES[Index] = Value;
    return Previous;
}

DECLARE_DELETE_ROUTINE()
{
    CPHINDEX Index;
    CPHVALUE Previous;

    Index = INDEX_ROUTINE(Key);
    Previous = TABLE_VALUES[Index];
    TABLE_VALUES[Index] = 0;
    return Previous;
}

#if defined(_WIN32) && CPH_VALUE_SIZE_IN_BYTES == 8
#define CPH_INTERLOCKED_INCREMENT(Index)                                           \
    ((CPHVALUE)_InterlockedIncrement64((volatile LONGLONG *)&TABLE_VALUES[Index]))
#elif defined(_WIN32)
#define CPH_INTERLOCKED_INCREMENT(Index)                                     \
    ((CPHVALUE)_InterlockedIncrement((volatile LONG *)&TABLE_VALUES[Index]))
#else
#define CPH_INTERLOCKED_INCREMENT(Index)          \
    __sync_add_and_fetch(&TABLE_VALUES[Index], 1)
#endif

DECLARE_INTERLOCKED_INCREMENT_ROUTINE()
{
    CPHINDEX Index;

    Index = INDEX_ROUTINE(Key);
    return CPH_INTERLOCKED_INCREMENT(Index);
}

#endif // CPH_INDEX_ONLY

#ifdef CPH_HAS_KEYS
DECLARE_INDEX_BSEARCH_ROUTINE()
{
#ifdef CPH_KEY_ORDER_UNVERIFIED
    CPHINDEX Index;

    //
    // Binary search requires sorted keys.  Use the assigned rank and check
    // the original key when the input order was preserved or unchecked.
    //

    Index = INDEX_ROUTINE(Key);
    if (Index < NUMBER_OF_KEYS && KEYS[Index] == Key) {
        return Index;
    }
#else
    CPHINDEX Low;
    CPHINDEX High;
    CPHINDEX Middle;
    CPHKEY Value;

    Low = 0;
    High = NUMBER_OF_KEYS;
    while (Low < High) {
        Middle = Low + ((High - Low) >> 1);
        Value = KEYS[Middle];
        if (Value == Key) {
            return Middle;
        } else if (Value < Key) {
            Low = Middle + 1;
        } else {
            High = Middle;
        }
    }
#endif

    return (CPHINDEX)-1;
}

#ifdef CPH_INLINE_ROUTINES
#define CPH_KEYED_FUNCTION(Name) CPH_KEYED_INLINE_ROUTINE(Name)
#define CPH_KEYED_LINKAGE FORCEINLINE
#else
#define CPH_KEYED_FUNCTION(Name) CPH_KEYED_ROUTINE(Name)
#define CPH_KEYED_LINKAGE CPHAPI
#endif

#define DECLARE_KEYED_ROUTINE(Type, Name) \
CPH_KEYED_LINKAGE                         \
Type                                      \
CPHCALLTYPE                               \
CPH_KEYED_FUNCTION(Name)(                 \
    _In_ CPHKEY Key                       \
    )

DECLARE_KEYED_ROUTINE(CPHINDEX, IndexBsearchBranchless)
{
#ifdef CPH_KEY_ORDER_UNVERIFIED
    return INDEX_BSEARCH_ROUTINE(Key);
#else
    CPHINDEX Base;
    CPHINDEX Half;
    CPHINDEX Length;

    Base = 0;
    Length = NUMBER_OF_KEYS;
    while (Length > 1) {
        Half = Length >> 1;
        Base += (KEYS[Base + Half] <= Key) ? Half : 0;
        Length -= Half;
    }

    return (KEYS[Base] == Key) ? Base : (CPHINDEX)-1;
#endif
}

DECLARE_KEYED_ROUTINE(CPHINDEX, IndexLinear)
{
    CPHINDEX Index;

    for (Index = 0; Index < NUMBER_OF_KEYS; Index++) {
        if (KEYS[Index] == Key) {
            return Index;
        }
    }

    return (CPHINDEX)-1;
}

#ifndef CPH_INDEX_ONLY

#ifdef _MSC_VER
//
// With /Wall, MSVC reports when it leaves the counter update out of line
// or would insert Spectre mitigations after the search bounds checks.
//
#pragma warning(push)
#pragma warning(disable: 4710 5045)
#endif

#if defined(_WIN32) && !defined(CPH_INLINE_ROUTINES)

#ifdef _M_X64
static PBYTE CounterRows;
static ULONG CounterStride;
static ULONG CounterCount;
#endif

CPHAPI
BOOLEAN
CPHCALLTYPE
CPH_KEYED_ROUTINE(ConfigureThreadCounters)(
    _In_opt_ PVOID Buffer,
    _In_ ULONG StrideInBytes,
    _In_ ULONG Count
    )
{
#ifdef _M_X64
    if (Buffer && (((uintptr_t)Buffer & 63) || (StrideInBytes & 63) ||
                   (StrideInBytes < 64 + sizeof(CPHVALUE) * NUMBER_OF_KEYS) ||
                   !Count || (Count & (Count - 1)))) {
        return FALSE;
    }

    CounterRows = (PBYTE)Buffer;
    CounterStride = StrideInBytes;
    CounterCount = Count;
    return TRUE;
#else
    (void)Buffer;
    (void)StrideInBytes;
    (void)Count;
    return FALSE;
#endif
}
#endif

#if defined(_WIN32) && defined(_M_X64) && !defined(CPH_INLINE_ROUTINES)

//
// A generated DLL has no CRT entry point. Claim a private row once using
// the thread's TEB, then use plain loads and stores for subsequent hits.
// Never reassign rows until the caller stops callbacks and detaches them.
//

#ifdef _MSC_VER
static __forceinline
#else
static inline
#endif
CPHVALUE
IncrementCounter(
    _In_ CPHINDEX Index
    )
{
    PBYTE Row;
    ULONG Slot;
    ULONG Probe;
    LONGLONG Thread;
    volatile LONGLONG *Owner;

    if (!CounterRows) {
        return ++TABLE_VALUES[Index];
    }

    Thread = (LONGLONG)__readgsqword(0x30);
    Slot = (ULONG)(Thread >> 12);
    for (Probe = 0; Probe < CounterCount; Probe++) {
        Slot &= CounterCount - 1;
        Row = CounterRows + (uintptr_t)Slot * CounterStride;
        Owner = (volatile LONGLONG *)Row;
        if (*Owner == Thread ||
            (!*Owner && !_InterlockedCompareExchange64(Owner, Thread, 0))) {
            return ++((CPHVALUE *)(Row + 64))[Index];
        }
        Slot++;
    }

    return CPH_INTERLOCKED_INCREMENT(Index);
}
#define CPH_INCREMENT(Index) IncrementCounter(Index)
#else
#define CPH_INCREMENT(Index) (++TABLE_VALUES[Index])
#endif

//
// The search routines return -1 on a miss. Never use that sentinel as
// an array subscript or let a padded hash index escape a private row.
//

#define DEFINE_COUNTER(Name, Search, Update) \
DECLARE_KEYED_ROUTINE(CPHVALUE, Name)        \
{                                            \
    CPHINDEX Index;                          \
                                             \
    Index = Search(Key);                     \
    if (Index >= NUMBER_OF_KEYS) {           \
        return 0;                            \
    }                                        \
                                             \
    return Update(Index);                    \
}

#define CPH_BRANCHLESS CPH_KEYED_FUNCTION(IndexBsearchBranchless)
#define CPH_LINEAR CPH_KEYED_FUNCTION(IndexLinear)

DEFINE_COUNTER(InterlockedIncrementBsearch,
               INDEX_BSEARCH_ROUTINE,
               CPH_INTERLOCKED_INCREMENT)
DEFINE_COUNTER(InterlockedIncrementBsearchBranchless,
               CPH_BRANCHLESS,
               CPH_INTERLOCKED_INCREMENT)
DEFINE_COUNTER(InterlockedIncrementLinear,
               CPH_LINEAR,
               CPH_INTERLOCKED_INCREMENT)

DEFINE_COUNTER(Increment, INDEX_ROUTINE, CPH_INCREMENT)
DEFINE_COUNTER(IncrementBsearch, INDEX_BSEARCH_ROUTINE, CPH_INCREMENT)
DEFINE_COUNTER(IncrementBsearchBranchless, CPH_BRANCHLESS, CPH_INCREMENT)
DEFINE_COUNTER(IncrementLinear, CPH_LINEAR, CPH_INCREMENT)

#undef CPH_LINEAR
#undef CPH_BRANCHLESS
#undef DEFINE_COUNTER
#undef CPH_INCREMENT

#ifdef _MSC_VER
#pragma warning(pop)
#endif
#endif // CPH_INDEX_ONLY

#undef DECLARE_KEYED_ROUTINE
#undef CPH_KEYED_LINKAGE
#undef CPH_KEYED_FUNCTION
#endif // CPH_HAS_KEYS

#undef CPH_INTERLOCKED_INCREMENT
