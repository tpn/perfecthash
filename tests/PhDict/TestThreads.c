/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    TestThreads.c

Abstract:

    Verify that a multi-shard PhDict solve owns its worker even when
    the host defaults to detached threads. Share one immutable dictionary
    between portable readers and then between compiled readers.

--*/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <PerfectHash/PhDict.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>

#define KEY_COUNT 262144u

static uint32_t Keys[KEY_COUNT];
static unsigned Started;
static unsigned Joined;
static int FailJoin;
static pthread_t Worker;

extern __typeof__(pthread_create) RealCreate __asm__("__real_pthread_create");
extern __typeof__(pthread_create) TestCreate __asm__("__wrap_pthread_create");
extern __typeof__(pthread_join) RealJoin __asm__("__real_pthread_join");
extern __typeof__(pthread_join) TestJoin __asm__("__wrap_pthread_join");

int
TestCreate(
    _Out_ pthread_t *Thread,
    _In_opt_ const pthread_attr_t *Attributes,
    _In_ void *(*Start)(void *),
    _In_opt_ void *Argument
    )
{
    int State;
    int Status;

    if (!Attributes || pthread_attr_getdetachstate(Attributes, &State) ||
        State != PTHREAD_CREATE_JOINABLE) {
        return EINVAL;
    }
    Status = RealCreate(Thread, Attributes, Start, Argument);
    if (Status == 0) {
        Started++;
    }
    return Status;
}

int
TestJoin(
    _In_ pthread_t Thread,
    _Out_opt_ void **Value
    )
{
    Joined++;
    if (FailJoin) {
        Worker = Thread;
        return EINVAL;
    }
    return RealJoin(Thread, Value);
}

static
void *
ReadDictionary(
    _In_ void *Argument
    )
{
    PCPH_DICT Dict = (PCPH_DICT)Argument;
    uint32_t Queries[257];
    uint32_t Rows[257];
    uint32_t Base;
    uint32_t Lane;
    uint32_t Expected;

    for (Base = 0; Base < KEY_COUNT; Base += 257) {
        for (Lane = 0; Lane < 257; Lane++) {
            Queries[Lane] = Base + Lane + (Lane & 1u) * KEY_COUNT;
        }
        if (PhDictFindBatch32(Dict, Queries, 257, Rows)) {
            return Argument;
        }
        for (Lane = 0; Lane < 257; Lane++) {
            Expected = Queries[Lane] < KEY_COUNT ? Queries[Lane] : PH_DICT_MISS;
            if (Rows[Lane] != Expected ||
                PhDictFind32(Dict, Queries[Lane]) != Expected) {
                return Argument;
            }
        }
    }
    return NULL;
}

static
int
CheckReaders(
    _In_ PPH_DICT Dict
    )
{
    pthread_attr_t Attributes;
    pthread_t Reader;
    void *Result;
    void *Other;
    int Status;

    if (pthread_attr_init(&Attributes)) {
        return 1;
    }
    Status = pthread_attr_setdetachstate(&Attributes, PTHREAD_CREATE_JOINABLE);
    if (!Status) {
        Status = RealCreate(&Reader, &Attributes, ReadDictionary, Dict);
    }
    pthread_attr_destroy(&Attributes);
    if (Status) {
        return 1;
    }
    Result = ReadDictionary(Dict);
    return RealJoin(Reader, &Other) || Result || Other;
}

int
main(
    void
    )
{
    PH_DICT *Dict;
    uint32_t Index;
    int32_t Status;
#ifdef __GLIBC__
#if __GLIBC_PREREQ(2, 18)
    pthread_attr_t Attributes;

    if (pthread_attr_init(&Attributes) ||
        pthread_attr_setdetachstate(&Attributes, PTHREAD_CREATE_DETACHED) ||
        pthread_setattr_default_np(&Attributes) ||
        pthread_attr_destroy(&Attributes)) {
        return 1;
    }
#endif
#endif

    //
    // Two shards run on the caller and one additional worker.
    //

    if (setenv("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "2", 1)) {
        return 2;
    }
    for (Index = 0; Index < KEY_COUNT; Index++) {
        Keys[Index] = Index;
    }
    Status = PhDictBuild32(Keys, NULL, KEY_COUNT, PH_DICT_LAYOUT_SPLIT, &Dict);
    if (Status || Started != 1 || Joined != 1 ||
        PhDictFind32(Dict, KEY_COUNT - 1) != KEY_COUNT - 1) {
        return 3;
    }
    PhDictClose(Dict);

    //
    // Suppress the join so shutdown must use the worker acknowledgement.
    // Reap the worker here only after the solver has released its state.
    //

    FailJoin = 1;
    Status = PhDictBuild32(Keys, NULL, KEY_COUNT, PH_DICT_LAYOUT_SPLIT, &Dict);
    if (Started != 2 || Joined != 2 || RealJoin(Worker, NULL) ||
        Status != PH_DICT_BUILD_FAILED || Dict) {
        return 4;
    }

    FailJoin = 0;
    Status = PhDictBuild32(Keys, NULL, KEY_COUNT, PH_DICT_LAYOUT_BYTEPACKED,
                           &Dict);
    if (Status || CheckReaders(Dict)) {
        return 5;
    }
    Status = PhDictCompile(Dict);
    if ((Status && Status != PH_DICT_JIT_UNAVAILABLE) || CheckReaders(Dict)) {
        return 6;
    }
    PhDictClose(Dict);
    return 0;
}
