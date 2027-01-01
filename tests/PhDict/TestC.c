/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    TestC.c

Abstract:

    Exercise the standalone C ABI, input ownership and error paths.

--*/

#if defined(PH_SDK_EXPECT_RELEASE) && defined(_DEBUG)
#error The installed SDK propagated _DEBUG to a Release client.
#endif

#include <PerfectHash/PhDict.h>

static
int
TestLayout(
    _In_ uint32_t Layout
    )
{
    uint32_t Keys[] = { 17, 0, UINT32_MAX };
    uint32_t Queries[] = { 0, 17, 1, UINT32_MAX };
    uint32_t Rows[4];
    uint64_t Duplicate[] = { 7, 5, 7 };
    uint32_t Invalid[] = { 10, UINT32_MAX, 20 };
    PH_DICT *Dict;
    PH_DICT *Bad = NULL;
    int Result;

    PhDictClose(NULL);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    if (PhDictBuild32(NULL, NULL, 3, Layout, &Bad) == 0 || Bad) {
        return 1;
    }
    if (PhDictBuild32(Keys, NULL, 0, Layout, &Bad) == 0 || Bad ||
        PhDictBuild32(Keys, NULL, SIZE_MAX, Layout, &Bad) == 0 || Bad ||
        PhDictBuild32(Keys, Invalid, 3, Layout, &Bad) == 0 || Bad ||
        PhDictBuild32(Keys, NULL, 3, UINT32_MAX, &Bad) == 0 || Bad ||
        PhDictBuild64(Duplicate, NULL, 3, Layout, &Bad) == 0 || Bad) {
        return 1;
    }
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    if (PhDictOpenBuffer(NULL, 4096, &Bad) == 0 || Bad) {
        return 1;
    }
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    if (PhDictFind64(NULL, 0) != UINT32_MAX) {
        return 1;
    }

    if (PhDictBuild32(Keys, NULL, 3, Layout, &Dict) != 0) {
        return 1;
    }
    Keys[0] = 2;
    Result = (PhDictFind32(Dict, 17) != 0 ||
              PhDictFind32(Dict, 2) != UINT32_MAX ||
              PhDictFind64(Dict, 17) != UINT32_MAX ||
              PhDictFindBatch64(Dict, Duplicate, 3, Rows) == 0 ||
              PhDictFindBatch32(Dict, NULL, 0, NULL) != 0 ||
              PhDictFindBatch32(Dict, NULL, 4, Rows) == 0 ||
              PhDictFindBatch32(Dict, Queries, 4, NULL) == 0 ||
              PhDictFindBatch32(Dict, Queries, 4, Rows) != 0 ||
              Rows[0] != 1 || Rows[1] != 0 || Rows[2] != UINT32_MAX ||
              Rows[3] != 2);
    PhDictClose(Dict);
    return Result;
}

int
TestPhDictC(
    void
    )
{
    return TestLayout(PH_DICT_LAYOUT_SPLIT) ||
           TestLayout(PH_DICT_LAYOUT_BYTEPACKED);
}

#ifdef PH_DICT_STANDALONE
int
main(
    void
    )
{
    return TestPhDictC();
}
#endif
