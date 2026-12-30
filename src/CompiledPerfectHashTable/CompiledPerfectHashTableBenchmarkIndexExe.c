/*++

Copyright (c) 2018 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/


CPH_MAIN()
{
    ULONG Cycles;
    ULONG Seconds = 0;

    Cycles = BENCHMARK_INDEX_CPH_ROUTINE(Seconds);

    CPH_EXIT(Cycles);
}

