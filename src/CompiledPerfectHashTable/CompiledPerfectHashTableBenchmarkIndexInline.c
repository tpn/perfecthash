/*++

Copyright (c) 2024 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/


static ULONG CPHCALLTYPE CphBenchmarkIndexInlineBody(ULONG Seconds)
{
    volatile CPHKEY Key;
    volatile CPHINDEX Index;
    ULONG Count;
    ULONG Attempt = 1000;
    const ULONG Iterations = 1000;
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    LARGE_INTEGER Delta;
    ULONG Best = (ULONG)-1;

    Key = *KEYS;

    if (Seconds) {

        while (!CPH_READ_CTRL_C_PRESSED()) {

            CphQueryPerformanceCounter(&Start);

            for (Count = Iterations; Count != 0; Count--) {
                Index = INDEX_INLINE_ROUTINE(Key);
            }

            CphQueryPerformanceCounter(&End);

            Delta.QuadPart = End.QuadPart - Start.QuadPart;

            if (Delta.LowPart < Best) {
                Best = Delta.LowPart;
            }

        }

    } else {

        while (Attempt--) {

            CphQueryPerformanceCounter(&Start);

            for (Count = Iterations; Count != 0; Count--) {
                Index = INDEX_INLINE_ROUTINE(Key);
            }

            CphQueryPerformanceCounter(&End);

            Delta.QuadPart = End.QuadPart - Start.QuadPart;

            if (Delta.LowPart < Best) {
                Best = Delta.LowPart;
            }

        }

    }

    return Best;
}


DECLARE_BENCHMARK_INDEX_CPH_ROUTINE()
{
    return CphRunCycleBenchmark(CphBenchmarkIndexInlineBody, Seconds);
}
