/*++

Copyright (c) 2018 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/


volatile ULONG CtrlCPressed = 0;

void
CphQueryPerformanceCounter(
    _Out_ PLARGE_INTEGER Count
    )
{
    Count->QuadPart = __rdtsc();
}

