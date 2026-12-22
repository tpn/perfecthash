/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    CtrlC.c

Abstract:

    Provide the solver's cancellation flag without a SIGINT handler.

--*/

#include <PerfectHash/stdafx.h>

volatile ULONG CtrlCPressed = 0;
