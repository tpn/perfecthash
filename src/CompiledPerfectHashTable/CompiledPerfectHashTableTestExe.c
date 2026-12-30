/*++

Copyright (c) 2018 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/


CPH_MAIN()
{
    ULONG NumberOfErrors;
    BOOLEAN DebugBreakOnFailure = 0;

    NumberOfErrors = TEST_CPH_ROUTINE(DebugBreakOnFailure);

    CPH_EXIT(NumberOfErrors);
}

