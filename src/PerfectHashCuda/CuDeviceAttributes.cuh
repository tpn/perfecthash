/*++

Copyright (c) 2023 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/


GLOBAL
VOID
PrintCuDeviceAttributes(
    _In_ PCU_DEVICE_ATTRIBUTES Attributes
    )
{
    //
    // Print the entirety of the CU_DEVICE_ATTRIBUTES struct in the format
    // <name>:<value> for each field.
    //

#define EXPAND_AS_CU_DEVICE_ATTRIBUTE_PRINT(Name) \
    printf(#Name ": %u\n", Attributes->Name);

    CU_DEVICE_ATTRIBUTE_TABLE_ENTRY(EXPAND_AS_CU_DEVICE_ATTRIBUTE_PRINT)
}

