# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

include("${CMAKE_CURRENT_LIST_DIR}/CheckDeviceDll.cmake")
if(NOT CMAKE_OBJDUMP)
    find_program(game_objdump NAMES llvm-objdump objdump)
    set(CMAKE_OBJDUMP "${game_objdump}")
endif()

function(require_device_exports dll)
    ph_check_exports("${dll}" valid
        PhOnlineJitCreateTableFromDeviceKeys64Ex
        PhOnlineJitCreateTableFromDeviceKeys128Ex
        PhOnlineJitGetCudaDeviceTable PhOnlineJitReleaseCudaTable)
    if(NOT valid)
        message(FATAL_ERROR "Cannot verify device-key exports in ${dll}. "
            "Use a matching CUDA SDK and dumpbin or objdump.")
    endif()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE)
    require_device_exports("${DLL}")
endif()
