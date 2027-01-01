# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

include("${CMAKE_CURRENT_LIST_DIR}/CheckDeviceDll.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/GameRuntime.cmake")

# The Windows linker reads the import library, not the DLL that will
# actually be staged. Check every API used by either core client.
function(require_core_exports dll)
    ph_check_exports("${dll}" valid
        PhOnlineJitGetHashAbiVersion
        PhOnlineJitOpen PhOnlineJitClose PhOnlineJitCreateTable64Ex
        PhOnlineJitIndex64 PhOnlineJitGetTableMetrics PhOnlineJitCompileTable
        PhOnlineJitReleaseTable PhDownsizeKeys128 PhOnlineJitCreateTable128Ex
        PhOnlineJitGetDownsizePlan128 PhOnlineJitFind128 PhOnlineJitFind128Batch)
    if(NOT valid)
        message(FATAL_ERROR "Cannot verify online core exports in ${dll}. "
            "Use a matching SDK and dumpbin or objdump.")
    endif()
    if(runtime_arch)
        game_machine_matches("${dll}" "${runtime_arch}" compatible)
        if(NOT compatible)
            message(FATAL_ERROR "Expected ${runtime_arch} core DLL in ${dll}")
        endif()
    endif()
endfunction()

function(require_device_exports dll)
    ph_check_exports("${dll}" valid
        PhOnlineJitCreateTableFromDeviceKeys64Ex
        PhOnlineJitCreateTableFromDeviceKeys128Ex
        PhOnlineJitGetCudaDeviceTable PhOnlineJitReleaseCudaTable)
    if(NOT valid)
        message(FATAL_ERROR "Cannot verify device-key exports in ${dll}. "
            "Use a matching CUDA SDK and dumpbin or objdump.")
    endif()
    if(runtime_arch)
        game_machine_matches("${dll}" "${runtime_arch}" compatible)
        if(NOT compatible)
            message(FATAL_ERROR "Expected ${runtime_arch} device DLL in ${dll}")
        endif()
    endif()
    if(runtime_name)
        foreach(dep IN LISTS ph_cudart_imports)
            if(NOT dep STREQUAL runtime_name)
                message(FATAL_ERROR "${dll} imports ${dep}, expected ${runtime_name}")
            endif()
        endforeach()
    endif()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE)
    require_device_exports("${DLL}")
endif()
