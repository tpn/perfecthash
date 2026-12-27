# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

# Printable bytes let CMake write a binary fixture without embedded NULs.
# Generate 256 sorted little-endian RVAs from AAxx through PPxx.
set(dir "${CMAKE_CURRENT_BINARY_DIR}/replay")
file(MAKE_DIRECTORY "${dir}")
set(keys "")
foreach(high RANGE 65 80)
    foreach(low RANGE 65 80)
        string(ASCII ${low} ${high} pair)
        string(APPEND keys "${pair}xx")
    endforeach()
endforeach()
file(WRITE "${dir}/image.keys" "${keys}")

function(replay records expected pattern)
    file(WRITE "${dir}/trace.bin" "${records}")
    execute_process(COMMAND "${PROGRAM}" --trace "${dir}" --repeats 1 ${ARGN}
                    RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(NOT result STREQUAL expected OR NOT "${out}${err}" MATCHES "${pattern}")
        message(FATAL_ERROR "replay returned ${result} with ${out}${err}")
    endif()
endfunction()

# Each four-byte RVA is followed by a two-byte window ID.
set(trace AAxx12PAxx34PPxx56AAxx78)
set(row ",256,replay,batch,scalar-unrolled,1024,4,4,1024,1")
replay("${trace}" 0 "${row},4,")
replay("${trace}" 0 "${row},3," --events 3)
replay("${trace}A" 1 "malformed")
replay("${trace}ZZxx90" 1 "nonmember")
