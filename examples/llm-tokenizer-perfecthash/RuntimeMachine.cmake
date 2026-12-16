# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Inspect PE headers without loading a target DLL on the build host.
function(runtime_matches dll arch result)
    set(${result} FALSE PARENT_SCOPE)
    if(NOT EXISTS "${dll}" OR IS_DIRECTORY "${dll}")
        return()
    endif()
    file(READ "${dll}" magic LIMIT 2 HEX)
    if(NOT magic STREQUAL "4d5a")
        return()
    endif()
    file(READ "${dll}" offset OFFSET 60 LIMIT 4 HEX)
    if(NOT offset MATCHES "^(..)(..)(..)(..)$")
        return()
    endif()
    math(EXPR pe "0x${CMAKE_MATCH_4}${CMAKE_MATCH_3}${CMAKE_MATCH_2}${CMAKE_MATCH_1}")
    file(SIZE "${dll}" size)
    if(pe GREATER_EQUAL size)
        return()
    endif()
    file(READ "${dll}" signature OFFSET ${pe} LIMIT 6 HEX)
    if((arch STREQUAL "x64" AND signature STREQUAL "504500006486") OR
       (arch STREQUAL "arm64" AND signature STREQUAL "5045000064aa"))
        set(${result} TRUE PARENT_SCOPE)
    endif()
endfunction()
