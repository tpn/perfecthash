# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# The host builders and lookup views have no CUDA dependency.
add_library(PerfectHashAlgebraic STATIC
    Algebraic.c
    AlgebraicRot31.h
    AlgebraicTwoEq64.h
    "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashAlgebraic.h"
)
target_include_directories(PerfectHashAlgebraic PUBLIC
    "$<BUILD_INTERFACE:${PERFECTHASH_ROOT_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
set_target_properties(PerfectHashAlgebraic PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
    C_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON
)
if(NOT PERFECTHASH_IS_TOP_LEVEL_PROJECT AND NOT PERFECTHASH_ENABLE_INSTALL)
    set_target_properties(PerfectHashAlgebraic PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()
if(NOT MSVC)
    target_compile_options(PerfectHashAlgebraic PRIVATE
        -Wall -Wextra -Werror=declaration-after-statement)
    target_link_libraries(PerfectHashAlgebraic PUBLIC m)
endif()
