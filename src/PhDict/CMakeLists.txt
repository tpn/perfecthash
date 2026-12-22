# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

add_library(PhDict STATIC PhDict.c Lookup.c File.c PhDictInternal.h)
add_library(PerfectHash::PhDict ALIAS PhDict)
set_target_properties(PhDict PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(PhDict INTERFACE cxx_std_17)
target_link_libraries(PhDict PUBLIC PerfectHashOnlineCore)

if(UNIX AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    include(CheckSymbolExists)
    check_symbol_exists(mkostemp "stdlib.h" PH_DICT_HAVE_MKOSTEMP)
    if(PH_DICT_HAVE_MKOSTEMP)
        target_compile_definitions(PhDict PRIVATE PH_DICT_HAVE_MKOSTEMP)
    endif()
endif()
