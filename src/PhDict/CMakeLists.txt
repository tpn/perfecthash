# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

add_library(PhDict STATIC PhDict.c Lookup.c File.c PhDictInternal.h)
add_library(PerfectHash::PhDict ALIAS PhDict)
set_target_properties(PhDict PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(PhDict PRIVATE c_std_11 INTERFACE cxx_std_17)
target_link_libraries(PhDict PUBLIC PerfectHashOnlineCore)
