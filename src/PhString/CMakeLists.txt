# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Keep the C++ runtime and exception handling in a companion archive.
add_library(PhString STATIC PhString.cpp)
add_library(PerfectHash::PhString ALIAS PhString)
add_library(PhString::PhString ALIAS PhString)
set_target_properties(PhString PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(PhString PUBLIC cxx_std_17)
target_link_libraries(PhString PUBLIC PerfectHashOnlineCore)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(PhString PRIVATE Threads::Threads)
endif()
