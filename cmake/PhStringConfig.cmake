# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

if(NOT CMAKE_CXX_COMPILER_LOADED)
    set(PhString_FOUND FALSE)
    set(PhString_NOT_FOUND_MESSAGE "Enable C++ to link the PhString archive.")
    return()
endif()

if(TARGET PhString::PhString)
    return()
endif()

include(CMakeFindDependencyMacro)
find_dependency(PerfectHash CONFIG)
if(NOT TARGET PhString::PhString)
    set(PhString_FOUND FALSE)
    set(PhString_NOT_FOUND_MESSAGE "Install a PerfectHash SDK with PhString.")
endif()
