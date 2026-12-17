# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

include(CMakeFindDependencyMacro)
find_dependency(PerfectHash CONFIG)
include("${CMAKE_CURRENT_LIST_DIR}/PhStringCheckSDK.cmake")
ph_string_check_sdk(_ph_string_sdk_ok)
if(NOT _ph_string_sdk_ok)
    set(PhString_FOUND FALSE)
    set(PhString_NOT_FOUND_MESSAGE
        "Enable C++ and use a PerfectHash SDK with fixed-size creation and CHM export.")
    return()
endif()
include("${CMAKE_CURRENT_LIST_DIR}/PhStringTargets.cmake")
