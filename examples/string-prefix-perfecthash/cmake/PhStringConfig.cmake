# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

if(TARGET PhString::PhString)
    return()
endif()

include(CMakeFindDependencyMacro)
find_dependency(PerfectHash CONFIG)
include("${CMAKE_CURRENT_LIST_DIR}/PhStringCheckSDK.cmake")
ph_string_check_sdk(_ph_string_sdk_ok)
if(NOT _ph_string_sdk_ok)
    set(PhString_FOUND FALSE)
    set(PhString_NOT_FOUND_MESSAGE
        "Enable C++ and use an installed PerfectHash SDK with fixed-size creation and CHM export.")
    return()
endif()
include("${CMAKE_CURRENT_LIST_DIR}/PhStringTargets.cmake")

# A Debug consumer cannot safely link a Release MSVC static archive.
# Keep CMake from silently falling back across runtime configurations.
function(_ph_string_map_archives)
    set(configs DEBUG RELEASE RELWITHDEBINFO MINSIZEREL NOCONFIG
        ${CMAKE_CONFIGURATION_TYPES} ${CMAKE_BUILD_TYPE})
    foreach(config IN LISTS configs)
        string(TOUPPER "${config}" name)
        # Respect an explicit mapping supplied by the consumer.
        get_property(mapped TARGET PhString::PhString
            PROPERTY MAP_IMPORTED_CONFIG_${name} SET)
        if(mapped)
            continue()
        endif()
        # Debug and custom configurations require an exact match.
        set(archives "${name}")
        if(name MATCHES "^(RELEASE|MINSIZEREL|RELWITHDEBINFO|NOCONFIG)$")
            list(APPEND archives RELEASE RELWITHDEBINFO MINSIZEREL NOCONFIG)
        endif()
        set_property(TARGET PhString::PhString
            PROPERTY MAP_IMPORTED_CONFIG_${name} "${archives}")
    endforeach()
endfunction()

if(MSVC)
    _ph_string_map_archives()
endif()
