# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

include(CMakePushCheckState)
include(CheckCXXSourceCompiles)

# The SDK version predates the fixed-size creation flag. Check the
# header and the exported symbols instead of relying on its version.
function(ph_string_check_sdk result)
    if(NOT CMAKE_CXX_COMPILER_LOADED OR
       NOT TARGET PerfectHash::PerfectHashOnlineCore)
        set(${result} FALSE PARENT_SCOPE)
        return()
    endif()
    # An isolated try_compile cannot link to a source-tree alias.
    get_target_property(imported PerfectHash::PerfectHashOnlineCore IMPORTED)
    if(NOT imported)
        set(${result} FALSE PARENT_SCOPE)
        return()
    endif()
    get_property(multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(multi AND CMAKE_CONFIGURATION_TYPES)
        foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
            _ph_string_probe_sdk("${config}" ok)
            if(NOT ok)
                break()
            endif()
        endforeach()
    else()
        _ph_string_probe_sdk("${CMAKE_BUILD_TYPE}" ok)
    endif()
    set(${result} "${ok}" PARENT_SCOPE)
endfunction()

# An unavailable imported configuration is a fatal generation error
# inside try_compile, even when the caller made the package optional.
function(_ph_string_has_import core config result)
    set(${result} FALSE PARENT_SCOPE)
    string(TOUPPER "${config}" upper)
    if(upper STREQUAL "")
        set(upper NOCONFIG)
    endif()
    get_property(mapped TARGET "${core}" PROPERTY MAP_IMPORTED_CONFIG_${upper} SET)
    if(mapped)
        get_target_property(names "${core}" MAP_IMPORTED_CONFIG_${upper})
        if(names STREQUAL "")
            set(names "-")
        endif()
    else()
        get_property(available TARGET "${core}" PROPERTY IMPORTED_CONFIGURATIONS)
        set(names "${upper}" "-" ${available})
    endif()
    get_target_property(kind "${core}" TYPE)
    if(WIN32 AND kind STREQUAL "SHARED_LIBRARY")
        set(link IMPORTED_IMPLIB)
    else()
        set(link IMPORTED_LOCATION)
    endif()
    foreach(name IN LISTS names)
        set(suffix "")
        if(NOT name STREQUAL "" AND NOT name STREQUAL "-")
            string(TOUPPER "_${name}" suffix)
        endif()
        get_target_property(location "${core}" "${link}${suffix}")
        if(location)
            set(${result} TRUE PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

function(_ph_string_probe_sdk config result)
    # CMake before 3.29 needs the imported target itself in try_compile.
    get_target_property(core PerfectHash::PerfectHashOnlineCore ALIASED_TARGET)
    if(NOT core)
        set(core PerfectHash::PerfectHashOnlineCore)
    endif()
    _ph_string_has_import("${core}" "${config}" usable)
    if(NOT usable)
        set(${result} FALSE PARENT_SCOPE)
        return()
    endif()
    cmake_push_check_state(RESET)
    if(PhString_FIND_QUIETLY)
        set(CMAKE_REQUIRED_QUIET TRUE)
    endif()
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
    set(CMAKE_REQUIRED_LIBRARIES "${core}")
    unset(_PH_STRING_SDK_LINKS CACHE)
    unset(_PH_STRING_SDK_LINKS)
    check_cxx_source_compiles([=[
        #include <PerfectHash/PerfectHashOnlineJit.h>
        int main() {
            PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
            auto volatile Open = &PhOnlineJitOpen;
            auto volatile Close = &PhOnlineJitClose;
            auto volatile Limit = &PhOnlineJitSetMaxConcurrency;
            auto volatile Release = &PhOnlineJitReleaseTable;
            auto volatile Create = &PhOnlineJitCreateTable32Ex;
            auto volatile Get = &PhOnlineJitGetCudaTableDescriptor;
            auto volatile Data = &PhOnlineJitGetCudaTableData;
            auto volatile Free = &PhOnlineJitFreeCudaTableData;
            D.Flags = PH_ONLINE_JIT_CREATE_FLAG_NO_TABLE_RESIZE;
            return !(Open && Close && Limit && Release && Create &&
                     Get && Data && Free && D.Flags);
        }
    ]=] _PH_STRING_SDK_LINKS)
    cmake_pop_check_state()
    set(${result} "${_PH_STRING_SDK_LINKS}" PARENT_SCOPE)
    unset(_PH_STRING_SDK_LINKS CACHE)
endfunction()
