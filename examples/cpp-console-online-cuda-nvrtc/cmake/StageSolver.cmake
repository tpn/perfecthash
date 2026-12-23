# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

# Recheck the directory each build. The companion may appear, disappear
# or be replaced without any change to the solver or its import library.
list(FILTER solver EXCLUDE REGEX "^$")
include("${CMAKE_CURRENT_LIST_DIR}/PtxRuntime.cmake")
if(solver OR ptx_runtime)
    include("${CMAKE_CURRENT_LIST_DIR}/CheckDeviceDll.cmake")
endif()
# A replaced SDK can retain the old timestamp. Verify the selected DLL
# before changing the destination, even if CMake did not reconfigure.
foreach(core IN LISTS ptx_runtime)
    if(core STREQUAL "")
        continue()
    endif()
    ph_check_ptx_dll("${core}" valid reusable)
    if(NOT valid OR (require_reusable AND NOT reusable))
        message(FATAL_ERROR "Cannot verify the required PTX exports in ${core}. "
            "Check the SDK and DLL inspector, then reconfigure.")
    endif()
endforeach()
if(solver)
    ph_check_device_dll("${solver}" valid cudart)
    set(startup "cudart64_${major}.dll")
    if(major EQUAL 11)
        set(startup "cudart64_110.dll")
    endif()
    if(NOT valid)
        message(STATUS "Cannot verify the --cuda-pilot entry points in ${solver}. "
            "Check the SDK and make sure dumpbin or objdump works. "
            "Copy any extra CUDA runtime DLL beside the executable.")
    elseif(cudart AND NOT cudart STREQUAL startup)
        file(REAL_PATH "${solver}" resolved)
        set(companion "")
        # An explicit runtime from the parent takes precedence over an
        # automatically discovered companion, including a solver alias.
        foreach(source IN LISTS files)
            get_filename_component(name "${source}" NAME)
            string(TOLOWER "${name}" name)
            if(name STREQUAL cudart)
                set(companion "${source}")
                break()
            endif()
        endforeach()
        foreach(candidate IN ITEMS "${solver}" "${resolved}")
            if(companion)
                break()
            endif()
            get_filename_component(directory "${candidate}" DIRECTORY)
            if(EXISTS "${directory}/${cudart}" AND NOT IS_DIRECTORY "${directory}/${cudart}")
                set(companion "${directory}/${cudart}")
                break()
            endif()
        endforeach()
        if(companion)
            list(APPEND files "${companion}")
        else()
            message(STATUS "For --cuda-pilot, place ${cudart} beside the executable.")
        endif()
    endif()
endif()

# The SDK list can reference the verified DLL through a generator
# expression or a symlink. After expansion each destination must have
# exactly one source before the staging helper prepares its renames.
set(unique_files)
foreach(source IN LISTS files)
    if(source STREQUAL "")
        continue()
    endif()
    get_filename_component(name "${source}" NAME)
    string(TOLOWER "${name}" key)
    if(DEFINED _ph_source_${key})
        ph_same_runtime("${source}" "${_ph_source_${key}}" same)
        if(NOT same)
            message(FATAL_ERROR "Conflicting runtime sources for ${name}: "
                "${_ph_source_${key}} and ${source}")
        endif()
    else()
        set(_ph_source_${key} "${source}")
        list(APPEND unique_files "${source}")
    endif()
endforeach()
set(files "${unique_files}")
include("${stage}")
