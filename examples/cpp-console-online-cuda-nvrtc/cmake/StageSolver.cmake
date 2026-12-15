# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

# Recheck the directory each build. The companion may appear, disappear
# or be replaced without any change to the solver or its import library.
list(FILTER solver EXCLUDE REGEX "^$")
if(solver)
    include("${CMAKE_CURRENT_LIST_DIR}/CheckDeviceDll.cmake")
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
        get_filename_component(directory "${solver}" DIRECTORY)
        if(EXISTS "${directory}/${cudart}" AND NOT IS_DIRECTORY "${directory}/${cudart}")
            list(APPEND files "${directory}/${cudart}")
        else()
            message(STATUS "For --cuda-pilot, place ${cudart} beside the executable.")
        endif()
    endif()
endif()

include("${stage}")
