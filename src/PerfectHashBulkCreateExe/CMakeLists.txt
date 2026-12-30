# Copyright (c) 2023 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

set(target PerfectHashBulkCreateExe)

################################################################################
# Source groups
################################################################################
set(Header_Files
    "stdafx.h"
    "targetver.h"
)
source_group("Header Files" FILES ${Header_Files})

set(Source_Files
    "PerfectHashBulkCreateExe.c"
    #"stdafx.c"
)
source_group("Source Files" FILES ${Source_Files})

set(Resource_Files
    "PerfectHashBulkCreateExe.rc"
)
source_group("Resource Files" FILES ${Resource_Files})

set(ALL_FILES
    ${Header_Files}
    ${Source_Files}
)

if(WIN32)
    list(
        APPEND ALL_FILES
        ${Resource_Files}
    )
endif()

add_executable(${target} ${ALL_FILES})

if(NOT MSVC)
    set_target_properties(
        ${target}
        PROPERTIES
        LINKER_LANGUAGE CXX
    )
endif()

################################################################################
# Target
################################################################################

perfecthash_apply_common_settings(${target})

################################################################################
# Output executable name
################################################################################
set_target_properties(${target} PROPERTIES
    OUTPUT_NAME "PerfectHashBulkCreate"
)
################################################################################
# Compile definitions
################################################################################

################################################################################
# Compile and link options
################################################################################
################################################################################
# Dependencies
################################################################################
add_dependencies(${target}
    PerfectHash
)

target_link_libraries(${target} PRIVATE PerfectHash ${CMAKE_DL_LIBS})

#  vim:set ts=8 sw=4 sts=4 tw=80 expandtab syntax=cmake                        :
