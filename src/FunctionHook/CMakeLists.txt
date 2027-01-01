# Copyright (c) 2023 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

set(target FunctionHook)

if(WIN32)
    enable_language(ASM_MASM)
    # Keep the DLL's C compiler options (e.g. /TC and /Wall) out of ml64.
    add_library(FunctionHookAsm OBJECT "_penter_x64.asm")
    target_include_directories(FunctionHookAsm PRIVATE
        "${PERFECTHASH_ROOT_DIR}/include/PerfectHash")
    # Both assembler languages claim .asm when NASM is enabled later.
    set_source_files_properties(_penter_x64.asm PROPERTIES
        LANGUAGE ASM_MASM
        OBJECT_DEPENDS "${PERFECTHASH_MASM_INCLUDES}")
endif()

################################################################################
# Source groups
################################################################################

set(Sources
    "dllmain.c"
    "FunctionHook.c"
    "FunctionHook.def"
)
source_group("Source Files" FILES ${Sources})

set(ALL_FILES
    ${Sources}
)
if(WIN32)
    list(APPEND ALL_FILES "FunctionHook.rc")
endif()

add_library(${target} SHARED ${ALL_FILES})
if(WIN32)
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:FunctionHookAsm>)
endif()

################################################################################
# Target
################################################################################

perfecthash_apply_common_settings(${target})

################################################################################
# Compile definitions
################################################################################

################################################################################
# Compile and link options
################################################################################
