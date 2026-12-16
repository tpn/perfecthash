# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
string(REGEX MATCH "^[0-9]+" solver_major "${solver_version}")
if(NOT CUDAToolkit_VERSION_MAJOR EQUAL solver_major OR
   CUDAToolkit_VERSION VERSION_LESS solver_version)
    message(FATAL_ERROR
        "PerfectHashCuda requires CUDA ${solver_version} or a "
        "newer minor version of the same CUDA major.")
endif()
