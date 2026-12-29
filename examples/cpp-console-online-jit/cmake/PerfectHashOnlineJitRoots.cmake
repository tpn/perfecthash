# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

# CMake package roots form an ordered list. The project root names one checkout or SDK.
set(_ph_sdk_roots "${PerfectHashOnlineJit_ROOT}")
list(FILTER _ph_sdk_roots EXCLUDE REGEX "^$")
if(NOT WIN32 OR NOT _ph_sdk_roots)
    file(TO_CMAKE_PATH "$ENV{PerfectHashOnlineJit_ROOT}" _ph_env_roots)
    list(APPEND _ph_sdk_roots ${_ph_env_roots})
    list(FILTER _ph_sdk_roots EXCLUDE REGEX "^$")
endif()
set(_ph_project_root "${PERFECTHASH_ROOT}")
if(NOT _ph_project_root)
    file(TO_CMAKE_PATH "$ENV{PERFECTHASH_ROOT}" _ph_project_root)
endif()
if(NOT _ph_sdk_roots AND _ph_project_root)
    set(_ph_sdk_roots "${_ph_project_root}")
endif()
list(REMOVE_DUPLICATES _ph_sdk_roots)
