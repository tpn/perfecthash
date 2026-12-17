# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

include(CMakeFindDependencyMacro)
find_dependency(PerfectHash CONFIG)
include("${CMAKE_CURRENT_LIST_DIR}/PhStringTargets.cmake")
