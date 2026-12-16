# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)

# The SDK solver may use a different CUDA major from the consumer.
# Resolve that import at build time, before Python loads the staged DLL.
if(inspector)
    set(CMAKE_GET_RUNTIME_DEPENDENCIES_TOOL "${tool}")
    set(CMAKE_GET_RUNTIME_DEPENDENCIES_COMMAND "${inspector}")
endif()
file(GET_RUNTIME_DEPENDENCIES
    LIBRARIES "${solver}"
    RESOLVED_DEPENDENCIES_VAR dependencies
    DIRECTORIES "${toolkit}" $ENV{PATH}
    PRE_INCLUDE_REGEXES "^cudart64_[0-9]+[.]dll$"
    PRE_EXCLUDE_REGEXES ".*")
foreach(dll IN LISTS dependencies)
    get_filename_component(name "${dll}" NAME)
    string(TOLOWER "${name}" name)
    if(NOT name STREQUAL startup)
        execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${dll}" "${out}" COMMAND_ERROR_IS_FATAL ANY)
    endif()
endforeach()
