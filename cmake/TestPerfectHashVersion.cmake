# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
include("${CMAKE_CURRENT_LIST_DIR}/PerfectHashVersion.cmake")

if(DEFINED INVALID_OVERRIDE)
    perfecthash_resolve_version(OVERRIDE "${INVALID_OVERRIDE}")
    return()
endif()

function(check_version input numeric release semver prerelease source)
    perfecthash_resolve_version(
        SOURCE_DIR "${repo}" FALLBACK_VERSION 1.0.0 OVERRIDE "${input}"
        OUT_VERSION actual_numeric OUT_RELEASE_VERSION actual_release
        OUT_SEMVER actual_semver OUT_IS_PRERELEASE actual_prerelease
        OUT_SOURCE actual_source)
    foreach(field IN ITEMS numeric release semver prerelease source)
        if(NOT actual_${field} STREQUAL "${${field}}")
            message(FATAL_ERROR
                "'${input}' ${field}: expected '${${field}}', got '${actual_${field}}'")
        endif()
    endforeach()
endfunction()

string(RANDOM suffix)
set(root "${CMAKE_CURRENT_BINARY_DIR}/version-test-${suffix}")
set(repo "${root}/sdk")
file(MAKE_DIRECTORY "${repo}")
check_version("" 1.0.0 1.0.0 1.0.0 OFF fallback)
check_version(1.0.0rc0 1.0.0 1.0.0rc0 1.0.0-rc.0 ON override)
check_version(v1.0.0rc12 1.0.0 1.0.0rc12 1.0.0-rc.12 ON override)
check_version(1.0.0-rc.0 1.0.0 1.0.0rc0 1.0.0-rc.0 ON override)
check_version(1.0.0 1.0.0 1.0.0 1.0.0 OFF override)
check_version(v1.2 1.2 1.2 1.2 OFF override)
check_version(1.2.3.4-rc5 1.2.3.4 1.2.3.4rc5 1.2.3.4-rc.5 ON override)

foreach(invalid IN ITEMS 0 OFF 1 01.0 1.02 1.0.00 1.2.3.04 1.2.3.4.5
                         1.0rc 1.0rc01 1.0-rc. 1.0-beta.0 v1..0)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" "-DINVALID_OVERRIDE=${invalid}" -P "${CMAKE_CURRENT_LIST_FILE}"
        RESULT_VARIABLE result ERROR_VARIABLE error)
    if(result EQUAL 0 OR NOT error MATCHES "Invalid PERFECTHASH_VERSION_OVERRIDE")
        message(FATAL_ERROR "Expected override rejection for '${invalid}': ${error}")
    endif()
endforeach()

find_package(Git QUIET)
if(Git_FOUND)
    # Hooks can redirect even git -C to the caller's repository.
    foreach(var IN ITEMS GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_INDEX_FILE
                         GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
                         GIT_CONFIG_COUNT GIT_CONFIG_PARAMETERS
                         GIT_IMPLICIT_WORK_TREE GIT_TEST_ASSUME_DIFFERENT_OWNER)
        unset(ENV{${var}})
    endforeach()
    function(run_git)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" -C "${repo}"
                    -c user.name=Test -c user.email=test@example.invalid
                    -c core.hooksPath=hooks-disabled -c commit.gpgsign=false -c tag.gpgsign=false
                    ${ARGN}
            COMMAND_ERROR_IS_FATAL ANY OUTPUT_QUIET)
    endfunction()
    run_git(init -q)
    file(WRITE "${repo}/sdk.txt" "sdk")
    run_git(add sdk.txt)
    run_git(commit -m release)
    run_git(tag v1.0.0rc0)
    check_version("" 1.0.0 1.0.0rc0 1.0.0-rc.0 ON git-exact-tag)
    run_git(commit --allow-empty -m development)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${repo}" rev-parse --short=12 HEAD
        OUTPUT_VARIABLE sha OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    check_version("" 1.0.0 1.0.0rc0 "1.0.0-rc.0.dev+g${sha}" ON git-latest-tag)
    run_git(tag -a 2026.12-snapshot -m snapshot)
    run_git(tag 2026.12-next 2026.12-snapshot)
    run_git(tag -d 2026.12-snapshot)
    check_version("" 1.0.0 1.0.0rc0 "1.0.0-rc.0.dev+g${sha}" ON git-latest-tag)
    run_git(tag v1.0.0)
    check_version("" 1.0.0 1.0.0 1.0.0 OFF git-exact-tag)

    # Simulate a hook in a different checkout with its own tag and dirty index.
    function(init_parent repo)
        file(MAKE_DIRECTORY "${repo}")
        run_git(init -q)
        run_git(commit --allow-empty -m parent)
        run_git(tag v9.8.7)
        file(WRITE "${repo}/staged" "parent")
        run_git(add staged)
    endfunction()
    set(parent "${root}/parent")
    init_parent("${parent}")

    set(ENV{GIT_DIR} "${parent}/.git")
    set(ENV{GIT_WORK_TREE} "${parent}")
    set(ENV{GIT_INDEX_FILE} "${parent}/.git/index")
    set(ENV{GIT_COMMON_DIR} "${parent}/.git")
    set(ENV{GIT_OBJECT_DIRECTORY} "${parent}/.git/objects")
    set(ENV{GIT_IMPLICIT_WORK_TREE} 0)
    # CI can pass an explicit trust setting alongside the parent's work tree.
    set(ENV{GIT_TEST_ASSUME_DIFFERENT_OWNER} 1)
    set(ENV{GIT_CONFIG_COUNT} 2)
    set(ENV{GIT_CONFIG_KEY_0} core.worktree)
    set(ENV{GIT_CONFIG_VALUE_0} "${parent}")
    set(ENV{GIT_CONFIG_KEY_1} safe.directory)
    set(ENV{GIT_CONFIG_VALUE_1} "${repo}")
    perfecthash_resolve_version(SOURCE_DIR "${repo}"
        OUT_GIT_TAG tag OUT_GIT_SHA head OUT_GIT_DIRTY dirty)
    if(NOT tag STREQUAL "v1.0.0" OR NOT head STREQUAL sha OR dirty)
        message(FATAL_ERROR
            "Expected clean SDK v1.0.0 at ${sha}, got ${tag} at ${head}, dirty=${dirty}")
    endif()
    file(APPEND "${repo}/sdk.txt" " modified")
    check_version("" 1.0.0 1.0.0 1.0.0+dirty OFF git-exact-tag)
    if(NOT "$ENV{GIT_DIR}" STREQUAL "${parent}/.git" OR
       NOT "$ENV{GIT_CONFIG_COUNT}" STREQUAL "2")
        message(FATAL_ERROR "Version discovery changed the caller's Git environment")
    endif()
endif()
file(REMOVE_RECURSE "${root}")
