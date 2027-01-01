# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

if(POLICY CMP0174)
    cmake_policy(SET CMP0174 NEW)
endif()

# Keep project() numeric. The resource and package strings retain the RC.
function(perfecthash_normalize_version INPUT_VERSION OUT_VERSION)
    cmake_parse_arguments(PARSE_ARGV 2 PH "" "OUT_SEMVER;OUT_RELEASE_VERSION;OUT_IS_PRERELEASE" "")
    set(_version "")
    set(_semver "")
    set(_release "")
    set(_prerelease OFF)
    set(_number "(0|[1-9][0-9]*)")
    if("${INPUT_VERSION}" MATCHES "^v?([0-9.]+)(-?rc[.]?${_number})?$")
        set(_numeric "${CMAKE_MATCH_1}")
        set(_rc "${CMAKE_MATCH_3}")
        if(_numeric MATCHES "^${_number}[.]${_number}([.]${_number})?([.]${_number})?$")
            set(_version "${_numeric}")
            set(_semver "${_numeric}")
            set(_release "${_numeric}")
            if(NOT _rc STREQUAL "")
                string(APPEND _semver "-rc.${_rc}")
                string(APPEND _release "rc${_rc}")
                set(_prerelease ON)
            endif()
        endif()
    endif()
    set(${OUT_VERSION} "${_version}" PARENT_SCOPE)
    if(PH_OUT_SEMVER)
        set(${PH_OUT_SEMVER} "${_semver}" PARENT_SCOPE)
    endif()
    if(PH_OUT_RELEASE_VERSION)
        set(${PH_OUT_RELEASE_VERSION} "${_release}" PARENT_SCOPE)
    endif()
    if(PH_OUT_IS_PRERELEASE)
        set(${PH_OUT_IS_PRERELEASE} "${_prerelease}" PARENT_SCOPE)
    endif()
endfunction()

# Keep executable and checkout paths as quoted arguments. Expanding a list
# containing those paths can split on semicolons or join arguments at '['.
function(_perfecthash_version_git output)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env ${_ph_local_vars}
                "${GIT_EXECUTABLE}" -C "${PH_SOURCE_DIR}" --work-tree=. ${ARGN}
        RESULT_VARIABLE result
        OUTPUT_VARIABLE value
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(NOT result EQUAL 0)
        set(value "")
    endif()
    set(${output} "${value}" PARENT_SCOPE)
    set(${output}_result "${result}" PARENT_SCOPE)
endfunction()

function(perfecthash_resolve_version)
    set(one_value_args
        SOURCE_DIR
        FALLBACK_VERSION
        OVERRIDE
        OUT_VERSION
        OUT_SOURCE
        OUT_SEMVER
        OUT_RELEASE_VERSION
        OUT_IS_PRERELEASE
        OUT_GIT_TAG
        OUT_GIT_SHA
        OUT_GIT_DIRTY
    )
    cmake_parse_arguments(PARSE_ARGV 0 PH "" "${one_value_args}" "")

    if(NOT PH_SOURCE_DIR)
        set(PH_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if("${PH_FALLBACK_VERSION}" STREQUAL "")
        set(PH_FALLBACK_VERSION "0.0.0")
    endif()

    set(_ph_source "fallback")
    set(_ph_candidate "${PH_FALLBACK_VERSION}")
    set(_ph_git_tag "")
    set(_ph_git_sha "")
    set(_ph_git_dirty OFF)

    if(NOT "${PH_OVERRIDE}" STREQUAL "")
        set(_ph_candidate "${PH_OVERRIDE}")
        set(_ph_source "override")
    elseif(EXISTS "${PH_SOURCE_DIR}/.git")
        # Do not inherit a parent project's tags in a vendored source tree.
        find_package(Git QUIET)
        if(GIT_FOUND)
            # Git hooks can redirect even git -C to the calling repository.
            # Ask Git which variables belong to the calling repository.
            execute_process(
                COMMAND "${GIT_EXECUTABLE}" rev-parse --local-env-vars
                RESULT_VARIABLE _ph_env_result
                OUTPUT_VARIABLE _ph_local_vars
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            string(REPLACE "\n" ";" _ph_local_vars "${_ph_local_vars}")
            if(NOT _ph_env_result EQUAL 0 OR NOT "GIT_DIR" IN_LIST _ph_local_vars)
                message(WARNING
                    "git rev-parse --local-env-vars failed. Using the fallback version.")
            else()
                # Keep command-scope settings such as safe.directory.
                list(REMOVE_ITEM _ph_local_vars GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT)
                list(TRANSFORM _ph_local_vars PREPEND "--unset=")
                # Check the local directory or gitfile before Git has a chance
                # to walk up from an incomplete checkout to a tagged parent.
                _perfecthash_version_git(_ph_root rev-parse --resolve-git-dir .git)
                if(_ph_root_result EQUAL 0)
                    _perfecthash_version_git(_ph_git_sha rev-parse --short=12 HEAD)
                endif()
            endif()
        endif()
        if(_ph_git_sha)
            # Refresh stale stat information in memory only. Both staged and
            # unstaged edits count, but untracked build files do not.
            _perfecthash_version_git(_ph_status --no-optional-locks status
                --porcelain=v1 --untracked-files=no)
            if(NOT _ph_status_result EQUAL 0)
                message(WARNING "git status failed. Treating the checkout as dirty.")
                set(_ph_git_dirty ON)
            elseif(NOT _ph_status STREQUAL "")
                set(_ph_git_dirty ON)
            endif()

            # Match only release refs. An annotated tag can report its old
            # name after a rename, so retrying with --exclude can loop.
            _perfecthash_version_git(_tags tag --list "v[0-9]*.[0-9]*" "[0-9]*.[0-9]*")
            string(REPLACE "\n" ";" _tags "${_tags}")
            set(_matches)
            foreach(_tag IN LISTS _tags)
                perfecthash_normalize_version("${_tag}" _tag_version)
                if(_tag_version)
                    list(APPEND _matches "--match=${_tag}")
                endif()
            endforeach()

            if(_matches)
                # --long includes the distance and hash even at an exact tag.
                _perfecthash_version_git(_ph_describe describe --tags --long ${_matches})
                if(_ph_describe_result EQUAL 0 AND
                   _ph_describe MATCHES "^(.+)-([0-9]+)-g[0-9a-f]+$")
                    if("--match=${CMAKE_MATCH_1}" IN_LIST _matches)
                        set(_ph_candidate "${CMAKE_MATCH_1}")
                        set(_ph_git_tag "${CMAKE_MATCH_1}")
                        if(CMAKE_MATCH_2 EQUAL 0)
                            set(_ph_source "git-exact-tag")
                        else()
                            set(_ph_source "git-latest-tag")
                        endif()
                    endif()
                endif()
            endif()
        endif()
    endif()

    perfecthash_normalize_version("${_ph_candidate}" _ph_version
        OUT_SEMVER _ph_semver
        OUT_RELEASE_VERSION _ph_release
        OUT_IS_PRERELEASE _ph_prerelease)
    if(NOT _ph_version)
        if(_ph_source STREQUAL "override")
            message(FATAL_ERROR "Invalid PERFECTHASH_VERSION_OVERRIDE: '${PH_OVERRIDE}'.")
        endif()
        message(FATAL_ERROR "Invalid PERFECTHASH_FALLBACK_VERSION: '${PH_FALLBACK_VERSION}'.")
    endif()

    if(NOT _ph_source STREQUAL "git-exact-tag" AND _ph_git_sha)
        if(_ph_prerelease)
            string(APPEND _ph_semver ".dev+g${_ph_git_sha}")
        else()
            string(APPEND _ph_semver "-dev+g${_ph_git_sha}")
        endif()
        if(_ph_git_dirty)
            string(APPEND _ph_semver ".dirty")
        endif()
    elseif(_ph_git_dirty)
        string(APPEND _ph_semver "+dirty")
    endif()

    if(PH_OUT_VERSION)
        set(${PH_OUT_VERSION} "${_ph_version}" PARENT_SCOPE)
    endif()
    if(PH_OUT_SOURCE)
        set(${PH_OUT_SOURCE} "${_ph_source}" PARENT_SCOPE)
    endif()
    if(PH_OUT_SEMVER)
        set(${PH_OUT_SEMVER} "${_ph_semver}" PARENT_SCOPE)
    endif()
    if(PH_OUT_RELEASE_VERSION)
        set(${PH_OUT_RELEASE_VERSION} "${_ph_release}" PARENT_SCOPE)
    endif()
    if(PH_OUT_IS_PRERELEASE)
        set(${PH_OUT_IS_PRERELEASE} "${_ph_prerelease}" PARENT_SCOPE)
    endif()
    if(PH_OUT_GIT_TAG)
        set(${PH_OUT_GIT_TAG} "${_ph_git_tag}" PARENT_SCOPE)
    endif()
    if(PH_OUT_GIT_SHA)
        set(${PH_OUT_GIT_SHA} "${_ph_git_sha}" PARENT_SCOPE)
    endif()
    if(PH_OUT_GIT_DIRTY)
        set(${PH_OUT_GIT_DIRTY} "${_ph_git_dirty}" PARENT_SCOPE)
    endif()
endfunction()
