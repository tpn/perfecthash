# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

# In script mode check the commands emitted by Ninja, including options
# inherited through directory, source and interface properties.
if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    file(STRINGS "${build}/compile_commands.json" lines REGEX "\"command\":")
    set(count 0)
    foreach(line IN LISTS lines)
        if(NOT line MATCHES "/Fo(src|tests)[/\\\\].*[.](c|cc|cpp|cxx)[.]obj")
            if(line MATCHES "/analyze[: ]")
                message(FATAL_ERROR "Unexpected analysis of dependency or non-host source: ${line}")
            endif()
            continue()
        endif()
        if(NOT line MATCHES "/WX " OR NOT line MATCHES "/analyze:external- " OR
           NOT line MATCHES "/analyze:plugin EspXEngine[.]dll " OR
           NOT line MATCHES "/analyze:ruleset " OR
           NOT line MATCHES "PerfectHashSal[.]ruleset" OR
           NOT line MATCHES "/external:W0 " OR
           NOT line MATCHES "/external:env:INCLUDE " OR
           NOT line MATCHES "/external:env:EXTERNAL_INCLUDE " OR
           line MATCHES "anglebrackets|/FAcs|/GL " OR
           (sarif AND NOT line MATCHES "/analyze:log:format:sarif /analyze:log ") OR
           (NOT sarif AND NOT line MATCHES "/analyze:autolog- ") OR
           (mode STREQUAL "only" AND NOT line MATCHES "/analyze:only ") OR
           (mode STREQUAL "full" AND NOT line MATCHES "/analyze "))
            message(FATAL_ERROR "Incorrect analysis flags: ${line}")
        endif()
        math(EXPR count "${count} + 1")
    endforeach()
    if(count EQUAL 0)
        message(FATAL_ERROR "No MSVC analysis commands found")
    endif()
    foreach(item IN LISTS required)
        string(FIND "${lines}" "${item}" position)
        if(position EQUAL -1)
            message(FATAL_ERROR "Missing MSVC analysis input: ${item}")
        endif()
    endforeach()
    if(mode STREQUAL "only")
        # Validate the generated build graph as well as the compiler flags.
        execute_process(
            COMMAND "${CMAKE_COMMAND}" --build "${build}" -- -n
            OUTPUT_VARIABLE plan
            COMMAND_ERROR_IS_FATAL ANY)
        if(plan MATCHES "Linking [^\n]+")
            message(FATAL_ERROR "Unexpected link in analysis-only build: ${CMAKE_MATCH_0}")
        endif()
    endif()
    message(STATUS "Checked ${count} MSVC analysis commands")
    return()
endif()

option(PERFECTHASH_ENABLE_MSVC_ANALYZE
    "Enable MSVC SAL and PREfast static analysis (/analyze)." OFF)
set(PERFECTHASH_MSVC_ANALYZE_MODE "full" CACHE STRING
    "MSVC /analyze mode: 'full' (compile, analyze, and link) or 'only' (/analyze:only fast frontend+SAL pass).")
set_property(CACHE PERFECTHASH_MSVC_ANALYZE_MODE PROPERTY STRINGS full only)
option(PERFECTHASH_MSVC_ANALYZE_SARIF
    "Emit SARIF logs during MSVC /analyze into <binary-dir>/sarif." OFF)

# MSVC defaults to /EHsc. Keep that default except where freestanding
# sources or hook fixtures select their own /EH model. Supplying both
# emits D9025, including in an ordinary /Wall build without analysis.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND CMAKE_CXX_FLAGS MATCHES "(^| )/EHsc( |$)")
    string(REGEX REPLACE "(^| )/EHsc( |$)" " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    add_compile_options("$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:$<TARGET_PROPERTY:PH_CUSTOM_EH>>>>:/EHsc>")

    function(perfecthash_select_exception_model)
        foreach(target IN ITEMS PerfectHash PerfectHashOnline PerfectHashOnlineStatic
                PerfectHashOnlineCore PerfectHashOnlineCoreStatic
                PhTelemetryWinHookTarget PhTelemetryWinHookTargetEc)
            if(TARGET "${target}")
                set_property(TARGET "${target}" PROPERTY PH_CUSTOM_EH TRUE)
            endif()
        endforeach()
    endfunction()
    cmake_language(DEFER CALL perfecthash_select_exception_model)
endif()

# The freestanding libraries explicitly choose /ZI or /Zi. Apply the
# default /Zi only to the other targets to avoid D9025 in Debug.
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    foreach(lang IN ITEMS C CXX)
        set(var CMAKE_${lang}_FLAGS_DEBUG)
        if("${${var}}" MATCHES "(^| )/Zi( |$)")
            string(REGEX REPLACE "(^| )/Zi( |$)" " " ${var} "${${var}}")
            add_compile_options(
                "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:${lang}>,$<NOT:$<BOOL:$<TARGET_PROPERTY:PERFECTHASH_USES_NODEFAULTLIB>>>>:/Zi>")
        endif()
    endforeach()
endif()

if(NOT PERFECTHASH_ENABLE_MSVC_ANALYZE)
    return()
endif()

if(NOT CMAKE_C_COMPILER_ID STREQUAL "MSVC" OR
   NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    message(FATAL_ERROR "PERFECTHASH_ENABLE_MSVC_ANALYZE requires MSVC cl.exe for C and C++.")
endif()
if(PERFECTHASH_PGO_ACTIVE)
    message(FATAL_ERROR "MSVC analysis and profile-guided optimization require separate builds.")
endif()
if(NOT PERFECTHASH_MSVC_ANALYZE_MODE MATCHES "^(full|only)$")
    message(FATAL_ERROR "PERFECTHASH_MSVC_ANALYZE_MODE must be full or only.")
endif()
if(PERFECTHASH_MSVC_ANALYZE_MODE STREQUAL "only" AND
   NOT CMAKE_GENERATOR MATCHES "^Ninja")
    message(FATAL_ERROR "MSVC analysis-only builds require Ninja or Ninja Multi-Config.")
endif()

if(PERFECTHASH_MSVC_ANALYZE_MODE STREQUAL "only")
    # RawDog header generation must not inherit link dependencies from the
    # libraries that include those headers. In particular, FunctionHook.dll
    # cannot be linked when /analyze:only produces no objects.
    set(CMAKE_ADD_CUSTOM_COMMAND_DEPENDS_EXPLICIT_ONLY ON)
    set(PERFECTHASH_MSVC_ANALYZE_ONLY TRUE)
endif()

# The Windows LLVM package can replace the project CRT setting. Keep
# CUDA objects, static archives and test clients on the same runtime.
set(CMAKE_MSVC_RUNTIME_LIBRARY "${PERFECTHASH_MSVC_RUNTIME_LIBRARY}")

function(perfecthash_analyze_directory dir)
    get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
        get_target_property(kind "${target}" TYPE)
        if(kind MATCHES "^(UTILITY|INTERFACE_LIBRARY)$")
            continue()
        endif()

        # Preserve the normal target definitions, source options and generated
        # header dependencies. No assembly listings or whole-program codegen.
        get_property(options TARGET "${target}" PROPERTY COMPILE_OPTIONS)
        list(FILTER options EXCLUDE REGEX "^(/FAcs|SHELL:/Fa.*|/GL)$")
        set_property(TARGET "${target}" PROPERTY COMPILE_OPTIONS "${options}")
        set_property(TARGET "${target}" PROPERTY INTERPROCEDURAL_OPTIMIZATION OFF)

        # Public headers use <PerfectHash/...>. Only mark SDK, toolchain
        # and SYSTEM include directories as external.
        set(flags /WX /external:env:INCLUDE /external:env:EXTERNAL_INCLUDE
            /external:W0 /analyze:external-
            /analyze:plugin EspXEngine.dll
            /analyze:rulesetdirectory "${rules_dir}"
            /analyze:ruleset "${PERFECTHASH_ROOT_DIR}/cmake/PerfectHashSal.ruleset")
        if(PERFECTHASH_MSVC_ANALYZE_MODE STREQUAL "only")
            list(APPEND flags /analyze:only)
        else()
            list(APPEND flags /analyze)
        endif()
        if(PERFECTHASH_MSVC_ANALYZE_SARIF)
            # The same source may be compiled by multiple libraries in parallel.
            set(log_dir "${PROJECT_BINARY_DIR}/sarif/${target}")
            file(MAKE_DIRECTORY "${log_dir}")
            list(APPEND flags /analyze:log:format:sarif /analyze:log "${log_dir}\\")
        else()
            list(APPEND flags /analyze:autolog-)
        endif()
        target_compile_options("${target}" PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:${flags}>")
        list(APPEND objects "$<FILTER:$<TARGET_OBJECTS:${target}>,INCLUDE,[.](c|cc|cpp|cxx)[.]obj$>")
    endforeach()
    get_property(children DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
    foreach(child IN LISTS children)
        cmake_path(IS_PREFIX dir "${child}" NORMALIZE is_child)
        if(is_child)
            perfecthash_analyze_directory("${child}")
        endif()
    endforeach()
    set(objects "${objects}" PARENT_SCOPE)
endfunction()

function(perfecthash_enable_msvc_analysis)
    get_filename_component(tool_dir "${CMAKE_C_COMPILER}/../../../.." ABSOLUTE)
    set(rules_dir "${tool_dir}/CodeAnalysis/Rulesets")
    if(NOT EXISTS "${rules_dir}/CppCoreCheckRules.ruleset")
        message(FATAL_ERROR "Missing MSVC code analysis rulesets in ${rules_dir}.")
    endif()
    foreach(dep IN ITEMS gtest gtest_main gmock gmock_main benchmark benchmark_main)
        if(TARGET "${dep}")
            set_property(TARGET "${dep}" PROPERTY INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
                "$<TARGET_PROPERTY:${dep},INTERFACE_INCLUDE_DIRECTORIES>")
        endif()
    endforeach()

    set(objects)
    get_property(dirs DIRECTORY PROPERTY SUBDIRECTORIES)
    foreach(dir IN LISTS dirs)
        if(dir STREQUAL "${PERFECTHASH_ROOT_DIR}/src" OR
           dir STREQUAL "${PERFECTHASH_ROOT_DIR}/tests")
            perfecthash_analyze_directory("${dir}")
            if(PERFECTHASH_MSVC_ANALYZE_MODE STREQUAL "only")
                set_property(DIRECTORY "${dir}" PROPERTY EXCLUDE_FROM_ALL TRUE)
            endif()
        endif()
    endforeach()
    if(PERFECTHASH_MSVC_ANALYZE_MODE STREQUAL "only")
        # /analyze:only produces no .obj files. Request the compile edges
        # directly so Ninja never tries to run a linker or librarian.
        if(TARGET PerfectHashOnlineCoreStatic)
            set_property(TARGET PerfectHashOnlineCoreStatic PROPERTY EXCLUDE_FROM_ALL TRUE)
        endif()
        add_custom_target(perfecthash-msvc-analyze ALL DEPENDS ${objects})
    endif()
endfunction()

cmake_language(DEFER CALL perfecthash_enable_msvc_analysis)
