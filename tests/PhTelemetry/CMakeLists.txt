# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

if(NOT MSVC AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Werror=declaration-after-statement)
endif()

function(ph_add_pdata_test target)
    add_executable(${target} WinHookPdataTests.c
        ../../src/PhTelemetry/WinHookPdata.c)
    target_include_directories(${target} PRIVATE
        "${PERFECTHASH_ROOT_DIR}/src/PhTelemetry")
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES LABELS fast)
endfunction()
ph_add_pdata_test(PhTelemetryWinHookPdataTests)
if(TARGET PerfectHashHookAgentObjArm64Ec)
    ph_add_pdata_test(PhTelemetryWinHookPdataTestsEc)
    target_compile_options(PhTelemetryWinHookPdataTestsEc PRIVATE /arm64EC)
    target_link_options(PhTelemetryWinHookPdataTestsEc PRIVATE /MACHINE:ARM64EC)
endif()

add_executable(PhTelemetryWinDisasmTests WinDisasmTests.c)
target_link_libraries(PhTelemetryWinDisasmTests PRIVATE PerfectHash::PhTelemetry)
add_test(NAME PhTelemetryWinDisasmTests COMMAND PhTelemetryWinDisasmTests)
set_tests_properties(PhTelemetryWinDisasmTests PROPERTIES LABELS fast)

add_executable(PhTelemetryWinAgentPlanTests WinDisasmTests.c
    ../../src/PhTelemetry/WinDisasm64.c)
target_compile_definitions(PhTelemetryWinAgentPlanTests PRIVATE PH_WIN_HOOK_AGENT)
target_include_directories(PhTelemetryWinAgentPlanTests PRIVATE
    "${PERFECTHASH_ROOT_DIR}/include")
add_test(NAME PhTelemetryWinAgentPlanTests COMMAND PhTelemetryWinAgentPlanTests)
set_tests_properties(PhTelemetryWinAgentPlanTests PROPERTIES LABELS fast)

add_executable(PhTelemetryWinDisasmArm64Tests WinDisasmArm64Tests.c)
target_link_libraries(PhTelemetryWinDisasmArm64Tests PRIVATE PerfectHash::PhTelemetry)
add_executable(PhTelemetryWinAgentPlanArm64Tests WinDisasmArm64Tests.c
    ../../src/PhTelemetry/WinDisasmArm64.c)
target_compile_definitions(PhTelemetryWinAgentPlanArm64Tests PRIVATE PH_WIN_HOOK_AGENT)
target_include_directories(PhTelemetryWinAgentPlanArm64Tests PRIVATE
    "${PERFECTHASH_ROOT_DIR}/include")
foreach(test IN ITEMS PhTelemetryWinDisasmArm64Tests PhTelemetryWinAgentPlanArm64Tests)
    add_test(NAME ${test} COMMAND ${test})
    set_tests_properties(${test} PROPERTIES LABELS fast)
endforeach()

add_executable(PhTelemetryTests Test.c)
target_link_libraries(PhTelemetryTests PRIVATE PerfectHash::PhTelemetry Threads::Threads)
add_test(NAME PhTelemetryTests COMMAND PhTelemetryTests)
set_tests_properties(PhTelemetryTests PROPERTIES
    ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0" LABELS fast)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(PhTelemetryPerfTests PerfTests.c)
    target_link_libraries(PhTelemetryPerfTests PRIVATE PerfectHashTelemetry)
    add_test(NAME PhTelemetryPerfTests COMMAND PhTelemetryPerfTests)
    set_tests_properties(PhTelemetryPerfTests PROPERTIES
        ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")

    add_executable(PhTelemetryHookTests HookTests.c)
    target_compile_options(PhTelemetryHookTests PRIVATE -finstrument-functions)
    target_include_directories(PhTelemetryHookTests PRIVATE "${PERFECTHASH_ROOT_DIR}/include")
    target_link_libraries(PhTelemetryHookTests PRIVATE PerfectHashHookShim Threads::Threads)
    add_executable(PhTelemetryHookCheck HookCheck.c)
    target_link_libraries(PhTelemetryHookCheck PRIVATE PhTelemetry)
    set(scope_file "${CMAKE_CURRENT_BINARY_DIR}/hook.phscope")
    add_test(NAME PhTelemetryHookClean
        COMMAND "${CMAKE_COMMAND}" -E rm -f "${scope_file}")
    set_tests_properties(PhTelemetryHookClean PROPERTIES FIXTURES_SETUP clean_hook)
    add_test(NAME PhTelemetryHookTests COMMAND PhTelemetryHookTests)
    set_tests_properties(PhTelemetryHookTests PROPERTIES
        ENVIRONMENT "PERFECTHASH_SCOPE_OUT=${scope_file}"
        FIXTURES_REQUIRED clean_hook FIXTURES_SETUP hook)
    add_test(NAME PhTelemetryHookCheck COMMAND PhTelemetryHookCheck "${scope_file}")
    set_tests_properties(PhTelemetryHookCheck PROPERTIES FIXTURES_REQUIRED hook)
    add_test(NAME PhTelemetryHookWriteFailure COMMAND PhTelemetryHookTests)
    set_tests_properties(PhTelemetryHookWriteFailure PROPERTIES
        ENVIRONMENT "PERFECTHASH_SCOPE_OUT=${CMAKE_CURRENT_BINARY_DIR}/."
        PASS_REGULAR_EXPRESSION "PerfectHashHookShim failed to write")

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        if(CMAKE_C_FLAGS MATCHES "-fsanitize=([a-z,]+)")
            set(sanitizer "--sanitize=${CMAKE_MATCH_1}")
        endif()
        add_test(NAME PhTelemetryIcallTests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/IcallTest.py"
                "$<TARGET_FILE:PerfectHashIcallPgo>" ${sanitizer})
        set_tests_properties(PhTelemetryIcallTests PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

# Let the C++ driver find the shared core's runtime for Conda linkers
# and supply the vptr runtime for UBSan builds.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_C_FLAGS MATCHES "fsanitize=[^ ]*undefined")
    foreach(client IN ITEMS PhTelemetryTests PhTelemetryWinDisasmTests
                            PhTelemetryWinDisasmArm64Tests PhTelemetryPerfTests
                            PhTelemetryHookCheck)
        if(TARGET ${client})
            set_property(TARGET ${client} PROPERTY LINKER_LANGUAGE CXX)
        endif()
    endforeach()
endif()

if(TARGET PerfectHashHookAgent)
    add_executable(PhTelemetryWinReduceTests WinHookReduceTests.c
        ../../src/PhTelemetry/WinHookReduce.c)
    target_include_directories(PhTelemetryWinReduceTests PRIVATE
        "${PERFECTHASH_ROOT_DIR}/include" "${PERFECTHASH_ROOT_DIR}/src/PhTelemetry")
    add_test(NAME PhTelemetryWinReduceTests COMMAND PhTelemetryWinReduceTests)
    set_tests_properties(PhTelemetryWinReduceTests PROPERTIES SKIP_RETURN_CODE 77)

    if(PERFECTHASH_ARCH_ARM64)
        enable_language(ASM_MARMASM)
        add_library(PhTelemetryWinFixtureAsm OBJECT WinHookTarget_arm64.asm)
        set_source_files_properties(WinHookTarget_arm64.asm PROPERTIES LANGUAGE ASM_MARMASM)
    else()
        set_source_files_properties(../../src/PhTelemetry/WinHookReduce.c
            PROPERTIES COMPILE_OPTIONS /arch:AVX2)
        enable_language(ASM_MASM)
        add_library(PhTelemetryWinFixtureAsm OBJECT WinHookTarget_x64.asm)
        set_source_files_properties(WinHookTarget_x64.asm PROPERTIES LANGUAGE ASM_MASM)
    endif()
    add_executable(PhTelemetryWinHookTarget WinHookTarget.cpp
        $<TARGET_OBJECTS:PhTelemetryWinFixtureAsm>)
    if(TARGET PerfectHashHookAgentObjArm64Ec)
        add_executable(PhTelemetryWinHookTargetEc WinHookTarget.cpp)
        target_compile_options(PhTelemetryWinHookTargetEc PRIVATE /arm64EC)
        target_link_options(PhTelemetryWinHookTargetEc PRIVATE /MACHINE:ARM64EC)
        ph_add_ec_asm(PhTelemetryWinHookTargetEc WinHookTarget_arm64.asm)
    endif()

    find_package(Python3 3.12 COMPONENTS Interpreter QUIET)
    foreach(target IN ITEMS PhTelemetryWinHookTarget PhTelemetryWinHookTargetEc)
        if(NOT TARGET ${target})
            continue()
        endif()
        target_compile_options(${target} PRIVATE /EHsc- /Zi)
        target_link_options(${target} PRIVATE /DEBUG:FULL /INCREMENTAL:NO /OPT:NOICF)
        if(Python3_Interpreter_FOUND AND CMAKE_SIZEOF_VOID_P EQUAL 8)
            string(REPLACE "Target" "Smoke" test "${target}")
            add_test(NAME ${test}
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/WinHookSmoke.py"
                    "$<TARGET_FILE:${target}>"
                    "$<TARGET_FILE:PerfectHashTelemetry>"
                    "$<TARGET_FILE:PerfectHashHookAgent>")
            set_tests_properties(${test} PROPERTIES
                ENVIRONMENT "PYTHONPATH=${PERFECTHASH_ROOT_DIR}/python"
                SKIP_RETURN_CODE 77 TIMEOUT 60)
        endif()
    endforeach()
endif()
