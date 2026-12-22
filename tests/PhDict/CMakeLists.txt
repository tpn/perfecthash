# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

add_executable(perfecthash_phdict_tests Test.cpp TestC.c)
target_compile_features(perfecthash_phdict_tests PRIVATE cxx_std_17)
target_link_libraries(perfecthash_phdict_tests PRIVATE
    PerfectHash::PhDict PerfectHash::PerfectHashOnlineCore)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    target_compile_options(perfecthash_phdict_tests PRIVATE
        $<$<COMPILE_LANGUAGE:C>:-Werror=declaration-after-statement>)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(perfecthash_phdict_tests PRIVATE PH_DICT_TEST_RETRY)
    target_link_options(perfecthash_phdict_tests PRIVATE
        "LINKER:--wrap=PhOnlineJitIndex64Batch" "LINKER:--wrap=PhOnlineJitOpen"
        "LINKER:--wrap=lstat" "LINKER:--wrap=write")
endif()
add_test(NAME perfecthash.phdict COMMAND perfecthash_phdict_tests)
set_tests_properties(perfecthash.phdict PROPERTIES
    ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
    # Bind the SDK archive to the static core so --wrap sees worker calls.
    add_executable(perfecthash_phdict_threads TestThreads.c)
    add_dependencies(perfecthash_phdict_threads PhDict)
    target_link_libraries(perfecthash_phdict_threads PRIVATE
        "$<TARGET_FILE:PhDict>" PerfectHashOnlineCoreStatic)
    target_link_options(perfecthash_phdict_threads PRIVATE
        "LINKER:--wrap=pthread_create" "LINKER:--wrap=pthread_join")
    add_test(NAME perfecthash.phdict.threads COMMAND perfecthash_phdict_threads)
    set_tests_properties(perfecthash.phdict.threads PROPERTIES
        ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
endif()
