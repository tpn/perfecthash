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
