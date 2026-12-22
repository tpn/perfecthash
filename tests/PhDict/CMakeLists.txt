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
add_test(NAME perfecthash.phdict COMMAND perfecthash_phdict_tests)
