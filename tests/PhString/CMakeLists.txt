# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

function(ph_string_add_test target name)
    add_executable(${target} Test.cpp TestC.c)
    target_compile_features(${target} PRIVATE cxx_std_17)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:C>:-Werror=declaration-after-statement>)
    endif()
    add_test(NAME ${name} COMMAND ${target})
endfunction()

ph_string_add_test(string-tests perfecthash.phstring)
target_link_libraries(string-tests PRIVATE PerfectHash::PhString)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(string-tests PRIVATE PH_STRING_TEST_DETACHED)
    target_link_libraries(string-tests PRIVATE Threads::Threads)
endif()

# The concurrency override is read once per process.
add_executable(string-tls TestTls.c)
if(NOT WIN32 AND TARGET PerfectHashOnlineCoreStatic)
    # Inspect the private TLS slot without exporting it from the shared
    # library. Keep Windows SDK tests on their matching DLL runtime.
    add_dependencies(string-tls PhString)
    set_property(TARGET string-tls PROPERTY LINKER_LANGUAGE CXX)
    set_source_files_properties(TestTls.c PROPERTIES
        COMPILE_DEFINITIONS "_PERFECT_HASH_INTERNAL_BUILD;PH_STRING_CHECK_TLS"
        INCLUDE_DIRECTORIES "${PERFECTHASH_SRC_DIR}/PerfectHash")
    target_link_libraries(string-tls PRIVATE
        "$<TARGET_FILE:PhString>" PerfectHashOnlineCoreStatic)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(string-tls PRIVATE PH_STRING_CHECK_POOLS)
        target_link_options(string-tls PRIVATE "LINKER:--wrap=ThreadpoolInit"
            "LINKER:--wrap=pthread_key_create" "LINKER:--wrap=GetComputerNameA")
        add_test(NAME perfecthash.phstring.no_workers COMMAND string-tls no-workers)
        set_tests_properties(perfecthash.phstring.no_workers PROPERTIES
            ENVIRONMENT "PERFECT_HASH_ONLINE_MAX_CONCURRENCY=4" TIMEOUT 30)

        add_executable(string-pool TestPool.c)
        set_property(TARGET string-pool PROPERTY LINKER_LANGUAGE CXX)
        target_compile_definitions(string-pool PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(string-pool PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
        target_link_libraries(string-pool PRIVATE PerfectHashOnlineCoreStatic)
        target_link_options(string-pool PRIVATE "LINKER:--wrap=pthread_create"
            "LINKER:--wrap=pthread_join" "LINKER:--wrap=ThreadpoolTryAddWork")
        add_test(NAME perfecthash.phstring.pool_failures COMMAND string-pool)
        set_tests_properties(perfecthash.phstring.pool_failures PROPERTIES
            ENVIRONMENT "PERFECT_HASH_ONLINE_MAX_CONCURRENCY=2"
            SKIP_RETURN_CODE 77 TIMEOUT 30)
    endif()
else()
    target_link_libraries(string-tls PRIVATE PerfectHash::PhString)
endif()
add_test(NAME perfecthash.phstring.tls COMMAND string-tls)
set_tests_properties(perfecthash.phstring.tls PROPERTIES
    ENVIRONMENT "PERFECT_HASH_ONLINE_MAX_CONCURRENCY=invalid" TIMEOUT 30)

if(WIN32)
    function(ph_string_console_test target suffix)
        add_executable(${target} TestConsole.c)
        target_include_directories(${target} PRIVATE "${PERFECTHASH_SRC_DIR}")
        add_test(NAME perfecthash.phstring.no_console${suffix} COMMAND ${target})
        add_test(NAME perfecthash.phstring.queued_input${suffix} COMMAND ${target} queued)
        set_tests_properties(perfecthash.phstring.queued_input${suffix}
            PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
        set_tests_properties(perfecthash.phstring.no_console${suffix} PROPERTIES TIMEOUT 30)
    endfunction()

    ph_string_console_test(string-console "")
    target_compile_definitions(string-console PRIVATE PH_STRING_TEST_ONLINE_ONLY)
    target_link_libraries(string-console PRIVATE PerfectHash::PhString)
    if(TARGET PerfectHash)
        # Use the same SDK archive and resolve the online API in the
        # full DLL without pulling in OnlineCore as a second provider.
        ph_string_console_test(string-console-full .full)
        add_dependencies(string-console-full PhString)
        set_property(TARGET string-console-full PROPERTY LINKER_LANGUAGE CXX)
        target_link_libraries(string-console-full PRIVATE
            "$<TARGET_FILE:PhString>" PerfectHash)
    endif()
    if(MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND TARGET PerfectHashOnlineCoreStatic)
        # Use test-local Windows import pointers to control worker ordering.
        add_executable(string-drain TestDrain.c)
        target_compile_definitions(string-drain PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(string-drain PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
        target_link_libraries(string-drain PRIVATE PerfectHashOnlineCoreStatic)
        get_target_property(core_runtime PerfectHashOnlineCoreStatic MSVC_RUNTIME_LIBRARY)
        if(core_runtime)
            set_property(TARGET string-drain PROPERTY MSVC_RUNTIME_LIBRARY "${core_runtime}")
        endif()
        add_test(NAME perfecthash.phstring.drain COMMAND string-drain)
        set_tests_properties(perfecthash.phstring.drain PROPERTIES TIMEOUT 30)
    endif()
endif()

# These tests require recompiling the implementation with a forced
# fallback or a particular instruction set. The default test uses the SDK.
function(ph_string_add_variant name)
    ph_string_add_test(string-${name} perfecthash.phstring.${name})
    target_sources(string-${name} PRIVATE "${PERFECTHASH_SRC_DIR}/PhString/PhString.cpp")
    target_link_libraries(string-${name} PRIVATE PerfectHashOnlineCore)
endfunction()

ph_string_add_variant(fallback)
target_compile_definitions(string-fallback PRIVATE
    PH_STRING_TEST_EXHAUSTION PH_STRING_TEST_SOFTWARE)

if(NOT CMAKE_CROSSCOMPILING AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    include(CMakePushCheckState)
    include(CheckCXXSourceRuns)
    function(ph_string_test_isa name flag width)
        cmake_push_check_state(RESET)
        set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
        string(JOIN " " CMAKE_REQUIRED_FLAGS ${flag})
        unset(PH_RUNS_${name} CACHE)
        check_cxx_source_runs("
            #include <immintrin.h>
            #ifdef _MSC_VER
            #include <intrin.h>
            __declspec(noinline)
            #else
            __attribute__((noinline))
            #endif
            __m${width}i square(__m${width}i v) {
                return _mm${width}_mullo_epi32(v, v);
            }
            int main(int n, char **) {
                #ifdef _MSC_VER
                // /arch enables more than the one instruction below.
                int cpu[4];
                __cpuid(cpu, 0);
                if (cpu[0] < 7) return 1;
                __cpuid(cpu, 1);
                // OSXSAVE, AVX and FMA.
                constexpr unsigned Avx = (1u<<27)|(1u<<28)|(1u<<12);
                if ((cpu[2] & Avx) != Avx) return 1;
                constexpr unsigned State = ${width} == 512 ? 0xe6 : 6;
                if ((_xgetbv(0) & State) != State) return 1;
                __cpuidex(cpu, 7, 0);
                // BMI1, AVX2, BMI2, plus AVX-512 F, DQ, CD, BW and VL.
                constexpr unsigned Base = (1u<<3)|(1u<<5)|(1u<<8);
                constexpr unsigned Extra = (1u<<16)|(1u<<17)|(1u<<28)|
                                           (1u<<30)|(1u<<31);
                constexpr unsigned Need = Base | (${width} == 512 ? Extra : 0);
                if ((cpu[1] & Need) != Need) return 1;
                #endif
                auto v = _mm${width}_set1_epi32(n);
                alignas(64) int lanes[${width}/32];
                _mm${width}_store_si${width}((__m${width}i *)lanes,
                    square(v));
                return lanes[0] != n*n;
            }" PH_RUNS_${name})
        cmake_pop_check_state()
        if(PH_RUNS_${name})
            ph_string_add_variant(${name})
            target_compile_options(string-${name} PRIVATE
                "$<$<COMPILE_LANGUAGE:CXX>:${flag}>")
        endif()
    endfunction()
    if(MSVC)
        ph_string_test_isa(avx2 /arch:AVX2 256)
        ph_string_test_isa(avx512 /arch:AVX512 512)
    else()
        # A global -march=native can leave the AVX-512 path enabled.
        ph_string_test_isa(avx2 "-mavx2;-mno-avx512f" 256)
        ph_string_test_isa(avx512 -mavx512f 512)
    endif()
endif()
