# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(string-prefix-perfecthash LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)

include(CMakePushCheckState)
include(CheckCXXSourceCompiles)
function(check_string_sdk)
    # Require a successful link even if the toolchain normally probes
    # compilation only. Leave the caller's try-compile mode unchanged.
    cmake_push_check_state(RESET)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_REQUIRED_LIBRARIES PerfectHash::PerfectHashOnlineCore)
    unset(PH_STRING_SDK CACHE)
    check_cxx_source_compiles([=[
        #include <PerfectHash/PerfectHashOnlineJit.h>
        int main() {
            PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
            auto volatile Create = &PhOnlineJitCreateTable32Ex;
            auto volatile Get = &PhOnlineJitGetCudaTableDescriptor;
            auto volatile Data = &PhOnlineJitGetCudaTableData;
            auto volatile Free = &PhOnlineJitFreeCudaTableData;
            D.Flags = PH_ONLINE_JIT_CREATE_FLAG_NO_TABLE_RESIZE;
            return !(Create && Get && Data && Free && D.Flags);
        }
    ]=] PH_STRING_SDK)
    cmake_pop_check_state()
    if(NOT PH_STRING_SDK)
        message(FATAL_ERROR "PhString needs fixed-size creation and CHM export. "
            "Install the online-rawdog-jit SDK from this revision (see README.md).")
    endif()
endfunction()
check_string_sdk()

include(GNUInstallDirs)
add_library(PhString STATIC src/PhString.cpp)
add_library(PhString::PhString ALIAS PhString)
target_compile_features(PhString PUBLIC cxx_std_17)
target_include_directories(PhString PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(PhString PUBLIC PerfectHash::PerfectHashOnlineCore)

set(ph_string_package "${CMAKE_INSTALL_LIBDIR}/cmake/PhString")
install(TARGETS PhString EXPORT PhStringTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES include/PerfectHash/PhString.h include/PerfectHash/PhString.hpp
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/PerfectHash")
install(EXPORT PhStringTargets NAMESPACE PhString::
    DESTINATION "${ph_string_package}")
install(FILES cmake/PhStringConfig.cmake DESTINATION "${ph_string_package}")

option(PH_STRING_ABSL "Compare exact lookup with Abseil" OFF)
option(PH_STRING_NTFS "Compare gperf and Frozen on the 16 NTFS keys" OFF)
if(BUILD_TESTING)
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        set(query_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_queries.py")
        add_test(NAME string-queries COMMAND "${Python3_EXECUTABLE}" -I
            "${query_tests}")
        if(NOT CMAKE_CROSSCOMPILING)
            set(driver_tests QueryTest.test_nested QueryTest.test_exact)
            if(PH_STRING_ABSL)
                list(APPEND driver_tests --absl)
            endif()
            if(PH_STRING_NTFS)
                list(APPEND driver_tests --ntfs)
            endif()
            add_test(NAME string-driver COMMAND "${Python3_EXECUTABLE}" -I
                "${query_tests}" --benchmark "$<TARGET_FILE:string-bench>"
                ${driver_tests})
        endif()
    endif()
    add_executable(string-tests src/Test.cpp src/TestC.c)
    target_link_libraries(string-tests PRIVATE PhString)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
        target_compile_options(string-tests PRIVATE
            $<$<COMPILE_LANGUAGE:C>:-Werror=declaration-after-statement>)
    endif()
    add_test(NAME string-prefix COMMAND string-tests)
    function(add_variant name)
        add_executable(${name} src/Test.cpp src/TestC.c src/PhString.cpp)
        target_compile_features(${name} PRIVATE cxx_std_17)
        target_include_directories(${name} PRIVATE include)
        target_link_libraries(${name} PRIVATE PerfectHash::PerfectHashOnlineCore)
        add_test(NAME ${name} COMMAND ${name})
    endfunction()
    add_variant(string-fallback)
    target_compile_definitions(string-fallback PRIVATE PH_STRING_TEST_EXHAUSTION)

    if(NOT CMAKE_CROSSCOMPILING AND
       CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        include(CheckCXXSourceRuns)
        function(test_isa name flag width)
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
                add_variant(string-${name})
                target_compile_options(string-${name} PRIVATE
                    "$<$<COMPILE_LANGUAGE:CXX>:${flag}>")
            endif()
        endfunction()
        if(MSVC)
            test_isa(avx2 /arch:AVX2 256)
            test_isa(avx512 /arch:AVX512 512)
        else()
            # A global -march=native can leave the AVX-512 path enabled.
            test_isa(avx2 "-mavx2;-mno-avx512f" 256)
            test_isa(avx512 -mavx512f 512)
        endif()
    endif()
endif()

add_executable(string-bench src/Benchmark.cpp)
target_link_libraries(string-bench PRIVATE PhString)
if(MINGW)
    target_link_options(string-bench PRIVATE -municode)
endif()
if(PH_STRING_ABSL)
    find_package(absl CONFIG REQUIRED)
    target_compile_definitions(string-bench PRIVATE PH_USE_ABSL)
    target_link_libraries(string-bench PRIVATE absl::flat_hash_map)
endif()

if(PH_STRING_NTFS)
    find_program(GPERF gperf REQUIRED)
    find_path(FROZEN_INCLUDE frozen/unordered_map.h REQUIRED)
    set(table "${CMAKE_CURRENT_BINARY_DIR}/Ntfs.hpp")
    add_custom_command(OUTPUT "${table}"
        COMMAND "${GPERF}" "--output-file=${table}"
            "${CMAKE_CURRENT_SOURCE_DIR}/controls/ntfs.gperf"
        DEPENDS controls/ntfs.gperf VERBATIM)
    target_sources(string-bench PRIVATE "${table}")
    target_include_directories(string-bench PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
        "${FROZEN_INCLUDE}")
    target_compile_definitions(string-bench PRIVATE PH_USE_NTFS)
endif()

if(WIN32)
    get_target_property(core_type PerfectHash::PerfectHashOnlineCore TYPE)
    if(core_type STREQUAL "SHARED_LIBRARY")
        # All executables share the same per-configuration output directory.
        add_custom_target(string-runtime
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "$<TARGET_FILE_DIR:string-bench>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
                "$<TARGET_FILE_DIR:string-bench>" VERBATIM)
        foreach(target string-bench string-tests string-fallback
                       string-avx2 string-avx512)
            if(TARGET ${target})
                add_dependencies(${target} string-runtime)
            endif()
        endforeach()
    endif()
endif()
