# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

add_test(NAME perfecthash.cmake.version
    COMMAND "${CMAKE_COMMAND}" -P "${PERFECTHASH_ROOT_DIR}/cmake/TestPerfectHashVersion.cmake")
set_tests_properties(perfecthash.cmake.version PROPERTIES LABELS fast)

perfecthash_add_sdk_subdirectory(PhString)
perfecthash_add_sdk_subdirectory(PhDict)
perfecthash_add_sdk_subdirectory(PhTelemetry)

include(FetchContent)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
if(MSVC AND POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "${PERFECTHASH_MSVC_RUNTIME_LIBRARY}" CACHE STRING "" FORCE)
endif()

if(TARGET PerfectHashAlgebraic)
    add_executable(perfecthash_algebraic_cpu AlgebraicCpuTest.c)
    target_link_libraries(perfecthash_algebraic_cpu PRIVATE
        PerfectHashAlgebraic)
    if(NOT MSVC)
        target_compile_options(perfecthash_algebraic_cpu PRIVATE
            -Wall -Wextra -Werror=declaration-after-statement)
    endif()
    set_target_properties(perfecthash_algebraic_cpu PROPERTIES
        C_STANDARD 11 C_STANDARD_REQUIRED YES)
    add_test(NAME perfecthash.algebraic.cpu
             COMMAND perfecthash_algebraic_cpu)
    add_test(NAME perfecthash.algebraic.cpu_large
             COMMAND perfecthash_algebraic_cpu --large)
    set_tests_properties(perfecthash.algebraic.cpu
                         perfecthash.algebraic.cpu_large PROPERTIES
        LABELS algebraic TIMEOUT 1200)

    set_property(TEST perfecthash.algebraic.cpu APPEND PROPERTY LABELS fast)

    # The schedule checker switches coroutines with ucontext.
    if(PERFECTHASH_IS_LINUX)
        find_package(Threads REQUIRED)
        add_executable(perfecthash_algebraic_rot31_stress
            AlgebraicRot31StressTest.cpp)
        target_include_directories(perfecthash_algebraic_rot31_stress PRIVATE
            "${PERFECTHASH_ROOT_DIR}/include"
            "${PERFECTHASH_SRC_DIR}/PerfectHashAlgebraic")
        target_compile_features(perfecthash_algebraic_rot31_stress
            PRIVATE cxx_std_17)
        target_compile_options(perfecthash_algebraic_rot31_stress PRIVATE
            -Wall -Wextra $<$<CXX_COMPILER_ID:GNU>:-Wno-clobbered>)
        target_link_libraries(perfecthash_algebraic_rot31_stress PRIVATE
            Threads::Threads)
        add_test(NAME perfecthash.algebraic.rot31_stress
                 COMMAND perfecthash_algebraic_rot31_stress)
        add_test(NAME perfecthash.algebraic.rot31_stress_inject
                 COMMAND perfecthash_algebraic_rot31_stress --inject-bug
                         --schedule-graphs 100 --thread-graphs 0)
        set_tests_properties(perfecthash.algebraic.rot31_stress
                             perfecthash.algebraic.rot31_stress_inject
            PROPERTIES LABELS algebraic TIMEOUT 1200 PROCESSORS 8)
    endif()
endif()

if(TARGET PerfectHashCudaAlgebraic)
    add_executable(perfecthash_cuda_algebraic AlgebraicCudaTest.cu)
    target_link_libraries(perfecthash_cuda_algebraic PRIVATE
        PerfectHashAlgebraic PerfectHashCuda CUDA::cudart)
    target_compile_definitions(perfecthash_cuda_algebraic PRIVATE
        "PH_TEST_STATIC_CUDART=$<BOOL:$<TARGET_PROPERTY:PerfectHashCuda,PERFECTHASH_CUDA_STATIC_RUNTIME>>")
    set_target_properties(perfecthash_cuda_algebraic PROPERTIES
        CUDA_RUNTIME_LIBRARY Shared
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    add_test(NAME perfecthash.cuda.algebraic
             COMMAND perfecthash_cuda_algebraic)
    add_test(NAME perfecthash.cuda.algebraic_large
             COMMAND perfecthash_cuda_algebraic --large)
    add_test(NAME perfecthash.cuda.algebraic_recovery
             COMMAND perfecthash_cuda_algebraic --error-recovery)
    set_tests_properties(perfecthash.cuda.algebraic
                         perfecthash.cuda.algebraic_recovery
                         perfecthash.cuda.algebraic_large PROPERTIES
        LABELS "cuda;algebraic" RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77
        TIMEOUT 1200)

    add_executable(perfecthash_cuda_algebraic_bench CudaAlgebraicBench.cu)
    target_compile_definitions(perfecthash_cuda_algebraic_bench PRIVATE
        _PERFECT_HASH_CUDA_INTERNAL_BUILD _PERFECT_HASH_INTERNAL_BUILD)
    target_link_libraries(perfecthash_cuda_algebraic_bench PRIVATE
        PerfectHashAlgebraic PerfectHashCuda CUDA::cudart)
    set_target_properties(perfecthash_cuda_algebraic_bench PROPERTIES
        CUDA_RUNTIME_LIBRARY Shared
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    if(PERFECTHASH_ENABLE_COVERAGE)
        # Link the instrumented C archive with the matching host runtime,
        # even when the CUDA toolkit defaults to a different host compiler.
        set_target_properties(perfecthash_cuda_algebraic perfecthash_cuda_algebraic_bench
            PROPERTIES LINKER_LANGUAGE CXX)
    endif()
    add_test(NAME perfecthash.cuda.algebraic_bench
             COMMAND perfecthash_cuda_algebraic_bench 20003 2 200007)
    set_tests_properties(perfecthash.cuda.algebraic_bench PROPERTIES
        LABELS "cuda;algebraic" RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77
        TIMEOUT 600)
endif()

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
)
FetchContent_MakeAvailable(googletest)

option(PERFECTHASH_ENABLE_GBENCH
    "Enable Google Benchmark suites in perfecthash_benchmarks"
    OFF
)

if(PERFECTHASH_ENABLE_GBENCH)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        googlebenchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
    )
    FetchContent_MakeAvailable(googlebenchmark)

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        foreach(_gbench_target benchmark benchmark_main)
            if(TARGET ${_gbench_target})
                target_compile_options(${_gbench_target} PRIVATE
                    -Wno-error
                    -Wno-unknown-warning-option
                    -Wno-c2y-extensions
                )
            endif()
        endforeach()
    endif()
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)

if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND
   CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
   Python3_VERSION VERSION_GREATER_EQUAL "3.10")
    add_test(
        NAME perfecthash.benchmark.asymmetric
        COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/test_asymmetric_benchmark.py
    )
    add_test(
        NAME perfecthash.benchmark.chm02.runner
        COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/check_chm02_benchmark.py
    )
    add_test(
        NAME perfecthash.bulk.create.sharded
        COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/check_bulk_create_sharded.py
    )
endif()

find_program(CARGO_EXECUTABLE cargo PATHS "$ENV{HOME}/.cargo/bin")
if(NOT CARGO_EXECUTABLE)
    set(CARGO_EXECUTABLE "")
endif()

add_executable(perfecthash_component_callbacks ComponentCallbacksTest.c)
perfecthash_apply_common_definitions(perfecthash_component_callbacks)
set_target_properties(perfecthash_component_callbacks PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(perfecthash_component_callbacks PRIVATE PerfectHash)
add_test(NAME perfecthash.component.callbacks COMMAND perfecthash_component_callbacks)
set_tests_properties(perfecthash.component.callbacks PROPERTIES LABELS fast)

add_executable(perfecthash_native_safety_tests NativeAllocatorSafety.cpp)
perfecthash_apply_common_definitions(perfecthash_native_safety_tests)
target_compile_features(perfecthash_native_safety_tests PRIVATE cxx_std_17)
target_link_libraries(perfecthash_native_safety_tests PRIVATE
    PerfectHash GTest::gtest_main)
if(PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC)
    target_sources(perfecthash_native_safety_tests PRIVATE
        NativeCompatSafety.cpp NativeTableSafety.cpp)
    set_source_files_properties(NativeCompatSafety.cpp NativeTableSafety.cpp
        PROPERTIES COMPILE_DEFINITIONS _PERFECT_HASH_INTERNAL_BUILD)
endif()
add_test(NAME perfecthash.native.safety COMMAND perfecthash_native_safety_tests)
set_tests_properties(perfecthash.native.safety PROPERTIES LABELS fast)

add_executable(perfecthash_rtl_tests RtlTest.cpp)
perfecthash_apply_common_definitions(perfecthash_rtl_tests)
target_compile_features(perfecthash_rtl_tests PRIVATE cxx_std_17)
target_compile_definitions(perfecthash_rtl_tests PRIVATE
    _PERFECT_HASH_INTERNAL_BUILD)
target_link_libraries(perfecthash_rtl_tests PRIVATE
    PerfectHash GTest::gtest_main)
add_test(NAME perfecthash_unit_tests.Rtl COMMAND perfecthash_rtl_tests)
set_tests_properties(perfecthash_unit_tests.Rtl PROPERTIES LABELS fast)

add_executable(perfecthash_unit_tests
    ContextTest.c
    PerfectHashArgvTests.cpp
    PerfectHashOnlineJitTests.cpp
    PerfectHashCudaDeviceViewTests.cpp
    PerfectHashOnlineTests.cpp
)

target_link_libraries(perfecthash_unit_tests
    PRIVATE
        PerfectHash
        GTest::gtest_main
)

if(PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC)
    target_sources(perfecthash_unit_tests PRIVATE PerfectHashCompatTests.cpp)
    target_link_libraries(perfecthash_unit_tests PRIVATE Threads::Threads)

    add_executable(perfecthash_posix_rtl PosixRtlTest.c)
    perfecthash_apply_common_definitions(perfecthash_posix_rtl)
    target_compile_definitions(perfecthash_posix_rtl PRIVATE
        _PERFECT_HASH_INTERNAL_BUILD)
    target_include_directories(perfecthash_posix_rtl PRIVATE
        "${PERFECTHASH_SRC_DIR}/PerfectHash")
    set_target_properties(perfecthash_posix_rtl PROPERTIES LINKER_LANGUAGE CXX)
    target_link_libraries(perfecthash_posix_rtl PRIVATE PerfectHash)
    add_test(NAME perfecthash.posix.rtl COMMAND perfecthash_posix_rtl)

    add_executable(perfecthash_cu_attributes CuDeviceAttributesTest.c)
    perfecthash_apply_common_definitions(perfecthash_cu_attributes)
    target_compile_definitions(perfecthash_cu_attributes PRIVATE
        _PERFECT_HASH_INTERNAL_BUILD)
    target_include_directories(perfecthash_cu_attributes PRIVATE
        "${PERFECTHASH_SRC_DIR}/PerfectHash")
    set_target_properties(perfecthash_cu_attributes PROPERTIES LINKER_LANGUAGE CXX)
    target_link_libraries(perfecthash_cu_attributes PRIVATE PerfectHash)
    add_test(NAME perfecthash.cu.attributes COMMAND perfecthash_cu_attributes)
endif()

if(PERFECTHASH_IS_LINUX AND PERFECTHASH_PAGE_SHIFT LESS 16)
    # Override only the allocator's page-size query in this executable.
    add_executable(perfecthash_guarded_buffer
        GuardedBufferTest.c
        "${PERFECTHASH_SRC_DIR}/PerfectHash/RtlBuffers.c"
    )
    perfecthash_apply_common_definitions(perfecthash_guarded_buffer)
    target_compile_definitions(perfecthash_guarded_buffer PRIVATE
        _PERFECT_HASH_INTERNAL_BUILD GetSystemInfo=TestGetSystemInfo)
    target_include_directories(perfecthash_guarded_buffer PRIVATE
        "${PERFECTHASH_SRC_DIR}/PerfectHash")
    # Like the CLI, the C test links to a library with a C++ runtime.
    set_target_properties(perfecthash_guarded_buffer PROPERTIES LINKER_LANGUAGE CXX)
    target_link_libraries(perfecthash_guarded_buffer PRIVATE PerfectHash)
    add_test(NAME perfecthash.cli.guard-page-size COMMAND perfecthash_guarded_buffer)
endif()

set_source_files_properties(ContextTest.c PROPERTIES
    COMPILE_DEFINITIONS _PERFECT_HASH_INTERNAL_BUILD
    INCLUDE_DIRECTORIES "${PERFECTHASH_SRC_DIR}/PerfectHash"
)

perfecthash_apply_common_definitions(perfecthash_unit_tests)
target_compile_definitions(perfecthash_unit_tests
    PRIVATE PERFECTHASH_TEST_ROOT_DIR="${PERFECTHASH_ROOT_DIR}"
    PRIVATE PERFECTHASH_TEST_BUILD_LIB_DIR="$<TARGET_FILE_DIR:PerfectHash>"
)

set_target_properties(perfecthash_unit_tests PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
)

if(PERFECTHASH_HAS_RAWDOG_JIT)
    target_compile_definitions(perfecthash_unit_tests PRIVATE PH_HAS_RAWDOG_JIT)
    if(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS)
        target_compile_definitions(perfecthash_unit_tests PRIVATE PH_HAS_RAWDOG_JIT_BLOBS)
    endif()
    target_sources(perfecthash_unit_tests PRIVATE RawDogCpuFeaturesTest.c)
    set_source_files_properties(RawDogCpuFeaturesTest.c PROPERTIES
        COMPILE_DEFINITIONS _PERFECT_HASH_INTERNAL_BUILD
        INCLUDE_DIRECTORIES "${PERFECTHASH_SRC_DIR}/PerfectHash"
    )
endif()
if(TARGET PerfectHashLLVM)
    add_dependencies(perfecthash_unit_tests PerfectHashLLVM)
endif()
if(TARGET PerfectHashCreateExe AND TARGET PerfectHashBulkCreateExe)
    if(NOT PERFECTHASH_MSVC_ANALYZE_ONLY)
        add_dependencies(perfecthash_unit_tests PerfectHashCreateExe PerfectHashBulkCreateExe)
    endif()
    target_compile_definitions(perfecthash_unit_tests PRIVATE
        PERFECTHASH_TEST_CREATE_EXE="$<TARGET_FILE:PerfectHashCreateExe>"
        PERFECTHASH_TEST_BULK_CREATE_EXE="$<TARGET_FILE:PerfectHashBulkCreateExe>"
    )
endif()

add_executable(perfecthash_cuda_ptx_emit_tests PerfectHashCudaPtxEmitTests.cpp)
target_compile_features(perfecthash_cuda_ptx_emit_tests PRIVATE cxx_std_17)
target_link_libraries(perfecthash_cuda_ptx_emit_tests PRIVATE PerfectHash)
add_test(NAME perfecthash.ptx.emit COMMAND perfecthash_cuda_ptx_emit_tests)
set_tests_properties(perfecthash.ptx.emit PROPERTIES
    LABELS fast ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")

add_executable(perfecthash_online_jit_invalid_env
    PerfectHashOnlineJitInvalidEnv.cpp
)

target_link_libraries(perfecthash_online_jit_invalid_env
    PRIVATE
        PerfectHash
)

perfecthash_apply_common_definitions(perfecthash_online_jit_invalid_env)

set_target_properties(perfecthash_online_jit_invalid_env PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
)

set(PERFECTHASH_BENCHMARK_SOURCES
    PerfectHashBenchmarks.cpp
)
if(PERFECTHASH_ENABLE_GBENCH)
    list(APPEND PERFECTHASH_BENCHMARK_SOURCES PerfectHashGoogleBenchmarks.cpp)
endif()

add_executable(perfecthash_benchmarks
    ${PERFECTHASH_BENCHMARK_SOURCES}
)

target_link_libraries(perfecthash_benchmarks
    PRIVATE
        PerfectHash
        Threads::Threads
)
if(PERFECTHASH_ENABLE_GBENCH)
    target_link_libraries(perfecthash_benchmarks PRIVATE benchmark::benchmark)
    target_compile_definitions(perfecthash_benchmarks PRIVATE PH_HAS_GBENCH)
endif()

perfecthash_apply_common_definitions(perfecthash_benchmarks)
target_compile_definitions(perfecthash_benchmarks
    PRIVATE PERFECTHASH_TEST_ROOT_DIR="${PERFECTHASH_ROOT_DIR}"
)

set_target_properties(perfecthash_benchmarks PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
)

if(PERFECTHASH_HAS_RAWDOG_JIT)
    target_compile_definitions(perfecthash_benchmarks PRIVATE PH_HAS_RAWDOG_JIT)
    if(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS)
        target_compile_definitions(perfecthash_benchmarks PRIVATE PH_HAS_RAWDOG_JIT_BLOBS)
    endif()
endif()

if(PERFECTHASH_ARCH_X86_64 AND PERFECTHASH_HAS_RAWDOG_JIT AND TARGET PerfectHashLLVM)
    add_dependencies(perfecthash_benchmarks PerfectHashLLVM)
    add_test(NAME perfecthash.benchmarks.compare_isa_mulshrolate4rx
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_benchmark_compare_isa.py
            ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:perfecthash_benchmarks>)
endif()

if(PERFECTHASH_HAS_RAWDOG_JIT AND TARGET PerfectHashLLVM)
    if(NOT PERFECTHASH_ARCH_X86_64)
        add_dependencies(perfecthash_benchmarks PerfectHashLLVM)
    endif()
    add_test(NAME perfecthash.benchmarks.sota_modes
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_benchmark_sota_modes.py
            ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:perfecthash_benchmarks>)
    set_tests_properties(perfecthash.benchmarks.sota_modes PROPERTIES
        LABELS fast
        ENVIRONMENT "PERFECTHASH_TEST_EXPECT_GBENCH=$<BOOL:${PERFECTHASH_ENABLE_GBENCH}>")
endif()

include(GoogleTest)
set(ph_cuda_solve_test PerfectHashOnlineJitTests.CudaSolveChm02AllGoodHashesAndCpuLookup)
if((PERFECTHASH_IS_WINDOWS OR PERFECTHASH_IS_LINUX) AND PERFECTHASH_ARCH_X86_64)
    add_executable(GraphAvxCollisionTest GraphAvxCollisionTest.cpp)
    target_link_libraries(GraphAvxCollisionTest PRIVATE PerfectHashOnlineCoreStatic)
    target_compile_features(GraphAvxCollisionTest PRIVATE cxx_std_17)
    target_compile_definitions(GraphAvxCollisionTest PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
    target_include_directories(GraphAvxCollisionTest PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
    foreach(isa AVX2 AVX512)
        add_test(NAME perfecthash_unit_tests.${isa}CollisionPrefix
            COMMAND GraphAvxCollisionTest ${isa})
        set_tests_properties(perfecthash_unit_tests.${isa}CollisionPrefix PROPERTIES
            LABELS fast SKIP_RETURN_CODE 77)
    endforeach()
endif()

if(PERFECTHASH_ARCH_ARM64)
    add_executable(perfecthash_neon_collision_test GraphNeonCollisionTest.c)
    target_link_libraries(perfecthash_neon_collision_test PRIVATE PerfectHashOnlineCoreStatic)
    target_compile_definitions(perfecthash_neon_collision_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
    target_include_directories(perfecthash_neon_collision_test PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
    if(PERFECTHASH_HAS_RAWDOG_JIT)
        target_compile_definitions(perfecthash_neon_collision_test PRIVATE
            PH_HAS_RAWDOG_JIT)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
           CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
            target_compile_definitions(perfecthash_neon_collision_test PRIVATE
                PH_TEST_NEON_MPROTECT)
            target_link_options(perfecthash_neon_collision_test PRIVATE
                "LINKER:--wrap=calloc"
                "LINKER:--wrap=mprotect"
                "LINKER:--wrap=munmap")
        endif()
    endif()
    add_test(NAME perfecthash_unit_tests.Arm64NeonCollisionPrefix COMMAND perfecthash_neon_collision_test)
    set_tests_properties(perfecthash_unit_tests.Arm64NeonCollisionPrefix PROPERTIES SKIP_RETURN_CODE 77)
endif()

if((WIN32 OR PERFECTHASH_IS_LINUX) AND PERFECTHASH_ARCH_ARM64 AND PERFECTHASH_HAS_RAWDOG_JIT AND TARGET PerfectHashLLVM)
    # Exercise the slim API through the shared library used by installed Core clients.
    add_executable(perfecthash_arm64_online_core_tests
        ContextTest.c
        PerfectHashOnlineJitTests.cpp
        RawDogCpuFeaturesTest.c
    )
    target_link_libraries(perfecthash_arm64_online_core_tests PRIVATE PerfectHashOnlineCore GTest::gtest_main)
    target_compile_features(perfecthash_arm64_online_core_tests PRIVATE cxx_std_17)
    perfecthash_apply_common_definitions(perfecthash_arm64_online_core_tests)
    target_compile_definitions(perfecthash_arm64_online_core_tests PRIVATE PH_HAS_RAWDOG_JIT)
    if(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS)
        target_compile_definitions(perfecthash_arm64_online_core_tests PRIVATE PH_HAS_RAWDOG_JIT_BLOBS)
    endif()
    add_dependencies(perfecthash_arm64_online_core_tests PerfectHashLLVM)
    add_test(NAME perfecthash_unit_tests.Arm64OnlineCoreJit
        COMMAND perfecthash_arm64_online_core_tests "--gtest_filter=-${ph_cuda_solve_test}")
endif()

if(TARGET PerfectHashLLVM)
    # Each static client loads its own test module from the executable directory
    # on Windows and from its first embedded search path on Unix.
    foreach(variant stale unversioned)
        set(plugin perfecthash_${variant}_llvm_plugin)
        set(client ${plugin}_client)
        set(fixture_dir "${CMAKE_CURRENT_BINARY_DIR}/${variant}-llvm-plugin")
        add_library(${plugin} SHARED StaleLlvmPlugin.c)
        add_executable(${client} StaleLlvmPluginClient.cpp)
        foreach(kind RUNTIME LIBRARY ARCHIVE)
            set_target_properties(${plugin} ${client} PROPERTIES
                ${kind}_OUTPUT_DIRECTORY "${fixture_dir}")
            foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
                string(TOUPPER "${config}" config_upper)
                set_target_properties(${plugin} ${client} PROPERTIES
                    ${kind}_OUTPUT_DIRECTORY_${config_upper} "${fixture_dir}/${config}")
            endforeach()
        endforeach()
        set_target_properties(${plugin} PROPERTIES OUTPUT_NAME PerfectHashLLVM)
        target_link_libraries(${client} PRIVATE PerfectHashOnlineCoreStatic)
        target_compile_features(${client} PRIVATE cxx_std_17)
        add_dependencies(${client} ${plugin})
        if(NOT WIN32)
            target_link_options(${client} PRIVATE "LINKER:-rpath,$<TARGET_FILE_DIR:${plugin}>")
        endif()
        add_test(NAME perfecthash.llvm.${variant}_plugin
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_stale_llvm_plugin.py
                $<TARGET_FILE:${client}> ${variant})
    endforeach()
    target_compile_definitions(perfecthash_stale_llvm_plugin PRIVATE
        PerfectHashTableCompileJit=PerfectHashTableCompileJitV2
        PerfectHashTableJitRundown=PerfectHashTableJitRundownV2)
    target_compile_definitions(perfecthash_unversioned_llvm_plugin PRIVATE PH_TEST_UNVERSIONED_LLVM)
    if(WIN32)
        # Windows also says why a plugin could not be loaded. Run the same
        # client with no plugin, then with the real one and no LLVM-C.dll.
        get_target_property(ph_llvm_plugin_libraries PerfectHashLLVM LINK_LIBRARIES)
        set(ph_llvm_plugin_imports_llvm_c 0)
        if("LLVM-C" IN_LIST ph_llvm_plugin_libraries)
            set(ph_llvm_plugin_imports_llvm_c 1)
        endif()
        add_test(
            NAME perfecthash.llvm.plugin_load_failures
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_llvm_plugin_load_failures.py
                $<TARGET_FILE:perfecthash_stale_llvm_plugin_client>
                $<TARGET_FILE:PerfectHashLLVM>
                ${ph_llvm_plugin_imports_llvm_c}
        )
    endif()
endif()

gtest_discover_tests(perfecthash_unit_tests
    TEST_PREFIX "perfecthash_unit_tests."
)
if(PERFECTHASH_HAS_CUDA)
    # Apply properties after GoogleTest discovery, including on CMake 3.20
    # where gtest_discover_tests does not yet support TEST_FILTER.
    set(ph_cuda_solve_properties "${CMAKE_CURRENT_BINARY_DIR}/cuda_solve_properties.cmake")
    # Only the new test needs a label. The CLI suite already registers
    # the save/load case under perfecthash.cuda.chm02.load-index-roundtrip.
    file(WRITE "${ph_cuda_solve_properties}" "")
    foreach(name IN ITEMS
        ${ph_cuda_solve_test}
        PerfectHashArgvTests.RejectedCudaOrdinalsCanBeCorrectedOnSameContext
        PerfectHashOnlineTests.CudaChm02ParallelPeelingAndAssignBijection
        PerfectHashOnlineTests.Chm02FileSaveLoadAndIndexAssigned16And32
        PerfectHashOnlineTests.Chm02FixedSeed1ContractionAndTimeoutBatch)
        set(test_name "perfecthash_unit_tests.${name}")
        set(label "")
        if(name STREQUAL ph_cuda_solve_test)
            set(label " LABELS cuda")
        endif()
        file(APPEND "${ph_cuda_solve_properties}"
            "list(FIND perfecthash_unit_tests_TESTS ${test_name} index)\n"
            "if(NOT index EQUAL -1)\n"
            "    set_tests_properties(${test_name} PROPERTIES RESOURCE_LOCK cuda_gpu${label})\n"
            "endif()\n")
    endforeach()
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${ph_cuda_solve_properties}")
endif()

if(PERFECTHASH_IS_LINUX)
    # Discovered tests are only available when CTest loads the test list.
    set(compat_labels "${CMAKE_CURRENT_BINARY_DIR}/CompatLabels.cmake")
    file(WRITE "${compat_labels}" [=[
        set(huge_test perfecthash_unit_tests.PosixMappingTests.ReleaseRoundsUpToHugePage)
        list(FIND perfecthash_unit_tests_TESTS "${huge_test}" found)
        if(NOT found EQUAL -1)
            set_tests_properties("${huge_test}" PROPERTIES LABELS fast)
        endif()
    ]=])
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${compat_labels}")
endif()

add_test(
    NAME perfecthash_unit_tests.PerfectHashOnlineJitInvalidEnvRejected
    COMMAND ${CMAKE_COMMAND} -E env
        LD_LIBRARY_PATH=$<TARGET_FILE_DIR:PerfectHash>
        PERFECT_HASH_ONLINE_MAX_CONCURRENCY=abc
        $<TARGET_FILE:perfecthash_online_jit_invalid_env>
)

# The huge page test runs separately. Avoid competing for the last
# available page when CTest also runs the fast aggregate in parallel.
add_test(
    NAME perfecthash.fast.unit
    COMMAND
        $<TARGET_FILE:perfecthash_unit_tests>
        "--gtest_filter=-PerfectHashOnlineTests.Assigned16Boundary32767Vs32768Keys:PerfectHashOnlineTests.Assigned16RequiresGraphImpl3AndOptIn:PosixMappingTests.ReleaseRoundsUpToHugePage:${ph_cuda_solve_test}"
)
set_tests_properties(perfecthash.fast.unit PROPERTIES LABELS fast)
if(PERFECTHASH_HAS_CUDA)
    # The aggregate still runs the raw Chm02 tests. Keep the GPU free
    # between image detection and private context creation in other tests.
    set_tests_properties(perfecthash.fast.unit PROPERTIES RESOURCE_LOCK cuda_gpu)
endif()

# Exercise the same reference vectors as the bundled Rust solver.
add_executable(perfecthash_philox_test
    "${PERFECTHASH_ROOT_DIR}/rust/perfecthash-sys/tests/Philox.c")
target_link_libraries(perfecthash_philox_test PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(perfecthash_philox_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(perfecthash_philox_test PRIVATE "${PERFECTHASH_SRC_DIR}")
add_test(NAME perfecthash_unit_tests.Philox COMMAND perfecthash_philox_test)
set_tests_properties(perfecthash_unit_tests.Philox PROPERTIES LABELS fast)

add_executable(perfecthash_subset_hits_test GraphKeysSubsetTest.c)
target_link_libraries(perfecthash_subset_hits_test PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(perfecthash_subset_hits_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(perfecthash_subset_hits_test PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
add_test(NAME perfecthash_unit_tests.KeysSubsetCacheLineHits COMMAND perfecthash_subset_hits_test)

add_executable(GraphSolverCppParityTest GraphSolverCppParityTest.cpp)
target_link_libraries(GraphSolverCppParityTest PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(GraphSolverCppParityTest PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(GraphSolverCppParityTest PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
add_test(NAME perfecthash_unit_tests.GraphSolverCppParityTest COMMAND GraphSolverCppParityTest)
set_tests_properties(perfecthash_unit_tests.GraphSolverCppParityTest PROPERTIES LABELS fast)

add_executable(GraphCycleSolveTest GraphCycleSolveTest.c)
target_link_libraries(GraphCycleSolveTest PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(GraphCycleSolveTest PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(GraphCycleSolveTest PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
add_test(NAME perfecthash_unit_tests.GraphCycleSolveTest COMMAND GraphCycleSolveTest)
set_tests_properties(perfecthash_unit_tests.GraphCycleSolveTest PROPERTIES LABELS fast)

add_executable(FindBestGraphPerfTest FindBestGraphPerfTest.c)
target_link_libraries(FindBestGraphPerfTest PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(FindBestGraphPerfTest PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(FindBestGraphPerfTest PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
if(WIN32)
    # The tracing checks include the private ETW provider generated by mc.exe.
    add_dependencies(FindBestGraphPerfTest PerfectHashResources)
    get_target_property(ph_resources_dir PerfectHashResources BINARY_DIR)
    target_include_directories(FindBestGraphPerfTest PRIVATE "${ph_resources_dir}/mc")
endif()
add_test(NAME perfecthash_unit_tests.FindBestGraphPerfTest COMMAND FindBestGraphPerfTest)
set_tests_properties(perfecthash_unit_tests.FindBestGraphPerfTest PROPERTIES
    PROCESSORS 8
    TIMEOUT 300)

add_executable(FindBestGraphShortlistTest FindBestGraphShortlistTest.c)
target_link_libraries(FindBestGraphShortlistTest PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(FindBestGraphShortlistTest PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(FindBestGraphShortlistTest PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
if(PERFECTHASH_HAS_RAWDOG_JIT)
    target_compile_definitions(FindBestGraphShortlistTest PRIVATE PH_HAS_RAWDOG_JIT)
endif()
add_test(NAME perfecthash_unit_tests.FindBestGraphShortlistTest COMMAND FindBestGraphShortlistTest)
set_tests_properties(perfecthash_unit_tests.FindBestGraphShortlistTest PROPERTIES
    PROCESSORS 8
    TIMEOUT 300)

add_executable(EndpointPredicatesTest EndpointPredicatesTest.c)
target_link_libraries(EndpointPredicatesTest PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(EndpointPredicatesTest PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(EndpointPredicatesTest PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
add_test(NAME perfecthash_unit_tests.EndpointPredicatesTest COMMAND EndpointPredicatesTest)
set_tests_properties(perfecthash_unit_tests.EndpointPredicatesTest PROPERTIES TIMEOUT 120)

add_executable(perfecthash_keys_stats_test KeysStatsTest.c)
target_link_libraries(perfecthash_keys_stats_test PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(perfecthash_keys_stats_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(perfecthash_keys_stats_test PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
add_test(NAME perfecthash_unit_tests.KeysStats32 COMMAND perfecthash_keys_stats_test)
set_tests_properties(perfecthash_unit_tests.KeysStats32 PROPERTIES LABELS fast)

add_executable(perfecthash_list_test RtlListTest.c)
target_link_libraries(perfecthash_list_test PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(perfecthash_list_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(perfecthash_list_test PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
add_test(NAME perfecthash_unit_tests.RtlList COMMAND perfecthash_list_test)
set_tests_properties(perfecthash_unit_tests.RtlList PROPERTIES LABELS fast)

# Link the real file callbacks directly. They are private to the offline DLL.
add_executable(perfecthash_sv_file_test
    SystemVerilogFileTest.c
    "${PERFECTHASH_SRC_DIR}/PerfectHash/Chm01FileWorkCppHeaderOnlyFile.c"
    "${PERFECTHASH_SRC_DIR}/PerfectHash/Chm01FileWorkSystemVerilogFile.c"
    "${PERFECTHASH_SRC_DIR}/PerfectHash/Chm01FileWorkSystemVerilogTestFile.c"
)
target_link_libraries(perfecthash_sv_file_test PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(perfecthash_sv_file_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(perfecthash_sv_file_test PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
add_test(NAME perfecthash_unit_tests.SystemVerilogFileFailure COMMAND perfecthash_sv_file_test)

add_executable(perfecthash_downsize64_test Downsize64Test.c)
target_link_libraries(perfecthash_downsize64_test PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(perfecthash_downsize64_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
if(PERFECTHASH_HAS_ARM64_SVE2_BITPERM)
    target_compile_definitions(perfecthash_downsize64_test PRIVATE PH_HAS_ARM64_SVE2_BITPERM=1)
endif()
target_include_directories(perfecthash_downsize64_test PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
add_test(NAME perfecthash_unit_tests.Downsize64BitPermParity COMMAND perfecthash_downsize64_test)
set_tests_properties(perfecthash_unit_tests.Downsize64BitPermParity PROPERTIES LABELS fast)

if(PERFECTHASH_HAS_RAWDOG_JIT)
    add_executable(perfecthash_rawdog_va_ring_test
        RawDogVaRingTest.cpp
        RawDogCpuFeaturesTest.c
    )
    target_link_libraries(perfecthash_rawdog_va_ring_test PRIVATE
        PerfectHashOnlineCoreStatic GTest::gtest_main)
    target_compile_features(perfecthash_rawdog_va_ring_test PRIVATE cxx_std_17)
    perfecthash_apply_common_definitions(perfecthash_rawdog_va_ring_test)
    target_compile_definitions(perfecthash_rawdog_va_ring_test PRIVATE
        PH_HAS_RAWDOG_JIT)
    if(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS)
        target_compile_definitions(perfecthash_rawdog_va_ring_test PRIVATE
            PH_HAS_RAWDOG_JIT_BLOBS)
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
       CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
        target_compile_definitions(perfecthash_rawdog_va_ring_test PRIVATE
            PH_TEST_PILOT_MMAP)
        target_link_options(perfecthash_rawdog_va_ring_test PRIVATE
            "LINKER:--wrap=mmap" "LINKER:--wrap=mmap64")
    endif()
    add_test(NAME perfecthash_unit_tests.RawDogVaRing
        COMMAND perfecthash_rawdog_va_ring_test)
    set_tests_properties(perfecthash_unit_tests.RawDogVaRing PROPERTIES
        LABELS fast ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
endif()

if(PERFECTHASH_HAS_RAWDOG_JIT AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
   CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    add_executable(perfecthash_pilot_binding_test PilotJitBindingTest.cpp)
    target_link_libraries(perfecthash_pilot_binding_test PRIVATE
        PerfectHashOnlineCore GTest::gtest_main)
    target_compile_features(perfecthash_pilot_binding_test PRIVATE cxx_std_17)
    perfecthash_apply_common_definitions(perfecthash_pilot_binding_test)
    target_link_options(perfecthash_pilot_binding_test PRIVATE
        "LINKER:--export-dynamic")
    add_test(NAME perfecthash_unit_tests.PilotJitBinding
        COMMAND perfecthash_pilot_binding_test)

    add_executable(perfecthash_pilot_protection_test PilotJitProtectionTest.cpp)
    target_link_libraries(perfecthash_pilot_protection_test PRIVATE
        PerfectHashOnlineCoreStatic GTest::gtest_main)
    target_compile_features(perfecthash_pilot_protection_test PRIVATE cxx_std_17)
    perfecthash_apply_common_definitions(perfecthash_pilot_protection_test)
    target_link_options(perfecthash_pilot_protection_test PRIVATE
        "LINKER:--wrap=mprotect")
    if(PERFECTHASH_ARCH_ARM64)
        target_link_options(perfecthash_pilot_protection_test PRIVATE
            "LINKER:--wrap=GraphHasNeon")
    endif()
    add_test(NAME perfecthash_unit_tests.PilotExecuteDenied
        COMMAND perfecthash_pilot_protection_test)
    set_tests_properties(perfecthash_unit_tests.PilotExecuteDenied PROPERTIES
        LABELS fast ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
endif()

# Build the capability check with the library's C settings. C++ flags
# can differ, and the effective instruction set may vary by configuration.
if(PERFECTHASH_IS_LINUX AND PERFECTHASH_ARCH_ARM64 AND PERFECTHASH_HAS_RAWDOG_JIT)
    add_library(perfecthash_pilot_neon_check STATIC PilotJitNeon.c)
    perfecthash_apply_common_settings(perfecthash_pilot_neon_check)
    target_compile_definitions(perfecthash_pilot_neon_check PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
    target_include_directories(perfecthash_pilot_neon_check PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
    foreach(client perfecthash_unit_tests perfecthash_arm64_online_core_tests perfecthash_pilot_protection_test perfecthash_rawdog_va_ring_test)
        if(TARGET ${client})
            target_link_libraries(${client} PRIVATE perfecthash_pilot_neon_check)
        endif()
    endforeach()
endif()

add_executable(perfecthash_pilot_parity_test PilotMphfParityTest.c)
target_link_libraries(perfecthash_pilot_parity_test PRIVATE
    PerfectHashOnlineCoreStatic)
target_include_directories(perfecthash_pilot_parity_test PRIVATE
    "${PERFECTHASH_SRC_DIR}/PerfectHash")
# PerfectHashProject.cmake rejects 32-bit Windows before adding tests.
# The library's /Gz calling convention only affects x86.
add_test(NAME perfecthash_unit_tests.PilotMphfParity
    COMMAND perfecthash_pilot_parity_test)
set_tests_properties(perfecthash_unit_tests.PilotMphfParity PROPERTIES
    LABELS fast ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")

add_executable(perfecthash_pilot_concurrency_test PilotMphfConcurrencyTest.c)
target_link_libraries(perfecthash_pilot_concurrency_test PRIVATE PerfectHashOnlineCoreStatic)
target_compile_definitions(perfecthash_pilot_concurrency_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
target_include_directories(perfecthash_pilot_concurrency_test PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
    target_link_options(perfecthash_pilot_concurrency_test PRIVATE
        "LINKER:--wrap=pthread_create"
        "LINKER:--wrap=posix_memalign"
    )
    target_compile_definitions(perfecthash_pilot_concurrency_test PRIVATE PH_PILOT_TEST_WRAP_POSIX)
endif()
add_test(
    NAME perfecthash_unit_tests.PilotMphfConcurrencyQuick
    COMMAND perfecthash_pilot_concurrency_test --quick
)
set_tests_properties(perfecthash_unit_tests.PilotMphfConcurrencyQuick PROPERTIES LABELS fast)
add_test(
    NAME perfecthash_unit_tests.PilotMphfConcurrency
    COMMAND perfecthash_pilot_concurrency_test
)

option(PERFECTHASH_BUILD_CUDA_CHECKPOINT_EXAMPLE
    "Build the Linux nvCOMP checkpoint example and round-trip test" OFF)
if(PERFECTHASH_BUILD_CUDA_CHECKPOINT_EXAMPLE)
    if(NOT PERFECTHASH_USE_NVCOMP OR NOT TARGET PerfectHashCuda)
        message(FATAL_ERROR
            "The checkpoint example requires PERFECTHASH_USE_CUDA and PERFECTHASH_USE_NVCOMP")
    endif()
    add_subdirectory(
        "${PERFECTHASH_ROOT_DIR}/examples/cpp-cuda-section-checkpoint"
        cuda-section-checkpoint)
endif()

if(PERFECTHASH_HAS_CUDA)
    # These two tests require CPU worker groups and CPU shard dimensions.
    set_tests_properties(
        perfecthash_unit_tests.PilotMphfConcurrencyQuick
        perfecthash_unit_tests.PilotMphfConcurrency
        PROPERTIES ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0"
    )
    if(TARGET PerfectHashCuda AND TARGET CUDA::cudart)
        add_executable(perfecthash_cuda_decompression CudaDecompressionTest.cpp)
        target_compile_features(perfecthash_cuda_decompression PRIVATE cxx_std_17)
        target_include_directories(perfecthash_cuda_decompression PRIVATE
            "${PERFECTHASH_ROOT_DIR}/include")
        target_link_libraries(perfecthash_cuda_decompression PRIVATE
            PerfectHashCuda CUDA::cudart)
        set(decompression_modes auto)
        if(PERFECTHASH_USE_NVCOMP)
            target_compile_definitions(perfecthash_cuda_decompression PRIVATE
                PERFECTHASH_USE_NVCOMP)
            target_include_directories(perfecthash_cuda_decompression PRIVATE
                "${NVCOMP_INCLUDE_DIR}")
            target_link_libraries(perfecthash_cuda_decompression PRIVATE
                ${CMAKE_DL_LIBS})
            list(APPEND decompression_modes sm)

            # Load this fixture by absolute path in a separate process.
            # Its SONAME exercises the same lookup as the production loader.
            add_library(perfecthash_nvcomp_stub SHARED CudaNvcompStub.cpp)
            target_include_directories(perfecthash_nvcomp_stub PRIVATE
                "${NVCOMP_INCLUDE_DIR}")
            target_link_libraries(perfecthash_nvcomp_stub PRIVATE CUDA::cudart)
            set_target_properties(perfecthash_nvcomp_stub PROPERTIES
                OUTPUT_NAME nvcomp SOVERSION 5
                LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/stub")
            foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
                string(TOUPPER "${config}" config_upper)
                set_target_properties(perfecthash_nvcomp_stub PROPERTIES
                    LIBRARY_OUTPUT_DIRECTORY_${config_upper}
                        "${CMAKE_CURRENT_BINARY_DIR}/stub/${config}")
            endforeach()
            add_dependencies(perfecthash_cuda_decompression perfecthash_nvcomp_stub)
            add_test(NAME perfecthash.cuda.decompression.incompatible
                COMMAND perfecthash_cuda_decompression incompatible
                    $<TARGET_FILE:perfecthash_nvcomp_stub>)
            set_tests_properties(perfecthash.cuda.decompression.incompatible
                PROPERTIES SKIP_RETURN_CODE 77 LABELS cuda RESOURCE_LOCK cuda_gpu)
        else()
            list(APPEND decompression_modes absent)
        endif()
        foreach(mode IN LISTS decompression_modes)
            add_test(NAME perfecthash.cuda.decompression.${mode}
                COMMAND perfecthash_cuda_decompression ${mode})
            set_tests_properties(perfecthash.cuda.decompression.${mode}
                PROPERTIES SKIP_RETURN_CODE 77 LABELS cuda RESOURCE_LOCK cuda_gpu)
        endforeach()

        # Exercise both generators even when the parent uses only one.
        if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT CMAKE_CROSSCOMPILING)
            if(CMAKE_GENERATOR MATCHES "^Ninja")
                set(PERFECTHASH_TEST_NINJA "${CMAKE_MAKE_PROGRAM}")
            elseif(NOT WIN32)
                find_program(PERFECTHASH_TEST_NINJA NAMES ninja ninja-build)
            endif()
            if(PERFECTHASH_TEST_NINJA)
                # Carry the native toolchain into both builds without inheriting
                # the parent generator's configuration selection.
                set(PH_SOLVER_TEST_MARKERS "PH_SOLVER_CONTROL;PH_SOLVER_$<CONFIG>")
                set(solver_vars
                    PH_SOLVER_TEST_MARKERS
                    CMAKE_TOOLCHAIN_FILE
                    CMAKE_SYSROOT CMAKE_SYSROOT_COMPILE CMAKE_SYSROOT_LINK
                    CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_CUDA_HOST_COMPILER)
                foreach(lang IN ITEMS C CXX CUDA)
                    list(APPEND solver_vars
                        CMAKE_${lang}_COMPILER_ARG1
                        CMAKE_${lang}_COMPILER_TARGET
                        CMAKE_${lang}_COMPILER_EXTERNAL_TOOLCHAIN
                        CMAKE_${lang}_COMPILER_LAUNCHER)
                endforeach()
                foreach(kind IN ITEMS C CXX CUDA EXE_LINKER SHARED_LINKER MODULE_LINKER)
                    list(APPEND solver_vars CMAKE_${kind}_FLAGS
                        CMAKE_${kind}_FLAGS_DEBUG CMAKE_${kind}_FLAGS_RELEASE
                        CMAKE_${kind}_FLAGS_RELWITHDEBINFO)
                endforeach()
                list(APPEND solver_vars ${CMAKE_TRY_COMPILE_PLATFORM_VARIABLES})
                list(REMOVE_DUPLICATES solver_vars)
                # Values can contain CMake list separators and generator
                # expressions that must be evaluated by the child generator.
                set(solver_toolchain "${CMAKE_CURRENT_BINARY_DIR}/solver-toolchain.txt")
                file(WRITE "${solver_toolchain}" "")
                foreach(var IN LISTS solver_vars)
                    if(DEFINED ${var} AND NOT "${${var}}" MATCHES "\\$<TARGET_")
                        string(HEX "${${var}}" solver_value)
                        file(APPEND "${solver_toolchain}" "${var}=${solver_value}\n")
                    endif()
                endforeach()
                foreach(generator IN ITEMS "Ninja" "Ninja Multi-Config")
                    string(TOLOWER "${generator}" suffix)
                    string(REPLACE " " "-" suffix "${suffix}")
                    set(test_name "perfecthash.cuda.cmake.solver-${suffix}")
                    add_test(
                        NAME ${test_name}
                        COMMAND ${Python3_EXECUTABLE} -B
                            "${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_solver_build.py"
                            "${CMAKE_COMMAND}" "${PERFECTHASH_ROOT_DIR}"
                            "${generator}" "${CMAKE_CUDA_COMPILER}"
                            "${solver_toolchain}"
                            "-DCMAKE_MAKE_PROGRAM=${PERFECTHASH_TEST_NINJA}"
                            "-DCUDAToolkit_ROOT=${CUDAToolkit_LIBRARY_ROOT}"
                    )
                    set_tests_properties(${test_name} PROPERTIES
                        LABELS "cuda" TIMEOUT 600 PROCESSORS 2
                        ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")
                endforeach()
            endif()
        endif()

        # A static client exercises plugin discovery without preloading
        # the plugin or the CUDA runtime.
        add_executable(perfecthash_cuda_pilot_loader PilotMphfCudaLoader.cpp)
        target_link_libraries(perfecthash_cuda_pilot_loader PRIVATE
            PerfectHashOnlineCoreStatic)
        target_compile_features(perfecthash_cuda_pilot_loader PRIVATE cxx_std_17)
        perfecthash_apply_common_definitions(perfecthash_cuda_pilot_loader)
        add_test(NAME perfecthash.cuda.pilot_loader
                 COMMAND perfecthash_cuda_pilot_loader)
        set_tests_properties(perfecthash.cuda.pilot_loader PROPERTIES
            LABELS "cuda"
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=1;CUDA_VISIBLE_DEVICES=-1"
        )

        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.3")
            add_subdirectory(
                "${PERFECTHASH_ROOT_DIR}/examples/cpp-cuda-device-view-join-remap"
                cuda-join-remap)
        endif()

        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.2")
            add_executable(perfecthash_cuda_pilot_device
                PilotDeviceBuildTests.cu)
            perfecthash_apply_cuda_settings(perfecthash_cuda_pilot_device)
            set_target_properties(perfecthash_cuda_pilot_device PROPERTIES
                CUDA_RUNTIME_LIBRARY Shared
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
            target_link_libraries(perfecthash_cuda_pilot_device PRIVATE
                PerfectHashCuda CUDA::cudart)
            add_test(NAME perfecthash.cuda.pilot_device
                     COMMAND perfecthash_cuda_pilot_device)
            set_tests_properties(perfecthash.cuda.pilot_device PROPERTIES
                LABELS "cuda" RESOURCE_LOCK "cuda_gpu" SKIP_RETURN_CODE 77)

            add_executable(perfecthash_cuda_pilot_persistence
                CudaPilotPersistence.cu)
            perfecthash_apply_cuda_settings(perfecthash_cuda_pilot_persistence)
            set_target_properties(perfecthash_cuda_pilot_persistence PROPERTIES
                CUDA_RUNTIME_LIBRARY Shared
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
            target_link_libraries(perfecthash_cuda_pilot_persistence PRIVATE
                PerfectHashCuda CUDA::cudart)
            add_test(NAME perfecthash.cuda.pilot_persistence
                     COMMAND perfecthash_cuda_pilot_persistence)
            set_tests_properties(perfecthash.cuda.pilot_persistence PROPERTIES
                LABELS "cuda" RESOURCE_LOCK "cuda_gpu" SKIP_RETURN_CODE 77)
        endif()

        add_executable(perfecthash_cuda_gf2_retrieval
            PerfectHashGf2RetrievalCudaTest.cu)
        perfecthash_apply_cuda_settings(perfecthash_cuda_gf2_retrieval)
        target_link_libraries(perfecthash_cuda_gf2_retrieval PRIVATE CUDA::cudart)
        set_target_properties(perfecthash_cuda_gf2_retrieval PROPERTIES
            CUDA_RUNTIME_LIBRARY Shared
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
        add_test(NAME perfecthash.cuda.gf2_retrieval
                 COMMAND perfecthash_cuda_gf2_retrieval)
        add_test(NAME perfecthash.cuda.gf2_retrieval_recovery
                 COMMAND perfecthash_cuda_gf2_retrieval --error-recovery)
        set_tests_properties(perfecthash.cuda.gf2_retrieval
                             perfecthash.cuda.gf2_retrieval_recovery PROPERTIES
            LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77)

        add_executable(perfecthash_cuda_device_view_test
            PerfectHashCudaDeviceViewTest.cu)
        perfecthash_apply_cuda_settings(perfecthash_cuda_device_view_test)
        target_link_libraries(perfecthash_cuda_device_view_test PRIVATE
            PerfectHash CUDA::cudart)
        set_target_properties(perfecthash_cuda_device_view_test PROPERTIES
            CUDA_RUNTIME_LIBRARY Shared
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED YES)
        add_test(NAME perfecthash.cuda.device_view
                 COMMAND perfecthash_cuda_device_view_test)
        set_tests_properties(perfecthash.cuda.device_view PROPERTIES
            LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")

        add_executable(perfecthash_cuda_pilot_tests PilotMphfCudaTests.cpp)
        target_compile_features(perfecthash_cuda_pilot_tests PRIVATE cxx_std_17)
        if(MSVC)
            target_compile_options(perfecthash_cuda_pilot_tests PRIVATE /Zc:preprocessor)
        endif()
        target_include_directories(perfecthash_cuda_pilot_tests PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHashCuda"
        )
        # Older FindCUDAToolkit modules omit CUDA 13's nested CCCL headers
        # when compiling a C++ source with the host compiler.
        foreach(cuda_include IN LISTS CUDAToolkit_INCLUDE_DIRS)
            if(EXISTS "${cuda_include}/cccl/cub/version.cuh")
                target_include_directories(perfecthash_cuda_pilot_tests SYSTEM PRIVATE
                    "${cuda_include}/cccl"
                )
            endif()
        endforeach()
        target_link_libraries(perfecthash_cuda_pilot_tests PRIVATE
            PerfectHash PerfectHashCuda CUDA::cudart
        )
        perfecthash_apply_common_definitions(perfecthash_cuda_pilot_tests)
        add_test(NAME perfecthash.cuda.pilot_mphf
                 COMMAND perfecthash_cuda_pilot_tests)
        add_test(NAME perfecthash.cuda.pilot_mphf_recovery
                 COMMAND perfecthash_cuda_pilot_tests --error-recovery)
        add_test(NAME perfecthash.cuda.pilot_mphf_batch
                 COMMAND perfecthash_cuda_pilot_tests --batch)
        set_tests_properties(perfecthash.cuda.pilot_mphf
                             perfecthash.cuda.pilot_mphf_batch
                             perfecthash.cuda.pilot_mphf_recovery PROPERTIES
            LABELS "cuda"
            RESOURCE_LOCK "cuda_gpu"
            SKIP_RETURN_CODE 77
        )
    endif()

    add_executable(perfecthash_cuda_best_graph_test GraphCuBestGraphTest.c)
    target_link_libraries(perfecthash_cuda_best_graph_test PRIVATE PerfectHashOnlineCoreStatic)
    target_compile_definitions(perfecthash_cuda_best_graph_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
    target_include_directories(perfecthash_cuda_best_graph_test PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
    add_test(NAME perfecthash.cuda.best-graph-ownership COMMAND perfecthash_cuda_best_graph_test)
    set_tests_properties(perfecthash.cuda.best-graph-ownership PROPERTIES LABELS "cuda")

    if(TARGET CUDA::cudart)
        add_library(perfecthash_cuda_test_device OBJECT CudaTestDevice.cu)
        perfecthash_apply_cuda_settings(perfecthash_cuda_test_device)
        set_target_properties(perfecthash_cuda_test_device PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
        target_sources(perfecthash_unit_tests PRIVATE
            $<TARGET_OBJECTS:perfecthash_cuda_test_device>)
        target_compile_definitions(perfecthash_unit_tests PRIVATE PH_TEST_CUDA_SOLVE)
        if(TARGET CUDA::cudart_static)
            target_link_libraries(perfecthash_unit_tests PRIVATE CUDA::cudart_static)
        else()
            target_link_libraries(perfecthash_unit_tests PRIVATE CUDA::cudart)
        endif()

        add_executable(perfecthash_cuda_solve_failure_test
            CudaSolveFailureTest.c $<TARGET_OBJECTS:perfecthash_cuda_test_device>)
        target_link_libraries(perfecthash_cuda_solve_failure_test PRIVATE
            PerfectHashOnlineCoreStatic CUDA::cudart)
        target_compile_definitions(perfecthash_cuda_solve_failure_test PRIVATE
            _PERFECT_HASH_INTERNAL_BUILD
            "PH_TEST_STATIC_CUDART=$<BOOL:$<TARGET_PROPERTY:PerfectHashCuda,PERFECTHASH_CUDA_STATIC_RUNTIME>>")
        target_include_directories(perfecthash_cuda_solve_failure_test PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHash")
        add_dependencies(perfecthash_cuda_solve_failure_test PerfectHashCuda)
        if(UNIX)
            set_property(TARGET perfecthash_cuda_solve_failure_test APPEND
                PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:PerfectHashCuda>")
        endif()
        add_test(NAME perfecthash.cuda.online_solve_failure
            COMMAND perfecthash_cuda_solve_failure_test)
        add_test(NAME perfecthash.cuda.online_solve_budget
            COMMAND perfecthash_cuda_solve_failure_test --budget)
        add_test(NAME perfecthash.cuda.online_solve_caller_error
            COMMAND perfecthash_cuda_solve_failure_test --caller-error)
        set_tests_properties(perfecthash.cuda.online_solve_failure
            perfecthash.cuda.online_solve_caller_error
            perfecthash.cuda.online_solve_budget PROPERTIES
            LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77)
        set_tests_properties(perfecthash.cuda.online_solve_budget PROPERTIES
            ENVIRONMENT "PERFECT_HASH_ONLINE_MAX_CONCURRENCY=2")

        add_executable(perfecthash_cuda_endpoint_coverage_test
            CudaEndpointCoverageTest.c $<TARGET_OBJECTS:perfecthash_cuda_test_device>)
        target_link_libraries(perfecthash_cuda_endpoint_coverage_test PRIVATE
            PerfectHashOnlineCoreStatic CUDA::cudart)
        target_compile_definitions(perfecthash_cuda_endpoint_coverage_test PRIVATE
            _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(perfecthash_cuda_endpoint_coverage_test PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHash")
        add_dependencies(perfecthash_cuda_endpoint_coverage_test PerfectHashCuda)
        if(UNIX)
            set_property(TARGET perfecthash_cuda_endpoint_coverage_test APPEND
                PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:PerfectHashCuda>")
        endif()
        add_test(NAME perfecthash.cuda.endpoint-coverage
            COMMAND perfecthash_cuda_endpoint_coverage_test)
        set_tests_properties(perfecthash.cuda.endpoint-coverage PROPERTIES
            LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77 TIMEOUT 300)

        add_executable(perfecthash_cuda_subset_shortlist_test
            CudaSubsetShortlistTest.c
            $<TARGET_OBJECTS:perfecthash_cuda_test_device>)
        target_link_libraries(perfecthash_cuda_subset_shortlist_test PRIVATE
            PerfectHashOnlineCoreStatic CUDA::cudart)
        target_compile_definitions(perfecthash_cuda_subset_shortlist_test PRIVATE
            _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(perfecthash_cuda_subset_shortlist_test PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHash")
        add_dependencies(perfecthash_cuda_subset_shortlist_test PerfectHashCuda)
        if(UNIX)
            set_property(TARGET perfecthash_cuda_subset_shortlist_test APPEND
                PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:PerfectHashCuda>")
        endif()
        add_test(NAME perfecthash.cuda.subset-shortlist
            COMMAND perfecthash_cuda_subset_shortlist_test)
        add_test(NAME perfecthash.cuda.subset-caller-error
            COMMAND perfecthash_cuda_subset_shortlist_test --caller-error)
        set_tests_properties(perfecthash.cuda.subset-shortlist
            perfecthash.cuda.subset-caller-error PROPERTIES
            LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77 TIMEOUT 300)
        set_tests_properties(perfecthash.cuda.subset-caller-error PROPERTIES
            ENVIRONMENT "PH_VERIFY_CUDA_BATCH=0")

        add_executable(perfecthash_cuda_coverage_test GraphCuCoverageTest.c)
        target_link_libraries(perfecthash_cuda_coverage_test PRIVATE
            PerfectHashOnlineCoreStatic PerfectHashCuda CUDA::cudart)
        target_compile_definitions(perfecthash_cuda_coverage_test PRIVATE _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(perfecthash_cuda_coverage_test PRIVATE "${PERFECTHASH_SRC_DIR}/PerfectHash")
        add_test(NAME perfecthash.cuda.coverage COMMAND perfecthash_cuda_coverage_test)
        set_tests_properties(perfecthash.cuda.coverage PROPERTIES
            LABELS "cuda" RESOURCE_LOCK "cuda_gpu" SKIP_RETURN_CODE 77)

        add_executable(perfecthash_cuda_link64_context CudaLink64ContextTest.c)
        target_link_libraries(perfecthash_cuda_link64_context PRIVATE
            PerfectHashOnlineCoreStatic PerfectHashCuda)
        target_compile_definitions(perfecthash_cuda_link64_context PRIVATE
            _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(perfecthash_cuda_link64_context PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHash")
        add_test(NAME perfecthash.cuda.link64.context
            COMMAND perfecthash_cuda_link64_context)
        set_tests_properties(perfecthash.cuda.link64.context PROPERTIES
            LABELS "cuda" ENVIRONMENT "PH_CUDA_LINK64=1")

        add_executable(perfecthash_cuda_link64_test CudaLink64Test.c)
        # Like the CLI, the C test links to a library with a C++ runtime.
        set_target_properties(perfecthash_cuda_link64_test PROPERTIES
            LINKER_LANGUAGE CXX)
        target_link_libraries(perfecthash_cuda_link64_test PRIVATE
            PerfectHashCuda CUDA::cudart)
        target_compile_definitions(perfecthash_cuda_link64_test PRIVATE
            _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(perfecthash_cuda_link64_test PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHashCuda")
        add_test(NAME perfecthash.cuda.link64
            COMMAND perfecthash_cuda_link64_test)
        set_tests_properties(perfecthash.cuda.link64 PROPERTIES
            LABELS "cuda" RESOURCE_LOCK "cuda_gpu" SKIP_RETURN_CODE 77
            TIMEOUT 900)

        add_executable(perfecthash_cuda_contraction_test
            CudaLink64ContractionTest.cu)
        target_link_libraries(perfecthash_cuda_contraction_test PRIVATE
            PerfectHashCuda CUDA::cudart)
        target_compile_definitions(perfecthash_cuda_contraction_test PRIVATE
            _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(perfecthash_cuda_contraction_test PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHashCuda")
        add_test(NAME perfecthash.cuda.link64.contraction
            COMMAND perfecthash_cuda_contraction_test)
        set_tests_properties(perfecthash.cuda.link64.contraction PROPERTIES
            LABELS "cuda" RESOURCE_LOCK "cuda_gpu" SKIP_RETURN_CODE 77
            TIMEOUT 300)

        # Benchmark for the Link64 solver and the locality helpers.  It
        # is built with the tests and run by hand, apart from one small
        # screen run that keeps its verdict readback honest.
        add_executable(perfecthash_cuda_link64_bench CudaLink64Bench.c)
        set_target_properties(perfecthash_cuda_link64_bench PROPERTIES
            OUTPUT_NAME PhCudaLink64Bench
            LINKER_LANGUAGE CXX)
        target_link_libraries(perfecthash_cuda_link64_bench PRIVATE
            PerfectHashCuda CUDA::cudart)
        target_compile_definitions(perfecthash_cuda_link64_bench PRIVATE
            _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(perfecthash_cuda_link64_bench PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHashCuda")
        add_test(NAME perfecthash.cuda.link64.bench-screen-16
            COMMAND perfecthash_cuda_link64_bench --Keys=16
                --Variants=screen,screen-global --Rounds=2)
        set_tests_properties(perfecthash.cuda.link64.bench-screen-16 PROPERTIES
            LABELS "cuda" RESOURCE_LOCK "cuda_gpu" SKIP_RETURN_CODE 77
            TIMEOUT 300)

        # Both Link64 clients are C and keep their declarations at the
        # top of each block, as the locality helpers do.
        if(NOT MSVC)
            target_compile_options(perfecthash_cuda_link64_test PRIVATE
                -Werror=declaration-after-statement)
            target_compile_options(perfecthash_cuda_link64_bench PRIVATE
                -Werror=declaration-after-statement)
        endif()

        # Three solves in one process, with batch validation on for the
        # second only: Link64 must step aside for exactly that one.
        add_executable(perfecthash_cuda_link64_replay_test
            CudaLink64ReplayTest.c
            $<TARGET_OBJECTS:perfecthash_cuda_test_device>)
        target_link_libraries(perfecthash_cuda_link64_replay_test PRIVATE
            PerfectHashOnlineCoreStatic CUDA::cudart)
        target_compile_definitions(perfecthash_cuda_link64_replay_test PRIVATE
            _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(perfecthash_cuda_link64_replay_test PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHash")
        add_dependencies(perfecthash_cuda_link64_replay_test PerfectHashCuda)
        if(UNIX)
            set_property(TARGET perfecthash_cuda_link64_replay_test APPEND
                PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:PerfectHashCuda>")
        endif()
        add_test(NAME perfecthash.cuda.link64.replay
            COMMAND perfecthash_cuda_link64_replay_test)
        set_tests_properties(perfecthash.cuda.link64.replay PROPERTIES
            LABELS "cuda" RESOURCE_LOCK "cuda_gpu" SKIP_RETURN_CODE 77
            TIMEOUT 300)

        set(stale_cuda_dir "${CMAKE_CURRENT_BINARY_DIR}/stale-cuda-plugin")
        add_library(perfecthash_stale_cuda_plugin SHARED StaleCudaPlugin.c)
        add_executable(perfecthash_stale_cuda_plugin_client StaleCudaPluginClient.c)
        foreach(kind RUNTIME LIBRARY ARCHIVE)
            set_target_properties(
                perfecthash_stale_cuda_plugin
                perfecthash_stale_cuda_plugin_client
                PROPERTIES ${kind}_OUTPUT_DIRECTORY "${stale_cuda_dir}")
            foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
                string(TOUPPER "${config}" config_upper)
                set_target_properties(
                    perfecthash_stale_cuda_plugin
                    perfecthash_stale_cuda_plugin_client
                    PROPERTIES ${kind}_OUTPUT_DIRECTORY_${config_upper}
                        "${stale_cuda_dir}/${config}")
            endforeach()
        endforeach()
        set_target_properties(perfecthash_stale_cuda_plugin PROPERTIES
            OUTPUT_NAME PerfectHashCuda)
        target_link_libraries(perfecthash_stale_cuda_plugin_client PRIVATE
            PerfectHashOnlineCoreStatic)
        target_compile_definitions(perfecthash_stale_cuda_plugin_client PRIVATE
            _PERFECT_HASH_INTERNAL_BUILD)
        target_include_directories(perfecthash_stale_cuda_plugin_client PRIVATE
            "${PERFECTHASH_SRC_DIR}/PerfectHash")
        add_dependencies(perfecthash_stale_cuda_plugin_client
            perfecthash_stale_cuda_plugin)
        if(NOT WIN32)
            target_link_options(perfecthash_stale_cuda_plugin_client PRIVATE
                "LINKER:-rpath,$<TARGET_FILE_DIR:perfecthash_stale_cuda_plugin>")
            if(UNIX AND NOT APPLE)
                target_link_options(perfecthash_stale_cuda_plugin_client PRIVATE
                    "LINKER:--disable-new-dtags")
            endif()
        endif()
        add_test(NAME perfecthash.cuda.stale_plugin
            COMMAND perfecthash_stale_cuda_plugin_client)
        set_tests_properties(perfecthash.cuda.stale_plugin PROPERTIES
            LABELS "cuda"
            RESOURCE_LOCK "cuda_gpu"
            SKIP_RETURN_CODE 77)
        if(NOT WIN32 AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.22")
            set_tests_properties(perfecthash.cuda.stale_plugin PROPERTIES
                ENVIRONMENT_MODIFICATION
                    "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:perfecthash_stale_cuda_plugin>")
        endif()
    endif()

    add_executable(perfecthash_cuda_threshold2_bitset_tests
        PerfectHashCudaThreshold2BitsetTests.cu
    )

    perfecthash_apply_cuda_settings(perfecthash_cuda_threshold2_bitset_tests)

    if(CUDAToolkit_FOUND)
        target_link_libraries(
            perfecthash_cuda_threshold2_bitset_tests
            PRIVATE
                CUDA::cudart
        )
    endif()

    set_target_properties(perfecthash_cuda_threshold2_bitset_tests PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES
    )

    add_test(
        NAME perfecthash.cuda.threshold2_bitset
        COMMAND $<TARGET_FILE:perfecthash_cuda_threshold2_bitset_tests>
    )

    set_tests_properties(
        perfecthash.cuda.threshold2_bitset
        PROPERTIES
            LABELS "cuda"
            RESOURCE_LOCK "cuda_gpu"
    )

    # Share the precompiled oracle without making the PTX test depend on NVRTC.
    if(TARGET CUDA::cudart AND
       (TARGET CUDA::nvrtc OR CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.3"))
        add_library(perfecthash_test_aot OBJECT PerfectHashOnlineJitCudaAot.cu)
        perfecthash_apply_cuda_settings(perfecthash_test_aot)
        target_link_libraries(perfecthash_test_aot PRIVATE PerfectHash CUDA::cudart)
        set_target_properties(perfecthash_test_aot PROPERTIES
            CUDA_RUNTIME_LIBRARY Shared CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    endif()

    if(TARGET CUDA::cudart AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.3")
        target_sources(perfecthash_cuda_ptx_emit_tests PRIVATE
            $<TARGET_OBJECTS:perfecthash_test_aot>
            $<TARGET_OBJECTS:perfecthash_cuda_test_device>)
        target_compile_definitions(perfecthash_cuda_ptx_emit_tests PRIVATE PH_TEST_CUDA_PTX)
        target_link_libraries(perfecthash_cuda_ptx_emit_tests PRIVATE CUDA::cudart)
        # CHM02 loads the solver plugin dynamically at table creation.
        if(TARGET PerfectHashCuda)
            add_dependencies(perfecthash_cuda_ptx_emit_tests PerfectHashCuda)
        endif()
        add_test(NAME perfecthash.cuda.ptx COMMAND perfecthash_cuda_ptx_emit_tests --gpu)
        add_test(NAME perfecthash.cuda.ptx_reuse
            COMMAND perfecthash_cuda_ptx_emit_tests --gpu-reuse)
        set_tests_properties(perfecthash.cuda.ptx perfecthash.cuda.ptx_reuse
            PROPERTIES LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77
            TIMEOUT 600 ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")

        # Compile each distinct image once with the selected toolkit. Pass
        # paths as argument vectors and keep the corpus private to this run.
        # Recheck the chosen toolkit after a build directory is reused.
        set(PERFECTHASH_TEST_PTXAS "" CACHE FILEPATH
            "Optional ptxas override for the offline PTX test")
        if(PERFECTHASH_TEST_PTXAS)
            set(_ph_test_ptxas "${PERFECTHASH_TEST_PTXAS}")
        else()
            unset(_ph_test_ptxas CACHE)
            find_program(_ph_test_ptxas ptxas HINTS "${CUDAToolkit_BIN_DIR}" NO_DEFAULT_PATH)
        endif()
        if(_ph_test_ptxas AND NOT CMAKE_CROSSCOMPILING)
            set(ph_cubin_test "${CMAKE_CURRENT_BINARY_DIR}/test_ptx_cubins.py")
            file(WRITE "${ph_cubin_test}" [=[
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
import concurrent.futures
import pathlib
import re
import subprocess
import sys
import tempfile

exe, ptxas = sys.argv[1:]
device = subprocess.run([exe, "--gpu-arch"], stdout=subprocess.PIPE, text=True)
if device.returncode:
    sys.exit(device.returncode)
ordinal, arch = device.stdout.strip().split()
if int(arch[3:]) < 70:
    print(f"Skipping offline cubins. {arch} is below sm_70.")
    sys.exit(77)
targets = subprocess.check_output([ptxas, "--help"], text=True)
if arch not in re.findall(r"\bsm_[0-9]+\b", targets):
    print(f"Skipping offline cubins. {ptxas} does not support {arch}.")
    sys.exit(77)

def assemble(source):
    subprocess.run([ptxas, "-arch=" + arch, str(source),
                    "-o", str(source.with_suffix(".cubin"))], check=True)

with tempfile.TemporaryDirectory(dir=".") as directory:
    options = ["--sm70"] if int(arch[3:]) < 80 else []
    subprocess.run([exe, "--emit-reuse", directory, *options], check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(assemble, pathlib.Path(directory).glob("*.ptx")))
    sys.exit(subprocess.call([exe, "--gpu-cubin", directory, ordinal, arch]))
]=])
            add_test(NAME perfecthash.cuda.ptx_cubin
                COMMAND "${Python3_EXECUTABLE}" -B "${ph_cubin_test}"
                        "$<TARGET_FILE:perfecthash_cuda_ptx_emit_tests>" "${_ph_test_ptxas}")
            set_tests_properties(perfecthash.cuda.ptx_cubin PROPERTIES
                LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77
                TIMEOUT 600 ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
        endif()
    endif()

    set(_ph_nvrtc_include "")
    foreach(_ph_cuda_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
        if(EXISTS "${_ph_cuda_inc}/nvrtc.h")
            set(_ph_nvrtc_include "${_ph_cuda_inc}")
            break()
        endif()
    endforeach()

    if(CUDAToolkit_FOUND AND TARGET CUDA::nvrtc AND _ph_nvrtc_include)
        add_executable(perfecthash_online_jit_cuda_runtime_tests
            PerfectHashOnlineJitCudaRuntimeTests.cpp
            $<TARGET_OBJECTS:perfecthash_test_aot>
            $<TARGET_OBJECTS:perfecthash_cuda_test_device>
        )
        target_include_directories(perfecthash_online_jit_cuda_runtime_tests
            PRIVATE
                ${CUDAToolkit_INCLUDE_DIRS}
        )
        target_link_libraries(perfecthash_online_jit_cuda_runtime_tests
            PRIVATE
                PerfectHash
                CUDA::nvrtc
                CUDA::cudart
                ${CMAKE_DL_LIBS}
        )
        # NVRTC needs the toolkit's device-side C++ headers for the views.
        foreach(_ph_cccl IN ITEMS "${_ph_nvrtc_include}/cccl" "${_ph_nvrtc_include}")
            if(EXISTS "${_ph_cccl}/cuda/std/type_traits")
                target_compile_definitions(perfecthash_online_jit_cuda_runtime_tests
                    PRIVATE
                        PH_TEST_INCLUDE="${PROJECT_SOURCE_DIR}/include"
                        PH_TEST_CCCL_INCLUDE="${_ph_cccl}"
                )
                break()
            endif()
        endforeach()
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.2")
            target_compile_definitions(perfecthash_online_jit_cuda_runtime_tests
                PRIVATE PH_NVRTC_HAS_ARCH_QUERY=1
            )
        endif()
        if(CMAKE_CXX_COMPILER)
            target_compile_definitions(perfecthash_online_jit_cuda_runtime_tests
                PRIVATE PH_TEST_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
            )
        endif()
        if(CUDAToolkit_NVCC_EXECUTABLE)
            target_compile_definitions(perfecthash_online_jit_cuda_runtime_tests
                PRIVATE PH_TEST_NVCC_COMPILER="${CUDAToolkit_NVCC_EXECUTABLE}"
            )
        endif()
        perfecthash_apply_cuda_settings(perfecthash_online_jit_cuda_runtime_tests)
        set_target_properties(perfecthash_online_jit_cuda_runtime_tests PROPERTIES
            CUDA_RUNTIME_LIBRARY Shared
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED YES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED YES
        )
        add_test(
            NAME perfecthash.cuda.online_jit_runtime
            COMMAND $<TARGET_FILE:perfecthash_online_jit_cuda_runtime_tests>
        )
        set_tests_properties(
            perfecthash.cuda.online_jit_runtime
            PROPERTIES
                LABELS "cuda"
                RESOURCE_LOCK "cuda_gpu"
                SKIP_RETURN_CODE 77
        )
    endif()
endif()

set(TEST_KEYS_FILE "${PERFECTHASH_ROOT_DIR}/keys/HologramWorld-31016.keys")
set(TEST_KEYS_DIR "${PERFECTHASH_ROOT_DIR}/keys")
set(TEST_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/cli-out")

if(TARGET PerfectHashCreateExe AND TARGET PerfectHashBulkCreateExe)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(perfecthash_chm01_file_failure
            Chm01FileFailure.c
            "${PERFECTHASH_SRC_DIR}/PerfectHashCreateExe/PerfectHashCreateExe.c")
        perfecthash_apply_common_settings(perfecthash_chm01_file_failure)
        set_target_properties(perfecthash_chm01_file_failure PROPERTIES
            ENABLE_EXPORTS TRUE LINKER_LANGUAGE CXX)
        target_link_libraries(perfecthash_chm01_file_failure PRIVATE
            PerfectHash ${CMAKE_DL_LIBS} Threads::Threads)
        add_test(NAME perfecthash.cli.chm01.file_failure
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/check_chm01_file_failure.py
                $<TARGET_FILE:perfecthash_chm01_file_failure>)
        set_tests_properties(perfecthash.cli.chm01.file_failure PROPERTIES TIMEOUT 60)
    endif()

    add_test(
        NAME perfecthash.cli.exit_codes
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cli_exit_codes.py
            $<TARGET_FILE:PerfectHashCreateExe> $<TARGET_FILE:PerfectHashBulkCreateExe>
    )

    # These Python drivers execute the target programs directly.
    if(NOT CMAKE_CROSSCOMPILING)
        if(WIN32 AND MSVC AND PERFECTHASH_ARCH_X86_64)
            foreach(mode IN ITEMS Create BulkCreate)
                string(TOLOWER "${mode}" name)
                add_test(
                    NAME perfecthash.cli.msbuild.${name}
                    COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/check_cli_msbuild.py
                        $<TARGET_FILE:PerfectHash${mode}Exe> ${TEST_KEYS_FILE} ${name}
                )
                set_tests_properties(perfecthash.cli.msbuild.${name}
                    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
            endforeach()
        endif()

        add_test(
            NAME perfecthash.cli.solve-exhaustion
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/check_cli_solve_exhaustion.py
                $<TARGET_FILE:PerfectHashCreateExe>
                $<TARGET_FILE:PerfectHashBulkCreateExe>
                ${TEST_KEYS_FILE}
        )

        add_test(
            NAME perfecthash.cli.text-keys
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cli_text_keys.py
                $<TARGET_FILE:PerfectHashCreateExe> $<TARGET_FILE:PerfectHashBulkCreateExe>
                ${PERFECTHASH_ROOT_DIR}/data
        )

        if(UNIX AND CMAKE_AR)
            find_program(PERFECTHASH_TEST_MAKE NAMES gmake make)
            if(PERFECTHASH_TEST_MAKE)
                execute_process(COMMAND "${PERFECTHASH_TEST_MAKE}" --version
                                OUTPUT_VARIABLE make_version ERROR_QUIET)
                if(make_version MATCHES "GNU Make")
                    add_test(
                        NAME perfecthash.cli.static-archive
                        COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_CURRENT_SOURCE_DIR}/check_cli_static_archive.py
                            $<TARGET_FILE:PerfectHashCreateExe> ${PERFECTHASH_TEST_MAKE}
                            ${CMAKE_C_COMPILER} ${CMAKE_AR}
                    )
                endif()
            endif()
        endif()

        add_test(
            NAME perfecthash.cli.regeneration
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cli_regeneration.py
                $<TARGET_FILE:PerfectHashCreateExe>
        )
    endif()

    add_test(
        NAME perfecthash.cli.nofileio
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cli_nofileio.py
            $<TARGET_FILE:PerfectHashCreateExe> $<TARGET_FILE:PerfectHashBulkCreateExe>
    )

    add_test(
        NAME perfecthash.cli.binary-only
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cli_binary_only.py
            $<TARGET_FILE:PerfectHashCreateExe> $<TARGET_FILE:PerfectHashBulkCreateExe>
            $<$<TARGET_EXISTS:PerfectHashLLVM>:--jit>
    )

    add_test(
        NAME perfecthash.cli.usage
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_usage_in_sync.py
            $<TARGET_FILE:PerfectHashCreateExe>
            $<BOOL:${PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS}>
    )

    if(TARGET PerfectHashLLVM)
        # Parallel solves hash through the LLVM hash JIT, one set of seeds per graph.
        add_test(
            NAME perfecthash.cli.hash_jit
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cli_hash_jit.py
                $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE}
        )
        # Twenty-two solves in one test (5 parallel + 3 single-worker x 2 pairs across 2 widths).
        set_tests_properties(perfecthash.cli.hash_jit PROPERTIES TIMEOUT 900)
    endif()

    add_test(
        NAME perfecthash.cli.create
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/create
            -DTEST_ARGS=Chm01|MultiplyShiftR|And|1
            -DTEST_FLAGS=--NoFileIo
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_test.cmake
    )

    add_test(
        NAME perfecthash.cli.create.assigned16-boundary
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/assigned16-boundary
            -DTEST_PYTHON=${Python3_EXECUTABLE}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_assigned16_boundary_test.cmake
    )

    add_test(
        NAME perfecthash.cli.bulk
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashBulkCreateExe>
            -DTEST_KEYS=${TEST_KEYS_DIR}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/bulk
            -DTEST_ARGS=Chm01|MultiplyShiftR|And|1
            -DTEST_FLAGS=--Quiet|--NoFileIo
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_test.cmake
    )

    if(NOT CMAKE_CROSSCOMPILING)
        find_program(YOSYS_EXECUTABLE yosys)
        if(YOSYS_EXECUTABLE)
            add_test(
                NAME perfecthash.cli.codegen.systemverilog.memory
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/check_systemverilog_memory.py
                    $<TARGET_FILE:PerfectHashCreateExe> "${YOSYS_EXECUTABLE}"
            )
        endif()
    endif()

    find_program(VERILATOR_EXECUTABLE verilator)
    if(NOT DEFINED VERILATOR_ROOT)
        set(VERILATOR_ROOT "$ENV{VERILATOR_ROOT}")
    endif()
    if(VERILATOR_EXECUTABLE)
        set(_ph_version_cmd "${VERILATOR_EXECUTABLE}" --version)
        if(VERILATOR_ROOT)
            list(PREPEND _ph_version_cmd "${CMAKE_COMMAND}" -E env
                "VERILATOR_ROOT=${VERILATOR_ROOT}")
        endif()
        execute_process(COMMAND ${_ph_version_cmd} OUTPUT_VARIABLE _ph_version
            ERROR_QUIET TIMEOUT 10 RESULT_VARIABLE _ph_version_status)
        if(NOT _ph_version_status EQUAL 0 OR
           NOT _ph_version MATCHES "Verilator ([0-9]+[.][0-9]+)" OR
           CMAKE_MATCH_1 VERSION_LESS 5.020)
            message(STATUS "Skipping HDL checks. Verilator 5.020 or newer is required.")
            set(VERILATOR_EXECUTABLE "")
        endif()
    endif()
    if(TARGET PerfectHashR11 AND NOT CMAKE_CROSSCOMPILING)
        set(_r11_test ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/check_r11.py
            $<TARGET_FILE:PerfectHashR11>)
        if(TARGET PerfectHashR11Cuda)
            add_executable(perfecthash_r11_cuda R11CudaTest.cu
                $<TARGET_OBJECTS:PerfectHashR11Cuda>)
            perfecthash_apply_cuda_settings(perfecthash_r11_cuda)
            target_include_directories(perfecthash_r11_cuda PRIVATE
                "${PERFECTHASH_SRC_DIR}/PerfectHashR11"
                "${PERFECTHASH_SRC_DIR}/PerfectHashCuda")
            set_target_properties(perfecthash_r11_cuda PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
            if(NOT TARGET CUDA::cudart_static)
                set_property(TARGET perfecthash_r11_cuda PROPERTY
                    CUDA_RUNTIME_LIBRARY Shared)
                if(PERFECTHASH_IS_LINUX)
                    set_property(TARGET perfecthash_r11_cuda APPEND PROPERTY
                        BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")
                elseif(TARGET PerfectHashCudaRuntime)
                    add_dependencies(perfecthash_r11_cuda PerfectHashCudaRuntime)
                endif()
            endif()
            add_test(NAME perfecthash.cuda.r11
                COMMAND ${_r11_test} --cuda $<TARGET_FILE:perfecthash_r11_cuda>)
            set_tests_properties(perfecthash.cuda.r11 PROPERTIES
                LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77)
        endif()
        add_test(NAME perfecthash.cli.r11 COMMAND ${_r11_test} --no-cuda)
        set_tests_properties(perfecthash.cli.r11 PROPERTIES
            ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")
        if(VERILATOR_EXECUTABLE)
            add_test(NAME perfecthash.cli.codegen.systemverilog.r11
                COMMAND ${_r11_test} --verilator "${VERILATOR_EXECUTABLE}")
            if(VERILATOR_ROOT)
                set_tests_properties(perfecthash.cli.codegen.systemverilog.r11
                    PROPERTIES ENVIRONMENT "VERILATOR_ROOT=${VERILATOR_ROOT}")
            endif()
        endif()
    endif()
    if(TARGET PerfectHashLut6 AND NOT CMAKE_CROSSCOMPILING)
        set(_lut6_test ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/check_lut6_index.py
            $<TARGET_FILE:PerfectHashLut6>)
        add_test(NAME perfecthash.cli.lut6 COMMAND ${_lut6_test})
        if(YOSYS_EXECUTABLE)
            list(APPEND _lut6_test --yosys "${YOSYS_EXECUTABLE}")
        endif()
        if(VERILATOR_EXECUTABLE)
            list(APPEND _lut6_test --verilator "${VERILATOR_EXECUTABLE}")
        endif()
        if(VERILATOR_EXECUTABLE OR YOSYS_EXECUTABLE)
            add_test(NAME perfecthash.cli.codegen.systemverilog.lut6
                COMMAND ${_lut6_test})
        endif()
        if(VERILATOR_EXECUTABLE AND VERILATOR_ROOT)
            set_tests_properties(perfecthash.cli.codegen.systemverilog.lut6
                PROPERTIES ENVIRONMENT "VERILATOR_ROOT=${VERILATOR_ROOT}")
        endif()
    endif()
    string(REPLACE ";" "|" _ph_test_emu "${CMAKE_CROSSCOMPILING_EMULATOR}")
    set(_ph_codegen_args
        "-DTEST_PYTHON=${Python3_EXECUTABLE}"
        "-DTEST_CARGO=${CARGO_EXECUTABLE}"
        "-DTEST_VERILATOR=${VERILATOR_EXECUTABLE}"
        "-DTEST_VERILATOR_ROOT=${VERILATOR_ROOT}"
        "-DTEST_CROSSCOMPILING=${CMAKE_CROSSCOMPILING}"
        "-DTEST_CROSSCOMPILING_EMULATOR=${_ph_test_emu}"
        "-DTEST_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DTEST_CXX_COMPILER_ARG1=${CMAKE_CXX_COMPILER_ARG1}"
        "-DTEST_BUILD_CONFIG=$<CONFIG>"
    )

    add_test(
        NAME perfecthash.cli.codegen
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/codegen
            -DTEST_DIRECT_MAKE=ON
            -DTEST_ARGS=Chm01|MultiplyShiftR|And|1
            -DTEST_FLAGS=--Quiet
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_codegen_test.cmake
    )

    # Keep output paths short enough for the generated MSBuild projects.
    function(add_key_codegen_test tag mode hash)
        string(JOIN "|" flags --Quiet ${ARGN})
        if(mode STREQUAL "unsorted")
            set(format binary)
        else()
            set(format text)
        endif()
        add_test(
            NAME perfecthash.cli.codegen.${format}.${mode}.${hash}.${tag}
            COMMAND ${CMAKE_COMMAND}
                -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
                -DTEST_KEY_MODE=${mode}
                -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/t-${tag}
                -DTEST_ARGS=Chm01|${hash}|And|1
                -DTEST_FLAGS=${flags}
                ${_ph_codegen_args}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_codegen_test.cmake
        )
    endfunction()
    add_key_codegen_test(u unsorted MultiplyShiftRX --SkipKeysVerification)
    add_key_codegen_test(b byte MultiplyShiftR --KeySizeInBytes=1)
    add_key_codegen_test(bf full_byte MultiplyShiftRX --KeySizeInBytes=1)
    add_key_codegen_test(s short MultiplyShiftRX --KeySizeInBytes=2)
    add_key_codegen_test(i downsized MultiplyShiftRX --IndexOnly
                          --ValueSizeInBytes=8)
    # Exercise both disjoint layouts with every 32-bit hash after
    # projecting sparse 64-bit inputs. Keep output directories short.
    set(hash_id 0)
    foreach(hash MultiplyShiftR MultiplyShiftRX Mulshrolate2RX Mulshrolate4RX
                 XorShiftMultiplyRX MultiplyXorShiftMultiplyRX)
        math(EXPR hash_id "${hash_id} + 1")
        add_key_codegen_test(dp${hash_id} downsized ${hash} --UseBipartiteGraph)
        add_key_codegen_test(df${hash_id} downsized ${hash} --UseFastRange
                              --DoNotTryUseHash16Impl)
    endforeach()
    add_key_codegen_test(d3 downsized Mulshrolate2RX --DoNotTryUseHash16Impl)
    add_key_codegen_test(d5 downsized XorShiftMultiplyRX --KeySizeInBytes=8)
    foreach(id R RX)
        set(hash MultiplyShift${id})
        add_key_codegen_test(n${id} native ${hash} --DisableImplicitKeyDownsizing)
        add_key_codegen_test(p${id} native ${hash} --DisableImplicitKeyDownsizing
                              --UseBipartiteGraph --DoNotTryUseHash16Impl)
        add_key_codegen_test(f${id} native ${hash} --DisableImplicitKeyDownsizing
                              --UseFastRange --ValueSizeInBytes=8)
    endforeach()

    add_test(
        NAME perfecthash.cli.codegen.shortlist
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-tune
            -DTEST_ARGS=Chm01|MultiplyShiftR|And|1
            -DTEST_FLAGS=--Quiet|--TuneBestGraph|--Rng=Philox43210|--RngSeed=0x2021050819811025|--FixedAttempts=128|--TableElements=262144
            -DTEST_TUNED_OUTPUT=ON
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.xorshiftmultiplyrx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-xsmrx
            -DTEST_ARGS=Chm01|XorShiftMultiplyRX|And|1
            -DTEST_FLAGS=--Quiet
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.mulshrolate2rx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/codegen-mulshrolate2rx
            -DTEST_ARGS=Chm01|Mulshrolate2RX|And|1
            -DTEST_FLAGS=--Quiet
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.multiplyxorshiftmultiplyrx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-mxsmrx
            -DTEST_ARGS=Chm01|MultiplyXorShiftMultiplyRX|And|1
            -DTEST_FLAGS=--Quiet
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.mulshrolate4rx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/codegen-mulshrolate4rx
            -DTEST_ARGS=Chm01|Mulshrolate4RX|And|1
            -DTEST_FLAGS=--Quiet
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.multiplyshiftrx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/codegen-multiplyshiftrx
            -DTEST_ARGS=Chm01|MultiplyShiftRX|And|1
            -DTEST_EXPECT_FIXED_ELEMENTS=ON
            -DTEST_FLAGS=--Quiet|--MaxSolveAttempts=1000|--TableElements=131072
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.bipartite
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-bp-32769
            -DTEST_HASH=Mulshrolate4RX
            -DTEST_MODE_FLAG=--UseBipartiteGraph
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.bipartite.assigned16
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-bp-16k-ms4
            -DTEST_KEY_COUNT=16000
            -DTEST_HASH=Mulshrolate4RX
            -DTEST_EXPECT_ASSIGNED16=ON
            -DTEST_MODE_FLAG=--UseBipartiteGraph
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.bipartite.xorshiftmultiplyrx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-bp-16k-xsm
            -DTEST_KEY_COUNT=16000
            -DTEST_HASH=XorShiftMultiplyRX
            -DTEST_EXPECT_ASSIGNED16=ON
            -DTEST_MODE_FLAG=--UseBipartiteGraph
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.bipartite.multiplyxorshiftmultiplyrx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-bp-16k-mxsm
            -DTEST_KEY_COUNT=16000
            -DTEST_HASH=MultiplyXorShiftMultiplyRX
            -DTEST_EXPECT_ASSIGNED16=ON
            -DTEST_MODE_FLAG=--UseBipartiteGraph
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    foreach(_ph_hash IN ITEMS MultiplyShiftR MultiplyShiftRX Mulshrolate2RX)
        string(TOLOWER "${_ph_hash}" _ph_tag)
        set(_ph_direct "")
        if(_ph_hash MATCHES "^MultiplyShiftR")
            set(_ph_direct "-DTEST_DIRECT64=$<TARGET_FILE:perfecthash_sv_file_test>")
        endif()
        add_test(
            NAME perfecthash.cli.codegen.bipartite.${_ph_tag}
            COMMAND ${CMAKE_COMMAND}
                -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
                -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/bp-${_ph_tag}
                -DTEST_KEY_COUNT=1025
                -DTEST_HASH=${_ph_hash}
                -DTEST_MODE_FLAG=--UseBipartiteGraph
                ${_ph_direct}
                ${_ph_codegen_args}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
        )
    endforeach()

    add_test(
        NAME perfecthash.cli.codegen.fastrange.mulshrolate2rx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-fr-ms2rx
            -DTEST_KEY_COUNT=1025
            -DTEST_HASH=Mulshrolate2RX
            -DTEST_MODE_FLAG=--UseFastRange
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.fastrange.multiplyshiftr
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-fr-msr
            -DTEST_KEY_COUNT=1025
            -DTEST_HASH=MultiplyShiftR
            -DTEST_EXPECT_ASSIGNED16=ON
            -DTEST_MODE_FLAG=--UseFastRange
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.fastrange.multiplyshiftrx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-fr-msrx
            -DTEST_KEY_COUNT=1025
            -DTEST_HASH=MultiplyShiftRX
            -DTEST_EXPECT_ASSIGNED32=ON
            -DTEST_MODE_FLAG=--UseFastRange
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.fastrange
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-fr-32769
            -DTEST_HASH=Mulshrolate4RX
            -DTEST_EXPECT_ASSIGNED16_HYBRID=ON
            -DTEST_MODE_FLAG=--UseFastRange
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.fastrange.xorshiftmultiplyrx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-fr-32769-xsm
            -DTEST_HASH=XorShiftMultiplyRX
            -DTEST_EXPECT_ASSIGNED16_HYBRID=ON
            -DTEST_MODE_FLAG=--UseFastRange
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.fastrange.multiplyxorshiftmultiplyrx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-fr-32769-mxsm
            -DTEST_HASH=MultiplyXorShiftMultiplyRX
            -DTEST_EXPECT_ASSIGNED16_HYBRID=ON
            -DTEST_MODE_FLAG=--UseFastRange
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.fastrange.assigned16
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-fr-16k-ms4
            -DTEST_KEY_COUNT=16000
            -DTEST_HASH=Mulshrolate4RX
            -DTEST_EXPECT_ASSIGNED16=ON
            -DTEST_MODE_FLAG=--UseFastRange
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    add_test(
        NAME perfecthash.cli.codegen.fastrange.assigned16.xorshiftmultiplyrx
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-fr-16k-xsm
            -DTEST_KEY_COUNT=16000
            -DTEST_HASH=XorShiftMultiplyRX
            -DTEST_EXPECT_ASSIGNED16=ON
            -DTEST_MODE_FLAG=--UseFastRange
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    # Use the configured CUDA toolchain even if nvcc is outside PATH.
    set(_ph_cuda_cache "")
    if(PERFECTHASH_HAS_CUDA AND NOT CMAKE_CROSSCOMPILING)
        set(_ph_cuda_cache "${CMAKE_CURRENT_BINARY_DIR}/asym_cuda.cmake")
        file(WRITE "${_ph_cuda_cache}" "# Generated CUDA cache for native codegen tests\n")
        foreach(_ph_var IN ITEMS CMAKE_CUDA_COMPILER CMAKE_CUDA_HOST_COMPILER
                                 CMAKE_CUDA_ARCHITECTURES CUDAToolkit_ROOT)
            if(NOT "${${_ph_var}}" STREQUAL "")
                file(APPEND "${_ph_cuda_cache}"
                    "set(${_ph_var} [==[${${_ph_var}}]==] CACHE STRING \"\")\n")
            endif()
        endforeach()
    endif()

    # Keep both the directory and key stem short for Windows object paths.
    set(_ph_case 0)
    foreach(_ph_hash IN ITEMS MultiplyShiftR MultiplyShiftRX Mulshrolate2RX
                              Mulshrolate4RX XorShiftMultiplyRX MultiplyXorShiftMultiplyRX)
        string(TOLOWER "${_ph_hash}" _ph_tag)
        foreach(_ph_key_bytes IN ITEMS 4 8)
            foreach(_ph_width IN ITEMS 16 32)
                math(EXPR _ph_case "${_ph_case} + 1")
                set(_ph_count 2049)
                set(_ph_expect "ASSIGNED${_ph_width}")
                # Exercise real +33-line skew and hybrid 16-bit table output.
                if(_ph_case EQUAL 1)
                    set(_ph_count 37001)
                    set(_ph_expect ASSIGNED16_HYBRID)
                elseif(_ph_case EQUAL 2)
                    set(_ph_count 19001)
                endif()
                add_test(
                    NAME perfecthash.cli.codegen.asym.${_ph_tag}.k${_ph_key_bytes}.a${_ph_width}
                    COMMAND ${CMAKE_COMMAND}
                        -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
                        -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/a${_ph_case}
                        -DTEST_KEY_COUNT=${_ph_count}
                        -DTEST_EXPECT_ASYMMETRIC=ON
                        "-DTEST_CUDA_CACHE=${_ph_cuda_cache}"
                        -DTEST_KEY_BYTES=${_ph_key_bytes}
                        -DTEST_HASH=${_ph_hash}
                        -DTEST_EXPECT_${_ph_expect}=ON
                        "-DTEST_MODE_FLAG=--FastRangeBank1Ratio=0.45|--FastRangeBank2Ratio=2.45"
                        ${_ph_codegen_args}
                        -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
                )
            endforeach()
        endforeach()
    endforeach()

    # A 2 MiB second bank activates the 32-key batch prefetch loop.
    add_test(
        NAME perfecthash.cli.codegen.asym.prefetch
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/ap
            -DTEST_HASH=Mulshrolate4RX
            -DTEST_KEY_COUNT=65
            -DTEST_KEY_BYTES=8
            -DTEST_EXPECT_ASSIGNED32=ON
            -DTEST_EXPECT_ASYMMETRIC=ON
            -DTEST_BATCH_ONLY=ON
            "-DTEST_MODE_FLAG=--FastRangeBank1Elements=64|--FastRangeBank2Elements=524288"
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_bipartite_fastrange_codegen_test.cmake
    )

    set(_ph_test_target_arch "unknown")
    if(PERFECTHASH_ARCH_X86_64)
        set(_ph_test_target_arch "x86_64")
    elseif(PERFECTHASH_ARCH_ARM64)
        set(_ph_test_target_arch "arm64")
    endif()
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
        list(LENGTH CMAKE_OSX_ARCHITECTURES _ph_osx_arch_count)
        if(_ph_osx_arch_count EQUAL 1)
            if(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
                set(_ph_test_target_arch "x86_64")
            elseif(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
                set(_ph_test_target_arch "arm64")
            endif()
        else()
            set(_ph_test_target_arch "universal")
        endif()
        unset(_ph_osx_arch_count)
    endif()
    string(REPLACE ";" "|" _ph_test_osx_arch "${CMAKE_OSX_ARCHITECTURES}")
    set(_ph_test_tc_vars_file "${CMAKE_CURRENT_BINARY_DIR}/downsized64_toolchain_vars.cmake")
    file(WRITE "${_ph_test_tc_vars_file}" "# Auto-generated toolchain and cross-target settings\n")
    set(_ph_forward_nonempty_vars
        CMAKE_CONFIGURATION_TYPES
        CMAKE_C_COMPILER_ARG1
        CMAKE_CXX_COMPILER_ARG1
        CMAKE_C_COMPILER_TARGET
        CMAKE_CXX_COMPILER_TARGET
        CMAKE_C_COMPILER_LAUNCHER
        CMAKE_CXX_COMPILER_LAUNCHER
        CMAKE_SYSROOT
        CMAKE_SYSROOT_COMPILE
        CMAKE_SYSROOT_LINK
        CMAKE_OSX_SYSROOT
        CMAKE_OSX_DEPLOYMENT_TARGET
        CMAKE_C_COMPILER_EXTERNAL_TOOLCHAIN
        CMAKE_CXX_COMPILER_EXTERNAL_TOOLCHAIN
    )
    if(CMAKE_CROSSCOMPILING)
        list(PREPEND _ph_forward_nonempty_vars CMAKE_SYSTEM_NAME CMAKE_SYSTEM_PROCESSOR)
    endif()
    list(REMOVE_DUPLICATES _ph_forward_nonempty_vars)
    foreach(_ph_plat_var IN LISTS _ph_forward_nonempty_vars)
        if(DEFINED ${_ph_plat_var} AND NOT "${${_ph_plat_var}}" STREQUAL "")
            if("${${_ph_plat_var}}" MATCHES "\\$<TARGET_")
                continue()
            endif()
            string(REPLACE "\\" "\\\\" _ph_plat_val "${${_ph_plat_var}}")
            string(REPLACE "\"" "\\\"" _ph_plat_val "${_ph_plat_val}")
            string(REPLACE "$" "\\$" _ph_plat_val "${_ph_plat_val}")
            file(APPEND "${_ph_test_tc_vars_file}"
                "set(${_ph_plat_var} \"${_ph_plat_val}\" CACHE STRING \"\" FORCE)\n"
            )
            unset(_ph_plat_val)
        endif()
    endforeach()
    unset(_ph_forward_nonempty_vars)

    set(_ph_forward_defined_vars
        CMAKE_C_STANDARD_INCLUDE_DIRECTORIES
        CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES
        CMAKE_C_STANDARD_LIBRARIES
        CMAKE_CXX_STANDARD_LIBRARIES
        CMAKE_C_FLAGS
        CMAKE_CXX_FLAGS
        CMAKE_EXE_LINKER_FLAGS
        CMAKE_SHARED_LINKER_FLAGS
        CMAKE_MODULE_LINKER_FLAGS
        ${CMAKE_TRY_COMPILE_PLATFORM_VARIABLES}
    )
    set(_ph_forward_cfgs ${CMAKE_CONFIGURATION_TYPES} ${CMAKE_BUILD_TYPE} Debug Release RelWithDebInfo MinSizeRel)
    list(REMOVE_DUPLICATES _ph_forward_cfgs)
    foreach(_ph_fcfg IN LISTS _ph_forward_cfgs)
        if(NOT "${_ph_fcfg}" STREQUAL "")
            string(TOUPPER "${_ph_fcfg}" _ph_fcfg_upper)
            list(APPEND _ph_forward_defined_vars
                "CMAKE_C_FLAGS_${_ph_fcfg_upper}"
                "CMAKE_CXX_FLAGS_${_ph_fcfg_upper}"
                "CMAKE_EXE_LINKER_FLAGS_${_ph_fcfg_upper}"
                "CMAKE_SHARED_LINKER_FLAGS_${_ph_fcfg_upper}"
            )
            unset(_ph_fcfg_upper)
        endif()
    endforeach()
    unset(_ph_forward_cfgs)
    list(REMOVE_DUPLICATES _ph_forward_defined_vars)
    foreach(_ph_plat_var IN LISTS _ph_forward_defined_vars)
        if(DEFINED ${_ph_plat_var})
            if("${${_ph_plat_var}}" MATCHES "\\$<TARGET_")
                continue()
            endif()
            string(REPLACE "\\" "\\\\" _ph_plat_val "${${_ph_plat_var}}")
            string(REPLACE "\"" "\\\"" _ph_plat_val "${_ph_plat_val}")
            string(REPLACE "$" "\\$" _ph_plat_val "${_ph_plat_val}")
            file(APPEND "${_ph_test_tc_vars_file}"
                "set(${_ph_plat_var} \"${_ph_plat_val}\" CACHE STRING \"\" FORCE)\n"
            )
            unset(_ph_plat_val)
        endif()
    endforeach()
    unset(_ph_forward_defined_vars)

    foreach(_ph_ds64_entry
            "perfecthash.cli.codegen.downsized64|Mulshrolate2RX|ms2rx"
            "perfecthash.cli.codegen.downsized64.xorshiftmultiplyrx|XorShiftMultiplyRX|xsmrx"
            "perfecthash.cli.codegen.downsized64.multiplyxorshiftmultiplyrx|MultiplyXorShiftMultiplyRX|mxsmrx")
        string(REPLACE "|" ";" _ph_ds64_parts "${_ph_ds64_entry}")
        list(GET _ph_ds64_parts 0 _ph_ds64_name)
        list(GET _ph_ds64_parts 1 _ph_ds64_hash)
        list(GET _ph_ds64_parts 2 _ph_ds64_tag)
        add_test(
            NAME ${_ph_ds64_name}
            COMMAND ${CMAKE_COMMAND}
                -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
                -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cg-ds64-${_ph_ds64_tag}-$<CONFIG>
                -DTEST_HASH=${_ph_ds64_hash}
                -DTEST_PYTHON=${Python3_EXECUTABLE}
                "-DTEST_VERILATOR=${VERILATOR_EXECUTABLE}"
                "-DTEST_VERILATOR_ROOT=${VERILATOR_ROOT}"
                -DTEST_GENERATOR=${CMAKE_GENERATOR}
                -DTEST_GENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}
                -DTEST_GENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}
                -DTEST_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
                -DTEST_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
                -DTEST_TOOLCHAIN_VARS_FILE=${_ph_test_tc_vars_file}
                -DTEST_C_COMPILER=${CMAKE_C_COMPILER}
                -DTEST_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                -DTEST_CXX_COMPILER_ID=${CMAKE_CXX_COMPILER_ID}
                -DTEST_C_COMPILER_TARGET=${CMAKE_C_COMPILER_TARGET}
                -DTEST_CXX_COMPILER_TARGET=${CMAKE_CXX_COMPILER_TARGET}
                -DTEST_SYSROOT=${CMAKE_SYSROOT}
                -DTEST_SYSROOT_COMPILE=${CMAKE_SYSROOT_COMPILE}
                -DTEST_SYSROOT_LINK=${CMAKE_SYSROOT_LINK}
                -DTEST_OSX_ARCHITECTURES=${_ph_test_osx_arch}
                -DTEST_TARGET_ARCH=${_ph_test_target_arch}
                -DTEST_TARGET_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}
                -DTEST_CROSSCOMPILING=${CMAKE_CROSSCOMPILING}
                -DTEST_CROSSCOMPILING_EMULATOR=${_ph_test_emu}
                -DTEST_BUILD_CONFIG=$<CONFIG>
                -DTEST_REQUIRE_ACCEL_BUILD=$<BOOL:${PERFECTHASH_REQUIRE_ARM64_SVE2_BITPERM_BUILD}>
                -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_downsized64_codegen_test.cmake
        )
        set_tests_properties(
            ${_ph_ds64_name}
            PROPERTIES
                SKIP_REGULAR_EXPRESSION "PH_CTEST_SKIPPED:"
        )
    endforeach()
    unset(_ph_ds64_entry)
    unset(_ph_ds64_parts)
    unset(_ph_ds64_name)
    unset(_ph_ds64_hash)
    unset(_ph_ds64_tag)
    unset(_ph_test_tc_vars_file)
    unset(_ph_test_emu)
    unset(_ph_test_osx_arch)
    unset(_ph_test_target_arch)

    add_test(
        NAME perfecthash.fast.cli.create
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/fast-create
            -DTEST_ARGS=Chm01|Mulshrolate4RX|And|1
            -DTEST_FLAGS=--NoFileIo
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_test.cmake
    )

    add_test(
        NAME perfecthash.fast.cli.bulk
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashBulkCreateExe>
            -DTEST_KEYS=${TEST_KEYS_DIR}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/fast-bulk
            -DTEST_ARGS=Chm01|Mulshrolate4RX|And|1
            -DTEST_FLAGS=--Quiet|--NoFileIo
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_test.cmake
    )

    add_test(
        NAME perfecthash.fast.cli.codegen
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
            -DTEST_KEYS=${TEST_KEYS_FILE}
            -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/fast-codegen
            -DTEST_ARGS=Chm01|Mulshrolate4RX|And|1
            -DTEST_FLAGS=--Quiet
            ${_ph_codegen_args}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_codegen_test.cmake
    )

    if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
        get_property(_ph_codegen_tests DIRECTORY PROPERTY TESTS)
        list(FILTER _ph_codegen_tests INCLUDE REGEX "^perfecthash[.](fast[.])?cli[.]codegen([.]|$)")
        set_tests_properties(${_ph_codegen_tests} PROPERTIES
            SKIP_REGULAR_EXPRESSION "PH_CTEST_SKIPPED:")
        unset(_ph_codegen_tests)
    endif()

    set_tests_properties(
        perfecthash.fast.cli.create
        perfecthash.fast.cli.bulk
        perfecthash.fast.cli.codegen
        PROPERTIES
            LABELS fast
    )

    if(PERFECTHASH_HAS_CUDA)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING AND
               Python3_VERSION VERSION_GREATER_EQUAL "3.10")
                add_test(
                    NAME perfecthash.cuda.chm02.bulk-sharded
                    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_bulk_create_sharded.py
                        $<TARGET_FILE:PerfectHashBulkCreateExe> ${TEST_KEYS_FILE}
                        $<TARGET_FILE_DIR:PerfectHash>
                )
                set_tests_properties(perfecthash.cuda.chm02.bulk-sharded PROPERTIES
                    LABELS "cuda" RESOURCE_LOCK "cuda_gpu" SKIP_RETURN_CODE 77)
            endif()

            # Export the test override for the shared library's verify callback.
            add_executable(perfecthash_cuda_file_failure
                CudaFileFailure.c
                "${PERFECTHASH_SRC_DIR}/PerfectHashCreateExe/PerfectHashCreateExe.c")
            perfecthash_apply_common_settings(perfecthash_cuda_file_failure)
            set_target_properties(perfecthash_cuda_file_failure PROPERTIES
                ENABLE_EXPORTS TRUE LINKER_LANGUAGE CXX)
            target_link_libraries(perfecthash_cuda_file_failure PRIVATE
                PerfectHash ${CMAKE_DL_LIBS})
            set(chm02_file_fault $<TARGET_FILE:perfecthash_cuda_file_failure>)

            add_test(
                NAME perfecthash.cuda.driver-library-names
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_driver_names.py
                    $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE} $<TARGET_FILE:PerfectHash>
            )
            set_tests_properties(perfecthash.cuda.driver-library-names PROPERTIES
                LABELS "cuda"
                RESOURCE_LOCK "cuda_gpu"
            )
        endif()

        add_test(
            NAME perfecthash.cuda.chm02.hologram.nofileio
            COMMAND ${CMAKE_COMMAND}
                -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
                -DTEST_KEYS=${TEST_KEYS_FILE}
                -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cuda-chm02-hologram-nofileio
                "-DTEST_FLAGS=--NoFileIo"
                -DREQUIRE_GPU_ASSIGN=1
                -DREQUIRE_GPU_ORDER_VALID=1
                -DREQUIRE_GPU_VERIFY=1
                -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_chm02_cuda_known_seed_test.cmake
        )

        add_test(
            NAME perfecthash.cuda.chm02.device-selection
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_device_selection.py
                $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE}
        )
        set_tests_properties(perfecthash.cuda.chm02.device-selection PROPERTIES
            LABELS "cuda"
            RESOURCE_LOCK "cuda_gpu"
            SKIP_RETURN_CODE 77
        )

        add_test(
            NAME perfecthash.cuda.chm02.hologram.fileio
            COMMAND ${CMAKE_COMMAND}
                -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
                -DTEST_KEYS=${TEST_KEYS_FILE}
                -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cuda-chm02-hologram-fileio
                -DREQUIRE_GPU_ASSIGN=1
                -DREQUIRE_GPU_ORDER_VALID=1
                -DREQUIRE_GPU_VERIFY=1
                -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_chm02_cuda_known_seed_test.cmake
        )

        add_test(
            NAME perfecthash.cuda.chm02.hologram.nondebug
            COMMAND ${CMAKE_COMMAND}
                -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
                -DTEST_KEYS=${TEST_KEYS_FILE}
                -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cuda-chm02-hologram-nondebug
                "-DTEST_FLAGS=--NoFileIo"
                -DTEST_ENABLE_DEBUG=0
                -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_chm02_cuda_known_seed_test.cmake
        )

        add_test(
            NAME perfecthash.cuda.chm02.generated33000.nofileio
            COMMAND ${CMAKE_COMMAND}
                -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
                -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cuda-chm02-generated33000-nofileio
                -DTEST_PYTHON=${Python3_EXECUTABLE}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_chm02_cuda_generated_33000_test.cmake
        )

        foreach(width IN ITEMS 16 32)
            add_test(
                NAME perfecthash.cuda.chm02.retained-graph.assigned${width}
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_retained_graph.py
                    $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE} ${width}
            )
            add_test(
                NAME perfecthash.cuda.chm02.retained-graph.mixed.assigned${width}
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_retained_graph.py
                    $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE} ${width} --mixed
            )
            set_tests_properties(perfecthash.cuda.chm02.retained-graph.mixed.assigned${width}
                PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()

        add_test(
            NAME perfecthash.cuda.chm02.retained-graph.skip-verify
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_retained_graph.py
                $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE} 16 --skip-verify
        )
        add_test(
            NAME perfecthash.cuda.chm02.retained-graph.xorshiftmultiplyrx
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_retained_graph.py
                $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE} 16 --hash XorShiftMultiplyRX
        )
        add_test(
            NAME perfecthash.cuda.chm02.retained-graph.key-subset
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_retained_graph.py
                $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE} 32 --subset
        )
        add_test(
            NAME perfecthash.cuda.chm02.key-subset-fallback
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_retained_graph.py
                $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE} 16 --small-fallback
        )
        add_test(
            NAME perfecthash.cuda.chm02.perf-surface
            COMMAND ${CMAKE_COMMAND}
                -DTEST_EXE=$<TARGET_FILE:PerfectHashCreateExe>
                -DTEST_KEYS=${TEST_KEYS_FILE}
                -DTEST_OUTPUT=${TEST_OUTPUT_DIR}/cuda-chm02-perf-surface
                -DTEST_PYTHON=${Python3_EXECUTABLE}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_chm02_cuda_perf_benchmark.cmake
        )

        add_test(
            NAME perfecthash.cuda.cmake.arch-default
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_arch_default.py
                ${CMAKE_COMMAND}
                ${PERFECTHASH_ROOT_DIR}
                ${CMAKE_C_COMPILER}
                ${CMAKE_CXX_COMPILER}
                "${CMAKE_CUDA_COMPILER}"
                "${CMAKE_GENERATOR}"
                "$<TARGET_EXISTS:CUDA::nvJitLink>"
                "${CUDAToolkit_BIN_DIR}"
        )
        add_test(
            NAME perfecthash.cuda.chm02.bipartite-fastrange-fixed
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_chm02_fastrange_peeling.py
                $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE}
                $<TARGET_FILE:PerfectHashBulkCreateExe> ${chm02_file_fault}
        )

        add_test(
            NAME perfecthash.cuda.chm02.best-graph
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_chm02_best_graph.py
                --exe $<TARGET_FILE:PerfectHashCreateExe>
                --library-dir $<TARGET_FILE_DIR:PerfectHash>
        )

        # The default Link64 path must fail the same attempts and pick the same
        # seeds as the peel, and its saved tables must index every key.
        add_test(
            NAME perfecthash.cuda.chm02.link64
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_chm02_link64.py
                --exe $<TARGET_FILE:PerfectHashCreateExe>
                --library-dir $<TARGET_FILE_DIR:PerfectHash>
        )
        set_tests_properties(perfecthash.cuda.chm02.link64 PROPERTIES
            TIMEOUT 900)

        # Exercise the CLI and on-disk result as well as the online oracle.
        # The old fixture treated adjacent budgets and a shifted probe
        # window as exclusions. They now have the same replay contract.
        set(ph_subset_test "${CMAKE_CURRENT_BINARY_DIR}/test_subset_refill.py")
        file(WRITE "${ph_subset_test}" [=[
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

exe, fixture = sys.argv[1:]
driver = (ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else
          ctypes.CDLL("libcuda.so.1"))
device, coop = ctypes.c_int(), ctypes.c_int()
if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0) or
        driver.cuDeviceGetAttribute(ctypes.byref(coop), 95, device)):
    raise RuntimeError("Cannot determine cooperative launch support")

env = {k: v for k, v in os.environ.items()
       if k not in ("PH_DEBUG_CUDA_CHM02", "PH_VERIFY_CUDA_BATCH")
       and not k.startswith("PH_FORCE_CUDA_")}

def solve(budget, *flags, start=0, exhaust=False):
    output = Path(tempfile.mkdtemp(dir=root))
    probes = struct.unpack_from("<512I", data, start * 4)
    report = output / "results.jsonl"
    subprocess.run([
        exe, keys, output, "Chm02", "MultiplyShiftRX", "And", "1",
        "--CuConcurrency=1", "--TableElements=131072",
        "--DoNotTryUseHash16Impl", "--FindBestGraph", "--Rng=Philox43210",
        "--RngSeed=50903", "--CuRngSeed=50903", f"--FixedAttempts={budget}",
        "--BestCoverageType=LowestGpuSectorsThenCacheLines",
        "--KeysSubset=" + ",".join(map(str, probes)), "--BinaryOnly",
        f"--JsonOutput={report}", *flags,
    ], env=env, check=True, timeout=120)
    with report.open(encoding="utf-8") as stream:
        row, = map(json.loads, stream)
    expected = "PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION" if exhaust else "S_OK"
    if (row["table_create_result"] != expected or
            row["solution_found"] is not (expected == "S_OK")):
        raise AssertionError((budget, flags, row["table_create_result"]))
    solutions = row["number_of_solutions_found"]
    attempts = row["attempts"]
    if (type(solutions) is not int or type(attempts) is not int or
            type(row["new_best_graph_count"]) is not int or
            type(row["predicted_attempts"]) is not int or
            type(row["solutions_found_ratio"]) not in (int, float) or
            not isinstance(row["seeds"], list)):
        raise AssertionError(row)
    if exhaust:
        if attempts != budget or solutions or row["seeds"] != []:
            raise AssertionError((attempts, solutions))
        return
    table, = output.rglob("*.pht1")
    assignment = table.read_bytes()
    if len(assignment) != 131072 * 4:
        raise AssertionError(len(assignment))
    if not flags and coop.value and (solutions != 1 or
            row["solutions_found_ratio"] or row["predicted_attempts"]):
        raise AssertionError("Expected one winner without a feasibility estimate")
    if row["new_best_graph_count"] < 1 or len(row["seeds"]) != 3:
        raise AssertionError(row)
    winner = (attempts, row["attempt_that_found_best_graph"],
              row["best_coverage_value"], row["number_of_used_cache_lines"],
              *row["seeds"])
    if any(type(value) is not int for value in winner):
        raise AssertionError((winner, solutions))
    return winner, assignment, solutions

with tempfile.TemporaryDirectory() as root:
    data = Path(fixture).read_bytes()
    keys = Path(root) / "World.keys"
    keys.write_bytes(data)
    # The 2048-draw winner follows 64 failed draws across 20-row packets.
    for budget, start in ((2048, 0), (8192, 0), (2047, 0), (8193, 0), (2048, 1)):
        winner, table, count = solve(budget, start=start)
        ordered, reference, total = solve(budget, "--BestCoverageAttempts=1",
                                          start=start)
        if winner != ordered or winner[0] != budget or table != reference:
            raise AssertionError((budget, start, winner, ordered))
        if total <= 1 or (not coop.value and count != total):
            raise AssertionError((budget, start, count, total))
        if budget == 2048 and not start and (total != 183 or winner != (
                2048, 1479, 923, 890, 1295368949, 1360251397, 4623)):
            raise AssertionError((winner, total))
        if budget == 8192 and winner[:4] != (8192, 4870, 770, 690):
            raise AssertionError(winner)
    target, _, _ = solve(2048, "--BestCoverageTargetValue=1024")
    if target[:4] != (45, 45, 1012, 971):
        raise AssertionError(target)
    keys.write_bytes(data[:-4] + data[-8:-4])
    solve(2049, "--SkipKeysVerification", exhaust=True)
]=])
        add_test(
            NAME perfecthash.cuda.chm02.subset-refill
            COMMAND ${Python3_EXECUTABLE} "${ph_subset_test}"
                $<TARGET_FILE:PerfectHashCreateExe> ${TEST_KEYS_FILE}
        )

        add_test(
            NAME perfecthash.cuda.chm02.load-index-roundtrip
            COMMAND perfecthash_unit_tests
                --gtest_filter=PerfectHashOnlineTests.Chm02FileSaveLoadAndIndexAssigned16And32
        )

        set_tests_properties(
            perfecthash.cuda.cmake.arch-default
            perfecthash.cuda.chm02.bipartite-fastrange-fixed
            perfecthash.cuda.chm02.best-graph
            perfecthash.cuda.chm02.link64
            perfecthash.cuda.chm02.subset-refill
            perfecthash.cuda.chm02.load-index-roundtrip
            perfecthash.cuda.chm02.hologram.nofileio
            perfecthash.cuda.chm02.hologram.fileio
            perfecthash.cuda.chm02.hologram.nondebug
            perfecthash.cuda.chm02.generated33000.nofileio
            perfecthash.cuda.chm02.retained-graph.assigned16
            perfecthash.cuda.chm02.retained-graph.assigned32
            perfecthash.cuda.chm02.retained-graph.mixed.assigned16
            perfecthash.cuda.chm02.retained-graph.mixed.assigned32
            perfecthash.cuda.chm02.retained-graph.key-subset
            perfecthash.cuda.chm02.retained-graph.skip-verify
            perfecthash.cuda.chm02.retained-graph.xorshiftmultiplyrx
            perfecthash.cuda.chm02.key-subset-fallback
            perfecthash.cuda.chm02.perf-surface
            PROPERTIES
                LABELS "cuda"
                RESOURCE_LOCK "cuda_gpu"
        )
    endif()
else()
    message(STATUS "Skipping PerfectHash CLI tests for profile '${PERFECTHASH_BUILD_PROFILE_NORMALIZED}' (CLI executable targets are not available).")
endif()

# Each online JIT example carries its own copy of these modules so that it can
# be copied out of the tree. Fail when the two copies drift apart.
set(ph_console_cmake "${PERFECTHASH_ROOT_DIR}/examples/cpp-console-online-jit/cmake")
set(ph_sqlite_cmake "${PERFECTHASH_ROOT_DIR}/examples/sqlite-online-jit/cmake")
if(IS_DIRECTORY "${ph_console_cmake}" AND IS_DIRECTORY "${ph_sqlite_cmake}")
    foreach(ph_module FindPerfectHashOnlineJit PerfectHashOnlineJitRoots StagePerfectHashRuntime)
        add_test(
            NAME perfecthash.examples.online-jit-cmake-in-sync.${ph_module}
            COMMAND ${CMAKE_COMMAND} -E compare_files
                "${ph_console_cmake}/${ph_module}.cmake"
                "${ph_sqlite_cmake}/${ph_module}.cmake"
        )
    endforeach()
endif()

if(NOT MSVC AND NOT CMAKE_CROSSCOMPILING AND CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
    set(_ph_cmake_test_args
        ${CMAKE_COMMAND}
        ${PERFECTHASH_ROOT_DIR}
        ${CMAKE_C_COMPILER}
        ${CMAKE_CXX_COMPILER}
        "${CMAKE_GENERATOR}"
        "-DCMAKE_TOOLCHAIN_FILE:FILEPATH=${CMAKE_TOOLCHAIN_FILE}"
        "-DCMAKE_MAKE_PROGRAM:FILEPATH=${CMAKE_MAKE_PROGRAM}"
        "-DCMAKE_C_COMPILER_ARG1:STRING=${CMAKE_C_COMPILER_ARG1}"
        "-DCMAKE_CXX_COMPILER_ARG1:STRING=${CMAKE_CXX_COMPILER_ARG1}"
    )
    add_test(NAME perfecthash.cmake.llvm_profiles
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cmake_llvm_profiles.py
                ${_ph_cmake_test_args})
    set_tests_properties(perfecthash.cmake.llvm_profiles PROPERTIES LABELS fast)
    set(_ph_arch_test
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cmake_native_arch.py
        ${_ph_cmake_test_args})
    unset(_ph_cmake_test_args)
    add_test(NAME perfecthash.cmake.native_arch COMMAND ${_ph_arch_test})
    if(PERFECTHASH_HAS_ARM64_SVE2_BITPERM AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
       AND CMAKE_GENERATOR STREQUAL "Ninja")
        # The cache smoke test must be able to compile with the native default.
        perfecthash_native_arch_option(_ph_native)
        if(_ph_native STREQUAL "-march=native")
            add_test(NAME perfecthash.cmake.native_arch_sve2 COMMAND ${_ph_arch_test} --sve2)
        endif()
        unset(_ph_native)
    endif()
    unset(_ph_arch_test)
endif()

if(NOT PERFECTHASH_IS_EMSCRIPTEN)
    add_test(
        NAME perfecthash.cmake.pgo_options
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_cmake_pgo_options.py
            ${CMAKE_COMMAND}
            ${PERFECTHASH_ROOT_DIR}
            ${CMAKE_C_COMPILER}
            ${CMAKE_CXX_COMPILER}
            ${CMAKE_GENERATOR}
            "$<BOOL:${CMAKE_CROSSCOMPILING}>"
    )
    set_tests_properties(
        perfecthash.cmake.pgo_options
        PROPERTIES
            SKIP_RETURN_CODE 77
            PROCESSORS 8
            LABELS "pgo"
            TIMEOUT 1200
    )
endif()

if(WIN32 AND PERFECTHASH_ENABLE_PENTER)
    add_library(FunctionHookFixture OBJECT FunctionHookTests.c)
    target_compile_definitions(FunctionHookFixture PRIVATE FUNCTION_HOOK_FIXTURE)
    target_compile_options(FunctionHookFixture PRIVATE /Wall /WX /Gh /GH)
    target_link_libraries(FunctionHookFixture PRIVATE FunctionHook)
    add_executable(FunctionHookTests FunctionHookTests.c)
    target_compile_options(FunctionHookTests PRIVATE /Wall /WX)
    target_link_libraries(FunctionHookTests PRIVATE FunctionHookFixture FunctionHook)
    add_test(NAME FunctionHookTests COMMAND FunctionHookTests)
endif()
