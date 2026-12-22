# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(hpc-sparse-and-kmer LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
set(online PerfectHash::PerfectHashOnline)
if(TARGET PerfectHash::PerfectHashOnlineCore)
    set(online PerfectHash::PerfectHashOnlineCore)
endif()

# A shared dependency restores deleted DLLs even on a no-op rebuild.
# All programs in this project use the same runtime output directory.
function(stage_runtime name exe)
    if(NOT WIN32)
        return()
    endif()
    set(files "")
    foreach(lib IN LISTS ARGN)
        if(TARGET "${lib}")
            get_target_property(kind "${lib}" TYPE)
            if(NOT kind STREQUAL "STATIC_LIBRARY")
                list(APPEND files "$<TARGET_FILE:${lib}>")
            endif()
        else()
            list(APPEND files "${lib}")
        endif()
    endforeach()
    if(files)
        add_custom_target(${name}
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${exe}>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${files} "$<TARGET_FILE_DIR:${exe}>"
            DEPENDS ${files} VERBATIM)
    else()
        add_custom_target(${name})
    endif()
    add_dependencies(${exe} ${name})
endfunction()

add_executable(sparse-bench main.cpp)
target_compile_features(sparse-bench PRIVATE cxx_std_17)
target_link_libraries(sparse-bench PRIVATE ${online} OpenMP::OpenMP_CXX)
stage_runtime(sparse-online-runtime sparse-bench ${online})

option(PH_REQUIRE_D32 "Fail pipeline tests if D32 is unsupported" OFF)
option(SPARSE_CUDA "Build GPU benchmarks" OFF)
if(SPARSE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_executable(sparse-gpu main.cpp gpu.cu)
    set_target_properties(sparse-gpu PROPERTIES CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_features(sparse-gpu PRIVATE cxx_std_17)
    target_compile_definitions(sparse-gpu PRIVATE WITH_CUDA)
    target_link_libraries(sparse-gpu PRIVATE ${online}
        PerfectHash::PerfectHashCuda CUDA::cudart OpenMP::OpenMP_CXX)
    if(UNIX)
        # nvcc can omit a non-system toolkit's implicit library directory.
        set_property(TARGET sparse-gpu APPEND PROPERTY BUILD_RPATH
            "$<TARGET_FILE_DIR:CUDA::cudart>")
    endif()
    if(WIN32)
        add_dependencies(sparse-gpu sparse-online-runtime)
        set(cuda_runtime PerfectHash::PerfectHashCuda)
        set(runtime_name "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll")
        if(CUDAToolkit_VERSION_MAJOR EQUAL 11)
            set(runtime_name "cudart64_110.dll")
        endif()
        set(runtime_arch x64)
        if(MSVC_CXX_ARCHITECTURE_ID STREQUAL "ARM64" OR
           (NOT MSVC_CXX_ARCHITECTURE_ID AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$"))
            set(runtime_arch arm64)
        endif()
        foreach(dir IN ITEMS "${CUDAToolkit_BIN_DIR}/${runtime_arch}" "${CUDAToolkit_BIN_DIR}")
            if(EXISTS "${dir}/${runtime_name}")
                list(APPEND cuda_runtime "${dir}/${runtime_name}")
                break()
            endif()
        endforeach()
        stage_runtime(sparse-cuda-runtime sparse-gpu ${cuda_runtime})
    endif()
    if(CUCO_ROOT)
        target_include_directories(sparse-gpu PRIVATE "${CUCO_ROOT}/include")
        target_compile_definitions(sparse-gpu PRIVATE WITH_CUCO)
        target_compile_options(sparse-gpu PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>)
    endif()
endif()

if(PTHASH_ROOT)
    add_subdirectory("${PTHASH_ROOT}" pthash EXCLUDE_FROM_ALL)
    add_executable(sparse-pthash main.cpp pt.cpp)
    target_compile_definitions(sparse-pthash PRIVATE WITH_PTHASH)
    target_link_libraries(sparse-pthash PRIVATE PTHASH ${online} OpenMP::OpenMP_CXX)
    if(WIN32)
        add_dependencies(sparse-pthash sparse-online-runtime)
    endif()
endif()

if(BUILD_TESTING)
    find_package(Python3 3.7 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        set(checker "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_command.py")
    else()
        message(STATUS "Python 3.7+ unavailable. Running smoke tests only.")
    endif()

    # Match add_test's launcher order in the CSV and Python wrappers.
    # Evaluate generator expressions before splitting the argument list
    # exactly once, so escaped semicolons survive in search paths.
    function(wrapped_target exe output)
        set(wrappers "")
        set(emulator_policy OLD)
        if(POLICY CMP0158)
            cmake_policy(GET CMP0158 emulator_policy)
            list(APPEND wrappers TEST_LAUNCHER)
        endif()
        if(CMAKE_CROSSCOMPILING OR NOT emulator_policy STREQUAL "NEW")
            list(APPEND wrappers CROSSCOMPILING_EMULATOR)
        endif()
        set(command "")
        foreach(wrapper IN LISTS wrappers)
            set(property "$<TARGET_PROPERTY:${exe},${wrapper}>")
            set(prefix "$<TARGET_GENEX_EVAL:${exe},${property}>")
            string(APPEND command "${prefix}$<$<NOT:$<STREQUAL:${prefix},>>:$<SEMICOLON>>")
        endforeach()
        set(${output} "${command}$<TARGET_FILE:${exe}>" PARENT_SCOPE)
    endfunction()
    wrapped_target(sparse-bench bench_command)
    function(check_command name exe mode arg code expect)
        if(mode STREQUAL "matrix")
            set(arg "${CMAKE_CURRENT_SOURCE_DIR}/tests/${arg}.mtx")
        endif()
        wrapped_target(${exe} invocation)
        if(mode STREQUAL "pipeline")
            list(APPEND checker --pipeline)
        endif()
        if(Python3_Interpreter_FOUND)
            add_test(NAME ${name} COMMAND ${checker} "${code}" "${expect}"
                "${invocation}" "${mode}" "${arg}" ${ARGN} COMMAND_EXPAND_LISTS)
        elseif(code EQUAL 0)
            # The benchmark itself verifies each result against a reference.
            add_test(NAME ${name} COMMAND "${invocation}" "${mode}" "${arg}"
                ${ARGN} COMMAND_EXPAND_LISTS)
        else()
            return()
        endif()
        set_tests_properties(${name} PROPERTIES TIMEOUT 120
            ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0")
    endfunction()
    if(Python3_Interpreter_FOUND)
        # Test a literal semicolon and words reserved by execute_process.
        set(probe "${CMAKE_COMMAND};-E;echo;COMMAND;PARENT_SCOPE;a\\;b")
        set(expected "COMMAND PARENT_SCOPE a\\x3bb")
        if(POLICY CMP0178)
            # CMake 3.31 and newer can preserve empty launcher arguments.
            string(APPEND probe ";;end")
            string(APPEND expected "  end")
        endif()
        add_test(NAME sparse.launcher COMMAND ${checker} 0
            "^${expected}$" "${probe}" COMMAND_EXPAND_LISTS)
    endif()
    # Use the same launcher path for all tests, including on CMake
    # versions that cannot evaluate emulator expressions in add_test.
    check_command(sparse.hex sparse-bench hex 5 0 ",assembly,")
    check_command(sparse.tet sparse-bench tet 6 0 ",assembly,")
    check_command(sparse.keys sparse-bench keys 65536 0 ",checked," 8193 0)
    check_command(sparse.mixed sparse-bench keys 65536 0 ",checked," 8193 45)
    check_command(sparse.miss sparse-bench keys 65536 0 ",checked," 8193 100)
    # Empty slices, a partial drain, multiple shards and ring wraparound.
    check_command(pipeline.short sparse-bench pipeline 1024 0
        "pilot-packed-2,checked,1024,1,1," 1 100)
    check_command(pipeline.hits sparse-bench pipeline 65536 0
        "pilot-split-2,checked,65536,255,0," 255 0)
    check_command(pipeline.mixed sparse-bench pipeline 262145 0
        "pilot-packed-2,checked,262145,8193,4096," 8193 50)
    check_command(pipeline.miss sparse-bench pipeline 65536 0
        "pilot-split-1,checked,65536,8193,8193," 8193 100)
    set_tests_properties(pipeline.short PROPERTIES ENVIRONMENT
        "OMP_NUM_THREADS=2;OMP_THREAD_LIMIT=2;OMP_MAX_ACTIVE_LEVELS=1;PERFECT_HASH_PILOT_CUDA=0")
    if(NOT PH_REQUIRE_D32)
        set_tests_properties(pipeline.short pipeline.hits pipeline.mixed pipeline.miss
            PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    function(test_workloads exe kind)
        # Require the partial-warp result when every image supports match.
        set(prefix "")
        set(images "${CMAKE_CUDA_ARCHITECTURES}")
        if(images STREQUAL "native")
            set(images "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
        endif()
        if(kind STREQUAL "gpu" AND images)
            set(prefix "pilot-gpu-warp")
            foreach(arch IN LISTS images)
                string(REGEX REPLACE "-(real|virtual)$" "" number "${arch}")
                if(NOT number MATCHES "^[0-9]+$" OR number LESS 70)
                    set(prefix "")
                endif()
            endforeach()
        endif()
        # Pin the general fixture to the zero-based pairs (0,3), (2,1),
        # (2,1), (3,3), (0,0). Transposing rows and columns changes this hash.
        check_command(${kind}.general ${exe} matrix general 0
            "${prefix},assembly,4,5,0,[0-9,]+,1404666441495382389[^0-9]")
        # Same coordinates as general, with mixed case and blank lines.
        check_command(${kind}.blank ${exe} matrix blank 0
            "ell(-gpu)?,assembly,4,5,0,[0-9,]+,1404666441495382389[^0-9]")
        check_command(${kind}.symmetric ${exe} matrix symmetric 0 ",assembly,5,5,0,")
        check_command(${kind}.graph ${exe} graph 65536 0 ",checked," 4113 50)
        check_command(${kind}.tensor ${exe} tensor 64 0 ",checked," 65537 90)
    endfunction()
    test_workloads(sparse-bench cpu)
    check_command(sparse.trailing sparse-bench matrix trailing 0
        "csr,assembly,3,3,0,[0-9]+,36,")
    set_tests_properties(sparse.trailing PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=")
    check_command(sparse.reject sparse-bench hex 0 1 "number out of range")
    # CMake 3.20 supports env --unset. Leave the SDK builder at its default.
    add_test(NAME sparse.default_cpu COMMAND "${CMAKE_COMMAND}" -E env
        --unset=PERFECT_HASH_PILOT_CUDA OMP_NUM_THREADS=2
        "${bench_command}"
        keys 65536 8193 50 COMMAND_EXPAND_LISTS)
    set_tests_properties(sparse.default_cpu PROPERTIES TIMEOUT 120)
    check_command(sparse.reject_cuda sparse-bench matrix invalid 1 "set PERFECT_HASH_PILOT_CUDA=0")
    if(TEST sparse.reject_cuda)
        set_tests_properties(sparse.reject_cuda PROPERTIES
            ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=1")
    endif()
    check_command(sparse.invalid sparse-bench matrix invalid 1 "invalid matrix coordinate")
    check_command(sparse.size sparse-bench matrix size 1 "invalid matrix dimensions")
    check_command(sparse.truncated sparse-bench matrix truncated 1 "invalid matrix value")
    check_command(sparse.extra sparse-bench matrix extra 1 "extra matrix entry")
    if(SPARSE_CUDA)
        test_workloads(sparse-gpu gpu)
        if(CUCO_ROOT)
            check_command(gpu.cuco sparse-gpu matrix general 0
                "cuco,assembly,4,5,0,0,[0-9]+,[0-9]+,16,")
            set_tests_properties(gpu.cuco PROPERTIES RESOURCE_LOCK cuda_gpu)
        endif()
        check_command(gpu.hex sparse-gpu hex 5 0 "chm02,assembly,4096,8000,0,0,")
        check_command(gpu.tet sparse-gpu tet 6 0 ",assembly,")
        check_command(gpu.hits sparse-gpu keys 65536 0
            "pilot-packed,checked,65536,8193,0,0," 8193 0)
        check_command(gpu.miss sparse-gpu keys 65536 0 ",checked," 8193 100)
        set_tests_properties(gpu.general gpu.blank gpu.symmetric gpu.graph gpu.tensor gpu.hex gpu.tet gpu.hits gpu.miss
            PROPERTIES RESOURCE_LOCK cuda_gpu)
    endif()
    if(PTHASH_ROOT)
        check_command(pt.reject sparse-pthash matrix invalid 1 "usage: sparse-pthash")
        check_command(pt.minimum sparse-pthash keys 65535 1 "at least 65536 keys" 1 0)
        check_command(pt.hits sparse-pthash keys 65536 0 ",checked," 8193 0)
        check_command(pt.mixed sparse-pthash keys 65536 0 ",checked," 8193 50)
    endif()
    if(Python3_Interpreter_FOUND)
        if(PTRHASH_BINARY)
            function(test_export name exe)
                wrapped_target(${exe} export_command)
                add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" -B
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptrhash.py"
                    "${export_command}" "${PTRHASH_BINARY}" COMMAND_EXPAND_LISTS)
                set_tests_properties(${name} PROPERTIES TIMEOUT 120
                    ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0")
            endfunction()
            test_export(sparse.ptrhash sparse-bench)
            if(PTHASH_ROOT)
                test_export(pt.export sparse-pthash)
            endif()
        endif()
        add_test(NAME sparse.dimensions COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/dimensions.py"
            "${bench_command}"
            COMMAND_EXPAND_LISTS)
        set_tests_properties(sparse.dimensions PROPERTIES TIMEOUT 120
            ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0")
        add_test(NAME sparse.crossover COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/check.py")
    endif()
endif()
