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

if(BUILD_TESTING)
    add_test(NAME sparse.hex COMMAND sparse-bench hex 5)
    add_test(NAME sparse.tet COMMAND sparse-bench tet 6)
    add_test(NAME sparse.keys COMMAND sparse-bench keys 65536 8193 0)
    add_test(NAME sparse.mixed COMMAND sparse-bench keys 65536 8193 45)
    add_test(NAME sparse.miss COMMAND sparse-bench keys 65536 8193 100)
    set_tests_properties(sparse.hex sparse.tet sparse.keys sparse.mixed sparse.miss
        PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0" TIMEOUT 60)
endif()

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
    # Keep conditional argument lists intact until generation. JOIN drops
    # the empty prefix in native builds before COMMAND_EXPAND_LISTS runs.
    function(wrapped_target exe output)
        set(property "$<TARGET_PROPERTY:${exe},CROSSCOMPILING_EMULATOR>")
        set(prefix "$<TARGET_GENEX_EVAL:${exe},${property}>")
        set(${output} "$<JOIN:${prefix};$<TARGET_FILE:${exe}>,$<SEMICOLON>>" PARENT_SCOPE)
    endfunction()
    wrapped_target(sparse-bench bench_command)
    function(check_command name exe mode arg code expect)
        if(mode STREQUAL "matrix")
            set(arg "${CMAKE_CURRENT_SOURCE_DIR}/tests/${arg}.mtx")
        endif()
        set(launcher "$<TARGET_PROPERTY:${exe},CROSSCOMPILING_EMULATOR>")
        add_test(NAME ${name} COMMAND ${CMAKE_COMMAND}
            "-DEMULATOR=$<TARGET_GENEX_EVAL:${exe},${launcher}>"
            "-DEXE=$<TARGET_FILE:${exe}>" "-DMODE=${mode}" "-DARG=${arg}"
            "-DCODE=${code}" "-DEXPECT=${expect}" "-DEXTRA=${ARGN}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check-command.cmake")
        set_tests_properties(${name} PROPERTIES TIMEOUT 120
            ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0")
    endfunction()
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
        add_test(NAME ${kind}.graph COMMAND ${exe} graph 65536 4113 50)
        add_test(NAME ${kind}.tensor COMMAND ${exe} tensor 64 65537 90)
        set_tests_properties(${kind}.general ${kind}.symmetric ${kind}.graph ${kind}.tensor
            PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0" TIMEOUT 120)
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
    set_tests_properties(sparse.reject_cuda PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=1")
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
        add_test(NAME gpu.tet COMMAND sparse-gpu tet 6)
        check_command(gpu.hits sparse-gpu keys 65536 0
            "pilot-packed,checked,65536,8193,0,0," 8193 0)
        add_test(NAME gpu.miss COMMAND sparse-gpu keys 65536 8193 100)
        set_tests_properties(gpu.general gpu.blank gpu.symmetric gpu.graph gpu.tensor gpu.hex gpu.tet gpu.hits gpu.miss
            PROPERTIES RESOURCE_LOCK cuda_gpu TIMEOUT 120
            ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0")
    endif()
    if(PTHASH_ROOT)
        check_command(pt.reject sparse-pthash matrix invalid 1 "usage: sparse-pthash")
        check_command(pt.minimum sparse-pthash keys 65535 1 "at least 65536 keys" 1 0)
        add_test(NAME pt.hits COMMAND sparse-pthash keys 65536 8193 0)
        add_test(NAME pt.mixed COMMAND sparse-pthash keys 65536 8193 50)
        set_tests_properties(pt.hits pt.mixed PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0" TIMEOUT 120)
    endif()
endif()

if(BUILD_TESTING)
    find_package(Python3 3.7 QUIET COMPONENTS Interpreter)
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
