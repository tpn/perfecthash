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

function(stage_runtime exe)
    if(WIN32)
        foreach(lib IN LISTS ARGN)
            get_target_property(kind "${lib}" TYPE)
            if(NOT kind STREQUAL "STATIC_LIBRARY")
                add_custom_command(TARGET ${exe} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "$<TARGET_FILE:${lib}>" "$<TARGET_FILE_DIR:${exe}>"
                    VERBATIM)
            endif()
        endforeach()
    endif()
endfunction()

add_executable(sparse-bench main.cpp)
target_compile_features(sparse-bench PRIVATE cxx_std_17)
target_link_libraries(sparse-bench PRIVATE ${online} OpenMP::OpenMP_CXX)
stage_runtime(sparse-bench ${online})

if(BUILD_TESTING)
    add_test(NAME sparse.hex COMMAND sparse-bench hex 5)
    add_test(NAME sparse.tet COMMAND sparse-bench tet 6)
    add_test(NAME sparse.keys COMMAND sparse-bench keys 65536 8193 0)
    add_test(NAME sparse.mixed COMMAND sparse-bench keys 65536 8193 45)
    add_test(NAME sparse.miss COMMAND sparse-bench keys 65536 8193 100)
    add_test(NAME sparse.reject COMMAND sparse-bench hex 0)
    set_tests_properties(sparse.reject PROPERTIES PASS_REGULAR_EXPRESSION "number out of range")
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
    target_link_libraries(sparse-gpu PRIVATE PerfectHash::PerfectHashOnline
        PerfectHash::PerfectHashCuda CUDA::cudart OpenMP::OpenMP_CXX)
    stage_runtime(sparse-gpu PerfectHash::PerfectHashOnline PerfectHash::PerfectHashCuda)
    if(CUCO_ROOT)
        target_include_directories(sparse-gpu PRIVATE "${CUCO_ROOT}/include")
        target_compile_definitions(sparse-gpu PRIVATE WITH_CUCO)
        target_compile_options(sparse-gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
    endif()
endif()

if(PTHASH_ROOT)
    add_subdirectory("${PTHASH_ROOT}" pthash EXCLUDE_FROM_ALL)
    add_executable(sparse-pthash main.cpp pt.cpp)
    target_compile_definitions(sparse-pthash PRIVATE WITH_PTHASH)
    target_link_libraries(sparse-pthash PRIVATE PTHASH ${online} OpenMP::OpenMP_CXX)
    stage_runtime(sparse-pthash ${online})
endif()

if(BUILD_TESTING)
    function(test_workloads exe kind)
        add_test(NAME ${kind}.general COMMAND ${exe} matrix "${CMAKE_CURRENT_SOURCE_DIR}/tests/general.mtx")
        add_test(NAME ${kind}.symmetric COMMAND ${exe} matrix "${CMAKE_CURRENT_SOURCE_DIR}/tests/symmetric.mtx")
        set_tests_properties(${kind}.general PROPERTIES PASS_REGULAR_EXPRESSION ",assembly,4,5,0,")
        set_tests_properties(${kind}.symmetric PROPERTIES PASS_REGULAR_EXPRESSION ",assembly,5,5,0,")
        add_test(NAME ${kind}.graph COMMAND ${exe} graph 65536 4113 50)
        add_test(NAME ${kind}.tensor COMMAND ${exe} tensor 64 65537 90)
        set_tests_properties(${kind}.general ${kind}.symmetric ${kind}.graph ${kind}.tensor
            PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0" TIMEOUT 120)
    endfunction()
    test_workloads(sparse-bench cpu)
    add_test(NAME sparse.trailing COMMAND sparse-bench matrix
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/trailing.mtx")
    set_tests_properties(sparse.trailing PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0"
        PASS_REGULAR_EXPRESSION "csr,assembly,3,3,0,[0-9]+,36,")
    add_test(NAME sparse.reject_cuda COMMAND sparse-bench hex 3)
    set_tests_properties(sparse.reject_cuda PROPERTIES ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=1"
        PASS_REGULAR_EXPRESSION "set PERFECT_HASH_PILOT_CUDA=0")
    add_test(NAME sparse.invalid COMMAND sparse-bench matrix "${CMAKE_CURRENT_SOURCE_DIR}/tests/invalid.mtx")
    set_tests_properties(sparse.invalid PROPERTIES PASS_REGULAR_EXPRESSION "invalid matrix coordinate")
    if(SPARSE_CUDA)
        test_workloads(sparse-gpu gpu)
        add_test(NAME gpu.hex COMMAND sparse-gpu hex 5)
        add_test(NAME gpu.tet COMMAND sparse-gpu tet 6)
        add_test(NAME gpu.hits COMMAND sparse-gpu keys 65536 8193 0)
        add_test(NAME gpu.miss COMMAND sparse-gpu keys 65536 8193 100)
        set_tests_properties(gpu.general gpu.symmetric gpu.graph gpu.tensor gpu.hex gpu.tet gpu.hits gpu.miss
            PROPERTIES RESOURCE_LOCK cuda_gpu TIMEOUT 120)
    endif()
    if(PTHASH_ROOT)
        add_test(NAME pt.hits COMMAND sparse-pthash keys 65536 8193 0)
        add_test(NAME pt.mixed COMMAND sparse-pthash keys 65536 8193 50)
        set_tests_properties(pt.hits pt.mixed PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;PERFECT_HASH_PILOT_CUDA=0" TIMEOUT 120)
    endif()
endif()

if(BUILD_TESTING)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME sparse.crossover COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/check.py")
    endif()
endif()
