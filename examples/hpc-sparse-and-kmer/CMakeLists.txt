# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(hpc-sparse-and-kmer LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
add_executable(sparse-bench main.cpp)
target_compile_features(sparse-bench PRIVATE cxx_std_17)
target_link_libraries(sparse-bench PRIVATE PerfectHash::PerfectHashOnline OpenMP::OpenMP_CXX)

if(BUILD_TESTING)
    add_test(NAME sparse.hex COMMAND sparse-bench hex 5)
    add_test(NAME sparse.tet COMMAND sparse-bench tet 6)
    add_test(NAME sparse.keys COMMAND sparse-bench keys 65536 8193 0)
    add_test(NAME sparse.mixed COMMAND sparse-bench keys 65536 8193 45)
    add_test(NAME sparse.miss COMMAND sparse-bench keys 65536 8193 100)
    add_test(NAME sparse.reject COMMAND sparse-bench hex 0)
    set_tests_properties(sparse.reject PROPERTIES WILL_FAIL TRUE)
    set_tests_properties(sparse.hex sparse.tet sparse.keys sparse.mixed sparse.miss
        PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2" TIMEOUT 60)
endif()
