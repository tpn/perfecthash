# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(llm-tokenizer-perfecthash LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(ph_bpe NO_EXTRAS model.cpp)
target_link_libraries(ph_bpe PRIVATE PerfectHash::PerfectHashOnlineCore)
target_compile_features(ph_bpe PRIVATE cxx_std_17)
if(BUILD_TESTING)
    add_test(NAME bpe.offline COMMAND Python::Interpreter
             "${CMAKE_CURRENT_SOURCE_DIR}/offline.py")
    set_tests_properties(bpe.offline PROPERTIES
        ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:ph_bpe>")
endif()
