# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(llm-inference-kernels LANGUAGES CXX CUDA)
include(CTest)
find_package(CUDAToolkit 11.3 REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)
if(NOT TARGET PerfectHash::PerfectHashCuda)
    message(FATAL_ERROR "Install the PerfectHash SDK with PERFECTHASH_USE_CUDA=ON")
endif()

set(example llm-inference-kernels)
add_executable(${example} main.cu)
target_link_libraries(${example} PRIVATE PerfectHash::PerfectHashCuda CUDA::cudart)
set_target_properties(${example} PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
if(UNIX)
    set_property(TARGET ${example} APPEND PROPERTY BUILD_RPATH
        "$<TARGET_FILE_DIR:CUDA::cudart>")
elseif(WIN32)
    add_custom_command(TARGET ${example} POST_BUILD COMMAND ${CMAKE_COMMAND}
        -E copy_if_different "$<TARGET_FILE:PerfectHash::PerfectHashCuda>"
        "$<TARGET_FILE_DIR:${example}>")
endif()
if(CUCO_ROOT)
    if(NOT EXISTS "${CUCO_ROOT}/include/cuco/static_map.cuh")
        message(FATAL_ERROR "CUCO_ROOT must point to a cuCollections checkout")
    endif()
    target_include_directories(${example} PRIVATE "${CUCO_ROOT}/include")
    target_compile_definitions(${example} PRIVATE LLM_WITH_CUCO)
    target_compile_options(${example} PRIVATE
        $<$<CUDA_COMPILER_ID:NVIDIA>:--extended-lambda>)
endif()

if(BUILD_TESTING)
    add_test(NAME llm_smoke COMMAND ${example} smoke)
    set_tests_properties(llm_smoke PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME llm_budget COMMAND ${example} embedding 65536 512 fp8 mapped 1)
    add_test(NAME llm_width COMMAND ${example} embedding 65536 513 bf16 device 1)
    add_test(NAME llm_overflow COMMAND ${example} draft 4294967297)
    set_tests_properties(llm_budget llm_width llm_overflow PROPERTIES WILL_FAIL TRUE)
endif()
