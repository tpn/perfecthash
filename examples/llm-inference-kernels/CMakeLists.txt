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
    if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(${example} PRIVATE -Xcompiler=/Zc:preprocessor)
    endif()
    # Keep the runtime current even when the executable does not relink.
    set(runtime "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
    add_custom_target(${example}-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${example}>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${runtime}" "$<TARGET_FILE_DIR:${example}>"
        DEPENDS "${runtime}"
        VERBATIM)
    add_dependencies(${example} ${example}-runtime)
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
    set(gpu_tests llm_smoke)
    find_package(Python3 3.7 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME llm_csv COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/test_csv.py"
            "$<TARGET_FILE:${example}>" $<$<BOOL:${CUCO_ROOT}>:--cuco>)
        list(APPEND gpu_tests llm_csv)
    endif()
    set_tests_properties(${gpu_tests} PROPERTIES
        LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77)
    function(check_rejection name error)
        add_test(NAME llm_${name} COMMAND ${CMAKE_COMMAND}
            "-DPROGRAM=$<TARGET_FILE:${example}>"
            "-DARGS=${ARGN}" "-DEXPECTED=${error}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/reject.cmake")
    endfunction()
    check_rejection(budget "row storage exceeds specified byte budget"
                    embedding 65536 512 fp8 mapped 1)
    check_rejection(width "dimension must be 512, 1024 or 2048"
                    embedding 65536 513 bf16 device 134217728)
    check_rejection(overflow "number out of range" draft 4294967298)
endif()
