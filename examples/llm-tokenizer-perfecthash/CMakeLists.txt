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
    add_executable(bpe-restore-test restore_test.cpp)
    target_compile_features(bpe-restore-test PRIVATE cxx_std_17)
    add_test(NAME bpe.restore COMMAND bpe-restore-test)
    if(UNIX AND NOT CMAKE_CROSSCOMPILING)
        add_test(NAME bpe.runtime COMMAND Python::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/runtime_test.py" "${CMAKE_COMMAND}")
    endif()
    add_test(NAME bpe.offline COMMAND Python::Interpreter
             "${CMAKE_CURRENT_SOURCE_DIR}/offline.py")
    # The lookup tests all use the host CompactPilot builder. Do not
    # inherit a request to build pilots on a potentially absent GPU.
    set(bpe_env "PERFECT_HASH_PILOT_CUDA=0")
    if(CMAKE_VERSION VERSION_LESS 3.22)
        list(APPEND bpe_env "PYTHONPATH=$<TARGET_FILE_DIR:ph_bpe>")
    endif()
    set_tests_properties(bpe.offline PROPERTIES
        ENVIRONMENT "${bpe_env};BPE_TEST_MODES=")
endif()

option(BPE_CUDA "Build CUDA piece and pair lookup" OFF)
if(BPE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(ph_bpe PRIVATE gpu.cu)
    set_target_properties(ph_bpe PROPERTIES CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
    target_link_libraries(ph_bpe PRIVATE CUDA::cudart CUDA::cuda_driver)
    target_compile_definitions(ph_bpe PRIVATE BPE_CUDA)
    if(UNIX)
        set_property(TARGET ph_bpe APPEND PROPERTY BUILD_RPATH
            "$<TARGET_FILE_DIR:CUDA::cudart>")
    endif()
    if(CUCO_ROOT)
        target_include_directories(ph_bpe PRIVATE "${CUCO_ROOT}/include")
        target_compile_definitions(ph_bpe PRIVATE BPE_CUCO)
        target_compile_options(ph_bpe PRIVATE
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>)
    endif()
endif()
if(BPE_CUDA AND TARGET PerfectHash::PerfectHashCuda)
    target_compile_definitions(ph_bpe PRIVATE BPE_CHM)
endif()
if(BUILD_TESTING AND BPE_CUDA)
    set(modes "global shared")
    if(CUCO_ROOT)
        string(APPEND modes " cuco")
    endif()
    if(TARGET PerfectHash::PerfectHashCuda)
        string(APPEND modes " ordered")
    endif()
    add_test(NAME bpe.cuda COMMAND Python::Interpreter
             "${CMAKE_CURRENT_SOURCE_DIR}/cuda_test.py"
             "${CMAKE_CURRENT_SOURCE_DIR}/offline.py")
    add_test(NAME bpe.context COMMAND Python::Interpreter
             "${CMAKE_CURRENT_SOURCE_DIR}/cuda_test.py"
             "${CMAKE_CURRENT_SOURCE_DIR}/context_test.py")
    set_tests_properties(bpe.context bpe.cuda PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(bpe.context PROPERTIES RESOURCE_LOCK cuda_gpu
        ENVIRONMENT "${bpe_env}")
    set_tests_properties(bpe.cuda PROPERTIES RESOURCE_LOCK cuda_gpu
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        ENVIRONMENT "${bpe_env};BPE_TEST_MODES=${modes}")
endif()

if(BUILD_TESTING AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
    set(python_tests bpe.offline)
    if(BPE_CUDA)
        list(APPEND python_tests bpe.context bpe.cuda)
    endif()
    set_tests_properties(${python_tests} PROPERTIES ENVIRONMENT_MODIFICATION
        "PYTHONPATH=path_list_prepend:$<TARGET_FILE_DIR:ph_bpe>")
endif()

if(WIN32)
    set(runtime_files "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
    if(BPE_CUDA)
        if(TARGET PerfectHash::PerfectHashCuda)
            list(APPEND runtime_files "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
        endif()
        if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            target_compile_options(ph_bpe PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
        endif()
        set(runtime_name "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll")
        if(CUDAToolkit_VERSION_MAJOR EQUAL 11)
            set(runtime_name "cudart64_110.dll")
        endif()
        set(arch x64)
        if(MSVC_CXX_ARCHITECTURE_ID STREQUAL "ARM64" OR
           (NOT MSVC_CXX_ARCHITECTURE_ID AND
            CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$"))
            set(arch arm64)
        endif()
        set(BPE_CUDART_DLL "" CACHE FILEPATH
            "Compatible CUDA runtime for both the tokenizer and SDK solver")
        include("${CMAKE_CURRENT_SOURCE_DIR}/RuntimeMachine.cmake")
        if(BPE_CUDART_DLL)
            get_filename_component(name "${BPE_CUDART_DLL}" NAME)
            string(TOLOWER "${name}" name)
            runtime_matches("${BPE_CUDART_DLL}" "${arch}" compatible)
            if(NOT name STREQUAL runtime_name OR NOT compatible)
                message(FATAL_ERROR "BPE_CUDART_DLL must name a ${arch} ${runtime_name}")
            endif()
            set(cudart_dll "${BPE_CUDART_DLL}")
        else()
            find_toolkit_runtime("${runtime_name}" "${arch}" cudart_dll)
            if(NOT cudart_dll)
                message(FATAL_ERROR
                    "Set BPE_CUDART_DLL to a compatible ${arch} ${runtime_name}")
            endif()
        endif()
        list(APPEND runtime_files "${cudart_dll}")
        if(TARGET PerfectHash::PerfectHashCuda)
            get_filename_component(linker_dir "${CMAKE_LINKER}" DIRECTORY)
            function(find_optional_dumpbin)
                set(CMAKE_FIND_REQUIRED FALSE)
                find_program(dumpbin NAMES dumpbin HINTS "${linker_dir}")
            endfunction()
            find_optional_dumpbin()
            get_filename_component(toolkit "${cudart_dll}" DIRECTORY)
            set(stage_solver COMMAND "${CMAKE_COMMAND}"
                "-Dsolver=$<TARGET_FILE:PerfectHash::PerfectHashCuda>"
                "-Dout=$<TARGET_FILE_DIR:ph_bpe>"
                "-Darch=${arch}" "-Dstartup=${runtime_name}" "-Dtoolkit=${toolkit}"
                "-Dconfigured_dumpbin=${dumpbin}" "-Dlinker_dir=${linker_dir}"
                "-Dobjdump=${CMAKE_OBJDUMP}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/StageSolverRuntime.cmake")
        endif()
    endif()
    add_custom_target(bpe-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ph_bpe>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${runtime_files} "$<TARGET_FILE_DIR:ph_bpe>"
        ${stage_solver}
        DEPENDS ${runtime_files}
        VERBATIM)
    add_dependencies(ph_bpe bpe-runtime)
endif()
