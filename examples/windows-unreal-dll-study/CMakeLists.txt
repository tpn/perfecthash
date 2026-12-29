# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)
project(WindowsUnrealDllStudy LANGUAGES C CXX)
include(CTest)
find_package(Threads REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(STUDY_CUDA "Analyze frame banks asynchronously on a CUDA device" OFF)

add_executable(unreal_va_profiler main.cpp frames.cpp lookups.cpp
    unwind.cpp unwind_index.cpp unwind_simd.cpp)
set(arch "${CMAKE_SYSTEM_PROCESSOR}")
if(MSVC)
    set(arch "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
elseif(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(arch "${CMAKE_OSX_ARCHITECTURES}")
endif()
if(arch MATCHES "^(x86_64|AMD64|X64|x64|amd64)$")
    target_sources(unreal_va_profiler PRIVATE unwind_avx2.cpp)
    if(MSVC)
        set_source_files_properties(unwind_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    else()
        set_source_files_properties(unwind_avx2.cpp PROPERTIES COMPILE_OPTIONS -mavx2)
    endif()
elseif(NOT arch MATCHES "^(aarch64|ARM64|arm64)$")
    message(FATAL_ERROR "Select a single x86-64 or ARM64 target")
endif()
target_link_libraries(unreal_va_profiler PRIVATE PerfectHash::PerfectHashOnlineCore
    Threads::Threads)
if(WIN32)
    target_sources(unreal_va_profiler PRIVATE unwind_windows.cpp)
    add_library(unwind_fixture SHARED unwind_fixture.cpp)
    set_target_properties(unwind_fixture PROPERTIES PREFIX "")
    if(MSVC)
        target_compile_options(unwind_fixture PRIVATE /GS- /Gy)
        target_link_options(unwind_fixture PRIVATE /NOENTRY /OPT:NOICF
            /INCREMENTAL:NO /FUNCTIONPADMIN:16)
    endif()
    add_dependencies(unreal_va_profiler unwind_fixture)
    set(runtime "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
    if(STUDY_CUDA AND TARGET PerfectHash::PerfectHashCuda)
        list(APPEND runtime "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
    endif()
    add_custom_target(stage-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:unreal_va_profiler>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${runtime}
            "$<TARGET_FILE_DIR:unreal_va_profiler>" VERBATIM)
    add_dependencies(unreal_va_profiler stage-runtime)
endif()

if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND
   CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(X64|x64)$")
    enable_language(ASM_MASM)
    foreach(library IN ITEMS Game Render)
        add_library(${library} SHARED leaves.cpp entry.cpp penter.asm)
        target_compile_definitions(${library} PRIVATE RUN=${library})
        target_link_options(${library} PRIVATE /OPT:NOICF /INCREMENTAL:NO)
        target_link_libraries(unreal_va_profiler PRIVATE ${library})
    endforeach()
    set_source_files_properties(leaves.cpp PROPERTIES COMPILE_OPTIONS "/Gh;/Gy-;/GL-")
    target_compile_definitions(unreal_va_profiler PRIVATE STUDY_HOOKS)
    set(hooks ON)
endif()

if(STUDY_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(analysis STATIC gpu.cu)
    if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(analysis PRIVATE -Xcompiler=/Zc:preprocessor)
    endif()
    set_target_properties(analysis PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
        CUDA_RUNTIME_LIBRARY Shared)
    target_link_libraries(analysis PRIVATE PerfectHash::PerfectHashOnlineCore
        Threads::Threads CUDA::cudart)
    target_compile_definitions(unreal_va_profiler PRIVATE STUDY_CUDA)
    target_link_libraries(unreal_va_profiler PRIVATE analysis)
endif()

if(BUILD_TESTING)
    find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
    set(script "${CMAKE_CURRENT_SOURCE_DIR}/test_extract_pe_workspace.py")
    set(fixtures "${CMAKE_CURRENT_BINARY_DIR}/pe")
    add_test(NAME extractor COMMAND Python3::Interpreter -B "${script}")
    add_test(NAME images COMMAND Python3::Interpreter -B "${script}" --fixture "${fixtures}")
    set_tests_properties(images PROPERTIES FIXTURES_SETUP workspace)
    add_test(NAME replay COMMAND unreal_va_profiler --workspace "${fixtures}/workspace"
        --frames 9 --threads 11 --events 32779 --subset 512 --expect 131072)
    add_test(NAME samples COMMAND Python3::Interpreter -B
        "${CMAKE_CURRENT_SOURCE_DIR}/test_samples.py" "$<TARGET_FILE:unreal_va_profiler>"
        "${fixtures}/workspace")
    set_tests_properties(replay samples PROPERTIES FIXTURES_REQUIRED workspace)
    add_test(NAME compact-layout COMMAND unreal_va_profiler --packed --banks 2
        --frames 7 --events 13001 --preset 2 --require-downsize)
    add_test(NAME wide-layout COMMAND unreal_va_profiler --frames 5
        --events 16384 --threads 1 --expect-fallback)
    add_test(NAME unwind-oracle COMMAND unreal_va_profiler --unwind-bench --verify)
    foreach(mode IN ITEMS modules slabs)
        add_test(NAME unwind-${mode} COMMAND Python3::Interpreter -B
            "${CMAKE_CURRENT_SOURCE_DIR}/test_unwind.py"
            "$<TARGET_FILE:unreal_va_profiler>" ${mode})
    endforeach()
    if(hooks)
        add_test(NAME penter COMMAND unreal_va_profiler --hooks --threads 4 --frames 9)
    endif()
    if(STUDY_CUDA)
        add_executable(gpu_test gpu_test.cpp)
        if(WIN32)
            add_dependencies(gpu_test stage-runtime)
        endif()
        target_link_libraries(gpu_test PRIVATE analysis Threads::Threads)
        add_test(NAME device COMMAND gpu_test)
        add_test(NAME device-frames COMMAND unreal_va_profiler --gpu
            --frames 10 --threads 3 --events 8193)
        set_tests_properties(device device-frames PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK cuda)
        if(TARGET PerfectHash::PerfectHashCuda)
            add_test(NAME chm02 COMMAND gpu_test --chm02)
            set_tests_properties(chm02 PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK cuda)
        endif()
    endif()
endif()
