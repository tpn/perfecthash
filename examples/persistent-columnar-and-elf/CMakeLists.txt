# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(persistent-columnar-and-elf LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "This example requires a 64-bit platform")
endif()

option(PH_TEST_COLUMNAR "Exercise Parquet and Arrow IPC with PyArrow" OFF)

get_target_property(sdk_type PerfectHash::PerfectHashOnlineCore TYPE)
if(WIN32 AND sdk_type STREQUAL "SHARED_LIBRARY")
    # Every executable uses the same runtime directory. Stage once on each
    # build, including incremental builds that do not relink any targets.
    set(sdk_dll "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
    set(runtime_dir "$<TARGET_FILE_DIR:dictionary>")
    add_custom_target(dictionary-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "${runtime_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${sdk_dll}" "${runtime_dir}"
        DEPENDS "${sdk_dll}"
        VERBATIM)
endif()

function(stage_sdk name)
    if(TARGET dictionary-runtime)
        add_dependencies(${name} dictionary-runtime)
    endif()
endfunction()

function(dictionary_target name source)
    add_executable(${name} ${source})
    target_compile_features(${name} PRIVATE cxx_std_17)
    stage_sdk(${name})
    target_link_libraries(${name} PRIVATE PerfectHash::PerfectHashOnlineCore)
endfunction()

dictionary_target(dictionary dictionary.cpp)
# Python launches the tools directly. A same-OS architecture change can
# leave CMAKE_CROSSCOMPILING false, so test an actual host launch.
function(check_launch language config)
    set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
    # The probe has its own output directory and no project targets.
    # Allow a literal search path even for an install-RPATH build.
    if(DEFINED PH_PROBE_RPATH)
        set(CMAKE_BUILD_WITH_INSTALL_RPATH OFF)
        set(CMAKE_SKIP_BUILD_RPATH OFF)
        set(CMAKE_BUILD_RPATH "${PH_PROBE_RPATH}")
        set(CMAKE_INSTALL_RPATH "")
    else()
        foreach(paths IN ITEMS CMAKE_BUILD_RPATH CMAKE_INSTALL_RPATH)
            list(FILTER ${paths} EXCLUDE REGEX [[\$<TARGET_]])
        endforeach()
    endif()
    string(TOUPPER "${config}" suffix)
    list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
        "CMAKE_EXE_LINKER_FLAGS_${suffix}" CMAKE_BUILD_RPATH
        CMAKE_SKIP_RPATH CMAKE_SKIP_BUILD_RPATH CMAKE_BUILD_WITH_INSTALL_RPATH
        CMAKE_INSTALL_RPATH CMAKE_SKIP_INSTALL_RPATH)
    include(CheckSourceRuns)
    # The host programs do not use requirements from other feature checks.
    # Shadow them locally. Unsetting them would expose cached flags again.
    foreach(setting IN ITEMS FLAGS DEFINITIONS INCLUDES LINK_OPTIONS
                             LIBRARIES LINK_DIRECTORIES)
        set(CMAKE_REQUIRED_${setting} "")
    endforeach()
    if(language STREQUAL "CUDA")
        # The host executable needs the same runtime search path as the
        # reader when the toolkit lives outside the system paths.
        list(APPEND CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED YES)
        set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
        # Older try_run projects cannot import an alias from the caller.
        get_target_property(runtime_target CUDA::cudart ALIASED_TARGET)
        if(runtime_target STREQUAL "runtime_target-NOTFOUND")
            set(runtime_target CUDA::cudart)
        endif()
        set(CMAKE_REQUIRED_LIBRARIES "${runtime_target}")
        # Retain the runtime even with --as-needed. Take an address so
        # no CUDA API calls or working GPU are required at configure time.
        set(probe [[
            #include <cuda_runtime_api.h>
            int main() {
                auto volatile runtime = &cudaGetErrorString;
                return !runtime;
            }
        ]])
        list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
            CMAKE_CUDA_HOST_COMPILER CMAKE_CUDA_RUNTIME_LIBRARY)
    else()
        set(CMAKE_REQUIRED_LIBRARIES probe-cxx-standard)
        set(probe "int main() { return 0; }")
    endif()
    set(CMAKE_CROSSCOMPILING_EMULATOR "")
    unset(PH_DIRECT_LAUNCH CACHE)
    check_source_runs(${language} "${probe}" PH_DIRECT_LAUNCH)
    if(NOT PH_DIRECT_LAUNCH)
        message(STATUS "Skipping direct ${language} tests for '${config}': "
            "could not build and run a host program in the probe directory. "
            "Check the toolchain and PH_PROBE_RPATH.")
    endif()
    set(can_launch "${PH_DIRECT_LAUNCH}" PARENT_SCOPE)
endfunction()

# Prefer system scratch on POSIX. Windows native tools require paths
# representable in the system code page, like the build directory.
set(default_scratch "")
if(WIN32)
    set(default_scratch "${CMAKE_CURRENT_BINARY_DIR}")
endif()
# A PATH cache entry interprets semicolons as list separators.
set(PH_TEST_SCRATCH "${default_scratch}" CACHE STRING
    "Optional scratch directory for columnar and benchmark tests")
if(NOT "${PH_TEST_SCRATCH}" STREQUAL "")
    cmake_path(ABSOLUTE_PATH PH_TEST_SCRATCH)
endif()

set(native_tests OFF)
set(native_only)
if(BUILD_TESTING)
    dictionary_target(dictionary-test test.cpp)
    set(needs_runner ON)
    set(runner_only)
    if(NOT CMAKE_CROSSCOMPILING)
        # Make the probe request the same minimum as the tools. Let
        # CMake decide whether the compiler needs a language-mode flag.
        add_library(probe-cxx-standard INTERFACE IMPORTED)
        target_compile_features(probe-cxx-standard INTERFACE cxx_std_17)
        get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        if(multi_config)
            # Multi-config builds can select a different CPU per configuration.
            set(direct)
            set(foreign)
            foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
                check_launch(CXX "${config}")
                if(can_launch)
                    list(APPEND direct "${config}")
                else()
                    list(APPEND foreign "${config}")
                endif()
            endforeach()
            if(direct)
                set(native_tests ON)
                set(native_only CONFIGURATIONS ${direct})
            endif()
            if(foreign)
                set(runner_only CONFIGURATIONS ${foreign})
            else()
                set(needs_runner OFF)
            endif()
        else()
            check_launch(CXX "${CMAKE_BUILD_TYPE}")
            if(can_launch)
                set(native_tests ON)
                set(needs_runner OFF)
            endif()
        endif()
    endif()
    set(runner_test dictionary.format)
    if(native_tests)
        add_test(NAME dictionary.format COMMAND dictionary-test ${native_only})
        set(runner_test dictionary.format-emulated)
    endif()
    get_target_property(launcher dictionary-test TEST_LAUNCHER)
    if(needs_runner AND (CMAKE_CROSSCOMPILING_EMULATOR OR
                         (POLICY CMP0158 AND launcher)))
        # The launch probe failed. Allow the emulator even on the same OS.
        cmake_policy(PUSH)
        if(NOT CMAKE_CROSSCOMPILING AND POLICY CMP0158)
            cmake_policy(SET CMP0158 OLD)
        endif()
        add_test(NAME ${runner_test} COMMAND dictionary-test ${runner_only})
        cmake_policy(POP)
        if(POLICY CMP0158)
            # Either runner can be conditional on the selected configuration.
            set(prefix "$<TARGET_PROPERTY:dictionary-test,TEST_LAUNCHER>")
            set(emulator "$<TARGET_PROPERTY:dictionary-test,CROSSCOMPILING_EMULATOR>")
            set(runners "$<TARGET_GENEX_EVAL:dictionary-test,${prefix};${emulator}>")
            # Join with no separator so empty arguments do not count as a command.
            set_property(TEST ${runner_test} PROPERTY DISABLED
                "$<STREQUAL:$<JOIN:${runners},>,>")
        endif()
    elseif(needs_runner)
        message(STATUS "Skipping tests for targets without a runner.")
    endif()
    if(native_tests AND PH_TEST_COLUMNAR)
        find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
        add_test(NAME dictionary.columnar COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/test_columnar.py" $<TARGET_FILE:dictionary>
            "--scratch=${PH_TEST_SCRATCH}" ${native_only})
    endif()
endif()

option(PH_WITH_CUDA "Build the CUDA reader" OFF)
option(PH_WITH_CUFILE "Enable cuFile reads on Linux" OFF)
option(PH_WITH_ABSL "Build the CPU comparison with Abseil" OFF)
option(PH_TEST_D32 "Exercise the native D32 benchmark (requires PH_WITH_ABSL)" OFF)
if(PH_TEST_D32 AND NOT PH_WITH_ABSL)
    message(FATAL_ERROR "PH_TEST_D32 requires PH_WITH_ABSL")
endif()
set(CUCO_ROOT "" CACHE PATH "Optional cuCollections source tree")
set(CCCL_ROOT "" CACHE PATH "Optional CCCL source tree for cuCollections")

if(PH_WITH_ABSL)
    find_package(absl CONFIG REQUIRED)
    dictionary_target(bench bench.cpp)
    target_link_libraries(bench PRIVATE absl::flat_hash_map)
endif()

set(gpu_tests OFF)
set(gpu_only)
if(PH_WITH_CUDA)
    enable_language(CUDA)
    if(PH_WITH_CUFILE)
        # This reader registers a descriptor opened without O_DIRECT.
        find_package(CUDAToolkit 12.2 REQUIRED)
    else()
        find_package(CUDAToolkit REQUIRED)
    endif()
    function(cuda_reader name source)
        add_executable(${name} ${source})
        stage_sdk(${name})
        set_target_properties(${name} PROPERTIES CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
        if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            target_compile_options(${name} PRIVATE -Xcompiler=/Zc:preprocessor)
        endif()
        target_link_libraries(${name} PRIVATE PerfectHash::PerfectHashOnlineCore
            CUDA::cudart)
        set_property(TARGET ${name} APPEND PROPERTY BUILD_RPATH
            "${CUDAToolkit_LIBRARY_DIR}")
    endfunction()
    cuda_reader(dictionary-gpu gpu.cu)
    if(PH_WITH_CUFILE)
        if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
            message(FATAL_ERROR "cuFile requires Linux")
        endif()
        # Prefer the selected toolkit over unrelated installations on PATH.
        find_library(CUFILE_LIBRARY cufile PATHS "${CUDAToolkit_LIBRARY_DIR}"
            NO_DEFAULT_PATH REQUIRED)
        target_compile_definitions(dictionary-gpu PRIVATE PH_WITH_CUFILE)
        target_link_libraries(dictionary-gpu PRIVATE "${CUFILE_LIBRARY}")
    endif()
    if(CUCO_ROOT)
        cuda_reader(bench-gpu bench_gpu.cu)
        target_include_directories(bench-gpu PRIVATE "${CUCO_ROOT}/include")
        if(CCCL_ROOT)
            target_include_directories(bench-gpu BEFORE PRIVATE
                "${CCCL_ROOT}/cub" "${CCCL_ROOT}/thrust"
                "${CCCL_ROOT}/libcudacxx/include")
        endif()
        target_compile_options(bench-gpu PRIVATE
            $<$<CUDA_COMPILER_ID:NVIDIA>:--extended-lambda>)
    endif()
    # The Python drivers launch both tools. NVCC may use a host compiler
    # different from the C++ compiler, with its own executable interpreter.
    if(native_tests AND multi_config)
        set(gpu_direct)
        foreach(config IN LISTS direct)
            check_launch(CUDA "${config}")
            if(can_launch)
                list(APPEND gpu_direct "${config}")
            endif()
        endforeach()
        if(gpu_direct)
            set(gpu_tests ON)
            set(gpu_only CONFIGURATIONS ${gpu_direct})
        endif()
    elseif(native_tests)
        check_launch(CUDA "${CMAKE_BUILD_TYPE}")
        set(gpu_tests "${can_launch}")
    endif()
    if(gpu_tests)
        find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
        add_dependencies(dictionary-gpu dictionary)
        function(gpu_test method scratch)
            add_test(NAME dictionary.${method} COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/test_gpu.py"
                $<TARGET_FILE:dictionary> $<TARGET_FILE:dictionary-gpu>
                ${method} "${scratch}" ${gpu_only})
        endfunction()
        gpu_test(probe "${CMAKE_CURRENT_BINARY_DIR}")
        if(PH_WITH_CUFILE)
            set(PH_CUFILE_TEST_DIR "${CMAKE_CURRENT_BINARY_DIR}" CACHE STRING
                "Directory on a cuFile-compatible filesystem for fixtures")
            if("${PH_CUFILE_TEST_DIR}" STREQUAL "")
                set(PH_CUFILE_TEST_DIR "${CMAKE_CURRENT_BINARY_DIR}")
            else()
                cmake_path(ABSOLUTE_PATH PH_CUFILE_TEST_DIR)
            endif()
            gpu_test(cufile "${PH_CUFILE_TEST_DIR}")
        endif()
    endif()
elseif(PH_WITH_CUFILE OR CUCO_ROOT)
    message(FATAL_ERROR "cuFile and cuCollections require PH_WITH_CUDA=ON")
endif()

if((native_tests AND TARGET bench) OR (gpu_tests AND TARGET bench-gpu))
    find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
    function(test_comparison name target stored runtime)
        add_dependencies(${target} dictionary)
        add_test(NAME dictionary.${name} COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/test_bench.py" $<TARGET_FILE:dictionary>
            $<TARGET_FILE:${target}> ${stored} ${runtime}
            "${PH_TEST_SCRATCH}" ${ARGN})
    endfunction()
    if(TARGET bench)
        test_comparison(bench bench mmap absl ${native_only})
        test_comparison(batch bench mmap-batch absl-prefetch ${native_only})
        if(PH_TEST_D32)
            test_comparison(sdk-d32 bench mmap-batch sdk-d32 ${native_only})
            set_tests_properties(dictionary.sdk-d32 PROPERTIES
                ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
        endif()
    endif()
    if(gpu_tests AND TARGET bench-gpu)
        test_comparison(bench-gpu bench-gpu dma cuco5 ${gpu_only})
    endif()
endif()

option(PH_WITH_ELF "Build the Linux ELF64 symbol comparison" OFF)
if(PH_WITH_ELF)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "PH_WITH_ELF requires Linux")
    endif()
    set(strings "${CMAKE_CURRENT_SOURCE_DIR}/../string-prefix-perfecthash")
    add_library(elf-strings STATIC "${strings}/src/PhString.cpp")
    target_include_directories(elf-strings PUBLIC "${strings}/include")
    target_compile_features(elf-strings PUBLIC cxx_std_17)
    target_link_libraries(elf-strings PUBLIC PerfectHash::PerfectHashOnlineCore)
    function(elf_executable name source)
        add_executable(${name} "elf/${source}")
        target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(${name} PRIVATE elf-strings)
    endfunction()
    elf_executable(elf-index scope.cpp)
    if(native_tests)
        find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
        find_program(elf_objcopy NAMES objcopy llvm-objcopy REQUIRED)
        add_library(elf-owner SHARED elf/exports.cpp)
        add_library(elf-peer SHARED elf/exports.cpp)
        target_compile_definitions(elf-peer PRIVATE PEER)
        foreach(so IN ITEMS elf-owner elf-peer)
            set_property(TARGET ${so} PROPERTY CXX_VISIBILITY_PRESET default)
            set(map "${CMAKE_CURRENT_SOURCE_DIR}/elf/exports.map")
            target_link_options(${so} PRIVATE
                "LINKER:--hash-style=gnu" "LINKER:--version-script=${map}")
            set_property(TARGET ${so} APPEND PROPERTY LINK_DEPENDS "${map}")
        endforeach()
        elf_executable(elf-test fixture.cpp)
        target_link_libraries(elf-test PRIVATE ${CMAKE_DL_LIBS})
        add_test(NAME dictionary.elf COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/elf/test.py" "${elf_objcopy}"
            $<TARGET_FILE:elf-index> $<TARGET_FILE:elf-test>
            $<TARGET_FILE:elf-owner> $<TARGET_FILE:elf-peer>
            "${CMAKE_CURRENT_BINARY_DIR}" ${native_only})
    endif()
endif()
