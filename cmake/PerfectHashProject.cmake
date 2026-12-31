# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

get_filename_component(PERFECTHASH_ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}" DIRECTORY)
set(PERFECTHASH_SRC_DIR "${PERFECTHASH_ROOT_DIR}/src")

include(GNUInstallDirs)

set(PERFECTHASH_IS_TOP_LEVEL_PROJECT OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(PERFECTHASH_IS_TOP_LEVEL_PROJECT ON)
endif()

# Honor the older USE_CUDA and HookPenter spellings (the ninja-multi-cuda preset
# sets USE_CUDA) unless the current option was given as well. This has to run
# before option() defines the current names.
if(DEFINED USE_CUDA AND NOT DEFINED PERFECTHASH_USE_CUDA)
    set(PERFECTHASH_USE_CUDA "${USE_CUDA}" CACHE BOOL "Enable CUDA support if available" FORCE)
endif()
if(DEFINED HookPenter AND NOT DEFINED PERFECTHASH_ENABLE_PENTER)
    set(PERFECTHASH_ENABLE_PENTER "${HookPenter}" CACHE BOOL "Enable FunctionHook support" FORCE)
endif()

option(PERFECTHASH_USE_CUDA "Enable CUDA support if available" OFF)
option(PERFECTHASH_STATIC_CUDART
       "Link the CUDA runtime statically into PerfectHashCuda when available"
       ON)
option(PERFECTHASH_CUDA_COMPRESS_FATBIN
       "Compress all device images in CUDA fatbinaries"
       ON)
option(PERFECTHASH_ENABLE_PENTER "Enable FunctionHook support" OFF)
# Dependencies should build just the requested targets with portable flags.
option(PERFECTHASH_ENABLE_NATIVE_ARCH "Default to -march=native unless -march or -mcpu is specified"
       ${PERFECTHASH_IS_TOP_LEVEL_PROJECT})
option(PERFECTHASH_ENABLE_INSTALL "Enable install rules" ${PERFECTHASH_IS_TOP_LEVEL_PROJECT})
option(PERFECTHASH_ENABLE_TESTS "Enable tests" ${PERFECTHASH_IS_TOP_LEVEL_PROJECT})
option(PERFECTHASH_BUILD_EXES "Build CLI executables." ${PERFECTHASH_IS_TOP_LEVEL_PROJECT})
option(PERFECTHASH_ENABLE_LLVM "Enable LLVM support if available" ON)
option(PERFECTHASH_ENABLE_RAWDOG_JIT "Enable RawDog JIT support if available" ON)
option(PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS
       "Enable preassembled RawDog JIT template blobs when toolchain is available"
       ON)
option(PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS
       "Embed human-readable error/message payloads into binaries."
       ON)
option(PERFECTHASH_ENABLE_COVERAGE "Enable C/C++ source code coverage instrumentation" OFF)
option(PERFECTHASH_ENABLE_PGO_GENERATE
       "Enable Profile-Guided Optimization (PGO) instrumentation build."
       OFF)
option(PERFECTHASH_ENABLE_PGO_USE
       "Enable Profile-Guided Optimization (PGO) profile-use build."
       OFF)
set(
    PERFECTHASH_PGO_DIR
    ""
    CACHE PATH
    "Directory for PGO profile data (defaults to <build-dir>/pgo-profiles)."
)

if(PERFECTHASH_ENABLE_COVERAGE)
    if(PERFECTHASH_ENABLE_PGO_GENERATE OR PERFECTHASH_ENABLE_PGO_USE)
        message(FATAL_ERROR "PerfectHash coverage and PGO are mutually exclusive.")
    endif()
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(_ph_coverage_compile_flags --coverage)
        set(_ph_coverage_link_flags --coverage)
        set(PERFECTHASH_COVERAGE_LINK_FLAGS
            "$<$<LINK_LANGUAGE:CUDA>:$<HOST_LINK:--coverage>>")
    elseif(NOT MSVC AND CMAKE_C_COMPILER_ID MATCHES "^(Clang|AppleClang)$"
           AND CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
        # Parallel test processes and shared libraries need distinct files.
        set(_ph_coverage_compile_flags
            -fprofile-instr-generate=perfecthash-%p-%m.profraw -fcoverage-mapping)
        set(_ph_coverage_link_flags -fprofile-instr-generate -fcoverage-mapping)
        set(PERFECTHASH_COVERAGE_LINK_FLAGS "")
    else()
        message(FATAL_ERROR
            "PerfectHash coverage requires GCC or non-MSVC Clang/AppleClang for C and C++.")
    endif()
    set(_ph_skip_coverage "$<BOOL:$<TARGET_PROPERTY:PERFECTHASH_SKIP_COVERAGE>>")
    add_compile_options(
        "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<NOT:${_ph_skip_coverage}>>:${_ph_coverage_compile_flags}>")
    list(APPEND PERFECTHASH_COVERAGE_LINK_FLAGS
        "$<$<LINK_LANGUAGE:C,CXX>:${_ph_coverage_link_flags}>")
    add_link_options("$<$<NOT:${_ph_skip_coverage}>:${PERFECTHASH_COVERAGE_LINK_FLAGS}>")
endif()

if(PERFECTHASH_ENABLE_PGO_GENERATE AND PERFECTHASH_ENABLE_PGO_USE)
    message(
        FATAL_ERROR
        "PERFECTHASH_ENABLE_PGO_GENERATE and PERFECTHASH_ENABLE_PGO_USE "
        "are mutually exclusive; enable at most one at a time."
    )
endif()

set(
    PERFECTHASH_DETECTED_C_COMPILER_ID
    "${CMAKE_C_COMPILER_ID}"
    CACHE INTERNAL
    "Detected C compiler ID for PGO tooling."
    FORCE
)
set(
    PERFECTHASH_DETECTED_C_COMPILER_VERSION
    "${CMAKE_C_COMPILER_VERSION}"
    CACHE INTERNAL
    "Detected C compiler version for PGO tooling."
    FORCE
)
set(PERFECTHASH_PGO_ACTIVE OFF)
set(PERFECTHASH_PGO_EFFECTIVE_DIR "")
set(PERFECTHASH_PGO_TOOLCHAIN "")
if(PERFECTHASH_ENABLE_PGO_GENERATE OR PERFECTHASH_ENABLE_PGO_USE)
    set(PERFECTHASH_PGO_ACTIVE ON)
    if(CMAKE_C_COMPILER_ID STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        set(_ph_pgo_toolchain "msvc")
    elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(_ph_pgo_toolchain "gcc")
        include(CheckCCompilerFlag)
        check_c_compiler_flag(
            "-fprofile-prefix-path=/tmp"
            PERFECTHASH_GCC_HAS_PROFILE_PREFIX_PATH
        )
    elseif(CMAKE_C_COMPILER_ID MATCHES "^(Clang|AppleClang)$"
           AND CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$"
           AND NOT MSVC)
        set(_ph_pgo_toolchain "clang")
    else()
        message(
            FATAL_ERROR
            "PerfectHash PGO requires matching supported C and C++ compilers "
            "(MSVC cl.exe, GCC, or non-MSVC Clang/AppleClang); got "
            "C='${CMAKE_C_COMPILER_ID}' (simulate='${CMAKE_C_SIMULATE_ID}') and "
            "CXX='${CMAKE_CXX_COMPILER_ID}' (simulate='${CMAKE_CXX_SIMULATE_ID}')."
        )
    endif()
    set(
        PERFECTHASH_PGO_TOOLCHAIN
        "${_ph_pgo_toolchain}"
        CACHE INTERNAL
        "Validated PGO toolchain family (msvc, gcc, or clang)."
        FORCE
    )
    if(PERFECTHASH_PGO_DIR STREQUAL "")
        set(PERFECTHASH_PGO_EFFECTIVE_DIR "${CMAKE_BINARY_DIR}/pgo-profiles")
    else()
        get_filename_component(
            PERFECTHASH_PGO_EFFECTIVE_DIR
            "${PERFECTHASH_PGO_DIR}"
            ABSOLUTE
            BASE_DIR "${CMAKE_BINARY_DIR}"
        )
    endif()
    file(TO_CMAKE_PATH "${PERFECTHASH_PGO_EFFECTIVE_DIR}" PERFECTHASH_PGO_EFFECTIVE_DIR)
    if(PERFECTHASH_ENABLE_PGO_GENERATE)
        file(MAKE_DIRECTORY "${PERFECTHASH_PGO_EFFECTIVE_DIR}")
    elseif(PERFECTHASH_ENABLE_PGO_USE AND PERFECTHASH_PGO_TOOLCHAIN STREQUAL "gcc")
        file(GLOB_RECURSE _ph_gcc_gcda_files "${PERFECTHASH_PGO_EFFECTIVE_DIR}/*.gcda")
        if(NOT _ph_gcc_gcda_files)
            message(
                WARNING
                "No GCC PGO profile (*.gcda) files found under "
                "'${PERFECTHASH_PGO_EFFECTIVE_DIR}'; building with "
                "-Wno-missing-profile."
            )
        endif()
    endif()
    message(
        STATUS
        "PerfectHash PGO mode: "
        "TOOLCHAIN=${PERFECTHASH_PGO_TOOLCHAIN}, "
        "GENERATE=${PERFECTHASH_ENABLE_PGO_GENERATE}, "
        "USE=${PERFECTHASH_ENABLE_PGO_USE}, "
        "DIR=${PERFECTHASH_PGO_EFFECTIVE_DIR}"
    )
endif()
set(
    PERFECTHASH_BUILD_PROFILE
    "full"
    CACHE STRING
    "Build profile: full, online-rawdog-jit, online-rawdog-and-llvm-jit, online-llvm-jit."
)
set_property(
    CACHE PERFECTHASH_BUILD_PROFILE
    PROPERTY STRINGS
    full
    online-rawdog-jit
    online-rawdog-and-llvm-jit
    online-llvm-jit
)
string(TOLOWER "${PERFECTHASH_BUILD_PROFILE}" PERFECTHASH_BUILD_PROFILE_NORMALIZED)
if(PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-rawdog")
    message(WARNING
        "PERFECTHASH_BUILD_PROFILE=online-rawdog is deprecated; use "
        "online-rawdog-jit."
    )
    set(PERFECTHASH_BUILD_PROFILE_NORMALIZED "online-rawdog-jit")
elseif(PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-rawdog-llvm")
    message(WARNING
        "PERFECTHASH_BUILD_PROFILE=online-rawdog-llvm is deprecated; use "
        "online-rawdog-and-llvm-jit."
    )
    set(PERFECTHASH_BUILD_PROFILE_NORMALIZED "online-rawdog-and-llvm-jit")
endif()

if(PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-rawdog-jit")
    set(PERFECTHASH_BUILD_EXES OFF CACHE BOOL "Build CLI executables." FORCE)
    set(PERFECTHASH_ENABLE_LLVM OFF CACHE BOOL "Enable LLVM support if available" FORCE)
    set(PERFECTHASH_ENABLE_RAWDOG_JIT ON CACHE BOOL "Enable RawDog JIT support if available" FORCE)
    set(PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS OFF CACHE BOOL
        "Embed human-readable error/message payloads into binaries." FORCE)
elseif(PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-rawdog-and-llvm-jit")
    set(PERFECTHASH_BUILD_EXES OFF CACHE BOOL "Build CLI executables." FORCE)
    set(PERFECTHASH_ENABLE_LLVM ON CACHE BOOL "Enable LLVM support if available" FORCE)
    set(PERFECTHASH_ENABLE_RAWDOG_JIT ON CACHE BOOL "Enable RawDog JIT support if available" FORCE)
    set(PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS OFF CACHE BOOL
        "Embed human-readable error/message payloads into binaries." FORCE)
elseif(PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-llvm-jit")
    set(PERFECTHASH_BUILD_EXES OFF CACHE BOOL "Build CLI executables." FORCE)
    set(PERFECTHASH_ENABLE_LLVM ON CACHE BOOL "Enable LLVM support if available" FORCE)
    set(PERFECTHASH_ENABLE_RAWDOG_JIT OFF CACHE BOOL "Enable RawDog JIT support if available" FORCE)
    set(PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS OFF CACHE BOOL
        "Embed human-readable error/message payloads into binaries." FORCE)
elseif(PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "full")
    # Keep user-selected option values for the full profile.
else()
    message(
        FATAL_ERROR
        "Invalid PERFECTHASH_BUILD_PROFILE: '${PERFECTHASH_BUILD_PROFILE}'. "
        "Expected one of: full, online-rawdog-jit, online-rawdog-and-llvm-jit, "
        "online-llvm-jit."
    )
endif()

set(USE_CUDA "${PERFECTHASH_USE_CUDA}" CACHE BOOL "" FORCE)
set(HookPenter "${PERFECTHASH_ENABLE_PENTER}" CACHE BOOL "" FORCE)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_CONFIGURATION_TYPES)
    set(PERFECTHASH_CONFIGURATION_TYPES
        Debug
        Release
        RelWithDebInfo
        MinSizeRel
        PGInstrument
        PGOptimize
        PGUpdate
    )
    set(CMAKE_CONFIGURATION_TYPES "${PERFECTHASH_CONFIGURATION_TYPES}" CACHE STRING "" FORCE)
    foreach(config ${CMAKE_CONFIGURATION_TYPES})
        string(TOUPPER "${config}" config_upper)
        foreach(var CMAKE_EXE_LINKER_FLAGS CMAKE_SHARED_LINKER_FLAGS CMAKE_MODULE_LINKER_FLAGS)
            if(NOT DEFINED ${var}_${config_upper})
                set(${var}_${config_upper} "" CACHE STRING "" FORCE)
            endif()
        endforeach()
    endforeach()
elseif(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

if(MSVC)
    if(POLICY CMP0091)
        cmake_policy(SET CMP0091 NEW)
    endif()
    set(PERFECTHASH_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    set(CMAKE_MSVC_RUNTIME_LIBRARY "${PERFECTHASH_MSVC_RUNTIME_LIBRARY}")

    foreach(var CMAKE_C_FLAGS_DEBUG CMAKE_CXX_FLAGS_DEBUG)
        if(DEFINED ${var})
            foreach(opt "/RTC1" "/RTCc" "/RTCs" "/RTCu" "/RTC")
                string(REPLACE "${opt}" "" ${var} "${${var}}")
            endforeach()
            string(REGEX REPLACE "[ ]+" " " ${var} "${${var}}")
            set(${var} "${${var}}" CACHE STRING "" FORCE)
        endif()
    endforeach()
endif()

set(PERFECTHASH_IS_WINDOWS FALSE)
set(PERFECTHASH_IS_LINUX FALSE)
set(PERFECTHASH_IS_MAC FALSE)
set(PERFECTHASH_IS_UNIX FALSE)
set(PERFECTHASH_IS_EMSCRIPTEN FALSE)

if(WIN32)
    set(PERFECTHASH_IS_WINDOWS TRUE)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(PERFECTHASH_IS_LINUX TRUE)
    set(PERFECTHASH_IS_UNIX TRUE)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(PERFECTHASH_IS_MAC TRUE)
    set(PERFECTHASH_IS_UNIX TRUE)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set(PERFECTHASH_IS_EMSCRIPTEN TRUE)
endif()

set(PERFECTHASH_ARCH_X86_64 FALSE)
set(PERFECTHASH_ARCH_ARM64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR)
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" PERFECTHASH_SYSTEM_PROCESSOR)
    if(PERFECTHASH_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
        set(PERFECTHASH_ARCH_X86_64 TRUE)
    elseif(PERFECTHASH_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        set(PERFECTHASH_ARCH_ARM64 TRUE)
    endif()
endif()

set(_perfecthash_static_llvm_default ON)
if(APPLE OR (MSVC AND PERFECTHASH_ARCH_ARM64))
    set(_perfecthash_static_llvm_default OFF)
endif()
option(PERFECTHASH_STATIC_LLVM "Link LLVM statically when available" ${_perfecthash_static_llvm_default})

if(PERFECTHASH_IS_LINUX)
    # Ensure installed binaries can find ../lib without LD_LIBRARY_PATH.
    set(CMAKE_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
elseif(PERFECTHASH_IS_MAC)
    set(CMAKE_INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
endif()

if(PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC)
    execute_process(
        COMMAND getconf PAGE_SIZE
        OUTPUT_VARIABLE PERFECTHASH_PAGE_SIZE
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(PERFECTHASH_PAGE_SIZE MATCHES "^[0-9]+$")
        set(_ph_page_shift 0)
        set(_ph_page_size "${PERFECTHASH_PAGE_SIZE}")
        while(_ph_page_size GREATER 1)
            math(EXPR _ph_page_size "${_ph_page_size} / 2")
            math(EXPR _ph_page_shift "${_ph_page_shift} + 1")
        endwhile()
        set(PERFECTHASH_PAGE_SHIFT "${_ph_page_shift}" CACHE INTERNAL "" FORCE)
    endif()
endif()

if(NOT PERFECTHASH_IS_EMSCRIPTEN AND NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Only 64-bit platforms are supported.")
endif()

set(PERFECTHASH_EMSCRIPTEN_COMPILE_OPTIONS "")
set(PERFECTHASH_EMSCRIPTEN_LINK_OPTIONS "")
if(PERFECTHASH_IS_EMSCRIPTEN)
    set(CMAKE_EXECUTABLE_SUFFIX ".html")
    set(PERFECTHASH_EMSCRIPTEN_COMPILE_OPTIONS
        -s ALLOW_MEMORY_GROWTH=1
        -s USE_PTHREADS=1
        -s WASM_BIGINT=1
    )
    set(PERFECTHASH_EMSCRIPTEN_LINK_OPTIONS
        ${PERFECTHASH_EMSCRIPTEN_COMPILE_OPTIONS}
        -s ASSERTIONS=1
    )
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}")

if(CMAKE_CONFIGURATION_TYPES)
    foreach(config ${CMAKE_CONFIGURATION_TYPES})
        string(TOUPPER "${config}" config_upper)
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${config_upper}
            "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${config}")
        set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${config_upper}
            "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${config}")
        set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${config_upper}
            "${CMAKE_ARCHIVE_OUTPUT_DIRECTORY}/${config}")
    endforeach()
endif()

set(PERFECTHASH_HAS_CUDA FALSE)
if(PERFECTHASH_USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24"
           AND NOT CMAKE_CROSSCOMPILING
           AND PERFECTHASH_ENABLE_NATIVE_ARCH
           AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES
           AND "$ENV{CUDAARCHS}" STREQUAL "")
            get_filename_component(_ph_cuda_bin_dir "${CMAKE_CUDA_COMPILER}" DIRECTORY)
            find_program(_ph_nvcc_device_query
                NAMES __nvcc_device_query
                HINTS "${_ph_cuda_bin_dir}"
                NO_CACHE
            )
            if(_ph_nvcc_device_query)
                execute_process(
                    COMMAND "${_ph_nvcc_device_query}"
                    RESULT_VARIABLE _ph_nvcc_dq_rc
                    OUTPUT_VARIABLE _ph_nvcc_dq_out
                    ERROR_QUIET
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                )
                if(_ph_nvcc_dq_rc EQUAL 0 AND NOT "${_ph_nvcc_dq_out}" STREQUAL "")
                    set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA architectures to compile for")
                endif()
            endif()
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        find_package(CUDAToolkit)
        if(CUDAToolkit_FOUND)
            set(PERFECTHASH_HAS_CUDA TRUE)
        else()
            message(WARNING "CUDA compiler found, but CUDAToolkit is missing. CUDA support is disabled.")
        endif()
    else()
        message(WARNING "CUDA requested, but no CUDA compiler was found. CUDA support is disabled.")
    endif()
endif()

set(PERFECTHASH_HAS_LLVM FALSE)
if(PERFECTHASH_ENABLE_LLVM)
    if(NOT LLVM_DIR)
        find_program(
            LLVM_CONFIG_EXECUTABLE
            NAMES llvm-config llvm-config-18 llvm-config-17 llvm-config-16 llvm-config-15
        )
        if(LLVM_CONFIG_EXECUTABLE)
            execute_process(
                COMMAND "${LLVM_CONFIG_EXECUTABLE}" --cmakedir
                RESULT_VARIABLE LLVM_CONFIG_RESULT
                OUTPUT_VARIABLE LLVM_CMAKE_DIR
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
            if(LLVM_CONFIG_RESULT EQUAL 0 AND EXISTS "${LLVM_CMAKE_DIR}/LLVMConfig.cmake")
                set(LLVM_DIR "${LLVM_CMAKE_DIR}" CACHE PATH "LLVM CMake directory")
            else()
                execute_process(
                    COMMAND "${LLVM_CONFIG_EXECUTABLE}" --prefix
                    RESULT_VARIABLE LLVM_PREFIX_RESULT
                    OUTPUT_VARIABLE LLVM_PREFIX_DIR
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                )
                if(LLVM_PREFIX_RESULT EQUAL 0 AND LLVM_PREFIX_DIR)
                    set(_llvm_guess_dir "${LLVM_PREFIX_DIR}/lib/cmake/llvm")
                    if(EXISTS "${_llvm_guess_dir}/LLVMConfig.cmake")
                        set(LLVM_DIR "${_llvm_guess_dir}" CACHE PATH "LLVM CMake directory")
                    endif()
                    unset(_llvm_guess_dir)
                endif()
            endif()
        endif()
    endif()

    if(PERFECTHASH_STATIC_LLVM)
        set(LLVM_LINK_LLVM_DYLIB OFF CACHE BOOL "" FORCE)
    else()
        set(LLVM_LINK_LLVM_DYLIB ON CACHE BOOL "" FORCE)
    endif()
    find_package(LLVM CONFIG)
    if(LLVM_FOUND)
        if(LLVM_PACKAGE_VERSION VERSION_LESS 15)
            message(WARNING "LLVM ${LLVM_PACKAGE_VERSION} found, but 15+ is required. The LLVM JIT is disabled.")
        else()
            message(STATUS "LLVM found: ${LLVM_PACKAGE_VERSION}")
            set(PERFECTHASH_HAS_LLVM TRUE)
        endif()
        if(WIN32 AND NOT LibXml2_FOUND)
            message(WARNING "LibXml2 not found; LLVM features that need libxml2 may be unavailable. On Windows conda-forge, install libxml2-devel or set LIBXML2_LIBRARY/LIBXML2_INCLUDE_DIR.")
        endif()
    else()
        message(WARNING "LLVM not found. The LLVM JIT is disabled.")
    endif()
endif()

if(NOT PERFECTHASH_HAS_LLVM AND
   (PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-llvm-jit" OR
    PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-rawdog-and-llvm-jit"))
    message(FATAL_ERROR
        "Profile ${PERFECTHASH_BUILD_PROFILE_NORMALIZED} requires LLVM 15 or newer. "
        "Set LLVM_DIR to the directory containing LLVMConfig.cmake.")
endif()

find_package(Threads REQUIRED)
