# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.20)
project(PerfectHashRust LANGUAGES C CXX)

# Use the built-in machine code emitter on every platform. No host-specific
# -march=native, preassembled JIT blobs, Python, NASM, LLVM or CUDA required.
set(PERFECTHASH_BUILD_PROFILE online-rawdog-jit CACHE STRING "")
set(PERFECTHASH_ENABLE_NATIVE_ARCH OFF CACHE BOOL "")
set(PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS OFF CACHE BOOL "")
set(PERFECTHASH_NASM_EXECUTABLE "" CACHE FILEPATH "")
set(PERFECTHASH_ENABLE_INSTALL OFF CACHE BOOL "")
set(PERFECTHASH_ENABLE_TESTS OFF CACHE BOOL "")
set(BUILD_TESTING OFF CACHE BOOL "")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(WIN32)
    # The Windows message compiler writes headers into the source tree.
    # Keep those writes inside Cargo's OUT_DIR, even during cargo package.
    set(copy "${CMAKE_CURRENT_BINARY_DIR}/source")
    file(COPY "${PH_SOURCE}/CMakeLists.txt" "${PH_SOURCE}/cmake"
              "${PH_SOURCE}/include"
         DESTINATION "${copy}" NO_SOURCE_PERMISSIONS)
    file(COPY "${PH_SOURCE}/src/CMakeLists.txt" "${PH_SOURCE}/src/PerfectHash"
              "${PH_SOURCE}/src/PerfectHashAsm" "${PH_SOURCE}/src/PerfectHashVersion.rc"
         DESTINATION "${copy}/src" NO_SOURCE_PERMISSIONS)
    set(PH_SOURCE "${copy}")
endif()
add_subdirectory("${PH_SOURCE}" ph EXCLUDE_FROM_ALL)

# The release archive stages Philox.c at the path expected by upstream.
# Apply the same substitution to the development build without editing it.
get_target_property(sources PerfectHashOnlineCoreStatic SOURCES)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Philox.c")
    if(NOT "RngPhilox4x32.c" IN_LIST sources)
        message(FATAL_ERROR "Cannot identify the solver RNG in OnlineCore")
    endif()
    list(REMOVE_ITEM sources RngPhilox4x32.c)
    list(APPEND sources "${CMAKE_CURRENT_SOURCE_DIR}/Philox.c")
endif()

if(UNIX)
    # The native CLI constructor takes over SIGINT before main(). Retain
    # the solver's flag without modifying the embedding process's signals.
    if(NOT "dllmain.c" IN_LIST sources)
        message(FATAL_ERROR "Cannot identify the CLI signal handler in OnlineCore")
    endif()
    list(REMOVE_ITEM sources dllmain.c thpool.c bsthreadpool.cpp
                             bitmap.c mem.c unicode.c)
    list(APPEND sources "${CMAKE_CURRENT_SOURCE_DIR}/CtrlC.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/Threadpool.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/RtlOnline.c")
endif()
set_property(TARGET PerfectHashOnlineCoreStatic PROPERTY SOURCES "${sources}")

# The upstream online profile installs the shared target only. Export its
# static counterpart to a fixed location for single- and multi-config builds.
add_custom_target(archives ALL DEPENDS PerfectHashOnlineCoreStatic)
install(TARGETS PerfectHashOnlineCoreStatic ARCHIVE DESTINATION lib)
if(TARGET PerfectHashAsm)
    install(TARGETS PerfectHashAsm ARCHIVE DESTINATION lib)
endif()

# Exercise the bundled solver independently of the Rust integration tests.
if(PH_RUST_NATIVE_TESTS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    enable_testing()
    foreach(test IN ITEMS Bitmap Philox Threadpool)
        add_executable(${test}Test "../tests/${test}.c")
        target_link_libraries(${test}Test PRIVATE PerfectHashOnlineCoreStatic)
        target_include_directories(${test}Test PRIVATE
            "$<TARGET_PROPERTY:PerfectHashOnlineCoreStatic,INCLUDE_DIRECTORIES>")
        target_compile_definitions(${test}Test PRIVATE
            "$<TARGET_PROPERTY:PerfectHashOnlineCoreStatic,COMPILE_DEFINITIONS>")
        add_test(NAME ${test} COMMAND ${test}Test)
        set_tests_properties(${test} PROPERTIES TIMEOUT 30)
    endforeach()
    target_link_options(ThreadpoolTest PRIVATE
        -Wl,--wrap=pthread_create -Wl,--wrap=get_nprocs)
endif()
