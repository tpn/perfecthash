# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(game-engine-lookups LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)
include(CheckCXXSourceCompiles)
function(require_game_api target source)
    if(NOT TARGET PerfectHash::${target})
        message(FATAL_ERROR "Build the SDK with ${target} enabled")
    endif()
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_REQUIRED_LIBRARIES PerfectHash::${target} ${ARGN})
    set(configs "${CMAKE_CONFIGURATION_TYPES}")
    if(NOT configs)
        set(configs "${CMAKE_BUILD_TYPE}")
    endif()
    if(NOT configs)
        set(configs NOCONFIG)
    endif()
    foreach(config IN LISTS configs)
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
        unset(GAME_API_LINKS CACHE)
        check_cxx_source_compiles("${source}" GAME_API_LINKS)
        if(NOT GAME_API_LINKS)
            message(FATAL_ERROR "Reinstall ${target} with the 64-bit CompactPilot API and native probe support")
        endif()
        if(WIN32 AND target STREQUAL "PerfectHashCuda")
            string(TOUPPER "LOCATION_${config}" location)
            get_target_property(dll PerfectHash::PerfectHashCuda "${location}")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${dll}")
            require_device_exports("${dll}")
        endif()
    endforeach()
endfunction()
# Online-only SDK profiles export the shared CPU runtime. Keep that
# specific DLL next to its consumer even when no relink is needed.
function(stage_game_runtime consumer runtime)
    add_custom_target(${consumer}-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${consumer}>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:PerfectHash::${runtime}>"
            "$<TARGET_FILE_DIR:${consumer}>"
        DEPENDS "$<TARGET_FILE:PerfectHash::${runtime}>" VERBATIM)
    add_dependencies(${consumer} ${consumer}-runtime)
endfunction()

require_game_api(PerfectHashOnlineCore [=[
    #include <PerfectHash/PerfectHashOnlineJit.h>
    int main() {
        auto volatile create = &PhOnlineJitCreateTable64Ex;
        auto volatile index64 = &PhOnlineJitIndex64;
        auto volatile metrics = &PhOnlineJitGetTableMetrics;
        auto volatile compile = &PhOnlineJitCompileTable;
        static_assert(PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT != 0);
        // This header marker shipped with native Pilot probes in 2b17e1cd.
        // It is present in CPU-only SDKs too. Older compile calls silently
        // returned success without installing native code.
        #ifndef PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS
        #error SDK predates native CompactPilot compilation
        #endif
        (void)PhOnlineJitHashXorShiftMultiplyRX;
        (void)PhOnlineJitBackendRawDogJit;
        (void)PhOnlineJitMaxIsaAuto;
        return !(create && index64 && metrics && compile);
    }
]=])

option(GAME_ABSL "Add the absl::flat_hash_map baseline" OFF)
option(GAME_TEST_RAWDOG "Exercise native scalar compilation in CTest" OFF)
add_executable(game-cpu cpu.cpp)
target_compile_features(game-cpu PRIVATE cxx_std_17)
target_link_libraries(game-cpu PRIVATE PerfectHash::PerfectHashOnlineCore)
if(WIN32)
    stage_game_runtime(game-cpu PerfectHashOnlineCore)
elseif(UNIX)
    target_compile_definitions(game-cpu PRIVATE
        GAME_CORE_PATH="$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
    target_link_libraries(game-cpu PRIVATE ${CMAKE_DL_LIBS})
endif()
if(GAME_ABSL)
    find_package(absl CONFIG REQUIRED)
    target_compile_definitions(game-cpu PRIVATE GAME_ABSL)
    target_link_libraries(game-cpu PRIVATE absl::flat_hash_map)
endif()

if(BUILD_TESTING)
    add_executable(game-workload-test test_workload.cpp)
    target_compile_features(game-workload-test PRIVATE cxx_std_17)
    add_test(NAME game.workload COMMAND game-workload-test)
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME game.crossover COMMAND "${Python3_EXECUTABLE}" -B
                 "${CMAKE_CURRENT_SOURCE_DIR}/test_crossover.py")
    endif()
    foreach(rate IN ITEMS 0 50 100)
        add_test(NAME game.cpu.miss${rate}
                 COMMAND game-cpu 10001 20003 ${rate} 1)
        set_tests_properties(game.cpu.miss${rate} PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
    endforeach()
    if(GAME_TEST_RAWDOG)
        add_test(NAME game.cpu.rawdog
                 COMMAND game-cpu 10000 20003 5 1 --rawdog-jit)
        set_tests_properties(game.cpu.rawdog PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
    endif()
    function(check_rejection name count cuda diagnostic)
        set(emulator "")
        if(CMAKE_CROSSCOMPILING)
            get_property(emulator TARGET game-cpu PROPERTY CROSSCOMPILING_EMULATOR)
        endif()
        add_test(NAME game.cpu.${name} COMMAND "${CMAKE_COMMAND}"
            "-DBENCH=$<TARGET_FILE:game-cpu>" "-DCOUNT=${count}"
            "-DDIAGNOSTIC=${diagnostic}" "-DEMULATOR=${emulator}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_rejection.cmake")
        set_tests_properties(game.cpu.${name} PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=${cuda}")
    endfunction()
    check_rejection(cuda_env 10000 1 "unset PERFECT_HASH_PILOT_CUDA")
    check_rejection(invalid 0 0 "out of range: 0")
    if(GAME_TEST_RAWDOG AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
       AND NOT CMAKE_CROSSCOMPILING)
        # Expect a separate copy of the same runtime. This exercises the
        # mismatch guard without changing loader or sanitizer precedence.
        add_executable(game-cpu-mismatch cpu.cpp)
        add_dependencies(game-cpu game-cpu-mismatch)
        target_compile_features(game-cpu-mismatch PRIVATE cxx_std_17)
        target_link_libraries(game-cpu-mismatch PRIVATE
            PerfectHash::PerfectHashOnlineCore ${CMAKE_DL_LIBS})
        set(soname "$<TARGET_SONAME_FILE_NAME:PerfectHash::PerfectHashOnlineCore>")
        set(other "${CMAKE_CURRENT_BINARY_DIR}/alternate-$<CONFIG>/${soname}")
        target_compile_definitions(game-cpu-mismatch PRIVATE
            GAME_CORE_PATH="${other}")
        add_test(NAME game.cpu.mismatch COMMAND "${CMAKE_COMMAND}"
            "-DBENCH=$<TARGET_FILE:game-cpu-mismatch>"
            "-DCLIENT=$<TARGET_FILE:game-cpu>" "-DREADELF=${CMAKE_READELF}"
            "-DCORE=$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
            "-DOTHER=${other}" "-DCOUNT=10000"
            "-DDIAGNOSTIC=requires the configured SDK runtime"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_rejection.cmake")
        set_tests_properties(game.cpu.mismatch PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
    endif()
endif()

option(GAME_CUDA "Build the CUDA spatial benchmark" OFF)
if(GAME_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(WIN32)
        include(cmake/RequireDeviceDll.cmake)
    endif()
    require_game_api(PerfectHashCuda [=[
        #include <PerfectHash/PerfectHashOnlineJit.h>
        #if !__has_include(<PerfectHash/PerfectHashCudaDeviceView.cuh>)
        #error Missing device view
        #endif
        int main() {
            auto volatile create = &PhOnlineJitCreateTableFromDeviceKeys64Ex;
            auto volatile view = &PhOnlineJitGetCudaDeviceTable;
            auto volatile release = &PhOnlineJitReleaseCudaTable;
            return !(create && view && release);
        }
    ]=] CUDA::cudart)
    function(add_spatial_client target expected_runtime)
        add_executable(${target} spatial.cu)
        target_link_libraries(${target} PRIVATE
            PerfectHash::PerfectHashCuda CUDA::cudart)
        set_target_properties(${target} PROPERTIES CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
        if(UNIX)
            set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH
                "$<TARGET_FILE_DIR:CUDA::cudart>")
        endif()
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_compile_definitions(${target} PRIVATE
                GAME_CUDA_PATH="${expected_runtime}")
            target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
        endif()
    endfunction()
    add_spatial_client(game-spatial "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
    if(WIN32)
        if(MINGW)
            target_link_options(game-spatial PRIVATE -municode)
        endif()
        if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            target_compile_options(game-spatial PRIVATE -Xcompiler=/Zc:preprocessor)
        endif()
        stage_game_runtime(game-spatial PerfectHashCuda)
        if(BUILD_TESTING)
            # Keep the import library unchanged and substitute another SDK
            # DLL lacking the device-key exports for the rejection case.
            function(test_device_exports name target)
                add_test(NAME game.dll.${name} COMMAND "${CMAKE_COMMAND}"
                    "-Dconfigured_dumpbin=${_ph_dumpbin}"
                    "-DCMAKE_OBJDUMP=${CMAKE_OBJDUMP}"
                    "-DDLL=$<TARGET_FILE:PerfectHash::${target}>"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RequireDeviceDll.cmake")
            endfunction()
            test_device_exports(matching PerfectHashCuda)
            test_device_exports(stale PerfectHashOnlineCore)
            set_tests_properties(game.dll.stale PROPERTIES
                PASS_REGULAR_EXPRESSION "Cannot verify device-key exports"
                FAIL_REGULAR_EXPRESSION "Cannot inspect")
        endif()
    endif()
    if(CUCO_ROOT)
        if(NOT EXISTS "${CUCO_ROOT}/include/cuco/static_map.cuh")
            message(FATAL_ERROR "CUCO_ROOT must point to cuCollections sources")
        endif()
        target_include_directories(game-spatial PRIVATE "${CUCO_ROOT}/include")
        target_compile_definitions(game-spatial PRIVATE GAME_CUCO)
        target_compile_options(game-spatial PRIVATE
            $<$<CUDA_COMPILER_ID:NVIDIA>:--extended-lambda>)
    endif()
    if(BUILD_TESTING)
        find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -B -c "import numpy"
            RESULT_VARIABLE numpy_status ERROR_QUIET)
        if(NOT numpy_status STREQUAL "0")
            message(FATAL_ERROR "CUDA tests require NumPy in ${Python3_EXECUTABLE}")
        endif()
        if(NOT TARGET PerfectHash::PerfectHashCreateExe)
            message(FATAL_ERROR "CUDA tests require the PerfectHashCreate executable")
        endif()
        # Binary-only output arrived after the device-key API. Inspect
        # the installed SDK header without importing the core C types.
        get_target_property(includes PerfectHash::PerfectHashCuda
            INTERFACE_INCLUDE_DIRECTORIES)
        set(binary_only "")
        foreach(dir IN LISTS includes)
            set(header "${dir}/PerfectHash/PerfectHash.h")
            if(EXISTS "${header}")
                set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                    "${header}")
                file(STRINGS "${header}" binary_only REGEX "BinaryOnly *: *1")
                break()
            endif()
        endforeach()
        if(NOT binary_only)
            message(FATAL_ERROR "CUDA tests require an SDK with --BinaryOnly")
        endif()
        set(test_args "")
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # Change only the expected file. Loading another copy can
            # disturb the compiler runtime or sanitizer library order.
            set(alternate_dir "${CMAKE_CURRENT_BINARY_DIR}/cuda-copy-$<CONFIG>")
            set(alternate "${alternate_dir}/$<TARGET_FILE_NAME:PerfectHash::PerfectHashCuda>")
            add_spatial_client(game-spatial-mismatch "${alternate}")
            add_custom_target(game-spatial-copy
                COMMAND ${CMAKE_COMMAND} -E make_directory "${alternate_dir}"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:PerfectHash::PerfectHashCuda>" "${alternate_dir}"
                DEPENDS "$<TARGET_FILE:PerfectHash::PerfectHashCuda>" VERBATIM)
            add_dependencies(game-spatial-mismatch game-spatial-copy)
            add_dependencies(game-spatial game-spatial-mismatch)
            list(APPEND test_args
                "--library-dir=$<TARGET_FILE_DIR:PerfectHash::PerfectHashCuda>"
                "--mismatch=$<TARGET_FILE:game-spatial-mismatch>"
                "--alternate=${alternate}")
        elseif(WIN32)
            # Keep test scenes on the build volume for named streams.
            # PATH treats a semicolon in a directory name as a path list.
            set(GAME_TEST_SCRATCH "${CMAKE_CURRENT_BINARY_DIR}" CACHE STRING
                "Writable Windows directory supporting named streams")
            string(REPLACE ";" "\;" scratch "${GAME_TEST_SCRATCH}")
            list(APPEND test_args "--scratch=${scratch}")
        endif()
        if(CUCO_ROOT)
            list(APPEND test_args --cuco)
        endif()
        add_test(NAME game.spatial COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/test_spatial.py"
            "$<TARGET_FILE:PerfectHash::PerfectHashCreateExe>"
            "$<TARGET_FILE:game-spatial>" ${test_args})
        set_tests_properties(game.spatial PROPERTIES
            LABELS cuda RESOURCE_LOCK cuda_gpu TIMEOUT 180)
    endif()
endif()
