# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(game-engine-lookups LANGUAGES CXX)
include(CTest)
find_package(PerfectHash CONFIG REQUIRED)
include(CheckCXXSourceCompiles)
if(WIN32)
    include(cmake/RequireDeviceDll.cmake)
    set(runtime_arch x64)
    if(MSVC_CXX_ARCHITECTURE_ID STREQUAL "ARM64" OR
       (NOT MSVC_CXX_ARCHITECTURE_ID AND
        CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$"))
        set(runtime_arch arm64)
    endif()
endif()
function(require_game_api target source)
    if(NOT TARGET PerfectHash::${target})
        message(FATAL_ERROR "Build the SDK with ${target} enabled")
    endif()
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_CXX_STANDARD 17)
    # Older try_compile versions cannot import an alias directly.
    set(CMAKE_REQUIRED_LIBRARIES "")
    foreach(lib IN ITEMS PerfectHash::${target} ${ARGN})
        get_target_property(underlying "${lib}" ALIASED_TARGET)
        if(underlying)
            set(lib "${underlying}")
        endif()
        list(APPEND CMAKE_REQUIRED_LIBRARIES "${lib}")
    endforeach()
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
            message(FATAL_ERROR "Reinstall ${target} with the checked 64/128-bit APIs and native probe support")
        endif()
        if(WIN32)
            string(TOUPPER "LOCATION_${config}" location)
            get_target_property(dll PerfectHash::${target} "${location}")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${dll}")
            if(target STREQUAL "PerfectHashCuda")
                require_device_exports("${dll}")
            else()
                require_core_exports("${dll}")
            endif()
        endif()
    endforeach()
endfunction()
# Online-only SDK profiles export the shared CPU runtime. Keep that
# specific DLL next to its consumer even when no relink is needed.
function(stage_game_runtime consumer runtime)
    add_custom_target(${consumer}-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${consumer}>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:PerfectHash::${runtime}>" ${ARGN}
            "$<TARGET_FILE_DIR:${consumer}>"
        DEPENDS "$<TARGET_FILE:PerfectHash::${runtime}>" ${ARGN}
        VERBATIM)
    if(runtime STREQUAL "PerfectHashCuda")
        # Keep the override path out of CMake lists. An unmatched '['
        # in a directory name would absorb the next argument. Use the
        # canonical import name even on case-sensitive volumes.
        add_custom_command(TARGET ${consumer}-runtime POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${cudart_dll}" "$<TARGET_FILE_DIR:${consumer}>/${runtime_name}"
            VERBATIM)
    endif()
    add_dependencies(${consumer} ${consumer}-runtime)
endfunction()

require_game_api(PerfectHashOnlineCore [=[
    #include <PerfectHash/PerfectHashOnlineJit.h>
    int main() {
        auto volatile version = &PhOnlineJitGetHashAbiVersion;
        auto volatile create = &PhOnlineJitCreateTable64Ex;
        auto volatile index64 = &PhOnlineJitIndex64;
        auto volatile metrics = &PhOnlineJitGetTableMetrics;
        auto volatile compile = &PhOnlineJitCompileTable;
        static_assert(PH_ONLINE_JIT_HASH_ABI_VERSION >= 4u);
        auto volatile downsize = &PhDownsizeKeys128;
        auto volatile wide = &PhOnlineJitCreateTable128Ex;
        auto volatile plan = &PhOnlineJitGetDownsizePlan128;
        auto volatile find = &PhOnlineJitFind128;
        auto volatile batch = &PhOnlineJitFind128Batch;
        (void)PhOnlineJitHashXorShiftMultiplyRX;
        (void)PhOnlineJitBackendRawDogJit;
        (void)PhOnlineJitMaxIsaAuto;
        return !(version && create && index64 && metrics && compile &&
                 downsize && wide && plan && find && batch);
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
    target_link_libraries(game-workload-test PRIVATE PerfectHash::PerfectHashOnlineCore)
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME game.runtime COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/test_runtime.py" "${CMAKE_COMMAND}")
        add_test(NAME game.crossover COMMAND "${Python3_EXECUTABLE}" -B
                 "${CMAKE_CURRENT_SOURCE_DIR}/test_crossover.py")
        if(NOT CMAKE_CROSSCOMPILING)
            add_test(NAME game.cpu.csv COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/test_cpu.py"
                "$<TARGET_FILE:game-cpu>" "$<BOOL:${GAME_ABSL}>"
                "$<BOOL:${GAME_TEST_RAWDOG}>")
            set_tests_properties(game.cpu.csv PROPERTIES
                ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
        endif()
    endif()
endif()

# Only the host-side checks can run without a target emulator.
if(BUILD_TESTING AND (NOT CMAKE_CROSSCOMPILING OR CMAKE_CROSSCOMPILING_EMULATOR))
    add_test(NAME game.workload COMMAND game-workload-test)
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
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
        # Use one definition per executable instead of LD_PRELOAD so
        # sanitizers keep their normal startup order.
        function(test_interposition target backend symbol)
            target_sources(${target} PRIVATE test_interpose.cpp)
            target_compile_features(${target} PRIVATE cxx_std_17)
            set_target_properties(${target} PROPERTIES
                ENABLE_EXPORTS ON CXX_VISIBILITY_PRESET default)
            target_compile_definitions(${target} PRIVATE GAME_OVERRIDE_${symbol})
            set(factory_args "")
            if(symbol STREQUAL "PerfectHashDllGetClassObject")
                set(factory_args "-DNM=${CMAKE_NM}"
                    "-DFACTORY_CORE=$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
            endif()
            add_test(NAME game.override.${backend}.${symbol} COMMAND "${CMAKE_COMMAND}"
                ${factory_args}
                "-DBENCH=$<TARGET_FILE:${target}>" "-DCOUNT=10000" "-DEXTRA=${ARGN}"
                "-DDIAGNOSTIC=${backend} requires the configured SDK runtime for ${symbol}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/check_rejection.cmake")
            set_tests_properties(game.override.${backend}.${symbol} PROPERTIES
                ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0;CUDA_LAUNCH_BLOCKING=0")
        endfunction()
        add_library(game-test-main OBJECT cpu.cpp)
        target_compile_features(game-test-main PUBLIC cxx_std_17)
        target_compile_definitions(game-test-main PRIVATE
            GAME_CORE_PATH="$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
        target_link_libraries(game-test-main PUBLIC
            PerfectHash::PerfectHashOnlineCore ${CMAKE_DL_LIBS})
        function(test_cpu_override backend symbol)
            set(client "game-override-${symbol}")
            add_executable(${client})
            target_link_libraries(${client} PRIVATE game-test-main)
            test_interposition(${client} "${backend}" "${symbol}" ${ARGN})
            add_dependencies(game-cpu ${client})
        endfunction()
        test_cpu_override(CPU PerfectHashDllGetClassObject)
        test_cpu_override(CPU PhOnlineJitGetHashAbiVersion)
        test_cpu_override(CPU PhOnlineJitReleaseTable)
        test_cpu_override(CPU PhOnlineJitIndex64Batch)
        test_cpu_override(RawDog PhOnlineJitCompileTableEx --rawdog-jit)
    endif()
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
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_rejection.cmake")
        set_tests_properties(game.cpu.mismatch PROPERTIES
            ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
    endif()
endif()

option(GAME_CUDA "Build the CUDA spatial and shader benchmarks" OFF)
if(GAME_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(WIN32)
        # CUDA 13 installs the shared runtime in an architecture subfolder.
        # Stage it beside both clients to keep older PATH entries out.
        set(runtime_name "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll")
        if(CUDAToolkit_VERSION_MAJOR EQUAL 11)
            set(runtime_name "cudart64_110.dll")
        endif()
    endif()
    require_game_api(PerfectHashCuda [=[
        #include <PerfectHash/PerfectHashOnlineJit.h>
        #if !__has_include(<PerfectHash/PerfectHashCudaDeviceView.cuh>)
        #error Missing device view
        #endif
        int main() {
            auto volatile create = &PhOnlineJitCreateTableFromDeviceKeys64Ex;
            auto volatile wide = &PhOnlineJitCreateTableFromDeviceKeys128Ex;
            auto volatile view = &PhOnlineJitGetCudaDeviceTable;
            auto volatile release = &PhOnlineJitReleaseCudaTable;
            return !(create && wide && view && release);
        }
    ]=] CUDA::cudart)
    get_target_property(sdk_cuda PerfectHash::PerfectHashCuda PERFECTHASH_CUDA_VERSION)
    get_target_property(sdk_static_cudart PerfectHash::PerfectHashCuda
                        PERFECTHASH_CUDA_STATIC_RUNTIME)
    # Both the SDK's default device allocator and the game clients call
    # cudaMallocAsync and cudaFreeAsync.
    if(sdk_cuda VERSION_LESS 11.2 OR CUDAToolkit_VERSION VERSION_LESS 11.2)
        message(FATAL_ERROR
            "The game clients and SDK allocator require CUDA 11.2 or newer")
    endif()
    if(sdk_static_cudart)
        set(client_cuda
            "${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")
    else()
        string(REGEX MATCH "^[0-9]+" sdk_major "${sdk_cuda}")
        if(NOT sdk_major STREQUAL "${CUDAToolkit_VERSION_MAJOR}" OR
           CUDAToolkit_VERSION VERSION_LESS sdk_cuda)
            message(FATAL_ERROR "Use a compatible CUDA toolkit for SDK ${sdk_cuda}")
        endif()
        set(client_cuda "${sdk_cuda}")
    endif()
    function(configure_cuda_client target expected_runtime)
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
                GAME_CUDA_PATH="${expected_runtime}"
                GAME_CUDART_PATH="$<TARGET_FILE:CUDA::cudart>")
            if(client_cuda VERSION_GREATER_EQUAL 12.8)
                target_compile_definitions(${target} PRIVATE GAME_STREAM_GET_DEVICE)
            endif()
            target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
        endif()
    endfunction()
    function(add_cuda_client target file expected_runtime)
        add_executable(${target} ${file})
        configure_cuda_client(${target} "${expected_runtime}")
    endfunction()
    set(cuda_runtime "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
    add_cuda_client(game-spatial spatial.cu "${cuda_runtime}")
    add_cuda_client(game-shader-cuda shader.cu "${cuda_runtime}")
    target_link_libraries(game-shader-cuda PRIVATE PerfectHash::PerfectHashOnlineCore)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/game-cudart-$<CONFIG>.txt"
            CONTENT "$<TARGET_FILE:CUDA::cudart>\n")
        target_compile_definitions(game-shader-cuda PRIVATE
            GAME_CORE_PATH="$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
    endif()
    if(WIN32)
        if(MINGW)
            target_link_options(game-spatial PRIVATE -municode)
        endif()
        if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            target_compile_options(game-spatial PRIVATE -Xcompiler=/Zc:preprocessor)
            target_compile_options(game-shader-cuda PRIVATE -Xcompiler=/Zc:preprocessor)
        endif()
        game_cuda_exports("${client_cuda}" game_runtime_symbols)
        set(GAME_CUDART_OVERRIDE "" CACHE FILEPATH "CUDA runtime for the game clients")
        if(GAME_CUDART_DLL AND NOT GAME_CUDART_OVERRIDE)
            message(STATUS "Ignoring old GAME_CUDART_DLL discovery cache. "
                "For a split installation set GAME_CUDART_OVERRIDE explicitly.")
        endif()
        select_game_runtime("${runtime_name}" "${runtime_arch}" cudart_dll)
        file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/game-cudart-$<CONFIG>.txt"
            CONTENT "${cudart_dll}\n")
        stage_game_runtime(game-spatial PerfectHashCuda)
        # Client output directories may differ. Serialize copies when
        # they coincide so parallel builds never write the same DLL.
        stage_game_runtime(game-shader-cuda PerfectHashCuda
            "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
        add_dependencies(game-shader-cuda-runtime game-cpu-runtime game-spatial-runtime)
        if(BUILD_TESTING)
            # Separate the shader in default test builds so staging for
            # another target cannot conceal a missing DLL. Respect caller
            # overrides and check the actual destination in every case.
            if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
                set_property(TARGET game-shader-cuda PROPERTY
                    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/shader")
            endif()
            function(test_shader_dependency name source filename)
                add_test(NAME game.staged.${name} COMMAND "${CMAKE_COMMAND}"
                    -E compare_files "${source}"
                    "$<TARGET_FILE_DIR:game-shader-cuda>/${filename}")
            endfunction()
            foreach(lib IN ITEMS PerfectHashOnlineCore PerfectHashCuda)
                test_shader_dependency(${lib} "$<TARGET_FILE:PerfectHash::${lib}>"
                    "$<TARGET_FILE_NAME:PerfectHash::${lib}>")
            endforeach()
            test_shader_dependency(cudart "${cudart_dll}" "${runtime_name}")

            # Keep the import library unchanged and substitute another SDK
            # DLL lacking the device-key exports for the rejection case.
            function(test_device_exports name target arch)
                add_test(NAME game.dll.${name} COMMAND "${CMAKE_COMMAND}"
                    "-Dconfigured_dumpbin=${_ph_dumpbin}"
                    "-Dconfigured_shell_dumpbin=${_ph_shell_dumpbin}"
                    "-Dconfigured_llvm_objdump=${_ph_llvm_objdump}"
                    "-Dconfigured_shell_llvm_objdump=${_ph_shell_llvm_objdump}"
                    "-Dconfigured_objdump=${_ph_objdump}"
                    "-Dconfigured_shell_objdump=${_ph_shell_objdump}"
                    "-DCMAKE_OBJDUMP=${CMAKE_OBJDUMP}"
                    "-DDLL=$<TARGET_FILE:PerfectHash::${target}>"
                    "-Druntime_arch=${arch}" "-Druntime_name=${runtime_name}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RequireDeviceDll.cmake")
            endfunction()
            test_device_exports(matching PerfectHashCuda "${runtime_arch}")
            test_device_exports(stale PerfectHashOnlineCore "${runtime_arch}")
            if(runtime_arch STREQUAL "x64")
                set(other_arch arm64)
            else()
                set(other_arch x64)
            endif()
            test_device_exports(machine PerfectHashCuda "${other_arch}")
            set_tests_properties(game.dll.machine PROPERTIES
                PASS_REGULAR_EXPRESSION "Expected ${other_arch} device DLL")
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
    if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
        find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -B -c "import numpy"
            RESULT_VARIABLE numpy_status ERROR_QUIET)
        if(NOT numpy_status STREQUAL "0")
            message(FATAL_ERROR "CUDA tests require NumPy in ${Python3_EXECUTABLE}")
        endif()
        if(NOT TARGET PerfectHash::PerfectHashCreateExe)
            message(FATAL_ERROR "CUDA tests require the PerfectHashCreate executable")
        endif()
        # Binary output and endpoint scoring arrived after the device-key
        # API. Inspect the SDK header without importing its core C types.
        get_target_property(includes PerfectHash::PerfectHashCuda
            INTERFACE_INCLUDE_DIRECTORIES)
        set(binary_only "")
        set(endpoint "")
        foreach(dir IN LISTS includes)
            set(header "${dir}/PerfectHash/PerfectHash.h")
            if(EXISTS "${header}")
                set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                    "${header}")
                file(STRINGS "${header}" binary_only REGEX "BinaryOnly *: *1")
                file(STRINGS "${header}" endpoint REGEX "LowestWindowedEndpointCacheLinesId")
                break()
            endif()
        endforeach()
        if(NOT binary_only)
            message(FATAL_ERROR "CUDA tests require an SDK with --BinaryOnly")
        endif()
        if(NOT endpoint)
            message(FATAL_ERROR "CUDA tests require LowestWindowedEndpointCacheLines")
        endif()
        add_test(NAME game.shader.cuda COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/test_cpu.py"
            "$<TARGET_FILE:game-shader-cuda>" --cuda)
        set(test_args "")
        if(sdk_static_cudart)
            list(APPEND test_args --static-cudart)
        endif()
        if(CUCO_ROOT)
            list(APPEND test_args --cuco)
        endif()
        if(WIN32)
            # Use the verified staged copy in the solver test.
            list(APPEND test_args "--cudart=$<TARGET_FILE_DIR:game-spatial>/${runtime_name}")
        endif()
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # Compile the CUDA main once for all single-symbol overrides.
            add_library(game-shader-test-main OBJECT shader.cu)
            configure_cuda_client(game-shader-test-main "${cuda_runtime}")
            target_link_libraries(game-shader-test-main PRIVATE
                PerfectHash::PerfectHashOnlineCore)
            target_compile_definitions(game-shader-test-main PRIVATE
                GAME_CORE_PATH="$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>")
            function(test_shader_override backend symbol)
                set(client "game-shader-override-${symbol}")
                add_cuda_client(${client} "$<TARGET_OBJECTS:game-shader-test-main>"
                    "${cuda_runtime}")
                target_link_libraries(${client} PRIVATE PerfectHash::PerfectHashOnlineCore)
                test_interposition(${client} "${backend}" "${symbol}")
                add_dependencies(game-shader-cuda ${client})
            endfunction()
            test_shader_override(Shader PhOnlineJitClose)
            test_shader_override(Shader PerfectHashDllGetClassObject)
            # A hidden factory makes this a positive GPU workload.
            set_tests_properties(game.override.Shader.PerfectHashDllGetClassObject
                PROPERTIES LABELS cuda RESOURCE_LOCK cuda_gpu TIMEOUT 180)
            test_shader_override(CUDA cudaRuntimeGetVersion)
            test_shader_override(CUDA cudaMallocAsync)
            test_shader_override(CUDA cudaFreeAsync)
            if(client_cuda VERSION_GREATER_EQUAL 12.8)
                test_shader_override(CUDA cudaStreamGetDevice)
            endif()

            # Change only the expected file. Loading another copy can
            # disturb the compiler runtime or sanitizer library order.
            set(alternate_dir "${CMAKE_CURRENT_BINARY_DIR}/cuda-copy-$<CONFIG>")
            set(alternate "${alternate_dir}/$<TARGET_FILE_NAME:PerfectHash::PerfectHashCuda>")
            add_cuda_client(game-spatial-mismatch spatial.cu "${alternate}")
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
                "--alternate=${alternate}"
                "--cudart=$<TARGET_FILE:CUDA::cudart>")
            if(CMAKE_READELF)
                list(APPEND test_args "--readelf=${CMAKE_READELF}"
                    "--shader=$<TARGET_FILE:game-shader-cuda>")
                add_dependencies(game-spatial game-shader-cuda)
            endif()
        endif()
        add_test(NAME game.spatial COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/test_spatial.py"
            "$<TARGET_FILE:PerfectHash::PerfectHashCreateExe>"
            "$<TARGET_FILE:game-spatial>" ${test_args})
        set_tests_properties(game.spatial game.shader.cuda PROPERTIES
            ENVIRONMENT "CUDA_LAUNCH_BLOCKING=0"
            LABELS cuda RESOURCE_LOCK cuda_gpu TIMEOUT 180)
        if(WIN32)
            set_property(TEST game.spatial APPEND PROPERTY ENVIRONMENT
                "GAME_CMAKE=${CMAKE_COMMAND}"
                "GAME_CONFIGURED_DUMPBIN=${_ph_dumpbin}"
                "GAME_CONFIGURED_SHELL_DUMPBIN=${_ph_shell_dumpbin}"
                "GAME_CONFIGURED_LLVM_OBJDUMP=${_ph_llvm_objdump}"
                "GAME_CONFIGURED_SHELL_LLVM_OBJDUMP=${_ph_shell_llvm_objdump}"
                "GAME_CONFIGURED_OBJDUMP=${_ph_objdump}"
                "GAME_CONFIGURED_SHELL_OBJDUMP=${_ph_shell_objdump}"
                "GAME_CMAKE_OBJDUMP=${CMAKE_OBJDUMP}")
        endif()
    endif()
    if(WIN32)
        # Keep the user-provided path last in the dependency list.
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cudart_dll}")
    endif()
endif()
