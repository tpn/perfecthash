cmake_minimum_required(VERSION 3.20)

project(cpp-console-online-cuda-nvrtc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(
    PH_ONLINE_CUDA_NVRTC_PREFER_SHARED
    "Prefer shared PerfectHash runtime over static."
    ON
)
option(
    PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT
    "Fetch PerfectHash from GitHub via FetchContent."
    ON
)

set(
    PERFECTHASH_GIT_REPOSITORY
    "https://github.com/tpn/perfecthash.git"
    CACHE STRING
    "PerfectHash git repository used with FetchContent."
)
set(
    PERFECTHASH_GIT_TAG
    "main"
    CACHE STRING
    "PerfectHash git ref used with FetchContent."
)
set(
    PERFECTHASH_BUILD_PROFILE
    "online-rawdog-jit"
    CACHE STRING
    "PerfectHash profile used with FetchContent."
)
set(
    PERFECTHASH_ROOT
    ""
    CACHE PATH
    "Path hint to a PerfectHash repo root, build tree, or install prefix."
)

find_package(CUDAToolkit REQUIRED)
list(GET CUDAToolkit_INCLUDE_DIRS 0 PH_ONLINE_CUDA_NVRTC_CUDA_INCLUDE_DIR)

# Reuse the same SDK for the header probe and the final link, including
# when a parent has already configured PerfectHash.
function(ph_select_online_target)
    foreach(_target IN ITEMS PerfectHash::PerfectHash PerfectHash::PerfectHashOnlineCore
                             PerfectHash::PerfectHashOnline)
        if(TARGET ${_target})
            set(PH_ONLINE_CUDA_NVRTC_TARGET ${_target} PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

set(PH_ONLINE_CUDA_NVRTC_TARGET "")
set(_ph_add_source OFF)
if(PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
    ph_select_online_target()
    if(NOT PH_ONLINE_CUDA_NVRTC_TARGET)
        include(FetchContent)
        # Inspect the selected revision before configuring it. A parent's
        # FetchContent declaration can also configure it immediately.
        FetchContent_Declare(
            PerfectHash
            GIT_REPOSITORY ${PERFECTHASH_GIT_REPOSITORY}
            GIT_TAG ${PERFECTHASH_GIT_TAG}
            SOURCE_SUBDIR include
        )
        FetchContent_MakeAvailable(PerfectHash)
        ph_select_online_target()
    endif()
    if(NOT PH_ONLINE_CUDA_NVRTC_TARGET AND perfecthash_SOURCE_DIR)
        set(_ph_includes "${perfecthash_SOURCE_DIR}/include")
        set(_ph_add_source ON)
    endif()
elseif(NOT TARGET PerfectHash::OnlineJit)
    list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../cpp-console-online-jit/cmake")
    set(PH_ONLINE_JIT_PREFER_SHARED "${PH_ONLINE_CUDA_NVRTC_PREFER_SHARED}")
    set(_ph_library_path "${CMAKE_LIBRARY_PATH}")
    if(UNIX AND PH_ONLINE_JIT_PREFER_SHARED AND NOT PH_ONLINE_JIT_LIBRARY_NAMES)
        # A checkout can have a CUDA-enabled full build alongside a
        # CPU-only online build. Let the finder select a complete SDK.
        set(PH_ONLINE_JIT_LIBRARY_NAMES PerfectHash PerfectHashOnlineCore PerfectHashOnline)
        # Keep the original verification build ahead of build/lib when
        # both have libPerfectHash.so. The finder checks SDK ownership.
        if(NOT CMAKE_LIBRARY_PATH AND "$ENV{CMAKE_LIBRARY_PATH}" STREQUAL "")
            include(PerfectHashOnlineJitRoots)
            foreach(_root IN LISTS _ph_sdk_roots)
                if(EXISTS "${_root}/build-verify-full/lib/libPerfectHash.so")
                    list(APPEND CMAKE_LIBRARY_PATH "${_root}/build-verify-full/lib")
                endif()
            endforeach()
        endif()
    endif()
    find_package(PerfectHashOnlineJit REQUIRED)
    set(CMAKE_LIBRARY_PATH "${_ph_library_path}")
endif()

if(NOT PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
    set(PH_ONLINE_CUDA_NVRTC_TARGET PerfectHash::OnlineJit)
endif()
if(PH_ONLINE_CUDA_NVRTC_TARGET)
    get_target_property(_ph_includes ${PH_ONLINE_CUDA_NVRTC_TARGET}
        INTERFACE_INCLUDE_DIRECTORIES)
endif()

# CheckLanguage skips a preset compiler. Test that the selected pair can
# compile and link before enable_language makes a missing runtime fatal.
function(ph_check_nvcc result)
    set(probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/CheckNvcc")
    set(binary "${probe}${CMAKE_EXECUTABLE_SUFFIX}")
    set(host)
    if(CMAKE_CUDA_HOST_COMPILER)
        set(host -ccbin "${CMAKE_CUDA_HOST_COMPILER}")
    elseif(NOT "$ENV{CUDAHOSTCXX}" STREQUAL "")
        set(host -ccbin "$ENV{CUDAHOSTCXX}")
    endif()
    # CMake seeds its flags from CUDAFLAGS only before the cache is initialized.
    if(DEFINED CMAKE_CUDA_FLAGS)
        set(flags "${CMAKE_CUDA_FLAGS}")
    else()
        set(flags "$ENV{CUDAFLAGS} ${CMAKE_CUDA_FLAGS_INIT}")
    endif()
    separate_arguments(flags NATIVE_COMMAND "${flags}")
    set(compiler "${CMAKE_CUDA_COMPILER}")
    list(LENGTH compiler count)
    if(count EQUAL 1 AND CMAKE_CUDA_COMPILER_ARG1)
        separate_arguments(args NATIVE_COMMAND "${CMAKE_CUDA_COMPILER_ARG1}")
        list(APPEND compiler ${args})
    endif()
    file(WRITE "${probe}.cu" [=[
#ifndef __NVCC__
#error Expected nvcc
#endif
__global__ void Probe() {}
int main() { return 0; }
]=])
    # Match nvcc's default link for CMake compiler identification.
    # It can require cudart_static even when the target uses Shared.
    file(REMOVE "${binary}")
    execute_process(
        COMMAND ${compiler} ${host} ${flags} -std=c++17 "${probe}.cu" -o "${binary}"
        RESULT_VARIABLE status OUTPUT_QUIET ERROR_QUIET
    )
    if(NOT status EQUAL 0 OR NOT EXISTS "${binary}")
        message(STATUS "nvcc probe failed. Building NVRTC only.")
        set(${result} OFF PARENT_SCOPE)
    endif()
endfunction()

# CheckLanguage uses a fresh cache. Pass the same flags as the final
# build when testing a Visual Studio toolset or a solver-only compiler.
macro(ph_check_cuda_language)
    include(CheckLanguage)
    set(_ph_saved_flags "$ENV{CUDAFLAGS}")
    if(DEFINED CMAKE_CUDA_FLAGS)
        set(ENV{CUDAFLAGS} "${CMAKE_CUDA_FLAGS} -std=c++17")
    else()
        set(ENV{CUDAFLAGS} "${_ph_saved_flags} ${CMAKE_CUDA_FLAGS_INIT} -std=c++17")
    endif()
    check_language(CUDA)
    set(ENV{CUDAFLAGS} "${_ph_saved_flags}")
endmacro()

# Cache the user's preference and resolve AUTO afresh when the SDK changes.
set(PH_ONLINE_CUDA_ENABLE_AOT AUTO CACHE STRING "Precompile CUDA lookup kernels with nvcc.")
set_property(CACHE PH_ONLINE_CUDA_ENABLE_AOT PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${PH_ONLINE_CUDA_ENABLE_AOT}" _ph_aot_mode)
if(_ph_aot_mode MATCHES "^(1|TRUE|YES|Y)$")
    set(_ph_aot_mode ON)
elseif(_ph_aot_mode MATCHES "^(0|FALSE|NO|N)$")
    set(_ph_aot_mode OFF)
elseif(NOT _ph_aot_mode MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "PH_ONLINE_CUDA_ENABLE_AOT must be AUTO, ON or OFF.")
endif()

set(_ph_solver "${PERFECTHASH_USE_CUDA}")
if(NOT DEFINED PERFECTHASH_USE_CUDA)
    set(_ph_solver "${USE_CUDA}")
endif()
if(_ph_add_source AND _ph_solver)
    set(_ph_build_solver ON)
endif()

# Leave explicit targets alone. Avoid caching a compiler default as a
# user selection. A fresh native query below can override this fallback.
if(NOT CMAKE_CROSSCOMPILING AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES
   AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(_ph_auto_arch ON)
    set(CMAKE_CUDA_ARCHITECTURES OFF)
endif()

if(_ph_build_solver OR NOT _ph_aot_mode STREQUAL "OFF")
    # Retry CheckLanguage's cached miss, respecting explicit overrides.
    get_property(_ph_help CACHE CMAKE_CUDA_COMPILER PROPERTY HELPSTRING)
    if(CMAKE_CUDA_COMPILER STREQUAL "NOTFOUND" AND _ph_help STREQUAL "CUDA compiler")
        unset(CMAKE_CUDA_COMPILER CACHE)
    endif()
endif()

# A local SDK may expose the leaf itself. The driver includes <PerfectHash/...>.
set(_ph_include_parent "")
foreach(_dir IN LISTS _ph_includes)
    string(REGEX REPLACE "^[$]<BUILD_INTERFACE:(.*)>$" "\\1" _dir "${_dir}")
    if(EXISTS "${_dir}/PerfectHash/PerfectHashOnlineJit.h")
        set(_ph_headers "${_dir}/PerfectHash")
        break()
    elseif(EXISTS "${_dir}/PerfectHashOnlineJit.h")
        set(_ph_headers "${_dir}")
        get_filename_component(_ph_include_name "${_dir}" NAME)
        if(_ph_include_name STREQUAL "PerfectHash")
            get_filename_component(_ph_include_parent "${_dir}" DIRECTORY)
        endif()
        break()
    endif()
endforeach()

set(_ph_aot OFF)
if(NOT _ph_aot_mode STREQUAL "OFF")
    if(EXISTS "${_ph_headers}/PerfectHashOnlineJitCudaRuntime.cuh")
        file(STRINGS "${_ph_headers}/PerfectHashOnlineJit.h" _ph_descriptor
            REGEX "PhOnlineJitGetCudaTableDescriptor")
    endif()
    if(_ph_descriptor)
        # Visual Studio selects its own CUDA toolset and requires MSBuild
        # integration. Other generators need our host compiler and flags,
        # which CheckLanguage's subproject would drop.
        if(CMAKE_GENERATOR MATCHES "^Visual Studio")
            if(CMAKE_CUDA_COMPILER AND NOT CMAKE_CUDA_COMPILER_LOADED)
                # A preset nvcc path would bypass the toolset check.
                unset(CMAKE_CUDA_COMPILER)
                unset(CMAKE_CUDA_COMPILER CACHE)
            endif()
            ph_check_cuda_language()
        elseif(NOT DEFINED CMAKE_CUDA_COMPILER)
            set(_ph_auto_nvcc ON)
            if(NOT "$ENV{CUDACXX}" STREQUAL "")
                get_filename_component(CMAKE_CUDA_COMPILER "$ENV{CUDACXX}"
                    PROGRAM PROGRAM_ARGS _ph_args)
                if(_ph_args AND NOT DEFINED CMAKE_CUDA_COMPILER_ARG1)
                    set(CMAKE_CUDA_COMPILER_ARG1 "${_ph_args}")
                    set(_ph_auto_args ON)
                endif()
            else()
                set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
            endif()
        endif()
        set(_ph_enable_cuda "${CMAKE_CUDA_COMPILER}")
        if(_ph_enable_cuda AND _ph_aot_mode STREQUAL "AUTO"
           AND NOT CMAKE_GENERATOR MATCHES "^Visual Studio")
            ph_check_nvcc(_ph_enable_cuda)
        endif()
        if(_ph_enable_cuda)
            if(_ph_auto_nvcc)
                set(CMAKE_CUDA_COMPILER "${CMAKE_CUDA_COMPILER}" CACHE FILEPATH "CUDA compiler")
            endif()
            if(CMAKE_CUDA_COMPILER_ARG1)
                set(CMAKE_CUDA_COMPILER_ARG1 "${CMAKE_CUDA_COMPILER_ARG1}"
                    CACHE STRING "Arguments to CUDA compiler")
                list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES CMAKE_CUDA_COMPILER_ARG1)
            endif()
            enable_language(CUDA)
            if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
                set(_ph_aot ON)
            endif()
        elseif(_ph_auto_nvcc)
            # Let the fetched solver perform its own compiler discovery.
            unset(CMAKE_CUDA_COMPILER)
            if(_ph_auto_args)
                unset(CMAKE_CUDA_COMPILER_ARG1)
            endif()
        endif()
        if(NOT _ph_aot AND _ph_aot_mode STREQUAL "ON")
            message(FATAL_ERROR "PH_ONLINE_CUDA_ENABLE_AOT=ON requires a working nvcc.")
        endif()
    elseif(_ph_aot_mode STREQUAL "ON")
        message(FATAL_ERROR "PH_ONLINE_CUDA_ENABLE_AOT=ON requires a PerfectHash SDK with "
            "PerfectHashOnlineJitCudaRuntime.cuh and PhOnlineJitGetCudaTableDescriptor.")
    else()
        message(STATUS "Selected PerfectHash SDK lacks AOT support. Building NVRTC only.")
    endif()
endif()

# The fetched solver may use CUDA even when AOT lookup is disabled.
if(_ph_build_solver AND NOT CMAKE_CUDA_COMPILER_LOADED)
    # CheckLanguage's subproject does not inherit CUDAToolkit_ROOT.
    # With no AOT probe, pass it the selected toolkit's compiler.
    if(NOT _ph_descriptor AND NOT DEFINED CMAKE_CUDA_COMPILER
       AND NOT CMAKE_GENERATOR MATCHES "^Visual Studio"
       AND "$ENV{CUDACXX}" STREQUAL "" AND CUDAToolkit_NVCC_EXECUTABLE)
        set(ENV{CUDACXX} "${CUDAToolkit_NVCC_EXECUTABLE}")
        ph_check_cuda_language()
        unset(ENV{CUDACXX})
        if(NOT CMAKE_CUDA_COMPILER)
            # An NVRTC installation can lack the static runtime needed
            # by nvcc. Allow normal compiler discovery to try PATH.
            unset(CMAKE_CUDA_COMPILER)
            unset(CMAKE_CUDA_COMPILER CACHE)
        endif()
    endif()
    ph_check_cuda_language()
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
    endif()
endif()
# The selected toolset can differ from the NVRTC toolkit. CUDA 12
# defaults to sm_52, below the solver's minimum.
if(_ph_auto_arch AND _ph_build_solver AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13")
    set(CMAKE_CUDA_ARCHITECTURES 70)
endif()

# Match PerfectHashProject.cmake. Probe on each configure since the
# compiler's cached native architecture can outlive device visibility.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24" AND _ph_auto_arch
   AND CMAKE_CUDA_COMPILER_LOADED AND (_ph_aot OR _ph_build_solver)
   AND (NOT DEFINED PERFECTHASH_ENABLE_NATIVE_ARCH OR PERFECTHASH_ENABLE_NATIVE_ARCH))
    # A compiler wrapper may live outside the toolkit. Resolve the toolkit's
    # own nvcc, which can itself be a symlink in a conda environment.
    set(_ph_nvcc "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}/bin/nvcc${CMAKE_EXECUTABLE_SUFFIX}")
    if(NOT EXISTS "${_ph_nvcc}")
        set(_ph_nvcc "${CMAKE_CUDA_COMPILER}")
    endif()
    file(REAL_PATH "${_ph_nvcc}" _ph_nvcc)
    get_filename_component(_ph_bin "${_ph_nvcc}" DIRECTORY)
    get_filename_component(_ph_compiler_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
    find_program(_ph_query __nvcc_device_query NO_CACHE
        HINTS "${_ph_bin}" "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}/bin" "${_ph_compiler_bin}")
    if(_ph_query)
        execute_process(COMMAND "${_ph_query}" RESULT_VARIABLE _ph_status
                        OUTPUT_VARIABLE _ph_devices OUTPUT_STRIP_TRAILING_WHITESPACE
                        ERROR_QUIET)
        if(_ph_status EQUAL 0 AND _ph_devices MATCHES "^[0-9]+(,[0-9]+)*$")
            # Native targets every visible GPU. All must be supported by
            # this compiler and, when requested, the Chm02 solver.
            execute_process(COMMAND "${_ph_nvcc}" --list-gpu-code
                            OUTPUT_VARIABLE _ph_codes ERROR_QUIET)
            string(REGEX MATCHALL "sm_[0-9]+" _ph_codes "${_ph_codes}")
            set(_ph_native ON)
            string(REPLACE "," ";" _ph_archs "${_ph_devices}")
            foreach(_arch IN LISTS _ph_archs)
                if(NOT "sm_${_arch}" IN_LIST _ph_codes OR
                   (_ph_build_solver AND _arch LESS 70))
                    set(_ph_native OFF)
                    break()
                endif()
            endforeach()
            if(_ph_native)
                set(CMAKE_CUDA_ARCHITECTURES native)
            endif()
        endif()
    endif()
endif()

set(PH_ONLINE_CUDA_NVRTC_LLVM_TARGET "")

if(_ph_add_source)
    set(PERFECTHASH_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(PERFECTHASH_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
    set(PERFECTHASH_BUILD_PROFILE "${PERFECTHASH_BUILD_PROFILE}" CACHE STRING "" FORCE)

    add_subdirectory("${perfecthash_SOURCE_DIR}" "${perfecthash_BINARY_DIR}")
    ph_select_online_target()
endif()

if(PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
    if(NOT PH_ONLINE_CUDA_NVRTC_TARGET)
        message(
            FATAL_ERROR
            "FetchContent build did not expose PerfectHash online targets. "
            "Verify PERFECTHASH_BUILD_PROFILE='${PERFECTHASH_BUILD_PROFILE}'."
        )
    endif()

    # A parent's FetchContent declaration can configure PerfectHash
    # before this example probes the compiler. Check the actual target.
    if(_ph_solver AND NOT TARGET PerfectHash::PerfectHashCuda)
        message(FATAL_ERROR
            "The fetched Chm02 solver requires a CUDA compiler and the "
            "PerfectHashCuda target. Set PERFECTHASH_USE_CUDA=OFF to build "
            "with CPU solving only.")
    endif()

    if(_ph_solver)
        # Check the target itself. A CUDA 12 parent can already have
        # initialized the architecture to the compiler default (52).
        get_target_property(_ph_archs PerfectHash::PerfectHashCuda CUDA_ARCHITECTURES)
        foreach(_arch IN LISTS _ph_archs)
            if(_arch MATCHES "^([0-9]+)(-real|-virtual)?$" AND CMAKE_MATCH_1 LESS 70)
                message(FATAL_ERROR
                    "The Chm02 solver requires SM 7.0 or later, got ${_arch}. "
                    "Set CMAKE_CUDA_ARCHITECTURES in the parent before "
                    "configuring PerfectHash or set PERFECTHASH_USE_CUDA=OFF.")
            endif()
        endforeach()
    endif()

    if(TARGET PerfectHash::PerfectHashLLVM)
        set(PH_ONLINE_CUDA_NVRTC_LLVM_TARGET PerfectHash::PerfectHashLLVM)
    endif()
endif()
set(PH_ONLINE_CUDA_NVRTC_RUNTIME_TARGET ${PH_ONLINE_CUDA_NVRTC_TARGET})

add_executable(cpp-console-online-cuda-nvrtc
    src/main.cpp
)

# The two extra enum constants arrived together without a hash ABI bump.
# Older NVRTC-only SDKs still support the original four symmetric hashes.
if(EXISTS "${_ph_headers}/PerfectHashOnlineJit.h")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${_ph_headers}/PerfectHashOnlineJit.h")
    file(STRINGS "${_ph_headers}/PerfectHashOnlineJit.h" _ph_xor_hash
        REGEX "PhOnlineJitHashMultiplyXorShiftMultiplyRX")
    if(_ph_xor_hash)
        target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
            PH_ONLINE_CUDA_HAS_XOR_SHIFT_MULTIPLY)
    endif()
endif()

if(_ph_aot)
    target_sources(cpp-console-online-cuda-nvrtc PRIVATE src/aot.cu)
    target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE PH_ONLINE_CUDA_ENABLE_AOT)
    set_target_properties(cpp-console-online-cuda-nvrtc PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
        CUDA_RUNTIME_LIBRARY Shared
    )
endif()
if(TARGET PerfectHash::PerfectHashCuda)
    # The online library loads the GPU solver dynamically.
    add_dependencies(cpp-console-online-cuda-nvrtc PerfectHash::PerfectHashCuda)
endif()

target_link_libraries(cpp-console-online-cuda-nvrtc
    PRIVATE
        ${PH_ONLINE_CUDA_NVRTC_TARGET}
        ${CMAKE_DL_LIBS}
        CUDA::cudart
        CUDA::nvrtc
        CUDA::nvJitLink
        CUDA::cuda_driver
)

if(_ph_include_parent)
    target_include_directories(cpp-console-online-cuda-nvrtc PRIVATE "${_ph_include_parent}")
endif()

target_compile_definitions(
    cpp-console-online-cuda-nvrtc
    PRIVATE
        PH_CUDA_INCLUDE_DIR="${PH_ONLINE_CUDA_NVRTC_CUDA_INCLUDE_DIR}"
)

set(_ph_nvrtc_cccl "${PH_ONLINE_CUDA_NVRTC_CUDA_INCLUDE_DIR}/cccl")
if(EXISTS "${_ph_nvrtc_cccl}/cuda/std/cstddef" AND
   EXISTS "${_ph_nvrtc_cccl}/cuda/std/cstdint" AND
   NOT (EXISTS "${PH_ONLINE_CUDA_NVRTC_CUDA_INCLUDE_DIR}/stddef.h" AND
        EXISTS "${PH_ONLINE_CUDA_NVRTC_CUDA_INCLUDE_DIR}/stdint.h"))
    target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
        PH_NVRTC_CCCL_INCLUDE_DIR="${_ph_nvrtc_cccl}")
endif()

if(PH_ONLINE_CUDA_NVRTC_LLVM_TARGET)
    target_compile_definitions(
        cpp-console-online-cuda-nvrtc
        PRIVATE
            PH_ONLINE_JIT_LLVM_LIBRARY_PATH="$<TARGET_FILE:${PH_ONLINE_CUDA_NVRTC_LLVM_TARGET}>"
    )
elseif(NOT PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT AND PERFECTHASH_ONLINE_JIT_LLVM_LIBRARY)
    target_compile_definitions(
        cpp-console-online-cuda-nvrtc
        PRIVATE
            PH_ONLINE_JIT_LLVM_LIBRARY_PATH="${PERFECTHASH_ONLINE_JIT_LLVM_LIBRARY}"
    )
endif()

set(_ph_runtime_dirs)
if(PH_ONLINE_CUDA_NVRTC_RUNTIME_TARGET)
    list(APPEND _ph_runtime_dirs "$<TARGET_FILE_DIR:${PH_ONLINE_CUDA_NVRTC_RUNTIME_TARGET}>")
endif()
if(PH_ONLINE_CUDA_NVRTC_LLVM_TARGET)
    list(APPEND _ph_runtime_dirs "$<TARGET_FILE_DIR:${PH_ONLINE_CUDA_NVRTC_LLVM_TARGET}>")
endif()
list(APPEND _ph_runtime_dirs
    "$<TARGET_FILE_DIR:CUDA::cudart>"
    "$<TARGET_FILE_DIR:CUDA::nvrtc>"
    "$<TARGET_FILE_DIR:CUDA::nvJitLink>"
)
list(REMOVE_DUPLICATES _ph_runtime_dirs)

if(_ph_runtime_dirs AND (APPLE OR UNIX))
    string(JOIN ";" _ph_build_rpath ${_ph_runtime_dirs})
    set_property(
        TARGET cpp-console-online-cuda-nvrtc
        PROPERTY BUILD_RPATH "${_ph_build_rpath}"
    )
endif()

if(WIN32)
    # Keep the helper with the staging manifest. A standalone copy can
    # switch from fetched sources to an installed package with no sources.
    set(_ph_state "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/perfecthash-runtime")
    set(_ph_stage "${_ph_state}/StagePerfectHashRuntime.cmake")
    set(_ph_helper "cpp-console-online-jit/cmake/StagePerfectHashRuntime.cmake")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../${_ph_helper}")
        configure_file("../${_ph_helper}" "${_ph_stage}" COPYONLY)
    elseif(perfecthash_SOURCE_DIR AND EXISTS "${perfecthash_SOURCE_DIR}/examples/${_ph_helper}")
        configure_file("${perfecthash_SOURCE_DIR}/examples/${_ph_helper}" "${_ph_stage}" COPYONLY)
    elseif(NOT EXISTS "${_ph_stage}")
        message(STATUS "No runtime staging helper. Add PerfectHash DLLs to PATH.")
        return()
    endif()

    # The solver loads by name. Update the staged set on SDK changes,
    # including when the executable itself is already up to date.
    if(PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
        set(_ph_runtime_files)
        foreach(_target IN ITEMS ${PH_ONLINE_CUDA_NVRTC_RUNTIME_TARGET}
                                 ${PH_ONLINE_CUDA_NVRTC_LLVM_TARGET}
                                 PerfectHash::PerfectHashCuda)
            if(TARGET ${_target})
                get_target_property(_type ${_target} TYPE)
                if(_type STREQUAL "SHARED_LIBRARY" OR _type STREQUAL "MODULE_LIBRARY")
                    list(APPEND _ph_runtime_files "$<TARGET_FILE:${_target}>")
                endif()
            endif()
        endforeach()
    else()
        set(_ph_runtime_files "${PERFECTHASH_ONLINE_JIT_RUNTIME_FILES}")
    endif()
    add_custom_target(cpp-console-online-cuda-nvrtc-runtime
        COMMAND ${CMAKE_COMMAND} "-Dfiles=${_ph_runtime_files}"
                "-Ddestination=$<TARGET_FILE_DIR:cpp-console-online-cuda-nvrtc>"
                "-Dstate_dir=${_ph_state}"
                -P "${_ph_stage}"
        DEPENDS "${_ph_runtime_files}"
        VERBATIM)
    add_dependencies(cpp-console-online-cuda-nvrtc cpp-console-online-cuda-nvrtc-runtime)
endif()
