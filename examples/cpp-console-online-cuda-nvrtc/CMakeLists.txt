# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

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
set(_ph_nvrtc_default OFF)
if(TARGET CUDA::nvrtc AND TARGET CUDA::nvJitLink)
    set(_ph_nvrtc_default ON)
endif()
option(PH_ONLINE_CUDA_ENABLE_NVRTC "Build NVRTC PTX and LTO lookup modes." ${_ph_nvrtc_default})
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
        message(STATUS "nvcc probe failed. Disabling AOT lookup.")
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
        message(STATUS "Selected PerfectHash SDK lacks AOT support. Disabling AOT lookup.")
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

# Creation and compilation take pointers to flag unions starting with ABI 4.
if(EXISTS "${_ph_headers}/PerfectHashOnlineJit.h")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${_ph_headers}/PerfectHashOnlineJit.h")
    file(STRINGS "${_ph_headers}/PerfectHashOnlineJit.h" _ph_create_flags
        REGEX "^typedef union _PH_ONLINE_JIT_CREATE_FLAGS ")
    if(NOT _ph_create_flags)
        message(FATAL_ERROR "Use a PerfectHash SDK with hash ABI 4.")
    endif()
    file(STRINGS "${_ph_headers}/PerfectHashOnlineJit.h" _ph_xor_hash
        REGEX "PhOnlineJitHashMultiplyXorShiftMultiplyRX")
    if(_ph_xor_hash)
        target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
            PH_ONLINE_CUDA_HAS_XOR_SHIFT_MULTIPLY)
    endif()
    file(STRINGS "${_ph_headers}/PerfectHashOnlineJit.h" _ph_rawdog_ptx
        REGEX "PhOnlineJitGetCudaPtxEx")
    file(STRINGS "${_ph_headers}/PerfectHashOnlineJit.h" _ph_reusable_ptx
        REGEX "PhOnlineJitGetCudaPtxSupportedFlags")
endif()

# The device-key entry points live in PerfectHashCuda. For an imported
# SDK, use the same configuration as the selected online library. A newer
# header alone does not prove that a previous build exports the new API.
function(ph_imported_pair target config output runtime)
    if(ARGC GREATER 4)
        set(${ARGV4} "${config}" PARENT_SCOPE)
    endif()
    set(path "")
    string(TOUPPER "${config}" upper)
    if(upper STREQUAL "")
        set(upper NOCONFIG)
    endif()
    get_property(mapped TARGET ${target} PROPERTY "MAP_IMPORTED_CONFIG_${upper}" SET)
    if(mapped)
        get_property(configs TARGET ${target} PROPERTY "MAP_IMPORTED_CONFIG_${upper}")
        if(NOT configs)
            set(configs "-")
        endif()
    else()
        get_property(imported TARGET ${target} PROPERTY IMPORTED_CONFIGURATIONS)
        set(configs "${upper}" "-" ${imported})
    endif()
    foreach(name IN LISTS configs)
        set(suffix "")
        set(matched "")
        if(name AND NOT name STREQUAL "-")
            string(TOUPPER "${name}" name_upper)
            set(suffix "_${name_upper}")
            set(matched "${name}")
            foreach(candidate IN LISTS CMAKE_CONFIGURATION_TYPES)
                string(TOUPPER "${candidate}" candidate_upper)
                if(candidate_upper STREQUAL name_upper)
                    set(matched "${candidate}")
                    break()
                endif()
            endforeach()
        endif()
        if(WIN32)
            get_target_property(path ${target} "IMPORTED_IMPLIB${suffix}")
        endif()
        if(NOT path)
            get_target_property(path ${target} "IMPORTED_LOCATION${suffix}")
        endif()
        if(path)
            set(${output} "${path}" PARENT_SCOPE)
            if(ARGC GREATER 4 AND matched)
                set(${ARGV4} "${matched}" PARENT_SCOPE)
            endif()
            if(WIN32)
                get_target_property(location ${target} "IMPORTED_LOCATION${suffix}")
                if(suffix AND NOT location)
                    get_target_property(location ${target} IMPORTED_LOCATION)
                endif()
                if(NOT location MATCHES "\\.[Dd][Ll][Ll]$")
                    set(location "")
                endif()
                set(bundle "")
                if(matched AND _ph_bundle_${matched})
                    set(bundle "${_ph_bundle_${matched}}")
                elseif(NOT matched AND DEFINED _ph_default_core)
                    set(bundle "_ph_default")
                endif()
                if(target STREQUAL "PerfectHash::OnlineJit" AND bundle AND ${bundle}_core)
                    # The finder already resolved every file in this bundle.
                    set(location "${${bundle}_core}")
                elseif(target STREQUAL PH_ONLINE_CUDA_NVRTC_TARGET AND NOT location)
                    set(location "${PERFECTHASH_ONLINE_JIT_RUNTIME_DLL}")
                endif()
                set(${runtime} "${location}" PARENT_SCOPE)
            endif()
            return()
        endif()
    endforeach()
endfunction()

if(WIN32)
    include("${CMAKE_CURRENT_LIST_DIR}/cmake/CheckDeviceDll.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/cmake/PtxRuntime.cmake")
endif()

# Parents may provide an import library and the SDK's list of staged
# runtime files instead of an imported DLL location. Accept literal paths
# and the same configuration guards as the SDK finder. Do not validate
# one copy of a DLL and then stage another copy with the same name.
function(ph_staged_runtime config library location result)
    set(${result} "" PARENT_SCOPE)
    if(location)
        get_filename_component(name "${location}" NAME)
    else()
        get_filename_component(stem "${library}" NAME_WE)
        set(name "${stem}.dll")
    endif()
    string(TOLOWER "${name}" expected)
    string(TOUPPER "${config}" active)
    # A single configuration guard can enclose several DLLs. Resolve
    # complete guards before iterating over the semicolon-separated list.
    string(REPLACE "$<CONFIG>" "${config}" files "${PERFECTHASH_ONLINE_JIT_RUNTIME_FILES}")
    while(files MATCHES "[$]<[$]<CONFIG:([^>]+)>:([^>]*)>")
        set(expression "${CMAKE_MATCH_0}")
        string(TOUPPER "${CMAKE_MATCH_1}" guard)
        set(payload "${CMAKE_MATCH_2}")
        string(REPLACE "," ";" guard "${guard}")
        if(NOT active IN_LIST guard)
            set(payload "")
        endif()
        string(REPLACE "${expression}" "${payload}" files "${files}")
    endwhile()
    foreach(file IN LISTS files)
        get_filename_component(filename "${file}" NAME)
        string(TOLOWER "${filename}" filename)
        if(filename STREQUAL expected)
            if(location)
                ph_same_runtime("${location}" "${file}" same)
                if(NOT same)
                    message(STATUS "Conflicting runtime paths for ${name} in ${config}")
                    return()
                endif()
            endif()
            set(location "${file}")
        endif()
    endforeach()
    set(${result} "${location}" PARENT_SCOPE)
endfunction()

# A local SDK can have current headers and an older binary. Try the
# actual imported target so static dependencies and configuration
# mappings match the executable. In-tree targets build with their headers.
function(ph_check_imported_ptx config)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
    set(CMAKE_REQUIRED_INCLUDES "${_ph_headers}")
    get_target_property(online ${PH_ONLINE_CUDA_NVRTC_TARGET} ALIASED_TARGET)
    if(NOT online)
        set(online ${PH_ONLINE_CUDA_NVRTC_TARGET})
    endif()
    set(CMAKE_REQUIRED_LIBRARIES ${online} ${CMAKE_DL_LIBS})
    unset(_ph_links_ptx CACHE)
    check_cxx_source_compiles([=[
        #include <PerfectHashOnlineJit.h>
        int main() {
            auto volatile emit = &PhOnlineJitGetCudaPtxEx;
            auto volatile release = &PhOnlineJitFreeCudaPtx;
            return !(emit && release);
        }
    ]=] _ph_links_ptx)
    if(_ph_links_ptx AND _ph_reusable_ptx)
        # The flags query was introduced with parameterized kernels.
        # Check the import without executing target code on the host.
        unset(_ph_links_reusable CACHE)
        check_cxx_source_compiles([=[
            #include <PerfectHashOnlineJit.h>
            int main() {
                PH_ONLINE_JIT_CUDA_PTX_FLAGS supported{};
                return PhOnlineJitGetCudaPtxSupportedFlags(&supported) != 0 ||
                       !supported.Parameterized;
            }
        ]=] _ph_links_reusable)
    endif()
    set(runtime "")
    set(effective "${config}")
    # The SDK finder associates its runtime bundle with the public target,
    # even when that name is an alias for the library used by try_compile.
    ph_imported_pair(${PH_ONLINE_CUDA_NVRTC_TARGET} "${config}" library runtime effective)
    if(library)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${library}")
    endif()
    if(WIN32)
        get_target_property(type ${online} TYPE)
        if(type STREQUAL "UNKNOWN_LIBRARY")
            # The SDK finder can import a static archive as UNKNOWN. Check
            # the effective definitions even when a DLL was also supplied.
            unset(_ph_static_online CACHE)
            check_cxx_source_compiles([=[
                #ifndef PERFECT_HASH_ONLINE_JIT_STATIC
                #error Expected a static online library
                #endif
                int main() { return 0; }
            ]=] _ph_static_online)
        elseif(type STREQUAL "STATIC_LIBRARY")
            set(_ph_static_online TRUE)
        else()
            set(_ph_static_online FALSE)
        endif()
        if(NOT _ph_static_online)
            # A parent may append DLLs after the finder selects a bundle.
            # Keep the configured directory available to solver discovery.
            if(NOT PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
                ph_staged_runtime("${effective}" "${library}" "${runtime}" runtime)
            endif()
            if(runtime)
                set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${runtime}")
                ph_check_ptx_dll("${runtime}" _ph_links_runtime _ph_runtime_reusable)
                if(NOT _ph_links_runtime)
                    set(_ph_links_ptx FALSE)
                else()
                    # An imported location alone is enough to link. Stage
                    # that exact DLL even if the parent omitted its file list.
                    if(CMAKE_CONFIGURATION_TYPES)
                        list(APPEND _ph_ptx_runtime "$<$<CONFIG:${config}>:${runtime}>")
                    else()
                        list(APPEND _ph_ptx_runtime "${runtime}")
                    endif()
                    set(_ph_ptx_runtime "${_ph_ptx_runtime}" PARENT_SCOPE)
                endif()
                if(NOT _ph_runtime_reusable)
                    set(_ph_links_reusable FALSE)
                endif()
            else()
                message(STATUS "Cannot identify the online DLL. Set PERFECTHASH_ONLINE_JIT_RUNTIME_DLL.")
                set(_ph_links_ptx FALSE)
            endif()
        endif()
    endif()
    cmake_pop_check_state()
    if(NOT _ph_links_ptx)
        message(STATUS "Could not verify both PTX entry points. Disabling rawdog-ptx.")
        set(_ph_rawdog_ptx FALSE PARENT_SCOPE)
    elseif(_ph_reusable_ptx AND NOT _ph_links_reusable)
        message(STATUS "Could not verify reusable PTX support. Disabling reusable PTX and cubins.")
        set(_ph_reusable_ptx FALSE PARENT_SCOPE)
    endif()
endfunction()

set(_ph_ptx_runtime "")
get_target_property(_ph_online_imported ${PH_ONLINE_CUDA_NVRTC_TARGET} IMPORTED)
if(_ph_rawdog_ptx AND _ph_online_imported)
    if(CMAKE_CONFIGURATION_TYPES)
        foreach(_config IN LISTS CMAKE_CONFIGURATION_TYPES)
            ph_check_imported_ptx("${_config}")
            if(NOT _ph_rawdog_ptx)
                break()
            endif()
        endforeach()
    else()
        ph_check_imported_ptx("${CMAKE_BUILD_TYPE}")
    endif()
endif()
if(_ph_rawdog_ptx)
    target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
        PH_ONLINE_CUDA_HAS_RAWDOG_PTX)
    if(_ph_reusable_ptx)
        target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
            PH_ONLINE_CUDA_HAS_REUSABLE_PTX)
    endif()
else()
    set(_ph_reusable_ptx FALSE)
    if(NOT PH_ONLINE_CUDA_ENABLE_NVRTC)
        message(FATAL_ERROR "To build without NVRTC, select an SDK that provides "
            "PhOnlineJitGetCudaPtxEx and PhOnlineJitFreeCudaPtx.")
    endif()
endif()

function(ph_device_pair config)
    set(_ph_device_missing TRUE PARENT_SCOPE)
    set(library "")
    set(dll "")
    set(candidates "")
    if(PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
        ph_imported_pair(PerfectHash::PerfectHashCuda "${config}" library dll)
    else()
        set(online "")
        set(runtime "")
        set(effective "${config}")
        ph_imported_pair(PerfectHash::OnlineJit "${config}" online runtime effective)
        if(NOT online)
            return()
        endif()
        get_filename_component(directory "${online}" DIRECTORY)
    endif()
    if(NOT PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT AND WIN32)
        # A staged symlink and its original can have different siblings.
        # A conflicting DLL must not hide the configured solver directory.
        ph_staged_runtime("${effective}" "${online}" "${runtime}" staged)
        ph_staged_runtime("${effective}" "PerfectHashCuda.lib" "" staged_solver)
        foreach(core IN ITEMS "${runtime}" "${staged}")
            get_filename_component(runtime_dir "${core}" DIRECTORY)
            if(runtime_dir)
                set(sibling "${runtime_dir}/PerfectHashCuda.dll")
                set(excluded FALSE)
                if(COMMAND _ph_is_excluded)
                    _ph_is_excluded(excluded "${sibling}")
                endif()
                if(NOT excluded)
                    # Honor a parent's explicit solver among the eligible
                    # siblings. Otherwise prefer the configured SDK.
                    set(preferred FALSE)
                    if(staged_solver AND EXISTS "${sibling}")
                        ph_same_runtime("${staged_solver}" "${sibling}" preferred)
                    endif()
                    if(preferred)
                        list(PREPEND candidates "${staged_solver}")
                    else()
                        list(APPEND candidates "${sibling}")
                    endif()
                endif()
            endif()
        endforeach()
        if(COMMAND _ph_windows_layout AND COMMAND _ph_find_runtime)
            _ph_windows_layout("${directory}")
            set(library "${_ph_shared_dir}/PerfectHashCuda.lib")
            # Ask the finder for each eligible location in SDK order.
            # Exclusions live only inside this configuration probe.
            set(seen "")
            while(TRUE)
                set(path "")
                _ph_find_runtime(path "${library}" FALSE)
                if(NOT path OR path IN_LIST seen)
                    break()
                endif()
                list(APPEND candidates "${path}")
                if(NOT COMMAND _ph_canonical_path)
                    break()
                endif()
                list(APPEND seen "${path}")
                _ph_canonical_path(resolved "${path}")
                list(APPEND _ph_excluded_prefixes "${resolved}")
            endwhile()
        else()
            # Parent-provided imported target, without our SDK finder.
            string(REGEX REPLACE "/static((/[^/]+)?)$" "\\1" directory "${directory}")
            set(library "${directory}/PerfectHashCuda.lib")
            string(REGEX REPLACE "/[Ll][Ii][Bb]((/[^/]+)?)$" "/bin\\1" bin "${directory}")
            set(dirs "${directory}" "${bin}")
            # Older Release SDKs put the runtime in bin without a
            # configuration suffix. Other configurations need their own.
            string(TOLOWER "${directory}" lower)
            if(lower MATCHES "/lib/release$")
                get_filename_component(flat "${bin}" DIRECTORY)
                list(APPEND dirs "${flat}")
            endif()
            foreach(dir IN LISTS dirs)
                if(dir AND EXISTS "${dir}/PerfectHashCuda.dll")
                    list(APPEND candidates "${dir}/PerfectHashCuda.dll")
                endif()
            endforeach()
        endif()
    elseif(NOT PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
        unset(_ph_cuda_sibling CACHE)
        find_library(_ph_cuda_sibling NAMES PerfectHashCuda
            PATHS "${directory}" NO_DEFAULT_PATH)
        set(library "${_ph_cuda_sibling}")
        unset(_ph_cuda_sibling CACHE)
    endif()
    if(NOT PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT AND library AND COMMAND _ph_is_excluded)
        _ph_is_excluded(excluded "${library}")
        if(excluded AND NOT WIN32)
            # An explicit online library can select a nested Linux SDK.
            # Only accept a solver that resolves beside that library.
            file(REAL_PATH "${online}" core)
            file(REAL_PATH "${library}" solver)
            cmake_path(GET core PARENT_PATH core_dir)
            cmake_path(GET solver PARENT_PATH solver_dir)
            if(solver_dir STREQUAL core_dir)
                set(excluded FALSE)
            endif()
        endif()
        if(excluded)
            return()
        endif()
    endif()
    if(WIN32)
        # Prefer a compatible sibling without masking a working SDK fallback.
        list(APPEND candidates "${dll}")
        list(REMOVE_DUPLICATES candidates)
        set(dll "")
        foreach(candidate IN LISTS candidates)
            if(NOT EXISTS "${candidate}" OR IS_DIRECTORY "${candidate}")
                continue()
            endif()
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${candidate}")
            ph_check_device_dll("${candidate}" valid)
            if(valid)
                set(dll "${candidate}")
                break()
            endif()
            message(STATUS "Cannot verify device-key exports in ${candidate}.")
        endforeach()
        if(NOT dll)
            message(STATUS "No compatible solver DLL. Disabling --cuda-pilot.")
            return()
        endif()
    endif()
    if(NOT EXISTS "${library}")
        return()
    endif()

    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
    set(CMAKE_REQUIRED_INCLUDES "${_ph_headers}")
    # Match the consumer's link, including a relocated CUDA toolkit.
    set(probe_library "${library}")
    if(_ph_imported)
        set(probe_library PerfectHash::PerfectHashCuda)
    endif()
    # Before CMake 3.29 try_compile needs the imported target itself.
    foreach(item IN ITEMS "${probe_library}" CUDA::cudart)
        if(TARGET "${item}")
            get_target_property(real_target "${item}" ALIASED_TARGET)
            if(real_target)
                set(item "${real_target}")
            endif()
        endif()
        list(APPEND CMAKE_REQUIRED_LIBRARIES "${item}")
    endforeach()
    unset(_ph_links_device_keys CACHE)
    check_cxx_source_compiles([=[
        #include <PerfectHashOnlineJit.h>
        int main() {
            auto volatile create = &PhOnlineJitCreateTableFromDeviceKeys64Ex;
            auto volatile query = &PhOnlineJitGetCudaDeviceTable;
            auto volatile release = &PhOnlineJitReleaseCudaTable;
            return !(create && query && release);
        }
    ]=] _ph_links_device_keys)
    cmake_pop_check_state()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${library}")
    if(NOT _ph_links_device_keys)
        return()
    endif()
    if(CMAKE_CONFIGURATION_TYPES)
        set(library "$<$<CONFIG:${config}>:${library}>")
        if(dll)
            set(dll "$<$<CONFIG:${config}>:${dll}>")
        endif()
    endif()
    list(APPEND _ph_device_library "${library}")
    if(dll)
        list(APPEND _ph_device_runtime "${dll}")
    endif()
    set(_ph_device_library "${_ph_device_library}" PARENT_SCOPE)
    set(_ph_device_runtime "${_ph_device_runtime}" PARENT_SCOPE)
    set(_ph_device_missing FALSE PARENT_SCOPE)
endfunction()

set(_ph_device_library "")
set(_ph_device_runtime "")
if(EXISTS "${_ph_headers}/PerfectHashCudaDeviceView.cuh"
   AND EXISTS "${_ph_headers}/PerfectHashOnlineJit.h")
    file(STRINGS "${_ph_headers}/PerfectHashOnlineJit.h" _ph_device_api
        REGEX "PhOnlineJitCreateTableFromDeviceKeys64Ex")
endif()
if(_ph_device_api)
    # A parent can supply an installed target even with FetchContent on.
    set(_ph_imported FALSE)
    if(PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT AND TARGET PerfectHash::PerfectHashCuda)
        get_target_property(_ph_imported PerfectHash::PerfectHashCuda IMPORTED)
        set(_ph_device_library PerfectHash::PerfectHashCuda)
    endif()
    if(NOT PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT OR _ph_imported)
        set(_ph_device_library "")
        if(CMAKE_CONFIGURATION_TYPES)
            foreach(_config IN LISTS CMAKE_CONFIGURATION_TYPES)
                ph_device_pair("${_config}")
                if(_ph_device_missing)
                    break()
                endif()
            endforeach()
        else()
            ph_device_pair("${CMAKE_BUILD_TYPE}")
        endif()
        if(_ph_device_missing)
            set(_ph_device_library "")
            set(_ph_device_runtime "")
        elseif(_ph_imported)
            set(_ph_device_library PerfectHash::PerfectHashCuda)
        endif()
    endif()
endif()
if(_ph_device_library)
    # The optional solver may require another CUDA runtime. Resolve its
    # functions only when --cuda-pilot is selected.
    if(NOT WIN32)
        if(PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
            set(_ph_solver_path "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
        else()
            # Exactly one configuration contributes a path at build time.
            string(JOIN "" _ph_solver_path ${_ph_device_library})
        endif()
        target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
            PH_ONLINE_CUDA_SOLVER_PATH="${_ph_solver_path}")
    elseif(PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
        target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
            PH_ONLINE_CUDA_SOLVER_DLL=L"$<TARGET_FILE_NAME:PerfectHash::PerfectHashCuda>")
    endif()
    target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
        PH_ONLINE_CUDA_DEVICE_INCLUDE_DIR="${_ph_headers}")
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
if(PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT AND TARGET PerfectHash::PerfectHashCuda)
    # The online library loads the GPU solver dynamically.
    add_dependencies(cpp-console-online-cuda-nvrtc PerfectHash::PerfectHashCuda)
endif()

target_link_libraries(cpp-console-online-cuda-nvrtc
    PRIVATE
        ${PH_ONLINE_CUDA_NVRTC_TARGET}
        ${CMAKE_DL_LIBS}
        CUDA::cudart
        CUDA::cuda_driver
)
if(PH_ONLINE_CUDA_ENABLE_NVRTC)
    target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE PH_ONLINE_CUDA_ENABLE_NVRTC)
    target_link_libraries(cpp-console-online-cuda-nvrtc PRIVATE CUDA::nvrtc CUDA::nvJitLink)
endif()

if(_ph_include_parent)
    target_include_directories(cpp-console-online-cuda-nvrtc PRIVATE "${_ph_include_parent}")
endif()

target_compile_definitions(
    cpp-console-online-cuda-nvrtc
    PRIVATE
        PH_CUDA_INCLUDE_DIR="${PH_ONLINE_CUDA_NVRTC_CUDA_INCLUDE_DIR}"
)

# Some toolkits ship C headers in include but cuda/std under include/cccl.
# The device view still needs cuda/std/type_traits in that layout.
set(_ph_nvrtc_root "${PH_ONLINE_CUDA_NVRTC_CUDA_INCLUDE_DIR}")
set(_ph_nvrtc_cccl "${_ph_nvrtc_root}/cccl")
if(IS_DIRECTORY "${_ph_nvrtc_cccl}/cuda/std")
    target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
        PH_NVRTC_CCCL_INCLUDE_DIR="${_ph_nvrtc_cccl}")
endif()
foreach(header IN ITEMS stddef stdint)
    if(NOT EXISTS "${_ph_nvrtc_root}/${header}.h" AND
       (EXISTS "${_ph_nvrtc_root}/cuda/std/c${header}" OR
        EXISTS "${_ph_nvrtc_cccl}/cuda/std/c${header}"))
        string(TOUPPER "${header}" macro)
        target_compile_definitions(cpp-console-online-cuda-nvrtc PRIVATE
            PH_NVRTC_NEEDS_${macro})
    endif()
endforeach()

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
list(APPEND _ph_runtime_dirs "$<TARGET_FILE_DIR:CUDA::cudart>")
if(PH_ONLINE_CUDA_ENABLE_NVRTC)
    list(APPEND _ph_runtime_dirs "$<TARGET_FILE_DIR:CUDA::nvrtc>" "$<TARGET_FILE_DIR:CUDA::nvJitLink>")
endif()
list(REMOVE_DUPLICATES _ph_runtime_dirs)

if(_ph_runtime_dirs AND (APPLE OR UNIX))
    string(JOIN ";" _ph_build_rpath ${_ph_runtime_dirs})
    set_property(
        TARGET cpp-console-online-cuda-nvrtc
        PROPERTY BUILD_RPATH "${_ph_build_rpath}"
    )
endif()

option(PH_ONLINE_CUDA_NVRTC_TESTS "Run lookup and solver tests on a visible CUDA GPU." OFF)
if(PH_ONLINE_CUDA_NVRTC_TESTS)
    if(NOT _ph_device_library AND NOT _ph_rawdog_ptx)
        message(FATAL_ERROR "Smoke tests require the PTX or CUDA device-key API.")
    endif()
    enable_testing()
    add_test(NAME perfecthash.cuda.runtime_staging
        COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_LIST_DIR}/cmake/TestStageSolver.cmake")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_READELF)
        # CPU solving must still start when the optional solver is absent.
        add_test(NAME perfecthash.cuda.optional_solver
            COMMAND "${CMAKE_READELF}" -d $<TARGET_FILE:cpp-console-online-cuda-nvrtc>)
        set_tests_properties(perfecthash.cuda.optional_solver PROPERTIES
            PASS_REGULAR_EXPRESSION "NEEDED"
            FAIL_REGULAR_EXPRESSION "NEEDED[^\n]*libPerfectHashCuda")
        if(NOT PH_ONLINE_CUDA_ENABLE_NVRTC)
            set_property(TEST perfecthash.cuda.optional_solver APPEND PROPERTY
                FAIL_REGULAR_EXPRESSION "NEEDED[^\n]*lib(nvrtc|nvJitLink)")
        endif()
    endif()
    file(STRINGS "${_ph_headers}/PerfectHashOnlineJit.h" _ph_wide
        REGEX "^#define PH_ONLINE_JIT_CUDA_DOWNSIZE_WIDE ")
    if(_ph_wide)
        find_package(Python3 3.7 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME perfecthash.cuda.projected_graph
                COMMAND "${Python3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/check_projected_graph.py"
                        "$<TARGET_FILE:cpp-console-online-cuda-nvrtc>")
            set_tests_properties(perfecthash.cuda.projected_graph PROPERTIES TIMEOUT 60)
            if(_ph_aot)
                file(STRINGS "${_ph_headers}/PerfectHashOnlineJitCudaRuntime.cuh" _ph_vector
                    REGEX "^#define PH_ONLINE_JIT_CUDA_VECTOR_ITEMS ")
                if(_ph_vector)
                    add_test(NAME perfecthash.cuda.aot_reuse
                        COMMAND "${Python3_EXECUTABLE}"
                                "${CMAKE_CURRENT_SOURCE_DIR}/check_aot_reuse.py"
                                "$<TARGET_FILE:cpp-console-online-cuda-nvrtc>")
                    set_tests_properties(perfecthash.cuda.aot_reuse PROPERTIES TIMEOUT 60)
                endif()
            endif()
        endif()
    endif()
    # Eight bytes per key. Equal low words, repeats and absent keys check
    # full-width membership and a tail shorter than a warp.
    set(_ph_keys "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/pilot-keys.bin")
    set(_ph_probes "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/pilot-probes.bin")
    file(WRITE "${_ph_keys}" "0000aaaa0000bbbb0000cccc")
    file(WRITE "${_ph_probes}" "0000bbbb0000dddd0000aaaa0000bbbb")
    if(_ph_rawdog_ptx)
        add_test(NAME perfecthash.cuda.rawdog_ptx_direct
            COMMAND cpp-console-online-cuda-nvrtc --compile-mode rawdog-ptx
                --build-threads 1 --rng-seed 12345 --synthetic-keys 4096
                --probe-count 8193 --stream-io --iterations 1)
        add_test(NAME perfecthash.cuda.rawdog_ptx_smem
            COMMAND cpp-console-online-cuda-nvrtc --compile-mode rawdog-ptx
                --compact-pilot --lookup-mode smem --iterations 1
                --keys-file "${_ph_keys}" --probe-keys-file "${_ph_probes}")
        set_tests_properties(perfecthash.cuda.rawdog_ptx_direct perfecthash.cuda.rawdog_ptx_smem
            PROPERTIES LABELS cuda RESOURCE_LOCK cuda_gpu
                ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
    endif()
    if(_ph_reusable_ptx)
        add_test(NAME perfecthash.cuda.rawdog_reusable
            COMMAND cpp-console-online-cuda-nvrtc --compile-mode rawdog-ptx-reusable
                --compact-pilot --lookup-mode smem --iterations 1 --stream-io
                --keys-file "${_ph_keys}" --probe-keys-file "${_ph_probes}")
        set_tests_properties(perfecthash.cuda.rawdog_reusable PROPERTIES
            LABELS cuda RESOURCE_LOCK cuda_gpu ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
        find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
        # Recheck the selected toolkit on every configure. A previous
        # configuration may have used an older assembler from PATH.
        unset(_ph_ptxas CACHE)
        find_program(_ph_ptxas ptxas HINTS "${CUDAToolkit_BIN_DIR}"
            PATHS ENV PATH NO_DEFAULT_PATH)
        if(CMAKE_CROSSCOMPILING)
            message(STATUS "Skipping rawdog_cubin test (requires native execution)")
        elseif(Python3_Interpreter_FOUND AND _ph_ptxas)
            add_test(NAME perfecthash.cuda.rawdog_cubin
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_precompile.py"
                    $<TARGET_FILE:cpp-console-online-cuda-nvrtc> "${_ph_ptxas}")
            set_tests_properties(perfecthash.cuda.rawdog_cubin PROPERTIES
                LABELS cuda RESOURCE_LOCK cuda_gpu SKIP_RETURN_CODE 77
                ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
        else()
            message(STATUS "Skipping rawdog_cubin test (requires Python 3.8+ and ptxas)")
        endif()
    endif()
endif()

if(PH_ONLINE_CUDA_NVRTC_TESTS AND _ph_device_library)
    set(_ph_modes "")
    if(PH_ONLINE_CUDA_ENABLE_NVRTC)
        list(APPEND _ph_modes ptx lto)
    endif()
    if(_ph_aot)
        list(APPEND _ph_modes aot)
    endif()
    foreach(_mode IN LISTS _ph_modes)
        add_test(NAME perfecthash.cuda.pilot_${_mode}
            COMMAND cpp-console-online-cuda-nvrtc --cuda-pilot --compile-mode ${_mode}
                --lookup-mode smem --iterations 1 --keys-file "${_ph_keys}"
                --probe-keys-file "${_ph_probes}")
        set_tests_properties(perfecthash.cuda.pilot_${_mode}
            PROPERTIES LABELS cuda RESOURCE_LOCK cuda_gpu)
    endforeach()
    if(_ph_modes)
        add_test(NAME perfecthash.cuda.pilot_direct
            COMMAND cpp-console-online-cuda-nvrtc --cuda-pilot
                --synthetic-keys 4097 --probe-count 8193 --iterations 1)
        set_tests_properties(perfecthash.cuda.pilot_direct
            PROPERTIES LABELS cuda RESOURCE_LOCK cuda_gpu)
        # Only the first supported mode is the default. Reject the other
        # modes without masking a failing exit code with a pass regex.
        list(POP_FRONT _ph_modes _ph_default_mode)
        foreach(_mode IN LISTS _ph_modes)
            set_property(TEST perfecthash.cuda.pilot_direct APPEND PROPERTY
                FAIL_REGULAR_EXPRESSION ", mode=${_mode},")
        endforeach()
    endif()
    file(STRINGS "${_ph_headers}/PerfectHashOnlineJit.h" _ph_fixed_solve
        REGEX "^#define +PH_ONLINE_JIT_CUDA_DEFAULT_MAX_SOLVE_ATTEMPTS ")
    if(NOT _ph_fixed_solve)
        message(FATAL_ERROR "Chm02 solver tests require a PerfectHash SDK with hash ABI 4.")
    endif()
    add_test(NAME perfecthash.cuda.chm02_solve
        COMMAND cpp-console-online-cuda-nvrtc --cuda-solve --synthetic-keys 4096
            --cuda-max-solve-attempts 32 --iterations 1)
    # The first attempt fails for this fixed graph.
    add_test(NAME perfecthash.cuda.chm02_fixed_limit
        COMMAND cpp-console-online-cuda-nvrtc --cuda-solve --fastrange
            --cuda-max-solve-attempts 1
            --hash multiplyxorshiftmultiplyrx --synthetic-keys 4096
            --build-threads 1 --iterations 1)
    set_tests_properties(perfecthash.cuda.chm02_fixed_limit PROPERTIES
        LABELS cuda RESOURCE_LOCK cuda_gpu
        PASS_REGULAR_EXPRESSION "PhOnlineJitCreateTable64Ex failed: 0xE0040082")
    set_tests_properties(perfecthash.cuda.chm02_solve
        PROPERTIES LABELS cuda RESOURCE_LOCK cuda_gpu)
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
        if(_ph_device_library)
            message(STATUS "For --cuda-pilot, copy the solver DLL beside the executable.")
        endif()
        return()
    endif()

    # Source builds can use a different CUDA toolkit from the executable.
    # The solver's actual imports are available only after linking it.
    set(_ph_solver_dll "${_ph_device_runtime}")
    if(PH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT)
        set(_ph_runtime_files)
        if(_ph_device_library)
            set(_ph_solver_dll "$<TARGET_FILE:PerfectHash::PerfectHashCuda>")
        endif()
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
    if(_ph_rawdog_ptx)
        list(APPEND _ph_runtime_files ${_ph_ptx_runtime})
    else()
        set(_ph_ptx_runtime "")
    endif()
    set(_ph_require_reusable OFF)
    if(_ph_reusable_ptx)
        set(_ph_require_reusable ON)
    endif()
    list(APPEND _ph_runtime_files ${_ph_device_runtime})
    add_custom_target(cpp-console-online-cuda-nvrtc-runtime
        COMMAND ${CMAKE_COMMAND} "-Dfiles=${_ph_runtime_files}"
                "-Ddestination=$<TARGET_FILE_DIR:cpp-console-online-cuda-nvrtc>"
                "-Dstate_dir=${_ph_state}"
                "-Dstage=${_ph_stage}"
                "-Dsolver=${_ph_solver_dll}"
                "-Dptx_runtime=${_ph_ptx_runtime}"
                "-Drequire_reusable=${_ph_require_reusable}"
                "-Dmajor=${CUDAToolkit_VERSION_MAJOR}"
                "-Dconfigured_dumpbin:FILEPATH=${_ph_dumpbin}"
                "-DCMAKE_LINKER=${CMAKE_LINKER}"
                "-DCMAKE_OBJDUMP=${CMAKE_OBJDUMP}"
                -P "${CMAKE_CURRENT_LIST_DIR}/cmake/StageSolver.cmake"
        DEPENDS "${_ph_runtime_files}"
        VERBATIM)
    add_dependencies(cpp-console-online-cuda-nvrtc cpp-console-online-cuda-nvrtc-runtime)
endif()
