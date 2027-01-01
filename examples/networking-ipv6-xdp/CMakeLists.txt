# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(networking-ipv6-xdp LANGUAGES CXX)
include(CTest)
option(NETWORKING_TEST_PHPREFIX "Compare PhPrefix with the route oracles" OFF)
option(NETWORKING_FORCE_SORTED "Test the sorted PhPrefix fallback" OFF)
if(NETWORKING_FORCE_SORTED)
    set(NETWORKING_TEST_PHPREFIX ON)
endif()

add_executable(route-check route_check.cpp)
target_compile_features(route-check PRIVATE cxx_std_17)
if(MINGW)
    target_link_options(route-check PRIVATE -municode)
endif()

# Literal paths can contain text such as $<CONFIG>. Escape the
# opening dollar at generation time without evaluating the path.
function(literal_paths)
    foreach(var IN LISTS ARGN)
        string(REPLACE "$<" "$<1:$><" path "${${var}}")
        set(${var} "${path}" PARENT_SCOPE)
    endforeach()
endfunction()

if(BUILD_TESTING)
    find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
    add_test(NAME route-boundaries COMMAND route-check)
    # Pass each property as a single argument. COMMAND_EXPAND_LISTS would
    # split literal paths and discard empty elements on older versions.
    set(empty_policy "")
    if(POLICY CMP0178)
        cmake_policy(GET CMP0178 empty_policy)
    endif()
    set(keep_empty "$<STREQUAL:${empty_policy},NEW>")
    function(test_command target prefix)
        set(launcher "")
        # Before CMake 3.29 the emulator is always a literal list.
        # CMP0158 and TEST_LAUNCHER were introduced together in 3.29.
        set(emulator "$<TARGET_PROPERTY:${target},CROSSCOMPILING_EMULATOR>")
        if(POLICY CMP0158)
            cmake_policy(GET CMP0158 emulator_policy)
            set(launcher "$<TARGET_GENEX_EVAL:${target},$<TARGET_PROPERTY:${target},TEST_LAUNCHER>>")
            if(emulator_policy STREQUAL "NEW" AND NOT CMAKE_CROSSCOMPILING)
                set(emulator "")
            else()
                set(emulator "$<TARGET_GENEX_EVAL:${target},${emulator}>")
            endif()
        endif()
        set(${prefix}_launcher "${launcher}" PARENT_SCOPE)
        set(${prefix}_emulator "${emulator}" PARENT_SCOPE)
    endfunction()
    # Exercise an actual target property as well as the fixed list cases.
    add_executable(launcher-probe IMPORTED)
    set_target_properties(launcher-probe PROPERTIES
                          IMPORTED_LOCATION "${Python3_EXECUTABLE}"
                          TEST_LAUNCHER "" CROSSCOMPILING_EMULATOR "")
    if(NOT POLICY CMP0158)
        set_property(TARGET launcher-probe PROPERTY CROSSCOMPILING_EMULATOR
                     "-B;-c;print(__import__('sys').argv[1:-1]);;last")
    else()
        set_property(TARGET launcher-probe PROPERTY TEST_LAUNCHER
                     "-B;-c;print(__import__('sys').argv[1:-1]);;$<1:last>")
    endif()
    test_command(launcher-probe probe)
    if(empty_policy STREQUAL "NEW")
        set(expected preserve)
    else()
        set(expected discard)
    endif()
    set(python "${Python3_EXECUTABLE}")
    set(scripts "${CMAKE_CURRENT_SOURCE_DIR}")
    set(literal "rules$<CONFIG>;input.bin")
    literal_paths(python scripts literal)
    add_test(NAME launcher-arguments
             COMMAND "${python}" -B "${scripts}/test_commands.py"
                     "${literal}" "${expected}" "${keep_empty}" "${probe_launcher}" "${probe_emulator}"
                     "$<TARGET_FILE:launcher-probe>"
                     [=[wrapper;--begin-replay-ipv4;path with spaces\]=] "" emit
                     "" [=[env;;PH_TEST=1;--tag=a\;b;[x;y]]=] replay)
    add_test(NAME synthetic-rules COMMAND "${python}" -B
             "${scripts}/test_rules.py")
    test_command(route-check route)
    add_test(NAME route-streams
             COMMAND "${python}" -B "${scripts}/test_streams.py"
                     "$<IF:$<BOOL:${NETWORKING_FORCE_SORTED}>,sorted,$<BOOL:${NETWORKING_TEST_PHPREFIX}>>"
                     "${keep_empty}"
                     "${route_launcher}" "${route_emulator}"
                     "$<TARGET_FILE:route-check>")
    add_test(NAME route-extraction
             COMMAND "${python}" -B "${scripts}/test_rib.py"
                     --commands "${keep_empty}" "${route_launcher}" "${route_emulator}"
                     "$<TARGET_FILE:route-check>")
endif()

option(NETWORKING_TEST_WIDE "Check exact IPv6 hosts and flow keys" OFF)
option(NETWORKING_ABSL "Add Abseil and XXH3 to the wide-key benchmarks" OFF)
option(NETWORKING_TEST_XDP "Compile and replay XDP fixtures on Linux" OFF)
if(NETWORKING_TEST_XDP)
    if(CMAKE_CROSSCOMPILING OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
       NOT CMAKE_CXX_BYTE_ORDER STREQUAL "LITTLE_ENDIAN" OR
       NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "Offline XDP tests require native little-endian 64-bit Linux")
    endif()
endif()
if(NETWORKING_TEST_PHPREFIX OR NETWORKING_TEST_XDP OR NETWORKING_TEST_WIDE)
    find_package(PerfectHash CONFIG REQUIRED)
    if(NOT TARGET PerfectHash::PerfectHashOnlineCore)
        message(FATAL_ERROR "Install the online SDK from this checkout (see README.md)")
    endif()
    function(networking_check_build result log source)
        # try_compile forwards the path to the generated target's sources.
        literal_paths(source)
        set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
        # Both route and wide checks use a Windows Unicode entry point.
        set(entry_options "")
        if(MINGW)
            set(entry_options LINK_OPTIONS -municode)
        endif()
        # Match target_compile_features(... cxx_std_17) when a toolchain
        # or caller already requests a newer language mode.
        set(standard "${CMAKE_CXX_STANDARD}")
        if(NOT standard)
            set(standard "${CMAKE_CXX_STANDARD_DEFAULT}")
        endif()
        if(NOT standard OR standard MATCHES "^(98|11|14)$")
            set(standard 17)
        endif()
        get_property(multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        if(multi AND NOT "${CMAKE_CONFIGURATION_TYPES}" STREQUAL "")
            if(NOT "${CMAKE_TRY_COMPILE_CONFIGURATION}" STREQUAL "")
                set(configs "${CMAKE_TRY_COMPILE_CONFIGURATION}")
            else()
                set(configs "${CMAKE_CONFIGURATION_TYPES}")
            endif()
        else()
            # Iterate once even for an empty single-config build type.
            set(configs single)
        endif()
        foreach(config IN LISTS configs)
            if(multi AND NOT "${CMAKE_CONFIGURATION_TYPES}" STREQUAL "")
                set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
            else()
                set(CMAKE_TRY_COMPILE_CONFIGURATION "${CMAKE_BUILD_TYPE}")
            endif()
            # Some CMake versions forward the compiler flags for this
            # configuration without its matching executable linker flags.
            string(TOUPPER "${CMAKE_TRY_COMPILE_CONFIGURATION}" suffix)
            if(NOT suffix STREQUAL "")
                list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
                     "CMAKE_EXE_LINKER_FLAGS_${suffix}")
            endif()
            try_compile(compatible "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/${result}-check"
                        "${source}" CXX_STANDARD "${standard}" ${entry_options}
                        LINK_LIBRARIES ${ARGN} OUTPUT_VARIABLE output)
            if(NOT compatible)
                set(${result} FALSE PARENT_SCOPE)
                set(${log} "Configuration '${CMAKE_TRY_COMPILE_CONFIGURATION}'\n${output}"
                    PARENT_SCOPE)
                return()
            endif()
        endforeach()
        set(${result} TRUE PARENT_SCOPE)
    endfunction()
endif()
if(NETWORKING_TEST_PHPREFIX)
    # Earlier SDKs can export the same target without fixed-size CHM.
    set(probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/prefix-sdk.cpp")
    file(WRITE "${probe}" [=[
        // SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
        // SPDX-License-Identifier: Apache-2.0
        #include <PerfectHash/PerfectHashOnlineJit.h>
        #ifdef _WIN32
        int wmain(int, wchar_t **)
        #else
        int main()
        #endif
        {
            PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
            D.Flags.Bipartite = 1;
            auto volatile Create = &PhOnlineJitCreateTable32Ex;
            auto volatile Get = &PhOnlineJitGetCudaTableDescriptor;
            auto volatile Data = &PhOnlineJitGetCudaTableData;
            auto volatile Free = &PhOnlineJitFreeCudaTableData;
            auto volatile Limit = &PhOnlineJitSetMaxSolveAttempts;
            return !(Create && Get && Data && Free && Limit &&
                     D.Flags.Bipartite);
        }
    ]=])
    networking_check_build(prefix_compatible prefix_log "${probe}"
                           PerfectHash::PerfectHashOnlineCore)
    if(NOT prefix_compatible)
        message(FATAL_ERROR "PhPrefix requires fixed-size CHM creation and export. "
                "Check the online SDK and compiler settings (see README.md).\n${prefix_log}")
    endif()
    target_compile_definitions(route-check PRIVATE NETWORKING_TEST_PHPREFIX)
    # In a checkout, compile PhString with the benchmark's SIMD flags and
    # optional forced fallback. An installed archive has fixed settings.
    set(ph_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
    set(ph_source "${ph_root}/src/PhString/PhString.cpp")
    if(EXISTS "${ph_source}")
        # A literal dollar in an external source path breaks Ninja depfiles.
        if(ph_source MATCHES "[$]")
            set(ph_copy "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/PhString.cpp")
            configure_file("${ph_source}" "${ph_copy}" COPYONLY)
            set(ph_source "${ph_copy}")
        endif()
        literal_paths(ph_root ph_source)
        target_sources(route-check PRIVATE "${ph_source}")
        target_include_directories(route-check PRIVATE "${ph_root}/include" "${ph_root}/src")
        target_link_libraries(route-check PRIVATE PerfectHash::PerfectHashOnlineCore)
        if(NETWORKING_FORCE_SORTED)
            target_compile_definitions(route-check PRIVATE PH_STRING_TEST_EXHAUSTION)
        endif()
    elseif(NETWORKING_FORCE_SORTED)
        message(FATAL_ERROR "NETWORKING_FORCE_SORTED requires the repository checkout")
    else()
        target_link_libraries(route-check PRIVATE PerfectHash::PhString)
    endif()
endif()

if(NETWORKING_TEST_WIDE)
    set(wide_dependencies PerfectHash::PerfectHashOnlineCore)
    if(NETWORKING_ABSL)
        find_package(absl CONFIG REQUIRED)
        # With an untyped -D override, find_path converts each list
        # element to an absolute path. Keep a literal semicolon intact.
        if(NOT "${XXHASH_PATH}" MATCHES ";")
            find_path(XXHASH_PATH xxhash.h REQUIRED)
        endif()
        get_filename_component(xxhash_include "${XXHASH_PATH}" ABSOLUTE)
        if(NOT EXISTS "${xxhash_include}/xxhash.h" OR
           IS_DIRECTORY "${xxhash_include}/xxhash.h")
            message(FATAL_ERROR
                "XXHASH_PATH must contain xxhash.h: ${xxhash_include}")
        endif()
        # This list property holds one literal include directory.
        string(REPLACE ";" "\;" xxhash_include "${xxhash_include}")
        literal_paths(xxhash_include)
        add_library(networking_xxhash INTERFACE IMPORTED)
        set_target_properties(networking_xxhash PROPERTIES
            INTERFACE_COMPILE_DEFINITIONS NETWORKING_ABSL
            INTERFACE_INCLUDE_DIRECTORIES "${xxhash_include}")
        list(PREPEND wide_dependencies networking_xxhash)
        list(APPEND wide_dependencies absl::flat_hash_map)
    endif()
    networking_check_build(wide_compatible wide_log
                           "${CMAKE_CURRENT_SOURCE_DIR}/wide_check.cpp"
                           ${wide_dependencies})
    if(NOT wide_compatible)
        message(FATAL_ERROR "The wide checker needs the online SDK with checked "
                "128-bit lookups and, when requested, Abseil and XXH3. "
                "See README.md.\n${wide_log}")
    endif()
    add_executable(wide-check wide_check.cpp)
    target_compile_features(wide-check PRIVATE cxx_std_17)
    target_link_libraries(wide-check PRIVATE ${wide_dependencies})
    if(MINGW)
        target_link_options(wide-check PRIVATE -municode)
    endif()
    if(BUILD_TESTING)
        add_test(NAME projected-aliases COMMAND wide-check)
        test_command(wide-check wide)
        add_test(NAME wide-fixtures COMMAND "${python}" -B "${scripts}/test_wide.py"
                 "$<BOOL:${NETWORKING_ABSL}>" "${keep_empty}" "${wide_launcher}" "${wide_emulator}"
                 "$<TARGET_FILE:wide-check>")
        set_tests_properties(projected-aliases wide-fixtures PROPERTIES
                             ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
    endif()
endif()

if(WIN32 AND (NETWORKING_TEST_PHPREFIX OR NETWORKING_TEST_WIDE))
    get_target_property(core_type PerfectHash::PerfectHashOnlineCore TYPE)
    if(core_type STREQUAL "SHARED_LIBRARY")
        # Build just the requested checker's runtime, even when the
        # executable needs no relink and the other DLL is in use.
        function(stage_runtime checker)
            set(script "${CMAKE_CURRENT_SOURCE_DIR}/CopyRuntime.cmake")
            literal_paths(script)
            add_custom_target(${checker}-runtime
                COMMAND "${CMAKE_COMMAND}"
                        "-Dsource=$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>"
                        "-Ddestination=$<TARGET_FILE_DIR:${checker}>"
                        -P "${script}" VERBATIM)
            add_dependencies(${checker} ${checker}-runtime)
        endfunction()
        if(NETWORKING_TEST_PHPREFIX)
            stage_runtime(route-check)
        endif()
        if(NETWORKING_TEST_WIDE)
            stage_runtime(wide-check)
        endif()
    endif()
endif()

option(NETWORKING_TEST_KERNEL "Build the Linux guest loader" ${NETWORKING_TEST_XDP})
if(NETWORKING_TEST_KERNEL)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "The XDP guest loader requires Linux")
    endif()
    enable_language(C)
    find_package(Threads REQUIRED)
    add_executable(kernel-verify kernel_verify.c)
    target_compile_features(kernel-verify PRIVATE c_std_11)
    target_link_libraries(kernel-verify PRIVATE Threads::Threads)

    # Native C, native C++ and BPF can have different header search
    # paths. Honor an explicit root, otherwise probe C independently.
    set(kernel_arch "${ARCH_INCLUDE}")
    if(NOT kernel_arch)
        include(CheckIncludeFiles)
        unset(kernel_headers CACHE)
        check_include_files("linux/bpf.h;linux/rtnetlink.h;linux/veth.h" kernel_headers)
        if(NOT kernel_headers)
            find_path(kernel_include asm/types.h REQUIRED)
            set(kernel_arch "${kernel_include}")
            unset(kernel_include CACHE)
        endif()
    endif()
    if(kernel_arch)
        get_filename_component(arch "${kernel_arch}" ABSOLUTE
                               BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
        string(REPLACE ";" "\;" arch "${arch}")
        literal_paths(arch)
        set_property(TARGET kernel-verify APPEND PROPERTY INCLUDE_DIRECTORIES "${arch}")
    endif()
    if(BUILD_TESTING)
        add_test(NAME xdp-guest-only COMMAND kernel-verify)
        set_tests_properties(xdp-guest-only PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

if(NETWORKING_TEST_XDP)
    find_package(ubpf CONFIG REQUIRED)
    add_executable(emit-ipv4 emit.cpp)
    target_compile_features(emit-ipv4 PRIVATE cxx_std_17)
    target_link_libraries(emit-ipv4 PRIVATE PerfectHash::PerfectHashOnlineCore)
    add_executable(replay-ipv4 replay.cpp)
    target_compile_features(replay-ipv4 PRIVATE cxx_std_17)
    target_link_libraries(replay-ipv4 PRIVATE ubpf::ubpf)

    include(XdpTools.cmake)
    set(emit_dependencies PerfectHash::PerfectHashOnlineCore)
    if(TARGET networking-arch-headers)
        list(APPEND emit_dependencies networking-arch-headers)
        target_link_libraries(emit-ipv4 PRIVATE networking-arch-headers)
    endif()
    networking_check_build(sdk_compatible sdk_log "${CMAKE_CURRENT_SOURCE_DIR}/emit.cpp"
                           ${emit_dependencies})
    if(NOT sdk_compatible)
        message(FATAL_ERROR "Cannot build emit-ipv4 with the selected PerfectHash SDK. "
                "Install the SDK from this checkout (see README.md).\n${sdk_log}")
    endif()

    if(BUILD_TESTING)
        test_command(emit-ipv4 emit)
        test_command(replay-ipv4 replay)
        function(add_xdp_replay name input)
            set(elf "${CMAKE_CURRENT_BINARY_DIR}/classifier.o")
            literal_paths(elf dump copy input)
            add_test(NAME ${name} COMMAND "${python}" -B
                     "${scripts}/check_bpf.py"
                     "${elf}" "${dump}" "${copy}" "${input}"
                     --commands "${keep_empty}"
                     "${emit_launcher}" "${emit_emulator}" "$<TARGET_FILE:emit-ipv4>"
                     "${replay_launcher}" "${replay_emulator}" "$<TARGET_FILE:replay-ipv4>")
            set_tests_properties(${name} PROPERTIES ENVIRONMENT "PERFECT_HASH_PILOT_CUDA=0")
        endfunction()
        function(add_fixture_replay name fixture)
            if(NOT fixture MATCHES "^/")
                set(fixture "${CMAKE_CURRENT_SOURCE_DIR}/${fixture}")
            endif()
            add_xdp_replay(${name} "--keys=${fixture}")
        endfunction()

        add_xdp_replay(offline-xdp --synthetic)
        add_xdp_replay(packet-xdp --packets)
        add_xdp_replay(occupied-xdp --occupied)
        set_tests_properties(occupied-xdp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
        add_xdp_replay(multipart-xdp --multipart)
        set_tests_properties(offline-xdp multipart-xdp PROPERTIES TIMEOUT 300)

        # Keep launchers in the normal test directory. An invalid
        # namesake there must not shadow the source-relative fixture.
        set(decoy "${CMAKE_CURRENT_BINARY_DIR}/test-ipv4.keys")
        if(NOT CMAKE_CURRENT_BINARY_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND
           NOT EXISTS "${decoy}" AND NOT IS_SYMLINK "${decoy}")
            file(WRITE "${decoy}" "bad")
        endif()
        add_fixture_replay(relative-xdp test-ipv4.keys)

        # FILEPATH cache initialization would anchor an untyped value at
        # the configure process's working directory.
        set(NETWORKING_IPV4_KEYS "" CACHE STRING "Optional additional IPv4 fixture")
        if(NOT NETWORKING_IPV4_KEYS STREQUAL "")
            add_fixture_replay(extra-xdp "${NETWORKING_IPV4_KEYS}")
            set_tests_properties(extra-xdp PROPERTIES TIMEOUT 600)
        endif()
    endif()
endif()
