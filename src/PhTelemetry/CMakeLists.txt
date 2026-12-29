# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

if(NOT PERFECTHASH_IS_TOP_LEVEL_PROJECT AND NOT PERFECTHASH_ENABLE_INSTALL)
    set_property(DIRECTORY PROPERTY EXCLUDE_FROM_ALL TRUE)
endif()

set(scope_sources File.c Scope.c Metrics.c)
set(telemetry_sources Index.c Session.c Perf.c WinDisasm64.c WinDisasmArm64.c
    WinPdb.c
    WinInject.c ${scope_sources})
add_library(PhTelemetry STATIC ${telemetry_sources})
add_library(PerfectHash::PhTelemetry ALIAS PhTelemetry)
add_library(PerfectHashTelemetry SHARED ${telemetry_sources})
set_target_properties(PhTelemetry PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(PhTelemetry PUBLIC PerfectHashOnlineCore)
target_link_libraries(PerfectHashTelemetry PRIVATE PerfectHashOnlineCore)
target_compile_definitions(PerfectHashTelemetry PRIVATE PH_TELEMETRY_EXPORTS)
target_include_directories(PerfectHashTelemetry PUBLIC
    "$<BUILD_INTERFACE:${PERFECTHASH_ROOT_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

if(WIN32)
    target_link_libraries(PhTelemetry PRIVATE advapi32 bcrypt)
    target_link_libraries(PerfectHashTelemetry PRIVATE advapi32 bcrypt)
endif()

if(WIN32 AND PERFECTHASH_ARCH_X86_64)
    enable_language(ASM_MASM)
    add_library(PerfectHashHookAgentAsm OBJECT WinHookThunk_x64.asm)
    set_source_files_properties(WinHookThunk_x64.asm PROPERTIES LANGUAGE ASM_MASM)
    add_library(PerfectHashHookAgent SHARED WinHookAgent.c WinDisasm64.c
        WinHookPatch.c WinHookPdata.c WinHookReduce.c $<TARGET_OBJECTS:PerfectHashHookAgentAsm>)
    target_compile_definitions(PerfectHashHookAgent PRIVATE PH_WIN_HOOK_AGENT)
    target_include_directories(PerfectHashHookAgent PRIVATE
        "${PERFECTHASH_ROOT_DIR}/include")
    # Keep AVX instructions out of both the thunks and their callback chain.
    if(MSVC)
        set_source_files_properties(WinHookReduce.c PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    else()
        set_source_files_properties(WinHookReduce.c PROPERTIES COMPILE_OPTIONS -mavx2)
    endif()
elseif(WIN32 AND PERFECTHASH_ARCH_ARM64)
    enable_language(ASM_MARMASM)
    add_library(PerfectHashHookAgentAsmArm64 OBJECT WinHookThunk_arm64.asm)
    set_source_files_properties(WinHookThunk_arm64.asm PROPERTIES LANGUAGE ASM_MARMASM)

    function(ph_arm64_agent_objects target)
        add_library(${target} OBJECT WinHookAgent.c WinDisasmArm64.c
            WinHookPatch.c WinHookPdata.c WinHookReduce.c)
        target_compile_definitions(${target} PRIVATE PH_WIN_HOOK_AGENT)
        target_include_directories(${target} PRIVATE "${PERFECTHASH_ROOT_DIR}/include")
    endfunction()

    ph_arm64_agent_objects(PerfectHashHookAgentObjArm64)
    add_library(PerfectHashHookAgent SHARED
        $<TARGET_OBJECTS:PerfectHashHookAgentAsmArm64>
        $<TARGET_OBJECTS:PerfectHashHookAgentObjArm64>)
    set_target_properties(PerfectHashHookAgent PROPERTIES LINKER_LANGUAGE C)
    if(MSVC)
        include(CheckCCompilerFlag)
        # An EC object cannot be linked into the default native test program.
        function(ph_check_arm64ec)
            set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
            set(CMAKE_REQUIRED_LINK_OPTIONS /MACHINE:ARM64EC)
            check_c_compiler_flag("/arm64EC" PERFECTHASH_HAS_MSVC_ARM64EC)
        endfunction()
        ph_check_arm64ec()
    endif()
    if(PERFECTHASH_HAS_MSVC_ARM64EC)
        # The EC assembler needs its own machine switch and output for each
        # configuration. Use the same rule for the live test fixture.
        function(ph_add_ec_asm target source)
            set(dir "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
            set(obj "${dir}/${target}_arm64ec.obj")
            add_custom_command(OUTPUT "${obj}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${dir}"
                COMMAND "${CMAKE_ASM_MARMASM_COMPILER}" -nologo -machine ARM64EC
                    -ignore 4258 -ignore 4259 -predefine "PH_EC SETL {TRUE}" -o "${obj}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
                DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}" VERBATIM)
            target_sources(${target} PRIVATE "${obj}")
        endfunction()
        ph_arm64_agent_objects(PerfectHashHookAgentObjArm64Ec)
        target_compile_options(PerfectHashHookAgentObjArm64Ec PRIVATE /arm64EC)
        target_sources(PerfectHashHookAgent PRIVATE
            $<TARGET_OBJECTS:PerfectHashHookAgentObjArm64Ec>)
        ph_add_ec_asm(PerfectHashHookAgent WinHookThunk_arm64ec.asm)
        target_link_options(PerfectHashHookAgent PRIVATE /MACHINE:ARM64X)
        target_link_libraries(PerfectHashHookAgent PRIVATE onecore)
    elseif(MSVC)
        target_link_options(PerfectHashHookAgent PRIVATE /MACHINE:ARM64)
    endif()
endif()

if(TARGET PerfectHashHookAgent AND PERFECTHASH_ENABLE_INSTALL)
    install(TARGETS PerfectHashHookAgent
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()

if(UNIX)
    # The SDK package collects libPerfectHash* and exports this archive.
    set_target_properties(PhTelemetry PROPERTIES OUTPUT_NAME PerfectHashTelemetry)
    # Lean installed profiles do not import Threads::Threads.
    target_link_libraries(PhTelemetry PRIVATE ${CMAKE_THREAD_LIBS_INIT} m)
    target_link_libraries(PerfectHashTelemetry PRIVATE Threads::Threads m)
    set(sibling_path "$ORIGIN")
    if(APPLE)
        set(sibling_path "@loader_path/.")
        set_target_properties(PerfectHashTelemetry PROPERTIES MACOSX_RPATH ON)
    endif()
    set_target_properties(PerfectHashTelemetry PROPERTIES
        BUILD_RPATH "${sibling_path}" INSTALL_RPATH "${sibling_path}")
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(PerfectHashHookShim SHARED HookShim.c ${scope_sources})
    add_library(PerfectHashIcallPgo SHARED IcallPgo.c)
    target_link_libraries(PerfectHashHookShim PRIVATE m)
    foreach(shim IN ITEMS PerfectHashHookShim PerfectHashIcallPgo)
        target_include_directories(${shim} PRIVATE "${PERFECTHASH_ROOT_DIR}/include")
        target_link_libraries(${shim} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
        set_target_properties(${shim} PROPERTIES
            BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
    endforeach()
    if(PERFECTHASH_ENABLE_INSTALL)
        # Ship the link adapter beside the tools for static compiler-rt.
        install(FILES IcallPgoAdapter.c DESTINATION "${CMAKE_INSTALL_BINDIR}")
        install(FILES IcallPgoAdapter.c DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/PerfectHash")
    endif()
endif()

foreach(component IN ITEMS PhTelemetry PerfectHashTelemetry
                           PerfectHashHookShim PerfectHashIcallPgo)
    if(TARGET ${component} AND NOT MSVC AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${component} PRIVATE -Werror=declaration-after-statement)
        set_target_properties(${component} PROPERTIES C_VISIBILITY_PRESET hidden)
    endif()
endforeach()
