# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

if(PERFECTHASH_PGO_TOOLCHAIN STREQUAL "msvc"
   AND PERFECTHASH_ENABLE_PGO_GENERATE
   AND NOT TARGET PerfectHashPgoAtexitShim)
    #
    # Compile the /NODEFAULTLIB atexit -> __imp__crt_atexit forwarding shim as a
    # native COFF object (intentionally without /GL) so LTCG does not prune
    # atexit before pgort.lib(pogoinit.obj) is pulled into the link during
    # /GENPROFILE builds. /USEPROFILE builds never create or link this target.
    #
    add_library(
        PerfectHashPgoAtexitShim
        OBJECT
        "${PERFECTHASH_ROOT_DIR}/cmake/PerfectHashMsvcPgoAtexitShim.c"
    )
    target_compile_options(
        PerfectHashPgoAtexitShim
        PRIVATE
        /Gz
        /TC
        /WX
        /Wall
        /FC
        /GS-
        $<$<CONFIG:Debug>:/Zi;/Od;/Ob0>
        $<$<NOT:$<CONFIG:Debug>>:/Zi;/O2>
    )
endif()

function(perfecthash_attach_clang_pgo_object_depends target profdata_path)
    if(NOT TARGET "${target}")
        return()
    endif()
    get_target_property(_ph_target_source_dir "${target}" SOURCE_DIR)
    get_target_property(_ph_target_sources "${target}" SOURCES)
    if(NOT _ph_target_sources)
        return()
    endif()
    foreach(_ph_src IN LISTS _ph_target_sources)
        set(_ph_src_clean "${_ph_src}")
        if(_ph_src_clean MATCHES "^\\$<[^:>]+:([^>$]+)>$")
            set(_ph_src_clean "${CMAKE_MATCH_1}")
        elseif(_ph_src_clean MATCHES "\\$<")
            continue()
        endif()
        if(IS_ABSOLUTE "${_ph_src_clean}")
            set(_ph_src_abs "${_ph_src_clean}")
        else()
            set(_ph_src_abs "${_ph_target_source_dir}/${_ph_src_clean}")
        endif()
        if(EXISTS "${_ph_src_abs}")
            set_property(
                SOURCE "${_ph_src_abs}"
                TARGET_DIRECTORY "${target}"
                APPEND PROPERTY OBJECT_DEPENDS "${profdata_path}"
            )
        endif()
    endforeach()
endfunction()

function(perfecthash_apply_pgo_settings target)
    if(NOT PERFECTHASH_ENABLE_PGO_GENERATE AND NOT PERFECTHASH_ENABLE_PGO_USE)
        return()
    endif()

    get_target_property(ph_target_type ${target} TYPE)
    get_target_property(ph_uses_nodefaultlib ${target} PERFECTHASH_USES_NODEFAULTLIB)

    if(PERFECTHASH_PGO_TOOLCHAIN STREQUAL "msvc")
        # Under /GL + /Wall + /WX, LTCG backend codegen in link.exe re-evaluates
        # inline heuristics across Windows SDK headers (e.g. winbase.h C4710/C4711).
        target_compile_options(
            ${target}
            PRIVATE
            $<$<AND:$<NOT:$<CONFIG:Debug>>,$<COMPILE_LANGUAGE:C,CXX>>:/GL;/wd4710;/wd4711>
        )
        if(PERFECTHASH_ENABLE_PGO_USE)
            # Secondary targets that were not exercised during training emit
            # C4961/C4962 during LTCG; keep /WX clean just like GCC
            # -Wno-missing-profile and Clang -Wno-profile-instr-unprofiled.
            target_compile_options(
                ${target}
                PRIVATE
                $<$<AND:$<NOT:$<CONFIG:Debug>>,$<COMPILE_LANGUAGE:C,CXX>>:/wd4961;/wd4962>
            )
        endif()

        if(ph_target_type STREQUAL "STATIC_LIBRARY")
            set_property(
                TARGET ${target}
                APPEND PROPERTY STATIC_LIBRARY_OPTIONS
                $<$<NOT:$<CONFIG:Debug>>:/LTCG>
            )
            target_link_options(
                ${target}
                INTERFACE
                "$<BUILD_INTERFACE:$<$<NOT:$<CONFIG:Debug>>:/LTCG>>"
            )
        else()
            set(_ph_pgd_path "${PERFECTHASH_PGO_EFFECTIVE_DIR}/${target}.pgd")
            file(TO_NATIVE_PATH "${_ph_pgd_path}" _ph_pgd_native)
            if(PERFECTHASH_ENABLE_PGO_GENERATE)
                target_link_options(
                    ${target}
                    PRIVATE
                    "$<$<NOT:$<CONFIG:Debug>>:/LTCG;/GENPROFILE:PGD=${_ph_pgd_native};/IGNORE:4210>"
                )
                if(ph_uses_nodefaultlib)
                    target_link_libraries(
                        ${target}
                        PRIVATE
                        $<$<NOT:$<CONFIG:Debug>>:pgort>
                    )
                    if(NOT PERFECTHASH_ARCH_ARM64 AND NOT "${target}" STREQUAL "PerfectHashLLVM")
                        target_sources(
                            ${target}
                            PRIVATE
                            $<$<NOT:$<CONFIG:Debug>>:$<TARGET_OBJECTS:PerfectHashPgoAtexitShim>>
                        )
                    endif()
                endif()
            elseif(PERFECTHASH_ENABLE_PGO_USE)
                if(EXISTS "${_ph_pgd_path}")
                    target_link_options(
                        ${target}
                        PRIVATE
                        "$<$<NOT:$<CONFIG:Debug>>:/LTCG;/USEPROFILE:PGD=${_ph_pgd_native}>"
                    )
                else()
                    message(
                        WARNING
                        "PGO database '${_ph_pgd_path}' not found for target "
                        "'${target}'; falling back to /LTCG without /USEPROFILE."
                    )
                    target_link_options(
                        ${target}
                        PRIVATE
                        $<$<NOT:$<CONFIG:Debug>>:/LTCG>
                    )
                endif()
            endif()
        endif()
    elseif(PERFECTHASH_PGO_TOOLCHAIN STREQUAL "gcc")
        file(TO_CMAKE_PATH "${CMAKE_BINARY_DIR}" _ph_gcc_build_root)
        set(_ph_gcc_prefix_opt "")
        if(PERFECTHASH_GCC_HAS_PROFILE_PREFIX_PATH)
            set(_ph_gcc_prefix_opt ";-fprofile-prefix-path=${_ph_gcc_build_root}")
        endif()
        if(PERFECTHASH_ENABLE_PGO_GENERATE)
            target_compile_options(
                ${target}
                PRIVATE
                "$<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-generate=${PERFECTHASH_PGO_EFFECTIVE_DIR};-fprofile-update=atomic${_ph_gcc_prefix_opt}>"
            )
            if(ph_target_type STREQUAL "STATIC_LIBRARY")
                target_link_options(
                    ${target}
                    PUBLIC
                    "$<BUILD_INTERFACE:-fprofile-generate=${PERFECTHASH_PGO_EFFECTIVE_DIR}>"
                )
            else()
                target_link_options(
                    ${target}
                    PRIVATE
                    "-fprofile-generate=${PERFECTHASH_PGO_EFFECTIVE_DIR}"
                )
            endif()
        elseif(PERFECTHASH_ENABLE_PGO_USE)
            target_compile_options(
                ${target}
                PRIVATE
                "$<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-use=${PERFECTHASH_PGO_EFFECTIVE_DIR};-fprofile-correction;-Wno-missing-profile${_ph_gcc_prefix_opt}>"
            )
            if(NOT ph_target_type STREQUAL "STATIC_LIBRARY")
                target_link_options(
                    ${target}
                    PRIVATE
                    "-fprofile-use=${PERFECTHASH_PGO_EFFECTIVE_DIR}"
                    "-fprofile-correction"
                )
            endif()
        endif()
    elseif(PERFECTHASH_PGO_TOOLCHAIN STREQUAL "clang")
        if(PERFECTHASH_ENABLE_PGO_GENERATE)
            set(_ph_clang_raw_pattern "${PERFECTHASH_PGO_EFFECTIVE_DIR}/perfecthash-%p-%m.profraw")
            target_compile_options(
                ${target}
                PRIVATE
                "$<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-instr-generate=${_ph_clang_raw_pattern}>"
            )
            if(ph_target_type STREQUAL "STATIC_LIBRARY")
                target_link_options(
                    ${target}
                    PUBLIC
                    "$<BUILD_INTERFACE:-fprofile-instr-generate>"
                )
            else()
                target_link_options(
                    ${target}
                    PRIVATE
                    "-fprofile-instr-generate"
                )
            endif()
        elseif(PERFECTHASH_ENABLE_PGO_USE)
            if(PERFECTHASH_PGO_EFFECTIVE_DIR MATCHES "\\.profdata$")
                set(_ph_profdata "${PERFECTHASH_PGO_EFFECTIVE_DIR}")
            else()
                set(_ph_profdata "${PERFECTHASH_PGO_EFFECTIVE_DIR}/perfecthash.profdata")
            endif()
            if(EXISTS "${_ph_profdata}")
                target_compile_options(
                    ${target}
                    PRIVATE
                    "$<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-instr-use=${_ph_profdata};-Wno-profile-instr-out-of-date;-Wno-profile-instr-unprofiled>"
                )
                if(NOT ph_target_type STREQUAL "STATIC_LIBRARY")
                    target_link_options(
                        ${target}
                        PRIVATE
                        "-fprofile-instr-use=${_ph_profdata}"
                    )
                endif()
                get_target_property(_ph_target_source_dir ${target} SOURCE_DIR)
                cmake_language(
                    DEFER
                    DIRECTORY "${_ph_target_source_dir}"
                    CALL perfecthash_attach_clang_pgo_object_depends
                    "${target}"
                    "${_ph_profdata}"
                )
            else()
                message(
                    WARNING
                    "Clang PGO profile '${_ph_profdata}' not found for target "
                    "'${target}'; building without -fprofile-instr-use."
                )
            endif()
        endif()
    else()
        message(
            FATAL_ERROR
            "PerfectHash PGO options are not supported for C compiler "
            "'${CMAKE_C_COMPILER_ID}'."
        )
    endif()
endfunction()

function(perfecthash_apply_common_definitions target)
    target_include_directories(
        ${target}
        PUBLIC
        "$<BUILD_INTERFACE:${PERFECTHASH_ROOT_DIR}/include>"
        "$<BUILD_INTERFACE:${PERFECTHASH_ROOT_DIR}/include/PerfectHash>"
        "$<BUILD_INTERFACE:${PERFECTHASH_SRC_DIR}>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )

    target_compile_definitions(${target} PUBLIC PERFECT_HASH_CMAKE)
    target_compile_definitions(${target} PUBLIC "PERFECT_HASH_BUILD_CONFIG=\"$<CONFIG>\"")
    target_compile_definitions(
        ${target}
        PUBLIC
        # $<CONFIG:Debug> can match a mapped DLL configuration. Compare
        # the actual consumer configuration for its runtime definitions.
        "$<IF:$<STREQUAL:$<UPPER_CASE:$<CONFIG>>,DEBUG>,_DEBUG,NDEBUG>"
        "PH_COMPILER_$<UPPER_CASE:$<C_COMPILER_ID>>"
    )

    if(PERFECTHASH_HAS_CUDA)
        target_compile_definitions(${target} PUBLIC PH_USE_CUDA)
    endif()
    if(PERFECTHASH_HAS_LLVM)
        target_compile_definitions(${target} PUBLIC PH_HAS_LLVM)
    endif()

    if(PERFECTHASH_IS_WINDOWS)
        target_compile_definitions(${target} PUBLIC PH_WINDOWS _WINDOWS _UNICODE UNICODE)
    else()
        target_compile_definitions(${target} PUBLIC PH_COMPAT)
        if(PERFECTHASH_IS_LINUX)
            target_compile_definitions(${target} PUBLIC PH_LINUX)
        elseif(PERFECTHASH_IS_MAC)
            target_compile_definitions(${target} PUBLIC PH_MAC)
        endif()
        if(DEFINED PERFECTHASH_PAGE_SHIFT)
            target_compile_definitions(${target} PUBLIC "PH_PAGE_SHIFT=${PERFECTHASH_PAGE_SHIFT}")
        endif()
    endif()
endfunction()

# Resolve simple guards before splitting lists. One conditional can contain
# several options or sit next to another conditional. Leave other expressions
# intact so a literal CPU selection still protects both languages.
function(perfecthash_resolve_cpu_guards variable lang config)
    set(active "${${variable}}")
    string(REGEX MATCHALL "\\$<(CONFIG|COMPILE_LANGUAGE):[^<>]*>" guards "${active}")
    foreach(guard IN LISTS guards)
        if(guard MATCHES "^\\$<CONFIG:(.*)>$")
            string(TOUPPER "${CMAKE_MATCH_1}" names)
            string(TOUPPER "${ARGN}" mapped)
            set(value "${config}")
        else()
            string(REGEX REPLACE "^\\$<COMPILE_LANGUAGE:(.*)>$" "\\1" names "${guard}")
            set(mapped)
            set(value "${lang}")
        endif()
        set(enabled 0)
        foreach(candidate IN ITEMS "${value}" ${mapped})
            string(FIND ",${names}," ",${candidate}," index)
            if(NOT index EQUAL -1)
                set(enabled 1)
                break()
            endif()
        endforeach()
        string(REPLACE "${guard}" "${enabled}" active "${active}")
    endforeach()
    # Reduce simple conditions inside out. Only split the resulting
    # option list after evaluating guards, including those around SHELL:.
    string(REGEX REPLACE "\\$<BOOL:([01])>" "\\1" active "${active}")
    while(active MATCHES "\\$<(NOT:[01]|[01]:[^<>]*|IF:[01],[^<>,]*,[^<>,]*)>")
        string(REPLACE "$<NOT:0>" "1" active "${active}")
        string(REPLACE "$<NOT:1>" "0" active "${active}")
        string(REGEX REPLACE "\\$<0:[^<>]*>" "" active "${active}")
        string(REGEX REPLACE "\\$<1:([^<>]*)>" "\\1" active "${active}")
        string(REGEX REPLACE "\\$<IF:0,[^<>,]*,([^<>,]*)>" "\\1" active "${active}")
        string(REGEX REPLACE "\\$<IF:1,([^<>,]*),[^<>,]*>" "\\1" active "${active}")
    endwhile()
    set(${variable} "${active}" PARENT_SCOPE)
endfunction()

function(perfecthash_has_cpu_target output lang config)
    set(${output} FALSE PARENT_SCOPE)
    get_directory_property(active COMPILE_OPTIONS)
    # A parent can also set directory-wide flags via link_libraries().
    set(fallback_options)
    get_directory_property(libraries LINK_LIBRARIES)
    perfecthash_resolve_cpu_guards(libraries "${lang}" "${config}")
    if(libraries MATCHES "\\$<")
        # A remaining guard may still name a target, including a namespace.
        set(guarded "${libraries}")
        list(FILTER guarded INCLUDE REGEX "\\$<")
        string(REGEX MATCHALL "[A-Za-z0-9_.+-]+(::[A-Za-z0-9_.+-]+)*"
            candidates "${guarded}")
        list(APPEND libraries ${candidates})
        list(REMOVE_DUPLICATES libraries)
    endif()
    foreach(library IN LISTS libraries)
        if(NOT TARGET "${library}")
            continue()
        endif()
        get_target_property(usage "${library}" INTERFACE_COMPILE_OPTIONS)
        if(NOT usage)
            continue()
        endif()
        get_target_property(imported "${library}" IMPORTED)
        if(imported AND usage MATCHES "\\$<CONFIG:")
            get_property(mapped TARGET "${library}" PROPERTY "MAP_IMPORTED_CONFIG_${config}")
            if(mapped)
                perfecthash_resolve_cpu_guards(usage "${lang}" "${config}" ${mapped})
            else()
                # An advertised configuration can lack an actual location.
                # CMake may then use another configuration's flags.
                get_property(available TARGET "${library}" PROPERTY IMPORTED_CONFIGURATIONS)
                get_property(location TARGET "${library}" PROPERTY "IMPORTED_LOCATION_${config}")
                if(NOT location)
                    get_property(location TARGET "${library}" PROPERTY IMPORTED_LOCATION)
                endif()
                if(available AND NOT location)
                    list(APPEND fallback_options "${usage}")
                endif()
            endif()
        endif()
        list(APPEND active "${usage}")
    endforeach()

    # Protect list boundaries without merging distinct options during
    # de-duplication. Only the copy used for recognition is escaped.
    string(REPLACE "%" "%25" active "${active}")
    string(REPLACE "[" "%5B" active "${active}")
    string(REPLACE "]" "%5D" active "${active}")
    string(REPLACE "\\;" "%3B" active "${active}")
    string(REPLACE "$<SEMICOLON>" ";" active "${active}")
    string(REPLACE "$<BUILD_INTERFACE:" "$<1:" active "${active}")
    string(REPLACE "$<INSTALL_INTERFACE:" "$<0:" active "${active}")
    perfecthash_resolve_cpu_guards(active "${lang}" "${config}")

    # The property cannot distinguish an escaped semicolon from an
    # option ending in a backslash followed by another option. As with
    # unresolved expressions, protect possible CPU selections.
    if(fallback_options OR active MATCHES "\\$<|%3B")
        set(possible "${active};${fallback_options}")
        list(FILTER possible EXCLUDE REGEX "^-Wa,[^$%<>]*$")
        list(FILTER possible EXCLUDE REGEX "^SHELL:-Xassembler[ \t]+[^ \t$%<>]+$")
        # Remove complete forwarding pairs only from the conservative scan.
        # The ordered scan below still considers the actual argument list.
        string(REGEX REPLACE "(^|;)-X(assembler|linker|preprocessor);-m(cpu|arch)=[^;$%<>]+(;|$)"
            "\\1\\4" unforwarded "${possible}")
        # A generated duplicate can remove the apparent forwarder.
        if(NOT unforwarded MATCHES "-X(assembler|linker|preprocessor)")
            set(possible "${unforwarded}")
        endif()
        # A property used solely as a boolean cannot supply an option.
        string(REGEX REPLACE "\\$<BOOL:\\$<TARGET_PROPERTY:[^<>]+>>" "?" possible "${possible}")
        string(TOLOWER "${possible}" possible)
        if(possible MATCHES "\\$<target_property:|-(m[a-z]*)?\\$<|[->]m(cpu|arch)([=,>$]|$)")
            set(${output} TRUE PARENT_SCOPE)
            return()
        endif()
    endif()

    separate_arguments(options NATIVE_COMMAND
        "${CMAKE_${lang}_COMPILER_ARG1} ${CMAKE_${lang}_FLAGS} ${CMAKE_${lang}_FLAGS_${config}}")
    string(REGEX REPLACE "[][]" "_" options "${options}")
    # CMake de-duplicates directory options before expanding SHELL: groups.
    # Raw compiler flags retain their original order and duplicates.
    list(REMOVE_DUPLICATES active)
    foreach(option IN LISTS active)
        # Inactive guards add no arguments, unlike quoted empty operands.
        if("${option}" STREQUAL "")
            continue()
        elseif(option MATCHES "^SHELL:(.*)")
            separate_arguments(group UNIX_COMMAND "${CMAKE_MATCH_1}")
            list(APPEND options "${group}")
        else()
            list(APPEND options "${option}")
        endif()
    endforeach()

    # separate_arguments() can also put a trailing backslash immediately
    # before a list separator, hiding the following compiler argument.
    string(FIND "${options}" "\\;" escaped)
    if(NOT escaped EQUAL -1)
        string(SUBSTRING "${options}" ${escaped} -1 tail)
        if(tail MATCHES "-m(cpu|arch)(=|;|$)")
            set(${output} TRUE PARENT_SCOPE)
            return()
        endif()
    endif()

    # Skip arguments forwarded to other tools.
    set(forwarded FALSE)
    foreach(arg IN LISTS options)
        if(forwarded)
            set(forwarded FALSE)
        elseif(arg MATCHES "^-X(assembler|linker|preprocessor)$")
            set(forwarded TRUE)
        elseif(arg MATCHES "^(/clang:)?-m(cpu|arch)(=|$)")
            set(${output} TRUE PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

# LLVMConfig.cmake can replace CMAKE_MSVC_RUNTIME_LIBRARY with LLVM's own
# CRT. Scope our runtime selection to the SDK archives and their tests,
# leaving the LLVM plugin and the freestanding core DLL unchanged.
function(perfecthash_add_sdk_subdirectory directory)
    if(MSVC)
        set(CMAKE_MSVC_RUNTIME_LIBRARY "${PERFECTHASH_MSVC_RUNTIME_LIBRARY}")
    endif()
    add_subdirectory("${directory}")
endfunction()

# A native -march overrides the ISA selected by -mcpu.  Our libraries mix C
# and C++, so an explicit target in either language must protect both.
function(perfecthash_native_arch_option output)
    set(${output} "" PARENT_SCOPE)
    if(NOT PERFECTHASH_ENABLE_NATIVE_ARCH OR CMAKE_C_COMPILER_ID STREQUAL "MSVC")
        return()
    endif()

    get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(multi_config)
        set(configs "${CMAKE_CONFIGURATION_TYPES}")
    elseif(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "")
        set(configs "${CMAKE_BUILD_TYPE}")
    else()
        set(configs "__NOCONFIG__")
    endif()

    set(explicit_configs)
    foreach(config IN LISTS configs)
        if(config STREQUAL "__NOCONFIG__")
            set(upper "")
        else()
            string(TOUPPER "${config}" upper)
        endif()
        foreach(lang IN ITEMS C CXX)
            perfecthash_has_cpu_target(explicit "${lang}" "${upper}")
            if(explicit)
                list(APPEND explicit_configs "${config}")
                break()
            endif()
        endforeach()
    endforeach()

    if("${explicit_configs}" STREQUAL "${configs}")
        return()
    endif()
    set(flag "-march=native")
    if(CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        set(flag "/clang:${flag}")
    endif()
    if(NOT "${explicit_configs}" STREQUAL "")
        list(JOIN explicit_configs "," excluded)
        set(flag "$<$<NOT:$<CONFIG:${excluded}>>:${flag}>")
    endif()
    set(${output} "${flag}" PARENT_SCOPE)
endfunction()

function(perfecthash_apply_common_settings target)
    perfecthash_apply_common_definitions(${target})

    # Parallel Make and Visual Studio builds otherwise run the same assembler
    # and objcopy commands in each library that lists the generated headers.
    if(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS AND
       CMAKE_GENERATOR MATCHES "Makefiles|^Visual Studio")
        get_target_property(rawdog_headers ${target} SOURCES)
        list(FILTER rawdog_headers INCLUDE REGEX "/PerfectHashJitRawDog[^/]*[.]h$")
        if(rawdog_headers)
            if(NOT TARGET PerfectHashRawDogBlobs)
                add_custom_target(PerfectHashRawDogBlobs DEPENDS ${rawdog_headers})
            endif()
            add_dependencies(${target} PerfectHashRawDogBlobs)
        endif()
    endif()

    if(MSVC)
        set(ph_debug_info_option /ZI)
        if(PERFECTHASH_ARCH_ARM64 OR PERFECTHASH_PGO_ACTIVE)
            set(ph_debug_info_option /Zi)
        endif()
        if(CMAKE_GENERATOR MATCHES "^Visual Studio")
            # Let MSBuild compile sources in parallel, except with Edit and Continue.
            if(ph_debug_info_option STREQUAL "/ZI")
                target_compile_options(${target} PRIVATE
                    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<NOT:$<CONFIG:Debug>>>:/MP>)
            else()
                target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:/MP>)
            endif()
        endif()
        if(PERFECTHASH_ARCH_ARM64)
            # Preserve the acquire/release volatile semantics used by the
            # Windows implementation, also on ARM64 (whose default is ISO).
            target_compile_options(${target} PRIVATE /volatile:ms /wd4746)
            # ARM64 interlocked operations can call helpers in the CRT.
            target_link_libraries(${target} PRIVATE
                $<$<CONFIG:Debug>:msvcrtd>
                $<$<NOT:$<CONFIG:Debug>>:msvcrt>)
        endif()
        set(ph_asm_output_dir "${CMAKE_CURRENT_BINARY_DIR}/asm/${target}")
        if(CMAKE_CONFIGURATION_TYPES)
            foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
                file(MAKE_DIRECTORY "${ph_asm_output_dir}/${config}")
            endforeach()
            string(APPEND ph_asm_output_dir "/$<CONFIG>")
        else()
            file(MAKE_DIRECTORY "${ph_asm_output_dir}")
        endif()
        # /Fa takes a native directory with a trailing backslash. Escape the
        # separators for SHELL: so CMake preserves them even in spaced paths.
        string(REPLACE "/" "\\\\" ph_asm_output_dir "${ph_asm_output_dir}")
        target_compile_options(
            ${target}
            PRIVATE
            /Gz         # __stdcall
            /TC         # Compile as C Code
            /FAcs       # Assembler Output: Assembly, Machine Code & Source
            "SHELL:/Fa\"${ph_asm_output_dir}\\\\\""
            /WX         # Warnings as errors
            /Wall       # All warnings
            /FC         # Use full paths
            /GS-        # No security checks
        )
        target_compile_options(
            ${target}
            PRIVATE
            $<$<CONFIG:Debug>:${ph_debug_info_option};/Od;/Ob0>
            $<$<NOT:$<CONFIG:Debug>>:/Zi>
        )
        set_property(TARGET ${target} PROPERTY PERFECTHASH_USES_NODEFAULTLIB TRUE)
        target_link_options(
            ${target}
            PRIVATE
            /NODEFAULTLIB           # Ignore default libraries
            /DEBUG                  # Generate debug information
            /NXCOMPAT               # Data execution prevention
            chkstk.obj              # Link with chkstk.obj
            bufferoverflowU.lib     # Link with bufferoverflowU.lib
        )
        get_target_property(ph_skip_runtime_libs ${target} PERFECTHASH_SKIP_RUNTIME_LIBS)
        if(NOT ph_skip_runtime_libs)
            target_link_libraries(
                ${target}
                PRIVATE
                $<$<CONFIG:Debug>:ucrtd;vcruntimed;msvcrtd>
                $<$<NOT:$<CONFIG:Debug>>:ucrt;vcruntime>
            )
        endif()
        target_link_options(
            ${target}
            PRIVATE
            $<$<NOT:$<CONFIG:Debug>>:/LTCG;/PROFILE;/OPT:REF;/OPT:ICF;/RELEASE;/MANIFESTUAC>
        )
    else()
        target_compile_options(
            ${target}
            PRIVATE
            -Wno-deprecated-declarations
            -Wno-multichar
            -fno-omit-frame-pointer
        )
        target_compile_options(
            ${target}
            PRIVATE
            $<$<COMPILE_LANGUAGE:C>:-Wno-incompatible-pointer-types>
        )
        perfecthash_native_arch_option(native_arch)
        if(native_arch)
            target_compile_options(${target} PRIVATE "${native_arch}")
        endif()
        if(CMAKE_C_COMPILER_ID MATCHES Clang)
            target_compile_options(
                ${target}
                PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-Wno-enum-conversion>
            )
        endif()
        if(PERFECTHASH_IS_EMSCRIPTEN)
            target_compile_options(${target} PRIVATE ${PERFECTHASH_EMSCRIPTEN_COMPILE_OPTIONS})
            target_link_options(${target} PRIVATE ${PERFECTHASH_EMSCRIPTEN_LINK_OPTIONS})
        endif()
        target_link_libraries(${target} PRIVATE Threads::Threads)
        if(PERFECTHASH_IS_LINUX)
            target_link_libraries(${target} PRIVATE rt)
        endif()
    endif()

    perfecthash_apply_pgo_settings(${target})
endfunction()

function(perfecthash_apply_cuda_settings target)
    perfecthash_apply_common_definitions(${target})
    # Host clients of the plugin use PerfectHash.h without CUDA vector types.
    target_compile_definitions(${target} PUBLIC
        $<$<COMPILE_LANGUAGE:CUDA>:PH_CUDA>)
    if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
    endif()
endfunction()
