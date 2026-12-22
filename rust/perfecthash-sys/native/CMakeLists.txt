# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.20)
project(PerfectHashRust LANGUAGES C CXX)

# Use the built-in machine code emitter on every platform. No host-specific
# -march=native, preassembled JIT blobs, Python, NASM, LLVM or CUDA required.
set(PERFECTHASH_BUILD_PROFILE online-rawdog-jit CACHE STRING "")
set(PERFECTHASH_ENABLE_NATIVE_ARCH OFF CACHE BOOL "")
set(PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS OFF CACHE BOOL "")
# A toolchain file can preseed the ASM compiler before NASM discovery.
set(CMAKE_ASM_NASM_COMPILER "")
set(PERFECTHASH_NASM_EXECUTABLE "" CACHE FILEPATH "" FORCE)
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
    # The upstream MASM flags include two raw /I arguments as well as
    # target options. Quote the raw arguments in this private copy.
    set(asm_file "${copy}/src/PerfectHashAsm/CMakeLists.txt")
    file(READ "${PH_SOURCE}/src/PerfectHashAsm/CMakeLists.txt" original_asm)
    string(REPLACE
        [=[ /I${PERFECTHASH_ROOT_DIR}/include /I${PERFECTHASH_ROOT_DIR}/include/PerfectHash]=]
        [=[ /I\"${PERFECTHASH_ROOT_DIR}/include\" /I\"${PERFECTHASH_ROOT_DIR}/include/PerfectHash\"]=]
        asm "${original_asm}")
    if(asm STREQUAL original_asm)
        message(FATAL_ERROR "Cannot identify the upstream MASM include flags")
    endif()
    file(WRITE "${asm_file}" "${asm}")
    # Even with a single solver, the Windows coordinator and console
    # callback can access the stop flag concurrently. Give the flag a
    # separate, naturally aligned word in the private context structure.
    file(READ "${PH_SOURCE}/src/PerfectHash/PerfectHashContext.h" header)
    set(stop [=[#define StopSolving(Context) (Context->State.StopSolving != FALSE)

#define SetStopSolving(Context) (Context->State.StopSolving = TRUE)
#define ClearStopSolving(Context) (Context->State.StopSolving = FALSE)]=])
    string(FIND "${header}" "${stop}" pos)
    string(FIND "${header}" "ULONG Padding3;" padding)
    if(pos LESS 0 OR padding LESS 0)
        message(FATAL_ERROR "Cannot identify the Windows solver stop flag")
    endif()
    string(REPLACE "ULONG Padding3;" "volatile LONG RustStopSolving;" header "${header}")
    string(REPLACE "${stop}" [=[#define StopSolving(Context) \
    (InterlockedCompareExchange(&(Context)->RustStopSolving, 0, 0) != 0)
#define SetStopSolving(Context) \
    InterlockedExchange(&(Context)->RustStopSolving, TRUE)
#define ClearStopSolving(Context) \
    InterlockedExchange(&(Context)->RustStopSolving, FALSE)]=] header "${header}")
    file(WRITE "${copy}/src/PerfectHash/PerfectHashContext.h" "${header}")
    set(PH_SOURCE "${copy}")
endif()
add_subdirectory("${PH_SOURCE}" ph EXCLUDE_FROM_ALL)

get_target_property(sources PerfectHashOnlineCoreStatic SOURCES)

# The CRT-free core includes fdlibm. Its global names would replace
# the host's scalbn and even the pow/sqrt helpers in static libm.
if(NOT "_pow.c" IN_LIST sources)
    message(FATAL_ERROR "Cannot identify the OnlineCore math provider")
endif()
target_compile_definitions(PerfectHashOnlineCoreStatic PRIVATE
    __ieee754_pow=PerfectHashRustPow __ieee754_sqrt=PerfectHashRustSqrt)
set_property(SOURCE "${PH_SOURCE}/src/PerfectHash/_pow.c"
             TARGET_DIRECTORY PerfectHashOnlineCoreStatic
             APPEND PROPERTY COMPILE_DEFINITIONS scalbn=PerfectHashRustScalbn)

# CHM installs stack-local TLS before allocating its components. Arm
# both cleanup paths at installation so failures during setup cannot
# leave the calling thread pointing into the returned stack frame.
set(create_source "${PH_SOURCE}/src/PerfectHash/PerfectHashOnlineCreate.c")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${create_source}")
file(READ "${create_source}" create)
set(install_tls "TlsContext = PerfectHashTlsGetOrSetContext(&LocalTlsContext);")
set(arm_cleanup "TlsContextSet = TRUE;")
string(FIND "${create}" "${install_tls}" install_pos)
string(FIND "${create}" "${arm_cleanup}" arm_pos)
if(NOT "PerfectHashOnlineCreate.c" IN_LIST sources OR
   install_pos LESS 0 OR arm_pos LESS install_pos)
    message(FATAL_ERROR "Cannot identify OnlineCore TLS setup")
endif()
string(REPLACE "${arm_cleanup}" "" create "${create}")
string(REPLACE "${install_tls}" "${install_tls}\n    ${arm_cleanup}" create "${create}")
string(REPLACE "#include \"stdafx.h\"" "#include <PerfectHash/stdafx.h>" create "${create}")

# Parallel CHM callbacks race on the winning graph, coverage and context
# state. Keep validating the environment override, then set a single
# solver even for raw callers. CompactPilot uses its own worker pool.
string(FIND "${create}" "        ULONG MaximumConcurrency = 0;" first)
string(FIND "${create}" "    Result = Online->Vtbl->CreateInstance(Online,
                                          NULL,
                                          &IID_PERFECT_HASH_TABLE," last)
if(first LESS 0 OR last LESS_EQUAL first)
    message(FATAL_ERROR "Cannot identify the CHM concurrency configuration")
endif()
string(SUBSTRING "${create}" 0 ${first} prefix)
string(SUBSTRING "${create}" ${last} -1 suffix)
string(CONCAT create "${prefix}" [=[        ULONG EnvMaximumConcurrency;

        UNREFERENCED_PARAMETER(RequestedMaximumConcurrency);
        Result = GetPerfectHashOnlineMaxConcurrencyOverride(&EnvMaximumConcurrency);
        if (FAILED(Result)) {
            goto Error;
        }
        Result = Context->Vtbl->SetMaximumConcurrency(Context, 1);
        if (FAILED(Result)) {
            goto Error;
        }
    }

]=] "${suffix}")
set(create_copy "${CMAKE_CURRENT_BINARY_DIR}/OnlineCreateRust.c")
file(CONFIGURE OUTPUT "${create_copy}" CONTENT "@create@" @ONLY)
list(REMOVE_ITEM sources PerfectHashOnlineCreate.c)
list(APPEND sources "${create_copy}")

# A raw caller can select the system RNG. Propagate a late entropy
# failure instead of raising inside the void solver callback. The
# context already has an atomic worker HRESULT, normally used by Chm02.
# The two algorithms never share a solve.
if(WIN32)
    set(chm_name Chm01.c)
else()
    set(chm_name Chm01Compat.c)
endif()
set(chm_source "${PH_SOURCE}/src/PerfectHash/${chm_name}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${chm_source}")
file(READ "${chm_source}" chm)
set(worker "        if (!PermissibleErrorCode) {")
set(dispatch "    TryLargerTableSize = (")
string(FIND "${chm}" "${worker}" worker_pos)
string(FIND "${chm}" "${dispatch}" dispatch_pos)
if(NOT chm_name IN_LIST sources OR dispatch_pos LESS 0 OR worker_pos LESS dispatch_pos)
    message(FATAL_ERROR "Cannot identify CHM worker error handling")
endif()
string(REPLACE "${worker}" [=[        if (Result == PH_E_FAILED_TO_GENERATE_RANDOM_BYTES) {
            InterlockedCompareExchange(&Context->Chm02WorkerError, Result, S_OK);
        } else if (!PermissibleErrorCode) {]=] chm "${chm}")
string(REPLACE "${dispatch}" [=[    Result = READ_CHM02_WORKER_ERROR(Context);
    if (FAILED(Result)) {
        goto Error;
    }

    TryLargerTableSize = (]=] chm "${chm}")
set(chm_copy "${CMAKE_CURRENT_BINARY_DIR}/Rust${chm_name}")
file(CONFIGURE OUTPUT "${chm_copy}" CONTENT "@chm@" @ONLY)
set_property(SOURCE "${chm_copy}" TARGET_DIRECTORY PerfectHashOnlineCoreStatic
             APPEND PROPERTY INCLUDE_DIRECTORIES "${PH_SOURCE}/src/PerfectHash")
list(REMOVE_ITEM sources "${chm_name}")
list(APPEND sources "${chm_copy}")

# The release archive stages Philox.c at the path expected by upstream.
# Apply the same substitution to the development build without editing it.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Philox.c")
    if(NOT "RngPhilox4x32.c" IN_LIST sources)
        message(FATAL_ERROR "Cannot identify the solver RNG in OnlineCore")
    endif()
    list(REMOVE_ITEM sources RngPhilox4x32.c)
    list(APPEND sources "${CMAKE_CURRENT_SOURCE_DIR}/Philox.c")
endif()

# OnlineJit reports failures through HRESULT. A duplicate key should
# not print native source paths to an embedding application's stderr.
# Keep the original signature shared by the Windows and Unix printers.
function(quiet_online_errors code)
    set(signature [=[PerfectHashPrintError(
    PCSZ FunctionName,
    PCSZ FileName,
    ULONG LineNumber,
    ULONG Error
    )
{]=])
    string(FIND "${${code}}" "${signature}" start)
    if(start LESS 0)
        message(FATAL_ERROR "Cannot identify the OnlineCore error printer")
    endif()
    string(SUBSTRING "${${code}}" 0 ${start} before)
    string(SUBSTRING "${${code}}" ${start} -1 body)
    string(FIND "${body}" "\n}\n" end)
    if(end LESS 0)
        message(FATAL_ERROR "Cannot identify the end of the OnlineCore error printer")
    endif()
    string(SUBSTRING "${body}" ${end} -1 after)
    set(${code} "${before}${signature}
    UNREFERENCED_PARAMETER(FunctionName);
    UNREFERENCED_PARAMETER(FileName);
    UNREFERENCED_PARAMETER(LineNumber);
    UNREFERENCED_PARAMETER(Error);
    return S_OK;${after}" PARENT_SCOPE)
endfunction()

if(WIN32)
    # The CRT-free DLL defines an SEH trampoline that is unusable until
    # RtlInitialize. A static consumer needs the CRT handler even before
    # PhOnlineJitOpen. Adapt only the archive in the private build tree.
    set(rtl_dir "${PH_SOURCE}/src/PerfectHash")
    file(READ "${rtl_dir}/Rtl.c" rtl)
    string(FIND "${rtl}" "P__C_SPECIFIC_HANDLER __C_specific_handler_impl =" handler)
    string(FIND "${rtl}" "RTL_INITIALIZE RtlInitialize;" last)
    string(SUBSTRING "${rtl}" 0 ${handler} before_handler)
    string(FIND "${before_handler}" "#ifdef PH_WINDOWS" first REVERSE)
    if(NOT "Rtl.c" IN_LIST sources OR first LESS 0 OR handler LESS first OR last LESS_EQUAL handler)
        message(FATAL_ERROR "Cannot identify the Windows SEH override in OnlineCore")
    endif()
    string(SUBSTRING "${rtl}" 0 ${first} prefix)
    string(SUBSTRING "${rtl}" ${last} -1 suffix)
    string(REPLACE "SetCSpecificHandler(Rtl->__C_specific_handler);" ""
           rtl "${prefix}${suffix}")
    string(REPLACE "SET_C_SPECIFIC_HANDLER SetCSpecificHandler;" "" rtl "${rtl}")
    if(rtl MATCHES "SetCSpecificHandler|__C_specific_handler_impl")
        message(FATAL_ERROR "Unexpected Windows SEH initialization in OnlineCore")
    endif()
    file(CONFIGURE OUTPUT "${rtl_dir}/RtlRust.c" CONTENT "@rtl@" @ONLY)
    list(REMOVE_ITEM sources Rtl.c)
    list(APPEND sources "${rtl_dir}/RtlRust.c")

    file(READ "${rtl_dir}/PerfectHashErrorHandling.c" errors)
    quiet_online_errors(errors)
    file(CONFIGURE OUTPUT "${rtl_dir}/ErrorsRust.c" CONTENT "@errors@" @ONLY)
    list(REMOVE_ITEM sources PerfectHashErrorHandling.c)
    list(APPEND sources "${rtl_dir}/ErrorsRust.c")

    # Opening a context must not change the host's token privileges.
    # Let the existing initializer install all three ordinary-page
    # callbacks without attempting to enable SeLockMemoryPrivilege.
    file(READ "${rtl_dir}/RtlLargePages.c" pages)
    set(enable "EnableLockMemoryPrivilege(Rtl) == S_OK ? TRUE : FALSE")
    string(FIND "${pages}" "${enable}" pos)
    if(NOT "RtlLargePages.c" IN_LIST sources OR pos LESS 0)
        message(FATAL_ERROR "Cannot identify the Windows large-page policy")
    endif()
    string(REPLACE "${enable}" "FALSE" pages "${pages}")
    file(CONFIGURE OUTPUT "${rtl_dir}/PagesRust.c" CONTENT "@pages@" @ONLY)
    list(REMOVE_ITEM sources RtlLargePages.c RtlPrivilege.c)
    list(APPEND sources "${rtl_dir}/PagesRust.c")

    # PH_ONLINE_ONLY forces NoFileIo on every solve. Avoid allocating an
    # unused file pool (and one worker per CPU) that Windows rundown never
    # closes. Priority setters still need an initialized callback environment.
    file(READ "${rtl_dir}/PerfectHashContext.c" context)
    # Reserve no workers on the main pool until OnlineCreateRust.c calls
    # SetMaximumConcurrency. Leave that setter and both helper pools intact.
    set(eager [=[    if (!SetThreadpoolThreadMinimum(Threadpool, ThreadpoolConcurrency)) {
        SYS_ERROR(SetThreadpoolThreadMinimum);
        Result = PH_E_SYSTEM_CALL_FAILED;
        goto Error;
    }

]=])
    string(FIND "${context}" "${eager}" pos)
    if(pos LESS 0)
        message(FATAL_ERROR "Cannot identify the initial Windows worker reservation")
    endif()
    string(REPLACE "${eager}" "" context "${context}")
    # An embedding application owns its console and may have no standard
    # handles. Chm01 skips ReadConsoleInput and FlushConsoleInputBuffer
    # when InputHandle is NULL. OnlineJit always requests quiet solves.
    string(FIND "${context}" "    // Obtain stdin and stdout handles." first)
    string(FIND "${context}" "    // Create a temporary buffer that can be used to construct console output." last)
    if(first LESS 0 OR last LESS_EQUAL first)
        message(FATAL_ERROR "Cannot identify Windows console setup in OnlineCore")
    endif()
    string(SUBSTRING "${context}" 0 ${first} before_console)
    string(SUBSTRING "${context}" ${last} -1 after_console)
    string(CONCAT context "${before_console}"
        "    // Leave the application console untouched.\n    //\n\n"
        "    Context->InputHandle = NULL;\n    Context->OutputHandle = NULL;\n\n"
        "    //\n" "${after_console}")
    if(context MATCHES "GetStdHandle")
        message(FATAL_ERROR "Unexpected standard handle access in OnlineCore")
    endif()

    string(FIND "${context}" "    // Create the File threadpool structures." first)
    string(FIND "${context}" "    // Create the Finished and Error threadpools" last)
    if(NOT "PerfectHashContext.c" IN_LIST sources OR first LESS 0 OR last LESS_EQUAL first)
        message(FATAL_ERROR "Cannot identify the Windows file pool in OnlineCore")
    endif()
    string(SUBSTRING "${context}" 0 ${first} prefix)
    string(SUBSTRING "${context}" ${last} -1 suffix)
    file(CONFIGURE OUTPUT "${rtl_dir}/ContextRust.c" CONTENT
"@prefix@    // Online solves submit no file work.
    //
    InitializeThreadpoolEnvironment(&Context->FileCallbackEnv);

    //
@suffix@" @ONLY)
    list(REMOVE_ITEM sources PerfectHashContext.c)
    list(APPEND sources "${rtl_dir}/ContextRust.c")
endif()

if(UNIX)
    # CompactPilot has a separate worker pool. A host can default to
    # detached threads. Require joinable workers before dispatch and
    # successful joins before destroying the shared locks and storage.
    # Keep the language and per-source flags selected by OnlineCore.
    set(pilot_name PilotMphf.c)
    if("PilotMphf.cpp" IN_LIST sources)
        set(pilot_name PilotMphf.cpp)
    endif()
    set(pilot_source "${PH_SOURCE}/src/PerfectHash/${pilot_name}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${pilot_source}")
    file(READ "${pilot_source}" pilot)
    set(start_worker [=[        if (pthread_create(&Shared->Threads[ThreadIndex - 1u],
                           NULL,
                           PhPilotThreadProc,
                           Task) != 0) {
            break;
        }]=])
    set(join_worker "pthread_join(Shared->Threads[Index], NULL);")
    string(FIND "${pilot}" "${start_worker}" start_pos)
    string(FIND "${pilot}" "${join_worker}" join_pos)
    if(NOT pilot_name IN_LIST sources OR start_pos LESS 0 OR join_pos LESS start_pos)
        message(FATAL_ERROR "Cannot identify CompactPilot worker lifetime")
    endif()
    string(REPLACE "${start_worker}" [=[        {
            pthread_attr_t Attributes;
            int Result;

            if (pthread_attr_init(&Attributes) != 0) {
                break;
            }
            Result = pthread_attr_setdetachstate(&Attributes,
                                                 PTHREAD_CREATE_JOINABLE);
            if (!Result) {
                Result = pthread_create(&Shared->Threads[ThreadIndex - 1u],
                                        &Attributes,
                                        PhPilotThreadProc,
                                        Task);
            }
            pthread_attr_destroy(&Attributes);
            if (Result) {
                break;
            }
        }]=] pilot "${pilot}")
    string(REPLACE "${join_worker}" [=[if (pthread_join(Shared->Threads[Index], NULL) != 0) {
            abort();
        }]=] pilot "${pilot}")
    string(REPLACE "#include \"PilotMphf.h\"" "#include <PerfectHash/PilotMphf.h>" pilot "${pilot}")
    set(pilot_copy "${CMAKE_CURRENT_BINARY_DIR}/Rust${pilot_name}")
    file(CONFIGURE OUTPUT "${pilot_copy}" CONTENT "@pilot@" @ONLY)
    get_source_file_property(pilot_options "${pilot_source}"
        TARGET_DIRECTORY PerfectHashOnlineCoreStatic COMPILE_OPTIONS)
    if(pilot_options)
        set_property(SOURCE "${pilot_copy}" TARGET_DIRECTORY PerfectHashOnlineCoreStatic
                     PROPERTY COMPILE_OPTIONS "${pilot_options}")
    endif()
    list(REMOVE_ITEM sources "${pilot_name}")
    list(APPEND sources "${pilot_copy}")

    # Reuse the static library's per-thread pointer on Unix. The
    # compatibility constructor would allocate a process-wide pthread
    # key and call exit() on failure, before the host enters main.
    set(tls_source "${PH_SOURCE}/src/PerfectHash/PerfectHashTls.c")
    set(compat_source "${PH_SOURCE}/src/PerfectHash/PerfectHashCompat.c")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                 "${tls_source}" "${compat_source}")
    file(READ "${tls_source}" tls)
    if(NOT "PerfectHashTls.c" IN_LIST sources OR
       NOT tls MATCHES "#ifdef PH_WINDOWS_STATIC_ONLINE")
        message(FATAL_ERROR "Cannot identify the static OnlineCore TLS implementation")
    endif()
    string(REPLACE "#ifdef PH_WINDOWS_STATIC_ONLINE" "#ifdef PH_ONLINE_ONLY" tls "${tls}")
    string(REPLACE "__declspec(thread)" "_Thread_local" tls "${tls}")
    if(NOT tls MATCHES "static _Thread_local PPERFECT_HASH_TLS_CONTEXT ThreadContext")
        message(FATAL_ERROR "Missing thread-local OnlineCore context")
    endif()
    set(tls_copy "${CMAKE_CURRENT_BINARY_DIR}/TlsRust.c")
    file(CONFIGURE OUTPUT "${tls_copy}" CONTENT "@tls@" @ONLY)
    list(REMOVE_ITEM sources PerfectHashTls.c)
    list(APPEND sources "${tls_copy}")

    file(READ "${compat_source}" compat)
    quiet_online_errors(compat)
    string(FIND "${compat}" "TLS_KEY_TYPE PerfectHashTlsIndex;" first)
    string(FIND "${compat}" "// Misc Rtl." last)
    if(first LESS 0 OR last LESS_EQUAL first)
        message(FATAL_ERROR "Cannot identify the Unix pthread key setup")
    endif()
    string(SUBSTRING "${compat}" 0 ${first} prefix)
    string(SUBSTRING "${compat}" ${last} -1 suffix)
    string(CONCAT compat "${prefix}" "//\n" "${suffix}")
    if(compat MATCHES "pthread_key_create|PerfectHashTlsProcessAttach")
        message(FATAL_ERROR "Unexpected TLS constructor in OnlineCore")
    endif()

    # Omit the libc-seeding random byte provider so all callers,
    # including UUID generation in this file, use our private adapter.
    string(FIND "${compat}" "_Use_decl_annotations_\nHRESULT\nRtlGenerateRandomBytes(" first)
    string(FIND "${compat}" "_Use_decl_annotations_\nHRESULT\nRtlCreateUuidString(" last)
    if(NOT "PerfectHashCompat.c" IN_LIST sources OR first LESS 0 OR last LESS_EQUAL first)
        message(FATAL_ERROR "Cannot identify the Unix random byte provider")
    endif()
    string(SUBSTRING "${compat}" 0 ${first} prefix)
    string(SUBSTRING "${compat}" ${last} -1 suffix)
    set(compat_copy "${CMAKE_CURRENT_BINARY_DIR}/CompatRust.c")
    file(CONFIGURE OUTPUT "${compat_copy}" CONTENT "@prefix@@suffix@" @ONLY)
    set_property(SOURCE "${compat_copy}" "${tls_copy}" TARGET_DIRECTORY PerfectHashOnlineCoreStatic
                 APPEND PROPERTY INCLUDE_DIRECTORIES "${PH_SOURCE}/src/PerfectHash")
    list(REMOVE_ITEM sources PerfectHashCompat.c)
    list(APPEND sources "${compat_copy}" "${CMAKE_CURRENT_SOURCE_DIR}/Random.c")

    # Older vendor trees omitted the Unix runtime helpers.
    foreach(helper IN ITEMS bitmap.c mem.c unicode.c)
        if(NOT helper IN_LIST sources)
            message(FATAL_ERROR
                "Missing ${helper} in OnlineCore. Rerun scripts/stage-vendor.py.")
        endif()
    endforeach()

    # The native CLI constructor takes over SIGINT before main(). Retain
    # the solver's flag without modifying the embedding process's signals.
    if(NOT "dllmain.c" IN_LIST sources)
        message(FATAL_ERROR "Cannot identify the CLI signal handler in OnlineCore")
    endif()
    list(REMOVE_ITEM sources dllmain.c thpool.c bsthreadpool.cpp)
    list(APPEND sources "${CMAKE_CURRENT_SOURCE_DIR}/CtrlC.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/Threadpool.c")
endif()
set_property(TARGET PerfectHashOnlineCoreStatic PROPERTY SOURCES "${sources}")

# The upstream online profile installs the shared target only. Export its
# static counterpart to a fixed location for single- and multi-config builds.
add_custom_target(archives ALL DEPENDS PerfectHashOnlineCoreStatic)
# Rust's bundled safety guarantees rely on these adapted objects. Give
# them private names so that an earlier SDK search path cannot replace them.
function(install_bundled target name)
    install(FILES "$<TARGET_FILE:${target}>" DESTINATION lib
            RENAME "${CMAKE_STATIC_LIBRARY_PREFIX}PerfectHashRustBundled${name}${CMAKE_STATIC_LIBRARY_SUFFIX}")
endfunction()
install_bundled(PerfectHashOnlineCoreStatic Core)
if(TARGET PerfectHashAsm)
    # Rust needs the two page helpers. Leave memset to the MSVC CRT.
    get_target_property(asm_sources PerfectHashAsm SOURCES)
    list(FILTER asm_sources INCLUDE REGEX "Rtl(Copy|Fill)Pages_x64[.]asm$")
    set_property(TARGET PerfectHashAsm PROPERTY SOURCES "${asm_sources}")
    install_bundled(PerfectHashAsm Asm)
endif()

# Exercise the bundled solver independently of the Rust integration tests.
if(PH_RUST_NATIVE_TESTS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    enable_testing()
    foreach(test IN ITEMS Bitmap Philox Threadpool Entropy)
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
        -Wl,--wrap=pthread_create -Wl,--wrap=pthread_join -Wl,--wrap=get_nprocs
        -Wl,--wrap=pthread_key_create)
    target_link_options(EntropyTest PRIVATE -Wl,--wrap=getentropy)
endif()
