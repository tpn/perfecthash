set(target PerfectHash)

if(NOT DEFINED PERFECTHASH_HAS_RAWDOG_JIT)
    set(PERFECTHASH_HAS_RAWDOG_JIT OFF CACHE BOOL "RawDog JIT availability")
endif()
if(NOT DEFINED PERFECTHASH_HAS_RAWDOG_JIT_BLOBS)
    set(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS OFF CACHE BOOL
        "RawDog JIT preassembled template blob availability")
endif()
if(NOT DEFINED PERFECTHASH_ENABLE_RAWDOG_JIT)
    set(PERFECTHASH_ENABLE_RAWDOG_JIT ON CACHE BOOL "Enable RawDog JIT support if available")
endif()
if(NOT DEFINED PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS)
    set(PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS ON CACHE BOOL
        "Enable preassembled RawDog JIT template blobs when toolchain is available")
endif()
if(NOT DEFINED PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS)
    set(PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS ON CACHE BOOL
        "Embed human-readable error/message payloads into binaries")
endif()
if(PERFECTHASH_ENABLE_RAWDOG_JIT AND
   (PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC OR PERFECTHASH_IS_WINDOWS) AND
   (PERFECTHASH_ARCH_X86_64 OR PERFECTHASH_ARCH_ARM64))
    set(PERFECTHASH_HAS_RAWDOG_JIT ON CACHE BOOL "RawDog JIT availability" FORCE)
else()
    set(PERFECTHASH_HAS_RAWDOG_JIT OFF CACHE BOOL "RawDog JIT availability" FORCE)
endif()
if(NOT PERFECTHASH_HAS_RAWDOG_JIT OR NOT PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS)
    set(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS OFF CACHE BOOL
        "RawDog JIT preassembled template blob availability" FORCE)
endif()

# ###############################################################################
# Source groups
# ###############################################################################
set(Private_Header_Files
    "BitManipulation.h"
    "BulkCreateBestCsv.h"
    "BulkCreateCsv.h"
    "ChmOnline01.h"
    "Chm01.h"
    "Chm01FileWork.h"
    "Chm01Private.h"
    "Chm02Private.h"
    "Chunk.h"
    "Component.h"
    "Cu.h"
    "Downsize64.h"
    "ExtractArg.h"
    "Graph.h"
    "GraphCounters.h"
    "GraphImpl.h"
    "GraphImpl2.h"
    "GraphImpl3.h"
    "GuardedList.h"
    "Math.h"
    "PerfectHashAllocator.h"
    "PerfectHashConstants.h"
    "PerfectHashContext.h"
    "PerfectHashCu.h"
    "PerfectHashDirectory.h"
    "PerfectHashErrorHandling.h"
    "PerfectHashEventsPrivate.h"
    "PerfectHashFile.h"
    "PerfectHashFileWork.h"
    "PerfectHashKeys.h"
    "PerfectHashNames.h"
    "PerfectHashOnline.h"
    "ChmOnline01RawDogEmit.h"
    "PerfectHashCudaSourceEmit.h"
    "PerfectHashOnlineJitPrivate.h"
    "PerfectHashPath.h"
    "PerfectHashCliQos.h"
    "PerfectHashPcoreSelect.h"
    "PerfectHashPrimes.h"
    "PerfectHashPrivate.h"
    "PerfectHashTable.h"
    "PerfectHashTimestamp.h"
    "PerfectHashTls.h"
    "PilotMphf.h"
    "Rng.h"
    "Rtl.h"
    "RtlOutput.h"
    "Security.h"
    "stdafx.h"
    "TableCreateBestCsv.h"
    "TableCreateCsv.h"
    "targetver.h"
    "VCProjectFileChunks.h"
    "Cu.cuh"
    "GraphCu.h"
    "PerfectHashCu.h"
    "CuDeviceAttributes.h"
    "Debugger.h"
)
source_group("Private Header Files" FILES ${Private_Header_Files})

set(Private_Header_Files_28Auto-Generated29
    "CompiledPerfectHash_CHeader_RawCString.h"
    "CompiledPerfectHash_VCProps_RawCString.h"
    "CompiledPerfectHashMacroGlue_CHeader_RawCString.h"
    "CompiledPerfectHashTableBenchmarkFull_CSource_RawCString.h"
    "CompiledPerfectHashTableBenchmarkFullExe_CSource_RawCString.h"
    "CompiledPerfectHashTableBenchmarkIndex_CSource_RawCString.h"
    "CompiledPerfectHashTableBenchmarkIndexExe_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexAddSubXorAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexCrc32And_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexCrc32NotAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexCrc32Rotate15And_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexCrc32RotateWXYZAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexCrc32RotateXAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexCrc32RotateXorAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexCrc32RotateXYAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexDjbAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexDjbXorAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexDummyAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexFnvAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexJenkinsAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexJenkinsModAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexJenkinsModulus_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiply643ShiftRAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiply644ShiftRAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyRotateLRAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyRotateR2And_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyRotateRAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyRotateRMultiplyAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyShiftLRAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyShiftR2And_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyShiftRAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyShiftRMultiplyAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyShiftRXAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMultiplyXorAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexRotateMultiplyXorRotate2And_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexRotateMultiplyXorRotateAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexRotateRMultiplyAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexRotateRMultiplyRotateRAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexRotateXorAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexScratchAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexShiftMultiplyXorShift2And_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexShiftMultiplyXorShiftAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMulshrolate1RXAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMulshrolate2RXAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMulshrolate3RXAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexMulshrolate4RXAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableChm01IndexXorAnd_CSource_RawCString.h"
    "CompiledPerfectHashTableIndexRoutines.h"
    "CompiledPerfectHashTableRoutines_CSource_RawCString.h"
    "CompiledPerfectHashTableRoutinesPost_CSource_RawCString.h"
    "CompiledPerfectHashTableRoutinesPre_CSource_RawCString.h"
    "CompiledPerfectHashTableSupport_CHeader_RawCString.h"
    "CompiledPerfectHashTableSupport_CSource_RawCString.h"
    "CompiledPerfectHashTableTest_CSource_RawCString.h"
    "CompiledPerfectHashTableTestExe_CSource_RawCString.h"
    "CompiledPerfectHashTableTypesPost_CHeader_RawCString.h"
    "CompiledPerfectHashTableTypesPre_CHeader_RawCString.h"
    "CompiledPerfectHashTableBenchmarkIndexInline_CSource_RawCString.h"
    "Makefile_Makefile_RawCString.h"
    "no_sal2_CHeader_RawCString.h"
)
source_group("Private Header Files %28Auto-Generated%29" FILES ${Private_Header_Files_28Auto-Generated29})

set(Public_Header_Files
    "../../include/PerfectHash/CompiledPerfectHash.h"
    "../../include/PerfectHash/PerfectHash.h"
    "../../include/PerfectHash/PerfectHashOnline.h"
    "../../include/PerfectHash/PerfectHashOnlineJit.h"
    "../../include/PerfectHash/PerfectHashOnlineRawdog.h"
    "../../include/PerfectHash/PerfectHashEvents.h"
)
source_group("Public Header Files" FILES ${Public_Header_Files})

set(Resource_Files
    "PerfectHash.def"
    "PerfectHash.rc"
    "PerfectHashEvents.man"
)
source_group("Resource Files" FILES ${Resource_Files})

set(Source_Files
    "BitManipulation.c"
    "ChmOnline01Stub.c"
    "PerfectHashLLVMLoader.c"
    "PerfectHashTableJitInterface.c"
    "ChmOnline01HashJit.c"
    "Chm01Shared.c"
    "Chm01FileWork.c"
    "Chm01FileWorkBatchBuildSolutionFile.c"
    "Chm01FileWorkCHeaderCompiledPerfectHashFile.c"
    "Chm01FileWorkCHeaderCompiledPerfectHashMacroGlueFile.c"
    "Chm01FileWorkCHeaderFile.c"
    "Chm01FileWorkCHeaderNoSal2File.c"
    "Chm01FileWorkCHeaderStdAfxFile.c"
    "Chm01FileWorkCHeaderSupportFile.c"
    "Chm01FileWorkCHeaderTypesFile.c"
    "Chm01FileWorkCSourceBenchmarkFullExeFile.c"
    "Chm01FileWorkCSourceBenchmarkFullFile.c"
    "Chm01FileWorkCSourceBenchmarkIndexExeFile.c"
    "Chm01FileWorkCSourceBenchmarkIndexFile.c"
    "Chm01FileWorkCSourceDownsizedKeysFile.c"
    "Chm01FileWorkCSourceFile.c"
    "Chm01FileWorkCSourceKeysFile.c"
    "Chm01FileWorkCSourceStdAfxFile.c"
    "Chm01FileWorkCSourceSupportFile.c"
    "Chm01FileWorkCSourceTableDataFile.c"
    "Chm01FileWorkCSourceTableValuesFile.c"
    "Chm01FileWorkCSourceTestExeFile.c"
    "Chm01FileWorkCSourceTestFile.c"
    "Chm01FileWorkPythonFile.c"
    "Chm01FileWorkPythonTestFile.c"
    "Chm01FileWorkCppHeaderOnlyFile.c"
    "Chm01FileWorkCppHeaderOnlyTestFile.c"
    "Chm01FileWorkRustCargoTomlFile.c"
    "Chm01FileWorkRustLibFile.c"
    "Chm01FileWorkRustTestFile.c"
    "Chm01FileWorkRustBenchFile.c"
    "Chm01FileWorkCppSourceUnityFile.c"
    "Chm01FileWorkGraphVertexPairsFile.c"
    "Chm01FileWorkGraphVertices3File.c"
    "Chm01FileWorkMakefileBenchmarkFullMkFile.c"
    "Chm01FileWorkMakefileBenchmarkIndexMkFile.c"
    "Chm01FileWorkMakefileFile.c"
    "Chm01FileWorkMakefileLibMkFile.c"
    "Chm01FileWorkMakefileMainMkFile.c"
    "Chm01FileWorkMakefileSoMkFile.c"
    "Chm01FileWorkMakefileTestMkFile.c"
    "Chm01FileWorkModuleDefFile.c"
    "Chm01FileWorkTableFile.c"
    "Chm01FileWorkTableInfoStream.c"
    "Chm01FileWorkVCProjectBenchmarkFullExeFile.c"
    "Chm01FileWorkVCProjectBenchmarkIndexExeFile.c"
    "Chm01FileWorkVCProjectDllFile.c"
    "Chm01FileWorkVCProjectTestExeFile.c"
    "Chm01FileWorkVCPropsCompiledPerfectHashFile.c"
    "Chm01FileWorkVSSolutionFile.c"
    "Chm01FileWorkCMakeListsTextFile.c"
    "Chm01FileWorkCudaSourceFile.c"
    "Chm01Index.c"
    "Chunk.c"
    "Component.c"
    "dllmain.c"
    "Downsize64.c"
    "Downsize64Sve2.c"
    "Graph.c"
    "GraphNeon.c"
    "GraphImpl1.c"
    "GraphImpl2.c"
    "GraphImpl3.c"
    "GuardedList.c"
    "Math.c"
    "PerfectHashAllocator.c"
    "PerfectHashContext.c"
    "PerfectHashContextTableCreate.c"
    "PerfectHashKeys.c"
    "PerfectHashKeysLoad.c"
    "PerfectHashKeysLoadTableSize.c"
    "PerfectHashOnline.c"
    "PerfectHashOnlineCompile.c"
    "PerfectHashOnlineCreate.c"
    "PerfectHashOnlineJit.c"
    "PerfectHashOnlineRawdog.c"
    "PilotMphf.c"
    "PerfectHashNames.c"
    "PerfectHashPath.c"
    "PerfectHashPrimes.c"
    "PerfectHashTable.c"
    "PerfectHashTableCreate.c"
    "PerfectHashTableDelete.c"
    "PerfectHashTableHash.c"
    "PerfectHashTableHash16Ex.c"
    "PerfectHashTableHashEx.c"
    "PerfectHashTableInsert.c"
    "PerfectHashTableLoad.c"
    "PerfectHashTableLookup.c"
    "PerfectHashTableMask.c"
    "PerfectHashTableNames.c"
    "PerfectHashTableTest.c"
    "PerfectHashTls.c"
    "RtlBuffers.c"
    "RtlLargePages.c"
    "PerfectHashFile.c"
    "PerfectHashDirectory.c"
    "PerfectHashErrorHandling.c"
    "PerfectHashContextBulkCreate.c"
    "Rng.c"
    "RngPhilox4x32.c"
    "Rtl.c"
    "RtlMemory.c"
    "RtlOutput.c"
    "stdafx.c"
    "VCProjectFileChunks.c"
    "ExtractArg.c"
    "PerfectHashConstants.c"
    "_pow.c"
    "_dtoa.c"
    "_strtod.c"
    "Cu.c"
    "PerfectHashCu.c"
    "SymbolLoader.c"
)

if((PERFECTHASH_IS_WINDOWS OR PERFECTHASH_IS_LINUX) AND PERFECTHASH_ARCH_X86_64)
    list(
        APPEND Source_Files
        "GraphAvx.c"
    )
endif()

if(PERFECTHASH_HAS_CUDA)
    list(
        APPEND Source_Files
        "Chm02Shared.c"
        "GraphCu.c"
    )
endif()

if(WIN32)
    list(
        APPEND Source_Files
        "Chm01.c"
        "RtlUuid.c"
        "Security.c"
        "RtlRandom.c"
        "RtlPrivilege.c"
        "PerfectHashCu.c"
        "RtlErrorHandling.c"
        "PerfectHashTableCompile.c"
        "PerfectHashContextBulkCreate.c"
    )

    if(PERFECTHASH_HAS_CUDA)
        list(
            APPEND Source_Files
            "Chm02.c"
        )
    endif()

else()
    list(
        APPEND Source_Files
        "mem.c"
        "bitmap.c"
        "thpool.c"
        "bsthreadpool.cpp"
        "unicode.c"
        "Debugger.c"
        "Chm01Compat.c"
        "PerfectHashCompat.c"
        "PerfectHashTableCompileCompat.c"
    )

    if(PERFECTHASH_HAS_CUDA)
        list(
            APPEND Source_Files
            "Chm02Compat.c"
        )
    endif()
endif()

if(PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS AND
   (PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC))
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
elseif(PERFECTHASH_HAS_RAWDOG_JIT AND PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS)
    find_package(Python3 COMPONENTS Interpreter QUIET)
endif()

set(_rawdog_has_python3 FALSE)
if(Python3_Interpreter_FOUND AND Python3_EXECUTABLE AND EXISTS "${Python3_EXECUTABLE}")
    set(_rawdog_has_python3 TRUE)
endif()

if(PERFECTHASH_HAS_RAWDOG_JIT)
    list(APPEND Source_Files "ChmOnline01RawDog.c" "ChmOnline01RawDogEmit.c")
    if(NOT PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS)
        message(
            STATUS
            "RawDog JIT preassembled template blobs disabled "
            "(PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS=OFF); using pure-C RawDog emitter."
        )
    endif()
endif()

if(PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS AND
   (PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC))
    set(PERFECTHASH_MESSAGE_BIN
        "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashErrors_English.bin"
    )
    set(PERFECTHASH_MESSAGE_TABLE_C
        "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashErrors_EnglishBin.c"
    )
    set(PERFECTHASH_MESSAGE_TABLE_H
        "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashErrors_EnglishBin.h"
    )

    add_custom_command(
        OUTPUT ${PERFECTHASH_MESSAGE_TABLE_C} ${PERFECTHASH_MESSAGE_TABLE_H}
        COMMAND "${Python3_EXECUTABLE}"
                "${PERFECTHASH_ROOT_DIR}/scripts/generate_message_table.py"
                --input "${PERFECTHASH_MESSAGE_BIN}"
                --output-c "${PERFECTHASH_MESSAGE_TABLE_C}"
                --output-h "${PERFECTHASH_MESSAGE_TABLE_H}"
        DEPENDS
            "${PERFECTHASH_MESSAGE_BIN}"
            "${PERFECTHASH_ROOT_DIR}/scripts/generate_message_table.py"
        COMMENT "Generating PerfectHash message table for Linux/macOS..."
        VERBATIM
    )

    list(APPEND Source_Files "${PERFECTHASH_MESSAGE_TABLE_C}")
    list(APPEND Private_Header_Files "${PERFECTHASH_MESSAGE_TABLE_H}")
endif()

if(PERFECTHASH_HAS_RAWDOG_JIT AND PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS AND
   PERFECTHASH_ARCH_X86_64 AND NOT PERFECTHASH_IS_WINDOWS)
        get_property(
            _rawdog_nasm_cache_type
            CACHE PERFECTHASH_NASM_EXECUTABLE
            PROPERTY TYPE
        )
        if(NOT (DEFINED PERFECTHASH_NASM_EXECUTABLE AND
                NOT PERFECTHASH_NASM_EXECUTABLE AND
                ("${PERFECTHASH_NASM_EXECUTABLE}" STREQUAL "" OR
                 _rawdog_nasm_cache_type STREQUAL "UNINITIALIZED")))
            find_program(PERFECTHASH_NASM_EXECUTABLE nasm)
        endif()
        unset(_rawdog_nasm_cache_type)
        find_program(
            PERFECTHASH_OBJCOPY_EXECUTABLE
            NAMES
                llvm-objcopy
                llvm-objcopy-21
                llvm-objcopy-20
                llvm-objcopy-19
                llvm-objcopy-18
                llvm-objcopy-17
                llvm-objcopy-16
                objcopy
        )

        set(_rawdog_missing_tools)
        if(NOT PERFECTHASH_NASM_EXECUTABLE)
            list(APPEND _rawdog_missing_tools "nasm")
        endif()
        if(NOT PERFECTHASH_OBJCOPY_EXECUTABLE)
            list(APPEND _rawdog_missing_tools "objcopy")
        endif()
        if(NOT _rawdog_has_python3)
            list(APPEND _rawdog_missing_tools "Python3")
        endif()

        if(NOT _rawdog_missing_tools)
            set(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS ON CACHE BOOL
                "RawDog JIT preassembled template blob availability" FORCE)
            if(PERFECTHASH_IS_MAC)
                set(RAWDOG_OBJCOPY_TEXT_SECTION "__TEXT,__text")
            else()
                set(RAWDOG_OBJCOPY_TEXT_SECTION ".text")
            endif()
            set(RAWDOG_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR_x64.nasm"
            )
            set(RAWDOG_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR_x64.o"
            )
            set(RAWDOG_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR_x64.bin"
            )
            set(RAWDOG_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR_x64.h"
            )
            set(RAWDOG_M1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX_x64.nasm"
            )
            set(RAWDOG_M1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX_x64.o"
            )
            set(RAWDOG_M1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX_x64.bin"
            )
            set(RAWDOG_M1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX_x64.h"
            )
            set(RAWDOG_MSR16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16_x64.nasm"
            )
            set(RAWDOG_MSR16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16_x64.o"
            )
            set(RAWDOG_MSR16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16_x64.bin"
            )
            set(RAWDOG_MSR16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16_x64.h"
            )
            set(RAWDOG_M1RX16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16_x64.nasm"
            )
            set(RAWDOG_M1RX16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16_x64.o"
            )
            set(RAWDOG_M1RX16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16_x64.bin"
            )
            set(RAWDOG_M1RX16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16_x64.h"
            )
            set(RAWDOG_M2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX_x64.nasm"
            )
            set(RAWDOG_M2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX_x64.o"
            )
            set(RAWDOG_M2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX_x64.bin"
            )
            set(RAWDOG_M2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX_x64.h"
            )
            set(RAWDOG_M2RX16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16_x64.nasm"
            )
            set(RAWDOG_M2RX16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16_x64.o"
            )
            set(RAWDOG_M2RX16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16_x64.bin"
            )
            set(RAWDOG_M2RX16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16_x64.h"
            )
            set(RAWDOG_M2_AVX2_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v1_x64.nasm"
            )
            set(RAWDOG_M2_AVX2_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v1_x64.o"
            )
            set(RAWDOG_M2_AVX2_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v1_x64.bin"
            )
            set(RAWDOG_M2_AVX2_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx2_v1_x64.h"
            )
            set(RAWDOG_M2RX16_AVX2_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v1_x64.nasm"
            )
            set(RAWDOG_M2RX16_AVX2_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v1_x64.o"
            )
            set(RAWDOG_M2RX16_AVX2_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v1_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX2_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx2_v1_x64.h"
            )
            set(RAWDOG_M2_AVX2_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v2_x64.nasm"
            )
            set(RAWDOG_M2_AVX2_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v2_x64.o"
            )
            set(RAWDOG_M2_AVX2_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v2_x64.bin"
            )
            set(RAWDOG_M2_AVX2_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx2_v2_x64.h"
            )
            set(RAWDOG_M2_AVX2_V3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v3_x64.nasm"
            )
            set(RAWDOG_M2_AVX2_V3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v3_x64.o"
            )
            set(RAWDOG_M2_AVX2_V3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v3_x64.bin"
            )
            set(RAWDOG_M2_AVX2_V3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx2_v3_x64.h"
            )
            set(RAWDOG_M2RX16_AVX2_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v2_x64.nasm"
            )
            set(RAWDOG_M2RX16_AVX2_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v2_x64.o"
            )
            set(RAWDOG_M2RX16_AVX2_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v2_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX2_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx2_v2_x64.h"
            )
            set(RAWDOG_M2RX16_AVX2_V3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v3_x64.nasm"
            )
            set(RAWDOG_M2RX16_AVX2_V3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v3_x64.o"
            )
            set(RAWDOG_M2RX16_AVX2_V3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v3_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX2_V3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx2_v3_x64.h"
            )
            set(RAWDOG_M2_AVX512_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v1_x64.nasm"
            )
            set(RAWDOG_M2_AVX512_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v1_x64.o"
            )
            set(RAWDOG_M2_AVX512_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v1_x64.bin"
            )
            set(RAWDOG_M2_AVX512_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx512_v1_x64.h"
            )
            set(RAWDOG_M2_AVX512_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v2_x64.nasm"
            )
            set(RAWDOG_M2_AVX512_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v2_x64.o"
            )
            set(RAWDOG_M2_AVX512_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v2_x64.bin"
            )
            set(RAWDOG_M2_AVX512_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx512_v2_x64.h"
            )
            set(RAWDOG_M2RX16_AVX512_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v1_x64.nasm"
            )
            set(RAWDOG_M2RX16_AVX512_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v1_x64.o"
            )
            set(RAWDOG_M2RX16_AVX512_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v1_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX512_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx512_v1_x64.h"
            )
            set(RAWDOG_M2RX16_AVX512_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v2_x64.nasm"
            )
            set(RAWDOG_M2RX16_AVX512_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v2_x64.o"
            )
            set(RAWDOG_M2RX16_AVX512_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v2_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX512_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx512_v2_x64.h"
            )

            set(RAWDOG_M3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX_x64.nasm"
            )
            set(RAWDOG_M3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX_x64.o"
            )
            set(RAWDOG_M3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX_x64.bin"
            )
            set(RAWDOG_M3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX_x64.h"
            )
            set(RAWDOG_M3RX16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16_x64.nasm"
            )
            set(RAWDOG_M3RX16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16_x64.o"
            )
            set(RAWDOG_M3RX16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16_x64.bin"
            )
            set(RAWDOG_M3RX16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16_x64.h"
            )
            set(RAWDOG_M3_AVX2_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v1_x64.nasm"
            )
            set(RAWDOG_M3_AVX2_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v1_x64.o"
            )
            set(RAWDOG_M3_AVX2_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v1_x64.bin"
            )
            set(RAWDOG_M3_AVX2_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx2_v1_x64.h"
            )
            set(RAWDOG_M3RX16_AVX2_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v1_x64.nasm"
            )
            set(RAWDOG_M3RX16_AVX2_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v1_x64.o"
            )
            set(RAWDOG_M3RX16_AVX2_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v1_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX2_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx2_v1_x64.h"
            )
            set(RAWDOG_M3_AVX2_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v2_x64.nasm"
            )
            set(RAWDOG_M3_AVX2_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v2_x64.o"
            )
            set(RAWDOG_M3_AVX2_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v2_x64.bin"
            )
            set(RAWDOG_M3_AVX2_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx2_v2_x64.h"
            )
            set(RAWDOG_M3_AVX2_V3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v3_x64.nasm"
            )
            set(RAWDOG_M3_AVX2_V3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v3_x64.o"
            )
            set(RAWDOG_M3_AVX2_V3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v3_x64.bin"
            )
            set(RAWDOG_M3_AVX2_V3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx2_v3_x64.h"
            )
            set(RAWDOG_M3RX16_AVX2_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v2_x64.nasm"
            )
            set(RAWDOG_M3RX16_AVX2_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v2_x64.o"
            )
            set(RAWDOG_M3RX16_AVX2_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v2_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX2_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx2_v2_x64.h"
            )
            set(RAWDOG_M3RX16_AVX2_V3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v3_x64.nasm"
            )
            set(RAWDOG_M3RX16_AVX2_V3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v3_x64.o"
            )
            set(RAWDOG_M3RX16_AVX2_V3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v3_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX2_V3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx2_v3_x64.h"
            )
            set(RAWDOG_M3_AVX512_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v1_x64.nasm"
            )
            set(RAWDOG_M3_AVX512_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v1_x64.o"
            )
            set(RAWDOG_M3_AVX512_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v1_x64.bin"
            )
            set(RAWDOG_M3_AVX512_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx512_v1_x64.h"
            )
            set(RAWDOG_M3_AVX512_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v2_x64.nasm"
            )
            set(RAWDOG_M3_AVX512_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v2_x64.o"
            )
            set(RAWDOG_M3_AVX512_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v2_x64.bin"
            )
            set(RAWDOG_M3_AVX512_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx512_v2_x64.h"
            )
            set(RAWDOG_M3RX16_AVX512_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v1_x64.nasm"
            )
            set(RAWDOG_M3RX16_AVX512_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v1_x64.o"
            )
            set(RAWDOG_M3RX16_AVX512_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v1_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX512_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx512_v1_x64.h"
            )
            set(RAWDOG_M3RX16_AVX512_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v2_x64.nasm"
            )
            set(RAWDOG_M3RX16_AVX512_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v2_x64.o"
            )
            set(RAWDOG_M3RX16_AVX512_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v2_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX512_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx512_v2_x64.h"
            )


            set(RAWDOG_M4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate4RX_x64.nasm"
            )
            set(RAWDOG_M4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate4RX_x64.o"
            )
            set(RAWDOG_M4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate4RX_x64.bin"
            )
            set(RAWDOG_M4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate4RX_x64.h"
            )
            set(RAWDOG_M4RX16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate4RX16_x64.nasm"
            )
            set(RAWDOG_M4RX16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate4RX16_x64.o"
            )
            set(RAWDOG_M4RX16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate4RX16_x64.bin"
            )
            set(RAWDOG_M4RX16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate4RX16_x64.h"
            )

            set(RAWDOG_EXTRA_BLOBS
                PerfectHashJitIndexMultiplyShiftRIndex32x4_x64
                PerfectHashJitIndexMultiplyShiftRIndex32x4Avx2_x64
                PerfectHashJitIndexMultiplyShiftRIndex32x8_x64
                PerfectHashJitIndexMultiplyShiftRIndex32x16_x64
                PerfectHashJitIndexMultiplyShiftRIndex32x16Avx512_x64
                PerfectHashJitIndexMultiplyShiftR16Index32x4_x64
                PerfectHashJitIndexMultiplyShiftR16Index32x4Avx2_x64
                PerfectHashJitIndexMultiplyShiftR16Index32x8_x64
                PerfectHashJitIndexMultiplyShiftR16Index32x16_x64
                PerfectHashJitIndexMultiplyShiftR16Index32x16Avx512_x64
                PerfectHashJitIndexMultiplyShiftRX_x64
                PerfectHashJitIndexMultiplyShiftRX16_x64
                PerfectHashJitIndexMultiplyShiftRXIndex32x4_x64
                PerfectHashJitIndexMultiplyShiftRX16Index32x4_x64
                PerfectHashJitIndexMultiplyShiftRXIndex32x4Avx2_x64
                PerfectHashJitIndexMultiplyShiftRX16Index32x4Avx2_x64
                PerfectHashJitIndexMultiplyShiftRXIndex32x8_x64
                PerfectHashJitIndexMultiplyShiftRX16Index32x8_x64
                PerfectHashJitIndexMultiplyShiftRXIndex32x16_x64
                PerfectHashJitIndexMultiplyShiftRX16Index32x16_x64
                PerfectHashJitIndexMulshrolate1RXIndex32x4_x64
                PerfectHashJitIndexMulshrolate1RX16Index32x4_x64
                PerfectHashJitIndexMulshrolate1RXIndex32x4Avx2_x64
                PerfectHashJitIndexMulshrolate1RX16Index32x4Avx2_x64
                PerfectHashJitIndexMulshrolate2RXIndex32x4_x64
                PerfectHashJitIndexMulshrolate2RX16Index32x4_x64
                PerfectHashJitIndexMulshrolate2RXIndex32x4Avx2_x64
                PerfectHashJitIndexMulshrolate2RX16Index32x4Avx2_x64
                PerfectHashJitIndexMulshrolate2RXIndex32x8_x64
                PerfectHashJitIndexMulshrolate2RX16Index32x8_x64
                PerfectHashJitIndexMulshrolate2RXIndex32x16_x64
                PerfectHashJitIndexMulshrolate2RX16Index32x16_x64
                PerfectHashJitIndexMulshrolate3RXIndex32x8_x64
                PerfectHashJitIndexMulshrolate3RX16Index32x8_x64
                PerfectHashJitIndexMulshrolate3RXIndex32x16_x64
                PerfectHashJitIndexMulshrolate3RX16Index32x16_x64
                PerfectHashJitIndexMulshrolate4RXIndex32x4_x64
                PerfectHashJitIndexMulshrolate4RX16Index32x4_x64
                PerfectHashJitIndexMulshrolate4RXIndex32x8_x64
                PerfectHashJitIndexMulshrolate4RX16Index32x8_x64
                PerfectHashJitIndexMulshrolate4RXIndex32x16_x64
                PerfectHashJitIndexMulshrolate4RX16Index32x16_x64
                PerfectHashJitIndexMulshrolate1RXIndex32x8_x64
                PerfectHashJitIndexMulshrolate1RX16Index32x8_x64
                PerfectHashJitIndexMulshrolate1RXIndex32x16_x64
                PerfectHashJitIndexMulshrolate1RX16Index32x16_x64
            )
            set(RAWDOG_EXTRA_HDRS "")
            foreach(RAWDOG_EXTRA_BLOB ${RAWDOG_EXTRA_BLOBS})
                set(RAWDOG_EXTRA_ASM
                    "${CMAKE_CURRENT_SOURCE_DIR}/${RAWDOG_EXTRA_BLOB}.nasm"
                )
                set(RAWDOG_EXTRA_DEFINES)
                if(RAWDOG_EXTRA_BLOB STREQUAL "PerfectHashJitIndexMulshrolate4RX16Index32x4_x64")
                    set(RAWDOG_EXTRA_ASM
                        "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate4RXIndex32x4_x64.nasm"
                    )
                    set(RAWDOG_EXTRA_DEFINES -DASSIGNED16)
                endif()
                set(RAWDOG_EXTRA_OBJ
                    "${CMAKE_CURRENT_BINARY_DIR}/${RAWDOG_EXTRA_BLOB}.o"
                )
                set(RAWDOG_EXTRA_BIN
                    "${CMAKE_CURRENT_BINARY_DIR}/${RAWDOG_EXTRA_BLOB}.bin"
                )
                string(REPLACE "PerfectHashJitIndex" "PerfectHashJitRawDog"
                    RAWDOG_EXTRA_HDR_BASE
                    "${RAWDOG_EXTRA_BLOB}"
                )
                set(RAWDOG_EXTRA_HDR
                    "${CMAKE_CURRENT_BINARY_DIR}/${RAWDOG_EXTRA_HDR_BASE}.h"
                )
                add_custom_command(
                    OUTPUT "${RAWDOG_EXTRA_HDR}"
                    COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                            -f elf64
                            ${RAWDOG_EXTRA_DEFINES}
                            -o "${RAWDOG_EXTRA_OBJ}"
                            "${RAWDOG_EXTRA_ASM}"
                    COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                            --dump-section=.text=${RAWDOG_EXTRA_BIN}
                            "${RAWDOG_EXTRA_OBJ}"
                    COMMAND "${Python3_EXECUTABLE}"
                            "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                            --input "${RAWDOG_EXTRA_BIN}"
                            --output "${RAWDOG_EXTRA_HDR}"
                            --symbol "${RAWDOG_EXTRA_HDR_BASE}"
                    DEPENDS
                        "${RAWDOG_EXTRA_ASM}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                    COMMENT "Generating RawDog JIT blob for ${RAWDOG_EXTRA_HDR_BASE}..."
                    VERBATIM
                )
                list(APPEND RAWDOG_EXTRA_HDRS "${RAWDOG_EXTRA_HDR}")
            endforeach()

            add_custom_command(
                OUTPUT ${RAWDOG_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_OBJ}"
                        "${RAWDOG_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_BIN}
                        "${RAWDOG_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_BIN}"
                        --output "${RAWDOG_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR_x64
                DEPENDS
                    "${RAWDOG_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M1_OBJ}"
                        "${RAWDOG_M1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M1_BIN}
                        "${RAWDOG_M1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1_BIN}"
                        --output "${RAWDOG_M1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX_x64
                DEPENDS
                    "${RAWDOG_M1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR16_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_MSR16_OBJ}"
                        "${RAWDOG_MSR16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_MSR16_BIN}
                        "${RAWDOG_MSR16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR16_BIN}"
                        --output "${RAWDOG_MSR16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16_x64
                DEPENDS
                    "${RAWDOG_MSR16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M1RX16_OBJ}"
                        "${RAWDOG_M1RX16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M1RX16_BIN}
                        "${RAWDOG_M1RX16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_BIN}"
                        --output "${RAWDOG_M1RX16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16_x64
                DEPENDS
                    "${RAWDOG_M1RX16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2_OBJ}"
                        "${RAWDOG_M2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2_BIN}
                        "${RAWDOG_M2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_BIN}"
                        --output "${RAWDOG_M2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX_x64
                DEPENDS
                    "${RAWDOG_M2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2RX16_OBJ}"
                        "${RAWDOG_M2RX16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2RX16_BIN}
                        "${RAWDOG_M2RX16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_BIN}"
                        --output "${RAWDOG_M2RX16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16_x64
                DEPENDS
                    "${RAWDOG_M2RX16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX2_V1_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2_AVX2_V1_OBJ}"
                        "${RAWDOG_M2_AVX2_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2_AVX2_V1_BIN}
                        "${RAWDOG_M2_AVX2_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX2_V1_BIN}"
                        --output "${RAWDOG_M2_AVX2_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx2_v1_x64
                DEPENDS
                    "${RAWDOG_M2_AVX2_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX2 v1..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX2_V2_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2_AVX2_V2_OBJ}"
                        "${RAWDOG_M2_AVX2_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2_AVX2_V2_BIN}
                        "${RAWDOG_M2_AVX2_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX2_V2_BIN}"
                        --output "${RAWDOG_M2_AVX2_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx2_v2_x64
                DEPENDS
                    "${RAWDOG_M2_AVX2_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX2 v2..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX2_V3_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2_AVX2_V3_OBJ}"
                        "${RAWDOG_M2_AVX2_V3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2_AVX2_V3_BIN}
                        "${RAWDOG_M2_AVX2_V3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX2_V3_BIN}"
                        --output "${RAWDOG_M2_AVX2_V3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx2_v3_x64
                DEPENDS
                    "${RAWDOG_M2_AVX2_V3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX2 v3..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX2_V1_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2RX16_AVX2_V1_OBJ}"
                        "${RAWDOG_M2RX16_AVX2_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2RX16_AVX2_V1_BIN}
                        "${RAWDOG_M2RX16_AVX2_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX2_V1_BIN}"
                        --output "${RAWDOG_M2RX16_AVX2_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx2_v1_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX2_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX2 v1..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX2_V2_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2RX16_AVX2_V2_OBJ}"
                        "${RAWDOG_M2RX16_AVX2_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2RX16_AVX2_V2_BIN}
                        "${RAWDOG_M2RX16_AVX2_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX2_V2_BIN}"
                        --output "${RAWDOG_M2RX16_AVX2_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx2_v2_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX2_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX2 v2..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX2_V3_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2RX16_AVX2_V3_OBJ}"
                        "${RAWDOG_M2RX16_AVX2_V3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2RX16_AVX2_V3_BIN}
                        "${RAWDOG_M2RX16_AVX2_V3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX2_V3_BIN}"
                        --output "${RAWDOG_M2RX16_AVX2_V3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx2_v3_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX2_V3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX2 v3..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX512_V1_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2_AVX512_V1_OBJ}"
                        "${RAWDOG_M2_AVX512_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2_AVX512_V1_BIN}
                        "${RAWDOG_M2_AVX512_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX512_V1_BIN}"
                        --output "${RAWDOG_M2_AVX512_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx512_v1_x64
                DEPENDS
                    "${RAWDOG_M2_AVX512_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX-512 v1..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX512_V2_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2_AVX512_V2_OBJ}"
                        "${RAWDOG_M2_AVX512_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2_AVX512_V2_BIN}
                        "${RAWDOG_M2_AVX512_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX512_V2_BIN}"
                        --output "${RAWDOG_M2_AVX512_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx512_v2_x64
                DEPENDS
                    "${RAWDOG_M2_AVX512_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX-512 v2..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX512_V1_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2RX16_AVX512_V1_OBJ}"
                        "${RAWDOG_M2RX16_AVX512_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2RX16_AVX512_V1_BIN}
                        "${RAWDOG_M2RX16_AVX512_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX512_V1_BIN}"
                        --output "${RAWDOG_M2RX16_AVX512_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx512_v1_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX512_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX-512 v1..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX512_V2_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M2RX16_AVX512_V2_OBJ}"
                        "${RAWDOG_M2RX16_AVX512_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M2RX16_AVX512_V2_BIN}
                        "${RAWDOG_M2RX16_AVX512_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX512_V2_BIN}"
                        --output "${RAWDOG_M2RX16_AVX512_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx512_v2_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX512_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX-512 v2..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3_OBJ}"
                        "${RAWDOG_M3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3_BIN}
                        "${RAWDOG_M3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_BIN}"
                        --output "${RAWDOG_M3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX_x64
                DEPENDS
                    "${RAWDOG_M3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3RX16_OBJ}"
                        "${RAWDOG_M3RX16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3RX16_BIN}
                        "${RAWDOG_M3RX16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_BIN}"
                        --output "${RAWDOG_M3RX16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16_x64
                DEPENDS
                    "${RAWDOG_M3RX16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX2_V1_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3_AVX2_V1_OBJ}"
                        "${RAWDOG_M3_AVX2_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3_AVX2_V1_BIN}
                        "${RAWDOG_M3_AVX2_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX2_V1_BIN}"
                        --output "${RAWDOG_M3_AVX2_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx2_v1_x64
                DEPENDS
                    "${RAWDOG_M3_AVX2_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX2 v1..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX2_V2_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3_AVX2_V2_OBJ}"
                        "${RAWDOG_M3_AVX2_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3_AVX2_V2_BIN}
                        "${RAWDOG_M3_AVX2_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX2_V2_BIN}"
                        --output "${RAWDOG_M3_AVX2_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx2_v2_x64
                DEPENDS
                    "${RAWDOG_M3_AVX2_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX2 v2..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX2_V3_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3_AVX2_V3_OBJ}"
                        "${RAWDOG_M3_AVX2_V3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3_AVX2_V3_BIN}
                        "${RAWDOG_M3_AVX2_V3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX2_V3_BIN}"
                        --output "${RAWDOG_M3_AVX2_V3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx2_v3_x64
                DEPENDS
                    "${RAWDOG_M3_AVX2_V3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX2 v3..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX2_V1_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3RX16_AVX2_V1_OBJ}"
                        "${RAWDOG_M3RX16_AVX2_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3RX16_AVX2_V1_BIN}
                        "${RAWDOG_M3RX16_AVX2_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX2_V1_BIN}"
                        --output "${RAWDOG_M3RX16_AVX2_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx2_v1_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX2_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX2 v1..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX2_V2_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3RX16_AVX2_V2_OBJ}"
                        "${RAWDOG_M3RX16_AVX2_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3RX16_AVX2_V2_BIN}
                        "${RAWDOG_M3RX16_AVX2_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX2_V2_BIN}"
                        --output "${RAWDOG_M3RX16_AVX2_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx2_v2_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX2_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX2 v2..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX2_V3_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3RX16_AVX2_V3_OBJ}"
                        "${RAWDOG_M3RX16_AVX2_V3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3RX16_AVX2_V3_BIN}
                        "${RAWDOG_M3RX16_AVX2_V3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX2_V3_BIN}"
                        --output "${RAWDOG_M3RX16_AVX2_V3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx2_v3_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX2_V3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX2 v3..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX512_V1_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3_AVX512_V1_OBJ}"
                        "${RAWDOG_M3_AVX512_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3_AVX512_V1_BIN}
                        "${RAWDOG_M3_AVX512_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX512_V1_BIN}"
                        --output "${RAWDOG_M3_AVX512_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx512_v1_x64
                DEPENDS
                    "${RAWDOG_M3_AVX512_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX-512 v1..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX512_V2_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3_AVX512_V2_OBJ}"
                        "${RAWDOG_M3_AVX512_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3_AVX512_V2_BIN}
                        "${RAWDOG_M3_AVX512_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX512_V2_BIN}"
                        --output "${RAWDOG_M3_AVX512_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx512_v2_x64
                DEPENDS
                    "${RAWDOG_M3_AVX512_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX-512 v2..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX512_V1_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3RX16_AVX512_V1_OBJ}"
                        "${RAWDOG_M3RX16_AVX512_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3RX16_AVX512_V1_BIN}
                        "${RAWDOG_M3RX16_AVX512_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX512_V1_BIN}"
                        --output "${RAWDOG_M3RX16_AVX512_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx512_v1_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX512_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX-512 v1..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX512_V2_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M3RX16_AVX512_V2_OBJ}"
                        "${RAWDOG_M3RX16_AVX512_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M3RX16_AVX512_V2_BIN}
                        "${RAWDOG_M3RX16_AVX512_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX512_V2_BIN}"
                        --output "${RAWDOG_M3RX16_AVX512_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx512_v2_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX512_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX-512 v2..."
                VERBATIM
            )


            add_custom_command(
                OUTPUT ${RAWDOG_M4_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M4_OBJ}"
                        "${RAWDOG_M4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M4_BIN}
                        "${RAWDOG_M4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M4_BIN}"
                        --output "${RAWDOG_M4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate4RX_x64
                DEPENDS
                    "${RAWDOG_M4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate4RX..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M4RX16_HDR}
                COMMAND ${PERFECTHASH_NASM_EXECUTABLE}
                        -f elf64
                        -o "${RAWDOG_M4RX16_OBJ}"
                        "${RAWDOG_M4RX16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text=${RAWDOG_M4RX16_BIN}
                        "${RAWDOG_M4RX16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M4RX16_BIN}"
                        --output "${RAWDOG_M4RX16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate4RX16_x64
                DEPENDS
                    "${RAWDOG_M4RX16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate4RX16..."
                VERBATIM
            )

            list(APPEND Private_Header_Files
                 ${RAWDOG_EXTRA_HDRS}
                 "${RAWDOG_HDR}"
                 "${RAWDOG_M1_HDR}"
                 "${RAWDOG_MSR16_HDR}"
                 "${RAWDOG_M1RX16_HDR}"
                 "${RAWDOG_M2_HDR}"
                 "${RAWDOG_M2RX16_HDR}"
                 "${RAWDOG_M2_AVX2_V1_HDR}"
                 "${RAWDOG_M2RX16_AVX2_V1_HDR}"
                 "${RAWDOG_M2_AVX2_V2_HDR}"
                 "${RAWDOG_M2RX16_AVX2_V2_HDR}"
                 "${RAWDOG_M2_AVX2_V3_HDR}"
                 "${RAWDOG_M2RX16_AVX2_V3_HDR}"
                 "${RAWDOG_M2_AVX512_V1_HDR}"
                 "${RAWDOG_M2_AVX512_V2_HDR}"
                 "${RAWDOG_M2RX16_AVX512_V1_HDR}"
                 "${RAWDOG_M2RX16_AVX512_V2_HDR}"
                 "${RAWDOG_M3_HDR}"
                 "${RAWDOG_M3RX16_HDR}"
                 "${RAWDOG_M4_HDR}"
                 "${RAWDOG_M4RX16_HDR}"
                 "${RAWDOG_M3_AVX2_V1_HDR}"
                 "${RAWDOG_M3RX16_AVX2_V1_HDR}"
                 "${RAWDOG_M3_AVX2_V2_HDR}"
                 "${RAWDOG_M3RX16_AVX2_V2_HDR}"
                 "${RAWDOG_M3_AVX2_V3_HDR}"
                 "${RAWDOG_M3RX16_AVX2_V3_HDR}"
                 "${RAWDOG_M3_AVX512_V1_HDR}"
                 "${RAWDOG_M3_AVX512_V2_HDR}"
                 "${RAWDOG_M3RX16_AVX512_V1_HDR}"
                 "${RAWDOG_M3RX16_AVX512_V2_HDR}")
        else()
            string(JOIN "/" _rawdog_missing_tools_str ${_rawdog_missing_tools})
            message(
                STATUS
                "RawDog JIT preassembled template blobs disabled "
                "(missing ${_rawdog_missing_tools_str}); using pure-C RawDog emitter."
            )
            set(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS OFF CACHE BOOL
                "RawDog JIT preassembled template blob availability" FORCE)
            unset(_rawdog_missing_tools_str)
        endif()
        unset(_rawdog_missing_tools)
endif()

if(PERFECTHASH_HAS_RAWDOG_JIT AND PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS AND
   PERFECTHASH_IS_WINDOWS)
    if(PERFECTHASH_ARCH_X86_64)
        find_program(PERFECTHASH_ML64_EXECUTABLE ml64)
        find_program(
            PERFECTHASH_OBJCOPY_EXECUTABLE
            NAMES
                llvm-objcopy
                llvm-objcopy-21
                llvm-objcopy-20
                llvm-objcopy-19
                llvm-objcopy-18
                llvm-objcopy-17
                llvm-objcopy-16
        )

        set(_rawdog_missing_tools)
        if(NOT PERFECTHASH_ML64_EXECUTABLE)
            list(APPEND _rawdog_missing_tools "ml64")
        endif()
        if(NOT PERFECTHASH_OBJCOPY_EXECUTABLE)
            list(APPEND _rawdog_missing_tools "llvm-objcopy")
        endif()
        if(NOT _rawdog_has_python3)
            list(APPEND _rawdog_missing_tools "Python3")
        endif()

        if(NOT _rawdog_missing_tools)
            set(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS ON CACHE BOOL
                "RawDog JIT preassembled template blob availability" FORCE)

            set(RAWDOG_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR_x64.asm"
            )
            set(RAWDOG_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR_x64.obj"
            )
            set(RAWDOG_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR_x64.bin"
            )
            set(RAWDOG_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR_x64.h"
            )
            set(RAWDOG_MSR16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16_x64.asm"
            )
            set(RAWDOG_MSR16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16_x64.obj"
            )
            set(RAWDOG_MSR16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16_x64.bin"
            )
            set(RAWDOG_MSR16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16_x64.h"
            )
            set(RAWDOG_MSR_INDEX32X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x4_x64.asm"
            )
            set(RAWDOG_MSR_INDEX32X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x4_x64.obj"
            )
            set(RAWDOG_MSR_INDEX32X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x4_x64.bin"
            )
            set(RAWDOG_MSR_INDEX32X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRIndex32x4_x64.h"
            )
            set(RAWDOG_MSR16_INDEX32X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x4_x64.asm"
            )
            set(RAWDOG_MSR16_INDEX32X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x4_x64.obj"
            )
            set(RAWDOG_MSR16_INDEX32X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x4_x64.bin"
            )
            set(RAWDOG_MSR16_INDEX32X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16Index32x4_x64.h"
            )
            set(RAWDOG_MSR_INDEX32X4_AVX2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x4Avx2_x64.asm"
            )
            set(RAWDOG_MSR_INDEX32X4_AVX2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x4Avx2_x64.obj"
            )
            set(RAWDOG_MSR_INDEX32X4_AVX2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x4Avx2_x64.bin"
            )
            set(RAWDOG_MSR_INDEX32X4_AVX2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRIndex32x4Avx2_x64.h"
            )
            set(RAWDOG_MSR16_INDEX32X4_AVX2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x4Avx2_x64.asm"
            )
            set(RAWDOG_MSR16_INDEX32X4_AVX2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x4Avx2_x64.obj"
            )
            set(RAWDOG_MSR16_INDEX32X4_AVX2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x4Avx2_x64.bin"
            )
            set(RAWDOG_MSR16_INDEX32X4_AVX2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16Index32x4Avx2_x64.h"
            )
            set(RAWDOG_MSR_INDEX32X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x8_x64.asm"
            )
            set(RAWDOG_MSR_INDEX32X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x8_x64.obj"
            )
            set(RAWDOG_MSR_INDEX32X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x8_x64.bin"
            )
            set(RAWDOG_MSR_INDEX32X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRIndex32x8_x64.h"
            )
            set(RAWDOG_MSR16_INDEX32X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x8_x64.asm"
            )
            set(RAWDOG_MSR16_INDEX32X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x8_x64.obj"
            )
            set(RAWDOG_MSR16_INDEX32X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x8_x64.bin"
            )
            set(RAWDOG_MSR16_INDEX32X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16Index32x8_x64.h"
            )
            set(RAWDOG_MSR_INDEX32X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x16_x64.asm"
            )
            set(RAWDOG_MSR_INDEX32X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x16_x64.obj"
            )
            set(RAWDOG_MSR_INDEX32X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x16_x64.bin"
            )
            set(RAWDOG_MSR_INDEX32X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRIndex32x16_x64.h"
            )
            set(RAWDOG_MSR16_INDEX32X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x16_x64.asm"
            )
            set(RAWDOG_MSR16_INDEX32X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x16_x64.obj"
            )
            set(RAWDOG_MSR16_INDEX32X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x16_x64.bin"
            )
            set(RAWDOG_MSR16_INDEX32X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16Index32x16_x64.h"
            )
            set(RAWDOG_MSRX_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX_x64.asm"
            )
            set(RAWDOG_MSRX_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX_x64.obj"
            )
            set(RAWDOG_MSRX_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX_x64.bin"
            )
            set(RAWDOG_MSRX_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX_x64.h"
            )
            set(RAWDOG_MSRX16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX16_x64.asm"
            )
            set(RAWDOG_MSRX16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16_x64.obj"
            )
            set(RAWDOG_MSRX16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16_x64.bin"
            )
            set(RAWDOG_MSRX16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX16_x64.h"
            )
            set(RAWDOG_MSRX_INDEX32X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x4_x64.asm"
            )
            set(RAWDOG_MSRX_INDEX32X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x4_x64.obj"
            )
            set(RAWDOG_MSRX_INDEX32X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x4_x64.bin"
            )
            set(RAWDOG_MSRX_INDEX32X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRXIndex32x4_x64.h"
            )
            set(RAWDOG_MSRX16_INDEX32X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x4_x64.asm"
            )
            set(RAWDOG_MSRX16_INDEX32X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x4_x64.obj"
            )
            set(RAWDOG_MSRX16_INDEX32X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x4_x64.bin"
            )
            set(RAWDOG_MSRX16_INDEX32X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX16Index32x4_x64.h"
            )
            set(RAWDOG_MSRX_INDEX32X4_AVX2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x4Avx2_x64.asm"
            )
            set(RAWDOG_MSRX_INDEX32X4_AVX2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x4Avx2_x64.obj"
            )
            set(RAWDOG_MSRX_INDEX32X4_AVX2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x4Avx2_x64.bin"
            )
            set(RAWDOG_MSRX_INDEX32X4_AVX2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRXIndex32x4Avx2_x64.h"
            )
            set(RAWDOG_MSRX16_INDEX32X4_AVX2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x4Avx2_x64.asm"
            )
            set(RAWDOG_MSRX16_INDEX32X4_AVX2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x4Avx2_x64.obj"
            )
            set(RAWDOG_MSRX16_INDEX32X4_AVX2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x4Avx2_x64.bin"
            )
            set(RAWDOG_MSRX16_INDEX32X4_AVX2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX16Index32x4Avx2_x64.h"
            )
            set(RAWDOG_MSRX_INDEX32X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x8_x64.asm"
            )
            set(RAWDOG_MSRX_INDEX32X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x8_x64.obj"
            )
            set(RAWDOG_MSRX_INDEX32X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x8_x64.bin"
            )
            set(RAWDOG_MSRX_INDEX32X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRXIndex32x8_x64.h"
            )
            set(RAWDOG_MSRX16_INDEX32X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x8_x64.asm"
            )
            set(RAWDOG_MSRX16_INDEX32X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x8_x64.obj"
            )
            set(RAWDOG_MSRX16_INDEX32X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x8_x64.bin"
            )
            set(RAWDOG_MSRX16_INDEX32X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX16Index32x8_x64.h"
            )
            set(RAWDOG_MSRX_INDEX32X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x16_x64.asm"
            )
            set(RAWDOG_MSRX_INDEX32X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x16_x64.obj"
            )
            set(RAWDOG_MSRX_INDEX32X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x16_x64.bin"
            )
            set(RAWDOG_MSRX_INDEX32X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRXIndex32x16_x64.h"
            )
            set(RAWDOG_MSRX16_INDEX32X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x16_x64.asm"
            )
            set(RAWDOG_MSRX16_INDEX32X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x16_x64.obj"
            )
            set(RAWDOG_MSRX16_INDEX32X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x16_x64.bin"
            )
            set(RAWDOG_MSRX16_INDEX32X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX16Index32x16_x64.h"
            )
            set(RAWDOG_M1RX_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX_x64.asm"
            )
            set(RAWDOG_M1RX_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX_x64.obj"
            )
            set(RAWDOG_M1RX_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX_x64.bin"
            )
            set(RAWDOG_M1RX_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX_x64.h"
            )
            set(RAWDOG_M1RX16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16_x64.asm"
            )
            set(RAWDOG_M1RX16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16_x64.obj"
            )
            set(RAWDOG_M1RX16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16_x64.bin"
            )
            set(RAWDOG_M1RX16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16_x64.h"
            )
            set(RAWDOG_M1RX_INDEX32X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x4_x64.asm"
            )
            set(RAWDOG_M1RX_INDEX32X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x4_x64.obj"
            )
            set(RAWDOG_M1RX_INDEX32X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x4_x64.bin"
            )
            set(RAWDOG_M1RX_INDEX32X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RXIndex32x4_x64.h"
            )
            set(RAWDOG_M1RX16_INDEX32X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x4_x64.asm"
            )
            set(RAWDOG_M1RX16_INDEX32X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x4_x64.obj"
            )
            set(RAWDOG_M1RX16_INDEX32X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x4_x64.bin"
            )
            set(RAWDOG_M1RX16_INDEX32X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16Index32x4_x64.h"
            )
            set(RAWDOG_M1RX_INDEX32X4_AVX2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x4Avx2_x64.asm"
            )
            set(RAWDOG_M1RX_INDEX32X4_AVX2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x4Avx2_x64.obj"
            )
            set(RAWDOG_M1RX_INDEX32X4_AVX2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x4Avx2_x64.bin"
            )
            set(RAWDOG_M1RX_INDEX32X4_AVX2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RXIndex32x4Avx2_x64.h"
            )
            set(RAWDOG_M1RX16_INDEX32X4_AVX2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x4Avx2_x64.asm"
            )
            set(RAWDOG_M1RX16_INDEX32X4_AVX2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x4Avx2_x64.obj"
            )
            set(RAWDOG_M1RX16_INDEX32X4_AVX2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x4Avx2_x64.bin"
            )
            set(RAWDOG_M1RX16_INDEX32X4_AVX2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16Index32x4Avx2_x64.h"
            )
            set(RAWDOG_M2RX_INDEX32X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x4_x64.asm"
            )
            set(RAWDOG_M2RX_INDEX32X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x4_x64.obj"
            )
            set(RAWDOG_M2RX_INDEX32X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x4_x64.bin"
            )
            set(RAWDOG_M2RX_INDEX32X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXIndex32x4_x64.h"
            )
            set(RAWDOG_M2RX16_INDEX32X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x4_x64.asm"
            )
            set(RAWDOG_M2RX16_INDEX32X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x4_x64.obj"
            )
            set(RAWDOG_M2RX16_INDEX32X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x4_x64.bin"
            )
            set(RAWDOG_M2RX16_INDEX32X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Index32x4_x64.h"
            )
            set(RAWDOG_M2RX_INDEX32X4_AVX2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x4Avx2_x64.asm"
            )
            set(RAWDOG_M2RX_INDEX32X4_AVX2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x4Avx2_x64.obj"
            )
            set(RAWDOG_M2RX_INDEX32X4_AVX2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x4Avx2_x64.bin"
            )
            set(RAWDOG_M2RX_INDEX32X4_AVX2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXIndex32x4Avx2_x64.h"
            )
            set(RAWDOG_M2RX16_INDEX32X4_AVX2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x4Avx2_x64.asm"
            )
            set(RAWDOG_M2RX16_INDEX32X4_AVX2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x4Avx2_x64.obj"
            )
            set(RAWDOG_M2RX16_INDEX32X4_AVX2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x4Avx2_x64.bin"
            )
            set(RAWDOG_M2RX16_INDEX32X4_AVX2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Index32x4Avx2_x64.h"
            )
            set(RAWDOG_M1RX_INDEX32X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x8_x64.asm"
            )
            set(RAWDOG_M1RX_INDEX32X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x8_x64.obj"
            )
            set(RAWDOG_M1RX_INDEX32X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x8_x64.bin"
            )
            set(RAWDOG_M1RX_INDEX32X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RXIndex32x8_x64.h"
            )
            set(RAWDOG_M1RX16_INDEX32X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x8_x64.asm"
            )
            set(RAWDOG_M1RX16_INDEX32X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x8_x64.obj"
            )
            set(RAWDOG_M1RX16_INDEX32X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x8_x64.bin"
            )
            set(RAWDOG_M1RX16_INDEX32X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16Index32x8_x64.h"
            )
            set(RAWDOG_M1RX_INDEX32X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x16_x64.asm"
            )
            set(RAWDOG_M1RX_INDEX32X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x16_x64.obj"
            )
            set(RAWDOG_M1RX_INDEX32X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x16_x64.bin"
            )
            set(RAWDOG_M1RX_INDEX32X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RXIndex32x16_x64.h"
            )
            set(RAWDOG_M1RX16_INDEX32X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x16_x64.asm"
            )
            set(RAWDOG_M1RX16_INDEX32X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x16_x64.obj"
            )
            set(RAWDOG_M1RX16_INDEX32X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x16_x64.bin"
            )
            set(RAWDOG_M1RX16_INDEX32X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16Index32x16_x64.h"
            )
            set(RAWDOG_M2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX_x64.asm"
            )
            set(RAWDOG_M2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX_x64.obj"
            )
            set(RAWDOG_M2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX_x64.bin"
            )
            set(RAWDOG_M2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX_x64.h"
            )
            set(RAWDOG_M2RX16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16_x64.asm"
            )
            set(RAWDOG_M2RX16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16_x64.obj"
            )
            set(RAWDOG_M2RX16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16_x64.bin"
            )
            set(RAWDOG_M2RX16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16_x64.h"
            )
            set(RAWDOG_M2_AVX2_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v1_x64.asm"
            )
            set(RAWDOG_M2_AVX2_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v1_x64.obj"
            )
            set(RAWDOG_M2_AVX2_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v1_x64.bin"
            )
            set(RAWDOG_M2_AVX2_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx2_v1_x64.h"
            )
            set(RAWDOG_M2_AVX2_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v2_x64.asm"
            )
            set(RAWDOG_M2_AVX2_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v2_x64.obj"
            )
            set(RAWDOG_M2_AVX2_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v2_x64.bin"
            )
            set(RAWDOG_M2_AVX2_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx2_v2_x64.h"
            )
            set(RAWDOG_M2_AVX2_V3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v3_x64.asm"
            )
            set(RAWDOG_M2_AVX2_V3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v3_x64.obj"
            )
            set(RAWDOG_M2_AVX2_V3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx2_v3_x64.bin"
            )
            set(RAWDOG_M2_AVX2_V3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx2_v3_x64.h"
            )
            set(RAWDOG_M2RX16_AVX2_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v1_x64.asm"
            )
            set(RAWDOG_M2RX16_AVX2_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v1_x64.obj"
            )
            set(RAWDOG_M2RX16_AVX2_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v1_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX2_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx2_v1_x64.h"
            )
            set(RAWDOG_M2RX16_AVX2_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v2_x64.asm"
            )
            set(RAWDOG_M2RX16_AVX2_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v2_x64.obj"
            )
            set(RAWDOG_M2RX16_AVX2_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v2_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX2_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx2_v2_x64.h"
            )
            set(RAWDOG_M2RX16_AVX2_V3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v3_x64.asm"
            )
            set(RAWDOG_M2RX16_AVX2_V3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v3_x64.obj"
            )
            set(RAWDOG_M2RX16_AVX2_V3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx2_v3_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX2_V3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx2_v3_x64.h"
            )
            set(RAWDOG_M2_AVX512_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v1_x64.asm"
            )
            set(RAWDOG_M2_AVX512_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v1_x64.obj"
            )
            set(RAWDOG_M2_AVX512_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v1_x64.bin"
            )
            set(RAWDOG_M2_AVX512_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx512_v1_x64.h"
            )
            set(RAWDOG_M2_AVX512_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v2_x64.asm"
            )
            set(RAWDOG_M2_AVX512_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v2_x64.obj"
            )
            set(RAWDOG_M2_AVX512_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXAvx512_v2_x64.bin"
            )
            set(RAWDOG_M2_AVX512_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXAvx512_v2_x64.h"
            )
            set(RAWDOG_M2RX16_AVX512_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v1_x64.asm"
            )
            set(RAWDOG_M2RX16_AVX512_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v1_x64.obj"
            )
            set(RAWDOG_M2RX16_AVX512_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v1_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX512_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx512_v1_x64.h"
            )
            set(RAWDOG_M2RX16_AVX512_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v2_x64.asm"
            )
            set(RAWDOG_M2RX16_AVX512_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v2_x64.obj"
            )
            set(RAWDOG_M2RX16_AVX512_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Avx512_v2_x64.bin"
            )
            set(RAWDOG_M2RX16_AVX512_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Avx512_v2_x64.h"
            )
            set(RAWDOG_M3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX_x64.asm"
            )
            set(RAWDOG_M3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX_x64.obj"
            )
            set(RAWDOG_M3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX_x64.bin"
            )
            set(RAWDOG_M3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX_x64.h"
            )
            set(RAWDOG_M3RX16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16_x64.asm"
            )
            set(RAWDOG_M3RX16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16_x64.obj"
            )
            set(RAWDOG_M3RX16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16_x64.bin"
            )
            set(RAWDOG_M3RX16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16_x64.h"
            )
            set(RAWDOG_M3_AVX2_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v1_x64.asm"
            )
            set(RAWDOG_M3_AVX2_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v1_x64.obj"
            )
            set(RAWDOG_M3_AVX2_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v1_x64.bin"
            )
            set(RAWDOG_M3_AVX2_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx2_v1_x64.h"
            )
            set(RAWDOG_M3RX16_AVX2_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v1_x64.asm"
            )
            set(RAWDOG_M3RX16_AVX2_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v1_x64.obj"
            )
            set(RAWDOG_M3RX16_AVX2_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v1_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX2_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx2_v1_x64.h"
            )
            set(RAWDOG_M3_AVX2_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v2_x64.asm"
            )
            set(RAWDOG_M3_AVX2_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v2_x64.obj"
            )
            set(RAWDOG_M3_AVX2_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v2_x64.bin"
            )
            set(RAWDOG_M3_AVX2_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx2_v2_x64.h"
            )
            set(RAWDOG_M3_AVX2_V3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v3_x64.asm"
            )
            set(RAWDOG_M3_AVX2_V3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v3_x64.obj"
            )
            set(RAWDOG_M3_AVX2_V3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx2_v3_x64.bin"
            )
            set(RAWDOG_M3_AVX2_V3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx2_v3_x64.h"
            )
            set(RAWDOG_M3RX16_AVX2_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v2_x64.asm"
            )
            set(RAWDOG_M3RX16_AVX2_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v2_x64.obj"
            )
            set(RAWDOG_M3RX16_AVX2_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v2_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX2_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx2_v2_x64.h"
            )
            set(RAWDOG_M3RX16_AVX2_V3_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v3_x64.asm"
            )
            set(RAWDOG_M3RX16_AVX2_V3_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v3_x64.obj"
            )
            set(RAWDOG_M3RX16_AVX2_V3_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx2_v3_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX2_V3_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx2_v3_x64.h"
            )
            set(RAWDOG_M3_AVX512_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v1_x64.asm"
            )
            set(RAWDOG_M3_AVX512_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v1_x64.obj"
            )
            set(RAWDOG_M3_AVX512_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v1_x64.bin"
            )
            set(RAWDOG_M3_AVX512_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx512_v1_x64.h"
            )
            set(RAWDOG_M3_AVX512_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v2_x64.asm"
            )
            set(RAWDOG_M3_AVX512_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v2_x64.obj"
            )
            set(RAWDOG_M3_AVX512_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXAvx512_v2_x64.bin"
            )
            set(RAWDOG_M3_AVX512_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXAvx512_v2_x64.h"
            )
            set(RAWDOG_M3RX16_AVX512_V1_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v1_x64.asm"
            )
            set(RAWDOG_M3RX16_AVX512_V1_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v1_x64.obj"
            )
            set(RAWDOG_M3RX16_AVX512_V1_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v1_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX512_V1_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx512_v1_x64.h"
            )
            set(RAWDOG_M3RX16_AVX512_V2_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v2_x64.asm"
            )
            set(RAWDOG_M3RX16_AVX512_V2_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v2_x64.obj"
            )
            set(RAWDOG_M3RX16_AVX512_V2_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Avx512_v2_x64.bin"
            )
            set(RAWDOG_M3RX16_AVX512_V2_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Avx512_v2_x64.h"
            )
            set(PERFECTHASH_ML64_INCLUDE_ARGS
                /I "${PERFECTHASH_ROOT_DIR}/include"
                /I "${PERFECTHASH_ROOT_DIR}/include/PerfectHash"
            )

            set(RAWDOG_M4RX_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate4RX_x64.asm"
            )
            foreach(ASSIGNED_BITS IN ITEMS 32 16)
                if(ASSIGNED_BITS EQUAL 16)
                    set(ASSIGNED_SUFFIX "16")
                else()
                    set(ASSIGNED_SUFFIX "")
                endif()
                foreach(KEY_COUNT IN ITEMS 1 4 8 16)
                    if(KEY_COUNT EQUAL 1)
                        set(BATCH_SUFFIX "")
                    else()
                        set(BATCH_SUFFIX "Index32x${KEY_COUNT}")
                    endif()
                    set(BLOB "Mulshrolate4RX${ASSIGNED_SUFFIX}${BATCH_SUFFIX}_x64")
                    set(SYMBOL "PerfectHashJitRawDog${BLOB}")
                    set(OBJ "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndex${BLOB}.obj")
                    set(BIN "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndex${BLOB}.bin")
                    set(HDR "${CMAKE_CURRENT_BINARY_DIR}/${SYMBOL}.h")
                    add_custom_command(
                        OUTPUT "${HDR}"
                        COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                                /nologo /c /Fo "${OBJ}"
                                /DENTRY_NAME=PerfectHashJitIndex${BLOB}
                                /DASSIGNED_BITS=${ASSIGNED_BITS} /DKEY_COUNT=${KEY_COUNT}
                                ${PERFECTHASH_ML64_INCLUDE_ARGS}
                                "${RAWDOG_M4RX_ASM}"
                        COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                                --dump-section=.text$mn$00=${BIN} "${OBJ}"
                        COMMAND "${Python3_EXECUTABLE}"
                                "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                                --input "${BIN}" --output "${HDR}" --symbol "${SYMBOL}"
                        DEPENDS
                            "${RAWDOG_M4RX_ASM}"
                            "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        COMMENT "Generating RawDog JIT blob for ${BLOB} (MASM)..."
                        VERBATIM
                    )
                    list(APPEND Private_Header_Files "${HDR}")
                endforeach()
            endforeach()

            add_custom_command(
                OUTPUT ${RAWDOG_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_BIN}
                        "${RAWDOG_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_BIN}"
                        --output "${RAWDOG_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR_x64
                DEPENDS
                    "${RAWDOG_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSR16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSR16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSR16_BIN}
                        "${RAWDOG_MSR16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR16_BIN}"
                        --output "${RAWDOG_MSR16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16_x64
                DEPENDS
                    "${RAWDOG_MSR16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR_INDEX32X4_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSR_INDEX32X4_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSR_INDEX32X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSR_INDEX32X4_BIN}
                        "${RAWDOG_MSR_INDEX32X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR_INDEX32X4_BIN}"
                        --output "${RAWDOG_MSR_INDEX32X4_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRIndex32x4_x64
                DEPENDS
                    "${RAWDOG_MSR_INDEX32X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR Index32x4 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR16_INDEX32X4_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSR16_INDEX32X4_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSR16_INDEX32X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSR16_INDEX32X4_BIN}
                        "${RAWDOG_MSR16_INDEX32X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR16_INDEX32X4_BIN}"
                        --output "${RAWDOG_MSR16_INDEX32X4_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16Index32x4_x64
                DEPENDS
                    "${RAWDOG_MSR16_INDEX32X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16 Index32x4 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR_INDEX32X4_AVX2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSR_INDEX32X4_AVX2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSR_INDEX32X4_AVX2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSR_INDEX32X4_AVX2_BIN}
                        "${RAWDOG_MSR_INDEX32X4_AVX2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR_INDEX32X4_AVX2_BIN}"
                        --output "${RAWDOG_MSR_INDEX32X4_AVX2_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRIndex32x4Avx2_x64
                DEPENDS
                    "${RAWDOG_MSR_INDEX32X4_AVX2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR Index32x4 Avx2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR16_INDEX32X4_AVX2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSR16_INDEX32X4_AVX2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSR16_INDEX32X4_AVX2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSR16_INDEX32X4_AVX2_BIN}
                        "${RAWDOG_MSR16_INDEX32X4_AVX2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR16_INDEX32X4_AVX2_BIN}"
                        --output "${RAWDOG_MSR16_INDEX32X4_AVX2_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16Index32x4Avx2_x64
                DEPENDS
                    "${RAWDOG_MSR16_INDEX32X4_AVX2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16 Index32x4 Avx2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR_INDEX32X8_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSR_INDEX32X8_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSR_INDEX32X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSR_INDEX32X8_BIN}
                        "${RAWDOG_MSR_INDEX32X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR_INDEX32X8_BIN}"
                        --output "${RAWDOG_MSR_INDEX32X8_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRIndex32x8_x64
                DEPENDS
                    "${RAWDOG_MSR_INDEX32X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR Index32x8 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR16_INDEX32X8_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSR16_INDEX32X8_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSR16_INDEX32X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSR16_INDEX32X8_BIN}
                        "${RAWDOG_MSR16_INDEX32X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR16_INDEX32X8_BIN}"
                        --output "${RAWDOG_MSR16_INDEX32X8_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16Index32x8_x64
                DEPENDS
                    "${RAWDOG_MSR16_INDEX32X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16 Index32x8 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR_INDEX32X16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSR_INDEX32X16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSR_INDEX32X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSR_INDEX32X16_BIN}
                        "${RAWDOG_MSR_INDEX32X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR_INDEX32X16_BIN}"
                        --output "${RAWDOG_MSR_INDEX32X16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRIndex32x16_x64
                DEPENDS
                    "${RAWDOG_MSR_INDEX32X16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR Index32x16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR16_INDEX32X16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSR16_INDEX32X16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSR16_INDEX32X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSR16_INDEX32X16_BIN}
                        "${RAWDOG_MSR16_INDEX32X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR16_INDEX32X16_BIN}"
                        --output "${RAWDOG_MSR16_INDEX32X16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16Index32x16_x64
                DEPENDS
                    "${RAWDOG_MSR16_INDEX32X16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16 Index32x16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX_BIN}
                        "${RAWDOG_MSRX_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_BIN}"
                        --output "${RAWDOG_MSRX_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX_x64
                DEPENDS
                    "${RAWDOG_MSRX_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX16_BIN}
                        "${RAWDOG_MSRX16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX16_BIN}"
                        --output "${RAWDOG_MSRX16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX16_x64
                DEPENDS
                    "${RAWDOG_MSRX16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_INDEX32X4_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX_INDEX32X4_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX_INDEX32X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX_INDEX32X4_BIN}
                        "${RAWDOG_MSRX_INDEX32X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_INDEX32X4_BIN}"
                        --output "${RAWDOG_MSRX_INDEX32X4_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRXIndex32x4_x64
                DEPENDS
                    "${RAWDOG_MSRX_INDEX32X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX Index32x4 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX16_INDEX32X4_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX16_INDEX32X4_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX16_INDEX32X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX16_INDEX32X4_BIN}
                        "${RAWDOG_MSRX16_INDEX32X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX16_INDEX32X4_BIN}"
                        --output "${RAWDOG_MSRX16_INDEX32X4_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX16Index32x4_x64
                DEPENDS
                    "${RAWDOG_MSRX16_INDEX32X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX16 Index32x4 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_INDEX32X4_AVX2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX_INDEX32X4_AVX2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX_INDEX32X4_AVX2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX_INDEX32X4_AVX2_BIN}
                        "${RAWDOG_MSRX_INDEX32X4_AVX2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_INDEX32X4_AVX2_BIN}"
                        --output "${RAWDOG_MSRX_INDEX32X4_AVX2_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRXIndex32x4Avx2_x64
                DEPENDS
                    "${RAWDOG_MSRX_INDEX32X4_AVX2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX Index32x4 Avx2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX16_INDEX32X4_AVX2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX16_INDEX32X4_AVX2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX16_INDEX32X4_AVX2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX16_INDEX32X4_AVX2_BIN}
                        "${RAWDOG_MSRX16_INDEX32X4_AVX2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX16_INDEX32X4_AVX2_BIN}"
                        --output "${RAWDOG_MSRX16_INDEX32X4_AVX2_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX16Index32x4Avx2_x64
                DEPENDS
                    "${RAWDOG_MSRX16_INDEX32X4_AVX2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX16 Index32x4 Avx2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_INDEX32X8_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX_INDEX32X8_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX_INDEX32X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX_INDEX32X8_BIN}
                        "${RAWDOG_MSRX_INDEX32X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_INDEX32X8_BIN}"
                        --output "${RAWDOG_MSRX_INDEX32X8_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRXIndex32x8_x64
                DEPENDS
                    "${RAWDOG_MSRX_INDEX32X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX Index32x8 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX16_INDEX32X8_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX16_INDEX32X8_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX16_INDEX32X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX16_INDEX32X8_BIN}
                        "${RAWDOG_MSRX16_INDEX32X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX16_INDEX32X8_BIN}"
                        --output "${RAWDOG_MSRX16_INDEX32X8_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX16Index32x8_x64
                DEPENDS
                    "${RAWDOG_MSRX16_INDEX32X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX16 Index32x8 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_INDEX32X16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX_INDEX32X16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX_INDEX32X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX_INDEX32X16_BIN}
                        "${RAWDOG_MSRX_INDEX32X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_INDEX32X16_BIN}"
                        --output "${RAWDOG_MSRX_INDEX32X16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRXIndex32x16_x64
                DEPENDS
                    "${RAWDOG_MSRX_INDEX32X16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX Index32x16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX16_INDEX32X16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_MSRX16_INDEX32X16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_MSRX16_INDEX32X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_MSRX16_INDEX32X16_BIN}
                        "${RAWDOG_MSRX16_INDEX32X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX16_INDEX32X16_BIN}"
                        --output "${RAWDOG_MSRX16_INDEX32X16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX16Index32x16_x64
                DEPENDS
                    "${RAWDOG_MSRX16_INDEX32X16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX16 Index32x16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX_BIN}
                        "${RAWDOG_M1RX_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX_BIN}"
                        --output "${RAWDOG_M1RX_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX_x64
                DEPENDS
                    "${RAWDOG_M1RX_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX16_BIN}
                        "${RAWDOG_M1RX16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_BIN}"
                        --output "${RAWDOG_M1RX16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16_x64
                DEPENDS
                    "${RAWDOG_M1RX16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX_INDEX32X4_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX_INDEX32X4_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX_INDEX32X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX_INDEX32X4_BIN}
                        "${RAWDOG_M1RX_INDEX32X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX_INDEX32X4_BIN}"
                        --output "${RAWDOG_M1RX_INDEX32X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RXIndex32x4_x64
                DEPENDS
                    "${RAWDOG_M1RX_INDEX32X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX Index32x4 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_INDEX32X4_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX16_INDEX32X4_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX16_INDEX32X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX16_INDEX32X4_BIN}
                        "${RAWDOG_M1RX16_INDEX32X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_INDEX32X4_BIN}"
                        --output "${RAWDOG_M1RX16_INDEX32X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16Index32x4_x64
                DEPENDS
                    "${RAWDOG_M1RX16_INDEX32X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16 Index32x4 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX_INDEX32X4_AVX2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX_INDEX32X4_AVX2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX_INDEX32X4_AVX2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX_INDEX32X4_AVX2_BIN}
                        "${RAWDOG_M1RX_INDEX32X4_AVX2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX_INDEX32X4_AVX2_BIN}"
                        --output "${RAWDOG_M1RX_INDEX32X4_AVX2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RXIndex32x4Avx2_x64
                DEPENDS
                    "${RAWDOG_M1RX_INDEX32X4_AVX2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX Index32x4 Avx2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_INDEX32X4_AVX2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX16_INDEX32X4_AVX2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX16_INDEX32X4_AVX2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX16_INDEX32X4_AVX2_BIN}
                        "${RAWDOG_M1RX16_INDEX32X4_AVX2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_INDEX32X4_AVX2_BIN}"
                        --output "${RAWDOG_M1RX16_INDEX32X4_AVX2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16Index32x4Avx2_x64
                DEPENDS
                    "${RAWDOG_M1RX16_INDEX32X4_AVX2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16 Index32x4 Avx2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX_INDEX32X4_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX_INDEX32X4_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX_INDEX32X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX_INDEX32X4_BIN}
                        "${RAWDOG_M2RX_INDEX32X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX_INDEX32X4_BIN}"
                        --output "${RAWDOG_M2RX_INDEX32X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXIndex32x4_x64
                DEPENDS
                    "${RAWDOG_M2RX_INDEX32X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX Index32x4 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_INDEX32X4_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX16_INDEX32X4_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX16_INDEX32X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX16_INDEX32X4_BIN}
                        "${RAWDOG_M2RX16_INDEX32X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_INDEX32X4_BIN}"
                        --output "${RAWDOG_M2RX16_INDEX32X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Index32x4_x64
                DEPENDS
                    "${RAWDOG_M2RX16_INDEX32X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 Index32x4 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX_INDEX32X4_AVX2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX_INDEX32X4_AVX2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX_INDEX32X4_AVX2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX_INDEX32X4_AVX2_BIN}
                        "${RAWDOG_M2RX_INDEX32X4_AVX2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX_INDEX32X4_AVX2_BIN}"
                        --output "${RAWDOG_M2RX_INDEX32X4_AVX2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXIndex32x4Avx2_x64
                DEPENDS
                    "${RAWDOG_M2RX_INDEX32X4_AVX2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX Index32x4 Avx2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_INDEX32X4_AVX2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX16_INDEX32X4_AVX2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX16_INDEX32X4_AVX2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX16_INDEX32X4_AVX2_BIN}
                        "${RAWDOG_M2RX16_INDEX32X4_AVX2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_INDEX32X4_AVX2_BIN}"
                        --output "${RAWDOG_M2RX16_INDEX32X4_AVX2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Index32x4Avx2_x64
                DEPENDS
                    "${RAWDOG_M2RX16_INDEX32X4_AVX2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 Index32x4 Avx2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX_INDEX32X8_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX_INDEX32X8_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX_INDEX32X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX_INDEX32X8_BIN}
                        "${RAWDOG_M1RX_INDEX32X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX_INDEX32X8_BIN}"
                        --output "${RAWDOG_M1RX_INDEX32X8_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RXIndex32x8_x64
                DEPENDS
                    "${RAWDOG_M1RX_INDEX32X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX Index32x8 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_INDEX32X8_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX16_INDEX32X8_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX16_INDEX32X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX16_INDEX32X8_BIN}
                        "${RAWDOG_M1RX16_INDEX32X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_INDEX32X8_BIN}"
                        --output "${RAWDOG_M1RX16_INDEX32X8_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16Index32x8_x64
                DEPENDS
                    "${RAWDOG_M1RX16_INDEX32X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16 Index32x8 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX_INDEX32X16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX_INDEX32X16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX_INDEX32X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX_INDEX32X16_BIN}
                        "${RAWDOG_M1RX_INDEX32X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX_INDEX32X16_BIN}"
                        --output "${RAWDOG_M1RX_INDEX32X16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RXIndex32x16_x64
                DEPENDS
                    "${RAWDOG_M1RX_INDEX32X16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX Index32x16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_INDEX32X16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M1RX16_INDEX32X16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M1RX16_INDEX32X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M1RX16_INDEX32X16_BIN}
                        "${RAWDOG_M1RX16_INDEX32X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_INDEX32X16_BIN}"
                        --output "${RAWDOG_M1RX16_INDEX32X16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16Index32x16_x64
                DEPENDS
                    "${RAWDOG_M1RX16_INDEX32X16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16 Index32x16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2_BIN}
                        "${RAWDOG_M2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_BIN}"
                        --output "${RAWDOG_M2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX_x64
                DEPENDS
                    "${RAWDOG_M2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX16_BIN}
                        "${RAWDOG_M2RX16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_BIN}"
                        --output "${RAWDOG_M2RX16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16_x64
                DEPENDS
                    "${RAWDOG_M2RX16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX2_V1_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2_AVX2_V1_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2_AVX2_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2_AVX2_V1_BIN}
                        "${RAWDOG_M2_AVX2_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX2_V1_BIN}"
                        --output "${RAWDOG_M2_AVX2_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx2_v1_x64
                DEPENDS
                    "${RAWDOG_M2_AVX2_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX2 v1 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX2_V2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2_AVX2_V2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2_AVX2_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2_AVX2_V2_BIN}
                        "${RAWDOG_M2_AVX2_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX2_V2_BIN}"
                        --output "${RAWDOG_M2_AVX2_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx2_v2_x64
                DEPENDS
                    "${RAWDOG_M2_AVX2_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX2 v2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX2_V3_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2_AVX2_V3_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2_AVX2_V3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2_AVX2_V3_BIN}
                        "${RAWDOG_M2_AVX2_V3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX2_V3_BIN}"
                        --output "${RAWDOG_M2_AVX2_V3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx2_v3_x64
                DEPENDS
                    "${RAWDOG_M2_AVX2_V3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX2 v3 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX2_V1_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX16_AVX2_V1_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX16_AVX2_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX16_AVX2_V1_BIN}
                        "${RAWDOG_M2RX16_AVX2_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX2_V1_BIN}"
                        --output "${RAWDOG_M2RX16_AVX2_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx2_v1_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX2_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX2 v1 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX2_V2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX16_AVX2_V2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX16_AVX2_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX16_AVX2_V2_BIN}
                        "${RAWDOG_M2RX16_AVX2_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX2_V2_BIN}"
                        --output "${RAWDOG_M2RX16_AVX2_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx2_v2_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX2_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX2 v2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX2_V3_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX16_AVX2_V3_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX16_AVX2_V3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX16_AVX2_V3_BIN}
                        "${RAWDOG_M2RX16_AVX2_V3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX2_V3_BIN}"
                        --output "${RAWDOG_M2RX16_AVX2_V3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx2_v3_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX2_V3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX2 v3 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX512_V1_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2_AVX512_V1_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2_AVX512_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2_AVX512_V1_BIN}
                        "${RAWDOG_M2_AVX512_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX512_V1_BIN}"
                        --output "${RAWDOG_M2_AVX512_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx512_v1_x64
                DEPENDS
                    "${RAWDOG_M2_AVX512_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX-512 v1 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_AVX512_V2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2_AVX512_V2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2_AVX512_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2_AVX512_V2_BIN}
                        "${RAWDOG_M2_AVX512_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_AVX512_V2_BIN}"
                        --output "${RAWDOG_M2_AVX512_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXAvx512_v2_x64
                DEPENDS
                    "${RAWDOG_M2_AVX512_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX AVX-512 v2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX512_V1_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX16_AVX512_V1_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX16_AVX512_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX16_AVX512_V1_BIN}
                        "${RAWDOG_M2RX16_AVX512_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX512_V1_BIN}"
                        --output "${RAWDOG_M2RX16_AVX512_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx512_v1_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX512_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX-512 v1 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_AVX512_V2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M2RX16_AVX512_V2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M2RX16_AVX512_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M2RX16_AVX512_V2_BIN}
                        "${RAWDOG_M2RX16_AVX512_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_AVX512_V2_BIN}"
                        --output "${RAWDOG_M2RX16_AVX512_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Avx512_v2_x64
                DEPENDS
                    "${RAWDOG_M2RX16_AVX512_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 AVX-512 v2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3_BIN}
                        "${RAWDOG_M3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_BIN}"
                        --output "${RAWDOG_M3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX_x64
                DEPENDS
                    "${RAWDOG_M3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3RX16_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3RX16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3RX16_BIN}
                        "${RAWDOG_M3RX16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_BIN}"
                        --output "${RAWDOG_M3RX16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16_x64
                DEPENDS
                    "${RAWDOG_M3RX16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX2_V1_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3_AVX2_V1_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3_AVX2_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3_AVX2_V1_BIN}
                        "${RAWDOG_M3_AVX2_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX2_V1_BIN}"
                        --output "${RAWDOG_M3_AVX2_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx2_v1_x64
                DEPENDS
                    "${RAWDOG_M3_AVX2_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX2 v1 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX2_V2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3_AVX2_V2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3_AVX2_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3_AVX2_V2_BIN}
                        "${RAWDOG_M3_AVX2_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX2_V2_BIN}"
                        --output "${RAWDOG_M3_AVX2_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx2_v2_x64
                DEPENDS
                    "${RAWDOG_M3_AVX2_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX2 v2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX2_V3_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3_AVX2_V3_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3_AVX2_V3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3_AVX2_V3_BIN}
                        "${RAWDOG_M3_AVX2_V3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX2_V3_BIN}"
                        --output "${RAWDOG_M3_AVX2_V3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx2_v3_x64
                DEPENDS
                    "${RAWDOG_M3_AVX2_V3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX2 v3 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX2_V1_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3RX16_AVX2_V1_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3RX16_AVX2_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3RX16_AVX2_V1_BIN}
                        "${RAWDOG_M3RX16_AVX2_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX2_V1_BIN}"
                        --output "${RAWDOG_M3RX16_AVX2_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx2_v1_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX2_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX2 v1 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX2_V2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3RX16_AVX2_V2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3RX16_AVX2_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3RX16_AVX2_V2_BIN}
                        "${RAWDOG_M3RX16_AVX2_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX2_V2_BIN}"
                        --output "${RAWDOG_M3RX16_AVX2_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx2_v2_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX2_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX2 v2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX2_V3_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3RX16_AVX2_V3_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3RX16_AVX2_V3_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3RX16_AVX2_V3_BIN}
                        "${RAWDOG_M3RX16_AVX2_V3_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX2_V3_BIN}"
                        --output "${RAWDOG_M3RX16_AVX2_V3_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx2_v3_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX2_V3_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX2 v3 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX512_V1_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3_AVX512_V1_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3_AVX512_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3_AVX512_V1_BIN}
                        "${RAWDOG_M3_AVX512_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX512_V1_BIN}"
                        --output "${RAWDOG_M3_AVX512_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx512_v1_x64
                DEPENDS
                    "${RAWDOG_M3_AVX512_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX-512 v1 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_AVX512_V2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3_AVX512_V2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3_AVX512_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3_AVX512_V2_BIN}
                        "${RAWDOG_M3_AVX512_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_AVX512_V2_BIN}"
                        --output "${RAWDOG_M3_AVX512_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXAvx512_v2_x64
                DEPENDS
                    "${RAWDOG_M3_AVX512_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX AVX-512 v2 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX512_V1_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3RX16_AVX512_V1_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3RX16_AVX512_V1_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3RX16_AVX512_V1_BIN}
                        "${RAWDOG_M3RX16_AVX512_V1_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX512_V1_BIN}"
                        --output "${RAWDOG_M3RX16_AVX512_V1_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx512_v1_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX512_V1_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX-512 v1 (MASM)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_AVX512_V2_HDR}
                COMMAND ${PERFECTHASH_ML64_EXECUTABLE}
                        /nologo
                        /c
                        /Fo "${RAWDOG_M3RX16_AVX512_V2_OBJ}"
                        ${PERFECTHASH_ML64_INCLUDE_ARGS}
                        "${RAWDOG_M3RX16_AVX512_V2_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=.text$mn$00=${RAWDOG_M3RX16_AVX512_V2_BIN}
                        "${RAWDOG_M3RX16_AVX512_V2_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_AVX512_V2_BIN}"
                        --output "${RAWDOG_M3RX16_AVX512_V2_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Avx512_v2_x64
                DEPENDS
                    "${RAWDOG_M3RX16_AVX512_V2_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 AVX-512 v2 (MASM)..."
                VERBATIM
            )

            list(APPEND Private_Header_Files
                 "${RAWDOG_HDR}"
                 "${RAWDOG_MSR16_HDR}"
                 "${RAWDOG_MSR_INDEX32X4_HDR}"
                 "${RAWDOG_MSR16_INDEX32X4_HDR}"
                 "${RAWDOG_MSR_INDEX32X4_AVX2_HDR}"
                 "${RAWDOG_MSR16_INDEX32X4_AVX2_HDR}"
                 "${RAWDOG_MSR_INDEX32X8_HDR}"
                 "${RAWDOG_MSR16_INDEX32X8_HDR}"
                 "${RAWDOG_MSR_INDEX32X16_HDR}"
                 "${RAWDOG_MSR16_INDEX32X16_HDR}"
                 "${RAWDOG_MSRX_HDR}"
                 "${RAWDOG_MSRX16_HDR}"
                 "${RAWDOG_MSRX_INDEX32X4_HDR}"
                 "${RAWDOG_MSRX16_INDEX32X4_HDR}"
                 "${RAWDOG_MSRX_INDEX32X4_AVX2_HDR}"
                 "${RAWDOG_MSRX16_INDEX32X4_AVX2_HDR}"
                 "${RAWDOG_MSRX_INDEX32X8_HDR}"
                 "${RAWDOG_MSRX16_INDEX32X8_HDR}"
                 "${RAWDOG_MSRX_INDEX32X16_HDR}"
                 "${RAWDOG_MSRX16_INDEX32X16_HDR}"
                 "${RAWDOG_M1RX_HDR}"
                 "${RAWDOG_M1RX16_HDR}"
                 "${RAWDOG_M1RX_INDEX32X4_HDR}"
                 "${RAWDOG_M1RX16_INDEX32X4_HDR}"
                 "${RAWDOG_M1RX_INDEX32X4_AVX2_HDR}"
                 "${RAWDOG_M1RX16_INDEX32X4_AVX2_HDR}"
                 "${RAWDOG_M2RX_INDEX32X4_HDR}"
                 "${RAWDOG_M2RX16_INDEX32X4_HDR}"
                 "${RAWDOG_M2RX_INDEX32X4_AVX2_HDR}"
                 "${RAWDOG_M2RX16_INDEX32X4_AVX2_HDR}"
                 "${RAWDOG_M1RX_INDEX32X8_HDR}"
                 "${RAWDOG_M1RX16_INDEX32X8_HDR}"
                 "${RAWDOG_M1RX_INDEX32X16_HDR}"
                 "${RAWDOG_M1RX16_INDEX32X16_HDR}"
                 "${RAWDOG_M2_HDR}"
                 "${RAWDOG_M2RX16_HDR}"
                 "${RAWDOG_M2_AVX2_V1_HDR}"
                 "${RAWDOG_M2_AVX2_V2_HDR}"
                 "${RAWDOG_M2_AVX2_V3_HDR}"
                 "${RAWDOG_M2RX16_AVX2_V1_HDR}"
                 "${RAWDOG_M2RX16_AVX2_V2_HDR}"
                 "${RAWDOG_M2RX16_AVX2_V3_HDR}"
                 "${RAWDOG_M2_AVX512_V1_HDR}"
                 "${RAWDOG_M2_AVX512_V2_HDR}"
                 "${RAWDOG_M2RX16_AVX512_V1_HDR}"
                 "${RAWDOG_M2RX16_AVX512_V2_HDR}"
                 "${RAWDOG_M3_HDR}"
                 "${RAWDOG_M3RX16_HDR}"
                 "${RAWDOG_M4_HDR}"
                 "${RAWDOG_M4RX16_HDR}"
                 "${RAWDOG_M3_AVX2_V1_HDR}"
                 "${RAWDOG_M3_AVX2_V2_HDR}"
                 "${RAWDOG_M3_AVX2_V3_HDR}"
                 "${RAWDOG_M3RX16_AVX2_V1_HDR}"
                 "${RAWDOG_M3RX16_AVX2_V2_HDR}"
                 "${RAWDOG_M3RX16_AVX2_V3_HDR}"
                 "${RAWDOG_M3_AVX512_V1_HDR}"
                 "${RAWDOG_M3_AVX512_V2_HDR}"
                 "${RAWDOG_M3RX16_AVX512_V1_HDR}"
                 "${RAWDOG_M3RX16_AVX512_V2_HDR}")
        else()
            string(JOIN "/" _rawdog_missing_tools_str ${_rawdog_missing_tools})
            message(
                STATUS
                "RawDog JIT preassembled template blobs disabled "
                "(missing ${_rawdog_missing_tools_str}); using pure-C RawDog emitter."
            )
            set(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS OFF CACHE BOOL
                "RawDog JIT preassembled template blob availability" FORCE)
            unset(_rawdog_missing_tools_str)
        endif()
        unset(_rawdog_missing_tools)
    endif()
endif()

if(PERFECTHASH_HAS_RAWDOG_JIT AND PERFECTHASH_ENABLE_RAWDOG_JIT_BLOBS AND
   (PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC OR PERFECTHASH_IS_WINDOWS))
    if(PERFECTHASH_ARCH_ARM64)
        find_program(
            PERFECTHASH_CLANG_EXECUTABLE
            NAMES
                clang
                clang-21
                clang-20
                clang-19
                clang-18
                clang-17
                clang-16
        )
        set(_rawdog_arm64_objcopy_names
            llvm-objcopy
            llvm-objcopy-21
            llvm-objcopy-20
            llvm-objcopy-19
            llvm-objcopy-18
            llvm-objcopy-17
            llvm-objcopy-16
        )
        if(PERFECTHASH_IS_LINUX)
            list(APPEND _rawdog_arm64_objcopy_names objcopy)
        endif()
        find_program(
            PERFECTHASH_OBJCOPY_EXECUTABLE
            NAMES ${_rawdog_arm64_objcopy_names}
        )
        unset(_rawdog_arm64_objcopy_names)

        set(RAWDOG_ARM64_ASSEMBLER)
        if(PERFECTHASH_IS_LINUX AND CMAKE_CROSSCOMPILING AND
           CMAKE_C_COMPILER AND CMAKE_C_COMPILER_ID STREQUAL "GNU")
            set(RAWDOG_ARM64_ASSEMBLER "${CMAKE_C_COMPILER}")
            if(CMAKE_C_COMPILER_ARG1)
                separate_arguments(
                    _rawdog_cc_arg1
                    NATIVE_COMMAND
                    "${CMAKE_C_COMPILER_ARG1}"
                )
                list(APPEND RAWDOG_ARM64_ASSEMBLER ${_rawdog_cc_arg1})
                unset(_rawdog_cc_arg1)
            endif()
        elseif(PERFECTHASH_CLANG_EXECUTABLE)
            set(RAWDOG_ARM64_ASSEMBLER "${PERFECTHASH_CLANG_EXECUTABLE}")
            if(PERFECTHASH_IS_WINDOWS)
                list(APPEND RAWDOG_ARM64_ASSEMBLER --target=aarch64-pc-windows-msvc)
            elseif(PERFECTHASH_IS_LINUX AND CMAKE_CROSSCOMPILING)
                list(APPEND RAWDOG_ARM64_ASSEMBLER --target=aarch64-linux-gnu)
            endif()
        elseif(PERFECTHASH_IS_LINUX AND
               CMAKE_C_COMPILER AND
               CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
            set(RAWDOG_ARM64_ASSEMBLER "${CMAKE_C_COMPILER}")
            if(CMAKE_C_COMPILER_ARG1)
                separate_arguments(
                    _rawdog_cc_arg1
                    NATIVE_COMMAND
                    "${CMAKE_C_COMPILER_ARG1}"
                )
                list(APPEND RAWDOG_ARM64_ASSEMBLER ${_rawdog_cc_arg1})
                unset(_rawdog_cc_arg1)
            endif()
        endif()

        set(_rawdog_missing_tools)
        if(NOT RAWDOG_ARM64_ASSEMBLER)
            if(PERFECTHASH_IS_LINUX)
                list(APPEND _rawdog_missing_tools "clang/gcc")
            else()
                list(APPEND _rawdog_missing_tools "clang")
            endif()
        endif()
        if(NOT PERFECTHASH_OBJCOPY_EXECUTABLE)
            if(PERFECTHASH_IS_LINUX)
                list(APPEND _rawdog_missing_tools "llvm-objcopy/objcopy")
            else()
                list(APPEND _rawdog_missing_tools "llvm-objcopy")
            endif()
        endif()
        if(NOT _rawdog_has_python3)
            list(APPEND _rawdog_missing_tools "Python3")
        endif()

        if(NOT _rawdog_missing_tools)
            set(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS ON CACHE BOOL
                "RawDog JIT preassembled template blob availability" FORCE)
            if(PERFECTHASH_IS_MAC)
                set(RAWDOG_OBJCOPY_TEXT_SECTION "__TEXT,__text")
            else()
                set(RAWDOG_OBJCOPY_TEXT_SECTION ".text")
            endif()

            set(RAWDOG_ARM64_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR_arm64.s"
            )
            set(RAWDOG_ARM64_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR_arm64.o"
            )
            set(RAWDOG_ARM64_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR_arm64.bin"
            )
            set(RAWDOG_ARM64_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR_arm64.h"
            )
            set(RAWDOG_ARM64_16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16_arm64.s"
            )
            set(RAWDOG_ARM64_16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16_arm64.o"
            )
            set(RAWDOG_ARM64_16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16_arm64.bin"
            )
            set(RAWDOG_ARM64_16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16_arm64.h"
            )
            set(RAWDOG_MSRX_ARM64_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX_arm64.s"
            )
            set(RAWDOG_MSRX_ARM64_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX_arm64.o"
            )
            set(RAWDOG_MSRX_ARM64_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX_arm64.bin"
            )
            set(RAWDOG_MSRX_ARM64_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX_arm64.h"
            )
            set(RAWDOG_MSRX_ARM64_16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX16_arm64.s"
            )
            set(RAWDOG_MSRX_ARM64_16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16_arm64.o"
            )
            set(RAWDOG_MSRX_ARM64_16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16_arm64.bin"
            )
            set(RAWDOG_MSRX_ARM64_16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX16_arm64.h"
            )
            set(RAWDOG_M1_ARM64_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX_arm64.s"
            )
            set(RAWDOG_M1_ARM64_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX_arm64.o"
            )
            set(RAWDOG_M1_ARM64_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX_arm64.bin"
            )
            set(RAWDOG_M1_ARM64_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX_arm64.h"
            )
            set(RAWDOG_M1RX16_ARM64_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16_arm64.s"
            )
            set(RAWDOG_M1RX16_ARM64_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16_arm64.o"
            )
            set(RAWDOG_M1RX16_ARM64_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16_arm64.bin"
            )
            set(RAWDOG_M1RX16_ARM64_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16_arm64.h"
            )
            set(RAWDOG_M2_ARM64_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX_arm64.s"
            )
            set(RAWDOG_M2_ARM64_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX_arm64.o"
            )
            set(RAWDOG_M2_ARM64_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX_arm64.bin"
            )
            set(RAWDOG_M2_ARM64_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX_arm64.h"
            )
            set(RAWDOG_M2RX16_ARM64_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16_arm64.s"
            )
            set(RAWDOG_M2RX16_ARM64_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16_arm64.o"
            )
            set(RAWDOG_M2RX16_ARM64_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16_arm64.bin"
            )
            set(RAWDOG_M2RX16_ARM64_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16_arm64.h"
            )
            set(RAWDOG_M3_ARM64_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX_arm64.s"
            )
            set(RAWDOG_M3_ARM64_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX_arm64.o"
            )
            set(RAWDOG_M3_ARM64_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX_arm64.bin"
            )
            set(RAWDOG_M3_ARM64_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX_arm64.h"
            )
            set(RAWDOG_M3RX16_ARM64_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16_arm64.s"
            )
            set(RAWDOG_M3RX16_ARM64_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16_arm64.o"
            )
            set(RAWDOG_M3RX16_ARM64_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16_arm64.bin"
            )
            set(RAWDOG_M3RX16_ARM64_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16_arm64.h"
            )
            set(RAWDOG_MSR_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x4_arm64.s"
            )
            set(RAWDOG_MSR_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x4_arm64.o"
            )
            set(RAWDOG_MSR_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x4_arm64.bin"
            )
            set(RAWDOG_MSR_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRIndex32x4_arm64.h"
            )
            set(RAWDOG_MSR16_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x4_arm64.s"
            )
            set(RAWDOG_MSR16_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x4_arm64.o"
            )
            set(RAWDOG_MSR16_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x4_arm64.bin"
            )
            set(RAWDOG_MSR16_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16Index32x4_arm64.h"
            )
            set(RAWDOG_MSRX_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x4_arm64.s"
            )
            set(RAWDOG_MSRX_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x4_arm64.o"
            )
            set(RAWDOG_MSRX_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x4_arm64.bin"
            )
            set(RAWDOG_MSRX_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRXIndex32x4_arm64.h"
            )
            set(RAWDOG_MSRX16_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x4_arm64.s"
            )
            set(RAWDOG_MSRX16_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x4_arm64.o"
            )
            set(RAWDOG_MSRX16_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x4_arm64.bin"
            )
            set(RAWDOG_MSRX16_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX16Index32x4_arm64.h"
            )
            set(RAWDOG_M1_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x4_arm64.s"
            )
            set(RAWDOG_M1_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x4_arm64.o"
            )
            set(RAWDOG_M1_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x4_arm64.bin"
            )
            set(RAWDOG_M1_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RXIndex32x4_arm64.h"
            )
            set(RAWDOG_M1RX16_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x4_arm64.s"
            )
            set(RAWDOG_M1RX16_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x4_arm64.o"
            )
            set(RAWDOG_M1RX16_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x4_arm64.bin"
            )
            set(RAWDOG_M1RX16_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16Index32x4_arm64.h"
            )
            set(RAWDOG_M2_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x4_arm64.s"
            )
            set(RAWDOG_M2_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x4_arm64.o"
            )
            set(RAWDOG_M2_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x4_arm64.bin"
            )
            set(RAWDOG_M2_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXIndex32x4_arm64.h"
            )
            set(RAWDOG_M2RX16_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x4_arm64.s"
            )
            set(RAWDOG_M2RX16_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x4_arm64.o"
            )
            set(RAWDOG_M2RX16_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x4_arm64.bin"
            )
            set(RAWDOG_M2RX16_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Index32x4_arm64.h"
            )
            set(RAWDOG_M3_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXIndex32x4_arm64.s"
            )
            set(RAWDOG_M3_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXIndex32x4_arm64.o"
            )
            set(RAWDOG_M3_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXIndex32x4_arm64.bin"
            )
            set(RAWDOG_M3_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXIndex32x4_arm64.h"
            )
            set(RAWDOG_M3RX16_ARM64_X4_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Index32x4_arm64.s"
            )
            set(RAWDOG_M3RX16_ARM64_X4_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Index32x4_arm64.o"
            )
            set(RAWDOG_M3RX16_ARM64_X4_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Index32x4_arm64.bin"
            )
            set(RAWDOG_M3RX16_ARM64_X4_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Index32x4_arm64.h"
            )
            set(RAWDOG_MSR_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x8_arm64.s"
            )
            set(RAWDOG_MSR_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x8_arm64.o"
            )
            set(RAWDOG_MSR_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x8_arm64.bin"
            )
            set(RAWDOG_MSR_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRIndex32x8_arm64.h"
            )
            set(RAWDOG_MSR16_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x8_arm64.s"
            )
            set(RAWDOG_MSR16_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x8_arm64.o"
            )
            set(RAWDOG_MSR16_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x8_arm64.bin"
            )
            set(RAWDOG_MSR16_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16Index32x8_arm64.h"
            )
            set(RAWDOG_MSR_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x16_arm64.s"
            )
            set(RAWDOG_MSR_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x16_arm64.o"
            )
            set(RAWDOG_MSR_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRIndex32x16_arm64.bin"
            )
            set(RAWDOG_MSR_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRIndex32x16_arm64.h"
            )
            set(RAWDOG_MSR16_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x16_arm64.s"
            )
            set(RAWDOG_MSR16_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x16_arm64.o"
            )
            set(RAWDOG_MSR16_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftR16Index32x16_arm64.bin"
            )
            set(RAWDOG_MSR16_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftR16Index32x16_arm64.h"
            )
            set(RAWDOG_MSRX_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x8_arm64.s"
            )
            set(RAWDOG_MSRX_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x8_arm64.o"
            )
            set(RAWDOG_MSRX_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x8_arm64.bin"
            )
            set(RAWDOG_MSRX_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRXIndex32x8_arm64.h"
            )
            set(RAWDOG_MSRX16_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x8_arm64.s"
            )
            set(RAWDOG_MSRX16_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x8_arm64.o"
            )
            set(RAWDOG_MSRX16_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x8_arm64.bin"
            )
            set(RAWDOG_MSRX16_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX16Index32x8_arm64.h"
            )
            set(RAWDOG_MSRX_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x16_arm64.s"
            )
            set(RAWDOG_MSRX_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x16_arm64.o"
            )
            set(RAWDOG_MSRX_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRXIndex32x16_arm64.bin"
            )
            set(RAWDOG_MSRX_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRXIndex32x16_arm64.h"
            )
            set(RAWDOG_MSRX16_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x16_arm64.s"
            )
            set(RAWDOG_MSRX16_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x16_arm64.o"
            )
            set(RAWDOG_MSRX16_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMultiplyShiftRX16Index32x16_arm64.bin"
            )
            set(RAWDOG_MSRX16_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMultiplyShiftRX16Index32x16_arm64.h"
            )
            set(RAWDOG_M1_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x8_arm64.s"
            )
            set(RAWDOG_M1_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x8_arm64.o"
            )
            set(RAWDOG_M1_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x8_arm64.bin"
            )
            set(RAWDOG_M1_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RXIndex32x8_arm64.h"
            )
            set(RAWDOG_M1RX16_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x8_arm64.s"
            )
            set(RAWDOG_M1RX16_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x8_arm64.o"
            )
            set(RAWDOG_M1RX16_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x8_arm64.bin"
            )
            set(RAWDOG_M1RX16_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16Index32x8_arm64.h"
            )
            set(RAWDOG_M1_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x16_arm64.s"
            )
            set(RAWDOG_M1_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x16_arm64.o"
            )
            set(RAWDOG_M1_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RXIndex32x16_arm64.bin"
            )
            set(RAWDOG_M1_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RXIndex32x16_arm64.h"
            )
            set(RAWDOG_M1RX16_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x16_arm64.s"
            )
            set(RAWDOG_M1RX16_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x16_arm64.o"
            )
            set(RAWDOG_M1RX16_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate1RX16Index32x16_arm64.bin"
            )
            set(RAWDOG_M1RX16_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate1RX16Index32x16_arm64.h"
            )
            set(RAWDOG_M2_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x8_arm64.s"
            )
            set(RAWDOG_M2_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x8_arm64.o"
            )
            set(RAWDOG_M2_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x8_arm64.bin"
            )
            set(RAWDOG_M2_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXIndex32x8_arm64.h"
            )
            set(RAWDOG_M2RX16_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x8_arm64.s"
            )
            set(RAWDOG_M2RX16_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x8_arm64.o"
            )
            set(RAWDOG_M2RX16_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x8_arm64.bin"
            )
            set(RAWDOG_M2RX16_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Index32x8_arm64.h"
            )
            set(RAWDOG_M2_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x16_arm64.s"
            )
            set(RAWDOG_M2_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x16_arm64.o"
            )
            set(RAWDOG_M2_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RXIndex32x16_arm64.bin"
            )
            set(RAWDOG_M2_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RXIndex32x16_arm64.h"
            )
            set(RAWDOG_M2RX16_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x16_arm64.s"
            )
            set(RAWDOG_M2RX16_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x16_arm64.o"
            )
            set(RAWDOG_M2RX16_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate2RX16Index32x16_arm64.bin"
            )
            set(RAWDOG_M2RX16_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate2RX16Index32x16_arm64.h"
            )
            set(RAWDOG_M3_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXIndex32x8_arm64.s"
            )
            set(RAWDOG_M3_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXIndex32x8_arm64.o"
            )
            set(RAWDOG_M3_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXIndex32x8_arm64.bin"
            )
            set(RAWDOG_M3_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXIndex32x8_arm64.h"
            )
            set(RAWDOG_M3RX16_ARM64_X8_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Index32x8_arm64.s"
            )
            set(RAWDOG_M3RX16_ARM64_X8_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Index32x8_arm64.o"
            )
            set(RAWDOG_M3RX16_ARM64_X8_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Index32x8_arm64.bin"
            )
            set(RAWDOG_M3RX16_ARM64_X8_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Index32x8_arm64.h"
            )
            set(RAWDOG_M3_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RXIndex32x16_arm64.s"
            )
            set(RAWDOG_M3_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXIndex32x16_arm64.o"
            )
            set(RAWDOG_M3_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RXIndex32x16_arm64.bin"
            )
            set(RAWDOG_M3_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RXIndex32x16_arm64.h"
            )
            set(RAWDOG_M3RX16_ARM64_X16_ASM
                "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate3RX16Index32x16_arm64.s"
            )
            set(RAWDOG_M3RX16_ARM64_X16_OBJ
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Index32x16_arm64.o"
            )
            set(RAWDOG_M3RX16_ARM64_X16_BIN
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndexMulshrolate3RX16Index32x16_arm64.bin"
            )
            set(RAWDOG_M3RX16_ARM64_X16_HDR
                "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitRawDogMulshrolate3RX16Index32x16_arm64.h"
            )

            add_custom_command(
                OUTPUT ${RAWDOG_ARM64_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_ARM64_OBJ}"
                        "${RAWDOG_ARM64_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_ARM64_BIN}
                        "${RAWDOG_ARM64_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_ARM64_BIN}"
                        --output "${RAWDOG_ARM64_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR_arm64
                DEPENDS
                    "${RAWDOG_ARM64_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_ARM64_16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_ARM64_16_OBJ}"
                        "${RAWDOG_ARM64_16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_ARM64_16_BIN}
                        "${RAWDOG_ARM64_16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_ARM64_16_BIN}"
                        --output "${RAWDOG_ARM64_16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16_arm64
                DEPENDS
                    "${RAWDOG_ARM64_16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_ARM64_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSRX_ARM64_OBJ}"
                        "${RAWDOG_MSRX_ARM64_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSRX_ARM64_BIN}
                        "${RAWDOG_MSRX_ARM64_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_ARM64_BIN}"
                        --output "${RAWDOG_MSRX_ARM64_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX_arm64
                DEPENDS
                    "${RAWDOG_MSRX_ARM64_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_ARM64_16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSRX_ARM64_16_OBJ}"
                        "${RAWDOG_MSRX_ARM64_16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSRX_ARM64_16_BIN}
                        "${RAWDOG_MSRX_ARM64_16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_ARM64_16_BIN}"
                        --output "${RAWDOG_MSRX_ARM64_16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX16_arm64
                DEPENDS
                    "${RAWDOG_MSRX_ARM64_16_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1_ARM64_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M1_ARM64_OBJ}"
                        "${RAWDOG_M1_ARM64_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M1_ARM64_BIN}
                        "${RAWDOG_M1_ARM64_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1_ARM64_BIN}"
                        --output "${RAWDOG_M1_ARM64_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX_arm64
                DEPENDS
                    "${RAWDOG_M1_ARM64_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSR_ARM64_X4_OBJ}"
                        "${RAWDOG_MSR_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSR_ARM64_X4_BIN}
                        "${RAWDOG_MSR_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR_ARM64_X4_BIN}"
                        --output "${RAWDOG_MSR_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRIndex32x4_arm64
                DEPENDS
                    "${RAWDOG_MSR_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR16_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSR16_ARM64_X4_OBJ}"
                        "${RAWDOG_MSR16_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSR16_ARM64_X4_BIN}
                        "${RAWDOG_MSR16_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR16_ARM64_X4_BIN}"
                        --output "${RAWDOG_MSR16_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16Index32x4_arm64
                DEPENDS
                    "${RAWDOG_MSR16_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16 Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSRX_ARM64_X4_OBJ}"
                        "${RAWDOG_MSRX_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSRX_ARM64_X4_BIN}
                        "${RAWDOG_MSRX_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_ARM64_X4_BIN}"
                        --output "${RAWDOG_MSRX_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRXIndex32x4_arm64
                DEPENDS
                    "${RAWDOG_MSRX_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX16_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSRX16_ARM64_X4_OBJ}"
                        "${RAWDOG_MSRX16_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSRX16_ARM64_X4_BIN}
                        "${RAWDOG_MSRX16_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX16_ARM64_X4_BIN}"
                        --output "${RAWDOG_MSRX16_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX16Index32x4_arm64
                DEPENDS
                    "${RAWDOG_MSRX16_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX16 Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M1_ARM64_X4_OBJ}"
                        "${RAWDOG_M1_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M1_ARM64_X4_BIN}
                        "${RAWDOG_M1_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1_ARM64_X4_BIN}"
                        --output "${RAWDOG_M1_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RXIndex32x4_arm64
                DEPENDS
                    "${RAWDOG_M1_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M1RX16_ARM64_X4_OBJ}"
                        "${RAWDOG_M1RX16_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M1RX16_ARM64_X4_BIN}
                        "${RAWDOG_M1RX16_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_ARM64_X4_BIN}"
                        --output "${RAWDOG_M1RX16_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16Index32x4_arm64
                DEPENDS
                    "${RAWDOG_M1RX16_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16 Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M2_ARM64_X4_OBJ}"
                        "${RAWDOG_M2_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M2_ARM64_X4_BIN}
                        "${RAWDOG_M2_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_ARM64_X4_BIN}"
                        --output "${RAWDOG_M2_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXIndex32x4_arm64
                DEPENDS
                    "${RAWDOG_M2_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M2RX16_ARM64_X4_OBJ}"
                        "${RAWDOG_M2RX16_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M2RX16_ARM64_X4_BIN}
                        "${RAWDOG_M2RX16_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_ARM64_X4_BIN}"
                        --output "${RAWDOG_M2RX16_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Index32x4_arm64
                DEPENDS
                    "${RAWDOG_M2RX16_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M3_ARM64_X4_OBJ}"
                        "${RAWDOG_M3_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M3_ARM64_X4_BIN}
                        "${RAWDOG_M3_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_ARM64_X4_BIN}"
                        --output "${RAWDOG_M3_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXIndex32x4_arm64
                DEPENDS
                    "${RAWDOG_M3_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_ARM64_X4_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M3RX16_ARM64_X4_OBJ}"
                        "${RAWDOG_M3RX16_ARM64_X4_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M3RX16_ARM64_X4_BIN}
                        "${RAWDOG_M3RX16_ARM64_X4_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_ARM64_X4_BIN}"
                        --output "${RAWDOG_M3RX16_ARM64_X4_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Index32x4_arm64
                DEPENDS
                    "${RAWDOG_M3RX16_ARM64_X4_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 Index32x4 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSR_ARM64_X8_OBJ}"
                        "${RAWDOG_MSR_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSR_ARM64_X8_BIN}
                        "${RAWDOG_MSR_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR_ARM64_X8_BIN}"
                        --output "${RAWDOG_MSR_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRIndex32x8_arm64
                DEPENDS
                    "${RAWDOG_MSR_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR16_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSR16_ARM64_X8_OBJ}"
                        "${RAWDOG_MSR16_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSR16_ARM64_X8_BIN}
                        "${RAWDOG_MSR16_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR16_ARM64_X8_BIN}"
                        --output "${RAWDOG_MSR16_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16Index32x8_arm64
                DEPENDS
                    "${RAWDOG_MSR16_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16 Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_MSR_ARM64_X16_OBJ}"
                        "${RAWDOG_MSR_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSR_ARM64_X16_BIN}
                        "${RAWDOG_MSR_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR_ARM64_X16_BIN}"
                        --output "${RAWDOG_MSR_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRIndex32x16_arm64
                DEPENDS
                    "${RAWDOG_MSR_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR Index32x16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSR16_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_MSR16_ARM64_X16_OBJ}"
                        "${RAWDOG_MSR16_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSR16_ARM64_X16_BIN}
                        "${RAWDOG_MSR16_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSR16_ARM64_X16_BIN}"
                        --output "${RAWDOG_MSR16_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftR16Index32x16_arm64
                DEPENDS
                    "${RAWDOG_MSR16_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftR16 Index32x16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSRX_ARM64_X8_OBJ}"
                        "${RAWDOG_MSRX_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSRX_ARM64_X8_BIN}
                        "${RAWDOG_MSRX_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_ARM64_X8_BIN}"
                        --output "${RAWDOG_MSRX_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRXIndex32x8_arm64
                DEPENDS
                    "${RAWDOG_MSRX_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX16_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_MSRX16_ARM64_X8_OBJ}"
                        "${RAWDOG_MSRX16_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSRX16_ARM64_X8_BIN}
                        "${RAWDOG_MSRX16_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX16_ARM64_X8_BIN}"
                        --output "${RAWDOG_MSRX16_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX16Index32x8_arm64
                DEPENDS
                    "${RAWDOG_MSRX16_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX16 Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_MSRX_ARM64_X16_OBJ}"
                        "${RAWDOG_MSRX_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSRX_ARM64_X16_BIN}
                        "${RAWDOG_MSRX_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX_ARM64_X16_BIN}"
                        --output "${RAWDOG_MSRX_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRXIndex32x16_arm64
                DEPENDS
                    "${RAWDOG_MSRX_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX Index32x16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_MSRX16_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_MSRX16_ARM64_X16_OBJ}"
                        "${RAWDOG_MSRX16_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_MSRX16_ARM64_X16_BIN}
                        "${RAWDOG_MSRX16_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_MSRX16_ARM64_X16_BIN}"
                        --output "${RAWDOG_MSRX16_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMultiplyShiftRX16Index32x16_arm64
                DEPENDS
                    "${RAWDOG_MSRX16_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for MultiplyShiftRX16 Index32x16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_ARM64_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M1RX16_ARM64_OBJ}"
                        "${RAWDOG_M1RX16_ARM64_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M1RX16_ARM64_BIN}
                        "${RAWDOG_M1RX16_ARM64_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_ARM64_BIN}"
                        --output "${RAWDOG_M1RX16_ARM64_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16_arm64
                DEPENDS
                    "${RAWDOG_M1RX16_ARM64_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M1_ARM64_X8_OBJ}"
                        "${RAWDOG_M1_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M1_ARM64_X8_BIN}
                        "${RAWDOG_M1_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1_ARM64_X8_BIN}"
                        --output "${RAWDOG_M1_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RXIndex32x8_arm64
                DEPENDS
                    "${RAWDOG_M1_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M1RX16_ARM64_X8_OBJ}"
                        "${RAWDOG_M1RX16_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M1RX16_ARM64_X8_BIN}
                        "${RAWDOG_M1RX16_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_ARM64_X8_BIN}"
                        --output "${RAWDOG_M1RX16_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16Index32x8_arm64
                DEPENDS
                    "${RAWDOG_M1RX16_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16 Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_M1_ARM64_X16_OBJ}"
                        "${RAWDOG_M1_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M1_ARM64_X16_BIN}
                        "${RAWDOG_M1_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1_ARM64_X16_BIN}"
                        --output "${RAWDOG_M1_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RXIndex32x16_arm64
                DEPENDS
                    "${RAWDOG_M1_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX Index32x16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M1RX16_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_M1RX16_ARM64_X16_OBJ}"
                        "${RAWDOG_M1RX16_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M1RX16_ARM64_X16_BIN}
                        "${RAWDOG_M1RX16_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M1RX16_ARM64_X16_BIN}"
                        --output "${RAWDOG_M1RX16_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate1RX16Index32x16_arm64
                DEPENDS
                    "${RAWDOG_M1RX16_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate1RX16 Index32x16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_ARM64_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M2_ARM64_OBJ}"
                        "${RAWDOG_M2_ARM64_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M2_ARM64_BIN}
                        "${RAWDOG_M2_ARM64_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_ARM64_BIN}"
                        --output "${RAWDOG_M2_ARM64_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX_arm64
                DEPENDS
                    "${RAWDOG_M2_ARM64_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_ARM64_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M2RX16_ARM64_OBJ}"
                        "${RAWDOG_M2RX16_ARM64_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M2RX16_ARM64_BIN}
                        "${RAWDOG_M2RX16_ARM64_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_ARM64_BIN}"
                        --output "${RAWDOG_M2RX16_ARM64_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16_arm64
                DEPENDS
                    "${RAWDOG_M2RX16_ARM64_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_ARM64_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M3_ARM64_OBJ}"
                        "${RAWDOG_M3_ARM64_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M3_ARM64_BIN}
                        "${RAWDOG_M3_ARM64_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_ARM64_BIN}"
                        --output "${RAWDOG_M3_ARM64_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX_arm64
                DEPENDS
                    "${RAWDOG_M3_ARM64_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_ARM64_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M3RX16_ARM64_OBJ}"
                        "${RAWDOG_M3RX16_ARM64_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M3RX16_ARM64_BIN}
                        "${RAWDOG_M3RX16_ARM64_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_ARM64_BIN}"
                        --output "${RAWDOG_M3RX16_ARM64_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16_arm64
                DEPENDS
                    "${RAWDOG_M3RX16_ARM64_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M2_ARM64_X8_OBJ}"
                        "${RAWDOG_M2_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M2_ARM64_X8_BIN}
                        "${RAWDOG_M2_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_ARM64_X8_BIN}"
                        --output "${RAWDOG_M2_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXIndex32x8_arm64
                DEPENDS
                    "${RAWDOG_M2_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M2RX16_ARM64_X8_OBJ}"
                        "${RAWDOG_M2RX16_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M2RX16_ARM64_X8_BIN}
                        "${RAWDOG_M2RX16_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_ARM64_X8_BIN}"
                        --output "${RAWDOG_M2RX16_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Index32x8_arm64
                DEPENDS
                    "${RAWDOG_M2RX16_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_M2_ARM64_X16_OBJ}"
                        "${RAWDOG_M2_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M2_ARM64_X16_BIN}
                        "${RAWDOG_M2_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2_ARM64_X16_BIN}"
                        --output "${RAWDOG_M2_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RXIndex32x16_arm64
                DEPENDS
                    "${RAWDOG_M2_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX Index32x16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M2RX16_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_M2RX16_ARM64_X16_OBJ}"
                        "${RAWDOG_M2RX16_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M2RX16_ARM64_X16_BIN}
                        "${RAWDOG_M2RX16_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M2RX16_ARM64_X16_BIN}"
                        --output "${RAWDOG_M2RX16_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate2RX16Index32x16_arm64
                DEPENDS
                    "${RAWDOG_M2RX16_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate2RX16 Index32x16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M3_ARM64_X8_OBJ}"
                        "${RAWDOG_M3_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M3_ARM64_X8_BIN}
                        "${RAWDOG_M3_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_ARM64_X8_BIN}"
                        --output "${RAWDOG_M3_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXIndex32x8_arm64
                DEPENDS
                    "${RAWDOG_M3_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_ARM64_X8_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -c
                        -o "${RAWDOG_M3RX16_ARM64_X8_OBJ}"
                        "${RAWDOG_M3RX16_ARM64_X8_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M3RX16_ARM64_X8_BIN}
                        "${RAWDOG_M3RX16_ARM64_X8_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_ARM64_X8_BIN}"
                        --output "${RAWDOG_M3RX16_ARM64_X8_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Index32x8_arm64
                DEPENDS
                    "${RAWDOG_M3RX16_ARM64_X8_ASM}"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 Index32x8 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_M3_ARM64_X16_OBJ}"
                        "${RAWDOG_M3_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M3_ARM64_X16_BIN}
                        "${RAWDOG_M3_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3_ARM64_X16_BIN}"
                        --output "${RAWDOG_M3_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RXIndex32x16_arm64
                DEPENDS
                    "${RAWDOG_M3_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX Index32x16 (arm64)..."
                VERBATIM
            )

            add_custom_command(
                OUTPUT ${RAWDOG_M3RX16_ARM64_X16_HDR}
                COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                        -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                        -o "${RAWDOG_M3RX16_ARM64_X16_OBJ}"
                        "${RAWDOG_M3RX16_ARM64_X16_ASM}"
                COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                        --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${RAWDOG_M3RX16_ARM64_X16_BIN}
                        "${RAWDOG_M3RX16_ARM64_X16_OBJ}"
                COMMAND "${Python3_EXECUTABLE}"
                        "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        --input "${RAWDOG_M3RX16_ARM64_X16_BIN}"
                        --output "${RAWDOG_M3RX16_ARM64_X16_HDR}"
                        --symbol PerfectHashJitRawDogMulshrolate3RX16Index32x16_arm64
                DEPENDS
                    "${RAWDOG_M3RX16_ARM64_X16_ASM}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                    "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                COMMENT "Generating RawDog JIT blob for Mulshrolate3RX16 Index32x16 (arm64)..."
                VERBATIM
            )

            set(m4_arm64_asm "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndexMulshrolate4RX_arm64.s")
            foreach(assigned_bits IN ITEMS 16 32)
                if(assigned_bits EQUAL 16)
                    set(hash_name Mulshrolate4RX16)
                else()
                    set(hash_name Mulshrolate4RX)
                endif()
                foreach(batch IN ITEMS 1 4 8 8Neon 16)
                    set(key_count ${batch})
                    set(neon_flag)
                    if(batch STREQUAL "8Neon")
                        set(key_count 8)
                        set(neon_flag -DRAWDOG_NEON_X8)
                    endif()
                    if(key_count EQUAL 1)
                        set(variant "${hash_name}_arm64")
                    else()
                        set(variant "${hash_name}Index32x${batch}_arm64")
                    endif()
                    set(obj "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndex${variant}.o")
                    set(bin "${CMAKE_CURRENT_BINARY_DIR}/PerfectHashJitIndex${variant}.bin")
                    set(symbol "PerfectHashJitRawDog${variant}")
                    set(header "${CMAKE_CURRENT_BINARY_DIR}/${symbol}.h")
                    add_custom_command(
                        OUTPUT "${header}"
                        COMMAND ${RAWDOG_ARM64_ASSEMBLER}
                                -x assembler-with-cpp -I "${CMAKE_CURRENT_SOURCE_DIR}" -c
                                -DRAWDOG_FUNCTION=PerfectHashJitIndex${variant}
                                -DRAWDOG_KEY_COUNT=${key_count}
                                -DRAWDOG_ASSIGNED_BITS=${assigned_bits}
                                ${neon_flag} -o "${obj}" "${m4_arm64_asm}"
                        COMMAND ${PERFECTHASH_OBJCOPY_EXECUTABLE}
                                --dump-section=${RAWDOG_OBJCOPY_TEXT_SECTION}=${bin}
                                "${obj}"
                        COMMAND "${Python3_EXECUTABLE}"
                                "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                                --input "${bin}" --output "${header}" --symbol "${symbol}"
                        DEPENDS
                            "${m4_arm64_asm}"
                            "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashJitIndex32x16Arm64.inc"
                            "${PERFECTHASH_ROOT_DIR}/scripts/generate_rawdog_jit_header.py"
                        COMMENT "Generating RawDog JIT blob for ${variant}..."
                        VERBATIM
                    )
                    list(APPEND Private_Header_Files "${header}")
                endforeach()
            endforeach()

            list(APPEND Private_Header_Files
                 "${RAWDOG_ARM64_HDR}"
                 "${RAWDOG_ARM64_16_HDR}"
                 "${RAWDOG_MSRX_ARM64_HDR}"
                 "${RAWDOG_MSRX_ARM64_16_HDR}"
                 "${RAWDOG_MSR_ARM64_X4_HDR}"
                 "${RAWDOG_MSR16_ARM64_X4_HDR}"
                 "${RAWDOG_MSRX_ARM64_X4_HDR}"
                 "${RAWDOG_MSRX16_ARM64_X4_HDR}"
                 "${RAWDOG_M1_ARM64_X4_HDR}"
                 "${RAWDOG_M1RX16_ARM64_X4_HDR}"
                 "${RAWDOG_M2_ARM64_X4_HDR}"
                 "${RAWDOG_M2RX16_ARM64_X4_HDR}"
                 "${RAWDOG_M3_ARM64_X4_HDR}"
                 "${RAWDOG_M3RX16_ARM64_X4_HDR}"
                 "${RAWDOG_MSR_ARM64_X8_HDR}"
                 "${RAWDOG_MSR_ARM64_X16_HDR}"
                 "${RAWDOG_MSR16_ARM64_X8_HDR}"
                 "${RAWDOG_MSR16_ARM64_X16_HDR}"
                 "${RAWDOG_MSRX_ARM64_X8_HDR}"
                 "${RAWDOG_MSRX_ARM64_X16_HDR}"
                 "${RAWDOG_MSRX16_ARM64_X8_HDR}"
                 "${RAWDOG_MSRX16_ARM64_X16_HDR}"
                 "${RAWDOG_M1_ARM64_HDR}"
                 "${RAWDOG_M1RX16_ARM64_HDR}"
                 "${RAWDOG_M1_ARM64_X4_HDR}"
                 "${RAWDOG_M1RX16_ARM64_X4_HDR}"
                 "${RAWDOG_M1_ARM64_X8_HDR}"
                 "${RAWDOG_M1RX16_ARM64_X8_HDR}"
                 "${RAWDOG_M1_ARM64_X16_HDR}"
                 "${RAWDOG_M1RX16_ARM64_X16_HDR}"
                 "${RAWDOG_M2_ARM64_HDR}"
                 "${RAWDOG_M2RX16_ARM64_HDR}"
                 "${RAWDOG_M3_ARM64_HDR}"
                 "${RAWDOG_M3RX16_ARM64_HDR}"
                 "${RAWDOG_M2_ARM64_X4_HDR}"
                 "${RAWDOG_M2RX16_ARM64_X4_HDR}"
                 "${RAWDOG_M2_ARM64_X8_HDR}"
                 "${RAWDOG_M2RX16_ARM64_X8_HDR}"
                 "${RAWDOG_M2_ARM64_X16_HDR}"
                 "${RAWDOG_M2RX16_ARM64_X16_HDR}"
                 "${RAWDOG_M3_ARM64_X4_HDR}"
                 "${RAWDOG_M3RX16_ARM64_X4_HDR}"
                 "${RAWDOG_M3_ARM64_X8_HDR}"
                 "${RAWDOG_M3RX16_ARM64_X8_HDR}"
                 "${RAWDOG_M3_ARM64_X16_HDR}"
                 "${RAWDOG_M3RX16_ARM64_X16_HDR}")
        else()
            string(JOIN "/" _rawdog_missing_tools_str ${_rawdog_missing_tools})
            message(
                STATUS
                "RawDog JIT preassembled template blobs disabled "
                "(missing ${_rawdog_missing_tools_str}); using pure-C RawDog emitter."
            )
            set(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS OFF CACHE BOOL
                "RawDog JIT preassembled template blob availability" FORCE)
            unset(_rawdog_missing_tools_str)
        endif()
        unset(_rawdog_missing_tools)
    endif()
endif()
unset(_rawdog_has_python3)

source_group("Source Files" FILES ${Source_Files})

set(ALL_FILES
    ${Private_Header_Files}
    ${Private_Header_Files_28Auto-Generated29}
    ${Public_Header_Files}
    ${Source_Files}
)

set(ONLINE_SOURCE_FILES ${Source_Files})
list(FILTER ONLINE_SOURCE_FILES EXCLUDE REGEX "Chm01FileWork.*\\.c$")
list(FILTER ONLINE_SOURCE_FILES EXCLUDE REGEX "PerfectHash(File|Path|Directory)\\.c$")
list(FILTER ONLINE_SOURCE_FILES EXCLUDE REGEX "PerfectHashContext(BulkCreate|TableCreate)\\.c$")
list(FILTER ONLINE_SOURCE_FILES EXCLUDE REGEX "VCProjectFileChunks\\.c$")
list(APPEND ONLINE_SOURCE_FILES "Chm01FileWorkStub.c")
list(APPEND ONLINE_SOURCE_FILES "PerfectHashContextCreateStub.c")

set(ONLINE_CORE_SOURCE_FILES ${ONLINE_SOURCE_FILES})
list(FILTER ONLINE_CORE_SOURCE_FILES EXCLUDE REGEX "ChmOnline01\\.c$")

set(ONLINE_ALL_FILES
    ${Private_Header_Files}
    ${Private_Header_Files_28Auto-Generated29}
    ${Public_Header_Files}
    ${ONLINE_SOURCE_FILES}
)

set(ONLINE_CORE_ALL_FILES
    ${Private_Header_Files}
    ${Private_Header_Files_28Auto-Generated29}
    ${Public_Header_Files}
    ${ONLINE_CORE_SOURCE_FILES}
)

set(LLVM_SOURCE_FILES
    "ChmOnline01.c"
)
if(WIN32)
    list(APPEND LLVM_SOURCE_FILES "PerfectHashLLVM.def")
endif()

if(PERFECTHASH_IS_LINUX AND PERFECTHASH_ARCH_X86_64)
    #
    # Only AVX2 is enabled for the whole file; the AVX-512 routines enable
    # their extensions per function (see PH_TARGET_AVX512 in GraphAvx.c), so
    # the AVX2 routines stay runnable on processors without AVX-512.
    #
    set_source_files_properties(
        "GraphAvx.c"
        PROPERTIES
        COMPILE_OPTIONS "-mavx2"
    )
endif()

set(PERFECTHASH_HAS_ARM64_SVE2_BITPERM FALSE CACHE INTERNAL "SVE2 BitPerm kernel compiled" FORCE)
if(PERFECTHASH_ARCH_ARM64 AND NOT PERFECTHASH_IS_MAC)
    if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
        set(_ph_sve2_kernel_flags "")
        set(_ph_sve2_native_arch_flag "")
    elseif(CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        set(_ph_sve2_kernel_flags "/clang:-march=armv8-a+sve2-bitperm" "/clang:-msve-vector-bits=scalable")
        set(_ph_sve2_native_arch_flag "/clang:-march=native")
    else()
        set(_ph_sve2_kernel_flags "-march=armv8-a+sve2-bitperm" "-msve-vector-bits=scalable")
        set(_ph_sve2_native_arch_flag "-march=native")
    endif()
    set(_ph_try_configs "")
    if(CMAKE_CONFIGURATION_TYPES)
        set(_ph_try_configs ${CMAKE_CONFIGURATION_TYPES})
    elseif(CMAKE_BUILD_TYPE)
        set(_ph_try_configs "${CMAKE_BUILD_TYPE}")
    else()
        set(_ph_try_configs "__NOCONFIG__")
    endif()

    set(_ph_sve2_cfg_flags_sig "")
    foreach(_ph_cfg IN LISTS _ph_try_configs)
        if("${_ph_cfg}" STREQUAL "__NOCONFIG__")
            string(APPEND _ph_sve2_cfg_flags_sig "|noconfig")
        else()
            string(TOUPPER "${_ph_cfg}" _ph_cfg_upper)
            string(APPEND _ph_sve2_cfg_flags_sig "|${_ph_cfg}=${CMAKE_C_FLAGS_${_ph_cfg_upper}}")
            unset(_ph_cfg_upper)
        endif()
    endforeach()
    foreach(_ph_plat_var IN LISTS CMAKE_TRY_COMPILE_PLATFORM_VARIABLES)
        if(DEFINED ${_ph_plat_var})
            string(APPEND _ph_sve2_cfg_flags_sig "|plat:${_ph_plat_var}=${${_ph_plat_var}}")
        endif()
    endforeach()

    string(CONCAT _ph_sve2_probe_code
        "#include <arm_sve.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "uint64_t PhProbeSve2BitPerm(const uint64_t *Keys64, size_t Count, uint64_t Mask, uint32_t *Dest32);\n"
        "uint64_t PhProbeSve2BitPerm(const uint64_t *Keys64, size_t Count, uint64_t Mask, uint32_t *Dest32) {\n"
        "    size_t Lanes64 = (size_t)svcntd();\n"
        "    size_t Lanes32 = (size_t)svcntw();\n"
        "    svbool_t PgAll64 = svptrue_b64();\n"
        "    svbool_t PgAll32 = svptrue_b32();\n"
        "    svuint64_t MaskVec = svdup_n_u64(Mask);\n"
        "    svuint64_t ScalarVec;\n"
        "    svuint64_t ScalarExt;\n"
        "    if (Count >= Lanes64 * 2) {\n"
        "        svuint64_t Vec0 = svld1_u64(PgAll64, Keys64);\n"
        "        svuint64_t Vec1 = svld1_u64(PgAll64, Keys64 + Lanes64);\n"
        "        svuint64_t Ext0 = svbext_u64(Vec0, MaskVec);\n"
        "        svuint64_t Ext1 = svbext_u64(Vec1, MaskVec);\n"
        "        svuint32_t Pack = svuzp1_u32(svreinterpret_u32_u64(Ext0), svreinterpret_u32_u64(Ext1));\n"
        "        svst1_u32(PgAll32, Dest32, Pack);\n"
        "    }\n"
        "    if (Lanes32 > 0 && Count > 0) {\n"
        "        svbool_t PgTail = svwhilelt_b64_u64((uint64_t)0, (uint64_t)Count);\n"
        "        svuint64_t VecTail = svld1_u64(PgTail, Keys64);\n"
        "        svuint64_t ExtTail = svbext_u64(VecTail, MaskVec);\n"
        "        svst1w_u64(PgTail, Dest32, ExtTail);\n"
        "    }\n"
        "    ScalarVec = svdup_n_u64(Mask);\n"
        "    ScalarExt = svbext_n_u64(ScalarVec, Mask);\n"
        "    return svlastb_u64(svptrue_pat_b64(SV_VL1), ScalarExt);\n"
        "}\n"
    )
    string(SHA256 _ph_sve2_probe_code_sha256 "${_ph_sve2_probe_code}")
    string(SHA256 _ph_sve2_env_sha256
        "$ENV{INCLUDE}|$ENV{EXTERNAL_INCLUDE}|$ENV{CL}|$ENV{_CL_}|$ENV{CPATH}|$ENV{C_INCLUDE_PATH}|$ENV{PATH}"
    )

    set(_ph_sve2_probe_fingerprint
        "${CMAKE_C_COMPILER}|${CMAKE_C_COMPILER_ARG1}|${CMAKE_C_COMPILER_LAUNCHER}|${CMAKE_C_COMPILER_TARGET}|${CMAKE_C_COMPILER_EXTERNAL_TOOLCHAIN}|${CMAKE_C_STANDARD_INCLUDE_DIRECTORIES}|${CMAKE_C_STANDARD_LIBRARIES}|${CMAKE_SYSROOT}|${CMAKE_SYSROOT_COMPILE}|${CMAKE_SYSROOT_LINK}|${CMAKE_C_FLAGS}|${CMAKE_BUILD_TYPE}|${CMAKE_CONFIGURATION_TYPES}|${PERFECTHASH_ENABLE_NATIVE_ARCH}|${_ph_sve2_kernel_flags}|probe:${_ph_sve2_probe_code_sha256}|env:${_ph_sve2_env_sha256}${_ph_sve2_cfg_flags_sig}"
    )
    unset(_ph_sve2_env_sha256)
    unset(_ph_sve2_probe_code_sha256)
    unset(_ph_sve2_cfg_flags_sig)
    if(NOT "${_PERFECTHASH_SVE2_PROBE_FINGERPRINT}" STREQUAL "${_ph_sve2_probe_fingerprint}")
        unset(PERFECTHASH_COMPILER_SUPPORTS_SVE2_BITPERM CACHE)
        set(_PERFECTHASH_SVE2_PROBE_FINGERPRINT
            "${_ph_sve2_probe_fingerprint}"
            CACHE INTERNAL
            "Fingerprint of effective flags for SVE2 BitPerm CMake probes"
            FORCE
        )
    endif()
    unset(_ph_sve2_probe_fingerprint)

    set_source_files_properties(
        "Downsize64Sve2.c"
        PROPERTIES
        COMPILE_OPTIONS ""
    )

    if(NOT DEFINED PERFECTHASH_COMPILER_SUPPORTS_SVE2_BITPERM)
        set(_ph_sve2_probe_root "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/ph_sve2_bitperm_probe")
        set(_ph_sve2_probe_src "${_ph_sve2_probe_root}/src")
        set(_ph_sve2_probe_bin "${_ph_sve2_probe_root}/build")
        file(REMOVE_RECURSE "${_ph_sve2_probe_root}")
        file(MAKE_DIRECTORY "${_ph_sve2_probe_src}")
        file(WRITE "${_ph_sve2_probe_src}/sve2_probe.c" "${_ph_sve2_probe_code}")
        file(WRITE "${_ph_sve2_probe_root}/probe_plat_vars.cmake"
            "# Auto-generated platform variables for SVE2 try_compile probe\n"
        )
        foreach(_ph_plat_var IN ITEMS CMAKE_C_COMPILER_ARG1 CMAKE_C_COMPILER_LAUNCHER CMAKE_C_STANDARD_INCLUDE_DIRECTORIES CMAKE_C_STANDARD_LIBRARIES CMAKE_CONFIGURATION_TYPES ${CMAKE_TRY_COMPILE_PLATFORM_VARIABLES})
            if(DEFINED ${_ph_plat_var})
                if("${${_ph_plat_var}}" MATCHES "\\$<TARGET_")
                    continue()
                endif()
                string(REPLACE "\\" "\\\\" _ph_plat_val "${${_ph_plat_var}}")
                string(REPLACE "\"" "\\\"" _ph_plat_val "${_ph_plat_val}")
                string(REPLACE "$" "\\$" _ph_plat_val "${_ph_plat_val}")
                file(APPEND "${_ph_sve2_probe_root}/probe_plat_vars.cmake"
                    "set(${_ph_plat_var} \"${_ph_plat_val}\" CACHE STRING \"\" FORCE)\n"
                )
                unset(_ph_plat_val)
            endif()
        endforeach()
        file(WRITE "${_ph_sve2_probe_src}/CMakeLists.txt"
            "cmake_minimum_required(VERSION 3.20)\n"
            "if(DEFINED PH_PROBE_CFG_CACHE AND EXISTS \"\${PH_PROBE_CFG_CACHE}\")\n"
            "    include(\"\${PH_PROBE_CFG_CACHE}\")\n"
            "endif()\n"
            "project(PhSve2Probe LANGUAGES C)\n"
            "add_library(ph_sve2_probe OBJECT sve2_probe.c)\n"
            "if(PH_ENABLE_NATIVE_ARCH AND NOT \"${_ph_sve2_native_arch_flag}\" STREQUAL \"\")\n"
            "    target_compile_options(ph_sve2_probe PRIVATE \"${_ph_sve2_native_arch_flag}\")\n"
            "endif()\n"
            "if(NOT \"${_ph_sve2_kernel_flags}\" STREQUAL \"\")\n"
            "    set_source_files_properties(sve2_probe.c PROPERTIES\n"
            "        COMPILE_OPTIONS \"${_ph_sve2_kernel_flags}\"\n"
            "    )\n"
            "endif()\n"
        )
        set(_ph_saved_try_cfg "${CMAKE_TRY_COMPILE_CONFIGURATION}")
        set(_ph_had_try_plat_vars FALSE)
        if(DEFINED CMAKE_TRY_COMPILE_PLATFORM_VARIABLES)
            set(_ph_had_try_plat_vars TRUE)
            set(_ph_saved_try_plat_vars ${CMAKE_TRY_COMPILE_PLATFORM_VARIABLES})
            set(_ph_filtered_try_plat_vars "")
            foreach(_ph_tpv IN LISTS CMAKE_TRY_COMPILE_PLATFORM_VARIABLES)
                if(DEFINED ${_ph_tpv} AND "${${_ph_tpv}}" MATCHES "\\$<TARGET_")
                    continue()
                endif()
                list(APPEND _ph_filtered_try_plat_vars "${_ph_tpv}")
            endforeach()
            set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES "${_ph_filtered_try_plat_vars}")
            unset(_ph_filtered_try_plat_vars)
            unset(_ph_tpv)
        endif()
        set(_ph_all_configs_ok TRUE)
        foreach(_ph_cfg IN LISTS _ph_try_configs)
            set(_ph_cfg_cache_file "${_ph_sve2_probe_root}/probe_cache_${_ph_cfg}.cmake")
            file(TO_CMAKE_PATH "${_ph_cfg_cache_file}" _ph_cfg_cache_cmake)
            file(READ "${_ph_sve2_probe_root}/probe_plat_vars.cmake" _ph_plat_base_txt)
            file(WRITE "${_ph_cfg_cache_file}" "${_ph_plat_base_txt}")
            unset(_ph_plat_base_txt)
            set(_ph_cflag_vars CMAKE_C_FLAGS)
            if(NOT "${_ph_cfg}" STREQUAL "__NOCONFIG__")
                string(TOUPPER "${_ph_cfg}" _ph_cfg_upper)
                list(APPEND _ph_cflag_vars "CMAKE_C_FLAGS_${_ph_cfg_upper}")
            endif()
            foreach(_ph_cflag_var IN LISTS _ph_cflag_vars)
                if(DEFINED ${_ph_cflag_var})
                    string(REPLACE "\\" "\\\\" _ph_cflag_esc "${${_ph_cflag_var}}")
                    string(REPLACE "\"" "\\\"" _ph_cflag_esc "${_ph_cflag_esc}")
                    string(REPLACE "$" "\\$" _ph_cflag_esc "${_ph_cflag_esc}")
                    file(APPEND "${_ph_cfg_cache_file}"
                        "set(${_ph_cflag_var} \"${_ph_cflag_esc}\" CACHE STRING \"\" FORCE)\n"
                    )
                    unset(_ph_cflag_esc)
                endif()
            endforeach()
            unset(_ph_cflag_vars)
            if("${_ph_cfg}" STREQUAL "__NOCONFIG__")
                file(APPEND "${_ph_cfg_cache_file}"
                    "set(CMAKE_BUILD_TYPE \"\" CACHE STRING \"\" FORCE)\n"
                )
                unset(CMAKE_TRY_COMPILE_CONFIGURATION)
            else()
                set(CMAKE_TRY_COMPILE_CONFIGURATION "${_ph_cfg}")
            endif()
            unset(_ph_sve2_cfg_ok CACHE)
            unset(_ph_sve2_cfg_ok)
            set(_ph_try_cmake_flags
                "-DPH_PROBE_CFG_CACHE=${_ph_cfg_cache_cmake}"
                "-DPH_ENABLE_NATIVE_ARCH=${PERFECTHASH_ENABLE_NATIVE_ARCH}"
                "-DCMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}"
                "-DCMAKE_SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR}"
            )
            unset(_ph_cfg_cache_cmake)
            unset(_ph_cfg_cache_file)
            if(DEFINED CMAKE_C_COMPILER_TARGET AND NOT "${CMAKE_C_COMPILER_TARGET}" STREQUAL "")
                list(APPEND _ph_try_cmake_flags "-DCMAKE_C_COMPILER_TARGET=${CMAKE_C_COMPILER_TARGET}")
            endif()
            if(DEFINED CMAKE_SYSROOT AND NOT "${CMAKE_SYSROOT}" STREQUAL "")
                list(APPEND _ph_try_cmake_flags "-DCMAKE_SYSROOT=${CMAKE_SYSROOT}")
            endif()
            if(DEFINED CMAKE_SYSROOT_COMPILE AND NOT "${CMAKE_SYSROOT_COMPILE}" STREQUAL "")
                list(APPEND _ph_try_cmake_flags "-DCMAKE_SYSROOT_COMPILE=${CMAKE_SYSROOT_COMPILE}")
            endif()
            if(DEFINED CMAKE_SYSROOT_LINK AND NOT "${CMAKE_SYSROOT_LINK}" STREQUAL "")
                list(APPEND _ph_try_cmake_flags "-DCMAKE_SYSROOT_LINK=${CMAKE_SYSROOT_LINK}")
            endif()
            if(DEFINED CMAKE_C_COMPILER_EXTERNAL_TOOLCHAIN AND NOT "${CMAKE_C_COMPILER_EXTERNAL_TOOLCHAIN}" STREQUAL "")
                list(APPEND _ph_try_cmake_flags "-DCMAKE_C_COMPILER_EXTERNAL_TOOLCHAIN=${CMAKE_C_COMPILER_EXTERNAL_TOOLCHAIN}")
            endif()
            if(NOT CMAKE_CONFIGURATION_TYPES)
                if("${_ph_cfg}" STREQUAL "__NOCONFIG__")
                    list(APPEND _ph_try_cmake_flags "-DCMAKE_BUILD_TYPE=")
                else()
                    list(APPEND _ph_try_cmake_flags "-DCMAKE_BUILD_TYPE=${_ph_cfg}")
                endif()
            endif()
            cmake_policy(PUSH)
            if(POLICY CMP0137)
                cmake_policy(SET CMP0137 NEW)
            endif()
            try_compile(
                _ph_sve2_cfg_ok
                "${_ph_sve2_probe_bin}_${_ph_cfg}"
                "${_ph_sve2_probe_src}"
                PhSve2Probe
                ph_sve2_probe
                CMAKE_FLAGS ${_ph_try_cmake_flags}
            )
            cmake_policy(POP)
            unset(_ph_try_cmake_flags)
            unset(_ph_cfg_upper)
            if(NOT _ph_sve2_cfg_ok)
                set(_ph_all_configs_ok FALSE)
                break()
            endif()
        endforeach()
        if(_ph_had_try_plat_vars)
            set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES "${_ph_saved_try_plat_vars}")
            unset(_ph_saved_try_plat_vars)
        endif()
        unset(_ph_had_try_plat_vars)
        if("${_ph_saved_try_cfg}" STREQUAL "")
            unset(CMAKE_TRY_COMPILE_CONFIGURATION)
        else()
            set(CMAKE_TRY_COMPILE_CONFIGURATION "${_ph_saved_try_cfg}")
        endif()
        set(PERFECTHASH_COMPILER_SUPPORTS_SVE2_BITPERM
            "${_ph_all_configs_ok}"
            CACHE INTERNAL
            "Whether C compiler supports ARM64 SVE2 BitPerm kernel across active configs"
            FORCE
        )
        unset(_ph_sve2_cfg_ok CACHE)
        unset(_ph_sve2_cfg_ok)
        unset(_ph_all_configs_ok)
        unset(_ph_saved_try_cfg)
        unset(_ph_sve2_probe_bin)
        unset(_ph_sve2_probe_src)
        unset(_ph_sve2_probe_root)
    endif()
    unset(_ph_sve2_probe_code)
    unset(_ph_try_configs)

    if(PERFECTHASH_COMPILER_SUPPORTS_SVE2_BITPERM)
        add_compile_definitions(PH_HAS_ARM64_SVE2_BITPERM=1)
        set(PERFECTHASH_HAS_ARM64_SVE2_BITPERM TRUE CACHE INTERNAL "SVE2 BitPerm kernel compiled" FORCE)
        if(NOT "${_ph_sve2_kernel_flags}" STREQUAL "")
            set_source_files_properties(
                "Downsize64Sve2.c"
                PROPERTIES
                COMPILE_OPTIONS "${_ph_sve2_kernel_flags}"
            )
        endif()
    endif()
    unset(_ph_sve2_kernel_flags)
    unset(_ph_sve2_native_arch_flag)
endif()

option(
    PERFECTHASH_REQUIRE_ARM64_SVE2_BITPERM_BUILD
    "Fail CMake configure/test if ARM64 SVE2 BitPerm accelerated code cannot be compiled"
    OFF
)
if(PERFECTHASH_REQUIRE_ARM64_SVE2_BITPERM_BUILD AND
   NOT PERFECTHASH_HAS_ARM64_SVE2_BITPERM)
    message(FATAL_ERROR
        "PERFECTHASH_REQUIRE_ARM64_SVE2_BITPERM_BUILD=ON, but the active "
        "compiler configuration did not enable ARM64 SVE2 BitPerm support."
    )
endif()

if(WIN32)
    list(
        APPEND ALL_FILES
        ${Resource_Files}
    )

    list(
        APPEND ALL_FILES
        ${Assembly_Source_Files}
    )

    set(PERFECTHASH_ERRORS_HEADER
        "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashErrors.h"
    )
    set(PERFECTHASH_ERRORS_BIN
        "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashErrors_English.bin"
    )
    set(PERFECTHASH_ERRORS_DBG
        "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashErrors.dbg"
    )
    set(PERFECTHASH_ERRORS_RC_INPUTS
        "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashErrors.rc"
        ${PERFECTHASH_ERRORS_BIN}
        "${CMAKE_CURRENT_SOURCE_DIR}/PerfectHashErrorsTEMP.BIN"
    )

    add_custom_command(
        OUTPUT ${PERFECTHASH_ERRORS_HEADER}
               "${PERFECTHASH_ROOT_DIR}/include/PerfectHash/PerfectHashEvents.h"
        COMMAND mc.exe -v -o -c -b -h "${PERFECTHASH_ROOT_DIR}/include/PerfectHash" -x .
                -km PerfectHashEvents.man PerfectHashErrors.mc
        BYPRODUCTS ${PERFECTHASH_ERRORS_RC_INPUTS} ${PERFECTHASH_ERRORS_DBG}
        DEPENDS PerfectHashErrors.mc PerfectHashEvents.man
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Compiling PerfectHashErrors.mc and PerfectHashEvents.man..."
    )

    # rc.exe embeds what mc.exe writes. Without this, a build that runs mc.exe
    # links the previous message table and only the next build picks it up.
    set_source_files_properties(
        "PerfectHash.rc"
        PROPERTIES
        OBJECT_DEPENDS "${PERFECTHASH_ERRORS_RC_INPUTS}"
    )

    add_custom_target(PerfectHashResources ALL DEPENDS ${PERFECTHASH_ERRORS_HEADER})
    set_property(
        TARGET PerfectHashResources
        PROPERTY SOURCES
        "${PERFECTHASH_ERRORS_HEADER}"
        "PerfectHashErrors.mc"
        "PerfectHashEvents.man"
    )
endif()

add_library(${target} SHARED ${ALL_FILES})

# Generated Linux/macOS message table header and RawDog blobs live in the build dir.
if(PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC OR PERFECTHASH_HAS_RAWDOG_JIT OR
   PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# ###############################################################################
# Target
# ###############################################################################
set_property(TARGET ${target} PROPERTY PERFECTHASH_SKIP_RUNTIME_LIBS TRUE)
perfecthash_apply_common_settings(${target})

# ###############################################################################
# Compile definitions
# ###############################################################################
target_compile_definitions(
    ${target}
    PRIVATE
    "_PERFECT_HASH_INTERNAL_BUILD"
    "PERFECT_HASH_ONLINE_RAWDOG_BUILD"
    "PERFECT_HASH_ONLINE_JIT_BUILD"
    "PH_USE_LLVMLIB"
)

if(PERFECTHASH_HAS_RAWDOG_JIT)
    target_compile_definitions(
        ${target}
        PRIVATE
        "PH_HAS_RAWDOG_JIT"
    )
    if(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS)
        target_compile_definitions(
            ${target}
            PRIVATE
            "PH_HAS_RAWDOG_JIT_BLOBS"
        )
        if(PERFECTHASH_IS_WINDOWS AND PERFECTHASH_ARCH_X86_64)
            target_compile_definitions(
                ${target}
                PRIVATE
                "PH_RAWDOG_MSR_ONLY"
            )
        endif()
    endif()
    if(PERFECTHASH_ARCH_X86_64)
        target_compile_definitions(
            ${target}
            PRIVATE
            "PH_RAWDOG_X64"
        )
    elseif(PERFECTHASH_ARCH_ARM64)
        target_compile_definitions(
            ${target}
            PRIVATE
            "PH_RAWDOG_ARM64"
        )
    endif()
endif()

# ###############################################################################
# Compile and link options
# ###############################################################################

# ###############################################################################
# Dependencies
# ###############################################################################

# Link with other targets.
if(PERFECTHASH_ENABLE_PENTER)
    target_link_libraries(${target} PUBLIC FunctionHook)
endif()


if(TARGET PerfectHashAsm)
    add_dependencies(${target} PerfectHashAsm)
    set(ADDITIONAL_LIBRARY_DEPENDENCIES PerfectHashAsm)
    target_link_libraries(${target} PUBLIC "${ADDITIONAL_LIBRARY_DEPENDENCIES}")
    target_compile_definitions(${target} PRIVATE "PH_HAS_PERFECTHASH_ASM")
endif()

if(MSVC)
    target_link_libraries(
        ${target}
        PRIVATE
        $<$<CONFIG:Debug>:vcruntimed>
        $<$<NOT:$<CONFIG:Debug>>:vcruntime>
        $<$<CONFIG:Debug>:ucrtd>
        $<$<CONFIG:Debug>:msvcrtd>
        $<$<NOT:$<CONFIG:Debug>>:ucrt>
    )
endif()

if(WIN32)
    add_dependencies(${target} PerfectHashResources)
endif()

set(online_target PerfectHashOnline)
set(online_static_target PerfectHashOnlineStatic)
set(online_core_target PerfectHashOnlineCore)
set(online_core_static_target PerfectHashOnlineCoreStatic)

add_library(${online_target} SHARED ${ONLINE_ALL_FILES})
add_library(${online_static_target} STATIC ${ONLINE_ALL_FILES})
set_target_properties(
    ${online_static_target}
    PROPERTIES
    OUTPUT_NAME PerfectHashOnline
)

add_library(${online_core_target} SHARED ${ONLINE_CORE_ALL_FILES})
add_library(${online_core_static_target} STATIC ${ONLINE_CORE_ALL_FILES})
set_target_properties(
    ${online_core_static_target}
    PROPERTIES
    OUTPUT_NAME PerfectHashOnlineCore
)

set(llvm_target PerfectHashLLVM)

if(PERFECTHASH_HAS_LLVM)
    add_library(${llvm_target} SHARED ${LLVM_SOURCE_FILES})
    # A legacy host must fail lookup before passing its private table layout.
    # Only the loadable plugin uses these versioned names.
    target_compile_definitions(${llvm_target} PRIVATE
        PerfectHashTableCompileJit=PerfectHashTableCompileJitV1
        PerfectHashTableJitRundown=PerfectHashTableJitRundownV1
        PerfectHashTableCompileHashJit=PerfectHashTableCompileHashJitV1
        PerfectHashTableHashJitRundown=PerfectHashTableHashJitRundownV1)
    # Online clients load this plugin on demand, including in a subproject
    # where only the downstream client's link dependencies are built.
    foreach(ph_library ${online_target} ${online_static_target} ${online_core_target} ${online_core_static_target})
        add_dependencies(${ph_library} ${llvm_target})
    endforeach()
    if(PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC)
        # With a static archive, dlopen runs from the consumer binary. Resolve
        # the plugin directory from the active build or imported package target.
        foreach(ph_archive ${online_static_target} ${online_core_static_target})
            target_link_options(${ph_archive} INTERFACE
                "LINKER:-rpath,$<TARGET_FILE_DIR:PerfectHash::${llvm_target}>")
        endforeach()
    endif()
endif()

if(PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC)
    if(PERFECTHASH_IS_MAC)
        set(ph_sibling_rpath "@loader_path")
    else()
        set(ph_sibling_rpath "$ORIGIN")
    endif()
    # The calling libraries load the LLVM plugin from their own directory,
    # including under multiarch lib directories.
    foreach(ph_library ${target} ${online_target} ${online_core_target})
        if(TARGET ${ph_library})
            set_property(TARGET ${ph_library} APPEND PROPERTY BUILD_RPATH "${ph_sibling_rpath}")
            set_property(TARGET ${ph_library} PROPERTY INSTALL_RPATH "${ph_sibling_rpath}")
        endif()
    endforeach()
endif()

if(PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS)
    foreach(ph_error_target
            ${target}
            ${online_target}
            ${online_static_target}
            ${online_core_target}
            ${online_core_static_target}
            ${llvm_target})
        if(TARGET ${ph_error_target})
            target_compile_definitions(
                ${ph_error_target}
                PRIVATE
                "PH_HAS_EMBEDDED_ERROR_STRINGS"
            )
        endif()
    endforeach()
endif()

# Keep default ALL builds lean. Profile defaults stay optimized for top-level
# builds, and dependency/subproject builds only compile targets that are
# explicitly linked by the consumer.
set(PERFECTHASH_EXCLUDE_FROM_ALL_TARGETS)
if(PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-rawdog-jit")
    list(
        APPEND PERFECTHASH_EXCLUDE_FROM_ALL_TARGETS
        ${target}
        ${online_target}
        ${online_static_target}
        ${online_core_static_target}
    )
    if(TARGET ${llvm_target})
        list(APPEND PERFECTHASH_EXCLUDE_FROM_ALL_TARGETS ${llvm_target})
    endif()
elseif(PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-rawdog-and-llvm-jit" OR
       PERFECTHASH_BUILD_PROFILE_NORMALIZED STREQUAL "online-llvm-jit")
    list(
        APPEND PERFECTHASH_EXCLUDE_FROM_ALL_TARGETS
        ${online_target}
        ${online_static_target}
        ${online_core_static_target}
    )
endif()

if(NOT PERFECTHASH_IS_TOP_LEVEL_PROJECT)
    list(
        APPEND PERFECTHASH_EXCLUDE_FROM_ALL_TARGETS
        ${target}
        ${online_target}
        ${online_static_target}
        ${online_core_target}
        ${online_core_static_target}
    )
    if(TARGET ${llvm_target})
        list(APPEND PERFECTHASH_EXCLUDE_FROM_ALL_TARGETS ${llvm_target})
    endif()
endif()

list(REMOVE_DUPLICATES PERFECTHASH_EXCLUDE_FROM_ALL_TARGETS)
foreach(ph_exclude_target ${PERFECTHASH_EXCLUDE_FROM_ALL_TARGETS})
    if(TARGET ${ph_exclude_target})
        set_property(TARGET ${ph_exclude_target} PROPERTY EXCLUDE_FROM_ALL TRUE)
    endif()
endforeach()

if(WIN32)
    add_dependencies(${online_target} PerfectHashResources)
    add_dependencies(${online_static_target} PerfectHashResources)
    add_dependencies(${online_core_target} PerfectHashResources)
    add_dependencies(${online_core_static_target} PerfectHashResources)
    if(TARGET ${llvm_target})
        add_dependencies(${llvm_target} PerfectHashResources)
    endif()
endif()

# Generated Linux message table header and RawDog blobs live in the build dir.
if(PERFECTHASH_IS_LINUX OR PERFECTHASH_IS_MAC OR PERFECTHASH_HAS_RAWDOG_JIT OR
   PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS)
    target_include_directories(${online_target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_include_directories(${online_static_target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_include_directories(${online_core_target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_include_directories(${online_core_static_target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    if(TARGET ${llvm_target})
        target_include_directories(${llvm_target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
endif()

set_property(TARGET ${online_target} PROPERTY PERFECTHASH_SKIP_RUNTIME_LIBS TRUE)
set_property(TARGET ${online_static_target} PROPERTY PERFECTHASH_SKIP_RUNTIME_LIBS TRUE)
set_property(TARGET ${online_core_target} PROPERTY PERFECTHASH_SKIP_RUNTIME_LIBS TRUE)
set_property(TARGET ${online_core_static_target} PROPERTY PERFECTHASH_SKIP_RUNTIME_LIBS TRUE)
perfecthash_apply_common_settings(${online_target})
perfecthash_apply_common_settings(${online_static_target})
perfecthash_apply_common_settings(${online_core_target})
perfecthash_apply_common_settings(${online_core_static_target})

if(TARGET ${llvm_target})
    set_property(TARGET ${llvm_target} PROPERTY PERFECTHASH_SKIP_RUNTIME_LIBS TRUE)
    perfecthash_apply_common_settings(${llvm_target})
endif()

foreach(ph_online_target ${online_target} ${online_static_target})
    target_compile_definitions(
        ${ph_online_target}
        PRIVATE
        "_PERFECT_HASH_INTERNAL_BUILD"
        "PH_ONLINE_ONLY"
        "PH_USE_LLVMLIB"
    )
    if(PERFECTHASH_HAS_RAWDOG_JIT)
        target_compile_definitions(
            ${ph_online_target}
            PRIVATE
            "PH_HAS_RAWDOG_JIT"
        )
        if(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS)
            target_compile_definitions(
                ${ph_online_target}
                PRIVATE
                "PH_HAS_RAWDOG_JIT_BLOBS"
            )
            if(PERFECTHASH_IS_WINDOWS AND PERFECTHASH_ARCH_X86_64)
                target_compile_definitions(
                    ${ph_online_target}
                    PRIVATE
                    "PH_RAWDOG_MSR_ONLY"
                )
            endif()
        endif()
        if(PERFECTHASH_ARCH_X86_64)
            target_compile_definitions(
                ${ph_online_target}
                PRIVATE
                "PH_RAWDOG_X64"
            )
        elseif(PERFECTHASH_ARCH_ARM64)
            target_compile_definitions(
                ${ph_online_target}
                PRIVATE
                "PH_RAWDOG_ARM64"
            )
        endif()
    endif()

    if("${ph_online_target}" STREQUAL "${online_target}")
        target_compile_definitions(
            ${ph_online_target}
            PRIVATE
            "PERFECT_HASH_ONLINE_RAWDOG_BUILD"
            "PERFECT_HASH_ONLINE_JIT_BUILD"
        )
    else()
        target_compile_definitions(
            ${ph_online_target}
            PUBLIC
            "PERFECT_HASH_ONLINE_RAWDOG_STATIC"
            "PERFECT_HASH_ONLINE_JIT_STATIC"
        )
    endif()
endforeach()

foreach(ph_online_target ${online_core_target} ${online_core_static_target})
    target_compile_definitions(
        ${ph_online_target}
        PRIVATE
        "_PERFECT_HASH_INTERNAL_BUILD"
        "PH_ONLINE_ONLY"
        "PH_ONLINE_CORE_ONLY"
    )
    if(TARGET ${llvm_target})
        target_compile_definitions(${ph_online_target} PRIVATE PH_USE_LLVMLIB)
    endif()

    if(PERFECTHASH_HAS_RAWDOG_JIT)
        target_compile_definitions(
            ${ph_online_target}
            PRIVATE
            "PH_HAS_RAWDOG_JIT"
        )
        if(PERFECTHASH_HAS_RAWDOG_JIT_BLOBS)
            target_compile_definitions(
                ${ph_online_target}
                PRIVATE
                "PH_HAS_RAWDOG_JIT_BLOBS"
            )
            if(PERFECTHASH_IS_WINDOWS AND PERFECTHASH_ARCH_X86_64)
                target_compile_definitions(
                    ${ph_online_target}
                    PRIVATE
                    "PH_RAWDOG_MSR_ONLY"
                )
            endif()
        endif()
        if(PERFECTHASH_ARCH_X86_64)
            target_compile_definitions(
                ${ph_online_target}
                PRIVATE
                "PH_RAWDOG_X64"
            )
        elseif(PERFECTHASH_ARCH_ARM64)
            target_compile_definitions(
                ${ph_online_target}
                PRIVATE
                "PH_RAWDOG_ARM64"
            )
        endif()
    endif()

    if("${ph_online_target}" STREQUAL "${online_core_target}")
        target_compile_definitions(
            ${ph_online_target}
            PRIVATE
            "PERFECT_HASH_ONLINE_RAWDOG_BUILD"
            "PERFECT_HASH_ONLINE_JIT_BUILD"
        )
    else()
        target_compile_definitions(
            ${ph_online_target}
            PUBLIC
            "PERFECT_HASH_ONLINE_RAWDOG_STATIC"
            "PERFECT_HASH_ONLINE_JIT_STATIC"
        )
    endif()
endforeach()

if(TARGET ${llvm_target})
    target_compile_definitions(
        ${llvm_target}
        PRIVATE
        "_PERFECT_HASH_INTERNAL_BUILD"
    )
endif()

if(MSVC)
    foreach(ph_online_target ${online_static_target} ${online_core_static_target})
        set_target_properties(
            ${ph_online_target}
            PROPERTIES
            ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_ARCHIVE_OUTPUT_DIRECTORY}/static"
        )
    endforeach()
    if(CMAKE_CONFIGURATION_TYPES)
        foreach(config ${CMAKE_CONFIGURATION_TYPES})
            string(TOUPPER "${config}" config_upper)
            foreach(ph_online_target ${online_static_target} ${online_core_static_target})
                set_target_properties(
                    ${ph_online_target}
                    PROPERTIES
                    ARCHIVE_OUTPUT_DIRECTORY_${config_upper}
                    "${CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${config_upper}}/static"
                )
            endforeach()
        endforeach()
    endif()
endif()

foreach(ph_online_target ${online_target} ${online_static_target})
    if(PERFECTHASH_ENABLE_PENTER)
        target_link_libraries(${ph_online_target} PUBLIC FunctionHook)
    endif()

    if(TARGET PerfectHashAsm)
        add_dependencies(${ph_online_target} PerfectHashAsm)
        set(ADDITIONAL_LIBRARY_DEPENDENCIES PerfectHashAsm)
        target_link_libraries(
            ${ph_online_target}
            PUBLIC
            "${ADDITIONAL_LIBRARY_DEPENDENCIES}"
        )
        target_compile_definitions(
            ${ph_online_target}
            PRIVATE
            "PH_HAS_PERFECTHASH_ASM"
        )
    endif()

    if(MSVC)
        target_link_libraries(
            ${ph_online_target}
            PRIVATE
            $<$<CONFIG:Debug>:vcruntimed>
            $<$<NOT:$<CONFIG:Debug>>:vcruntime>
            $<$<CONFIG:Debug>:ucrtd>
            $<$<NOT:$<CONFIG:Debug>>:ucrt>
        )
    endif()
endforeach()

foreach(ph_online_target ${online_core_target} ${online_core_static_target})
    if(PERFECTHASH_ENABLE_PENTER)
        target_link_libraries(${ph_online_target} PUBLIC FunctionHook)
    endif()

    if(TARGET PerfectHashAsm)
        add_dependencies(${ph_online_target} PerfectHashAsm)
        set(ADDITIONAL_LIBRARY_DEPENDENCIES PerfectHashAsm)
        target_link_libraries(
            ${ph_online_target}
            PUBLIC
            "${ADDITIONAL_LIBRARY_DEPENDENCIES}"
        )
        target_compile_definitions(
            ${ph_online_target}
            PRIVATE
            "PH_HAS_PERFECTHASH_ASM"
        )
    endif()

    if(MSVC)
        target_link_libraries(
            ${ph_online_target}
            PRIVATE
            $<$<CONFIG:Debug>:vcruntimed>
            $<$<NOT:$<CONFIG:Debug>>:vcruntime>
            $<$<CONFIG:Debug>:ucrtd>
            $<$<NOT:$<CONFIG:Debug>>:ucrt>
        )
    endif()
endforeach()

if(TARGET ${llvm_target})
    # The plugin reaches its host only through the table it is handed, so it
    # links LLVM and the C runtime and loads without the PerfectHash library.
    target_include_directories(${llvm_target} SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
    if(LLVM_DEFINITIONS)
        separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
        target_compile_options(${llvm_target} PRIVATE ${LLVM_DEFINITIONS_LIST})
    endif()
    if(MSVC AND NOT PERFECTHASH_STATIC_LLVM AND TARGET LLVM-C)
        # Official Windows packages export the C API through LLVM-C.dll.
        target_link_libraries(${llvm_target} PRIVATE LLVM-C)
    elseif(LLVM_LINK_LLVM_DYLIB AND TARGET LLVM)
        target_link_libraries(${llvm_target} PRIVATE LLVM)
        if(UNIX)
            # The shared LLVM runtime can live outside the system search path.
            set_property(TARGET ${llvm_target} PROPERTY INSTALL_RPATH_USE_LINK_PATH TRUE)
        endif()
    else()
        llvm_map_components_to_libnames(
            LLVM_LIBS
            core
            executionengine
            mcjit
            native
            target
            support
        )
        target_link_libraries(${llvm_target} PRIVATE ${LLVM_LIBS})
        if(MSVC)
            target_link_libraries(
                ${llvm_target}
                PRIVATE
                $<$<CONFIG:Debug>:msvcprtd>
                $<$<NOT:$<CONFIG:Debug>>:msvcprt>
                oldnames
            )
        endif()
    endif()

    if(MSVC)
        target_link_libraries(
            ${llvm_target}
            PRIVATE
            $<$<CONFIG:Debug>:msvcrtd>
            $<$<NOT:$<CONFIG:Debug>>:msvcrt>
            $<$<CONFIG:Debug>:vcruntimed>
            $<$<NOT:$<CONFIG:Debug>>:vcruntime>
            $<$<CONFIG:Debug>:ucrtd>
            $<$<NOT:$<CONFIG:Debug>>:ucrt>
        )
    endif()
endif()

foreach(ph_runtime_target ${target} ${online_target} ${online_static_target}
                          ${online_core_target} ${online_core_static_target})
    if(WIN32)
        target_link_libraries(${ph_runtime_target} PRIVATE rpcrt4)
    elseif(CMAKE_DL_LIBS)
        target_link_libraries(${ph_runtime_target} PRIVATE ${CMAKE_DL_LIBS})
    endif()
endforeach()

# vim:set ts=8 sw=4 sts=4 tw=80 expandtab syntax=cmake                        :
