/*++

Copyright (c) 2019-2020 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Cu.c

Abstract:

    This is the implementation file for the NVIDIA CUDA component.  It
    implements the InitCu() function.
--*/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "stdafx.h"

#ifndef PH_WINDOWS
#include <dlfcn.h>
#include <unistd.h>
#endif

extern LOAD_SYMBOLS LoadSymbols;

#ifdef PH_WINDOWS
#define PH_NVCUDA_DLL_NAME "nvcuda.dll"
#define PERFECT_HASH_CUDA_DLL_NAME "PerfectHashCuda.dll"
#else
#define PH_NVCUDA_DLL_NAME "libcuda.so"
#define PERFECT_HASH_CUDA_DLL_NAME "libPerfectHashCuda.so"
#endif

//
// Helper to locate PerfectHashCuda beside the loaded PerfectHash host image
// when the caller is hosted outside the SDK bin/lib directory (such as a
// Python wheel loaded via ctypes or a relocated auditwheel library).
//

#ifdef PH_WINDOWS

static
HMODULE
LoadSiblingPerfectHashCudaModule(
    VOID
    )
{
    static const WCHAR Name[] = L"PerfectHashCuda.dll";
    const DWORD Capacity = 32768;
    HMODULE Host;
    HMODULE Module = NULL;
    PWSTR Path;
    PWSTR File;
    DWORD Length;

    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCWSTR)(ULONG_PTR)&LoadSiblingPerfectHashCudaModule,
            &Host)) {
        return NULL;
    }
    Path = (PWSTR)malloc(Capacity * sizeof(*Path));
    if (!Path) {
        return NULL;
    }
    Length = GetModuleFileNameW(Host, Path, Capacity);
    if (Length && Length < Capacity) {
        File = Path + Length;
        while (File > Path && File[-1] != L'\\' && File[-1] != L'/') {
            File--;
        }
        if (File != Path && (File - Path) + ARRAYSIZE(Name) <= Capacity) {
            memcpy(File, Name, sizeof(Name));
            Module = LoadLibraryExW(Path,
                                    NULL,
                                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        }
    }
    free(Path);
    return Module;
}

#else

static
HMODULE
LoadPerfectHashCudaModulePosix(
    VOID
    )
{
    PVOID Handle = NULL;
    const char *ErrorText;
    char *SiblingError = NULL;
    char *SearchError = NULL;
    Dl_info DlInfo;
    const char *Slash;
    SIZE_T DirLength;
    SIZE_T NameLength;
    char *SiblingPath;

    memset(&DlInfo, 0, sizeof(DlInfo));
    if (dladdr((const void *)(ULONG_PTR)&LoadPerfectHashCudaModulePosix,
               &DlInfo) != 0 &&
        DlInfo.dli_fname != NULL) {
        Slash = strrchr(DlInfo.dli_fname, '/');
        if (Slash != NULL) {
            DirLength = (SIZE_T)(Slash - DlInfo.dli_fname) + 1;
            NameLength = strlen(PERFECT_HASH_CUDA_DLL_NAME);
            SiblingPath = (char *)malloc(DirLength + NameLength + 1);
            if (SiblingPath != NULL) {
                memcpy(SiblingPath, DlInfo.dli_fname, DirLength);
                memcpy(SiblingPath + DirLength,
                       PERFECT_HASH_CUDA_DLL_NAME,
                       NameLength + 1);
                if (access(SiblingPath, F_OK) == 0) {
                    Handle = dlopen(SiblingPath, RTLD_LAZY);
                    if (Handle == NULL) {
                        ErrorText = dlerror();
                        if (ErrorText != NULL) {
                            SiblingError = strdup(ErrorText);
                        }
                    }
                }
                free(SiblingPath);
            }
        }
    }

    if (Handle != NULL) {
        free(SiblingError);
        return (HMODULE)Handle;
    }

    Handle = dlopen(PERFECT_HASH_CUDA_DLL_NAME, RTLD_LAZY);
    if (Handle == NULL) {
        ErrorText = dlerror();
        if (ErrorText != NULL) {
            SearchError = strdup(ErrorText);
        }
        if (SiblingError != NULL && SearchError != NULL) {
            fprintf(stderr,
                    "dlopen failed: %s (search fallback: %s)\n",
                    SiblingError,
                    SearchError);
        } else if (SiblingError != NULL) {
            fprintf(stderr, "dlopen failed: %s\n", SiblingError);
        } else if (SearchError != NULL) {
            fprintf(stderr, "dlopen failed: %s\n", SearchError);
        }
        SetLastError(PH_E_SYSTEM_CALL_FAILED);
    }

    free(SiblingError);
    free(SearchError);
    return (HMODULE)Handle;
}

#endif

#ifdef PH_USE_CUDA

#include "PilotMphf.h"
#include "PerfectHashCuda/PilotMphfCuda.cuh"

//
// Resolve the Windows CompactPilot plugin beside the image containing
// this code without searching PATH or the current working directory.
// Leave the independent graph loader's search policy unchanged.
//

static
HMODULE
LoadPilotCudaModule(
    VOID
    )
{
#ifdef PH_WINDOWS
    return LoadSiblingPerfectHashCudaModule();
#else
    return LoadPerfectHashCudaModulePosix();
#endif
}

//
// Resolve the optional constructor independently of the graph
// entry points. As in PerfectHashLLVMLoader, retain one module reference
// for the lifetime of the dispatch pointer. Keep failures retryable.
//

_Use_decl_annotations_
HRESULT
CuCreatePilotMphf(
    LPCVOID Keys,
    ULONGLONG NumberOfKeys,
    ULONG KeySizeInBytes,
    ULONGLONG BaseSeed,
    PPH_PILOT_MPHF_TABLE *TablePointer
    )
{
    static PVOID volatile CachedAddress;
    PVOID Address;
    PVOID Previous;
    HMODULE Module;
    PH_CUDA_BUILD_PILOT_MPHF *Build;
    PH_PILOT_CUDA_BUILD Request = { 0 };
    PPH_PILOT_MPHF_TABLE Table;
    PBYTE Packed = NULL;
    SIZE_T Capacity = 0;
    SIZE_T RemapSize;
    uint64_t TotalBuckets;
    uint64_t TotalSlots;
    int32_t Status;

    Address = InterlockedCompareExchangePointer(&CachedAddress, NULL, NULL);
    if (!Address) {
        Module = LoadPilotCudaModule();
        if (!IsValidHandle(Module)) {
            return PH_E_PERFECT_HASH_CUDA_DLL_LOAD_LIBRARY_FAILED;
        }

        Address = (PVOID)(ULONG_PTR)
            GetProcAddress(Module, "PhCudaBuildPilotMphf");
        if (!Address) {
            FreeLibrary(Module);
            return PH_E_PERFECT_HASH_CUDA_DLL_LOAD_SYMBOLS_FAILED;
        }

        Previous = InterlockedCompareExchangePointer(&CachedAddress,
                                                     Address,
                                                     NULL);
        if (Previous) {
            FreeLibrary(Module);
            Address = Previous;
        }
    }
    Build = (PH_CUDA_BUILD_PILOT_MPHF *)(ULONG_PTR)Address;

    Request.Keys = Keys;
    Request.NumberOfKeys = NumberOfKeys;
    Request.KeySizeInBytes = KeySizeInBytes;
    Request.BaseSeed = BaseSeed;
    Status = Build(&Request);
    if (Status == PhPilotCudaSuccess) {
        Capacity = Request.PackedSize;
        Packed = (PBYTE)malloc(Capacity);
        if (!Packed) {
            return E_OUTOFMEMORY;
        }
        Request.Packed = Packed;
        Status = Build(&Request);
    }

    if (Status != PhPilotCudaSuccess) {
        free(Packed);
        switch (Status) {
            case PhPilotCudaInvalidArgument:
                return E_INVALIDARG;
            case PhPilotCudaOutOfMemory:
                return E_OUTOFMEMORY;
            case PhPilotCudaDuplicateKeys:
                return PH_E_DUPLICATE_KEYS_DETECTED;
            case PhPilotCudaNoSolution:
                return E_FAIL;
            case PhPilotCudaRuntimeError:
                return PH_E_CUDA_DRIVER_API_CALL_FAILED;
            default:
                return PH_E_INVARIANT_CHECK_FAILED;
        }
    }

    TotalBuckets = (uint64_t)Request.NumParts * Request.BucketsPerPart;
    TotalSlots = (uint64_t)Request.NumParts * Request.SlotsPerPart;
    if (!TotalBuckets || Request.PackedSize != Capacity ||
        TotalSlots < NumberOfKeys ||
        TotalSlots - NumberOfKeys > UINT32_MAX ||
        TotalBuckets > Capacity ||
        (TotalSlots - NumberOfKeys) * sizeof(uint32_t) !=
            Capacity - TotalBuckets) {
        free(Packed);
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    //
    // Detach the pilot suffix, then retain only the remap prefix. This
    // preserves PhPilotMphfDestroy's two independent allocations.
    //

    RemapSize = Capacity - (SIZE_T)TotalBuckets;
    Table = (PPH_PILOT_MPHF_TABLE)calloc(1, sizeof(*Table));
    if (!Table) {
        free(Packed);
        return E_OUTOFMEMORY;
    }
    Table->Pilots = (uint8_t *)malloc((SIZE_T)TotalBuckets);
    if (Table->Pilots) {
        memcpy(Table->Pilots, Packed + RemapSize, (SIZE_T)TotalBuckets);
        Table->Remap = (uint32_t *)realloc(Packed,
                                           RemapSize ? RemapSize :
                                           sizeof(uint32_t));
    }
    if (!Table->Remap) {
        free(Packed);
        PhPilotMphfDestroy(Table);
        return E_OUTOFMEMORY;
    }

    Table->NumberOfKeys = NumberOfKeys;
    Table->KeySizeInBytes = KeySizeInBytes;
    Table->GlobalSeed = Request.GlobalSeed;
    Table->NumParts = Request.NumParts;
    Table->BucketsPerPart = Request.BucketsPerPart;
    Table->SlotsPerPart = Request.SlotsPerPart;
    Table->TotalBuckets = TotalBuckets;
    Table->TotalSlots = TotalSlots;
    Table->RemapCount = (uint32_t)(TotalSlots - NumberOfKeys);
    // The zero ObservedGroupMask reflects the absence of CPU workers.
    Table->Attempts = Request.Attempts;
    *TablePointer = Table;
    return S_OK;
}

#endif

//
// Forward decl.
//

HRESULT
CuLoadKernels(
    _In_ PCU Cu
    );

#ifdef PH_USE_CUDA

VOID
VerifyMemoryCoverageInvariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED_MEMORY_COVERAGE Coverage
    );

VOID
VerifyMemoryCoverage16Invariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED16_MEMORY_COVERAGE Coverage
    );

//
// Evaluate the floating-point terms in the same set order as the CPU path
// in GraphCoverage.cpp. A parallel reduction can change exact ties.
//

static
VOID
GraphCuScoreHardwareLocality(
    _Inout_ PGRAPH Graph,
    _In_ PCU_ENDPOINT_STAGING Host
    )
{
    ULONG Lines = Host->ScoredLines;
    ULONG Active = min(Lines, PH_ENDPOINT_L2_NUM_SETS);
    ULONG Base = Lines / PH_ENDPOINT_L2_NUM_SETS;
    ULONG Extra = Lines % PH_ENDPOINT_L2_NUM_SETS;
    PKEYS_SUBSET Subset = Graph->Context->KeysSubset;
    ULONG Count = Subset ? Subset->NumberOfValues : Graph->NumberOfKeys;
    const unsigned int *Sets = (const unsigned int *)(Host + 1);
    DOUBLE Accesses = 2.0 * Count;
    DOUBLE Inverse = 1.0 / Lines;
    DOUBLE Mean = IsUsingAssigned16(Graph) ?
        Graph->Assigned16MemoryCoverage.WindowedEndpointCacheLines :
        Graph->AssignedMemoryCoverage.WindowedEndpointCacheLines;
    DOUBLE Reuse = 2.0 * min(Count, PH_ENDPOINT_WINDOW_MAX_KEYS) - Mean;
    DOUBLE ChiSquare = 0.0;
    DOUBLE Penalty;
    DOUBLE Score;
    ULONG Index;

    for (Index = 0; Index < Active; Index++) {
        DOUBLE Expected = Accesses * (Base + (Index < Extra)) * Inverse;
        DOUBLE Diff = Sets[Index] - Expected;

        ChiSquare += (Diff * Diff) / Expected;
    }
    ChiSquare /= Active;
    Penalty = ChiSquare > PH_ENDPOINT_L2_CHISQ_THRESHOLD ?
              PH_ENDPOINT_L2_CHISQ_PENALTY_WEIGHT *
              (ChiSquare - PH_ENDPOINT_L2_CHISQ_THRESHOLD) : 0.0;
    Score = PH_ENDPOINT_SCORE_SAME_LINE_WEIGHT * Host->Summary.SameLine +
            PH_ENDPOINT_SCORE_WINDOW_REUSE_WEIGHT * Reuse +
            PH_ENDPOINT_SCORE_EMPTY_LINE_WEIGHT *
            (Lines - Host->Summary.UsedLines) - Penalty;
    if (IsUsingAssigned16(Graph)) {
        Graph->Assigned16MemoryCoverage.HardwareLocalityScore = Score;
    } else {
        Graph->AssignedMemoryCoverage.HardwareLocalityScore = Score;
    }
}

_Use_decl_annotations_
HRESULT
GraphCuScoreEndpoints(
    PGRAPH Graph,
    CU_COVERAGE_OPERATION Operation
    )
{
    PCU Cu = Graph->Context->Cu;
    PPERFECT_HASH_TABLE Table = Graph->Context->Table;
    PKEYS_SUBSET Subset = Graph->Context->KeysSubset;
    PVERTEX_PAIR Pairs = (PVERTEX_PAIR)Graph->EndpointLocalityScratch;
    PCU_ENDPOINT_STAGING Host = CU_ENDPOINT_HOST(Graph);
    ULONG Index;
    CU_RESULT Result;
    HRESULT Status;

    //
    // A subset containing foreign keys requires hashing the probe stream
    // with the current seeds. Assignment preserves the uploaded pairs,
    // so a promotion can reuse them. A traced draw can go straight to
    // assignment without a preceding score.
    //

    if (Pairs && Host->ScoredAttempt != Graph->Attempt) {
        for (Index = 0; Index < Subset->NumberOfValues; Index++) {
            ULONG Key = Subset->Values[Index];

            if (IsUsingAssigned16(Graph)) {
                VERTEX16_PAIR Pair;

                Pair.AsULong = PhChm01HashPair16(Table,
                                                 Key,
                                                 &Graph->FirstSeed,
                                                 (USHORT)Table->HashMask);
                Pairs[Index].Vertex1 = Pair.Vertex1;
                Pairs[Index].Vertex2 = Pair.Vertex2;
            } else {
                Pairs[Index].AsULongLong = PhChm01HashPair32(
                    Table,
                    Key,
                    &Graph->FirstSeed,
                    Table->HashMask
                );
            }
        }
        Result = Cu->MemcpyHtoDAsync(
            (CU_DEVICE_POINTER)Graph->EndpointSubsetEdges,
            Pairs,
            (SIZE_T)Subset->NumberOfValues * sizeof(*Pairs),
            Graph->CuSolveContext->Stream
        );
        if (CU_FAILED(Result)) {
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }
    Status = Cu->AssignedCoverage(Graph, Operation);
    if (FAILED(Status)) {
        return Status;
    }
    if (Operation == CuCoverageCalculate) {
        return Status;
    }
    if (Operation == CuCoverageScoreEndpoints) {
        Host->ScoredAttempt = Graph->Attempt;
    }
    if (Host->ScoredLines) {
        GraphCuScoreHardwareLocality(Graph, Host);
    }
    return Status;
}

//
// GraphSolve's coverage callbacks cannot report failure.  The CUDA work
// runs in Assign, where failures can be returned.  Here the fixed-size
// histograms are already resident on the host.  Use the same ordered
// floating-point operations as the CPU paths, including slope tie breaks.
//

_Use_decl_annotations_
VOID
STDAPICALLTYPE
GraphCuFinalizeCoverage(
    PGRAPH Graph
    )
{
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE Coverage16;

    if (IsUsingAssigned16(Graph)) {
        Coverage16 = &Graph->Assigned16MemoryCoverage;
        Coverage16->Attempt = Graph->Attempt;
        if (WantsAssignedMemoryCoverageForKeysSubset(Graph)) {
            return;
        }
        Coverage16->SolutionNumber = Graph->SolutionNumber;
        LinearRegressionNumberOfAssigned16PerCacheLineCounts(
            Coverage16->NumberOfAssignedPerCacheLineCounts,
            &Coverage16->Slope,
            &Coverage16->Intercept,
            &Coverage16->CorrelationCoefficient,
            &Coverage16->PredictedNumberOfFilledCacheLines
        );
        ScoreNumberOfAssigned16PerCacheLineCounts(
            Coverage16->NumberOfAssignedPerCacheLineCounts,
            Coverage16->TotalNumberOfAssigned,
            &Coverage16->Score,
            &Coverage16->Rank
        );
        ScoreNumberOfAssigned16PerGpuSectorCounts(
            Coverage16->NumberOfAssignedPerGpuSectorCounts,
            Coverage16->TotalNumberOfAssigned,
            &Coverage16->GpuSectorScore,
            &Coverage16->GpuSectorRank
        );
        VerifyMemoryCoverage16Invariants(Graph, Coverage16);
        return;
    }

    Coverage = &Graph->AssignedMemoryCoverage;
    Coverage->Attempt = Graph->Attempt;
    if (WantsAssignedMemoryCoverageForKeysSubset(Graph)) {
        return;
    }

    Coverage->SolutionNumber = Graph->SolutionNumber;
    LinearRegressionNumberOfAssignedPerCacheLineCounts(
        Coverage->NumberOfAssignedPerCacheLineCounts,
        &Coverage->Slope,
        &Coverage->Intercept,
        &Coverage->CorrelationCoefficient,
        &Coverage->PredictedNumberOfFilledCacheLines
    );
    ScoreNumberOfAssignedPerCacheLineCounts(
        Coverage->NumberOfAssignedPerCacheLineCounts,
        Coverage->TotalNumberOfAssigned,
        &Coverage->Score,
        &Coverage->Rank
    );
    if (Graph->Context->Table->State.UsingAssigned16) {
        ScoreNumberOfAssigned16PerGpuSectorCounts(
            Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    } else {
        ScoreNumberOfAssignedPerGpuSectorCounts(
            Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    }
    VerifyMemoryCoverageInvariants(Graph, Coverage);
}

//
// The caller holds the owning device context, either on the worker
// emitting an enabled ETW event or on the coordinator saving the winner.
//

_Use_decl_annotations_
HRESULT
GraphCuCopyAssigned(
    PGRAPH Graph
    )
{
    CU_RESULT CuResult;
    PPH_CU_SOLVE_CONTEXT SolveContext = Graph->CuSolveContext;
    PCU Cu = SolveContext->DeviceContext->Cu;

    CuResult = Cu->MemcpyDtoHAsync(Graph->Assigned,
                                   (CU_DEVICE_POINTER)Graph->CuDeviceAssigned,
                                   (SIZE_T)Graph->Info->AssignedSizeInBytes,
                                   SolveContext->Stream);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(GraphCuCopyAssigned_MemcpyDtoHAsync, CuResult);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }
    CuResult = Cu->StreamSynchronize(SolveContext->Stream);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(GraphCuCopyAssigned_StreamSynchronize, CuResult);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }
    return S_OK;
}

#endif // PH_USE_CUDA

//
// COM scaffolding routines for initialization and rundown.
//

CU_INITIALIZE CuInitialize;

_Use_decl_annotations_
HRESULT
CuInitialize(
    PCU Cu
    )
/*++

Routine Description:

    Initializes a CU instance.

Arguments:

    Cu - Supplies a pointer to a CU structure for which initialization
        is to be performed.

Return Value:

    S_OK - Success.

    E_POINTER - Cu is NULL.

    E_UNEXPECTED - All other errors.

--*/
{
    HRESULT Result;
    HMODULE Module;
    BOOLEAN Success;
    CU_RESULT CuResult;
    ULONG NumberOfCuNames;
    ULONG NumberOfCuResolvedSymbols;
    ULONG NumberOfPerfectHashCudaNames;
    ULONG NumberOfPerfectHashCudaResolvedSymbols;

#define EXPAND_AS_CU_NAME(Upper, Name) "cu" # Name,
#define EXPAND_AS_CU_V2_NAME(Upper, Name) "cu" # Name "_v2",

    CONST PCSZ CuNames[] = {
        CU_FUNCTION_TABLE_ENTRY(EXPAND_AS_CU_NAME)
        CU_FUNCTION_V2_TABLE_ENTRY(EXPAND_AS_CU_V2_NAME)
    };

#define EXPAND_AS_PERFECT_HASH_CUDA_NAME(Upper, Name) "GraphCu"#Name"V4",

    CONST PCSZ PerfectHashCudaNames[] = {
        PERFECT_HASH_CUDA_FUNCTION_TABLE_ENTRY(EXPAND_AS_PERFECT_HASH_CUDA_NAME)
    };

    //
    // Define appropriately-sized bitmaps we can passed to LoadSymbols().
    //

    ULONG CuBitmapBuffer[(ALIGN_UP(ARRAYSIZE(CuNames),
                         sizeof(ULONG) << 3) >> 5)+1] = { 0 };
    RTL_BITMAP CuFailedBitmap;

    ULONG PerfectHashCudaBitmapBuffer[(ALIGN_UP(ARRAYSIZE(PerfectHashCudaNames),
                                      sizeof(ULONG) << 3) >> 5)+1] = { 0 };
    RTL_BITMAP PerfectHashCudaFailedBitmap;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Cu)) {
        return E_POINTER;
    }

    Cu->SizeOfStruct = sizeof(*Cu);

    //
    // Continue initialization.  Wire up the FailedBitmap.
    //

    CuFailedBitmap.SizeOfBitMap = ARRAYSIZE(CuNames) + 1;
    CuFailedBitmap.Buffer = (PULONG)&CuBitmapBuffer;

    NumberOfCuNames = ARRAYSIZE(CuNames);

    Cu->NumberOfCuFunctions = sizeof(Cu->CuFunctions) / sizeof(ULONG_PTR);
    ASSERT(Cu->NumberOfCuFunctions == NumberOfCuNames);

#ifdef PH_LINUX
    // The driver runtime installs the versioned soname.  Keep the unversioned
    // name as a fallback for deployments that previously relied on it.
    Module = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!Module) {
        // The fallback lookup can invalidate the first dlerror() string.
        const char *Error = dlerror();
        char *RuntimeError = Error ? strdup(Error) : NULL;
        Module = LoadLibraryA(PH_NVCUDA_DLL_NAME);
        if (!Module && RuntimeError) {
            fprintf(stderr, "dlopen failed: %s\n", RuntimeError);
        }
        free(RuntimeError);
    }
#else
    Module = LoadLibraryA(PH_NVCUDA_DLL_NAME);
#endif
    if (!IsValidHandle(Module)) {
        Result = PH_E_NVCUDA_DLL_LOAD_LIBRARY_FAILED;
        goto Error;
    }
    Cu->NvCudaModule = Module;

    Success = LoadSymbols(CuNames,
                          NumberOfCuNames,
                          (PULONG_PTR)&Cu->CuFunctions,
                          Cu->NumberOfCuFunctions,
                          Module,
                          &CuFailedBitmap,
                          &NumberOfCuResolvedSymbols);

    if (!Success) {
        Result = PH_E_NVCUDA_DLL_LOAD_SYMBOLS_FAILED;
        goto Error;
    }

    if (Cu->NumberOfCuFunctions != NumberOfCuResolvedSymbols) {
        Result = PH_E_NVCUDA_DLL_LOAD_SYMBOLS_FAILED_TO_LOAD_ALL_SYMBOLS;
        goto Error;
    }

    //
    // Initialize CUDA.
    //

    CuResult = Cu->Init(0);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(CuInitialize_Init, CuResult);
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        goto Error;
    }

    //
    // Get the number of devices.
    //

    CuResult = Cu->DeviceGetCount(&Cu->NumberOfDevices);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(CuInitialize_DeviceGetCount, CuResult);
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        goto Error;
    }

    //
    // Get the driver version.
    //

    CuResult = Cu->DriverGetVersion(&Cu->DriverVersionRaw);
    CU_CHECK(CuResult, DriverGetVersion);

    //
    // The returned driver version is constructed via `major * 1000 + minor *
    // 10`; extract the major/minor parts now.
    //

    Cu->DriverMajor = (USHORT)(Cu->DriverVersionRaw / (LONG)1000);
    Cu->DriverMinor = (USHORT)(
        (Cu->DriverVersionRaw - (((LONG)Cu->DriverMajor * (LONG)1000))) /
        (LONG)10
    );

    //
    // The solver uses the cuRAND device header for Philox. Load the
    // solver module without initializing a separate host RNG library.
    //

    PerfectHashCudaFailedBitmap.SizeOfBitMap = ARRAYSIZE(PerfectHashCudaNames) + 1;
    PerfectHashCudaFailedBitmap.Buffer = (PULONG)&PerfectHashCudaBitmapBuffer;

    NumberOfPerfectHashCudaNames = ARRAYSIZE(PerfectHashCudaNames);

    Cu->NumberOfPerfectHashCudaFunctions = (
        sizeof(Cu->PerfectHashCudaFunctions) /
        sizeof(ULONG_PTR)
    );
    ASSERT(Cu->NumberOfPerfectHashCudaFunctions == NumberOfPerfectHashCudaNames);

#ifdef PH_WINDOWS
    Module = LoadSiblingPerfectHashCudaModule();
    if (!IsValidHandle(Module)) {
        Module = LoadLibraryA(PERFECT_HASH_CUDA_DLL_NAME);
    }
#else
    Module = LoadPerfectHashCudaModulePosix();
#endif
    if (!IsValidHandle(Module)) {
        Result = PH_E_PERFECT_HASH_CUDA_DLL_LOAD_LIBRARY_FAILED;
        goto Error;
    }
    Cu->PerfectHashCudaModule = Module;

    Success = LoadSymbols(PerfectHashCudaNames,
                          NumberOfPerfectHashCudaNames,
                          (PULONG_PTR)&Cu->PerfectHashCudaFunctions,
                          Cu->NumberOfPerfectHashCudaFunctions,
                          Module,
                          &PerfectHashCudaFailedBitmap,
                          &NumberOfPerfectHashCudaResolvedSymbols);

    if (!Success) {
        Result = PH_E_PERFECT_HASH_CUDA_DLL_LOAD_SYMBOLS_FAILED;
        goto Error;
    }

    if (Cu->NumberOfPerfectHashCudaFunctions !=
        NumberOfPerfectHashCudaResolvedSymbols)
    {
        Result =
            PH_E_PERFECT_HASH_CUDA_DLL_LOAD_SYMBOLS_FAILED_TO_LOAD_ALL_SYMBOLS;
        goto Error;
    }

    //
    // We're done!  Indicate success and finish up.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

CU_RUNDOWN CuRundown;

_Use_decl_annotations_
VOID
CuRundown(
    PCU Cu
    )
/*++

Routine Description:

    Release all resources associated with a CU instance.

Arguments:

    Cu - Supplies a pointer to a CU structure to rundown.

Return Value:

    None.

--*/
{
    //
    // Sanity check structure size.
    //

    ASSERT(Cu->SizeOfStruct == sizeof(*Cu));

    //
    // Release the PerfectHashCuda.dll module if applicable.
    //

    if (Cu->PerfectHashCudaModule != NULL) {
        FreeLibrary(Cu->PerfectHashCudaModule);
        Cu->PerfectHashCudaModule = NULL;
    }

    //
    // Release the nvcuda.dll module if applicable.
    //

    if (Cu->NvCudaModule != NULL) {
        FreeLibrary(Cu->NvCudaModule);
        Cu->NvCudaModule = NULL;
    }

    //
    // Release applicable COM references.
    //

    RELEASE(Cu->Rtl);
    RELEASE(Cu->Allocator);

    return;
}

static
ULONG
CuOptionalAttribute(
    _In_ PCU Cu,
    _In_ CU_DEVICE_ATTRIBUTE Attribute,
    _In_ CU_DEVICE Device
    )
/*++

Routine Description:

    Read one driver attribute. Return zero on failure even when the driver
    wrote a value before rejecting the request.

Arguments:

    Cu - Supplies the loaded driver functions.

    Attribute - Supplies the driver attribute ordinal.

    Device - Supplies the CUDA device.

Return Value:

    Attribute value or zero when the driver rejects the query.

--*/
{
    LONG Value;
    CU_RESULT Result;

    Result = Cu->DeviceGetAttribute(&Value, Attribute, Device);
    return CU_SUCCEEDED(Result) ? (ULONG)Value : 0;
}

_Use_decl_annotations_
CU_RESULT
LoadCuDeviceAttributes(
    PCU Cu,
    PCU_DEVICE_ATTRIBUTES AttributesPointer,
    CU_DEVICE Device
    )
/*++

Routine Description:

    Loads CUDA device attributes for a given device.

Arguments:

    Cu - Supplies the CU instance.

    AttributesPointer - Supplies a pointer to a CU_DEVICE_ATTRIBUTES struct
        that will receive the attributes for the given device.

    Device - Supplies the CUDA device.

Return Value:

    CUDA_SUCCESS on success, otherwise a CUDA error code.

--*/
{
    ULONG Index;
    ULONG Values[sizeof(CU_DEVICE_ATTRIBUTES_OLD) / sizeof(ULONG)];

    for (Index = 0; Index < ARRAYSIZE(Values); Index++) {
        Values[Index] = CuOptionalAttribute(Cu,
                                            (CU_DEVICE_ATTRIBUTE)(Index + 1),
                                            Device);
    }

    memcpy(AttributesPointer, Values, sizeof(Values));
    AttributesPointer->MemDecompressAlgorithmMask = CuOptionalAttribute(
        Cu,
        PH_CU_MEM_DECOMPRESS_ALGORITHM_MASK,
        Device
    );
    AttributesPointer->MemDecompressMaximumLength = CuOptionalAttribute(
        Cu,
        PH_CU_MEM_DECOMPRESS_MAXIMUM_LENGTH,
        Device
    );

    return CUDA_SUCCESS;
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
