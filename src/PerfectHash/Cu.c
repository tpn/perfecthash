/*++

Copyright (c) 2019-2020 Trent Nelson <trent@trent.me>

Module Name:

    Cu.c

Abstract:

    This is the implementation file for the NVIDIA CUDA component.  It
    implements the InitCu() function.
--*/

#include "stdafx.h"

#ifdef PH_LINUX
#include <dlfcn.h>
#endif

extern LOAD_SYMBOLS LoadSymbols;

#ifdef PH_WINDOWS
#define PH_NVCUDA_DLL_NAME "nvcuda.dll"
#define PERFECT_HASH_CUDA_DLL_NAME "PerfectHashCuda.dll"
#else
#define PH_NVCUDA_DLL_NAME "libcuda.so"
#define PERFECT_HASH_CUDA_DLL_NAME "libPerfectHashCuda.so"
#endif

#ifdef PH_USE_CUDA

#include "PilotMphf.h"
#include "PerfectHashCuda/PilotMphfCuda.cuh"

//
// Resolve the Windows plugin beside the image containing this code.
// A host can load PerfectHash from outside its application directory.
// For a shared CUDA runtime, install it beside the plugin or register
// its trusted directory with AddDllDirectory. Leave the independent
// graph loader's search policy unchanged.
//

static
HMODULE
LoadPilotCudaModule(
    VOID
    )
{
#ifdef PH_WINDOWS
    static const WCHAR Name[] = L"PerfectHashCuda.dll";
    const DWORD Capacity = 32768;
    HMODULE Host;
    HMODULE Module = NULL;
    PWSTR Path;
    PWSTR File;
    DWORD Length;

    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            Name, &Host)) {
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
            Module = LoadLibraryExW(Path, NULL,
                                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        }
    }
    free(Path);
    return Module;
#else
    return LoadLibraryA(PERFECT_HASH_CUDA_DLL_NAME);
#endif
}

//
// Resolve the optional constructor independently of the graph and cuRAND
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
    ULONG NumberOfCuRandNames;
    ULONG NumberOfCuRandResolvedSymbols;
    ULONG NumberOfPerfectHashCudaNames;
    ULONG NumberOfPerfectHashCudaResolvedSymbols;
#ifdef PH_WINDOWS
    CHAR CuRandDll[] = "curand64_NM.dll";
    const BYTE CuRandDllVersionOffset = 9;
#else
    CHAR CuRandDll[] = "libcurand.so.10";
    const BYTE CuRandDllVersionOffset = 13;
#endif

#define EXPAND_AS_CU_NAME(Upper, Name) "cu" # Name,
#define EXPAND_AS_CU_V2_NAME(Upper, Name) "cu" # Name "_v2",

    CONST PCSZ CuNames[] = {
        CU_FUNCTION_TABLE_ENTRY(EXPAND_AS_CU_NAME)
        CU_FUNCTION_V2_TABLE_ENTRY(EXPAND_AS_CU_V2_NAME)
    };

#define EXPAND_AS_CURAND_NAME(Upper, Name) "curand"#Name,
    CONST PCSZ CuRandNames[] = {
        CURAND_FUNCTION_TABLE_ENTRY(EXPAND_AS_CURAND_NAME)
    };

#define EXPAND_AS_PERFECT_HASH_CUDA_NAME(Upper, Name) "GraphCu"#Name"V2",

    CONST PCSZ PerfectHashCudaNames[] = {
        PERFECT_HASH_CUDA_FUNCTION_TABLE_ENTRY(EXPAND_AS_PERFECT_HASH_CUDA_NAME)
    };

    //
    // Define appropriately-sized bitmaps we can passed to LoadSymbols().
    //

    ULONG CuBitmapBuffer[(ALIGN_UP(ARRAYSIZE(CuNames),
                         sizeof(ULONG) << 3) >> 5)+1] = { 0 };
    RTL_BITMAP CuFailedBitmap;

    ULONG CuRandBitmapBuffer[(ALIGN_UP(ARRAYSIZE(CuRandNames),
                             sizeof(ULONG) << 3) >> 5)+1] = { 0 };
    RTL_BITMAP CuRandFailedBitmap;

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

    if (Cu->DriverMajor < 10) {
        Cu->DriverSuffix[0] = '0' + (CHAR)Cu->DriverMajor;
        Cu->DriverSuffix[1] = '0';
    } else {
        Cu->DriverSuffix[0] = '0' + (CHAR)(Cu->DriverMajor / (USHORT)10);
        Cu->DriverSuffix[1] = '0' + (CHAR)(Cu->DriverMajor % (USHORT)10);
    }

    //
    // Sanity check we've parsed the version properly.
    //

    ASSERT(
        (Cu->DriverSuffix[0] == '8' && Cu->DriverSuffix[1] == '0') ||
        (Cu->DriverSuffix[0] == '9' && Cu->DriverSuffix[1] == '0') ||
        (Cu->DriverSuffix[0] == '1' && Cu->DriverSuffix[1] == '0') ||
        (Cu->DriverSuffix[0] == '1' && Cu->DriverSuffix[1] == '1') ||
        (Cu->DriverSuffix[0] == '1' && Cu->DriverSuffix[1] == '2') ||
        (Cu->DriverSuffix[0] == '1' && Cu->DriverSuffix[1] == '3')
    );

#ifdef PH_WINDOWS
    //
    // Overlay the version into the curand dll name.
    //

    ASSERT(CuRandDll[CuRandDllVersionOffset] == 'N');
    ASSERT(CuRandDll[CuRandDllVersionOffset+1] == 'M');
#endif

    //
    // Temp hack: we only support curand64_10.dll for now.
    //

#if 0
    CuRandDll[CuRandDllVersionOffset]   = Cu->DriverSuffix[0];
    CuRandDll[CuRandDllVersionOffset+1] = Cu->DriverSuffix[1];
#else
    CuRandDll[CuRandDllVersionOffset]   = '1';
    CuRandDll[CuRandDllVersionOffset+1] = '0';
#endif

    Module = LoadLibraryA((PCSZ)CuRandDll);
    if (!IsValidHandle(Module)) {
        Result = PH_E_CURAND_DLL_LOAD_LIBRARY_FAILED;
        goto Error;
    }
    Cu->CuRandModule = Module;

    //
    // Wire up the CuRandFailedBitmap.
    //

    CuRandFailedBitmap.SizeOfBitMap = ARRAYSIZE(CuRandNames) + 1;
    CuRandFailedBitmap.Buffer = (PULONG)&CuRandBitmapBuffer;

    NumberOfCuRandNames = ARRAYSIZE(CuRandNames);

    Cu->NumberOfCuRandFunctions = (
        sizeof(Cu->CuRandFunctions) /
        sizeof(ULONG_PTR)
    );

    ASSERT(Cu->NumberOfCuRandFunctions == NumberOfCuRandNames);

    Success = LoadSymbols(CuRandNames,
                          NumberOfCuRandNames,
                          (PULONG_PTR)&Cu->CuRandFunctions,
                          Cu->NumberOfCuRandFunctions,
                          Module,
                          &CuRandFailedBitmap,
                          &NumberOfCuRandResolvedSymbols);

    if (!Success) {
        Result = PH_E_CURAND_DLL_LOAD_SYMBOLS_FAILED;
        goto Error;
    }

    if (Cu->NumberOfCuRandFunctions != NumberOfCuRandResolvedSymbols) {
        Result = PH_E_CURAND_DLL_LOAD_SYMBOLS_FAILED_TO_LOAD_ALL_SYMBOLS;
        goto Error;
    }

    //
    // Load PerfectHashCuda.dll's symbols.
    //

    PerfectHashCudaFailedBitmap.SizeOfBitMap = ARRAYSIZE(PerfectHashCudaNames) + 1;
    PerfectHashCudaFailedBitmap.Buffer = (PULONG)&PerfectHashCudaBitmapBuffer;

    NumberOfPerfectHashCudaNames = ARRAYSIZE(PerfectHashCudaNames);

    Cu->NumberOfPerfectHashCudaFunctions = (
        sizeof(Cu->PerfectHashCudaFunctions) /
        sizeof(ULONG_PTR)
    );
    ASSERT(Cu->NumberOfPerfectHashCudaFunctions == NumberOfPerfectHashCudaNames);

    Module = LoadLibraryA(PERFECT_HASH_CUDA_DLL_NAME);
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
    // Release the curand module if applicable.
    //

    if (Cu->CuRandModule != NULL) {
        FreeLibrary(Cu->CuRandModule);
        Cu->CuRandModule = NULL;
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
    PRTL Rtl;
    LONG Index;
    LONG NumberOfAttributes;
    PLONG Attribute;
    CU_RESULT Result;

    Rtl = Cu->Rtl;
    ZeroStructPointer(AttributesPointer);

    Attribute = (PLONG)AttributesPointer;
    NumberOfAttributes = sizeof(*AttributesPointer) / sizeof(ULONG);

    for (Index = 0; Index < NumberOfAttributes; Index++) {
        Result = Cu->DeviceGetAttribute(Attribute, Index+1, Device);
        if (CU_FAILED(Result)) {
            continue;
        }
        Attribute++;
    }

    return CUDA_SUCCESS;
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
