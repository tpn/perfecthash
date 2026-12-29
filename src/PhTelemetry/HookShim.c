/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    HookShim.c

Abstract:

    Record instrumented function entries with a TLS ring. Merge full rings
    synchronously and publish one exact epoch at normal process exit.

--*/

#define _GNU_SOURCE
#include <elf.h>
#include <errno.h>
#include <inttypes.h>
#include <link.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <string.h>
#include <time.h>

#include "PhTelemetryInternal.h"
#include "HookStripe.h"

#define PH_HOOK_EXPORT                                             \
    __attribute__((visibility("default"), no_instrument_function))
#define PH_RING_SIZE 2048

typedef const Elf64_Ehdr *PCELF64_EHDR;
typedef const Elf64_Shdr *PCELF64_SHDR;
typedef const Elf64_Sym *PCELF64_SYM;
typedef const ElfW(Phdr) *PCELF_PHDR;

typedef struct _PH_HOOK_RING PH_HOOK_RING, *PPH_HOOK_RING;
typedef const PH_HOOK_RING *PCPH_HOOK_RING;

struct _PH_HOOK_RING {
    PPH_HOOK_RING Next;
    _Atomic uint32_t Head;
    uint32_t Tail;
    int Registered;
    uint64_t Events[PH_RING_SIZE];
};

typedef struct _PH_HOOK_IMAGE {
    PH_SCOPE_HEADER Header;
    PPH_SCOPE_MODULE_RECORD Modules;
    PPH_SCOPE_FUNCTION_RECORD Functions;
    char *Strings;
    size_t Capacity;
    int32_t Status;
} PH_HOOK_IMAGE, *PPH_HOOK_IMAGE;
typedef const PH_HOOK_IMAGE *PCPH_HOOK_IMAGE;

static __thread PH_HOOK_RING Ring;
static __thread volatile sig_atomic_t Busy;
static pthread_key_t ThreadKey;
static pthread_mutex_t Lock = PTHREAD_MUTEX_INITIALIZER;
static PPH_HOOK_RING Rings;
static PH_HOOK_STRIPE Totals;
static _Atomic int Enabled;
static uint64_t StartNs;
static char *Output;

static
uint64_t
PhNow(
    void
    )
{
    struct timespec Time;

    clock_gettime(CLOCK_MONOTONIC, &Time);
    return (uint64_t)Time.tv_sec * 1000000000 + Time.tv_nsec;
}

//
// Lock serializes consumption, including the final process snapshot.
// A producer publishes each initialized entry with a release store.
//

static
void
PhDrainRing(
    _Inout_ PPH_HOOK_RING Source
    )
{
    uint32_t Head;
    uint64_t Va;

    Head = atomic_load_explicit(&Source->Head, memory_order_acquire);
    while (Source->Tail != Head) {
        Va = Source->Events[Source->Tail++ % PH_RING_SIZE];
        if (!PhCountSlot(&Totals, Va, NULL, 0, 1)) {
            atomic_store(&Enabled, 0);
            return;
        }
    }
}

static
void
PhThreadExit(
    _In_ void *Value
    )
{
    PPH_HOOK_RING Current;
    PPH_HOOK_RING *Link;

    Busy = 1;
    Current = Value;
    pthread_mutex_lock(&Lock);
    if (atomic_load(&Enabled)) {
        PhDrainRing(Current);
    }
    for (Link = &Rings; *Link; Link = &(*Link)->Next) {
        if (*Link == Current) {
            *Link = Current->Next;
            break;
        }
    }
    Current->Registered = 0;
    pthread_mutex_unlock(&Lock);
    Busy = 0;
}

static
void
PhPrepareRing(
    void
    )
{
    int Saved;

    Saved = errno;
    pthread_mutex_lock(&Lock);
    if (atomic_load(&Enabled)) {
        if (Ring.Registered) {
            PhDrainRing(&Ring);
        } else if (!pthread_setspecific(ThreadKey, &Ring)) {
            Ring.Next = Rings;
            Rings = &Ring;
            Ring.Registered = 1;
        } else {
            atomic_store(&Enabled, 0);
        }
    }
    pthread_mutex_unlock(&Lock);
    errno = Saved;
}

PH_HOOK_EXPORT
void
PhHookRecordEntry(
    _In_ uint64_t Va
    )
{
    uint32_t Head;

    if (!atomic_load_explicit(&Enabled, memory_order_relaxed) || Busy) {
        return;
    }

    //
    // Nested instrumentation must never reuse a partially written slot.
    //

    Busy = 1;
    Head = atomic_load_explicit(&Ring.Head, memory_order_relaxed);
    if (!Ring.Registered || !(Head % PH_RING_SIZE)) {
        PhPrepareRing();
    }
    Ring.Events[Head % PH_RING_SIZE] = Va;
    atomic_store_explicit(&Ring.Head, Head + 1, memory_order_release);
    Busy = 0;
}

PH_HOOK_EXPORT
void
__cyg_profile_func_enter(
    _In_ void *ThisFn,
    _In_ void *CallSite
    )
{
    (void)CallSite;
    PhHookRecordEntry((uintptr_t)ThisFn);
}

PH_HOOK_EXPORT
void
__cyg_profile_func_exit(
    _In_ void *ThisFn,
    _In_ void *CallSite
    )
{
    (void)ThisFn;
    (void)CallSite;
}

static
uint32_t
PhAddString(
    _Inout_ PPH_HOOK_IMAGE Image,
    _In_z_ const char *String
    )
{
    size_t Size;
    uint32_t Offset;
    char *Strings;

    Size = strlen(String) + 1;
    Offset = Image->Header.StringsSize;
    if (Size > UINT32_MAX - Offset) {
        Image->Status = PH_TELEMETRY_OVERFLOW;
        return 0;
    }
    if (Offset + Size > Image->Capacity) {
        Strings = realloc(Image->Strings, (Offset + Size) * 2);
        if (!Strings) {
            Image->Status = PH_TELEMETRY_NO_MEMORY;
            return 0;
        }
        Image->Strings = Strings;
        Image->Capacity = (Offset + Size) * 2;
    }
    memcpy(Image->Strings + Offset, String, Size);
    Image->Header.StringsSize += (uint32_t)Size;
    return Offset;
}

static
void
PhReadElf(
    _Inout_ PPH_HOOK_IMAGE Image,
    _In_ uint32_t ModuleIndex,
    _In_ uint64_t Bias,
    _In_reads_bytes_(Size) const uint8_t *Base,
    _In_ size_t Size
    )
{
    PCELF64_EHDR Header;
    PCELF64_SHDR Sections;
    PCELF64_SHDR Table;
    PCELF64_SHDR Names;
    PCELF64_SYM Symbol;
    const char *Name;
    size_t Section;
    size_t Index;
    PPH_HOOK_SLOT Slot;
    PPH_SCOPE_FUNCTION_RECORD Function;

    Header = (PCELF64_EHDR)Base;
    if (Size < sizeof(*Header) ||
        memcmp(Header->e_ident, ELFMAG, SELFMAG) ||
        Header->e_ident[EI_CLASS] != ELFCLASS64 ||
        Header->e_ident[EI_DATA] != ELFDATA2LSB ||
        Header->e_shentsize != sizeof(*Sections) ||
        Header->e_shoff % _Alignof(Elf64_Shdr) ||
        Header->e_shoff > Size ||
        Header->e_shnum > (Size - Header->e_shoff) / sizeof(*Sections)) {
        return;
    }

    Sections = (PCELF64_SHDR)(Base + Header->e_shoff);
    for (Section = 0; Section < Header->e_shnum; Section++) {
        Table = &Sections[Section];
        if ((Table->sh_type != SHT_SYMTAB && Table->sh_type != SHT_DYNSYM) ||
            Table->sh_entsize != sizeof(*Symbol) ||
            Table->sh_link >= Header->e_shnum ||
            Table->sh_offset % _Alignof(Elf64_Sym) ||
            Table->sh_offset > Size ||
            Table->sh_size > Size - Table->sh_offset) {
            continue;
        }
        Names = &Sections[Table->sh_link];
        if (Names->sh_type != SHT_STRTAB || Names->sh_offset > Size ||
            Names->sh_size > Size - Names->sh_offset) {
            continue;
        }
        Symbol = (PCELF64_SYM)(Base + Table->sh_offset);
        for (Index = 0; Index < Table->sh_size / sizeof(*Symbol);
             Index++, Symbol++) {
            if (ELF64_ST_TYPE(Symbol->st_info) != STT_FUNC ||
                Symbol->st_shndx == SHN_UNDEF ||
                Symbol->st_name >= Names->sh_size) {
                continue;
            }
            Slot = PhFindSlot(&Totals, Bias + Symbol->st_value, NULL, 0);
            if (!Slot->Count) {
                continue;
            }
            Function = &Image->Functions[Slot->Ordinal];
            if (Function->ModuleIndex != ModuleIndex ||
                Function->SymbolStringOffset) {
                continue;
            }
            Name = (const char *)Base + Names->sh_offset + Symbol->st_name;
            if (*Name && memchr(Name, 0, Names->sh_size - Symbol->st_name)) {
                Function->SymbolStringOffset = PhAddString(Image, Name);
            }
            if (Symbol->st_size && Symbol->st_size <= UINT32_MAX) {
                Function->ByteSize = (uint32_t)Symbol->st_size;
            }
        }
    }
}

static
int
PhFindLoadBias(
    _In_ struct dl_phdr_info *Info,
    _In_ size_t Size,
    _Inout_ void *Context
    )
{
    uint64_t *Address = Context;
    PCELF_PHDR Segment;
    uint16_t Index;

    (void)Size;
    for (Index = 0; Index < Info->dlpi_phnum; Index++) {
        Segment = &Info->dlpi_phdr[Index];
        if (Segment->p_type == PT_LOAD &&
            *Address - Info->dlpi_addr - Segment->p_vaddr < Segment->p_memsz) {
            *Address = Info->dlpi_addr;
            return 1;
        }
    }
    return 0;
}

//
// /proc/self/maps yields address-ordered segment bounds, including
// anonymous executable mappings. For a loaded ELF object use the loader's
// relocation bias, which handles PIE, DSOs and fixed-address executables.
//

static
void
PhBuildModules(
    _Inout_ PPH_HOOK_IMAGE Image
    )
{
    FILE *Maps;
    char *Line = NULL;
    size_t Capacity = 0;
    uint64_t Low = 0;
    uint64_t High = 0;
    uint64_t Va;
    int Offset = 0;
    uint32_t Index;
    uint32_t ModuleIndex;
    PPH_SCOPE_MODULE_RECORD Module;
    uint64_t Bias;
    const void *Base;
    size_t Size;
    const char *Path;

    Maps = fopen("/proc/self/maps", "r");
    Index = 0;
    while (Index < Image->Header.NumberOfFunctions) {
        Va = Image->Functions[Index].EntryVa;
        while (Va >= High && Maps && getline(&Line, &Capacity, Maps) > 0) {
            Offset = 0;
            if (sscanf(Line, "%" SCNx64 "-%" SCNx64 " %*s %*s %*s %*s %n",
                       &Low, &High, &Offset) != 2) {
                High = 0;
            }
        }
        ModuleIndex = Image->Header.NumberOfModules++;
        Module = &Image->Modules[ModuleIndex];
        Module->FirstFuncOrdinal = Index;
        Path = "";
        if (Va >= Low && Va < High && Offset) {
            Line[strcspn(Line, "\n")] = 0;
            Path = Line + Offset;
            Module->BaseVa = Low;
            Module->ByteSize = High - Low;
        } else {
            Module->BaseVa = Va;
            Module->ByteSize = 1;
        }
        Module->NameStringOffset = PhAddString(Image, Path);
        do {
            Image->Functions[Index++].ModuleIndex = ModuleIndex;
            Module->FunctionCount++;
        } while (Index < Image->Header.NumberOfFunctions &&
                 Image->Functions[Index].EntryVa - Module->BaseVa <
                 Module->ByteSize);

        Bias = Va;
        if (*Path == '/' && dl_iterate_phdr(PhFindLoadBias, &Bias) &&
            !PhMapFile(Path, &Base, &Size)) {
            PhReadElf(Image, ModuleIndex, Bias, Base, Size);
            PhUnmapFile(Base, Size);
        }
    }
    if (Maps) {
        fclose(Maps);
    }
    free(Line);
}

static
int
PhCompareFunctions(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    PCPH_SCOPE_FUNCTION_RECORD First = Left;
    PCPH_SCOPE_FUNCTION_RECORD Second = Right;

    return (First->EntryVa > Second->EntryVa) -
           (First->EntryVa < Second->EntryVa);
}

static
int32_t
PhWriteTrace(
    _In_ uint64_t DurationNs
    )
{
    PH_HOOK_IMAGE Image = {0};
    PH_SCOPE_EPOCH_META Meta = {0};
    int Saturated = 0;
    uint32_t *Counts;
    const uint32_t *Data;
    uint32_t Count;
    size_t Index;
    PPH_HOOK_SLOT Slot;
    PPH_SCOPE_FUNCTION_RECORD Function;

    if (Totals.Used > UINT32_MAX) {
        return PH_TELEMETRY_OVERFLOW;
    }
    Count = (uint32_t)Totals.Used;
    Image.Modules = calloc(Count ? Count : 1, sizeof(*Image.Modules));
    Image.Functions = calloc(Count ? Count : 1, sizeof(*Image.Functions));
    Counts = calloc(Count ? Count : 1, sizeof(*Counts));
    PhAddString(&Image, "");
    if (!Image.Modules || !Image.Functions || !Counts || !Image.Strings) {
        Image.Status = PH_TELEMETRY_NO_MEMORY;
        goto Cleanup;
    }
    for (Index = 0; Index < Totals.Capacity; Index++) {
        Slot = &Totals.Slots[Index];
        if (Slot->Count) {
            Function = &Image.Functions[Image.Header.NumberOfFunctions++];
            Function->EntryVa = Slot->Target;
            Function->ByteSize = 16;
        }
    }
    qsort(Image.Functions, Count, sizeof(*Image.Functions), PhCompareFunctions);
    for (Index = 0; Index < Count; Index++) {
        Slot = PhFindSlot(&Totals, Image.Functions[Index].EntryVa, NULL, 0);
        Slot->Ordinal = (uint32_t)Index;
        if (Slot->Count > UINT32_MAX) {
            Saturated = 1;
            Counts[Index] = UINT32_MAX;
        } else {
            Counts[Index] = (uint32_t)Slot->Count;
        }
    }
    if (Saturated) {
        fputs("Function counts saturated at UINT32_MAX.\n", stderr);
    }
    PhBuildModules(&Image);
    if (Image.Status) {
        goto Cleanup;
    }
    Image.Header.Flags = PH_SCOPE_FLAG_EXACT_HOOK;
    if (Image.Header.NumberOfModules > 1) {
        Image.Header.Flags |= PH_SCOPE_FLAG_MULTI_MODULE_64;
    }
#if defined(__x86_64__)
    Image.Header.TargetArch = 1;
#elif defined(__aarch64__)
    Image.Header.TargetArch = 2;
#endif
    Image.Header.EpochPeriodNs = DurationNs;
    Image.Header.NumberOfEpochs = 1;
    Meta.DurationNs = DurationNs;
    Data = Counts;
    Image.Status = PhComputeEpoch(Image.Functions, Count, Counts, NULL,
                                  NULL, NULL, &Meta);
    if (!Image.Status) {
        Image.Status = PhTelemetryWriteScopeFile(Output,
                                                &Image.Header,
                                                Image.Modules,
                                                Image.Functions,
                                                &Meta,
                                                &Data,
                                                Image.Strings);
    }

Cleanup:
    free(Counts);
    free(Image.Functions);
    free(Image.Modules);
    free(Image.Strings);
    return Image.Status;
}

static
void
PhHookExit(
    void
    )
{
    PPH_HOOK_RING Current;
    uint64_t DurationNs;
    int Publish;
    int32_t Status;

    Busy = 1;
    DurationNs = PhNow() - StartNs;
    pthread_mutex_lock(&Lock);
    for (Current = Rings; Current; Current = Current->Next) {
        PhDrainRing(Current);
    }
    Publish = atomic_exchange(&Enabled, 0);
    pthread_mutex_unlock(&Lock);
    Status = Publish ? PhWriteTrace(DurationNs) : PH_TELEMETRY_BUILD_FAILED;
    if (Status) {
        fprintf(stderr,
                "PerfectHashHookShim failed to write %s (status %" PRId32 ")\n",
                Output,
                Status);
    }
    free(Totals.Slots);
    free(Output);
}

__attribute__((constructor))
static
void
PhHookStart(
    void
    )
{
    const char *Path;

    Path = getenv("PERFECTHASH_SCOPE_OUT");
    if (!Path || !*Path) {
        return;
    }
    Output = strdup(Path);
    if (!Output || pthread_key_create(&ThreadKey, PhThreadExit) ||
        atexit(PhHookExit)) {
        fprintf(stderr, "PerfectHashHookShim failed to initialize %s.\n", Path);
        free(Output);
        return;
    }
    StartNs = PhNow();
    atomic_store(&Enabled, 1);
}
