// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

// Single-threaded CPython 3.12 CLI launcher. No Python API calls or system
// calls on the hook path. Leave instrumentation off for this translation unit.
#include <Python.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#ifdef _WIN32
#include <intrin.h>
#include <windows.h>
#define HOOK_VAR extern __declspec(dllimport)
#else
#include <dlfcn.h>
#include <link.h>
#include <x86intrin.h>
#define HOOK_VAR
#endif

extern "C" {
HOOK_VAR uintptr_t HookBaseVa;
HOOK_VAR uintptr_t HookSize;
HOOK_VAR void (*HookCallback)(uint32_t);
}

#pragma pack(push, 1)
struct Event {
    uint32_t Rva;
    uint16_t Window;
};
#pragma pack(pop)

struct Window {
    uint64_t Ticks;
    unsigned Phase;
};

constexpr size_t Capacity = 1u << 27;
constexpr size_t Width = 65536;
static Event *Events;
static size_t Count;
static unsigned Phase;
static Window Windows[Capacity / Width + 4];
static unsigned WindowCount;

#ifndef _WIN32
__attribute__((target("general-regs-only")))
#endif
static void Record(uint32_t Rva)
{
    size_t Index = Count++;
    if (!Events || Index >= Capacity) {
        return;
    }
    if (Index % Width == 0 || Windows[WindowCount - 1].Phase != Phase) {
        Windows[WindowCount].Ticks = __rdtsc();
        Windows[WindowCount++].Phase = Phase;
    }
    Events[Index].Rva = Rva;
    Events[Index].Window = static_cast<uint16_t>(WindowCount - 1);
}

static int OnAudit(const char *Name, PyObject *, void *)
{
    if (Phase < 3 && !strcmp(Name, "trace.phase")) {
        ++Phase;
    }
    return 0;
}

static uintptr_t LocateImage()
{
#ifdef _WIN32
    HookBaseVa = reinterpret_cast<uintptr_t>(GetModuleHandleW(L"python312.dll"));
    if (!HookBaseVa) {
        return 0;
    }
    auto Dos = reinterpret_cast<IMAGE_DOS_HEADER *>(HookBaseVa);
    auto Nt = reinterpret_cast<IMAGE_NT_HEADERS *>(HookBaseVa + Dos->e_lfanew);
    return Nt->OptionalHeader.SizeOfImage;
#else
    Dl_info Info{};
    if (!dladdr(dlsym(RTLD_DEFAULT, "Py_BytesMain"), &Info)) {
        return 0;
    }
    HookBaseVa = reinterpret_cast<uintptr_t>(Info.dli_fbase);
    uintptr_t Size = 0;
    dl_iterate_phdr([](dl_phdr_info *Image, size_t, void *Data) {
        if (Image->dlpi_addr != HookBaseVa) {
            return 0;
        }
        auto &End = *static_cast<uintptr_t *>(Data);
        for (unsigned Index = 0; Index < Image->dlpi_phnum; ++Index) {
            auto &Header = Image->dlpi_phdr[Index];
            if (Header.p_type == PT_LOAD && Header.p_vaddr + Header.p_memsz > End) {
                End = Header.p_vaddr + Header.p_memsz;
            }
        }
        return 1;
    }, &Size);
    return Size;
#endif
}

int main(int Argc, char **Argv)
{
    using Clock = std::chrono::steady_clock;
    const char *Mode = std::getenv("TRACE_MODE");
    bool Off = Mode && !strcmp(Mode, "off");
    bool Capture = !Off && (!Mode || strcmp(Mode, "count"));
    uintptr_t Size = LocateImage();
    if (!Size || Size > UINT32_MAX || PySys_AddAuditHook(OnAudit, nullptr)) {
        return 1;
    }
    std::unique_ptr<Event[]> Buffer(Capture ? new Event[Capacity] : nullptr);
    Events = Buffer.get();
    HookCallback = Record;
    HookSize = Off ? 0 : Size;
    auto Start = Clock::now();
    auto FirstTick = __rdtsc();
    int Result = Py_BytesMain(Argc, Argv);
    auto Ticks = __rdtsc() - FirstTick;
    auto Elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - Start).count();
    HookSize = 0;
    std::printf("events=%zu elapsed_ns=%lld\n", Count, (long long)Elapsed);
    if (Result || Phase != 3 || (!Off && !Count) || !Ticks) {
        return 1;
    }
    if (!Capture) {
        return 0;
    }
    if (Count > Capacity) {
        std::fprintf(stderr, "trace exceeds buffer capacity\n");
        return 1;
    }
    auto Stream = std::fopen("trace.bin", "wb");
    if (!Stream) {
        return 1;
    }
    auto Written = std::fwrite(Events, sizeof(Event), Count, Stream);
    if (std::fclose(Stream) || Written != Count) {
        return 1;
    }
    Stream = std::fopen("windows.csv", "w");
    if (!Stream) {
        return 1;
    }
    std::fprintf(Stream, "window,phase,timestamp_ns\n");
    for (unsigned Id = 0; Id < WindowCount; ++Id) {
        double Fraction = double(Windows[Id].Ticks - FirstTick) / double(Ticks);
        std::fprintf(Stream, "%u,%u,%.0f\n", Id, Windows[Id].Phase, Fraction * Elapsed);
    }
    bool Failed = std::ferror(Stream);
    return std::fclose(Stream) || Failed;
}
