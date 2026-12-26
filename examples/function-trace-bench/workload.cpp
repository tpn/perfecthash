// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "workload.hpp"

#include <stdexcept>
#include <utility>
#ifdef _WIN32
#include <windows.h>
extern "C" IMAGE_DOS_HEADER __ImageBase;
#else
#include <dlfcn.h>
#ifdef __linux__
#include <link.h>
#endif
#endif
#ifdef WITH_SQLITE
#include <sqlite3.h>
#endif

extern "C" {
uintptr_t HookBaseVa, HookSize;
Callback HookCallback, ProtectedCallback;
#ifdef HAVE_BRIDGE
void SaveArguments(uint32_t);
#endif
#ifdef INSTRUMENT
__attribute__((no_instrument_function))
void __cyg_profile_func_enter(void *address, void *)
{
    auto rva = reinterpret_cast<uintptr_t>(address) - HookBaseVa;
    if (rva < HookSize) {
        HookCallback(static_cast<uint32_t>(rva));
    }
}

__attribute__((no_instrument_function))
void __cyg_profile_func_exit(void *, void *) {}
#endif
}

// Only change the module bindings with all worker threads stopped.
void SetHook(Callback callback, bool floatingPoint)
{
    HookSize = 0;
    if (!callback) {
        return;
    }
#ifdef _WIN32
    HookBaseVa = reinterpret_cast<uintptr_t>(&__ImageBase);
    auto header = reinterpret_cast<IMAGE_NT_HEADERS*>(HookBaseVa + __ImageBase.e_lfanew);
    auto size = header->OptionalHeader.SizeOfImage;
#else
    Dl_info info{};
    if (!dladdr(&HookSize, &info)) {
        throw std::runtime_error("cannot locate workload image");
    }
    HookBaseVa = reinterpret_cast<uintptr_t>(info.dli_fbase);
#ifdef __linux__
    uintptr_t size = 0;
    dl_iterate_phdr([](dl_phdr_info *image, size_t, void *context) {
        if (image->dlpi_addr != HookBaseVa) {
            return 0;
        }
        auto &end = *static_cast<uintptr_t*>(context);
        for (unsigned i = 0; i < image->dlpi_phnum; ++i) {
            auto &segment = image->dlpi_phdr[i];
            if (segment.p_type == PT_LOAD && segment.p_vaddr + segment.p_memsz > end) {
                end = segment.p_vaddr + segment.p_memsz;
            }
        }
        return 1;
    }, &size);
    if (!size || size > UINT32_MAX) {
        throw std::runtime_error("invalid workload image size");
    }
#else
    // AppleClang's callbacks are image-local. Reject out-of-range RVAs.
    auto size = uintptr_t{1} << 32;
#endif
#endif
    HookCallback = callback;
#ifdef HAVE_BRIDGE
    if (floatingPoint) {
        ProtectedCallback = callback;
        HookCallback = SaveArguments;
    }
#endif
    HookSize = size;
}

#ifdef WITH_SQLITE
namespace {
struct Database {
    sqlite3 *db = nullptr;
    sqlite3_stmt *query = nullptr;

    ~Database()
    {
        if (query) {
            sqlite3_finalize(query);
        }
        if (db) {
            sqlite3_close(db);
        }
    }

    void check(int result, int want = SQLITE_OK)
    {
        if (result != want) {
            throw std::runtime_error(sqlite3_errmsg(db));
        }
    }

    void sql(const char *text)
    {
        check(sqlite3_exec(db, text, nullptr, nullptr, nullptr));
    }

    void run(unsigned phase)
    {
        switch (phase) {
        case 0:
            check(sqlite3_open(":memory:", &db));
            sql("CREATE TABLE book(k INTEGER PRIMARY KEY, v REAL);"
                "WITH RECURSIVE t(x) AS (VALUES(1) UNION ALL "
                "SELECT x+1 FROM t WHERE x<256) "
                "INSERT INTO book SELECT x,x*0.25 FROM t");
            break;
        case 1:
            check(sqlite3_prepare_v2(db,
                "SELECT a.v+b.v FROM book a JOIN book b ON b.k=a.k+1 "
                "WHERE a.k=?1", -1, &query, nullptr));
            break;
        case 2:
            sql("BEGIN");
            for (int i = 0; i < 256; ++i) {
                int id = 1 + i % 255;
                check(sqlite3_bind_int(query, 1, id));
                check(sqlite3_step(query), SQLITE_ROW);
                if (sqlite3_column_double(query, 0) != (2 * id + 1) * 0.25) {
                    throw std::runtime_error("wrong join result");
                }
                check(sqlite3_reset(query));
                if ((i % 32) == 0) {
                    sql("UPDATE book SET v=v+1 WHERE k=1;"
                        "UPDATE book SET v=v-1 WHERE k=1");
                }
            }
            sql("COMMIT");
            break;
        case 3:
            check(sqlite3_finalize(std::exchange(query, nullptr)));
            sql("DROP TABLE book");
            check(sqlite3_close(db));
            db = nullptr;
            break;
        }
    }
};
}
#endif

uint32_t RunWorkload(Workload workload, Callback nextPhase)
{
    Node *banks[] = { Bank0, Bank1, Bank2, Bank3 };
    uint32_t state = 1, random = 7;
#ifdef WITH_SQLITE
    Database database;
#else
    if (workload != Workload::Bank) {
        throw std::runtime_error("configure with TRACE_SQLITE pointing at sqlite3.c");
    }
#endif
    for (unsigned phase = 0; phase < 4; ++phase) {
        nextPhase(phase);
        if (workload != Workload::Sqlite) {
            // Equal mass per octave approximates Zipf(1) within each phase.
            for (unsigned i = 0; i < 16384; ++i) {
                random = 1664525 * random + 1013904223;
                unsigned width = 1u << ((random >> 16) % 10);
                unsigned rank = width - 1 + ((random >> 6) & (width - 1));
                unsigned slot = i < 1024 ? i : rank;
                state = banks[phase][slot](state);
            }
        }
#ifdef WITH_SQLITE
        if (workload != Workload::Bank) {
            database.run(phase);
        }
#endif
    }
    return state;
}
