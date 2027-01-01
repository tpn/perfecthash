/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    rawdog.hpp

Abstract:

    Stitch three checked CompactPilot functions and a single PTX entry.
    Each thread accumulates over a grid-stride loop. Only the block totals
    reach global memory.

--*/

#pragma once

// The SDK emits global-only .func fragments. For the small case, redirect
// the index base and its two loads to a per-block copy. Ordered keys stay
// global. Fail explicitly if the expected CompactPilot spelling changes.
void stage_index(std::string& code, const std::string& name)
{
    auto replace = [&](std::string from, std::string to) {
        const auto pos = code.find(from);
        if (pos == std::string::npos) {
            throw std::runtime_error("unexpected CompactPilot PTX: " + from);
        }
        code.replace(pos, from.size(), to);
    };
    const auto start = code.find("mov.u64 %table, ");
    const auto end = code.find(';', start);
    if (end == std::string::npos) {
        throw std::runtime_error("missing CompactPilot table base");
    }
    code.replace(start, end - start, "mov.u64 %table, " + name + "_index");
    replace("ld.global.nc.u8 %r,", "ld.shared.u8 %r,");
    replace("ld.global.nc.u32 %slot,", "ld.shared.u32 %slot,");
}

std::string rawdog_ptx(const Table* tables, bool stage,
                       const CompactPayload* compact, int target)
{
    static_assert(threads == 256);
    std::ostringstream module, copy, probes;
    module << ".version 7.0\n.target sm_" << target << "\n.address_size 64\n";
    for (unsigned i = 0; i < 3; ++i) {
        const auto& d = tables[i].dim;
        const auto name = "dim" + std::to_string(i);
        PH_ONLINE_JIT_CUDA_PTX_OPTIONS opts{};
        opts.SizeOfStruct = sizeof(opts);
        opts.Flags = PH_ONLINE_JIT_CUDA_PTX_FLAG_OMIT_KERNELS |
                     PH_ONLINE_JIT_CUDA_PTX_FLAG_BAKE_DEVICE_POINTERS |
                     PH_ONLINE_JIT_CUDA_PTX_FLAG_CHECK_MEMBERSHIP;
        opts.TargetSmMajor = target / 10;
        opts.TargetSmMinor = target % 10;
        opts.SymbolPrefix = name.c_str();
        opts.TableDataDeviceVa = uintptr_t(tables[i].index.data);
        opts.OrderedKeysDeviceVa = uintptr_t(d.view.OrderedKeys);
        char* text = nullptr;
        ph(PhOnlineJitGetCudaPtxEx(tables[i].handle, &opts, &text, nullptr));
        std::unique_ptr<char, decltype(&PhOnlineJitFreeCudaPtx)>
            owner(text, PhOnlineJitFreeCudaPtx);
        std::string code(text);
        if (stage) {
            const auto bytes = d.view.shared_bytes();
            stage_index(code, name);
            module << ".shared .align 4 .b8 " << name << "_index[" << bytes << "];\n";
            copy << "mov.u64 src, " << opts.TableDataDeviceVa << ";\n"
                 << "mov.u64 dst, " << name << "_index;\n"
                 << "mov.u32 j, tid;\nCopy" << i << ":\n"
                 << "setp.ge.u32 p, j, " << bytes << ";\n"
                 << "@p bra Done" << i << ";\n"
                 << "cvt.u64.u32 off, j;\n"
                 << "add.u64 addr, src, off;\n"
                 << "ld.global.nc.u8 key, [addr];\n"
                 << "add.u64 addr, dst, off;\n"
                 << "st.shared.u8 [addr], key;\n"
                 << "add.u32 j, j, 256;\nbra Copy" << i << ";\nDone" << i << ":\n";
        }
        module << code;
        probes << "{\n.param .b32 arg, slot;\n"
               << "ld.param.u64 src, [keys" << i << "];\n"
               << "mad.wide.u32 addr, row, 4, src;\n"
               << "ld.global.nc.u32 key, [addr];\n"
               << "st.param.b32 [arg], key;\n"
               << "call (slot), " << name << "_lookup, (arg);\n"
               << "ld.param.b32 j, [slot];\n"
               << "setp.eq.u32 p, j, 0xffffffff;\n@p bra Next;\n";
        if (!compact) {
            probes << "mov.u64 src, " << uintptr_t(d.payload) << ";\n"
                   << "mad.wide.u32 addr, j, 8, src;\n"
                   << "ld.global.nc.v2.u32 {category, amount}, [addr];\n";
        } else if (i == 0) {
            probes << "mov.u64 src, " << uintptr_t(compact->first) << ";\n"
                   << "mad.wide.u32 addr, j, 4, src;\n"
                   << "ld.global.nc.u32 amount, [addr];\n"
                   << "shr.u32 category, amount, 16;\n"
                   << "and.b32 amount, amount, 65535;\n";
        } else {
            probes << "mov.u64 src, " << uintptr_t(compact->amount[i - 1]) << ";\n"
                   << "mad.wide.u32 addr, j, 2, src;\n"
                   << "ld.global.nc.u16 amount, [addr];\n";
        }
        if (i == 0) {
            probes << "setp.ge.u32 p, category, threshold;\n@p bra Next;\n";
        }
        probes << "add.u32 value, value, amount;\n}\n";
    }

    module << R"ptx(
.visible .entry RawDogStar(.param .u64 keys0, .param .u64 keys1,
    .param .u64 keys2, .param .u32 n, .param .u32 filter, .param .u64 result)
{
    .reg .pred p;
    .reg .u32 tid, row, stride, limit, threshold, j, key, category, amount, value;
    .reg .u32 hits, lane, delta, other, low, high;
    .reg .u64 src, dst, addr, off, total, part, count;
    .shared .align 16 .b8 partial[128];
    mov.u32 tid, %tid.x;
)ptx" << copy.str() << (stage ? "bar.sync 0;\n" : "") << R"ptx(
    mov.u32 row, %ctaid.x;
    mad.lo.u32 row, row, 256, tid;
    mov.u32 stride, %nctaid.x;
    mul.lo.u32 stride, stride, 256;
    ld.param.u32 limit, [n];
    ld.param.u32 threshold, [filter];
    mov.u32 hits, 0;
    mov.u64 total, 0;
Loop:
    setp.ge.u32 p, row, limit;
    @p bra Reduce;
    mov.u32 value, 0;
)ptx" << probes.str() << R"ptx(
    add.u32 hits, hits, 1;
    cvt.u64.u32 part, value;
    add.u64 total, total, part;
Next:
    add.u32 row, row, stride;
    bra Loop;

Reduce:
    mov.u32 delta, 16;
Shuffle:
    mov.b64 {low, high}, total;
    shfl.sync.down.b32 other, hits, delta, 31, 0xffffffff;
    shfl.sync.down.b32 low, low, delta, 31, 0xffffffff;
    shfl.sync.down.b32 high, high, delta, 31, 0xffffffff;
    mov.b64 part, {low, high};
    add.u64 total, total, part;
    add.u32 hits, hits, other;
    shr.u32 delta, delta, 1;
    setp.ne.u32 p, delta, 0;
    @p bra.uni Shuffle;

    mov.u64 src, partial;
    shr.u32 j, tid, 5;
    mad.wide.u32 addr, j, 16, src;
    and.b32 lane, tid, 31;
    setp.eq.u32 p, lane, 0;
    cvt.u64.u32 count, hits;
    @p st.shared.v2.u64 [addr], {count, total};
    bar.sync 0;
    setp.ne.u32 p, tid, 0;
    @p ret;

    mov.u32 j, 1;
Combine:
    add.u64 src, src, 16;
    ld.shared.v2.u64 {off, part}, [src];
    add.u64 count, count, off;
    add.u64 total, total, part;
    add.u32 j, j, 1;
    setp.lt.u32 p, j, 8;
    @p bra Combine;
    ld.param.u64 dst, [result];
    red.global.add.u64 [dst], count;
    red.global.add.u64 [dst+8], total;
    ret;
}
)ptx";
    return module.str();
}
