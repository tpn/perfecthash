// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Solves canonical PerfectHash key sets via perfecthash-core.wasm and emits
// Cutler Normal Form ahead-of-time C11 lookup & benchmark routines plus
// standalone .phwasm1 binary bundles.

import fs from "node:fs";
import path from "node:path";

const [coreWasmPath, repoRoot, outCPath, outMetaPath, fixturesOutDir] =
  process.argv.slice(2);
const coreBytes = fs.readFileSync(coreWasmPath);
const inst = new WebAssembly.Instance(new WebAssembly.Module(coreBytes));
const E = inst.exports;
const mem = E.memory;

const SPECS = [
  {
    id: "HologramMsrClassic",
    datasetId: "hologram-31016",
    keysRel: "keys/HologramWorld-31016.keys",
    hashFunctionId: 1,
    hashName: "MultiplyShiftR",
    layoutFlags: 0,
    pinnedSeeds: [0x41ad0edf, 0x5f8d672d, 0x00000d09, 0, 0],
    rngSeed: 12345n,
  },
  {
    id: "HologramMsrxClassic",
    datasetId: "hologram-31016",
    keysRel: "keys/HologramWorld-31016.keys",
    hashFunctionId: 2,
    hashName: "MultiplyShiftRX",
    layoutFlags: 0,
    pinnedSeeds: [0xc2e3c0b7, 0xe8d9cdf9, 0x00001b10, 0, 0],
    rngSeed: 12345n,
  },
  {
    id: "HologramMul2rxClassic",
    datasetId: "hologram-31016",
    keysRel: "keys/HologramWorld-31016.keys",
    hashFunctionId: 3,
    hashName: "Mulshrolate2RX",
    layoutFlags: 0,
    pinnedSeeds: [0x36b166e3, 0x059700b5, 0x1c080110, 0, 0],
    rngSeed: 12345n,
  },
  {
    id: "HologramXsmrxFastRange",
    datasetId: "hologram-31016",
    keysRel: "keys/HologramWorld-31016.keys",
    hashFunctionId: 5,
    hashName: "XorShiftMultiplyRX",
    layoutFlags: 3,
    pinnedSeeds: null,
    rngSeed: 12345n,
  },
  {
    id: "HologramMxsmrxFastRange",
    datasetId: "hologram-31016",
    keysRel: "keys/HologramWorld-31016.keys",
    hashFunctionId: 6,
    hashName: "MultiplyXorShiftMultiplyRX",
    layoutFlags: 3,
    pinnedSeeds: null,
    rngSeed: 12345n,
  },
  {
    id: "MshtmlMxsmrxFastRange",
    datasetId: "mshtml-37209",
    keysRel: "data/mshtml-37209.keys",
    hashFunctionId: 6,
    hashName: "MultiplyXorShiftMultiplyRX",
    layoutFlags: 3,
    pinnedSeeds: null,
    rngSeed: 12345n,
  },
  {
    id: "MshtmlMxsmrxClassic",
    datasetId: "mshtml-37209",
    keysRel: "data/mshtml-37209.keys",
    hashFunctionId: 6,
    hashName: "MultiplyXorShiftMultiplyRX",
    layoutFlags: 0,
    pinnedSeeds: null,
    rngSeed: 12345n,
  },
];

function emitCVertexExpr(spec, desc) {
  const s1 = `0x${(desc.seed1 >>> 0).toString(16).toUpperCase()}u`;
  const s2 = `0x${(desc.seed2 >>> 0).toString(16).toUpperCase()}u`;
  const s4 = `0x${(desc.seed4 >>> 0).toString(16).toUpperCase()}u`;
  const s5 = `0x${(desc.seed5 >>> 0).toString(16).toUpperCase()}u`;
  const b1 = `${desc.seed3 & 0x1f}u`;
  const b2 = `${(desc.seed3 >>> 8) & 0x1f}u`;
  const b3 = `${(desc.seed3 >>> 16) & 0x1f}u`;
  const hMask = `0x${(desc.hashMask >>> 0).toString(16).toUpperCase()}u`;
  const iMask = `0x${(desc.indexMask >>> 0).toString(16).toUpperCase()}u`;
  const isFastRange = (desc.flags & 2) !== 0;
  const isBipartite = (desc.flags & 1) !== 0 || isFastRange;
  const bank1 = `${desc.bank1Elements >>> 0}u`;
  const bank2 = `${desc.bank2Elements >>> 0}u`;
  const h = spec.hashFunctionId;
  const tbl = `PhAotTable_${spec.id}`;

  const lines = [];
  if (isFastRange) {
    lines.push("    uint32_t U1;");
    lines.push("    uint32_t U2;");
    if (h === 6) {
      lines.push("    uint32_t P1;");
      lines.push("    uint32_t P2;");
    }
    lines.push("    uint32_t V1;");
    lines.push("    uint32_t V2;");
    lines.push("");
    if (h === 1) {
      lines.push(`    U1 = PhAotRotr32(Key * ${s1}, ${b1});`);
      lines.push(`    U2 = PhAotRotr32(Key * ${s2}, ${b2});`);
    } else if (h === 2) {
      lines.push(`    U1 = Key * ${s1};`);
      lines.push(`    U2 = Key * ${s2};`);
    } else if (h === 3) {
      lines.push(`    U1 = PhAotRotr32(Key * ${s1}, ${b2});`);
      lines.push(`    U2 = PhAotRotr32(Key * ${s2}, ${b3});`);
    } else if (h === 5) {
      lines.push(`    U1 = (Key ^ (Key >> ${b2})) * ${s1};`);
      lines.push(`    U2 = (Key ^ (Key >> ${b3})) * ${s2};`);
    } else if (h === 6) {
      lines.push(`    P1 = Key * ${s1};`);
      lines.push(`    P2 = Key * ${s2};`);
      lines.push(`    U1 = (P1 ^ (P1 >> ${b2})) * ${s4};`);
      lines.push(`    U2 = (P2 ^ (P2 >> ${b3})) * ${s5};`);
    } else {
      lines.push(`    U1 = PhAotRotr32(Key * ${s1}, ${b2}) * ${s4};`);
      lines.push(`    U2 = PhAotRotr32(Key * ${s2}, ${b3}) * ${s5};`);
    }
    lines.push(`    V1 = (uint32_t)(((uint64_t)U1 * (uint64_t)${bank1}) >> 32u);`);
    lines.push(`    V2 = ${bank1} + (uint32_t)(((uint64_t)U2 * (uint64_t)${bank2}) >> 32u);`);
    lines.push(`    return ((uint32_t)${tbl}[V1] + (uint32_t)${tbl}[V2]) & ${iMask};`);
    return lines.join("\n");
  }

  const b2Prefix = isBipartite ? `${(desc.hashMask + 1) >>> 0}u + ` : "";
  if (h === 6) {
    lines.push("    uint32_t P1;");
    lines.push("    uint32_t P2;");
  }
  lines.push("    uint32_t V1;");
  lines.push("    uint32_t V2;");
  lines.push("");
  if (h === 1) {
    lines.push(`    V1 = ((Key * ${s1}) >> ${b1}) & ${hMask};`);
    lines.push(`    V2 = ${b2Prefix}(((Key * ${s2}) >> ${b2}) & ${hMask});`);
  } else if (h === 2) {
    lines.push(`    V1 = (Key * ${s1}) >> ${b1};`);
    lines.push(`    V2 = ${b2Prefix}((Key * ${s2}) >> ${b1});`);
  } else if (h === 3) {
    lines.push(`    V1 = PhAotRotr32(Key * ${s1}, ${b2}) >> ${b1};`);
    lines.push(`    V2 = ${b2Prefix}(PhAotRotr32(Key * ${s2}, ${b3}) >> ${b1});`);
  } else if (h === 5) {
    lines.push(`    V1 = ((Key ^ (Key >> ${b2})) * ${s1}) >> ${b1};`);
    lines.push(`    V2 = ${b2Prefix}(((Key ^ (Key >> ${b3})) * ${s2}) >> ${b1});`);
  } else if (h === 6) {
    lines.push(`    P1 = Key * ${s1};`);
    lines.push(`    P2 = Key * ${s2};`);
    lines.push(`    V1 = ((P1 ^ (P1 >> ${b2})) * ${s4}) >> ${b1};`);
    lines.push(`    V2 = ${b2Prefix}(((P2 ^ (P2 >> ${b3})) * ${s5}) >> ${b1});`);
  } else {
    lines.push(`    V1 = (PhAotRotr32(Key * ${s1}, ${b2}) * ${s4}) >> ${b1};`);
    lines.push(`    V2 = ${b2Prefix}((PhAotRotr32(Key * ${s2}, ${b3}) * ${s5}) >> ${b1});`);
  }
  lines.push(`    return ((uint32_t)${tbl}[V1] + (uint32_t)${tbl}[V2]) & ${iMask};`);
  return lines.join("\n");
}

const cChunks = [
`/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashWasmAotFixtures.c

Abstract:

    Auto-generated ahead-of-time (AOT) C11 perfect hash table lookup & benchmark
    fixtures compiled with clang --target=wasm32-unknown-unknown -O3 -msimd128.

--*/

#include <stddef.h>
#include <stdint.h>

#define PH_AOT_EXPORT(Name) __attribute__((export_name(#Name)))
#define PH_AOT_INLINE static inline __attribute__((always_inline))
#define PH_AOT_NOINLINE __attribute__((noinline))

extern unsigned char __heap_base;
static uint32_t PhAotHeapBase = 0u;
static uint32_t PhAotHeapCurrent = 0u;

PH_AOT_EXPORT(PhWasmAotResetHeap)
void
PhWasmAotResetHeap(
    void
    )
{
    uint32_t Base;

    if (PhAotHeapBase == 0u) {
        Base = (uint32_t)(uintptr_t)&__heap_base;
        if (Base < 64u) {
            Base = 64u;
        }
        PhAotHeapBase = (Base + 15u) & ~15u;
    }
    PhAotHeapCurrent = PhAotHeapBase;
}

PH_AOT_EXPORT(PhWasmAotAlloc)
void *
PhWasmAotAlloc(
    uint32_t SizeInBytes,
    uint32_t Alignment
    )
{
    uint32_t Align;
    uint32_t Offset;
    uint32_t End;
    uint32_t CurBytes;
    uint32_t Pages;

    if (PhAotHeapBase == 0u) {
        PhWasmAotResetHeap();
    }
    Align = (Alignment < 8u) ? 8u : Alignment;
    Offset = (PhAotHeapCurrent + (Align - 1u)) & ~(Align - 1u);
    End = Offset + ((SizeInBytes == 0u) ? 8u : SizeInBytes);
    CurBytes = (uint32_t)(__builtin_wasm_memory_size(0) * 65536u);
    if (End > CurBytes) {
        Pages = (End - CurBytes + 65535u) / 65536u;
        if (__builtin_wasm_memory_grow(0, (size_t)Pages) == (size_t)-1) {
            return NULL;
        }
    }
    PhAotHeapCurrent = End;
    return (void *)(uintptr_t)Offset;
}

PH_AOT_INLINE
uint32_t
PhAotRotr32(
    uint32_t Value,
    uint32_t Shift
    )
{
    uint32_t Masked;

    Masked = Shift & 31u;
    if (Masked == 0u) {
        return Value;
    }
    return (Value >> Masked) | (Value << (32u - Masked));
}
`
];

const tablesMeta = [];
fs.mkdirSync(fixturesOutDir, { recursive: true });

for (const spec of SPECS) {
  E.PhWasmResetHeap();
  const keysBuf = fs.readFileSync(path.join(repoRoot, spec.keysRel));
  const n = keysBuf.length >>> 2;
  const kPtr = E.PhWasmAlloc(keysBuf.length, 16);
  new Uint8Array(mem.buffer, kPtr, keysBuf.length).set(keysBuf);
  const outPtr = E.PhWasmAlloc(8, 8);

  let st;
  if (spec.pinnedSeeds) {
    const s = spec.pinnedSeeds;
    st = E.PhWasmBuildChm01FromSeeds(
      kPtr,
      n,
      4,
      spec.hashFunctionId,
      spec.layoutFlags,
      s[0],
      s[1],
      s[2],
      s[3],
      s[4],
      outPtr
    );
  } else {
    st = E.PhWasmSolveChm01(
      kPtr,
      n,
      4,
      spec.hashFunctionId,
      spec.layoutFlags,
      512,
      spec.rngSeed,
      outPtr
    );
  }
  if (st !== 0) {
    throw new Error(`Failed solving AOT fixture ${spec.id}: st=${st}`);
  }
  const descPtr = new DataView(mem.buffer).getUint32(outPtr, true);
  if (E.PhWasmVerifyTable(descPtr, kPtr, n) !== 0) {
    throw new Error(`Verification failed for AOT fixture ${spec.id}`);
  }

  const dv = new DataView(mem.buffer, descPtr, 120);
  const desc = {
    flags: dv.getUint32(8, true),
    assignedBytes: dv.getUint32(20, true),
    numberOfKeys: dv.getUint32(24, true),
    numberOfElements: dv.getUint32(28, true),
    bank1Elements: dv.getUint32(32, true),
    bank2Elements: dv.getUint32(36, true),
    hashMask: dv.getUint32(40, true),
    indexMask: dv.getUint32(44, true),
    seed1: dv.getUint32(48, true),
    seed2: dv.getUint32(52, true),
    seed3: dv.getUint32(56, true),
    seed4: dv.getUint32(60, true),
    seed5: dv.getUint32(64, true),
    tableOffset: dv.getUint32(104, true),
    tableBytes: dv.getUint32(112, true),
    bitsPerKey: dv.getUint32(116, true) / 100,
  };

  const bundleSize = E.PhWasmExportBundleSize(descPtr, 0);
  const bundlePtr = E.PhWasmAlloc(bundleSize, 16);
  const writtenPtr = E.PhWasmAlloc(4, 8);
  if (E.PhWasmExportBundle(descPtr, 0, 0, bundlePtr, bundleSize, writtenPtr) !== 0) {
    throw new Error(`Failed exporting .phwasm1 bundle for ${spec.id}`);
  }
  const bundleFile = `${spec.id}.phwasm`;
  fs.writeFileSync(
    path.join(fixturesOutDir, bundleFile),
    new Uint8Array(mem.buffer, bundlePtr, bundleSize)
  );

  const cType = desc.assignedBytes === 2 ? "uint16_t" : "uint32_t";
  const arr =
    desc.assignedBytes === 2
      ? new Uint16Array(mem.buffer, desc.tableOffset, desc.numberOfElements)
      : new Uint32Array(mem.buffer, desc.tableOffset, desc.numberOfElements);

  const rows = [];
  for (let i = 0; i < arr.length; i += 12) {
    const slice = [];
    for (let j = i; j < Math.min(i + 12, arr.length); j++) {
      slice.push(`${arr[j]}u`);
    }
    rows.push("    " + slice.join(", "));
  }

  const lookupFn = `PhWasmAotLookup_${spec.id}`;
  const tpFn = `PhWasmAotBenchThroughput_${spec.id}`;
  const latFn = `PhWasmAotBenchLatency_${spec.id}`;
  const bodyExpr = emitCVertexExpr(spec, desc);

  cChunks.push(`
static const ${cType} PhAotTable_${spec.id}[${desc.numberOfElements}u] = {
${rows.join(",\n")}
};

PH_AOT_INLINE
uint32_t
PhAotLookupInline_${spec.id}(
    uint32_t Key
    )
{
${bodyExpr}
}

PH_AOT_EXPORT(${lookupFn})
uint32_t
${lookupFn}(
    uint32_t Key
    )
{
    return PhAotLookupInline_${spec.id}(Key);
}

PH_AOT_EXPORT(${tpFn})
PH_AOT_NOINLINE
uint32_t
${tpFn}(
    const uint32_t *Queries,
    uint32_t QueryCount,
    uint32_t Rounds
    )
{
    uint32_t Acc;
    uint32_t Round;
    uint32_t Index;

    Acc = 0u;
    for (Round = 0u; Round < Rounds; Round++) {
        for (Index = 0u; Index < QueryCount; Index++) {
            Acc += PhAotLookupInline_${spec.id}(Queries[Index]);
        }
        Acc ^= Round;
    }
    return Acc;
}

PH_AOT_EXPORT(${latFn})
PH_AOT_NOINLINE
uint32_t
${latFn}(
    const uint32_t *Queries,
    uint32_t QueryMask,
    uint32_t Steps
    )
{
    uint32_t State;
    uint32_t Step;
    uint32_t Key;

    State = 0u;
    for (Step = 0u; Step < Steps; Step++) {
        Key = Queries[(State + Step) & QueryMask];
        State = PhAotLookupInline_${spec.id}(Key) ^ (State >> 3u);
    }
    return State;
}
`);

  tablesMeta.push({
    id: spec.id,
    datasetId: spec.datasetId,
    hashFunctionId: spec.hashFunctionId,
    hashName: spec.hashName,
    layoutFlags: spec.layoutFlags,
    numberOfKeys: desc.numberOfKeys,
    numberOfElements: desc.numberOfElements,
    assignedElementBytes: desc.assignedBytes,
    tableBytes: desc.tableBytes,
    bitsPerKey: desc.bitsPerKey,
    seeds: [desc.seed1, desc.seed2, desc.seed3, desc.seed4, desc.seed5],
    bundleFile: `fixtures/${bundleFile}`,
    lookupExport: lookupFn,
    throughputExport: tpFn,
    latencyExport: latFn,
  });
}

fs.writeFileSync(outCPath, cChunks.join("\n") + "\n");
fs.writeFileSync(outMetaPath, JSON.stringify({ tables: tablesMeta }, null, 2));
