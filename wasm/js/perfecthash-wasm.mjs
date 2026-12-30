// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// PerfectHash WebAssembly & Mobile Benchmark SDK (Browser, Web Worker & Node).
//
// Provides:
//   - Binary (.keys), text (.txt / .csv), and .phwasm1 bundle parsing
//   - Freestanding WASM solver bindings (Chm01 across all 6 curated hashes +
//     Classic / Bipartite / FastRange / CacheSkew, and CompactPilot 32/64-bit)
//   - Dynamic "RawDog WASM" bytecode specialization (Scalar + SIMD128 v128)
//   - Precompiled AOT C->WASM canonical fixture dispatch
//   - Thermally-calibrated interleaved AB/BA benchmark harness measuring both
//     Streaming Throughput (ns/key) and Dependent Pointer-Chasing Latency
//     (ns/lookup) against fair WASM & JS baselines
//   - Export to JSON, Markdown summary, and tpn/perfecthash-benchmarks CSV

import {
  PH_HASH_IDS,
  PH_WASM_FLAGS,
  compileRawDogWasmJit,
  supportsWasmSimd128,
} from "./rawdog-wasm-jit.mjs";

export {
  PH_HASH_IDS,
  PH_WASM_FLAGS,
  compileRawDogWasmJit,
  supportsWasmSimd128,
};

/**
 * Little-endian u32 magic at the start of a bundle, the ASCII bytes `PHW1`.
 */
export const PH_BUNDLE_MAGIC = 0x31574850;
/**
 * Size of the fixed .phwasm1 header in bytes.
 */
export const PH_BUNDLE_HEADER_BYTES = 136;

/**
 * IDs, display names, seed counts and default attempt limits for all six hashes.
 */
export const HASH_CATALOG = Object.freeze([
  {
    id: 1,
    name: "MultiplyShiftR",
    shortName: "MSR",
    seeds: 3,
    defaultSolveAttempts: 4096,
    summary: "1 multiply + shift + mask (or rotr in FastRange).",
  },
  {
    id: 2,
    name: "MultiplyShiftRX",
    shortName: "MSRX",
    seeds: 3,
    defaultSolveAttempts: 4096,
    summary: "Fastest 1-multiply maskless lookup kernel.",
  },
  {
    id: 3,
    name: "Mulshrolate2RX",
    shortName: "Mul2RX",
    seeds: 3,
    defaultSolveAttempts: 4096,
    summary: "1 multiply + hardware rotr32 per leg.",
  },
  {
    id: 4,
    name: "Mulshrolate4RX",
    shortName: "Mul4RX",
    seeds: 5,
    defaultSolveAttempts: 4096,
    summary: "2 multiplies + hardware rotr32 per leg.",
  },
  {
    id: 5,
    name: "XorShiftMultiplyRX",
    shortName: "XSMRX",
    seeds: 3,
    defaultSolveAttempts: 512,
    summary: "GF(2) xorshift + 1 multiply; SIMD-friendly & fast fixed-size solve.",
  },
  {
    id: 6,
    name: "MultiplyXorShiftMultiplyRX",
    shortName: "MXSMRX",
    seeds: 5,
    defaultSolveAttempts: 512,
    summary: "Strongest 2-multiply + xorshift mixer; solves dense graphs in ~2 tries.",
  },
]);

/**
 * Return the default Chm01 attempt limit for a hash ID, or 512 for an unknown ID.
 * @param {number|string} hashId
 * @returns {number}
 */
export function defaultMaxSolveAttemptsForHash(hashId) {
  const found = HASH_CATALOG.find((h) => h.id === Number(hashId));
  return found ? found.defaultSolveAttempts : 512;
}

/**
 * Hash IDs mapped to names.
 * @type {Readonly<Record<number, string>>}
 */
export const HASH_NAME_BY_ID = Object.freeze(
  Object.fromEntries(HASH_CATALOG.map((h) => [h.id, h.name]))
);

/**
 * Hash names mapped to IDs.
 * @type {Readonly<Record<string, number>>}
 */
export const HASH_ID_BY_NAME = Object.freeze(
  Object.fromEntries(HASH_CATALOG.map((h) => [h.name, h.id]))
);

/**
 * Chm01 layouts keyed by ID. Pass an entry's `flags` to `PhWasmSolveChm01`.
 */
export const LAYOUT_CATALOG = Object.freeze({
  fastrange: {
    id: "fastrange",
    label: "FastRange (~2.10N, zero-safe)",
    graphName: "FastRange",
    flags: PH_WASM_FLAGS.FastRange | PH_WASM_FLAGS.Bipartite,
  },
  fastrange_skew: {
    id: "fastrange_skew",
    label: "FastRange + CacheSkew",
    graphName: "FastRangeSkew",
    flags:
      PH_WASM_FLAGS.FastRange |
      PH_WASM_FLAGS.Bipartite |
      PH_WASM_FLAGS.CacheSkew,
  },
  classic: {
    id: "classic",
    label: "Classic Power-of-Two (And)",
    graphName: "ClassicPow2",
    flags: 0,
  },
  bipartite: {
    id: "bipartite",
    label: "Bipartite Power-of-Two (And)",
    graphName: "BipartitePow2",
    flags: PH_WASM_FLAGS.Bipartite,
  },
});

/**
 * Sample counts, time targets and query ring sizes for `runBenchmarkSuite`.
 */
export const BENCHMARK_PRESETS = Object.freeze({
  quick: {
    id: "quick",
    label: "Quick Mobile (~3-5s)",
    description: "5 interleaved AB/BA passes, 35ms/pass — ideal for rapid phone checks without thermal throttling.",
    samples: 5,
    targetSampleMs: 35,
    warmupMs: 200,
    queryRingSize: 32768,
    latencyStepsBase: 32768,
  },
  standard: {
    id: "standard",
    label: "Standard (~8-12s)",
    description: "7 interleaved AB/BA passes, 55ms/pass — balanced mobile/tablet accuracy & <1.8% Safari 1ms timer error.",
    samples: 7,
    targetSampleMs: 55,
    warmupMs: 240,
    queryRingSize: 65536,
    latencyStepsBase: 65536,
  },
  thorough: {
    id: "thorough",
    label: "Thorough (~18-25s)",
    description: "9 interleaved AB/BA passes, 80ms/pass — leaderboard-grade quartiles ( >=5 samples, <1.25% timer quantization ).",
    samples: 9,
    targetSampleMs: 80,
    warmupMs: 360,
    queryRingSize: 65536,
    latencyStepsBase: 65536,
  },
});

/**
 * Key files and synthetic key sets offered by the benchmark page.
 */
export const BUNDLED_DATASETS = Object.freeze([
  {
    id: "hologram-31016",
    label: "HologramWorld-31016 (Real PE RVAs, 31,016 u32)",
    kind: "bundled_keys",
    file: "fixtures/HologramWorld-31016.keys",
    keyBits: 32,
    expectedCount: 31016,
    defaultHashId: 5,
    defaultLayout: "fastrange",
    pinnedClassicSeeds: {
      1: [0x41ad0edf, 0x5f8d672d, 0x00000d09, 0, 0],
      2: [0xc2e3c0b7, 0xe8d9cdf9, 0x00001b10, 0, 0],
      3: [0x36b166e3, 0x059700b5, 0x1c080110, 0, 0],
      4: [0xed1baa28, 0x5570f5a6, 0x0e050810, 0x76ea4ff2, 0xba628c02],
    },
    pinnedSeedsByLayout: {
      0: {
        1: [0x41ad0edf, 0x5f8d672d, 0x00000d09, 0, 0],
        2: [0xc2e3c0b7, 0xe8d9cdf9, 0x00001b10, 0, 0],
        3: [0x36b166e3, 0x059700b5, 0x1c080110, 0, 0],
        4: [0xed1baa28, 0x5570f5a6, 0x0e050810, 0x76ea4ff2, 0xba628c02],
      },
      1: {
        1: [0x756b9713, 0xa3243b3b, 0x00000306, 0, 0],
        2: [0xa05f2c47, 0x0a2c1f0b, 0x00000010, 0, 0],
        3: [0xef1227ad, 0xb8b9514d, 0x000b0810, 0, 0],
        4: [0x9f846f67, 0x4332f68d, 0x00110c11, 0x176bc371, 0xe9e381cb],
      },
      3: {
        1: [0x7e730d3d, 0x0113e829, 0x0000141c, 0, 0],
        2: [0x690d7625, 0x587ec581, 0x00000000, 0, 0],
        3: [0xfee69ff9, 0x329d7b85, 0x00160c00, 0, 0],
        4: [0x924bcbf1, 0x52337345, 0x00041e00, 0x00686273, 0x10d9eb0b],
      },
      11: {
        1: [0xccce4249, 0x2f5e78cf, 0x0000151d, 0, 0],
        2: [0x41421053, 0xf3b55429, 0x00000000, 0, 0],
        3: [0x6e30267f, 0xd8976c11, 0x00071e00, 0, 0],
        4: [0x676de919, 0x8b3a402f, 0x00040e00, 0x07073071, 0x409fef6f],
      },
    },
    pinnedBankOverridesByLayout: {
      1: {
        1: [65536, 65536],
        2: [65536, 65536],
        3: [65536, 65536],
      },
      3: {
        1: [65152, 65152],
        2: [65152, 65152],
        3: [65152, 65152],
      },
      11: {
        1: [66592, 65152],
        2: [66592, 65152],
        3: [66592, 65152],
      },
    },
  },
  {
    id: "mshtml-37209",
    label: "mshtml-37209 (32K Cliff Showcase, 37,209 u32)",
    kind: "bundled_keys",
    file: "fixtures/mshtml-37209.keys",
    keyBits: 32,
    expectedCount: 37209,
    defaultHashId: 6,
    defaultLayout: "fastrange",
    pinnedClassicSeeds: {},
    pinnedSeedsByLayout: {
      1: {
        3: [0x1d99ff31, 0x03c40f55, 0x00170210, 0, 0],
      },
      3: {
        1: [0x90af9e0f, 0x8595b089, 0x0000121a, 0, 0],
        2: [0x6ac3151d, 0xa9a5597d, 0x00150b0e, 0, 0],
        3: [0x90af9e0f, 0x8595b089, 0x00121a00, 0, 0],
      },
      11: {
        1: [0x1c45eecf, 0x197aec65, 0x000c0215, 0, 0],
        2: [0xc5b8b6f1, 0x250df5fb, 0x00080f0a, 0, 0],
        3: [0xc2544e43, 0x73703971, 0x00181900, 0, 0],
      },
    },
  },
  {
    id: "synth-4k-u32",
    label: "Synthetic 4,096 Keys (u32, L1 Cache Resident)",
    kind: "synthetic",
    keyBits: 32,
    count: 4096,
    downsizeFriendly: false,
    seed: 0x2026122400001000n,
    defaultHashId: 2,
    defaultLayout: "classic",
  },
  {
    id: "synth-32k-u32",
    label: "Synthetic 32,768 Keys (u32, L1/L2 Boundary)",
    kind: "synthetic",
    keyBits: 32,
    count: 32768,
    downsizeFriendly: false,
    seed: 0x2026122400008000n,
    defaultHashId: 5,
    defaultLayout: "fastrange",
  },
  {
    id: "synth-131k-u32",
    label: "Synthetic 131,072 Keys (u32, Mobile L2 Cache)",
    kind: "synthetic",
    keyBits: 32,
    count: 131072,
    downsizeFriendly: false,
    seed: 0x2026122400020000n,
    defaultHashId: 5,
    defaultLayout: "fastrange",
    pinnedSeedsByLayout: {
      0: {
        1: [0x911973bf, 0x403912fb, 0x0000000e, 0, 0],
        3: [0x12e2cb4f, 0x68c5492f, 0x001f030e, 0, 0],
      },
      1: {
        1: [0xb143494d, 0x4b29d65d, 0x00000d0f, 0, 0],
        3: [0xa816ee79, 0xc75d94a7, 0x001c050f, 0, 0],
      },
    },
  },
  {
    id: "synth-524k-u32",
    label: "Synthetic 524,288 Keys (u32, Mobile SLC / LLC)",
    kind: "synthetic",
    keyBits: 32,
    count: 524288,
    downsizeFriendly: false,
    seed: 0x2026122400080000n,
    defaultHashId: 6,
    defaultLayout: "fastrange",
    pinnedSeedsByLayout: {
      0: {
        1: [0xd9c2b24f, 0x277f18ab, 0x00000c06, 0, 0],
        2: [0x9bed6cb1, 0x9e9a175a, 0x00040a0c, 0, 0],
        3: [0xfff95a5f, 0xc3b1c4ed, 0x001d020c, 0, 0],
      },
      1: {
        1: [0x7fda7e09, 0xb9e94421, 0x0000080c, 0, 0],
        2: [0xf1b056a7, 0xd641ca23, 0x0000000c, 0, 0],
        3: [0x5dda6959, 0xe9d12dd1, 0x0011060c, 0, 0],
        4: [0xf085a3d3, 0x785d6e75, 0x00151a0d, 0x6e05a449, 0xd22f648d],
      },
      3: {
        1: [0xfce98b21, 0x806b1721, 0x00001f0a, 0, 0],
        2: [0x2bac9543, 0x9425b88f, 0x00000000, 0, 0],
        3: [0xfce98b21, 0x806b1721, 0x001f0a00, 0, 0],
      },
      11: {
        1: [0xb9c0c98f, 0xffe6b159, 0x0000031b, 0, 0],
        2: [0x867691fd, 0x5665e867, 0x00000000, 0, 0],
        3: [0x92c92679, 0x979e016f, 0x001e0c00, 0, 0],
      },
    },
    pinnedBankOverridesByLayout: {
      1: {
        1: [1048576, 1048576],
        2: [1048576, 1048576],
        3: [1048576, 1048576],
      },
    },
  },
  {
    id: "synth-64k-u64-downsized",
    label: "Synthetic 65,536 Sparse 64-bit Keys (64->32 Downsize)",
    kind: "synthetic",
    keyBits: 64,
    count: 65536,
    downsizeFriendly: true,
    seed: 0x2026122400640001n,
    defaultHashId: 5,
    defaultLayout: "fastrange",
    pinnedSeedsByLayout: {
      0: {
        1: [0xf008bb7f, 0xa518fec9, 0x0000000f, 0, 0],
      },
      1: {
        1: [0x44b5f865, 0xc3e04a93, 0x00000f10, 0, 0],
      },
    },
  },
  {
    id: "synth-100k-u64-full",
    label: "Synthetic 100,000 Full-Entropy 64-bit Keys (CompactPilot)",
    kind: "synthetic",
    keyBits: 64,
    count: 100000,
    downsizeFriendly: false,
    pilotOnly: true,
    seed: 0x2026122400640002n,
    defaultHashId: 5,
    defaultLayout: "fastrange",
  },
]);

/**
 * Empirically observed single-attempt Chm01 acyclicity rates (% / random seed
 * draw) measured across 4,000–500,000 Monte Carlo trials per cell across all 7
 * bundled Chm01 key sets, 4 graph layouts, and 6 curated hash functions.
 *
 * Cells with `resized2x: true` observed 0 acyclic draws at initial 1x two-bank
 * sizing (e.g., 0 / 100,000 draws on HologramWorld-31016 single-multiply
 * bipartite/FastRange due to equal-sum 4-cycles, and 0 / 4,000 draws at
 * critical 2.00N load on synth-524k-u32 bipartite); their pinned fixed seeds
 * use the 1-resize (2x bank) geometry matching native PerfectHashCreate, with
 * `pct` recording the observed random solve rate at the solvable bank size (or
 * the 1-sided 1/trials upper bound at 1x when `upperBound: true`).
 */
export const EMPIRICAL_SOLVE_OBSERVATIONS = Object.freeze({
  "hologram-31016": {
    fastrange: {
      1: { pct: 0.004, trials: 50000, resized2x: true, baseZeroTrials: 100000 },
      2: { pct: 0.006, trials: 50000, resized2x: true, baseZeroTrials: 100000 },
      3: { pct: 0.014, trials: 50000, resized2x: true, baseZeroTrials: 100000 },
      4: { pct: 0.001, trials: 100000 },
      5: { pct: 28.05, trials: 100000 },
      6: { pct: 30.816, trials: 100000 },
    },
    fastrange_skew: {
      1: { pct: 0.012, trials: 50000, resized2x: true, baseZeroTrials: 100000 },
      2: { pct: 0.01, trials: 50000, resized2x: true, baseZeroTrials: 100000 },
      3: { pct: 0.01, trials: 50000, resized2x: true, baseZeroTrials: 100000 },
      4: { pct: 0.0012, trials: 500000 },
      5: { pct: 30.084, trials: 100000 },
      6: { pct: 35.4, trials: 100000 },
    },
    classic: {
      1: { pct: 0.005, trials: 100000 },
      2: { pct: 0.001, trials: 100000 },
      3: { pct: 0.0018, trials: 500000 },
      4: { pct: 2.222, trials: 100000 },
      5: { pct: 22.744, trials: 100000 },
      6: { pct: 23.625, trials: 100000 },
    },
    bipartite: {
      1: { pct: 0.002, trials: 50000, resized2x: true, baseZeroTrials: 100000 },
      2: { pct: 0.006, trials: 50000, resized2x: true, baseZeroTrials: 100000 },
      3: { pct: 0.002, trials: 50000, resized2x: true, baseZeroTrials: 100000 },
      4: { pct: 0.0008, trials: 500000 },
      5: { pct: 27.804, trials: 100000 },
      6: { pct: 32.354, trials: 100000 },
    },
  },
  "mshtml-37209": {
    fastrange: {
      1: { pct: 0.001, trials: 100000 },
      2: { pct: 0.002, trials: 100000 },
      3: { pct: 0.001, trials: 100000 },
      4: { pct: 8.545, trials: 100000 },
      5: { pct: 27.458, trials: 100000 },
      6: { pct: 31.233, trials: 100000 },
    },
    fastrange_skew: {
      1: { pct: 0.001, trials: 100000 },
      2: { pct: 0.002, trials: 100000 },
      3: { pct: 0.001, trials: 100000 },
      4: { pct: 9.585, trials: 100000 },
      5: { pct: 29.457, trials: 100000 },
      6: { pct: 33.686, trials: 100000 },
    },
    classic: {
      1: { pct: 27.417, trials: 100000 },
      2: { pct: 36.979, trials: 100000 },
      3: { pct: 22.473, trials: 100000 },
      4: { pct: 59.257, trials: 100000 },
      5: { pct: 63.138, trials: 100000 },
      6: { pct: 65.473, trials: 100000 },
    },
    bipartite: {
      1: { pct: 4.352, trials: 100000 },
      2: { pct: 6.953, trials: 100000 },
      3: { pct: 2.472, trials: 100000 },
      4: { pct: 53.406, trials: 100000 },
      5: { pct: 72.549, trials: 100000 },
      6: { pct: 82.285, trials: 100000 },
    },
  },
  "synth-4k-u32": {
    fastrange: {
      1: { pct: 23.49, trials: 10000 },
      2: { pct: 34.0, trials: 10000 },
      3: { pct: 23.33, trials: 10000 },
      4: { pct: 33.96, trials: 10000 },
      5: { pct: 33.86, trials: 10000 },
      6: { pct: 34.02, trials: 10000 },
    },
    fastrange_skew: {
      1: { pct: 22.75, trials: 10000 },
      2: { pct: 33.61, trials: 10000 },
      3: { pct: 22.61, trials: 10000 },
      4: { pct: 33.83, trials: 10000 },
      5: { pct: 34.34, trials: 10000 },
      6: { pct: 34.25, trials: 10000 },
    },
    classic: {
      1: { pct: 12.23, trials: 10000 },
      2: { pct: 14.66, trials: 10000 },
      3: { pct: 10.1, trials: 10000 },
      4: { pct: 14.54, trials: 10000 },
      5: { pct: 13.73, trials: 10000 },
      6: { pct: 14.44, trials: 10000 },
    },
    bipartite: {
      1: { pct: 16.07, trials: 10000 },
      2: { pct: 20.73, trials: 10000 },
      3: { pct: 13.43, trials: 10000 },
      4: { pct: 20.44, trials: 10000 },
      5: { pct: 20.24, trials: 10000 },
      6: { pct: 20.59, trials: 10000 },
    },
  },
  "synth-32k-u32": {
    fastrange: {
      1: { pct: 15.01, trials: 10000 },
      2: { pct: 31.95, trials: 10000 },
      3: { pct: 14.94, trials: 10000 },
      4: { pct: 31.3, trials: 10000 },
      5: { pct: 31.35, trials: 10000 },
      6: { pct: 30.66, trials: 10000 },
    },
    fastrange_skew: {
      1: { pct: 16.87, trials: 10000 },
      2: { pct: 37.69, trials: 10000 },
      3: { pct: 16.74, trials: 10000 },
      4: { pct: 36.87, trials: 10000 },
      5: { pct: 36.27, trials: 10000 },
      6: { pct: 35.53, trials: 10000 },
    },
    classic: {
      1: { pct: 5.23, trials: 10000 },
      2: { pct: 10.36, trials: 10000 },
      3: { pct: 4.78, trials: 10000 },
      4: { pct: 10.17, trials: 10000 },
      5: { pct: 10.4, trials: 10000 },
      6: { pct: 9.99, trials: 10000 },
    },
    bipartite: {
      1: { pct: 6.83, trials: 10000 },
      2: { pct: 14.12, trials: 10000 },
      3: { pct: 6.48, trials: 10000 },
      4: { pct: 14.45, trials: 10000 },
      5: { pct: 14.28, trials: 10000 },
      6: { pct: 14.1, trials: 10000 },
    },
  },
  "synth-131k-u32": {
    fastrange: {
      1: { pct: 8.65, trials: 10000 },
      2: { pct: 27.02, trials: 10000 },
      3: { pct: 8.77, trials: 10000 },
      4: { pct: 30.69, trials: 10000 },
      5: { pct: 31.06, trials: 10000 },
      6: { pct: 30.65, trials: 10000 },
    },
    fastrange_skew: {
      1: { pct: 8.51, trials: 10000 },
      2: { pct: 26.92, trials: 10000 },
      3: { pct: 9.18, trials: 10000 },
      4: { pct: 30.36, trials: 10000 },
      5: { pct: 30.74, trials: 10000 },
      6: { pct: 29.78, trials: 10000 },
    },
    classic: {
      1: { pct: 0.92, trials: 10000 },
      2: { pct: 7.82, trials: 10000 },
      3: { pct: 3.08, trials: 10000 },
      4: { pct: 8.43, trials: 10000 },
      5: { pct: 8.29, trials: 10000 },
      6: { pct: 8.12, trials: 10000 },
    },
    bipartite: {
      1: { pct: 0.98, trials: 10000 },
      2: { pct: 10.05, trials: 10000 },
      3: { pct: 2.27, trials: 10000 },
      4: { pct: 10.99, trials: 10000 },
      5: { pct: 11.55, trials: 10000 },
      6: { pct: 11.59, trials: 10000 },
    },
  },
  "synth-524k-u32": {
    fastrange: {
      1: { pct: 0.0025, trials: 40000, upperBound: true },
      2: { pct: 0.0025, trials: 40000, upperBound: true },
      3: { pct: 0.0025, trials: 40000, upperBound: true },
      4: { pct: 8.95, trials: 4000 },
      5: { pct: 31.15, trials: 4000 },
      6: { pct: 29.375, trials: 4000 },
    },
    fastrange_skew: {
      1: { pct: 0.0025, trials: 40000, upperBound: true },
      2: { pct: 0.0025, trials: 40000, upperBound: true },
      3: { pct: 0.0025, trials: 40000, upperBound: true },
      4: { pct: 8.675, trials: 4000 },
      5: { pct: 32.525, trials: 4000 },
      6: { pct: 29.45, trials: 4000 },
    },
    classic: {
      1: { pct: 0.075, trials: 4000 },
      2: { pct: 0.95, trials: 4000 },
      3: { pct: 0.3, trials: 4000 },
      4: { pct: 4.525, trials: 4000 },
      5: { pct: 6.475, trials: 4000 },
      6: { pct: 6.525, trials: 4000 },
    },
    bipartite: {
      1: { pct: 0.025, trials: 4000, upperBound: true, resized2x: true, baseZeroTrials: 4000 },
      2: { pct: 0.025, trials: 4000, upperBound: true, resized2x: true, baseZeroTrials: 4000 },
      3: { pct: 0.025, trials: 4000, upperBound: true, resized2x: true, baseZeroTrials: 4000 },
      4: { pct: 2.225, trials: 4000 },
      5: { pct: 8.925, trials: 4000 },
      6: { pct: 10.175, trials: 4000 },
    },
  },
  "synth-64k-u64-downsized": {
    fastrange: {
      1: { pct: 12.53, trials: 10000 },
      2: { pct: 34.0, trials: 10000 },
      3: { pct: 11.88, trials: 10000 },
      4: { pct: 30.87, trials: 10000 },
      5: { pct: 31.06, trials: 10000 },
      6: { pct: 31.08, trials: 10000 },
    },
    fastrange_skew: {
      1: { pct: 13.97, trials: 10000 },
      2: { pct: 37.41, trials: 10000 },
      3: { pct: 13.53, trials: 10000 },
      4: { pct: 35.8, trials: 10000 },
      5: { pct: 34.47, trials: 10000 },
      6: { pct: 34.42, trials: 10000 },
    },
    classic: {
      1: { pct: 2.26, trials: 10000 },
      2: { pct: 9.15, trials: 10000 },
      3: { pct: 3.9, trials: 10000 },
      4: { pct: 9.01, trials: 10000 },
      5: { pct: 9.38, trials: 10000 },
      6: { pct: 9.39, trials: 10000 },
    },
    bipartite: {
      1: { pct: 3.17, trials: 10000 },
      2: { pct: 14.51, trials: 10000 },
      3: { pct: 4.74, trials: 10000 },
      4: { pct: 13.48, trials: 10000 },
      5: { pct: 12.63, trials: 10000 },
      6: { pct: 12.94, trials: 10000 },
    },
  },
});

/**
 * Estimate independent random seed attempts needed to reach `confidence`
 * cumulative solve probability given per-attempt percentage `pctPerTry`.
 * @param {number} pctPerTry
 * @param {number} [confidence]
 * @returns {number}
 */
export function attemptsForTargetConfidence(pctPerTry, confidence = 0.99) {
  const p = Math.min(1, Math.max(1e-9, Number(pctPerTry) / 100));
  const conf = Math.min(0.999999, Math.max(0.01, Number(confidence) || 0.99));
  if (p >= conf) {
    return 1;
  }
  return Math.max(1, Math.ceil(Math.log(1 - conf) / Math.log1p(-p)));
}

/**
 * Compute cumulative solve probability (0..100%) within `maxAttempts`
 * independent random seed draws at `pctPerTry`% per attempt.
 * @param {number} pctPerTry
 * @param {number} maxAttempts
 * @returns {number}
 */
export function solveProbabilityWithinBudgetPct(pctPerTry, maxAttempts) {
  const p = Math.min(1, Math.max(0, Number(pctPerTry) / 100));
  const b = Math.max(0, Number(maxAttempts) || 0);
  if (p <= 0 || b <= 0) {
    return 0;
  }
  if (p >= 1) {
    return 100;
  }
  return (1 - Math.exp(b * Math.log1p(-p))) * 100;
}

/**
 * Format a solve percentage (`0..100`) as a human-readable `~X%` or `<X%` label.
 * @param {number} pct
 * @param {boolean} [isUpperBound]
 * @returns {string}
 */
export function formatSolvePctValue(pct, isUpperBound = false) {
  const val = Number(pct);
  if (!Number.isFinite(val) || val <= 0) {
    return "0%";
  }
  const prefix = isUpperBound ? "<" : "~";
  if (val < 1) {
    return `${prefix}${Number(val.toPrecision(2))}%`;
  }
  if (val < 10) {
    return `${prefix}${val.toFixed(1)}%`;
  }
  if (val >= 99.95) {
    return ">99.9%";
  }
  return `${prefix}${Math.round(val)}%`;
}

/**
 * Estimate analytical Chm01 per-attempt solve percentage for uniform random keys
 * when empirical observations are unavailable (e.g. custom uploaded key sets).
 * @param {object} [params]
 * @returns {number}
 */
export function estimateUniformSolvePct({
  numberOfKeys = 32768,
  totalElements = 0,
  isBipartite = true,
  isFastRange = true,
  hashFunctionId = 5,
}) {
  const n = Math.max(8, Number(numberOfKeys) || 32768);
  let vTot = Number(totalElements) || 0;
  if (vTot <= 0) {
    if (isFastRange) {
      const half = Math.ceil((n + Math.floor((n + 19) / 20) + 8) / 32) * 32;
      vTot = half * 2;
    } else {
      let e = 8;
      while (e < n) e *= 2;
      vTot = e * 2;
    }
  }
  const c = vTot / n;
  const critFloor = Math.min(0.26, 0.92 * Math.pow(n, -1 / 6));
  const subCrit =
    c > 2.0005 ? Math.sqrt(Math.max(0, 1 - Math.pow(2 / c, 2))) : 0;
  let baseBip = Math.max(critFloor, subCrit);
  if (!isBipartite) {
    baseBip *= 0.74;
  }
  const hashId = Number(hashFunctionId) || 5;
  let hashFactor =
    hashId === 1
      ? 0.42
      : hashId === 3
        ? 0.39
        : hashId === 4
          ? 0.93
          : hashId === 6
            ? 0.96
            : 1.04;
  if (!isFastRange && hashId === 1 && n >= 16384) {
    const bank = isBipartite ? vTot / 2 : vTot;
    const log2Bank = Math.max(4, Math.round(Math.log2(Math.max(16, bank))));
    const hashShift = Math.max(1, 32 - log2Bank);
    hashFactor *= Math.min(1, Math.pow(4.2 / (hashShift + 1), 1.4));
  }
  return Math.max(0.05, Math.min(92, baseBip * hashFactor * 100));
}

/**
 * Evaluate per-attempt and cumulative solve probability, 99%-confidence attempt
 * count, and whether to dispatch a pre-verified fixed seed for a `(dataset,
 * layout, hash, maxSolveAttempts)` combination.
 * @param {object} [options]
 * @returns {object}
 */
export function evaluateSolveBudgetPolicy({
  datasetId = "hologram-31016",
  layoutId = "fastrange",
  hashFunctionId = 5,
  maxSolveAttempts = null,
  numberOfKeys = null,
  totalElements = 0,
  pilotOnly = false,
  pinnedSeedsByLayout = null,
  pinnedBankOverridesByLayout = null,
  pinnedClassicSeeds = null,
} = {}) {
  const hashId = Number(hashFunctionId) || 5;
  const layoutMeta = LAYOUT_CATALOG[layoutId] || LAYOUT_CATALOG.fastrange;
  const flags = layoutMeta.flags >>> 0;
  const isFastRange = (flags & PH_WASM_FLAGS.FastRange) !== 0;
  const isBipartite = (flags & PH_WASM_FLAGS.Bipartite) !== 0 || isFastRange;
  const budget = Math.max(
    1,
    Number(maxSolveAttempts) || defaultMaxSolveAttemptsForHash(hashId)
  );
  const bundledDs = BUNDLED_DATASETS.find((d) => d.id === datasetId) || null;
  const effectivePilotOnly = Boolean(pilotOnly || bundledDs?.pilotOnly);

  if (effectivePilotOnly) {
    return {
      pilotOnly: true,
      datasetId,
      layoutId: layoutMeta.id,
      layoutFlags: flags,
      hashFunctionId: hashId,
      maxSolveAttempts: budget,
      pctPerTry: null,
      perTryLabel: "Pilot 64b",
      isUpperBound: false,
      observedTrials: null,
      probWithinBudgetPct: null,
      withinBudgetLabel: "N/A",
      attemptsFor99: null,
      unlikelyWithinBudget: false,
      resized2x: false,
      baseZeroTrials: 0,
      resizedBanks: null,
      pinnedSeeds: null,
      hasPinnedSeeds: false,
      useFixedSeed: false,
    };
  }

  const obs =
    EMPIRICAL_SOLVE_OBSERVATIONS[datasetId]?.[layoutMeta.id]?.[hashId] || null;
  const effectiveN =
    Number(numberOfKeys) ||
    bundledDs?.expectedCount ||
    bundledDs?.count ||
    32768;
  const pctPerTry = obs
    ? obs.pct
    : estimateUniformSolvePct({
        numberOfKeys: effectiveN,
        totalElements,
        isBipartite,
        isFastRange,
        hashFunctionId: hashId,
      });
  const isUpperBound = Boolean(obs?.upperBound);
  const resized2x = Boolean(obs?.resized2x);
  const baseZeroTrials = Number(obs?.baseZeroTrials || 0);
  const observedTrials = obs ? obs.trials : null;

  const attemptsFor99 = attemptsForTargetConfidence(pctPerTry, 0.99);
  const probWithinBudgetPct = solveProbabilityWithinBudgetPct(pctPerTry, budget);
  const unlikelyWithinBudget = Boolean(resized2x || budget < attemptsFor99);

  const callerProvidedPins = Boolean(
    (pinnedSeedsByLayout &&
      pinnedSeedsByLayout[flags] &&
      pinnedSeedsByLayout[flags][hashId]) ||
      (flags === 0 && pinnedClassicSeeds && pinnedClassicSeeds[hashId])
  );
  const effectivePinsMap =
    pinnedSeedsByLayout || bundledDs?.pinnedSeedsByLayout || null;
  const effectiveClassicPins =
    pinnedClassicSeeds || bundledDs?.pinnedClassicSeeds || null;
  const effectiveOverridesMap =
    pinnedBankOverridesByLayout ||
    bundledDs?.pinnedBankOverridesByLayout ||
    null;

  const rawPinned =
    effectivePinsMap?.[flags]?.[hashId] ||
    (flags === 0 ? effectiveClassicPins?.[hashId] : null) ||
    null;
  const pinnedSeeds = Array.isArray(rawPinned)
    ? rawPinned.map((v) => v >>> 0)
    : null;
  const rawBanks = effectiveOverridesMap?.[flags]?.[hashId] || null;
  const resizedBanks =
    Array.isArray(rawBanks) && rawBanks.length >= 2
      ? [rawBanks[0] >>> 0, rawBanks[1] >>> 0]
      : null;

  const hasPinnedSeeds = Boolean(pinnedSeeds && pinnedSeeds.length >= 3);
  const useFixedSeed = Boolean(
    hasPinnedSeeds &&
      (unlikelyWithinBudget ||
        Boolean(resizedBanks) ||
        (!bundledDs && callerProvidedPins))
  );

  return {
    pilotOnly: false,
    datasetId,
    layoutId: layoutMeta.id,
    layoutFlags: flags,
    hashFunctionId: hashId,
    maxSolveAttempts: budget,
    pctPerTry,
    perTryLabel: `${formatSolvePctValue(pctPerTry, isUpperBound)}/try`,
    isUpperBound,
    observedTrials,
    probWithinBudgetPct,
    withinBudgetLabel: formatSolvePctValue(probWithinBudgetPct, isUpperBound),
    attemptsFor99,
    unlikelyWithinBudget,
    resized2x,
    baseZeroTrials,
    resizedBanks,
    pinnedSeeds,
    hasPinnedSeeds,
    useFixedSeed,
  };
}

/**
 * Messages keyed by `PH_WASM_STATUS` value.
 */
export const STATUS_MESSAGES = Object.freeze({
  0: "OK",
  1: "Invalid argument",
  2: "Out of WebAssembly memory",
  3: "Input contains duplicate keys (keys must be strictly distinct)",
  4: "Input contains literal key 0 (Classic non-bipartite hashes map 0 to self-loop (0,0); switch layout to FastRange, Bipartite, or CompactPilot)",
  5: "No 32-bit injective DownsizeBitmap exists for this full-entropy 64-bit key set (use CompactPilot for full-entropy 64-bit keys)",
  6: "Fixed-size graph solve budget exhausted before finding an acyclic 2-graph (try MultiplyXorShiftMultiplyRX, XorShiftMultiplyRX, or increase MaxSolveAttempts)",
  7: "Corrupt or unsupported .phwasm1 table bundle",
  8: "Oracle bijective verification failed",
  9: "Unsupported hash function ID",
});

/**
 * Return the `LAYOUT_CATALOG` entry described by a table's flags.
 * @param {number} flags
 * @returns {object}
 */
export function layoutFromFlags(flags) {
  if ((flags & PH_WASM_FLAGS.CacheSkew) !== 0) {
    return LAYOUT_CATALOG.fastrange_skew;
  }
  if ((flags & PH_WASM_FLAGS.FastRange) !== 0) {
    return LAYOUT_CATALOG.fastrange;
  }
  if ((flags & PH_WASM_FLAGS.Bipartite) !== 0) {
    return LAYOUT_CATALOG.bipartite;
  }
  return LAYOUT_CATALOG.classic;
}

/**
 * Return a message for a `PH_WASM_STATUS` value.
 * @param {number} code
 * @returns {string}
 */
export function describeWasmStatus(code) {
  return STATUS_MESSAGES[code] || `WASM error code ${code}`;
}

/**
 * Copy the 120-byte table descriptor at `ptr` into a plain object.
 *
 * `downsizeBitmap` and `globalSeed` are BigInts. The byte offsets stay valid
 * until the table's memory is rewound or reset.
 *
 * @param {ArrayBuffer} memoryBuffer Current buffer of the engine memory.
 * @param {number} ptr Descriptor byte offset.
 * @returns {object}
 */
export function readTableDescriptor(memoryBuffer, ptr) {
  const dv = new DataView(memoryBuffer, ptr, 120);
  return {
    ptr,
    algorithmId: dv.getUint32(0, true),
    hashFunctionId: dv.getUint32(4, true),
    hashName: HASH_NAME_BY_ID[dv.getUint32(4, true)] || "CompactPilot",
    flags: dv.getUint32(8, true),
    keySizeInBytes: dv.getUint32(12, true),
    originalKeySizeInBytes: dv.getUint32(16, true),
    assignedElementSizeInBytes: dv.getUint32(20, true),
    numberOfKeys: dv.getUint32(24, true),
    numberOfTableElements: dv.getUint32(28, true),
    bank1Elements: dv.getUint32(32, true),
    bank2Elements: dv.getUint32(36, true),
    hashMask: dv.getUint32(40, true),
    indexMask: dv.getUint32(44, true),
    seed1: dv.getUint32(48, true),
    seed2: dv.getUint32(52, true),
    seed3: dv.getUint32(56, true),
    seed4: dv.getUint32(60, true),
    seed5: dv.getUint32(64, true),
    solveAttempts: dv.getUint32(68, true),
    downsizeBitmap: dv.getBigUint64(72, true),
    globalSeed: dv.getBigUint64(80, true),
    numParts: dv.getUint32(88, true),
    bucketsPerPart: dv.getUint32(92, true),
    slotsPerPart: dv.getUint32(96, true),
    remapCount: dv.getUint32(100, true),
    tableDataByteOffset: dv.getUint32(104, true),
    remapDataByteOffset: dv.getUint32(108, true),
    tableBytes: dv.getUint32(112, true),
    bitsPerKey: dv.getUint32(116, true) / 100,
    bitsPerKeyX100: dv.getUint32(116, true),
  };
}

function checkedKeyBytes(count, width) {
  const bytes = count * width;
  // Match the core solvers' key limit and never truncate an allocation to i32.
  if (!Number.isInteger(count) || count <= 0 || count > 2 ** 26 || bytes >= 0x7fffffff) {
    throw new Error("Invalid WASM key count or byte length.");
  }
  return bytes;
}

/**
 * Decode a bundle header and check geometry and payload sizes before allocation.
 *
 * `PhWasmLoadBundle` also validates the table geometry before a lookup.
 *
 * @param {Uint8Array} uint8Bytes Complete bundle.
 * @returns {object}
 * @throws {Error} The bundle is too short, unsupported or inconsistent.
 */
export function inspectBundleHeader(uint8Bytes) {
  if (!(uint8Bytes instanceof Uint8Array) || uint8Bytes.byteLength < PH_BUNDLE_HEADER_BYTES) {
    throw new Error("Buffer is too small to be a .phwasm1 bundle.");
  }
  const dv = new DataView(
    uint8Bytes.buffer,
    uint8Bytes.byteOffset,
    PH_BUNDLE_HEADER_BYTES
  );
  const magic = dv.getUint32(0, true);
  if (magic !== PH_BUNDLE_MAGIC) {
    throw new Error(`Invalid .phwasm1 magic: 0x${magic.toString(16)}`);
  }
  const version = dv.getUint32(4, true);
  const algorithmId = dv.getUint32(8, true);
  const hashFunctionId = dv.getUint32(12, true);
  const flags = dv.getUint32(16, true);
  const keySizeInBytes = dv.getUint32(20, true);
  const originalKeySizeInBytes = dv.getUint32(24, true);
  const assignedElementSizeInBytes = dv.getUint32(28, true);
  const numberOfKeys = dv.getUint32(32, true);
  const numberOfTableElements = dv.getUint32(36, true);
  const bank1Elements = dv.getUint32(40, true);
  const bank2Elements = dv.getUint32(44, true);
  const hashMask = dv.getUint32(48, true);
  const indexMask = dv.getUint32(52, true);
  const seed1 = dv.getUint32(56, true);
  const seed2 = dv.getUint32(60, true);
  const seed3 = dv.getUint32(64, true);
  const seed4 = dv.getUint32(68, true);
  const seed5 = dv.getUint32(72, true);
  const solveAttempts = dv.getUint32(76, true);
  const downsizeBitmap = dv.getBigUint64(80, true);
  const globalSeed = dv.getBigUint64(88, true);
  const numParts = dv.getUint32(96, true);
  const bucketsPerPart = dv.getUint32(100, true);
  const slotsPerPart = dv.getUint32(104, true);
  const remapCount = dv.getUint32(108, true);
  const totalBuckets = dv.getBigUint64(112, true);
  const totalSlots = dv.getBigUint64(120, true);
  const tablePayloadBytes = dv.getUint32(128, true);
  const keysPayloadBytes = dv.getUint32(132, true);

  if (version !== 1) {
    throw new Error(`Unsupported .phwasm1 version: ${version}`);
  }
  if (originalKeySizeInBytes !== 4 && originalKeySizeInBytes !== 8) {
    throw new Error("Invalid .phwasm1 key count or key width.");
  }
  const keyBytes = checkedKeyBytes(numberOfKeys, originalKeySizeInBytes);
  if (uint8Bytes.byteLength + tablePayloadBytes + keyBytes >= 0x7fffffff) {
    throw new Error(".phwasm1 payload exceeds the WASM memory limit.");
  }
  const expectedTotal = PH_BUNDLE_HEADER_BYTES + tablePayloadBytes + keysPayloadBytes;
  if (uint8Bytes.byteLength < expectedTotal) {
    throw new Error(
      `Truncated .phwasm1 bundle (${uint8Bytes.byteLength} B < ${expectedTotal} B).`
    );
  }
  const hasEmbeddedFlag = (flags & PH_WASM_FLAGS.EmbeddedKeys) !== 0;
  if (keysPayloadBytes > 0) {
    if (!hasEmbeddedFlag || keysPayloadBytes !== keyBytes) {
      throw new Error("Inconsistent .phwasm1 embedded keys length.");
    }
  } else if (hasEmbeddedFlag) {
    throw new Error("Bundle sets EmbeddedKeys flag with zero keysPayloadBytes.");
  }
  if (algorithmId === 1) {
    const split = (flags & PH_WASM_FLAGS.Bipartite) !== 0;
    // The CHM forest has fewer edges than vertices across both banks.
    if (numberOfKeys >= numberOfTableElements ||
        (assignedElementSizeInBytes !== 2 && assignedElementSizeInBytes !== 4) ||
        Boolean(flags & PH_WASM_FLAGS.Assigned16) !== (assignedElementSizeInBytes === 2) ||
        (assignedElementSizeInBytes === 2 && numberOfKeys > 65536) ||
        numberOfTableElements * assignedElementSizeInBytes > tablePayloadBytes ||
        bank1Elements + bank2Elements !== numberOfTableElements ||
        bank1Elements === 0 || split !== (bank2Elements > 0) ||
        ((flags & PH_WASM_FLAGS.FastRange) && !split) ||
        indexMask + 1 < numberOfKeys) {
      throw new Error("Invalid .phwasm1 CHM table geometry.");
    }
  } else if (algorithmId === 2) {
    const paddedBuckets = Math.ceil(numberOfTableElements / 4) * 4;
    // Match the core's limit of 64 keys per pilot bucket.
    if (numParts * bucketsPerPart !== numberOfTableElements ||
        numberOfTableElements * 64 < numberOfKeys ||
        numParts * slotsPerPart !== numberOfKeys + remapCount ||
        paddedBuckets + remapCount * 4 > tablePayloadBytes) {
      throw new Error("Invalid .phwasm1 CompactPilot table geometry.");
    }
  } else {
    throw new Error(`Unsupported .phwasm1 algorithmId: ${algorithmId}`);
  }

  return {
    magic,
    version,
    algorithmId,
    algorithmName: algorithmId === 1 ? "Chm01" : "CompactPilot",
    hashFunctionId,
    hashName: HASH_NAME_BY_ID[hashFunctionId] || "CompactPilot",
    flags,
    keySizeInBytes,
    originalKeySizeInBytes,
    assignedElementSizeInBytes,
    numberOfKeys,
    numberOfTableElements,
    bank1Elements,
    bank2Elements,
    hashMask,
    indexMask,
    seed1,
    seed2,
    seed3,
    seed4,
    seed5,
    solveAttempts,
    downsizeBitmap,
    globalSeed,
    numParts,
    bucketsPerPart,
    slotsPerPart,
    remapCount,
    totalBuckets,
    totalSlots,
    tablePayloadBytes,
    keysPayloadBytes,
  };
}

/**
 * Parse a .phwasm1 bundle or a binary, text, CSV or JSON key file.
 *
 * Bundles are recognized by their magic. JSON is an array of integers or an
 * object with a `keys` array. Integers above 2^53 - 1 lose precision in JSON,
 * so use text or binary input for those keys.
 *
 * @param {ArrayBuffer|Uint8Array} inputBuffer
 * @param {{fileName?: string, keyBits?: 32|64, format?: "text"}} [options]
 *   `fileName` selects the format. `keyBits` overrides width detection.
 * @returns {object} A record with `kind` set to `"bundle"` or `"keys"`.
 * @throws {Error} The input is empty, malformed or too wide.
 */
export function parseKeysOrBundle(inputBuffer, options = {}) {
  const bytes =
    inputBuffer instanceof Uint8Array
      ? inputBuffer
      : new Uint8Array(inputBuffer);
  const fileName = String(options.fileName || "custom.keys");
  const lower = fileName.toLowerCase();

  // 1. Check .phwasm1 magic header ('PHW1' == 0x31574850 little-endian)
  if (bytes.byteLength >= PH_BUNDLE_HEADER_BYTES) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, 4);
    if (dv.getUint32(0, true) === PH_BUNDLE_MAGIC) {
      const header = inspectBundleHeader(bytes);
      return {
        kind: "bundle",
        fileName,
        bundleBytes: bytes,
        header,
        keyBits: header.originalKeySizeInBytes * 8,
        count: header.numberOfKeys,
      };
    }
  }

  // 2. Text keys (.txt, .csv, .json, or printable ASCII payload)
  if (lower.endsWith(".json")) {
    let parsedJson;
    try {
      parsedJson = JSON.parse(new TextDecoder("utf-8").decode(bytes));
    } catch (err) {
      throw new Error(`Invalid JSON key file: ${err.message}`);
    }
    const rawList = Array.isArray(parsedJson)
      ? parsedJson
      : Array.isArray(parsedJson?.keys)
        ? parsedJson.keys
        : null;
    if (!rawList) {
      throw new Error("JSON key file must be an array of integers or { keys: [...] }.");
    }
    return parseKeysOrBundle(
      new TextEncoder().encode(rawList.join("\n")),
      { ...options, fileName: `${fileName}.txt`, format: "text" }
    );
  }

  const looksText =
    lower.endsWith(".txt") ||
    lower.endsWith(".csv") ||
    (options.format === "text") ||
    (!lower.endsWith(".keys") && isLikelyAsciiNumbers(bytes));

  if (looksText) {
    const text = new TextDecoder("utf-8").decode(bytes);
    const values = [];
    let maxVal = 0n;
    const lines = text.split(/\r\n?|\n/);
    for (let li = 0; li < lines.length; li++) {
      const line = lines[li];
      let commentIdx = 0;
      while (commentIdx < line.length && line[commentIdx] !== "#" &&
             !line.startsWith("//", commentIdx)) {
        commentIdx++;
      }
      const stripped = line.slice(0, commentIdx).trim();
      if (!stripped) {
        continue;
      }
      const tokens = stripped.split(/[\s,]+/);
      for (let ti = 0; ti < tokens.length; ti++) {
        const tok = tokens[ti];
        if (!tok) continue;
        let v;
        try {
          v = BigInt(tok);
        } catch {
          throw new Error(`Invalid integer token '${tok}' on line ${li + 1}`);
        }
        if (v < 0n || v > 0xffffffffffffffffn) {
          throw new Error(`Key '${tok}' on line ${li + 1} is outside unsigned 64-bit range`);
        }
        if (v > maxVal) maxVal = v;
        values.push(v);
      }
    }
    if (values.length === 0) {
      throw new Error("No integer keys found in text input.");
    }
    const requestedBits = options.keyBits === 64 ? 64 : options.keyBits === 32 ? 32 : null;
    const keyBits = requestedBits || (maxVal > 0xffffffffn ? 64 : 32);
    if (keyBits === 32 && maxVal > 0xffffffffn) {
      throw new Error("Text file contains keys > 2^32 - 1; select 64-bit key width.");
    }
    if (keyBits === 32) {
      const arr = new Uint32Array(values.length);
      for (let i = 0; i < values.length; i++) {
        arr[i] = Number(values[i]) >>> 0;
      }
      return {
        kind: "keys",
        fileName,
        keyBits: 32,
        count: arr.length,
        rawBytes: new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength),
      };
    }
    const arr64 = new BigUint64Array(values.length);
    for (let i = 0; i < values.length; i++) {
      arr64[i] = values[i];
    }
    return {
      kind: "keys",
      fileName,
      keyBits: 64,
      count: arr64.length,
      rawBytes: new Uint8Array(arr64.buffer, arr64.byteOffset, arr64.byteLength),
    };
  }

  // 3. Binary .keys file
  const explicitBits =
    options.keyBits === 64 ? 64 : options.keyBits === 32 ? 32 : null;
  const keyBits =
    explicitBits !== null
      ? explicitBits
      : /(?:^|\D)64\.keys$/i.test(fileName)
        ? 64
        : 32;
  const elemBytes = keyBits === 64 ? 8 : 4;
  if (bytes.byteLength === 0 || bytes.byteLength % elemBytes !== 0) {
    throw new Error(
      `Binary key file size (${bytes.byteLength} B) is not a non-zero multiple of ${elemBytes} bytes.`
    );
  }
  return {
    kind: "keys",
    fileName,
    keyBits,
    count: bytes.byteLength / elemBytes,
    rawBytes: bytes,
  };
}

function isLikelyAsciiNumbers(bytes) {
  const checkLen = Math.min(bytes.byteLength, 256);
  if (checkLen === 0) return false;
  for (let i = 0; i < checkLen; i++) {
    const c = bytes[i];
    const ok =
      c === 9 ||
      c === 10 ||
      c === 13 ||
      c === 32 ||
      c === 35 ||
      c === 44 ||
      c === 47 ||
      (c >= 48 && c <= 57) ||
      (c >= 65 && c <= 70) ||
      (c >= 97 && c <= 102) ||
      c === 88 ||
      c === 120;
    if (!ok) return false;
  }
  return true;
}

function computeQuartiles(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  const n = sorted.length;
  const quantile = (p) => {
    if (n === 1) return sorted[0];
    const pos = p * (n - 1);
    const base = Math.floor(pos);
    const rest = pos - base;
    const next = sorted[Math.min(base + 1, n - 1)];
    return sorted[base] + rest * (next - sorted[base]);
  };
  const median = quantile(0.5);
  const q1 = quantile(0.25);
  const q3 = quantile(0.75);
  return {
    min: sorted[0],
    q1,
    median,
    q3,
    max: sorted[n - 1],
    iqr: q3 - q1,
  };
}

/**
 * JavaScript Map.get() baseline loops (Throughput and Dependent Latency).
 */
function buildJsMap32(keysView) {
  const map = new Map();
  for (let i = 0; i < keysView.length; i++) {
    map.set(keysView[i], i);
  }
  return map;
}

function buildJsMap64(keysView64) {
  const map = new Map();
  for (let i = 0; i < keysView64.length; i++) {
    map.set(keysView64[i], i);
  }
  return map;
}

function benchJsMapThroughput(map, queriesTyped, rounds) {
  let acc = 0;
  const n = queriesTyped.length;
  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < n; i++) {
      acc = (acc + (map.get(queriesTyped[i]) | 0)) | 0;
    }
    acc = (acc ^ r) | 0;
  }
  return acc >>> 0;
}

function benchJsMapLatency(map, queriesTyped, queryMask, steps) {
  let state = 0;
  for (let s = 0; s < steps; s++) {
    const k = queriesTyped[(state + s) & queryMask];
    const v = map.get(k) >>> 0;
    state = (v ^ (state >>> 3)) >>> 0;
  }
  return state >>> 0;
}

/**
 * Owner of one `perfecthash-core.wasm` instance and its linear memory.
 *
 * Call the C ABI through `E`. Allocation can grow `memory` and detach existing
 * typed arrays, so create views again after calling an export that allocates.
 */
export class PerfectHashWasmEngine {
  /**
   * Wrap existing instances. Use `PerfectHashWasmEngine.create` to load modules.
   */
  constructor({ coreInstance, aotInstance = null, aotManifest = null }) {
    this.coreInstance = coreInstance;
    this.E = coreInstance.exports;
    this.memory = this.E.memory;
    this.aotInstance = aotInstance;
    this.aotExports = aotInstance ? aotInstance.exports : null;
    this.aotManifest = aotManifest;
    this.simdSupported = supportsWasmSimd128();
    this._aborted = false;
  }

  /**
   * Compile and instantiate the core and, if supplied, the AOT fixture module.
   *
   * A string source is fetched as a URL. Failure to load the optional AOT module
   * leaves `aotInstance` null.
   *
   * @param {{coreWasmSource: string|Response|ArrayBuffer|Uint8Array|WebAssembly.Module,
   *   aotWasmSource?: string|Response|ArrayBuffer|Uint8Array|WebAssembly.Module|null,
   *   aotManifest?: object|null}} options
   * @returns {Promise<PerfectHashWasmEngine>}
   */
  static async create({
    coreWasmSource,
    aotWasmSource = null,
    aotManifest = null,
  }) {
    const coreModule = await PerfectHashWasmEngine._compileModule(coreWasmSource);
    const coreInstance = await WebAssembly.instantiate(coreModule, {});
    const simdOk = supportsWasmSimd128();
    let aotInstance = null;
    if (aotWasmSource && simdOk) {
      try {
        const aotModule = await PerfectHashWasmEngine._compileModule(aotWasmSource);
        aotInstance = await WebAssembly.instantiate(aotModule, {});
      } catch {
        aotInstance = null;
      }
    }
    return new PerfectHashWasmEngine({
      coreInstance,
      aotInstance,
      aotManifest,
    });
  }

  static async _compileModule(source) {
    if (source instanceof WebAssembly.Module) {
      return source;
    }
    if (source instanceof Uint8Array || source instanceof ArrayBuffer) {
      return new WebAssembly.Module(source);
    }
    if (typeof Response !== "undefined" && source instanceof Response) {
      if (WebAssembly.compileStreaming) {
        try {
          return await WebAssembly.compileStreaming(source.clone());
        } catch {
          const buf = await source.arrayBuffer();
          return new WebAssembly.Module(buf);
        }
      }
      return new WebAssembly.Module(await source.arrayBuffer());
    }
    if (typeof source === "string") {
      const resp = await fetch(source);
      if (!resp.ok) {
        throw new Error(`Failed to fetch WASM module ${source}: HTTP ${resp.status}`);
      }
      return PerfectHashWasmEngine._compileModule(resp);
    }
    throw new Error("Unsupported WASM module source.");
  }

  /**
   * Request cancellation. The active suite throws at its next phase or pass.
   */
  abort() {
    this._aborted = true;
  }

  /**
   * Discard every allocation in both arenas and clear the abort request.
   */
  reset() {
    this._aborted = false;
    this.E.PhWasmResetHeap();
    if (this.aotExports && this.aotExports.PhWasmAotResetHeap) {
      this.aotExports.PhWasmAotResetHeap();
    }
  }

  /**
   * Find the AOT fixture for a dataset, hash and layout.
   * @param {string} datasetId
   * @param {number} hashId
   * @param {number} flags
   * @returns {object|null}
   */
  findMatchingAotEntry(datasetId, hashId, flags) {
    if (!this.aotExports || !this.aotManifest || !Array.isArray(this.aotManifest.tables)) {
      return null;
    }
    const normFlags = flags & (PH_WASM_FLAGS.Bipartite | PH_WASM_FLAGS.FastRange | PH_WASM_FLAGS.CacheSkew);
    return (
      this.aotManifest.tables.find(
        (t) =>
          t.datasetId === datasetId &&
          t.hashFunctionId === hashId &&
          (t.layoutFlags >>> 0) === (normFlags >>> 0)
      ) || null
    );
  }

  /**
   * Solve or load a table, compare each tier's checksum and time all tiers.
   *
   * Resets the arena first, which invalidates earlier tables and pointers. Tier
   * order reverses on alternate passes. Run it in a worker to keep the page
   * responsive.
   *
   * @param {object} config Key source, table choices and enabled tiers.
   * @param {(progress: {phase: string, percent: number, detail: string}) => void}
   *   [onProgress]
   * @returns {Promise<object>} JSON-compatible report.
   * @throws {Error} Input, solving or verification fails, or the run is aborted.
   */
  async runBenchmarkSuite(config, onProgress = () => {}) {
    this.reset();
    const preset = BENCHMARK_PRESETS[config.presetId] || BENCHMARK_PRESETS.standard;
    const layoutInfo = LAYOUT_CATALOG[config.layoutId] || LAYOUT_CATALOG.fastrange;
    const hashId = Number(config.hashFunctionId || 5);
    const hashName = HASH_NAME_BY_ID[hashId] || "XorShiftMultiplyRX";
    const maxAttempts = Number(
      config.maxSolveAttempts || defaultMaxSolveAttemptsForHash(hashId)
    );
    const rngSeed = BigInt(config.rngSeed || 12345);
    const yieldToEventLoop = () =>
      new Promise((resolve) => setTimeout(resolve, 0));

    onProgress({
      phase: "prepare",
      percent: 4,
      detail: "Loading key set into WebAssembly linear memory...",
    });
    await yieldToEventLoop();
    if (this._aborted) throw new Error("Benchmark cancelled.");

    // 1. Materialize keys or pre-built bundle in WASM linear memory.
    let keyBytes = 4;
    let numberOfKeys = 0;
    let keysPtr = 0;
    let preloadedChmDesc = null;
    let preloadedPilotDesc = null;
    let keysVerified = true;
    let keylessBundleWarning = null;
    let datasetLabel = config.datasetLabel || config.datasetId || "Custom";
    let fixtureSlug = config.datasetId || "custom";

    const header = config.bundleBytes ? inspectBundleHeader(config.bundleBytes) : null;
    if (!header?.keysPayloadBytes && config.rawKeyBytes != null) {
      if (!(config.rawKeyBytes instanceof Uint8Array)) {
        throw new Error("Expected raw key bytes as a Uint8Array.");
      }
      if (header && config.rawKeyBytes.byteLength !==
          header.numberOfKeys * header.originalKeySizeInBytes) {
        throw new Error("Raw key byte length does not match the .phwasm1 bundle.");
      }
    }

    const outDescPtr = this.E.PhWasmAlloc(8, 8);
    const outKeysOffsetPtr = this.E.PhWasmAlloc(8, 8);
    if (!outDescPtr || !outKeysOffsetPtr) {
      throw new Error("Out of WASM memory initializing Scratch Pointers.");
    }

    if (config.bundleBytes) {
      const bLen = config.bundleBytes.byteLength;
      const bPtr = this.E.PhWasmAlloc(bLen, 16);
      if (!bPtr) throw new Error("Out of WASM memory loading .phwasm1 bundle.");
      new Uint8Array(this.memory.buffer, bPtr, bLen).set(config.bundleBytes);
      const st = this.E.PhWasmLoadBundle(bPtr, bLen, outDescPtr, outKeysOffsetPtr);
      if (st !== 0) throw new Error(describeWasmStatus(st));
      const descPtr = new DataView(this.memory.buffer).getUint32(outDescPtr, true);
      const desc = readTableDescriptor(this.memory.buffer, descPtr);
      keyBytes = desc.originalKeySizeInBytes;
      numberOfKeys = desc.numberOfKeys;
      const embPtr = new DataView(this.memory.buffer).getUint32(outKeysOffsetPtr, true);
      if (embPtr !== 0) {
        keysPtr = embPtr;
        const ver = this.E.PhWasmVerifyTable(descPtr, keysPtr, numberOfKeys);
        if (ver !== 0) {
          throw new Error(`Loaded bundle failed bijective key check: ${describeWasmStatus(ver)}`);
        }
      } else if (config.rawKeyBytes) {
        keysPtr = this.E.PhWasmAlloc(config.rawKeyBytes.byteLength, 16);
        if (!keysPtr) throw new Error("Out of WASM memory allocating key buffer.");
        new Uint8Array(this.memory.buffer, keysPtr, config.rawKeyBytes.byteLength).set(
          config.rawKeyBytes
        );
        const ver = this.E.PhWasmVerifyTable(descPtr, keysPtr, numberOfKeys);
        if (ver !== 0) {
          throw new Error(`Loaded bundle failed bijective key check: ${describeWasmStatus(ver)}`);
        }
      } else {
        // Generate synthetic probe stream when bundle omitted embedded keys
        keysVerified = false;
        keylessBundleWarning =
          "Bundle omits embedded keys: timing synthetic probes without original member-key bijection verification (pack with --include-keys for full oracle verification).";
        keysPtr = this.E.PhWasmAlloc(checkedKeyBytes(numberOfKeys, keyBytes), 16);
        if (!keysPtr) throw new Error("Out of WASM memory allocating synthetic probes.");
        const genSt =
          keyBytes === 4
            ? this.E.PhWasmGenerateKeys32(rngSeed, numberOfKeys, 1, keysPtr)
            : this.E.PhWasmGenerateKeys64(rngSeed, numberOfKeys, 0, keysPtr);
        if (genSt !== 0) throw new Error(describeWasmStatus(genSt));
      }
      if (desc.algorithmId === 1) {
        preloadedChmDesc = desc;
      } else {
        preloadedPilotDesc = desc;
      }
    } else if (config.rawKeyBytes) {
      keyBytes = config.keyBits === 64 ? 8 : 4;
      numberOfKeys = config.rawKeyBytes.byteLength / keyBytes;
      keysPtr = this.E.PhWasmAlloc(checkedKeyBytes(numberOfKeys, keyBytes), 16);
      if (!keysPtr) throw new Error("Out of WASM memory allocating key buffer.");
      new Uint8Array(this.memory.buffer, keysPtr, config.rawKeyBytes.byteLength).set(
        config.rawKeyBytes
      );
    } else {
      // Synthetic generator
      keyBytes = config.keyBits === 64 ? 8 : 4;
      numberOfKeys = Number(config.syntheticCount ?? 32768);
      keysPtr = this.E.PhWasmAlloc(checkedKeyBytes(numberOfKeys, keyBytes), 16);
      if (!keysPtr) throw new Error("Out of WASM memory generating synthetic keys.");
      const synthSeed = BigInt(config.syntheticSeed || 0x20261224n);
      if (keyBytes === 4) {
        const allowZero = layoutInfo.flags !== 0 ? 1 : 0;
        const st = this.E.PhWasmGenerateKeys32(synthSeed, numberOfKeys, allowZero, keysPtr);
        if (st !== 0) throw new Error(describeWasmStatus(st));
      } else {
        const downsizeFriendly = config.downsizeFriendly ? 1 : 0;
        const st = this.E.PhWasmGenerateKeys64(
          synthSeed,
          numberOfKeys,
          downsizeFriendly,
          keysPtr
        );
        if (st !== 0) throw new Error(describeWasmStatus(st));
      }
    }

    // 2. Build shuffled power-of-two query ring so throughput & dependent
    //    latency loops touch the full working set uniformly.
    let queryCount = preset.queryRingSize;
    while (queryCount < numberOfKeys && queryCount < 1048576) {
      queryCount <<= 1;
    }
    const queryMask = queryCount - 1;
    const queriesPtr = this.E.PhWasmAlloc(queryCount * keyBytes, 16);
    if (!queriesPtr) throw new Error("Out of WASM memory allocating query ring.");
    const prepSt =
      keyBytes === 4
        ? this.E.PhWasmPrepareQueries32(keysPtr, numberOfKeys, queryCount, 0x5eed1234n, queriesPtr)
        : this.E.PhWasmPrepareQueries64(keysPtr, numberOfKeys, queryCount, 0x5eed1234n, queriesPtr);
    if (prepSt !== 0) throw new Error(describeWasmStatus(prepSt));

    // 3. Solve / verify Chm01 and CompactPilot tables + baselines.
    let chmDesc = preloadedChmDesc;
    let chmSolveMs = 0;
    let chmSkippedReason = null;
    let usedFixedSeed = false;
    let solvePolicy = null;
    const wantChm = config.enableChm01 !== false && !config.pilotOnly && !preloadedPilotDesc;

    if (wantChm && !chmDesc) {
      solvePolicy = evaluateSolveBudgetPolicy({
        datasetId: fixtureSlug,
        layoutId: layoutInfo.id,
        hashFunctionId: hashId,
        maxSolveAttempts: maxAttempts,
        numberOfKeys,
        pilotOnly: Boolean(config.pilotOnly),
        pinnedSeedsByLayout: config.pinnedSeedsByLayout || null,
        pinnedBankOverridesByLayout: config.pinnedBankOverridesByLayout || null,
        pinnedClassicSeeds: config.pinnedClassicSeeds || null,
      });
      const shouldUseFixedSeed = Boolean(
        config.forceLiveSolve !== true &&
          (solvePolicy.useFixedSeed ||
            (config.forceFixedSeed === true && solvePolicy.hasPinnedSeeds))
      );

      onProgress({
        phase: "solve_chm",
        percent: 12,
        detail: shouldUseFixedSeed
          ? `Building Chm01 from verified fixed seed (${hashName}, ${layoutInfo.graphName})...`
          : `Solving Chm01 (${hashName}, ${layoutInfo.graphName}) for ${numberOfKeys.toLocaleString()} keys...`,
      });
      await yieldToEventLoop();
      if (this._aborted) throw new Error("Benchmark cancelled.");

      const buildFromPinned = (seeds, banks) => {
        if (Array.isArray(banks) && banks.length >= 2) {
          if (typeof this.E.PhWasmBuildChm01FromSeedsEx !== "function") {
            throw new Error(
              "Loaded perfecthash-core.wasm lacks PhWasmBuildChm01FromSeedsEx required for resized-bank fixed seeds."
            );
          }
          return this.E.PhWasmBuildChm01FromSeedsEx(
            keysPtr,
            numberOfKeys,
            keyBytes,
            hashId,
            layoutInfo.flags,
            banks[0] >>> 0,
            banks[1] >>> 0,
            seeds[0] >>> 0,
            seeds[1] >>> 0,
            seeds[2] >>> 0,
            (seeds[3] || 0) >>> 0,
            (seeds[4] || 0) >>> 0,
            outDescPtr
          );
        }
        return this.E.PhWasmBuildChm01FromSeeds(
          keysPtr,
          numberOfKeys,
          keyBytes,
          hashId,
          layoutInfo.flags,
          seeds[0] >>> 0,
          seeds[1] >>> 0,
          seeds[2] >>> 0,
          (seeds[3] || 0) >>> 0,
          (seeds[4] || 0) >>> 0,
          outDescPtr
        );
      };

      let tSolve0 = performance.now();
      let st;
      const aotMatch =
        config.enableAot !== false
          ? this.findMatchingAotEntry(fixtureSlug, hashId, layoutInfo.flags)
          : null;
      if (
        aotMatch &&
        Array.isArray(aotMatch.seeds) &&
        config.forceLiveSolve !== true
      ) {
        // Use exact AOT seeds so AOT C->WASM, RawDog-WASM JIT, and Generic WASM
        // evaluate the EXACT same solved vertex table and produce identical checksums.
        st = buildFromPinned(aotMatch.seeds, null);
        usedFixedSeed = Boolean(shouldUseFixedSeed && st === 0);
      } else if (shouldUseFixedSeed && Array.isArray(solvePolicy.pinnedSeeds)) {
        st = buildFromPinned(solvePolicy.pinnedSeeds, solvePolicy.resizedBanks);
        usedFixedSeed = st === 0;
      } else {
        st = this.E.PhWasmSolveChm01(
          keysPtr,
          numberOfKeys,
          keyBytes,
          hashId,
          layoutInfo.flags,
          maxAttempts,
          rngSeed,
          outDescPtr
        );
        if (
          st === 6 &&
          config.forceLiveSolve !== true &&
          solvePolicy.hasPinnedSeeds &&
          Array.isArray(solvePolicy.pinnedSeeds)
        ) {
          const tFallback0 = performance.now();
          st = buildFromPinned(
            solvePolicy.pinnedSeeds,
            solvePolicy.resizedBanks
          );
          if (st === 0) {
            usedFixedSeed = true;
            tSolve0 = tFallback0;
          }
        }
      }
      chmSolveMs = performance.now() - tSolve0;

      if (st === 0) {
        const descPtr = new DataView(this.memory.buffer).getUint32(outDescPtr, true);
        const ver = this.E.PhWasmVerifyTable(descPtr, keysPtr, numberOfKeys);
        if (ver !== 0) {
          throw new Error(`Chm01 oracle verification failed: ${describeWasmStatus(ver)}`);
        }
        chmDesc = readTableDescriptor(this.memory.buffer, descPtr);
      } else if (config.enableCompactPilot !== false) {
        chmSkippedReason = describeWasmStatus(st);
      } else {
        throw new Error(describeWasmStatus(st));
      }
    }

    let pilotDesc = preloadedPilotDesc;
    let pilotSolveMs = 0;
    const wantPilot = config.enableCompactPilot !== false && !preloadedChmDesc;

    if (wantPilot && !pilotDesc) {
      onProgress({
        phase: "solve_pilot",
        percent: 22,
        detail: `Solving CompactPilot (~2.6 bpk MPHF) for ${numberOfKeys.toLocaleString()} keys...`,
      });
      await yieldToEventLoop();
      if (this._aborted) throw new Error("Benchmark cancelled.");

      const tPilot0 = performance.now();
      const st = this.E.PhWasmSolveCompactPilot(
        keysPtr,
        numberOfKeys,
        keyBytes,
        64,
        rngSeed,
        outDescPtr
      );
      pilotSolveMs = performance.now() - tPilot0;
      if (st !== 0) {
        throw new Error(`CompactPilot solve failed: ${describeWasmStatus(st)}`);
      }
      const descPtr = new DataView(this.memory.buffer).getUint32(outDescPtr, true);
      const ver = this.E.PhWasmVerifyTable(descPtr, keysPtr, numberOfKeys);
      if (ver !== 0) {
        throw new Error(`CompactPilot oracle verification failed: ${describeWasmStatus(ver)}`);
      }
      pilotDesc = readTableDescriptor(this.memory.buffer, descPtr);
    }

    // 4. Assemble candidate execution tiers.
    const tiers = [];
    let rawdogJit = null;
    const activeChmLayout = chmDesc ? layoutFromFlags(chmDesc.flags) : layoutInfo;
    const activeChmGraphName = activeChmLayout.graphName;

    // Tier A: Precompiled AOT C->WASM (when canonical fixture matches!)
    if (chmDesc && config.enableAot !== false && keyBytes === 4) {
      const aotEntry = this.findMatchingAotEntry(fixtureSlug, chmDesc.hashFunctionId, chmDesc.flags);
      if (aotEntry && this.aotExports) {
        const tpFn = this.aotExports[aotEntry.throughputExport];
        const latFn = this.aotExports[aotEntry.latencyExport];
        if (tpFn && latFn) {
          this.aotExports.PhWasmAotResetHeap();
          const aotQPtr = this.aotExports.PhWasmAotAlloc(queryCount * 4, 16);
          const srcQueries = new Uint8Array(this.memory.buffer, queriesPtr, queryCount * 4);
          new Uint8Array(this.aotExports.memory.buffer, aotQPtr, queryCount * 4).set(srcQueries);
          tiers.push({
            id: "aot_c_wasm",
            label: "AOT C -> WASM (clang -O3 -msimd128)",
            shortLabel: "AOT C->WASM",
            family: "perfecthash_chm",
            tierCode: "AOT_C_WASM_O3",
            isa: this.simdSupported ? "wasm-simd128" : "wasm32",
            width: 4,
            tableBits: chmDesc.assignedElementSizeInBytes * 8,
            tableBytes: chmDesc.tableBytes,
            bitsPerKey: chmDesc.bitsPerKey,
            elements: chmDesc.numberOfTableElements,
            graph: activeChmGraphName,
            hash: chmDesc.hashName,
            solveMs: 0,
            jitWarmUs: 0,
            runThroughput: (rounds) => tpFn(aotQPtr, queryCount, rounds) >>> 0,
            runLatency: (steps) => latFn(aotQPtr, queryMask, steps) >>> 0,
          });
        }
      }
    }

    // Tier B & C: Dynamic RawDog-WASM Bytecode JIT (SIMD128 4-wide & Scalar)
    if (chmDesc && config.enableRawDogJit !== false) {
      rawdogJit = compileRawDogWasmJit(chmDesc, this.memory, {
        enableSimd: this.simdSupported,
      });

      if (
        rawdogJit.simdCompiled &&
        rawdogJit.exports.benchThroughputSimd128 &&
        config.mode !== "latency"
      ) {
        // Dependent pointer-chasing latency is strictly 1-wide serial; report
        // 4-wide v128 SIMD128 under the batch throughput contract only so scalar
        // latency is never misreported as a 4-wide SIMD128 measurement.
        tiers.push({
          id: "rawdog_wasm_simd128",
          label: "RawDog-WASM JIT (SIMD128 4-wide v128)",
          shortLabel: "RawDog SIMD128",
          family: "perfecthash_chm",
          tierCode: "RawDog_WASM_SIMD128",
          isa: "wasm-simd128",
          width: 4,
          tableBits: chmDesc.assignedElementSizeInBytes * 8,
          tableBytes: chmDesc.tableBytes,
          bitsPerKey: chmDesc.bitsPerKey,
          elements: chmDesc.numberOfTableElements,
          graph: activeChmGraphName,
          hash: chmDesc.hashName,
          solveMs: chmSolveMs,
          usedFixedSeed,
          jitWarmUs: rawdogJit.compileMicroseconds,
          jitBytes: rawdogJit.byteLength,
          runThroughput: (rounds) =>
            rawdogJit.exports.benchThroughputSimd128(queriesPtr, queryCount, rounds) >>> 0,
          runLatency: null,
        });
      }

      tiers.push({
        id: "rawdog_wasm_scalar",
        label: "RawDog-WASM JIT (Scalar Immediate)",
        shortLabel: "RawDog Scalar",
        family: "perfecthash_chm",
        tierCode: "RawDog_WASM_Scalar",
        isa: "wasm32",
        width: 1,
        tableBits: chmDesc.assignedElementSizeInBytes * 8,
        tableBytes: chmDesc.tableBytes,
        bitsPerKey: chmDesc.bitsPerKey,
        elements: chmDesc.numberOfTableElements,
        graph: activeChmGraphName,
        hash: chmDesc.hashName,
        solveMs: chmSolveMs,
        usedFixedSeed,
        jitWarmUs: rawdogJit.compileMicroseconds,
        jitBytes: rawdogJit.byteLength,
        runThroughput: (rounds) =>
          rawdogJit.exports.benchThroughput(queriesPtr, queryCount, rounds) >>> 0,
        runLatency: (steps) =>
          rawdogJit.exports.benchLatency(queriesPtr, queryMask, steps) >>> 0,
      });
    }

    // Tier D: Generic Table-Driven WASM (Chm01)
    if (chmDesc) {
      tiers.push({
        id: "generic_wasm_chm01",
        label: "Generic Table-Driven WASM (Chm01)",
        shortLabel: "Generic Chm01",
        family: "perfecthash_chm",
        tierCode: "Generic_WASM_Table",
        isa: "wasm32",
        width: 1,
        tableBits: chmDesc.assignedElementSizeInBytes * 8,
        tableBytes: chmDesc.tableBytes,
        bitsPerKey: chmDesc.bitsPerKey,
        elements: chmDesc.numberOfTableElements,
        graph: activeChmGraphName,
        hash: chmDesc.hashName,
        solveMs: chmSolveMs,
        usedFixedSeed,
        jitWarmUs: 0,
        runThroughput: (rounds) =>
          keyBytes === 4
            ? this.E.PhWasmBenchThroughput32(chmDesc.ptr, queriesPtr, queryCount, rounds) >>> 0
            : this.E.PhWasmBenchThroughput64(chmDesc.ptr, queriesPtr, queryCount, rounds) >>> 0,
        runLatency: (steps) =>
          keyBytes === 4
            ? this.E.PhWasmBenchLatency32(chmDesc.ptr, queriesPtr, queryMask, steps) >>> 0
            : this.E.PhWasmBenchLatency64(chmDesc.ptr, queriesPtr, queryMask, steps) >>> 0,
      });
    }

    // Tier E: CompactPilot (~2.55-2.68 bits/key MPHF)
    if (pilotDesc) {
      tiers.push({
        id: "compact_pilot_wasm",
        label: `CompactPilot WASM (~${pilotDesc.bitsPerKey.toFixed(2)} bpk MPHF)`,
        shortLabel: "CompactPilot",
        family: "perfecthash_pilot",
        tierCode: "CompactPilot_WASM",
        isa: "wasm32",
        width: 1,
        tableBytes: pilotDesc.tableBytes,
        bitsPerKey: pilotDesc.bitsPerKey,
        elements: pilotDesc.numberOfTableElements,
        graph: "CompactPilot",
        hash: "SplitMix64Pilot",
        solveMs: pilotSolveMs,
        jitWarmUs: 0,
        runThroughput: (rounds) =>
          keyBytes === 4
            ? this.E.PhWasmBenchThroughput32(pilotDesc.ptr, queriesPtr, queryCount, rounds) >>> 0
            : this.E.PhWasmBenchThroughput64(pilotDesc.ptr, queriesPtr, queryCount, rounds) >>> 0,
        runLatency: (steps) =>
          keyBytes === 4
            ? this.E.PhWasmBenchLatency32(pilotDesc.ptr, queriesPtr, queryMask, steps) >>> 0
            : this.E.PhWasmBenchLatency64(pilotDesc.ptr, queriesPtr, queryMask, steps) >>> 0,
      });
    }

    // Tier F & G & H: Baselines (WASM Open-Addressed Flat Hash, WASM Binary Search, JS Map)
    if (config.enableBaselines !== false) {
      onProgress({
        phase: "build_baselines",
        percent: 30,
        detail: "Building fair WASM Flat Hash, Binary Search, and JS Map baselines...",
      });
      await yieldToEventLoop();

      const flatCap = this.E.PhWasmFlatHashCapacity(numberOfKeys);
      const flatKeyPtr = this.E.PhWasmAlloc(flatCap * keyBytes, 16);
      const flatValPtr = this.E.PhWasmAlloc(flatCap * 4, 16);
      const flatOccPtr = this.E.PhWasmAlloc(flatCap, 16);
      const sortedPtr = this.E.PhWasmAlloc(numberOfKeys * keyBytes, 16);

      if (flatKeyPtr && flatValPtr && flatOccPtr) {
        const flatBytes = flatCap * (keyBytes + 4 + 1);
        const flatBpk = (flatBytes * 8) / numberOfKeys;
        if (keyBytes === 4) {
          this.E.PhWasmBuildFlatHash32(keysPtr, numberOfKeys, flatCap, flatKeyPtr, flatValPtr, flatOccPtr);
        } else {
          this.E.PhWasmBuildFlatHash64(keysPtr, numberOfKeys, flatCap, flatKeyPtr, flatValPtr, flatOccPtr);
        }
        tiers.push({
          id: "baseline_wasm_flathash",
          label: "WASM Open-Addressed Flat Hash (50% load)",
          shortLabel: "WASM FlatHash",
          family: "baseline",
          tierCode: "Baseline_WASM_FlatHash",
          isa: "wasm32",
          width: 1,
          tableBytes: flatBytes,
          bitsPerKey: flatBpk,
          elements: flatCap,
          graph: "LinearProbe50",
          hash: "Fibonacci",
          solveMs: 0,
          jitWarmUs: 0,
          runThroughput: (rounds) =>
            keyBytes === 4
              ? this.E.PhWasmBenchFlatHashThroughput32(
                  flatKeyPtr,
                  flatValPtr,
                  flatOccPtr,
                  flatCap,
                  queriesPtr,
                  queryCount,
                  rounds
                ) >>> 0
              : this.E.PhWasmBenchFlatHashThroughput64(
                  flatKeyPtr,
                  flatValPtr,
                  flatOccPtr,
                  flatCap,
                  queriesPtr,
                  queryCount,
                  rounds
                ) >>> 0,
          runLatency: (steps) =>
            keyBytes === 4
              ? this.E.PhWasmBenchFlatHashLatency32(
                  flatKeyPtr,
                  flatValPtr,
                  flatOccPtr,
                  flatCap,
                  queriesPtr,
                  queryMask,
                  steps
                ) >>> 0
              : this.E.PhWasmBenchFlatHashLatency64(
                  flatKeyPtr,
                  flatValPtr,
                  flatOccPtr,
                  flatCap,
                  queriesPtr,
                  queryMask,
                  steps
                ) >>> 0,
        });
      }

      if (sortedPtr) {
        const sortedBytes = numberOfKeys * keyBytes;
        if (keyBytes === 4) {
          this.E.PhWasmBuildSortedBaseline32(keysPtr, numberOfKeys, sortedPtr);
        } else {
          this.E.PhWasmBuildSortedBaseline64(keysPtr, numberOfKeys, sortedPtr);
        }
        tiers.push({
          id: "baseline_wasm_bsearch",
          label: "WASM Branchless Binary Search",
          shortLabel: "WASM BinarySearch",
          family: "baseline",
          tierCode: "Baseline_WASM_BinarySearch",
          isa: "wasm32",
          width: 1,
          tableBytes: sortedBytes,
          bitsPerKey: keyBytes * 8,
          elements: numberOfKeys,
          graph: "SortedArray",
          hash: "LowerBound",
          solveMs: 0,
          jitWarmUs: 0,
          runThroughput: (rounds) =>
            keyBytes === 4
              ? this.E.PhWasmBenchBinarySearchThroughput32(
                  sortedPtr,
                  numberOfKeys,
                  queriesPtr,
                  queryCount,
                  rounds
                ) >>> 0
              : this.E.PhWasmBenchBinarySearchThroughput64(
                  sortedPtr,
                  numberOfKeys,
                  queriesPtr,
                  queryCount,
                  rounds
                ) >>> 0,
          runLatency: (steps) =>
            keyBytes === 4
              ? this.E.PhWasmBenchBinarySearchLatency32(
                  sortedPtr,
                  numberOfKeys,
                  queriesPtr,
                  queryMask,
                  steps
                ) >>> 0
              : this.E.PhWasmBenchBinarySearchLatency64(
                  sortedPtr,
                  numberOfKeys,
                  queriesPtr,
                  queryMask,
                  steps
                ) >>> 0,
        });
      }

      // Refresh views AFTER all PhWasmAlloc calls (since memory.grow detaches prior ArrayBuffers!).
      // For 64-bit keys, pre-unbox BigInt values into a plain JS Array outside the
      // timed loop so JS Map.get() measures hash lookup rather than BigUint64Array boxing.
      const jsKeysView =
        keyBytes === 4
          ? new Uint32Array(this.memory.buffer, keysPtr, numberOfKeys)
          : new BigUint64Array(this.memory.buffer, keysPtr, numberOfKeys);
      const rawJsQueries =
        keyBytes === 4
          ? new Uint32Array(this.memory.buffer, queriesPtr, queryCount)
          : new BigUint64Array(this.memory.buffer, queriesPtr, queryCount);
      const jsQueriesSeq =
        keyBytes === 4 ? rawJsQueries : Array.from(rawJsQueries);
      const jsMap =
        keyBytes === 4 ? buildJsMap32(jsKeysView) : buildJsMap64(jsKeysView);
      const approxJsMapBytes = numberOfKeys * 36;

      tiers.push({
        id: "baseline_js_map",
        label: "JavaScript Map.get() (Engine Built-in)",
        shortLabel: "JS Map.get()",
        family: "baseline_js",
        tierCode: "Baseline_JS_Map",
        isa: "JS",
        width: 1,
        tableBytes: approxJsMapBytes,
        estimatedFootprint: true,
        bitsPerKey: (approxJsMapBytes * 8) / numberOfKeys,
        elements: numberOfKeys,
        graph: "JSMap",
        hash: "EngineHash",
        solveMs: 0,
        jitWarmUs: 0,
        runThroughput: (rounds) => benchJsMapThroughput(jsMap, jsQueriesSeq, rounds),
        runLatency: (steps) => benchJsMapLatency(jsMap, jsQueriesSeq, queryMask, steps),
      });
    }

    // 5. Oracle Checksum Parity Gate across all Chm01 tiers BEFORE timing!
    const chmTiers = tiers.filter((t) => t.family === "perfecthash_chm");
    if (chmTiers.length > 1) {
      const refTp = chmTiers[0].runThroughput(2);
      const latChmTiers = chmTiers.filter((t) => typeof t.runLatency === "function");
      const refLat = latChmTiers.length > 0 ? latChmTiers[0].runLatency(512) : 0;
      for (let i = 1; i < chmTiers.length; i++) {
        const gotTp = chmTiers[i].runThroughput(2);
        if (gotTp !== refTp) {
          throw new Error(
            `Oracle throughput checksum mismatch between ${chmTiers[0].id} and ${chmTiers[i].id} (${gotTp} vs ${refTp})`
          );
        }
      }
      for (let i = 1; i < latChmTiers.length; i++) {
        const gotLat = latChmTiers[i].runLatency(512);
        if (gotLat !== refLat) {
          throw new Error(
            `Oracle latency checksum mismatch between ${latChmTiers[0].id} and ${latChmTiers[i].id} (${gotLat} vs ${refLat})`
          );
        }
      }
    }

    for (const tier of tiers) {
      tier.oracleChecksum = tier.runThroughput
        ? tier.runThroughput(1) >>> 0
        : tier.runLatency(256) >>> 0;
    }

    // 6. WebKit OMG / V8 TurboFan Tier-Up + Apple Silicon P-Core / Android Prime-Core Ramp Warmup
    onProgress({
      phase: "warmup",
      percent: 38,
      detail: `Warming up WASM optimizing JIT & promoting worker to P-core (${preset.warmupMs} ms)...`,
    });
    await yieldToEventLoop();
    if (this._aborted) throw new Error("Benchmark cancelled.");

    const warmupDeadline = performance.now() + preset.warmupMs;
    let warmupSink = 0;
    while (performance.now() < warmupDeadline) {
      for (const tier of tiers) {
        if (tier.runThroughput) warmupSink ^= tier.runThroughput(1);
        if (tier.runLatency) warmupSink ^= tier.runLatency(4096);
      }
    }

    // 7. Auto-calibrate rounds (throughput) & steps (latency) per tier so each
    //    sample runs >= preset.targetSampleMs (defeating Safari 1ms timer jitter).
    onProgress({
      phase: "calibrate",
      percent: 46,
      detail: `Calibrating iteration budgets for >=${preset.targetSampleMs} ms measurement windows...`,
    });
    await yieldToEventLoop();

    const maxTpRounds = Math.min(
      65536,
      Math.max(1024, Math.floor(0x7fffffff / Math.max(1, queryCount)))
    );
    for (const tier of tiers) {
      tier.tpRounds = tier.runThroughput
        ? calibrateBudget(
            (r) => tier.runThroughput(r),
            1,
            preset.targetSampleMs,
            maxTpRounds
          )
        : 0;
      tier.latSteps = tier.runLatency
        ? calibrateBudget(
            (s) => tier.runLatency(s),
            preset.latencyStepsBase,
            Math.max(25, Math.round(preset.targetSampleMs * 0.75)),
            16777216
          )
        : 0;
      tier.tpSamplesNs = [];
      tier.latSamplesNs = [];
      tier.tpWindowMs = [];
      tier.latWindowMs = [];
      tier.sink = warmupSink >>> 0;
    }

    // 8. Interleaved AB/BA paired passes across all tiers!
    const totalPasses = preset.samples;
    const contractsToRun =
      config.mode === "throughput"
        ? ["throughput"]
        : config.mode === "latency"
          ? ["latency"]
          : ["throughput", "latency"];

    for (let pass = 0; pass < totalPasses; pass++) {
      if (this._aborted) throw new Error("Benchmark cancelled.");
      const pct = 50 + Math.round(((pass + 1) / totalPasses) * 46);
      const orderDesc = pass % 2 === 0 ? "A->B" : "B->A";
      onProgress({
        phase: "measure",
        percent: pct,
        detail: `Measuring interleaved pass ${pass + 1}/${totalPasses} (${orderDesc})...`,
      });
      await yieldToEventLoop();

      const orderedTiers = pass % 2 === 0 ? tiers : [...tiers].reverse();
      for (const tier of orderedTiers) {
        if (contractsToRun.includes("throughput") && tier.runThroughput) {
          const ops = queryCount * tier.tpRounds;
          const t0 = performance.now();
          const chk = tier.runThroughput(tier.tpRounds);
          const elapsedMs = performance.now() - t0;
          tier.sink = (tier.sink ^ chk) >>> 0;
          tier.tpWindowMs.push(elapsedMs);
          tier.tpSamplesNs.push((elapsedMs * 1e6) / ops);
        }
        if (contractsToRun.includes("latency") && tier.runLatency) {
          const ops = tier.latSteps;
          const t0 = performance.now();
          const chk = tier.runLatency(tier.latSteps);
          const elapsedMs = performance.now() - t0;
          tier.sink = (tier.sink ^ chk) >>> 0;
          tier.latWindowMs.push(elapsedMs);
          tier.latSamplesNs.push((elapsedMs * 1e6) / ops);
        }
      }
    }

    // 9. Summarize statistics, speedups, thermal drift, and leaderboard CSV.
    const results = tiers.map((tier) => {
      const tpStats =
        tier.tpSamplesNs.length > 0 ? computeQuartiles(tier.tpSamplesNs) : null;
      const latStats =
        tier.latSamplesNs.length > 0 ? computeQuartiles(tier.latSamplesNs) : null;
      const driftSource =
        tier.tpSamplesNs.length >= 4
          ? tier.tpSamplesNs
          : tier.latSamplesNs.length >= 4
            ? tier.latSamplesNs
            : [];

      let driftPct = 0;
      if (driftSource.length >= 4) {
        const half = Math.floor(driftSource.length / 2);
        const firstHalf =
          driftSource.slice(0, half).reduce((a, b) => a + b, 0) / half;
        const secondHalf =
          driftSource.slice(-half).reduce((a, b) => a + b, 0) / half;
        driftPct = firstHalf > 0 ? ((secondHalf - firstHalf) / firstHalf) * 100 : 0;
      }

      return {
        id: tier.id,
        label: tier.label,
        shortLabel: tier.shortLabel,
        family: tier.family,
        tierCode: tier.tierCode,
        isa: tier.isa,
        width: tier.width,
        tableBits: tier.tableBits || keyBytes * 8,
        graph: tier.graph,
        hash: tier.hash,
        elements: tier.elements,
        tableBytes: tier.tableBytes,
        estimatedFootprint: Boolean(tier.estimatedFootprint),
        bitsPerKey: Number(tier.bitsPerKey.toFixed(2)),
        solveMs: Number(tier.solveMs.toFixed(2)),
        usedFixedSeed: Boolean(tier.usedFixedSeed),
        jitWarmUs: Number((tier.jitWarmUs || 0).toFixed(1)),
        jitBytes: tier.jitBytes || 0,
        samples: totalPasses,
        throughputQueriesPerSample: queryCount * tier.tpRounds,
        latencyQueriesPerSample: tier.latSteps,
        medianSampleWindowMs:
          tier.tpWindowMs.length > 0
            ? Number(computeQuartiles(tier.tpWindowMs).median.toFixed(1))
            : tier.latWindowMs.length > 0
              ? Number(computeQuartiles(tier.latWindowMs).median.toFixed(1))
              : 0,
        checksum: tier.oracleChecksum,
        driftPct: Number(driftPct.toFixed(2)),
        throughput: tpStats
          ? {
              medianNsPerKey: Number(tpStats.median.toFixed(3)),
              q1NsPerKey: Number(tpStats.q1.toFixed(3)),
              q3NsPerKey: Number(tpStats.q3.toFixed(3)),
              iqrNsPerKey: Number(tpStats.iqr.toFixed(3)),
              minNsPerKey: Number(tpStats.min.toFixed(3)),
              gkeysPerSec: Number((1 / Math.max(tpStats.median, 1e-6)).toFixed(4)),
              mkeysPerSec: Number((1000 / Math.max(tpStats.median, 1e-6)).toFixed(1)),
              peakGkeysPerSec: Number((1 / Math.max(tpStats.min, 1e-6)).toFixed(4)),
              peakMkeysPerSec: Number((1000 / Math.max(tpStats.min, 1e-6)).toFixed(1)),
              rawSamplesNs: tier.tpSamplesNs.map((v) => Number(v.toFixed(3))),
            }
          : null,
        latency: latStats
          ? {
              medianNsPerLookup: Number(latStats.median.toFixed(3)),
              q1NsPerLookup: Number(latStats.q1.toFixed(3)),
              q3NsPerLookup: Number(latStats.q3.toFixed(3)),
              iqrNsPerLookup: Number(latStats.iqr.toFixed(3)),
              minNsPerLookup: Number(latStats.min.toFixed(3)),
              mopsPerSec: Number((1000 / Math.max(latStats.median, 1e-6)).toFixed(1)),
              peakMopsPerSec: Number((1000 / Math.max(latStats.min, 1e-6)).toFixed(1)),
              rawSamplesNs: tier.latSamplesNs.map((v) => Number(v.toFixed(3))),
            }
          : null,
      };
    });

    const jsMapRow = results.find((r) => r.id === "baseline_js_map");
    const genericRow = results.find((r) => r.id === "generic_wasm_chm01");

    for (const row of results) {
      if (row.throughput) {
        row.throughput.speedupVsJsMap =
          jsMapRow && jsMapRow.throughput
            ? Number(
                (
                  jsMapRow.throughput.medianNsPerKey /
                  row.throughput.medianNsPerKey
                ).toFixed(2)
              )
            : null;
        row.throughput.speedupVsGenericWasm =
          genericRow && genericRow.throughput
            ? Number(
                (
                  genericRow.throughput.medianNsPerKey /
                  row.throughput.medianNsPerKey
                ).toFixed(2)
              )
            : null;
      }
      if (row.latency) {
        row.latency.speedupVsJsMap =
          jsMapRow && jsMapRow.latency
            ? Number(
                (
                  jsMapRow.latency.medianNsPerLookup /
                  row.latency.medianNsPerLookup
                ).toFixed(2)
              )
            : null;
      }
    }

    onProgress({
      phase: "done",
      percent: 100,
      detail: "Benchmark suite complete.",
    });

    return {
      schemaVersion: "1.0.0",
      timestampUtc: new Date().toISOString(),
      dataset: {
        id: fixtureSlug,
        label: datasetLabel,
        numberOfKeys,
        keyBits: keyBytes * 8,
        queryRingSize: queryCount,
        keysVerified,
      },
      configuration: {
        presetId: preset.id,
        presetLabel: preset.label,
        maxSolveAttempts: maxAttempts,
        hashFunctionId: chmDesc
          ? chmDesc.hashFunctionId
          : !wantChm && pilotDesc
            ? 0
            : hashId,
        hashFunctionName: chmDesc
          ? chmDesc.hashName
          : !wantChm && pilotDesc
            ? "CompactPilot"
            : hashName,
        layoutId: chmDesc
          ? activeChmLayout.id
          : !wantChm && pilotDesc
            ? "compact_pilot"
            : layoutInfo.id,
        layoutName: chmDesc
          ? activeChmGraphName
          : !wantChm && pilotDesc
            ? "CompactPilot"
            : layoutInfo.graphName,
        samples: totalPasses,
        targetSampleMs: preset.targetSampleMs,
        simd128Supported: this.simdSupported,
        usedFixedSeed,
        solvePolicy: solvePolicy
          ? {
              pctPerTry: solvePolicy.pctPerTry,
              perTryLabel: solvePolicy.perTryLabel,
              isUpperBound: solvePolicy.isUpperBound,
              observedTrials: solvePolicy.observedTrials,
              probWithinBudgetPct: solvePolicy.probWithinBudgetPct,
              withinBudgetLabel: solvePolicy.withinBudgetLabel,
              attemptsFor99: solvePolicy.attemptsFor99,
              unlikelyWithinBudget: solvePolicy.unlikelyWithinBudget,
              resized2x: solvePolicy.resized2x,
              baseZeroTrials: solvePolicy.baseZeroTrials,
              resizedBanks: solvePolicy.resizedBanks,
              useFixedSeed: usedFixedSeed,
            }
          : null,
        chmSkippedReason: chmSkippedReason || keylessBundleWarning,
      },
      chmTable: chmDesc
        ? {
            hashName: chmDesc.hashName,
            numberOfKeys: chmDesc.numberOfKeys,
            numberOfTableElements: chmDesc.numberOfTableElements,
            bank1Elements: chmDesc.bank1Elements,
            bank2Elements: chmDesc.bank2Elements,
            assignedElementBytes: chmDesc.assignedElementSizeInBytes,
            tableBytes: chmDesc.tableBytes,
            bitsPerKey: chmDesc.bitsPerKey,
            solveAttempts: chmDesc.solveAttempts,
            usedFixedSeed,
            resized2x: Boolean(usedFixedSeed && solvePolicy?.resized2x),
            solveMs: Number(chmSolveMs.toFixed(2)),
            seeds: [
              chmDesc.seed1,
              chmDesc.seed2,
              chmDesc.seed3,
              chmDesc.seed4,
              chmDesc.seed5,
            ],
            downsizeBitmapHex:
              chmDesc.downsizeBitmap !== 0n
                ? `0x${chmDesc.downsizeBitmap.toString(16).padStart(16, "0")}`
                : null,
          }
        : null,
      compactPilotTable: pilotDesc
        ? {
            numberOfKeys: pilotDesc.numberOfKeys,
            numParts: pilotDesc.numParts,
            bucketsPerPart: pilotDesc.bucketsPerPart,
            slotsPerPart: pilotDesc.slotsPerPart,
            remapCount: pilotDesc.remapCount,
            tableBytes: pilotDesc.tableBytes,
            bitsPerKey: pilotDesc.bitsPerKey,
            solveAttempts: pilotDesc.solveAttempts,
            solveMs: Number(pilotSolveMs.toFixed(2)),
          }
        : null,
      results,
    };
  }
}

function calibrateBudget(fn, initialUnit, targetMs, maxBudget) {
  let budget = initialUnit;
  while (budget < maxBudget) {
    const t0 = performance.now();
    fn(budget);
    const dt = performance.now() - t0;
    if (dt >= targetMs) {
      return budget;
    }
    if (dt <= 2) {
      budget = Math.min(maxBudget, budget * 4);
    } else {
      const scale = Math.max(2, Math.ceil((targetMs * 1.12) / dt));
      budget = Math.min(maxBudget, budget * Math.min(scale, 8));
    }
  }
  return budget;
}

/**
 * Format a benchmark report as 19-column CSV with one row per tier and contract.
 * @param {object} report Result of `runBenchmarkSuite`.
 * @param {{deviceName?: string, cpu?: string, os?: string}} [deviceMeta]
 * @returns {string}
 */
export function formatLeaderboardCsv(report, deviceMeta = {}) {
  const cols = [
    "cpu",
    "os",
    "fixture",
    "n",
    "graph",
    "bits",
    "hash",
    "elements",
    "contract",
    "tier",
    "width",
    "isa",
    "samples",
    "queries",
    "ns_per_key",
    "q1_ns_per_key",
    "q3_ns_per_key",
    "min_ns_per_key",
    "gkeys_per_s",
  ];
  const cpu = csvEscape(deviceMeta.deviceName || deviceMeta.cpu || "Browser-WASM");
  const os = csvEscape(deviceMeta.os || "WebAssembly");
  const fixture = csvEscape(report.dataset.id);
  const n = report.dataset.numberOfKeys;
  const bits = report.dataset.keyBits;

  const lines = [cols.join(",")];
  for (const row of report.results) {
    const rowBits = row.tableBits || bits;
    if (row.throughput) {
      lines.push(
        [
          cpu,
          os,
          fixture,
          n,
          csvEscape(row.graph),
          rowBits,
          csvEscape(row.hash),
          row.elements,
          "throughput",
          csvEscape(row.tierCode),
          row.width,
          csvEscape(row.isa),
          row.samples,
          row.throughputQueriesPerSample,
          row.throughput.medianNsPerKey.toFixed(6),
          row.throughput.q1NsPerKey.toFixed(6),
          row.throughput.q3NsPerKey.toFixed(6),
          row.throughput.minNsPerKey.toFixed(6),
          row.throughput.gkeysPerSec.toFixed(6),
        ].join(",")
      );
    }
    if (row.latency) {
      const latGkeys = 1 / row.latency.medianNsPerLookup;
      lines.push(
        [
          cpu,
          os,
          fixture,
          n,
          csvEscape(row.graph),
          rowBits,
          csvEscape(row.hash),
          row.elements,
          "latency",
          csvEscape(row.tierCode),
          row.width,
          csvEscape(row.isa),
          row.samples,
          row.latencyQueriesPerSample,
          row.latency.medianNsPerLookup.toFixed(6),
          row.latency.q1NsPerLookup.toFixed(6),
          row.latency.q3NsPerLookup.toFixed(6),
          row.latency.minNsPerLookup.toFixed(6),
          latGkeys.toFixed(6),
        ].join(",")
      );
    }
  }
  return lines.join("\n") + "\n";
}

/**
 * Format a benchmark report as a Markdown table.
 * @param {object} report Result of `runBenchmarkSuite`.
 * @param {{deviceName?: string, browserEngine?: string}} [deviceMeta]
 * @returns {string}
 */
export function formatMarkdownSummary(report, deviceMeta = {}) {
  const dev = deviceMeta.deviceName || "Mobile / Browser WASM";
  const engine = deviceMeta.browserEngine || "";
  const lines = [
    `### PerfectHash WASM Benchmark — ${dev}${engine ? ` (${engine})` : ""}`,
    `- **Dataset**: \`${report.dataset.label}\` (${report.dataset.numberOfKeys.toLocaleString()} × ${report.dataset.keyBits}-bit keys)`,
    `- **Preset**: ${report.configuration.presetLabel} · SIMD128: \`${report.configuration.simd128Supported ? "yes" : "no"}\``,
    "",
    "| Tier | Footprint | Best (ns/key) | Median (ns/key) | Mkeys/s (Med / Peak) | Latency Med / Best (ns) | vs JS Map |",
    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
  ];
  for (const r of report.results) {
    const tpBest = r.throughput ? `${r.throughput.minNsPerKey.toFixed(2)}` : "—";
    const tp = r.throughput ? `${r.throughput.medianNsPerKey.toFixed(2)}` : "—";
    const peakMk = r.throughput
      ? (r.throughput.peakMkeysPerSec ?? 1000 / Math.max(r.throughput.minNsPerKey, 1e-6))
      : 0;
    const mk = r.throughput
      ? `${r.throughput.mkeysPerSec.toFixed(1)} / ${peakMk.toFixed(1)}`
      : "—";
    const lat = r.latency
      ? `${r.latency.medianNsPerLookup.toFixed(2)} / ${r.latency.minNsPerLookup.toFixed(2)}`
      : "—";
    const spd =
      r.throughput && r.throughput.speedupVsJsMap
        ? `${r.throughput.speedupVsJsMap.toFixed(2)}x`
        : "—";
    const kb = (r.tableBytes / 1024).toFixed(1);
    lines.push(
      `| **${r.shortLabel}** | ${kb} KiB (${r.bitsPerKey} bpk) | **${tpBest}** | **${tp}** | ${mk} | ${lat} | ${spd} |`
    );
  }
  return lines.join("\n") + "\n";
}

function csvEscape(val) {
  const s = String(val ?? "");
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}
