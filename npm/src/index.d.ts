// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

// Some server projects compile with just the ES library, without DOM or
// WebWorker globals. Use the host definitions when present.
type HostType<Name extends string> =
  typeof globalThis extends Record<Name, { prototype: infer T }> ? T : never;
type WasmType<Name extends string, Fallback> =
  typeof globalThis extends { WebAssembly: Record<Name, { prototype: infer T }> }
    ? T : Fallback;
type WasmMemory = WasmType<"Memory", { readonly buffer: ArrayBuffer; grow(delta: number): number }>;
type WasmInstance = WasmType<"Instance", { readonly exports: Record<string, unknown> }>;

export type WasmBytes = ArrayBuffer | Uint8Array;
export type Key = number | bigint;
export type Keys<K extends Key = Key> = K extends number
  ? Uint32Array | readonly number[]
  : BigUint64Array | readonly bigint[];
export type HashFunctionId = 1 | 2 | 3 | 4 | 5 | 6;
export type Layout = "fastrange" | "fastrange_skew" | "classic" | "bipartite";

export interface LoaderOptions {
  wasmUrl?: string | HostType<"URL">;
  /** Takes precedence over wasmUrl. */
  wasmBytes?: WasmBytes;
}

export interface BuildOptions extends LoaderOptions {
  algorithm?: "chm01" | "compactPilot";
  hashFunctionId?: HashFunctionId;
  layout?: Layout;
  maxSolveAttempts?: number;
  rngSeed?: bigint;
  /** Defaults to true. Enables membership checks and embeds keys in bundles. */
  exact?: boolean;
}

export interface LoadOptions extends LoaderOptions {
  /** Defaults to the presence of embedded keys. Set true to require them. */
  exact?: boolean;
}

export interface JitOptions {
  enableSimd?: boolean;
}

export interface JitInfo {
  simdCompiled: boolean;
  byteLength: number;
  compileMicroseconds: number;
}

export function buildTable(keys: Keys<number>, options?: BuildOptions): Promise<PerfectHashWasmTable<number>>;
export function buildTable(keys: Keys<bigint>, options?: BuildOptions): Promise<PerfectHashWasmTable<bigint>>;
export function buildTable(keys: Keys, options?: BuildOptions): Promise<PerfectHashWasmTable>;
export function loadBundle(bytes: WasmBytes, options?: LoadOptions): Promise<PerfectHashWasmTable>;

export class PerfectHashWasmTable<K extends Key = Key> {
  private constructor();
  readonly size: number;
  readonly keyBits: K extends number ? 32 : 64;
  readonly exact: boolean;
  /** Unchecked candidate slot. Only meaningful for a known member. */
  index(key: K): number;
  /** Unchecked slots in query order. Returns out if provided. */
  indexMany(keys: Keys<K>, out?: Uint32Array): Uint32Array;
  /** Returns null on a miss. Throws if exact lookup is disabled. */
  lookupExact(key: K): number | null;
  has(key: K): boolean;
  /** Install a specialized CHM lookup for subsequent queries. */
  compileJit(options?: JitOptions): JitInfo;
  toBundle(): Uint8Array;
  dispose(): void;
}

export function createEngine(options?: LoaderOptions): Promise<PerfectHashWasmEngine>;

export interface TableDescriptor {
  ptr: number;
  algorithmId: 1 | 2;
  hashFunctionId: HashFunctionId | 0;
  hashName: string;
  flags: number;
  keySizeInBytes: 4 | 8;
  originalKeySizeInBytes: 4 | 8;
  assignedElementSizeInBytes: 1 | 2 | 4;
  numberOfKeys: number;
  numberOfTableElements: number;
  bank1Elements: number;
  bank2Elements: number;
  hashMask: number;
  indexMask: number;
  seed1: number;
  seed2: number;
  seed3: number;
  seed4: number;
  seed5: number;
  solveAttempts: number;
  downsizeBitmap: bigint;
  globalSeed: bigint;
  numParts: number;
  bucketsPerPart: number;
  slotsPerPart: number;
  remapCount: number;
  tableDataByteOffset: number;
  remapDataByteOffset: number;
  tableBytes: number;
  bitsPerKey: number;
  bitsPerKeyX100: number;
}

export function readTableDescriptor(memoryBuffer: ArrayBuffer, ptr: number): TableDescriptor;

export interface RawDogWasmJit extends JitInfo {
  bytes: Uint8Array;
  exports: {
    lookup(key: Key): number;
    benchThroughput(queries: number, count: number, rounds: number): number;
    benchLatency(queries: number, mask: number, steps: number): number;
    benchThroughputSimd128?(queries: number, count: number, rounds: number): number;
    indexManySimd128?(queries: number, count: number, out: number): number;
  };
}

export function compileRawDogWasmJit(
  descriptor: TableDescriptor,
  memory: WasmMemory,
  options?: JitOptions,
): RawDogWasmJit;

type SeedArgs = [seed1: number, seed2: number, seed3: number, seed4: number, seed5: number];
type SolveArgs = [keys: number, count: number, width: number, hashId: number, flags: number];
type Benchmark = (table: number, queries: number, countOrMask: number, roundsOrSteps: number) => number;
type SearchBenchmark = (sorted: number, count: number, queries: number, countOrMask: number, roundsOrSteps: number) => number;
type BuildFlat = (keys: number, count: number, capacity: number, slotKeys: number, slotValues: number, occupied: number) => number;
type FlatBenchmark = (slotKeys: number, slotValues: number, occupied: number, capacity: number, queries: number, countOrMask: number, roundsOrSteps: number) => number;

/** Raw ABI. Pointer arguments and results are byte offsets in memory. */
export interface CoreExports {
  readonly memory: WasmMemory;
  PhWasmGetAbiVersion(): number;
  PhWasmResetHeap(): void;
  PhWasmGetHeapMark(): number;
  PhWasmRewindHeap(mark: number): void;
  PhWasmGetHeapUsedBytes(): number;
  PhWasmAlloc(bytes: number, alignment: number): number;
  PhWasmGenerateKeys32(seed: bigint, count: number, allowZero: number, out: number): number;
  PhWasmGenerateKeys64(seed: bigint, count: number, downsizeFriendly: number, out: number): number;
  PhWasmPrepareQueries32(keys: number, count: number, queryCount: number, seed: bigint, out: number): number;
  PhWasmPrepareQueries64(keys: number, count: number, queryCount: number, seed: bigint, out: number): number;
  PhWasmSolveChm01(...args: [...SolveArgs, attempts: number, seed: bigint, out: number]): number;
  PhWasmBuildChm01FromSeeds(...args: [...SolveArgs, ...SeedArgs, out: number]): number;
  PhWasmBuildChm01FromSeedsEx(...args: [...SolveArgs, bank1: number, bank2: number, ...SeedArgs, out: number]): number;
  PhWasmSolveCompactPilot(keys: number, count: number, width: number, attempts: number, seed: bigint, out: number): number;
  PhWasmLoadBundle(bytes: number, size: number, outTable: number, outKeys: number): number;
  PhWasmExportBundleSize(table: number, includeKeys: number): number;
  PhWasmExportBundle(table: number, keys: number, includeKeys: number, out: number, size: number, written: number): number;
  PhWasmVerifyTable(table: number, keys: number, count: number): number;
  PhWasmLookup32(table: number, key: number): number;
  PhWasmLookup64(table: number, key: bigint): number;
  PhWasmBenchThroughput32: Benchmark;
  PhWasmBenchThroughput64: Benchmark;
  PhWasmBenchLatency32: Benchmark;
  PhWasmBenchLatency64: Benchmark;
  PhWasmBuildSortedBaseline32(keys: number, count: number, out: number): number;
  PhWasmBuildSortedBaseline64(keys: number, count: number, out: number): number;
  PhWasmBenchBinarySearchThroughput32: SearchBenchmark;
  PhWasmBenchBinarySearchThroughput64: SearchBenchmark;
  PhWasmBenchBinarySearchLatency32: SearchBenchmark;
  PhWasmBenchBinarySearchLatency64: SearchBenchmark;
  PhWasmFlatHashCapacity(count: number): number;
  PhWasmBuildFlatHash32: BuildFlat;
  PhWasmBuildFlatHash64: BuildFlat;
  PhWasmBenchFlatHashThroughput32: FlatBenchmark;
  PhWasmBenchFlatHashThroughput64: FlatBenchmark;
  PhWasmBenchFlatHashLatency32: FlatBenchmark;
  PhWasmBenchFlatHashLatency64: FlatBenchmark;
}

export type WasmSource = WasmBytes | string | HostType<"Response"> | WasmType<"Module", object>;
export interface PerfectHashEngineOptions {
  coreWasmSource: WasmSource;
  aotWasmSource?: WasmSource | null;
  aotManifest?: object | null;
}

export interface PerfectHashEngineInstances {
  coreInstance: WasmInstance;
  aotInstance?: WasmInstance | null;
  aotManifest?: object | null;
}

export interface BenchmarkOptions {
  bundleBytes?: Uint8Array;
  rawKeyBytes?: Uint8Array;
  syntheticCount?: number;
  syntheticSeed?: number | bigint;
  downsizeFriendly?: boolean;
  keyBits?: 32 | 64;
  datasetId?: string;
  datasetLabel?: string;
  hashFunctionId?: HashFunctionId;
  layoutId?: Layout;
  maxSolveAttempts?: number;
  rngSeed?: number | bigint;
  pinnedSeedsByLayout?: Record<number, Record<number, number[]>>;
  pinnedBankOverridesByLayout?: Record<number, Record<number, number[]>>;
  pinnedClassicSeeds?: Record<number, number[]>;
  forceFixedSeed?: boolean;
  forceLiveSolve?: boolean;
  presetId?: "quick" | "standard" | "thorough";
  mode?: "throughput" | "latency" | "both";
  enableChm01?: boolean;
  enableCompactPilot?: boolean;
  enableRawDogJit?: boolean;
  enableAot?: boolean;
  enableBaselines?: boolean;
  pilotOnly?: boolean;
}

export interface BenchmarkReport {
  schemaVersion: string;
  timestampUtc: string;
  dataset: { id: string; label: string; numberOfKeys: number; keyBits: 32 | 64; queryRingSize: number; keysVerified: boolean };
  configuration: Record<string, unknown>;
  chmTable: Record<string, unknown> | null;
  compactPilotTable: Record<string, unknown> | null;
  results: Array<{
    id: string;
    label: string;
    checksum: number;
    throughput: { medianNsPerKey: number; gkeysPerSec: number } | null;
    latency: { medianNsPerLookup: number; mopsPerSec: number } | null;
    [field: string]: unknown;
  }>;
}

export class PerfectHashWasmEngine {
  static create(options: PerfectHashEngineOptions): Promise<PerfectHashWasmEngine>;
  constructor(instances: PerfectHashEngineInstances);
  readonly coreInstance: WasmInstance;
  readonly E: CoreExports;
  readonly memory: WasmMemory;
  readonly aotInstance: WasmInstance | null;
  readonly aotExports: WasmInstance["exports"] | null;
  readonly aotManifest: object | null;
  readonly simdSupported: boolean;
  abort(): void;
  reset(): void;
  findMatchingAotEntry(datasetId: string, hashId: number, flags: number): Record<string, unknown> | null;
  runBenchmarkSuite(
    config: BenchmarkOptions,
    onProgress?: (progress: { phase: string; percent: number; detail: string }) => void,
  ): Promise<BenchmarkReport>;
}
