// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { buildDirectoryKey, buildLayout, formatCommand, parseExtraArgs } from "../../command.js";
import { loadSettings } from "../../buildSettings.js";

export const objectives = [
  ["HighestNumberOfEmptyCacheLines", "Most empty cache lines"],
  ["HighestScore", "Highest cache line score"],
  ["HighestGpuSectorScore", "Highest GPU sector score"],
  ["HighestGpuSectorRank", "Highest GPU sector rank"]
];

export const tuningDefault = "LowestWindowedEndpointCacheLines";
const filterObjectives = [tuningDefault, "LowestWindowedEndpointPages"];
export const subsetObjective = "LowestGpuSectorsThenCacheLines";
export const presets = ["None", "Auto", "L1", "L2", "L3"];

export const endpointObjectives = [
  ["HighestHardwareLocalityScore", "Highest hardware locality score"],
  ["LowestHardwareLocalityScore", "Lowest hardware locality score"],
  ["LowestNumberOfEndpointUsedCacheLines", "Fewest endpoint cache lines"],
  ["HighestNumberOfEndpointUsedCacheLines", "Most endpoint cache lines"],
  ["HighestNumberOfEndpointEmptyCacheLines", "Most empty endpoint cache lines"],
  ["LowestNumberOfEndpointEmptyCacheLines", "Fewest empty endpoint cache lines"],
  ["HighestNumberOfKeysWithVerticesMappingToSameCacheLine", "Most keys with both reads on one line"],
  ["LowestNumberOfKeysWithVerticesMappingToSameCacheLine", "Fewest keys with both reads on one line"],
  [tuningDefault, "Fewest windowed endpoint cache lines"],
  ["HighestWindowedEndpointCacheLines", "Most windowed endpoint cache lines"],
  ["LowestWindowedEndpointPages", "Fewest windowed endpoint pages"],
  ["HighestWindowedEndpointPages", "Most windowed endpoint pages"],
  ["HighestEndpointReadConcentration", "Highest endpoint read concentration"],
  ["LowestEndpointReadConcentration", "Lowest endpoint read concentration"],
  ["LowestSimulatedDtlbMisses", "Fewest simulated data TLB misses"],
  ["HighestSimulatedDtlbMisses", "Most simulated data TLB misses"]
];

// Extra arguments can select any native predicate, including those
// outside the curated menu. The native parser requires exact spelling.
const legacyMetrics = [
  "Slope", "Rank", "Score", "GpuSectorScore", "GpuSectorRank",
  "PredictedNumberOfFilledCacheLines", "MaxGraphTraversalDepth", "TotalGraphTraversals",
  "NumberOfEmptyVertices", "NumberOfCollisionsDuringAssignment",
  ...["Pages", "LargePages", "CacheLines", "GpuSectors", "GpuCacheLines"].flatMap((unit) =>
    [`NumberOfEmpty${unit}`, `NumberOfUsed${unit}`, `NumberOf${unit}UsedByKeysSubset`]),
  ...["CacheLine", "GpuSector", "GpuCacheLine"].flatMap((unit) =>
    [`MaxAssignedPer${unit}Count`, `MaxAssignedPer${unit}CountForKeysSubset`])
];
export const coverageTypes = new Set([
  ...legacyMetrics.flatMap((metric) => ["Highest" + metric, "Lowest" + metric]),
  ...endpointObjectives.map(([name]) => name), subsetObjective
]);

const searchCounts = [
  "MinAttempts", "MaxAttempts", "FixedAttempts", "TargetNumberOfSolutions", "MaxSolveTimeInSeconds",
  "BestCoverageAttempts", "MaxNumberOfEqualBestGraphs", "MinNumberOfKeysForFindBestGraph"
];
const integerOptions = new Set([
  ...searchCounts, "MaxSolveAttempts", "TableElements", "GraphImpl", "KeySizeInBytes",
  "FastRangeBank1Elements", "FastRangeBank2Elements", "BestCoverageDtlbEntries"
]);
// TryExtractArgTableCompileFlags sets Jit for each of these options.
// The solver flag TryUseJitHashFunction is independent of table compilation.
const jitCompileFlags = [
  "Jit", "JitRawDog", "JitIndex64", "JitIndex32x16",
  ...[2, 4, 8].flatMap((n) => [
    "JitIndex" + n, "JitVectorIndex" + n, "JitIndex32x" + n, "JitVectorIndex32x" + n
  ]),
  ...["HashEx", "Hash16Ex"].flatMap((hash) => [
    "Jit" + hash,
    ...[4, 8, 16].flatMap((n) => ["Jit" + hash + "32x" + n, "JitVector" + hash + "32x" + n])
  ])
];

// Table JIT options select a backend even before --Compile is checked.
// RawDog overrides the default LLVM backend in either argument order.
function tableJitBackend(extra) {
  if (extra.includes("--JitRawDog")) return "RawDog";
  if (extra.some((arg) => arg.startsWith("--JitMaxIsa=")) ||
      jitCompileFlags.some((flag) => extra.includes("--" + flag))) return "LLVM";
  return null;
}

const hashMethods = ["Jit", "Avx2", "Avx512"];
const vertexFlags = ["TryLargePagesForVertexPairs", "EnableWriteCombineForVertexPairs",
                     "RemoveWriteCombineAfterSuccessfulHashKeys"];
const optionNames = new Map([
  ...Array.from(integerOptions, (name) => name + "="),
  "TextKeys", "UseFastRange", "FastRange", "UseBipartiteGraph", "Bipartite", "FastRangeAsymmetryPreset=",
  "FastRangeBank1Ratio=", "FastRangeBank2Ratio=",
  "UseCacheSkew", "DisableCacheSkew", "DoNotTryUseHash16Impl",
  "HashAllKeysFirst", "DoNotHashAllKeysFirst", "DisableImplicitKeyDownsizing", "SkipKeysVerification",
  ...hashMethods.flatMap((method) => ["TryUse" + method + "HashFunction", "DoNotTryUse" + method + "HashFunction"]),
  ...vertexFlags, "UseOriginalSeededHashRoutines", "BinaryOnly", "NoFileIo", "CreateOnly", "SkipTestAfterCreate",
  "Compile", ...jitCompileFlags, "JitMaxIsa=", "JsonOutput=",
  "TryInferKeySizeFromKeysFilename", "KeysSubset=", "KeysSubsetFile=", "BestCoverageType=", "BestCoverageTargetValue=",
  "TuneBestGraph", "TuneBestGraphWithScore", "TuneBestGraphOrder=", "BestGraphShortlistCount=",
  "FindBestGraph", "FirstGraphWins", "UseKeyDeltaPreFilter"
].map((spec) => {
  const name = "--" + spec.replace(/=$/, "");
  return [name.toLowerCase(), { name, takesValue: spec.endsWith("=") }];
}));

const unsignedLiteral = /^\+?(?:\d+|0x[\da-f]+|0b[01]+|0o[0-7]+)$/i;

function normalizeOption(arg) {
  const [key, value] = arg.split(/=(.*)/s);
  const name = optionNames.get(key.toLowerCase())?.name;
  if (!name) return arg;
  if (value === undefined) return name;
  // Emit the same decimal value we validate, even for native parsers
  // that recognize only lowercase base prefixes.
  if (integerOptions.has(name.slice(2)) && unsignedLiteral.test(value)) {
    const integer = Number(value.replace(/^\+/, ""));
    if (integer <= 4294967295) return name + "=" + integer;
  }
  return name + "=" + value;
}

export const defaults = {
  mode: "create",
  keys: "",
  output: "./out",
  shell: "",
  executable: "",
  algorithm: "Chm01",
  hash: "",
  graph: "",
  asymmetryPreset: "",
  cacheSkew: "",
  bank1Unit: "Ratio",
  bank1Size: "",
  bank2Unit: "Ratio",
  bank2Size: "",
  width: "auto",
  concurrency: "8",
  cuda: "1",
  objective: "",
  keysSubset: "",
  dtlbEntries: "",
  tuning: "",
  tuneOrder: "Auto",
  shortlist: "3",
  attempts: "128",
  maxSolveAttempts: "128",
  tableElements: "",
  artifacts: "",
  verbosity: "",
  jsonOutput: "",
  extra: ""
};

function buildDirectory(windows) {
  const { buildDir: dir, profiles, legacy } = loadSettings();
  const settings = profiles[buildDirectoryKey(dir, windows)];
  const config = settings?.config || legacy || "Release";
  const { isMultiConfig } = buildLayout(settings, windows);
  const separator = dir.endsWith("/") || (windows && dir.endsWith("\\")) ? "" : "/";
  return {
    bin: dir + separator + "bin/" + (isMultiConfig ? config + "/" : ""),
    online: settings?.profile?.startsWith("online-") ?? false
  };
}

const uint = (value, min) =>
  /^\d+$/.test(value) && Number(value) >= min && Number(value) <= 4294967295;

function layoutError(options, requiresSubset, tuning, compileJit) {
  const preset = options.get("--FastRangeAsymmetryPreset");
  if (options.has("--FastRangeAsymmetryPreset") && !presets.includes(preset)) {
    return "Choose a valid FastRange asymmetry preset.";
  }
  let banks = false;
  for (const bank of [1, 2]) {
    const ratio = options.get(`--FastRangeBank${bank}Ratio`);
    const count = options.get(`--FastRangeBank${bank}Elements`);
    if (ratio === undefined && count === undefined) continue;
    banks = true;
    if (ratio !== undefined && count !== undefined) {
      return `Choose either a ratio or an element count for bank ${bank}.`;
    }
    if (count !== undefined && !uint(count, 1)) {
      return `Enter 1 to 4294967295 whole elements for bank ${bank}.`;
    }
  }
  if (options.has("--UseCacheSkew") && options.has("--DisableCacheSkew")) {
    return "Choose only one cache skew setting.";
  }
  if (options.has("--TableElements") && (banks || preset !== undefined ||
      options.has("--UseCacheSkew") || options.has("--DisableCacheSkew"))) {
    return "Clear Table elements to use a preset, explicit bank sizes or cache skew settings.";
  }
  const activePreset = preset && preset !== "None";
  if (banks && activePreset) {
    return "Choose either an asymmetry preset or explicit bank sizes.";
  }
  const fastRange = banks || activePreset || options.has("--UseFastRange") || options.has("--FastRange");
  if (options.has("--TableElements")) {
    const raw = options.get("--TableElements");
    if (!uint(raw, 1)) {
      return "Enter a whole number from 1 to 4294967295 for Table elements or leave it blank.";
    }
    // Keys must be fewer than vertices. Below the ranking threshold
    // even a subset-only objective cannot force 32-bit assignments.
    const size = Number(raw);
    const minimum = Number(options.get("--MinNumberOfKeysForFindBestGraph") ?? (tuning ? 1 : 512));
    const subsetMayRank = requiresSubset && size > minimum;
    const use16 = size <= 65536 && !options.has("--DoNotTryUseHash16Impl") && !subsetMayRank;
    const alignment = use16 ? 64 : 32;
    if (fastRange && size % alignment) {
      return `FastRange requires a multiple of ${alignment} elements for this configuration.`;
    }
    if (!fastRange && (size < 16 || !Number.isInteger(Math.log2(size)))) {
      return "Enter a power of two of at least 16 for Table elements.";
    }
  }
  const bipartite = fastRange || options.has("--UseBipartiteGraph") || options.has("--Bipartite");
  if (bipartite && options.has("--GraphImpl") && Number(options.get("--GraphImpl")) !== 3) {
    return "Bipartite and FastRange layouts require --GraphImpl=3.";
  }
  if (bipartite && compileJit && !options.has("--JitRawDog")) {
    return "JIT compilation of bipartite and FastRange layouts requires --JitRawDog.";
  }
  if (options.has("--UseCacheSkew") && !fastRange) {
    return "Enable FastRange to use cache skew.";
  }
  return "";
}

// wstrtod keeps the first 18 digits (including leading zeros) and
// scales the integer mantissa by a power of ten. Rounding the input
// through Number can move the stopping threshold by one ULP.
function nativeDecimal(value) {
  const parts = /^([+-]?)(\d*)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/.exec(value);
  const number = Number(value);
  if (!parts || !Number.isFinite(number)) return null;
  // Some alternate spellings of the largest double overflow in wstrtod.
  if (Math.abs(number) === Number.MAX_VALUE) return String(number);
  const [, sign, whole, fraction = "", exponent = "0"] = parts;
  if (!whole && !fraction) return null;
  const digits = (whole + fraction).replace(/^0+/, "");
  if (!digits) return "0";
  const scale = Number(exponent) - fraction.length;
  if (whole.length + fraction.length <= 18 && scale >= -308 &&
      exponent.replace(/^[+-]/, "").length <= 3) return value;

  // Shift past leading zeros before the native digit cutoff. Avoid
  // overflow of the divisor even when the final double would be nonzero.
  const power = scale + digits.length - 1;
  let mantissa = digits.slice(0, 18);
  if (power - mantissa.length + 1 < -308) mantissa = mantissa.replace(/0+$/, "");
  if (power - mantissa.length + 1 < -308) return null;
  const tail = mantissa.length > 1 ? "." + mantissa.slice(1) : "";
  return sign + mantissa[0] + tail + "e" + power;
}

// Match the native target types without rounding 64-bit scores through Number.
function normalizeTarget(objective, value) {
  if (/(Slope|Rank|PredictedNumberOfFilledCacheLines|HardwareLocalityScore)$/.test(objective) ||
      /WindowedEndpoint(CacheLines|Pages)$/.test(objective)) {
    return nativeDecimal(value);
  }
  if (!unsignedLiteral.test(value)) return null;
  const wide = /(Score|EndpointReadConcentration|SimulatedDtlbMisses)$/.test(objective);
  const integer = BigInt(value.replace(/^\+/, ""));
  return integer <= (wide ? 0xffffffffffffffffn : 0xffffffffn) ? integer.toString() : null;
}

// Validate the combined options, normalizing targets after their type
// is known. The first six arguments are positional.
function validateOptions(args, { bulk, gpu, inputBytes, text, multiplyShiftHash, windows, jitBackend }) {
  const options = new Map();
  for (let i = 6; i < args.length; i++) {
    const [name, value] = args[i].split(/=(.*)/s);
    const spec = optionNames.get(name.toLowerCase());
    if (spec?.takesValue && !value) return `Supply a value with ${name}=...`;
    if (spec && !spec.takesValue && value !== undefined) return `${name} takes no value.`;
    if (value !== undefined && options.has(name)) {
      return `Specify ${name} only once.`;
    }
    // An unquoted space in Extra arguments splits the path into two tokens.
    if (name === "--JsonOutput" &&
        (/\s/.test(value) || (i + 1 < args.length && !args[i + 1].startsWith("--")))) {
      return "Use a path without whitespace or - for --JsonOutput.";
    }
    if (name === "--BestCoverageType" && !coverageTypes.has(value)) {
      return "Choose a valid --BestCoverageType using its exact spelling.";
    }
    if (name === "--FastRangeBank1Ratio" || name === "--FastRangeBank2Ratio") {
      const normalized = nativeDecimal(value);
      if (normalized === null || !(Number(value) > 0 && Number(value) <= 4294967295)) {
        return "Enter a positive ratio up to 4294967295 for " + name + ".";
      }
      args[i] = name + "=" + normalized;
    }
    if (name === "--BestCoverageTargetValue") {
      const primary = options.get("--BestCoverageType");
      if (!primary) return "Specify --BestCoverageType before --BestCoverageTargetValue.";
      const normalized = normalizeTarget(primary, value);
      if (normalized === null) return "Enter a valid --BestCoverageTargetValue for " + primary + ".";
      args[i] = name + "=" + normalized;
    }
    options.set(name, value);
  }
  const objective = options.get("--BestCoverageType");
  const withScore = options.has("--TuneBestGraphWithScore");
  const tuning = withScore || options.has("--TuneBestGraph");
  const ranked = tuning || options.has("--FindBestGraph");
  const shortlist = options.get("--BestGraphShortlistCount");
  const order = options.get("--TuneBestGraphOrder");
  const subset = options.get("--KeysSubset");
  const fromFile = options.has("--KeysSubsetFile");
  const hasSubset = fromFile || subset !== undefined;
  if (fromFile && subset !== undefined) return "Specify only one keys subset source.";
  if (subset === "@") return "Supply a file path after --KeysSubset=@.";
  if (options.has("--KeySizeInBytes") && !["1", "2", "4", "8"].includes(options.get("--KeySizeInBytes"))) {
    return "Choose 1, 2, 4 or 8 for --KeySizeInBytes.";
  }
  const endpoint = endpointObjectives.some(([value]) => value === objective);
  const requiresSubset = objective === subsetObjective || objective?.endsWith("KeysSubset");
  const impl = options.get("--GraphImpl") ?? "3";
  if (!["1", "2", "3"].includes(impl)) return "Choose 1, 2 or 3 for --GraphImpl.";
  const disableHashFirst = args.lastIndexOf("--DoNotHashAllKeysFirst");
  const hashFirst = disableHashFirst <= args.lastIndexOf("--HashAllKeysFirst");
  // DoNotHashAllKeysFirst clears all three methods. Only a later
  // enable can conflict with it, unless subsequently disabled.
  const hashEnabled = (method) => args.lastIndexOf("--TryUse" + method + "HashFunction") >
    Math.max(disableHashFirst, args.lastIndexOf("--DoNotTryUse" + method + "HashFunction"));
  const original = options.has("--UseOriginalSeededHashRoutines");
  if ((tuning || (ranked && endpoint)) && impl !== "3" && !hashFirst) {
    return "Tuning and endpoint searches require --HashAllKeysFirst with GraphImpl 1 or 2.";
  }
  if (options.has("--UseKeyDeltaPreFilter") && (!ranked || gpu || !multiplyShiftHash ||
      inputBytes !== 4 ||
      !filterObjectives.includes(objective ?? (tuning ? tuningDefault : "")))) {
    return "Key delta screening requires 32-bit input, Chm01, MultiplyShiftR or MultiplyShiftRX " +
      "and the fewest windowed cache lines or pages. Set the width explicitly for automatic text or bulk input.";
  }
  if (bulk && (requiresSubset || hasSubset)) {
    return "Keys subset is available only for Create.";
  }
  if (requiresSubset && !hasSubset) return "Enter a keys subset for this objective.";
  if (hasSubset && !tuning && (!ranked || (!requiresSubset && !endpoint))) {
    return "Choose an endpoint or subset objective or enable CPU tuning to use a keys subset.";
  }
  if (subset && !subset.startsWith("@") && !subset.split(",").every((key, i, keys) =>
    uint(key, 0) && (!i || Number(key) > Number(keys[i - 1])))) {
    return "Enter distinct unsigned 32-bit keys in ascending order, separated by commas.";
  }
  const noDownsize = options.has("--DisableImplicitKeyDownsizing") || (!text && options.has("--SkipKeysVerification"));
  if (inputBytes === 8 && noDownsize) {
    if (tuning || hasSubset || gpu) {
      return "Chm02, tuning and keys subsets require 32-bit solver keys. Allow downsizing or use 32-bit keys.";
    }
    if (!multiplyShiftHash || impl !== "3" || !hashFirst || hashEnabled("Jit") ||
        options.has("--BinaryOnly") || original) {
      return "Native 64-bit keys require MultiplyShiftR or MultiplyShiftRX, GraphImpl 3 and HashAllKeysFirst. " +
        "Remove BinaryOnly, JIT hashing and original seeded hash routines.";
    }
  }
  if (original && (impl !== "1" || tuning || hashFirst)) {
    return "Original seeded hash routines require --GraphImpl=1 and --DoNotHashAllKeysFirst without CPU tuning.";
  }
  if (!hashFirst) {
    const method = hashMethods.find(hashEnabled);
    if (method) return "--TryUse" + method + "HashFunction requires --HashAllKeysFirst.";
    if (vertexFlags.some((flag) => options.has("--" + flag))) {
      return "Vertex pair options require --HashAllKeysFirst.";
    }
  } else if (options.has("--TryLargePagesForVertexPairs")) {
    // IsValidTableCreateFlags skips the removal check for large pages.
    if (options.has("--EnableWriteCombineForVertexPairs")) {
      return "Choose either large pages or write combining for vertex pairs.";
    }
  } else if (options.has("--RemoveWriteCombineAfterSuccessfulHashKeys") &&
             !options.has("--EnableWriteCombineForVertexPairs")) {
    return "Removing write combining requires --EnableWriteCombineForVertexPairs.";
  }
  const compileJit = options.has("--Compile") && Boolean(jitBackend);
  if (tuning && gpu) return "Tuning requires Chm01.";
  if (!tuning && (shortlist !== undefined || order !== undefined)) {
    return "Enable CPU tuning to set the shortlist or probe order.";
  }
  if (shortlist !== undefined && !["3", "5"].includes(shortlist)) {
    return "Choose a shortlist of 3 or 5.";
  }
  if (order !== undefined && !["Auto", "Sorted", "Random"].includes(order)) {
    return "Choose Auto, Sorted or Random probe order.";
  }
  if (withScore && (shortlist === "5" || (objective && objective !== tuningDefault))) {
    return "Tuning with score requires a shortlist of 3 and the fewest windowed cache lines.";
  }
  const entries = options.get("--BestCoverageDtlbEntries");
  if (entries !== undefined && (!uint(entries, 16) || Number(entries) > 256)) {
    return "Enter 16 to 256 simulated data TLB entries.";
  }
  return compileError(options, { compileJit, inputBytes, noDownsize, windows }) ||
    searchError(options, ranked, tuning) || layoutError(options, requiresSubset, tuning, compileJit);
}

function compileError(options, { compileJit, inputBytes, noDownsize, windows }) {
  if (options.has("--BinaryOnly") && options.has("--NoFileIo")) {
    return "Choose either --BinaryOnly or --NoFileIo.";
  }
  const isa = options.get("--JitMaxIsa");
  if (isa !== undefined && !["Auto", "Avx", "Avx2", "Avx512", "Neon", "Sve", "Sve2"].includes(isa)) {
    return "Choose Auto, Avx, Avx2, Avx512, Neon, Sve or Sve2 for --JitMaxIsa.";
  }
  if (options.has("--CreateOnly") && (!options.has("--SkipTestAfterCreate") || compileJit)) {
    return "--CreateOnly requires --SkipTestAfterCreate without JIT compilation.";
  }
  if (!compileJit) {
    if (options.has("--Compile") && (options.has("--BinaryOnly") || options.has("--NoFileIo"))) {
      return "Compiling with --BinaryOnly or --NoFileIo requires --Jit or another JIT compilation option.";
    }
    if (options.has("--Compile") && !windows) {
      return "On POSIX, --Compile requires --Jit or another JIT compilation option.";
    }
    return "";
  }
  if (inputBytes === 8 && noDownsize) return "JIT compilation requires 32-bit solver keys.";
  const rawDog = options.has("--JitRawDog");
  // Let the loader decide whether 64-bit keys can actually be downsized.
  if (options.has("--JitIndex64") && (rawDog || noDownsize || (inputBytes !== undefined && inputBytes !== 8))) {
    return "--JitIndex64 requires LLVM and 64-bit keys downsized to 32 bits.";
  }
  if (rawDog && ["--JitIndex2", "--JitIndex32x2", "--JitVectorIndex2", "--JitVectorIndex32x2"]
    .some((flag) => options.has(flag))) {
    return "--JitRawDog does not support two-lane index functions.";
  }
  return "";
}

function searchError(options, ranked, tuning) {
  if (ranked && (options.has("--MaxSolveAttempts") || options.has("--FirstGraphWins"))) {
    return "Remove first-solution options for ranked searches.";
  }
  for (const count of searchCounts) {
    const name = "--" + count;
    if (options.has(name) && !uint(options.get(name), 1)) {
      return `Enter a whole number from 1 to 4294967295 for ${name}.`;
    }
  }
  if (options.has("--MaxSolveAttempts") && !uint(options.get("--MaxSolveAttempts"), 1)) {
    return "Enter a whole number from 1 to 4294967295 for Max solve attempts or leave it blank.";
  }
  for (const limit of ["--MaxAttempts", "--TargetNumberOfSolutions"]) {
    if (options.has("--MinAttempts") && options.has(limit) &&
        Number(options.get("--MinAttempts")) > Number(options.get(limit))) {
      return `--MinAttempts cannot exceed ${limit}.`;
    }
  }
  if (options.has("--MinAttempts") && (ranked || options.has("--FixedAttempts"))) {
    return "Remove --MinAttempts for ranked searches or fixed attempts.";
  }
  if (options.has("--FixedAttempts") && options.has("--MaxAttempts")) {
    return "Use either fixed attempts or max attempts.";
  }
  if (options.has("--MaxSolveAttempts") && (options.has("--FixedAttempts") ||
      options.has("--MaxAttempts") || options.has("--MinAttempts") || options.has("--TargetNumberOfSolutions"))) {
    return "Clear Max solve attempts before setting other attempt limits or a solution target.";
  }
  const objective = options.get("--BestCoverageType");
  const target = options.get("--BestCoverageTargetValue");
  const improvements = options.has("--BestCoverageAttempts");
  const ties = options.has("--MaxNumberOfEqualBestGraphs");
  if (!ranked) {
    if (objective || improvements || ties || options.has("--BestCoverageDtlbEntries") ||
        options.has("--MinNumberOfKeysForFindBestGraph")) {
      return "Coverage options require --FindBestGraph or CPU tuning.";
    }
    return "";
  }
  const fixed = options.has("--FixedAttempts");
  if (!tuning) {
    if (!objective) return "--FindBestGraph requires --BestCoverageType.";
    if (!fixed && !improvements && target === undefined) {
      return "Specify --FixedAttempts, --BestCoverageAttempts or --BestCoverageTargetValue for --FindBestGraph.";
    }
  }
  const conditionalStop = improvements || ties || options.has("--TargetNumberOfSolutions");
  if (fixed && conditionalStop) {
    return "--FixedAttempts overrides improvement, tie and solution limits in ranked searches. Remove those limits.";
  }
  // A target supersedes the improvement count. Any conditional stop
  // also suppresses the tuner's default 256-attempt budget.
  if (!fixed && !options.has("--MaxAttempts") && !options.has("--MaxSolveTimeInSeconds") &&
      (conditionalStop || target !== undefined)) {
    return "This search could run indefinitely. Add --MaxAttempts or --MaxSolveTimeInSeconds.";
  }
  return "";
}

// Filename inference overrides explicit binary widths. Only the loader
// can determine an automatic text width or each file in a directory.
function inputSize(keys, { bulk, text, infer, width, extra }) {
  if (infer) {
    if (bulk) return undefined;
    const suffix = keys.match(/(?:^|\D)(8|16|32|64)\.[^./\\]+$/);
    return Number(suffix?.[1] ?? 32) / 8;
  }
  const bytes = extra?.find((arg) => arg.startsWith("--KeySizeInBytes="));
  if (bytes) return Number(bytes.split("=")[1]);
  if (width !== "auto") return Number(width) / 8;
  return text ? undefined : 4;
}

export function createCommand(form) {
  const windows = form.shell === "powershell";
  const bulk = form.mode === "bulk";
  const gpu = form.algorithm === "Chm02";
  const ranked = Boolean(form.objective || form.tuning);
  const showSubset = !bulk && (form.tuning || form.objective === subsetObjective ||
    endpointObjectives.some(([value]) => value === form.objective));
  const showDtlb = form.objective.endsWith("SimulatedDtlbMisses") ||
    (form.tuning && form.shortlist === "5");
  const name = bulk ? "PerfectHashBulkCreate" : "PerfectHashCreate";
  const { bin, online } = buildDirectory(windows);
  const defaultExe = bin + name + (windows ? ".exe" : "");
  const executable = form.executable.trim() || defaultExe;
  const extra = parseExtraArgs(form.extra)?.map(normalizeOption);
  const text = bulk ? extra?.includes("--TextKeys") : /\.txt$/i.test(form.keys);
  const width = text && form.width === "infer" ? "auto" : form.width;
  const infer = !text && (width === "infer" || extra?.includes("--TryInferKeySizeFromKeysFilename"));
  const inputBytes = inputSize(form.keys, { bulk, text, infer, width, extra });
  const defaultHash = infer || inputBytes === 8 || inputBytes === undefined ? "MultiplyShiftRX" : "XorShiftMultiplyRX";
  const multiplyShiftHash = ["MultiplyShiftR", "MultiplyShiftRX"].includes(form.hash || defaultHash);
  const canFilter = ranked && !gpu && multiplyShiftHash && inputBytes === 4 &&
    filterObjectives.includes(form.objective || tuningDefault);
  const canSkipVerification = !text && !infer && inputBytes === 4;
  // The POSIX parser searches for a separator after the first character.
  const pathArg = (value, placeholder, directory) => {
    if (!value) return placeholder;
    if (windows || /^(?:[a-z]:|\\\\)/i.test(value)) return value;
    // Normalize repeated separators in native paths.
    value = value.replace(/([^/])\/{2,}/g, "$1/");
    if (directory) value = value.replace(/\/+$/, "") || "/./.";
    if (value.indexOf("/", 1) >= 0) return value;
    return value.startsWith("/") ? "/." + value : "./" + value;
  };
  const args = [
    pathArg(form.keys, bulk ? "<keys-directory>" : "<keys-path>", bulk),
    pathArg(form.output, "<output-dir>", true),
    form.algorithm,
    form.hash || defaultHash,
    "And",
    form.concurrency || "<max-concurrency>"
  ];

  if (width === "infer") {
    args.push("--TryInferKeySizeFromKeysFilename");
  } else if (width !== "auto") {
    args.push("--KeySizeInBytes=" + Number(width) / 8);
  }
  if (form.graph) args.push(form.graph);
  if (form.graph === "--UseFastRange") {
    if (form.asymmetryPreset) args.push("--FastRangeAsymmetryPreset=" + form.asymmetryPreset);
    if (form.cacheSkew) args.push(form.cacheSkew);
    for (const bank of [1, 2]) {
      const size = form[`bank${bank}Size`];
      const unit = form[`bank${bank}Unit`];
      if (size) args.push(`--FastRangeBank${bank}${unit}=${size}`);
    }
  }
  if (gpu) args.push("--CuConcurrency=" + form.cuda);
  if (ranked) {
    args.push("--FindBestGraph");
    if (form.objective) args.push("--BestCoverageType=" + form.objective);
    if (form.tuning) {
      args.push(form.tuning, "--TuneBestGraphOrder=" + form.tuneOrder,
                "--BestGraphShortlistCount=" + form.shortlist, "--MaxAttempts=" + form.attempts);
    } else {
      args.push("--FixedAttempts=" + form.attempts);
    }
    if (showSubset && form.keysSubset) {
      const input = form.keysSubset.trimStart();
      const probes = input.startsWith("@") ? input : input.split(",").map((key) => key.trim()).join(",");
      args.push("--KeysSubset=" + probes);
    }
    if (showDtlb && form.dtlbEntries) args.push("--BestCoverageDtlbEntries=" + form.dtlbEntries);
    if (canFilter && form.keyDelta) args.push("--UseKeyDeltaPreFilter");
  } else if (form.maxSolveAttempts) {
    args.push("--MaxSolveAttempts=" + form.maxSolveAttempts);
  }
  if (form.tableElements) args.push("--TableElements=" + form.tableElements);
  if (form.artifacts) args.push(form.artifacts);
  if (form.verbosity) args.push(form.verbosity);
  if (form.jsonOutput) args.push("--JsonOutput=" + form.jsonOutput);
  if (form.skipTest) args.push("--SkipTestAfterCreate");
  if (form.largePages) args.push("--TryLargePagesForKeysData");
  if (canSkipVerification && form.skipVerify) args.push("--SkipKeysVerification");
  if (!gpu && !form.graph && form.jit) args.push("--TryUseJitHashFunction");
  if (!form.artifacts && form.indexOnly) args.push("--IndexOnly");
  const jitBackend = tableJitBackend(extra ?? []);
  const compileFromExtra = extra?.includes("--Compile") ?? false;
  const compile = compileFromExtra || Boolean(windows && !form.artifacts && form.compile);
  if (compile && !compileFromExtra) args.push("--Compile");
  if (extra) args.push(...extra);

  let error = "";
  if (!form.keys.trim() || !form.output.trim()) {
    error = "Enter a keys path and an output directory.";
  } else if (windows && /^(?:[a-z]:)?[\\/]+$/i.test(form.output)) {
    error = "Choose an output directory below the drive root.";
  } else if (!uint(form.concurrency, 0)) {
    error = "Enter a whole number of workers, or 0 for the system default.";
  } else if (gpu && (!uint(form.cuda, 1) ||
      (Number(form.concurrency) > 0 && Number(form.cuda) > Number(form.concurrency)))) {
    error = "CUDA workers must be positive and cannot exceed total workers.";
  } else if (!extra) {
    error = "Close the quote in extra arguments.";
  } else {
    error = validateOptions(args, { bulk, gpu, inputBytes, text, multiplyShiftHash, windows, jitBackend });
  }

  return {
    compile, compileFromExtra, jitBackend,
    text, width, canSkipVerification, defaultHash, ranked, showSubset, showDtlb, canFilter,
    executable, defaultExe, args, preview: formatCommand(executable, args, windows, 2),
    error, missingCli: online && !form.executable.trim()
  };
}
