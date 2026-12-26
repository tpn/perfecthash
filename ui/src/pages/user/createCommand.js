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

function layoutError(options) {
  const preset = options.get("--fastrangeasymmetrypreset");
  if (preset !== undefined && !presets.some((value) => value.toLowerCase() === preset)) {
    return "Choose a valid FastRange asymmetry preset.";
  }
  let banks = false;
  for (const bank of [1, 2]) {
    const ratio = options.get(`--fastrangebank${bank}ratio`);
    const count = options.get(`--fastrangebank${bank}elements`);
    if (ratio === undefined && count === undefined) continue;
    banks = true;
    if (ratio !== undefined && count !== undefined) {
      return `Choose either a ratio or an element count for bank ${bank}.`;
    }
    if (count !== undefined && !uint(count, 1)) {
      return `Enter 1 to 4294967295 whole elements for bank ${bank}.`;
    }
    if (ratio !== undefined && (!/^\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d{1,3})?$/.test(ratio) ||
        !(Number(ratio) > 0 && Number(ratio) <= 4294967295))) {
      return `Enter a positive ratio up to 4294967295 for bank ${bank}.`;
    }
  }
  if (options.has("--usecacheskew") && options.has("--disablecacheskew")) {
    return "Choose only one cache skew setting.";
  }
  if (options.has("--tableelements") && (banks || preset !== undefined ||
      options.has("--usecacheskew") || options.has("--disablecacheskew"))) {
    return "Clear Table elements to use a preset, explicit bank sizes or cache skew settings.";
  }
  const activePreset = preset && preset !== "none";
  if (banks && activePreset) {
    return "Choose either an asymmetry preset or explicit bank sizes.";
  }
  const fastRange = banks || activePreset || options.has("--usefastrange") || options.has("--fastrange");
  const bipartite = fastRange || options.has("--usebipartitegraph") || options.has("--bipartite");
  if (bipartite && options.has("--graphimpl") && Number(options.get("--graphimpl")) !== 3) {
    return "Bipartite and FastRange layouts require --GraphImpl=3.";
  }
  if (options.has("--usecacheskew") && !fastRange) {
    return "Enable FastRange to use cache skew.";
  }
  return "";
}

// Include Extra arguments when checking search and layout constraints.
function optionsError(args, bulk, gpu, mayUseNative64) {
  const options = new Map();
  for (const arg of args) {
    const [name, value] = arg.toLowerCase().split(/=(.*)/s);
    if (value !== undefined && options.has(name)) {
      return `Specify ${arg.split("=")[0]} only once.`;
    }
    options.set(name, value);
  }
  const objective = options.get("--bestcoveragetype");
  const withScore = options.has("--tunebestgraphwithscore");
  const tuning = withScore || options.has("--tunebestgraph");
  const ranked = tuning || options.has("--findbestgraph");
  const shortlist = options.get("--bestgraphshortlistcount");
  const order = options.get("--tunebestgraphorder");
  const subset = options.get("--keyssubset");
  const requiresSubset = objective === subsetObjective.toLowerCase() || objective?.endsWith("keyssubset");
  if (bulk && (requiresSubset || subset !== undefined)) {
    return "Keys subset is available only for Create.";
  }
  if (requiresSubset && !subset) return "Enter a keys subset for this objective.";
  if (subset && !tuning && (!ranked || (!requiresSubset &&
      !endpointObjectives.some(([value]) => value.toLowerCase() === objective)))) {
    return "Choose an endpoint or subset objective or enable CPU tuning to use a keys subset.";
  }
  if (subset !== undefined && !subset.split(",").every((key, i, keys) =>
    uint(key, 0) && (!i || Number(key) > Number(keys[i - 1])))) {
    return "Enter distinct unsigned 32-bit keys in ascending order, separated by commas.";
  }
  if ((tuning || subset || gpu) && mayUseNative64 && options.has("--disableimplicitkeydownsizing")) {
    return "Chm02, tuning and keys subsets require 32-bit solver keys. Allow downsizing or use 32-bit keys.";
  }
  if (tuning && gpu) return "Tuning requires Chm01.";
  if (!tuning && (shortlist !== undefined || order !== undefined)) {
    return "Enable CPU tuning to set the shortlist or probe order.";
  }
  if (shortlist !== undefined && !["3", "5"].includes(shortlist)) {
    return "Choose a shortlist of 3 or 5.";
  }
  if (order !== undefined && !["auto", "sorted", "random"].includes(order)) {
    return "Choose Auto, Sorted or Random probe order.";
  }
  if (withScore && (shortlist === "5" || (objective && objective !== tuningDefault.toLowerCase()))) {
    return "Tuning with score requires a shortlist of 3 and the fewest windowed cache lines.";
  }
  const entries = options.get("--bestcoveragedtlbentries");
  if (entries !== undefined && (!uint(entries, 16) || Number(entries) > 256)) {
    return "Enter 16 to 256 simulated data TLB entries.";
  }
  if (ranked && (options.has("--maxsolveattempts") || options.has("--firstgraphwins"))) {
    return "Remove first-solution options for ranked searches.";
  }
  if (options.has("--minattempts") && (ranked || options.has("--fixedattempts"))) {
    return "Remove --MinAttempts for ranked searches or fixed attempts.";
  }
  if (options.has("--fixedattempts") && options.has("--maxattempts")) {
    return "Use either fixed attempts or max attempts.";
  }
  if (options.has("--maxsolveattempts") && (options.has("--fixedattempts") ||
      options.has("--maxattempts") || options.has("--minattempts"))) {
    return "Clear Max solve attempts before setting fixed, maximum or minimum attempts.";
  }
  return layoutError(options);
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
  const extra = parseExtraArgs(form.extra)?.map((arg) =>
    bulk && arg.toLowerCase() === "--textkeys" ? "--TextKeys" : arg
  );
  const text = bulk ? extra?.includes("--TextKeys") : /\.txt$/i.test(form.keys);
  const width = text && form.width === "infer" ? "auto" : form.width;
  const mayUseNative64 = width === "64" || width === "infer" || (text && width === "auto") ||
    extra?.some((arg) => /^--(?:KeySizeInBytes=8|TryInferKeySizeFromKeysFilename)$/i.test(arg));
  const defaultHash = mayUseNative64 ? "MultiplyShiftRX" : "XorShiftMultiplyRX";
  const canFilter = ranked && !gpu && !mayUseNative64 && (width === "auto" || width === "32") &&
    ["MultiplyShiftR", "MultiplyShiftRX"].includes(form.hash || defaultHash) &&
    [tuningDefault, "LowestWindowedEndpointPages"].includes(form.objective || tuningDefault);
  const canSkipVerification = !text && !mayUseNative64 && (width === "auto" || width === "32");
  // The POSIX parser searches for a separator after the first character.
  const pathArg = (value, placeholder, directory) => {
    if (!value) return placeholder;
    if (windows || /^(?:[a-z]:|\\\\)/i.test(value)) return value;
    // Normalize repeated separators in native paths.
    value = value.replace(/([^/])\/{2,}/g, "$1/");
    // The native CSV path builder rejects trailing directory separators.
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
      args.push("--KeysSubset=" + form.keysSubset.split(",").map((key) => key.trim()).join(","));
    }
    if (showDtlb && form.dtlbEntries) args.push("--BestCoverageDtlbEntries=" + form.dtlbEntries);
    if (canFilter && form.keyDelta) args.push("--UseKeyDeltaPreFilter");
  } else if (form.maxSolveAttempts) {
    args.push("--MaxSolveAttempts=" + form.maxSolveAttempts);
  }
  if (form.tableElements) args.push("--TableElements=" + form.tableElements);
  if (form.artifacts) args.push(form.artifacts);
  if (form.verbosity) args.push(form.verbosity);
  if (form.noCsv) args.push("--DisableCsvOutputFile");
  if (form.skipTest) args.push("--SkipTestAfterCreate");
  if (form.largePages) args.push("--TryLargePagesForKeysData");
  if (canSkipVerification && form.skipVerify) args.push("--SkipKeysVerification");
  if (!gpu && !form.graph && form.jit) args.push("--TryUseJitHashFunction");
  if (!form.artifacts && form.indexOnly) args.push("--IndexOnly");
  if (windows && !form.artifacts && form.compile) args.push("--Compile");
  if (extra) args.push(...extra);

  // A valid FastRange count must exceed the number of keys. At most
  // 65536 vertices therefore implies 16-bit assignments by default.
  const elements = Number(form.tableElements);
  // Subset-only objectives use 32-bit assignments. Optional endpoint
  // probes still allow 16-bit assignments.
  const mayUse32 = form.objective === subsetObjective || extra?.some((arg) =>
    /^--(?:DoNotTryUseHash16Impl$|BestCoverageType=(?:.*KeysSubset|LowestGpuSectorsThenCacheLines)$)/i.test(arg));
  const alignment = elements <= 65536 && !mayUse32 ? 64 : 32;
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
  } else if (ranked && !uint(form.attempts, 1)) {
    error = "Enter a positive whole number of attempts.";
  } else if (!ranked && form.maxSolveAttempts && !uint(form.maxSolveAttempts, 1)) {
    error = "Enter a whole number from 1 to 4294967295 for Max solve attempts or leave it blank.";
  } else if (form.tableElements && !uint(form.tableElements, 1)) {
    error = "Enter a whole number from 1 to 4294967295 for Table elements or leave it blank.";
  } else if (form.tableElements && form.graph === "--UseFastRange" && elements % alignment) {
    error = `FastRange requires a multiple of ${alignment} elements for this configuration.`;
  } else if (form.tableElements && form.graph !== "--UseFastRange" &&
      (elements < 16 || !Number.isInteger(Math.log2(elements)))) {
    error = "Enter a power of two of at least 16 for Table elements.";
  } else if (!extra) {
    error = "Close the quote in extra arguments.";
  } else {
    error = optionsError(args.slice(6), bulk, gpu, mayUseNative64);
  }

  return {
    text, width, canSkipVerification, defaultHash, ranked, showSubset, showDtlb, canFilter,
    executable, defaultExe, args, preview: formatCommand(executable, args, windows, 2),
    error, missingCli: online && !form.executable.trim()
  };
}
