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

export const cpuObjectives = [
  ["HighestHardwareLocalityScore", "Highest hardware locality score"],
  ["LowestNumberOfEndpointUsedCacheLines", "Fewest endpoint cache lines"],
  ["LowestWindowedEndpointCacheLines", "Fewest windowed endpoint cache lines"]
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
  width: "auto",
  concurrency: "8",
  cuda: "1",
  objective: "",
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

export function createCommand(form) {
  const windows = form.shell === "powershell";
  const bulk = form.mode === "bulk";
  const gpu = form.algorithm === "Chm02";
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
  if (gpu) args.push("--CuConcurrency=" + form.cuda);
  if (form.objective) {
    args.push("--FindBestGraph", "--BestCoverageType=" + form.objective,
              "--FixedAttempts=" + form.attempts);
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
  // Let the CLI decide the assignment width for expert subset searches.
  const mayUse32 = extra?.some((arg) => /^--(?:DoNotTryUseHash16Impl$|KeysSubset=)/i.test(arg));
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
  } else if (form.objective && !uint(form.attempts, 1)) {
    error = "Enter a positive whole number of attempts.";
  } else if (!form.objective && form.maxSolveAttempts && !uint(form.maxSolveAttempts, 1)) {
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
  }

  return {
    text, width, canSkipVerification, defaultHash,
    executable, defaultExe, args, preview: formatCommand(executable, args, windows, 2),
    error, missingCli: online && !form.executable.trim()
  };
}
