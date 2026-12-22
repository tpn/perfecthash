// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { buildDirectoryKey, formatCommand, parseExtraArgs } from "../../command.js";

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
  hash: "MultiplyShiftRX",
  graph: "",
  width: "32",
  concurrency: "8",
  cuda: "1",
  objective: "",
  attempts: "128",
  threshold: "128",
  resizes: "0",
  artifacts: "",
  verbosity: "",
  extra: ""
};

function buildDirectory(windows) {
  try {
    const dir = window.localStorage.getItem("perfecthash.buildDir") || "build";
    const profiles = JSON.parse(window.localStorage.getItem("perfecthash.buildProfiles") || "{}");
    const settings = profiles?.[buildDirectoryKey(dir, windows)];
    const config = settings?.config || window.localStorage.getItem("perfecthash.buildConfig") || "Release";
    const generator = settings?.generator;
    const multi = generator ? /Multi-Config|Visual Studio/.test(generator) : windows;
    const separator = dir.endsWith("/") || (windows && dir.endsWith("\\")) ? "" : "/";
    return {
      bin: dir + separator + "bin/" + (multi ? config + "/" : ""),
      online: settings?.profile?.startsWith("online-") ?? false
    };
  } catch {
    return { bin: windows ? "build/bin/Release/" : "build/bin/", online: false };
  }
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
  const extra = parseExtraArgs(form.extra);
  // The POSIX parser searches for a separator after the first character.
  const pathArg = (value, placeholder, directory) => {
    if (!value) return placeholder;
    if (windows || /^(?:[a-z]:|\\\\)/i.test(value)) return value;
    // A repeated separator before a filename leaves its parent ending
    // in a slash, which breaks the native table-size path builder.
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
    form.hash,
    "And",
    form.concurrency || "<max-concurrency>"
  ];

  if (form.width === "64") args.push("--KeySizeInBytes=8");
  if (form.width === "infer") args.push("--TryInferKeySizeFromKeysFilename");
  if (form.graph) args.push(form.graph);
  if (gpu) args.push("--CuConcurrency=" + form.cuda);
  if (form.objective) {
    args.push("--FindBestGraph", "--BestCoverageType=" + form.objective,
              "--FixedAttempts=" + form.attempts);
  }
  if (!form.objective && form.threshold) {
    args.push("--AttemptsBeforeTableResize=" + form.threshold);
  }
  if (form.resizes !== "0") args.push("--InitialNumberOfTableResizes=" + form.resizes);
  if (form.artifacts) args.push(form.artifacts);
  if (form.verbosity) args.push(form.verbosity);
  if (form.noCsv) args.push("--DisableCsvOutputFile");
  if (form.skipTest) args.push("--SkipTestAfterCreate");
  if (form.previous && (form.resizes === "0" || form.artifacts !== "--NoFileIo")) {
    args.push("--UsePreviousTableSize");
  }
  if (form.largePages) args.push("--TryLargePagesForKeysData");
  if (form.width === "32" && form.skipVerify) args.push("--SkipKeysVerification");
  if (!gpu && !form.graph && form.jit) args.push("--TryUseJitHashFunction");
  if (!form.artifacts && form.indexOnly) args.push("--IndexOnly");
  if (windows && !form.artifacts && form.compile) args.push("--Compile");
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
  } else if (form.objective && !uint(form.attempts, 1)) {
    error = "Enter a positive whole number of attempts.";
  } else if (!form.objective && form.threshold && !uint(form.threshold, 1)) {
    error = "Enter a positive resize threshold or leave it blank.";
  } else if (!bulk && form.width === "infer" && /(?:8|16)\.[^./\\]+$/.test(form.keys)) {
    error = "This name implies 8 or 16 bits. Select the actual 32- or 64-bit key width.";
  } else if (!extra) {
    error = "Close the quote in extra arguments.";
  }

  return {
    executable, defaultExe, args, preview: formatCommand(executable, args, windows, 2),
    error, missingCli: online && !form.executable.trim()
  };
}
