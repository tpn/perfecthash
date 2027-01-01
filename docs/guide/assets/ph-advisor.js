// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Interactive PerfectHash Configuration Advisor & Decision-Tree Visualizer.
// Shared recommendation engine runs identically in browsers (window.PerfectHashAdvisor)
// and Node.js parity tests (module.exports).

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.PerfectHashAdvisor = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  // PerfectHashKeys.h limits the input before CHM graph sizing.
  const MAXIMUM_CHM_KEYS = 2000000000;
  // And doubles the next power of two into a uint32 vertex count.
  const MAXIMUM_AND_KEYS = 1 << 30;
  const CLUSTERED_OR_DOWNSIZED = new Set(["u32-clustered", "u64-sparse", "u128-wide"]);
  class ChmKeyLimitError extends RangeError {}

  const QUESTION_ORDER = [
    "workload_fit",
    "lifecycle",
    "membership",
    "key_domain",
    "key_count_band",
    "priority",
    "platform",
    "probe_pattern",
    "host_language",
  ];

  const NODE_SWITCH_HINTS = {
    "native-u32": { label: "Switch to 32-bit non-zero keys", patch: { key_domain: "u32-nonzero" } },
    "downsize-64-32": { label: "Switch to 64-bit sparse keys", patch: { key_domain: "u64-sparse", lifecycle: "offline-codegen", priority: "scalar-latency" } },
    "native-u64": { label: "Switch to 64-bit full-entropy keys", patch: { key_domain: "u64-dense", lifecycle: "online-jit" } },
    "downsize-128": { label: "Switch to 128-bit wide keys", patch: { key_domain: "u128-wide", membership: "checked-exact" } },
    "string-span": { label: "Switch to byte string prefixes", patch: { key_domain: "string-prefixes", membership: "checked-exact" } },
    "cpu-graphimpl3": { label: "Use CPU SIMD CHM01 solver", patch: { lifecycle: "online-jit", platform: "x86_64", key_domain: "u32-nonzero", priority: "scalar-latency" } },
    "cpu-pilot": { label: "Use CPU CompactPilot MPHF solver", patch: { lifecycle: "online-jit", platform: "x86_64", priority: "memory-footprint" } },
    "gpu-chm02": { label: "Use CUDA Chm02 multi-wave solver", patch: { lifecycle: "online-jit", platform: "cuda", key_domain: "u32-with-zero", priority: "fast-build" } },
    "gpu-device-pilot": { label: "Use zero-copy CUDA device builder", patch: { lifecycle: "gpu-device", platform: "cuda", key_domain: "u64-dense", membership: "checked-exact" } },
    "chm-and": { label: "Select CHM Classic And layout", patch: { lifecycle: "offline-codegen", key_domain: "u32-nonzero", priority: "scalar-latency" }, key_count: 4096 },
    "chm-bipartite": { label: "Select CHM Bipartite zero-safe layout", patch: { lifecycle: "online-jit", key_domain: "u32-with-zero", priority: "scalar-latency" }, key_count: 4096 },
    "chm-fastrange": { label: "Select CHM FastRange (~2.10N) layout", patch: { lifecycle: "offline-codegen", key_domain: "u32-nonzero", priority: "scalar-latency" }, key_count: 31016 },
    "XorShiftMultiplyRX": { label: "Select XorShiftMultiplyRX for clustered IDs", patch: { lifecycle: "online-jit", key_domain: "u32-clustered", priority: "scalar-latency" }, key_count: 31016 },
    "compact-pilot": { label: "Select CompactPilot (~2.68 bits/key)", patch: { lifecycle: "online-jit", priority: "memory-footprint" } },
    "string-layered": { label: "Select PhString / PhPrefix index", patch: { key_domain: "byte-strings", membership: "checked-exact" } },
    "aot-compiled": { label: "Switch to Offline AOT Codegen", patch: { lifecycle: "offline-codegen", platform: "x86_64" } },
    "rawdog-jit": { label: "Switch to Online RawDog JIT", patch: { lifecycle: "online-jit", platform: "x86_64" } },
    "mmap-view": { label: "Switch to Persistent Zero-Copy Mmap", patch: { lifecycle: "persistent-mmap" } },
    "cuda-runtime": { label: "Switch to CUDA Runtime / DeviceView", patch: { lifecycle: "gpu-device", platform: "cuda", priority: "batch-throughput" } },
    "cuda-nvrtc": { label: "Switch to CUDA NVRTC Specialization", patch: { lifecycle: "online-jit", platform: "cuda", key_domain: "u32-nonzero", priority: "scalar-latency" } },
    "rtl-verilog": { label: "Switch to SystemVerilog RTL pipeline", patch: { lifecycle: "hardware-rtl", key_domain: "u32-with-zero" } },
    "unchecked-index": { label: "Use pure unchecked Index(Key)", patch: { membership: "guaranteed-member", key_domain: "u32-nonzero" } },
    "checked-keys": { label: "Enable exact OrderedKeys verification", patch: { membership: "checked-exact", probe_pattern: "single-random" } },
    "checked-tag-rows": { label: "Enable pipelined batch exact verification", patch: { membership: "checked-exact", probe_pattern: "vector-batch" } },
  };

  let catalogCache =
    typeof globalThis !== "undefined" && globalThis.PERFECTHASH_ADVISOR_CATALOG
      ? globalThis.PERFECTHASH_ADVISOR_CATALOG
      : null;

  function setCatalog(cat) {
    catalogCache = cat;
  }

  function getCatalog() {
    if (!catalogCache && typeof globalThis !== "undefined" && globalThis.PERFECTHASH_ADVISOR_CATALOG) {
      catalogCache = globalThis.PERFECTHASH_ADVISOR_CATALOG;
    }
    if (!catalogCache) {
      throw new Error("PerfectHash advisor catalog is not loaded.");
    }
    return catalogCache;
  }

  function nextPowerOfTwo(value) {
    const n = Math.max(8, value);
    let p = 1;
    while (p < n) {
      p *= 2;
    }
    return p;
  }

  function fastrangeVertices(keyCount) {
    // Match PhChm01InitializeFastRangeBanks across 16- and 32-bit banks.
    const assigned16 = keyCount <= 65536;
    const rawHalf = keyCount + Math.ceil(keyCount / 20) + 8;
    let half = Math.max(16, 16 * Math.ceil(rawHalf / 16));
    const page = assigned16 ? 2048 : 1024;
    const target = assigned16 ? 1056 : 528;
    if (half > 8 * page) {
      half += (((target - half) % page) + page) % page;
    }
    return 2 * half;
  }

  function classifyCacheTier(totalBytes, isCuda) {
    if (totalBytes <= 48 * 1024) {
      return isCuda ? "GPU SMEM / L1 (<48 KiB)" : "CPU L1 (<48 KiB)";
    }
    if (isCuda && totalBytes <= 160 * 1024) {
      return "GPU Extended SMEM (<=160 KiB)";
    }
    if (totalBytes <= 1024 * 1024) {
      return isCuda ? "GPU L2 (<1 MiB)" : "CPU L2 (<=1 MiB)";
    }
    if (totalBytes <= 32 * 1024 * 1024) {
      return isCuda ? "GPU L2 (<=32 MiB)" : "CPU L3 (<=32 MiB)";
    }
    return isCuda ? "GPU HBM (>32 MiB)" : "Main DRAM (>32 MiB)";
  }

  function keyVerifyWidth(keyDomain) {
    if (
      keyDomain === "u32-nonzero" ||
      keyDomain === "u32-with-zero" ||
      keyDomain === "u32-clustered"
    ) {
      return 4;
    }
    if (keyDomain === "u64-sparse" || keyDomain === "u64-dense") return 8;
    return 16;
  }

  function formatBytes(numBytes) {
    if (numBytes < 1024) return `${numBytes} B`;
    if (numBytes < 1024 * 1024) {
      const kib = Math.floor((numBytes / 1024) * 10 + 0.5) / 10;
      return `${kib.toFixed(1)} KiB`;
    }
    if (numBytes < 1024 * 1024 * 1024) {
      const mib = Math.floor((numBytes / (1024 * 1024)) * 100 + 0.5) / 100;
      return `${mib.toFixed(2)} MiB`;
    }
    const gib = Math.floor((numBytes / (1024 * 1024 * 1024)) * 100 + 0.5) / 100;
    return `${gib.toFixed(2)} GiB`;
  }

  function formatInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function bandForCount(keyCount) {
    if (keyCount <= 512) return "tiny";
    if (keyCount <= 65536) return "small";
    if (keyCount <= 2000000) return "medium";
    return "large";
  }

  function round2(v) {
    return Math.round(v * 100) / 100;
  }

  function usesPythonTable(answers, compactPilot) {
    const { host_language, platform, lifecycle, key_domain } = answers;
    return (
      host_language === "python" &&
      platform !== "cuda" &&
      (lifecycle === "online-jit" || (compactPilot && lifecycle === "offline-codegen")) &&
      [4, 8].includes(keyVerifyWidth(key_domain))
    );
  }

  function dictionarySizes(n) {
    // Mirror PhPilotComputeNumParts and PhPilotComputeDimensions.
    let packed;
    if (n < 64) {
      packed = n + 4 * 8;
    } else if (n < 262144) {
      packed = Math.ceil((10 * n) / 36) + 4 * Math.max(2, Math.ceil(n / 99));
    } else {
      let parts = Math.floor(n / 98304);
      if (parts >= 64) parts = 64 * Math.ceil(n / (2 * 98304 * 64));
      const pilots = parts * Math.ceil((100 * n) / (364 * parts));
      const slots = 64 * parts * Math.ceil((1000 * n) / (986 * 64 * parts));
      packed = pilots + 4 * (slots - n);
    }

    // persistent::Layout aligns both arrays after the header and MPHF.
    const keys = 64 * Math.ceil((64 + packed) / 64);
    const rows = 64 * Math.ceil((keys + 8 * n) / 64);
    return [packed, 4096 * Math.ceil((rows + 4 * n) / 4096)];
  }

  function computeFootprints(
    keyCount, keyDomain, checked, selectedId, isCuda, pythonTable,
    generatedC, dictionaryExport, andOverflow
  ) {
    const n = Math.max(1, keyCount);
    let verifyElem = checked ? keyVerifyWidth(keyDomain) : 0;
    if (pythonTable) verifyElem *= 2;
    const verifyBytes = n * verifyElem;

    const edges = nextPowerOfTwo(n);
    // Generated C uses GetContainingType on the initial edge count.
    const andElem = generatedC
      ? (edges <= 128 ? 1 : edges <= 65536 ? 2 : 4)
      : (n <= 32767 ? 2 : 4);
    const andIndexBytes = 2 * edges * andElem;

    const frVertices = fastrangeVertices(n);
    const frElem = n <= 65536 ? 2 : 4;
    const frIndexBytes = frVertices * frElem;

    const pilotIndexBytes = Math.max(64, Math.ceil((n * 2.68) / 8.0));
    const stringIndexBytes = Math.max(128, Math.ceil(n * 6.0));

    const raw = [];
    if (!andOverflow) {
      const label = "CHM Power-of-Two (And)" + (generatedC ? " · generated C" : "");
      raw.push(["chm-and", label, andIndexBytes]);
    }
    if (n <= MAXIMUM_CHM_KEYS) {
      raw.push(["chm-fastrange", "CHM Bipartite FastRange (~2.10N)", frIndexBytes]);
    }
    raw.push(["compact-pilot", "CompactPilot MPHF (~2.68 bits/key)", pilotIndexBytes]);
    if (selectedId === "string-layered") {
      raw.push(["string-layered", "PhString / PhPrefix Layered Index", stringIndexBytes]);
    }

    return raw.map(([id, label, idxBytes]) => {
      let vBytes =
        id === "string-layered" && (keyDomain === "byte-strings" || keyDomain === "string-prefixes")
          ? n * 24
          : verifyBytes;
      let totBytes = idxBytes + vBytes;
      if (dictionaryExport && id === "compact-pilot") {
        label = "CompactPilot dictionary";
        [idxBytes, totBytes] = dictionarySizes(n);
        vBytes = 12 * n;
      }
      const isSel = id === selectedId || (selectedId === "chm-bipartite" && id === "chm-and");
      return {
        id,
        label,
        index_bytes: idxBytes,
        verify_bytes: vBytes,
        total_bytes: totBytes,
        index_bits_per_key: round2((idxBytes * 8.0) / n),
        total_bits_per_key: round2((totBytes * 8.0) / n),
        cache_tier: classifyCacheTier(totBytes, isCuda),
        selected: isSel,
      };
    });
  }

  function dedupe(items) {
    return Array.from(new Set(items));
  }

  function nativeCFiles(hashFunction) {
    const table = `input64_Chm01_${hashFunction}_And`;
    const directory = `out/${table}_Native64`;
    return { table, directory, source: `${directory}/${table}_Unity.c` };
  }

  function buildSnippets(opts) {
    const {
      algorithm,
      nativeWide,
      hash_function,
      mask_function,
      bipartite,
      fast_range,
      compact_pilot,
      dictionaryExport,
      offlineDense,
      checked,
      best_coverage_type,
      tuneOrder,
      key_domain,
      key_count,
      lifecycle,
      platform,
      probe_pattern,
      cmake_profile,
      use_cuda,
      selected_fp,
    } = opts;

    const cAlgo = algorithm === "Chm02" ? "Chm02" : "Chm01";
    const is64 = key_domain === "u64-sparse" || key_domain === "u64-dense";
    const widePilot = key_domain === "u128-wide" && compact_pilot;
    const keysFile = key_domain === "u128-wide" ? "keys/projected32.keys"
      : is64 ? "keys/input64.keys" : "keys/input.keys";
    const paths = `"$PWD/${keysFile}" "$PWD/out"`;
    const nativeC = offlineDense && algorithm === "Chm01";
    // Keep the offline CHM alternative separate from the online pilot mixer.
    const structuredFallback = compact_pilot && CLUSTERED_OR_DOWNSIZED.has(key_domain);
    const chmHash = structuredFallback ? "XorShiftMultiplyRX" : hash_function;
    const chmLimit = structuredFallback ? MAXIMUM_CHM_KEYS : MAXIMUM_AND_KEYS;
    const phFlags = [`--hash-function ${chmHash}`];
    const cFlags = [];
    if (cAlgo === "Chm02") {
      cFlags.push("--CuConcurrency=1", "--CuDevices=0");
      phFlags.push("--algorithm Chm02", "--maximum-concurrency 1");
    } else {
      cFlags.push("--GraphImpl=3");
      phFlags.push("--graph-impl 3");
    }
    if (fast_range || structuredFallback) {
      cFlags.push("--UseFastRange");
      phFlags.push("--fast-range");
    } else if (bipartite || (compact_pilot && key_domain !== "u32-nonzero")) {
      cFlags.push("--UseBipartiteGraph");
      phFlags.push("--bipartite");
    } else {
      phFlags.push("--no-fast-range");
    }
    if (is64) {
      cFlags.push("--KeySizeInBytes=8");
      phFlags.push("--key-size-bytes 8");
    }
    if (nativeC) {
      cFlags.push("--DisableImplicitKeyDownsizing");
      phFlags.push("--disable-implicit-key-downsizing", "--maximum-concurrency 1");
    } else if (lifecycle === "persistent-mmap") {
      cFlags.push("--BinaryOnly");
      phFlags.push("--binary-only");
    } else if (!checked && lifecycle === "offline-codegen") {
      cFlags.push("--IndexOnly");
      phFlags.push("--index-only");
    }
    if (best_coverage_type) {
      cFlags.push("--FindBestGraph", `--BestCoverageType=${best_coverage_type}`);
      phFlags.push("--find-best-graph", `--best-coverage-type ${best_coverage_type}`);
      if (tuneOrder) {
        cFlags.push("--TuneBestGraph", `--TuneBestGraphOrder=${tuneOrder}`);
        phFlags.push("--tune-best-graph", `--tune-best-graph-order ${tuneOrder}`);
      } else {
        cFlags.push("--BestCoverageAttempts=8");
        phFlags.push("--best-coverage-attempts 8");
      }
      // BestCoverageAttempts counts improvements. Scores can plateau.
      cFlags.push("--MaxAttempts=4096");
      phFlags.push("--max-attempts 4096");
    } else {
      cFlags.push("--MaxSolveAttempts=4096");
      phFlags.push("--max-solve-attempts 4096");
    }
    let pythonCli = `ph create ${paths} ${phFlags.join(" ")}`;
    if (nativeC) {
      const { table, directory, source } = nativeCFiles(hash_function);
      const option = fast_range ? "use_fast_range" : "use_bipartite_graph";
      const probe = checked ? "Lookup" : "Index";
      const searchKwargs = best_coverage_type
        ? `    find_best_graph=True, best_coverage_type="${best_coverage_type}",\n` +
          "    best_coverage_attempts=8, max_attempts=4096,\n"
        : "    max_solve_attempts=4096,\n";
      const prefix = checked ? "// Lookup returns UINT32_MAX on a miss." : "#define CPH_OMIT_KEYS";
      return {
        c_cli: `PerfectHashCreate ${paths} Chm01 ${hash_function} And 1 ${cFlags.join(" ")}`,
        python_cli: pythonCli,
        cmake:
          `cmake -S ${directory} -B build -DCMAKE_BUILD_TYPE=Release\n` +
          `cmake --build build --config Release --target Test_${table}`,
        c_cpp:
          `${prefix}\n#include "${source}"\n\n` +
          "uint32_t\nProbe(\n    uint64_t Key\n    )\n{\n" +
          `    return ${table}_${probe}(Key);\n}`,
        python_api:
          "from pathlib import Path\n" +
          "from perfecthash.c_cli import run_create_command\n" +
          "from perfecthash.models import CreateRequest\n\n" +
          "run_create_command(CreateRequest(\n" +
          `    keys_path=Path("${keysFile}").resolve(),\n` +
          '    output_dir=Path("out").resolve(),\n' +
          `    hash_function="${hash_function}", key_size_bytes=8,\n` +
          `    ${option}=True, graph_impl=3,\n` +
          "    disable_implicit_key_downsizing=True, maximum_concurrency=1,\n" +
          searchKwargs + ")).check_returncode()",
        cuda_cpp: "// Native 64-bit Chm01 generates C for the CPU only.",
      };
    }

    const concurrencyArg = cAlgo === "Chm02" ? "1" : "0";
    let cCli = `PerfectHashCreate ${paths} \\\n  ${cAlgo} ${chmHash} ${mask_function} ${concurrencyArg} \\\n  ${cFlags.join(" ")}`;
    if (dictionaryExport) {
      cCli =
        "# Build examples/persistent-columnar-and-elf. Put dictionary on PATH.\n" +
        "# Export a CompactPilot index from unique little-endian uint64 keys.\n" +
        "# Choose an unused output path.\n" +
        `dictionary build ${keysFile} index.ph`;
    } else if (compact_pilot && (offlineDense || key_count > chmLimit)) {
      cCli = "# Online CompactPilot does not emit offline C. Use the C/C++ runtime API.";
    } else if (algorithm === "PhString" || algorithm === "PhPrefix") {
      cCli =
        "# The offline CLI accepts unsigned integer keys only.\n" +
        "# For PhString.h and its library, follow the build instructions in\n" +
        "# examples/string-prefix-perfecthash/README.md.";
    } else if (algorithm === "CompactPilot") {
      if (widePilot) {
        cCli = "# This requires a separate successful 32-bit projection with PhDownsizeKeys128.\n" + cCli;
      }
      cCli = `# Note: ${algorithm} uses the Online SDK / C++17 or Python runtime API.\n# Nearest offline CHM equivalent:\n${cCli}`;
    }

    if (compact_pilot || lifecycle === "online-jit") {
      const pyAlgo = compact_pilot ? "pilot_mphf" : "chm01";
      const pyFlags = [`--algorithm ${pyAlgo}`];
      if (!compact_pilot) {
        pyFlags.push(`--hash-function ${hash_function}`);
        if (fast_range) pyFlags.push("--fast-range");
        else if (bipartite) pyFlags.push("--bipartite");
        else pyFlags.push("--no-fast-range");
      }
      if (is64 || widePilot) pyFlags.push("--key-size-bytes 8");
      if (probe_pattern === "vector-batch" || key_count >= 250000) pyFlags.push("--prefetch");
      const onlineKeys = widePilot ? "keys/projected64.keys" : keysFile;
      const onlineCli = (platform === "portable"
        ? "# This command requests JIT compilation. For portable lookup, use the Python API with compile_jit=False.\n"
        : "") + `ph build-online ${onlineKeys} ${pyFlags.join(" ")}`;
      pythonCli = best_coverage_type
        ? `${onlineCli}\n# Ranked offline alternative\n# ${pythonCli}`
        : onlineCli;
    }
    if (dictionaryExport) {
      return {
        c_cli: cCli,
        python_cli:
          "# In-memory verification only. Export with the C CLI command\n" +
          `# dictionary build ${keysFile} index.ph\n` +
          pythonCli,
        cmake:
          "# From the checkout root with the online SDK installed in ./sdk.\n" +
          "# See examples/persistent-columnar-and-elf/README.md for setup.\n" +
          "cmake -S examples/persistent-columnar-and-elf -B build-dictionary \\\n" +
          "  -DCMAKE_PREFIX_PATH=\"$PWD/sdk\" -DBUILD_TESTING=OFF \\\n" +
          "  -DCMAKE_BUILD_TYPE=Release\n" +
          "cmake --build build-dictionary --config Release --target dictionary",
        c_cpp:
          "// C++17. Add the checkout root and sdk/include to the include path.\n" +
          "#include \"examples/persistent-columnar-and-elf/files.hpp\"\n" +
          "\n" +
          "// Keep the verified index.ph immutable while mapped.\n" +
          "persistent::Row FindRow(persistent::Key Key)\n" +
          "{\n" +
          "    static const persistent::Mapping File(\"index.ph\");\n" +
          "    static const persistent::View Index(File.Data, File.Size);\n" +
          "    return Index.Find(Key);  // Zero-based row or persistent::Miss.\n" +
          "}",
        python_api:
          "import struct\n" +
          "import subprocess\n" +
          "from pathlib import Path\n" +
          "from tempfile import TemporaryDirectory\n" +
          "\n" +
          "# Use the verified, immutable index.ph and put dictionary on PATH.\n" +
          "with TemporaryDirectory() as tmp:\n" +
          "    queries = Path(tmp) / \"queries.u64\"\n" +
          "    rows = Path(tmp) / \"rows.u32\"\n" +
          "    queries.write_bytes(struct.pack(\"<2Q\", 0, 42))\n" +
          "    cmd = [\"dictionary\", \"probe\", \"index.ph\", queries, rows]\n" +
          "    subprocess.run(cmd, check=True)\n" +
          "    for row in struct.unpack(\"<2I\", rows.read_bytes()):\n" +
          "        print(\"miss\" if row == 0xFFFFFFFF else row)  # Zero-based row.",
        cuda_cpp:
          "// For a verified, immutable index.ph, use the dictionary-gpu reader.\n" +
          "// See examples/persistent-columnar-and-elf/README.md for CUDA setup.",
      };
    } else if (algorithm === "PhString" || algorithm === "PhPrefix") {
      pythonCli =
        `# Note: ${algorithm} is exposed via the C/C++17 PhString SDK (PhString.h / PhString.hpp).\n` +
        `# Query the advisor from Python CLI instead:\n` +
        `ph advise --key-domain ${key_domain}`;
    } else if (key_domain === "u128-wide") {
      pythonCli =
        `# Use PhDownsizeKeys128 to project to ${widePilot ? 64 : 32} bits first. Check the result before writing the .keys file.\n` +
        pythonCli;
    } else if (algorithm === "Chm02" && lifecycle === "online-jit") {
      pythonCli =
        `# Note: GPU Chm02 solving runs via PerfectHashCreate or PerfectHashOnlineJit.h (CreateFlags.CudaSolve).\n` +
        `# CPU chm01 equivalent:\n` +
        pythonCli;
    }

    if (algorithm === "Chm01" && !fast_range && !bipartite) {
      pythonCli +=
        "\n# Rust JIT alternative uses Bipartite Pow2. Use the CLI above for Classic Pow2.\n" +
        "# use perfecthash::{Context, HashFunction};\n" +
        "# let table = Context::new()?.builder()\n" +
        `#     .hash_function(HashFunction::${hash_function})\n` +
        `#     .fast_range(false).exact(${checked}).compile(&keys)?;`;
    }

    const cudaCmake = use_cuda ? " \\\n  -DPERFECTHASH_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native" : "";
    const linkTarget = use_cuda
      ? "PerfectHash::PerfectHashCuda PerfectHash::PerfectHashOnline"
      : cmake_profile === "online-rawdog-jit"
      ? "PerfectHash::PerfectHashOnlineCore"
      : "PerfectHash::PerfectHashOnline";
    const cmake =
      `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \\\n` +
      `  -DPERFECTHASH_BUILD_PROFILE=${cmake_profile}${cudaCmake}\n` +
      `cmake --build build --parallel\n` +
      `# Consumer CMake target_link_libraries:\n` +
      `# target_link_libraries(app PRIVATE ${linkTarget})`;

    const createFlags = [];
    if (compact_pilot) {
      createFlags.push("CompactPilot");
      if (nativeWide) {
        createFlags.push(platform === "portable"
          ? "PilotTryLow64"
          : "PilotAes");
      }
    } else if (fast_range) createFlags.push("FastRange");
    else if (bipartite) createFlags.push("Bipartite");
    if (algorithm === "Chm02") createFlags.push("CudaSolve");
    const createDecl = "PH_ONLINE_JIT_CREATE_FLAGS CreateFlags = {0};\n";
    const createSetup =
      "if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {\n" +
      "    return -1;\n" +
      "}\n" +
      createFlags.map(field => `CreateFlags.${field} = 1;\n`).join("");

    const openContext = "Status = PhOnlineJitOpen(&Ctx);\n";
    const solve = algorithm === "Chm01"
      ? "PhOnlineJitSetMaxSolveAttempts(Ctx, 4096)"
      : algorithm === "Chm02"
      ? "PhOnlineJitSetCudaSolveOptions(Ctx, 0, 1, 4096)"
      : "";
    const solveOptions = solve
      ? `if (Status == 0) {\n    Status = ${solve};\n}\n` : "";
    const autoCompile = platform === "portable" ? "" :
      "if (Status == 0) {\n" +
      "    Status = PhOnlineJitCompileTable(\n" +
      "        Ctx, Table, PhOnlineJitBackendAuto, 16, PhOnlineJitMaxIsaAuto);\n" +
      "}\n";
    const cleanup =
      "PhOnlineJitReleaseTable(Table);\n" +
      "PhOnlineJitClose(Ctx);\n" +
      "return Status;";

    let cCpp;
    if (algorithm === "PhString" || algorithm === "PhPrefix") {
      const queryFn = algorithm === "PhPrefix" ? "PhPrefixLongest" : "PhStringFind";
      const queryArg = algorithm === "PhPrefix" ? '{"alphabet", 8}' : '{"alpha", 5}';
      cCpp =
        `#include <PerfectHash/PhString.h>\n\n` +
        `PH_STRING_VIEW Vocab[] = {{"alpha", 5}, {"beta", 4}};\n` +
        `PPH_STRING_TABLE Table = PhStringCreate(Vocab, 2);\n` +
        `uint32_t Id = ${queryFn}(Table, (PH_STRING_VIEW)${queryArg});\n` +
        `// Id == 0 on match, or PH_STRING_MISS (UINT32_MAX) on miss.\n` +
        `PhStringDestroy(Table);`;
    } else if (nativeWide) {
      const lookup = checked ? "PhOnlineJitFind128Batch" : "PhOnlineJitIndex128Batch";
      cCpp =
        "#include <PerfectHash/PerfectHashOnlineJit.h>\n\n" +
        "PH_ONLINE_JIT_CONTEXT *Ctx = NULL;\n" +
        "PH_ONLINE_JIT_TABLE *Table = NULL;\n" +
        "int32_t Status;\n" +
        createDecl + createSetup +
        openContext +
        "if (Status == 0) {\n" +
        "    Status = PhOnlineJitCreateTable128Ex(\n" +
        `        Ctx, PhOnlineJitHash${hash_function}, Keys128, Count,\n` +
        `        &CreateFlags, &Table);\n` +
        "}\n" +
        autoCompile +
        "if (Status == 0) {\n" +
        `    Status = ${lookup}(Table, ProbeKeys128, ProbeCount, OutSlots);\n` +
        "}\n" +
        cleanup;
    } else if (key_domain === "u128-wide") {
      const projBits = compact_pilot ? "64" : "32";
      cCpp =
        `#include <PerfectHash/PerfectHashOnlineJit.h>\n\n` +
        `PH_ONLINE_JIT_CONTEXT *Ctx = NULL;\n` +
        `PH_ONLINE_JIT_TABLE *Table = NULL;\n` +
        "PH_DOWNSIZE_PLAN128 Plan;\n" +
        "int32_t Status;\n" +
        createDecl + createSetup + openContext + solveOptions +
        "if (Status == 0) {\n" +
        "    Status = PhDownsizeKeys128(\n" +
        `        Ctx, Keys128, Count, ${projBits}, &Plan, ProjectedKeys);\n` +
        "}\n" +
        "if (Status == 0) {\n" +
        `    Status = PhOnlineJitCreateTable${projBits}Ex(\n` +
        `        Ctx, PhOnlineJitHash${hash_function}, ProjectedKeys, Count,\n` +
        "        &CreateFlags, &Table);\n" +
        "}\n" +
        autoCompile +
        "if (Status == 0) {\n" +
        "    // Probe the first member. For arbitrary probes, verify the\n" +
        "    // original 128-bit key against the key stored at the slot.\n" +
        `    Status = PhOnlineJitIndex${projBits}(Table, ProjectedKeys[0], OutSlots);\n` +
        "}\n" +
        cleanup;
    } else {
      const width = is64 ? "64" : "32";
      const isBigBatch = probe_pattern === "vector-batch" || key_count >= 250000;
      let compileDecl = "", compileSetup = "", compileArg = "NULL";
      if (isBigBatch && platform !== "portable") {
        const field = compact_pilot ? "DeepPrefetchBatch" : "PrefetchBatch";
        compileDecl = "PH_ONLINE_JIT_COMPILE_FLAGS CompileFlags = {0};\n";
        compileSetup = `CompileFlags.${field} = 1;\n`;
        compileArg = "&CompileFlags";
      }
      const isaCap = platform === "arm64" ? "PhOnlineJitMaxIsaNeon" : "PhOnlineJitMaxIsaAuto";
      const lookupDecl = checked
        ? "size_t Row;\n" +
          "uint32_t Slot;\n" +
          "// Supply separate writable arrays of Count keys and row IDs.\n" +
          "PH_ONLINE_JIT_VERIFY Verify = {\n" +
          `    sizeof(Verify), 0, Count, OrderedKeys${width}, SlotToRowId,\n` +
          "    NULL, NULL\n" +
          "};\n"
        : "";
      const lookupSetup = checked
        ? "for (Row = 0; Status == 0 && Row < Count; Row++) {\n" +
          `    Status = PhOnlineJitIndex${width}(Table, Keys[Row], &Slot);\n` +
          "    if (Status == 0) {\n" +
          `        OrderedKeys${width}[Slot] = Keys[Row];\n` +
          "        SlotToRowId[Slot] = (uint32_t)Row;\n" +
          "    }\n" +
          "}\n"
        : "";
      const lookupTail = checked
        ? "    // Non-members write UINT32_MAX to OutRows[i].\n" +
          `    Status = PhOnlineJitLookupExact${width}(\n` +
          "        Table, ProbeKeys, ProbeCount, &Verify, OutRows);\n"
        : probe_pattern === "vector-batch"
        ? `    Status = PhOnlineJitIndex${width}Batch(\n` +
          "        Table, ProbeKeys, ProbeCount, OutSlots);\n"
        : `    Status = PhOnlineJitIndex${width}(Table, ProbeKey, OutSlots);\n`;
      cCpp =
        `#include <PerfectHash/PerfectHashOnlineJit.h>\n\n` +
        `PH_ONLINE_JIT_CONTEXT *Ctx = NULL;\n` +
        `PH_ONLINE_JIT_TABLE *Table = NULL;\n` +
        "int32_t Status;\n" +
        createDecl + compileDecl + lookupDecl +
        createSetup + compileSetup + openContext + solveOptions +
        "if (Status == 0) {\n" +
        `    Status = PhOnlineJitCreateTable${width}Ex(\n` +
        `        Ctx, PhOnlineJitHash${hash_function}, Keys, Count,\n` +
        "        &CreateFlags, &Table);\n" +
        "}\n" +
        (platform === "portable" ? "" :
          "if (Status == 0) {\n" +
          "    // Propagate JIT failures. Omit this block for portable lookup.\n" +
          "    Status = PhOnlineJitCompileTableEx(\n" +
          `        Ctx, Table, PhOnlineJitBackendRawDogJit, 16, ${isaCap},\n` +
          `        ${compileArg}, NULL, NULL);\n` +
          "}\n") +
        lookupSetup +
        "if (Status == 0) {\n" +
        lookupTail +
        "}\n" +
        cleanup;
    }

    const portable = platform === "portable";
    const pyModule = portable ? "perfecthash.online" : "perfecthash";
    const pyBuilder = portable ? "build_jit_table" : "build_table";
    const pyKwargs = portable
      ? ["compile_jit=False"]
      : [compact_pilot ? 'algorithm="pilot_mphf"' : 'algorithm="chm01"'];
    if (portable && compact_pilot) pyKwargs.push("compact_pilot=True");
    if (!compact_pilot) {
      pyKwargs.push(`hash_function="${hash_function}"`);
      if (fast_range) pyKwargs.push("fast_range=True");
      else if (bipartite) pyKwargs.push("bipartite=True");
      else pyKwargs.push("fast_range=False");
    }
    if (nativeWide) {
      pyKwargs.push("key_size_bytes=16");
      if (compact_pilot) {
        pyKwargs.push(platform === "portable" ? "pilot_try_low64=True" : "pilot_aes=True");
      }
    } else if (is64) pyKwargs.push("key_size_bytes=8");
    if (!portable && (probe_pattern === "vector-batch" || key_count >= 250000)) pyKwargs.push("prefetch=True");
    let query;
    if (checked && nativeWide) {
      query = "    slots = table.lookup_exact_many(keys)  # 0xFFFFFFFF on a miss";
    } else if (checked) {
      const entryBytes = is64 ? 16 : 8;
      query =
        `    # Packed verification uses ${entryBytes} bytes per key.\n` +
        "    slots = table.lookup_exact_many(keys)  # 0xFFFFFFFF on a miss";
    } else {
      pyKwargs.push("exact=False");
      query = "    slots = table.index_many(keys)";
    }
    let pythonApi =
      `from ${pyModule} import ${pyBuilder}\n\n` +
      `with ${pyBuilder}(keys, ${pyKwargs.join(", ")}) as table:\n` +
      query;
    if (algorithm === "PhString" || algorithm === "PhPrefix") {
      pythonApi =
        `# Note: ${algorithm} byte-span/prefix dictionaries use PhString.h (C/C++17).\n` +
        `# Python build_table() accepts integer keys.`;
    } else if (key_domain === "u128-wide" && !nativeWide) {
      pythonApi =
        `# For this target, project with PhDownsizeKeys128 (C/C++17).\n` +
        `# Exact membership requires checking the original 128-bit keys.`;
    } else if (algorithm === "Chm02") {
      pythonApi =
        `# Note: Python build_table() solves on CPU (Chm01 / CompactPilot).\n` +
        `# Use CreateFlags.CudaSolve in PerfectHashOnlineJit.h for GPU Chm02.\n` +
        pythonApi;
    }

    let cudaCpp;
    if (compact_pilot) {
      const cudaWidth = widePilot ? "128" : is64 ? "64" : "32";
      const cudaType = widePilot ? "PH_KEY128" : `uint${cudaWidth}_t`;
      const planParam = widePilot ? " const PH_DOWNSIZE_PLAN128 &Plan," : "";
      const planArg = widePilot ? "&Plan, " : "";
      const planComment = widePilot ? "// Plan is a verified host projection to 64 bits.\n" : "";
      const stageMode =
        selected_fp.index_bytes <= 96 * 1024
          ? "perfecthash::cuda::staging::table"
          : Math.floor(selected_fp.index_bytes / 2) <= 96 * 1024
          ? "perfecthash::cuda::staging::pilots"
          : "perfecthash::cuda::staging::none";
      let buildFlags = "", rowParam = "", rowArg = "", rowCheck = "";
      let view, probe;
      if (checked || widePilot) {
        view = widePilot ? "device_view128" : `device_view<${cudaType}>`;
        const find = widePilot ? "find128" : "find";
        if (!widePilot) buildFlags = "    Opts.Flags.OrderedKeys = 1;\n";
        buildFlags += "    Opts.Flags.SlotToRowId = 1;\n";
        rowParam = "const uint32_t *Rows, ";
        rowArg = "Snap.SlotToRowId, ";
        rowCheck = "!Snap.SlotToRowId || ";
        probe =
          `        const uint32_t Slot = View.${find}(Probes[I]);\n` +
          "        Out[I] = Slot == UINT32_MAX ? UINT32_MAX : Rows[Slot];\n";
      } else {
        view = `static_mphf_ref<${cudaType}>`;
        probe = "        Out[I] = View.lookup(Probes[I]);  // Members only.\n";
      }
      cudaCpp =
        "#include <PerfectHash/PerfectHashCudaDeviceView.cuh>\n\n" +
        `using PilotView = perfecthash::cuda::${view};\n\n` +
        "__global__ void Probe(PilotView View,\n" +
        `                      ${rowParam}const ${cudaType} *Probes,\n` +
        "                      size_t Count, uint32_t *Out)\n" +
        "{\n" +
        "    for (size_t I = blockIdx.x * blockDim.x + threadIdx.x;\n" +
        "         I < Count; I += blockDim.x * gridDim.x) {\n" +
        probe +
        "    }\n" +
        "}\n\n" +
        "// Supply device arrays on the default stream.\n" +
        planComment +
        "int32_t BuildAndProbe(\n" +
        `    const ${cudaType} *Keys, size_t Count,${planParam}\n` +
        `    const ${cudaType} *Probes, size_t ProbeCount, uint32_t *Out)\n` +
        "{\n" +
        "    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Opts{};\n" +
        "    PH_ONLINE_JIT_CUDA_TABLE *GpuTable = nullptr;\n" +
        "    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Snap{};\n" +
        "    PilotView View{};\n" +
        "    int32_t Status;\n" +
        "    if (ProbeCount && (!Probes || !Out)) {\n" +
        "        return PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;\n" +
        "    }\n" +
        "    Opts.SizeOfStruct = sizeof(Opts);\n" +
        buildFlags +
        `    Status = PhOnlineJitCreateTableFromDeviceKeys${cudaWidth}Ex(\n` +
        `        Keys, Count, ${planArg}&Opts, &GpuTable);\n` +
        "    if (Status != 0) {\n" +
        "        return Status;\n" +
        "    }\n" +
        "    Snap.SizeOfStruct = sizeof(Snap);\n" +
        "    Status = PhOnlineJitGetCudaDeviceTable(GpuTable, &Snap);\n" +
        "    if (Status == 0) {\n" +
        `        if (${rowCheck}!PilotView::make(View, Snap)) {\n` +
        "            Status = PH_ONLINE_JIT_CUDA_E_INVARIANT;\n" +
        "        } else {\n" +
        "            Probe<<<128, 256>>>(\n" +
        `                View, ${rowArg}Probes, ProbeCount, Out);\n` +
        "            const auto Launch = cudaGetLastError();\n" +
        "            const auto Sync = cudaStreamSynchronize(nullptr);\n" +
        "            if (Launch != cudaSuccess || Sync != cudaSuccess) {\n" +
        "                Status = PH_ONLINE_JIT_CUDA_E_RUNTIME;\n" +
        "            }\n" +
        "        }\n" +
        "    }\n" +
        "    const auto Release = PhOnlineJitReleaseCudaTable(GpuTable, nullptr);\n" +
        "    return Status != 0 ? Status : Release;\n" +
        "}\n" +
        `// Recommended kernel staging for ${formatInt(key_count)} keys: ${stageMode}`;
    } else {
      cudaCpp =
        `#include <PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh>\n\n` +
        "PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Desc{};\n" +
        "Desc.SizeOfStruct = sizeof(Desc);\n" +
        `PhOnlineJitGetCudaTableDescriptor(Table, &Desc);\n` +
        `perfecthash::cuda::PLAN Plan{};\n` +
        `perfecthash::cuda::Prepare(Plan, Desc, ProbeCount, false);\n` +
        `perfecthash::cuda::Launch(\n` +
        `    Plan, d_table_data, d_probe_keys, d_out_indexes,\n` +
        `    ${checked ? "d_ordered_build_keys" : "nullptr"}, stream);`;
    }

    return {
      c_cli: cCli,
      python_cli: pythonCli,
      cmake,
      c_cpp: cCpp,
      python_api: pythonApi,
      cuda_cpp: cudaCpp,
    };
  }

  function recommend(input = {}) {
    const catalog = getCatalog();
    const questionsById = Object.fromEntries(catalog.questions.map((q) => [q.id, q]));
    const presetsById = Object.fromEntries(catalog.presets.map((p) => [p.id, p]));

    let selectedPreset = null;
    if (input.preset != null && input.preset !== "") {
      selectedPreset = presetsById[input.preset];
      if (!selectedPreset) {
        throw new Error(`Unknown preset '${input.preset}'.`);
      }
    }

    const provided = Object.assign({}, input.answers || {});
    for (const [k, v] of Object.entries(provided)) {
      if (!questionsById[k]) {
        throw new Error(`Unknown advisor question '${k}'.`);
      }
      if (!questionsById[k].choices.some((c) => c.value === v)) {
        throw new Error(`Invalid value '${v}' for '${k}'.`);
      }
    }

    const resolved = {};
    const answered = [];
    const unanswered = [];
    for (const qId of QUESTION_ORDER) {
      if (Object.prototype.hasOwnProperty.call(provided, qId)) {
        resolved[qId] = provided[qId];
        answered.push(qId);
      } else if (selectedPreset && selectedPreset.answers[qId]) {
        resolved[qId] = selectedPreset.answers[qId];
        answered.push(qId);
      } else {
        resolved[qId] = questionsById[qId].default;
        unanswered.push(qId);
      }
    }

    let effectiveCount;
    if (input.key_count != null) {
      const parsedCount = Number(input.key_count);
      if (
        !Number.isFinite(parsedCount) ||
        !Number.isInteger(parsedCount) ||
        parsedCount < 1 ||
        parsedCount > 4294967295
      ) {
        throw new Error("key_count must be an integer between 1 and 4,294,967,295");
      }
      effectiveCount = parsedCount;
      if (!Object.prototype.hasOwnProperty.call(provided, "key_count_band")) {
        resolved.key_count_band = bandForCount(effectiveCount);
        const uIdx = unanswered.indexOf("key_count_band");
        if (uIdx !== -1) {
          unanswered.splice(uIdx, 1);
          answered.length = 0;
          for (const qId of QUESTION_ORDER) {
            if (!unanswered.includes(qId)) answered.push(qId);
          }
        }
      }
    } else if (selectedPreset && !Object.prototype.hasOwnProperty.call(provided, "key_count_band")) {
      effectiveCount = selectedPreset.key_count;
    } else {
      const bandChoice = questionsById.key_count_band.choices.find(
        (c) => c.value === resolved.key_count_band
      );
      effectiveCount = (bandChoice && bandChoice.default_count) || 31016;
    }

    const {
      workload_fit,
      lifecycle,
      membership,
      key_domain,
      priority,
      platform,
      probe_pattern,
      host_language,
    } = resolved;

    const isCuda = platform === "cuda" || lifecycle === "gpu-device" || host_language === "cuda-cpp";
    const isString = key_domain === "byte-strings" || key_domain === "string-prefixes";
    const structuredKeys = CLUSTERED_OR_DOWNSIZED.has(key_domain);
    const needsZeroSafe = key_domain !== "u32-nonzero";
    const andOverflow = effectiveCount > MAXIMUM_AND_KEYS;
    const dictionaryExport = lifecycle === "persistent-mmap" && key_domain === "u64-dense";
    const offlineDense = lifecycle === "offline-codegen" && key_domain === "u64-dense";
    const requestedCheck = membership === "checked-exact" || isString;
    const checked = requestedCheck || dictionaryExport;

    const notes = [];
    const rationale = [];
    let docs = ["advisor/"];
    let examples = [];

    if (key_domain === "u128-wide" && membership === "guaranteed-member") {
      notes.push({
        severity: "info",
        code: "wide-projection-verify",
        message:
          "Unchecked 128-bit projections assume every queried key belongs to the build set; select Exact Membership whenever non-members or aliases can arrive.",
      });
    }

    if (isString && membership === "guaranteed-member") {
      notes.push({
        severity: "info",
        code: "string-always-exact",
        message:
          "PhString and PhPrefix store unpadded byte spans and always verify exact string/prefix membership (returning PH_STRING_MISS on misses).",
      });
    }

    let bipartite = false;
    let fastRange = false;
    let compactPilot = false;
    let bestCoverageType = null;
    let tuneOrder = null;
    const maskFunction = "And";
    const useCudaBuild = isCuda;
    let cmakeProfile = "online-rawdog-jit";
    let primaryHeader = "PerfectHash/PerfectHashOnlineJit.h";

    let ingestionId;
    if (isString) ingestionId = "string-span";
    else if (key_domain === "u128-wide") ingestionId = "downsize-128";
    else if (key_domain === "u64-dense") ingestionId = "native-u64";
    else if (key_domain === "u64-sparse") ingestionId = "downsize-64-32";
    else ingestionId = "native-u32";

    let algorithm;
    let layoutId;
    let solverId;
    let hashFunction;
    let hashNodeId;
    let runtimeId;
    let verificationId;

    if (isString) {
      algorithm = key_domain === "string-prefixes" ? "PhPrefix" : "PhString";
      layoutId = "string-layered";
      solverId = "cpu-graphimpl3";
      hashFunction = "MultiplyShiftR";
      hashNodeId = "MultiplyShiftR";
      runtimeId = platform === "x86_64" || platform === "arm64" ? "rawdog-jit" : "aot-compiled";
      verificationId = "checked-span";
      primaryHeader = "PerfectHash/PhString.h";
      cmakeProfile = "online-rawdog-jit";
      docs.push("user-guide/strings-and-prefixes/", "examples/");
      examples.push(
        key_domain === "string-prefixes"
          ? "examples/llm-tokenizer-perfecthash"
          : "examples/string-prefix-perfecthash"
      );
      rationale.push(
        `${algorithm} indexes arbitrary byte spans (including embedded NULs) without caller padding, returning zero-based build IDs or PH_STRING_MISS.`
      );
      if (key_domain === "string-prefixes") {
        rationale.push(
          "PhPrefixLongest pairs per-length perfect hash tables with a root bloom prefilter to prune dead prefix lengths on BPE/WordPiece token streams."
        );
      }
    } else if (lifecycle === "hardware-rtl") {
      algorithm = "Chm01";
      bipartite = needsZeroSafe;
      fastRange = false;
      layoutId = bipartite ? "chm-bipartite" : "chm-and";
      solverId = "cpu-graphimpl3";
      hashFunction = structuredKeys ? "XorShiftMultiplyRX" : "MultiplyShiftR";
      hashNodeId = hashFunction;
      runtimeId = "rtl-verilog";
      verificationId = checked ? "checked-keys" : "unchecked-index";
      cmakeProfile = "full";
      primaryHeader = "PerfectHash/CompiledPerfectHash.h";
      docs.push("user-guide/offline-codegen/", "examples/");
      examples.push("examples/hft-ticker-routing");
      rationale.push(
        hashFunction === "XorShiftMultiplyRX"
          ? "With fixed seeds, XorShiftMultiplyRX uses a wired right shift and XOR before one DSP multiplier per endpoint. The physical DSP block count depends on the target."
          : "Power-of-two And masking with MultiplyShiftR maps to 1 multiplier + wire bit-slices and dual-port BRAM reads in SystemVerilog for deterministic fixed-cycle latency."
      );
      if (key_domain === "u64-dense" || key_domain === "u128-wide") {
        notes.push({
          severity: "warning",
          code: "rtl-wide-key",
          message:
            "Pre-extract <=32 discriminative bits offline before synthesizing the CHM ROM, and compare the full wide key in a parallel pipeline register.",
        });
      }
    } else {
      let choosePilot =
        key_domain === "u64-dense" ||
        (lifecycle === "persistent-mmap" &&
          (key_domain === "u64-sparse" ||
            key_domain === "u64-dense" ||
            key_domain === "u128-wide" ||
            priority === "memory-footprint")) ||
        (isCuda &&
          (key_domain === "u64-dense" ||
            key_domain === "u128-wide" ||
            priority === "memory-footprint" ||
            (checked && lifecycle === "gpu-device"))) ||
        (lifecycle === "online-jit" &&
          (priority === "memory-footprint" ||
            (effectiveCount >= 1000000 && priority === "batch-throughput")));

      if (choosePilot && lifecycle === "offline-codegen") {
        if (key_domain === "u64-dense" && (isCuda || host_language === "rust")) {
          notes.push({
            severity: "warning",
            code: "offline-u64-dense-c-only",
            message:
              "Native 64-bit offline generation supports CPU C with Chm01. For Rust or CUDA, the fallback shown here uses online CompactPilot.",
          });
        } else {
          choosePilot = false;
        }
      }

      if (choosePilot) {
        compactPilot = true;
        algorithm = "CompactPilot";
        layoutId = "compact-pilot";
        if (key_domain === "u64-sparse" || key_domain === "u64-dense") {
          ingestionId = "native-u64";
        }
        hashFunction = "MultiplyShiftR";
        hashNodeId = "pilot-mixer";
        if (isCuda && lifecycle === "gpu-device") {
          solverId = "gpu-device-pilot";
          runtimeId = "cuda-runtime";
          primaryHeader = "PerfectHash/PerfectHashCudaDeviceView.cuh";
          cmakeProfile = "full";
          docs.push("user-guide/cuda-gpu/", "user-guide/checked-lookups/");
          examples.push(
            "examples/cpp-cuda-device-view-join-remap",
            "examples/llm-inference-kernels"
          );
          rationale.push(
            "PhOnlineJitCreateTableFromDeviceKeys*Ex constructs a CompactPilot MPHF directly from device columns using CUB and cudaMallocAsync with zero PCIe key or table transfers."
          );
        } else if (lifecycle === "persistent-mmap") {
          solverId = "cpu-pilot";
          runtimeId = "mmap-view";
          primaryHeader = dictionaryExport
            ? "examples/persistent-columnar-and-elf/files.hpp"
            : "PerfectHash/PerfectHashCudaDeviceView.cuh";
          cmakeProfile = "online-rawdog-jit";
          docs.push("examples/", "user-guide/checked-lookups/");
          examples.push("examples/persistent-columnar-and-elf");
          rationale.push(
            "Writing the immutable CompactPilot descriptor + Remap/Pilots + OrderedKeys image lets readers mmap and probe immediately with zero startup build or JIT."
          );
        } else if (isCuda) {
          solverId = "cpu-pilot";
          runtimeId = priority === "scalar-latency" ? "cuda-nvrtc" : "cuda-runtime";
          primaryHeader = "PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh";
          cmakeProfile = "full";
          docs.push("user-guide/cuda-gpu/", "user-guide/algorithms/");
          examples.push("examples/cpp-console-online-cuda-nvrtc");
          rationale.push(
            "CompactPilot packs the MPHF to ~2.68 bits/key so Pilots (or the entire table) fit in GPU shared memory or L2 cache."
          );
        } else {
          solverId = "cpu-pilot";
          runtimeId = platform === "x86_64" || platform === "arm64" ? "rawdog-jit" : "aot-compiled";
          primaryHeader = "PerfectHash/PerfectHashOnlineJit.h";
          cmakeProfile = "online-rawdog-jit";
          docs.push("user-guide/online-jit/", "user-guide/algorithms/");
          examples.push(
            effectiveCount >= 1000000
              ? "examples/hpc-sparse-and-kmer"
              : "examples/hft-ticker-routing"
          );
          rationale.push(
            "CompactPilot produces a minimal [0, N) perfect hash at ~2.68 bits/key and handles full-width 64-bit keys natively without downsizing limits."
          );
          if (effectiveCount >= 250000 || probe_pattern === "vector-batch") {
            rationale.push(
              "Enable CompileFlags.DeepPrefetchBatch on x64/ARM64 to pipeline a 32-key RawDog lookahead ring across DRAM-bound batches."
            );
          }
        }
        verificationId =
          checked && !dictionaryExport && (probe_pattern === "vector-batch" || effectiveCount >= 250000)
            ? "checked-tag-rows"
            : checked
            ? "checked-keys"
            : "unchecked-index";
      } else {
        const useGpuSolver =
          isCuda &&
          (priority === "fast-build" || priority === "cache-locality" || effectiveCount >= 250000);
        algorithm = useGpuSolver ? "Chm02" : "Chm01";
        solverId = useGpuSolver ? "gpu-chm02" : "cpu-graphimpl3";

        const wantsFastrange =
          andOverflow ||
          priority === "memory-footprint" ||
          (effectiveCount > 16384 && host_language !== "rust") ||
          useGpuSolver;

        if (wantsFastrange) {
          fastRange = true;
          bipartite = true;
          layoutId = "chm-fastrange";
          rationale.push(
            "--UseFastRange uses about 2.10N vertices without rounding to a power of two. FastRange uses 16-bit entries through 65,536 keys."
          );
        } else if (needsZeroSafe) {
          bipartite = true;
          layoutId = "chm-bipartite";
          rationale.push(
            "--UseBipartiteGraph splits vertices into disjoint halves, eliminating self-loops and supporting literal key 0 across multiplicative hashes."
          );
        } else {
          layoutId = "chm-and";
          rationale.push(
            "Power-of-two And masking keeps vertex extraction to a single shift/mask for minimum ALU latency."
          );
        }

        if (key_domain === "u64-dense") {
          hashFunction = fastRange ? "MultiplyShiftR" : "MultiplyShiftRX";
          rationale.push(
            "Chm01 generates native 64-bit C with MultiplyShiftR or MultiplyShiftRX. The standalone _Unity.c file provides Index for known keys and Lookup for exact membership."
          );
        } else if (structuredKeys || (fastRange && effectiveCount >= 16384)) {
          hashFunction = "XorShiftMultiplyRX";
          rationale.push(
            "XorShiftMultiplyRX folds high bits into low bits with x ^ (x >> r) before multiplication. " +
              (structuredKeys
                ? "This can disrupt equal-sum 4-cycles on clustered offsets or downsized keys at a fixed table size."
                : "For larger FastRange tables this extra mixing reduces sensitivity to regular spacing in the keys.")
          );
        } else if (fastRange) {
          hashFunction = "MultiplyShiftR";
          rationale.push(
            "MultiplyShiftR rotates the 32-bit product before FastRange reduces it to a bank index."
          );
        } else if (effectiveCount <= 16384 && priority === "scalar-latency") {
          hashFunction = "MultiplyShiftRX";
          rationale.push(
            "MultiplyShiftRX collapses the final vertex mask into the right shift (~6 cycles / 8 uops on x64, full NEON vectorization on ARM64)."
          );
        } else {
          hashFunction = "MultiplyShiftR";
          rationale.push(
            "MultiplyShiftR is the fastest general-purpose 3-seed hash across scalar, SIMD GraphImpl=3 solving, and RawDog JIT."
          );
        }
        hashNodeId = hashFunction;

        if (lifecycle === "offline-codegen") {
          runtimeId = "aot-compiled";
          cmakeProfile = "full";
          primaryHeader = offlineDense
            ? nativeCFiles(hashFunction).source
            : "PerfectHash/CompiledPerfectHash.h";
          docs.push("user-guide/offline-codegen/");
          examples.push(
            key_domain === "u128-wide"
              ? "examples/networking-ipv6-xdp"
              : "examples/cmake-fetchcontent-consumer"
          );
        } else if (lifecycle === "persistent-mmap") {
          runtimeId = "mmap-view";
          cmakeProfile = "full";
          primaryHeader = "PerfectHash/PerfectHash.h";
          docs.push("user-guide/offline-codegen/", "examples/");
          examples.push("examples/persistent-columnar-and-elf");
        } else if (isCuda) {
          runtimeId = priority === "scalar-latency" ? "cuda-nvrtc" : "cuda-runtime";
          cmakeProfile = "full";
          primaryHeader = "PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh";
          docs.push("user-guide/cuda-gpu/");
          examples.push("examples/cpp-console-online-cuda-nvrtc");
        } else if (platform === "portable") {
          runtimeId = "aot-compiled";
          cmakeProfile = "full";
          primaryHeader = "PerfectHash/PerfectHashOnlineJit.h";
          notes.push({
            severity: "info",
            code: "portable-no-jit",
            message:
              "When executable JIT memory is unavailable, skip compilation and query the table directly with the portable C lookup routines.",
          });
          docs.push("user-guide/online-jit/");
          examples.push("examples/cpp-console-online-jit");
        } else {
          runtimeId = "rawdog-jit";
          cmakeProfile = "online-rawdog-jit";
          primaryHeader =
            ingestionId === "native-u32" && !checked && !useGpuSolver
              ? "PerfectHash/PerfectHashOnlineRawdog.h"
              : "PerfectHash/PerfectHashOnlineJit.h";
          docs.push("user-guide/online-jit/");
          examples.push(
            probe_pattern === "vector-batch"
              ? "examples/sqlite-online-jit"
              : "examples/cpp-console-online-rawdog-jit"
          );
        }

        verificationId =
          checked && probe_pattern === "vector-batch" && key_domain !== "u64-dense"
            ? "checked-tag-rows"
            : checked
            ? "checked-keys"
            : "unchecked-index";
      }
    }

    if (algorithm === "Chm01" || algorithm === "Chm02") {
      const limit = fastRange ? MAXIMUM_CHM_KEYS : MAXIMUM_AND_KEYS;
      if (effectiveCount > limit) {
        const layout = fastRange ? "FastRange" : "power-of-two";
        throw new ChmKeyLimitError(
          `CHM with ${layout} sizing accepts at most ${formatInt(limit)} keys per table. ` +
            "Split the input into smaller tables."
        );
      }

      if (priority === "cache-locality") {
        if (effectiveCount < 512) {
          notes.push({
            severity: "info",
            code: "findbest-min-keys",
            message:
              "Tables with <512 keys fit in a handful of L1 lines; --FindBestGraph is skipped below --MinNumberOfKeysForFindBestGraph=512 unless overridden.",
          });
        } else {
          if (isCuda || algorithm === "Chm02") {
            bestCoverageType = "HighestGpuSectorScore";
            rationale.push(
              "--FindBestGraph with HighestGpuSectorScore packs assignments into 32-byte GPU memory sectors. For a profiled hot set, use --KeysSubset with LowestGpuSectorsThenCacheLines to break sector ties by line count."
            );
          } else if (probe_pattern === "sequential-window") {
            bestCoverageType = "LowestWindowedEndpointCacheLines";
            rationale.push(
              "LowestWindowedEndpointCacheLines minimizes distinct 64B cache lines touched across sliding 256-key windows."
            );
          } else if (!bipartite && probe_pattern === "single-random") {
            bestCoverageType = "HighestNumberOfKeysWithVerticesMappingToSameCacheLine";
            rationale.push(
              "Same-cache-line coalescing maximizes keys whose two CHM vertex loads hit the same 64B cache line on non-bipartite And tables."
            );
          } else if (probe_pattern === "single-random") {
            bestCoverageType = "HighestEndpointReadConcentration";
            rationale.push(
              "HighestEndpointReadConcentration maximizes the sum of squared read counts per cache line. It counts both endpoint loads, including reads of zero-valued roots, even when the banks occupy disjoint lines."
            );
          } else {
            bestCoverageType = "HighestHardwareLocalityScore";
            rationale.push(
              "HighestHardwareLocalityScore balances endpoint line reuse with an L2 set-access chi-squared penalty to prevent set pile-ups."
            );
          }
          if (
            algorithm === "Chm01" &&
            (lifecycle === "offline-codegen" || lifecycle === "persistent-mmap") &&
            effectiveCount >= 65536 &&
            !offlineDense
          ) {
            if (probe_pattern === "sequential-window") tuneOrder = "Sorted";
            else if (probe_pattern === "single-random") tuneOrder = "Random";
            else tuneOrder = "Auto";
            rationale.push(
              "--TuneBestGraph tracks windowed cache lines (W256), EndpointReadConcentration and windowed pages (P256) in one pre-Assign pass, then runs an AB/BA lookup tournament among distinct finalists on the target CPU."
            );
          }
          if (lifecycle === "hardware-rtl") {
            rationale.push("This objective scores software lookups only. It does not predict FPGA block RAM timing.");
          }
          docs.push("user-guide/cache-locality/");
        }
      }

      if (
        fastRange &&
        effectiveCount >= 262144 &&
        (priority === "cache-locality" || priority === "batch-throughput")
      ) {
        // Auto selects L3 (0.44N + 2.50N) at large counts. Reserve
        // two lines for alignment and a page for skew, in uint32 entries.
        const caution = 2.94 * effectiveCount + 2 * 16 + 1024 > 0xffffffff
          ? "Keep symmetric FastRange. At this size Auto can exceed the uint32 vertex limit after alignment and skew. "
          : "";
        notes.push({
          severity: "info",
          code: "fastrange-asymmetry-preset",
          message: caution +
            "--FastRangeAsymmetryPreset=Auto (PhOnlineJitSetFastRangeOptions online) shrinks Bank 1 toward L2/L3 cache size with +33 cache-line skew and cold-leg-first loads. On 4 KiB pages, Auto initially caps Bank 2 at 8 MiB if a symmetric bank would fit.",
        });
      }
    }

    if (
      lifecycle === "offline-codegen" &&
      algorithm === "Chm02" &&
      key_domain === "u32-clustered" &&
      !andOverflow
    ) {
      notes.push({
        severity: "info",
        code: "fixed-seed1-contraction",
        message:
          "For fewer lookup instructions on nonzero keys, try a separate first-winner Chm02 MultiplyShiftRX And build with --UseFixedSeed1Contraction (--use-fixed-seed1-contraction in ph create). Omit FastRange, bipartite and best-graph options. Four Blackwell GPUs tested about 25M graphs/s on a clustered address set.",
      });
    }

    const nativeWide = key_domain === "u128-wide" && lifecycle === "online-jit" && !isCuda;
    if (nativeWide) {
      rationale.push("The native table keeps 16 bytes per key even for unchecked lookups.");
    }
    if (!isCuda && lifecycle !== "hardware-rtl") {
      if (key_domain === "u128-wide" && compactPilot) {
        notes.push({
          severity: "info",
          code: "pilot-aes",
          message:
            "For CPU-only online tables, benchmark CreateFlags.PilotAes (pilot_aes=True). 128-bit D32 lookups ran about 1.2x to 2.8x faster on x86 AES-NI/VAES and Arm64 FEAT_AES. Keep the default mapping for export.",
        });
        notes.push({
          severity: "info",
          code: "pilot-first-projection",
          message:
            "Without AES, try CreateFlags.PilotTryLow64 (pilot_try_low64=True) or CreateFlags.PilotTryFold (pilot_try_fold=True), never both. A collision triggers the normal projection planner. Trying the low word first built one million unsorted UUIDv4 keys 1.8x faster.",
        });
      }
      if (isString) {
        notes.push({
          severity: "info",
          code: "string-aes",
          message:
            "For symbols, URLs or paths of at least 16 bytes, declare PH_STRING_CREATE_FLAGS Flags = {0}, set Flags.Aes = 1 and call PhStringCreateEx(Keys, Count, &Flags). Hardware AES projects 16-byte slices. Miss-heavy symbol batches ran about 2.0x to 2.9x faster. Benchmark prefix scans separately.",
        });
      }
      if (effectiveCount >= 262144) {
        notes.push({
          severity: "info",
          code: "x3d-affinity",
          message:
            "On AMD X3D chips with asymmetric 3D V-Cache, pass the working set in bytes to query_recommended_cpu_affinity or PhOnlineJitQueryRecommendedCpuAffinityForSize for a CCD recommendation. The query never pins workers.",
        });
        if (algorithm === "Chm01" && key_domain.startsWith("u32-")) {
          notes.push({
            severity: "info",
            code: "chm-stream64",
            message:
              "For known members on Xeon or Cortex-X925, benchmark PhOnlineJitIndex32BatchStreaming (table.index_batch_streaming in Python). Stream64 prefetches Bank 2 at a 64-key lead and requires asymmetric FastRange with unequal banks.",
          });
        }
      }
    }

    if (host_language === "python") docs.push("user-guide/python-guide/");
    if (checked && !docs.includes("user-guide/checked-lookups/")) docs.push("user-guide/checked-lookups/");
    if (
      (key_domain === "u64-sparse" || key_domain === "u64-dense" || key_domain === "u128-wide") &&
      !docs.includes("user-guide/key-widths/")
    ) {
      docs.push("user-guide/key-widths/");
    }
    if (selectedPreset) {
      if (!docs.includes(selectedPreset.doc_path)) docs.unshift(selectedPreset.doc_path);
      if (!examples.includes(selectedPreset.example_path)) {
        examples.unshift(selectedPreset.example_path);
      }
    }

    const exitRamps = catalog.exit_ramps || {};
    const cautionRules = catalog.caution_rules || {};
    let fitVerdict = "recommended";
    const betterAlternatives = [];
    if (workload_fit !== "static-reused" && exitRamps[workload_fit]) {
      const ramp = exitRamps[workload_fit];
      fitVerdict = "prefer-alternative";
      betterAlternatives.push({
        name: ramp.alternative_name,
        when_to_prefer: ramp.when_to_prefer,
        reason: ramp.reason,
      });
      notes.unshift({
        severity: "warning",
        code: `exit-ramp-${workload_fit}`,
        message: `${ramp.headline_prefix}: ${ramp.reason} Recommended alternative: ${ramp.alternative_name}.`,
      });
      docs.unshift("user-guide/when-to-use/");
    } else {
      if (isCuda && lifecycle !== "persistent-mmap" && cautionRules["gpu-amortization"]) {
        betterAlternatives.push(Object.assign({}, cautionRules["gpu-amortization"]));
      }
      if (
        !isCuda &&
        checked &&
        probe_pattern === "single-random" &&
        lifecycle === "online-jit" &&
        !isString &&
        cautionRules["cpu-miss-dependent"]
      ) {
        betterAlternatives.push(Object.assign({}, cautionRules["cpu-miss-dependent"]));
      }
      if (
        key_domain === "u64-dense" &&
        effectiveCount >= 10000000 &&
        cautionRules["genomics-spss"]
      ) {
        betterAlternatives.push(Object.assign({}, cautionRules["genomics-spss"]));
      }
      if (betterAlternatives.length > 0) {
        fitVerdict = "caution";
        docs.push("user-guide/when-to-use/");
      }
    }

    docs = dedupe(docs);
    examples = dedupe(examples);

    const pythonTable = usesPythonTable(resolved, compactPilot);
    if ((pythonTable || nativeWide) && checked) verificationId = "checked-keys";

    const footprints = computeFootprints(
      effectiveCount,
      key_domain,
      requestedCheck || nativeWide,
      layoutId,
      isCuda,
      pythonTable,
      lifecycle === "offline-codegen" && !isCuda && host_language !== "rust",
      dictionaryExport,
      andOverflow
    );
    const selectedFp = footprints.find((f) => f.selected) || footprints[0];

    const snippets = buildSnippets({
      algorithm,
      nativeWide,
      hash_function: hashFunction,
      mask_function: maskFunction,
      bipartite,
      fast_range: fastRange,
      compact_pilot: compactPilot,
      dictionaryExport,
      offlineDense,
      checked,
      best_coverage_type: bestCoverageType,
      tuneOrder,
      key_domain,
      key_count: effectiveCount,
      lifecycle,
      platform,
      probe_pattern,
      cmake_profile: cmakeProfile,
      use_cuda: useCudaBuild,
      selected_fp: selectedFp,
    });

    const activePipeline = {
      ingestion: ingestionId,
      solver: solverId,
      layout: layoutId,
      hash: hashNodeId,
      runtime: runtimeId,
      verification: verificationId,
    };

    const modeBadge =
      algorithm === "CompactPilot" || algorithm === "PhString" || algorithm === "PhPrefix"
        ? algorithm
        : fastRange
        ? `${algorithm} + FastRange + ${hashFunction}`
        : bipartite
        ? `${algorithm} + Bipartite + ${hashFunction}`
        : `${algorithm} + ${hashFunction} + ${maskFunction}`;
    const checkLabel = checked ? "Exact Membership" : "Pure Unchecked Index";
    const baseHeadline = `${modeBadge} (${checkLabel})`;
    const baseSummary =
      `Recommended for ${formatInt(effectiveCount)} keys (${key_domain}): ` +
      `${selectedFp.index_bits_per_key.toFixed(2)} index bits/key ` +
      `(${formatBytes(selectedFp.total_bytes)} total incl. verification, ${selectedFp.cache_tier}).`;

    let headline = baseHeadline;
    let summary = baseSummary;
    if (dictionaryExport) {
      summary =
        `For ${formatInt(effectiveCount)} keys the MPHF uses ` +
        `${selectedFp.index_bits_per_key.toFixed(2)} bits/key. The mapped dictionary ` +
        `uses ${formatBytes(selectedFp.total_bytes)} including keys, row IDs, header and padding ` +
        `(${selectedFp.cache_tier}).`;
      rationale.push(
        "The dictionary always checks membership. Each slot stores an 8-byte key and a 4-byte row ID, even for guaranteed members."
      );
    }
    if (fitVerdict === "prefer-alternative" && exitRamps[workload_fit]) {
      const ramp = exitRamps[workload_fit];
      headline = `${ramp.headline_prefix} (Fallback: ${baseHeadline})`;
      summary =
        `SOTA Exit-Ramp: prefer ${ramp.alternative_name}. ` +
        `If your keys can be frozen/persisted instead, fallback PerfectHash sizing for ` +
        `${formatInt(effectiveCount)} keys (${key_domain}) is ` +
        `${selectedFp.index_bits_per_key.toFixed(2)} index bits/key ` +
        `(${formatBytes(selectedFp.total_bytes)} total, ${selectedFp.cache_tier}).`;
    }

    return {
      schema_version: catalog.schema_version,
      preset_id: selectedPreset ? selectedPreset.id : null,
      fit_verdict: fitVerdict,
      better_alternatives: betterAlternatives,
      headline,
      summary,
      answers: resolved,
      answered_questions: answered,
      next_questions: unanswered,
      key_count: effectiveCount,
      algorithm,
      layout: layoutId,
      hash_function: hashFunction,
      mask_function: maskFunction,
      bipartite,
      fast_range: fastRange,
      compact_pilot: compactPilot,
      checked_membership: checked,
      find_best_graph: bestCoverageType !== null,
      best_coverage_type: bestCoverageType,
      tune_best_graph: tuneOrder !== null,
      tune_best_graph_order: tuneOrder,
      cmake_build_profile: cmakeProfile,
      use_cuda: useCudaBuild,
      primary_header: primaryHeader,
      active_pipeline: activePipeline,
      rationale,
      notes,
      footprints,
      selected_footprint: selectedFp,
      relevant_docs: docs,
      relevant_examples: examples,
      snippets,
    };
  }

  // Browser DOM mount logic
  let mountedController = null;

  function svgEl(tag, attrs = {}, text) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function logSliderToCount(val) {
    const minLog = Math.log10(128);
    const maxLog = Math.log10(50000000);
    const logVal = minLog + (Number(val) / 1000) * (maxLog - minLog);
    return Math.max(1, Math.round(Math.pow(10, logVal)));
  }

  function countToLogSlider(count) {
    const minLog = Math.log10(128);
    const maxLog = Math.log10(50000000);
    const clamped = Math.min(50000000, Math.max(128, count));
    return Math.round(((Math.log10(clamped) - minLog) / (maxLog - minLog)) * 1000);
  }

  function mountHost(host) {
    const catalog = getCatalog();
    const questions = catalog.questions;
    const questionsById = Object.fromEntries(questions.map((q) => [q.id, q]));

    const defaultKeyCount = 31016;
    const state = {};

    function isSnippetTab(id) {
      return tabsMeta.some((tab) => tab.id === id);
    }

    function readUrl() {
      const params = new URL(window.location.href).searchParams;
      const preset = catalog.presets.find((item) => item.id === params.get("preset"));
      state.preset = preset?.id || null;
      state.key_count = preset?.key_count ?? defaultKeyCount;
      state.answers = {};
      for (const q of questions) {
        const v = params.get(q.id);
        state.answers[q.id] = q.choices.some((c) => c.value === v)
          ? v
          : preset?.answers[q.id] ?? q.default;
      }
      const keys = Number(params.get("keys"));
      if (Number.isFinite(keys) && keys >= 1 && keys <= 4294967295) {
        state.key_count = Math.floor(keys);
        if (!params.get("key_count_band")) {
          state.answers.key_count_band = bandForCount(state.key_count);
        }
      }
      const mode = params.get("mode");
      state.mode = ["wizard", "presets", "matrix"].includes(mode) ? mode : "wizard";
      const step = Number(params.get("step"));
      state.step = Number.isInteger(step) && step >= 0 && step < questions.length ? step : 0;
      state.tab = params.getAll("tab").find(isSnippetTab) || tabsMeta[0].id;
      const nodeId = params.get("node");
      const stage = catalog.pipeline_stages.find((s) => s.nodes.some((n) => n.id === nodeId));
      state.inspectedNode = stage ? { stageId: stage.id, nodeId } : null;
      renderControls();
      renderRecommendation();
    }

    function writeUrl() {
      const url = new URL(window.location.href);
      const params = url.searchParams;
      const preset = catalog.presets.find((item) => item.id === state.preset);
      if (preset) params.set("preset", preset.id);
      else params.delete("preset");
      const customCount = state.key_count !== (preset?.key_count ?? defaultKeyCount);
      if (customCount) params.set("keys", String(state.key_count));
      else params.delete("keys");
      for (const q of questions) {
        const implied = q.id === "key_count_band" && customCount
          ? bandForCount(state.key_count)
          : preset?.answers[q.id] ?? q.default;
        if (state.answers[q.id] === implied) params.delete(q.id);
        else params.set(q.id, state.answers[q.id]);
      }
      params.set("mode", state.mode);
      if (state.step) params.set("step", String(state.step));
      else params.delete("step");
      if (state.inspectedNode) params.set("node", state.inspectedNode.nodeId);
      else params.delete("node");
      // Quarto groups also use tab=<group>:<slug>. Keep those entries intact.
      const otherTabs = params.getAll("tab").filter((id) => !isSnippetTab(id));
      params.delete("tab");
      for (const id of otherTabs) params.append("tab", id);
      if (state.tab !== tabsMeta[0].id) params.append("tab", state.tab);
      if (url.href === window.location.href) return;
      try {
        window.history.replaceState(window.history.state, "", url);
      } catch {
        // Ignore file:// restrictions
      }
    }

    host.classList.add("ph-advisor-host", "ph-advisor-js-active");
    host.innerHTML = `
      <div class="ph-advisor-topbar">
        <div>
          <p class="ph-advisor-eyebrow">Interactive Decision Tree &amp; Agent Configuration Engine</p>
          <h2 class="ph-advisor-title">PerfectHash Configuration Advisor</h2>
        </div>
        <div class="ph-advisor-modes" role="group" aria-label="Advisor interaction mode">
          <button type="button" data-mode="wizard">Guided Decision Tree</button>
          <button type="button" data-mode="presets">Workload Presets (12)</button>
          <button type="button" data-mode="matrix">All Controls Matrix</button>
        </div>
      </div>
      <div data-controls-area></div>
      <div class="ph-advisor-cardinality" role="group" aria-label="Distinct key count">
        <strong>Distinct Keys:</strong>
        <input type="range" min="0" max="1000" step="1" data-key-slider aria-label="Distinct key count logarithmic slider" />
        <input type="number" min="1" max="4294967295" step="1" data-key-input aria-label="Exact distinct key count" />
        <div class="ph-advisor-quick-counts" data-quick-counts></div>
      </div>
      <div class="ph-advisor-fit-alert" data-fit-alert hidden role="region" aria-label="SOTA alternative and crossover assessment"></div>
      <div class="ph-advisor-result-banner" data-result-banner role="region" aria-live="polite" aria-label="Recommended configuration">
        <div class="ph-advisor-result-top">
          <div>
            <p class="ph-advisor-eyebrow" data-rec-eyebrow>Recommended Configuration</p>
            <h3 class="ph-advisor-result-headline" data-rec-headline></h3>
            <p class="ph-advisor-result-summary" data-rec-summary></p>
          </div>
          <div class="ph-advisor-code-actions">
            <button type="button" data-action="copy-url">Copy Share URL</button>
            <button type="button" data-action="copy-advise-cmd">Copy ph advise CLI</button>
            <button type="button" data-action="reset">Reset</button>
          </div>
        </div>
        <div class="ph-advisor-badges" data-rec-badges></div>
      </div>
      <div class="ph-advisor-pipeline-wrap">
        <div class="ph-advisor-pipeline-head">
          <h4>Active 6-Stage Execution Pipeline</h4>
          <span style="font-size:0.78rem;color:var(--pha-muted)">Select any stage node to inspect or pivot</span>
        </div>
        <div class="ph-advisor-pipeline-scroll">
          <svg class="ph-advisor-svg" role="group" aria-label="6-stage PerfectHash pipeline architecture diagram"></svg>
        </div>
        <div class="ph-advisor-inspector" data-inspector></div>
      </div>
      <div class="ph-advisor-details-grid">
        <div class="ph-advisor-card">
          <h4>Why This Configuration &amp; Guardrails</h4>
          <ul class="ph-advisor-rationale-list" data-rationale></ul>
          <div class="ph-advisor-notes" data-notes></div>
          <div class="ph-advisor-links-row" data-links></div>
        </div>
        <div class="ph-advisor-card">
          <h4>Memory Footprint &amp; Cache Residency</h4>
          <div data-footprints></div>
          <p style="margin:0.65rem 0 0;font-size:0.75rem;color:var(--pha-muted)">
            Green/blue bar = PerfectHash index table; amber bar = slot-ordered key verification column (when exact membership is enabled).
          </p>
        </div>
      </div>
      <div class="ph-advisor-outputs">
        <div class="ph-advisor-tabs-bar">
          <div class="ph-advisor-tabs" role="tablist" aria-label="Generated code and commands"></div>
          <div class="ph-advisor-code-actions">
            <button type="button" class="ph-advisor-btn-primary" data-action="copy-code">Copy Snippet</button>
          </div>
        </div>
        <pre class="ph-advisor-pre"><code data-code-view></code></pre>
      </div>
      <script type="application/json" id="ph-advisor-output"></script>
    `;

    const q = (sel) => host.querySelector(sel);
    const quickCounts = [
      { label: "256", count: 256 },
      { label: "4,096", count: 4096 },
      { label: "16,384", count: 16384 },
      { label: "31,016", count: 31016 },
      { label: "65,537 (2^16+1 cliff)", count: 65537 },
      { label: "500K", count: 500000 },
      { label: "2M", count: 2000000 },
      { label: "10M", count: 10000000 },
    ];
    q("[data-quick-counts]").replaceChildren(
      ...quickCounts.map((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.dataset.quickCount = String(item.count);
        btn.textContent = item.label;
        return btn;
      })
    );

    const tabsMeta = [
      { id: "python_cli", label: "Python CLI (ph)" },
      { id: "c_cli", label: "Native C CLI" },
      { id: "c_cpp", label: "C / C++17 SDK" },
      { id: "python_api", label: "Python API" },
      { id: "cuda_cpp", label: "CUDA C++17" },
      { id: "cmake", label: "CMake" },
      { id: "agent_json", label: "Agent JSON" },
    ];

    let latestRec = null;

    function buildAdviseCliString() {
      const parts = ["ph advise"];
      if (state.preset) parts.push(`--preset ${state.preset}`);
      for (const id of QUESTION_ORDER) {
        const flag = `--${id.replace(/_/g, "-")}`;
        parts.push(`${flag} ${state.answers[id]}`);
      }
      parts.push(`--key-count ${state.key_count}`, "--format json");
      return parts.join(" ");
    }

    function renderControls() {
      const area = q("[data-controls-area]");
      area.replaceChildren();

      for (const btn of host.querySelectorAll("[data-mode]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.mode === state.mode));
      }

      if (state.mode === "wizard") {
        const stepper = document.createElement("div");
        stepper.className = "ph-advisor-stepper";
        questions.forEach((question, idx) => {
          const pill = document.createElement("button");
          pill.type = "button";
          pill.className = "ph-advisor-step-pill";
          pill.dataset.stepIndex = String(idx);
          if (idx === state.step) pill.setAttribute("aria-current", "step");
          const chosen = question.choices.find((c) => c.value === state.answers[question.id]);
          const num = document.createElement("span");
          num.className = "ph-advisor-step-num";
          num.textContent = `${idx + 1}. ${question.title}`;
          const val = document.createElement("span");
          val.className = "ph-advisor-step-val";
          val.textContent = chosen ? chosen.label : state.answers[question.id];
          pill.append(num, val);
          stepper.append(pill);
        });

        const activeQ = questions[state.step];
        const box = document.createElement("div");
        box.className = "ph-advisor-question-box";
        box.dataset.advisorQuestion = activeQ.id;

        const header = document.createElement("div");
        header.className = "ph-advisor-question-header";
        const h3 = document.createElement("h3");
        h3.textContent = `Step ${state.step + 1} of ${questions.length}: ${activeQ.title}`;
        const stepTag = document.createElement("span");
        stepTag.className = "ph-advisor-tag";
        stepTag.textContent = `--${activeQ.id.replace(/_/g, "-")}`;
        header.append(h3, stepTag);

        const prompt = document.createElement("p");
        prompt.className = "ph-advisor-question-prompt";
        prompt.textContent = activeQ.prompt;

        const choicesGrid = document.createElement("div");
        choicesGrid.className = "ph-advisor-choices";
        for (const choice of activeQ.choices) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "ph-advisor-choice";
          btn.dataset.advisorQuestion = activeQ.id;
          btn.dataset.advisorOption = choice.value;
          btn.setAttribute("aria-pressed", String(state.answers[activeQ.id] === choice.value));

          const top = document.createElement("div");
          top.className = "ph-advisor-choice-top";
          const strong = document.createElement("strong");
          strong.textContent = choice.label;
          const tag = document.createElement("span");
          tag.className = "ph-advisor-tag";
          tag.textContent = choice.tag;
          top.append(strong, tag);

          const desc = document.createElement("span");
          desc.className = "ph-advisor-choice-desc";
          desc.textContent = choice.summary;
          btn.append(top, desc);
          choicesGrid.append(btn);
        }

        const navRow = document.createElement("div");
        navRow.className = "ph-advisor-nav-row";
        const prevBtn = document.createElement("button");
        prevBtn.type = "button";
        prevBtn.dataset.action = "prev-step";
        prevBtn.disabled = state.step === 0;
        prevBtn.textContent = "Previous Question";

        const presetHint = document.createElement("button");
        presetHint.type = "button";
        presetHint.dataset.action = "show-presets";
        presetHint.textContent = "Or pick a Workload Preset";

        const nextBtn = document.createElement("button");
        nextBtn.type = "button";
        nextBtn.className = "ph-advisor-btn-primary";
        nextBtn.dataset.action = "next-step";
        nextBtn.textContent =
          state.step < questions.length - 1
            ? `Next: ${questions[state.step + 1].title}`
            : "View All Controls Matrix";

        navRow.append(prevBtn, presetHint, nextBtn);
        box.append(header, prompt, choicesGrid, navRow);
        area.append(stepper, box);
      } else if (state.mode === "presets") {
        const grid = document.createElement("div");
        grid.className = "ph-advisor-presets-grid";
        for (const preset of catalog.presets) {
          const card = document.createElement("button");
          card.type = "button";
          card.className = "ph-advisor-preset-card";
          card.dataset.presetId = preset.id;
          card.setAttribute("aria-pressed", String(state.preset === preset.id));

          const cat = document.createElement("span");
          cat.className = "ph-advisor-preset-cat";
          cat.textContent = `${preset.category} · ${formatInt(preset.key_count)} keys`;
          const title = document.createElement("strong");
          title.textContent = preset.title;
          const desc = document.createElement("span");
          desc.className = "ph-advisor-choice-desc";
          desc.textContent = preset.summary;

          card.append(cat, title, desc);
          grid.append(card);
        }
        area.append(grid);
      } else {
        const grid = document.createElement("div");
        grid.className = "ph-advisor-matrix-grid";
        for (const question of questions) {
          const label = document.createElement("label");
          label.className = "ph-advisor-matrix-field";
          label.textContent = `${question.step}. ${question.title}`;
          const sel = document.createElement("select");
          sel.dataset.matrixQuestion = question.id;
          for (const choice of question.choices) {
            const opt = new Option(`${choice.label} (${choice.tag})`, choice.value);
            sel.append(opt);
          }
          sel.value = state.answers[question.id];
          label.append(sel);
          grid.append(label);
        }
        area.append(grid);
      }
    }

    function renderPipelineSvg(rec) {
      const svg = q("svg.ph-advisor-svg");
      svg.replaceChildren();
      const nativeWide = rec.answers.key_domain === "u128-wide" &&
        rec.answers.lifecycle === "online-jit" && !rec.use_cuda;
      const stages = nativeWide ? catalog.pipeline_stages.map((stage) => ({
        ...stage,
        nodes: stage.nodes.map((node) => {
          if (node.id === "downsize-128" && rec.compact_pilot && rec.answers.platform !== "portable") {
            return { ...node, label: "128-bit AES", tag: "Hash both words" };
          }
          if (node.id === "unchecked-index") return { ...node, tag: "16 B/key retained" };
          return node;
        }),
      })) : catalog.pipeline_stages;
      const colWidth = 148;
      const colGap = 18;
      const padX = 14;
      const topY = 34;
      const nodeH = 40;
      const nodeGap = 7;
      const maxNodes = Math.max(...stages.map((s) => s.nodes.length));
      const width = padX * 2 + stages.length * colWidth + (stages.length - 1) * colGap;
      const height = topY + maxNodes * (nodeH + nodeGap) + 12;

      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

      const linksGroup = svgEl("g", { "aria-hidden": "true" });
      const nodesGroup = svgEl("g");
      const activeCenters = [];

      stages.forEach((stage, sIdx) => {
        const x = padX + sIdx * (colWidth + colGap);
        nodesGroup.append(svgEl("text", { x, y: 19, class: "ph-advisor-svg-stage-label" }, stage.label));

        const activeNodeId = rec.active_pipeline[stage.id];
        stage.nodes.forEach((node, nIdx) => {
          const y = topY + nIdx * (nodeH + nodeGap);
          const isActive = node.id === activeNodeId;
          const isInspected =
            state.inspectedNode &&
            state.inspectedNode.stageId === stage.id &&
            state.inspectedNode.nodeId === node.id;

          if (isActive) {
            activeCenters.push({ x, y: y + nodeH / 2, rightX: x + colWidth });
          }

          const g = svgEl("g", {
            class: "ph-advisor-svg-node",
            tabindex: "0",
            role: "button",
            "data-stage-id": stage.id,
            "data-node-id": node.id,
            "data-active": isActive ? "true" : "false",
            "data-inspected": isInspected ? "true" : "false",
            "aria-label": `${stage.label}: ${node.label} (${isActive ? "active" : "inactive"})`,
          });
          g.append(svgEl("rect", { x, y, width: colWidth, height: nodeH, rx: 7 }));
          g.append(svgEl("text", { x: x + 9, y: y + 16, class: "ph-advisor-svg-node-title" }, node.label));
          g.append(svgEl("text", { x: x + 9, y: y + 31, class: "ph-advisor-svg-node-tag" }, node.tag));
          nodesGroup.append(g);
        });
      });

      for (let i = 0; i < activeCenters.length - 1; i += 1) {
        const a = activeCenters[i];
        const b = activeCenters[i + 1];
        const midX = (a.rightX + b.x) / 2;
        const d = `M ${a.rightX} ${a.y} C ${midX} ${a.y}, ${midX} ${b.y}, ${b.x} ${b.y}`;
        linksGroup.append(svgEl("path", { d, class: "ph-advisor-svg-link" }));
      }

      svg.append(linksGroup, nodesGroup);

      // Inspector footer
      const inspector = q("[data-inspector]");
      inspector.replaceChildren();
      const targetStage = state.inspectedNode
        ? stages.find((s) => s.id === state.inspectedNode.stageId)
        : stages[2];
      const targetNodeId = state.inspectedNode
        ? state.inspectedNode.nodeId
        : rec.active_pipeline[targetStage.id];
      const targetNode = targetStage.nodes.find((n) => n.id === targetNodeId) || targetStage.nodes[0];
      const isNodeActive = rec.active_pipeline[targetStage.id] === targetNode.id;

      const unsupportedTags =
        targetNode.id === "checked-tag-rows" && usesPythonTable(rec.answers, rec.compact_pilot);
      const textSpan = document.createElement("span");
      const strong = document.createElement("strong");
      strong.textContent = `${targetStage.label} -> ${targetNode.label}: `;
      const statusText = document.createTextNode(
        unsupportedTags
          ? "Python tables use packed keys and slots without a tag array."
          : isNodeActive
          ? `Active in your current pipeline (${targetNode.tag}).`
          : `Alternative option (${targetNode.tag}) — currently inactive for this selection.`
      );
      textSpan.append(strong, statusText);
      inspector.append(textSpan);

      if (!isNodeActive && !unsupportedTags && NODE_SWITCH_HINTS[targetNode.id]) {
        const pivotBtn = document.createElement("button");
        pivotBtn.type = "button";
        pivotBtn.className = "ph-advisor-btn-primary";
        pivotBtn.dataset.pivotNode = targetNode.id;
        pivotBtn.textContent = NODE_SWITCH_HINTS[targetNode.id].label;
        inspector.append(pivotBtn);
      }
    }

    function renderRecommendation() {
      q("[data-key-slider]").value = String(countToLogSlider(state.key_count));
      q("[data-key-input]").value = String(state.key_count);

      let limitMessage;
      try {
        latestRec = recommend({
          preset: state.preset,
          answers: state.answers,
          key_count: state.key_count,
        });
      } catch (error) {
        if (!(error instanceof ChmKeyLimitError)) throw error;
        latestRec = null;
        limitMessage = error.message;
      }

      const panels = ".ph-advisor-pipeline-wrap, .ph-advisor-details-grid, .ph-advisor-outputs";
      for (const panel of host.querySelectorAll(panels)) {
        panel.style.display = latestRec ? "" : "none";
      }
      q('[data-action="copy-advise-cmd"]').disabled = !latestRec;
      q('[data-action="copy-code"]').disabled = !latestRec;
      q("#ph-advisor-output").textContent = JSON.stringify(latestRec);
      if (!latestRec) {
        q("[data-fit-alert]").hidden = true;
        q("[data-rec-badges]").replaceChildren();
        q("[data-code-view]").textContent = "";
        q("[data-result-banner]").dataset.verdict = "caution";
        q("[data-rec-eyebrow]").textContent = "CHM table size";
        q("[data-rec-headline]").textContent = "Too many keys for one table";
        q("[data-rec-summary]").textContent = limitMessage;
        return;
      }

      const presetObj = state.preset
        ? catalog.presets.find((p) => p.id === state.preset)
        : null;
      const bannerEl = q("[data-result-banner]");
      bannerEl.dataset.verdict = latestRec.fit_verdict;
      q("[data-rec-eyebrow]").textContent =
        latestRec.fit_verdict === "prefer-alternative"
          ? "Candid SOTA Exit-Ramp · Fallback PerfectHash Below"
          : presetObj
          ? `Preset: ${presetObj.title}`
          : "Custom Decision-Tree Recommendation";
      q("[data-rec-headline]").textContent = latestRec.headline;
      q("[data-rec-summary]").textContent = latestRec.summary;

      const fitAlert = q("[data-fit-alert]");
      fitAlert.replaceChildren();
      if (latestRec.better_alternatives && latestRec.better_alternatives.length > 0) {
        fitAlert.hidden = false;
        fitAlert.dataset.verdict = latestRec.fit_verdict;

        const headerRow = document.createElement("div");
        headerRow.className = "ph-advisor-fit-head";
        const titleEl = document.createElement("strong");
        titleEl.textContent =
          latestRec.fit_verdict === "prefer-alternative"
            ? "Stop / Exit-Ramp: Another SOTA Data Structure Fits Better Here"
            : "SOTA Crossover & Amortization Check";
        const guideLink = document.createElement("a");
        guideLink.href = "../user-guide/when-to-use/#sec-when-not-to-use";
        guideLink.textContent = "Read: When & When Not to Use →";
        headerRow.append(titleEl, guideLink);
        fitAlert.append(headerRow);

        for (const alt of latestRec.better_alternatives) {
          const item = document.createElement("div");
          item.className = "ph-advisor-fit-item";
          const nameEl = document.createElement("div");
          nameEl.className = "ph-advisor-fit-name";
          nameEl.textContent = `Prefer: ${alt.name}`;
          const whenEl = document.createElement("div");
          whenEl.className = "ph-advisor-fit-when";
          whenEl.textContent = `When: ${alt.when_to_prefer}`;
          const reasonEl = document.createElement("div");
          reasonEl.className = "ph-advisor-fit-reason";
          reasonEl.textContent = alt.reason;
          item.append(nameEl, whenEl, reasonEl);
          fitAlert.append(item);
        }
      } else {
        fitAlert.hidden = true;
      }

      const badges = [
        `Fit: ${latestRec.fit_verdict}`,
        `Algorithm: ${latestRec.algorithm}`,
        `Hash: ${latestRec.hash_function}`,
        `Profile: ${latestRec.cmake_build_profile}${latestRec.use_cuda ? " + CUDA" : ""}`,
        latestRec.primary_header.endsWith(".c")
          ? `Generated C: ${latestRec.primary_header}`
          : `Header: ${latestRec.primary_header}`,
      ];
      if (latestRec.find_best_graph && latestRec.best_coverage_type) {
        badges.push(`Objective: ${latestRec.best_coverage_type}`);
      }
      if (latestRec.tune_best_graph) {
        badges.push(`--TuneBestGraphOrder=${latestRec.tune_best_graph_order}`);
      }
      q("[data-rec-badges]").replaceChildren(
        ...badges.map((b) => {
          const span = document.createElement("span");
          span.className = "ph-advisor-badge";
          span.textContent = b;
          return span;
        })
      );

      renderPipelineSvg(latestRec);

      q("[data-rationale]").replaceChildren(
        ...latestRec.rationale.map((item) => {
          const li = document.createElement("li");
          li.textContent = item;
          return li;
        })
      );

      q("[data-notes]").replaceChildren(
        ...latestRec.notes.map((n) => {
          const div = document.createElement("div");
          div.className = "ph-advisor-note";
          div.dataset.severity = n.severity;
          div.textContent = n.message;
          return div;
        })
      );

      const linksBox = q("[data-links]");
      linksBox.replaceChildren();
      const docsLabel = document.createElement("strong");
      docsLabel.textContent = "Guides & Examples:";
      linksBox.append(docsLabel);
      for (const docHref of latestRec.relevant_docs.slice(0, 3)) {
        const a = document.createElement("a");
        a.href = "../" + docHref;
        a.textContent = docHref.replace(/\/(#.*)?$/, "$1");
        linksBox.append(a);
      }
      for (const exPath of latestRec.relevant_examples.slice(0, 2)) {
        const a = document.createElement("a");
        a.href = `https://github.com/tpn/perfecthash/tree/main/${exPath}`;
        a.target = "_blank";
        a.rel = "noopener";
        a.textContent = exPath;
        linksBox.append(a);
      }

      // Footprint comparison bars
      const maxBytes = Math.max(...latestRec.footprints.map((f) => f.total_bytes), 1);
      q("[data-footprints]").replaceChildren(
        ...latestRec.footprints.map((fp) => {
          const row = document.createElement("div");
          row.className = "ph-advisor-fp-row";
          row.dataset.selected = String(fp.selected);

          const meta = document.createElement("div");
          meta.className = "ph-advisor-fp-meta";
          const title = document.createElement("strong");
          title.textContent = fp.selected ? `★ ${fp.label}` : fp.label;
          const bytes = document.createElement("span");
          bytes.textContent = `${formatBytes(fp.total_bytes)} (${fp.index_bits_per_key} idx b/k)`;
          meta.append(title, bytes);

          const track = document.createElement("div");
          track.className = "ph-advisor-fp-track";
          const idxBar = document.createElement("div");
          idxBar.className = "ph-advisor-fp-bar-index";
          idxBar.style.width = `${Math.max(1.5, (fp.index_bytes / maxBytes) * 100)}%`;
          const verBar = document.createElement("div");
          verBar.className = "ph-advisor-fp-bar-verify";
          const overhead = fp.total_bytes - fp.index_bytes - fp.verify_bytes;
          verBar.style.width = `${((fp.verify_bytes + overhead) / maxBytes) * 100}%`;
          track.append(idxBar, verBar);

          const sub = document.createElement("div");
          sub.className = "ph-advisor-fp-sub";
          const tier = document.createElement("span");
          tier.textContent = fp.cache_tier;
          const split = document.createElement("span");
          split.textContent =
            overhead > 0
              ? `MPHF ${formatBytes(fp.index_bytes)} + Keys and rows ${formatBytes(fp.verify_bytes)}` +
                ` + Header and padding ${formatBytes(overhead)}`
              : fp.verify_bytes > 0
              ? `Index ${formatBytes(fp.index_bytes)} + Verify ${formatBytes(fp.verify_bytes)}`
              : `Index ${formatBytes(fp.index_bytes)} (unchecked)`;
          sub.append(tier, split);

          row.append(meta, track, sub);
          return row;
        })
      );

      // Output tabs
      const tabsEl = q(".ph-advisor-tabs");
      tabsEl.replaceChildren(
        ...tabsMeta.map((t) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.role = "tab";
          btn.dataset.tabId = t.id;
          btn.setAttribute("aria-selected", String(state.tab === t.id));
          btn.textContent = t.label;
          return btn;
        })
      );

      const codeText =
        state.tab === "agent_json"
          ? JSON.stringify(latestRec, null, 2)
          : latestRec.snippets[state.tab] || latestRec.snippets.python_cli;
      q("[data-code-view]").textContent = codeText;
    }

    function refresh() {
      renderControls();
      renderRecommendation();
      writeUrl();
    }

    function flashButton(btn, msg) {
      const prev = btn.textContent;
      btn.textContent = msg;
      setTimeout(() => {
        btn.textContent = prev;
      }, 1300);
    }

    async function copyText(text, btn) {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
          if (btn) flashButton(btn, "Copied!");
          return true;
        }
      } catch {
        // Fallback below
      }
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.append(ta);
      ta.select();
      try {
        document.execCommand("copy");
        if (btn) flashButton(btn, "Copied!");
      } finally {
        ta.remove();
      }
      return true;
    }

    host.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button");
      const svgNode = ev.target.closest(".ph-advisor-svg-node");
      if (svgNode) {
        state.inspectedNode = {
          stageId: svgNode.getAttribute("data-stage-id"),
          nodeId: svgNode.getAttribute("data-node-id"),
        };
        renderRecommendation();
        writeUrl();
        return;
      }
      if (!btn) return;

      if (btn.dataset.mode) {
        state.mode = btn.dataset.mode;
        refresh();
      } else if (btn.dataset.stepIndex !== undefined) {
        state.step = Number(btn.dataset.stepIndex);
        refresh();
      } else if (btn.dataset.advisorQuestion && btn.dataset.advisorOption) {
        const qId = btn.dataset.advisorQuestion;
        const val = btn.dataset.advisorOption;
        state.preset = null;
        state.answers[qId] = val;
        if (qId === "key_count_band") {
          const choice = questionsById.key_count_band.choices.find((c) => c.value === val);
          if (choice && choice.default_count) state.key_count = choice.default_count;
        }
        refresh();
      } else if (btn.dataset.presetId) {
        const preset = catalog.presets.find((p) => p.id === btn.dataset.presetId);
        if (preset) {
          state.preset = preset.id;
          state.answers.workload_fit = "static-reused";
          Object.assign(state.answers, preset.answers);
          state.key_count = preset.key_count;
          refresh();
        }
      } else if (btn.dataset.quickCount) {
        state.preset = null;
        state.key_count = Number(btn.dataset.quickCount);
        state.answers.key_count_band = bandForCount(state.key_count);
        refresh();
      } else if (btn.dataset.tabId) {
        state.tab = btn.dataset.tabId;
        renderRecommendation();
        writeUrl();
      } else if (btn.dataset.pivotNode) {
        const hint = NODE_SWITCH_HINTS[btn.dataset.pivotNode];
        if (hint) {
          state.preset = null;
          Object.assign(state.answers, hint.patch);
          if (hint.key_count) {
            state.key_count = hint.key_count;
            state.answers.key_count_band = bandForCount(hint.key_count);
          }
          refresh();
        }
      } else if (btn.dataset.action === "prev-step") {
        state.step = Math.max(0, state.step - 1);
        refresh();
      } else if (btn.dataset.action === "next-step") {
        if (state.step < questions.length - 1) {
          state.step += 1;
        } else {
          state.mode = "matrix";
        }
        refresh();
      } else if (btn.dataset.action === "show-presets") {
        state.mode = "presets";
        refresh();
      } else if (btn.dataset.action === "reset") {
        state.preset = null;
        state.step = 0;
        for (const qItem of questions) state.answers[qItem.id] = qItem.default;
        state.key_count = defaultKeyCount;
        state.inspectedNode = null;
        refresh();
      } else if (btn.dataset.action === "copy-code") {
        copyText(q("[data-code-view]").textContent, btn);
      } else if (btn.dataset.action === "copy-url") {
        copyText(window.location.href, btn);
      } else if (btn.dataset.action === "copy-advise-cmd") {
        copyText(buildAdviseCliString(), btn);
      }
    });

    host.addEventListener("keydown", (ev) => {
      if (ev.key !== "Enter" && ev.key !== " ") return;
      const svgNode = ev.target.closest(".ph-advisor-svg-node");
      if (svgNode) {
        ev.preventDefault();
        state.inspectedNode = {
          stageId: svgNode.getAttribute("data-stage-id"),
          nodeId: svgNode.getAttribute("data-node-id"),
        };
        renderRecommendation();
        writeUrl();
      }
    });

    host.addEventListener("change", (ev) => {
      const sel = ev.target.closest("select[data-matrix-question]");
      if (sel) {
        const qId = sel.dataset.matrixQuestion;
        state.preset = null;
        state.answers[qId] = sel.value;
        if (qId === "key_count_band") {
          const choice = questionsById.key_count_band.choices.find((c) => c.value === sel.value);
          if (choice && choice.default_count) state.key_count = choice.default_count;
        }
        refresh();
      }
    });

    q("[data-key-slider]").addEventListener("input", (ev) => {
      state.preset = null;
      state.key_count = logSliderToCount(ev.target.value);
      state.answers.key_count_band = bandForCount(state.key_count);
      renderRecommendation();
      writeUrl();
    });

    q("[data-key-input]").addEventListener("change", (ev) => {
      const raw = Number(ev.target.value);
      const v = Number.isFinite(raw)
        ? Math.min(4294967295, Math.max(1, Math.floor(raw)))
        : state.key_count;
      state.preset = null;
      state.key_count = v;
      state.answers.key_count_band = bandForCount(v);
      refresh();
    });

    readUrl();
    window.addEventListener("popstate", readUrl);

    mountedController = {
      getState: () => ({
        mode: state.mode,
        step: state.step,
        preset: state.preset,
        answers: Object.assign({}, state.answers),
        key_count: state.key_count,
        tab: state.tab,
        recommendation: latestRec,
      }),
      setState: (patch = {}) => {
        if (!patch || typeof patch !== "object") {
          throw new Error("setState() expects an object patch.");
        }
        let nextPreset = state.preset;
        const nextAnswers = Object.assign({}, state.answers);
        let nextKeyCount = state.key_count;
        let nextMode = state.mode;
        let nextStep = state.step;
        let nextTab = state.tab;

        if (patch.preset !== undefined && patch.preset !== null) {
          const p = catalog.presets.find((item) => item.id === patch.preset);
          if (!p) throw new Error(`Unknown preset '${patch.preset}'.`);
          nextPreset = p.id;
          Object.assign(nextAnswers, p.answers);
          nextKeyCount = p.key_count;
        } else if (patch.preset === null) {
          nextPreset = null;
        }
        if (patch.answers !== undefined) {
          if (!patch.answers || typeof patch.answers !== "object") {
            throw new Error("answers must be an object.");
          }
          nextPreset = patch.preset || null;
          for (const [k, v] of Object.entries(patch.answers)) {
            const qDef = questionsById[k];
            if (!qDef) throw new Error(`Unknown question '${k}'.`);
            if (!qDef.choices.some((c) => c.value === v)) {
              throw new Error(`Invalid value '${v}' for question '${k}'.`);
            }
            nextAnswers[k] = v;
          }
        }
        if (patch.key_count != null) {
          const rawCount = Number(patch.key_count);
          if (!Number.isFinite(rawCount) || Math.floor(rawCount) < 1 || Math.floor(rawCount) > 4294967295) {
            throw new Error("key_count must be between 1 and 4,294,967,295.");
          }
          nextKeyCount = Math.floor(rawCount);
          if (!patch.answers || !patch.answers.key_count_band) {
            nextAnswers.key_count_band = bandForCount(nextKeyCount);
          }
        }
        if (patch.mode !== undefined) {
          if (!["wizard", "presets", "matrix"].includes(patch.mode)) {
            throw new Error(`Invalid mode '${patch.mode}'.`);
          }
          nextMode = patch.mode;
        }
        if (patch.step != null) {
          const s = Number(patch.step);
          if (!Number.isInteger(s) || s < 0 || s >= questions.length) {
            throw new Error(`step must be an integer between 0 and ${questions.length - 1}.`);
          }
          nextStep = s;
        }
        if (patch.tab !== undefined) {
          if (!tabsMeta.some((t) => t.id === patch.tab)) {
            throw new Error(`Invalid tab '${patch.tab}'.`);
          }
          nextTab = patch.tab;
        }

        state.preset = nextPreset;
        Object.assign(state.answers, nextAnswers);
        state.key_count = nextKeyCount;
        state.mode = nextMode;
        state.step = nextStep;
        state.tab = nextTab;
        refresh();
        return latestRec;
      },
      applyPreset: (presetId) => mountedController.setState({ preset: presetId }),
    };
  }

  function autoMount() {
    if (typeof document === "undefined") return;
    const hosts = document.querySelectorAll("[data-ph-advisor]");
    hosts.forEach((host) => mountHost(host));
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", autoMount);
    } else {
      autoMount();
    }
  }

  return {
    QUESTION_ORDER,
    setCatalog,
    getCatalog,
    recommend,
    getState: () => (mountedController ? mountedController.getState() : null),
    setState: (patch) => (mountedController ? mountedController.setState(patch) : null),
    applyPreset: (id) => (mountedController ? mountedController.applyPreset(id) : null),
    mountHost,
  };
});
