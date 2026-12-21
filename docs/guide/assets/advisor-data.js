// Auto-generated from advisor_data.json by scripts/build_docs.py.
// Run `python3 scripts/build_docs.py --sync-only` after updates.
globalThis.PERFECTHASH_ADVISOR_CATALOG = {
  "schema_version": "1.0.0",
  "title": "PerfectHash Configuration Advisor",
  "summary": "Decision-tree model and workload presets for selecting PerfectHash algorithms, hash functions, key projections, runtime/JIT backends, and verification contracts.",
  "pipeline_stages": [
    {
      "id": "ingestion",
      "label": "1. Key Projection",
      "nodes": [
        {
          "id": "native-u32",
          "label": "Native 32-bit",
          "tag": "uint32_t"
        },
        {
          "id": "downsize-64-32",
          "label": "64->32 Bit Extract",
          "tag": "DownsizeBitmap"
        },
        {
          "id": "native-u64",
          "label": "Full-Width 64-bit",
          "tag": "uint64_t"
        },
        {
          "id": "downsize-128",
          "label": "128->32/64 Plan",
          "tag": "PhDownsizeKeys128"
        },
        {
          "id": "string-span",
          "label": "Byte Span + Bloom",
          "tag": "PhString/PhPrefix"
        }
      ]
    },
    {
      "id": "solver",
      "label": "2. Solver Engine",
      "nodes": [
        {
          "id": "cpu-graphimpl3",
          "label": "CPU GraphImpl=3 SIMD",
          "tag": "AVX2/AVX-512/NEON"
        },
        {
          "id": "cpu-pilot",
          "label": "CPU Bucket/Pilot",
          "tag": "CompactPilot"
        },
        {
          "id": "gpu-chm02",
          "label": "CUDA Chm02 Solver",
          "tag": "Multi-Wave GPU"
        },
        {
          "id": "gpu-device-pilot",
          "label": "CUDA Device Builder",
          "tag": "Zero-Copy CUB"
        }
      ]
    },
    {
      "id": "layout",
      "label": "3. Table Layout",
      "nodes": [
        {
          "id": "chm-and",
          "label": "CHM Classic And",
          "tag": "2*pow2(N) slots"
        },
        {
          "id": "chm-bipartite",
          "label": "CHM Bipartite And",
          "tag": "Zero-key safe"
        },
        {
          "id": "chm-fastrange",
          "label": "CHM FastRange",
          "tag": "~2.10N smooth"
        },
        {
          "id": "compact-pilot",
          "label": "CompactPilot MPHF",
          "tag": "~2.68 bits/key"
        },
        {
          "id": "string-layered",
          "label": "Layered String/Prefix",
          "tag": "Length + MPHF"
        }
      ]
    },
    {
      "id": "hash",
      "label": "4. Hash / Mixer",
      "nodes": [
        {
          "id": "MultiplyShiftRX",
          "label": "MultiplyShiftRX",
          "tag": "~6 cyc / 8 uops"
        },
        {
          "id": "MultiplyShiftR",
          "label": "MultiplyShiftR",
          "tag": "FastRange + And"
        },
        {
          "id": "Mulshrolate2RX",
          "label": "Mulshrolate2RX",
          "tag": "Rotate + Mul"
        },
        {
          "id": "Mulshrolate4RX",
          "label": "Mulshrolate4RX",
          "tag": "High solve rate"
        },
        {
          "id": "XorShiftMultiplyRX",
          "label": "XorShiftMultiplyRX",
          "tag": "Clustered IDs"
        },
        {
          "id": "MultiplyXorShiftMultiplyRX",
          "label": "MultiplyXorShiftMultiplyRX",
          "tag": "5-seed mixer"
        },
        {
          "id": "pilot-mixer",
          "label": "Pilot 8-bit Seed Mix",
          "tag": "Pilots + Remap"
        }
      ]
    },
    {
      "id": "runtime",
      "label": "5. Lookup Tier",
      "nodes": [
        {
          "id": "aot-compiled",
          "label": "AOT C / C++17 / Rust",
          "tag": "Static inline"
        },
        {
          "id": "rawdog-jit",
          "label": "RawDog JIT",
          "tag": "x64/ARM64 SIMD"
        },
        {
          "id": "llvm-jit",
          "label": "LLVM MCJIT",
          "tag": "IR optimizer"
        },
        {
          "id": "mmap-view",
          "label": "Zero-Copy Mmap",
          "tag": ".pht1 / image"
        },
        {
          "id": "cuda-runtime",
          "label": "CUDA Runtime / View",
          "tag": "SMEM or __ldg"
        },
        {
          "id": "cuda-nvrtc",
          "label": "CUDA NVRTC PTX/LTO",
          "tag": "Const-baked"
        },
        {
          "id": "rtl-verilog",
          "label": "SystemVerilog RTL",
          "tag": "Fixed-cycle"
        }
      ]
    },
    {
      "id": "verification",
      "label": "6. Membership Check",
      "nodes": [
        {
          "id": "unchecked-index",
          "label": "Unchecked Index(K)",
          "tag": "0 key bytes"
        },
        {
          "id": "checked-keys",
          "label": "OrderedKeys[Slot]==K",
          "tag": "UINT32_MAX miss"
        },
        {
          "id": "checked-tag-rows",
          "label": "Tag8 + Keys + Rows",
          "tag": "Pipelined exact"
        },
        {
          "id": "checked-span",
          "label": "Byte Span Verify",
          "tag": "Exact/Prefix ID"
        }
      ]
    }
  ],
  "questions": [
    {
      "id": "lifecycle",
      "step": 1,
      "title": "Build & Deployment Lifecycle",
      "prompt": "When is the key set known, and how will your application load or compile the table?",
      "default": "online-jit",
      "choices": [
        {
          "value": "offline-codegen",
          "label": "Offline Code Generation",
          "tag": "PerfectHashCreate / ph create",
          "summary": "Key set is known at build or asset-cook time. Emit C, header-only C++17, Rust, Python, or CUDA source files."
        },
        {
          "value": "online-jit",
          "label": "Online In-Process Runtime / JIT",
          "tag": "PerfectHashOnlineJit.h / build_table()",
          "summary": "Key set is discovered at runtime. Solve and JIT-compile native lookup routines in memory with zero external compiler."
        },
        {
          "value": "persistent-mmap",
          "label": "Persistent Zero-Copy Mmap",
          "tag": ".pht1 / mapped CompactPilot / ELF",
          "summary": "Write an immutable index alongside a columnar file or ELF binary once; readers memory-map it with zero startup solve cost."
        },
        {
          "value": "gpu-device",
          "label": "GPU-Resident CUDA Pipeline",
          "tag": "PerfectHashCuda + DeviceView / Runtime",
          "summary": "Keys live in GPU device buffers or probes execute inside CUDA kernels (joins, dictionary remap, LLM inference routing)."
        },
        {
          "value": "hardware-rtl",
          "label": "FPGA / ASIC Hardware RTL",
          "tag": "SystemVerilog fixed-cycle ROM",
          "summary": "Compile static tables into deterministic fixed-pipeline hardware lookup logic for NIC/FPGA/ASIC datapaths."
        }
      ]
    },
    {
      "id": "membership",
      "step": 2,
      "title": "Query Membership Contract",
      "prompt": "Are all queried keys guaranteed to belong to the build set, or can non-member keys arrive?",
      "default": "guaranteed-member",
      "choices": [
        {
          "value": "guaranteed-member",
          "label": "Guaranteed Members Only (Pure Perfect Hash)",
          "tag": "Unchecked Index(Key)",
          "summary": "Every probe key is known to be in the build set. Omits key-verification arrays for minimum memory and cycle count."
        },
        {
          "value": "checked-exact",
          "label": "Arbitrary / Untrusted Queries (Exact Membership)",
          "tag": "LookupExact / Find / OrderedKeys",
          "summary": "Probes may contain non-members or downsize aliases. Verifies against slot-ordered build keys and returns UINT32_MAX on miss."
        }
      ]
    },
    {
      "id": "key_domain",
      "step": 3,
      "title": "Key Width & Domain",
      "prompt": "What is the data type and bit-entropy structure of your keys?",
      "default": "u32-nonzero",
      "choices": [
        {
          "value": "u32-nonzero",
          "label": "32-bit Unsigned Integers (non-zero)",
          "tag": "uint32_t != 0",
          "summary": "Standard 32-bit IDs, hashes, or enum values without literal 0."
        },
        {
          "value": "u32-with-zero",
          "label": "32-bit Unsigned Integers (includes 0)",
          "tag": "uint32_t with 0",
          "summary": "32-bit integer keys that may include literal 0; requires Bipartite, FastRange, or CompactPilot to prevent 0*seed self-loops."
        },
        {
          "value": "u64-sparse",
          "label": "64-bit Integers (<= 32 separating bits)",
          "tag": "uint64_t downsizeable",
          "summary": "Structured 64-bit pointers, timestamps, or packed tickers where automatic bit extraction compresses keys to 32 bits."
        },
        {
          "value": "u64-dense",
          "label": "64-bit Full-Entropy Integers (> 32 separating bits)",
          "tag": "uint64_t full-width",
          "summary": "Dense 64-bit hashes, k-mers, or arbitrary 64-bit dimension keys; handled natively by CompactPilot without downsizing limits."
        },
        {
          "value": "u128-wide",
          "label": "128-bit Wide Keys (UUID / IPv6 / GUID)",
          "tag": "PH_KEY128",
          "summary": "Two-limb 128-bit keys projected injectively to 32 or 64 bits via PhDownsizeKeys128 and verified against full 128-bit keys."
        },
        {
          "value": "byte-strings",
          "label": "Variable-Length Byte Strings",
          "tag": "PhString",
          "summary": "Immutable exact string dictionary over unpadded byte spans (empty strings and embedded NULs supported)."
        },
        {
          "value": "string-prefixes",
          "label": "String Prefixes / Tokenizer Vocabulary",
          "tag": "PhPrefix",
          "summary": "Longest- or shortest-prefix matching over static vocabularies (BPE cl100k/o200k tokenizers, URI/header matchers)."
        }
      ]
    },
    {
      "id": "key_count_band",
      "step": 4,
      "title": "Key Set Cardinality",
      "prompt": "Approximately how many distinct keys live in one table?",
      "default": "small",
      "choices": [
        {
          "value": "tiny",
          "label": "Tiny (<= 512 keys)",
          "tag": "L1-resident",
          "default_count": 256,
          "summary": "Entire table fits in a few L1 cache lines; ALU instruction count dominates lookup latency."
        },
        {
          "value": "small",
          "label": "Small (512 - 65,536 keys)",
          "tag": "Assigned16 / GPU SMEM sweet spot",
          "default_count": 31016,
          "summary": "Fits 16-bit Assigned16 (up to 16K keys with And, or 65,536 keys with FastRange) and GPU shared-memory staging."
        },
        {
          "value": "medium",
          "label": "Medium (65K - 2M keys)",
          "tag": "L2 / L3 cache boundary",
          "default_count": 500000,
          "summary": "FastRange eliminates 4x power-of-two cliffs; CompactPilot (~2.68 bits/key) keeps 2M keys under 700 KiB inside L2."
        },
        {
          "value": "large",
          "label": "Large (2M - 100M+ keys)",
          "tag": "DRAM / HBM bandwidth regime",
          "default_count": 10000000,
          "summary": "Memory footprint and cache misses dominate; CompactPilot + 32-key prefetch ring or GPU parallel solving/probing shine."
        }
      ]
    },
    {
      "id": "priority",
      "step": 5,
      "title": "Primary Optimization Target",
      "prompt": "Which trade-off matters most for this workload?",
      "default": "scalar-latency",
      "choices": [
        {
          "value": "scalar-latency",
          "label": "Lowest Single-Probe Latency",
          "tag": "~6 cycles / 2 loads",
          "summary": "Minimize instructions and dependency chains per individual key lookup."
        },
        {
          "value": "memory-footprint",
          "label": "Smallest Memory Footprint & Dense [0, N) Slots",
          "tag": "~2.68 bits/key",
          "summary": "Pack the index into L2/L3 or GPU shared memory with CompactPilot MPHF or smooth FastRange sizing."
        },
        {
          "value": "batch-throughput",
          "label": "Maximum Batch / Streaming Throughput",
          "tag": "SIMD 16x + Prefetch / GPU MLP",
          "summary": "Saturate vector units and hide DRAM latency across batches of 16 to millions of probes."
        },
        {
          "value": "cache-locality",
          "label": "Cache-Optimized Hot / Skewed Layout",
          "tag": "--FindBestGraph objectives",
          "summary": "Spend extra offline search budget to pack hot or windowed endpoints into fewer CPU cache lines or GPU sectors."
        },
        {
          "value": "fast-build",
          "label": "Fastest Table Construction",
          "tag": "FirstGraphWins SIMD / GPU Chm02",
          "summary": "Minimize build latency using SIMD GraphImpl=3 + odd seeds on CPU or multi-wave Chm02 / CUB device build on GPU."
        }
      ]
    },
    {
      "id": "platform",
      "step": 6,
      "title": "Execution Architecture",
      "prompt": "Which hardware architecture runs the hot lookup path?",
      "default": "x86_64",
      "choices": [
        {
          "value": "x86_64",
          "label": "x86-64 CPU (AVX2 / AVX-512)",
          "tag": "RawDog x64 + SIMD solver",
          "summary": "Intel/AMD servers and workstations with AVX2 or AVX-512 vector gather and rotating JIT pages."
        },
        {
          "value": "arm64",
          "label": "ARM64 CPU (NEON / SVE2)",
          "tag": "Apple Silicon / Grace / Graviton",
          "summary": "AArch64 with speed-of-light NEON GraphHashKeys solver, UBFX/FastRange RawDog JIT, and optional SVE2."
        },
        {
          "value": "cuda",
          "label": "NVIDIA CUDA GPU",
          "tag": "SM 70+ / Ampere / Hopper / Blackwell",
          "summary": "GPU kernels using PerfectHashCudaDeviceView.cuh, PerfectHashOnlineJitCudaRuntime.cuh, or NVRTC specialization."
        },
        {
          "value": "portable",
          "label": "Portable / Restricted No-JIT Target",
          "tag": "ISO C / C++17 / Rust / W^X-locked",
          "summary": "Cross-architecture builds or sandboxes without executable JIT pages."
        }
      ]
    },
    {
      "id": "probe_pattern",
      "step": 7,
      "title": "Probe Access Pattern",
      "prompt": "What does the runtime query stream look like?",
      "default": "single-random",
      "choices": [
        {
          "value": "single-random",
          "label": "Uniform Random Point Lookups",
          "tag": "1 key at a time",
          "summary": "Independent scalar probes distributed across the key space."
        },
        {
          "value": "skewed-hotset",
          "label": "Skewed / Zipfian Hot Working Set",
          "tag": "Heavy-hitter subset",
          "summary": "A small fraction of keys accounts for most traffic; benefits from HighestHardwareLocalityScore or --KeysSubset."
        },
        {
          "value": "sequential-window",
          "label": "Sequential / Clustered Key Windows",
          "tag": "Sliding 256-key windows",
          "summary": "Adjacent keys in build order are queried together; benefits from LowestWindowedEndpointCacheLines."
        },
        {
          "value": "vector-batch",
          "label": "Batched / Columnar Probe Arrays",
          "tag": "16 to 10M+ keys/call",
          "summary": "Vectorized column scans, hash joins, token streams, or GPU kernel launches."
        }
      ]
    },
    {
      "id": "host_language",
      "step": 8,
      "title": "Integration Language & Surface",
      "prompt": "Which API or CLI surface will drive PerfectHash?",
      "default": "c-cpp",
      "choices": [
        {
          "value": "c-cpp",
          "label": "C / C++17",
          "tag": "CMake / OnlineJit / Header-Only",
          "summary": "Link PerfectHashOnlineCore or consume generated C / C++17 header-only tables."
        },
        {
          "value": "python",
          "label": "Python",
          "tag": "perfecthash.build_table / ph CLI",
          "summary": "In-process native tables via perfecthash.build_table() or offline automation via ph create."
        },
        {
          "value": "cuda-cpp",
          "label": "CUDA C++17",
          "tag": "DeviceView / CudaRuntime / NVRTC",
          "summary": "Host/device C++17 templates and CUDA kernel plans."
        },
        {
          "value": "rust",
          "label": "Rust",
          "tag": "Generated Cargo crate",
          "summary": "Offline generated zero-dependency Rust crate (*RustLib.rs + Cargo.toml) with unit & bench harnesses."
        },
        {
          "value": "cli-only",
          "label": "Standalone Native CLI",
          "tag": "PerfectHashCreate / BulkCreate",
          "summary": "Invoke PerfectHashCreate or PerfectHashBulkCreate directly from build scripts or CI."
        }
      ]
    }
  ],
  "presets": [
    {
      "id": "compiler-keywords",
      "title": "Compiler Keywords & Static Dispatch",
      "category": "Systems & Compilers",
      "summary": "Zero-overhead static keyword/opcode index compiled directly into C, C++17, or Rust.",
      "example_path": "examples/cmake-fetchcontent-consumer",
      "doc_path": "offline-codegen.html",
      "key_count": 512,
      "answers": {
        "lifecycle": "offline-codegen",
        "membership": "guaranteed-member",
        "key_domain": "u32-nonzero",
        "key_count_band": "tiny",
        "priority": "scalar-latency",
        "platform": "x86_64",
        "probe_pattern": "single-random",
        "host_language": "c-cpp"
      }
    },
    {
      "id": "sqlite-dimension-join",
      "title": "SQLite / Embedded DB Runtime Join",
      "category": "Databases & Analytics",
      "summary": "Build an in-memory RawDog JIT table on the fly from a dimension scan and probe batches.",
      "example_path": "examples/sqlite-online-jit",
      "doc_path": "online-jit.html",
      "key_count": 31016,
      "answers": {
        "lifecycle": "online-jit",
        "membership": "guaranteed-member",
        "key_domain": "u32-with-zero",
        "key_count_band": "small",
        "priority": "batch-throughput",
        "platform": "x86_64",
        "probe_pattern": "vector-batch",
        "host_language": "c-cpp"
      }
    },
    {
      "id": "gpu-columnar-join",
      "title": "GPU Hash Join & Dictionary Remap",
      "category": "Databases & Analytics",
      "summary": "Zero-copy device CompactPilot build from uint64 GPU columns with single-kernel exact row remap.",
      "example_path": "examples/cpp-cuda-device-view-join-remap",
      "doc_path": "cuda-gpu.html",
      "key_count": 2000000,
      "answers": {
        "lifecycle": "gpu-device",
        "membership": "checked-exact",
        "key_domain": "u64-dense",
        "key_count_band": "medium",
        "priority": "batch-throughput",
        "platform": "cuda",
        "probe_pattern": "vector-batch",
        "host_language": "cuda-cpp"
      }
    },
    {
      "id": "llm-bpe-tokenizer",
      "title": "LLM BPE Tokenizer (cl100k / o200k)",
      "category": "AI & LLM Systems",
      "summary": "Static vocabulary longest-prefix scanner using PhPrefix with root bloom filtering.",
      "example_path": "examples/llm-tokenizer-perfecthash",
      "doc_path": "strings-and-prefixes.html",
      "key_count": 200000,
      "answers": {
        "lifecycle": "online-jit",
        "membership": "checked-exact",
        "key_domain": "string-prefixes",
        "key_count_band": "medium",
        "priority": "scalar-latency",
        "platform": "x86_64",
        "probe_pattern": "sequential-window",
        "host_language": "c-cpp"
      }
    },
    {
      "id": "llm-inference-routing",
      "title": "LLM Inference KV-Cache & Adapter Lookup",
      "category": "AI & LLM Systems",
      "summary": "Shared-memory staged GPU CompactPilot view for ultra-fast block-table and LoRA routing inside CUDA kernels.",
      "example_path": "examples/llm-inference-kernels",
      "doc_path": "cuda-gpu.html",
      "key_count": 32768,
      "answers": {
        "lifecycle": "gpu-device",
        "membership": "checked-exact",
        "key_domain": "u64-dense",
        "key_count_band": "small",
        "priority": "scalar-latency",
        "platform": "cuda",
        "probe_pattern": "single-random",
        "host_language": "cuda-cpp"
      }
    },
    {
      "id": "ipv6-xdp-routing",
      "title": "IPv6 Route & eBPF/XDP Classifier",
      "category": "Networking & Security",
      "summary": "Injective 128->32 key downsizing with exact 128-bit verification for static RIB/XDP packet classification.",
      "example_path": "examples/networking-ipv6-xdp",
      "doc_path": "playbooks.html#sec-playbook-ipv6-xdp",
      "key_count": 250000,
      "answers": {
        "lifecycle": "offline-codegen",
        "membership": "checked-exact",
        "key_domain": "u128-wide",
        "key_count_band": "medium",
        "priority": "scalar-latency",
        "platform": "x86_64",
        "probe_pattern": "single-random",
        "host_language": "c-cpp"
      }
    },
    {
      "id": "hft-ticker-routing",
      "title": "HFT Checked Ticker Routing (CPU)",
      "category": "Networking & Security",
      "summary": "Sub-10ns checked symbol/instrument routing with RawDog JIT over packed 64-bit ticker codes.",
      "example_path": "examples/hft-ticker-routing",
      "doc_path": "playbooks.html#sec-playbook-hft-rtl",
      "key_count": 16384,
      "answers": {
        "lifecycle": "online-jit",
        "membership": "checked-exact",
        "key_domain": "u64-sparse",
        "key_count_band": "small",
        "priority": "scalar-latency",
        "platform": "x86_64",
        "probe_pattern": "skewed-hotset",
        "host_language": "c-cpp"
      }
    },
    {
      "id": "fpga-verilog-router",
      "title": "FPGA / ASIC SystemVerilog Lookup",
      "category": "Hardware & RTL",
      "summary": "Deterministic fixed-clock-cycle hardware lookup synthesized from offline PerfectHash parameters.",
      "example_path": "examples/hft-ticker-routing",
      "doc_path": "playbooks.html#sec-playbook-hft-rtl",
      "key_count": 4096,
      "answers": {
        "lifecycle": "hardware-rtl",
        "membership": "checked-exact",
        "key_domain": "u32-with-zero",
        "key_count_band": "small",
        "priority": "scalar-latency",
        "platform": "portable",
        "probe_pattern": "single-random",
        "host_language": "cli-only"
      }
    },
    {
      "id": "hpc-kmer-sparse",
      "title": "HPC Sparse Matrix & Genomics k-mers",
      "category": "HPC & Scientific Computing",
      "summary": "10M+ 64-bit keys using CompactPilot (~2.68 bits/key) with 32-key RawDog software prefetch ring.",
      "example_path": "examples/hpc-sparse-and-kmer",
      "doc_path": "playbooks.html#sec-playbook-hpc-kmer",
      "key_count": 10000000,
      "answers": {
        "lifecycle": "online-jit",
        "membership": "checked-exact",
        "key_domain": "u64-dense",
        "key_count_band": "large",
        "priority": "batch-throughput",
        "platform": "x86_64",
        "probe_pattern": "vector-batch",
        "host_language": "c-cpp"
      }
    },
    {
      "id": "game-engine-cook",
      "title": "Game Engine 128-bit Asset / ECS Cook",
      "category": "Games & Real-Time Engines",
      "summary": "Cook 128-bit asset GUIDs offline with exact membership checks for CPU streaming and GPU shaders.",
      "example_path": "examples/game-engine-lookups",
      "doc_path": "playbooks.html#sec-playbook-game-engine",
      "key_count": 500000,
      "answers": {
        "lifecycle": "offline-codegen",
        "membership": "checked-exact",
        "key_domain": "u128-wide",
        "key_count_band": "medium",
        "priority": "memory-footprint",
        "platform": "x86_64",
        "probe_pattern": "single-random",
        "host_language": "c-cpp"
      }
    },
    {
      "id": "persistent-columnar-elf",
      "title": "Persistent Columnar & ELF Symbol Index",
      "category": "Systems & Compilers",
      "summary": "Write an immutable CompactPilot + OrderedKeys companion section; readers mmap with zero runtime build.",
      "example_path": "examples/persistent-columnar-and-elf",
      "doc_path": "playbooks.html#sec-playbook-persistent",
      "key_count": 250000,
      "answers": {
        "lifecycle": "persistent-mmap",
        "membership": "checked-exact",
        "key_domain": "u64-dense",
        "key_count_band": "medium",
        "priority": "memory-footprint",
        "platform": "x86_64",
        "probe_pattern": "single-random",
        "host_language": "c-cpp"
      }
    },
    {
      "id": "cache-optimal-offline",
      "title": "Cache-Locality Tuned Static Table",
      "category": "Systems & Compilers",
      "summary": "Offline --FindBestGraph search with endpoint-true cache-line & L2 set-balance scoring on ARM64 or x64.",
      "example_path": "examples/cmake-fetchcontent-consumer",
      "doc_path": "cache-locality.html",
      "key_count": 31016,
      "answers": {
        "lifecycle": "offline-codegen",
        "membership": "guaranteed-member",
        "key_domain": "u32-nonzero",
        "key_count_band": "small",
        "priority": "cache-locality",
        "platform": "arm64",
        "probe_pattern": "skewed-hotset",
        "host_language": "c-cpp"
      }
    }
  ]
};
