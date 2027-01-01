# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Canonical CPU and GPU hardware catalog for /benchmarks/ tables, charts & tooltips."""

from __future__ import annotations

from typing import Any

CPU_PROFILES: dict[str, dict[str, Any]] = {
    "amd-epyc-9575f": {
        "name": "AMD EPYC 9575F",
        "short_name": "EPYC 9575F",
        "vendor": "AMD",
        "family": "AMD x86-64",
        "segment": "High-Frequency Server",
        "release_year": 2024,
        "msrp_usd": 11725,
        "msrp_label": "~$11,725",
        "msrp_scope": "1KU Tray CPU MSRP",
        "architecture": "Zen 5 (Turin)",
        "process_node": "TSMC 4nm (CCD) + 6nm (IOD)",
        "cores_spec": "64C / 128T per socket (2S = 256T tested)",
        "clock_spec": "3.30 GHz base · 5.00 GHz boost",
        "cache_spec": "48 KiB L1d · 1 MiB L2/core · 256 MiB L3/socket",
        "isa_spec": "Full-width 512-bit AVX-512, AVX2, BMI2, VAES",
        "memory_tdp": "12-ch DDR5-6000 · 400W TDP",
        "narrative": (
            "Zen 5's native full-width 512-bit vector execution units and 48 KiB "
            "L1d make the 5.0 GHz EPYC 9575F the fastest x86-64 CPU in the fleet: "
            "0.417 ns/key (2.40 Gkeys/s) in RawDog SIMD and a fleet-record "
            "24.18 Gkeys/s (0.041 ns/key) in pure AVX-512 HashKeys."
        ),
    },
    "amd-epyc-9754": {
        "name": "AMD EPYC 9754",
        "short_name": "EPYC 9754",
        "vendor": "AMD",
        "family": "AMD x86-64",
        "segment": "Cloud-Dense Server",
        "release_year": 2023,
        "msrp_usd": 11900,
        "msrp_label": "~$11,900",
        "msrp_scope": "1KU Tray CPU MSRP",
        "architecture": "Zen 4c (Bergamo)",
        "process_node": "TSMC 5nm (CCD) + 6nm (IOD)",
        "cores_spec": "128C / 256T per socket (2S = 512T tested)",
        "clock_spec": "2.25 GHz base · 3.10 GHz boost",
        "cache_spec": "32 KiB L1d · 1 MiB L2/core · 256 MiB L3 (16 MiB/CCX)",
        "isa_spec": "Double-pumped AVX-512, AVX2, BMI2",
        "memory_tdp": "12-ch DDR5-4800 · 360W TDP",
        "narrative": (
            "Trades single-core boost (3.10 GHz) for extreme core density "
            "(256 physical cores in 2S). Per-core 31K lookup lands at ~1.05 ns/key, "
            "while AVX-512 HashKeys still sustains >10.7 Gkeys/s per core—ideal "
            "for massive throughput-per-rack sharded solving."
        ),
    },
    "amd-threadripper-pro-7975wx": {
        "name": "AMD Ryzen Threadripper PRO 7975WX",
        "short_name": "TR PRO 7975WX",
        "vendor": "AMD",
        "family": "AMD x86-64",
        "segment": "HEDT Workstation",
        "release_year": 2023,
        "msrp_usd": 3899,
        "msrp_label": "~$3,899",
        "msrp_scope": "Workstation CPU MSRP",
        "architecture": "Zen 4 (Storm Peak)",
        "process_node": "TSMC 5nm (CCD) + 6nm (IOD)",
        "cores_spec": "32C / 64T",
        "clock_spec": "4.00 GHz base · 5.30 GHz boost",
        "cache_spec": "32 KiB L1d · 1 MiB L2/core · 128 MiB L3 (32 MiB/CCD)",
        "isa_spec": "Double-pumped AVX-512, AVX2, BMI2, VAES",
        "memory_tdp": "8-ch DDR5-5200 RDIMM · 350W TDP",
        "narrative": (
            "Combines 5.3 GHz Zen 4 boost with 8-channel DDR5 and AVX-512, hitting "
            "0.622 ns/key on Windows and 17.6 Gkeys/s HashKeys. Also serves as our "
            "primary x86-64 baseline for 100K/50M SOTA competitor matrices and "
            "CompactPilot D32 DRAM prefetch tuning."
        ),
    },
    "amd-ryzen-9-7950x3d": {
        "name": "AMD Ryzen 9 7950X3D",
        "short_name": "Ryzen 9 7950X3D",
        "vendor": "AMD",
        "family": "AMD x86-64",
        "segment": "Desktop (WSL2 SOTA)",
        "release_year": 2023,
        "msrp_usd": 699,
        "msrp_label": "$699",
        "msrp_scope": "Desktop CPU launch MSRP",
        "architecture": "Zen 4 with 3D V-Cache",
        "process_node": "TSMC 5nm (CCD) + 6nm (IOD)",
        "cores_spec": "16C / 32T across two chiplets",
        "clock_spec": "4.20 GHz base · up to 5.70 GHz boost",
        "cache_spec": "32 KiB L1d · 1 MiB L2/core · 128 MiB L3 (96 MiB + 32 MiB)",
        "isa_spec": "AVX-512, AVX2, BMI2, VAES",
        "memory_tdp": "2-ch DDR5-5200 · 120W TDP",
        "narrative": (
            "The stacked 64 MiB of 3D V-Cache gives one eight-core chiplet "
            "96 MiB of L3 while the other has 32 MiB. The SOTA competitor "
            "sweep pinned one worker inside a WSL2 guest whose physical "
            "chiplet placement was unverified; see the separate pinned "
            "Windows Freq CCD and 3D V-Cache profiles for per-chiplet 31K "
            "measurements."
        ),
    },
    "amd-ryzen-9-7950x3d-freq": {
        "name": "AMD Ryzen 9 7950X3D (Freq CCD)",
        "short_name": "7950X3D (Freq)",
        "vendor": "AMD",
        "family": "AMD x86-64",
        "segment": "Desktop (Frequency CCD)",
        "release_year": 2023,
        "msrp_usd": 699,
        "msrp_label": "$699",
        "msrp_scope": "Desktop CPU launch MSRP",
        "architecture": "Zen 4 (32 MiB L3 Frequency CCD)",
        "process_node": "TSMC 5nm (CCD) + 6nm (IOD)",
        "cores_spec": "8C / 16T Frequency CCD (16C / 32T total)",
        "clock_spec": "4.20 GHz base · up to 5.70 GHz boost",
        "cache_spec": "32 KiB L1d · 1 MiB L2/core · 32 MiB L3 slice (128 MiB total)",
        "isa_spec": "AVX-512, AVX2, BMI2, VAES",
        "memory_tdp": "2-ch DDR5-6000 tested · 120W TDP",
        "narrative": (
            "Pinned to the higher-clocked 32 MiB planar-L3 chiplet (CPU 0:26) "
            "with DDR5-6000 active, reaching 0.569 ns/key (1.76 Gkeys/s) in 31K "
            "RawDog SIMD, 18.00 Gkeys/s in AVX2 HashKeys, and 1.182 ns/key in "
            "CompactPilot 31K—beating the 3D V-Cache chiplet on L1/L2-resident "
            "tables up to 1 MiB."
        ),
    },
    "amd-ryzen-9-7950x3d-vcache": {
        "name": "AMD Ryzen 9 7950X3D (3D V-Cache)",
        "short_name": "7950X3D (V-Cache)",
        "vendor": "AMD",
        "family": "AMD x86-64",
        "segment": "Desktop (3D V-Cache CCD)",
        "release_year": 2023,
        "msrp_usd": 699,
        "msrp_label": "$699",
        "msrp_scope": "Desktop CPU launch MSRP",
        "architecture": "Zen 4 with 3D V-Cache (96 MiB L3 CCD)",
        "process_node": "TSMC 5nm (CCD) + 6nm (IOD)",
        "cores_spec": "8C / 16T 3D V-Cache CCD (16C / 32T total)",
        "clock_spec": "4.20 GHz base · up to 5.25 GHz boost",
        "cache_spec": (
            "32 KiB L1d · 1 MiB L2/core · 96 MiB 3D V-Cache L3 (128 MiB total)"
        ),
        "isa_spec": "AVX-512, AVX2, BMI2, VAES",
        "memory_tdp": "2-ch DDR5-6000 tested · 120W TDP",
        "narrative": (
            "Pinned to the 96 MiB 3D V-Cache chiplet (CPU 0:10, 32 MiB base + "
            "64 MiB stacked SRAM) on native Windows with DDR5-6000 active. "
            "Trades ~450 MHz peak boost on 31K L1/L2 tables (0.654 vs. 0.569 "
            "ns/key on the Frequency CCD) to keep multi-MiB tables up to 80 "
            "MiB L3-resident."
        ),
    },
    "apple-m1": {
        "name": "Apple M1",
        "short_name": "Apple M1",
        "vendor": "Apple",
        "family": "Apple Silicon",
        "segment": "Desktop / Laptop SoC",
        "release_year": 2020,
        "msrp_usd": 699,
        "msrp_label": "~$699",
        "msrp_scope": "Mac mini Launch System MSRP",
        "architecture": "Firestorm (P) + Icestorm (E)",
        "process_node": "TSMC 5nm",
        "cores_spec": "8C (4P + 4E)",
        "clock_spec": "3.20 GHz P-core · 2.06 GHz E-core",
        "cache_spec": "128 KiB L1d (P) · 12 MiB shared L2 (P-cluster)",
        "isa_spec": "ARMv8.5-A NEON (128-bit), 8-wide Firestorm decode",
        "memory_tdp": "LPDDR4X-4266 UMA (68 GB/s) · ~15-30W SoC",
        "narrative": (
            "The standout price/performance surprise of the fleet: Firestorm's "
            "128 KiB L1d holds the entire 31,016-key (128 KiB) table 100% resident "
            "in L1 cache, hitting 0.472 ns/key (2.12 Gkeys/s) and a 15.4 us warm "
            "RawDog JIT compile on a 2020 $699 Mac mini."
        ),
    },
    "apple-m3-pro": {
        "name": "Apple M3 Pro",
        "short_name": "Apple M3 Pro",
        "vendor": "Apple",
        "family": "Apple Silicon",
        "segment": "Laptop SoC",
        "release_year": 2023,
        "msrp_usd": 1999,
        "msrp_label": "~$1,999",
        "msrp_scope": "MacBook Pro 14-inch M3 Pro Launch MSRP",
        "architecture": "Apple M3 Family (5P + 6E)",
        "process_node": "TSMC 3nm (N3B)",
        "cores_spec": "11C (5P + 6E)",
        "clock_spec": "Up to ~4.05 GHz P-core",
        "cache_spec": "128 KiB L1d (P) · 16 MiB shared L2 (P-cluster)",
        "isa_spec": "ARMv8.6-A NEON (128-bit) · 16 KiB OS pages",
        "memory_tdp": "36 GiB LPDDR5 UMA (150 GB/s) · ~25-40W SoC",
        "narrative": (
            "Community macOS arm64 submission (captured under moderate host load "
            "2-4): reaches 0.633 ns/key (1.58 Gkeys/s) in AOT C++17 portable "
            "scalar, 16.3 us warm RawDog JIT compile, and 10.76 Gkeys/s static "
            "NEON HashKeys."
        ),
    },
    "apple-m4-pro": {
        "name": "Apple M4 Pro",
        "short_name": "Apple M4 Pro",
        "vendor": "Apple",
        "family": "Apple Silicon",
        "segment": "Desktop / Laptop SoC",
        "release_year": 2024,
        "msrp_usd": 1399,
        "msrp_label": "~$1,399",
        "msrp_scope": "Mac mini M4 Pro Launch System MSRP",
        "architecture": "Apple M4 Family (8P + 4E)",
        "process_node": "TSMC 3nm (N3E)",
        "cores_spec": "12C (8P + 4E)",
        "clock_spec": "Up to ~4.51 GHz P-core",
        "cache_spec": "128 KiB L1d (P) · 16 MiB shared L2 (P-cluster)",
        "isa_spec": "ARMv9.2-A NEON (128-bit) · 16 KiB OS pages",
        "memory_tdp": "24 GiB UMA (273 GB/s) · ~30-65W SoC",
        "narrative": (
            "Community macOS arm64 submission combining M4's wide out-of-order "
            "front-end with 128 KiB L1d to hold the 31,016-key table L1-resident: "
            "0.321 ns/key (3.12 Gkeys/s) in AOT C++17 portable scalar, 13.4 us "
            "warm RawDog JIT compile, and 12.26 Gkeys/s NEON HashKeys."
        ),
    },
    "apple-m5": {
        "name": "Apple M5",
        "short_name": "Apple M5",
        "vendor": "Apple",
        "family": "Apple Silicon",
        "segment": "Laptop / Desktop SoC",
        "release_year": 2025,
        "msrp_usd": 1599,
        "msrp_label": "~$1,599",
        "msrp_scope": "MacBook Pro 14-inch M5 Launch MSRP",
        "architecture": "Apple M5 Family (4P + 6E)",
        "process_node": "TSMC 3nm (N3P)",
        "cores_spec": "10C (4P + 6E)",
        "clock_spec": "Next-gen Apple Silicon P-core",
        "cache_spec": "128 KiB L1d (P) · 16 MiB shared L2 (P-cluster)",
        "isa_spec": "ARMv9.2-A NEON (128-bit) · 16 KiB OS pages",
        "memory_tdp": "24 GiB LPDDR5X UMA · ~20-40W SoC",
        "narrative": (
            "Community macOS arm64 submission (captured under disclosed background "
            "load): delivers 0.333 ns/key (3.00 Gkeys/s) in AOT C++17 portable "
            "scalar, 13.0 us warm RawDog JIT compile, and 11.22 Gkeys/s static "
            "NEON HashKeys."
        ),
    },
    "arm-cortex-x925-n1x": {
        "name": "NVIDIA RTX N1X (ARM Cortex-X925)",
        "short_name": "RTX N1X",
        "vendor": "NVIDIA / Arm",
        "family": "ARM64",
        "segment": "AI Laptop SoC (Windows ARM64)",
        "release_year": 2026,
        "msrp_usd": 2499,
        "msrp_label": "~$2,499",
        "msrp_scope": "Est. N1X Creator Laptop MSRP",
        "architecture": "ARMv9.2 Cortex-X925 (10P + 10E)",
        "process_node": "TSMC 3nm",
        "cores_spec": "20C (10x X925 P + 10x A725 E)",
        "clock_spec": "Up to 4.00 GHz",
        "cache_spec": "64 KiB L1d · 2 MiB L2/core · 8 MiB L3",
        "isa_spec": "ARMv9.2 NEON + SVE2 (128-bit)",
        "memory_tdp": "128 GiB LPDDR5X-9400 UMA · 45-80W laptop SoC",
        "narrative": (
            "10-wide Cortex-X925 cores on native Windows 11 ARM64 reach "
            "0.492 ns/key (2.03 Gkeys/s, fastest Windows ARM64 CPU), 7.65 "
            "Gkeys/s NEON HashKeys, and 2.170 ns/key CompactPilot 31K while "
            "sharing 128 GiB LPDDR5X-9400 unified memory with its integrated "
            "48-SM Blackwell RTX GPU."
        ),
    },
    "arm-cortex-x925-gb10": {
        "name": "ARM Cortex-X925 (NVIDIA GB10)",
        "short_name": "Cortex-X925 (GB10)",
        "vendor": "NVIDIA / Arm",
        "family": "ARM64",
        "segment": "AI Desktop Supercomputer SoC",
        "release_year": 2025,
        "msrp_usd": 3999,
        "msrp_label": "~$3,999",
        "msrp_scope": "GB10 System MSRP",
        "architecture": "ARMv9.2 Cortex-X925 (10-wide)",
        "process_node": "TSMC 3nm",
        "cores_spec": "10x X925 P-cores (+ 10x A725 E-cores on GB10)",
        "clock_spec": "Up to 3.90 GHz",
        "cache_spec": "64 KiB L1d · 2 MiB L2/core · 8 MiB L3",
        "isa_spec": "ARMv9.2 SVE2 (128-bit) + NEON",
        "memory_tdp": "128 GiB LPDDR5X UMA (273 GB/s) · ~170W system",
        "narrative": (
            "10-wide Cortex-X925 cores inside GB10 hit 0.504 ns/key "
            "(1.98 Gkeys/s) and 12.67 Gkeys/s HashKeys—beating every server Xeon "
            "and Grace V2 in single-thread 31K lookup while sharing 128 GiB UMA "
            "with an integrated Blackwell GPU."
        ),
    },
    "arm-cortex-a725-gb10": {
        "name": "ARM Cortex-A725 (NVIDIA GB10)",
        "short_name": "Cortex-A725 (GB10)",
        "vendor": "NVIDIA / Arm",
        "family": "ARM64",
        "segment": "AI Desktop SoC (E-Core)",
        "release_year": 2025,
        "msrp_usd": 3999,
        "msrp_label": "~$3,999",
        "msrp_scope": "GB10 System MSRP (E-Cluster)",
        "architecture": "ARMv9.2 Cortex-A725",
        "process_node": "TSMC 3nm",
        "cores_spec": "10x A725 E-cores (paired with 10x X925 on GB10)",
        "clock_spec": "Up to 2.81 GHz",
        "cache_spec": "64 KiB L1d · 512 KiB L2/core · 8 MiB L3",
        "isa_spec": "ARMv9.2 SVE2 (128-bit) + NEON",
        "memory_tdp": "128 GiB LPDDR5X UMA · shared GB10 envelope",
        "narrative": (
            "Pinned specifically to the efficiency cluster on the same GB10 SoC to "
            "quantify P-core vs. E-core asymmetry: 1.212 ns/key vs. 0.504 ns/key "
            "on X925 (2.4x spread), demonstrating why core pinning matters on "
            "hybrid big.LITTLE ARM64 machines."
        ),
    },
    "arm-cortex-a76-rpi5": {
        "name": "Broadcom BCM2712 (Raspberry Pi 5)",
        "short_name": "BCM2712 (Pi 5)",
        "vendor": "Broadcom / Arm",
        "family": "ARM64",
        "segment": "Single-Board Computer",
        "release_year": 2023,
        "msrp_usd": 80,
        "msrp_label": "~$80",
        "msrp_scope": "Raspberry Pi 5 8GB SBC MSRP",
        "architecture": "ARMv8.2-A Cortex-A76",
        "process_node": "TSMC 16nm",
        "cores_spec": "4C / 4T",
        "clock_spec": "2.40 GHz",
        "cache_spec": "64 KiB L1d · 512 KiB L2/core · 2 MiB shared L3",
        "isa_spec": "ARMv8.2-A NEON (128-bit) · 16 KiB OS pages",
        "memory_tdp": "LPDDR4X-4267 · ~5-12W board power",
        "narrative": (
            "An $80 credit-card-sized SBC still clears >526 Mkeys/s (1.898 ns/key) "
            "in branchless perfect hash lookup and >2.0 Gkeys/s in NEON HashKeys, "
            "giving an extraordinary lookups-per-dollar and lookups-per-watt floor "
            "for embedded appliances."
        ),
    },
    "arm-cortex-a76-bcm2712": {
        "name": "Broadcom BCM2712 (Pi 5 · Baseline)",
        "short_name": "BCM2712 (Pi 5 Alt)",
        "vendor": "Broadcom / Arm",
        "family": "ARM64",
        "segment": "Single-Board Computer",
        "release_year": 2023,
        "msrp_usd": 80,
        "msrp_label": "~$80",
        "msrp_scope": "Raspberry Pi 5 8GB SBC MSRP",
        "architecture": "ARMv8.2-A Cortex-A76",
        "process_node": "TSMC 16nm",
        "cores_spec": "4C / 4T",
        "clock_spec": "2.40 GHz",
        "cache_spec": "64 KiB L1d · 512 KiB L2/core · 2 MiB shared L3",
        "isa_spec": "ARMv8.2-A NEON (128-bit) · 16 KiB OS pages",
        "memory_tdp": "LPDDR4X-4267 · ~5-12W board power",
        "narrative": (
            "Earlier Raspberry Pi 5 Cortex-A76 baseline run (2.153 ns/key) prior "
            "to later NEON RawDog dispatch refinements that brought Pi 5 down to "
            "1.898 ns/key."
        ),
    },
    "arm-cortex-a78ae-orin": {
        "name": "NVIDIA Jetson Orin Nano (Cortex-A78AE)",
        "short_name": "Jetson Orin Nano",
        "vendor": "NVIDIA / Arm",
        "family": "ARM64",
        "segment": "Embedded Edge AI Module",
        "release_year": 2023,
        "msrp_usd": 249,
        "msrp_label": "~$249",
        "msrp_scope": "Orin Nano Super Dev Kit MSRP",
        "architecture": "ARMv8.2-A Cortex-A78AE",
        "process_node": "Samsung 8nm",
        "cores_spec": "6C / 6T (+ 1024-core Ampere GPU)",
        "clock_spec": "1.73 GHz max CPU clock",
        "cache_spec": "64 KiB L1d · 256 KiB L2/core · 2 MiB L3",
        "isa_spec": "ARMv8.2-A NEON (128-bit)",
        "memory_tdp": "8 GB LPDDR5 (68-102 GB/s) · 7-25W total SoC",
        "narrative": (
            "Low-power edge robotics module capped at 1.73 GHz CPU clock (2.799 "
            "ns/key). Useful as the edge-latency anchor on both CPU and SM 8.7 "
            "embedded CUDA where unified memory alters GPU K* crossover thresholds."
        ),
    },
    "intel-core-i9-11950h": {
        "name": "Intel Core i9-11950H",
        "short_name": "Core i9-11950H",
        "vendor": "Intel",
        "family": "Intel x86-64",
        "segment": "Mobile Workstation Laptop",
        "release_year": 2021,
        "msrp_usd": 556,
        "msrp_label": "~$556",
        "msrp_scope": "1KU Mobile CPU MSRP",
        "architecture": "11th Gen Core (Willow Cove)",
        "process_node": "Intel 10nm SuperFin",
        "cores_spec": "8C / 16T (paired w/ RTX A2000 Laptop GPU)",
        "clock_spec": "2.60 GHz base · 5.00 GHz boost",
        "cache_spec": "48 KiB L1d · 1.25 MiB L2/core · 24 MiB L3",
        "isa_spec": "AVX-512, AVX2, BMI2, VAES",
        "memory_tdp": "DDR4-3200 · 45W TDP",
        "narrative": (
            "Willow Cove mobile workstation CPU (paired with RTX A2000 "
            "Laptop GPU) and one of the rare Intel mobile chips with AVX-512 "
            "enabled. Under Linux powersave EPP it lands at 1.462 ns/key "
            "(3.47 Gkeys/s HashKeys), illustrating mobile thermal/EPP "
            "throttling vs. unlocked desktops."
        ),
    },
    "intel-core-i9-14900k": {
        "name": "Intel Core i9-14900K",
        "short_name": "Core i9-14900K",
        "vendor": "Intel",
        "family": "Intel x86-64",
        "segment": "Flagship Desktop",
        "release_year": 2023,
        "msrp_usd": 589,
        "msrp_label": "~$589",
        "msrp_scope": "Desktop CPU MSRP",
        "architecture": "Raptor Lake Refresh (Raptor Cove + Gracemont)",
        "process_node": "Intel 7 (10nm ESF)",
        "cores_spec": "24C / 32T (8P + 16E)",
        "clock_spec": "3.20 GHz base · 6.00 GHz Thermal Velocity Boost",
        "cache_spec": "48 KiB L1d · 2 MiB L2 (P-core) · 36 MiB L3",
        "isa_spec": "AVX2, BMI2, FMA (no AVX-512)",
        "memory_tdp": "2-ch DDR5-5600+ · 125W base / 253W MTP",
        "narrative": (
            "6.0 GHz Raptor Cove single-core clock plus 2 MiB private L2 pushes "
            "the $589 14900K to 0.426 ns/key (2.35 Gkeys/s, #2 x86-64) in AOT "
            "scalar Mulshrolate2RX—within 2% of an $11,725 EPYC 9575F despite "
            "lacking AVX-512."
        ),
    },
    "intel-xeon-6980p": {
        "name": "Intel Xeon 6980P",
        "short_name": "Xeon 6980P",
        "vendor": "Intel",
        "family": "Intel x86-64",
        "segment": "Flagship Server (Xeon 6)",
        "release_year": 2024,
        "msrp_usd": 17800,
        "msrp_label": "~$17,800",
        "msrp_scope": "1KU Tray CPU MSRP",
        "architecture": "Granite Rapids-AP (Redwood Cove)",
        "process_node": "Intel 3",
        "cores_spec": "128C / 256T per socket (2S = 512T tested)",
        "clock_spec": "2.00 GHz base · 3.90 GHz boost",
        "cache_spec": "48 KiB L1d · 2 MiB L2/core · 504 MiB L3/socket",
        "isa_spec": "AVX-512, AVX2, AMX, BMI2",
        "memory_tdp": "12-ch DDR5-6400 / MRDIMM-8800 · 500W TDP",
        "narrative": (
            "Massive 504 MiB L3 cache per socket and 12-channel DDR5 keep large "
            "multi-million-key tables out of DRAM; single-core 31K lookup runs at "
            "0.640 ns/key (1.56 Gkeys/s) at 3.9 GHz, with strong CompactPilot "
            "31K latency (2.03 ns/key)."
        ),
    },
    "intel-xeon-e5-2698-v4": {
        "name": "Intel Xeon E5-2698 v4",
        "short_name": "Xeon E5-2698 v4",
        "vendor": "Intel",
        "family": "Intel x86-64",
        "segment": "Legacy Server (2016 Anchor)",
        "release_year": 2016,
        "msrp_usd": 3226,
        "msrp_label": "~$3,226",
        "msrp_scope": "2016 1KU Tray CPU MSRP",
        "architecture": "Broadwell-EP",
        "process_node": "Intel 14nm",
        "cores_spec": "20C / 40T per socket",
        "clock_spec": "2.20 GHz base · 3.60 GHz boost",
        "cache_spec": "32 KiB L1d · 256 KiB L2/core · 50 MiB L3",
        "isa_spec": "AVX2, BMI2 (no AVX-512)",
        "memory_tdp": "4-ch DDR4-2400 · 135W TDP",
        "narrative": (
            "The Xeon E5-2698 v4 was paired with V100 GPUs in older "
            "systems. We measured a 3.8x single-thread lookup speedup from 2016 "
            "Broadwell (1.592 ns/key) to 2024 Zen 5 (0.417 ns/key) and an 11x "
            "leap in SIMD HashKeys (2.21 -> 24.18 Gkeys/s)."
        ),
    },
    "intel-xeon-platinum-8568cxl": {
        "name": "Intel Xeon Platinum 8568CXL",
        "short_name": "Xeon 8568CXL",
        "vendor": "Intel",
        "family": "Intel x86-64",
        "segment": "CXL / Enterprise Server",
        "release_year": 2024,
        "msrp_usd": 10000,
        "msrp_label": "~$10,000",
        "msrp_scope": "Est. Custom OEM Tray SKU",
        "architecture": "Emerald Rapids (Raptor Cove)",
        "process_node": "Intel 7",
        "cores_spec": "48C / 96T per socket (2S = 192T tested)",
        "clock_spec": "2.30 GHz base · 4.00 GHz boost",
        "cache_spec": "48 KiB L1d · 2 MiB L2/core · 300 MiB L3/socket",
        "isa_spec": "AVX-512, AVX2, AMX, CXL 1.1",
        "memory_tdp": "8-ch DDR5-5600 + CXL · 350W TDP",
        "narrative": (
            "Emerald Rapids enterprise SKU with 300 MiB L3 and 4.0 GHz boost, "
            "delivering 0.620 ns/key (1.61 Gkeys/s) in RawDog SIMD and 8.48 "
            "Gkeys/s HashKeys."
        ),
    },
    "intel-xeon-platinum-8570": {
        "name": "Intel Xeon Platinum 8570",
        "short_name": "Xeon 8570",
        "vendor": "Intel",
        "family": "Intel x86-64",
        "segment": "Enterprise Server",
        "release_year": 2023,
        "msrp_usd": 9595,
        "msrp_label": "~$9,595",
        "msrp_scope": "1KU Tray CPU MSRP",
        "architecture": "Emerald Rapids (Raptor Cove)",
        "process_node": "Intel 7",
        "cores_spec": "56C / 112T per socket (2S = 224T tested)",
        "clock_spec": "2.10 GHz base · 4.00 GHz boost",
        "cache_spec": "48 KiB L1d · 2 MiB L2/core · 300 MiB L3/socket",
        "isa_spec": "AVX-512, AVX2, AMX, BMI2",
        "memory_tdp": "8-ch DDR5-5600 · 350W TDP",
        "narrative": (
            "Serves as our Intel server SOTA comparison baseline alongside Zen 4 "
            "and Cortex-X925. Reaches 0.587 ns/key (1.70 Gkeys/s) in AOT Rust "
            "inline and 10.91 Gkeys/s HashKeys, with 300 MiB L3 cushioning 10M+ "
            "key tables."
        ),
    },
    "intel-xeon-w-2275": {
        "name": "Intel Xeon W-2275",
        "short_name": "Xeon W-2275",
        "vendor": "Intel",
        "family": "Intel x86-64",
        "segment": "Workstation (2019)",
        "release_year": 2019,
        "msrp_usd": 1112,
        "msrp_label": "~$1,112",
        "msrp_scope": "Workstation CPU MSRP",
        "architecture": "Cascade Lake-W",
        "process_node": "Intel 14nm++",
        "cores_spec": "14C / 28T",
        "clock_spec": "3.30 GHz base · 4.60 GHz boost",
        "cache_spec": "32 KiB L1d · 1 MiB L2/core · 19.25 MiB L3",
        "isa_spec": "AVX-512, AVX2, BMI2",
        "memory_tdp": "4-ch DDR4-2933 · 165W TDP",
        "narrative": (
            "Mid-era Cascade Lake workstation with dual AVX-512 FMA ports and "
            "4.6 GHz boost: hits 0.831 ns/key (1.20 Gkeys/s) and 5.37 Gkeys/s "
            "HashKeys, bridging 2016 Broadwell and 2023+ Emerald/Granite Rapids."
        ),
    },
    "nvidia-grace-neoverse-v2": {
        "name": "NVIDIA Grace (ARM Neoverse-V2)",
        "short_name": "NVIDIA Grace V2",
        "vendor": "NVIDIA / Arm",
        "family": "ARM64",
        "segment": "Datacenter ARM64 Server",
        "release_year": 2023,
        "msrp_usd": 4500,
        "msrp_label": "~$4,500",
        "msrp_scope": "Est. Grace CPU Module (GH200/GB200)",
        "architecture": "ARMv9.0 Neoverse-V2 (Demeter)",
        "process_node": "TSMC 4N",
        "cores_spec": "72C / 72T per socket",
        "clock_spec": "3.40 GHz sustained",
        "cache_spec": "64 KiB L1d · 1 MiB L2/core · 114 MiB L3",
        "isa_spec": "ARMv9 SVE2 (4x128-bit) + NEON",
        "memory_tdp": "480 GB LPDDR5X ECC (512 GB/s) · ~250W",
        "narrative": (
            "Benchmarked across native Linux (0.664 ns/key), Windows 11 ARM64 "
            "(0.676 ns/key), and WSL2 (0.676 ns/key)—proving near-zero OS overhead "
            "for RawDog ARM64 JIT across all three environments while delivering "
            "high memory bandwidth for multi-core CompactPilot solving."
        ),
    },
}

GPU_PROFILES: dict[str, dict[str, Any]] = {
    "nvidia-v100": {
        "name": "NVIDIA Tesla V100",
        "short_name": "V100",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Datacenter GPU (Volta)",
        "release_year": 2017,
        "msrp_usd": 9000,
        "msrp_label": "~$9,000",
        "msrp_scope": "Launch Datacenter GPU MSRP",
        "architecture": "Volta (GV100 · SM 7.0)",
        "process_node": "TSMC 12nm FFN",
        "cores_spec": "80 SMs · 5,120 FP32 CUDA Cores",
        "clock_spec": "1.38-1.53 GHz boost",
        "cache_spec": "128 KiB L1/SMEM per SM · 6 MiB L2",
        "isa_spec": "PTX / SASS SM 7.0 · Independent Thread Scheduling",
        "memory_tdp": "16/32 GB HBM2 (900 GB/s) · 250-300W",
        "narrative": (
            "Volta builds the 10M-key CompactPilot index at 167.9 Mkeys/s and "
            "probes at 42.42 Gprobes/s. This GPU exposes no persisting L2 capacity, "
            "so only the normal 100M-key probe is available."
        ),
    },
    "nvidia-rtx-a2000-laptop": {
        "name": "NVIDIA RTX A2000 Laptop GPU",
        "short_name": "RTX A2000 Laptop",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Mobile Workstation Laptop GPU (Ampere)",
        "release_year": 2021,
        "msrp_usd": 1799,
        "msrp_label": "~$1,799",
        "msrp_scope": "Est. Mobile Workstation Laptop MSRP",
        "architecture": "Ampere Mobile (GA107 · SM 8.6)",
        "process_node": "Samsung 8nm",
        "cores_spec": "20 SMs · 2,560 CUDA Cores (paired w/ Core i9-11950H)",
        "clock_spec": "1.36 GHz boost",
        "cache_spec": "128 KiB L1/SMEM per SM · 2 MiB L2",
        "isa_spec": "PTX / SASS SM 8.6",
        "memory_tdp": "4 GB GDDR6 (192 GB/s) · 35-95W Laptop",
        "narrative": (
            "The 1M-key index fits in the 2 MiB L2. Resident lookup drops from "
            "11.48 to 1.67 Gprobes/s as the index grows to 50M keys. All three "
            "device builds fit in 4 GB of VRAM."
        ),
    },
    "nvidia-rtx-a6000": {
        "name": "NVIDIA RTX A6000",
        "short_name": "RTX A6000",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Workstation GPU (Ampere)",
        "release_year": 2020,
        "msrp_usd": 4650,
        "msrp_label": "~$4,650",
        "msrp_scope": "Workstation GPU MSRP",
        "architecture": "Ampere (GA102 · SM 8.6)",
        "process_node": "Samsung 8nm",
        "cores_spec": "84 SMs · 10,752 CUDA Cores",
        "clock_spec": "1.80 GHz boost",
        "cache_spec": "128 KiB L1/SMEM per SM · 6 MiB L2",
        "isa_spec": "PTX / SASS SM 8.6",
        "memory_tdp": "48 GB GDDR6 ECC (768 GB/s) · 300W",
        "narrative": (
            "At 10M keys, Link64 and peeling take nearly the same solver time. The "
            "3.2 MiB CompactPilot index fits in the 6 MiB L2 and delivers 46.55 "
            "Gprobes/s. At 50M keys it exceeds L2 and delivers 11.99 Gprobes/s."
        ),
    },
    "nvidia-jetson-orin": {
        "name": "NVIDIA Jetson Orin",
        "short_name": "Jetson Orin",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Embedded GPU (Orin Nano 8 GB)",
        "release_year": 2023,
        "msrp_usd": 249,
        "msrp_label": "$249",
        "msrp_scope": "Orin Nano Super developer kit (2024 refresh)",
        "architecture": "Ampere (SM 8.7)",
        "process_node": "Samsung 8nm",
        "cores_spec": "8 SMs · 1,024 CUDA cores",
        "clock_spec": "Up to 1.02 GHz in Super mode",
        "cache_spec": "2 MiB L2",
        "isa_spec": "PTX / SASS SM 8.7 · shared system memory",
        "memory_tdp": "8 GB LPDDR5 (up to 102 GB/s) · 7-25W module",
        "narrative": (
            "The GPU and six Cortex-A78AE CPU cores share 8 GB of LPDDR5. "
            "A packed CompactPilot index grows from about 326 KiB at 1M "
            "keys to 3.2 MiB at 10M, exceeding the 2 MiB GPU L2. Probe "
            "throughput falls from 4.26 to 1.09 Gprobes/s."
        ),
    },
    "nvidia-h100": {
        "name": "NVIDIA H100 80GB (SXM / PCIe)",
        "short_name": "H100",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Datacenter GPU (SXM and PCIe)",
        "release_year": 2022,
        "msrp_usd": 25000,
        "msrp_label": "~$25,000",
        "msrp_scope": "Estimated price per SXM module",
        "architecture": "Hopper (GH100 · SM 9.0)",
        "process_node": "TSMC 4N",
        "cores_spec": "SXM 132 SMs (16,896 cores) · PCIe 114 SMs (14,592 cores)",
        "clock_spec": "SXM up to 1.98 GHz",
        "cache_spec": "256 KiB L1/SMEM per SM · 50 MiB L2",
        "isa_spec": "PTX / SASS SM 9.0 · Tensor Memory Accelerator",
        "memory_tdp": "SXM 80 GB HBM3 (3.35 TB/s, up to 700W) · PCIe 80 GB HBM2e",
        "narrative": (
            "The SXM GPU builds a 50M-key CompactPilot index at "
            "736.8 Mkeys/s and probes it at 108.1 Gprobes/s. Historical "
            "runtime rows used a 60 MiB L2 device. The 10M dictionary "
            "comparison used an H100 PCIe."
        ),
    },
    "nvidia-gb10": {
        "name": "NVIDIA GB10 GPU",
        "short_name": "GB10",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Desktop AI UMA GPU (Blackwell)",
        "release_year": 2025,
        "msrp_usd": 3999,
        "msrp_label": "~$3,999",
        "msrp_scope": "GB10 System MSRP",
        "architecture": "Blackwell Integrated (SM 12.1)",
        "process_node": "TSMC 3nm",
        "cores_spec": "48 SMs · 6,144 CUDA Cores (paired w/ 20C Arm CPU)",
        "clock_spec": "~2.4 GHz boost",
        "cache_spec": "Blackwell SMEM · 24 MiB L2 · 128 GiB Coherent UMA",
        "isa_spec": "PTX / SASS SM 12.1 · Zero-Copy Unified Memory",
        "memory_tdp": "128 GiB LPDDR5X UMA (273 GB/s) · ~170W system",
        "narrative": (
            "The GPU shares memory with 20 Arm cores. Device construction peaks at "
            "254.6 Mkeys/s on the 1M-key case. At 100M keys the packed index alone "
            "exceeds the 24 MiB L2."
        ),
    },
    "nvidia-n1x-gpu": {
        "name": "NVIDIA RTX N1X Laptop GPU",
        "short_name": "RTX N1X",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "AI Laptop UMA GPU (Blackwell)",
        "release_year": 2026,
        "msrp_usd": 2499,
        "msrp_label": "~$2,499",
        "msrp_scope": "Est. N1X Creator Laptop MSRP",
        "architecture": "Blackwell Integrated Laptop (SM 12.1)",
        "process_node": "TSMC 3nm",
        "cores_spec": "48 SMs · 6,144 CUDA Cores (paired w/ 20C Arm CPU)",
        "clock_spec": "~2.4 GHz boost",
        "cache_spec": "Blackwell SMEM · 24 MiB L2 · 128 GiB Coherent UMA",
        "isa_spec": "PTX / SASS SM 12.1 · Windows 11 ARM64 UMA",
        "memory_tdp": "128 GiB LPDDR5X-9400 UMA · 45-80W laptop SoC",
        "narrative": (
            "The integrated GPU shares 128 GiB of LPDDR5X with the Arm CPU. Under "
            "Windows on Arm, CompactPilot builds at 129.9 Mkeys/s for 1M keys and "
            "167 Mkeys/s for 50M keys. The smaller index probes faster."
        ),
    },
    "nvidia-rtx-5070": {
        "name": "NVIDIA GeForce RTX 5070",
        "short_name": "RTX 5070",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Mid-Range Consumer GPU (Blackwell)",
        "release_year": 2025,
        "msrp_usd": 549,
        "msrp_label": "~$549",
        "msrp_scope": "Founders Edition GPU MSRP",
        "architecture": "Blackwell (GB205 · SM 12.0)",
        "process_node": "TSMC 4NP",
        "cores_spec": "48 SMs · 6,144 CUDA Cores",
        "clock_spec": "2.51 GHz boost",
        "cache_spec": "128 KiB L1/SMEM per SM · 48 MiB L2",
        "isa_spec": "PTX / SASS SM 12.0",
        "memory_tdp": "12 GB GDDR7 (672 GB/s) · 250W",
        "narrative": (
            "The 50M-key CompactPilot index occupies about 16 MiB, a third of the "
            "48 MiB L2. Resident lookup stays between 47 and 51 Gprobes/s from 1M "
            "to 50M keys."
        ),
    },
    "nvidia-rtx-5080": {
        "name": "NVIDIA GeForce RTX 5080",
        "short_name": "RTX 5080",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Consumer Flagship GPU (Blackwell)",
        "release_year": 2025,
        "msrp_usd": 999,
        "msrp_label": "~$999",
        "msrp_scope": "Founders Edition GPU MSRP",
        "architecture": "Blackwell (GB203 · SM 12.0)",
        "process_node": "TSMC 4NP",
        "cores_spec": "84 SMs · 10,752 CUDA Cores",
        "clock_spec": "2.62 GHz boost",
        "cache_spec": "128 KiB L1/SMEM per SM · 64 MiB L2",
        "isa_spec": "PTX / SASS SM 12.0",
        "memory_tdp": "16 GB GDDR7 (960 GB/s) · 360W",
        "narrative": (
            "This card builds the 50M-key CompactPilot index at 605 Mkeys/s. The "
            "separate checked lookup study measures how many queries amortize setup "
            "compared with cuco::static_map."
        ),
    },
    "nvidia-rtx-5090": {
        "name": "NVIDIA GeForce RTX 5090",
        "short_name": "RTX 5090",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Consumer Halo GPU (Blackwell)",
        "release_year": 2025,
        "msrp_usd": 1999,
        "msrp_label": "~$1,999",
        "msrp_scope": "Founders Edition GPU MSRP",
        "architecture": "Blackwell (GB202 · SM 12.0)",
        "process_node": "TSMC 4NP",
        "cores_spec": "170 SMs · 21,760 CUDA Cores",
        "clock_spec": "2.41 GHz boost",
        "cache_spec": "128 KiB L1/SMEM per SM · 96 MiB L2",
        "isa_spec": "PTX / SASS SM 12.0",
        "memory_tdp": "32 GB GDDR7 (1,792 GB/s) · 575W",
        "narrative": (
            "Construction rises from 339.5 Mkeys/s at 1M keys to 612 Mkeys/s at "
            "10M. The 96 MiB L2 also accommodates the 50M-key index, which probes "
            "at 92.25 Gprobes/s."
        ),
    },
    "nvidia-rtx-pro-6000-blackwell": {
        "name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        "short_name": "RTX PRO 6000",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Workstation GPU",
        "release_year": 2025,
        "msrp_usd": 8565,
        "msrp_label": "~$8,565",
        "msrp_scope": "Single-board US launch listing",
        "architecture": "Blackwell (GB202 · SM 12.0)",
        "process_node": "TSMC 4NP",
        "cores_spec": "188 SMs · 24,064 CUDA cores",
        "clock_spec": "2.62 GHz boost",
        "cache_spec": "128 KiB L1/SMEM per SM · 128 MiB L2",
        "isa_spec": "PTX / SASS SM 12.0 · PCIe 5.0 x16",
        "memory_tdp": "96 GB GDDR7 ECC (1,792 GB/s) · 600W",
        "narrative": (
            "A single die provides 128 MiB of L2, enough for the 100M-key "
            "CompactPilot index. The persistence experiment tests whether "
            "reserving cache for its pilot data helps while the probe "
            "stream competes for the same cache."
        ),
    },
    "nvidia-b200": {
        "name": "NVIDIA B200",
        "short_name": "B200",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Datacenter AI GPU (Blackwell)",
        "release_year": 2024,
        "msrp_usd": 35000,
        "msrp_label": "~$35,000",
        "msrp_scope": "Est. HGX GPU Module",
        "architecture": "Blackwell (SM 10.0)",
        "process_node": "TSMC 4NP (dual-die NV-HBI)",
        "cores_spec": "148 SMs · 18,944 CUDA Cores",
        "clock_spec": "~1.84 GHz boost",
        "cache_spec": "256 KiB SMEM/L1 per SM · 126.5 MiB L2",
        "isa_spec": "PTX / SASS SM 10.0 · 10 TB/s die-to-die",
        "memory_tdp": "180-192 GB HBM3e (8.0 TB/s) · 1,000W",
        "narrative": (
            "The two GPU dies expose one CUDA device. A 10M-key CompactPilot build "
            "reaches 990.5 Mkeys/s. The Link64 tests compare placement strategies "
            "separately from this build."
        ),
    },
    "nvidia-gb200": {
        "name": "NVIDIA GB200 Grace Blackwell",
        "short_name": "GB200",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Rack-Scale Superchip",
        "release_year": 2024,
        "msrp_usd": 65000,
        "msrp_label": "~$65,000",
        "msrp_scope": "Est. Superchip Module (2x B200 + Grace)",
        "architecture": "Blackwell (SM 10.0) + Grace NVLink-C2C",
        "process_node": "TSMC 4NP",
        "cores_spec": "152 SMs per GPU · 2 GPUs + 72-core Grace CPU",
        "clock_spec": "~1.84 GHz GPU · 900 GB/s NVLink-C2C",
        "cache_spec": "129.25 MiB L2 per tested GPU · coherent host memory",
        "isa_spec": "PTX / SASS SM 10.0 · NVLink-C2C",
        "memory_tdp": "192 GB HBM3e/GPU (8.0 TB/s) · 1,200W/GPU",
        "narrative": (
            "NVLink-C2C connects the Grace CPU to two Blackwell GPUs. The per-GPU "
            "10M-key CompactPilot build exceeds one billion keys/s with inputs "
            "already resident. Host transfers are timed separately in Link64."
        ),
    },
    "nvidia-b300": {
        "name": "NVIDIA B300 (Blackwell Ultra)",
        "short_name": "B300",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Datacenter Flagship GPU",
        "release_year": 2025,
        "msrp_usd": 40000,
        "msrp_label": "~$40,000",
        "msrp_scope": "Est. HGX Ultra GPU Module",
        "architecture": "Blackwell Ultra (SM 10.3)",
        "process_node": "TSMC 4NP",
        "cores_spec": "148 SMs · Blackwell Ultra Dual-Die",
        "clock_spec": "~2.0+ GHz boost",
        "cache_spec": "256 KiB SMEM/L1 per SM · 126.5 MiB L2",
        "isa_spec": "PTX / SASS SM 10.3",
        "memory_tdp": "288 GB HBM3e (8.0 TB/s) · 1,100W",
        "narrative": (
            "A single B300 builds the 10M-key CompactPilot index at 1,005.3 "
            "Mkeys/s. The separate eight-GPU Chm02 benchmark measures parallel seed "
            "search across a whole node."
        ),
    },
    "nvidia-gb300": {
        "name": "NVIDIA GB300 Grace Blackwell Ultra",
        "short_name": "GB300",
        "vendor": "NVIDIA",
        "family": "NVIDIA GPU",
        "segment": "Flagship Rack Superchip",
        "release_year": 2025,
        "msrp_usd": 75000,
        "msrp_label": "~$75,000",
        "msrp_scope": "Est. Superchip Module (2x B300 + Grace)",
        "architecture": "Blackwell Ultra (SM 10.3) + Grace NVLink-C2C",
        "process_node": "TSMC 4NP",
        "cores_spec": "152 SMs per GPU · 2 GPUs + 72-core Grace CPU",
        "clock_spec": "~2.0+ GHz GPU · 900 GB/s NVLink-C2C",
        "cache_spec": "115.5 MiB L2 on the tested Linux GPU",
        "isa_spec": "PTX / SASS SM 10.3 · NVLink-C2C",
        "memory_tdp": "288 GB HBM3e/GPU (8.0 TB/s) · 1,400W/GPU",
        "narrative": (
            "The Linux GPU builds the 10M-key CompactPilot index at 1,043.1 "
            "Mkeys/s. The workstation WSL2 measurements are a separate run. The "
            "24M-row join study compares lookup rates at different memory budgets."
        ),
    },
}


# Labels shared by CPU and GPU charts resolve within the requested kind.
# The workstation run is a second observation of the same GB300 model.
_ALIASES: dict[str, tuple[str, ...]] = {
    "amd-epyc-9575f": ("2x EPYC 9575F Turin",),
    "amd-threadripper-pro-7975wx": (
        "zen4",
        "AMD Zen 4",
        "AMD Threadripper PRO 7975WX",
        "AMD Threadripper PRO 7975WX (Zen 4)",
    ),
    "amd-ryzen-9-7950x3d-freq": (
        "AMD Ryzen 9 7950X3D (Frequency CCD)",
        "Ryzen 9 7950X3D (Freq CCD)",
    ),
    "amd-ryzen-9-7950x3d-vcache": (
        "AMD Ryzen 9 7950X3D (3D V-Cache CCD)",
        "Ryzen 9 7950X3D (3D V-Cache)",
    ),
    "intel-xeon-platinum-8570": ("xeon", "2x Xeon Platinum 8570"),
    "arm-cortex-x925-gb10": (
        "x925",
        "GB10",
        "Cortex-X925",
        "Arm Cortex-X925",
        "Arm Cortex-X925 (GB10)",
        "Cortex-X925 (SVE2)",
    ),
    "arm-cortex-x925-n1x": ("N1X", "NVIDIA RTX N1X"),
    "arm-cortex-a76-bcm2712": ("Arm Cortex-A76 (BCM2712)",),
    "arm-cortex-a78ae-orin": (
        "Arm Cortex-A78AE (Jetson Orin)",
        "NVIDIA Jetson Orin",
        "Jetson Orin",
    ),
    "nvidia-grace-neoverse-v2": (
        "NVIDIA Grace Neoverse-V2",
        "1x NVIDIA Grace",
        "2x NVIDIA Grace",
    ),
    "nvidia-v100": ("NVIDIA Tesla V100 32GB",),
    "nvidia-h100": (
        "NVIDIA H100 80GB HBM3",
        "nvidia-h100-pcie",
        "NVIDIA H100 PCIe",
        "H100 PCIe",
        "H100 80GB HBM3",
    ),
    "nvidia-gb10": ("NVIDIA GB10",),
    "nvidia-n1x-gpu": ("N1X",),
    "nvidia-rtx-pro-6000-blackwell": (
        "RTX PRO 6000 Blackwell",
        "NVIDIA RTX PRO 6000 Blackwell",
    ),
    "nvidia-b300": ("Blackwell B300", "NVIDIA B300", "NVIDIA B300 SXM6 AC"),
    "nvidia-gb200": ("NVIDIA GB200",),
    "nvidia-gb300": (
        "NVIDIA GB300",
        "NVIDIA GB300 (Linux ARM64)",
        "GB300 (Linux ARM64)",
        "nvidia-gb300-workstation",
        "NVIDIA GB300 (Workstation WSL2)",
        "GB300 (Workstation WSL2)",
        "GB300 (WSL2)",
    ),
}


def _aliases(hw_id: str, profile: dict[str, Any]) -> list[str]:
    labels = (hw_id, profile["name"], profile["short_name"], *_ALIASES.get(hw_id, ()))
    return list(dict.fromkeys(labels))


GPU_NAME_TO_ID = {
    label: hw_id
    for hw_id, profile in GPU_PROFILES.items()
    for label in _aliases(hw_id, profile)
}


def _fmt_bytes(val: Any) -> str:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return ""
    if n <= 0:
        return ""
    if n >= 1024 * 1024:
        mb = n / (1024 * 1024)
        return f"{mb:.0f} MiB" if abs(mb - round(mb)) < 0.05 else f"{mb:.1f} MiB"
    if n >= 1024:
        return f"{n // 1024} KiB"
    return f"{n} B"


def _live_cache_str(hw: dict[str, Any]) -> str:
    parts = []
    for key, lbl in (
        ("l1d_cache_bytes", "L1d"),
        ("l2_cache_bytes", "L2"),
        ("l3_cache_bytes", "L3"),
    ):
        txt = _fmt_bytes(hw.get(key))
        if txt:
            parts.append(f"{txt} {lbl}")
    return " · ".join(parts)


def build_hardware_catalog(
    leaderboard: list[dict[str, Any]],
    hw_meta_by_slug: dict[str, dict[str, Any]],
    gpu_fleet: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build unified CPU + GPU hardware catalog enriched with live metrics."""
    catalog: dict[str, dict[str, Any]] = {}

    # SOTA-only CPUs have no 31K leaderboard metrics.
    best_lb_by_slug: dict[str, dict[str, Any]] = {slug: {} for slug in CPU_PROFILES}
    oses_by_slug: dict[str, list[str]] = {}
    for row in leaderboard:
        slug = str(row.get("platform_slug", ""))
        if not slug:
            continue
        os_name = str(row.get("os", ""))
        oses_by_slug.setdefault(slug, [])
        if os_name and os_name not in oses_by_slug[slug]:
            oses_by_slug[slug].append(os_name)
        cur = best_lb_by_slug.get(slug)
        if not cur or (row.get("best_ns") or 999) < (cur.get("best_ns") or 999):
            best_lb_by_slug[slug] = row

    for slug, lb in best_lb_by_slug.items():
        base = CPU_PROFILES.get(slug, {})
        hw = hw_meta_by_slug.get(slug, {})
        live_cache = _live_cache_str(hw)
        live_mhz = hw.get("max_clock_mhz")
        clock_obs = f"{float(live_mhz) / 1000.0:.2f} GHz observed" if live_mhz else ""
        mem_obs = lb.get("memory_summary") or ""

        catalog[slug] = {
            "id": slug,
            "kind": "cpu",
            "name": base.get("name") or lb.get("cpu_model") or slug,
            "short_name": base.get("short_name") or lb.get("cpu_model") or slug,
            "vendor": base.get("vendor") or "",
            "family": base.get("family") or lb.get("family") or "",
            "segment": base.get("segment") or "CPU",
            "release_year": base.get("release_year"),
            "msrp_usd": base.get("msrp_usd"),
            "msrp_label": base.get("msrp_label") or "\u2014",
            "msrp_scope": base.get("msrp_scope") or "Approx. Launch MSRP",
            "architecture": (
                base.get("architecture") or hw.get("microarchitecture") or ""
            ),
            "process_node": base.get("process_node") or "",
            "cores_spec": base.get("cores_spec") or "",
            "clock_spec": base.get("clock_spec") or clock_obs,
            "cache_spec": base.get("cache_spec") or live_cache,
            "observed_cache": live_cache,
            "observed_clock": clock_obs,
            "observed_memory": mem_obs,
            "isa_spec": base.get("isa_spec") or lb.get("best_isa") or "",
            "memory_tdp": base.get("memory_tdp") or mem_obs,
            "tested_oses": oses_by_slug.get(slug, []),
            "narrative": base.get("narrative") or "",
            "best_ns": lb.get("best_ns"),
            "best_gkeys_s": lb.get("best_gkeys_s"),
            "best_tier": lb.get("best_tier"),
            "best_hash": lb.get("best_hash"),
            "jit_warm_us": lb.get("jit_warm_us"),
            "hk_best_gkeys_s": lb.get("hk_best_gkeys_s"),
            "hk_best_isa": lb.get("hk_best_isa"),
            "pilot_31k_ns": lb.get("pilot_31k_ns"),
        }

    # Share peak rates across all runs of a model.
    gpu_stats: dict[str, dict[str, Any]] = {}
    for row in gpu_fleet:
        label = str(row.get("hw_id") or row.get("gpu") or "")
        gid = GPU_NAME_TO_ID.get(label, label)
        st = gpu_stats.setdefault(
            gid, {"best_build_mkeys_s": None, "best_probe_gprobes_s": None}
        )
        b = row.get("build_mkeys_s")
        p = row.get("probe_gprobes_s")
        if b is not None and (
            st["best_build_mkeys_s"] is None or b > st["best_build_mkeys_s"]
        ):
            st["best_build_mkeys_s"] = b
        if p is not None and (
            st["best_probe_gprobes_s"] is None or p > st["best_probe_gprobes_s"]
        ):
            st["best_probe_gprobes_s"] = p

    for gid, base in GPU_PROFILES.items():
        st = gpu_stats.get(gid, {})
        catalog[gid] = {
            "id": gid,
            "kind": "gpu",
            "name": base["name"],
            "short_name": base["short_name"],
            "vendor": base["vendor"],
            "family": base["family"],
            "segment": base["segment"],
            "release_year": base["release_year"],
            "msrp_usd": base["msrp_usd"],
            "msrp_label": base["msrp_label"],
            "msrp_scope": base["msrp_scope"],
            "architecture": base["architecture"],
            "process_node": base["process_node"],
            "cores_spec": base["cores_spec"],
            "clock_spec": base["clock_spec"],
            "cache_spec": base["cache_spec"],
            "isa_spec": base["isa_spec"],
            "memory_tdp": base["memory_tdp"],
            "narrative": base["narrative"],
            "best_build_mkeys_s": st.get("best_build_mkeys_s"),
            "best_probe_gprobes_s": st.get("best_probe_gprobes_s"),
        }

    for hw_id, entry in catalog.items():
        aliases = _aliases(hw_id, entry)
        model = best_lb_by_slug.get(hw_id, {}).get("cpu_model")
        if model and model not in aliases:
            aliases.append(model)
        entry["aliases"] = aliases

    return catalog
