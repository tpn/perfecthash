// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause OR Apache-2.0

// Cargo cfgs are crate-local. Mirror the header probes published via
// perfecthash-sys's links = "PerfectHashOnlineCore" metadata.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for name in [
        "perfecthash_index128",
        "perfecthash_index128_batch",
        "perfecthash_pilot_aes",
        "perfecthash_cache_skew",
        "perfecthash_large_pages",
        "perfecthash_fast_range_options",
        "perfecthash_streaming",
    ] {
        println!("cargo:rustc-check-cfg=cfg({name})");
        let key = format!("DEP_PERFECTHASHONLINECORE_{}", name.to_ascii_uppercase());
        if std::env::var(key).as_deref() == Ok("1") {
            println!("cargo:rustc-cfg={name}");
        }
    }
}
