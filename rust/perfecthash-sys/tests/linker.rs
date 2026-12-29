// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

// Also used by build.rs. Keep link failures distinct from a compiler
// driver or linker refusing the optional dependency report.
pub fn unsupported_dependency_flag(error: &str) -> bool {
    error.lines().any(|line| {
        let line = line.to_lowercase();
        (line.contains("dependency-file") || line.contains("-xlinker"))
            && [
                "unknown argument",
                "unknown option",
                "unknown command line option",
                "unrecognized option",
                "unrecognized command-line option",
                "unsupported option",
                "not recognized",
                "invalid option",
            ]
            .iter()
            .any(|msg| line.contains(msg))
    })
}

#[test]
fn dependency_diagnostics() {
    for message in [
        "ld: unrecognized option '--dependency-file=inputs.d'",
        "rust-lld: error: unknown argument '--dependency-file=inputs.d'",
        "mold: fatal: unknown command line option: --dependency-file=inputs.d",
        "cc: error: unsupported option '-Xlinker'",
    ] {
        assert!(unsupported_dependency_flag(message));
    }
    assert!(!unsupported_dependency_flag(
        "= note: cc -L/lib/rustlib/x86_64-unknown-linux-gnu/lib -Xlinker --dependency-file=inputs.d\nld: undefined symbol: RtlCopyPages_AVX2"
    ));
    // A newer header with a batch-only library must fail the link probe.
    assert!(!unsupported_dependency_flag(
        "rust-lld: error: undefined symbol: PhOnlineJitIndex128\n>>> did you mean: PhOnlineJitIndex128Batch"
    ));
}
