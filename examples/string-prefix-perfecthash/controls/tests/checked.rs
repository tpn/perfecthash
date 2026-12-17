// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

use std::{fs, process};

#[test]
fn checked_streams() {
    let directory = tempfile::tempdir().unwrap();
    let keys = directory.path().join("keys.txt");
    let queries = directory.path().join("queries.tsv");
    let run = |mode: &str| {
        process::Command::new(env!("CARGO_BIN_EXE_ph-string-controls"))
            .arg(&keys)
            .arg(&queries)
            .arg(mode)
            .env("RAYON_NUM_THREADS", "1")
            .output()
            .unwrap()
    };
    let check = |mode: &str, expected: &[&str]| {
        let output = run(mode);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let csv = String::from_utf8(output.stdout).unwrap();
        assert_eq!(csv.lines().count(), 7 * expected.len());
        for method in expected {
            let rows = csv
                .lines()
                .filter(|row| row.starts_with(&format!("{method},")));
            assert_eq!(rows.count(), 7);
        }
    };

    // The unqueried duplicate must fail before either control emits a row.
    fs::write(&keys, b"a\nb\nb\n").unwrap();
    fs::write(&queries, b"0\ta\n").unwrap();
    for mode in ["exact", "longest"] {
        let output = run(mode);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("duplicate key"));
    }

    // Equal-length nonmembers must fail even when their slots are occupied.
    let members: String = (0..16).map(|i| format!("key-{i:04}\n")).collect();
    fs::write(&keys, members).unwrap();
    let probes: String = (0..4096)
        .map(|i| {
            let id = if i < 16 { i } else { u32::MAX };
            format!("{id}\tkey-{i:04}\n")
        })
        .collect();
    fs::write(&queries, probes).unwrap();
    check("exact", &["ptrhash_gxhash"]);

    fs::write(&keys, b"abcd\na\nabc\nb\n").unwrap();
    fs::write(
        &queries,
        b"0\tabcde\n2\tabc!\n1\tab\n4294967295\txabcd\n3\tba\n",
    )
    .unwrap();
    check("longest", &["aho_corasick", "zerotrie_ascii"]);

    for ending in ["", "\n", "\r\n"] {
        fs::write(&queries, format!("1\ta{ending}")).unwrap();
        check("longest", &["aho_corasick", "zerotrie_ascii"]);
    }
    for invalid in ["1\ta\r", "+1\ta\n"] {
        fs::write(&queries, invalid).unwrap();
        let output = run("longest");
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
    }
    fs::write(&keys, b"a\nb\r").unwrap();
    fs::write(&queries, b"0\ta\n").unwrap();
    let output = run("longest");
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    fs::write(&keys, b"abcd\na\nabc\nb\n").unwrap();

    // Deliberately supply the ID of "a" instead of "abcd".
    fs::write(&queries, b"1\tabcde\n").unwrap();
    let output = run("longest");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(stderr.contains("query 0: expected 1, got 0"), "{stderr}");
}
