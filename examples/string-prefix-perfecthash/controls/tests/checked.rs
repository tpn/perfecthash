// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

use std::{env, fs, process};

#[test]
fn checked_streams() {
    let directory = env::temp_dir().join(format!("ph-string-test-{}", process::id()));
    fs::create_dir(&directory).unwrap();
    let keys = directory.join("keys.txt");
    let queries = directory.join("queries.tsv");
    let check = |mode: &str, expected: &[&str]| {
        let output = process::Command::new(env!("CARGO_BIN_EXE_ph-string-controls"))
            .arg(&keys)
            .arg(&queries)
            .arg(mode)
            .env("RAYON_NUM_THREADS", "1")
            .output()
            .unwrap();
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
    fs::remove_file(&keys).unwrap();
    fs::remove_file(&queries).unwrap();
    fs::remove_dir(&directory).unwrap();
}
