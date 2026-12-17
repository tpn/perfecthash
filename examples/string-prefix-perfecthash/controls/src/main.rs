// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

use aho_corasick::{AhoCorasick, Anchored, Input, MatchKind, StartKind};
use ptr_hash::{bucket_fn::Linear, hash::Hasher, DefaultPtrHash, PtrHashParams};
use std::fs::File;
use std::hint::black_box;
use std::io::Read;
use std::mem::{size_of, size_of_val};
use std::time::Instant;
use std::{env, io};
use zerotrie::ZeroTrieSimpleAscii;

const MISS: u32 = u32::MAX;

// Count cycles in user mode for the calling thread. The perf_event_attr
// version 0 layout below applies to these two little-endian Linux ABIs.
fn open_cycles() -> Option<File> {
    #[cfg(all(
        target_os = "linux",
        target_endian = "little",
        target_pointer_width = "64",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::os::fd::FromRawFd;
        #[cfg(target_arch = "x86_64")]
        const PERF_EVENT_OPEN: i64 = 298;
        #[cfg(target_arch = "aarch64")]
        const PERF_EVENT_OPEN: i64 = 241;
        unsafe extern "C" {
            fn syscall(number: i64, ...) -> i64;
        }
        let mut attr = [0u64; 8]; // PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES
        attr[0] = 64 << 32; // size
        attr[4] = 3; // include time enabled and time running
        attr[5] = (1 << 5) | (1 << 6); // exclude kernel and hypervisor
                                       // SAFETY: attr spans 64 initialized writable bytes. The remaining
                                       // arguments select this thread, any CPU, no group, and FD_CLOEXEC.
        let fd = unsafe { syscall(PERF_EVENT_OPEN, attr.as_mut_ptr(), 0i64, -1i64, -1i64, 8i64) };
        if fd >= 0 {
            // SAFETY: perf_event_open returned a new descriptor we own.
            return Some(unsafe { File::from_raw_fd(fd as i32) });
        }
    }
    None
}

fn snapshot(counter: &mut Option<File>) -> Option<[u64; 3]> {
    let mut bytes = [0u8; 24];
    if counter.as_mut()?.read(&mut bytes).ok()? != bytes.len() {
        return None;
    }
    Some(std::array::from_fn(|i| {
        u64::from_ne_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap())
    }))
}

struct Batch<'a> {
    queries: Vec<&'a [u8]>,
    expected: Vec<u32>,
}

impl Batch<'_> {
    fn measure(
        &self,
        method: &str,
        setup_ns: u128,
        resident: usize,
        lookup: impl Fn(&[u8]) -> u32,
    ) {
        let mut output = vec![MISS; self.queries.len()];
        let mut counter = open_cycles();
        for pass in 0..9 {
            let before = snapshot(&mut counter);
            let start = Instant::now();
            for (slot, query) in output.iter_mut().zip(black_box(&self.queries)) {
                *slot = lookup(query);
            }
            black_box(&output);
            let pass_ns = start.elapsed().as_nanos();
            let after = snapshot(&mut counter);
            if let Some(i) = output.iter().zip(&self.expected).position(|(a, b)| a != b) {
                panic!(
                    "{method} query {i}: expected {}, got {}",
                    self.expected[i], output[i]
                );
            }
            if pass >= 2 {
                // Discard unavailable or multiplexed counts instead of scaling.
                let cycles = match (before, after) {
                    (Some([c, e, r]), Some([c2, e2, r2]))
                        if c2 >= c && e2 > e && r2 > r && e2 - e == r2 - r =>
                    {
                        (c2 - c).to_string()
                    }
                    _ => String::new(),
                };
                let checksum: u64 = output.iter().map(|&id| u64::from(id)).sum();
                let rep = pass - 2;
                println!("{method},{setup_ns},{resident},{rep},{pass_ns},{cycles},{checksum}");
            }
        }
    }
}

#[derive(Clone)]
struct Gx;

impl<'a> Hasher<&'a [u8]> for Gx {
    type H = u64;

    #[inline]
    fn hash(key: &&'a [u8], seed: u64) -> u64 {
        gxhash::gxhash64(key, seed as i64)
    }
}

#[derive(Clone, Copy)]
struct Slot {
    offset: u32,
    length: u32,
    id: u32,
}

fn exact(keys: &[&[u8]], bytes: usize, batch: &Batch<'_>) {
    let start = Instant::now();
    let mut params = PtrHashParams::default_fast();
    params.remap = false;
    let mph = DefaultPtrHash::<Gx, &[u8], Linear>::try_new(keys, params)
        .expect("PtrHash construction failed");
    let mut arena = Vec::with_capacity(bytes);
    let vacant = Slot {
        offset: 0,
        length: 0,
        id: MISS,
    };
    let mut slots = vec![vacant; mph.max_index()];
    for (id, key) in keys.iter().enumerate() {
        let slot = &mut slots[mph.index_no_remap(key)];
        assert_eq!(slot.id, MISS, "collision in PtrHash placement");
        *slot = Slot {
            offset: arena.len() as u32,
            length: key.len() as u32,
            id: id as u32,
        };
        arena.extend_from_slice(key);
    }
    let setup_ns = start.elapsed().as_nanos();
    let (pilot, remap) = mph.bits_per_element();
    let index_bytes = ((pilot + remap) * keys.len() as f64 / 8.0).round() as usize;
    let resident = size_of_val(&mph)
        + index_bytes
        + size_of_val(&slots)
        + slots.capacity() * size_of::<Slot>()
        + size_of_val(&arena)
        + arena.capacity();
    batch.measure("ptrhash_gxhash", setup_ns, resident, |query| {
        let slot = slots[mph.index_no_remap(&query)];
        let offset = slot.offset as usize;
        if slot.id != MISS
            && slot.length as usize == query.len()
            && &arena[offset..offset + query.len()] == query
        {
            slot.id
        } else {
            MISS
        }
    });
}

fn aho(keys: &[&[u8]], batch: &Batch<'_>) {
    let start = Instant::now();
    let ac = AhoCorasick::builder()
        .start_kind(StartKind::Anchored)
        .match_kind(MatchKind::LeftmostLongest)
        .build(keys)
        .expect("Aho-Corasick construction failed");
    let setup_ns = start.elapsed().as_nanos();
    // The automaton already encodes the keys and their insertion-order IDs.
    // memory_usage() is the library's estimate of its heap footprint.
    let resident = size_of_val(&ac) + ac.memory_usage();
    batch.measure("aho_corasick", setup_ns, resident, |query| {
        ac.find(Input::new(query).anchored(Anchored::Yes))
            .map_or(MISS, |m| m.pattern().as_usize() as u32)
    });
}

fn trie(keys: &[&[u8]], batch: &Batch<'_>) {
    let start = Instant::now();
    let trie: ZeroTrieSimpleAscii<Vec<u8>> =
        keys.iter().enumerate().map(|(i, &key)| (key, i)).collect();
    let trie = ZeroTrieSimpleAscii::from_store(trie.into_store().into_boxed_slice());
    let setup_ns = start.elapsed().as_nanos();
    let resident = size_of_val(&trie) + trie.byte_len();
    batch.measure("zerotrie_ascii", setup_ns, resident, |query| {
        let mut cursor = trie.cursor();
        let mut best = MISS;
        for &byte in query {
            cursor.step(byte);
            if let Some(id) = cursor.take_value() {
                best = id as u32;
            }
            if cursor.is_empty() {
                break;
            }
        }
        best
    });
}

fn checked_text(mut input: impl Read, size: Option<u64>) -> io::Result<String> {
    let mut text = String::new();
    input.read_to_string(&mut text)?;
    if let Some(expected) = size {
        if text.len() as u64 != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "input size changed during read",
            ));
        }
    }
    Ok(text)
}

fn read_input(path: &std::ffi::OsStr) -> io::Result<String> {
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    checked_text(file, metadata.is_file().then_some(metadata.len()))
}

#[test]
fn reject_partial_stream() {
    let row = &b"0\tkey\n"[..];
    let size = row.len() as u64;
    assert_eq!(checked_text(row, Some(size)).unwrap(), "0\tkey\n");
    for wrong in [size - 1, size + 1] {
        let error = checked_text(row, Some(wrong)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
}

fn main() {
    let args: Vec<_> = env::args_os().collect();
    assert_eq!(
        args.len(),
        4,
        "usage: ph-string-controls KEYS.txt QUERY.tsv exact|longest"
    );
    let mut key_data = read_input(&args[1]).expect("read keys");
    let mut query_data = read_input(&args[2]).expect("read query TSV");
    // GxHash's same-page fast path can load a complete vector even
    // from the last short line. Keep the extra bytes in the allocation.
    let key_len = key_data.len();
    let query_len = query_data.len();
    if args[3] == "exact" {
        key_data.push_str(&" ".repeat(16));
        query_data.push_str(&" ".repeat(16));
    }
    let keys: Vec<_> = key_data[..key_len].lines().map(str::as_bytes).collect();
    assert!(!keys.is_empty() && keys.len() <= i32::MAX as usize);
    // Disjoint lines from one String cannot overflow usize in total.
    let bytes: usize = keys.iter().map(|key| key.len()).sum();
    assert!(
        bytes <= u32::MAX as usize,
        "key bytes exceed 32-bit offsets"
    );
    assert!(keys
        .iter()
        .all(|k| !k.is_empty() && k.iter().all(|b| (32..=126).contains(b))));
    {
        // The controls assume uniqueness. Drop temporary validation storage
        // before constructing either index and retain the original ID order.
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert!(
            sorted.windows(2).all(|pair| pair[0] != pair[1]),
            "duplicate key"
        );
    }
    let (queries, expected) = query_data[..query_len]
        .lines()
        .map(|line| {
            let (id, query) = line.split_once('\t').expect("expected ID, tab and query");
            assert!(id.bytes().all(|b| b.is_ascii_digit()));
            let id: u32 = id.parse().expect("unsigned expected ID");
            assert!(id == MISS || (id as usize) < keys.len());
            assert!(query.bytes().all(|b| (32..=126).contains(&b)));
            (query.as_bytes(), id)
        })
        .unzip();
    let batch = Batch { queries, expected };
    assert!(!batch.queries.is_empty());
    match args[3].to_str() {
        Some("exact") => exact(&keys, bytes, &batch),
        Some("longest") => {
            aho(&keys, &batch);
            trie(&keys, &batch);
        }
        _ => panic!("expected exact or longest"),
    }
}
