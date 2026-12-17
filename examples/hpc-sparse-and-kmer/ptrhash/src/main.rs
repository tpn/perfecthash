// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

//! Upstream PtrHash baseline for sorted, distinct 62-bit integers.

use ptr_hash::{bucket_fn::BucketFn, PtrHash, PtrHashParams};
use rayon::prelude::*;
use std::error::Error;
use std::fs::File;
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const MISS: u32 = u32::MAX;
const CHUNK: usize = 16 * 1024;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn read<const N: usize, T>(path: String, decode: fn([u8; N]) -> T) -> Result<Vec<T>> {
    let mut file = File::open(&path)?;
    let bytes = usize::try_from(file.metadata()?.len())?;
    if bytes == 0 || bytes % N != 0 || bytes / N > u32::MAX as usize {
        return Err(format!("invalid input size for {path}").into());
    }
    let mut values = Vec::with_capacity(bytes / N);
    let mut buf = [0; 65536];
    for offset in (0..bytes).step_by(buf.len()) {
        let len = buf.len().min(bytes - offset);
        file.read_exact(&mut buf[..len])?;
        values.extend(buf[..len].as_chunks::<N>().0.iter().copied().map(decode));
    }
    Ok(values)
}

struct Workload {
    keys: Vec<u64>,
    probes: Vec<u64>,
    expected: Vec<u32>,
    misses: usize,
    repeats: usize,
    fingerprint: u64,
}

fn benchmark<const INDEX: bool, B: BucketFn>(
    data: &Workload,
    mut params: PtrHashParams<B>,
) -> Result<()> {
    let n = data.keys.len();
    let q = data.probes.len();
    let mut output = vec![MISS; q];

    // Minimal remapping is only for known keys. For arbitrary probes, use
    // the full nonminimal range and charge every slot, including holes.
    params.remap = INDEX;
    let start = Instant::now();
    let ph = PtrHash::<u64, B>::try_new(&data.keys, params).ok_or("construction failed")?;
    let build_ns = start.elapsed().as_nanos();
    let slots = if INDEX { 0 } else { ph.max_index() };
    let keys: Vec<_> = (0..slots).map(|_| AtomicU64::new(u64::MAX)).collect();
    let rows: Vec<_> = (0..slots).map(|_| AtomicU32::new(MISS)).collect();
    if !INDEX {
        // Each build key owns one slot. Rayon joins all writes before reads.
        data.keys.par_iter().enumerate().for_each(|(row, key)| {
            let slot = ph.index_no_remap(key);
            keys[slot].store(*key, Relaxed);
            rows[slot].store(row as u32, Relaxed);
        });
    }
    let setup_ns = if INDEX {
        build_ns
    } else {
        start.elapsed().as_nanos()
    };
    let (pilots, remap) = ph.bits_per_element();
    let index_bytes = ((pilots + remap) * n as f64 / 8.0).round() as usize;

    // Check the entire build, including keys absent from the probe stream.
    if INDEX {
        let seen: Vec<_> = (0..n).map(|_| AtomicBool::new(false)).collect();
        if !data.keys.par_iter().all(|key| {
            let slot = ph.index(key);
            slot < n && !seen[slot].swap(true, Relaxed)
        }) {
            return Err("index is not a permutation".into());
        }
    } else if !data.keys.par_iter().enumerate().all(|(row, key)| {
        let slot = ph.index_no_remap(key);
        keys[slot].load(Relaxed) == *key && rows[slot].load(Relaxed) == row as u32
    }) {
        return Err("checked build did not preserve input rows".into());
    }

    // Keep small probe sets from collapsing into one large Rayon task.
    let threads = rayon::current_num_threads();
    let chunk = CHUNK.min((q / threads).max(1));
    let mut samples = Vec::with_capacity(data.repeats);
    for trial in 0..=data.repeats {
        let begin = Instant::now();
        output
            .par_chunks_mut(chunk)
            .zip(data.probes.par_chunks(chunk))
            .for_each(|(out, probes)| {
                // Upstream implements fold directly for the prefetch pipeline.
                ph.index_stream::<32, INDEX, _>(probes).fold(0, |i, slot| {
                    out[i] = if INDEX {
                        slot as u32
                    } else if keys[slot].load(Relaxed) == probes[i] {
                        rows[slot].load(Relaxed)
                    } else {
                        MISS
                    };
                    i + 1
                });
            });
        std::hint::black_box(&output);
        let elapsed = begin.elapsed().as_nanos();
        if trial != 0 {
            samples.push(elapsed);
        }
    }
    if !output
        .par_iter()
        .zip(&data.expected)
        .all(|(&actual, &row)| {
            if INDEX {
                actual as usize == ph.index(&data.keys[row as usize])
            } else {
                actual == row
            }
        })
    {
        return Err("probe result mismatch".into());
    }

    samples.sort_unstable();
    let mid = samples.len() / 2;
    let pass_ns = (samples[mid] + samples[(samples.len() - 1) / 2]) / 2;
    let mode = if INDEX { "index" } else { "checked" };
    let misses = data.misses;
    let fingerprint = data.fingerprint;
    let verification = std::mem::size_of_val(&keys[..]);
    let payload = std::mem::size_of_val(&rows[..]);
    println!(
        "ptrhash,{mode},{n},{q},{misses},{threads},{index_bytes},\
         {verification},{payload},{setup_ns},{pass_ns},{build_ns},{fingerprint}"
    );
    Ok(())
}

fn run<B: BucketFn>(data: &Workload, params: PtrHashParams<B>) -> Result<()> {
    if data.misses == 0 {
        benchmark::<true, _>(data, params)?;
    }
    benchmark::<false, _>(data, params)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: ptr-baseline input-prefix threads repeats".into());
    }
    let prefix = &args[1];
    let threads = args[2].parse::<usize>()?;
    let repeats = args[3].parse::<usize>()?;
    if threads == 0 || threads > rayon::max_num_threads() || repeats == 0 || repeats > 10000 {
        return Err("invalid thread or repeat count".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let keys = read(format!("{prefix}.keys"), u64::from_le_bytes)?;
    let probes = read(format!("{prefix}.probes"), u64::from_le_bytes)?;
    let expected = read(format!("{prefix}.expected"), u32::from_le_bytes)?;
    if *keys.last().unwrap() >= 1 << 62 || !keys.windows(2).all(|w| w[0] < w[1]) {
        return Err("expected strictly increasing 62-bit keys".into());
    }
    if probes.len() != expected.len()
        || !probes.par_iter().zip(&expected).all(|(&key, &row)| {
            key < 1 << 62 && (row == MISS || keys.get(row as usize) == Some(&key))
        })
    {
        return Err("invalid probe or reference row".into());
    }
    let misses = expected.par_iter().filter(|&&row| row == MISS).count();
    // Match the C++ workload fingerprint, mixing one whole word at a time.
    let fingerprint = [keys.len() as u64, probes.len() as u64]
        .into_iter()
        .chain(keys.iter().copied())
        .chain(probes.iter().copied())
        .fold(14695981039346656037_u64, |hash, word| {
            (hash ^ word).wrapping_mul(1099511628211)
        });
    let data = Workload {
        keys,
        probes,
        expected,
        misses,
        repeats,
        fingerprint,
    };
    if data.keys.len() < 1_000_000 {
        run(&data, PtrHashParams::default_fast())
    } else {
        run(&data, PtrHashParams::default())
    }
}
