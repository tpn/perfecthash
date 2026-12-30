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

const D: usize = 32;

// Stock PtrHash 1.1.0 omits its pilot hint on Arm. stage_prfm.py
// enables that hint in a private copy and changes only its Arm label.
#[cfg(target_arch = "aarch64")]
const PRODUCER: &str = "ptrhash-stock";
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const PRODUCER: &str = "ptrhash";
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
const PRODUCER: &str = "ptrhash-nohint";

#[inline(always)]
fn prefetch<T>(_item: &T) {
    // The reference addresses a live slot. These hints do not modify it.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(std::ptr::from_ref(_item).cast(), _MM_HINT_T0);
    }
    #[cfg(target_arch = "x86")]
    unsafe {
        use std::arch::x86::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(std::ptr::from_ref(_item).cast(), _MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{addr}]", addr = in(reg) std::ptr::from_ref(_item),
                        options(nostack, readonly, preserves_flags));
    }
}

#[repr(C, align(16))]
struct Entry {
    key: AtomicU64,
    row: AtomicU32,
}
const _: () = assert!(size_of::<Entry>() == 16);

// Exactly one layout is populated. Holes have keys outside the input range.
struct Dictionary<const PACKED: bool> {
    keys: Vec<AtomicU64>,
    rows: Vec<AtomicU32>,
    entries: Vec<Entry>,
}

impl<const PACKED: bool> Dictionary<PACKED> {
    fn new(slots: usize) -> Self {
        let split = if PACKED { 0 } else { slots };
        Self {
            keys: (0..split).map(|_| AtomicU64::new(u64::MAX)).collect(),
            rows: (0..split).map(|_| AtomicU32::new(MISS)).collect(),
            entries: (0..slots - split)
                .map(|_| Entry {
                    key: AtomicU64::new(u64::MAX),
                    row: AtomicU32::new(MISS),
                })
                .collect(),
        }
    }

    #[inline(always)]
    fn fields(&self, slot: usize) -> (&AtomicU64, &AtomicU32) {
        if PACKED {
            let entry = &self.entries[slot];
            (&entry.key, &entry.row)
        } else {
            (&self.keys[slot], &self.rows[slot])
        }
    }

    #[inline(always)]
    fn lookup(&self, slot: usize, key: u64) -> u32 {
        let (stored, row) = self.fields(slot);
        if stored.load(Relaxed) == key {
            row.load(Relaxed)
        } else {
            MISS
        }
    }

    #[inline(always)]
    fn warm(&self, slot: usize) {
        if PACKED {
            prefetch(&self.entries[slot]);
        } else {
            prefetch(&self.keys[slot]);
            prefetch(&self.rows[slot]);
        }
    }

    fn probe<const INDEX: bool, const WARM: bool, B: BucketFn>(
        &self,
        ph: &PtrHash<u64, B>,
        probes: &[u64],
        out: &mut [u32],
    ) {
        let mut ring = [0; D];
        // PtrHash implements fold directly. Retire each old slot before
        // reusing its cell, then drain even if the stream was shorter than D.
        ph.index_stream::<D, INDEX, _>(probes).fold(0, |i, slot| {
            if INDEX {
                out[i] = slot as u32;
            } else if WARM {
                if i >= D {
                    out[i - D] = self.lookup(ring[i % D], probes[i - D]);
                }
                self.warm(slot);
                ring[i % D] = slot;
            } else {
                out[i] = self.lookup(slot, probes[i]);
            }
            i + 1
        });
        if WARM {
            for i in probes.len().saturating_sub(D)..probes.len() {
                out[i] = self.lookup(ring[i % D], probes[i]);
            }
        }
    }

    fn verify_build<const INDEX: bool, B: BucketFn>(
        &self,
        data: &Workload,
        ph: &PtrHash<u64, B>,
    ) -> Result<()> {
        // Check the entire build, including keys absent from the probe stream.
        if INDEX {
            let n = data.keys.len();
            let seen: Vec<_> = (0..n).map(|_| AtomicBool::new(false)).collect();
            if !data.keys.par_iter().all(|key| {
                let slot = ph.index(key);
                slot < n && !seen[slot].swap(true, Relaxed)
            }) {
                return Err("index is not a permutation".into());
            }
        } else if !data.keys.par_iter().enumerate().all(|(row, key)| {
            let slot = ph.index_no_remap(key);
            self.lookup(slot, *key) == row as u32
        }) {
            return Err("checked build did not preserve input rows".into());
        }
        Ok(())
    }

    fn measure<const INDEX: bool, B: BucketFn>(
        &self,
        data: &Workload,
        ph: &PtrHash<u64, B>,
        chunk: usize,
        output: &mut [u32],
        warm: bool,
    ) -> Result<u128> {
        output
            .par_iter_mut()
            .zip(&data.expected)
            .for_each(|(out, row)| *out = !row);
        let mut samples = Vec::with_capacity(data.repeats);
        for trial in 0..=data.repeats {
            let begin = Instant::now();
            output
                .par_chunks_mut(chunk)
                .zip(data.probes.par_chunks(chunk))
                .for_each(|(out, probes)| {
                    if warm {
                        self.probe::<INDEX, true, _>(ph, probes, out);
                    } else {
                        self.probe::<INDEX, false, _>(ph, probes, out);
                    }
                });
            std::hint::black_box(&*output);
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
        Ok((samples[mid] + samples[(samples.len() - 1) / 2]) / 2)
    }
}

fn method_name<const INDEX: bool, const PACKED: bool>(warm: bool) -> String {
    if INDEX {
        PRODUCER.to_string()
    } else {
        let layout = if PACKED { "packed" } else { "split" };
        let stage = if warm { 2 } else { 1 };
        format!("{PRODUCER}-{layout}-{stage}")
    }
}

fn layout<const INDEX: bool, const PACKED: bool, B: BucketFn>(
    data: &Workload,
    ph: &PtrHash<u64, B>,
    build_ns: u128,
) -> Result<()> {
    let n = data.keys.len();
    let q = data.probes.len();
    let slots = if INDEX { 0 } else { ph.max_index() };
    let start = Instant::now();
    let dict = Dictionary::<PACKED>::new(slots);
    if !INDEX {
        data.keys.par_iter().enumerate().for_each(|(row, key)| {
            let (stored, ordinal) = dict.fields(ph.index_no_remap(key));
            stored.store(*key, Relaxed);
            ordinal.store(row as u32, Relaxed);
        });
    }
    let setup_ns = build_ns + if INDEX { 0 } else { start.elapsed().as_nanos() };
    let (pilots, remap) = ph.bits_per_element();
    let padding = 4 * dict.entries.len();
    let index_bytes = ((pilots + remap) * n as f64 / 8.0).round() as usize + padding;

    dict.verify_build::<INDEX, _>(data, ph)?;

    // Keep small probe sets from collapsing into one large Rayon task.
    let threads = rayon::current_num_threads();
    let chunk = CHUNK.min((q / threads).max(1));
    let mut output = vec![MISS; q];
    for warm in [false, true] {
        if INDEX && warm {
            break;
        }
        let pass_ns = dict.measure::<INDEX, _>(data, ph, chunk, &mut output, warm)?;
        let mode = if INDEX { "index" } else { "checked" };
        let misses = data.misses;
        let fingerprint = data.fingerprint;
        let verification = 8 * slots;
        let payload = 4 * slots;
        let method = method_name::<INDEX, PACKED>(warm);
        println!(
            "{method},{mode},{n},{q},{misses},{threads},{index_bytes},\
             {verification},{payload},{setup_ns},{pass_ns},{build_ns},{fingerprint}"
        );
    }
    Ok(())
}

fn benchmark<const INDEX: bool, B: BucketFn>(
    data: &Workload,
    mut params: PtrHashParams<B>,
) -> Result<()> {
    // Minimal remapping is only for known keys. For arbitrary probes, use
    // the full nonminimal range and charge every slot, including holes.
    params.remap = INDEX;
    let start = Instant::now();
    let ph = PtrHash::<u64, B>::try_new(&data.keys, params).ok_or("construction failed")?;
    let build_ns = start.elapsed().as_nanos();
    layout::<INDEX, false, _>(data, &ph, build_ns)?;
    if !INDEX {
        layout::<false, true, _>(data, &ph, build_ns)?;
    }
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
