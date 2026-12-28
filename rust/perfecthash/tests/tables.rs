// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use perfecthash::{
    Backend, CompileFlags, Context, Error, HashFunction::*, TableMode::*, VectorWidth, MISS,
};

fn d32_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("neon");
}

fn keys() -> Vec<u32> {
    (0..1031u32).map(|i| i.wrapping_mul(2654435761)).collect()
}

fn permutation(slots: &[u32]) {
    let mut sorted = slots.to_vec();
    sorted.sort_unstable();
    assert!(sorted.into_iter().eq(0..slots.len() as u32));
}

#[test]
fn all_hashes_both_modes_and_key_widths() -> Result<(), Error> {
    let mut ctx = Context::new()?;
    let keys = keys();
    for mode in [Chm01, CompactPilot] {
        let flags = if mode == CompactPilot && d32_available() {
            CompileFlags::DEEP_PREFETCH_BATCH | CompileFlags::STRICT_VECTOR_WIDTH
        } else {
            CompileFlags::default()
        };
        let wide: Vec<_> = keys
            .iter()
            .map(|&k| {
                let k = u64::from(k);
                if mode == CompactPilot {
                    k.wrapping_mul(0x9e3779b97f4a7c15)
                } else {
                    k << 32
                }
            })
            .collect();
        for hash in [
            MultiplyShiftR,
            MultiplyShiftRX,
            Mulshrolate2RX,
            Mulshrolate4RX,
            XorShiftMultiplyRX,
            MultiplyXorShiftMultiplyRX,
        ] {
            let narrow = ctx
                .builder()
                .mode(mode)
                .hash_function(hash)
                .max_concurrency(2)
                .compile_flags(flags)
                .compile(&keys)?;
            let table = ctx
                .builder()
                .mode(mode)
                .hash_function(hash)
                .max_concurrency(2)
                .compile_flags(flags)
                .compile(&wide)?;
            for backend in [narrow.backend(), table.backend()] {
                assert_eq!(backend, Backend::RawDog);
            }
            if d32_available() {
                assert_eq!(table.vector_width(), VectorWidth::X16);
                assert_eq!(narrow.vector_width(), VectorWidth::X16);
            }
            let slots: Vec<_> = keys.iter().map(|&k| narrow.index(k)).collect();
            let wide_slots: Vec<_> = wide
                .iter()
                .map(|&k| table.index64(k))
                .collect::<Result<_, _>>()?;
            permutation(&slots);
            permutation(&wide_slots);

            let mut probes = keys.clone();
            let mut probes64 = wide.clone();
            let mut expected = slots.clone();
            let mut expected64 = wide_slots.clone();
            for i in (0..keys.len()).step_by(3) {
                probes[i] ^= 1;
                probes64[i] ^= 1; // CHM projection alias, same high word.
                assert!(!keys.contains(&probes[i]) && !wide.contains(&probes64[i]));
                expected[i] = MISS;
                expected64[i] = MISS;
            }
            let mut out = vec![0; keys.len() + 1];
            for n in [
                0,
                1,
                3,
                4,
                7,
                8,
                15,
                16,
                17,
                31,
                32,
                33,
                63,
                64,
                65,
                511,
                512,
                513,
                keys.len(),
            ] {
                let dst = &mut out[1..=n];
                narrow.index_many(&keys[..n], dst)?;
                assert_eq!(dst, &slots[..n]);
                table.index_many(&wide[..n], dst)?;
                assert_eq!(dst, &wide_slots[..n]);
                narrow.lookup_exact_32(&probes[..n], dst)?;
                assert_eq!(dst, &expected[..n]);
                table.lookup_exact_64(&probes64[..n], dst)?;
                assert_eq!(dst, &expected64[..n]);
            }
            assert_eq!(table.lookup_one(probes64[0])?, None);
            assert_eq!(narrow.lookup_one(keys[0])?, Some(slots[0]));
        }
    }
    Ok(())
}

#[test]
fn vector_dispatch_and_scalar_tails() -> Result<(), Error> {
    let keys = keys();
    let mut ctx = Context::new()?;
    for width in [
        VectorWidth::Scalar,
        VectorWidth::X4,
        VectorWidth::X8,
        VectorWidth::X16,
    ] {
        let table = ctx
            .builder()
            .max_concurrency(2)
            .vector_width(width)
            .compile(&keys)?;
        if d32_available() || width == VectorWidth::Scalar {
            assert_eq!(table.vector_width(), width);
        }
        let mut out = vec![MISS; keys.len()];
        table.index_many(&keys[1..], &mut out[1..])?;
        assert_eq!(out[0], MISS);
        assert!(out[1..]
            .iter()
            .copied()
            .eq(keys[1..].iter().map(|&key| table.index(key))));
    }
    Ok(())
}

#[test]
fn rejects_bad_inputs_and_recovers() -> Result<(), Error> {
    let mut ctx = Context::new()?;
    for mode in [Chm01, CompactPilot] {
        assert!(matches!(
            ctx.builder().mode(mode).compile::<u32>(&[]),
            Err(Error::EmptyKeys)
        ));
        for result in [
            ctx.builder()
                .mode(mode)
                .max_concurrency(1)
                .compile(&[1u32, 7, 1])
                .err(),
            ctx.builder()
                .mode(mode)
                .max_concurrency(1)
                .compile(&[1u64, 7, 1])
                .err(),
        ] {
            assert_eq!(result, Some(Error::HResult(0xe0040211u32 as i32)));
        }
        let err = ctx
            .builder()
            .mode(mode)
            .vector_width(VectorWidth::X4)
            .max_concurrency(1)
            .compile_flags(CompileFlags::DEEP_PREFETCH_BATCH)
            .compile(&keys())
            .err();
        assert_eq!(err, Some(Error::HResult(0x80070057u32 as i32)));
    }
    let mut irreducible = vec![0u64];
    irreducible.extend((0..33).map(|i| 1u64 << i));
    assert_eq!(
        ctx.builder().max_concurrency(1).compile(&irreducible).err(),
        Some(Error::HResult(0xe0040230u32 as i32))
    );
    let table = ctx.builder().mode(CompactPilot).compile(&irreducible)?;
    assert_eq!(table.index_many(&[0], &mut []), Err(Error::LengthMismatch));
    assert_eq!(
        table.lookup_exact(&[], &mut [0]),
        Err(Error::LengthMismatch)
    );
    assert_eq!(table.lookup_one(u64::MAX)?, None);
    Ok(())
}

#[test]
fn concurrent_queries_after_context_and_input_drop() -> Result<(), Error> {
    fn shared<T: Send + Sync>() {}
    shared::<perfecthash::Table32>();
    shared::<perfecthash::Table64>();
    for mode in [Chm01, CompactPilot] {
        let flags = if mode == CompactPilot && d32_available() {
            CompileFlags::DEEP_PREFETCH_BATCH
        } else {
            CompileFlags::default()
        };
        let table = Context::new()?
            .builder()
            .max_concurrency(2)
            .mode(mode)
            .compile_flags(flags)
            .compile(&keys())?;
        std::thread::scope(|scope| {
            for offset in 0..8 {
                let table = &table;
                scope.spawn(move || {
                    let mut probes = keys();
                    probes.rotate_left(offset);
                    let slots: Vec<_> = probes.iter().map(|&key| table.index(key)).collect();
                    let mut out = vec![MISS; probes.len()];
                    for _ in 0..100 {
                        table.index_many(&probes, &mut out).unwrap();
                        assert_eq!(out, slots);
                        out.fill(MISS);
                        table.lookup_exact(&probes, &mut out).unwrap();
                        assert_eq!(out, slots);
                    }
                });
            }
        });
        std::thread::spawn(move || drop(table)).join().unwrap();
    }
    Ok(())
}

#[test]
fn streaming_prefetch_and_strict_width() -> Result<(), Error> {
    let mut ctx = Context::new()?;
    let keys = keys();
    for mode in [Chm01, CompactPilot] {
        let table = ctx
            .builder()
            .mode(mode)
            .max_concurrency(1)
            .backend(Backend::Auto)
            .compile_flags(CompileFlags::PREFETCH_BATCH)
            .compile(&keys)?;
        let mut out = vec![MISS; keys.len()];
        table.index_many(&keys, &mut out)?;
        assert!(out
            .iter()
            .copied()
            .eq(keys.iter().map(|&key| table.index(key))));
        assert_eq!(
            table.lookup_exact(&keys, &mut []),
            Err(Error::LengthMismatch)
        );
        assert_eq!(table.index_many(&keys, &mut []), Err(Error::LengthMismatch));
    }
    // The CHM RawDog backend has no two-key entry point.
    assert!(ctx
        .builder()
        .max_concurrency(1)
        .vector_width(VectorWidth::X2)
        .compile_flags(CompileFlags::STRICT_VECTOR_WIDTH)
        .compile(&keys)
        .is_err());
    Ok(())
}

#[cfg(perfecthash_pilot_aes)]
#[test]
fn pilot_aes_keeps_exact_membership() -> Result<(), Error> {
    use perfecthash::CreateFlags;
    let mut ctx = Context::new()?;
    let keys = keys();
    assert_eq!(
        ctx.builder()
            .create_flags(CreateFlags::PILOT_AES)
            .compile(&keys)
            .err(),
        Some(Error::HResult(0x80070057u32 as i32))
    );
    let wide: Vec<_> = keys
        .iter()
        .map(|&key| u64::from(key).wrapping_mul(0x9e3779b97f4a7c15))
        .collect();
    let flags = CreateFlags::PILOT_AES;
    let narrow = ctx
        .builder()
        .mode(CompactPilot)
        .backend(Backend::Auto)
        .create_flags(flags)
        .compile(&keys)?;
    let table = ctx
        .builder()
        .mode(CompactPilot)
        .backend(Backend::Auto)
        .create_flags(flags)
        .compile(&wide)?;
    let mut slots = vec![MISS; keys.len()];
    narrow.lookup_exact(&keys, &mut slots)?;
    permutation(&slots);
    assert_eq!(narrow.lookup_one(1)?, None);
    table.lookup_exact(&wide, &mut slots)?;
    permutation(&slots);
    assert_eq!(table.lookup_one(1)?, None);
    Ok(())
}

#[cfg(perfecthash_cache_skew)]
#[test]
fn skew_flags_require_chm_and_are_exclusive() -> Result<(), Error> {
    use perfecthash::CreateFlags as F;
    let mut ctx = Context::new()?;
    let keys = keys();
    for flags in [F::CACHE_SKEW, F::DISABLE_CACHE_SKEW] {
        let table = ctx.builder().create_flags(flags).compile(&keys)?;
        assert_eq!(table.lookup_one(0)?, Some(table.index(0)));
        assert_eq!(
            ctx.builder()
                .mode(CompactPilot)
                .create_flags(flags)
                .compile(&keys)
                .err(),
            Some(Error::HResult(0x80070057u32 as i32))
        );
    }
    assert_eq!(
        ctx.builder()
            .create_flags(F::CACHE_SKEW | F::DISABLE_CACHE_SKEW)
            .compile(&keys)
            .err(),
        Some(Error::HResult(0x80070057u32 as i32))
    );
    Ok(())
}

#[cfg(perfecthash_large_pages)]
#[test]
fn page_overrides_work_in_both_modes() -> Result<(), Error> {
    use perfecthash::CreateFlags as F;
    let mut ctx = Context::new()?;
    let keys = keys();
    for mode in [Chm01, CompactPilot] {
        let both = F::LARGE_PAGES | F::DISABLE_LARGE_PAGES;
        assert_eq!(
            ctx.builder()
                .mode(mode)
                .create_flags(both)
                .compile(&keys)
                .err(),
            Some(Error::HResult(0x80070057u32 as i32))
        );
        for flags in [F::LARGE_PAGES, F::DISABLE_LARGE_PAGES] {
            let table = ctx
                .builder()
                .mode(mode)
                .create_flags(both)
                .create_flags(flags)
                .compile(&keys)?;
            assert_eq!(table.lookup_one(0)?, Some(table.index(0)));
        }
    }
    Ok(())
}

#[cfg(all(perfecthash_streaming, perfecthash_fast_range_options))]
#[test]
fn stream64_needs_asymmetric_banks_and_preserves_batch_results() -> Result<(), Error> {
    let mut ctx = Context::new()?;
    let keys = keys();
    let table = ctx.builder().fast_range_ratios(0.5, 2.5).compile(&keys)?;
    let mut expected = vec![MISS; keys.len()];
    table.index_many(&keys, &mut expected)?;
    permutation(&expected);
    let mut out = vec![MISS; keys.len()];
    for n in [0, 1, 63, 64, 65, 128, 129, keys.len()] {
        table.index_many_streaming(&keys[..n], &mut out[..n])?;
        assert_eq!(out[..n], expected[..n]);
    }
    assert_eq!(
        table.index_many_streaming(&keys, &mut out[..1]),
        Err(Error::LengthMismatch)
    );
    out.fill(MISS);
    table.index_many(&keys, &mut out)?;
    assert_eq!(out, expected);

    // A later builder must never inherit the previous context's bank sizing.
    for mode in [Chm01, CompactPilot] {
        let other = ctx.builder().mode(mode).compile(&keys)?;
        assert_eq!(
            other.index_many_streaming(&keys, &mut out),
            Err(Error::HResult(0xe0040230u32 as i32))
        );
    }
    assert!(ctx
        .builder()
        .fast_range_ratios(f64::NAN, 1.0)
        .compile(&keys)
        .is_err());
    Ok(())
}
