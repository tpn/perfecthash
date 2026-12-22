// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

#![cfg(unix)]

use perfecthash::{Context, Error, TableMode, VectorWidth};
use std::ffi::{c_int, c_uint};

unsafe extern "C" {
    fn srand(seed: c_uint);
    fn rand() -> c_int;
}

// Keep this test in its own process because libc rand() has global state.
#[test]
fn chm_preserves_libc_rand_sequence() -> Result<(), Error> {
    if !perfecthash_sys::BUNDLED {
        return Ok(());
    }

    const SEED: c_uint = 0x1234_5678;
    // SAFETY: This is the only test in the process. Both functions take
    // scalar arguments or none. Use libc itself as the reference sequence.
    let expected = unsafe {
        srand(SEED);
        let sequence = [rand(), rand(), rand()];
        srand(SEED);
        assert_eq!(rand(), sequence[0]);
        sequence
    };

    let keys: Vec<_> = (0..128u32).map(|k| k.wrapping_mul(2654435761)).collect();
    let mut context = Context::new()?;
    let table = context
        .builder()
        .mode(TableMode::Chm01)
        .vector_width(VectorWidth::Scalar)
        .max_concurrency(1)
        .compile(&keys)?;
    assert_eq!(table.lookup_one(keys[1])?, Some(table.index(keys[1])));
    drop(table);
    drop(context);

    // SAFETY: The solver has finished and no other tests share this process.
    assert_eq!(unsafe { [rand(), rand()] }, expected[1..]);
    Ok(())
}
