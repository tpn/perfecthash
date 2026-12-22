// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use perfecthash::{Context, Error};
use std::hint::black_box;
use std::time::Instant;

fn main() -> Result<(), Error> {
    let keys: Vec<_> = (0..65536u32)
        .map(|key| key.wrapping_mul(2654435761))
        .collect();
    let table = Context::new()?.builder().compile(&keys)?;
    let mut out = vec![0; keys.len()];
    table.index_many(&keys, &mut out)?;
    let start = Instant::now();
    for _ in 0..1000 {
        table.index_many(black_box(&keys), black_box(&mut out))?;
        black_box(&out);
    }
    let elapsed = start.elapsed();
    println!(
        "{:?} {:?}, {:.2} ns/key",
        table.backend(),
        table.vector_width(),
        elapsed.as_nanos() as f64 / (1000 * keys.len()) as f64
    );
    Ok(())
}
