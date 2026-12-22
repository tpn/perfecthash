// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use perfecthash::{Context, Error, TableMode};
use std::{env, process::Command};

#[test]
fn early_chm_failure_preserves_the_caller() -> Result<(), Error> {
    // The process-wide override is read once. Exercise the same failure
    // with the bundled build and with SDKs requiring thread isolation.
    const LIMIT: &str = "PERFECT_HASH_ONLINE_MAX_CONCURRENCY";
    if env::var(LIMIT).as_deref() != Ok("invalid") {
        let output = Command::new(env::current_exe().unwrap())
            .env(LIMIT, "invalid")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        if perfecthash_sys::BUNDLED {
            assert!(output.stderr.is_empty(), "{output:?}");
        }
        return Ok(());
    }

    let keys = [1u32, 2, 3, 4];
    let mut context = Context::new()?;
    for _ in 0..2 {
        let result = context.builder().compile(&keys);
        assert_eq!(result.err(), Some(Error::HResult(0x80070057u32 as i32)));
    }
    let table = context
        .builder()
        .mode(TableMode::CompactPilot)
        .compile(&keys)?;
    drop(context);
    assert_eq!(table.lookup_one(2)?, Some(table.index(2)));
    drop(table);
    drop(Context::new()?);
    Ok(())
}
