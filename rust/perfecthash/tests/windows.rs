// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

#![cfg(windows)]

use perfecthash::{Context, Error, VectorWidth};
use std::ffi::c_void;
use std::time::{Duration, Instant};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn GetProcessHandleCount(process: *mut c_void, count: *mut u32) -> i32;
}

fn handle_count() -> u32 {
    let mut count = 0;
    // SAFETY: the current process pseudo-handle is always valid and
    // Windows writes one DWORD to the provided output during the call.
    let success = unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut count) };
    assert_ne!(success, 0, "{}", std::io::Error::last_os_error());
    count
}

// Keep this in its own test process so simultaneous solves cannot inflate
// the count. Each leaked Windows pool retains worker-factory handles.
#[test]
fn repeated_chm_builds_release_pool_handles() -> Result<(), Error> {
    if !perfecthash_sys::BUNDLED {
        return Ok(());
    }
    let keys: Vec<_> = (0..128u32).map(|k| k.wrapping_mul(2654435761)).collect();
    let mut context = Context::new()?;
    let mut build = || {
        context
            .builder()
            .vector_width(VectorWidth::Scalar)
            .max_concurrency(1)
            .compile(&keys)
            .map(drop)
    };
    build()?;
    let baseline = handle_count();
    for _ in 0..16 {
        build()?;
    }

    // CloseThreadpool can finish asynchronously. Allow transient handles
    // to settle, but less than one additional persistent handle per build.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let current = handle_count();
        if current <= baseline + 8 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "CHM builds leaked handles (baseline {baseline}, current {current})"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(())
}
