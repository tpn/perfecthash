// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

// A standalone Linux process linked with --wrap=pthread_create and --wrap=get_nprocs.
use perfecthash::{Context, Error, TableMode};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

static ATTEMPTS: AtomicUsize = AtomicUsize::new(0);
type Start = unsafe extern "C" fn(*mut c_void) -> *mut c_void;

#[no_mangle]
extern "C" fn __wrap_get_nprocs() -> c_int {
    4
}

#[no_mangle]
unsafe extern "C" fn __wrap_pthread_create(
    thread: *mut usize,
    attrs: *const c_void,
    start: Start,
    arg: *mut c_void,
) -> c_int {
    extern "C" {
        fn __real_pthread_create(
            thread: *mut usize,
            attrs: *const c_void,
            start: Start,
            arg: *mut c_void,
        ) -> c_int;
    }
    // Allow the scoped Rust worker. Deny any native worker it tries to start.
    if ATTEMPTS.fetch_add(1, SeqCst) == 0 {
        // SAFETY: forward the original pthread_create arguments without modification.
        unsafe { __real_pthread_create(thread, attrs, start, arg) }
    } else {
        11 // EAGAIN on Linux x86-64
    }
}

fn main() -> Result<(), Error> {
    let mut context = Context::new()?;
    let keys: Vec<u32> = (0..257).collect();
    // Exhaust the allowance before spawning the scoped Rust worker.
    // Restore it and reuse the very same context after the failed build.
    ATTEMPTS.store(1, SeqCst);
    assert!(matches!(
        context.builder().compile(&keys),
        Err(Error::WorkerUnavailable)
    ));
    assert_eq!(ATTEMPTS.load(SeqCst), 2);
    for (limit, expected) in [(1, 1), (4, 2)] {
        ATTEMPTS.store(0, SeqCst);
        let table = context.builder().max_concurrency(limit).compile(&keys)?;
        assert_eq!(ATTEMPTS.load(SeqCst), expected);
        assert!(table.lookup_one(17)?.is_some());
    }
    // This size would normally dispatch a second CompactPilot shard.
    ATTEMPTS.store(0, SeqCst);
    let keys: Vec<u32> = (0..262_144).collect();
    let table = context
        .builder()
        .mode(TableMode::CompactPilot)
        .max_concurrency(2)
        .compile(&keys)?;
    assert_eq!(ATTEMPTS.load(SeqCst), 0);
    assert!(table.lookup_one(17)?.is_some());
    Ok(())
}
