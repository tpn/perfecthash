// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

#![cfg(perfecthash_bundled)]

use perfecthash_sys::*;
use std::{env, ffi::c_void, process::Command, ptr};

// Private to the bundled archive. Check the TLS slot directly so a
// dangling pointer fails the test even if close would happen to succeed.
extern "C" {
    fn PerfectHashTlsGetContext() -> *mut c_void;
}

#[test]
fn failed_create_clears_thread_context() {
    const LIMIT: &str = "PERFECT_HASH_ONLINE_MAX_CONCURRENCY";
    // The native library snapshots this environment variable once.
    if env::var(LIMIT).as_deref() != Ok("invalid") {
        let status = Command::new(env::current_exe().unwrap())
            .env(LIMIT, "invalid")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let keys = [1, 2, 3, 4];
    let mut context = ptr::null_mut();
    let mut table = ptr::null_mut();
    // SAFETY: One thread owns these handles. The input remains live and
    // the TLS getter returns an opaque pointer which is never dereferenced.
    unsafe {
        assert_eq!(PhOnlineJitOpen(&mut context), 0);
        assert!(PerfectHashTlsGetContext().is_null());
        let status = PhOnlineJitCreateTable32(
            context,
            PhOnlineJitHashMultiplyShiftRX,
            keys.as_ptr(),
            keys.len() as u64,
            &mut table,
        );
        assert_eq!(status as u32, 0x80070057);
        assert!(table.is_null());
        assert!(PerfectHashTlsGetContext().is_null());
        PhOnlineJitClose(context);
        assert!(PerfectHashTlsGetContext().is_null());
    }
}
