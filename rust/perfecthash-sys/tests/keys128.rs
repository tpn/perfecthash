// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

use perfecthash_sys::*;
use std::ptr::null_mut;

struct Handles {
    context: *mut PH_ONLINE_JIT_CONTEXT,
    table: *mut PH_ONLINE_JIT_TABLE,
}

impl Drop for Handles {
    fn drop(&mut self) {
        // SAFETY: Each handle is null or exclusively owned. Both releases
        // accept null, including when a setup assertion unwinds.
        unsafe {
            PhOnlineJitReleaseTable(self.table);
            PhOnlineJitClose(self.context);
        }
    }
}

#[test]
fn index_and_find128_by_value_and_in_batch() {
    // Older external SDKs may leave stale TLS on early CHM creation failure.
    if BUNDLED {
        check_table(PH_ONLINE_JIT_CREATE_FLAGS::default());
    }
    check_table(PH_ONLINE_JIT_CREATE_FLAGS::COMPACT_PILOT);
    #[cfg(perfecthash_pilot_aes)]
    check_table(PH_ONLINE_JIT_CREATE_FLAGS::COMPACT_PILOT | PH_ONLINE_JIT_CREATE_FLAGS::PILOT_AES);
}

fn check_table(flags: PH_ONLINE_JIT_CREATE_FLAGS) {
    let key = |low: u64, high: u64| PH_KEY128 {
        Low: 0x1234_0000_0000_0000 | low,
        High: 0xfedc_0000_0000_0000 | high,
    };
    let keys = [key(2, 1), key(2, 0), key(1, 1), key(1, 0)];
    // Each miss differs from a hit in one limb.
    let probes = [keys[0], key(6, 1), keys[1], keys[2], key(1, 4), keys[3]];
    let mut batch = probes.map(|_| 42);
    let mut handles = Handles {
        context: null_mut(),
        table: null_mut(),
    };

    // SAFETY: Handles remain live and exclusive through the final query.
    // All arrays span the supplied counts and the output is disjoint.
    unsafe {
        assert_eq!(
            PhOnlineJitGetHashAbiVersion(),
            PH_ONLINE_JIT_HASH_ABI_VERSION
        );
        assert_eq!(PhOnlineJitOpen(&mut handles.context), 0);
        assert!(!handles.context.is_null());
        assert_eq!(PhOnlineJitSetMaxConcurrency(handles.context, 1), 0);
        assert_eq!(
            PhOnlineJitCreateTable128Ex(
                handles.context,
                PhOnlineJitHashMultiplyShiftRX,
                keys.as_ptr(),
                keys.len() as u64,
                &flags,
                &mut handles.table,
            ),
            0
        );
        assert!(!handles.table.is_null());
        let table = handles.table;
        #[cfg(perfecthash_pilot_aes)]
        if flags.AsULong & PH_ONLINE_JIT_CREATE_FLAGS::PILOT_AES.AsULong != 0 {
            // Direct AES has no projection plan (PH_E_NOT_IMPLEMENTED).
            let mut plan = PH_DOWNSIZE_PLAN128::default();
            assert_eq!(
                PhOnlineJitGetDownsizePlan128(table, &mut plan) as u32,
                0xE0040230
            );
        }
        assert_eq!(
            PhOnlineJitFind128Batch(table, probes.as_ptr(), probes.len(), batch.as_mut_ptr()),
            0
        );
        assert_eq!([batch[1], batch[4]], [u32::MAX; 2]);
        let mut hits = [batch[0], batch[2], batch[3], batch[5]];
        if flags.AsULong == 0 {
            // CHM sorts by (High, Low).
            assert_eq!(hits, [3, 1, 2, 0]);
        }
        #[cfg(perfecthash_index128_batch)]
        {
            let mut slots = [u32::MAX; 4];
            assert_eq!(
                PhOnlineJitIndex128Batch(table, keys.as_ptr(), keys.len(), slots.as_mut_ptr()),
                0
            );
            assert_eq!(slots, hits);
        }
        #[cfg(perfecthash_index128)]
        for (key, expected) in keys.into_iter().zip(hits) {
            let mut slot = u32::MAX;
            assert_eq!(PhOnlineJitIndex128(table, key, &mut slot), 0);
            assert_eq!(slot, expected);
        }
        hits.sort_unstable();
        assert_eq!(hits, [0, 1, 2, 3]);
        for (probe, slot) in probes.into_iter().zip(batch) {
            let mut scalar = 42;
            assert_eq!(PhOnlineJitFind128(table, probe, &mut scalar), 0);
            assert_eq!(scalar, slot);
        }
    }
}
