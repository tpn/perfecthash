// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use perfecthash::{Context, Error};

// Only the bundled static archive guarantees this internal symbol.
extern "C" {
    fn PerfectHashDllCanUnloadNow() -> i32;
}

// Run alone in this integration test process. The component count is global.
#[test]
fn the_first_factory_can_drop_before_a_later_solve() -> Result<(), Error> {
    for _ in 0..3 {
        let first = Context::new()?;
        let mut next = Context::new()?;
        drop(first);
        let table = next.builder().compile(&[1u32, 2, 3, 4])?;
        drop(next);
        assert_eq!(table.lookup_one(2)?, Some(table.index(2)));
        std::thread::spawn(move || drop(table)).join().unwrap();
        if perfecthash_sys::BUNDLED {
            // SAFETY: all native operations have completed and all handles
            // in this process have been dropped.
            assert_eq!(unsafe { PerfectHashDllCanUnloadNow() }, 0);
        }
    }
    Ok(())
}
