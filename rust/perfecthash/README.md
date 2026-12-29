# perfecthash

Build an immutable perfect hash table at runtime and query it from multiple
threads. Version 0.1.0 targets PerfectHash SDK 1.0.0. The default Chm01
builder uses XorShiftMultiplyRX, FastRange and RawDog JIT with a requested
logical batch width of 16. Use `.fast_range(false)` or `.bipartite(true)`
for power-of-two banks.

```rust
use perfecthash::{Context, MISS};

let keys = [30u32, 0, 10, 20];
let table = Context::new()?.builder().compile(&keys)?;
let mut slots = [0; 4];
table.index_many(&keys, &mut slots)?;
assert_eq!(table.index(30), slots[0]);

let mut result = [0; 2];
table.lookup_exact(&[30, 42], &mut result)?;
assert_eq!(result, [slots[0], MISS]);
assert_eq!(table.lookup_one(42)?, None);
# Ok::<(), perfecthash::Error>(())
```

Use `index`, `index64` and `index_many` only for known members. A nonmember
can produce a valid slot or an out-of-range value. Use `lookup_exact` or
`lookup_one` to check membership. Exact lookup compares the original key,
including bits discarded by CHM downsizing. A hit returns the same slot
as indexing. Slots are dense and may differ from input positions.

Chm01 accepts all six curated hash functions and supports `u64` sets that
can downsize to 32 bits. CompactPilot supports full-width `u64` keys and
uses its own bucket hash for all six public hash IDs. Both support
`Table128` for `u128` keys with the bundled SDK. Chm01 projects these keys
to 32 bits and CompactPilot normally projects them to 64 bits.

```rust
use perfecthash::{Context, TableMode};

let table = Context::new()?.builder()
    .mode(TableMode::CompactPilot)
    .compile(&[0, 1, u64::MAX])?;
let slot = table.index64(u64::MAX)?;
assert_eq!(table.lookup_one(u64::MAX)?, Some(slot));
# Ok::<(), perfecthash::Error>(())
```

For CompactPilot, add
`.compile_flags(CompileFlags::DEEP_PREFETCH_BATCH)` to request 32-key
lookahead for batch indexing and exact lookup. D32 requires AVX2, AVX-512
or NEON and a width of X16 or Auto. An unsupported D32 request fails.
Use `vector_width()` and `backend()` on the table to inspect the compiler's
selection. Logical width can span multiple instructions. The native compiler
may reduce it unless you set `CompileFlags::STRICT_VECTOR_WIDTH`.

Construction requires distinct keys. By default Rust stores verification
entries in slot order (8 bytes per `u32` or 16 per `u64`). For known members
only, use `.exact(false)` to skip that allocation. Then `is_exact()` returns
false and membership checks return `Error::ExactLookupDisabled`. Native
128-bit tables always keep the full keys, with no extra Rust copy.

The table owns any entries, JIT code and a reference to the native context. The input and the original
context can go out of scope. Native construction and teardown are serialized.
Chm01 uses one solver to avoid races on shared graph state. Bundled
CompactPilot supports parallel builds with a configurable worker cap.
With an external Unix SDK, CompactPilot construction uses one worker
because older SDKs cannot safely join workers under detached host defaults.
Queries on a compiled table use caller-provided slices of equal length and
require no locking or allocation in Rust.

## Build

Install Rust 1.85+ and CMake 3.20+ with C/C++ build tools. The bundled build needs neither
LLVM nor CUDA. Linux and macOS support x86_64 and aarch64. Windows uses
MSVC and the Windows SDK. Windows ARM64 support is experimental. See
[perfecthash-sys](https://crates.io/crates/perfecthash-sys) for SDK overrides.
For Chm01 an external Unix SDK must handle worker creation failures
without throwing or aborting. SDKs with the original C++ pool can abort
under thread limits even at `max_concurrency(1)`. Use the bundled build
if unsure. External Windows SDKs need a synchronized stop flag shared by
the CHM coordinator and worker, as in the bundled build.
The default RawDog backend requires permission to allocate
executable memory.
