# Rust workspace

[perfecthash](perfecthash/README.md) provides safe runtime construction,
indexing and exact membership. [perfecthash-sys](perfecthash-sys/README.md)
binds the OnlineJit host ABI and builds the native library.

Both crates use [Apache-2.0](../LICENSE). See the
[third-party notices](perfecthash-sys/licenses/THIRD-PARTY.txt) for bundled code.

From this directory with stable Rust and CMake 3.20+ installed, run

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo doc --workspace --no-deps
cargo run --release -p perfecthash --example timing
```

## Check release archives

Start from a clean checkout. The staging script takes native sources from
Git HEAD and records the revision in the ignored vendor directory. Rerun it
after any change of revision. Development builds continue to use the parent
source tree. Unset SDK overrides to test the bundled sources.

When checking different revisions of the same unpublished version, use
a fresh `CARGO_HOME` and `CARGO_TARGET_DIR` for each revision. Cargo can
otherwise reuse an earlier copy of the sys crate from its temporary
registry while verifying the safe crate.

```sh
python3 scripts/stage-vendor.py --package
cargo package --workspace --list --allow-dirty
```

The helper checks the Rust workspace for uncommitted changes, then passes
`--allow-dirty` because Cargo counts the ignored vendor files as changes.
The packaged build checks the staged revision against Cargo's Git metadata
when present. Cargo verifies both archives
together using a temporary registry for the unpublished sys dependency.
Neither command uploads anything. Keep the exact dependency in sync and
release perfecthash-sys first.
