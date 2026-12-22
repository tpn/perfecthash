# perfecthash-sys

Unsafe Rust bindings to the host functions in
[PerfectHashOnlineJit.h](https://github.com/tpn/perfecthash/blob/main/include/PerfectHash/PerfectHashOnlineJit.h).
For ownership, error handling, and safe concurrent queries, use
[perfecthash](https://crates.io/crates/perfecthash).

The default build compiles the static `online-rawdog-jit` profile from the
repository in development or the packaged sources on crates.io. It uses the
built-in RawDog emitter without LLVM, CUDA or a network source download.
Install Rust 1.85+, CMake 3.20+ and a C/C++ toolchain. Supported targets are x86_64 and
aarch64 on Linux and macOS, and x86_64 MSVC on Windows. On Windows use an
x64 Developer Command Prompt with the Windows SDK, MASM and the default
dynamic MSVC runtime.
Use a short Cargo target path to avoid Windows path length limits.

To use an existing compatible SDK, use absolute paths and set either

- `PERFECTHASH_PREFIX` to its install prefix, or
- both `PERFECTHASH_INCLUDE_DIR` and `PERFECTHASH_LIB_DIR` to the directories
  containing `PerfectHash/PerfectHashOnlineJit.h` and the OnlineCore library.

Choosing an external Unix SDK for Chm01 requires a build whose pool
initialization handles thread creation failures without throwing across
the C ABI or terminating the process. The ABI version does not encode
this property. SDKs using the original BS thread pool can abort on
resource exhaustion even with a solver limit of one. They allocate both
pools before applying that limit. Use the default bundled build if you
cannot verify the SDK's behavior.

On Windows, set `PERFECTHASH_STATIC=1` for a static SDK or
`PERFECTHASH_STATIC=0` for an import library if automatic detection is
ambiguous. Static SDKs need `PerfectHashAsm.lib` and must use the CRT's
`__C_specific_handler`. For SDKs that define their own handler, use the
DLL or the bundled build so the host can handle exceptions before opening
a context.

Cargo recursively watches dedicated SDK library directories for additions.
If a prefix contains only one of `lib` and `lib64`, this includes the
prefix itself to detect creation of the other directory. Updates to
unrelated files there can also trigger rebuilds. Use an explicit library
directory to narrow the search. Under `/usr`, system library directories, Homebrew, Conda and
`~/.local`, Cargo watches the selected libraries individually. After adding
a library to such a tree, use `cargo clean -p perfecthash-sys` to repeat
discovery.

For an installed SDK, the build script asks the target Rust linker to
resolve all host symbols. It never executes the probe. Unix discovery
prefers shared libraries, then standalone archives, then archives with
a separate assembly dependency within each static installation. Use
`PERFECTHASH_LIB_DIR` and `PERFECTHASH_INCLUDE_DIR` to select a separate
static installation. Linux SDKs require a linker supporting GNU
`INPUT` and `SEARCH_DIR` scripts, such as GNU ld or LLD. The build pins
the selected SDK binaries. It also follows chains of simple forwarders
inside the SDK. Each file can contain a single `INPUT(-lname)` or
`GROUP(-lname)` directive with optional whitespace and a trailing
semicolon, up to 4 KiB. A single absolute path also works in place of
`-lname`. For Core and Asm, a missing named input fails discovery of
that candidate. Other scripts, including scripts with comments,
follow the linker's normal search rules. Use absolute paths in such
scripts if downstream library search paths could conflict.
With GNU ld or LLD supporting `--dependency-file`, Cargo also tracks
backing files named in linker scripts. If a forwarder input is missing or
an input of a previously working SDK disappears, Cargo may repeat discovery on each build until
the file is restored. With older linkers, clean the sys
crate after replacing such a file. LTO archives need a compatible target linker.
For example, on GNU/Linux with GCC slim LTO, set both `RUSTFLAGS` and
`RUSTDOCFLAGS` to `-C link-arg=-fuse-ld=bfd` when using the GCC driver.

For an external static Unix SDK, set `CXXSTDLIB` to its C++ runtime
library name if needed. The defaults are `stdc++` on Linux and `c++` on
macOS. An empty value omits the library. The linker checks runtimes
beside the core, beside the assembly archive and at the SDK library
root before trying the platform search paths. The bundled Unix archive
requires no C++ runtime.

Linux CI targets glibc. Other Linux C libraries are untested.
Use matching headers and binaries with hash ABI 2, exact lookup and D32
support. For shared libraries, configure the platform loader to find
PerfectHashOnlineCore at runtime. An external SDK retains its own signal
handling and thread pool behavior. The bundled Unix build leaves SIGINT
to the application and starts solver workers only for submitted graphs.
If a worker cannot start, the submitting thread completes that work.

Both bundled Unix solvers explicitly create joinable workers. When using
an external Unix SDK that inherits detached thread defaults, set the
CompactPilot concurrency limit to one before creating a table. The safe
wrapper applies this limit for external Unix SDKs.

The bundled build clears its thread-local context on every CHM creation
exit. Some external SDKs leave a pointer to stack storage in thread-local
state on early creation failures, including invalid concurrency overrides.
With these SDKs, isolate CHM creation on a fresh worker thread and join it
before releasing handles on another thread. The safe crate does this for
external SDKs. The bundled Windows build also skips the unused file pool.
External Windows SDKs that allocate this pool without closing it can leak
resources on repeated CHM builds. Use the bundled build or a corrected SDK.

Check HRESULTs before reading outputs. Keep contexts alive through table
release and serialize lifecycle operations. Concurrent lookups require
a stable compiled table and separate output buffers. Never recompile or
release a table with outstanding queries. The separate device API in
PerfectHashCuda is outside the scope of these bindings.

## Bundled sources

The crate uses an independent implementation of the Philox-4x32-10
solver RNG in place of the upstream implementation. The package stages
it as `vendor/src/PerfectHash/RngPhilox4x32.c`. The online Unix build supplies
its own bitmap operations for graph verification and key statistics.
It omits the upstream CLI, file handling helpers and their ReactOS imports.

The Rust bindings use BSD-3-Clause. The bundled native sources retain
their individual notices. The archive includes the Apache-2.0 text and
third-party source notices in `licenses`. The manifest lists the
Apache-2.0 files under `package.metadata.perfecthash`.
