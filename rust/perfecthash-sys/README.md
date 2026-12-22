# perfecthash-sys

Unsafe Rust bindings to the host functions in
[PerfectHashOnlineJit.h](https://github.com/tpn/perfecthash/blob/main/include/PerfectHash/PerfectHashOnlineJit.h).
For ownership, error handling, and safe concurrent queries, use
[perfecthash](https://crates.io/crates/perfecthash).

The default build compiles the static `online-rawdog-jit` profile from the
repository in development or the packaged sources on crates.io. It uses the
built-in RawDog emitter without LLVM, CUDA or a network source download.
Install CMake 3.20+ and a C/C++ toolchain. Supported targets are x86_64 and
aarch64 on Linux and macOS, and x86_64 MSVC on Windows. On Windows use an
x64 Developer Command Prompt with the Windows SDK and MASM installed.
Use a short Cargo target path to avoid Windows path length limits.

To use an existing compatible SDK instead, set either

- `PERFECTHASH_PREFIX` to its install prefix, or
- both `PERFECTHASH_INCLUDE_DIR` and `PERFECTHASH_LIB_DIR` to the directories
  containing `PerfectHash/PerfectHashOnlineJit.h` and the OnlineCore library.

Use matching headers and binaries with hash ABI 2, exact lookup and D32
support. For shared libraries, configure the platform loader to find
PerfectHashOnlineCore at runtime. An external SDK retains its own signal
handling behavior. The bundled Unix build leaves SIGINT to the application.

Check HRESULTs before reading outputs. Keep contexts alive through table
release and serialize lifecycle operations. Concurrent lookups require
a stable compiled table and separate output buffers. Never recompile or
release a table with outstanding queries. The separate device API in
PerfectHashCuda is outside the scope of these bindings.
