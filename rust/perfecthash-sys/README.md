# perfecthash-sys

Unsafe Rust bindings to the host functions in
[PerfectHashOnlineJit.h](https://github.com/tpn/perfecthash/blob/main/include/PerfectHash/PerfectHashOnlineJit.h).
For ownership, error handling, and safe concurrent queries, use
[perfecthash](https://crates.io/crates/perfecthash).

The default build compiles the static `online-rawdog-jit` profile from the
repository in development or the packaged sources on crates.io. It uses the
built-in RawDog emitter without LLVM, CUDA or a network source download.
Install Rust 1.85+, CMake 3.20+ and a C/C++ toolchain. The crate supports
x86_64 and aarch64 on Linux, macOS and Windows (MSVC).

On Windows use the matching Developer Command Prompt with the Windows SDK
and the default dynamic MSVC runtime. The x64 build also needs MASM.
For a native ARM64 build, use the ARM64 MSVC tools and set
`CMAKE_GENERATOR=Ninja` with Ninja on your PATH. Use a short Cargo target
path to avoid Windows path length limits.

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
ambiguous. Static SDKs need `PerfectHashAsm.lib` on x64. Both architectures
must use the CRT's `__C_specific_handler` and `memset`. For SDKs defining their own versions,
use the DLL or the bundled build. The bundled x64 build includes only
the page-copy and page-fill assembly helpers.

Some external SDKs export `scalbn`, `__ieee754_pow` and `__ieee754_sqrt`.
These can supersede the host math library or cause a duplicate definition
at link time. The build warns when it finds these names in a selected
static Core archive or cannot inspect its index. For applications providing
these functions or linking static libm, use the bundled build or an SDK
with private math symbols. Shared SDKs retain their own exported symbols.

Cargo recursively watches dedicated SDK library directories for additions.
If a prefix contains only one of `lib` and `lib64`, this includes the
prefix itself to detect creation of the other directory. Updates to
unrelated files there can also trigger rebuilds. Use an explicit library
directory to narrow the search. Under `/usr`, system library directories, Homebrew, Conda and
`~/.local`, Cargo watches the selected libraries individually. It also
skips recursive watches of directories containing Cargo build output.
After adding a library to an unwatched directory, use
`cargo clean -p perfecthash-sys` to repeat discovery.

For an installed SDK, the build script asks the target Rust linker to
resolve every host symbol exposed by these bindings. It never executes
the probe. The bindings expose and check `PhOnlineJitImportCompactPilot`
when the selected SDK header declares it. Older compatible SDKs can
still be used without this function.

Unix discovery prefers shared libraries. Within each static installation,
it prefers standalone archives over those with a separate assembly
dependency. Use
`PERFECTHASH_LIB_DIR` and `PERFECTHASH_INCLUDE_DIR` to select a separate
static installation. On Linux, use the artifacts installed by PerfectHash
CMake or symlinks to them. Core can be an ELF shared object (`.so`) or
an archive (`.a`). A separate Asm library must be an archive. Both
regular and thin archives are supported. Custom linker scripts in place
of Core or Asm are skipped. The build uses GNU linker
`INPUT` directives to pin the selected paths, supported by GNU ld and LLD.
C++ runtimes may use platform linker scripts with normal linker search
rules. Linkers with `--dependency-file` also let Cargo watch their backing
files. Replacing one with older linkers may require cleaning the sys crate.
If a local runtime script fails but a different runtime works with the
same archives, Cargo retries discovery on later builds until repair.
For rejected archive combinations, rerun discovery after repairing
external inputs. Failed links may leave no record of those dependencies.
LTO archives need a compatible target linker.
For example, on GNU/Linux with GCC slim LTO, set both `RUSTFLAGS` and
`RUSTDOCFLAGS` to `-C link-arg=-fuse-ld=bfd` when using the GCC driver.

For an external static Unix SDK, set `CXXSTDLIB` to its C++ runtime
library name if needed. The defaults are `stdc++` on Linux and `c++` on
macOS. An empty value omits the library. The linker checks runtimes
beside the core, beside the assembly archive and at the SDK library
root before trying the platform search paths. The bundled Unix archive
requires no C++ runtime.

Linux CI targets glibc. The bundled Unix random byte provider uses
`getentropy`, available in glibc 2.25+. Other Linux C libraries are untested.
Use matching headers and binaries with hash ABI 4, the
`PhOnlineJitSetMaxSolveAttempts` export, exact lookup and D32 support.
Check `PhOnlineJitGetHashAbiVersion()` against `PH_ONLINE_JIT_HASH_ABI_VERSION`
before calling any function that takes flag pointers. The safe crate does
this in `Context::new`. Pass a reference to the corresponding flag type
such as `&PH_ONLINE_JIT_CREATE_FLAGS::FAST_RANGE` or a null input pointer
for all-zero flags.
The packed exact lookup path relies on the native CompactPilot
guarantee that every slot is in range, including queries for nonmembers.
For shared libraries, configure the platform loader to find
PerfectHashOnlineCore at runtime. An external SDK retains its own signal
handling and thread pool behavior. The bundled Unix build leaves SIGINT
to the application and solves CHM graphs on the calling thread.
Bundled Unix CHM creation leaves the application's C random sequence
alone. The bundled solver stores its context in compiler-managed
thread-local storage. External Unix builds with a pthread key
constructor can terminate the host if all keys are in use.
The bundled Windows build requires no standard handles and
leaves console input to the host. It uses ordinary pages without
enabling token privileges. External SDKs may reseed the C random
generator on Unix. On Windows they may read and flush console input
and enable the lock-memory privilege.

Bundled Chm01 uses a single solver regardless of the concurrency limit.
Parallel CHM workers can race on the winning graph and context state.
With external SDKs, set the CHM concurrency limit to one as the safe crate
does. Windows SDKs also need synchronized access to the stop flag shared
between the coordinator and worker. The bundled build uses interlocked
operations on a dedicated field.

Bundled Unix CompactPilot creates joinable workers explicitly. When using
an external Unix SDK that inherits detached thread defaults, set the
CompactPilot concurrency limit to one before creating a table. The safe
wrapper applies this limit for external Unix SDKs.

The bundled build clears its thread-local context on every CHM creation
exit. Some external SDKs leave a pointer to stack storage in thread-local
state on early creation failures, including invalid concurrency overrides.
With these SDKs, isolate CHM creation on a fresh worker thread and join it
before releasing handles on another thread. The safe crate does this for
external SDKs. The bundled Windows build skips the unused file pool and
reserves main pool workers after applying the CHM concurrency cap. Windows
adds two slots for callbacks and uses separate error and completion pools.
Older SDKs may reserve workers for all processors before applying the cap.
External Windows SDKs that allocate this pool without closing it can leak
resources on repeated CHM builds. Use the bundled build or a corrected SDK.

Check HRESULTs before reading outputs. Keep contexts alive through table
release and serialize lifecycle operations. When contexts overlap, close
the first factory last so the native library releases all shared components.
The safe wrapper handles this ordering automatically. Concurrent lookups require
a stable compiled table and separate output buffers. Never recompile or
release a table with outstanding queries. The separate device API in
PerfectHashCuda is outside the scope of these bindings.

## Bundled sources

The crate shares the native solver's Philox-4x32-10 generator and stages
it as `vendor/src/PerfectHash/RngPhilox4x32.c`. The online Unix build supplies
the same bitmap, memory and string helpers as the native library.
It omits the CLI and file output.

The Rust bindings and first-party native code use [Apache-2.0](LICENSE).
The archive retains the bundled sources' [third-party notices](licenses/THIRD-PARTY.txt).
