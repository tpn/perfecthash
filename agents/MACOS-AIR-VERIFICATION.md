# macOS verification before a PR

GitHub Actions runs the macOS workflow and the macOS Rust jobs on pushes to
`main` and manual dispatches. Before opening or updating a PR that changes
native C/C++ sources or headers, build files, CLI or code generation, Python
or Rust, run the arm64 baseline below. Pure documentation, UI, WASM or CUDA
changes are exempt. Record the commit and results in the PR description or
work notes.

## Select checks

Include every applicable group in the Bash `checks` array. Use `checks=()`
for the baseline alone.

| Change | Group | Additional checks |
| --- | --- | --- |
| CLI, `PerfectHashFileWork` or codegen | `cli` | All CLI CTests |
| Python or packaging | `python` | Python tests against the installed prefix |
| Public headers, OnlineJit, SDK, x86-64 Darwin or CMake exports | `sdk` | Installed clients and Intel Mach-O compile and link |
| Rust or OnlineCore FFI | `rust` | Rust workspace tests |

## Run from the repository root

Use the committed tree. Leave `~/src/perfecthash` on the remote host
untouched. The script creates a unique temporary directory, removes it on
exit and caps build parallelism at six jobs. The Intel build is compile-only.
Do not run AVX or VAES JIT tests under Rosetta 2.

```bash
(
set -eo pipefail
checks=(cli python)
git rev-parse HEAD
REMOTE_TMP=$(ssh -x -o BatchMode=yes air 'mktemp -d /tmp/ph-air-check-XXXXXXXX')
trap 'ssh -x -o BatchMode=yes air "rm -rf -- $REMOTE_TMP"' EXIT
git archive --format=tar HEAD | gzip -1 |
  ssh -x -o BatchMode=yes air "mkdir $REMOTE_TMP/src && tar -xzf - -C $REMOTE_TMP/src"

ssh -x -o BatchMode=yes air bash -s -- "$REMOTE_TMP" "${checks[@]}" <<'REMOTE'
set -eo pipefail
REMOTE_TMP=$1
shift
source "$HOME/mambaforge/etc/profile.d/conda.sh"
conda activate dev-macos_os-macos_arch-arm64_py-313_cuda-none_compiler-llvm
export MACOSX_DEPLOYMENT_TARGET=14.0
export CMAKE_BUILD_PARALLEL_LEVEL=6
cd "$REMOTE_TMP/src"
cmake --preset ninja-multi -DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF
cmake --build build --config Release -j 6
ctest --test-dir build -C Release -L fast --no-tests=error --output-on-failure -j 4

for group in "$@"; do
  case "$group" in
    cli)
      ctest --test-dir build -C Release -R '^perfecthash[.]cli[.]' \
        --no-tests=error --output-on-failure -j 3
      ;;
    python)
      cmake --install build --config Release --prefix "$REMOTE_TMP/prefix"
      (
        unset PYTHONPATH
        python -m venv "$REMOTE_TMP/venv"
        source "$REMOTE_TMP/venv/bin/activate"
        python -m pip install --no-cache-dir -e '.[dev]'
        PERFECTHASH_PREFIX="$REMOTE_TMP/prefix" env -u PYTHONPATH pytest -q python/tests
      )
      ;;
    sdk)
      cmake --install build --config Release --prefix "$REMOTE_TMP/prefix"
      cmake -S tests/installed-online-jit -B client -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$REMOTE_TMP/prefix"
      cmake --build client -j 6
      env -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH \
        ctest --test-dir client --no-tests=error --output-on-failure
      (
        unset CC CXX CFLAGS CXXFLAGS LDFLAGS SDKROOT CONDA_BUILD_SYSROOT
        CC=/usr/bin/clang CXX=/usr/bin/clang++ cmake --preset ninja-multi-macos-x86_64 \
          -DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF -DPERFECTHASH_ENABLE_LLVM=OFF
        cmake --build build-macos-x86_64 --config Release -j 6
      )
      ;;
    rust)
      (cd rust && cargo test --workspace -j 6)
      ;;
    *) echo "Unknown check group: $group" >&2; exit 1 ;;
  esac
done
REMOTE
)
```
