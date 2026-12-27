# Capture CPython 3.12 entry streams

The optional x64 launcher starts a fresh interpreter with `Py_BytesMain`.
Only calls in the instrumented Python library count. It records bootstrap,
import/parse, compute and teardown, including interpreter finalization.
The three supplied batches are single-threaded. Use this recorder only for
these batches on an invariant TSC machine. For other compilers, check that
`Record` contains no calls or SIMD instructions before running it.

## Linux with GCC

From the example directory, use a fresh scratch directory on a filesystem
with room for the CPython build, traces and temporary files.

```sh
example=$PWD
mkdir -p "$HOME/trace-scratch"
cd "$HOME/trace-scratch"
git clone --depth 1 -b v3.12.15 https://github.com/python/cpython.git src
mkdir fentry
(cd fentry && CFLAGS="-O3 -pg -mfentry -fno-omit-frame-pointer" \
    ../src/configure --enable-shared --without-ensurepip && make -j8)
g++ -std=c++17 -O3 -fPIC -DTRACE_EXPORT_FENTRY -Wl,-E -Ifentry -Isrc/Include \
    "$example/python/capture.cpp" "$example/fentry_x86_64.S" \
    -Lfentry -lpython3.12 -ldl -o fentry/capture
python3 "$example/extract_rvas.py" fentry/libpython3.12.so --mode fentry \
    --keys image.keys --symbols symbols.json
for name in py_cli_startup_imports py_compiler_ast_pipeline py_data_etl_batch
do
    mkdir "$name"
    cp image.keys symbols.json "$name"
    (cd "$name" && LD_LIBRARY_PATH=../fentry PYTHONHASHSEED=1 \
        PYTHONPYCACHEPREFIX="$PWD/empty" ../fentry/capture -s -B \
        "$example/python/workloads.py" "$name")
    python3 "$example/python/summarize.py" "$name"
done
```

The launcher exports `__fentry__` to the dynamic loader. Keep the library
and launcher together in the build directory, which also supplies
`pybuilddir.txt` and the interpreter's path to the standard library.

## Windows with MSVC

Use an x64 Native Tools command prompt for VS 2022 with Python on PATH.
From the example directory, choose an empty scratch directory. Build only
the CPython core and the modules it needs, using CPython's pinned zlib.

```bat
set "example=%CD%"
mkdir "%TEMP%\trace-scratch"
cd /d "%TEMP%\trace-scratch"
git clone --depth 1 -b v3.12.15 https://github.com/python/cpython.git src
cd src
git clone --depth 1 -b zlib-1.3.1 https://github.com/python/cpython-source-deps.git externals\zlib-1.3.1
call "%example%\python\build.cmd"
set "out=PCbuild\amd64"
python "%example%\extract_rvas.py" %out%\python312.dll --mode penter --objdump dumpbin --map %out%\python312.map --keys image.keys --symbols symbols.json
set PYTHONHASHSEED=1
set "PYTHONPYCACHEPREFIX=%CD%\empty"
for %n in (py_cli_startup_imports py_compiler_ast_pipeline py_data_etl_batch) do (
    mkdir %n
    copy image.keys %n
    copy symbols.json %n
    pushd %n
    ..\%out%\capture.exe -s -B "%example%\python\workloads.py" %n
    python "%example%\python\summarize.py" .
    popd
)
```

## Controls and outputs

Use a separate fresh source/build for the uninstrumented control. On
Linux remove `-pg -mfentry` from CFLAGS. On Windows pass
`/p:TraceBaseline=true` to `build.cmd`. Set `TRACE_MODE=off` for this
control. On an instrumented build `off` disables the callback,
`count` counts entries, and the default records up to 134,217,728 entries.
The timer spans `Py_BytesMain` and excludes writing the files.

* `image.keys` and `symbols.json` describe the exact image. Build changes
  can change RVAs. Keep the matching files together.
* `trace.bin` holds packed little-endian `<IH` records (RVA and window ID).
  `windows.csv` maps IDs to phases and approximate nanoseconds since launch,
  using TSC readings scaled to elapsed steady-clock time. A new window starts
  at each multiple of 65,536 events and at each phase transition.
* `summary.json` contains the complete histogram, phase counts, timestamped
  windows and the top 1%, 5% and 10% of static RVAs, rounded up. Counts
  break ties by ascending RVA. Use `--workload NAME` with `summarize.py`
  to override the directory name.

## Live entry costs

These are median wall times in milliseconds inside `Py_BytesMain` for
CPython 3.12.15 on AMD Ryzen Threadripper PRO 7975WX systems. Each run
started a fresh process pinned to one logical CPU. The four modes ran
in alternating forward and reverse order for eight rounds on Linux
(GCC 13.3) and six on Windows (MSVC 19.44). Baseline omits instrumentation.
Off still takes the entry trampoline. Capture includes writing the buffer
in memory and excludes flushing it to disk.

| System and batch | Baseline | Off | Count | Capture | Count overhead (ns/entry) |
|---|---:|---:|---:|---:|---:|
| Linux Imports | 147.30 | 181.57 | 251.47 | 364.08 | 4.95 |
| Linux AST | 105.95 | 132.16 | 189.54 | 276.31 | 5.22 |
| Linux ETL | 108.49 | 133.24 | 188.24 | 264.75 | 5.22 |
| Windows Imports | 118.90 | 138.67 | 174.44 | 216.49 | 2.32 |
| Windows AST | 89.57 | 106.49 | 132.96 | 165.21 | 2.36 |
| Windows ETL | 89.77 | 104.20 | 130.58 | 160.20 | 2.29 |

Count overhead divides the difference between Count and Baseline by
the median entry count in Count mode. It includes changes to generated
code and layout. The launcher only counts or records entries here.
The main benchmark measures lookup strategies on the recorded streams.
