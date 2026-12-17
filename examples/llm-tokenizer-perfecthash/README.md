# Exact BPE over complete pieces

This standalone C++17 consumer of PerfectHashOnlineCore uses Python for
vocabulary preparation and a native scanner for ordinary UTF-8 text
with tiktoken 0.14.0 and the two base encodings in `verify.py`. Treat the
low-level model constructor as an internal interface. It expects trusted
vocabulary, cache and rule data from `plan.py` for one encoding.

From the repository root with CMake 3.20+, CPython 3.10+ and a C++17 compiler,
install numpy, regex, tiktoken==0.14.0 and pybind11 in your environment. For
a single-configuration build on Linux run

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit \
  -DPERFECTHASH_ENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/prefix"
cmake --build build/sdk --target install
example=examples/llm-tokenizer-perfecthash
cmake -S "$example" -B build/bpe -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/prefix" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build build/bpe
ctest --test-dir build/bpe --output-on-failure
PYTHONPATH=build/bpe python "$example/verify.py" "$example/model.cpp"
```

CTest uses an offline byte permutation and synthetic merges. CMake 3.20
and 3.21 replace PYTHONPATH during tests. Install Python dependencies in
the selected interpreter or use CMake 3.22+ to retain PYTHONPATH.
The verification script downloads the standard vocabularies on first use
and compares every ID with Rust tiktoken. Pass `--train TRAIN.txt TEST.txt`
for a disjoint training corpus and held-out input.

## Native piece boundaries

Call `prepare = native.splitter(enc)` once with a stock `cl100k_base` or
`o200k_base` encoding. Call `model.encode(*prepare(text))` on CPU or
`model.encode(*prepare(text), 1)` after preparing the GPU model. Pass
`prepare=prepare` to `encode_allowed` to use the same scanner between
allowed special literals. Input strings must encode to valid UTF-8 in at
most 2,147,483,647 bytes. Use separate calls for independent records.

At setup, six one-character patterns select Unicode scalar values in
tiktoken's Rust engine. A byte-only vocabulary makes the matched bytes
observable. The resulting immutable class table occupies 1,114,112 bytes
and is shared across the two encodings. This avoids depending on the
Unicode version of Python's regex engine. The low-level scanner expects
the trusted table from `native.unicode_classes()`.

The C++ scanner reads CPython's one-, two- or four-byte characters and
returns UTF-8 bytes with uint32 offsets starting at zero. ASCII offsets
are already byte offsets. Other strings use the UTF-8 widths of their
characters. The scanner implements both patterns directly, including
the overlapping uncased letters and marks in o200k, without a per-record
regex fallback. Keep the version pin and retest if either pattern changes.

The verifier checks boundaries independently of final IDs by giving
every substring of short test cases a unique rank. Each Rust match then
produces exactly one ID. The original Python regex path remains available
for comparison and cache training. Its Unicode classifications can differ.
The benchmark checks the selected paths against Rust IDs and stops on a
mismatch. Cache hits always require a complete, byte-verified piece.

An eventual merged span cannot have had an earlier merge across its boundary.
Removing outside merges keeps the internal rank ordering and leftmost tie
break. Replaying each token to its last two components therefore recovers
the only final pair needed for that token. Preparation rejects unreachable
or non-monotone entries. This restriction matters for custom vocabularies.

One CompactPilot index addresses 54-bit rules in 64-bit slots. Checking both
18-bit inputs makes non-member lookups safe. Another addresses complete
pieces by digest and verifies their length and bytes before emitting one to
three packed IDs. Digest collisions fall back to byte BPE. Never cache an
arbitrary substring or cross a piece boundary. Single bytes use their actual
ranks. The heap orders merges by rank then byte offset, including long runs.
`Model.storage` counts the logical lookup data including payloads, byte
verification pool and remaps. It excludes code, object and allocator overhead.

## CUDA and baselines

Configure the consumer with `-DBPE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`
for an RTX 5080. Choose your architecture explicitly. Add
`-DCUCO_ROOT=/path/to/cuCollections` for the optional map comparison
(tested with e7283ed941badd33cbffcf820bcc47a65545f07d and CUDA 13.5).
Build the SDK with `-DPERFECTHASH_USE_CUDA=ON` and the matching architecture
to enable ordered Chm02. Omit unavailable modes from these commands.
Windows staging has been checked with PE fixtures only. Native Windows
execution is unverified. Build with dumpbin or objdump available. For mixed CUDA
majors make the solver runtime available beside the solver DLL or in
the build environment's PATH. The build stages it beside the extension.
Use CMake list-compatible paths for the SDK, toolkit and build tools.
For a common CUDA major use a toolkit at least as recent as the SDK's
or set `-DBPE_CUDART_DLL=C:/path/to/cudart64_12.dll` (adjust the major).
For a cross-build with conflicting runtimes at the same relative path
in multiple roots, use CMake 3.25+ for candidate validation or set
the override explicitly. The filename alone cannot establish ABI compatibility. Windows validates
the extension imports at import time and the solver imports on ordered
preparation. Run the CUDA tests in a fresh Python process with the staged
runtime.
A CUDA build links the CUDA driver and requires it at import time.
Keep the upload context alive and current during model replacement and
destruction. A fresh worker borrows that context only while encoding.
Encoding rejects a different current context even on the same GPU.
Retain a reference on the owning thread until all workers have joined.
Do not reset the device during use. After a CUDA error retire the worker.
Cleanup is best effort when the driver stops reporting its current frame.

CUDA needs a vocabulary with merges. CPU also accepts byte-only models.

```sh
export PYTHONPATH=build/bpe
BPE_TEST_MODES="global shared cuco ordered" compute-sanitizer --tool memcheck \
  --leak-check full --error-exitcode 86 python "$example/offline.py"
python "$example/corpora.py" train.parquet test.parquet /tmp/bpe-text
python "$example/verify.py" --train /tmp/bpe-text/train.txt \
  --gpu global --gpu shared --gpu cuco --gpu ordered \
  /tmp/bpe-text/{test.txt,code.txt,min.json,cl100k_base.txt,o200k_base.txt}
python "$example/benchmark.py" /tmp/bpe-text/test.txt --hf \
  --gpu global shared cuco ordered --encoding o200k_base > sizes.csv
python "$example/benchmark.py" /tmp/bpe-text/test.txt --splitter both \
  --gpu shared cuco --encoding o200k_base --trials 6 > paired.csv
python "$example/benchmark.py" /tmp/bpe-text/test.txt --sizes 1048576 \
  --train /tmp/bpe-text/train.txt --capacity 0 1000 10000 250000 \
  --gpu global shared cuco > cache.csv
python "$example/wordpiece.py" vocab.txt /tmp/bpe-text/test.txt
```

Use pyarrow with the [WikiText-2 raw train and test splits](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1).
The output directory must be new. Hugging Face checks use tokenizers 0.22.2.
The separate WordPiece benchmark takes the [BERT uncased vocabulary](https://huggingface.co/google-bert/bert-base-uncased/blob/main/vocab.txt)
and checks normalized whitespace-delimited words against the library's
WordPiece model. It compares a C++ trie with parallel prefix lengths on
CUDA. Both use greedy continuation markers, a 100-code-point limit and
whole-word unknown rollback. The elapsed time includes Python input
and output conversions. This isolates segmentation from normalization.

On CUDA a piece kernel queues misses of at most 32 bytes. A warp uses its
live mask as a linked list and performs one leftmost minimum-rank merge per
round. All lanes participate in collectives. Global and shared CompactPilot,
a half-full linear-probing cuco map and ordered Chm02 use the same warp
algorithm and one block per SM. Shared mode stages pilots per block and
leaves the remap global. Blocks with no queued work skip staging. Ordered mode verifies an injective projection
for the build keys and checks all 36 bits on probes. Dense ranks start at
256. Ordered mode targets the two named vocabularies. Its bounded search
tries 2,048 seeds and rejects a dictionary if no projection works. The cuco path is a matched lookup control inspired by
[LLBPE](https://arxiv.org/abs/2610.04951) and
[GPUTOK](https://arxiv.org/abs/2603.02597). It does not reproduce either
paper's full system. The host resolves longer misses and packs the output
in piece order. The allowed-special helper in `plan.py` searches for the
opening sentinel and verifies complete literals before ordinary splitting.

## Reading the CSV

`--splitter native` is the default. Use `regex` for the old path or
`both` for paired trials that alternate order on the same lookup model.
Paired runs round odd trial counts up to the next even number for all
methods so each splitter goes first equally often. The CSV records the
actual count. Training and regex splitting share one compiled pattern.
Setup includes compilation once on any row needing either operation.
`split_setup_ms` charges the initial table construction or regex compilation
to each applicable row. `split_table_bytes` counts only the explicit host
class table. The separate `table_bytes` column covers lookup storage.

The three command-line runners pin the CompactPilot builder to the CPU
even when the parent shell sets `PERFECT_HASH_PILOT_CUDA=1`. The GPU
mode selects the lookup path.

Each batch uses independent records of up to 64 KiB. The generator repeats
the input and pads split UTF-8 code points with spaces. Every engine sees
the same records. Million-token single prompts are separate oracle cases.
The multi-thread baseline requests eight threads even for a single record.

- Setup starts with an already loaded encoding and includes splitter setup,
  rule recovery,
  cache training, index construction, JIT and device setup as applicable.
  Each GPU mode builds its own RawDog host model to exclude teardown of
  the previous GPU table. CUDA initialization can accrue to the first device mode. The vocabulary
  and input file loads are common exclusions. Setup resolves the kernels
  used by each mode, including first-use loading with lazy modules. The
  resolver is shared and its first load can accrue to the first GPU mode.
  Later rows in the same context reuse previously loaded kernels.
  An untimed correctness call warms the data path before each measurement.
- The reference time is the median wall time to return Python ID lists.
  The example times each pass from Python strings to a NumPy ID array,
  including UTF-8 encoding, splitting and batch assembly (`split_ms`).
  The reported medians need not add up. GPU wall time includes allocation,
  transfers, CPU fallback and packing. MB/s and Mtokens/s use decimal units.
- GPU resident time covers the synchronized resolver and merge kernels plus
  queue reset. Its output is sparse and may require CPU fallback. Upload
  includes output initialization. CPU resident time includes output packing.
  Compare GPU resident times only with each other.
- Table bytes include verification and payloads on the selected processor.
  The hybrid path also retains its CPU model. Scratch counts explicit device
  batch buffers. External baseline storage is unreported.
- K is the first positive reuse count recovering setup against one-thread
  tiktoken at the measured per-pass difference. A blank means no sustained
  crossover. The six piece counts come from the CPU path, with whole hits
  grouped by 1, 2–8, 9–16 and longer byte lengths, followed by cache and
  tail. Entries reports actual cache size, capped by available training data.
