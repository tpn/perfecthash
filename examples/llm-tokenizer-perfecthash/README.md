# Exact BPE over complete pieces

This standalone C++17 consumer of PerfectHashOnlineCore uses Python for
vocabulary preparation and regex splitting. It targets ordinary UTF-8 text
with tiktoken 0.14.0 and the two base encodings in `verify.py`. Treat the
low-level model constructor as an internal interface. It expects trusted
vocabulary, cache and rule data from `plan.py` for one encoding.

From the repository root with CMake 3.20+, Python 3.10+ and a C++17 compiler,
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

CTest uses an offline byte permutation and synthetic merges. The verification
script downloads the standard vocabularies on first use and compares every ID
with Rust tiktoken. Pass `--train TRAIN.txt TEST.txt` for a disjoint training
corpus and held-out input. Keep the oracle check when changing regex or
Unicode versions. The Python and Rust regex engines can differ.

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
