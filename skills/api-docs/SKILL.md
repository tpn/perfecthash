---
name: api-docs
description: Write or review PerfectHash Quarto API chapters against Cutler source contracts, binding declarations, native options, status codes and ETW events. Use when adding a public API, checking coverage or documenting a new binding.
---

# PerfectHash API documentation

## Start with the checkout

Run from the repository root with Python 3.12 or later. Choose a scratch directory outside the checkout for `OUT`.

```sh
uv run ph docs inventory --out "$OUT/all.json"
for surface in c_headers errors flags etw python wasm rust
do
    uv run ph docs inventory --surface "$surface" --out "$OUT/$surface.json"
done
```

Each individual file contains the corresponding value in `all.json`. Regenerate it after changing a declaration. Use these records to find the source and its tests.

| Surface | What to inspect |
| --- | --- |
| `c_headers` | Per-header abstracts, declarations, SAL, comments, structs, unions, enums, macros, C++17 and CUDA templates and methods. Follow `routine_source` and any `other_routines` for platform differences. |
| `errors` | Match each `PH_S_*`, `PH_I_*` or `PH_E_*` message to the unsigned HRESULT. Use the recorded severity, even when the prefix suggests another value. Groups are inferred. |
| `flags` | Compare field comments, parameter ordinals, `cli` and usage text. Check aliases and default inversions in `src/PerfectHash/ExtractArg.c`. |
| `etw` | Join events to tasks, keyword masks and template fields. Verify units and enabled conditions at the write site in the Windows code. |
| `python` | Compare `__all__` with the module signatures and the mounted Typer commands and options. |
| `wasm` | Distinguish ESM exports and re-exports from the C ABI. Describe linear-memory offsets and the bundle layout explicitly. |
| `rust` | Use crate, owner, signature and `///` documentation. Distinguish safe wrappers, the private sealing trait and `perfecthash-sys` calls. |

## Translate Cutler contracts

Keep Cutler Normal Form in C, C++ and CUDA. The parser joins the public signature to the implementation by name. A `/*++ ... --*/` file banner gives the Module Name and Abstract. A routine block gives the Routine Description, Arguments and Return Value. SAL expresses machine-checkable preconditions. Keep adjacent `//`-bordered blocks with their declaration. Adding Doxygen `@param` would create a second contract to maintain. Use `uv run ph dev tsa --check PATH` on edited continuation blocks.

New and converted public C flag sets use `typedef union _*_FLAGS` bitfields. For headers in its inventory, `python/perfecthash/docs/c_headers.py` records each union under `unions`. Read each bitfield's `bit_width` and `comment` in `fields`. The comment comes from the adjacent `//`-bordered block. Check the inline `IsValid*Flags(...)` helper for reserved bits and incompatible options. Use `IsValidPh*Flags` in standalone headers so the exported `Ph*` name check excludes the helper. If the header still declares an integer, document its actual type and masks until the API changes.

Preserve exact spelling, pointer depth and order in the signature. Give each parameter one row with its type, direction, extent, nullability and effect. Turn “Keys - Supplies the keys to hash” into “Keys to hash” and add the extent from the declaration.

| SAL | Reader contract |
| --- | --- |
| `_In_` | Caller supplies an initialized value. A pointer must be valid for reading. |
| `_In_opt_` | A pointer may be null. Explain the null behavior from the implementation. |
| `_In_reads_(Count)` | Caller provides a readable array of `Count` elements. A `_bytes_` annotation measures bytes. Preserve expressions verbatim. |
| `_Out_` / `_Out_opt_` | Caller supplies writable storage, optional only for the latter. Describe the result and when it becomes valid. |
| `_Out_writes_(Count)` | Caller provides capacity for `Count` elements. State how many are initialized on each relevant return path. |
| `_Inout_` | Give both the required initial state and the state on return. |

Use the return section and tests to distinguish failures, misses and successful statuses. Document allocation ownership, matching release calls, borrowed buffers, thread safety and CUDA stream or context lifetime separately. SAL alone cannot establish those guarantees. Where the sources leave a guarantee unspecified, say so.

## Write a chapter

Use the capability-first organization of the `cuda.coop.cutlass` reference. Start with the task the caller needs to perform. Compare variants in a table with key width, membership guarantee, output, supported backends and constraints. Then give each operation a stable heading ID, signature, contract and example. Avoid treating an unchecked slot as evidence of membership.

Use Quarto tabsets for equivalent examples. Keep the language labels stable so `ph-url-state.js` can restore the selection, for example `?lang=python#sec-exact-lookup`. Use `data-tab-group` only for explicitly synchronized groups. Verify the URL in a fresh tab after rendering.

```markdown
## Exact lookup {#sec-exact-lookup}

::: {.panel-tabset}

### C

Use `PhOnlineJitLookupExact32` to check the candidate slot.

### Python

With `exact=True`, `Table.lookup_exact_many` returns a verified slot for each member and `0xFFFFFFFF` for each miss. A slot equals the input row only when the table preserves that order.

:::
```

For a dotted definition, use `[term]{.ph-term-tip data-ph-tip="..."}` with a real key from `assets/ph-glossary-tips.js` or the research tooltip registry available on that page. Run each code sample against the documented backend, including an absent key when applicable. Link its example or regression test. Preserve the tested input and expected output.

## Extend and verify

For a new binding such as Go, add a deterministic source reader returning JSON-compatible records in source or sorted order. Register it in `SURFACES` in `python/perfecthash/docs/inventory.py`, extend `required_symbols()` for its public names, and test extraction, CLI parity and missing-name failures in `python/tests/test_docs_inventory.py`. Add `docs/guide/api/go/index.qmd` and link it from the guide navigation.

```sh
uv run pytest python/tests/test_docs_inventory.py python/tests/test_research_docs.py
uv run ph docs check-api --strict
uv run ph docs build --output "$OUT/site"
uv run ph docs check --output "$OUT/site"
```

The coverage check searches API chapters for complete identifiers. Qualify Rust methods and nested C++ types with their owners, as in `Context::new`, `Table32::index_many` and `PhDict::Span`. Before the first API chapter exists, the default command warns. An existing `api/` directory or `--strict` makes missing coverage an error. Review the actual contracts even when every name appears.

The build regenerates guide data and WASM assets and requires Quarto, Clang, wasm-ld and Node. Use a disposable source copy when another worker owns those assets. Run the `slop-guard` tool's `check_slop_file` on each changed chapter. Review flagged prose while keeping literal API names and tested code intact.
