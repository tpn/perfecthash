# PerfectHash agent guide

## Cutler Normal Form (CNF)

Apply these rules to C, headers, generated C templates and C-style CUDA kernels.

- Use PascalCase for functions, parameters, fields, locals, loop counters, enum
  members and macro parameters. Omit Hungarian prefixes.
- Use `_UPPER_SNAKE_CASE` struct and union tags, `UPPER_SNAKE_CASE` typedefs,
  macros and constants, and `P` or `PC` pointer typedefs. Prefer NT types
  internally. Standalone ABI headers may use standard C types.
- Define new and revised PerfectHash flag sets as documented
  `typedef union _*_FLAGS` bitfields, including in standalone `<stdint.h>`
  headers. Never use `#define *_FLAG_*` masks (`1u << N` or `0x...`) or raw
  `uint32_t` or `ULONG` flags. Border each bit's comment with `//` lines.
  Name padding `Unused` or `Reserved` and reject nonzero padding in an
  inline `IsValid*Flags()` helper. Provide `AsLong`/`AsULong` or
  `AsLongLong`/`AsULongLong` views. Put the unsigned word first in standalone
  headers. Check size with `C_ASSERT`, `_Static_assert` or C++ `static_assert`.
- Pass flags by pointer, e.g. `_In_opt_ PCPH_*_FLAGS` for optional input or
  `_Out_ PPH_*_FLAGS` for required output. Embed `PH_*_FLAGS Flags;` in structs.
- Only three freestanding WebAssembly JS exports may take `PH_WASM_FLAGS`
  by value when converted. For `PhWasmSolveChm01`, `PhWasmBuildChm01FromSeeds`
  and `PhWasmBuildChm01FromSeedsEx`, use Clang's `transparent_union` in the
  wasm32 C build so the `i32` carries the bits. An ordinary union can pass
  an address. See [Flag bitfield unions][flags].
- Declare locals and loop counters at the top of the block. Keep C clean
  under `-Wdeclaration-after-statement`.
- Put qualifiers and return type on separate lines above the column-0 function
  name. Indent each SAL-annotated parameter and the closing `)` four spaces.
  Start the function body at column 0. Brace all control flow.
- Use four spaces, target 80 columns, use `/*++ ... --*/` file banners and
  surround multiline comments with `//` lines.

[flags]: docs/guide/developer-guide/nt-runtime-and-cnf/index.qmd

## Hash selection

Use `IsGoodPerfectHashHashFunctionId()` in `include/PerfectHash/PerfectHash.h`.
`PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY` defines the curated set of
`MultiplyShiftR`, `MultiplyShiftRX`, `Mulshrolate2RX`, `Mulshrolate4RX`,
`XorShiftMultiplyRX` and `MultiplyXorShiftMultiplyRX`.

## Preflight

```sh
uv run ph dev lint
uv run ph docs check-api
uv run ph docs build
uv run ph docs check
```

## Mandatory gates

- Before opening or updating a PR touching native C/C++, CMake or other build
  files, CLI/codegen, Python or Rust, follow [macOS checks](agents/MACOS-AIR-VERIFICATION.md).
- Follow the [RoboRev playbook](agents/ROBOREV-PLAYBOOK.md) after every commit
  and run the branch matrix before each push or PR update.
- Apply the [review guardrails](agents/REVIEW-GUARDRAILS.md) including the
  three-round cap and trusted local filesystem model.
- See [review scope](agents/ROBOREV-CONTEXT.md), [local commands](agents/ROBOREV-LOCAL.md)
  and [new clone setup](agents/ROBOREV-BOOTSTRAP.md).

## Task guides

- [Generated files and enum capacity](agents/GENERATED-FILES.md) and [checklist](skills/add-new-file/SKILL.md)
- [Quarto and API chapters](skills/api-docs/SKILL.md)
- [RawDog JIT offline compilation and disassembly](skills/rawdog-jit-asm/SKILL.md)
- [Conda packaging](skills/perfecthash-conda-packaging/SKILL.md)
- For [releases](skills/perfecthash-release-engineering/SKILL.md) from 1.0 onward,
  follow [Semantic Versioning](CONTRIBUTING.md#versioning-and-licensing).
  Use a patch for backward-compatible bug, packaging and documentation fixes,
  a minor release for compatible additions and a major release for breaking
  changes to the stable API or ABI.
- [UI React app and runner](skills/improved-ui/SKILL.md) and [example conventions](examples/AGENTS.md)
