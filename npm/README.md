# perfecthash

Build a perfect hash table for distinct unsigned integers, or load a
`.phwasm1` bundle from `ph wasm pack`. This ES module includes the
WebAssembly core and TypeScript declarations. It has no runtime dependencies.

```sh
npm install perfecthash
# Or test a 1.0 release candidate:
npm install perfecthash@next
```

```js
import { buildTable, loadBundle } from "perfecthash";

const keys = new Uint32Array([0, 4, 7, 13, 21]);
const table = await buildTable(keys);
console.log(table.size, table.lookupExact(7), table.lookupExact(8)); // 5 2 null

const { simdCompiled } = table.compileJit();
const slots = table.indexMany(keys); // Uint32Array [0, 1, 2, 3, 4]
console.log(simdCompiled, slots);

const bytes = table.toBundle();
table.dispose();

const restored = await loadBundle(bytes);
console.log(restored.has(13)); // true
restored.dispose();
```

## Choose a table

- `buildTable(keys, options?)` accepts a `Uint32Array` or array of numbers
  for 32-bit keys, and a `BigUint64Array` or array of bigints for 64-bit
  keys. Query with the same type. Empty and duplicate key sets are rejected.
- The default `algorithm: "chm01"` preserves input order. It uses
  `hashFunctionId: 5` (XorShiftMultiplyRX) and `layout: "fastrange"`.
  Other layouts are `"fastrange_skew"`, `"classic"` and `"bipartite"`.
  The classic layout rejects key zero. Set `maxSolveAttempts` and
  `rngSeed` (bigint) to control the search.
- Choose `algorithm: "compactPilot"` for 64-bit keys that cannot be
  projected losslessly to 32 bits. CompactPilot assigns its own slot order.
- `loadBundle(bytes, options?)` accepts a `Uint8Array` or `ArrayBuffer`.
  It verifies any embedded keys against the table (requiring distinct slots
  below `size`, or up to `indexMask` for power-of-two CHM layouts; bundle
  verification detects corruption rather than authenticating untrusted bytes).
  To require embedded keys, pass `{ exact: true }`.

## Query and save

`table.size` counts members and `table.keyBits` reports their width.
`index(key)` and `indexMany(keys, out?)` are for **known members**. An absent
key can return another key's slot or an out-of-range value. Supply a
`Uint32Array` with room for all queries to reuse an output buffer.

For membership, `lookupExact(key)` compares the full key and returns a slot
or `null`. Use `has(key)` for a boolean. Both throw when `table.exact` is
false. Exact lookup defaults to enabled for new tables and bundles with
keys. Pass `{ exact: false }` to skip the verification index.

`compileJit()` specializes subsequent CHM lookups. On supported runtimes,
32-bit batches use four-lane SIMD128 and a scalar tail. Inspect
`simdCompiled` on the result, or pass `{ enableSimd: false }` for scalar
code. CompactPilot uses the core directly and rejects `compileJit()`.

`toBundle()` returns a standalone `Uint8Array`. Exact tables include the
original keys. Bundles omit JIT code. Call `dispose()` to release the
table's references to its WASM instance and key data.

## Load the runtime

Node.js 20+, Bun and Deno read the packaged core via `node:fs/promises`.
Browsers and workers fetch `../dist/perfecthash-core.wasm` relative to the
module. When serving the package directly, preserve the `src/` and `dist/`
directories. For a custom deployment pass `{ wasmUrl: "/assets/core.wasm" }`
or supply `{ wasmBytes }` to bypass loading. Use a URL for file overrides,
such as `new URL("./core.wasm", import.meta.url)` in Node. With a bundler
that moves the JS files, import the exported `perfecthash/perfecthash-core.wasm`
asset as a URL and pass it as `wasmUrl`. For example, with Vite use
`import wasmUrl from "perfecthash/perfecthash-core.wasm?url"` and
`await buildTable(keys, { wasmUrl })`. Run large solves in a worker.

For direct ABI access, `await createEngine(options?)` accepts the same
loader options and returns a `PerfectHashWasmEngine`. The package also
exports `readTableDescriptor` and `compileRawDogWasmJit`. Refresh views of
`engine.memory.buffer` after allocations, solves and verification.

## Build from source

Run `npm test` in the repository's `npm/` directory to install and test a
local tarball. With `tsc` on your PATH this also type-checks the consumer.
Both `npm run build` and `npm pack` stage the JavaScript modules and the
guide core checked into `npm/prebuilt/`. No compiler is needed to pack.
After a core change, run `uv run ph dev build-wasm` at the repository
root, then `npm run build -- --from-guide` in `npm/` to refresh the copy
from `docs/guide/assets/wasm/perfecthash-core.wasm`.

## License

The package includes the [Apache-2.0 license](https://github.com/tpn/perfecthash/blob/main/LICENSE)
and [third-party notices](https://github.com/tpn/perfecthash/blob/main/THIRD-PARTY-NOTICES.md).
