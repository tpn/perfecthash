// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import {
  LAYOUT_CATALOG,
  PH_WASM_FLAGS,
  PerfectHashWasmEngine,
  compileRawDogWasmJit,
  defaultMaxSolveAttemptsForHash,
  describeWasmStatus,
  inspectBundleHeader,
  readTableDescriptor,
} from "../dist/perfecthash-wasm.mjs";

export { PerfectHashWasmEngine, compileRawDogWasmJit, readTableDescriptor };

export async function createEngine({ wasmBytes, wasmUrl } = {}) {
  let coreWasmSource = wasmBytes;
  if (coreWasmSource === undefined) {
    const url = wasmUrl === undefined
      ? new URL("../dist/perfecthash-core.wasm", import.meta.url)
      : new URL(wasmUrl, globalThis.location?.href ?? import.meta.url);
    if (url.protocol === "file:") {
      // Keep the Node builtin out of browser bundles.
      const fs = "node:fs/promises";
      const { readFile } = await import(/* webpackIgnore: true */ fs);
      coreWasmSource = await readFile(url);
    } else {
      coreWasmSource = url.href;
    }
  }
  const engine = await PerfectHashWasmEngine.create({ coreWasmSource });
  if (engine.E.PhWasmGetAbiVersion() !== 1) {
    throw new Error("Unsupported PerfectHash WebAssembly ABI version");
  }
  return engine;
}

function check(status) {
  if (status !== 0) throw new Error(describeWasmStatus(status));
}

function alloc(E, bytes) {
  if (bytes > 0xffffffff) throw new RangeError("Buffer exceeds WASM32 address space");
  const ptr = E.PhWasmAlloc(bytes, 16) >>> 0;
  if (!ptr) throw new Error("Out of WebAssembly memory");
  return ptr;
}

function checkKey(key, wide) {
  if (wide) {
    if (typeof key !== "bigint" || key < 0n || key > 0xffffffffffffffffn) {
      throw new RangeError("Expected a 64-bit unsigned bigint key");
    }
  } else if (!Number.isInteger(key) || key < 0 || key > 0xffffffff) {
    throw new RangeError("Expected a 32-bit unsigned integer key");
  }
  return key;
}

function keyArray(keys, wide) {
  const Keys = wide ? BigUint64Array : Uint32Array;
  if (keys instanceof Keys) return keys;
  if (!Array.isArray(keys)) throw new TypeError(`Expected ${Keys.name} or an array of keys`);
  return Keys.from(keys, key => checkKey(key, wide));
}

export async function buildTable(keys, options = {}) {
  const {
    algorithm = "chm01", hashFunctionId = 5, layout = "fastrange",
    exact = true, rngSeed = 12345n,
  } = options;
  const pilot = algorithm === "compactPilot";
  if (!pilot && algorithm !== "chm01") throw new RangeError("Unknown algorithm");
  if (!Number.isInteger(hashFunctionId) || hashFunctionId < 1 || hashFunctionId > 6) {
    throw new RangeError("Expected hashFunctionId from 1 to 6");
  }
  if (!Object.hasOwn(LAYOUT_CATALOG, layout)) throw new RangeError("Unknown layout");
  const attempts = options.maxSolveAttempts ??
    (pilot ? 64 : defaultMaxSolveAttemptsForHash(hashFunctionId));
  if (!Number.isInteger(attempts) || attempts < 1 || attempts > 0xffffffff) {
    throw new RangeError("Expected a positive 32-bit maxSolveAttempts");
  }
  checkKey(rngSeed, true);

  const engine = await createEngine(options);
  const { E, memory } = engine;
  const input = keyArray(keys, keys instanceof BigUint64Array || typeof keys?.[0] === "bigint");
  if (!input.length || input.length > 2 ** 26) {
    throw new RangeError("Expected between 1 and 2^26 keys");
  }
  const out = alloc(E, 4);
  const ptr = alloc(E, input.byteLength);
  new Uint8Array(memory.buffer, ptr, input.byteLength).set(
    new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
  );
  const width = input.BYTES_PER_ELEMENT;
  const status = pilot
    ? E.PhWasmSolveCompactPilot(ptr, input.length, width, attempts, rngSeed, out)
    : E.PhWasmSolveChm01(ptr, input.length, width, hashFunctionId,
        LAYOUT_CATALOG[layout].flags, attempts, rngSeed, out);
  if (pilot && status === 6) { // PhWasmStatusSolveFailed
    throw new Error("CompactPilot solve failed. Increase maxSolveAttempts or change rngSeed.");
  }
  check(status);
  const table = new DataView(memory.buffer).getUint32(out, true);
  return new PerfectHashWasmTable(engine, table, ptr, exact);
}

export async function loadBundle(bytes, options = {}) {
  if (bytes instanceof ArrayBuffer) bytes = new Uint8Array(bytes);
  if (!(bytes instanceof Uint8Array)) throw new TypeError("Expected .phwasm1 bytes");
  inspectBundleHeader(bytes);
  const engine = await createEngine(options);
  const { E, memory } = engine;
  const out = alloc(E, 8);
  const ptr = alloc(E, bytes.byteLength);
  new Uint8Array(memory.buffer, ptr, bytes.byteLength).set(bytes);
  check(E.PhWasmLoadBundle(ptr, bytes.byteLength, out, out + 4));
  const view = new DataView(memory.buffer);
  const table = view.getUint32(out, true);
  const keys = view.getUint32(out + 4, true);
  return new PerfectHashWasmTable(engine, table, keys, options.exact ?? Boolean(keys));
}

export class PerfectHashWasmTable {
  #engine;
  #descriptor;
  #keys;
  #rows;
  #lookup;
  #batch;

  constructor(engine, table, keys, exact) {
    if (typeof exact !== "boolean") throw new TypeError("Expected a boolean exact option");
    if (exact && !keys) throw new Error("Exact lookup requires embedded keys");
    const { E, memory } = engine;
    this.#engine = engine;
    this.#descriptor = readTableDescriptor(memory.buffer, table);
    this.#keys = exact ? keys : 0;
    const lookup = this.keyBits === 64 ? E.PhWasmLookup64 : E.PhWasmLookup32;
    this.#lookup = lookup.bind(null, table);
    if (keys) check(E.PhWasmVerifyTable(table, keys, this.size));
    if (exact) {
      // CompactPilot can permute the input. Power-of-two bundles can have
      // unused slots. Store row + 1 so that zero means unoccupied.
      const { algorithmId, flags, indexMask } = this.#descriptor;
      const pow2 = algorithmId === 1 && !(flags & PH_WASM_FLAGS.FastRange);
      this.#rows = new Uint32Array(pow2 ? indexMask + 1 : this.size);
      const members = this.#members();
      for (let row = 0; row < members.length; row++) {
        this.#rows[this.#lookup(members[row]) >>> 0] = row + 1;
      }
    }
  }

  get size() { return this.#descriptor.numberOfKeys; }
  get keyBits() { return this.#descriptor.originalKeySizeInBytes * 8; }
  get exact() { return this.#keys !== 0; }

  #live() {
    if (!this.#engine) throw new Error("Table has been disposed");
    return this.#engine;
  }

  #members() {
    // The offset survives memory.grow, but a previously cached view would detach.
    const Keys = this.keyBits === 64 ? BigUint64Array : Uint32Array;
    return new Keys(this.#engine.memory.buffer, this.#keys, this.size);
  }

  index(key) {
    this.#live();
    return this.#lookup(checkKey(key, this.keyBits === 64)) >>> 0;
  }

  indexMany(keys, out) {
    const { E, memory } = this.#live();
    const input = keyArray(keys, this.keyBits === 64);
    if (out === undefined) out = new Uint32Array(input.length);
    if (!(out instanceof Uint32Array) || out.length < input.length) {
      throw new RangeError("Output must be a Uint32Array with at least one slot per key");
    }
    // Offset views can overwrite a later query, even across batch boundaries.
    // Cloned SharedArrayBuffer handles can alias despite being distinct.
    const alias = input.buffer === out.buffer || !(input.buffer instanceof ArrayBuffer);
    const source = alias && input !== out ? input.slice() : input;
    if (this.#batch && source.length) {
      // Rewinding the arena cannot shrink linear memory. Reuse at most 256 KiB.
      const mark = E.PhWasmGetHeapMark();
      try {
        const capacity = Math.min(source.length, 65536);
        const ptr = alloc(E, capacity * 4);
        const scratch = new Uint32Array(memory.buffer, ptr, capacity);
        for (let i = 0; i < source.length; i += capacity) {
          const chunk = source.subarray(i, i + capacity);
          scratch.set(chunk);
          this.#batch(ptr, chunk.length, ptr);
          out.set(scratch.subarray(0, chunk.length), i);
        }
      } finally {
        E.PhWasmRewindHeap(mark);
      }
    } else {
      for (let i = 0; i < source.length; i++) out[i] = this.#lookup(source[i]);
    }
    return out;
  }

  lookupExact(key) {
    this.#live();
    if (!this.exact) throw new Error("Exact lookup is disabled");
    const slot = this.index(key);
    const row = this.#rows[slot];
    return row && this.#members()[row - 1] === key ? slot : null;
  }

  has(key) {
    return this.lookupExact(key) !== null;
  }

  compileJit(options) {
    const { memory } = this.#live();
    const jit = compileRawDogWasmJit(this.#descriptor, memory, options);
    this.#lookup = jit.exports.lookup;
    this.#batch = jit.exports.indexManySimd128;
    const { simdCompiled, byteLength, compileMicroseconds } = jit;
    return { simdCompiled, byteLength, compileMicroseconds };
  }

  toBundle() {
    const { E, memory } = this.#live();
    const mark = E.PhWasmGetHeapMark();
    try {
      const table = this.#descriptor.ptr;
      const size = E.PhWasmExportBundleSize(table, this.exact) >>> 0;
      const out = alloc(E, 4);
      const ptr = alloc(E, size);
      check(E.PhWasmExportBundle(table, this.#keys, this.exact, ptr, size, out));
      return new Uint8Array(memory.buffer, ptr, size).slice();
    } finally {
      E.PhWasmRewindHeap(mark);
    }
  }

  dispose() {
    this.#engine = this.#rows = this.#lookup = this.#batch = null;
  }
}
