// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Dynamic "RawDog WASM" Bytecode Specializer for PerfectHash Chm01 tables.
//
// Synthesizes a specialized WebAssembly binary
// module in memory per solved table, baking Seed1..Seed5, shift/rotate counts,
// HashMask / IndexMask / Bank1Elements / Bank2Elements, DownsizeBitmap, and
// linear-memory TableData + Bank2 byte base offsets directly as WebAssembly
// immediates (including 4-wide wasm-simd128 v128 batch loops that lower to
// native Apple Silicon ARM64 NEON / x86-64 AVX2 inside WebKit, V8, and
// SpiderMonkey without requiring native mmap(PROT_EXEC) entitlements on iOS).

/**
 * Hash function names mapped to `PH_WASM_HASH_FUNCTION_ID` values.
 * @type {Readonly<Record<string, number>>}
 */
export const PH_HASH_IDS = Object.freeze({
  MultiplyShiftR: 1,
  MultiplyShiftRX: 2,
  Mulshrolate2RX: 3,
  Mulshrolate4RX: 4,
  XorShiftMultiplyRX: 5,
  MultiplyXorShiftMultiplyRX: 6,
});

/**
 * Numeric masks for the named bits in the C `PH_WASM_FLAGS` union.
 * @type {Readonly<Record<string, number>>}
 */
export const PH_WASM_FLAGS = Object.freeze({
  Bipartite: 1 << 0,
  FastRange: 1 << 1,
  Assigned16: 1 << 2,
  CacheSkew: 1 << 3,
  EmbeddedKeys: 1 << 4,
  Keys64Bit: 1 << 5,
  KeysDownsized: 1 << 6,
  DisableOdd: 1 << 7,
});

const VAL_I32 = 0x7f;
const VAL_I64 = 0x7e;
const VAL_V128 = 0x7b;

const OP_BLOCK = 0x02;
const OP_LOOP = 0x03;
const OP_IF = 0x04;
const OP_END = 0x0b;
const OP_BR = 0x0c;
const OP_BR_IF = 0x0d;
const OP_CALL = 0x10;
const OP_LOCAL_GET = 0x20;
const OP_LOCAL_SET = 0x21;
const OP_LOCAL_TEE = 0x22;
const OP_I32_LOAD = 0x28;
const OP_I64_LOAD = 0x29;
const OP_I32_LOAD16_U = 0x2f;
const OP_I32_STORE = 0x36;
const OP_I32_CONST = 0x41;
const OP_I64_CONST = 0x42;
const OP_I32_EQZ = 0x45;
const OP_I32_GE_U = 0x4f;
const OP_I64_EQZ = 0x50;
const OP_I64_NE = 0x52;
const OP_I32_ADD = 0x6a;
const OP_I32_SUB = 0x6b;
const OP_I32_MUL = 0x6c;
const OP_I32_AND = 0x71;
const OP_I32_OR = 0x72;
const OP_I32_XOR = 0x73;
const OP_I32_SHL = 0x74;
const OP_I32_SHR_U = 0x76;
const OP_I32_ROTR = 0x78;
const OP_I64_ADD = 0x7c;
const OP_I64_SUB = 0x7d;
const OP_I64_MUL = 0x7e;
const OP_I64_AND = 0x83;
const OP_I64_XOR = 0x85;
const OP_I64_SHR_U = 0x88;
const OP_I32_WRAP_I64 = 0xa7;
const OP_I64_EXTEND_I32_U = 0xad;

const OP_SIMD_PREFIX = 0xfd;
const SIMD_V128_LOAD = 0x00;
const SIMD_I8X16_SHUFFLE = 0x0d;
const SIMD_I32X4_SPLAT = 0x11;
const SIMD_I32X4_EXTRACT_LANE = 0x1b;
const SIMD_V128_AND = 0x4e;
const SIMD_V128_OR = 0x50;
const SIMD_V128_XOR = 0x51;
const SIMD_I32X4_SHL = 171;
const SIMD_I32X4_SHR_U = 173;
const SIMD_I32X4_MUL = 181;
const SIMD_I64X2_EXTMUL_LOW_I32X4_U = 222;
const SIMD_I64X2_EXTMUL_HIGH_I32X4_U = 223;

function pushU32Leb(out, value) {
  let v = value >>> 0;
  do {
    let byte = v & 0x7f;
    v >>>= 7;
    if (v !== 0) {
      byte |= 0x80;
    }
    out.push(byte);
  } while (v !== 0);
}

function pushS32Leb(out, value) {
  let v = value | 0;
  let more = true;
  while (more) {
    let byte = v & 0x7f;
    v >>= 7;
    const signBit = (byte & 0x40) !== 0;
    if ((v === 0 && !signBit) || (v === -1 && signBit)) {
      more = false;
    } else {
      byte |= 0x80;
    }
    out.push(byte);
  }
}

function pushS64Leb(out, bigVal) {
  let v = BigInt.asIntN(64, BigInt(bigVal));
  let more = true;
  while (more) {
    let byte = Number(v & 0x7fn);
    v >>= 7n;
    const signBit = (byte & 0x40) !== 0;
    if ((v === 0n && !signBit) || (v === -1n && signBit)) {
      more = false;
    } else {
      byte |= 0x80;
    }
    out.push(byte);
  }
}

function pushString(out, text) {
  const bytes = new TextEncoder().encode(text);
  pushU32Leb(out, bytes.length);
  for (let i = 0; i < bytes.length; i++) {
    out.push(bytes[i]);
  }
}

function encodeSection(sectionId, payload) {
  const out = [sectionId];
  pushU32Leb(out, payload.length);
  for (let i = 0; i < payload.length; i++) {
    out.push(payload[i]);
  }
  return out;
}

function emitI32Const(code, u32Value) {
  code.push(OP_I32_CONST);
  pushS32Leb(code, u32Value | 0);
}

function emitI64Const(code, u64BigInt) {
  code.push(OP_I64_CONST);
  pushS64Leb(code, u64BigInt);
}

function emitSimdOp(code, simdOpcode) {
  code.push(OP_SIMD_PREFIX);
  pushU32Leb(code, simdOpcode);
}

function emitTableLoad(code, isAssigned16, staticByteOffset) {
  if (isAssigned16) {
    code.push(OP_I32_LOAD16_U, 0x01);
    pushU32Leb(code, staticByteOffset >>> 0);
  } else {
    code.push(OP_I32_LOAD, 0x02);
    pushU32Leb(code, staticByteOffset >>> 0);
  }
}

let cachedSimdSupport = null;

/**
 * Test whether this engine accepts WebAssembly SIMD128. The result is cached.
 * @returns {boolean}
 */
export function supportsWasmSimd128() {
  if (cachedSimdSupport !== null) {
    return cachedSimdSupport;
  }
  try {
    // Minimal valid module containing one v128 param/result identity function.
    const probe = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
      0x03, 0x02, 0x01, 0x00,
      0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0x0b,
    ]);
    cachedSimdSupport = WebAssembly.validate(probe);
  } catch {
    cachedSimdSupport = false;
  }
  return cachedSimdSupport;
}

/**
 * Emit specialized scalar lookup instructions converting `local(key32Local)`
 * into `index32` left on top of the WASM operand stack.
 */
function emitScalarLookupFromDownsized32(code, desc, key32Local) {
  const hashId = desc.hashFunctionId;
  const flags = desc.flags;
  const isFastRange = (flags & PH_WASM_FLAGS.FastRange) !== 0;
  const isBipartite = (flags & PH_WASM_FLAGS.Bipartite) !== 0 || isFastRange;
  const isAssigned16 = (flags & PH_WASM_FLAGS.Assigned16) !== 0;
  const elemShift = isAssigned16 ? 1 : 2;
  const elemBytes = isAssigned16 ? 2 : 4;

  const seed1 = desc.seed1 >>> 0;
  const seed2 = desc.seed2 >>> 0;
  const seed3 = desc.seed3 >>> 0;
  const seed4 = desc.seed4 >>> 0;
  const seed5 = desc.seed5 >>> 0;
  const byte1 = seed3 & 0x1f;
  const byte2 = (seed3 >>> 8) & 0x1f;
  const byte3 = (seed3 >>> 16) & 0x1f;

  const bank1Offset = desc.tableDataByteOffset >>> 0;
  const bank2Offset = isBipartite
    ? ((bank1Offset + (desc.bank1Elements >>> 0) * elemBytes) >>> 0)
    : bank1Offset;

  function emitRawLeg(isSecondLeg) {
    const mulA = isSecondLeg ? seed2 : seed1;
    const mulB = isSecondLeg ? seed5 : seed4;
    const rotOrShift = isSecondLeg ? byte3 : byte2;
    const msrShift = isSecondLeg ? byte2 : byte1;

    if (hashId === PH_HASH_IDS.MultiplyShiftR) {
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, key32Local);
      emitI32Const(code, mulA);
      code.push(OP_I32_MUL);
      if (isFastRange) {
        if (msrShift !== 0) {
          emitI32Const(code, msrShift);
          code.push(OP_I32_ROTR);
        }
      } else {
        if (msrShift !== 0) {
          emitI32Const(code, msrShift);
          code.push(OP_I32_SHR_U);
        }
        emitI32Const(code, desc.hashMask >>> 0);
        code.push(OP_I32_AND);
      }
      return;
    }

    if (hashId === PH_HASH_IDS.MultiplyShiftRX) {
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, key32Local);
      emitI32Const(code, mulA);
      code.push(OP_I32_MUL);
      if (!isFastRange && byte1 !== 0) {
        emitI32Const(code, byte1);
        code.push(OP_I32_SHR_U);
      }
      return;
    }

    if (hashId === PH_HASH_IDS.Mulshrolate2RX) {
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, key32Local);
      emitI32Const(code, mulA);
      code.push(OP_I32_MUL);
      if (rotOrShift !== 0) {
        emitI32Const(code, rotOrShift);
        code.push(OP_I32_ROTR);
      }
      if (!isFastRange && byte1 !== 0) {
        emitI32Const(code, byte1);
        code.push(OP_I32_SHR_U);
      }
      return;
    }

    if (hashId === PH_HASH_IDS.Mulshrolate4RX) {
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, key32Local);
      emitI32Const(code, mulA);
      code.push(OP_I32_MUL);
      if (rotOrShift !== 0) {
        emitI32Const(code, rotOrShift);
        code.push(OP_I32_ROTR);
      }
      emitI32Const(code, mulB);
      code.push(OP_I32_MUL);
      if (!isFastRange && byte1 !== 0) {
        emitI32Const(code, byte1);
        code.push(OP_I32_SHR_U);
      }
      return;
    }

    if (hashId === PH_HASH_IDS.XorShiftMultiplyRX) {
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, key32Local);
      if (rotOrShift !== 0) {
        code.push(OP_LOCAL_GET);
        pushU32Leb(code, key32Local);
        emitI32Const(code, rotOrShift);
        code.push(OP_I32_SHR_U, OP_I32_XOR);
      } else {
        // x ^ (x >> 0) === 0
        emitI32Const(code, 0);
        code.push(OP_I32_AND);
      }
      emitI32Const(code, mulA);
      code.push(OP_I32_MUL);
      if (!isFastRange && byte1 !== 0) {
        emitI32Const(code, byte1);
        code.push(OP_I32_SHR_U);
      }
      return;
    }

    // MultiplyXorShiftMultiplyRX (6): p = key * mulA; ((p ^ (p >> r)) * mulB)
    // Use key32Local freely without clobbering it by duplicating via tee into temp?
    // Even simpler: compute p twice or tee into scratchLocal (desc._scratch32Local).
    const scratch = desc._scratch32Local;
    code.push(OP_LOCAL_GET);
    pushU32Leb(code, key32Local);
    emitI32Const(code, mulA);
    code.push(OP_I32_MUL, OP_LOCAL_TEE);
    pushU32Leb(code, scratch);
    if (rotOrShift !== 0) {
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, scratch);
      emitI32Const(code, rotOrShift);
      code.push(OP_I32_SHR_U, OP_I32_XOR);
    } else {
      emitI32Const(code, 0);
      code.push(OP_I32_AND);
    }
    emitI32Const(code, mulB);
    code.push(OP_I32_MUL);
    if (!isFastRange && byte1 !== 0) {
      emitI32Const(code, byte1);
      code.push(OP_I32_SHR_U);
    }
  }

  function emitLoadedLeg(isSecondLeg) {
    emitRawLeg(isSecondLeg);
    if (isFastRange) {
      const bankCount = isSecondLeg ? (desc.bank2Elements >>> 0) : (desc.bank1Elements >>> 0);
      code.push(OP_I64_EXTEND_I32_U);
      emitI64Const(code, BigInt(bankCount));
      code.push(OP_I64_MUL);
      emitI64Const(code, 32n);
      code.push(OP_I64_SHR_U, OP_I32_WRAP_I64);
    }
    emitI32Const(code, elemShift);
    code.push(OP_I32_SHL);
    emitTableLoad(code, isAssigned16, isSecondLeg ? bank2Offset : bank1Offset);
  }

  emitLoadedLeg(false);
  emitLoadedLeg(true);
  code.push(OP_I32_ADD);
  if ((desc.indexMask >>> 0) !== 0xffffffff) {
    emitI32Const(code, desc.indexMask >>> 0);
    code.push(OP_I32_AND);
  }
}

/**
 * Emit specialized 64->32 DownsizeBitmap extraction from `local(key64Local)`
 * into `local(out32Local)`. Because the 1-bit positions of `downsizeBitmap`
 * are known at JIT compile time, for sparse bitmaps (<= 10 set bits) we emit
 * straight-line branchless shift-and-mask instructions; for denser bitmaps we
 * emit a tight baked-constant loop!
 */
function emitDownsize64To32(code, bitmapBigInt, key64Local, out32Local, rem64Local, bit32Local) {
  const mask = BigInt.asUintN(64, BigInt(bitmapBigInt));
  if (mask === 0n || mask === 0xffffffffn) {
    code.push(OP_LOCAL_GET);
    pushU32Leb(code, key64Local);
    code.push(OP_I32_WRAP_I64, OP_LOCAL_SET);
    pushU32Leb(code, out32Local);
    return;
  }

  // Decompose set bits into contiguous runs [srcBit, runLen, dstBit]!
  // E.g. our scattered 4-byte 64-bit pattern has only FOUR 8-bit runs -> 4 shifts + 3 ORs!
  const runs = [];
  let dstBit = 0;
  let b = 0;
  while (b < 64) {
    if (((mask >> BigInt(b)) & 1n) === 0n) {
      b++;
      continue;
    }
    const start = b;
    while (b < 64 && ((mask >> BigInt(b)) & 1n) === 1n) {
      b++;
    }
    const len = b - start;
    runs.push({ start, len, dstBit });
    dstBit += len;
  }

  if (runs.length <= 12) {
    // Branchless straight-line bit-run gather! Zero loops, zero branches!
    for (let i = 0; i < runs.length; i++) {
      const r = runs[i];
      const runMask = Number(((1n << BigInt(r.len)) - 1n) << BigInt(r.dstBit)) >>> 0;
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, key64Local);
      const shiftRight = r.start - r.dstBit;
      if (shiftRight > 0) {
        emitI64Const(code, BigInt(shiftRight));
        code.push(OP_I64_SHR_U);
      }
      code.push(OP_I32_WRAP_I64);
      if (shiftRight < 0) {
        emitI32Const(code, -shiftRight);
        code.push(OP_I32_SHL);
      }
      emitI32Const(code, runMask);
      code.push(OP_I32_AND);
      if (i > 0) {
        code.push(OP_I32_OR);
      }
    }
    code.push(OP_LOCAL_SET);
    pushU32Leb(code, out32Local);
    return;
  }

  // Fallback compact loop for >12 disjoint bit runs.
  emitI32Const(code, 0);
  code.push(OP_LOCAL_SET);
  pushU32Leb(code, out32Local);
  emitI32Const(code, 1);
  code.push(OP_LOCAL_SET);
  pushU32Leb(code, bit32Local);
  emitI64Const(code, mask);
  code.push(OP_LOCAL_SET);
  pushU32Leb(code, rem64Local);

  code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
  code.push(OP_LOCAL_GET);
  pushU32Leb(code, rem64Local);
  code.push(OP_I64_EQZ, OP_BR_IF, 0x01);

  // lsb = rem & (0 - rem)
  emitI64Const(code, 0n);
  code.push(OP_LOCAL_GET);
  pushU32Leb(code, rem64Local);
  code.push(OP_I64_SUB);
  code.push(OP_LOCAL_GET);
  pushU32Leb(code, rem64Local);
  code.push(OP_I64_AND);

  // Check (key64 & lsb) != 0
  code.push(OP_LOCAL_GET);
  pushU32Leb(code, key64Local);
  code.push(OP_I64_AND);
  emitI64Const(code, 0n);
  code.push(OP_I64_NE, OP_IF, 0x40);
  code.push(OP_LOCAL_GET);
  pushU32Leb(code, out32Local);
  code.push(OP_LOCAL_GET);
  pushU32Leb(code, bit32Local);
  code.push(OP_I32_OR, OP_LOCAL_SET);
  pushU32Leb(code, out32Local);
  code.push(OP_END);

  // rem &= (rem - 1); bit <<= 1;
  code.push(OP_LOCAL_GET);
  pushU32Leb(code, rem64Local);
  code.push(OP_LOCAL_GET);
  pushU32Leb(code, rem64Local);
  emitI64Const(code, 1n);
  code.push(OP_I64_SUB, OP_I64_AND, OP_LOCAL_SET);
  pushU32Leb(code, rem64Local);

  code.push(OP_LOCAL_GET);
  pushU32Leb(code, bit32Local);
  emitI32Const(code, 1);
  code.push(OP_I32_SHL, OP_LOCAL_SET);
  pushU32Leb(code, bit32Local);

  code.push(OP_BR, 0x00, OP_END, OP_END);
}

/**
 * Emit 4-wide wasm-simd128 vertex computation on `v128 local(keysVecLocal)`,
 * storing the resulting `i32x4` byte-scaled vertex offsets `[V0*E, V1*E, V2*E, V3*E]`
 * into `v128 local(outVecLocal)`.
 */
function emitSimd128VertexByteOffsets(code, desc, isSecondLeg, keysVecLocal, tmpVecLocal, outVecLocal, bankVecLocal) {
  const hashId = desc.hashFunctionId;
  const flags = desc.flags;
  const isFastRange = (flags & PH_WASM_FLAGS.FastRange) !== 0;
  const isAssigned16 = (flags & PH_WASM_FLAGS.Assigned16) !== 0;
  const elemShift = isAssigned16 ? 1 : 2;

  const seed1 = desc.seed1 >>> 0;
  const seed2 = desc.seed2 >>> 0;
  const seed3 = desc.seed3 >>> 0;
  const seed4 = desc.seed4 >>> 0;
  const seed5 = desc.seed5 >>> 0;
  const byte1 = seed3 & 0x1f;
  const byte2 = (seed3 >>> 8) & 0x1f;
  const byte3 = (seed3 >>> 16) & 0x1f;

  const mulA = isSecondLeg ? seed2 : seed1;
  const mulB = isSecondLeg ? seed5 : seed4;
  const rotOrShift = isSecondLeg ? byte3 : byte2;
  const msrShift = isSecondLeg ? byte2 : byte1;

  function emitVecRotr32(vecLocal, r) {
    const rot = r & 31;
    if (rot === 0) {
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, vecLocal);
      return;
    }
    code.push(OP_LOCAL_GET);
    pushU32Leb(code, vecLocal);
    emitI32Const(code, rot);
    emitSimdOp(code, SIMD_I32X4_SHR_U);

    code.push(OP_LOCAL_GET);
    pushU32Leb(code, vecLocal);
    emitI32Const(code, 32 - rot);
    emitSimdOp(code, SIMD_I32X4_SHL);

    emitSimdOp(code, SIMD_V128_OR);
  }

  // Step 1: Compute 4-wide raw hash u32x4 on top of stack.
  if (hashId === PH_HASH_IDS.MultiplyShiftR) {
    code.push(OP_LOCAL_GET);
    pushU32Leb(code, keysVecLocal);
    emitI32Const(code, mulA);
    emitSimdOp(code, SIMD_I32X4_SPLAT);
    emitSimdOp(code, SIMD_I32X4_MUL);
    if (isFastRange) {
      if (msrShift !== 0) {
        code.push(OP_LOCAL_SET);
        pushU32Leb(code, tmpVecLocal);
        emitVecRotr32(tmpVecLocal, msrShift);
      }
    } else {
      if (msrShift !== 0) {
        emitI32Const(code, msrShift);
        emitSimdOp(code, SIMD_I32X4_SHR_U);
      }
      emitI32Const(code, desc.hashMask >>> 0);
      emitSimdOp(code, SIMD_I32X4_SPLAT);
      emitSimdOp(code, SIMD_V128_AND);
    }
  } else if (hashId === PH_HASH_IDS.MultiplyShiftRX) {
    code.push(OP_LOCAL_GET);
    pushU32Leb(code, keysVecLocal);
    emitI32Const(code, mulA);
    emitSimdOp(code, SIMD_I32X4_SPLAT);
    emitSimdOp(code, SIMD_I32X4_MUL);
    if (!isFastRange && byte1 !== 0) {
      emitI32Const(code, byte1);
      emitSimdOp(code, SIMD_I32X4_SHR_U);
    }
  } else if (hashId === PH_HASH_IDS.Mulshrolate2RX) {
    code.push(OP_LOCAL_GET);
    pushU32Leb(code, keysVecLocal);
    emitI32Const(code, mulA);
    emitSimdOp(code, SIMD_I32X4_SPLAT);
    emitSimdOp(code, SIMD_I32X4_MUL);
    code.push(OP_LOCAL_SET);
    pushU32Leb(code, tmpVecLocal);
    emitVecRotr32(tmpVecLocal, rotOrShift);
    if (!isFastRange && byte1 !== 0) {
      emitI32Const(code, byte1);
      emitSimdOp(code, SIMD_I32X4_SHR_U);
    }
  } else if (hashId === PH_HASH_IDS.Mulshrolate4RX) {
    code.push(OP_LOCAL_GET);
    pushU32Leb(code, keysVecLocal);
    emitI32Const(code, mulA);
    emitSimdOp(code, SIMD_I32X4_SPLAT);
    emitSimdOp(code, SIMD_I32X4_MUL);
    code.push(OP_LOCAL_SET);
    pushU32Leb(code, tmpVecLocal);
    emitVecRotr32(tmpVecLocal, rotOrShift);
    emitI32Const(code, mulB);
    emitSimdOp(code, SIMD_I32X4_SPLAT);
    emitSimdOp(code, SIMD_I32X4_MUL);
    if (!isFastRange && byte1 !== 0) {
      emitI32Const(code, byte1);
      emitSimdOp(code, SIMD_I32X4_SHR_U);
    }
  } else if (hashId === PH_HASH_IDS.XorShiftMultiplyRX) {
    if (rotOrShift === 0) {
      emitI32Const(code, 0);
      emitSimdOp(code, SIMD_I32X4_SPLAT);
    } else {
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, keysVecLocal);
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, keysVecLocal);
      emitI32Const(code, rotOrShift);
      emitSimdOp(code, SIMD_I32X4_SHR_U);
      emitSimdOp(code, SIMD_V128_XOR);
      emitI32Const(code, mulA);
      emitSimdOp(code, SIMD_I32X4_SPLAT);
      emitSimdOp(code, SIMD_I32X4_MUL);
      if (!isFastRange && byte1 !== 0) {
        emitI32Const(code, byte1);
        emitSimdOp(code, SIMD_I32X4_SHR_U);
      }
    }
  } else {
    // MultiplyXorShiftMultiplyRX
    if (rotOrShift === 0) {
      emitI32Const(code, 0);
      emitSimdOp(code, SIMD_I32X4_SPLAT);
    } else {
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, keysVecLocal);
      emitI32Const(code, mulA);
      emitSimdOp(code, SIMD_I32X4_SPLAT);
      emitSimdOp(code, SIMD_I32X4_MUL);
      code.push(OP_LOCAL_TEE);
      pushU32Leb(code, tmpVecLocal);
      code.push(OP_LOCAL_GET);
      pushU32Leb(code, tmpVecLocal);
      emitI32Const(code, rotOrShift);
      emitSimdOp(code, SIMD_I32X4_SHR_U);
      emitSimdOp(code, SIMD_V128_XOR);
      emitI32Const(code, mulB);
      emitSimdOp(code, SIMD_I32X4_SPLAT);
      emitSimdOp(code, SIMD_I32X4_MUL);
      if (!isFastRange && byte1 !== 0) {
        emitI32Const(code, byte1);
        emitSimdOp(code, SIMD_I32X4_SHR_U);
      }
    }
  }

  // Step 2: FastRange UMULL/UMULL2 + UZP2 shuffle (i64x2.extmul_{low,high}_i32x4_u + i8x16.shuffle)!
  if (isFastRange) {
    code.push(OP_LOCAL_TEE);
    pushU32Leb(code, tmpVecLocal);
    code.push(OP_LOCAL_GET);
    pushU32Leb(code, bankVecLocal);
    emitSimdOp(code, SIMD_I64X2_EXTMUL_LOW_I32X4_U);

    code.push(OP_LOCAL_GET);
    pushU32Leb(code, tmpVecLocal);
    code.push(OP_LOCAL_GET);
    pushU32Leb(code, bankVecLocal);
    emitSimdOp(code, SIMD_I64X2_EXTMUL_HIGH_I32X4_U);

    emitSimdOp(code, SIMD_I8X16_SHUFFLE);
    code.push(
      4, 5, 6, 7,
      12, 13, 14, 15,
      20, 21, 22, 23,
      28, 29, 30, 31
    );
  }

  // Step 3: Scale by sizeof(element) (<< 1 for Assigned16, << 2 for Assigned32)
  emitI32Const(code, elemShift);
  emitSimdOp(code, SIMD_I32X4_SHL);
  code.push(OP_LOCAL_SET);
  pushU32Leb(code, outVecLocal);
}

function encodeFunctionBody(localGroups, instructions) {
  const body = [];
  pushU32Leb(body, localGroups.length);
  for (const [count, valType] of localGroups) {
    pushU32Leb(body, count);
    body.push(valType);
  }
  for (let i = 0; i < instructions.length; i++) {
    body.push(instructions[i]);
  }
  body.push(OP_END);

  const out = [];
  pushU32Leb(out, body.length);
  for (let i = 0; i < body.length; i++) {
    out.push(body[i]);
  }
  return out;
}

/**
 * Compile a module specialized for one solved Chm01 table.
 *
 * The module imports the table's memory and reads its vertex array in place.
 * Keep that allocation live while using the exports. Export results are signed
 * i32 values, so apply `>>> 0`. Lookups do not check membership.
 *
 * - `lookup(key)` takes a Number for 32-bit keys or a BigInt for 64-bit keys.
 * - `benchThroughput(queriesPtr, queryCount, rounds)` returns a checksum.
 * - `benchLatency(queriesPtr, queryMask, steps)` returns the final chain state.
 * - `benchThroughputSimd128(queriesPtr, queryCount, rounds)` returns the same
 *   checksum using four lanes. It exists only for 32-bit keys with SIMD128.
 * - `indexManySimd128(queriesPtr, queryCount, outPtr)` writes queryCount u32
 *   slots and returns queryCount. Use disjoint buffers or the same pointer
 *   for in-place indexing. It exists only for 32-bit keys with SIMD128.
 *
 * @param {object} tableDesc Descriptor from `readTableDescriptor`.
 * @param {WebAssembly.Memory} memory Memory that contains the table.
 * @param {{enableSimd?: boolean}} [options] Set `enableSimd` to false to omit
 *   the SIMD128 exports.
 * @returns {{bytes: Uint8Array, byteLength: number, simdCompiled: boolean,
 *   compileMicroseconds: number, exports: WebAssembly.Exports}}
 * @throws {Error} The descriptor is missing or is not a Chm01 table.
 */
export function compileRawDogWasmJit(tableDesc, memory, options = {}) {
  if (!tableDesc || tableDesc.algorithmId !== 1) {
    throw new Error("RawDog WASM JIT requires a solved Chm01 table descriptor.");
  }

  const t0 = performance.now();
  const is64 = tableDesc.originalKeySizeInBytes === 8;
  const enableSimd = !is64 && options.enableSimd !== false && supportsWasmSimd128();
  const flags = tableDesc.flags >>> 0;
  const isFastRange = (flags & PH_WASM_FLAGS.FastRange) !== 0;
  const isBipartite = (flags & PH_WASM_FLAGS.Bipartite) !== 0 || isFastRange;
  const isAssigned16 = (flags & PH_WASM_FLAGS.Assigned16) !== 0;
  const elemBytes = isAssigned16 ? 2 : 4;
  const bank1Offset = tableDesc.tableDataByteOffset >>> 0;
  const bank2Offset = isBipartite
    ? ((bank1Offset + (tableDesc.bank1Elements >>> 0) * elemBytes) >>> 0)
    : bank1Offset;

  // Type section:
  //   type 0: lookup: (i32) -> i32   OR   (i64) -> i32
  //   type 1: benchThroughput: (i32 ptr, i32 count, i32 rounds) -> i32
  //   type 2: benchLatency: (i32 ptr, i32 mask, i32 steps) -> i32
  const typePayload = [];
  pushU32Leb(typePayload, 3);
  typePayload.push(0x60, 0x01, is64 ? VAL_I64 : VAL_I32, 0x01, VAL_I32);
  typePayload.push(0x60, 0x03, VAL_I32, VAL_I32, VAL_I32, 0x01, VAL_I32);
  typePayload.push(0x60, 0x03, VAL_I32, VAL_I32, VAL_I32, 0x01, VAL_I32);

  // Import section: env.memory
  const importPayload = [0x01];
  pushString(importPayload, "env");
  pushString(importPayload, "memory");
  importPayload.push(0x02, 0x00, 0x01);

  // Function 0: lookup(key) -> u32
  const fn0Code = [];
  let fn0Locals;
  if (!is64) {
    // param 0: key32; local 1: scratch32
    fn0Locals = [[1, VAL_I32]];
    emitScalarLookupFromDownsized32(
      fn0Code,
      { ...tableDesc, _scratch32Local: 1 },
      0
    );
  } else {
    // param 0: key64; local 1: d32, local 2: scratch32, local 3: bit32, local 4: rem64
    fn0Locals = [
      [3, VAL_I32],
      [1, VAL_I64],
    ];
    emitDownsize64To32(fn0Code, tableDesc.downsizeBitmap, 0, 1, 4, 3);
    emitScalarLookupFromDownsized32(
      fn0Code,
      { ...tableDesc, _scratch32Local: 2 },
      1
    );
  }

  // Function 1: benchThroughput(queriesPtr, queryCount, rounds) -> u32
  // Fully inlined immediate-constant loop (zero function call per key!).
  const fn1Code = [];
  let fn1Locals;
  if (!is64) {
    // params: 0=ptr, 1=count, 2=rounds
    // locals: 3=acc, 4=round, 5=cursorPtr, 6=endPtr, 7=key32, 8=scratch32
    fn1Locals = [[6, VAL_I32]];
    // endPtr = ptr + (count << 2)
    fn1Code.push(OP_LOCAL_GET, 0, OP_LOCAL_GET, 1);
    emitI32Const(fn1Code, 2);
    fn1Code.push(OP_I32_SHL, OP_I32_ADD, OP_LOCAL_SET, 6);

    // Outer round loop
    fn1Code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
    fn1Code.push(OP_LOCAL_GET, 4, OP_LOCAL_GET, 2, OP_I32_GE_U, OP_BR_IF, 0x01);
    fn1Code.push(OP_LOCAL_GET, 0, OP_LOCAL_SET, 5);

    // Inner query loop
    fn1Code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
    fn1Code.push(OP_LOCAL_GET, 5, OP_LOCAL_GET, 6, OP_I32_GE_U, OP_BR_IF, 0x01);

    fn1Code.push(OP_LOCAL_GET, 5, OP_I32_LOAD, 0x02, 0x00, OP_LOCAL_SET, 7);
    fn1Code.push(OP_LOCAL_GET, 3);
    emitScalarLookupFromDownsized32(
      fn1Code,
      { ...tableDesc, _scratch32Local: 8 },
      7
    );
    fn1Code.push(OP_I32_ADD, OP_LOCAL_SET, 3);

    fn1Code.push(OP_LOCAL_GET, 5);
    emitI32Const(fn1Code, 4);
    fn1Code.push(OP_I32_ADD, OP_LOCAL_SET, 5, OP_BR, 0x00, OP_END, OP_END);

    // acc ^= round; round++
    fn1Code.push(OP_LOCAL_GET, 3, OP_LOCAL_GET, 4, OP_I32_XOR, OP_LOCAL_SET, 3);
    fn1Code.push(OP_LOCAL_GET, 4);
    emitI32Const(fn1Code, 1);
    fn1Code.push(OP_I32_ADD, OP_LOCAL_SET, 4, OP_BR, 0x00, OP_END, OP_END);
    fn1Code.push(OP_LOCAL_GET, 3);
  } else {
    // params: 0=ptr, 1=count, 2=rounds
    // locals: 3=acc, 4=round, 5=cursorPtr, 6=endPtr, 7=d32, 8=scratch32, 9=bit32, 10=key64, 11=rem64
    fn1Locals = [
      [7, VAL_I32],
      [2, VAL_I64],
    ];
    fn1Code.push(OP_LOCAL_GET, 0, OP_LOCAL_GET, 1);
    emitI32Const(fn1Code, 3);
    fn1Code.push(OP_I32_SHL, OP_I32_ADD, OP_LOCAL_SET, 6);

    fn1Code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
    fn1Code.push(OP_LOCAL_GET, 4, OP_LOCAL_GET, 2, OP_I32_GE_U, OP_BR_IF, 0x01);
    fn1Code.push(OP_LOCAL_GET, 0, OP_LOCAL_SET, 5);

    fn1Code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
    fn1Code.push(OP_LOCAL_GET, 5, OP_LOCAL_GET, 6, OP_I32_GE_U, OP_BR_IF, 0x01);

    fn1Code.push(OP_LOCAL_GET, 5, OP_I64_LOAD, 0x03, 0x00, OP_LOCAL_SET, 10);
    emitDownsize64To32(fn1Code, tableDesc.downsizeBitmap, 10, 7, 11, 9);
    fn1Code.push(OP_LOCAL_GET, 3);
    emitScalarLookupFromDownsized32(
      fn1Code,
      { ...tableDesc, _scratch32Local: 8 },
      7
    );
    fn1Code.push(OP_I32_ADD, OP_LOCAL_SET, 3);

    fn1Code.push(OP_LOCAL_GET, 5);
    emitI32Const(fn1Code, 8);
    fn1Code.push(OP_I32_ADD, OP_LOCAL_SET, 5, OP_BR, 0x00, OP_END, OP_END);

    fn1Code.push(OP_LOCAL_GET, 3, OP_LOCAL_GET, 4, OP_I32_XOR, OP_LOCAL_SET, 3);
    fn1Code.push(OP_LOCAL_GET, 4);
    emitI32Const(fn1Code, 1);
    fn1Code.push(OP_I32_ADD, OP_LOCAL_SET, 4, OP_BR, 0x00, OP_END, OP_END);
    fn1Code.push(OP_LOCAL_GET, 3);
  }

  // Function 2: benchLatency(queriesPtr, queryMask, steps) -> u32
  // Serial data-dependent chain: state = lookup(queries[(state + step) & mask]) ^ (state >>> 3)
  const fn2Code = [];
  let fn2Locals;
  if (!is64) {
    // params: 0=ptr, 1=mask, 2=steps; locals: 3=state, 4=step, 5=key32, 6=scratch32
    fn2Locals = [[4, VAL_I32]];
    fn2Code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
    fn2Code.push(OP_LOCAL_GET, 4, OP_LOCAL_GET, 2, OP_I32_GE_U, OP_BR_IF, 0x01);

    // key32 = Mem32[ptr + (((state + step) & mask) << 2)]
    fn2Code.push(OP_LOCAL_GET, 0);
    fn2Code.push(OP_LOCAL_GET, 3, OP_LOCAL_GET, 4, OP_I32_ADD);
    fn2Code.push(OP_LOCAL_GET, 1, OP_I32_AND);
    emitI32Const(fn2Code, 2);
    fn2Code.push(OP_I32_SHL, OP_I32_ADD);
    fn2Code.push(OP_I32_LOAD, 0x02, 0x00, OP_LOCAL_SET, 5);

    emitScalarLookupFromDownsized32(
      fn2Code,
      { ...tableDesc, _scratch32Local: 6 },
      5
    );
    fn2Code.push(OP_LOCAL_GET, 3);
    emitI32Const(fn2Code, 3);
    fn2Code.push(OP_I32_SHR_U, OP_I32_XOR, OP_LOCAL_SET, 3);

    fn2Code.push(OP_LOCAL_GET, 4);
    emitI32Const(fn2Code, 1);
    fn2Code.push(OP_I32_ADD, OP_LOCAL_SET, 4, OP_BR, 0x00, OP_END, OP_END);
    fn2Code.push(OP_LOCAL_GET, 3);
  } else {
    // params: 0=ptr, 1=mask, 2=steps; locals: 3=state, 4=step, 5=d32, 6=scratch32, 7=bit32, 8=key64, 9=rem64
    fn2Locals = [
      [5, VAL_I32],
      [2, VAL_I64],
    ];
    fn2Code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
    fn2Code.push(OP_LOCAL_GET, 4, OP_LOCAL_GET, 2, OP_I32_GE_U, OP_BR_IF, 0x01);

    fn2Code.push(OP_LOCAL_GET, 0);
    fn2Code.push(OP_LOCAL_GET, 3, OP_LOCAL_GET, 4, OP_I32_ADD);
    fn2Code.push(OP_LOCAL_GET, 1, OP_I32_AND);
    emitI32Const(fn2Code, 3);
    fn2Code.push(OP_I32_SHL, OP_I32_ADD);
    fn2Code.push(OP_I64_LOAD, 0x03, 0x00, OP_LOCAL_SET, 8);

    emitDownsize64To32(fn2Code, tableDesc.downsizeBitmap, 8, 5, 9, 7);
    emitScalarLookupFromDownsized32(
      fn2Code,
      { ...tableDesc, _scratch32Local: 6 },
      5
    );
    fn2Code.push(OP_LOCAL_GET, 3);
    emitI32Const(fn2Code, 3);
    fn2Code.push(OP_I32_SHR_U, OP_I32_XOR, OP_LOCAL_SET, 3);

    fn2Code.push(OP_LOCAL_GET, 4);
    emitI32Const(fn2Code, 1);
    fn2Code.push(OP_I32_ADD, OP_LOCAL_SET, 4, OP_BR, 0x00, OP_END, OP_END);
    fn2Code.push(OP_LOCAL_GET, 3);
  }

  const funcTypes = [0, 1, 2];
  const exportsList = [
    ["lookup", 0],
    ["benchThroughput", 1],
    ["benchLatency", 2],
  ];
  const encodedBodies = [
    encodeFunctionBody(fn0Locals, fn0Code),
    encodeFunctionBody(fn1Locals, fn1Code),
    encodeFunctionBody(fn2Locals, fn2Code),
  ];

  // Emit the same four-lane lookup and scalar tail for both SIMD exports.
  // Select stores or checksum accumulation at compile time.
  function encodeSimdBody(writeSlots) {
    // params: 0=ptr, 1=count, 2=outPtr or rounds
    // i32 locals: 3=acc, 4=round, 5=cursorPtr, 6=vecEndPtr, 7=endPtr, 8=key32, 9=scratch32
    // v128 locals: 10=keysVec, 11=v1BytesVec, 12=v2BytesVec, 13=tmpVec, 14=bank1Vec, 15=bank2Vec
    const fn3Code = [];
    const fn3Locals = [
      [7, VAL_I32],
      [6, VAL_V128],
    ];

    // vecEndPtr = ptr + ((count & ~3) << 2); endPtr = ptr + (count << 2);
    fn3Code.push(OP_LOCAL_GET, 0, OP_LOCAL_GET, 1);
    emitI32Const(fn3Code, ~3);
    fn3Code.push(OP_I32_AND);
    emitI32Const(fn3Code, 2);
    fn3Code.push(OP_I32_SHL, OP_I32_ADD, OP_LOCAL_SET, 6);

    fn3Code.push(OP_LOCAL_GET, 0, OP_LOCAL_GET, 1);
    emitI32Const(fn3Code, 2);
    fn3Code.push(OP_I32_SHL, OP_I32_ADD, OP_LOCAL_SET, 7);

    if (isFastRange) {
      emitI32Const(fn3Code, tableDesc.bank1Elements >>> 0);
      emitSimdOp(fn3Code, SIMD_I32X4_SPLAT);
      fn3Code.push(OP_LOCAL_SET, 14);
      emitI32Const(fn3Code, tableDesc.bank2Elements >>> 0);
      emitSimdOp(fn3Code, SIMD_I32X4_SPLAT);
      fn3Code.push(OP_LOCAL_SET, 15);
    }

    if (!writeSlots) {
      // Outer round loop for throughput measurements.
      fn3Code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
      fn3Code.push(OP_LOCAL_GET, 4, OP_LOCAL_GET, 2, OP_I32_GE_U, OP_BR_IF, 0x01);
    }
    fn3Code.push(OP_LOCAL_GET, 0, OP_LOCAL_SET, 5);

    // 4-wide SIMD128 vector loop
    fn3Code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
    fn3Code.push(OP_LOCAL_GET, 5, OP_LOCAL_GET, 6, OP_I32_GE_U, OP_BR_IF, 0x01);

    // keysVec = v128.load(align=4B, offset=0)
    fn3Code.push(OP_LOCAL_GET, 5);
    emitSimdOp(fn3Code, SIMD_V128_LOAD);
    fn3Code.push(0x02, 0x00, OP_LOCAL_SET, 10);

    emitSimd128VertexByteOffsets(fn3Code, tableDesc, false, 10, 13, 11, 14);
    emitSimd128VertexByteOffsets(fn3Code, tableDesc, true, 10, 13, 12, 15);

    function emitResult(byteOffset) {
      if (writeSlots) {
        fn3Code.push(OP_I32_STORE, 0x02, byteOffset);
      } else {
        fn3Code.push(OP_I32_ADD, OP_LOCAL_SET, 3);
      }
    }

    function advanceBuffers(bytes) {
      if (writeSlots) {
        fn3Code.push(OP_LOCAL_GET, 2);
        emitI32Const(fn3Code, bytes);
        fn3Code.push(OP_I32_ADD, OP_LOCAL_SET, 2);
      }
      fn3Code.push(OP_LOCAL_GET, 5);
      emitI32Const(fn3Code, bytes);
      fn3Code.push(OP_I32_ADD, OP_LOCAL_SET, 5, OP_BR, 0x00, OP_END, OP_END);
    }

    // Gather 4 pairs of vertex values using baked immediate base offsets!
    for (let lane = 0; lane < 4; lane++) {
      fn3Code.push(OP_LOCAL_GET, writeSlots ? 2 : 3);
      fn3Code.push(OP_LOCAL_GET, 11);
      emitSimdOp(fn3Code, SIMD_I32X4_EXTRACT_LANE);
      fn3Code.push(lane);
      emitTableLoad(fn3Code, isAssigned16, bank1Offset);

      fn3Code.push(OP_LOCAL_GET, 12);
      emitSimdOp(fn3Code, SIMD_I32X4_EXTRACT_LANE);
      fn3Code.push(lane);
      emitTableLoad(fn3Code, isAssigned16, bank2Offset);

      fn3Code.push(OP_I32_ADD);
      if ((tableDesc.indexMask >>> 0) !== 0xffffffff) {
        emitI32Const(fn3Code, tableDesc.indexMask >>> 0);
        fn3Code.push(OP_I32_AND);
      }
      emitResult(4 * lane);
    }
    advanceBuffers(16);

    // Scalar tail loop for remaining (count & 3) keys
    fn3Code.push(OP_BLOCK, 0x40, OP_LOOP, 0x40);
    fn3Code.push(OP_LOCAL_GET, 5, OP_LOCAL_GET, 7, OP_I32_GE_U, OP_BR_IF, 0x01);
    fn3Code.push(OP_LOCAL_GET, 5, OP_I32_LOAD, 0x02, 0x00, OP_LOCAL_SET, 8);
    fn3Code.push(OP_LOCAL_GET, writeSlots ? 2 : 3);
    emitScalarLookupFromDownsized32(
      fn3Code,
      { ...tableDesc, _scratch32Local: 9 },
      8
    );
    emitResult(0);
    advanceBuffers(4);

    if (writeSlots) {
      fn3Code.push(OP_LOCAL_GET, 1);
    } else {
      fn3Code.push(OP_LOCAL_GET, 3, OP_LOCAL_GET, 4, OP_I32_XOR, OP_LOCAL_SET, 3);
      fn3Code.push(OP_LOCAL_GET, 4);
      emitI32Const(fn3Code, 1);
      fn3Code.push(OP_I32_ADD, OP_LOCAL_SET, 4, OP_BR, 0x00, OP_END, OP_END);
      fn3Code.push(OP_LOCAL_GET, 3);
    }
    return encodeFunctionBody(fn3Locals, fn3Code);
  }

  if (enableSimd) {
    funcTypes.push(1, 1);
    exportsList.push(["benchThroughputSimd128", 3], ["indexManySimd128", 4]);
    encodedBodies.push(encodeSimdBody(false), encodeSimdBody(true));
  }

  const funcPayload = [];
  pushU32Leb(funcPayload, funcTypes.length);
  for (const ft of funcTypes) {
    pushU32Leb(funcPayload, ft);
  }

  const exportPayload = [];
  pushU32Leb(exportPayload, exportsList.length);
  for (const [name, fnIdx] of exportsList) {
    pushString(exportPayload, name);
    exportPayload.push(0x00);
    pushU32Leb(exportPayload, fnIdx);
  }

  const codePayload = [];
  pushU32Leb(codePayload, encodedBodies.length);
  for (const b of encodedBodies) {
    for (let i = 0; i < b.length; i++) {
      codePayload.push(b[i]);
    }
  }

  const moduleBytes = [
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...encodeSection(1, typePayload),
    ...encodeSection(2, importPayload),
    ...encodeSection(3, funcPayload),
    ...encodeSection(7, exportPayload),
    ...encodeSection(10, codePayload),
  ];

  const bytes = new Uint8Array(moduleBytes);
  const mod = new WebAssembly.Module(bytes);
  const inst = new WebAssembly.Instance(mod, { env: { memory } });
  const compileMicroseconds = (performance.now() - t0) * 1000;

  return {
    bytes,
    byteLength: bytes.byteLength,
    simdCompiled: enableSimd,
    compileMicroseconds,
    exports: inst.exports,
  };
}
