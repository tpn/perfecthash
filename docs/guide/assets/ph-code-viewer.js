// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Interactive Split-Pane Right-Hand-Side Source & Symbol Code Viewer for
// PerfectHash Blog & User Guide (with LHS TOC auto-hide & mobile landscape UX).

(function () {
  "use strict";

  if (globalThis.PerfectHashCodeViewer) return;

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatBytes(bytes) {
    const n = Number(bytes) || 0;
    if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
    if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${n} B`;
  }

  const C_KEYWORDS = new Set([
    "if", "else", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "return", "static", "inline", "__inline", "__forceinline",
    "FORCEINLINE", "NOINLINE", "INLINE", "EXTERN_C", "const", "extern",
    "typedef", "struct", "union", "enum", "sizeof", "alignof", "goto",
    "register", "volatile", "constexpr", "template", "typename", "namespace",
    "class", "public", "private", "protected", "auto", "bool", "true", "false",
    "nullptr", "__device__", "__global__", "__host__", "__shared__",
    "__restrict__", "__declspec", "thread",
  ]);

  const C_TYPES = new Set([
    "void", "int", "unsigned", "signed", "long", "short", "char", "float",
    "double", "size_t", "ssize_t", "uintptr_t", "intptr_t", "ptrdiff_t",
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "__int64", "__uint128_t", "VOID", "PVOID",
    "LPVOID", "LPCVOID", "PCVOID", "BOOL", "BOOLEAN", "BYTE", "PBYTE", "CHAR",
    "CCHAR", "PCHAR", "PCCHAR", "STR", "PSTR", "PCSTR", "WCHAR", "PWCHAR",
    "PWSTR", "PCWSTR", "SHORT", "USHORT", "PUSHORT", "LONG", "PLONG", "ULONG",
    "PULONG", "LONGLONG", "ULONGLONG", "PULONGLONG", "INT", "UINT", "DWORD",
    "PDWORD", "DWORD64", "PDWORD64", "SIZE_T", "PSIZE_T", "ULONG_PTR",
    "PULONG_PTR", "LONG_PTR", "INT_PTR", "UINT_PTR", "HANDLE", "PHANDLE",
    "HMODULE", "HRESULT", "NTSTATUS", "LARGE_INTEGER", "PLARGE_INTEGER",
    "STRING", "PSTRING", "PCSTRING", "UNICODE_STRING", "PUNICODE_STRING",
    "PCUNICODE_STRING", "RTL", "PRTL", "ALLOCATOR", "PALLOCATOR", "PGRAPH",
    "RUNTIME_FUNCTION", "PRUNTIME_FUNCTION", "MEMORY_BASIC_INFORMATION",
    "MEM_EXTENDED_PARAMETER", "CONTEXT", "PCONTEXT", "NT_TIB", "PNT_TIB",
    "SLIST_ENTRY", "PSLIST_ENTRY", "SLIST_HEADER", "LIST_ENTRY", "PLIST_ENTRY",
    "__m128i", "__m256i", "__m512i", "__mmask8", "__mmask16", "uint32x4_t",
    "uint64x2_t", "uint8x16_t", "svuint64_t",
  ]);

  const SAL_RE =
    /^(?:_(?:Acquires|Always|Analysis|At|Benign|COM_Outptr|Check_return|Deref|Enum_is_bitflag|Field|Frees_ptr|Guarded_by|In|Inout|Interlocked_operand|Must_inspect_result|No_competing_thread|Null|NullNull_terminated|Out|Outptr|Post|Pre|Printf_format_string|Readable_elements|Releases|Requires|Reserved|Ret|Return_type_success|Struct_size_bytes|Success|Use_decl_annotations|When|Writable_elements|drv)(?:_[A-Za-z0-9_]+)*_|__drv_[A-Za-z0-9_]+)$/;

  const PY_KEYWORDS = new Set([
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "match",
    "case", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield", "self", "cls",
  ]);

  const PY_TYPES = new Set([
    "int", "str", "float", "bool", "bytes", "bytearray", "memoryview", "list",
    "dict", "set", "frozenset", "tuple", "object", "type", "Any", "Path",
    "Callable", "Iterator", "Iterable", "Sequence", "Mapping",
  ]);

  const RUST_KEYWORDS = new Set([
    "as", "async", "await", "break", "const", "continue", "crate", "dyn",
    "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in", "let",
    "loop", "match", "mod", "move", "mut", "pub", "ref", "return", "self",
    "Self", "static", "struct", "super", "trait", "true", "type", "unsafe",
    "use", "where", "while",
  ]);

  const RUST_TYPES = new Set([
    "bool", "char", "f32", "f64", "i8", "i16", "i32", "i64", "i128", "isize",
    "u8", "u16", "u32", "u64", "u128", "usize", "str", "String", "Vec", "Box",
    "Arc", "Rc", "Mutex", "Option", "Result", "Some", "None", "Ok", "Err",
    "NonNull",
  ]);

  const JS_KEYWORDS = new Set([
    "async", "await", "break", "case", "catch", "class", "const", "continue",
    "default", "delete", "do", "else", "export", "extends", "false", "finally",
    "for", "from", "function", "if", "import", "in", "instanceof", "let", "new",
    "null", "of", "return", "static", "super", "switch", "this", "throw",
    "true", "try", "typeof", "undefined", "var", "void", "while", "yield",
  ]);

  const JS_TYPES = new Set([
    "Array", "ArrayBuffer", "BigInt", "BigUint64Array", "Boolean", "DataView",
    "Error", "Float32Array", "Float64Array", "Int32Array", "Map", "Number",
    "Object", "Promise", "Set", "String", "TextDecoder", "TextEncoder",
    "TypeError", "Uint8Array", "Uint16Array", "Uint32Array", "URL",
    "WebAssembly",
  ]);

  const ASM_DIRECTIVES = new Set([
    "proc", "endp", "frame", "macro", "endm", "area", "import", "export",
    "mend", "align", "code", "readonly", "public", "extrn", "extern",
    "option", "include", "leaf_entry", "leaf_end", "nested_entry", "nested_end",
    ".allocstack", ".endprolog", ".pushreg", ".savereg", ".savexmm128",
    ".setframe", "ptr", "byte", "word", "dword", "qword", "xmmword", "ymmword",
  ]);

  const ASM_REGISTERS = new Set([
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "rip",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    "eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp",
    "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
    "al", "bl", "cl", "dl", "sil", "dil", "r8b", "r9b", "sp", "lr", "fp", "xzr",
    "wzr", "nzcv",
  ]);
  for (let i = 0; i < 32; i++) {
    ASM_REGISTERS.add(`x${i}`);
    ASM_REGISTERS.add(`w${i}`);
    ASM_REGISTERS.add(`q${i}`);
    ASM_REGISTERS.add(`v${i}`);
    ASM_REGISTERS.add(`d${i}`);
    ASM_REGISTERS.add(`s${i}`);
    if (i < 16) {
      ASM_REGISTERS.add(`xmm${i}`);
      ASM_REGISTERS.add(`ymm${i}`);
      ASM_REGISTERS.add(`zmm${i}`);
    }
  }

  function highlightSourceLines(content, language, knownSymbols, selfDefLines) {
    const rawLines = content.replace(/\r\n/g, "\n").split("\n");
    // Drop trailing empty split element if file ended with newline
    if (rawLines.length > 1 && rawLines[rawLines.length - 1] === "") {
      rawLines.pop();
    }

    const isAsm =
      language === "masm" || language === "arm64asm" || language === "asm";
    const isPy = language === "python";
    const isRust = language === "rust";
    const isJs = language === "javascript";
    const isCmake = language === "cmake";

    const out = new Array(rawLines.length);
    let inBlockComment = false;
    let inCutlerBanner = false;
    let inPyTriple = null; // '"""' or "'''"

    const cTokenRe =
      /\/\*[\s\S]*?\*\/|\/\/.*$|^\s*#\s*[A-Za-z_]\w*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b0x[0-9a-fA-F]+(?:u|U|l|L)*\b|\b\d+(?:\.\d+)?(?:u|U|l|L|f|F)*\b|\b[A-Za-z_]\w*\b|\\$|[+\-*/%&|^~!<>=?:;,.()[\]{}]+|\s+|./g;
    const asmTokenRe =
      /;.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\.[A-Za-z_]\w*|\b0x[0-9a-fA-F]+\b|\b[0-9][0-9a-fA-F]*h\b|#?-?\b\d+\b|\b[A-Za-z_@?$][\w@?$]*\b|[+\-*/%&|^~!<>=?:;,.()[\]{}|]+|\s+|./g;
    const pyTokenRe =
      /#.*$|@[A-Za-z_][\w.]*|(?:[fFrRbBuU]{0,2})(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b0x[0-9a-fA-F_]+\b|\b\d[\d_]*(?:\.[\d_]+)?\b|\b[A-Za-z_]\w*\b|[+\-*/%&|^~!<>=?:;,.()[\]{}]+|\s+|./g;

    for (let idx = 0; idx < rawLines.length; idx++) {
      const line = rawLines[idx];
      const lineNo = idx + 1;

      if (isAsm) {
        const trimmed = line.trim();
        if (trimmed.startsWith(";")) {
          const isBan =
            trimmed.startsWith(";++") ||
            trimmed.startsWith(";--") ||
            inCutlerBanner;
          if (trimmed.startsWith(";++")) inCutlerBanner = true;
          if (trimmed.startsWith(";--")) inCutlerBanner = false;
          out[idx] = {
            banner: isBan,
            html: `<span class="${isBan ? "cv-t-ban" : "cv-t-cmt"}">${escapeHtml(
              line
            )}</span>`,
          };
          continue;
        }
        let htmlBuf = "";
        let firstWordSeen = false;
        asmTokenRe.lastIndex = 0;
        let m;
        while ((m = asmTokenRe.exec(line)) !== null) {
          const tok = m[0];
          if (/^\s+$/.test(tok)) {
            htmlBuf += tok;
            continue;
          }
          let cls = "";
          let jumpSym = "";
          const low = tok.toLowerCase();
          if (tok.startsWith(";")) {
            cls = "cv-t-cmt";
          } else if (tok.startsWith('"') || tok.startsWith("'")) {
            cls = "cv-t-str";
          } else if (ASM_DIRECTIVES.has(low)) {
            cls = "cv-t-pp";
          } else if (ASM_REGISTERS.has(low)) {
            cls = "cv-t-reg";
          } else if (/^(?:0x|#?-?\d|[0-9][0-9a-fA-F]*h$)/i.test(tok)) {
            cls = "cv-t-num";
          } else if (/^[A-Za-z_]\w*$/.test(tok)) {
            if (!firstWordSeen && /^\s/.test(line)) {
              cls = "cv-t-kw";
              firstWordSeen = true;
            } else {
              if (
                knownSymbols &&
                Object.hasOwn(knownSymbols, tok) &&
                !selfDefLines.has(lineNo)
              ) {
                jumpSym = tok;
              }
              cls = jumpSym ? "cv-t-fn" : "";
              firstWordSeen = true;
            }
          } else {
            cls = "cv-t-op";
          }
          const esc = escapeHtml(tok);
          if (jumpSym) {
            htmlBuf += `<span class="${cls} cv-sym-jump" data-cv-jump-sym="${escapeHtml(
              jumpSym
            )}">${esc}</span>`;
          } else if (cls) {
            htmlBuf += `<span class="${cls}">${esc}</span>`;
          } else {
            htmlBuf += esc;
          }
        }
        out[idx] = { banner: false, html: htmlBuf };
        continue;
      }

      if (isPy) {
        if (inPyTriple) {
          const closeIdx = line.indexOf(inPyTriple);
          if (closeIdx !== -1) {
            inPyTriple = null;
          }
          out[idx] = {
            banner: false,
            html: `<span class="cv-t-str">${escapeHtml(line)}</span>`,
          };
          continue;
        }
        const tqMatch = line.match(/("""|''')/);
        if (tqMatch) {
          const delim = tqMatch[1];
          const firstPos = line.indexOf(delim);
          const secondPos = line.indexOf(delim, firstPos + 3);
          if (secondPos === -1) {
            inPyTriple = delim;
            out[idx] = {
              banner: false,
              html: `<span class="cv-t-str">${escapeHtml(line)}</span>`,
            };
            continue;
          }
        }

        let htmlBuf = "";
        pyTokenRe.lastIndex = 0;
        let m;
        while ((m = pyTokenRe.exec(line)) !== null) {
          const tok = m[0];
          const nextIdx = pyTokenRe.lastIndex;
          if (/^\s+$/.test(tok)) {
            htmlBuf += tok;
            continue;
          }
          let cls = "";
          let jumpSym = "";
          if (tok.startsWith("#")) {
            cls = "cv-t-cmt";
          } else if (tok.startsWith("@")) {
            cls = "cv-t-sal";
          } else if (tok.includes('"') || tok.includes("'")) {
            cls = "cv-t-str";
          } else if (/^(?:0x|\d)/.test(tok)) {
            cls = "cv-t-num";
          } else if (PY_KEYWORDS.has(tok)) {
            cls = "cv-t-kw";
          } else if (PY_TYPES.has(tok)) {
            cls = "cv-t-ty";
          } else if (/^[A-Za-z_]\w*$/.test(tok)) {
            if (
              knownSymbols &&
              Object.hasOwn(knownSymbols, tok) &&
              !selfDefLines.has(lineNo)
            ) {
              jumpSym = tok;
            }
            if (/^\s*\(/.test(line.slice(nextIdx, nextIdx + 6))) {
              cls = "cv-t-fn";
            } else if (/^[A-Z][A-Z0-9_]{2,}$/.test(tok)) {
              cls = "cv-t-cn";
            } else if (/^[A-Z][a-zA-Z0-9]+$/.test(tok)) {
              cls = "cv-t-ty";
            }
          } else {
            cls = "cv-t-op";
          }
          const esc = escapeHtml(tok);
          if (jumpSym) {
            htmlBuf += `<span class="${
              cls || "cv-t-fn"
            } cv-sym-jump" data-cv-jump-sym="${escapeHtml(jumpSym)}">${esc}</span>`;
          } else if (cls) {
            htmlBuf += `<span class="${cls}">${esc}</span>`;
          } else {
            htmlBuf += esc;
          }
        }
        out[idx] = { banner: false, html: htmlBuf };
        continue;
      }

      if (isCmake) {
        const trimmed = line.trim();
        if (trimmed.startsWith("#")) {
          out[idx] = {
            banner: false,
            html: `<span class="cv-t-cmt">${escapeHtml(line)}</span>`,
          };
          continue;
        }
      }

      // Multi-line C /* ... */ and Cutler /*++ ... --*/ tracking
      if (inBlockComment) {
        const isBan = inCutlerBanner;
        const endPos = line.indexOf("*/");
        if (endPos !== -1) {
          const pre = line.slice(0, endPos + 2);
          const rest = line.slice(endPos + 2);
          inBlockComment = false;
          inCutlerBanner = false;
          out[idx] = {
            banner: isBan,
            html:
              `<span class="${isBan ? "cv-t-ban" : "cv-t-cmt"}">${escapeHtml(
                pre
              )}</span>` + escapeHtml(rest),
          };
        } else {
          out[idx] = {
            banner: isBan,
            html: `<span class="${isBan ? "cv-t-ban" : "cv-t-cmt"}">${escapeHtml(
              line
            )}</span>`,
          };
        }
        continue;
      }

      const trimmedStart = line.trimStart();
      if (trimmedStart.startsWith("/*")) {
        const isBan = trimmedStart.startsWith("/*++");
        const closePos = line.indexOf("*/", line.indexOf("/*") + 2);
        if (closePos === -1) {
          inBlockComment = true;
          inCutlerBanner = isBan;
          out[idx] = {
            banner: isBan,
            html: `<span class="${isBan ? "cv-t-ban" : "cv-t-cmt"}">${escapeHtml(
              line
            )}</span>`,
          };
          continue;
        }
      }

      let htmlBuf = "";
      cTokenRe.lastIndex = 0;
      let m;
      while ((m = cTokenRe.exec(line)) !== null) {
        const tok = m[0];
        const nextIdx = cTokenRe.lastIndex;
        if (/^\s+$/.test(tok)) {
          htmlBuf += tok;
          continue;
        }
        let cls = "";
        let jumpSym = "";
        if (tok.startsWith("//") || tok.startsWith("/*")) {
          cls = tok.startsWith("/*++") ? "cv-t-ban" : "cv-t-cmt";
        } else if (tok === "\\" && nextIdx === line.length) {
          cls = "cv-t-bs";
        } else if (/^\s*#/.test(tok)) {
          cls = "cv-t-pp";
        } else if (tok.startsWith('"') || tok.startsWith("'")) {
          cls = "cv-t-str";
        } else if (/^(?:0x[0-9a-fA-F]+|\d+)/.test(tok)) {
          cls = tok.startsWith("0x") ? "cv-t-cn" : "cv-t-num";
        } else if (SAL_RE.test(tok)) {
          cls = "cv-t-sal";
        } else if (
          (isRust && RUST_KEYWORDS.has(tok)) ||
          (isJs && JS_KEYWORDS.has(tok)) ||
          (!isRust && !isJs && C_KEYWORDS.has(tok))
        ) {
          cls = "cv-t-kw";
        } else if (
          (isRust && RUST_TYPES.has(tok)) ||
          (isJs && JS_TYPES.has(tok)) ||
          (!isRust &&
            !isJs &&
            (C_TYPES.has(tok) ||
              /^(?:P|PC)?PERFECT_HASH_[A-Z0-9_]+$/.test(tok) ||
              /^(?:P|PC)?PH_[A-Z0-9_]+$/.test(tok)))
        ) {
          cls = "cv-t-ty";
          if (
            knownSymbols &&
            Object.hasOwn(knownSymbols, tok) &&
            !selfDefLines.has(lineNo)
          ) {
            jumpSym = tok;
          }
        } else if (
          /^(?:_mm|_mm256|_mm512|v[a-z0-9]+q?_u|v[a-z0-9]+q?_s|sv[a-z0-9]+|_BitScan|_bzhi)/.test(
            tok
          )
        ) {
          cls = "cv-t-simd";
        } else if (/^[A-Z][A-Z0-9_]{2,}$/.test(tok)) {
          cls = "cv-t-cn";
          if (
            knownSymbols &&
            Object.hasOwn(knownSymbols, tok) &&
            !selfDefLines.has(lineNo)
          ) {
            jumpSym = tok;
          }
        } else if (/^[A-Za-z_]\w*$/.test(tok)) {
          if (
            knownSymbols &&
            Object.hasOwn(knownSymbols, tok) &&
            !selfDefLines.has(lineNo)
          ) {
            jumpSym = tok;
          }
          if (/^\s*\(/.test(line.slice(nextIdx, nextIdx + 8))) {
            cls = "cv-t-fn";
          }
        } else {
          cls = "cv-t-op";
        }

        const esc = escapeHtml(tok);
        if (jumpSym) {
          htmlBuf += `<span class="${
            cls || "cv-t-fn"
          } cv-sym-jump" data-cv-jump-sym="${escapeHtml(jumpSym)}">${esc}</span>`;
        } else if (cls) {
          htmlBuf += `<span class="${cls}">${esc}</span>`;
        } else {
          htmlBuf += esc;
        }
      }
      out[idx] = { banner: false, html: htmlBuf };
    }
    return out;
  }

  function initCodeViewer() {
    const quartoContent = document.getElementById("quarto-content");
    const mainEl = document.getElementById("quarto-document-content");
    if (!quartoContent || !mainEl) return;

    const codeLinks = Array.from(
      mainEl.querySelectorAll("a[data-ph-code-blob]")
    );
    if (!codeLinks.length) return;

    const scriptEl = document.querySelector("script[data-ph-code-root]");
    const rawRoot =
      (scriptEl && scriptEl.getAttribute("data-ph-code-root")) ||
      "assets/code-viewer";
    const rootUrl = new URL(
      rawRoot.endsWith("/") ? rawRoot : `${rawRoot}/`,
      window.location.href
    );

    const blobCache = new Map();
    const blobPromiseCache = new Map();
    const renderedHighlightCache = new Map();
    let highlightCacheHasSymbols = false;
    let activeLineEls = [];
    let focusedRowEls = [];
    let manifest = null;
    let manifestPromise = null;

    function loadManifest() {
      if (manifest) return Promise.resolve(manifest);
      if (!manifestPromise) {
        manifestPromise = fetch(new URL("manifest.json", rootUrl).toString())
          .then((r) => {
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return r.json();
          })
          .then((data) => {
            manifest = data;
            if (!highlightCacheHasSymbols && renderedHighlightCache.size > 0) {
              renderedHighlightCache.clear();
            }
            return data;
          })
          .catch(() => {
            manifestPromise = null;
            return null;
          });
      }
      return manifestPromise;
    }

    function loadBlob(blobId) {
      if (!blobId) return Promise.resolve(null);
      if (blobCache.has(blobId)) return Promise.resolve(blobCache.get(blobId));
      if (blobPromiseCache.has(blobId)) return blobPromiseCache.get(blobId);
      const p = Promise.all([
        loadManifest(),
        fetch(
          new URL(`blobs/${encodeURIComponent(blobId)}.json`, rootUrl).toString()
        ).then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.json();
        }),
      ])
        .then(([, data]) => {
          blobCache.set(blobId, data);
          blobPromiseCache.delete(blobId);
          return data;
        })
        .catch((err) => {
          blobPromiseCache.delete(blobId);
          throw err;
        });
      blobPromiseCache.set(blobId, p);
      return p;
    }

    // Collect distinct files referenced specifically on this page
    const pageFilesMap = new Map();
    for (const a of codeLinks) {
      const bid = a.getAttribute("data-ph-code-blob");
      const p = a.getAttribute("data-ph-code-path");
      const rev = a.getAttribute("data-ph-code-rev") || "";
      if (bid && p && !pageFilesMap.has(bid)) {
        pageFilesMap.set(bid, { blob_id: bid, path: p, rev, count: 0 });
      }
      if (bid && pageFilesMap.has(bid)) {
        pageFilesMap.get(bid).count += 1;
      }
    }
    const pageFiles = Array.from(pageFilesMap.values()).sort((a, b) =>
      a.path.localeCompare(b.path)
    );

    // Viewport geometry classification & live navbar height tracking
    function syncTopNavHeight() {
      const hdr = document.getElementById("quarto-header");
      const h = hdr ? Math.ceil(hdr.getBoundingClientRect().height) : 0;
      if (h > 20) {
        document.documentElement.style.setProperty("--ph-top-nav-h", `${h}px`);
      }
    }
    syncTopNavHeight();

    function isPortraitMobile() {
      if (typeof window.matchMedia === "function") {
        return window.matchMedia(
          "(max-width: 619.98px), (max-width: 899.98px) and (orientation: portrait)"
        ).matches;
      }
      const w = window.innerWidth || 1024;
      const h = window.innerHeight || 768;
      return w < 620 || (w < 900 && h >= w);
    }

    // State machine
    const state = {
      open: false,
      widthPct: 46,
      landscapeWide: false,
      wrap: false,
      activeBlobId: "",
      activePath: "",
      activeRev: "",
      focusStart: 0,
      focusEnd: 0,
      activeSymbol: "",
      lastClickedLine: 0,
      drawerMode: "", // "" | "files" | "symbols" | "toc"
      findOpen: false,
      findQuery: "",
      findMatches: [],
      findIndex: 0,
      history: [],
      historyIdx: -1,
      activeLinkEl: null,
      wasOpenBeforePortrait: false,
      pendingPortraitTarget: null,
      resumeTargetAfterPortrait: null,
      inflightTarget: null,
      openReqSeq: 0,
    };

    function buildFallbackGithubUrl(target) {
      if (target && target.ghHref) return target.ghHref;
      let filePath = (target && target.path) || "";
      let rev = (target && target.rev) || "";
      if ((!filePath || !rev) && target && target.blobId) {
        const pf = pageFilesMap.get(target.blobId);
        if (pf) {
          filePath = filePath || pf.path;
          rev = rev || pf.rev;
        } else if (manifest && manifest.files) {
          const mf = manifest.files.find((f) => f.blob_id === target.blobId);
          if (mf) {
            filePath = filePath || mf.path;
            rev = rev || mf.rev;
          }
        }
      }
      if (!filePath) return "https://github.com/tpn/perfecthash";
      const sLine = (target && target.startLine) || 0;
      const eLine = (target && target.endLine) || sLine;
      const frag =
        sLine > 0
          ? eLine > sLine
            ? `#L${sLine}-L${eLine}`
            : `#L${sLine}`
          : "";
      return `https://github.com/tpn/perfecthash/blob/${
        rev || "main"
      }/${filePath}${frag}`;
    }

    function scrollContainerToEl(el, ratio = 0.16) {
      if (!el || !els.scroll) return;
      const sr = els.scroll.getBoundingClientRect();
      const er = el.getBoundingClientRect();
      if (sr.height <= 0) return;
      const desiredOffset = Math.min(84, sr.height * ratio);
      els.scroll.scrollTop = Math.max(
        0,
        els.scroll.scrollTop + (er.top - sr.top) - desiredOffset
      );
    }

    // 1. Upgrade `.ph-code-source-bar` bars with an explicit `Inspect in Viewer` pill
    mainEl.querySelectorAll(".ph-code-source-bar").forEach((bar) => {
      const codeAnchors = Array.from(
        bar.querySelectorAll("a[data-ph-code-blob]")
      );
      if (!codeAnchors.length) return;
      const primary = codeAnchors[0];
      // Add an explicit Open-in-Viewer button + direct GitHub bypass link
      const wrap = document.createElement("span");
      wrap.className = "ph-cv-bar-actions";

      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "ph-cv-bar-open-btn";
      openBtn.innerHTML = `<span aria-hidden="true">◫</span><span>Open in Viewer</span>`;
      openBtn.addEventListener("click", () => {
        triggerReferenceElement(primary);
      });

      const ghDirect = document.createElement("a");
      ghDirect.href = primary.href;
      ghDirect.target = "_blank";
      ghDirect.rel = "noopener noreferrer";
      ghDirect.setAttribute("data-ph-cv-bypass", "1");
      ghDirect.title = "Open raw file on GitHub in a new tab";
      ghDirect.textContent = "GitHub ↗";

      // Clean trailing ` ↗` text from primary link since clicking primary now opens viewer
      if (primary.textContent.endsWith("↗")) {
        primary.innerHTML = primary.innerHTML.replace(/\s*↗\s*$/, "");
      }

      const lastAnchor = codeAnchors[codeAnchors.length - 1];
      lastAnchor.insertAdjacentElement("afterend", wrap);
      wrap.appendChild(openBtn);
      wrap.appendChild(ghDirect);
    });

    // 2. Inject TOC Launcher Card (works for both LHS `#quarto-sidebar #TOC`
    //    and multi-chapter RHS `#quarto-margin-sidebar #TOC`) + Floating Pill
    const pageToc =
      document.querySelector("#quarto-sidebar #TOC") ||
      document.querySelector("#quarto-margin-sidebar #TOC");
    if (pageToc) {
      if (pageToc.closest("#quarto-sidebar")) {
        pageToc.querySelectorAll("ul.collapse").forEach((u) => {
          u.classList.remove("collapse");
        });
      }
      const launcher = document.createElement("div");
      launcher.className = "ph-cv-toc-launcher";
      launcher.innerHTML = `
        <div class="ph-cv-toc-launcher-kicker">
          <span>Inline Code Viewer</span>
          <span>${codeLinks.length} refs</span>
        </div>
        <div class="ph-cv-toc-launcher-desc">
          Click any highlighted file or symbol—or browse ${pageFiles.length} referenced source ${
        pageFiles.length === 1 ? "file" : "files"
      } side-by-side.
        </div>
        <button type="button" class="ph-cv-toc-open-btn" data-ph-cv-open-dir>
          <span aria-hidden="true">◫</span>
          <span>Open Code Viewer (${pageFiles.length})</span>
        </button>
      `;
      pageToc.parentElement.insertBefore(launcher, pageToc);
      launcher
        .querySelector("[data-ph-cv-open-dir]")
        .addEventListener("click", () => {
          if (state.activeBlobId) {
            setViewerOpen(true, null);
          } else {
            openDirectoryView();
          }
        });
    }

    const fabBtn = document.createElement("button");
    fabBtn.type = "button";
    fabBtn.className = "ph-cv-fab";
    fabBtn.innerHTML = `<span aria-hidden="true">◫</span><span>Code Viewer (${pageFiles.length})</span>`;
    fabBtn.title = "Open inline right-hand Code Viewer";
    document.body.appendChild(fabBtn);
    fabBtn.addEventListener("click", () => {
      if (state.activeBlobId) {
        setViewerOpen(true, null);
      } else {
        openDirectoryView();
      }
    });

    function syncFabVisibility() {
      // Show floating button only when viewer is closed AND TOC launcher card isn't visible
      const launcherEl = document.querySelector(".ph-cv-toc-launcher");
      const launcherVisible = Boolean(
        launcherEl &&
          window.innerWidth >= 992 &&
          getComputedStyle(launcherEl).display !== "none" &&
          launcherEl.offsetParent !== null
      );
      fabBtn.hidden = state.open || isPortraitMobile() || launcherVisible;
    }

    // 3. Build Draggable Resizer + Sticky Right-Hand-Side Code Viewer Pane + Portrait Toast
    const resizer = document.createElement("div");
    resizer.className = "ph-cv-resizer";
    resizer.setAttribute("role", "separator");
    resizer.setAttribute("aria-orientation", "vertical");
    resizer.setAttribute("aria-label", "Resize inline code viewer");
    resizer.tabIndex = 0;

    const pane = document.createElement("aside");
    pane.className = "ph-cv-pane";
    pane.setAttribute("aria-label", "Inline PerfectHash source code viewer");
    pane.innerHTML = `
      <header class="ph-cv-toolbar">
        <div class="ph-cv-title-col">
          <div class="ph-cv-eyebrow-row">
            <span class="ph-cv-badge" data-cv-badge>PerfectHash Source</span>
            <a class="ph-cv-rev-link" data-cv-rev href="https://github.com/tpn/perfecthash" target="_blank" rel="noopener noreferrer"></a>
            <span class="ph-cv-stats-lbl" data-cv-stats></span>
          </div>
          <div class="ph-cv-path-row">
            <span class="ph-cv-breadcrumb" data-cv-breadcrumb>Referenced Source Files</span>
            <span class="ph-cv-lines-pill" data-cv-lines-pill hidden></span>
          </div>
        </div>
        <div class="ph-cv-actions">
          <button type="button" class="ph-cv-btn ph-cv-btn-icon" data-cv-back disabled title="Previous viewed code target" aria-label="Back">‹</button>
          <button type="button" class="ph-cv-btn ph-cv-btn-icon" data-cv-fwd disabled title="Next viewed code target" aria-label="Forward">›</button>
          <button type="button" class="ph-cv-btn ph-cv-btn-hide-compact" data-cv-drawer-btn="toc" aria-expanded="false" title="Jump to page section">☰ Contents</button>
          <button type="button" class="ph-cv-btn" data-cv-drawer-btn="files" aria-expanded="false" title="Browse all referenced files on this page">Files (${pageFiles.length}) ▾</button>
          <button type="button" class="ph-cv-btn" data-cv-drawer-btn="symbols" aria-expanded="false" title="Jump to symbol in open file" hidden>Symbols ▾</button>
          <button type="button" class="ph-cv-btn" data-cv-find-toggle aria-pressed="false" title="Find in open file (/)" hidden>Find</button>
          <button type="button" class="ph-cv-btn ph-cv-btn-hide-compact" data-cv-wrap-toggle aria-pressed="false" title="Toggle soft line wrap" hidden>Wrap</button>
          <button type="button" class="ph-cv-btn ph-cv-btn-landscape-only" data-cv-landscape-wide aria-pressed="false" title="Expand code width in landscape">⇔ Wide</button>
          <button type="button" class="ph-cv-btn ph-cv-btn-hide-compact" data-cv-copy-link title="Copy shareable viewer URL">Share</button>
          <a class="ph-cv-btn" data-cv-gh-open href="https://github.com/tpn/perfecthash" target="_blank" rel="noopener noreferrer" title="Open exact file and lines on GitHub">GitHub ↗</a>
          <button type="button" class="ph-cv-btn ph-cv-btn-close" data-cv-close title="Close Code Viewer and restore LHS Table of Contents (Esc)" aria-label="Close code viewer">✕</button>
        </div>
      </header>

      <div class="ph-cv-drawer" data-cv-drawer hidden>
        <div class="ph-cv-drawer-hdr">
          <input type="search" class="ph-cv-drawer-filter" data-cv-drawer-input placeholder="Filter…" autocomplete="off" />
          <button type="button" class="ph-cv-mini-btn" data-cv-drawer-close>Close</button>
        </div>
        <div class="ph-cv-drawer-list" data-cv-drawer-list></div>
      </div>

      <div class="ph-cv-findbar" data-cv-findbar hidden>
        <input type="search" class="ph-cv-drawer-filter" data-cv-find-input placeholder="Find in file…" autocomplete="off" />
        <span class="ph-cv-find-count" data-cv-find-count>0 / 0</span>
        <button type="button" class="ph-cv-mini-btn" data-cv-find-prev title="Previous match (Shift+Enter)">↑</button>
        <button type="button" class="ph-cv-mini-btn" data-cv-find-next title="Next match (Enter)">↓</button>
        <button type="button" class="ph-cv-mini-btn" data-cv-find-close>✕</button>
      </div>

      <section class="ph-cv-symbol-card" data-cv-symbol-card hidden>
        <div class="ph-cv-symbol-top">
          <span class="ph-cv-symbol-name" data-cv-symbol-name></span>
          <div class="ph-cv-symbol-actions">
            <span data-cv-peer-slot></span>
            <button type="button" class="ph-cv-mini-btn" data-cv-copy-snippet title="Copy focused code range">Copy Snippet</button>
            <button type="button" class="ph-cv-mini-btn" data-cv-clear-focus title="Clear line highlight">Clear Focus</button>
          </div>
        </div>
        <div class="ph-cv-symbol-sig" data-cv-symbol-sig hidden></div>
        <div class="ph-cv-symbol-doc" data-cv-symbol-doc hidden title="Click to expand/collapse description"></div>
      </section>

      <div class="ph-cv-stage">
        <div class="ph-cv-directory" data-cv-directory hidden></div>
        <div class="ph-cv-code-scroll" data-cv-scroll hidden>
          <div class="ph-cv-code-table" data-cv-table></div>
        </div>
      </div>
    `;

    quartoContent.appendChild(resizer);
    quartoContent.appendChild(pane);

    // Mobile portrait toast
    const toast = document.createElement("div");
    toast.className = "ph-cv-portrait-toast";
    toast.hidden = true;
    toast.setAttribute("role", "status");
    toast.innerHTML = `
      <div>
        <div class="ph-cv-toast-code" data-cv-toast-title></div>
        <div>Rotate device to <strong>landscape</strong> for the inline Code Viewer.</div>
      </div>
      <div class="ph-cv-toast-actions">
        <a class="ph-cv-btn" data-cv-toast-gh href="#" target="_blank" rel="noopener noreferrer">Open on GitHub ↗</a>
        <button type="button" class="ph-cv-btn ph-cv-btn-close" data-cv-toast-close aria-label="Dismiss">✕</button>
      </div>
    `;
    document.body.appendChild(toast);

    const els = {
      badge: pane.querySelector("[data-cv-badge]"),
      rev: pane.querySelector("[data-cv-rev]"),
      stats: pane.querySelector("[data-cv-stats]"),
      breadcrumb: pane.querySelector("[data-cv-breadcrumb]"),
      linesPill: pane.querySelector("[data-cv-lines-pill]"),
      backBtn: pane.querySelector("[data-cv-back]"),
      fwdBtn: pane.querySelector("[data-cv-fwd]"),
      tocBtn: pane.querySelector('[data-cv-drawer-btn="toc"]'),
      filesBtn: pane.querySelector('[data-cv-drawer-btn="files"]'),
      symbolsBtn: pane.querySelector('[data-cv-drawer-btn="symbols"]'),
      findToggle: pane.querySelector("[data-cv-find-toggle]"),
      wrapToggle: pane.querySelector("[data-cv-wrap-toggle]"),
      wideToggle: pane.querySelector("[data-cv-landscape-wide]"),
      copyLinkBtn: pane.querySelector("[data-cv-copy-link]"),
      ghOpen: pane.querySelector("[data-cv-gh-open]"),
      closeBtn: pane.querySelector("[data-cv-close]"),
      drawer: pane.querySelector("[data-cv-drawer]"),
      drawerInput: pane.querySelector("[data-cv-drawer-input]"),
      drawerList: pane.querySelector("[data-cv-drawer-list]"),
      drawerClose: pane.querySelector("[data-cv-drawer-close]"),
      findbar: pane.querySelector("[data-cv-findbar]"),
      findInput: pane.querySelector("[data-cv-find-input]"),
      findCount: pane.querySelector("[data-cv-find-count]"),
      findPrev: pane.querySelector("[data-cv-find-prev]"),
      findNext: pane.querySelector("[data-cv-find-next]"),
      findClose: pane.querySelector("[data-cv-find-close]"),
      symCard: pane.querySelector("[data-cv-symbol-card]"),
      symName: pane.querySelector("[data-cv-symbol-name]"),
      peerSlot: pane.querySelector("[data-cv-peer-slot]"),
      copySnippetBtn: pane.querySelector("[data-cv-copy-snippet]"),
      clearFocusBtn: pane.querySelector("[data-cv-clear-focus]"),
      symSig: pane.querySelector("[data-cv-symbol-sig]"),
      symDoc: pane.querySelector("[data-cv-symbol-doc]"),
      directory: pane.querySelector("[data-cv-directory]"),
      scroll: pane.querySelector("[data-cv-scroll]"),
      table: pane.querySelector("[data-cv-table]"),
      toastTitle: toast.querySelector("[data-cv-toast-title]"),
      toastGh: toast.querySelector("[data-cv-toast-gh]"),
      toastClose: toast.querySelector("[data-cv-toast-close]"),
    };

    let toastTimer = null;
    function showPortraitToast(target) {
      state.openReqSeq += 1;
      state.pendingPortraitTarget = target;
      const pf = target.blobId ? pageFilesMap.get(target.blobId) : null;
      const dispPath = target.path || (pf && pf.path) || "Source";
      const loc =
        target.startLine > 0
          ? `${dispPath}:L${target.startLine}${
              target.endLine > target.startLine ? `–${target.endLine}` : ""
            }`
          : dispPath;
      els.toastTitle.textContent = target.symbol
        ? `${target.symbol} · ${loc}`
        : loc;
      els.toastGh.href = buildFallbackGithubUrl(target);
      toast.hidden = false;
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => {
        toast.hidden = true;
      }, 6500);
    }

    els.toastClose.addEventListener("click", () => {
      state.openReqSeq += 1;
      toast.hidden = true;
      clearTimeout(toastTimer);
      state.pendingPortraitTarget = null;
      setActiveProseLink(null);
    });

    function syncUrlState() {
      const url = new URL(window.location.href);
      if (state.open && state.activePath) {
        url.searchParams.set("code", state.activePath);
        url.searchParams.delete("blob");
        if (
          state.activeRev &&
          manifest &&
          manifest.head_rev &&
          state.activeRev !== manifest.head_rev
        ) {
          url.searchParams.set("rev", state.activeRev);
        } else {
          url.searchParams.delete("rev");
        }
        if (state.focusStart > 0) {
          const range =
            state.focusEnd > state.focusStart
              ? `${state.focusStart}-${state.focusEnd}`
              : String(state.focusStart);
          url.searchParams.set("lines", range);
        } else {
          url.searchParams.delete("lines");
        }
        if (state.activeSymbol) {
          url.searchParams.set("symbol", state.activeSymbol);
        } else {
          url.searchParams.delete("symbol");
        }
      } else {
        url.searchParams.delete("code");
        url.searchParams.delete("blob");
        url.searchParams.delete("rev");
        url.searchParams.delete("lines");
        url.searchParams.delete("symbol");
      }
      if (state.widthPct !== 46) {
        url.searchParams.set("cvWidth", String(Math.round(state.widthPct)));
      } else {
        url.searchParams.delete("cvWidth");
      }
      if (url.href !== window.location.href) {
        window.history.replaceState(window.history.state, "", url.href);
      }
    }

    function setViewerWidth(pct, persistUrl = true) {
      const clamped = Math.max(30, Math.min(68, Number(pct) || 46));
      state.widthPct = clamped;
      quartoContent.style.setProperty(
        "--ph-cv-user-size",
        `${clamped.toFixed(1)}%`
      );
      if (persistUrl) syncUrlState();
    }

    function setActiveProseLink(el) {
      if (state.activeLinkEl && state.activeLinkEl !== el) {
        state.activeLinkEl.classList.remove("is-cv-active");
      }
      state.activeLinkEl = el || null;
      if (state.activeLinkEl) {
        state.activeLinkEl.classList.add("is-cv-active");
      }
    }

    function setViewerOpen(nextOpen, anchorEl) {
      const open = Boolean(nextOpen) && !isPortraitMobile();
      if (state.open === open) return;

      // Measure anchor element's viewport Y before grid transition so prose doesn't jump
      const refEl =
        anchorEl ||
        state.activeLinkEl ||
        findVisibleHeadingInMain();
      const beforeTop =
        refEl && refEl.isConnected ? refEl.getBoundingClientRect().top : null;

      state.open = open;
      document.body.classList.toggle("ph-cv-open", open);
      if (!open) {
        state.openReqSeq += 1;
        setActiveProseLink(null);
        closeDrawer();
      }
      syncFabVisibility();
      syncUrlState();

      if (beforeTop !== null && refEl && refEl.isConnected) {
        const afterTop = refEl.getBoundingClientRect().top;
        const delta = afterTop - beforeTop;
        if (Math.abs(delta) > 1) {
          window.scrollBy({ top: delta, behavior: "instant" });
        }
      }
    }

    function findVisibleHeadingInMain() {
      const candidates = mainEl.querySelectorAll("h2, h3, p, pre, table");
      for (const el of candidates) {
        const r = el.getBoundingClientRect();
        if (r.bottom > 72 && r.top < window.innerHeight * 0.7) {
          return el;
        }
      }
      return null;
    }

    function renderBreadcrumbHtml(filePath) {
      const parts = String(filePath || "").split("/");
      const base = escapeHtml(parts.pop() || "");
      if (!parts.length) return base;
      return `<span class="ph-cv-breadcrumb-dir">${escapeHtml(
        parts.join("/")
      )}/</span>${base}`;
    }

    function openDirectoryView() {
      const dirSeq = ++state.openReqSeq;
      setViewerOpen(true, null);
      state.activeBlobId = "";
      state.activePath = "";
      state.activeRev = "";
      state.focusStart = 0;
      state.focusEnd = 0;
      state.activeSymbol = "";
      els.badge.textContent = "Code Index";
      els.rev.textContent = "";
      els.stats.textContent = `${pageFiles.length} files · ${codeLinks.length} references`;
      els.breadcrumb.textContent = "Referenced Source Files on This Page";
      els.linesPill.hidden = true;
      els.symbolsBtn.hidden = true;
      els.findToggle.hidden = true;
      els.wrapToggle.hidden = true;
      els.symCard.hidden = true;
      els.findbar.hidden = true;
      els.scroll.hidden = true;
      els.directory.hidden = false;
      els.ghOpen.href = "https://github.com/tpn/perfecthash";

      loadManifest().then((mf) => {
        if (dirSeq !== state.openReqSeq) return;
        const metaByBlob = new Map();
        for (const f of (mf && mf.files) || []) {
          metaByBlob.set(f.blob_id, f);
        }
        const cardsHtml = pageFiles
          .map((pf) => {
            const meta = metaByBlob.get(pf.blob_id);
            const metaTxt = meta
              ? `${meta.lang_label} · ${meta.line_count.toLocaleString()} lines · ${formatBytes(
                  meta.byte_size
                )}`
              : `${pf.count} ref${pf.count === 1 ? "" : "s"}`;
            return `
              <button type="button" class="ph-cv-dir-card" data-cv-open-blob="${escapeHtml(
                pf.blob_id
              )}">
                <span class="ph-cv-dir-path">${renderBreadcrumbHtml(pf.path)}</span>
                <span class="ph-cv-dir-meta">${escapeHtml(metaTxt)}</span>
              </button>
            `;
          })
          .join("");
        els.directory.innerHTML = `
          <h3 class="ph-cv-dir-title">Explore Referenced PerfectHash Source</h3>
          <p class="ph-cv-dir-sub">
            Select any source module below—or click any highlighted function, macro, struct, or file reference directly on the page on the left.
          </p>
          <div class="ph-cv-dir-grid">${cardsHtml}</div>
        `;
      });
      syncUrlState();
    }

    els.directory.addEventListener("click", (ev) => {
      const btn = ev.target.closest
        ? ev.target.closest("[data-cv-open-blob]")
        : null;
      if (!btn) return;
      openTarget(
        {
          blobId: btn.getAttribute("data-cv-open-blob"),
          startLine: 0,
          endLine: 0,
          symbol: "",
        },
        { pushHistory: true }
      );
    });

    function findMatchingSymbolInOutline(blobData, symbolName, sLine, eLine) {
      const outline = blobData.outline || [];
      if (symbolName) {
        const shortName = symbolName.split("::").pop().split(".").pop();
        const matches = outline.filter(
          (it) =>
            it.name === symbolName ||
            (it.aliases && it.aliases.includes(symbolName)) ||
            it.name === shortName ||
            (it.aliases && it.aliases.includes(shortName))
        );
        if (matches.length === 1) return matches[0];
        if (matches.length > 1) {
          const byLine =
            sLine > 0 &&
            matches.find((it) => it.line <= sLine && it.end_line >= sLine);
          if (byLine) return byLine;
          return matches.find((it) => it.is_definition !== false) || matches[0];
        }
      }
      if (sLine > 0) {
        // Find narrowest enclosing symbol definition
        let best = null;
        for (const it of outline) {
          if (it.line <= sLine && it.end_line >= Math.max(sLine, eLine)) {
            if (
              !best ||
              it.end_line - it.line < best.end_line - best.line
            ) {
              best = it;
            }
          }
        }
        return best;
      }
      return null;
    }

    function updateHistoryButtons() {
      els.backBtn.disabled = state.historyIdx <= 0;
      els.fwdBtn.disabled = state.historyIdx >= state.history.length - 1;
    }

    async function openTarget(target, opts = {}) {
      const {
        pushHistory = true,
        anchorEl = null,
        scrollIntoView = true,
        preserveShiftAnchor = false,
      } = opts;
      if (!target || !target.blobId) return;

      if (isPortraitMobile()) {
        showPortraitToast(target);
        return;
      }

      toast.hidden = true;
      setViewerOpen(true, anchorEl);

      const reqId = ++state.openReqSeq;
      state.inflightTarget = target;
      let blobData = null;
      try {
        blobData = await loadBlob(target.blobId);
      } catch (_err) {
        if (reqId !== state.openReqSeq) return;
        state.inflightTarget = null;
        if (typeof target.onErrorFallback === "function") {
          target.onErrorFallback();
          return;
        }
        const fallbackGh = buildFallbackGithubUrl(target);
        state.activeBlobId = "";
        state.activePath = "";
        state.activeRev = "";
        state.focusStart = 0;
        state.focusEnd = 0;
        state.activeSymbol = "";
        setFindOpen(false);
        els.badge.textContent = "Load Error";
        els.rev.textContent = "";
        els.stats.textContent = "";
        els.breadcrumb.textContent = target.path || "Unavailable source bundle";
        els.linesPill.hidden = true;
        els.symbolsBtn.hidden = true;
        els.findToggle.hidden = true;
        els.wrapToggle.hidden = true;
        els.symCard.hidden = true;
        els.ghOpen.href = fallbackGh;
        els.directory.hidden = false;
        els.scroll.hidden = true;
        els.directory.innerHTML = `<p class="ph-cv-dir-sub">Unable to load static code bundle. You can still inspect <a href="${escapeHtml(
          fallbackGh
        )}" target="_blank" rel="noopener noreferrer">this file on GitHub ↗</a>.</p>`;
        syncUrlState();
        return;
      }
      if (!blobData || reqId !== state.openReqSeq) return;
      state.inflightTarget = null;

      const maxLine = Math.max(1, blobData.line_count || 1);
      const sLine =
        target.startLine > 0 ? Math.min(maxLine, target.startLine) : 0;
      const eLine =
        sLine > 0
          ? Math.min(maxLine, Math.max(sLine, target.endLine || sLine))
          : 0;

      const isSameBlob = state.activeBlobId === blobData.blob_id;
      state.activeBlobId = blobData.blob_id;
      state.activePath = blobData.path;
      state.activeRev = blobData.rev;
      state.focusStart = sLine;
      state.focusEnd = eLine;
      state.activeSymbol = target.symbol || "";
      if (!preserveShiftAnchor) {
        state.lastClickedLine = sLine;
      }

      if (pushHistory) {
        const snap = {
          blobId: blobData.blob_id,
          path: blobData.path,
          startLine: sLine,
          endLine: eLine,
          symbol: state.activeSymbol,
        };
        const cur = state.history[state.historyIdx];
        const isDup =
          cur &&
          cur.blobId === snap.blobId &&
          cur.startLine === snap.startLine &&
          cur.endLine === snap.endLine &&
          cur.symbol === snap.symbol;
        if (!isDup) {
          state.history = state.history.slice(0, state.historyIdx + 1);
          state.history.push(snap);
          state.historyIdx = state.history.length - 1;
        }
        updateHistoryButtons();
      }

      // Update header metadata
      const matchedSym = findMatchingSymbolInOutline(
        blobData,
        state.activeSymbol,
        sLine,
        eLine
      );
      const kindBadge = matchedSym
        ? `${blobData.lang_label} · ${matchedSym.kind.toUpperCase()}`
        : blobData.lang_label;
      els.badge.textContent = kindBadge;
      els.rev.textContent = `@${blobData.rev}`;
      els.rev.href = `https://github.com/tpn/perfecthash/commit/${blobData.rev_full}`;
      els.stats.textContent = `· ${blobData.line_count.toLocaleString()} lines · ${formatBytes(
        blobData.byte_size
      )}`;
      els.breadcrumb.innerHTML = renderBreadcrumbHtml(blobData.path);

      if (sLine > 0) {
        els.linesPill.textContent =
          eLine > sLine ? `L${sLine}–${eLine}` : `L${sLine}`;
        els.linesPill.hidden = false;
      } else {
        els.linesPill.hidden = true;
      }

      const ghFrag =
        sLine > 0
          ? eLine > sLine
            ? `#L${sLine}-L${eLine}`
            : `#L${sLine}`
          : "";
      els.ghOpen.href = `${blobData.github_url}${ghFrag}`;

      const outlineCount = (blobData.outline || []).length;
      els.symbolsBtn.hidden = outlineCount === 0;
      els.symbolsBtn.textContent = `Symbols (${outlineCount}) ▾`;
      els.findToggle.hidden = false;
      els.wrapToggle.hidden = false;
      els.directory.hidden = true;
      els.scroll.hidden = false;

      // Update Cutler Symbol Contract / Active Focus Card
      renderSymbolCard(blobData, matchedSym, sLine, eLine);

      // Render or update code lines
      renderCodeDom(blobData, sLine, eLine, isSameBlob, scrollIntoView);

      if (state.drawerMode === "symbols") {
        renderDrawerList();
      }
      if (state.findOpen && state.findQuery && !isSameBlob) {
        runInFileFind(state.findQuery, false);
      }

      syncUrlState();
    }

    function renderSymbolCard(blobData, matchedSym, sLine, eLine) {
      if (!matchedSym && sLine <= 0 && !blobData.module_abstract) {
        els.symCard.hidden = true;
        return;
      }
      els.symCard.hidden = false;

      if (matchedSym) {
        const spanCnt =
          sLine > 0 ? eLine - sLine + 1 : matchedSym.end_line - matchedSym.line + 1;
        els.symName.textContent = `${matchedSym.name}  (L${
          sLine || matchedSym.line
        }–${eLine || matchedSym.end_line} · ${spanCnt.toLocaleString()} ${
          spanCnt === 1 ? "line" : "lines"
        })`;
        if (matchedSym.signature) {
          els.symSig.textContent = matchedSym.signature;
          els.symSig.hidden = false;
        } else {
          els.symSig.hidden = true;
        }
        const docTxt = matchedSym.doc || "";
        if (docTxt) {
          els.symDoc.textContent = docTxt;
          els.symDoc.classList.remove("is-expanded");
          els.symDoc.hidden = false;
        } else {
          els.symDoc.hidden = true;
        }

        // Cross-file Header <-> Implementation or Multi-ISA sibling buttons
        const peers = matchedSym.peers || (matchedSym.peer ? [matchedSym.peer] : []);
        els.peerSlot.innerHTML = peers
          .slice(0, 3)
          .map(
            (p) =>
              `<button type="button" class="ph-cv-mini-btn ph-cv-mini-btn-peer" data-cv-peer-blob="${escapeHtml(
                p.blob
              )}" data-cv-peer-line="${p.line}" data-cv-peer-end="${
                p.end_line
              }" data-cv-peer-sym="${escapeHtml(
                matchedSym.name
              )}" title="Switch to ${escapeHtml(p.path)}:L${p.line}">⇄ ${escapeHtml(
                p.label
              )}</button>`
          )
          .join(" ");
        els.clearFocusBtn.hidden = sLine <= 0;
        els.copySnippetBtn.hidden = sLine <= 0;
      } else if (sLine > 0) {
        const spanCnt = eLine - sLine + 1;
        els.symName.textContent = `Focused Excerpt · L${sLine}${
          eLine > sLine ? `–${eLine}` : ""
        } (${spanCnt} ${spanCnt === 1 ? "line" : "lines"})`;
        els.symSig.hidden = true;
        els.symDoc.textContent = blobData.module_abstract || "";
        els.symDoc.hidden = !blobData.module_abstract;
        els.peerSlot.innerHTML = "";
        els.clearFocusBtn.hidden = false;
        els.copySnippetBtn.hidden = false;
      } else {
        els.symName.textContent = `${blobData.path.split("/").pop()} · Module Abstract`;
        els.symSig.hidden = true;
        els.symDoc.textContent = blobData.module_abstract;
        els.symDoc.hidden = false;
        els.peerSlot.innerHTML = "";
        els.clearFocusBtn.hidden = true;
        els.copySnippetBtn.hidden = true;
      }
    }

    els.symDoc.addEventListener("click", () => {
      els.symDoc.classList.toggle("is-expanded");
    });

    els.peerSlot.addEventListener("click", (ev) => {
      const btn = ev.target.closest
        ? ev.target.closest("[data-cv-peer-blob]")
        : null;
      if (!btn) return;
      openTarget(
        {
          blobId: btn.getAttribute("data-cv-peer-blob"),
          startLine: Number(btn.getAttribute("data-cv-peer-line")) || 0,
          endLine: Number(btn.getAttribute("data-cv-peer-end")) || 0,
          symbol: btn.getAttribute("data-cv-peer-sym") || "",
        },
        { pushHistory: true }
      );
    });

    const CHUNK_LINES = 200;

    function getHighlightedLines(blobData) {
      if (renderedHighlightCache.has(blobData.blob_id)) {
        return renderedHighlightCache.get(blobData.blob_id);
      }
      const selfDefLines = new Set();
      for (const it of blobData.outline || []) {
        selfDefLines.add(it.line);
        // Cutler column-0 function name may sit 1-2 lines below return type
        selfDefLines.add(it.line + 1);
        selfDefLines.add(it.line + 2);
      }
      const knownSymbols = (manifest && manifest.symbols) || null;
      if (knownSymbols) {
        highlightCacheHasSymbols = true;
      }
      const lines = highlightSourceLines(
        blobData.content || "",
        blobData.language,
        knownSymbols,
        selfDefLines
      );
      renderedHighlightCache.set(blobData.blob_id, lines);
      return lines;
    }

    function applyFocusRows(sLine, eLine) {
      for (const row of focusedRowEls) {
        row.classList.remove("is-focused", "is-focus-first", "is-focus-last");
      }
      focusedRowEls = [];
      els.table
        .querySelectorAll(".ph-cv-chunk.is-focus-chunk")
        .forEach((ch) => ch.classList.remove("is-focus-chunk"));

      if (sLine <= 0) return;
      els.table.querySelectorAll(".ph-cv-chunk").forEach((ch) => {
        const cs = Number(ch.getAttribute("data-chunk-start"));
        const ce = Number(ch.getAttribute("data-chunk-end"));
        if (ce >= Math.max(1, sLine - 60) && cs <= eLine + 60) {
          ch.classList.add("is-focus-chunk");
        }
      });
      const hi = Math.min(activeLineEls.length - 1, eLine);
      for (let ln = Math.max(1, sLine); ln <= hi; ln++) {
        const row = activeLineEls[ln];
        if (row) {
          row.classList.add("is-focused");
          if (ln === sLine) row.classList.add("is-focus-first");
          if (ln === eLine) row.classList.add("is-focus-last");
          focusedRowEls.push(row);
        }
      }
    }

    function renderCodeDom(
      blobData,
      sLine,
      eLine,
      reuseDom,
      scrollIntoView = true
    ) {
      const lines = getHighlightedLines(blobData);
      const total = lines.length;

      if (!reuseDom || els.table.dataset.blobId !== blobData.blob_id) {
        const chunksHtml = [];
        for (let start = 0; start < total; start += CHUNK_LINES) {
          const end = Math.min(total, start + CHUNK_LINES);
          const chunkStartLn = start + 1;
          const chunkEndLn = end;
          const nearFocus =
            sLine > 0 &&
            chunkEndLn >= Math.max(1, sLine - 60) &&
            chunkStartLn <= eLine + 60;

          let rows = "";
          for (let i = start; i < end; i++) {
            const ln = i + 1;
            const info = lines[i];
            let cls = "cv-line";
            if (info.banner) cls += " is-banner";
            rows += `<div class="${cls}" data-ln="${ln}"><span class="cv-ln" data-ln-click="${ln}">${ln}</span><span class="cv-src">${
              info.html || ""
            }</span></div>`;
          }
          chunksHtml.push(
            `<div class="ph-cv-chunk${
              nearFocus ? " is-focus-chunk" : ""
            }" data-chunk-start="${chunkStartLn}" data-chunk-end="${chunkEndLn}">${rows}</div>`
          );
        }
        els.table.innerHTML = chunksHtml.join("");
        els.table.dataset.blobId = blobData.blob_id;
        activeLineEls = new Array(total + 1);
        focusedRowEls = [];
        els.table.querySelectorAll(".cv-line").forEach((row, idx) => {
          activeLineEls[idx + 1] = row;
        });
      }
      applyFocusRows(sLine, eLine);

      if (!scrollIntoView) return;

      // Scroll focused range smoothly into upper-quarter sweet spot inside pane only
      requestAnimationFrame(() => {
        if (sLine > 0) {
          const targetRow = activeLineEls[sLine];
          if (targetRow) {
            scrollContainerToEl(targetRow, 0.16);
            els.scroll.scrollLeft = 0;
          }
        } else if (!reuseDom) {
          els.scroll.scrollTop = 0;
          els.scroll.scrollLeft = 0;
        }
      });
    }

    // Click inside code canvas: line number selection OR intra-code symbol jump
    els.table.addEventListener("click", (ev) => {
      const lnEl = ev.target.closest
        ? ev.target.closest("[data-ln-click]")
        : null;
      if (lnEl) {
        const clickedLn = Number(lnEl.getAttribute("data-ln-click")) || 1;
        let nextStart = clickedLn;
        let nextEnd = clickedLn;
        if (ev.shiftKey && state.lastClickedLine > 0) {
          nextStart = Math.min(state.lastClickedLine, clickedLn);
          nextEnd = Math.max(state.lastClickedLine, clickedLn);
        } else {
          state.lastClickedLine = clickedLn;
        }
        state.activeSymbol = "";
        openTarget(
          {
            blobId: state.activeBlobId,
            path: state.activePath,
            startLine: nextStart,
            endLine: nextEnd,
            symbol: "",
          },
          {
            pushHistory: false,
            scrollIntoView: false,
            preserveShiftAnchor: true,
          }
        );
        return;
      }

      const symEl = ev.target.closest
        ? ev.target.closest("[data-cv-jump-sym]")
        : null;
      if (symEl && manifest) {
        const sym = symEl.getAttribute("data-cv-jump-sym");
        const revBucket =
          (state.activeRev &&
            manifest.symbols_by_rev &&
            manifest.symbols_by_rev[state.activeRev]) ||
          null;
        const rec =
          (revBucket && revBucket[sym]) ||
          (manifest.symbols && manifest.symbols[sym]);
        if (rec && rec.blob) {
          openTarget(
            {
              blobId: rec.blob,
              path: rec.path,
              rev: rec.rev || "",
              startLine: rec.line,
              endLine: rec.end,
              symbol: sym,
            },
            { pushHistory: true }
          );
        }
      }
    });

    // Clear Focus & Copy Snippet
    els.clearFocusBtn.addEventListener("click", () => {
      if (!state.activeBlobId) return;
      state.focusStart = 0;
      state.focusEnd = 0;
      state.activeSymbol = "";
      const blobData = blobCache.get(state.activeBlobId);
      if (!blobData) return;
      els.linesPill.hidden = true;
      els.ghOpen.href = blobData.github_url;
      renderSymbolCard(blobData, null, 0, 0);
      applyFocusRows(0, 0);
      syncUrlState();
    });

    els.copySnippetBtn.addEventListener("click", async () => {
      const blobData = blobCache.get(state.activeBlobId);
      if (!blobData || state.focusStart <= 0) return;
      const rawLines = blobData.content.replace(/\r\n/g, "\n").split("\n");
      const snippet = rawLines
        .slice(state.focusStart - 1, Math.max(state.focusStart, state.focusEnd))
        .join("\n");
      try {
        await navigator.clipboard.writeText(snippet);
        els.copySnippetBtn.textContent = "Copied!";
        setTimeout(() => {
          els.copySnippetBtn.textContent = "Copy Snippet";
        }, 1400);
      } catch (_err) {
        els.copySnippetBtn.textContent = "Copy failed";
      }
    });

    // Toolbar actions: Back, Forward, Wrap, Landscape Wide, Share, Close
    els.backBtn.addEventListener("click", () => {
      if (state.historyIdx <= 0) return;
      state.historyIdx -= 1;
      updateHistoryButtons();
      openTarget(state.history[state.historyIdx], { pushHistory: false });
    });

    els.fwdBtn.addEventListener("click", () => {
      if (state.historyIdx >= state.history.length - 1) return;
      state.historyIdx += 1;
      updateHistoryButtons();
      openTarget(state.history[state.historyIdx], { pushHistory: false });
    });

    els.wrapToggle.addEventListener("click", () => {
      state.wrap = !state.wrap;
      els.wrapToggle.setAttribute("aria-pressed", String(state.wrap));
      els.scroll.classList.toggle("is-wrapped", state.wrap);
    });

    els.wideToggle.addEventListener("click", () => {
      state.landscapeWide = !state.landscapeWide;
      els.wideToggle.setAttribute("aria-pressed", String(state.landscapeWide));
      els.wideToggle.textContent = state.landscapeWide ? "◫ Split" : "⇔ Wide";
      document.body.classList.toggle(
        "ph-cv-landscape-wide",
        state.landscapeWide
      );
    });

    els.copyLinkBtn.addEventListener("click", async () => {
      syncUrlState();
      try {
        await navigator.clipboard.writeText(window.location.href);
        els.copyLinkBtn.textContent = "Copied!";
        setTimeout(() => {
          els.copyLinkBtn.textContent = "Share";
        }, 1400);
      } catch (_err) {
        els.copyLinkBtn.textContent = "URL Updated";
      }
    });

    els.closeBtn.addEventListener("click", () => {
      state.wasOpenBeforePortrait = false;
      setViewerOpen(false, null);
    });

    // Drawers: Files, Symbols, Article Contents (TOC)
    function closeDrawer() {
      state.drawerMode = "";
      els.drawer.hidden = true;
      [els.tocBtn, els.filesBtn, els.symbolsBtn].forEach((b) => {
        if (b) b.setAttribute("aria-expanded", "false");
      });
    }

    function toggleDrawer(mode) {
      if (state.drawerMode === mode) {
        closeDrawer();
        return;
      }
      state.drawerMode = mode;
      els.drawer.hidden = false;
      els.drawerInput.value = "";
      els.drawerInput.placeholder =
        mode === "files"
          ? "Filter referenced files…"
          : mode === "symbols"
            ? "Filter symbols in open file…"
            : "Filter article sections…";
      [
        ["toc", els.tocBtn],
        ["files", els.filesBtn],
        ["symbols", els.symbolsBtn],
      ].forEach(([m, btn]) => {
        if (btn) btn.setAttribute("aria-expanded", String(m === mode));
      });
      renderDrawerList();
      requestAnimationFrame(() => els.drawerInput.focus());
    }

    function renderDrawerList() {
      const q = els.drawerInput.value.trim().toLowerCase();
      if (state.drawerMode === "files") {
        loadManifest().then((mf) => {
          if (state.drawerMode !== "files") return;
          const liveQ = els.drawerInput.value.trim().toLowerCase();
          const metaByBlob = new Map();
          for (const f of (mf && mf.files) || []) metaByBlob.set(f.blob_id, f);
          const items = pageFiles.filter(
            (pf) => !liveQ || pf.path.toLowerCase().includes(liveQ)
          );
          els.drawerList.innerHTML = items
            .map((pf) => {
              const meta = metaByBlob.get(pf.blob_id);
              const cur = pf.blob_id === state.activeBlobId;
              return `
                <button type="button" class="ph-cv-drawer-item${
                  cur ? " is-current" : ""
                }" data-cv-pick-file="${escapeHtml(pf.blob_id)}">
                  <span class="ph-cv-drawer-item-main">${escapeHtml(
                    pf.path
                  )}</span>
                  <span class="ph-cv-drawer-meta">${escapeHtml(
                    meta
                      ? `${meta.line_count.toLocaleString()}L · ${meta.lang_label}`
                      : `${pf.count} refs`
                  )}</span>
                </button>
              `;
            })
            .join("");
        });
        return;
      }

      if (state.drawerMode === "symbols") {
        const blobData = blobCache.get(state.activeBlobId);
        const outline = (blobData && blobData.outline) || [];
        const items = outline.filter(
          (it) =>
            !q ||
            it.name.toLowerCase().includes(q) ||
            it.kind.toLowerCase().includes(q)
        );
        els.drawerList.innerHTML = items
          .map((it) => {
            const cur =
              state.focusStart === it.line || state.activeSymbol === it.name;
            return `
              <button type="button" class="ph-cv-drawer-item${
                cur ? " is-current" : ""
              }" data-cv-pick-sym="${escapeHtml(
                it.name
              )}" data-cv-sym-l1="${it.line}" data-cv-sym-l2="${it.end_line}">
                <span class="ph-cv-drawer-item-main"><span class="ph-cv-drawer-kind">${escapeHtml(
                  it.kind
                )}</span>${escapeHtml(it.name)}</span>
                <span class="ph-cv-drawer-meta">L${it.line}–${it.end_line}</span>
              </button>
            `;
          })
          .join("");
        return;
      }

      if (state.drawerMode === "toc") {
        const headings = Array.from(
          mainEl.querySelectorAll("section.level2 > h2, section.level3 > h3, h2[id], h3[id]")
        );
        const seenIds = new Set();
        const items = [];
        for (const h of headings) {
          const id =
            h.id || (h.parentElement && h.parentElement.id) || "";
          if (!id || seenIds.has(id)) continue;
          seenIds.add(id);
          const label = h.textContent.trim();
          if (q && !label.toLowerCase().includes(q)) continue;
          items.push({ id, label, level: h.tagName === "H3" ? 3 : 2 });
        }
        els.drawerList.innerHTML = items
          .map(
            (it) => `
              <button type="button" class="ph-cv-drawer-item" data-cv-pick-sec="${escapeHtml(
                it.id
              )}" style="${it.level === 3 ? "padding-left:1.35rem;" : ""}">
                <span class="ph-cv-drawer-item-main">${escapeHtml(
                  it.label
                )}</span>
                <span class="ph-cv-drawer-meta">§</span>
              </button>
            `
          )
          .join("");
      }
    }

    [els.tocBtn, els.filesBtn, els.symbolsBtn].forEach((btn) => {
      if (!btn) return;
      btn.addEventListener("click", () => {
        toggleDrawer(btn.getAttribute("data-cv-drawer-btn"));
      });
    });
    els.drawerClose.addEventListener("click", closeDrawer);
    els.drawerInput.addEventListener("input", renderDrawerList);

    els.drawerList.addEventListener("click", (ev) => {
      const fileBtn = ev.target.closest
        ? ev.target.closest("[data-cv-pick-file]")
        : null;
      if (fileBtn) {
        const bid = fileBtn.getAttribute("data-cv-pick-file");
        closeDrawer();
        openTarget(
          { blobId: bid, startLine: 0, endLine: 0, symbol: "" },
          { pushHistory: true }
        );
        return;
      }

      const symBtn = ev.target.closest
        ? ev.target.closest("[data-cv-pick-sym]")
        : null;
      if (symBtn) {
        const sName = symBtn.getAttribute("data-cv-pick-sym") || "";
        const l1 = Number(symBtn.getAttribute("data-cv-sym-l1")) || 0;
        const l2 = Number(symBtn.getAttribute("data-cv-sym-l2")) || l1;
        closeDrawer();
        openTarget(
          {
            blobId: state.activeBlobId,
            path: state.activePath,
            startLine: l1,
            endLine: l2,
            symbol: sName,
          },
          { pushHistory: true }
        );
        return;
      }

      const secBtn = ev.target.closest
        ? ev.target.closest("[data-cv-pick-sec]")
        : null;
      if (secBtn) {
        const secId = secBtn.getAttribute("data-cv-pick-sec");
        const secEl = secId ? document.getElementById(secId) : null;
        closeDrawer();
        if (secEl) {
          secEl.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      }
    });

    // In-file Find Bar
    function clearFindMarks() {
      els.table.querySelectorAll("mark.cv-find-hit").forEach((mk) => {
        const parent = mk.parentNode;
        parent.replaceChild(document.createTextNode(mk.textContent), mk);
        parent.normalize();
      });
      state.findMatches = [];
      state.findIndex = 0;
      els.findCount.textContent = "0 / 0";
    }

    function runInFileFind(query, scrollToActive = true) {
      clearFindMarks();
      state.findQuery = query;
      if (!query || query.length < 2 || !state.activeBlobId) return;

      const blobData = blobCache.get(state.activeBlobId);
      if (!blobData) return;
      const qLow = query.toLowerCase();
      const rawLines = blobData.content.replace(/\r\n/g, "\n").split("\n");

      const hits = [];
      for (let i = 0; i < rawLines.length && hits.length < 300; i++) {
        const lineLow = rawLines[i].toLowerCase();
        let searchFrom = 0;
        const ranges = [];
        while (searchFrom <= lineLow.length - qLow.length) {
          const foundAt = lineLow.indexOf(qLow, searchFrom);
          if (foundAt === -1) break;
          ranges.push([foundAt, foundAt + query.length]);
          searchFrom = foundAt + Math.max(1, query.length);
          if (hits.length + ranges.length >= 300) break;
        }
        if (!ranges.length) continue;

        const ln = i + 1;
        const rowEl = activeLineEls[ln];
        const srcEl = rowEl ? rowEl.querySelector(".cv-src") : null;
        if (!srcEl) continue;

        const walker = document.createTreeWalker(srcEl, NodeFilter.SHOW_TEXT);
        const segs = [];
        let cursor = 0;
        while (walker.nextNode()) {
          const node = walker.currentNode;
          const len = node.nodeValue.length;
          if (len > 0) {
            segs.push({ node, start: cursor, end: cursor + len });
            cursor += len;
          }
        }

        const hitGroups = ranges.map(() => []);
        // Process text nodes in reverse so splitting never shifts earlier nodes
        for (let sIdx = segs.length - 1; sIdx >= 0; sIdx--) {
          const seg = segs[sIdx];
          const overlaps = [];
          for (let rIdx = 0; rIdx < ranges.length; rIdx++) {
            const [rs, re] = ranges[rIdx];
            if (re > seg.start && rs < seg.end) {
              overlaps.push([
                Math.max(0, rs - seg.start),
                Math.min(seg.end - seg.start, re - seg.start),
                rIdx,
              ]);
            }
          }
          if (!overlaps.length) continue;
          const val = seg.node.nodeValue;
          const frag = document.createDocumentFragment();
          let pos = 0;
          for (const [os, oe, rIdx] of overlaps) {
            if (os > pos) {
              frag.appendChild(document.createTextNode(val.slice(pos, os)));
            }
            const mark = document.createElement("mark");
            mark.className = "cv-find-hit";
            mark.textContent = val.slice(os, oe);
            frag.appendChild(mark);
            hitGroups[rIdx].unshift(mark);
            pos = oe;
          }
          if (pos < val.length) {
            frag.appendChild(document.createTextNode(val.slice(pos)));
          }
          seg.node.parentNode.replaceChild(frag, seg.node);
        }
        for (const group of hitGroups) {
          if (group.length) hits.push(group);
        }
      }
      if (!hits.length) return;
      state.findMatches = hits;
      state.findIndex = 0;
      stepFindMatch(0, scrollToActive);
    }

    function stepFindMatch(delta, doScroll = true) {
      const hits = state.findMatches;
      if (!hits.length) {
        els.findCount.textContent = "0 / 0";
        return;
      }
      for (const mk of hits[state.findIndex] || []) {
        mk.classList.remove("is-current-hit");
      }
      state.findIndex = (state.findIndex + delta + hits.length) % hits.length;
      const activeGroup = hits[state.findIndex];
      for (const mk of activeGroup) {
        mk.classList.add("is-current-hit");
      }
      els.findCount.textContent = `${state.findIndex + 1} / ${hits.length}`;
      if (doScroll && activeGroup[0]) {
        const ch = activeGroup[0].closest(".ph-cv-chunk");
        if (ch) ch.classList.add("is-focus-chunk");
        scrollContainerToEl(activeGroup[0], 0.42);
      }
    }

    function setFindOpen(nextOpen) {
      const open = Boolean(nextOpen);
      state.findOpen = open;
      els.findToggle.setAttribute("aria-pressed", String(open));
      els.findbar.hidden = !open;
      if (open) {
        const retained = els.findInput.value.trim();
        if (retained) {
          runInFileFind(retained, false);
        }
        requestAnimationFrame(() => {
          els.findInput.focus();
          els.findInput.select();
        });
      } else {
        clearFindMarks();
      }
    }

    els.findToggle.addEventListener("click", () => {
      setFindOpen(!state.findOpen);
    });

    els.findInput.addEventListener("input", () => {
      runInFileFind(els.findInput.value.trim(), true);
    });
    els.findInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        stepFindMatch(ev.shiftKey ? -1 : 1, true);
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        setFindOpen(false);
      }
    });
    els.findPrev.addEventListener("click", () => stepFindMatch(-1, true));
    els.findNext.addEventListener("click", () => stepFindMatch(1, true));
    els.findClose.addEventListener("click", () => {
      setFindOpen(false);
    });

    // Draggable & Keyboard-Accessible Split Resizer
    resizer.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      ev.preventDefault();
      resizer.setPointerCapture(ev.pointerId);
      document.body.classList.add("ph-cv-resizing");
      const onMove = (ptr) => {
        const bounds = quartoContent.getBoundingClientRect();
        if (bounds.width <= 0) return;
        const pct = ((bounds.right - ptr.clientX) / bounds.width) * 100;
        setViewerWidth(pct, false);
      };
      const onEnd = () => {
        document.body.classList.remove("ph-cv-resizing");
        syncUrlState();
        resizer.removeEventListener("pointermove", onMove);
        resizer.removeEventListener("pointerup", onEnd);
        resizer.removeEventListener("pointercancel", onEnd);
      };
      resizer.addEventListener("pointermove", onMove);
      resizer.addEventListener("pointerup", onEnd);
      resizer.addEventListener("pointercancel", onEnd);
    });

    resizer.addEventListener("keydown", (ev) => {
      if (!["ArrowLeft", "ArrowRight", "Home"].includes(ev.key)) return;
      ev.preventDefault();
      if (ev.key === "Home") setViewerWidth(46);
      else setViewerWidth(state.widthPct + (ev.key === "ArrowLeft" ? 2 : -2));
    });

    // Extract target descriptor from an annotated `<a data-ph-code-blob="...">`
    function parseLinkTarget(a) {
      const blobId = a.getAttribute("data-ph-code-blob") || "";
      const path = a.getAttribute("data-ph-code-path") || "";
      const linesRaw = a.getAttribute("data-ph-code-lines") || "";
      const symbol = a.getAttribute("data-ph-code-symbol") || "";
      let startLine = 0;
      let endLine = 0;
      if (linesRaw) {
        const parts = linesRaw.split("-");
        startLine = Number(parts[0]) || 0;
        endLine = Number(parts[1] || parts[0]) || startLine;
      }
      return {
        blobId,
        path,
        startLine,
        endLine,
        symbol,
        ghHref: a.href,
      };
    }

    function triggerReferenceElement(a) {
      const target = parseLinkTarget(a);
      setActiveProseLink(a);
      openTarget(target, { pushHistory: true, anchorEl: a });
    }

    // Hover/focus prefetch on annotated links inside `<main>`
    mainEl.addEventListener(
      "pointerenter",
      (ev) => {
        const a =
          ev.target && ev.target.closest
            ? ev.target.closest("a[data-ph-code-blob]")
            : null;
        if (a && !isPortraitMobile()) {
          loadBlob(a.getAttribute("data-ph-code-blob")).catch(() => {});
        }
      },
      true
    );

    // Primary click handler on annotated code references inside `<main>`
    mainEl.addEventListener("click", (ev) => {
      if (
        ev.defaultPrevented ||
        ev.button !== 0 ||
        ev.ctrlKey ||
        ev.metaKey ||
        ev.shiftKey ||
        ev.altKey
      ) {
        return;
      }
      const bypass =
        ev.target && ev.target.closest
          ? ev.target.closest("[data-ph-cv-bypass]")
          : null;
      if (bypass) return;

      const a =
        ev.target && ev.target.closest
          ? ev.target.closest("a[data-ph-code-blob]")
          : null;
      if (!a) return;
      ev.preventDefault();
      triggerReferenceElement(a);
    });

    // Global keyboard shortcuts when viewer is open
    document.addEventListener("keydown", (ev) => {
      if (!state.open) return;
      // Do not hijack Esc if image lightbox modal is open
      const lbOpen = document.documentElement.classList.contains(
        "ph-lightbox-open"
      );
      if (lbOpen) return;

      if (
        ev.key === "/" &&
        !ev.ctrlKey &&
        !ev.metaKey &&
        !ev.altKey &&
        state.activeBlobId &&
        !els.scroll.hidden &&
        pane.contains(document.activeElement)
      ) {
        const tag = (document.activeElement && document.activeElement.tagName) || "";
        const editable =
          tag === "INPUT" ||
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          Boolean(document.activeElement && document.activeElement.isContentEditable);
        if (!editable) {
          ev.preventDefault();
          if (!state.findOpen) {
            setFindOpen(true);
          } else {
            requestAnimationFrame(() => {
              els.findInput.focus();
              els.findInput.select();
            });
          }
          return;
        }
      }

      if (ev.key === "Escape") {
        if (!els.drawer.hidden) {
          ev.preventDefault();
          closeDrawer();
          return;
        }
        if (state.findOpen) {
          ev.preventDefault();
          setFindOpen(false);
          return;
        }
        if (pane.contains(document.activeElement)) {
          ev.preventDefault();
          setViewerOpen(false, null);
        }
      }
    });

    // Handle device orientation / resize transitions (Portrait <-> Landscape!)
    window.addEventListener("resize", () => {
      syncTopNavHeight();
      const portrait = isPortraitMobile();
      if (portrait && state.open) {
        state.wasOpenBeforePortrait = true;
        state.resumeTargetAfterPortrait =
          state.inflightTarget ||
          (state.activeBlobId
            ? {
                blobId: state.activeBlobId,
                path: state.activePath,
                rev: state.activeRev,
                startLine: state.focusStart,
                endLine: state.focusEnd,
                symbol: state.activeSymbol,
              }
            : null);
        state.inflightTarget = null;
        state.openReqSeq += 1;
        state.open = false;
        document.body.classList.remove("ph-cv-open");
        closeDrawer();
        setActiveProseLink(null);
        syncUrlState();
      } else if (!portrait) {
        toast.hidden = true;
        if (state.pendingPortraitTarget) {
          const pending = state.pendingPortraitTarget;
          state.pendingPortraitTarget = null;
          openTarget(pending, { pushHistory: true });
        } else if (state.wasOpenBeforePortrait) {
          state.wasOpenBeforePortrait = false;
          const resume = state.resumeTargetAfterPortrait;
          state.resumeTargetAfterPortrait = null;
          if (resume) {
            openTarget(resume, { pushHistory: false });
          } else if (state.activeBlobId) {
            setViewerOpen(true, null);
          }
        }
      }
      syncFabVisibility();
    });

    // Restore initial URL state (`?code=...&rev=...&lines=...&symbol=...&cvWidth=...`)
    const initParams = new URLSearchParams(window.location.search);
    const initW = Number(initParams.get("cvWidth"));
    if (initW && Number.isFinite(initW)) {
      setViewerWidth(initW, false);
    }
    const initBlob = initParams.get("blob") || "";
    const initCode = initParams.get("code") || "";
    const initRev = initParams.get("rev") || "";
    const initSym = initParams.get("symbol") || "";
    const initLines = initParams.get("lines") || "";
    if (initBlob || initCode || initSym) {
      let l1 = 0;
      let l2 = 0;
      if (initLines) {
        const lp = initLines.split("-");
        l1 = Number(lp[0]) || 0;
        l2 = Number(lp[1] || lp[0]) || l1;
      }
      const bootSeq = state.openReqSeq;
      const rawInitTarget = {
        blobId: initBlob,
        path: initCode,
        rev: initRev,
        startLine: l1,
        endLine: l2,
        symbol: initSym,
      };
      const deliverInitialTarget = (target) => {
        if (isPortraitMobile()) {
          showPortraitToast(target);
        } else {
          openTarget(target, { pushHistory: true });
        }
      };
      const resolveViaManifest = () => {
        loadManifest().then((mf) => {
          if (bootSeq !== state.openReqSeq) return;
          if (!mf) {
            if (isPortraitMobile()) showPortraitToast(rawInitTarget);
            return;
          }
          const files = mf.files || [];
          if (initBlob) {
            const byBlob = files.find((it) => it.blob_id === initBlob);
            if (byBlob) {
              deliverInitialTarget({
                blobId: byBlob.blob_id,
                path: byBlob.path,
                rev: byBlob.rev,
                startLine: l1,
                endLine: l2,
                symbol: initSym,
              });
              return;
            }
          }
          const symMap =
            (initRev &&
              mf.symbols_by_rev &&
              mf.symbols_by_rev[initRev]) ||
            mf.symbols;
          const symEntry = initSym && symMap ? symMap[initSym] : null;
          if (initCode) {
            const targetRev = initRev || mf.head_rev || "";
            const f =
              (targetRev &&
                files.find(
                  (it) => it.path === initCode && it.rev === targetRev
                )) ||
              files.find((it) => it.path === initCode);
            if (f) {
              const staleSymRange = Boolean(
                symEntry &&
                  symEntry.path === f.path &&
                  symEntry.is_def !== false &&
                  !symEntry.is_stub &&
                  l1 > 0 &&
                  (l2 < symEntry.line || l1 > symEntry.end)
              );
              deliverInitialTarget({
                blobId: f.blob_id,
                path: f.path,
                rev: f.rev,
                startLine: staleSymRange ? symEntry.line : l1,
                endLine: staleSymRange ? symEntry.end : l2,
                symbol: initSym,
              });
              return;
            }
          }
          if (symEntry) {
            const samePath = !initCode || symEntry.path === initCode;
            deliverInitialTarget({
              blobId: symEntry.blob,
              path: symEntry.path,
              rev: symEntry.rev || initRev,
              startLine: (samePath && l1) || symEntry.line,
              endLine: (samePath && l2) || symEntry.end,
              symbol: initSym,
            });
            return;
          }
          if (isPortraitMobile()) {
            showPortraitToast(rawInitTarget);
          }
        });
      };
      resolveViaManifest();
    }

    syncFabVisibility();

    globalThis.PerfectHashCodeViewer = {
      getState: () => ({ ...state }),
      openTarget,
      openDirectoryView,
      close: () => setViewerOpen(false, null),
      setViewerWidth,
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initCodeViewer, { once: true });
  } else {
    initCodeViewer();
  }
})();
