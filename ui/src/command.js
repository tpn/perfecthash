// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// Compare directory spellings without resolving symlinks or changing argv.
export function buildDirectoryKey(dir, windows) {
  const path = windows ? dir.replaceAll("\\", "/") : dir;
  const root = path.match(/^(?:[a-z]:\/|\/\/|\/)/i)?.[0] ?? "";
  const parts = path.slice(root.length).split("/").filter((part) => part && part !== ".");
  const key = root + parts.join("/") || ".";
  return windows ? key.toLowerCase() : key;
}

export function buildLayout(settings, windows) {
  const generator = settings?.generator || (windows ? "Visual Studio 17 2022" : "Ninja");
  return { generator, isMultiConfig: /Multi-Config|Visual Studio/.test(generator) };
}

// The runner passes argv directly to spawn. Quote only the copyable preview.
export function formatCommand(command, args, windows = false, pathCount = 0) {
  const literal = (value) => {
    const escaped = windows
      ? value.replace(/['\u2018-\u201b]/g, (char) => char + char)
      : value.replaceAll("'", "'\\''");
    return "'" + escaped + "'";
  };
  const quote = (value) => {
    if (windows && value.startsWith("-") && value.includes(".")) return literal(value);
    return /^[a-zA-Z0-9_./:=+-]+$/.test(value) ? value : literal(value);
  };
  // A leading NAME=value is an assignment in a POSIX shell.
  const program = !windows && command.includes("=") ? literal(command) : quote(command);
  const prefix = windows && program.startsWith("'") ? "& " : "";
  const words = args.map((arg, index) => {
    // Resolve even a new output directory against PowerShell's current location.
    if (windows && index < pathCount) {
      return "($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath(" +
        literal(arg) + "))";
    }
    return quote(arg);
  });
  return prefix + [program, ...words].join(" ");
}

// Accept quoted arguments and --name="value with spaces". Preserve backslashes
// in Windows paths. No expansion, redirection or shell execution.
export function parseExtraArgs(value) {
  const args = [];
  let word = "";
  let quote = "";
  let started = false;
  for (const char of value) {
    if (!quote && /\s/.test(char)) {
      if (started) args.push(word);
      started = false;
      word = "";
      continue;
    }
    started = true;
    if (char === quote) {
      quote = "";
    } else if (!quote && (char === "'" || char === '"')) {
      quote = char;
    } else {
      word += char;
    }
  }
  if (quote) return null;
  if (started) args.push(word);
  return args;
}

// WITH_RUST is the only optional environment setting on the install scripts.
export function formatPrerequisites(command, args, windows, env) {
  const preview = formatCommand(command, args, windows);
  if (!env?.WITH_RUST) return preview;
  const rust = env.WITH_RUST === "1" ? "1" : "0";
  if (!windows) return "WITH_RUST=" + rust + " " + preview;
  return "$savedRust = $env:WITH_RUST\ntry { $env:WITH_RUST = '" + rust + "'\n" +
    preview + "\n} finally { $env:WITH_RUST = $savedRust }";
}
