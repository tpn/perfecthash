// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// The runner passes argv directly to spawn. Quote only the copyable preview.
export function formatCommand(command, args, windows = false) {
  const quote = (value) => {
    if (/^[a-zA-Z0-9_./:=+-]+$/.test(value)) return value;
    return "'" + value.replaceAll("'", windows ? "''" : "'\\''") + "'";
  };
  const program = quote(command);
  const prefix = windows && program.startsWith("'") ? "& " : "";
  return prefix + [program, ...args.map(quote)].join(" ");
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
