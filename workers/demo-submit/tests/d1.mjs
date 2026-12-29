// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Node 20 predates node:sqlite. Use Python's SQLite only in that test runner.
// The deployment bundle contains neither this adapter nor its imports.
async function sqlite(schema) {
  if (process.getBuiltinModule?.("node:sqlite")) {
    const { DatabaseSync } = await import("node:sqlite");
    const db = new DatabaseSync(":memory:");
    db.exec(schema);
    return {
      close: () => db.close(),
      query(sql, args, first) {
        const stmt = db.prepare(sql);
        const values = sql.includes("?1")
          ? [Object.fromEntries(args.map((a, i) => ["?" + (i + 1), a]))]
          : args;
        return first ? stmt.get(...values) ?? null : stmt.run(...values);
      },
    };
  }
  const { execFileSync } = await import("node:child_process");
  const dir = mkdtempSync(join(tmpdir(), "test-d1-"));
  const python = [
    "import json, sqlite3, sys",
    "sql, args, first = json.load(sys.stdin)",
    "with sqlite3.connect(sys.argv[1]) as db:",
    "    db.row_factory = sqlite3.Row",
    "    if args is None: db.executescript(sql)",
    "    else:",
    "        result = db.execute(sql, args)",
    "        row = result.fetchone()",
    "        print(json.dumps((dict(row) if row else None) if first else dict(changes=result.rowcount)))",
  ].join("\n");
  function run(sql, args, first) {
    return execFileSync("python3", ["-c", python, join(dir, "db")], {
      input: JSON.stringify([sql, args, first]), encoding: "utf8",
    });
  }
  run(schema);
  return {
    close: () => rmSync(dir, { recursive: true }),
    query: (...args) => JSON.parse(run(...args)),
  };
}

export async function database(t) {
  const db = await sqlite(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
  t?.after(db.close);
  return {
    close: db.close,
    prepare(sql) {
      return {
        bind(...args) {
          return {
            async first() { return db.query(sql, args, true); },
            async run() { return { meta: db.query(sql, args, false) }; },
          };
        },
      };
    },
  };
}
