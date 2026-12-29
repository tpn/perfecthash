// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { runInNewContext } from "node:vm";
import test from "node:test";
import { build } from "../build-bundle.mjs";
import shared from "../../../docs/guide/assets/ph-demo-submit-config.js";
import { coreModule, datasets, tables } from "./fixtures.mjs";
import { local } from "./local.mjs";

const api = "https://worker.example/api/v1/";
const origin = "https://perfecthash.trent.me";
const demo = origin + "/demo/";
const primary = "hologram-31016";
const client = shared.createOracle(coreModule, datasets);
const hash = data => createHash("sha256").update(JSON.stringify(data)).digest("hex");

test("only the production demo and explicit loopback tests enable submission", () => {
  const config = new URL("../../../docs/guide/assets/ph-demo-submit-config.js", import.meta.url);
  const source = readFileSync(config, "utf8");
  function load(url) {
    const window = {};
    runInNewContext(source, { window, location: new URL(url), URLSearchParams });
    return window.PERFECTHASH_DEMO_SUBMIT_CONFIG;
  }
  const local = "http://127.0.0.1:8787";
  const override = "?submitApi=" + local;
  const live = load(demo);
  assert.equal(live.enabled, true);
  assert.match(live.workerOrigin, /^https:\/\//);
  assert.ok(live.turnstileSiteKey);
  const queried = load(demo + override);
  assert.equal(queried.enabled, true);
  assert.equal(queried.workerOrigin, live.workerOrigin);
  assert.equal(queried.turnstileSiteKey, live.turnstileSiteKey);
  assert.equal(load("https://example.com/" + override).enabled, false);
  for (const host of ["localhost", "127.0.0.1"]) {
    const preview = "http://" + host + ":8000/demo/";
    assert.equal(load(preview).enabled, false);
    assert.equal(load(preview + override).enabled, true);
    assert.equal(load(preview + override).workerOrigin, local);
  }
});

test("multipart bundle boots with its binary parts and no Node or npm imports", async t => {
  const out = mkdtempSync(join(tmpdir(), "demo-submit-"));
  t.after(() => rmSync(out, { recursive: true }));
  build(out);
  assert.deepEqual(readdirSync(out).sort(), ["hologram-31016.keys", "index.mjs", "metadata.json",
    "mshtml-37209.keys", "perfecthash-core.wasm", "wrangler.toml.example"]);
  const read = file => readFileSync(join(out, file));
  assert.equal(JSON.parse(read("metadata.json")).main_module, "index.mjs");
  for (const [id, keys] of Object.entries(datasets)) {
    assert.deepEqual(read(id + ".keys"), Buffer.from(keys));
  }
  const code = String(read("index.mjs"));
  assert.doesNotMatch(code, /node:|process\.|require\(|eval\(|new Function/);
  // Node does not implement Workers' .keys or precompiled WASM imports.
  const shim = code.replace(/^import (\w+) from "\.\/([^"]+)";$/gm, (_, name, file) => {
    const value = 'Uint8Array.from(atob("' + read(file).toString("base64") + '"), c=>c.charCodeAt(0)).buffer';
    return "const " + name + "=" + (name === "core" ? "new WebAssembly.Module(" + value + ")" : value) + ";";
  });
  const file = join(out, "node.mjs");
  writeFileSync(file, shim);
  const { default: worker } = await import(pathToFileURL(file));
  const response = await worker.fetch(new Request(api + "health"), {});
  assert.deepEqual(await response.json(), { ok: true, service: "perfecthash-demo-submit", version: "1.0.0" });
});

async function setup(t) {
  let time = Date.parse("2026-12-29T18:30:00Z");
  const h = await local(t, () => time);
  const { worker, env, user } = h;
  const call = (path, init) => worker.fetch(new Request(api + path, init), env);
  const start = (back = demo, mode = "redirect") =>
    call("auth/github/start?" + new URLSearchParams({ mode, return_to: back }));
  let bearer;
  async function login(mode = "redirect") {
    const r = await start(demo, mode);
    assert.equal(r.status, 302);
    const auth = new URL(r.headers.get("location"));
    assert.equal(auth.searchParams.get("scope"), "");
    const state = auth.searchParams.get("state");
    const cookie = r.headers.get("set-cookie").split(";")[0];
    const finish = (s, c) => call("auth/github/callback?code=test-code&state=" + s, { headers: { cookie: c } });
    const reply = await finish(state, cookie);
    if (reply.status === 302) bearer = new URL(reply.headers.get("location")).hash.split("=")[1];
    return { reply, finish, state, cookie };
  }
  function post(path, body, headers) {
    return call(path, {
      method: "POST",
      headers: { origin, "content-type": "application/json", "cf-connecting-ip": "192.0.2.1",
        authorization: "Bearer " + bearer, ...headers },
      body: JSON.stringify(body),
    });
  }
  const challenge = (id = primary, extra) => post("challenge", {
    datasetId: id, presetId: "standard", turnstileToken: "TESTTOKEN", ...extra,
  });
  function preview(body) {
    const files = shared.phDemoFiles(body, user, "");
    body.previewDigest = hash(files);
    return files;
  }
  async function report(id = primary, sweep = false) {
    const response = await challenge(id);
    assert.equal(response.status, 200);
    const c = await response.json();
    assert.match(c.nonce, /^[a-f0-9]{32}$/);
    assert.equal(c.expiresAtMs - c.issuedAtMs, 180000);
    assert.equal(new Set(c.probeIndices).size, 16);
    const group = tables[id];
    const chmTable = group[4];
    const names = ["MultiplyShiftR", "MultiplyShiftRX", "Mulshrolate2RX",
      "Mulshrolate4RX", "XorShiftMultiplyRX", "MultiplyXorShiftMultiplyRX"];
    const results = [];
    function add(graph, hash, size, tier, bits = 32) {
      for (const kind of ["throughput", "latency"]) {
        results.push([graph, bits, hash, size, kind, tier, 1, tier === "Baseline_JS_Map" ? "JS" : "wasm32",
          7, 65536, 5, 4, 6, 3, 0.2].map(String));
      }
    }
    for (const table of sweep ? group : [chmTable]) {
      add("FastRange", names[table.hashFunctionId - 1], table.bank1Elements + table.bank2Elements,
        "RawDog_WASM_Scalar", 16);
    }
    const n = datasets[id].byteLength / 4;
    add("JSMap", "EngineHash", n, "Baseline_JS_Map");
    add("LinearProbe50", "Fibonacci", n === 31016 ? 65536 : 131072, "Baseline_WASM_FlatHash");
    add("SortedArray", "LowerBound", n, "Baseline_WASM_BinarySearch");
    add("CompactPilot", "SplitMix64Pilot", n === 31016 ? 8616 : 10336, "CompactPilot_WASM");
    const body = {
      dataset: { id }, configuration: { presetId: "standard", layoutId: "fastrange" },
      chmTable: structuredClone(chmTable), perfecthashCommit: shared.demoWasmCommit,
      ...(sweep ? { sweepTables: structuredClone(group) } : {}),
      submittedUtc: new Date(time).toISOString().replace(/\.\d+Z/, "Z"),
      device: {
        display: "Apple iPhone 16 Pro", category: "mobile", os: "iOS", browserEngine: "Safari (WebKit)",
        hardwareConcurrency: 6, simd128: true, crossOriginIsolated: false, screenLogical: "393x852",
        devicePixelRatio: 3, webglRendererHint: "Apple GPU", uaPlatformHint: "iOS", uaModelHint: null,
      },
      results, benchmarkStartedAfterChallenge: false, challengeToken: c.challengeToken,
      ...client(id, chmTable, c),
    };
    preview(body);
    time += 250;
    return body;
  }
  return { ...h, call, post, start, login, challenge, report, preview, advance: ms => { time += ms; },
    submit: body => post("submit", body) };
}

test("only exact CORS origins can POST and chunked bodies are bounded before parsing", async t => {
  const s = await setup(t);
  for (const bad of ["null", "", origin + ".example", "http://localhost:8080"]) {
    assert.equal((await s.post("submit", {}, { origin: bad })).status, 403);
  }
  s.env.ALLOW_LOCAL_DEV = "1";
  for (const host of [origin, "http://localhost:8080", "http://127.0.0.1:4321"]) {
    const preflight = await s.call("submit", { method: "OPTIONS", headers: { origin: host } });
    assert.equal(preflight.status, 204);
    assert.equal(preflight.headers.get("Access-Control-Allow-Origin"), host);
    assert.equal(preflight.headers.get("Access-Control-Allow-Credentials"), "true");
  }
  let cancelled = false;
  const tooLarge = await s.call("submit", {
    method: "POST", duplex: "half",
    headers: { origin, "content-type": "application/json", "content-length": "1" },
    body: new ReadableStream({
      pull(c) { c.enqueue(new Uint8Array(8192)); },
      cancel() { cancelled = true; },
    }),
  });
  assert.equal(tooLarge.status, 413);
  assert.equal(cancelled, true);
  assert.equal((await s.post("submit", "x".repeat(32766))).status, 401);
  assert.equal((await s.post("submit", "x".repeat(32767))).status, 413);
  assert.equal((await s.post("submit", {}, {origin: "http://localhost.bad"})).status, 403);
});

test("OAuth binds the state, cookie and destination and enforces public identity and age", async t => {
  const s = await setup(t);
  for (const bad of ["//wrong.example", origin + ".example/demo/", origin + "/other",
    "javascript:alert(1)", "https://bad.example/demo/", demo + "#bad"]) {
    assert.equal((await s.start(bad)).status, 400);
  }
  for (const scope of ["repo", undefined]) {
    s.oauth.scope = scope;
    const denied = (await s.login()).reply;
    assert.equal(denied.status, 400);
    assert.doesNotMatch(denied.headers.get("set-cookie"), /ph_submit_sess/);
  }
  s.oauth.scope = "";
  s.user.created_at = "2026-12-15T18:30:01Z";
  const { reply, finish, state, cookie } = await s.login();
  assert.equal(reply.status, 403);
  assert.match(await reply.text(), /account_too_new/);
  assert.equal((await finish(state + "x", cookie)).status, 400);
  assert.equal((await finish(state, cookie + "x")).status, 400);
  s.advance(1000);
  const { reply: success } = await s.login("popup");
  assert.equal(success.status, 200);
  assert.match(success.headers.get("Content-Security-Policy"), /default-src 'none'/);
  const html = await success.text();
  assert.match(html, /ph-demo-auth-complete/);
  assert.ok(html.includes(JSON.stringify(origin)));
  assert.doesNotMatch(html, /oauth-test/);
  const session = success.headers.getSetCookie().find(c => c.startsWith("ph_submit_sess="));
  assert.match(session, /HttpOnly; Secure; SameSite=None; Partitioned; Path=\/; Max-Age=604800/);
  const probe = headers => s.call("session", { headers }).then(r => r.json());
  assert.equal((await probe({cookie: session})).githubUser.id, 12345);
  const authorization = "Bearer " + html.match(/"token":"([^"]+)"/)[1];
  assert.equal((await probe({authorization})).githubUser.login, "octocat");
  assert.equal((await probe({authorization: authorization + "a"})).authenticated, false);
  s.advance(900001);
  assert.equal((await probe({authorization})).authenticated, false);
  assert.equal((await finish(state, cookie)).status, 400);
  s.user.login = "../malformed";
  assert.equal((await s.login()).reply.status, 400);
  assert.equal(s.github.calls.length, 0);
});

test("Turnstile, canonical datasets, presets and rolling IP quotas", async t => {
  const s = await setup(t);
  await s.login();
  for (const id of ["custom", "synthetic", "__proto__"]) assert.equal((await s.challenge(id)).status, 400);
  for (const extra of [{presetId: "quick"}, {unsupported: true}]) {
    assert.equal((await s.challenge(primary, extra)).status, 400);
  }
  s.turnstile.success = "true";
  assert.equal((await s.challenge()).status, 403);
  s.turnstile.success = true;
  s.turnstile.hostname = "bad.example";
  assert.equal((await s.challenge()).status, 403);
  s.turnstile.hostname = new URL(origin).hostname;
  for (let i = 0; i < 10; i++) assert.equal((await s.challenge()).status, 200);
  s.turnstile.success = false;
  assert.equal((await s.challenge()).status, 429);
  s.turnstile.success = true;
  const event = await s.env.DB.prepare("SELECT subject FROM quota_events LIMIT 1").bind().first();
  assert.match(event.subject, /^ip:[a-f0-9]{64}$/);
  s.advance(60001);
  assert.equal((await s.challenge()).status, 200);
});

test("both keysets and all six hashes, exact previews, advisory and atomic parallel replay", async t => {
  const s = await setup(t);
  await s.login();
  for (const [i, id] of Object.keys(datasets).entries()) {
    const body = await s.report(id, !!i);
    if (i) {
      const collision = await s.submit(body);
      assert.equal(collision.status, 409);
      assert.deepEqual(await collision.json(), { error: "run_conflict" });
      // A different engine has a separate run ID under the same device PR.
      Object.assign(body, await s.report(id, true));
      body.device.browserEngine = "Firefox (SpiderMonkey)";
      s.preview(body);
    }
    const attempts = await Promise.all([s.submit(body), s.submit(body), s.submit(body)]);
    assert.deepEqual(attempts.map(r => r.status).sort(), [200, 409, 409]);
    const result = await attempts.find(r => r.status === 200).json();
    assert.equal(result.prUrl, "https://github.com/tpn/perfecthash-benchmarks/pull/42");
    assert.equal(s.github.pulls.length, 1);
    assert.match(s.github.pulls[0].body, /claimed Apple iPhone on non-iOS UA/);
    const preview = s.preview(body);
    for (const text of Object.values(preview)) assert.ok([...s.github.blobs.values()].includes(text));
  }
  const { trees, commits, pulls } = s.github;
  const entries = trees.get(commits.get(pulls[0].head.sha).tree);
  assert.equal(entries.length, 6);
  assert.deepEqual(entries.filter(e => e.path.endsWith("/submission.json")).map(e =>
    JSON.parse(s.github.blobs.get(e.sha)).dataset_id).sort(), Object.keys(datasets).sort());
});

test("closed schema, PII, quartiles, speed and dependent L1d traps reject before publication", async t => {
  const s = await setup(t);
  await s.login();
  const valid = await s.report();
  for (const mutate of [
    b => { b.dataset.id = "custom"; }, b => { b.configuration.presetId = "quick"; },
    b => { b.perfecthashCommit = "a".repeat(40); }, b => { b.filename = "extra"; }, b => { b.device.ip = "private"; },
    b => { b.device.display = ["name", "example.org"].join("@"); },
    b => { b.device.display = "test10.1.2.3cpu"; },
    b => { b.device.display = "ghp_" + "a".repeat(36); },
    b => { b.device.display = "C:\\Users\\test"; }, b => { b.device.display = "Test 10.1.2.3"; },
    b => { b.device.display = "Invalid\nmodel"; }, b => { b.device.display = "../escape"; },
    b => { b.results[4][3] = "1"; },
    b => { b.results[8][3] = "1"; }, b => { b.results[3][8] = "9"; },
    b => { b.device.simd128 = false; b.results[0].splice(5, 2, "AOT_WASM_SIMD128", "4"); },
    b => { b.results[1][10] = "Infinity"; }, b => { b.results[0][8] = "6"; },
    b => { b.results[1][11] = "6"; }, b => { b.results[0][12] = "4"; },
    b => { b.results[1][14] = "0.3"; }, b => { b.results[0][2] = "MultiplyShiftR"; },
    b => { b.results[1].splice(10, 5, "0.5", "0.45", "0.6", "0.4", "2"); },
    b => { b.results[7].splice(10, 5, "2", "1.9", "2.1", "1.8", "0.5"); },
    b => { b.results[0].splice(10, 5, "0.1", "0.09", "0.11", "0.08", "10"); },
    b => { b.results[0].splice(10, 5, "50001", "45000", "52000", "42000", "0.00002"); },
  ]) {
    const b = structuredClone(valid);
    mutate(b);
    const rejected = await s.submit(b);
    assert.equal(rejected.status, 400);
    assert.match((await rejected.json()).error, /^(invalid_report|bad_request|invalid_challenge)$/);
  }
  assert.equal(s.github.calls.length, 0);
});

test("Thorough requires nine samples and exports rates consistent with rounded medians", async t => {
  const s = await setup(t);
  await s.login();
  const body = await s.report();
  body.configuration.presetId = "thorough";
  assert.throws(() => s.preview(body), /invalid_report/);
  for (const row of body.results) row[8] = "9";
  body.results[0].splice(10, 5, "0.200001", "0.2", "1", "0.1", "4.999986");
  body.results[1].splice(10, 5, "100", "90", "110", "80", "0.024");
  const lines = s.preview(body)["results.csv"].split("\n");
  assert.match(lines[1], /,4\.999986$/);
  assert.match(lines[2], /,0\.010000$/);
});

test("single-use challenge binds identity, dataset, time, exact files, table, checksum and every probe", async t => {
  const s = await setup(t);
  await s.login();
  const b = await s.report();
  const error = async body => (await (await s.submit(body)).json()).error;
  assert.equal(await error({...b, challengeToken: b.challengeToken + "x"}), "invalid_challenge");
  assert.equal(await error({...b, previewDigest: "0".repeat(64)}), "preview_changed");
  s.user.id++;
  await s.login();
  assert.equal(await error(b), "invalid_challenge");
  s.user.id--;
  await s.login();
  s.advance(-51);
  assert.equal(await error(b), "timing_window");
  s.advance(51);
  assert.equal(await error({...b, benchmarkStartedAfterChallenge: true, totalClaimedTimedWindowMs: 400}), "timing_window");
  s.advance(180001);
  assert.equal(await error(b), "invalid_challenge");
  const bad = await s.report();
  bad.chmTable.seeds.fill(0);
  s.preview(bad);
  assert.equal(await error(bad), "invalid_table");
  const sweep = await s.report(primary, true);
  sweep.sweepTables[1].seeds.fill(0);
  assert.equal(await error(sweep), "invalid_table");
  const checksum = await s.report();
  checksum.queryChecksum++;
  assert.equal(await error(checksum), "invalid_proof");
  for (let i = 0; i < 16; i++) {
    if (i % 6 === 0) s.advance(60001);
    const table = await s.report();
    table.probeSlots[i]++;
    assert.equal(await error(table), "invalid_proof");
    assert.equal(await error(table), "challenge_spent");
  }
  assert.equal(s.github.calls.length, 0);
});

test("submission quota is four per rolling hour and ten per rolling day", async t => {
  const s = await setup(t);
  for (const count of [4, 4, 2]) {
    await s.login();
    for (let i = 0; i < count; i++) assert.equal((await s.submit(await s.report())).status, 200);
    assert.equal((await s.submit(await s.report())).status, 429);
    s.advance(3600001);
  }
  s.advance(86400000);
  await s.login();
  const early = await s.report();
  early.benchmarkStartedAfterChallenge = true;
  early.totalClaimedTimedWindowMs = 300;
  assert.equal((await s.submit(early)).status, 200);
});
