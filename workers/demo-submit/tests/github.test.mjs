// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { test } from "node:test";
import assert from "node:assert/strict";
import { assertSubmitBranch, upsert } from "../github.mjs";
import { database } from "./d1.mjs";
import { mockGitHub } from "./mock-github.mjs";

const files = (fields = {}) => ({
  "submission.json": JSON.stringify({
    github_user_id: 12345, github_user: "OctoCat", platform_slug: "apple-iphone-16-pro",
    device_display: "Apple iPhone 16 Pro", browser_engine: "Safari (WebKit)", os: "iOS",
    dataset_id: "hologram-31016", primary_hash: "MultiplyShiftR",
    preset_id: "standard", layout_id: "classic",
    submitted_utc: "2026-12-29T18:30:00Z", perfecthash_commit: "a".repeat(40),
    ...fields,
  }),
  "wasm_environment.json": JSON.stringify({plausibility_flags: ["Check device model"]}),
  "results.csv": [
    "cpu,os,fixture,n,graph,bits,hash,elements,contract,tier,width,isa,samples,queries,ns_per_key,q1_ns_per_key,q3_ns_per_key,min_ns_per_key,gkeys_per_s",
    "Phone,iOS,hologram-31016,31016,Chm01,16,MultiplyShiftR,65536,throughput,RawDog_WASM_SIMD128,4,wasm-simd128,7,1024,1.25,1.2,1.4,1,0.8",
    "Phone,iOS,hologram-31016,31016,Chm01,16,MultiplyShiftR,65536,latency,RawDog_WASM_Scalar,1,wasm32,7,1024,5,4.9,5.2,4.8,0.2",
    "Phone,iOS,hologram-31016,31016,CompactPilot,32,SplitMix64Pilot,31016,throughput,CompactPilot_WASM,1,wasm32,7,1024,4,3.9,4.2,3.8,0.25",
  ].join("\n"),
});

function sweepFiles() {
  const sweep = files();
  const row = sweep["results.csv"].split("\n")[1];
  for (const hash of ["MultiplyShiftRX", "Mulshrolate2RX", "Mulshrolate4RX",
    "XorShiftMultiplyRX", "MultiplyXorShiftMultiplyRX"]) {
    sweep["results.csv"] += "\n" + row.replace("MultiplyShiftR", hash);
  }
  return sweep;
}

const branch = "wasm-submit/octocat--apple-iphone-16-pro";
const run = "20261229-ios-webkit-aaaaaaaa";
const prefix = "data-wasm/apple-iphone-16-pro/OctoCat/";
const conflict = /submission_conflict/;

async function setup(t, format) {
  const github = await mockGitHub(format);
  github.env.DB = await database(t);
  return {...github, send: fields => upsert(github.env, files(fields), github.request)};
}

test("GitHub App creates only the three reviewed blobs, updates its PR and retains pending runs", async t => {
  const {send, refs, blobs, trees, commits, pulls, calls} = await setup(t);
  const first = await send();
  assert.deepEqual(first, {
    branch, prNumber: 42, prUrl: "https://github.com/tpn/perfecthash-benchmarks/pull/42",
  });
  const tree = () => trees.get(commits.get(refs.get(branch)).tree);
  const data = files();
  assert.deepEqual(tree().map(f => f.path), Object.keys(data).map(name => prefix + run + "/" + name));
  for (const f of tree()) assert.equal(blobs.get(f.sha), data[f.path.split("/").at(-1)]);
  assert.match(pulls[0].body, /RawDog SIMD128 \| 1\.250/);
  assert.match(pulls[0].body, /RawDog Scalar \| — \| 5\.000/);
  assert.match(pulls[0].body, /CompactPilot \| 4\.000/);
  assert.match(pulls[0].body, /Check device model/);
  assert.match(pulls[0].body, /16 probes passed/);
  assert.deepEqual(await send({device_display: "Revised model"}), first);
  assert.equal(tree().length, 3);
  assert.match(pulls[0].body, /Revised model/);
  assert.deepEqual(await send({submitted_utc: "2026-12-30T01:00:00Z"}), first);
  assert.equal(pulls.length, 1);
  assert.equal(tree().length, 6);
  assert.equal(calls.filter(c => c.pathname.endsWith("/pulls/42") && c.method === "PATCH").length, 2);
});

test("pending collisions keep the original tree and only a matching run can replace its files", async t => {
  const {env, request, send, refs, trees, commits, blobs} = await setup(t);
  await send();
  const original = refs.get(branch);
  for (const change of [
    {dataset_id: "mshtml-37209"}, {preset_id: "thorough"}, {primary_hash: "MultiplyShiftRX"},
    {layout_id: "fastrange"}, {browser_engine: "Firefox iOS (WebKit)"},
    {perfecthash_commit: "a".repeat(8) + "b".repeat(32)},
  ]) {
    await assert.rejects(send(change), /run_conflict/);
  }
  const sweep = sweepFiles();
  await assert.rejects(upsert(env, sweep, request), /run_conflict/);
  assert.equal(refs.get(branch), original);
  assert.equal(trees.size, 1);

  const second = {dataset_id: "mshtml-37209", submitted_utc: "2026-12-30T12:00:00Z"};
  await send(second);
  const current = () => trees.get(commits.get(refs.get(branch)).tree);
  const pending = current().filter(f => !f.path.startsWith(prefix + run));
  assert.equal(pending.length, 3);
  await send({submitted_utc: "2026-12-29T20:00:00Z"});
  assert.deepEqual(current().filter(f => !f.path.startsWith(prefix + run)), pending);
  const reports = current().filter(f => f.path.endsWith("/submission.json"))
    .map(f => JSON.parse(blobs.get(f.sha)));
  assert.equal(reports.length, 2);
  assert.equal(reports.find(r => r.dataset_id === second.dataset_id).submitted_utc, second.submitted_utc);
  assert.equal(reports.find(r => r.dataset_id === "hologram-31016").submitted_utc, "2026-12-29T20:00:00Z");
});

test("a replacement keeps all measurements but a sweep can change winners", async t => {
  const {env, request, send} = await setup(t);
  const withAot = files();
  withAot["results.csv"] += "\n" + withAot["results.csv"].split("\n")[1]
    .replace("RawDog_WASM_SIMD128", "AOT_WASM_SIMD128");
  await upsert(env, withAot, request);
  await assert.rejects(send(), /run_conflict/);
  const sweep = sweepFiles();
  const next = files({submitted_utc: "2026-12-30T01:00:00Z"});
  sweep["submission.json"] = next["submission.json"];
  await upsert(env, sweep, request);
  const [header, ...rows] = sweep["results.csv"].split("\n");
  const changed = JSON.parse(sweep["submission.json"]);
  changed.primary_hash = "MultiplyShiftRX";
  sweep["submission.json"] = JSON.stringify(changed);
  const revised = rows.reverse().map(row => row.includes(",MultiplyShiftRX,")
    ? row.replace("1.25", "1.24") : row);
  sweep["results.csv"] = [header, ...revised].join("\n");
  assert.equal((await upsert(env, sweep, request)).prNumber, 42);
});

test("a maintainer advancing the branch during publication wins the ref race", async t => {
  const {send, refs, env, request, commits, pulls} = await setup(t);
  await send();
  const before = refs.get(branch);
  const maintainer = "d".repeat(40);
  await assert.rejects(upsert(env, files(), (url, init) => {
    if (url.endsWith("/git/refs/heads/" + branch) && init.method === "PATCH") {
      const {sha} = JSON.parse(init.body);
      assert.deepEqual(commits.get(sha).parents, [refs.get("main"), before]);
      refs.set(branch, maintainer);
      pulls[0].head.sha = maintainer;
    }
    return request(url, init);
  }), conflict);
  assert.equal(refs.get(branch), maintainer);
  await assert.rejects(send(), conflict);
  assert.equal(refs.get(branch), maintainer);
});

test("parallel submissions cannot share a lease or reuse another user's branch", async t => {
  const {send, pulls} = await setup(t, "pkcs8");
  const results = await Promise.allSettled([send(), send()]);
  assert.equal(results.filter(r => r.status === "fulfilled").length, 1);
  assert.match(results.find(r => r.status === "rejected").reason.message, conflict);
  await assert.rejects(send({github_user_id: 2468}), conflict);
  await assert.rejects(send({github_user: "NewLogin"}), conflict);
  assert.equal(pulls.length, 1);
  // A missing search hit cannot override the PR number in the D1 ledger.
  pulls[0].head.ref = "renamed";
  await assert.rejects(send(), conflict);
});

test("a merged run is immutable, a new run opens a fresh PR", async t => {
  const {send, pulls, merged, trees} = await setup(t);
  await send();
  pulls[0].state = "closed";
  merged.push({name: run});
  await assert.rejects(send(), conflict);
  assert.equal(trees.size, 1);
  const second = await send({browser_engine: "Chromium (V8)"});
  assert.equal(second.prNumber, 43);
  assert.equal(pulls.filter(p => p.state === "open").length, 1);
});

test("ref writes fail closed outside the namespace or without branch ownership", async t => {
  for (const ref of ["main", "refs/heads/main", "wasm-submit/../main", "wasm-submit/x--a/b",
    "wasm-submit/x--a?main", "wasm-submit/x--a\n"]) {
    assert.throws(() => assertSubmitBranch(ref), conflict);
  }
  const {send, refs, calls, env} = await setup(t);
  await assert.rejects(send({platform_slug: "../main"}), conflict);
  await assert.rejects(send({github_user: "a/b"}), conflict);
  assert.equal(calls.length, 0);
  refs.set(branch, "e".repeat(40));
  await assert.rejects(send(), conflict);
  assert.equal(calls.filter(c => c.pathname.includes("/git/refs")).length, 0);
  env.GITHUB_BENCHMARKS_REPO = "tpn/perfecthash";
  await assert.rejects(send(), /github_unavailable/);
});

test("failed GitHub PR creation can be retried without exposing the upstream error", async t => {
  const {env, send, request, pulls, refs, commits, trees} = await setup(t);
  await assert.rejects(upsert(env, files(), (url, init) =>
    url.endsWith("/pulls") ? Response.json({message: "internal detail"}, {status: 500}) :
      request(url, init)), /^Error: github_unavailable$/);
  const first = trees.get(commits.get(refs.get(branch)).tree);
  await assert.rejects(send({dataset_id: "mshtml-37209"}), /run_conflict/);
  await send({submitted_utc: "2026-12-30T01:00:00Z"});
  const final = trees.get(commits.get(refs.get(branch)).tree);
  assert.equal(final.length, 6);
  assert.deepEqual(final.slice(0, 3), first);
  assert.equal(pulls.length, 1);
});

test("a deliberately closed PR is not restored after a lost PR response", async t => {
  const {env, send, request, pulls, refs, commits, trees} = await setup(t);
  await assert.rejects(upsert(env, files(), async (url, init) => {
    const response = await request(url, init);
    if (url.endsWith("/pulls")) throw new Error("lost response");
    return response;
  }), /lost response/);
  pulls[0].state = "closed";
  await send({submitted_utc: "2026-12-30T01:00:00Z"});
  const entries = trees.get(commits.get(refs.get(branch)).tree);
  assert.equal(entries.length, 3);
  assert.ok(entries.every(f => !f.path.startsWith(prefix + run)));
});

test("a delayed ref update during the next write remains a recognized proposal", async t => {
  const {env, send, request} = await setup(t);
  await send();
  let apply;
  await assert.rejects(upsert(env, files(), (url, init) => {
    if (!url.includes("/git/refs")) return request(url, init);
    apply = () => request(url, init);
    throw new Error("write timeout");
  }), /write timeout/);
  await assert.rejects(upsert(env, files(), async (url, init) => {
    if (url.includes("/git/refs")) await apply();
    return request(url, init);
  }), conflict);
  assert.equal((await send()).prNumber, 42);
});

test("a lost ref response can be retried before or after GitHub applies the write", async t => {
  const {env, send, request, refs, pulls} = await setup(t);
  for (const apply of [true, false, true]) {
    const before = refs.get(branch);
    await assert.rejects(upsert(env, files(), async (url, init) => {
      if (!url.includes("/git/refs")) return request(url, init);
      if (apply) await request(url, init);
      throw new Error("lost response");
    }), /lost response/);
    assert.equal(refs.get(branch) !== before, apply);
    assert.equal((await send()).prNumber, 42);
    assert.equal(pulls.length, 1);
  }
});
