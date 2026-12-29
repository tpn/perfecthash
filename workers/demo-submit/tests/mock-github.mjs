// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { generateKeyPairSync, verify } from "node:crypto";

const repo = "tpn/perfecthash-benchmarks";
const {privateKey, publicKey} = generateKeyPairSync("rsa", {modulusLength: 2048});

export async function mockGitHub(format = "pkcs1") {
  const env = {
    GITHUB_APP_ID: "123456",
    GITHUB_APP_INSTALLATION_ID: "123457",
    GITHUB_APP_PRIVATE_KEY: privateKey.export({type: format, format: "pem"}),
    GITHUB_BENCHMARKS_REPO: repo,
  };
  let id = 1;
  const nextSha = () => (id++).toString(16).padStart(40, "0");
  const main = nextSha();
  const baseTree = nextSha();
  const refs = new Map([["main", main]]);
  const blobs = new Map();
  const trees = new Map();
  const commits = new Map();
  const pulls = [];
  const merged = [];
  const calls = [];
  const missing = () => Response.json({}, {status: 404});

  async function request(url, init) {
    const {origin, pathname, searchParams} = new URL(url);
    assert.equal(origin, "https://api.github.com");
    assert.equal(init.redirect, "manual");
    const {method} = init;
    const token = new Headers(init.headers).get("authorization");
    const body = init.body && JSON.parse(init.body);
    calls.push({method, pathname, body});

    if (pathname === "/app/installations/123457/access_tokens") {
      assert.equal(method, "POST");
      assert.deepEqual(body, {
        repositories: ["perfecthash-benchmarks"],
        permissions: {contents: "write", pull_requests: "write"},
      });
      assert.ok(token.startsWith("Bearer "));
      const [header, payload, signature] = token.slice(7).split(".");
      assert.equal(JSON.parse(Buffer.from(header, "base64url")).alg, "RS256");
      assert.ok(verify("RSA-SHA256", Buffer.from(header + "." + payload), publicKey,
        Buffer.from(signature, "base64url")));
      const claims = JSON.parse(Buffer.from(payload, "base64url"));
      assert.equal(claims.iss, env.GITHUB_APP_ID);
      const now = Math.floor(Date.now() / 1000);
      assert.ok(claims.iat <= now && claims.exp > now && claims.exp <= now + 600);
      return Response.json({token: "test-installation"});
    }
    assert.equal(token, "Bearer test-installation");
    const prefix = "/repos/" + repo;
    assert.ok(pathname.startsWith(prefix + "/"));
    const path = pathname.slice(prefix.length);
    if (method === "GET") {
      if (path === "/pulls") {
        const state = searchParams.get("state");
        assert.ok(["open", "closed"].includes(state));
        const head = searchParams.get("head");
        assert.match(head, /^tpn:wasm-submit\//);
        return Response.json(pulls.filter(p => p.state === state && "tpn:" + p.head.ref === head).reverse());
      }
      if (/^\/pulls\/\d+$/.test(path)) {
        return Response.json(pulls.find(p => path === "/pulls/" + p.number));
      }
      if (path.startsWith("/git/ref/heads/")) {
        const sha = refs.get(path.slice("/git/ref/heads/".length));
        return sha ? Response.json({object: {sha}}) : missing();
      }
      if (path === "/git/commits/" + main) return Response.json({tree: {sha: baseTree}});
      if (path.startsWith("/git/blobs/")) {
        const text = blobs.get(path.slice("/git/blobs/".length));
        return Response.json({encoding: "base64", content: Buffer.from(text).toString("base64")});
      }
      if (path.startsWith("/contents/data-wasm/")) {
        assert.equal(searchParams.get("ref"), main);
        return merged.length ? Response.json(merged) : missing();
      }
      if (path.startsWith("/commits/")) {
        assert.equal(searchParams.get("per_page"), "100");
        const sha = path.slice("/commits/".length);
        const files = trees.get(commits.get(sha).tree);
        return Response.json({sha, files: files.map(f => ({filename: f.path, sha: f.sha, status: "added"}))});
      }
      if (/^\/pulls\/\d+\/files$/.test(path)) {
        const pr = pulls.find(p => path === `/pulls/${p.number}/files`);
        const files = trees.get(commits.get(pr.head.sha).tree);
        return Response.json(files.map(f => ({filename: f.path, sha: f.sha, status: "added"})));
      }
    }
    if (method === "POST") {
      const sha = nextSha();
      if (path === "/git/blobs") {
        assert.equal(body.encoding, "utf-8");
        assert.equal(typeof body.content, "string");
        blobs.set(sha, body.content);
      } else if (path === "/git/trees") {
        assert.equal(body.base_tree, baseTree);
        for (const entry of body.tree) {
          assert.ok(blobs.has(entry.sha));
          assert.equal(entry.mode, "100644");
          assert.equal(entry.type, "blob");
        }
        trees.set(sha, body.tree);
      } else if (path === "/git/commits") {
        assert.equal(body.parents[0], main);
        assert.ok(body.parents.length === 1 ||
          (body.parents.length === 2 && commits.has(body.parents[1])));
        assert.ok(trees.has(body.tree));
        commits.set(sha, body);
      } else if (path === "/git/refs") {
        assert.match(body.ref, /^refs\/heads\/wasm-submit\//);
        const name = body.ref.slice("refs/heads/".length);
        assert.ok(!refs.has(name) && commits.has(body.sha));
        refs.set(name, body.sha);
      } else if (path === "/pulls") {
        assert.equal(body.base, "main");
        assert.ok(refs.has(body.head));
        const pr = {
          ...body, state: "open", number: 42 + pulls.length, base: {ref: "main"},
          head: {ref: body.head, repo: {full_name: repo}, sha: refs.get(body.head)},
        };
        pulls.push(pr);
        return Response.json(pr);
      } else assert.fail(path);
      return Response.json({sha});
    }
    assert.equal(method, "PATCH");
    if (path.startsWith("/git/refs/heads/wasm-submit/")) {
      assert.equal(body.force, false);
      const name = path.slice("/git/refs/heads/".length);
      assert.ok(refs.has(name) && commits.has(body.sha));
      if (!commits.get(body.sha).parents.includes(refs.get(name))) {
        return Response.json({message: "Update is not a fast forward"}, {status: 422});
      }
      refs.set(name, body.sha);
      for (const p of pulls) if (p.head.ref === name && p.state === "open") p.head.sha = body.sha;
      return Response.json({});
    }
    const pr = pulls.find(p => path === "/pulls/" + p.number);
    assert.ok(pr);
    return Response.json(Object.assign(pr, body));
  }

  return {env, request, refs, blobs, trees, commits, pulls, merged, calls};
}
