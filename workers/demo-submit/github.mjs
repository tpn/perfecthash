// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

const benchmarksRepo = "tpn/perfecthash-benchmarks";
const runFiles = ["submission.json", "wasm_environment.json", "results.csv"];

function githubCheck(ok) {
  if (!ok) throw new Error("github_unavailable");
}

function requireOwnership(ok) {
  if (!ok) throw new Error("submission_conflict");
}

function gitSha(sha) {
  githubCheck(typeof sha === "string" && /^[0-9a-f]{40}$/.test(sha));
  return sha;
}

export function assertSubmitBranch(branch) {
  requireOwnership(typeof branch === "string" &&
    branch.startsWith("wasm-submit/") &&
    /^wasm-submit\/[a-z0-9][a-z0-9-]{0,38}--[a-z0-9]+(?:-[a-z0-9]+)*$/.test(branch));
}

// GitHub's manifest conversion supplies an RSA PRIVATE KEY (PKCS#1).
// WebCrypto expects a PKCS#8 PrivateKeyInfo envelope around that DER.
function appKeyBytes(pem) {
  const key = Uint8Array.from(atob(pem.replace(/-----(BEGIN|END) (RSA )?PRIVATE KEY-----|\s/g, "")),
    c => c.charCodeAt(0));
  if (!pem.includes("BEGIN RSA PRIVATE KEY")) return key;
  const length = n => [0x82, n >> 8, n & 255];
  const header = [
    0x02, 1, 0, // version
    0x30, 13, 0x06, 9, 0x2a, 0x86, 0x48, 0x86, 0xf7, 13, 1, 1, 1, 5, 0, // rsaEncryption
    0x04, ...length(key.length),
  ];
  return new Uint8Array([0x30, ...length(header.length + key.length), ...header, ...key]);
}

// Reuse the non-extractable signing key only for the same Worker bindings.
const appKeys = new WeakMap();

async function appJwt(env) {
  let key = appKeys.get(env);
  if (!key) {
    key = await crypto.subtle.importKey("pkcs8", appKeyBytes(env.GITHUB_APP_PRIVATE_KEY),
      {name: "RSASSA-PKCS1-v1_5", hash: "SHA-256"}, false, ["sign"]);
    appKeys.set(env, key);
  }
  const encode = s => btoa(s).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
  const now = Math.floor(Date.now() / 1000);
  const claims = {iat: now - 60, exp: now + 540, iss: env.GITHUB_APP_ID};
  const data = encode('{"alg":"RS256","typ":"JWT"}') + "." + encode(JSON.stringify(claims));
  const sig = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", key, new TextEncoder().encode(data));
  return data + "." + encode(String.fromCharCode(...new Uint8Array(sig)));
}

async function gitClient(env, request) {
  const id = env.GITHUB_APP_INSTALLATION_ID;
  githubCheck(env.GITHUB_BENCHMARKS_REPO === benchmarksRepo && /^[1-9]\d*$/.test(id));
  async function call(token, path, method = "GET", body, allowMissing = false) {
    const response = await request("https://api.github.com" + path, {
      method, redirect: "error", signal: AbortSignal.timeout(8000),
      headers: {
        Authorization: "Bearer " + token,
        Accept: "application/vnd.github+json",
        "User-Agent": "perfecthash-demo-submit",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
    });
    if (allowMissing && response.status === 404) {
      await response.body?.cancel();
      return null;
    }
    githubCheck(response.ok);
    return response.json();
  }

  const auth = await call(await appJwt(env), `/app/installations/${id}/access_tokens`, "POST", {
    repositories: ["perfecthash-benchmarks"],
    permissions: {contents: "write", pull_requests: "write"},
  });
  githubCheck(auth.token);
  return (path, ...args) => call(auth.token, `/repos/${benchmarksRepo}${path}`, ...args);
}

function describeRun(sub, files) {
  // All fields come from the closed submission schema. No CSV field admits commas.
  const rows = files["results.csv"].trim().split("\n").slice(1).map(line => line.split(","));
  const ns = (tier, kind) => {
    const row = rows.find(r => r[9] === tier && r[8] === kind &&
      (tier === "CompactPilot_WASM" || r[6] === sub.primary_hash));
    return row ? Number(row[14]).toFixed(3) : "—";
  };
  const summary = [
    ["RawDog SIMD128", "RawDog_WASM_SIMD128"],
    ["RawDog Scalar", "RawDog_WASM_Scalar"],
    ["CompactPilot", "CompactPilot_WASM"],
  ].map(([name, tier]) => `| ${name} | ${ns(tier, "throughput")} | ${ns(tier, "latency")} |`);
  const {plausibility_flags: flags} = JSON.parse(files["wasm_environment.json"]);
  return {
    title: `WASM results for ${sub.device_display} from ${sub.github_user}`,
    body: [
      `Latest run from **${sub.github_user}** on **${sub.device_display}**`,
      `${sub.os} · ${sub.browser_engine} · ${sub.dataset_id} · ${sub.primary_hash}`,
      "",
      "| Tier | Throughput (ns/key) | Latency (ns/lookup) |",
      "| --- | ---: | ---: |",
      ...summary, "",
      "Chm01 bijection, challenge checksum and 16 probes passed. Timings are self-reported.",
      ...flags.map(flag => `- **Review** · ${flag}`),
    ].join("\n"),
  };
}

async function openPull(git, branch) {
  assertSubmitBranch(branch);
  const list = await git("/pulls?state=open&head=" + encodeURIComponent("tpn:" + branch));
  requireOwnership(list.length <= 1);
  const pr = list[0];
  if (pr) {
    requireOwnership(pr.head.repo?.full_name === benchmarksRepo && pr.head.ref === branch &&
      pr.base.ref === "main" && Number.isSafeInteger(pr.number) && pr.number > 0);
  }
  return pr;
}

// Rebuild on current main, retaining pending runs only from the same bot-owned
// PR. A resubmission may replace a pending run, never an already merged one.
async function pendingEntries(git, pr, base, prefix, run) {
  const dirs = await git(`/contents/${prefix}?ref=${base}`, "GET", undefined, true) || [];
  const merged = new Set(dirs.map(d => d.name));
  requireOwnership(dirs.length < 1000 && !merged.has(run));
  if (!pr) return [];
  const changes = await git(`/pulls/${pr.number}/files?per_page=100`);
  requireOwnership(changes.length > 0 && changes.length < 100 && changes.length % 3 === 0);
  const entries = [];
  for (const {filename, sha, status} of changes) {
    const [dir, file, extra] = filename.slice(prefix.length + 1).split("/");
    requireOwnership(status === "added" && filename.startsWith(prefix + "/") &&
      !merged.has(dir) && /^[a-z0-9]+(?:-[a-z0-9_]+)*$/.test(dir) &&
      runFiles.includes(file) && extra === undefined);
    if (dir !== run) entries.push({path: filename, mode: "100644", type: "blob", sha: gitSha(sha)});
  }
  requireOwnership(entries.length <= 96 && entries.length % 3 === 0);
  return entries;
}

export async function upsert(env, files, request = fetch) {
  const sub = JSON.parse(files["submission.json"]);
  const {github_user_id: uid, github_user: login, platform_slug: slug} = sub;
  requireOwnership(Number.isSafeInteger(uid) && uid > 0 &&
    /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/.test(login) &&
    slug.length >= 2 && slug.length <= 48 && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug));
  const branch = `wasm-submit/${login.toLowerCase()}--${slug}`;
  assertSubmitBranch(branch);
  const prefix = `data-wasm/${slug}/${login}`;
  const engine = sub.browser_engine.match(/\((WebKit|V8|SpiderMonkey)\)$/)?.[1] || "browser";
  const date = sub.submitted_utc.slice(0, 10).replaceAll("-", "");
  const run = `${date}-${sub.os.toLowerCase()}-${engine.toLowerCase()}-${gitSha(sub.perfecthash_commit).slice(0, 8)}`;
  requireOwnership(/^\d{8}-[a-z0-9]+-[a-z0-9]+-[0-9a-f]{8}$/.test(run));

  // Serialize by immutable identity across isolates, even after a login change.
  // The unique branch key also guards against GitHub login recycling.
  const lease = crypto.randomUUID();
  const now = Date.now();
  const owner = await env.DB.prepare(`
    INSERT INTO pull_requests (user_id, device_slug, branch, lease, lease_until_ms)
    VALUES (?1, ?2, ?3, ?4, ?5)
    ON CONFLICT(user_id, device_slug) DO UPDATE SET
      lease = excluded.lease, lease_until_ms = excluded.lease_until_ms
    WHERE lease_until_ms <= ?6
    ON CONFLICT(branch) DO NOTHING
    RETURNING branch, tip_sha, pr_number
  `).bind(uid, slug, branch, lease, now + 180000, now).first();
  requireOwnership(owner);
  let prNumber = null;
  try {
    const git = await gitClient(env, request);
    const pr = await openPull(git, branch);
    // A missing search result does not establish that a known PR was closed.
    if (owner.pr_number && !pr) {
      requireOwnership((await git(`/pulls/${owner.pr_number}`)).state === "closed");
    }
    if (owner.branch !== branch) {
      requireOwnership(!await openPull(git, owner.branch));
      owner.tip_sha = owner.pr_number = null;
    }
    const ref = await git(`/git/ref/heads/${branch}`, "GET", undefined, true);
    if (ref) requireOwnership(ref.object.sha === owner.tip_sha);
    if (pr) requireOwnership(ref && pr.head.sha === owner.tip_sha &&
      (!owner.pr_number || owner.pr_number === pr.number));

    const base = gitSha((await git("/git/ref/heads/main")).object.sha);
    const main = await git(`/git/commits/${base}`);
    const tree = await pendingEntries(git, pr, base, prefix, run);
    const blobs = await Promise.all(runFiles.map(async file => {
      const blob = await git("/git/blobs", "POST", {content: files[file], encoding: "utf-8"});
      return {path: `${prefix}/${run}/${file}`, type: "blob", mode: "100644", sha: gitSha(blob.sha)};
    }));
    const next = await git("/git/trees", "POST", {
      base_tree: gitSha(main.tree.sha), tree: [...tree, ...blobs],
    });
    const commit = await git("/git/commits", "POST", {
      message: `Submit WASM results for ${slug} from ${login}`, tree: gitSha(next.sha), parents: [base],
    });
    const sha = gitSha(commit.sha);
    // Reserve enough of the lease for the two remaining bounded GitHub writes.
    requireOwnership(Date.now() < now + 150000);
    assertSubmitBranch(branch);
    if (ref) {
      await git(`/git/refs/heads/${branch}`, "PATCH", {sha, force: true});
    } else {
      await git("/git/refs", "POST", {ref: "refs/heads/" + branch, sha});
    }
    // Save ownership before opening the PR so a failed POST can be retried.
    const saved = await env.DB.prepare(`
      UPDATE pull_requests SET branch = ?, tip_sha = ?, pr_number = ?
      WHERE user_id = ? AND device_slug = ? AND lease = ?
    `).bind(branch, sha, pr?.number ?? null, uid, slug, lease).run();
    requireOwnership(saved.meta.changes === 1);
    const summary = describeRun(sub, files);
    const pull = pr ? await git(`/pulls/${pr.number}`, "PATCH", summary) :
      await git("/pulls", "POST", {...summary, head: branch, base: "main"});
    githubCheck(Number.isSafeInteger(pull.number) && pull.number > 0 && pull.state === "open");
    prNumber = pull.number;
    return {prNumber, prUrl: `https://github.com/${benchmarksRepo}/pull/${prNumber}`, branch};
  } finally {
    await env.DB.prepare(`
      UPDATE pull_requests SET lease = NULL, lease_until_ms = 0,
          pr_number = COALESCE(?, pr_number)
      WHERE user_id = ? AND device_slug = ? AND lease = ?
    `).bind(prNumber, uid, slug, lease).run();
  }
}
