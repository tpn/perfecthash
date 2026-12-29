// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// All network access goes through the injected HTTPS client. Tests run the
// same handlers, signing and SQLite statements with local upstream fixtures.
export function service(verify, filesFor, publish, request = fetch, now = Date.now) {
  const encoder = new TextEncoder();
  const bytes = s => encoder.encode(s);
  const hex = a => Array.from(new Uint8Array(a), v => v.toString(16).padStart(2, "0")).join("");
  const random = n => hex(crypto.getRandomValues(new Uint8Array(n)));
  const sha = text => crypto.subtle.digest("SHA-256", bytes(text));
  const encode = a => btoa(String.fromCharCode(...new Uint8Array(a)))
    .replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
  const decode = s => Uint8Array.from(atob(s.replaceAll("-", "+").replaceAll("_", "/")), c => c.charCodeAt(0));
  const day = 86400000;
  const api = "/api/v1/";
  const callback = api + "auth/github/callback";

  class Failure extends Error {
    constructor(status, error) {
      super(error);
      this.status = status;
    }
  }
  function check(ok, error = "bad_request", status = 400) {
    if (!ok) throw new Failure(status, error);
  }
  function validOrigin(origin, env) {
    return Boolean(origin && (origin === env.ALLOWED_ORIGIN ||
      (env.ALLOW_LOCAL_DEV === "1" && /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/.test(origin))));
  }
  function cookie(req, name) {
    return req.headers.get("Cookie")?.split(/;\s*/).find(v => v.startsWith(name + "="))?.slice(name.length + 1);
  }
  function exact(object, keys) {
    check(object && typeof object === "object" && !Array.isArray(object) &&
      Object.keys(object).length === keys.length && keys.every(k => Object.hasOwn(object, k)));
  }
  async function read(req) {
    const limit = 32768;
    check(!(Number(req.headers.get("Content-Length")) > limit), "body_too_large", 413);
    check(req.body);
    const reader = req.body.getReader();
    const data = new Uint8Array(limit);
    let length = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      if (length + value.byteLength > limit) {
        reader.cancel().catch(() => {});
        throw new Failure(413, "body_too_large");
      }
      data.set(value, length);
      length += value.byteLength;
    }
    check(/^application\/json(?:\s*;|$)/i.test(req.headers.get("Content-Type")), "json_required", 415);
    try {
      return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(data.subarray(0, length)));
    } catch {
      throw new Failure(400, "invalid_json");
    }
  }

  async function key(secret) {
    check(typeof secret === "string" && secret.length >= 32, "configuration_error", 503);
    return crypto.subtle.importKey("raw", bytes(secret), { name: "HMAC", hash: "SHA-256" },
      false, ["sign", "verify"]);
  }
  async function sign(secret, purpose, payload) {
    const value = encode(bytes(JSON.stringify(payload)));
    const sig = await crypto.subtle.sign("HMAC", await key(secret), bytes(purpose + "." + value));
    return value + "." + encode(sig);
  }
  async function open(secret, purpose, token) {
    if (typeof token !== "string" || !/^[A-Za-z0-9_-]{1,3072}\.[A-Za-z0-9_-]{43}$/.test(token)) return null;
    const [value, signature] = token.split(".");
    const sig = decode(signature);
    if (encode(sig) !== signature || !await crypto.subtle.verify("HMAC", await key(secret),
      sig, bytes(purpose + "." + value))) return null;
    return JSON.parse(new TextDecoder().decode(decode(value)));
  }
  async function session(req, env) {
    const auth = req.headers.get("Authorization");
    const token = auth ? auth.match(/^Bearer (\S+)$/)?.[1] : cookie(req, "ph_submit_sess");
    const data = await open(env.SESSION_COOKIE_SECRET, "session", token);
    if (!data || data.exp <= now()) return null;
    return { id: data.uid, login: data.login, createdAt: data.createdAt };
  }

  async function start(url, env, headers) {
    const mode = url.searchParams.get("mode");
    const back = url.searchParams.get("return_to");
    check(["popup", "redirect"].includes(mode) && back && back.length <= 1024 && URL.canParse(back));
    const target = new URL(back);
    check(validOrigin(target.origin, env) && !target.username && !target.password && !target.hash &&
      target.pathname === "/demo/" && ["https:", "http:"].includes(target.protocol));
    const verifier = random(32);
    const state = await sign(env.SESSION_COOKIE_SECRET, "state:" + verifier, {
      mode, returnTo: target.href, exp: now() + 600000,
    });
    headers.append("Set-Cookie", "ph_oauth=" + verifier + "; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=600");
    const params = new URLSearchParams({
      client_id: env.GITHUB_CLIENT_ID, scope: "", state, redirect_uri: url.origin + callback,
      code_challenge_method: "S256", code_challenge: encode(await sha(verifier)),
    });
    headers.set("Location", "https://github.com/login/oauth/authorize?" + params);
    return new Response(null, { status: 302, headers });
  }

  async function finish(url, req, env, headers) {
    const verifier = cookie(req, "ph_oauth");
    const state = await open(env.SESSION_COOKIE_SECRET, "state:" + verifier, url.searchParams.get("state"));
    check(verifier && state && state.exp > now(), "invalid_state");
    const target = new URL(state.returnTo);
    check(validOrigin(target.origin, env));
    headers.append("Set-Cookie", "ph_oauth=; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=0");
    const message = { type: "ph-demo-auth-complete" };
    let status = 200;
    try {
      const code = url.searchParams.get("code");
      check(code && code.length <= 256);
      const options = {
        redirect: "manual", signal: AbortSignal.timeout(10000),
        headers: { Accept: "application/json", "User-Agent": "perfecthash-demo-submit" },
      };
      const exchange = await request("https://github.com/login/oauth/access_token", {
        ...options, method: "POST",
        body: new URLSearchParams({
          client_id: env.GITHUB_CLIENT_ID, client_secret: env.GITHUB_CLIENT_SECRET,
          code, code_verifier: verifier, redirect_uri: url.origin + callback,
        }),
      });
      check(exchange.ok);
      const auth = await exchange.json();
      check(auth.access_token && auth.scope === "");
      const profile = await request("https://api.github.com/user", {
        ...options, headers: { ...options.headers, Authorization: "Bearer " + auth.access_token },
      });
      check(profile.ok);
      const { id: uid, login, created_at: createdAt, avatar_url: avatarUrl } = await profile.json();
      check(Number.isSafeInteger(uid) && uid > 0 && typeof login === "string" &&
        /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/.test(login) &&
        typeof createdAt === "string" && Number.isFinite(Date.parse(createdAt)));
      check(now() - Date.parse(createdAt) >= 14 * day, "account_too_new", 403);
      const identity = { uid, login, avatarUrl, createdAt };
      const issue = ms => sign(env.SESSION_COOKIE_SECRET, "session", { ...identity, exp: now() + ms });
      const sessionToken = await issue(7 * day);
      headers.append("Set-Cookie", "ph_submit_sess=" + sessionToken +
        "; HttpOnly; Secure; SameSite=None; Partitioned; Path=/; Max-Age=604800");
      message.login = login;
      message.token = await issue(900000);
    } catch (error) {
      status = error.status === 403 ? 403 : 400;
      message.error = status === 403 ? "account_too_new" : "sign_in_failed";
    }
    target.hash = message.token ? "ph-demo-token=" + message.token : "ph-demo-error=" + message.error;
    if (state.mode === "redirect" && message.token) {
      headers.set("Location", target.href);
      return new Response(null, { status: 302, headers });
    }
    const nonce = random(16);
    const js = value => JSON.stringify(value).replaceAll("<", "\\u003c");
    const script = state.mode === "popup"
      ? "if(window.opener){window.opener.postMessage(" + js(message) + "," + js(target.origin) + ");window.close()}"
      : "location.replace(" + js(target.href) + ")";
    headers.set("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; script-src 'nonce-" + nonce + "'");
    headers.set("Content-Type", "text/html; charset=utf-8");
    const text = status === 403 ? "Your GitHub account must be at least 14 days old." :
      status === 400 ? "GitHub sign-in failed." : "Return to the Live Demo.";
    return new Response('<!doctype html><title>PerfectHash</title>' + text +
      '<script nonce="' + nonce + '">' + script + "</script>", { status, headers });
  }

  // A single conditional insert reserves a slot across all isolates. Use
  // sliding windows, including at UTC hour and day boundaries.
  async function reserve(db, subject, time, ip) {
    const result = await db.prepare(
      "INSERT INTO quota_events (subject, at_ms) SELECT ?1, ?2 " +
      "WHERE (SELECT count(*) FROM quota_events WHERE subject = ?1 AND at_ms > ?3) < ?4 " +
      "AND (SELECT count(*) FROM quota_events WHERE subject = ?1 AND at_ms > ?5) < 10"
    ).bind(subject, time, time - (ip ? 60000 : 3600000), ip ? 10 : 4,
      time - (ip ? 60000 : day)).run();
    check(result.meta.changes === 1, "rate_limited", 429);
  }

  async function challenge(body, env, origin, req, user) {
    exact(body, ["datasetId", "presetId", "turnstileToken"]);
    const { datasetId, presetId, turnstileToken } = body;
    const n = datasetId === "hologram-31016" ? 31016 : datasetId === "mshtml-37209" ? 37209 : 0;
    check(n && ["standard", "thorough"].includes(presetId), "unsupported_run");
    check(typeof turnstileToken === "string" && /^[\x21-\x7e]{1,2048}$/.test(turnstileToken));
    const ip = req.headers.get("CF-Connecting-IP") || (env.ALLOW_LOCAL_DEV === "1" && "localhost");
    check(ip, "missing_ip", 403);
    const digest = hex(await sha(env.HMAC_CHALLENGE_SECRET + ":ip:" + ip));
    // Skip siteverify for an exhausted bucket. The atomic reservation below
    // handles concurrent requests without charging failed Turnstile checks.
    const full = await env.DB.prepare(
      "SELECT 1 FROM quota_events WHERE subject = ? AND at_ms > ? LIMIT 1 OFFSET 9"
    ).bind("ip:" + digest, now() - 60000).first();
    check(!full, "rate_limited", 429);
    const response = await request("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
      method: "POST", redirect: "manual", signal: AbortSignal.timeout(8000),
      body: new URLSearchParams({ secret: env.TURNSTILE_SECRET_KEY, response: turnstileToken }),
    });
    check(response.ok, "turnstile_unavailable", 503);
    const outcome = await response.json();
    check(outcome.success === true && outcome.hostname === new URL(origin).hostname, "turnstile_failed", 403);
    const issuedAtMs = now();
    await reserve(env.DB, "ip:" + digest, issuedAtMs, true);
    const nonce = random(16);
    const expiresAtMs = issuedAtMs + 180000;
    const indices = new Set();
    while (indices.size < 16) indices.add(crypto.getRandomValues(new Uint32Array(1))[0] % n);
    const proof = { nonce, issuedAtMs, expiresAtMs, queryShuffleSeedHex: "0x" + random(8), probeIndices: [...indices] };
    const challengeToken = await sign(env.HMAC_CHALLENGE_SECRET, "challenge", {
      ...proof, datasetId, presetId, uid: user.id, origin,
    });
    await env.DB.prepare("INSERT INTO challenges (nonce, expires_at_ms) VALUES (?, ?)")
      .bind(nonce, expiresAtMs).run();
    // Bound each cleanup and keep both expiry scans indexed.
    if (nonce[0] === "0") {
      for (const [table, field, cutoff] of [
        ["challenges", "expires_at_ms", issuedAtMs], ["quota_events", "at_ms", issuedAtMs - day],
      ]) {
        await env.DB.prepare("DELETE FROM " + table + " WHERE rowid IN (SELECT rowid FROM " +
          table + " WHERE " + field + " < ? LIMIT 128)").bind(cutoff).run();
      }
    }
    return { challengeToken, ...proof };
  }

  async function submit(body, env, origin, req, user, received, ctx) {
    const required = ["dataset", "configuration", "chmTable", "perfecthashCommit", "submittedUtc",
      "device", "results", "benchmarkStartedAfterChallenge", "challengeToken", "queryChecksum",
      "probeSlots", "previewDigest"];
    if (body?.sweepTables !== undefined) {
      check(Array.isArray(body.sweepTables) && body.sweepTables.length === 6);
      required.push("sweepTables");
    }
    if (body?.benchmarkStartedAfterChallenge === true) required.push("totalClaimedTimedWindowMs");
    exact(body, required);
    const proof = await open(env.HMAC_CHALLENGE_SECRET, "challenge", body.challengeToken);
    check(proof && proof.uid === user.id && proof.origin === origin &&
      proof.datasetId === body.dataset?.id && proof.presetId === body.configuration?.presetId &&
      received <= proof.expiresAtMs, "invalid_challenge");
    const elapsed = received - proof.issuedAtMs;
    check(typeof body.benchmarkStartedAfterChallenge === "boolean" &&
      Array.isArray(body.probeSlots) && body.probeSlots.length === 16);
    let files;
    try {
      files = filesFor(body, user, req.headers.get("User-Agent") || "");
    } catch {
      throw new Failure(400, "invalid_report");
    }
    check(Math.abs(received - Date.parse(body.submittedUtc)) <= 900000, "stale_preview");
    if (body.benchmarkStartedAfterChallenge) {
      const claimed = body.totalClaimedTimedWindowMs;
      const lower = body.results.reduce((total, row) => total + row[8] * row[9] * row[13] / 1e6, 0);
      check(Number.isFinite(claimed) && claimed > 0 && claimed >= lower * 0.999 &&
        elapsed >= 0.70 * claimed, "timing_window");
    } else {
      check(elapsed >= 200, "timing_window");
    }
    check(body.previewDigest === hex(await sha(JSON.stringify(files))), "preview_changed");
    const result = await env.DB.prepare(
      "UPDATE challenges SET consumed = 1 WHERE nonce = ?1 AND consumed = 0 AND expires_at_ms >= ?2"
    ).bind(proof.nonce, now()).run();
    check(result.meta.changes === 1, "challenge_spent", 409);
    let answer;
    try {
      answer = verify(proof.datasetId, body.chmTable, proof, body.sweepTables);
    } catch {
      throw new Failure(400, "invalid_table");
    }
    check(answer.queryChecksum === body.queryChecksum &&
      answer.probeSlots.every((slot, i) => body.probeSlots[i] === slot), "invalid_proof");
    await reserve(env.DB, "user:" + user.id, now(), false);
    const published = publish(env, files, request);
    // A disconnect after approval should not interrupt a GitHub ref write.
    ctx?.waitUntil(published.catch(() => {}));
    return published;
  }

  return {
    async fetch(req, env, ctx) {
      const url = new URL(req.url);
      const origin = req.headers.get("Origin");
      const headers = new Headers({
        "Cache-Control": "no-store", Vary: "Origin", "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
      });
      const json = (value, status = 200) => Response.json(value, { headers, status });
      try {
        if (validOrigin(origin, env)) {
          headers.set("Access-Control-Allow-Origin", origin);
          headers.set("Access-Control-Allow-Credentials", "true");
          headers.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
          headers.set("Access-Control-Allow-Headers", "Content-Type, Authorization");
        } else {
          check(req.method === "GET", "forbidden_origin", 403);
        }
        if (req.method === "OPTIONS") return new Response(null, { status: 204, headers });
        if (req.method === "GET") {
          switch (url.pathname) {
            case api + "health":
              return json({ ok: true, service: "perfecthash-demo-submit", version: "1.0.0" });
            case api + "session": {
              const githubUser = await session(req, env);
              return json({ authenticated: !!githubUser, githubUser });
            }
            case api + "auth/github/start": return await start(url, env, headers);
            case callback: return await finish(url, req, env, headers);
          }
        }
        if (req.method === "POST" && [api + "challenge", api + "submit"].includes(url.pathname)) {
          const body = await read(req);
          const received = now();
          const user = await session(req, env);
          check(user, "sign_in_required", 401);
          return json(await (url.pathname === api + "challenge" ?
            challenge(body, env, origin, req, user) : submit(body, env, origin, req, user, received, ctx)));
        }
        return json({ error: "not_found" }, 404);
      } catch (err) {
        if (err instanceof Failure) return json({ error: err.message }, err.status);
        if (["submission_conflict", "run_conflict"].includes(err.message)) {
          return json({ error: err.message }, 409);
        }
        return json({ error: "upstream_error" }, 502);
      }
    },
  };
}
