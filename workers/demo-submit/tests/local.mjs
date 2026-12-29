// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { service } from "../worker.mjs";
import { upsert } from "../github.mjs";
import shared from "../../../docs/guide/assets/ph-demo-submit-config.js";
import { coreModule, datasets, catalog } from "./fixtures.mjs";
import { database } from "./d1.mjs";
import { mockGitHub } from "./mock-github.mjs";

const edge = shared.createOracle(coreModule, datasets, catalog);

export async function local(t, now = Date.now) {
  const github = await mockGitHub();
  const env = {
    ...github.env,
    DB: await database(t),
    ALLOWED_ORIGIN: "https://perfecthash.trent.me",
    HMAC_CHALLENGE_SECRET: crypto.randomUUID(),
    SESSION_COOKIE_SECRET: crypto.randomUUID(),
    TURNSTILE_SECRET_KEY: crypto.randomUUID(),
    GITHUB_CLIENT_ID: "test-client", GITHUB_CLIENT_SECRET: crypto.randomUUID(),
  };
  const user = { id: 12345, login: "octocat", created_at: "2018-01-01T00:00:00Z" };
  const oauth = { access_token: "oauth-test", scope: "" };
  const turnstile = { success: true, hostname: "perfecthash.trent.me" };
  const worker = service(edge, shared.phDemoFiles, upsert, async (url, init) => {
    if (init.redirect !== "manual") throw new Error("unexpected upstream redirect policy");
    switch (url) {
      case "https://github.com/login/oauth/access_token":
        if (init.body.get("code") !== "test-code" || init.body.get("client_secret") !== env.GITHUB_CLIENT_SECRET) {
          return Response.json({}, { status: 400 });
        }
        return Response.json(oauth);
      case "https://api.github.com/user":
        if (init.headers.Authorization === "Bearer oauth-test") return Response.json(user);
        throw new Error("unexpected OAuth credential");
      case "https://challenges.cloudflare.com/turnstile/v0/siteverify":
        if (init.body.get("secret") !== env.TURNSTILE_SECRET_KEY ||
            init.body.get("response") !== "TESTTOKEN") return Response.json({ success: false });
        return Response.json(turnstile);
      default:
        return github.request(url, init);
    }
  }, now);
  return { github, env, user, oauth, turnstile, worker };
}
