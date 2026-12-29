# Live Demo submissions

This Worker accepts results from the [Live Demo](https://perfecthash.trent.me/demo/).
It opens a reviewable pull request on
[perfecthash-benchmarks](https://github.com/tpn/perfecthash-benchmarks).
The production demo submits directly to the Worker. Other origins keep the
draft download unless a loopback preview selects a local Worker for testing.

## Build and test

From the repository root, build the guide's WASM assets, test, then stage
the upload. The optional last argument selects the output directory.
The default is `workers/demo-submit/dist/`.

```sh
uv run ph docs build
node --test workers/demo-submit/tests/*.test.mjs
node workers/demo-submit/build-bundle.mjs
```

Node 22.13+ provides SQLite for the tests. On Node 20 the test adapter
uses Python 3's standard library. No packages, Node APIs or external
processes are needed in the deployed module. The build uses the same
serializer and proof functions as the browser. Update `demoWasmCommit`
in `docs/guide/assets/ph-demo-submit-config.js` with the source revision
when changing the WASM SDK or fixtures. Rebuild and publish the Worker
and the site together. Requests for other revisions fail closed.

## Free deployment

Use a dedicated account with no payment method, Workers Free, D1 Free and
Turnstile Free. Keep paid features disabled. Exhausting a free quota should
stop submissions. This directory performs no provisioning or deployment.

1. Create a D1 database, apply `schema.sql` and bind it as `DB`. Configure
   a managed Turnstile widget for `perfecthash.trent.me`. The browser reads
   the public site key from the demo config. The Worker uses the secret
   key for verification.
2. Install a GitHub App only on `tpn/perfecthash-benchmarks`. Grant contents
   and pull requests write access with no user permissions. For public
   identity, use a dedicated OAuth App with no scopes and the Worker's
   `/api/v1/auth/github/callback` URL. Use its client ID and secret for
   sign-in. Keep the installation credentials separate.
3. Add the D1 binding, plain text bindings from `wrangler.toml.example`
   and these secret bindings to the staged `metadata.json` **in memory**
   at upload time. Generate independent 32-byte random values encoded as
   hex for `HMAC_CHALLENGE_SECRET` and `SESSION_COOKIE_SECRET`. Supply
   `TURNSTILE_SECRET_KEY`, `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET`,
   `GITHUB_APP_ID`, `GITHUB_APP_INSTALLATION_ID` and
   `GITHUB_APP_PRIVATE_KEY` (RSA PEM). Keep request and callback URLs,
   tokens, cookies and all credentials out of logs.
4. Upload these multipart parts with the Workers API. The example TOML is
   for reference only.

   | Part | Content type |
   | --- | --- |
   | `metadata` | `application/json` |
   | `index.mjs` | `application/javascript+module` |
   | `perfecthash-core.wasm` | `application/wasm` |
   | `hologram-31016.keys` | `application/octet-stream` |
   | `mshtml-37209.keys` | `application/octet-stream` |

5. Verify health, CORS and rejection of oversized and unauthorized posts.
   Set only the public HTTPS Worker origin, Turnstile site key and enabled
   flag in the demo config. Keep `ALLOW_LOCAL_DEV` unset in production.
   Local testing uses `ALLOW_LOCAL_DEV=1` and
   `/demo/?submitApi=http://127.0.0.1:8787` on a loopback site with mock
   upstreams. The query parameter has no effect on the public site.

## Protocol and limits

All paths start with `/api/v1/`. Responses are private and uncached.

* `GET health` reports service version 1.0.0. `GET session` reports the
  signed-in public profile or an anonymous session.
* `GET auth/github/start?mode=popup|redirect&return_to=...` requests an
  empty scope. `GET auth/github/callback` verifies signed state and the
  browser's PKCE verifier. Accounts must be at least 14 days old. A secure,
  partitioned cookie lasts seven days. A 15-minute bearer token bridges
  browsers that block or partition the cookie, via origin-checked popup
  messaging or the return URL fragment. On a cross-site deployment, expect
  to sign in again after the bearer expires. Only the pending report and picker state need to
  survive navigation. The demo removes the fragment before analytics.
* `POST challenge` accepts `datasetId`, `presetId` and `turnstileToken`.
  A successful hostname-bound check issues a signed three-minute nonce,
  shuffle seed and 16 indices. D1 allows ten challenges per rolling minute
  for a salted IP digest. The raw address is never written to D1 or Git.
* `POST submit` accepts the closed report assembled in `ph-benchmark.js`,
  the challenge token, checksum, slots and SHA-256 digest of the exact
  preview. The client sends the last 15 CSV fields per measurement. The
  server reconstructs the first four from validated metadata. The community
  CSV names the AOT and generic tiers `AOT_WASM_SIMD128` and
  `Generic_WASM_Chm01`. Both POST routes require a signed session, allowed
  origin and JSON body of at most 32,768 bytes.
* Only Standard and Thorough on the two bundled datasets qualify. The Worker
  rebuilds single tables from seeds. At isolate startup it also reconstructs
  every deterministic sweep candidate from the SDK seed catalog. Cache hits
  require an exact dataset, hash, layout, bank sizes and five seed words.
  Each submission verifies every table against every canonical key. The
  Worker independently computes the 1,024-query checksum and all probes.
  D1 spends the nonce once and limits publication attempts per GitHub ID
  to four per rolling hour and ten per rolling day.
* After an interactive run, the demo times 16 new passes totaling at least
  250 ms. The Worker requires 200 ms elapsed since challenge issuance.
  A suite started after issuance instead requires at least 70% of the
  claimed timed window. Throughput and dependent latency have separate
  floors. These are plausibility checks. The additive checksum is invariant
  under permutation, and slots follow canonical key order. Neither proves
  hardware identity or timing accuracy. Maintainers review self-reported
  timings and device advisories.

A D1 lease serializes submissions by immutable GitHub ID and device slug.
Only `wasm-submit/<login>--<device>` refs can change. The bot parents each
commit on current main and retains other pending runs. For an existing
branch it also parents the commit on the checked tip and permits only
fast-forward updates. It writes only
`submission.json`, `wasm_environment.json` and `results.csv` under
`data-wasm/<device>/<login>/<YYYYMMDD-os-engine-shortsha>/`. Resubmitting
the same pending configuration replaces it. A different configuration at
the same run path returns `409 run_conflict`. A merged run, unrecognized branch tip
or unresolved ownership conflict returns a conflict instead of overwriting
published data. D1 records the proposed commit before writing the ref, so
a retry can recognize either tip if GitHub's response was lost. Retry
transient failures with a fresh challenge.
