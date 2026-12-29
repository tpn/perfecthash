# Contributing to PerfectHash

**We welcome and encourage AI-agent and LLM-assisted contributions.**
Bring a small fix, a workload that exposes a problem, or an example that
makes the next reader's first table easier to build. Review the whole diff,
verify the result and tell us which platforms and tests you actually ran.

Start with [AGENTS.md](AGENTS.md) for repository conventions. The
[agent guide](https://perfecthash.trent.me/api/agent-guide/) covers
automation, and [llms.txt](https://perfecthash.trent.me/llms.txt) indexes
the documentation for tools that can read it directly.

## Make the change easy to verify

- Work on a focused branch from `main`. Describe the problem and link
  the issue or a small input that reproduces it.
- Include a regression test with a bug fix. For a lookup change, check
  member slots against a reference and exercise misses on the exact path.
- For performance work, compare the same workload before and after.
  Include the commands, hardware, build settings and
  [benchmark details](CITATION.md#reproducing-a-benchmark).
- Follow Cutler Normal Form in C, headers, generated C and CUDA kernels.
  Keep build manifests, embedded help and public API docs in sync.
  Use the [generated file checklist](skills/add-new-file/SKILL.md)
  when adding an output.

## Run the checks

From the repository root, start with the preflight checks.

```sh
uv run ph dev lint
uv run ph docs check-api --strict
```

Run the tests for the affected components. For guide changes, also run
`uv run ph docs build` and `uv run ph docs check`. See the
[Developer Guide](https://perfecthash.trent.me/developer-guide/) for setup and
[Testing and Release](https://perfecthash.trent.me/developer-guide/testing-and-release/)
for platform checks, test suites and the review process.

## Open a pull request

Explain what changed and why. Include reproduction steps, the commands
you ran, any skips and the platforms still needing coverage. Keep commit
messages within 72 columns and follow the [CI runs](https://github.com/tpn/perfecthash/actions).

For a personal fork, please leave **Allow edits from maintainers**
enabled so a maintainer can rebase or push small fixes directly to your
branch and land the change faster. Organization forks lack this option.

If your fork contains Actions workflows, read
[GitHub's permissions notice](https://docs.github.com/en/pull-requests/how-tos/work-with-forks/allowing-changes-to-a-pull-request-branch-created-from-a-fork).
Workflow edits could expose fork secrets or grant access to other branches.
Leave the box unchecked if you prefer to apply the changes yourself.

## Versioning and licensing

Starting with 1.0, the stable public interfaces follow
[Semantic Versioning](https://semver.org/).

- A patch (`1.0.Z`) covers backward-compatible bug, packaging and documentation fixes.
- A minor release (`1.Y.0`) adds features and other backward-compatible user-visible functionality.
- A major release (`2.0.0`) is required for breaking changes to the stable API or ABI.

Use [Apache-2.0](LICENSE) for new project code. Add a copyright notice
and an Apache-2.0 SPDX header. Preserve [third-party notices](THIRD-PARTY-NOTICES.md)
and follow the terms in each imported file.
