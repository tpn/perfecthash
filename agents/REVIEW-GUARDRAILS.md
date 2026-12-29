# Review guardrails

## Required checks

From the repository root, follow `agents/ROBOREV-PLAYBOOK.md`.
After each commit, wait for the queued review and inspect its findings.

```sh
roborev wait
roborev show HEAD
```

Run `scripts/roborev-matrix-review.sh HEAD^..HEAD` for an explicit two-agent
review of the last commit. Before each push or PR update, run
`scripts/roborev-matrix-review.sh` without arguments to review the whole
branch. Read `.roborev/last-review.md` after each matrix run.

## Three rounds per feature or PR

Count review and fix rounds across RoboRev, the matrix, Fable, Astra and
other reviewers together. Reviews are advisory. Fix concrete defects in
scope and rerun the affected checks. After three rounds, limit further fixes
to genuine high-severity correctness, crash, undefined behavior, ABI, build
or CI failures. Explain remaining medium and low findings in one or two
sentences in the PR description or work notes. Ask about ambiguous findings.

## Trusted local filesystem

CLIs, offline generators, CMake scripts, Python helpers, benchmarks and
examples run in a trusted local development environment. Treat adversarial
concurrent filesystem changes as outside that model. Avoid rollback state
machines, symlink or reparse-point pinning, ACL preservation, file leases and
Unicode path-folding tables for those scenarios.

## Check the size of each fix

Inspect `git diff --stat`, changed paths, dependencies and behavior against
the goal after every pass. Prefer ordinary error returns or existing attempt
and resize bounds over static proofs for expert flags such as `--Seeds`.
If a defensive wrapper outgrows the code it protects or generates secondary
findings of its own, restore the simple implementation and document its limits.
