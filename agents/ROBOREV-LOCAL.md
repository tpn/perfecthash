# Local Roborev Workflow For PerfectHash

Check the current clone with `git config --get core.hooksPath` and
`roborev status`. For setup and agent checks, follow
`agents/ROBOREV-BOOTSTRAP.md`.

## Defaults in `.roborev.toml` and `.githooks`

- The post-commit hook queues one review per commit.
- The normal queued review path prefers `claude-code` with `codex` as backup.
- `codex` is the default fixer/refiner agent.

Run the two-agent matrix separately before each push or PR update.

## Standard Commands

Automatic review loop:

```bash
roborev wait
roborev show HEAD
```

Explicit commit-level matrix gate:

```bash
scripts/roborev-matrix-review.sh HEAD^..HEAD
```

Explicit branch-level gate against the merge-base with the default branch:

```bash
scripts/roborev-matrix-review.sh
```

Stable synthesized review artifact:

```bash
.roborev/last-review.md
```

Useful supporting commands:

```bash
roborev status
roborev list
roborev fix --open
roborev refine --since HEAD~1
```
