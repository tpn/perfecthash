---
name: perfecthash-release-engineering
description: Cut, validate, publish, or document PerfectHash releases. Use when working on `CITATION.cff`, `scripts/save_software_heritage.py`, `ci/cut-release.sh`, `.github/workflows/release.yml`, `docs/release-process.md`, `ci/README.md`, `RELEASE-NOTES.md`, or `agents/RELEASE-ENGINEERING-*`, or when the user asks to prepare a release tag, dry-run a release, audit release automation, or update release-process documentation.
---

# PerfectHash Release Engineering

## Overview

Use this skill for tag-driven PerfectHash releases and the repo files that define them. The release source of truth is the git tag (`vX.Y.Z`), and the preferred maintainer entry point is `ci/cut-release.sh`.

Primary repo files:
- `CITATION.cff`
- `scripts/save_software_heritage.py`
- `ci/cut-release.sh`
- `ci/release-linux.sh`
- `ci/release-macos.sh`
- `ci/release-windows.ps1`
- `.github/workflows/release.yml`
- `docs/release-process.md`
- `ci/README.md`
- `RELEASE-NOTES.md`
- `agents/RELEASE-ENGINEERING-NOTES.md`
- `agents/RELEASE-ENGINEERING-TODO.md`
- `agents/RELEASE-ENGINEERING-LOG.md`

## Release Workflow

1. Check repository state first.
   - Prefer a clean working tree before cutting a release.
   - If the tree is dirty, do not cut a real tag unless the user explicitly wants a dirty-tree release.
2. Check `RELEASE-NOTES.md`.
   - Ensure `Unreleased` reflects what is actually being shipped.
3. Before tagging, set `version` in `CITATION.cff` to `X.Y.Z` (without the
   leading `v`) and `date-released` to the tagger's local date (`YYYY-MM-DD`).
   Remove the previous release's SWHID and omit `identifiers` if empty.
   The new tag's identifier is only available after tagging.
   Install `cffconvert` in a virtual environment with
   `python -m pip install cffconvert` if needed. Run `cffconvert --validate`
   and commit the metadata with the release notes.
4. Dry-run the cut helper when validating mechanics.

```bash
ci/cut-release.sh --version X.Y.Z --dry-run
```

5. For a real release, merge the citation and release notes into the public
   default branch first. The cut helper pushes only the tag. Fetch the branch
   and confirm that `HEAD` is the intended published release commit.
   Compare `date-released` with the tagger's local date (`date +%F`) just
   before cutting. If they differ, correct and publish the metadata first.

```bash
ci/cut-release.sh --version X.Y.Z --push
```

6. Check `date-released` against
   `git for-each-ref --format='%(taggerdate:short)' refs/tags/vX.Y.Z`.
   After tag push, rely on `.github/workflows/release.yml` for the
   cross-platform build and GitHub release publication.
   - For the `full` profile, this now includes bundled standalone Python wheels.
7. Once the tag is public, archive it with Software Heritage. If the public
   Git URL differs from `https://github.com/tpn/perfecthash`, pass
   `--origin URL` to both commands.
   - Run `python3 scripts/save_software_heritage.py --save` and keep the
     JSON receipt.
   - Run `python3 scripts/save_software_heritage.py --status` and match the
     receipt's `id`. Wait for `save_task_status: succeeded` and
     `visit_status: full`.
   - Open the returned `snapshot_url` with
     `?branches_from=refs/tags/vX.Y.Z&branches_count=1` appended. Check that
     `branches` contains that exact ref and its `target` matches
     `git rev-parse refs/tags/vX.Y.Z` (the annotated tag object).
   - Record the verified `snapshot_swhid` with the receipt. Publish the
     release identifier `swh:1:rel:<tag object ID>` in the GitHub release
     notes. Add it to `CITATION.cff` under `identifiers` as `type: swh`
     on the default branch only while it still describes this version.
     Validate the update with `cffconvert --validate`. Leave the tag intact.
   - The README example is pinned to an archived release. When choosing a
     newer example, update its version, year, link and SWHID together.
8. Record significant release-engineering changes in `agents/RELEASE-ENGINEERING-LOG.md` and keep `agents/RELEASE-ENGINEERING-TODO.md` synchronized.

## Guardrails

- Do not invent release versions. Base them on the existing tag series and explain the chosen increment.
- Reserve patch (`X.Y.Z`) bumps for release-oriented non-functional fixes only. Use a minor or major bump when the shipped change is functional, feature-bearing, or otherwise user-visible.
- Do not push a tag that already exists locally or remotely.
- Do not bypass the clean-tree guard with `--allow-dirty` unless the user explicitly approves that release policy.
- Derive build versions from tags. Keep the manual version update in
  `CITATION.cff` limited to citation metadata.
- Treat GitHub release publication and Anaconda/conda publication as related but separate flows.

## Validation

Use these checks after release-related edits:

```bash
bash -n ci/cut-release.sh
ruby -ryaml -e 'YAML.load_file(".github/workflows/release.yml") && puts("ok")'
```

If the task is release planning rather than an actual cut:

```bash
git describe --tags --abbrev=0 --match 'v[0-9]*'
ci/cut-release.sh --version X.Y.Z --dry-run
```

If release docs changed, re-read:
- `docs/release-process.md`
- `ci/README.md`
- `RELEASE-NOTES.md`

If Python release packaging changed, also validate:

```bash
env -u PYTHONPATH uv build --out-dir build/python-dist-check
python scripts/build-python-release.py \
  --version X.Y.Z \
  --native-root build/python-prefix \
  --dist-dir build/python-dist-bundled \
  --smoke-test-wheel
```

## Documentation Rules

- Update `RELEASE-NOTES.md` for any shipped release-behavior, CI/CD, packaging, or artifact-layout changes.
- Keep `agents/RELEASE-ENGINEERING-NOTES.md`, `agents/RELEASE-ENGINEERING-TODO.md`, and `agents/RELEASE-ENGINEERING-LOG.md` aligned with completed work.
- Keep examples in docs consistent with current profile names:
  - `full`
  - `online-rawdog-jit`
  - `online-rawdog-and-llvm-jit`
  - `online-llvm-jit`

## Conda Interaction

The release flow now overlaps with conda packaging:
- tag pushes can trigger `.github/workflows/conda-package.yml`
- tag-triggered conda builds use release tarball URL + SHA256
- conda-forge publication still requires separate feedstock governance

For conda build/upload/bootstrap work, use `skills/perfecthash-conda-packaging/SKILL.md` instead of expanding this skill.
