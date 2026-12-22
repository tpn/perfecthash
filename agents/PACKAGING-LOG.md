# Packaging Log

## 2026-12-21
- Aligned the Linux recipes and included the Python installation script
  in the staged payload. Checked all six output names, native plugin
  selection and the unbundled Python dependency on the exact full build.
- Added installed-wheel checks for the bundled distribution and documented
  the release platform tags and conda-forge bootstrap status.

## 2026-03-01
- Created packaging ledgers:
  - `agents/PACKAGING-NOTES.md`
  - `agents/PACKAGING-TODO.md`
  - `agents/PACKAGING-LOG.md`
- Audited current repository state for packaging automation:
  - Existing tag-driven release pipeline (`ci/cut-release.sh`, `.github/workflows/release.yml`).
  - Existing local conda recipe/workflow (`conda/recipe`, `.github/workflows/conda-package.yml`).
  - Existing Python packaging baseline (`python/pyproject.toml`, `python/setup.py`).
- Confirmed current conda recipe limitations relevant to conda-forge:
  - Linux-focused validation path.
  - Single-profile-per-run behavior.
  - No feedstock integration yet.
- Researched conda-forge maintainer docs and captured constraints:
  - staged-recipes bootstrap requirement for new packages,
  - feedstock-centric CI/publication model,
  - bot-driven update and automerge capabilities.
- Captured recommended automation architecture in notes:
  - bot-managed feedstock version bump + automerge as default no-secret steady state,
  - optional upstream-driven feedstock PR automation as fallback.
- Drafted profile permutation packaging strategy:
  - single feedstock, multi-output profile packages,
  - default meta-package selection decision left explicit in TODO.
- Added follow-on pip roadmap:
  - metadata normalization,
  - trusted publishing,
  - wheel strategy alignment with profile model.
- Finalized key implementation decisions with maintainer:
  - `perfecthash` default package should map to `full`.
  - rollout starts with Linux only.
- Implemented Linux-first multi-output conda recipe in `conda/recipe/meta.yaml`:
  - `perfecthash-online-rawdog-jit`
  - `perfecthash-online-rawdog-and-llvm-jit`
  - `perfecthash-online-llvm-jit`
  - `perfecthash-full`
  - `perfecthash` meta package depending on `perfecthash-full`
- Refactored conda recipe build script:
  - hardened profile validation in `conda/recipe/build.sh`
  - isolated build directories per profile to avoid cross-profile CMake cache leakage.
- Updated `.github/workflows/conda-package.yml`:
  - added tag push trigger (`v*`)
  - removed single-profile dispatch model
  - builds Linux multi-output recipe and uploads artifacts
  - tag-triggered runs now resolve GitHub release tarball URL + SHA256 and build from archive source
  - upload now defaults to org channel target `--user perfecthash --label main --skip-existing`
  - retained optional maintainer-channel Anaconda upload (explicitly not conda-forge).
- Added packaging runbook:
  - `docs/packaging.md` with one-time conda-forge maintainer actions and recurring automation flow.
- Updated release documentation:
  - `docs/release-process.md` conda section now reflects multi-output Linux-first packaging.
  - `ci/README.md` now documents conda-package workflow behavior and output package set.
- Validation:
  - `bash -n conda/recipe/build.sh` passed.
  - workflow YAML parse check passed.
  - `conda build conda/recipe --output` now succeeds and emits all expected Linux outputs.
- Added repo-local release skill and wired discovery hint:
  - `skills/perfecthash-release-engineering/SKILL.md`
  - `skills/perfecthash-release-engineering/agents/openai.yaml`
  - `AGENTS.md` now points to both conda packaging and release-engineering skills.
- Ran a real Linux org-channel packaging cycle for version `0.71.1` without cutting a git tag:
  - did not tag because the working tree is dirty and `ci/cut-release.sh` correctly guards against that by default.
  - local multi-output `conda build` completed successfully after adding explicit output file capture.
  - local `file://` smoke install for `perfecthash` passed.
  - uploaded successfully to `anaconda.org/perfecthash`:
    - `perfecthash`
    - `perfecthash-full`
    - `perfecthash-online-llvm-jit`
    - `perfecthash-online-rawdog-and-llvm-jit`
    - `perfecthash-online-rawdog-jit`
  - remote smoke install from `-c perfecthash -c conda-forge perfecthash` passed.
- Important follow-on issues identified during the real run:
  - conda package version `0.71.1` does not yet propagate to the internal CMake/binary version, which still reports `0.71.0.dirty`.
  - output packages intentionally overlap on installed headers/CMake config and most runtime artifacts; they should be treated as mutually exclusive profile variants and should not be co-installed together.
- Refactored the public install/include surface to use `include/PerfectHash/`:
  - moved installed public headers under `include/PerfectHash/`
  - updated repo consumers/examples/tests to include headers via `<PerfectHash/...>`
  - updated build/project metadata for moved public headers
  - retained standalone/generated compiled-table output behavior separately from the installed library surface.
- Fixed conda version propagation:
  - `conda/recipe/meta.yaml` now exports `PERFECTHASH_VERSION_OVERRIDE={{ version }}` per output.
  - `conda/recipe/build.sh` now honors `PERFECTHASH_VERSION_OVERRIDE` before fallback envs.
- Validated include-surface refactor locally:
  - top-level configure for `build-include-layout` succeeded.
  - targeted build of `PerfectHashOnlineCore`, `PerfectHashCreateExe`, and `perfecthash_unit_tests` succeeded.
  - `ctest --test-dir build-include-layout -R '^perfecthash.fast.unit$'` passed.
- Revalidated Linux conda packaging locally for `0.71.2`:
  - CMake/binary version now reports `PerfectHash version: 0.71.2 (source: override, semver: 0.71.2)`.
  - all package self-tests passed against `include/PerfectHash/PerfectHash.h`.
  - local `file://` smoke install of `perfecthash` passed.
- Published and validated updated org-channel artifacts for `0.71.2`:
  - uploaded `perfecthash`, `perfecthash-full`, `perfecthash-online-llvm-jit`, `perfecthash-online-rawdog-and-llvm-jit`, and `perfecthash-online-rawdog-jit`.
  - remote smoke install from `-c perfecthash -c conda-forge perfecthash` passed with the new include layout.
- Current residual packaging caveat:
  - profile outputs are now solver-mutually-exclusive, but conda-build still warns about overlapping installed files because the variants intentionally ship different contents at the same paths.

## 2026-03-20
- Prepared a staged-recipes-specific snapshot of the current conda recipe under:
  - `conda/staged-recipes/recipes/perfecthash/meta.yaml`
  - `conda/staged-recipes/recipes/perfecthash/build.sh`
  - `conda/staged-recipes/recipes/perfecthash/build-python.sh`
- Chose `package.name: perfecthash` plus `extra.feedstock-name: perfecthash` for
  the staged-recipes submission so the resulting feedstock name is unambiguous.
- Pinned the staged-recipes source tarball to upstream release `v0.73.0` with
  SHA256:
  - `dd5045adddb8e0ce1d2fdd13ffa0a10839e435eeb66c0c68c82bef3f4d98d293`
- Opened conda-forge staged-recipes PR:
  - `https://github.com/conda-forge/staged-recipes/pull/32589`
- Added review-team ping comment:
  - `https://github.com/conda-forge/staged-recipes/pull/32589#issuecomment-4059240693`
- Addressed initial staged-recipes lint feedback on the PR branch:
  - added `extra.feedstock-name`
  - moved package description under `about`
  - added `{{ stdlib("c") }}` to compiler-using outputs
  - corrected the Python `dist-info` glob for the renamed PyPI distribution
    (`tpn-perfecthash`)
- Current staged-recipes PR status:
  - open and waiting on conda-forge CI/review

## 2026-03-13
- Added PyPI/TestPyPI trusted publishing integration to `.github/workflows/release.yml`:
  - switched workflow default permissions to `contents: read`
  - scoped GitHub release creation to a dedicated job with `contents: write`
  - added `publish-testpypi` job using GitHub OIDC + `pypa/gh-action-pypi-publish`
  - added `publish-pypi` job gated behind successful TestPyPI publication
  - both publish jobs now collect and validate bundled wheels with `twine check`
- Chose wheel-only index publication for the first PyPI rollout:
  - local bundled wheel build succeeded from `build/python-prefix`
  - local wheel smoke test passed
  - local `twine check` passed for both wheel and sdist metadata
  - local install from the current sdist built a pure wheel without native artifacts
  - runtime smoke from that sdist install failed with `OnlineLibraryNotFoundError`
- Updated packaging/release docs:
  - documented one-time GitHub environment + PyPI/TestPyPI trusted publisher setup
  - documented that PyPI/TestPyPI publication currently excludes the sdist
- Renamed the published Python distribution to `tpn-perfecthash` after PyPI
  name reservation rejected `perfecthash` on the real index:
  - kept the import package as `perfecthash`
  - updated wheel artifact detection and runtime metadata lookup
  - updated conda recipe `dist-info` capture globs to the normalized wheel name
