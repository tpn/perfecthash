# Release guide

## Cut a release from 1.0.x

Publish the reviewed release commit on `main`, `1.0.x` or `release/1.0.x` first.
Pushes to these branches run the applicable Linux, macOS, Windows, Rust,
lint, UI and guide checks. Only pushes to `main` publish the guide.
Pull requests into these branches also run macOS CI.

Start with a clean checkout of the intended commit. Update `RELEASE-NOTES.md`
and the citation metadata before tagging. Check the version and local release
date in `CITATION.cff`. See [Cutting a release](https://perfecthash.trent.me/developer-guide/testing-and-release/#sec-testing-release) ([source](../docs/guide/developer-guide/testing-and-release/index.qmd)).

```bash
ci/cut-release.sh --version 1.0.0rc0 --branch 1.0.x --dry-run
ci/generate-release-notes.sh --tag v1.0.0rc0 --output /tmp/rc0.md
```

A dry run with `--branch` checks cached remote refs. Without it you can
preview commands offline. A real cut fetches branches and tags,
checks for tag collisions and verifies that `HEAD` matches the tip of the
specified remote branch (pass `--allow-non-tip` to tag an older reachable
ancestor commit). Without `--branch`, any of `main`, `X.Y.x` and
`release/X.Y.x` qualifies for version `X.Y.Z`. The default remote is `origin`.

Run each command separately when that release is ready. The helper generates
notes and an annotated tag. Omit `--push` to keep the tag local.

```bash
ci/cut-release.sh --version 1.0.0rc0 --branch 1.0.x --push
ci/cut-release.sh --version 1.0.0rc1 --branch 1.0.x --push
ci/cut-release.sh --version 1.0.0 --branch 1.0.x --push
```

Use `vX.Y.ZrcN` and `vX.Y.Z` for Git tags. The helpers accept an optional
`v`, two to four numeric components and an optional `rcN` suffix. Leading
zeros are invalid. For `v1.0.0rc0` the package and archive version is
`1.0.0rc0`, the numeric CMake version is `1.0.0` and SemVer is `1.0.0-rc.0`.
The full version goes to the CMake override so native metadata retains the RC.

## GitHub Actions

[release.yml](../.github/workflows/release.yml) verifies the tag commit
against the published branches and prepares the notes before publication.
A tag push builds the `full` profile across Linux, macOS and Windows.
On Linux (`x86_64` and `arm64`) and Windows (`x86_64`), `full`-profile
release jobs install pinned CUDA 13.5.1 build redistributables via
`ci/install-cuda-redist.py` and build with `PERFECTHASH_USE_CUDA=ON` and
`PERFECTHASH_STATIC_CUDART=ON`. The [Python wheels](https://perfecthash.trent.me/developer-guide/testing-and-release/#sec-testing-wheels) are repaired
and tested separately. Linux builds manylinux 2.28 wheels and an x86_64
source distribution. All three platforms extract their full native archives
and run a small solve with the packaged CLI.

The wheels go to TestPyPI, then PyPI. GitHub Release creation requires
successful PyPI publication. Candidates are marked as prereleases and
excluded from Latest. A final release becomes Latest. If only the GitHub
step fails, rerun the failed job to reuse the published build's artifacts.
A manual `full` run can publish to TestPyPI. Manual runs never publish to
production PyPI or create a GitHub Release.

Manual runs of `online-llvm-jit` and `online-rawdog-and-llvm-jit` require
LLVM 15 or newer development files on every runner. The Windows x64 job
does not provision an LLVM SDK. If CMake cannot find one, configuration
stops before an incomplete archive can be produced. Use `online-rawdog-jit`
for a runtime without LLVM. The native `full` CMake profile can build
without LLVM. The Linux and macOS release wheel jobs require the LLVM
plugin and check for it before packaging.

Use `## v1.0.0rc0`, `## v1.0.0 - YYYY-MM-DD` or `## 1.0.0` headings for
curated notes. Missing sections fall back to `## Unreleased`. The first RC
and final compare against the previous stable release. Later candidates
compare against the previous RC and also link to the cumulative changes.
The generator keeps the body below 60,000 bytes. It omits the commit list
above 75 commits or when space runs out. Oversized curated sections get a
link to the tagged notes. Without an explicit version, an untagged checkout
produces Unreleased notes through HEAD.

## Conda

[conda-package.yml](../.github/workflows/conda-package.yml) builds and tests
the Linux recipe on relevant pull requests, manual runs and release tags.
It retains the multi-output packages as workflow artifacts. Tag builds run
`git archive` on the verified commit and pass its SHA-256 to the recipe.
Tag uploads to Anaconda.org require `ANACONDA_API_TOKEN` and use
`ANACONDA_UPLOAD_USER` (default `perfecthash`). This runs independently of
PyPI and conda-forge.

Candidates upload to `--label rc` and stable versions to `--label main`.
The local helper derives the same label and rejects mismatches.

```bash
skills/perfecthash-conda-packaging/scripts/conda-cycle.sh \
  --version 1.0.0rc0 --label rc --upload --remote-test --dry-run
conda create -n ph-rc -c perfecthash/label/rc -c conda-forge perfecthash==1.0.0rc0
```

## npm and crates.io (OIDC Trusted Publishing)

[publish-npm.yml](../.github/workflows/publish-npm.yml) and
[publish-crates.yml](../.github/workflows/publish-crates.yml) verify package
tarballs on relevant pull requests and manual runs, and publish via GitHub
Actions OIDC Trusted Publishing on `v*` release tags (or explicit
`workflow_dispatch` runs with `publish=true` on a tagged release commit).

- **npm (`perfecthash`, environment `npm`)**: Maps `v1.0.0rc0` to SemVer
  `1.0.0-rc.0` with `--tag next`, and stable `v1.0.0` to `1.0.0` with
  `--tag latest` (or `--tag release-X.Y` when a newer stable minor/major
  series already owns `latest`), publishing the verified tarball via
  `npm publish --provenance --access public` (`npm >= 11.5.1`).
- **crates.io (`perfecthash-sys` and `perfecthash`, environment `crates-io`)**:
  Stages native C sources via `python3 rust/scripts/stage-vendor.py`, derives
  `<workspace_version>-rc.<N>` on release candidates (for example `0.1.0-rc.0`
  from `v1.0.0rc0`) and `<workspace_version>` on stable tags (`0.1.0` from
  `v1.0.0`), exchanges an OIDC token via `rust-lang/crates-io-auth-action`, and
  publishes `perfecthash-sys` followed by `perfecthash` once the sparse index
  updates. Both workflows skip versions that are already published and use a
  per-registry publish concurrency group (`cancel-in-progress: false`); if
  multiple tags queue behind an unapproved environment gate and GitHub
  supersedes an intermediate pending run, re-dispatch that tag via
  `workflow_dispatch` with `publish=true`.

## Build and verify native archives

`full` includes the CLI and online/JIT targets. Smaller profiles are
`online-rawdog-jit`, `online-rawdog-and-llvm-jit` and `online-llvm-jit`.
Use `--version`, `-ReleaseVersion` or `RELEASE_VERSION` to override Git
version detection. Use `--dry-run` or `-DryRun` to preview the build.

```bash
ci/release-linux.sh --profile full --clean
ci/release-macos.sh --profile online-rawdog-jit --arch arm64 --clean
```

```powershell
pwsh -File ci/release-windows.ps1 -BuildProfile full -Clean -SmokeTest
```

Linux and macOS default to `PERFECTHASH_ENABLE_NATIVE_ARCH=OFF`. Linux
packaging requires `patchelf`. Both platforms remove host runtime search
paths from the staged copies, keeping the install tree available for wheel
repair. Dynamic LLVM builds require a compatible `libLLVM` on the target
system's library search path unless repaired into a wheel. CUDA-enabled
`full` archives and wheels link `cudart_static` into `PerfectHashCuda` and
load the NVIDIA driver (`libcuda.so.1` / `nvcuda.dll`) lazily at run time,
so CPU paths run without a GPU driver while GPU features require a
compatible NVIDIA driver and GPU.

The release drivers use Python 3 to check staging paths. Pass a dedicated
staging directory with `--stage-dir` or `-StageDir`, separate from the build,
install and distribution directories. Only the package folder inside it is
replaced. You can also specify the exact package folder. Cleaning removes
default build, install and distribution directories for the selected steps.

Each archive extracts into one folder matching its filename without
`.tar.gz` or `.zip`. Download the matching `.sha256` file alongside it.

```bash
sha256sum --check perfecthash-1.0.0-full-linux-x86_64.tar.gz.sha256
tar -xzf perfecthash-1.0.0-full-linux-x86_64.tar.gz
```

Run `ci/test-release.sh` on Linux to test release mechanics using a
temporary Git repository and local remote.
