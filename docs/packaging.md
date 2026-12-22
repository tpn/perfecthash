# PerfectHash Packaging

## Linux conda packages

`conda/recipe/` builds six outputs. Install `perfecthash` for the default pair
of `perfecthash-full` and `perfecthash-python`. The Python output uses the root
`pyproject.toml` and pins the exact native build. It installs `ph` and the
Python modules without a second copy of the native runtime.

The four native profiles share headers, libraries and CMake configuration
paths, so install only one in an environment.

| Native package | JIT backends |
| --- | --- |
| `perfecthash-full` | RawDog and LLVM, plus the CLI tools |
| `perfecthash-online-rawdog-jit` | RawDog only |
| `perfecthash-online-rawdog-and-llvm-jit` | RawDog and LLVM |
| `perfecthash-online-llvm-jit` | LLVM only |

Only LLVM-backed builds require `llvmdev` and `llvm`. The latter exports the
matching `libllvm` runtime dependency. Each native output uses the conda
toolchain's `CMAKE_ARGS`, disables `-march=native` and builds in its own
directory. The local variant file supplies a Linux 2.28 sysroot. Conda-forge
provides its own platform pins for staged recipes.

## Local checks and CI

Use a conda environment with `conda-build` and `conda-index` from conda-forge.
Run from the repository root.

```bash
conda build conda/recipe --output
conda build conda/staged-recipes/recipes/perfecthash \
  -m conda/recipe/conda_build_config.yaml --output
skills/perfecthash-conda-packaging/scripts/conda-cycle.sh
```

The local cycle defaults to the latest release version, builds all outputs,
indexes `conda/out` and smoke-tests a local `file://` install. Uploads require
an explicit opt-in. Package tests check the installed runtime, LLVM plugin
selection, CLI, Python version and batch lookup using `array('I')`.

`.github/workflows/conda-package.yml` runs on packaging pull requests, manual
dispatch and `v*` tag pushes. It compares both recipes' scripts, renders both
recipes and builds the local multi-output recipe. Pull requests and manual
runs use the checkout. Manual runs also test the pinned staged archive in a
separate output directory. Tag pushes fetch the corresponding GitHub archive
and supply its URL and SHA256 to the recipe. A failed download or checksum
calculation stops the build.

Only tag pushes can upload to Anaconda.org using `ANACONDA_API_TOKEN`.
The default target is `--user perfecthash --label main --skip-existing`.
Set the GitHub Actions variable `ANACONDA_UPLOAD_USER` to change the channel.

## GitHub release wheels

The `full` profile ships `tpn-perfecthash` wheels with the native libraries
and CLI under `perfecthash/_native/`. The import is `perfecthash`. The
`ctypes` interface is independent of the Python extension ABI, so the
interpreter and ABI fields are `py3-none`. Package metadata requires
Python 3.12 or later.

| Target | Wheel platform | Dependency repair |
| --- | --- | --- |
| Linux x86-64 and Arm64 | `manylinux_2_28_x86_64`, `manylinux_2_28_aarch64` | auditwheel |
| macOS 14+ Intel and Apple Silicon | `macosx_14_0_x86_64`, `macosx_14_0_arm64` | delocate |
| Windows x64 | `win_amd64` | delvewheel |

Linux wheels have their own build in the matching PyPA container. The
release tarball uses a separate host build. To reproduce the wheel check
on a Linux Docker host, run from a tagged checkout or use the latest tag
as a local test version.

```bash
version="$(git describe --tags --abbrev=0 --match 'v[0-9]*')"
output="$(mktemp -d)"
docker run --rm -v "$PWD:/src:ro" -w /src -v "$output:/work" \
  "quay.io/pypa/manylinux_2_28_$(uname -m)" \
  ci/build-manylinux-wheel.sh "$version" /work
ls "$output/dist"
```

The script compiles with host CPU tuning disabled, runs `auditwheel show`
before and after repair, and tests the installed wheel with pytest.
On macOS, set `MACOSX_DEPLOYMENT_TARGET=14.0` before native compilation
and packaging. On macOS and Windows, pass `--repair-wheel --smoke-test-wheel`
to `scripts/build-python-release.py` with the installed native prefix.
All three platforms verify the filename and internal wheel tag, install
in a fresh environment, exercise `ph --help` and `ph create --dry-run`,
launch the bundled native CLI and test native batch queries. Linux and
macOS builds require the LLVM plugin. The Windows build uses LLVM when
the native toolchain provides it. Each wheel must load any plugin included
in the native installation. The Windows check excludes build tools from
`PATH`. The Linux check creates a small table and verifies its CSV result.

Linux x86-64 also produces a source distribution for the GitHub release.
It requires a separately installed native runtime. Only repaired wheels
go to the Python indexes.

## PyPI / TestPyPI Trusted Publishing

The release workflow now has two Python publication jobs:

1. `publish-testpypi`
2. `publish-pypi`

Behavior:

- `publish-testpypi` runs for release tag pushes and for manual `workflow_dispatch`
  runs of the `full` profile.
- Manual builds require an explicit version (`vX.Y.Z` or `X.Y.Z`) so native
  archives and wheels share the same staging directory. Use a unique version
  for TestPyPI. Manually selecting a tag still uses the supplied version.
- Only release tag pushes create a GitHub release or run `publish-pypi`.
  The PyPI job requires `publish-testpypi` to succeed first.
- Both jobs publish bundled wheels only.
- `publish-pypi` uses the GitHub `pypi` environment; require manual approval on
  that environment.
- `publish-testpypi` uses the GitHub `testpypi` environment; manual approval is
  usually unnecessary there.

One-time maintainer setup:

1. Create a TestPyPI account if you do not already have one.
2. In GitHub repository settings, create environments named `testpypi` and
   `pypi`.
3. Add protection rules to `pypi` that require manual approval by trusted
   maintainers.
4. On PyPI, configure the trusted publisher for:
   - owner: `tpn`
   - repository: `perfecthash`
   - workflow file: `.github/workflows/release.yml`
   - environment: `pypi`
5. On TestPyPI, configure the trusted publisher for:
   - owner: `tpn`
   - repository: `perfecthash`
   - workflow file: `.github/workflows/release.yml`
   - environment: `testpypi`

Notes:

- PyPI and TestPyPI are separate services; a PyPI account/project does not
  automatically exist on TestPyPI.
- Use `tpn-perfecthash` on both services for the published project name.
- If you want TestPyPI to create the project on first publish, use a pending
  publisher there.
- No `PYPI_TOKEN` or `TEST_PYPI_TOKEN` secret is required with this setup.

## Conda-forge bootstrap

The self-contained snapshot in `conda/staged-recipes/recipes/perfecthash/`
targets the released `v0.74.0` archive. That release uses the
`tpn-perfecthash` distribution name expected by the Python metadata glob.
The archive also uses unguarded AVX2 and CRC intrinsics. Only the staged
Linux x86-64 recipe selects `x86_64-microarch-level 3` to compile that code
and require a compatible CPU at install time. Remove this requirement when
updating to a release that supports the generic x86-64 build. The checkout
recipe already uses the generic baseline.

This snapshot is separate from the
[existing staged-recipes submission](https://github.com/conda-forge/staged-recipes/pull/32589).

Before updating the submission, check its current status, refresh the version
and SHA256 against the intended release tarball, and build the staged recipe
with the same variant file as above, omitting `--output` and adding
`--no-anaconda-upload`. Include `meta.yaml`, `build.sh` and `build-python.sh`
together. Keep the six output names and the `perfecthash` feedstock name stable.

After staged-recipes merges, confirm maintainer access to the generated
feedstock. To opt into bot automerge, set `bot.automerge: true` in the
feedstock's `conda-forge.yml` and request
`@conda-forge-admin, please update automerge` on a feedstock PR.
Subsequent releases normally arrive as bot version-update PRs. Feedstock CI
builds and publishes to conda-forge independently of the Anaconda.org token.
