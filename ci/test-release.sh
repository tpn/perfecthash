#!/usr/bin/env bash
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Exercise actual tag creation and pushes only against disposable repositories.
cd "$(dirname "$0")/.."
source ci/release-common.sh
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE ANACONDA_API_TOKEN CONDA_UPLOAD_LABEL
unset GITHUB_REF_NAME GITHUB_REF_TYPE
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export GITHUB_REPOSITORY=example/test

expect_failure() {
  if "$@" > "$scratch/errors" 2>&1; then
    ph_die "unexpected success: $*"
  fi
}

# Exercise the standalone generator used by native release builds.
(
  root="$scratch/source"
  generator=python/perfecthash/dev/codegen.py
  mkdir -p "$root/$(dirname "$generator")" "$scratch/source-other"
  cp "$generator" "$root/$generator"
  cd "$root"
  echo data > blob.bin
  ln -s ../source-other outside
  python3 -I -S "$generator" gen-message-table --input blob.bin --output-c message.c
  [[ -s message.c && -s message.h ]]
  ln -s message.h alias.h
  python3 -I -S "$generator" gen-message-table --input blob.bin --output-c alias.c
  grep -Fxq '#include "alias.h"' alias.c
  expect_failure python3 -I -S "$generator" gen-message-table --input blob.bin \
    --output-c should-not-exist.c --output-h ../source-other/header.h
  expect_failure python3 -I -S "$generator" gen-rawdog-header --input blob.bin \
    --output outside/raw.h --symbol Test
  echo fixture > outside/input.bin
  expect_failure python3 -I -S "$generator" gen-rawdog-header \
    --input "$scratch/source-other/input.bin" --output raw.h --symbol Test
  [[ ! -e should-not-exist.c && ! -e outside/header.h && ! -e outside/raw.h && ! -e raw.h ]]
)

parse_release_version v1.0.0rc0
[[ "$version $cmake_version $semver $is_prerelease $conda_label" == "1.0.0rc0 1.0.0 1.0.0-rc.0 true rc" ]]
parse_release_version 1.0.0
[[ "$semver $is_prerelease $conda_label" == "1.0.0 false main" ]]
parse_release_version 1.0
parse_release_version 1.0.0.1rc12
for bad in 1 01.0.0 v1.00.0 1.0.0rc00 1.0.0RC1 1.0.0rc 1.0.0-rc.0 vv1.0 1.0.0.0.0; do
  [[ ! "$bad" =~ $PH_VERSION_PATTERN ]]
  expect_failure ci/cut-release.sh --version "$bad" --dry-run
  grep -q 'invalid version' "$scratch/errors"
done

cycle=skills/perfecthash-conda-packaging/scripts/conda-cycle.sh
"$cycle" --version v1.0.0rc1 --upload --remote-test --dry-run > "$scratch/conda"
grep -q -- '--label rc ' "$scratch/conda"
grep -q '/label/rc ' "$scratch/conda"
"$cycle" --version 1.0.0 --upload --dry-run > "$scratch/conda"
grep -q -- '--label main ' "$scratch/conda"
expect_failure "$cycle" --version 1.0.0rc0 --label main --dry-run
expect_failure "$cycle" --version 1.0.0 --upload --skip-build --skip-local-test
grep -q 'ANACONDA_API_TOKEN' "$scratch/errors"

# Exercise the actual upload filter in a mixed RC/stable output directory.
mkdir -p "$scratch/bin" "$scratch/packages/linux-64"
cat > "$scratch/bin/anaconda" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$@"
STUB
chmod +x "$scratch/bin/anaconda"
touch "$scratch/packages/linux-64"/perfecthash{,-full}-{1.0.0rc0,1.0.0}-0.{conda,tar.bz2}
for candidate in 1.0.0rc0 1.0.0; do
  PATH="$scratch/bin:$PATH" ANACONDA_API_TOKEN=unused "$cycle" \
    --output-folder "$scratch/packages" --version "$candidate" \
    --upload --skip-build --skip-local-test > "$scratch/upload"
  grep '^/' "$scratch/upload" | sort > "$scratch/actual"
  printf '%s\n' "$scratch/packages/linux-64"/perfecthash{,-full}-"$candidate"-0.{conda,tar.bz2} |
    sort > "$scratch/expected"
  diff -u "$scratch/expected" "$scratch/actual"
done

echo archive > "$scratch/example.tar.gz"
ph_write_sha256 "$scratch/example.tar.gz"
mkdir "$scratch/download"
mv "$scratch"/example.tar.gz* "$scratch/download/"
(cd "$scratch/download" && sha256sum --check example.tar.gz.sha256)

# Exercise five-platform wheel collection and rejection paths.
(
  w_in="$scratch/wheels-in"
  w_out="$scratch/wheels-out"
  mkdir -p "$w_in/a" "$w_in/b"
  for tag in \
    py3-none-manylinux_2_28_x86_64 \
    py3-none-manylinux_2_28_aarch64 \
    py3-none-macosx_14_0_arm64 \
    py3-none-macosx_14_0_x86_64 \
    py3-none-win_amd64; do
    touch "$w_in/a/tpn_perfecthash-1.0.0rc1-$tag.whl"
  done
  python3 ci/collect-wheels.py 1.0.0rc1 "$w_in" "$w_out"
  [[ "$(find "$w_out" -maxdepth 1 -name '*.whl' | wc -l)" -eq 5 ]]

  expect_failure python3 ci/collect-wheels.py 1.0.0rc0 "$w_in" "$scratch/w-bad-ver"
  grep -q 'Unexpected wheel version' "$scratch/errors"

  touch "$w_in/b/tpn_perfecthash-1.0.0rc1-py3-none-win_amd64.whl"
  expect_failure python3 ci/collect-wheels.py 1.0.0rc1 "$w_in" "$scratch/w-dup"
  grep -q 'Duplicate wheel filename' "$scratch/errors"
  rm "$w_in/b/tpn_perfecthash-1.0.0rc1-py3-none-win_amd64.whl"

  rm "$w_in/a/tpn_perfecthash-1.0.0rc1-py3-none-win_amd64.whl"
  expect_failure python3 ci/collect-wheels.py 1.0.0rc1 "$w_in" "$scratch/w-missing"
  grep -q "missing:.*'win_amd64'" "$scratch/errors"
)

git init -q --bare "$scratch/origin"
git init -q -b main "$scratch/repo"
mkdir "$scratch/repo/ci"
cp ci/{cut-release,release-common,generate-release-notes,release-linux,release-macos}.sh \
  ci/{collect-wheels,release-stage}.py ci/release-windows.ps1 "$scratch/repo/ci/"
cd "$scratch/repo"
printf 'set(PERFECTHASH_FALLBACK_VERSION "1.0.0")\n' > CMakeLists.txt
(
  unset RELEASE_VERSION
  source ci/release-common.sh
  [[ "$(ph_guess_version)" == 1.0.0 ]]
)
# Package a fixture without compiling. Exercise real cleanup and archiving
# with a custom stage under the default output base, including --clean.
echo /out/ >> .git/info/exclude
(
  unset BUILD_DIR STAGE_DIR DRY_RUN SKIP_PACKAGE
  export PATH="$scratch/bin:$PATH" CMAKE_GENERATOR=Test
  export INSTALL_DIR="$scratch/install" DIST_DIR="$scratch/dist"
  mkdir -p "$INSTALL_DIR"
  touch "$INSTALL_DIR/payload"
  for tool in cmake patchelf; do
    printf '#!/usr/bin/env bash\nexit 0\n' > "$scratch/bin/$tool"
    chmod +x "$scratch/bin/$tool"
  done

  check_default_cleanup() {
    local base="$PWD/out/release/2.0.0/full/$1"
    shift
    mkdir -p "$base/build/prefix"
    touch "$base/build/prefix/keep"
    INSTALL_DIR="$base/build/prefix" expect_failure "$@"
    grep -q 'cleanup would remove the install directory' "$scratch/errors"
    [[ -f "$base/build/prefix/keep" ]]

    if [[ "$base/Build" -ef "$base/build" ]]; then
      INSTALL_DIR="$base/Build/prefix" expect_failure "$@"
      grep -q 'cleanup would remove the install directory' "$scratch/errors"
      [[ -f "$base/build/prefix/keep" ]]
    fi

    mv "$base" "$base-redirected"
    ln -s "$base-redirected" "$base"
    expect_failure "$@"
    grep -q 'refusing redirected cleanup directory' "$scratch/errors"
    [[ -f "$base-redirected/build/prefix/keep" ]]
  }

  for os in linux macos; do
    script="ci/release-$os.sh"
    expect_failure "$script" --dry-run --clean --version ../bad
    grep -q 'invalid version' "$scratch/errors"
    expect_failure "$script" --dry-run --version ''
    for unsafe in '' / "$HOME" "$PWD" "$INSTALL_DIR/sub" "$DIST_DIR" "$scratch"; do
      expect_failure "$script" --version 1.0.0 --dry-run --stage-dir "$unsafe"
    done

    platform="$os-$(uname -m)"
    platform="${platform/%aarch64/arm64}"
    check_default_cleanup "$platform" "$script" --version 2.0.0 --clean --skip-tests --skip-install
    base="$PWD/out/release/1.0.0/full/$platform"
    stage="$base/custom stageé"
    package="perfecthash-1.0.0-full-$platform"
    sibling="$base/custom stage/$package"
    mkdir -p "$stage/$package" "$sibling"
    touch "$sibling/keep" "$base/keep" "$stage/keep" "$stage/$package/stale"
    PYTHONIOENCODING=ascii:ignore "$script" --version v1.0.0 --stage-dir "$stage" \
      --clean --skip-tests --skip-install
    [[ -f "$sibling/keep" && -f "$stage/$package/payload" ]]
    [[ -f "$base/keep" && -f "$stage/keep" && ! -e "$stage/$package/stale" ]]
    tar -tzf "$DIST_DIR/$package.tar.gz" > "$scratch/contents"
    grep -Fxq "$package/payload" "$scratch/contents"
    expect_failure "$script" --version 1.0.0 --dry-run --stage-dir "$stage/$package" \
      --build-dir "$stage/$package/sub"
    ln -s "$INSTALL_DIR" "$stage/link"
    expect_failure "$script" --version 1.0.0 --dry-run --stage-dir "$stage/link"
    mkdir -p "$base/build"
    ln -s "$stage" "$base/build/link"
    expect_failure "$script" --version 1.0.0 --clean --dry-run --stage-dir "$base/build/link"
  done

  if command -v pwsh >/dev/null; then
    export PROCESSOR_ARCHITECTURE=AMD64
    win=(pwsh -NoProfile -File ci/release-windows.ps1)
    expect_failure "${win[@]}" -DryRun -Clean -ReleaseVersion ../bad
    expect_failure "${win[@]}" -DryRun -ReleaseVersion 1.0.0 -StageDir "$INSTALL_DIR"
    check_default_cleanup windows-x86_64 "${win[@]}" -ReleaseVersion 2.0.0 -Clean -SkipTests -SkipInstall
    stage="$scratch/étape [1]"
    package=perfecthash-1.0.0-full-windows-x86_64
    build="$scratch/win-build"
    saved="$build/archive-smoke"
    mkdir -p "$stage/$package" "$saved/sdk[1]" "$saved/sdk1"
    touch "$stage/keep" "$stage/$package/stale" "$saved/keep"
    touch "$saved/sdk[1]/payload" "$saved/sdk1/wrong"
    PYTHONIOENCODING=ascii "${win[@]}" -ReleaseVersion 1.0.0 -StageDir "$stage/$package" \
      -BuildDir "$build" -InstallDir "$saved/sdk[1]" -DistDir "$saved/dist" \
      -Clean -SkipTests -SkipInstall -SmokeTest
    [[ -f "$stage/keep" && ! -e "$stage/$package/stale" ]]
    [[ -f "$saved/keep" && -f "$saved/sdk[1]/payload" && -f "$saved/sdk1/wrong" ]]
    python3 -m zipfile -l "$saved/dist/$package.zip" > "$scratch/contents"
    grep -Fq "$package/payload" "$scratch/contents"
    if grep -Fq "$package/wrong" "$scratch/contents"; then ph_die 'copied sibling SDK'; fi
  fi
)
git config user.name Test
git config user.email test@example.com
git remote add origin "$scratch/origin"
cat > RELEASE-NOTES.md <<'NOTES'
## Unreleased
Fallback
## v1.0.0rc0
First candidate
## 1.0.0rc1
Second candidate
## v1.0.0 - 2026-12-31
Stable
## 1.0.1
NOTES
git add ci CMakeLists.txt RELEASE-NOTES.md
git commit -qm baseline
git push -q origin main
notes="$scratch/notes.md"
cut_tag() {
  ci/cut-release.sh --notes-output "$notes" --version "$1" --branch "$2" --push
}
ci/generate-release-notes.sh --output "$notes"
grep -Fxq '# PerfectHash Unreleased' "$notes"
cut_tag 0.74.0 main
ci/generate-release-notes.sh --output "$notes"
grep -Fxq '# PerfectHash v0.74.0' "$notes"
git commit --allow-empty -qm first
GITHUB_REF_TYPE=branch GITHUB_REF_NAME=v0.74.0 ci/generate-release-notes.sh --output "$notes"
grep -Fxq '# PerfectHash Unreleased' "$notes"
grep -Fxq 'Fallback' "$notes"
grep -Fq 'Commits: 1 ' "$notes"
grep -Fq "/compare/v0.74.0...$(git rev-parse HEAD))" "$notes"
expect_failure cut_tag 1.0.0rc0 main
git push -q origin HEAD:1.0.x
expect_failure cut_tag 1.0.0rc0 2.0.x
cut_tag 1.0.0rc0 1.0.x
grep -Fxq 'First candidate' "$notes"
grep -Fq '/compare/v0.74.0...v1.0.0rc0' "$notes"
git commit --allow-empty -qm second
git push -q origin HEAD:release/1.0.x
cut_tag v1.0.0rc1 release/1.0.x
grep -Fxq 'Second candidate' "$notes"
grep -Fq '/compare/v1.0.0rc0...v1.0.0rc1' "$notes"
grep -Fq '/compare/v0.74.0...v1.0.0rc1' "$notes"
cut_tag 1.0.0 release/1.0.x
grep -Fxq 'Stable' "$notes"
grep -Fq '/compare/v0.74.0...v1.0.0)' "$notes"
expect_failure cut_tag 1.0.0 release/1.0.x

for i in {1..76}; do git commit --allow-empty -qm "change $i"; done
ci/generate-release-notes.sh --tag v1.0.1 --output "$notes"
grep -Fxq Fallback "$notes"
grep -Fq 'Commits: 76 ' "$notes"
if grep -q 'change 76' "$notes"; then ph_die 'large commit log included'; fi
printf '## 1.0.1\n%060000d\n' 0 > RELEASE-NOTES.md
ci/generate-release-notes.sh --tag v1.0.1 --output "$notes"
[[ "$(wc -c < "$notes")" -lt 60000 ]]
grep -Fq '/compare/v1.0.0...v1.0.1' "$notes"
# Historical tags without a section in the working tree read tagged RELEASE-NOTES.md,
# preferring a finalized section recorded in a later tag before falling back to Unreleased.
printf '## Unreleased\nLater notes\n## v0.74.0 - 2026-03-13\nRetroactive 0.74.0 notes\n' > RELEASE-NOTES.md
git add RELEASE-NOTES.md
git commit -qm "record retroactive 0.74.0 section"
git push -q origin HEAD:release/1.0.x
cut_tag 1.0.2 release/1.0.x
printf '## Unreleased\nModern 1.0 notes\n' > RELEASE-NOTES.md
ci/generate-release-notes.sh --tag v0.74.0 --output "$notes"
grep -Fxq 'Retroactive 0.74.0 notes' "$notes"
if grep -Fq 'Modern 1.0 notes' "$notes"; then ph_die 'leaked working-tree Unreleased into historical tag'; fi

# Refuse empty curated notes when RELEASE-NOTES.md has neither the tag section nor Unreleased.
printf '## v1.0.2\nOnly 1.0.2\n' > RELEASE-NOTES.md
expect_failure ci/generate-release-notes.sh --version 1.0.3 --output "$notes"
grep -q 'no curated release notes found' "$scratch/errors"
git checkout -q -- RELEASE-NOTES.md

# Allow historical tags that predate RELEASE-NOTES.md to render a commit summary.
git checkout -q --orphan pre-notes
git rm -rfq .
printf 'legacy\n' > README.txt
git add README.txt
git commit -qm "legacy release before RELEASE-NOTES.md"
git tag v0.57.0
git checkout -q main
ci/generate-release-notes.sh --tag v0.57.0 --output "$notes"
grep -Fxq '# PerfectHash v0.57.0' "$notes"

# Refuse tagging a stale ancestor commit behind the remote branch tip unless --allow-non-tip is passed.
git checkout -q HEAD~1
expect_failure ci/cut-release.sh --notes-output "$notes" --version 1.0.3 --branch release/1.0.x
grep -q 'behind origin/release/1.0.x tip' "$scratch/errors"
ci/cut-release.sh --notes-output "$notes" --version 1.0.3 --branch release/1.0.x --allow-non-tip --dry-run > /dev/null
git checkout -q main
