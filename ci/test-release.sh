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
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export GITHUB_REPOSITORY=example/test

expect_failure() {
  if "$@" > "$scratch/errors" 2>&1; then
    ph_die "unexpected success: $*"
  fi
}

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

git init -q --bare "$scratch/origin"
git init -q -b main "$scratch/repo"
mkdir "$scratch/repo/ci"
cp ci/{cut-release,release-common,generate-release-notes}.sh "$scratch/repo/ci/"
cd "$scratch/repo"
printf 'set(PERFECTHASH_FALLBACK_VERSION "1.0.0")\n' > CMakeLists.txt
(
  unset RELEASE_VERSION
  source ci/release-common.sh
  test "$(ph_guess_version)" = 1.0.0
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
cut_tag 0.74.0 main
git commit --allow-empty -qm first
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
test "$(wc -c < "$notes")" -lt 60000
grep -Fq '/compare/v1.0.0...v1.0.1' "$notes"
