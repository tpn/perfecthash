#!/usr/bin/env bash
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Count bytes as a conservative limit for UTF-8 release bodies.
export LC_ALL=C
# shellcheck source=ci/release-common.sh
source "$(dirname "${BASH_SOURCE[0]}")/release-common.sh"

usage() {
  cat <<'USAGE'
Usage: ci/generate-release-notes.sh [options]

Options:
  --tag <vX.Y.Z[rcN]>     Release tag, or a preview at HEAD for a new tag.
  --version <X.Y.Z[rcN]>  Release version (converted to tag form vX.Y.Z[rcN]).
  --output <path>         Output file (default: ./release-notes.generated.md).
  -h, --help              Show this help.
USAGE
}

release_tag=""
output_path="$PH_ROOT_DIR/release-notes.generated.md"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag|--version)
      release_tag="$2"
      shift 2
      ;;
    --output)
      output_path="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      ph_die "unknown argument: $1"
      ;;
  esac
done

ph_require_cmd git
if [[ -z "$release_tag" ]]; then
  case "${GITHUB_REF_TYPE:-}:${GITHUB_REF_NAME:-}" in
    tag:v[0-9]*) release_tag="$GITHUB_REF_NAME" ;;
    *) ;;
  esac
fi
if [[ -z "$release_tag" ]]; then
  release_tag="$(git -C "$PH_ROOT_DIR" describe --tags --exact-match --match 'v[0-9]*' \
    2>/dev/null || true)"
fi
if [[ -n "$release_tag" ]]; then
  parse_release_version "$release_tag"
  release_tag="v$version"
  link_ref="$release_tag"
else
  link_ref="$(git -C "$PH_ROOT_DIR" rev-parse --verify HEAD)"
fi

# A preview runs before the new tag exists. Exclude newer releases even
# when previewing a maintenance version on a branch that contains them.
older_stable() {
  local i
  local -a candidate requested
  IFS=. read -r -a candidate <<< "${1#v}"
  IFS=. read -r -a requested <<< "${version%rc*}"
  for i in 0 1 2 3; do
    if [[ "${candidate[i]:--1}" != "${requested[i]:--1}" ]]; then
      [[ "${candidate[i]:--1}" -lt "${requested[i]:--1}" ]]
      return
    fi
  done
  return 1
}

target=HEAD
if [[ -n "$release_tag" ]] &&
   git -C "$PH_ROOT_DIR" show-ref --verify --quiet "refs/tags/$release_tag"; then
  target="refs/tags/$release_tag"
fi
tags="$(git -C "$PH_ROOT_DIR" -c versionsort.suffix=-rc -c versionsort.suffix=rc \
  tag --list 'v[0-9]*' --merged "$target" --sort=version:refname)"
stable=""
previous_rc=""
previous_tag=""
while IFS= read -r tag; do
  [[ "$tag" =~ $PH_VERSION_PATTERN ]] || continue
  if [[ -z "$release_tag" ]]; then
    # An untagged checkout compares HEAD to the last release, including RCs.
    previous_tag="$tag"
  elif [[ "$tag" != *rc* ]]; then
    if older_stable "$tag"; then
      stable="$tag"
    fi
  elif [[ "$is_prerelease" == true && "${tag%rc*}" == "${release_tag%rc*}" &&
          "${tag##*rc}" -lt "${release_tag##*rc}" ]]; then
    previous_rc="$tag"
  fi
done <<< "$tags"

previous_tag="${previous_tag:-${previous_rc:-$stable}}"
range="$target"
if [[ -n "$previous_tag" ]]; then
  range="refs/tags/$previous_tag..$target"
fi
commit_count="$(git -C "$PH_ROOT_DIR" rev-list --count "$range")"
non_merges="$(git -C "$PH_ROOT_DIR" rev-list --no-merges --count "$range")"
repo_url="https://github.com/${GITHUB_REPOSITORY:-tpn/perfecthash}"

extract_section() {
  local allow_fallback="${1:-1}"
  awk -v tag="${release_tag:-Unreleased}" -v allow_fallback="$allow_fallback" '
    { sub(/\r$/, "") }
    /^##[[:space:]]/ {
      section = $2
      if ("v" section == tag) section = tag
      next
    }
    section == tag && (curated != "" || NF) { curated = curated $0 ORS }
    allow_fallback == "1" && section == "Unreleased" && (fallback != "" || NF) {
      fallback = fallback $0 ORS
    }
    END { printf "%s", curated != "" ? curated : fallback }
  '
}

summary="$(
  printf '## Commit Summary\n\n'
  printf -- '- Commits: %s (%s excluding merges)\n' "$commit_count" "$non_merges"
  if [[ -n "$previous_tag" ]]; then
    printf -- '- [Changes since %s](%s/compare/%s...%s)\n' \
      "$previous_tag" "$repo_url" "$previous_tag" "$link_ref"
  fi
  if [[ -n "$previous_rc" && -n "$stable" ]]; then
    printf -- '- [Cumulative changes since %s](%s/compare/%s...%s)\n' \
      "$stable" "$repo_url" "$stable" "$link_ref"
  fi
)"

header="# PerfectHash ${release_tag:-Unreleased}"
curated=""
has_release_notes=0
if [[ "$target" == refs/tags/* ]]; then
  if [[ -f "$PH_ROOT_DIR/RELEASE-NOTES.md" ]]; then
    has_release_notes=1
    curated="$(extract_section 0 < "$PH_ROOT_DIR/RELEASE-NOTES.md")"
  fi
  if [[ -z "$curated" ]]; then
    while IFS= read -r candidate_tag; do
      [[ "$candidate_tag" =~ $PH_VERSION_PATTERN ]] || continue
      if git -C "$PH_ROOT_DIR" cat-file -e "refs/tags/$candidate_tag:RELEASE-NOTES.md" 2>/dev/null; then
        has_release_notes=1
        curated="$(git -C "$PH_ROOT_DIR" show "refs/tags/$candidate_tag:RELEASE-NOTES.md" | extract_section 0)"
        [[ -z "$curated" ]] || break
      fi
    done < <(git -C "$PH_ROOT_DIR" -c versionsort.suffix=-rc -c versionsort.suffix=rc \
      tag --list 'v[0-9]*' --sort=-version:refname)
  fi
  if [[ -z "$curated" ]] &&
     git -C "$PH_ROOT_DIR" cat-file -e "$target:RELEASE-NOTES.md" 2>/dev/null; then
    has_release_notes=1
    curated="$(git -C "$PH_ROOT_DIR" show "$target:RELEASE-NOTES.md" | extract_section 1)"
  fi
elif [[ -f "$PH_ROOT_DIR/RELEASE-NOTES.md" ]]; then
  has_release_notes=1
  curated="$(extract_section 1 < "$PH_ROOT_DIR/RELEASE-NOTES.md")"
fi
if [[ -n "$release_tag" && "$has_release_notes" == 1 && -z "$curated" ]]; then
  ph_die "no curated release notes found for $release_tag in RELEASE-NOTES.md"
fi
body="$header"
if [[ -n "$curated" ]]; then
  body+=$'\n\n## Curated Notes\n\n'"$curated"
fi
body+=$'\n\n'"$summary"

# Keep the count and compare links even when the curated section alone
# exceeds the budget. Leave room for the final newline.
if (( ${#body} + 1 >= 60000 )); then
  body="$header"$'\n\n'"[Curated notes]($repo_url/blob/$link_ref/RELEASE-NOTES.md)"
  body+=$'\n\n'"$summary"
elif (( non_merges > 0 && commit_count <= 75 )); then
  lines="$(git -C "$PH_ROOT_DIR" log --no-merges --pretty='- %h %s (%an)' "$range")"
  if (( ${#body} + ${#lines} + 3 < 60000 )); then
    body+=$'\n\n'"$lines"
  fi
fi
(( ${#body} + 1 < 60000 )) || ph_die "release summary exceeds size limit"

mkdir -p "$(dirname "$output_path")"
printf '%s\n' "$body" > "$output_path"
printf 'Wrote release notes: %s\n' "$output_path"
