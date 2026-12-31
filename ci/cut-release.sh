#!/usr/bin/env bash
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

script_dir="$(
  cd "$(dirname "${BASH_SOURCE[0]}")"
  pwd
)"
root_dir="$(
  cd "${script_dir}/.."
  pwd
)"

usage() {
  cat <<'EOF'
Usage: ci/cut-release.sh --version X.Y[.Z[.W]][rcN] [options]

Options:
  --version <ver>      Release version (required, with or without leading "v")
  --branch <name>      Require HEAD on main, X.Y.x or release/X.Y.x (default: any of these)
  --push               Push tag to remote after creating it
  --remote <name>      Remote name for push/check (default: origin)
  --allow-dirty        Allow a dirty working tree
  --allow-non-tip      Allow tagging an ancestor commit behind the remote branch tip
  --notes-output <p>   Release notes output path
  --dry-run            Print actions without modifying git state
  -h, --help           Show this help
EOF
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

run_cmd() {
  if [[ "$dry_run" == "1" ]]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

branch=""
version=""
push_tag=0
remote_name="origin"
allow_dirty=0
allow_non_tip=0
dry_run=0
notes_output=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      version="$2"
      shift 2
      ;;
    --branch)
      branch="${2:?--branch requires a branch name}"
      shift 2
      ;;
    --push)
      push_tag=1
      shift
      ;;
    --remote)
      remote_name="$2"
      shift 2
      ;;
    --allow-dirty)
      allow_dirty=1
      shift
      ;;
    --allow-non-tip)
      allow_non_tip=1
      shift
      ;;
    --notes-output)
      notes_output="$2"
      shift 2
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

[[ -n "$version" ]] || die "--version is required"

command -v git >/dev/null 2>&1 || die "git is required"

# A dry run can preview tag commands in an empty, offline repository.
if [[ ! "$version" =~ ^v?(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){1,3}(rc(0|[1-9][0-9]*))?$ ]]; then
  die "invalid version '$version' (expected X.Y[.Z[.W]][rcN] without leading zeros)"
fi
version="${version#v}"
tag="v${version}"

if [[ "$allow_dirty" != "1" ]]; then
  status_out="$(git -C "$root_dir" status --porcelain)"
  if [[ -n "$status_out" ]]; then
    die "git working tree is dirty (use --allow-dirty to override)"
  fi
fi

if [[ "$dry_run" == 0 ]] && ! git -C "$root_dir" remote get-url "$remote_name" >/dev/null 2>&1; then
  die "remote '$remote_name' does not exist"
fi

# Refresh even single-branch clones. Prune deleted branches so a stale
# remote-tracking ref cannot authorize a release.
fetch_args=(--prune --tags)
if [[ "$(git -C "$root_dir" rev-parse --is-shallow-repository)" == true ]]; then
  fetch_args+=(--unshallow)
fi
run_cmd git -C "$root_dir" fetch "${fetch_args[@]}" "$remote_name" \
  "+refs/heads/*:refs/remotes/$remote_name/*"

if git -C "$root_dir" show-ref --verify --quiet "refs/tags/$tag"; then
  die "tag already exists: $tag"
fi

commit=HEAD
if [[ "$dry_run" == 0 || -n "$branch" ]]; then
  # shellcheck source=ci/release-common.sh
  source "$script_dir/release-common.sh"
  commit="$(git -C "$root_dir" rev-parse --verify HEAD)"
  verify_release_ancestry "$version" "$commit" "$remote_name" "$branch"
  if [[ "$allow_non_tip" != 1 ]]; then
    IFS=. read -r rel_major rel_minor _ <<< "${version%rc*}"
    rel_series="${rel_major}.${rel_minor}.x"
    at_tip=0
    for cand_branch in main "$rel_series" "release/$rel_series"; do
      if [[ -n "$branch" && "$branch" != "$cand_branch" ]]; then
        continue
      fi
      tip_sha="$(git -C "$root_dir" rev-parse --verify --quiet "refs/remotes/$remote_name/$cand_branch^{commit}" 2>/dev/null || true)"
      if [[ -n "$tip_sha" && "$tip_sha" == "$commit" ]]; then
        at_tip=1
        break
      fi
    done
    if [[ "$at_tip" != 1 ]]; then
      die "HEAD ($commit) is behind $remote_name/${branch:-main|$rel_series|release/$rel_series} tip (pull/checkout tip or pass --allow-non-tip)"
    fi
  fi
fi

if [[ -z "$notes_output" ]]; then
  notes_output="${root_dir}/out/release/${version}/release-notes-${tag}.md"
fi
run_cmd "$script_dir/generate-release-notes.sh" --version "$version" --output "$notes_output"
run_cmd git -C "$root_dir" tag -a "$tag" "$commit" -m "$tag"
if [[ "$push_tag" == 1 ]]; then
  run_cmd git -C "$root_dir" push "$remote_name" "refs/tags/$tag"
elif [[ "$dry_run" == 0 ]]; then
  printf 'push with: git -C %q push %q refs/tags/%s\n' "$root_dir" "$remote_name" "$tag"
fi
printf 'release notes: %s\n' "$notes_output"
