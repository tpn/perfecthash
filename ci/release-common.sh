#!/usr/bin/env bash
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

PH_SCRIPT_DIR="$(
  cd "$(dirname "${BASH_SOURCE[0]}")"
  pwd
)"
PH_ROOT_DIR="$(
  cd "${PH_SCRIPT_DIR}/.."
  pwd
)"

ph_info() {
  printf '%s\n' "$*"
}

ph_die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

ph_require_cmd() {
  local cmd="$1"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    ph_die "missing command: $cmd"
  fi
}

ph_run() {
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

# Called after validating the version, profile and platform. Never remove
# the base directory, which may also contain caller-managed outputs.
ph_release_paths() {
  local package_name="$1" clean="$2" skip_install="$3" skip_package="$4" dir
  build_dir="${build_dir:-$base_dir/build}"
  install_dir="${install_dir:-$base_dir/install}"
  dist_dir="${dist_dir:-$base_dir/dist}"

  # Collect all cleanup targets before validating or removing any of them.
  set --
  if [[ "$clean" == 1 ]]; then
    if [[ "$build_dir" == "$base_dir/build" ]]; then
      set -- "$@" "$build_dir"
    fi
    if [[ "$skip_install" != 1 && "$install_dir" == "$base_dir/install" ]]; then
      set -- "$@" "$install_dir"
    fi
    if [[ "$skip_package" != 1 && "$dist_dir" == "$base_dir/dist" ]]; then
      set -- "$@" "$dist_dir"
    fi
  fi
  stage_dir="$(python3 "$PH_SCRIPT_DIR/release-stage.py" \
    "${stage_dir:-$base_dir/stage}" "$package_name" \
    "$build_dir" "$install_dir" "$dist_dir" "$@")" ||
    ph_die "invalid release directories"
  for dir in "$@"; do
    ph_run rm -rf -- "$dir"
  done
}

PH_VERSION_PATTERN='^v?(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){1,3}(rc(0|[1-9][0-9]*))?$'

# Set the shared release fields for scripts and GitHub job outputs.
# shellcheck disable=SC2034 # The callers consume different subsets of these fields.
parse_release_version() {
  local major minor patch revision
  if [[ ! "$1" =~ $PH_VERSION_PATTERN ]]; then
    ph_die "invalid version '$1' (expected X.Y[.Z[.W]][rcN] without leading zeros)"
  fi
  version="${1#v}"
  IFS=. read -r major minor patch revision <<< "${version%rc*}"
  cmake_version="$major.$minor.${patch:-0}"
  semver="$cmake_version"
  is_prerelease=false
  conda_label=main
  if [[ "$version" == *rc* ]]; then
    semver+="-rc.${version##*rc}"
    is_prerelease=true
    conda_label=rc
  fi
  # SemVer admits only three numeric components.
  if [[ -n "$revision" ]]; then
    semver+="+rev.$revision"
  fi
}

# Callers fetch the remote's branches with full history before checking.
verify_release_ancestry() {
  local major minor _ series branch ref
  local remote="${3:-origin}" requested="${4:-}"
  IFS=. read -r major minor _ <<< "${1%rc*}"
  series="$major.$minor.x"
  for branch in main "$series" "release/$series"; do
    if [[ -n "$requested" && "$requested" != "$branch" ]]; then
      continue
    fi
    ref="refs/remotes/$remote/$branch"
    if git -C "$PH_ROOT_DIR" show-ref --verify --quiet "$ref" &&
       git -C "$PH_ROOT_DIR" merge-base --is-ancestor "$2" "$ref"; then
      ph_info "Verified $2 is on $remote/$branch"
      return 0
    fi
  done
  if [[ -n "$requested" ]]; then
    printf 'error: cannot release %s from %s/%s at %s\n' "$1" "$remote" "$requested" "$2" >&2
  fi
  printf 'Expected %s on %s/main, %s/%s or %s/release/%s\n' \
    "$2" "$remote" "$remote" "$series" "$remote" "$series" >&2
  return 1
}

ph_guess_version() {
  local version=""
  if [[ -n "${RELEASE_VERSION:-}" ]]; then
    echo "$RELEASE_VERSION"
    return 0
  fi

  if command -v git >/dev/null 2>&1; then
    version="$(
      git -C "$PH_ROOT_DIR" describe --tags --exact-match --match 'v[0-9]*' \
        2>/dev/null || true
    )"
    if [[ -z "$version" ]]; then
      version="$(
        git -C "$PH_ROOT_DIR" describe --tags --abbrev=0 --match 'v[0-9]*' \
          2>/dev/null || true
      )"
    fi
  fi

  if [[ -z "$version" ]]; then
    version="$(
      awk -F'"' '/^set\(PERFECTHASH_FALLBACK_VERSION / { print $2; exit }' \
        "$PH_ROOT_DIR/CMakeLists.txt" 2>/dev/null || true
    )"
  fi

  if [[ -z "$version" ]]; then
    ph_die "unable to determine release version (set RELEASE_VERSION)"
  fi
  echo "${version#v}"
}

ph_platform_label() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "$os" in
    Linux) os="linux" ;;
    Darwin) os="macos" ;;
    *) os="$(printf '%s' "$os" | tr '[:upper:]' '[:lower:]')" ;;
  esac
  case "$arch" in
    x86_64|amd64) arch="x86_64" ;;
    aarch64|arm64) arch="arm64" ;;
  esac
  printf '%s-%s\n' "$os" "$arch"
}

ph_default_generator() {
  local cmake_help
  cmake_help="$(cmake --help 2>/dev/null || true)"
  if grep -q "Ninja Multi-Config" <<< "$cmake_help"; then
    printf '%s\n' "Ninja Multi-Config"
    return 0
  fi
  if grep -q "^  Ninja$" <<< "$cmake_help"; then
    printf '%s\n' "Ninja"
    return 0
  fi
  return 1
}

ph_copy_docs() {
  local dest_dir="$1"
  local doc
  for doc in "$PH_ROOT_DIR/README.md" \
             "$PH_ROOT_DIR/LICENSE" \
             "$PH_ROOT_DIR/THIRD-PARTY-NOTICES.md"; do
    if [[ -f "$doc" ]]; then
      ph_run cp "$doc" "$dest_dir/"
    fi
  done
}

# Return 0 when an NVIDIA CUDA driver and at least one visible GPU are usable.
ph_has_cuda_device() {
  python3 -c '
import ctypes, os, sys
name = "nvcuda.dll" if os.name == "nt" else "libcuda.so.1"
try:
    drv = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name)
    count = ctypes.c_int(0)
    ok = (
        drv.cuInit(0) == 0
        and drv.cuDeviceGetCount(ctypes.byref(count)) == 0
        and count.value > 0
    )
except OSError:
    ok = False
sys.exit(0 if ok else 1)
' >/dev/null 2>&1
}

# Exercise the staged runtime paths in a fresh extraction, outside the build.
ph_smoke_test_archive() (
  local tarball="$1" smoke_dir
  smoke_dir="$(mktemp -d)"
  trap 'rm -rf "$smoke_dir"' EXIT
  tar -xzf "$tarball" -C "$smoke_dir"
  unset LD_LIBRARY_PATH DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH
  cmake "-DTEST_EXE=$smoke_dir/$(basename "$tarball" .tar.gz)/bin/PerfectHashCreate" \
    "-DTEST_KEYS=$PH_ROOT_DIR/keys/HologramWorld-31016.keys" \
    "-DTEST_OUTPUT=$smoke_dir/output" \
    "-DTEST_ARGS=Chm01|Mulshrolate4RX|And|1" \
    "-DTEST_FLAGS=--NoFileIo|--DisableCsvOutputFile|--MaxSolveTimeInSeconds=10" \
    -P "$PH_ROOT_DIR/tests/run_cli_test.cmake"
)

ph_write_sha256() {
  local file="$1"
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    ph_info "dry-run: would write checksum for $file"
    return 0
  fi
  (
    cd "$(dirname "$file")"
    file="$(basename "$file")"
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum "$file" > "$file.sha256"
    elif command -v shasum >/dev/null 2>&1; then
      shasum -a 256 "$file" > "$file.sha256"
    else
      ph_die "missing sha256sum or shasum for checksum generation"
    fi
  )
}
