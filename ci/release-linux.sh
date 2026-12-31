#!/usr/bin/env bash
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

script_dir="$(
  cd "$(dirname "${BASH_SOURCE[0]}")"
  pwd
)"
# shellcheck source=ci/release-common.sh
source "${script_dir}/release-common.sh"

# LLVM and the compiler can add their own search paths. Only edit staged
# copies so wheel repair can still resolve dependencies in the install tree.
prepare_archive_rpaths() {
  local root="$1" file expected
  ph_require_cmd patchelf
  ph_require_cmd file
  for file in "$root"/bin/* "$root"/lib/*.so*; do
    [[ -f "$file" && ! -L "$file" ]] || continue
    [[ "$(file -b "$file")" == ELF* ]] || continue
    case "$file" in
      "$root"/bin/*)
        [[ -x "$file" ]] || continue
        expected="\$ORIGIN/../lib"
        ;;
      *) expected="\$ORIGIN" ;;
    esac
    if [[ "$(patchelf --print-rpath "$file")" != "$expected" ]]; then
      patchelf --set-rpath "$expected" "$file"
      [[ "$(patchelf --print-rpath "$file")" == "$expected" ]] ||
        ph_die "unexpected runtime path in $file"
    fi
    # An absolute DT_NEEDED entry bypasses the runtime search path.
    patchelf --print-needed "$file" | awk '/^\// { print; exit 1 }' ||
      ph_die "absolute library dependency in $file"
  done
}

usage() {
  cat <<'EOF'
Usage: ci/release-linux.sh [options]

Options:
  --version <ver>       Release version (defaults to RELEASE_VERSION/git tag)
  --profile <name>      Build profile (default: full)
  --config <cfg>        Build config (default: Release)
  --build-dir <dir>     Build directory
  --install-dir <dir>   Install directory
  --stage-dir <dir>     Staging directory for the package folder
  --dist-dir <dir>      Artifact output directory
  --skip-tests          Skip ctest and the packaged CLI test
  --skip-install        Skip cmake --install
  --skip-package        Skip packaging
  --clean               Clean the default build, install and distribution dirs
  --dry-run             Print commands without executing them
  -h, --help            Show this help

Environment:
  RELEASE_VERSION, CONFIG, CMAKE_GENERATOR, USE_CUDA, CMAKE_CUDA_ARCHITECTURES
  PERFECTHASH_BUILD_PROFILE, PERFECTHASH_ENABLE_NATIVE_ARCH
  SKIP_TESTS, SKIP_INSTALL, SKIP_PACKAGE
  DRY_RUN
EOF
}

release_version=""
build_profile="${PERFECTHASH_BUILD_PROFILE:-full}"
config="${CONFIG:-Release}"
build_dir="${BUILD_DIR:-}"
install_dir="${INSTALL_DIR:-}"
stage_dir="${STAGE_DIR:-}"
dist_dir="${DIST_DIR:-}"
skip_tests="${SKIP_TESTS:-0}"
skip_install="${SKIP_INSTALL:-0}"
skip_package="${SKIP_PACKAGE:-0}"
clean="${CLEAN:-0}"
DRY_RUN="${DRY_RUN:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      release_version="${2:?--version must not be empty}"
      shift 2
      ;;
    --config)
      config="$2"
      shift 2
      ;;
    --profile)
      build_profile="$2"
      shift 2
      ;;
    --build-dir)
      build_dir="$2"
      shift 2
      ;;
    --install-dir)
      install_dir="$2"
      shift 2
      ;;
    --stage-dir)
      stage_dir="${2:?--stage-dir must not be empty}"
      shift 2
      ;;
    --dist-dir)
      dist_dir="$2"
      shift 2
      ;;
    --skip-tests)
      skip_tests=1
      shift
      ;;
    --skip-install)
      skip_install=1
      shift
      ;;
    --skip-package)
      skip_package=1
      shift
      ;;
    --clean)
      clean=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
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

if [[ -z "$release_version" ]]; then
  release_version="$(ph_guess_version)"
fi
parse_release_version "$release_version"
release_version="$version"

build_profile="$(printf '%s' "$build_profile" | tr '[:upper:]' '[:lower:]')"
case "$build_profile" in
  full|online-rawdog-jit|online-rawdog-and-llvm-jit|online-llvm-jit)
    ;;
  *)
    ph_die "unsupported profile: $build_profile"
    ;;
esac

platform="$(ph_platform_label)"
base_dir="${PH_ROOT_DIR}/out/release/${release_version}/${build_profile}/${platform}"

package_name="perfecthash-${release_version}-${build_profile}-${platform}"
ph_release_paths "$package_name" "$clean" "$skip_install" "$skip_package"

ph_require_cmd cmake
ph_require_cmd ctest
ph_require_cmd tar

generator="${CMAKE_GENERATOR:-}"
if [[ -z "$generator" ]]; then
  generator="$(ph_default_generator || true)"
fi
if grep -qi "ninja" <<< "$generator"; then
  ph_require_cmd ninja
fi

use_cuda="${USE_CUDA:-${PERFECTHASH_USE_CUDA:-OFF}}"
native_arch="${PERFECTHASH_ENABLE_NATIVE_ARCH:-OFF}"

ph_info "release version: ${release_version}"
ph_info "build profile: ${build_profile}"
ph_info "platform: ${platform}"
ph_info "build dir: ${build_dir}"
ph_info "install dir: ${install_dir}"
ph_info "dist dir: ${dist_dir}"

cmake_args=(
  -S "$PH_ROOT_DIR"
  -B "$build_dir"
  "-DCMAKE_INSTALL_PREFIX=$install_dir"
  "-DCMAKE_INSTALL_LIBDIR=lib"
  "-DCMAKE_BUILD_TYPE=$config"
  "-DPERFECTHASH_VERSION_OVERRIDE=$release_version"
  "-DPERFECTHASH_BUILD_PROFILE=$build_profile"
  "-DPERFECTHASH_ENABLE_TESTS=ON"
  "-DBUILD_TESTING=ON"
  "-DPERFECTHASH_ENABLE_NATIVE_ARCH=${native_arch}"
  "-DPERFECTHASH_USE_CUDA=${use_cuda}"
)

if [[ -n "${CMAKE_CUDA_COMPILER:-}" ]]; then
  cmake_args+=("-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}")
fi
if [[ -n "${CUDAToolkit_ROOT:-}" ]]; then
  cmake_args+=("-DCUDAToolkit_ROOT=${CUDAToolkit_ROOT}")
fi
if [[ -n "${CMAKE_CUDA_ARCHITECTURES:-}" ]]; then
  cmake_args+=("-DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
fi

if [[ -n "$generator" ]]; then
  cmake_args=(-G "$generator" "${cmake_args[@]}")
fi

ph_run cmake "${cmake_args[@]}"
ph_run cmake --build "$build_dir" --config "$config" --parallel

if [[ "$skip_tests" != "1" ]]; then
  if [[ ! -f "${PH_ROOT_DIR}/keys/HologramWorld-31016.keys" ]]; then
    ph_die "missing keys/HologramWorld-31016.keys for tests"
  fi
  case "${use_cuda}" in
    1|ON|on|TRUE|true|YES|yes)
      if [[ "${DRY_RUN:-0}" != "1" ]] && ! ph_has_cuda_device; then
        ph_info "no visible CUDA GPU/driver; running non-GPU CTests plus driver-less CUDA plugin/CMake checks"
        ph_run ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -C "$config" -LE cuda --timeout 300
        ph_run ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -C "$config" \
          -R '^perfecthash[.]cuda[.](pilot_loader|best-graph-ownership|link64[.]context|cmake[.])' --timeout 600
      else
        ph_run ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -C "$config" --timeout 300
      fi
      ;;
    *)
      ph_run ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -C "$config" --timeout 300
      ;;
  esac
fi

if [[ "$skip_install" != "1" ]]; then
  ph_run cmake --install "$build_dir" --config "$config"
  case "${use_cuda}" in
    1|ON|on|TRUE|true|YES|yes)
      if [[ "${DRY_RUN:-0}" != "1" ]]; then
        [[ -f "$install_dir/lib/libPerfectHashCuda.so" ]] ||
          ph_die "expected $install_dir/lib/libPerfectHashCuda.so when USE_CUDA=${use_cuda}"
      fi
      ;;
  esac
fi

if [[ "$skip_package" != "1" ]]; then
  ph_run rm -rf -- "$stage_dir"
  ph_run mkdir -p "$stage_dir"
  ph_run cp -a "$install_dir"/. "$stage_dir"/
  ph_run prepare_archive_rpaths "$stage_dir"
  ph_copy_docs "$stage_dir"
  ph_run mkdir -p "$dist_dir"
  tarball="${dist_dir}/${package_name}.tar.gz"
  ph_run tar -C "$(dirname "$stage_dir")" -czf "$tarball" "$package_name"
  ph_write_sha256 "$tarball"
  if [[ "$build_profile" == full && "$skip_tests" != 1 ]]; then
    ph_run ph_smoke_test_archive "$tarball"
  fi
fi
