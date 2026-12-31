#!/usr/bin/env bash
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# conda-build runs build.sh once before setting up output dependencies.
# Only the per-profile invocations have a compiler and a target prefix.
if [ -z "${PERFECTHASH_BUILD_PROFILE:-}" ]; then
  exit 0
fi

profile="${PERFECTHASH_BUILD_PROFILE}"
version_override="${PERFECTHASH_VERSION_OVERRIDE:-${PKG_VERSION:-${PERFECTHASH_CONDA_VERSION:-0.0.0}}}"

case "$profile" in
  full|online-rawdog-jit|online-rawdog-and-llvm-jit|online-llvm-jit)
    ;;
  *)
    echo "error: invalid PERFECTHASH_BUILD_PROFILE '$profile'" >&2
    exit 1
    ;;
esac

build_dir="build-conda-${profile}"

echo "==> Building conda output for profile: ${profile}"
echo "==> Using version override: ${version_override}"

# Keep the conda toolchain flags, including the sysroot for cross builds.
read -r -a toolchain_args <<< "${CMAKE_ARGS:-}"
cmake_args=(
  "${toolchain_args[@]}"
  -S .
  -B "${build_dir}"
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_INSTALL_PREFIX="$PREFIX"
  -DCMAKE_INSTALL_LIBDIR=lib
  -DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF
  -DPERFECTHASH_BUILD_PROFILE="$profile"
  -DPERFECTHASH_VERSION_OVERRIDE="${version_override}"
  -DPERFECTHASH_ENABLE_TESTS=OFF
  -DBUILD_TESTING=OFF
)

if command -v nasm >/dev/null 2>&1; then
  nasm_path="$(command -v nasm)"
  echo "==> Using NASM from PATH: ${nasm_path}"
  cmake_args+=("-DCMAKE_ASM_NASM_COMPILER=${nasm_path}")
elif [ -n "${BUILD_PREFIX:-}" ] && [ -x "${BUILD_PREFIX}/bin/nasm" ]; then
  echo "==> Using NASM from BUILD_PREFIX: ${BUILD_PREFIX}/bin/nasm"
  cmake_args+=("-DCMAKE_ASM_NASM_COMPILER=${BUILD_PREFIX}/bin/nasm")
fi

if [ "$profile" != online-rawdog-jit ]; then
  cmake_args+=("-DLLVM_DIR=${PREFIX}/lib/cmake/llvm")
fi

case "${PERFECTHASH_USE_CUDA:-OFF}" in
  1|ON|on|TRUE|true|YES|yes)
    case "${target_platform:-${HOST:-$(uname -m)}}" in
      linux-aarch64|linux-arm64|*aarch64*|*arm64*)
        default_cuda_archs="75-real;80-real;86-real;87-real;89-real;90-real;100;110-real;120"
        cuda_target_dir="${PREFIX}/targets/sbsa-linux"
        ;;
      *)
        default_cuda_archs="75-real;80-real;86-real;89-real;90-real;100;120"
        cuda_target_dir="${PREFIX}/targets/x86_64-linux"
        ;;
    esac
    cuda_archs="${PERFECTHASH_CONDA_CUDA_ARCHS:-${default_cuda_archs}}"
    echo "==> Enabling CUDA support (Static cudart, archs: ${cuda_archs})"
    cmake_args+=(
      "-DPERFECTHASH_USE_CUDA=ON"
      "-DPERFECTHASH_STATIC_CUDART=ON"
      "-DCMAKE_CUDA_ARCHITECTURES=${cuda_archs}"
    )
    if command -v nvcc >/dev/null 2>&1; then
      cmake_args+=("-DCMAKE_CUDA_COMPILER=$(command -v nvcc)")
    elif [ -n "${BUILD_PREFIX:-}" ] && [ -x "${BUILD_PREFIX}/bin/nvcc" ]; then
      cmake_args+=("-DCMAKE_CUDA_COMPILER=${BUILD_PREFIX}/bin/nvcc")
    fi
    if [ -d "${cuda_target_dir}/include" ]; then
      cmake_args+=("-DCUDAToolkit_ROOT=${cuda_target_dir}")
    fi
    ;;
  *)
    cmake_args+=("-DPERFECTHASH_USE_CUDA=OFF")
    ;;
esac

cmake "${cmake_args[@]}"

cmake --build "${build_dir}" --parallel "${CPU_COUNT:-1}"
cmake --install "${build_dir}"
