#!/usr/bin/env bash
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
#
# Run inside the matching PyPA manylinux_2_28 image with a read-only checkout.
set -euo pipefail

version="${1:?expected release version}"
output="${2:?expected output directory}"
cd "$(dirname "$0")/.."
packages=(clang llvm-devel libxml2-devel)
args=(--repair-wheel --pytest-wheel)
case "$(uname -m)" in
    x86_64)
        packages+=(nasm)
        args+=(--build-sdist)
        cuda_archs="${CMAKE_CUDA_ARCHITECTURES:-75-real;80-real;86-real;89-real;90-real;100;120}"
        ;;
    aarch64)
        cuda_archs="${CMAKE_CUDA_ARCHITECTURES:-75-real;80-real;86-real;87-real;89-real;90-real;100;110-real;120}"
        ;;
    *) echo "Unsupported manylinux architecture" >&2; exit 1 ;;
esac
dnf install -y "${packages[@]}"

export TMPDIR="$output/tmp" PIP_CACHE_DIR="$output/pip-cache"
mkdir -p "$TMPDIR"
/opt/python/cp313-cp313/bin/python -m venv "$output/tools"
export PATH="$output/tools/bin:$PATH"
python -m pip install build ninja 'cmake>=3.20' 'auditwheel>=6.4'

cuda_root="${PERFECTHASH_MANYLINUX_CUDA_ROOT:-}"
if [[ -z "$cuda_root" ]]; then
    cuda_root="$output/cuda"
    python ci/install-cuda-redist.py --dest "$cuda_root"
fi

# The release tarball uses a separate native build on the host. Never copy its
# binaries into the wheel, even if auditwheel is run inside this container.
CC=clang CXX=clang++ cmake -S . -B "$output/build" -G Ninja \
    -DCMAKE_INSTALL_PREFIX="$output/install" -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_BUILD_TYPE=Release -DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF \
    -DPERFECTHASH_BUILD_PROFILE=full -DPERFECTHASH_ENABLE_TESTS=OFF \
    -DPERFECTHASH_STATIC_LLVM=OFF -DPERFECTHASH_USE_CUDA=ON \
    -DPERFECTHASH_STATIC_CUDART=ON \
    -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" \
    -DCUDAToolkit_ROOT="$cuda_root" \
    -DCMAKE_CUDA_ARCHITECTURES="$cuda_archs" \
    -DPERFECTHASH_VERSION_OVERRIDE="${version#v}"
cmake --build "$output/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
cmake --install "$output/build" --strip
[[ -f "$output/install/lib/libPerfectHashLLVM.so" ]]
[[ -f "$output/install/lib/libPerfectHashCuda.so" ]]
python scripts/build-python-release.py --version "$version" \
    --native-root "$output/install" --dist-dir "$output/dist" "${args[@]}"
