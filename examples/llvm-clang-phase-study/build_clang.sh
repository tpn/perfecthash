#!/usr/bin/env bash
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

# Keep -pg off the link line. Use the system's dynamic __fentry__ binding
# without gcrt1 startup or gmon output from the build tools.
set -euo pipefail
if [[ ${1:-} == --instrument ]]; then
    shift
    exec "$@" -pg -mfentry
fi

if [[ $# != 1 ]]; then
    echo "usage: $0 NEW_DIRECTORY" >&2
    exit 2
fi
script=$(realpath "$0")
mkdir "$1"
cd "$1"
git clone --depth 1 --branch llvmorg-19.1.7 \
    https://github.com/llvm/llvm-project.git source
[[ $(git -C source rev-parse HEAD) == cd708029e0b2869e80abe31ddb175f7c35361f90 ]]

export CC=clang CXX=clang++
for variant in build plain; do
    args=()
    if [[ $variant == build ]]; then
        args+=("-DCMAKE_C_COMPILER_LAUNCHER=bash;$script;--instrument"
               "-DCMAKE_CXX_COMPILER_LAUNCHER=bash;$script;--instrument")
    fi
    cmake -G Ninja -S source/llvm -B "$variant" -DCMAKE_BUILD_TYPE=Release \
        -DLLVM_ENABLE_PROJECTS=clang -DLLVM_TARGETS_TO_BUILD=X86 \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_ENABLE_ASSERTIONS=OFF \
        -DLLVM_USE_LINKER=gold -DLLVM_ENABLE_TERMINFO=OFF \
        -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_ZLIB=OFF \
        "${args[@]}"
    cmake --build "$variant" --parallel "${JOBS:-16}" --target clang clang-resource-headers
    "$variant/bin/clang++" --version
done
