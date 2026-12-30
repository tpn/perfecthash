#!/usr/bin/env bash
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

sudo_cmd=""

if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
  sudo_cmd="sudo"
fi

run() {
  if [[ -n "$sudo_cmd" ]]; then
    if [[ "${PERFECTHASH_NONINTERACTIVE:-0}" == "1" ]]; then
      "$sudo_cmd" -n "$@"
    else
      "$sudo_cmd" "$@"
    fi
  else
    "$@"
  fi
}

packages=(
  base-devel
  cmake
  ninja
)

if [[ "${WITH_RUST:-0}" == "1" ]]; then
  packages+=(
    rust
  )
fi

run pacman -Sy --needed --noconfirm "${packages[@]}"

if [[ "${WITH_CUDA:-0}" == "1" ]]; then
  cat <<'CUDA_MSG'
CUDA toolkit install is optional and distro-specific.
On Arch, CUDA is available in the official repo:
https://archlinux.org/packages/extra/x86_64/cuda/
CUDA_MSG
fi
