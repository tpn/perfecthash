#!/usr/bin/env bash
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
#
# Install the native PerfectHash tools and SDK on Linux or macOS.

# Only a sourced file can return here. Keep options, functions and traps
# out of the caller's shell, including when Bash reads this script on stdin.
if (return 0 2>/dev/null); then
    echo 'Run install.sh with bash instead of sourcing it.' >&2
    return 1
fi

main() {
    set -euo pipefail
    local version=${PERFECTHASH_VERSION:-}
    local prefix=${PERFECTHASH_INSTALL_DIR:-"$HOME/.local/share/perfecthash"}
    local bin=${PERFECTHASH_BIN_DIR:-"$HOME/.local/bin"}
    local base=${PERFECTHASH_BASE_URL:-https://github.com/tpn/perfecthash/releases}
    local uninstall=false dry_run=false
    local os arch tag url target marker tool link digest expected
    local tools=(PerfectHashCreate PerfectHashBulkCreate PerfectHashLut6 PerfectHashR11)

    fail() { printf 'PerfectHash: %s\n' "$*" >&2; exit 1; }
    fetch() { curl --disable --proto '=https' --proto-redir '=https' -fsS "$@"; }

    while (( $# )); do
        case "$1" in
            --version) version=${2:?--version needs a release number}; shift ;;
            --prefix) prefix=${2:?--prefix needs an install directory}; shift ;;
            --uninstall) uninstall=true ;;
            --dry-run) dry_run=true ;;
            --help|-h)
                echo 'Usage: bash install.sh [--version X.Y.Z[rcN]] [--prefix DIR] [--dry-run] [--uninstall]'
                return ;;
            *) fail "Unknown argument $1. See --help." ;;
        esac
        shift
    done

    # Use the same paths for ownership checks and writes, even when the
    # parent directories do not exist yet. macOS lacks realpath -m.
    # Preserve trailing newlines that command substitution would strip.
    normalize_dir() {
        local rest=$1 dir='' part resolved
        while [[ -n $rest ]]; do
            rest=${rest#/}
            part=${rest%%/*}
            rest=${rest#"$part"}
            case "$part" in
                ''|.) continue ;;
                ..) dir=${dir%/*} ;;
                *)
                    dir="${dir%/}/$part"
                    if [[ -L $dir ]]; then
                        resolved=$(cd -P -- "$dir" && printf '%s/' "$PWD") ||
                            fail "Cannot resolve $dir."
                        dir=${resolved%/}
                    elif [[ -e $dir && ! -d $dir ]]; then
                        fail "Not a directory: $dir."
                    fi
                    ;;
            esac
        done
        printf -v "$2" '%s' "${dir:-/}"
    }

    [[ $prefix == /* ]] || prefix="$PWD/$prefix"
    [[ $bin == /* ]] || bin="$PWD/$bin"
    normalize_dir "$prefix" prefix
    normalize_dir "$bin" bin

    valid_version() {
        [[ $1 =~ ^(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){1,3}(rc(0|[1-9][0-9]*))?$ ]]
    }

    # Older launchers may spell the same prefix with a symlink or /./.
    # Only infer a version from an absolute link under this prefix.
    linked_version() {
        local tool=$1 path sdk
        # Keep a trailing newline in the filename from disappearing.
        path=$(readlink -n "$bin/$tool" && printf .) || return 1
        path=${path%.}
        [[ $path == /*"/bin/$tool" ]] || return 1
        sdk=${path%/bin/*}
        valid_version "${sdk##*/}" || return 1
        [[ ${sdk%/*}/ -ef $prefix && ! -L $sdk && -f $sdk/.perfecthash-install ]] || return 1
        printf '%s\n' "${sdk##*/}"
    }

    case "$(uname -s)" in
        Linux) os=linux ;;
        Darwin) os=macos ;;
        *) fail "Use install.sh on Linux or macOS and install.ps1 on Windows." ;;
    esac
    case "$(uname -m)" in
        x86_64|amd64) arch=x86_64 ;;
        arm64|aarch64) arch=arm64 ;;
        *) fail "Expected x86_64 or arm64." ;;
    esac

    if [[ -z $version ]]; then
        if $uninstall; then
            version=$(linked_version PerfectHashCreate) ||
                fail "Specify --version to uninstall."
        else
            tag=$(fetch -o /dev/null -w '%{redirect_url}' "${base%/}/latest")
            [[ $tag =~ /tag/v([0-9]+\.[0-9]+\.[0-9]+)$ ]] || fail "No stable release redirect."
            version=${BASH_REMATCH[1]}
        fi
    else
        version=${version#v}
    fi
    valid_version "$version" || fail "Invalid version '$version'."
    target="${prefix%/}/$version"
    [[ ! -L $target ]] || fail "Refusing to use a symlink at $target. Use a real SDK version directory."
    marker="$target/.perfecthash-install"
    url="${base%/}/download/v$version/perfecthash-$version-full-$os-$arch.tar.gz"

    if [[ -f $marker ]]; then
        [[ $(cat "$marker") == "$os-$arch" ]] ||
            fail "Platform mismatch at $target. Expected $os-$arch. Use the original platform or a separate --prefix."
    elif $uninstall; then
        fail "No managed install at $target."
    fi

    # Removing a managed SDK also removes any commands or SDKs beneath it.
    require_outside_sdk() {
        local parent=$1
        while [[ -n $parent ]]; do
            [[ ! -f $parent/.perfecthash-install ]] ||
                fail "Choose a separate directory outside $parent. Move personal files out before uninstalling."
            parent=${parent%/*}
        done
    }
    require_outside_sdk "$bin"

    if $uninstall; then
        # Older installations may already contain another managed version.
        local nested
        nested=$(find "$target" -mindepth 2 -name .perfecthash-install -print) ||
            fail "Cannot inspect $target."
        [[ -z $nested ]] || fail "Remove the nested SDK first: $nested."
        echo "Uninstall $target and its links in $bin"
        $dry_run && return 0
        for tool in "${tools[@]}"; do
            link="$bin/$tool"
            if [[ -L $link && $(linked_version "$tool") == "$version" ]]; then
                rm -- "$link"
            fi
        done
        rm -rf -- "$target"
        return
    fi

    require_outside_sdk "$prefix"
    # On macOS, also reject paths differing only by case before the
    # SDK exists, including on the default case-insensitive volume.
    if [[ $os == macos ]]; then shopt -s nocasematch; fi
    [[ $bin/ != "$target/"* ]] ||
        fail "Choose a separate directory for links outside $target."
    for tool in "${tools[@]}"; do
        [[ $prefix/ != "${bin%/}/$tool/"* ]] ||
            fail "Choose a separate directory for the SDK outside $bin/$tool."
    done
    shopt -u nocasematch
    printf 'Install %s\nSDK: %s\nCommands: %s\n' "$url" "$target" "$bin"
    $dry_run && return 0

    # Only replace links to other versions installed under this prefix.
    for tool in "${tools[@]}"; do
        link="$bin/$tool"
        if [[ -e $link || -L $link ]]; then
            linked_version "$tool" >/dev/null ||
                fail "Refusing to replace $link. Check the link and remove it if stale."
        fi
    done

    if [[ -f $marker ]]; then
        [[ -x "$target/bin/PerfectHashCreate" ]] ||
            fail "Incomplete install at $target. Uninstall this version first."
    else
        [[ ! -e $target && ! -L $target ]] || fail "Refusing to replace $target."
        mkdir -p "$prefix"
        stage=$(mktemp -d "$prefix/.install.XXXXXXXX")
        trap 'rm -rf -- "$stage"' EXIT
        fetch -L -o "$stage/archive.tar.gz" "$url" ||
            fail "Download failed for $url (check ${base%/} for published v$version assets)."
        fetch -L -o "$stage/checksum" "$url.sha256" ||
            fail "Checksum download failed for $url.sha256 (check ${base%/})."
        # Older sidecars include the build machine's absolute archive path.
        expected=$(awk 'NR == 1 { sub(/\r$/, ""); print tolower($1) }' "$stage/checksum")
        if command -v sha256sum >/dev/null; then
            digest=$(sha256sum < "$stage/archive.tar.gz")
        else
            digest=$(shasum -a 256 < "$stage/archive.tar.gz")
        fi
        [[ $expected == "${digest%% *}" ]] || fail "SHA-256 mismatch for $url."

        tar -xzf "$stage/archive.tar.gz" -C "$stage"
        set -- "$stage"/perfecthash-*
        [[ $# == 1 && ( ${1##*/} == "perfecthash-$version-$os-$arch" ||
                        ${1##*/} == "perfecthash-$version-full-$os-$arch" ) &&
           -x "$1/bin/PerfectHashCreate" ]] || fail "Unexpected archive layout."
        echo "$os-$arch" > "$1/.perfecthash-install"
        mv "$1" "$target"
    fi

    mkdir -p "$bin"
    [[ ! $bin -ef "$target/bin" ]] || fail "Choose a separate directory for links."
    for tool in "${tools[@]}"; do
        if [[ -x "$target/bin/$tool" ]]; then
            ln -sfn "$target/bin/$tool" "$bin/$tool"
        elif [[ -L "$bin/$tool" ]]; then
            rm -- "$bin/$tool"
        fi
    done
    if [[ $os == macos && $version == 0.74.0 ]]; then
        echo "If 0.74.0 cannot find libc++.1.dylib, try DYLD_FALLBACK_LIBRARY_PATH=/usr/lib PerfectHashCreate"
    fi
    local py_pkg="tpn-perfecthash"
    [[ $version == *rc* ]] && py_pkg="tpn-perfecthash==$version"
    echo "Add $bin to PATH. For the Python ph CLI and Scope Studio, run uv tool install '$py_pkg'"
}

main "$@"
