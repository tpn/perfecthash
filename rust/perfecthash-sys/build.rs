// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use std::env;
use std::path::{Path, PathBuf};

const HEADER: &str = "PerfectHash/PerfectHashOnlineJit.h";

fn watch(path: &Path) {
    println!("cargo:rerun-if-changed={}", path.display());
}

fn sdk(os: &str, arch: &str) -> Option<(PathBuf, Vec<PathBuf>)> {
    let path = |name| {
        println!("cargo:rerun-if-env-changed={name}");
        env::var_os(name)
            .filter(|value| !value.is_empty())
            .map(|value| {
                let path = PathBuf::from(value);
                assert!(path.is_absolute(), "{name} must be an absolute path");
                path
            })
    };
    let prefix = path("PERFECTHASH_PREFIX");
    let lib = path("PERFECTHASH_LIB_DIR");
    let include = path("PERFECTHASH_INCLUDE_DIR");
    match (prefix, lib, include) {
        (None, None, None) => None,
        (Some(root), None, None) => {
            let mut dirs = vec![root.join("lib"), root.join("lib64")];
            if os == "linux" && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
                dirs.insert(0, root.join(format!("lib/{arch}-linux-gnu")));
            }
            Some((root.join("include"), dirs))
        }
        (None, Some(lib), Some(include)) => Some((include, vec![lib])),
        _ => panic!(
            "Specify either PERFECTHASH_PREFIX or both PERFECTHASH_LIB_DIR and PERFECTHASH_INCLUDE_DIR"
        ),
    }
}

fn bundled(os: &str) -> (PathBuf, Vec<PathBuf>) {
    // Always prefer the working tree in development, even after staging.
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.join("../..");
    let source = if manifest.ends_with("rust/perfecthash-sys")
        && root.join("include").join(HEADER).is_file()
    {
        root
    } else {
        // Cargo records the revision in packages assembled from a Git tree.
        // Reject a previous staging run even when --allow-dirty was supplied.
        let vcs = manifest.join(".cargo_vcs_info.json");
        let vendor = manifest.join("vendor");
        if vcs.exists() {
            let revision = std::fs::read_to_string(vendor.join(".perfecthash-source"))
                .expect("Run scripts/stage-vendor.py before packaging");
            let revision = revision.trim();
            let info = std::fs::read_to_string(&vcs).expect("Cannot read Cargo VCS metadata");
            assert!(
                revision.len() == 40 && info.contains(&format!("\"{revision}\"")),
                "Stale PerfectHash sources. Rerun scripts/stage-vendor.py before packaging."
            );
            watch(&vcs);
        }
        vendor
    };
    assert!(
        source.join("CMakeLists.txt").is_file(),
        "Missing native sources. Run scripts/stage-vendor.py before packaging."
    );
    for path in [
        "CMakeLists.txt",
        "cmake",
        "include",
        "src/CMakeLists.txt",
        "src/PerfectHash",
        "src/PerfectHashAsm",
        "src/PerfectHashVersion.rc",
    ] {
        watch(&source.join(path));
    }
    watch(Path::new("native"));

    // Cargo's debug builds still link the release CRT on MSVC.
    let mut config = cmake::Config::new("native");
    config.profile("Release").define("PH_SOURCE:PATH", &source);
    if os == "windows" {
        // The cmake crate otherwise replaces Visual Studio's optimization flags.
        for language in ["C", "CXX"] {
            config.define(
                format!("CMAKE_{language}_FLAGS_RELEASE"),
                "/O2 /Ob2 /DNDEBUG",
            );
        }
    }
    (source.join("include"), vec![config.build().join("lib")])
}

// Both MSVC libraries have the same filename. The first COFF linker
// member indexes defined symbols, including __imp_ entries for DLL imports.
// A static library can *reference* other imports in later object members.
fn windows_import(path: &Path) -> Option<bool> {
    let bytes = std::fs::read(path).ok()?;
    if !bytes.starts_with(b"!<arch>\n/ ") {
        return None;
    }
    // Eight-byte signature, then a 60-byte archive header. The ASCII
    // member size is at offset 48 in the header. The index starts with
    // a big-endian symbol count and one four-byte offset per symbol.
    let size = std::str::from_utf8(bytes.get(56..66)?)
        .ok()?
        .trim()
        .parse::<usize>()
        .ok()?;
    let index = bytes.get(68..)?.get(..size)?;
    let count = u32::from_be_bytes(index.get(..4)?.try_into().ok()?) as usize;
    let names = index.get(4..)?.get(count.checked_mul(4)?..)?;
    let mut found = false;
    for name in names.split(|&b| b == 0).take(count) {
        if name == b"__imp_PhOnlineJitOpen" {
            return Some(true);
        }
        found |= name == b"PhOnlineJitOpen";
    }
    found.then_some(false)
}

const CONFIGS: [&str; 4] = ["Release", "RelWithDebInfo", "MinSizeRel", "Debug"];

// Accept both lib/static/<config> (SDK) and lib/<config>/static (CMake).
fn sdk_dirs(dir: &Path, asm: bool) -> Vec<PathBuf> {
    let mut paths = vec![dir.to_owned(), dir.join("static")];
    for config in CONFIGS {
        if asm || config != "Debug" {
            paths.extend([
                dir.join(config),
                dir.join(config).join("static"),
                dir.join("static").join(config),
            ]);
        }
    }
    paths
}

fn sdk_layout(dir: &Path) -> (&Path, &str) {
    let mut lib = dir;
    let mut config = "";
    let mut archive = false;
    while let Some(part) = lib.file_name().and_then(|name| name.to_str()) {
        if !archive && part.eq_ignore_ascii_case("static") {
            archive = true;
        } else if config.is_empty() && CONFIGS.iter().any(|name| part.eq_ignore_ascii_case(name)) {
            config = part;
        } else {
            break;
        }
        lib = lib.parent().unwrap();
    }
    (lib, config)
}

fn link(os: &str, dirs: &[PathBuf], external: bool) {
    let windows = os == "windows";
    let force_static = if windows && external {
        println!("cargo:rerun-if-env-changed=PERFECTHASH_STATIC");
        match env::var("PERFECTHASH_STATIC").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            Err(env::VarError::NotPresent) => None,
            _ => panic!("PERFECTHASH_STATIC must be 0 or 1"),
        }
    } else {
        None
    };
    let shared = match os {
        "windows" => "PerfectHashOnlineCore.lib",
        "macos" => "libPerfectHashOnlineCore.dylib",
        _ => "libPerfectHashOnlineCore.so",
    };
    let (archive, asm) = if windows {
        ("PerfectHashOnlineCore.lib", "PerfectHashAsm.lib")
    } else {
        ("libPerfectHashOnlineCore.a", "libPerfectHashAsm.a")
    };
    let mut missing_asm = false;
    for dir in dirs {
        let paths = if external {
            sdk_dirs(dir, false)
        } else {
            vec![dir.to_owned(), dir.join("static")]
        };
        for subdir in paths {
            if !subdir.join(shared).is_file() && !subdir.join(archive).is_file() {
                continue;
            }
            let (lib, config) = sdk_layout(&subdir);
            // Cargo must re-probe a partially installed SDK when a missing
            // assembly companion appears without a change to Core itself.
            if external && lib.parent().is_some() {
                watch(lib);
            }
            let import = if windows && external {
                let Some(import) = windows_import(&subdir.join(archive)) else {
                    continue;
                };
                if force_static == Some(import) {
                    continue;
                }
                import
            } else {
                !windows && subdir.join(shared).is_file()
            };
            // SDKs can keep the assembly archive beside Core, beside its
            // configuration directory or at the root of the library tree.
            let mut companions = vec![subdir.clone()];
            if external {
                if subdir != lib {
                    companions.push(subdir.parent().unwrap().to_owned());
                }
                companions.push(lib.join(config));
                companions.extend(sdk_dirs(lib, true));
                // GNUInstallDirs can put Core under lib/<target> while
                // the SDK's assembly library remains in lib.
                if let Some(parent) = lib.parent() {
                    if parent.ends_with("lib") || parent.ends_with("lib64") {
                        watch(parent);
                        companions.extend(sdk_dirs(parent, true));
                    }
                }
            }
            let asm_dir = companions.into_iter().find(|p| p.join(asm).is_file());
            if windows && !import && asm_dir.is_none() {
                missing_asm = true;
                continue;
            }
            if external {
                watch(&subdir.join(if import { shared } else { archive }));
            }
            println!("cargo:rustc-link-search=native={}", subdir.display());
            if import {
                println!("cargo:rustc-link-lib=dylib=PerfectHashOnlineCore");
                return;
            }
            println!("cargo:rustc-link-lib=static=PerfectHashOnlineCore");
            if let Some(asm_dir) = asm_dir {
                if external {
                    watch(&asm_dir.join(asm));
                }
                println!("cargo:rustc-link-search=native={}", asm_dir.display());
                println!("cargo:rustc-link-lib=static=PerfectHashAsm");
            }
            // Only external Unix archives may use the upstream C++ pool.
            if external && !windows {
                println!("cargo:rerun-if-env-changed=CXXSTDLIB");
                let default = if os == "macos" { "c++" } else { "stdc++" };
                let runtime = env::var("CXXSTDLIB").unwrap_or_else(|_| default.to_owned());
                if !runtime.is_empty() {
                    println!("cargo:rustc-link-lib={runtime}");
                }
            }
            let libs: &[&str] = match os {
                "windows" => &[
                    "rpcrt4",
                    "advapi32",
                    "kernel32",
                    "user32",
                    "ucrt",
                    "vcruntime",
                ],
                "macos" => &["pthread", "dl", "m"],
                _ => &["pthread", "dl", "m", "rt"],
            };
            for lib in libs {
                println!("cargo:rustc-link-lib={lib}");
            }
            return;
        }
    }
    assert!(
        !missing_asm,
        "The x64 MSVC archive requires PerfectHashAsm.lib"
    );
    match force_static {
        Some(true) => {
            panic!("PERFECTHASH_STATIC=1 requires a static PerfectHashOnlineCore.lib in {dirs:?}")
        }
        Some(false) => {
            panic!("PERFECTHASH_STATIC=0 requires an import PerfectHashOnlineCore.lib in {dirs:?}")
        }
        None => panic!("Missing or invalid PerfectHashOnlineCore library in {dirs:?}"),
    }
}

fn main() {
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target = env::var("TARGET").unwrap();
    assert!(
        matches!(
            (os.as_str(), arch.as_str()),
            ("linux" | "macos", "x86_64" | "aarch64")
        ) || target == "x86_64-pc-windows-msvc",
        "Unsupported PerfectHash target: {target}"
    );
    if os == "windows" {
        assert!(
            !env::var("CARGO_CFG_TARGET_FEATURE")
                .unwrap_or_default()
                .split(',')
                .any(|feature| feature == "crt-static"),
            "PerfectHash requires the default dynamic MSVC runtime"
        );
    }
    let sdk = sdk(&os, &arch);
    let external = sdk.is_some();
    let (include, dirs) = sdk.unwrap_or_else(|| bundled(&os));
    let header = include.join(HEADER);
    watch(&header);
    let declarations = std::fs::read_to_string(&header)
        .unwrap_or_else(|error| panic!("Cannot read {}: {error}", header.display()));
    assert!(
        declarations.contains("PhOnlineJitLookupExact32")
            && declarations.contains("PhOnlineJitLookupExact64")
            && declarations.contains("PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH"),
        "PerfectHash SDK lacks D32 or exact lookup support"
    );
    println!(
        "cargo:rustc-env=PERFECTHASH_HEADER_DIR={}",
        include.display()
    );
    println!("cargo:rustc-env=PERFECTHASH_TARGET={target}");
    link(&os, &dirs, external);
}
