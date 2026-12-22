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
        env::var_os(name).map(|value| {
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

// MSVC names both the import library and the static archive
// PerfectHashOnlineCore.lib. Accept both lib/static/<config> (SDK)
// and lib/<config>/static (CMake) including mixed-case user paths.
fn windows_layout(dir: &Path) -> (&Path, &str, bool) {
    let mut lib = dir;
    let mut config = "";
    let mut archive = false;
    while let Some(part) = lib.file_name().and_then(|name| name.to_str()) {
        if !archive && part.eq_ignore_ascii_case("static") {
            archive = true;
        } else if config.is_empty()
            && ["Release", "RelWithDebInfo", "MinSizeRel", "Debug"]
                .iter()
                .any(|name| part.eq_ignore_ascii_case(name))
        {
            config = part;
        } else {
            break;
        }
        lib = lib.parent().unwrap();
    }
    (lib, config, archive)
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
        let mut paths = vec![dir.to_owned(), dir.join("static")];
        if windows && external {
            for config in ["Release", "RelWithDebInfo", "MinSizeRel"] {
                paths.extend([
                    dir.join(config),
                    dir.join(config).join("static"),
                    dir.join("static").join(config),
                ]);
            }
            if force_static == Some(true) {
                paths.sort_by_key(|p| !windows_layout(p).2);
            }
        }
        for subdir in paths {
            if !subdir.join(shared).is_file() && !subdir.join(archive).is_file() {
                continue;
            }
            let (lib, config, static_dir) = if windows {
                windows_layout(&subdir)
            } else if subdir.ends_with("static") {
                (subdir.parent().unwrap(), "", true)
            } else {
                (dir.as_path(), "", false)
            };
            let asm_dir = [subdir.clone(), lib.join(config), lib.to_owned()]
                .into_iter()
                .find(|p| p.join(asm).is_file());
            let import = if windows && external {
                // Watch companion libraries too. An SDK update may change
                // the selected linkage without changing the core library.
                if lib.parent().is_some() {
                    watch(lib);
                }
                if static_dir && force_static == Some(false) {
                    continue;
                }
                if let Some(force) = force_static {
                    !force
                } else if static_dir {
                    false
                } else {
                    let bin = lib.join("../bin");
                    if bin.is_dir() {
                        watch(&bin);
                    } else if let Some(root) = lib.parent() {
                        // An SDK install may gain a bin directory later.
                        if asm_dir.is_some()
                            && root.parent().is_some()
                            && root.join("include").join(HEADER).is_file()
                        {
                            watch(root);
                        }
                    }
                    asm_dir.is_none()
                        || [&subdir, &bin, &bin.join(config)]
                            .iter()
                            .any(|p| p.join("PerfectHashOnlineCore.dll").is_file())
                }
            } else {
                !windows && subdir.join(shared).is_file()
            };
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
            let libs: &[&str] = match os {
                "windows" => &[
                    "rpcrt4",
                    "advapi32",
                    "kernel32",
                    "user32",
                    "ucrt",
                    "vcruntime",
                ],
                "macos" => &["c++", "pthread", "dl", "m"],
                _ => &["stdc++", "pthread", "dl", "m", "rt"],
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
    panic!("Missing PerfectHashOnlineCore library in {dirs:?}");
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
