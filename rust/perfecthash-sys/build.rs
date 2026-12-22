// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use std::env;
use std::path::{Path, PathBuf};

const HEADER: &str = "PerfectHash/PerfectHashOnlineJit.h";

fn watch(path: &Path) {
    println!("cargo:rerun-if-changed={}", path.display());
}

fn sdk() -> Option<(PathBuf, Vec<PathBuf>)> {
    let path = |name| {
        println!("cargo:rerun-if-env-changed={name}");
        env::var_os(name).map(|value| env::current_dir().unwrap().join(value))
    };
    let prefix = path("PERFECTHASH_PREFIX");
    let lib = path("PERFECTHASH_LIB_DIR");
    let include = path("PERFECTHASH_INCLUDE_DIR");
    match (prefix, lib, include) {
        (None, None, None) => None,
        (Some(root), None, None) => {
            let dirs = vec![root.join("lib"), root.join("lib64")];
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
        manifest.join("vendor")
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
        config.define("CMAKE_C_FLAGS_RELEASE", "/O2 /Ob2 /DNDEBUG");
    }
    (source.join("include"), vec![config.build().join("lib")])
}

// MSVC names both the import library and the static archive
// PerfectHashOnlineCore.lib. A static directory is unambiguous even when
// a DLL is installed next to the SDK.
fn windows_import(dir: &Path) -> bool {
    if dir.ends_with("static") || dir.ends_with("static/Release") {
        return false;
    }
    let lib = if dir.ends_with("Release") {
        dir.parent().unwrap()
    } else {
        dir
    };
    let bin = lib.join("../bin");
    !dir.join("PerfectHashAsm.lib").is_file()
        || [dir, &bin, &bin.join("Release")]
            .iter()
            .any(|path| path.join("PerfectHashOnlineCore.dll").is_file())
}

fn asm_dir(dir: &Path, name: &str) -> Option<PathBuf> {
    // CMake builds use lib/Release/static, while static-only SDKs can
    // place the same archive in lib/static/Release. Match the build
    // configuration before looking for an installed, unversioned ASM.
    let mut paths = vec![dir.to_owned()];
    if dir.ends_with("Release/static") || dir.ends_with("static/Release") {
        let lib = dir.parent()?.parent()?;
        paths.extend([lib.join("Release"), lib.to_owned()]);
    } else if dir.ends_with("static") {
        paths.push(dir.parent()?.to_owned());
    }
    paths.into_iter().find(|path| path.join(name).is_file())
}

fn link(os: &str, dirs: &[PathBuf]) {
    let shared = match os {
        "windows" => "PerfectHashOnlineCore.lib",
        "macos" => "libPerfectHashOnlineCore.dylib",
        _ => "libPerfectHashOnlineCore.so",
    };
    let (archive, asm) = if os == "windows" {
        ("PerfectHashOnlineCore.lib", "PerfectHashAsm.lib")
    } else {
        ("libPerfectHashOnlineCore.a", "libPerfectHashAsm.a")
    };
    for dir in dirs {
        let mut paths = vec![dir.to_owned(), dir.join("static")];
        if os == "windows" {
            paths.extend([
                dir.join("Release"),
                dir.join("Release/static"),
                dir.join("static/Release"),
            ]);
        }
        for subdir in paths {
            if subdir.join(shared).is_file() && (os != "windows" || windows_import(&subdir)) {
                watch(&subdir.join(shared));
                println!("cargo:rustc-link-search=native={}", subdir.display());
                println!("cargo:rustc-link-lib=dylib=PerfectHashOnlineCore");
                return;
            }
            if !subdir.join(archive).is_file() {
                continue;
            }
            watch(&subdir.join(archive));
            println!("cargo:rustc-link-search=native={}", subdir.display());
            println!("cargo:rustc-link-lib=static=PerfectHashOnlineCore");
            if let Some(asm_dir) = asm_dir(&subdir, asm) {
                watch(&asm_dir.join(asm));
                println!("cargo:rustc-link-search=native={}", asm_dir.display());
                println!("cargo:rustc-link-lib=static=PerfectHashAsm");
            } else if os == "windows" {
                panic!("The x64 MSVC archive requires PerfectHashAsm.lib");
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
    let (include, dirs) = sdk().unwrap_or_else(|| bundled(&os));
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
    link(&os, &dirs);
}
