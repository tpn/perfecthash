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
        // A Windows import library and a static archive have identical names.
        // CMake installs the static archive in lib/static and ASM in lib.
        let import = os == "windows"
            && !dir.ends_with("static")
            && (dir.join("../bin/PerfectHashOnlineCore.dll").is_file()
                || dir.join("PerfectHashOnlineCore.dll").is_file()
                || !dir.join(asm).is_file());
        if dir.join(shared).is_file() && (os != "windows" || import) {
            watch(&dir.join(shared));
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=dylib=PerfectHashOnlineCore");
            return;
        }
        for subdir in [dir.clone(), dir.join("static")] {
            if !subdir.join(archive).is_file() {
                continue;
            }
            watch(&subdir.join(archive));
            println!("cargo:rustc-link-search=native={}", subdir.display());
            println!("cargo:rustc-link-lib=static=PerfectHashOnlineCore");
            let asm_dir = if subdir.ends_with("static") && !subdir.join(asm).is_file() {
                subdir.parent().unwrap()
            } else {
                &subdir
            };
            if asm_dir.join(asm).is_file() {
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
