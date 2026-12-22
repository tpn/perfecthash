// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use object::read::archive::ArchiveFile;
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
            let lib = root.join("lib");
            let lib64 = root.join("lib64");
            // A preferred library can appear in a new sibling directory.
            if lib.is_dir() != lib64.is_dir() {
                let existing = if lib.is_dir() { &lib } else { &lib64 };
                if dedicated_sdk(existing) {
                    watch_sdk(&root);
                }
            }
            let mut dirs = vec![lib, lib64];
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

// Both MSVC libraries have the same filename. Inspect the archive's
// *defined* symbols, since static objects can reference unrelated imports.
fn windows_import(path: &Path) -> Option<bool> {
    let bytes = std::fs::read(path).ok()?;
    let archive = ArchiveFile::parse(&*bytes).ok()?;
    let mut found = false;
    for symbol in archive.symbols().ok()?? {
        let name = symbol.ok()?.name();
        if name == b"__imp_PhOnlineJitOpen" {
            return Some(true);
        }
        // An external CRT-free build must not intercept exceptions in
        // the host before the first call to PhOnlineJitOpen.
        if name == b"__C_specific_handler" {
            println!(
                "cargo:warning=Skipping {} with a custom __C_specific_handler. Use the DLL or bundled build.",
                path.display()
            );
            return None;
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

// Only traverse above an explicit library directory when it is a known
// layout under lib or lib64. An arbitrary directory named "static" or
// "Release" does not confer permission to link objects from its parent.
fn sdk_root(dir: &Path) -> &Path {
    let (base, _) = sdk_layout(dir);
    let lib = if base.ends_with("x86_64-linux-gnu") || base.ends_with("aarch64-linux-gnu") {
        base.parent().unwrap()
    } else {
        base
    };
    match lib.file_name().and_then(|name| name.to_str()) {
        Some(name) if name.eq_ignore_ascii_case("lib") || name.eq_ignore_ascii_case("lib64") => lib,
        _ => dir,
    }
}

// PerfectHashAsm is built only on x86-64. SDKs can keep it beside Core,
// in a sibling configuration or at the root of a multiarch library tree.
fn find_asm(
    dir: &Path,
    name: &str,
    root: Option<&Path>,
    accept: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let usable = |path: &Path| path.join(name).is_file() && accept(&path.join(name));
    if usable(dir) {
        return Some(dir.to_owned());
    }
    let root = root?;
    let (base, config) = sdk_layout(dir);
    let lib = if base.starts_with(root) { base } else { root };
    let mut paths = Vec::new();
    if dir != lib {
        paths.push(dir.parent()?.to_owned());
    }
    paths.push(lib.join(config));
    paths.extend(sdk_dirs(lib, true));
    if lib != root {
        paths.extend(sdk_dirs(root, true));
    }
    paths.into_iter().find(|p| usable(p))
}

// Also notice new files (a missing assembly companion or a preferred
// shared library) in a dedicated SDK. Cargo scans watched directories
// recursively, so only track selected files in system library trees.
fn dedicated_sdk(tree: &Path) -> bool {
    // Either the public path or the destination of a symlink can be a
    // shared package tree. Exclude both before asking Cargo to scan it.
    let shared = |dir: &Path| {
        let system = ["/usr", "/lib", "/lib64", "/opt/homebrew"];
        dir.parent().is_none()
            || system.iter().any(|path| dir.starts_with(path))
            || dir.ancestors().any(|p| {
                p.ends_with(".local") || p.ends_with(".linuxbrew") || p.join("conda-meta").is_dir()
            })
    };
    !shared(tree) && tree.canonicalize().is_ok_and(|path| !shared(&path))
}

fn watch_sdk(tree: &Path) {
    if dedicated_sdk(tree) {
        watch(tree);
    }
}

fn matches_linux_target(file: object::Architecture, arch: &str) -> bool {
    matches!(
        (file, arch),
        (object::Architecture::X86_64, "x86_64") | (object::Architecture::Aarch64, "aarch64")
    )
}

fn linux_shared(path: &Path, arch: &str) -> bool {
    use object::read::elf::ElfFile64;
    use object::{Object, ObjectSymbol};

    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    let Ok(file) = ElfFile64::<object::LittleEndian>::parse(&*bytes) else {
        return false;
    };
    file.kind() == object::ObjectKind::Dynamic
        && matches_linux_target(file.architecture(), arch)
        && file.dynamic_symbols().any(|symbol| {
            symbol.is_global()
                && !symbol.is_undefined()
                && symbol
                    .name_bytes()
                    .is_ok_and(|name| name == b"PhOnlineJitOpen")
        })
}

// Resolve references across all members of a Linux SDK. Either a
// companion or the core archive itself can define the assembly routines.
// Leave unknown formats (such as LTO bitcode) available as fallbacks.
fn complete_sdk(core: &Path, companion: Option<&Path>, arch: &str) -> Option<bool> {
    use object::read::elf::ElfFile64;
    use object::{Object, ObjectSymbol};
    use std::collections::HashSet;

    let mut required = HashSet::new();
    let mut defined = HashSet::new();
    for path in std::iter::once(core).chain(companion) {
        let bytes = std::fs::read(path).ok()?;
        let archive = ArchiveFile::parse(&*bytes).ok()?;
        for member in archive.members() {
            let data = member.ok()?.data(&*bytes).ok()?;
            let file = ElfFile64::<object::LittleEndian>::parse(data).ok()?;
            if !matches_linux_target(file.architecture(), arch) {
                return Some(false);
            }
            for symbol in file.symbols().filter(|s| s.is_global()) {
                let name = symbol.name_bytes().ok()?;
                if name == b"PhOnlineJitOpen"
                    || name.starts_with(b"RtlCopyPages")
                    || name.starts_with(b"RtlFillPages")
                {
                    if symbol.is_undefined() {
                        if !symbol.is_weak() {
                            required.insert(name.to_vec());
                        }
                    } else {
                        defined.insert(name.to_vec());
                    }
                }
            }
        }
    }
    Some(defined.contains(b"PhOnlineJitOpen".as_slice()) && required.is_subset(&defined))
}

fn link(os: &str, arch: &str, dirs: &[PathBuf], external: bool) {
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
    // A multiarch SDK can contain a partial archive installation alongside
    // a complete shared library. Prefer the latter across all Unix paths.
    let mut archives = Vec::new();
    for dir in dirs {
        if !dir.is_dir() {
            continue;
        }
        let root = external.then(|| sdk_root(dir));
        let paths = if let Some(root) = root {
            watch_sdk(root);
            sdk_dirs(dir, false)
        } else {
            vec![dir.to_owned(), dir.join("static")]
        };
        for subdir in paths {
            if !windows
                && external
                && subdir.join(shared).is_file()
                && (os != "linux" || linux_shared(&subdir.join(shared), arch))
            {
                watch(&subdir.join(shared));
                println!("cargo:rustc-link-search=native={}", subdir.display());
                println!("cargo:rustc-link-lib=dylib=PerfectHashOnlineCore");
                return;
            }
            if subdir.join(archive).is_file() {
                archives.push((subdir, root));
            }
        }
    }
    // Prefer a fully resolved ELF installation over an opaque archive.
    // Look for assembly only when the core actually needs it.
    let mut candidates = Vec::new();
    for (dir, root) in archives {
        if external && os == "linux" {
            let core = dir.join(archive);
            match complete_sdk(&core, None, arch) {
                Some(true) => candidates.push((false, dir, None)),
                Some(false) if arch == "x86_64" => {
                    if let Some(pair) = find_asm(&dir, asm, root, |path| {
                        complete_sdk(&core, Some(path), arch) == Some(true)
                    }) {
                        candidates.push((false, dir, Some(pair)));
                    }
                }
                Some(false) => {}
                None => {
                    let pair = if arch == "x86_64" {
                        find_asm(&dir, asm, root, |_| true)
                    } else {
                        None
                    };
                    candidates.push((true, dir, pair));
                }
            }
        } else {
            let pair = if windows {
                find_asm(&dir, asm, root, |_| true)
            } else {
                None
            };
            candidates.push((false, dir, pair));
        }
    }
    candidates.sort_by_key(|(opaque, _, _)| *opaque);
    let mut missing_asm = false;
    for (_, subdir, asm_dir) in candidates {
        let import = if windows && external {
            let Some(import) = windows_import(&subdir.join(archive)) else {
                continue;
            };
            if force_static == Some(import) {
                continue;
            }
            import
        } else {
            false
        };
        if windows && !import && asm_dir.is_none() {
            missing_asm = true;
            continue;
        }
        if external {
            watch(&subdir.join(archive));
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
            if os == "linux" && subdir != asm_dir && subdir.join(asm).is_file() {
                // The linker would otherwise take a rejected archive in
                // the core's search directory before the validated one.
                let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
                std::fs::copy(asm_dir.join(asm), out.join("libPerfectHashAsmRust.a"))
                    .expect("Cannot stage the selected assembly archive");
                println!("cargo:rustc-link-search=native={}", out.display());
                println!("cargo:rustc-link-lib=static=PerfectHashAsmRust");
            } else {
                println!("cargo:rustc-link-search=native={}", asm_dir.display());
                println!("cargo:rustc-link-lib=static=PerfectHashAsm");
            }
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
    assert!(
        !missing_asm,
        "The x64 MSVC archive requires PerfectHashAsm.lib"
    );
    if os == "linux" {
        panic!("No usable {arch} OnlineCore library in {dirs:?}. Check the ELF architecture and any PerfectHashAsm dependency (RtlCopyPages_AVX2).");
    }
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
    println!("cargo:rustc-check-cfg=cfg(perfecthash_bundled)");
    if !external {
        println!("cargo:rustc-cfg=perfecthash_bundled");
    }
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
    link(&os, &arch, &dirs, external);
}
