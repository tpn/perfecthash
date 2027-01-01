// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

use object::read::archive::ArchiveFile;
use std::env;
use std::path::{Path, PathBuf};

#[path = "tests/linker.rs"]
mod linker;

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
            let marker = vendor.join(".perfecthash-source");
            watch(&marker);
            let revision = std::fs::read_to_string(marker)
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
        "src/PhDict",
        "src/PhString",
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
        found |= name == b"PhOnlineJitOpen";
    }
    found.then_some(false)
}

// Some CRT-free SDKs put all three fdlibm exports in one object. Even
// if the application only calls CHM, pulling in pow also defines scalbn.
// A successful link probe cannot tell whether the host supplies its own.
fn check_math_exports(path: &Path) {
    let exports = || -> Option<bool> {
        let bytes = std::fs::read(path).ok()?;
        let archive = ArchiveFile::parse(&*bytes).ok()?;
        for symbol in archive.symbols().ok()?? {
            if matches!(
                symbol.ok()?.name(),
                b"scalbn"
                    | b"_scalbn"
                    | b"__ieee754_pow"
                    | b"___ieee754_pow"
                    | b"__ieee754_sqrt"
                    | b"___ieee754_sqrt"
            ) {
                return Some(true);
            }
        }
        Some(false)
    };
    let reason = match exports() {
        Some(false) => return,
        Some(true) => "defines fdlibm symbols",
        None => "has an unreadable symbol index",
    };
    println!(
        "cargo:warning={} {reason}. To avoid collisions with scalbn or static libm, use the bundled build or a namespaced SDK.",
        path.display()
    );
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
fn asm_dirs(dir: &Path, name: &str, root: &Path) -> Vec<PathBuf> {
    let (base, config) = sdk_layout(dir);
    let lib = if base.starts_with(root) { base } else { root };
    let mut paths = vec![dir.to_owned()];
    if dir != lib {
        paths.push(dir.parent().unwrap().to_owned());
    }
    paths.push(lib.join(config));
    paths.extend(sdk_dirs(lib, true));
    if lib != root {
        paths.extend(sdk_dirs(root, true));
    }
    let mut seen = std::collections::HashSet::new();
    paths.retain(|path| path.join(name).is_file() && seen.insert(path.clone()));
    paths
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
    // A project may install the SDK alongside Cargo's target directory.
    // Never watch our own outputs, including through a prefix symlink.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    if shared(tree) || out.starts_with(tree) {
        return false;
    }
    match (tree.canonicalize(), out.canonicalize()) {
        (Ok(path), Ok(out)) => !shared(&path) && !out.starts_with(path),
        _ => false,
    }
}

fn watch_sdk(tree: &Path) {
    if dedicated_sdk(tree) {
        watch(tree);
    }
}

// Use the target Rust linker for SDK discovery. Object symbol scans cannot
// infer linkability for LTO, universal libraries or split static archives.
// This builds a probe but never runs it, including during cross compilation.
#[derive(Clone)]
struct Libraries {
    dirs: Vec<PathBuf>,
    libs: Vec<String>,
}

impl Libraries {
    fn check(
        &self,
        out: &Path,
        deps: Option<&Path>,
        capabilities: &[(&str, bool)],
    ) -> Result<(), String> {
        let mut rustc = std::process::Command::new(env::var_os("RUSTC").unwrap());
        rustc
            .arg("tests/link.rs")
            .args(["--crate-name", "perfecthash_probe"])
            .args([
                "--edition=2021",
                "--target",
                &env::var("TARGET").unwrap(),
                "--out-dir",
            ])
            .arg(out);
        if let Some(linker) = env::var_os("RUSTC_LINKER") {
            let mut arg = std::ffi::OsString::from("-Clinker=");
            arg.push(linker);
            rustc.arg(arg);
        }
        if let Ok(flags) = env::var("CARGO_ENCODED_RUSTFLAGS") {
            rustc.args(flags.split('\x1f').filter(|arg| !arg.is_empty()));
        }
        // A direct rustc invocation does not get Cargo's test and
        // build-script cfg declarations, even with --check-cfg in RUSTFLAGS.
        rustc.arg("--check-cfg=cfg(test,perfecthash_bundled)");
        for &(name, enabled) in capabilities {
            rustc.arg(format!("--check-cfg=cfg({name})"));
            if enabled {
                rustc.arg(format!("--cfg={name}"));
            }
        }
        // Additional --emit values in RUSTFLAGS are cumulative.
        rustc.arg("--emit=link");
        for dir in &self.dirs {
            rustc.arg("-L").arg(format!("native={}", dir.display()));
        }
        for name in &self.libs {
            rustc.arg("-l").arg(name);
        }
        if let Some(path) = deps {
            // Request the files actually opened by GNU ld or LLD, including
            // the backing archives of INPUT and GROUP linker scripts.
            std::fs::write(path, []).expect("Cannot prepare SDK dependency list");
            // Older rustc versions create symbols.o in TMPDIR. Keep
            // transient objects out of the saved SDK input watches.
            rustc
                .env("TMPDIR", out)
                .env("LC_ALL", "C")
                .arg("-Clink-arg=-Xlinker")
                .arg(format!("-Clink-arg=--dependency-file={}", path.display()));
        }
        let output = rustc
            .output()
            .expect("Cannot start the Rust SDK link check");
        if output.status.success() {
            return Ok(());
        }
        let error = String::from_utf8_lossy(&output.stderr);
        // Only retry if the driver or linker rejected the extra flag.
        // An ordinary unresolved symbol must not trigger a second probe.
        if deps.is_some() && linker::unsupported_dependency_flag(&error) {
            self.check(out, None, capabilities)
        } else {
            Err(error.into_owned())
        }
    }

    fn emit(&self) {
        for dir in &self.dirs {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
        for lib in &self.libs {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}

// A link failure can occur before the linker writes its dependency
// file. Retain the last successful list per candidate so repairing an
// existing backing file can restore a preferred SDK after fallback.
fn track_probe(
    out: &Path,
    pair: impl std::hash::Hash,
    runtime: &Runtime<'_>,
    deps: &Path,
    success: bool,
) {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    pair.hash(&mut hash);
    let archives = out.join(format!("pair-{:016x}.d", hash.finish()));
    runtime.hash(&mut hash);
    let last = out.join(format!("sdk-{:016x}.d", hash.finish()));
    if success && deps.metadata().is_ok_and(|m| m.len() > 0) {
        std::fs::copy(deps, &last).expect("Cannot save SDK dependency list");
        std::fs::copy(deps, &archives).expect("Cannot save archive dependencies");
    } else {
        // The same broken archive can be probed with a different runtime
        // after a CXXSTDLIB change. Keep its former backing files visible.
        watch_link_inputs(&archives, out);
        watch_link_inputs(&last, out);
    }
    watch_link_inputs(deps, out);
}

fn watch_link_inputs(deps: &Path, out: &Path) {
    let Ok(list) = std::fs::read_to_string(deps) else {
        return;
    };
    // Each input also has an empty Make rule on its own line. GNU ld
    // emits literal spaces in those names, while LLD escapes them.
    let mut seen = std::collections::HashSet::new();
    for input in list.lines().filter_map(|line| line.strip_suffix(':')) {
        let literal = Path::new(input);
        let unescaped = input
            .replace("\\ ", " ")
            .replace("\\#", "#")
            .replace("$$", "$");
        let path = if literal.is_file() {
            literal
        } else {
            Path::new(&unescaped)
        };
        // Retain watches for existing inputs of rejected pairs. Deleted
        // dependencies would invalidate an unrelated fallback on every
        // build. Only the selected pair can request a runtime retry.
        if path.starts_with(out) || !path.is_file() || !seen.insert(path.to_owned()) {
            continue;
        }
        watch(path);
        if path.extension().is_some_and(|ext| ext == "a") {
            let _ = is_archive_and_watch_members(path);
        }
    }
}

// A thin archive stores paths, not object bytes. A member can change
// without altering the archive or any directory inside the SDK.
fn is_archive_and_watch_members(path: &Path) -> std::io::Result<bool> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut magic = [0; 8];
    if file.read_exact(&mut magic).is_err() || &magic != b"!<thin>\n" {
        return Ok(&magic == b"!<arch>\n");
    }
    let mut bytes = magic.to_vec();
    file.read_to_end(&mut bytes)?;
    let archive = ArchiveFile::parse(&*bytes).map_err(std::io::Error::other)?;
    for entry in archive.members() {
        let entry = entry.map_err(std::io::Error::other)?;
        let name = std::str::from_utf8(entry.name()).map_err(std::io::Error::other)?;
        if name.contains(['\n', '\r']) {
            return Err(std::io::Error::other("Invalid archive member path"));
        }
        // A rejected archive may reference deleted objects. Watching
        // nonexistent paths would invalidate the working SDK on every build.
        let member = path.parent().unwrap().join(name);
        if member.is_file() {
            watch(&member);
        }
    }
    Ok(true)
}

// PerfectHash installs shared objects and archives. A linker script
// masquerading as Core or Asm could select a different SDK via a later
// -L or change the linkage kind after discovery. Leave architecture,
// symbols and LTO validation to the target link probe.
fn check_linux_library(path: &Path, ext: &str) -> std::io::Result<()> {
    use std::io::{Error, Read};
    if ext == "a" {
        if is_archive_and_watch_members(path)? {
            return Ok(());
        }
        return Err(Error::other("Expected a PerfectHash archive"));
    }
    let mut header = [0; 18];
    std::fs::File::open(path)?.read_exact(&mut header)?;
    // ELF64, little endian, ET_DYN.
    if !header.starts_with(b"\x7fELF\x02\x01") || header[16..18] != [3, 0] {
        return Err(Error::other("Expected a PerfectHash ELF shared library"));
    }
    Ok(())
}

// Give the selected files private names so neither another -L path nor a
// system library with the SDK's usual name can satisfy the probe instead.
// Use these same names for the final consumer link.
fn stage(os: &str, dir: &Path, path: &Path, name: &str, runtime: bool) -> std::io::Result<()> {
    watch(path);
    let ext = path.extension().unwrap().to_str().unwrap();
    let prefix = if os == "windows" { "" } else { "lib" };
    let alias = dir.join(format!("{prefix}{name}.{ext}"));
    if os == "linux" {
        if !runtime {
            check_linux_library(path, ext)?;
        } else if ext == "a" {
            // Unlike Core and Asm, platform runtimes may be scripts.
            is_archive_and_watch_members(path)?;
        }
        // Pin the original path, preserving relative thin-archive members
        // and the loader path of a shared library without a SONAME.
        let path = quoted_path(path)?;
        std::fs::write(alias, format!("INPUT(\"{path}\")\n"))
    } else {
        // Import libraries and Mach-O dylibs contain their runtime names.
        // Copy bytes to avoid inheriting read-only SDK permissions.
        let bytes = std::fs::read(path)?;
        if os == "windows" {
            // rustc bundles both static libraries into the rlib. Check
            // each archive for symbols that can override the host CRT
            // even before the application calls PhOnlineJitOpen.
            let invalid = std::io::Error::other;
            let archive = ArchiveFile::parse(&*bytes).map_err(invalid)?;
            if let Some(symbols) = archive.symbols().map_err(invalid)? {
                for symbol in symbols {
                    let conflict = match symbol.map_err(invalid)?.name() {
                        b"memset" => "Custom memset",
                        b"__C_specific_handler" => "A custom __C_specific_handler",
                        _ => continue,
                    };
                    return Err(std::io::Error::other(format!(
                        "{conflict} in SDK. Use the DLL or bundled build."
                    )));
                }
            }
        }
        std::fs::write(alias, bytes)
    }
}

fn quoted_path(path: &Path) -> std::io::Result<&str> {
    path.to_str()
        .filter(|s| !s.contains(['"', '\\', '\n', '\r']))
        .ok_or_else(|| std::io::Error::other("Cannot quote SDK path for the linker"))
}

#[derive(Debug, Hash, PartialEq)]
enum Runtime<'a> {
    Omit,
    Local(PathBuf),
    System(&'a str),
}

// A failed link can leave no record of a runtime script's inputs.
// Treat unknown formats as scripts rather than parsing linker syntax.
fn runtime_script(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0; 8];
    if std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_err()
    {
        return true;
    }
    !magic.starts_with(b"\x7fELF") && &magic != b"!<arch>\n" && &magic != b"!<thin>\n"
}

// Each installed runtime needs the same link check as a Core or Asm
// archive. A nearby file might belong to another architecture.
fn runtimes<'a>(
    os: &str,
    root: &Path,
    dir: &Path,
    companion: Option<&Path>,
    requested: Option<&'a str>,
) -> Vec<Runtime<'a>> {
    let Some(runtime) = requested else {
        return vec![Runtime::Omit];
    };
    let mut candidates = Vec::new();
    let (kind, name) = runtime.split_once('=').unwrap_or(("", runtime));
    let extensions: &[&str] = if os == "macos" {
        &["tbd", "dylib", "a"]
    } else {
        &["so", "a"]
    };
    for base in [Some(dir), companion, Some(root)].into_iter().flatten() {
        for &ext in extensions {
            if (kind.starts_with("static") && ext != "a")
                || (kind.starts_with("dylib") && ext == "a")
            {
                continue;
            }
            let path = base.join(format!("lib{name}.{ext}"));
            if path.is_file() {
                let candidate = Runtime::Local(path);
                if !candidates.contains(&candidate) {
                    candidates.push(candidate);
                }
            }
        }
    }
    candidates.push(Runtime::System(runtime));
    candidates
}

// Repacking an external Unix archive into an rlib can lose its LTO
// symbol index. On Linux, rustc also moves static libraries ahead of
// dynamic ones in downstream binaries. Ask for the exact archive filename
// in the same group as libc so both the probe and final link use the order
// libc, Core, Asm, C++ runtime. The linker still reads the static .a file.
fn archive_lib(os: &str, name: &str) -> String {
    match os {
        "windows" => format!("static={name}"),
        "linux" => format!("dylib:+verbatim=lib{name}.a"),
        _ => format!("static:-bundle={name}"),
    }
}

impl Runtime<'_> {
    fn add(&self, link: &mut Libraries, os: &str, dir: &Path) -> std::io::Result<()> {
        match self {
            Self::Omit => (),
            Self::System(name) => {
                let archive = name
                    .strip_prefix("static=")
                    .or_else(|| name.strip_prefix("static:-bundle="));
                match archive {
                    Some(lib) if os == "linux" => link.libs.push(archive_lib(os, lib)),
                    _ => link.libs.push((*name).to_owned()),
                }
            }
            Self::Local(path) => {
                // Pin the runtime without adding the whole SDK to -L.
                let ext = path.extension().unwrap().to_str().unwrap();
                let alias = format!("PerfectHashRustCxx_{ext}");
                stage(os, dir, path, &alias, true)?;
                link.libs.push(if ext == "a" {
                    archive_lib(os, &alias)
                } else {
                    format!("dylib={alias}")
                });
            }
        }
        Ok(())
    }
}

fn static_libs(os: &str) -> Vec<String> {
    let mut libs = Vec::new();
    let system: &[&str] = match os {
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
    libs.extend(system.iter().map(|&name| name.to_owned()));
    libs
}

fn link(os: &str, arch: &str, dirs: &[PathBuf], external: bool, capabilities: &[(&str, bool)]) {
    let windows = os == "windows";
    // Only external Unix archives may use the upstream C++ pool.
    let runtime = if external && !windows {
        println!("cargo:rerun-if-env-changed=CXXSTDLIB");
        let default = if os == "macos" { "c++" } else { "stdc++" };
        let name = env::var("CXXSTDLIB").unwrap_or_else(|_| default.to_owned());
        (!name.is_empty()).then_some(name)
    } else {
        None
    };
    let system = static_libs(os);
    if !external {
        let mut libs = vec!["static=PerfectHashRustBundledCore".to_owned()];
        if windows && arch == "x86_64" {
            libs.push("static=PerfectHashRustBundledAsm".into());
        }
        libs.extend(system);
        Libraries {
            dirs: dirs.to_vec(),
            libs,
        }
        .emit();
        return;
    }
    let force_static = if windows {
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
    let (shared, archive, asm) = match os {
        "windows" => (
            "PerfectHashOnlineCore.lib",
            "PerfectHashOnlineCore.lib",
            "PerfectHashAsm.lib",
        ),
        "macos" => (
            "libPerfectHashOnlineCore.dylib",
            "libPerfectHashOnlineCore.a",
            "libPerfectHashAsm.a",
        ),
        _ => (
            "libPerfectHashOnlineCore.so",
            "libPerfectHashOnlineCore.a",
            "libPerfectHashAsm.a",
        ),
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let stage_dir = out.join("sdk");
    let dependencies = (os == "linux").then(|| out.join("sdk-inputs.d"));
    std::fs::create_dir_all(&stage_dir).expect("Cannot create SDK directory");
    // Cargo fingerprints the effective target flags even with --target.
    // Watch caller-supplied overrides, including a changed linker path.
    let target = env::var("TARGET").unwrap().to_uppercase().replace('-', "_");
    println!("cargo:rerun-if-env-changed=RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=CARGO_BUILD_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_{target}_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_{target}_LINKER");
    watch(Path::new("tests/link.rs"));
    watch(Path::new("tests/linker.rs"));
    watch(Path::new("src/lib.rs"));
    let mut candidates = Vec::new();
    for dir in dirs.iter().filter(|p| p.is_dir()) {
        let root = sdk_root(dir);
        watch_sdk(root);
        let paths = sdk_dirs(dir, false);
        for subdir in paths {
            if !windows && subdir.join(shared).is_file() {
                candidates.push((true, subdir.clone(), root));
            }
            if subdir.join(archive).is_file() {
                let import = if windows {
                    // A malformed library can be repaired in place even in
                    // a shared prefix where directory watches are disabled.
                    let path = subdir.join(archive);
                    watch(&path);
                    let Some(import) = windows_import(&path) else {
                        continue;
                    };
                    if force_static == Some(import) {
                        continue;
                    }
                    import
                } else {
                    false
                };
                candidates.push((import, subdir, root));
            }
        }
    }
    // A partial static installation can coexist with a complete shared SDK.
    if !windows {
        candidates.sort_by_key(|(import, _, _)| !import);
    }
    let mut failures = String::new();
    for (import, dir, root) in candidates {
        let (filename, name) = if import {
            (shared, "PerfectHashRustShared")
        } else {
            (archive, "PerfectHashRustStatic")
        };
        let core = dir.join(filename);
        let mut companions = Vec::new();
        if import || !windows || arch != "x86_64" {
            companions.push(None);
        }
        if !import && arch == "x86_64" {
            companions.extend(asm_dirs(&dir, asm, root).into_iter().map(Some));
        }
        if companions.is_empty() {
            failures.push_str(&format!("{} requires PerfectHashAsm.lib\n", core.display()));
            continue;
        }
        if let Err(error) = stage(os, &stage_dir, &core, name, false) {
            failures.push_str(&format!("{}: {error}\n", core.display()));
            continue;
        }
        for companion in companions {
            let mut link = Libraries {
                dirs: vec![stage_dir.clone()],
                libs: Vec::new(),
            };
            if import {
                link.libs.push(format!("dylib={name}"));
            } else {
                // Resolve memset ahead of any NASM replacement, including
                // SDKs with assembly merged into Core.
                if os == "linux" && arch == "x86_64" {
                    link.libs.push("c".to_owned());
                }
                link.libs.push(archive_lib(os, name));
            }
            if let Some(asm_dir) = &companion {
                let path = asm_dir.join(asm);
                if let Err(error) = stage(os, &stage_dir, &path, "PerfectHashRustAsm", false) {
                    failures.push_str(&format!("{}: {error}\n", path.display()));
                    continue;
                }
                link.libs.push(archive_lib(os, "PerfectHashRustAsm"));
            }
            // A failed standalone or wrong-architecture Core says
            // nothing about the runtime of another archive pair.
            let mut retry_runtime = false;
            let requested = runtime.as_deref().filter(|_| !import);
            for runtime in runtimes(os, root, &dir, companion.as_deref(), requested) {
                let mut probe = link.clone();
                if let Err(error) = runtime.add(&mut probe, os, &stage_dir) {
                    failures.push_str(&format!(
                        "{} (assembly {companion:?}, runtime {runtime:?}): {error}\n",
                        core.display()
                    ));
                    continue;
                }
                if !import {
                    probe.libs.extend_from_slice(&system);
                }
                let result = probe.check(&out, dependencies.as_deref(), capabilities);
                if let Some(path) = &dependencies {
                    track_probe(&out, (&core, &companion), &runtime, path, result.is_ok());
                    if let Runtime::Local(file) = &runtime {
                        retry_runtime |= result.is_err() && runtime_script(file);
                    }
                }
                match result {
                    Ok(()) => {
                        if retry_runtime {
                            // A missing path makes Cargo retry discovery until
                            // the preferred runtime works or is removed.
                            watch(&out.join("retry-runtime-discovery"));
                        }
                        if !import {
                            check_math_exports(&core);
                        }
                        probe.emit();
                        return;
                    }
                    Err(error) => failures.push_str(&format!(
                        "{} (assembly {companion:?}, runtime {runtime:?}): {error}\n",
                        core.display()
                    )),
                }
            }
        }
    }
    if !failures.is_empty() {
        panic!("Cannot link the {arch} PerfectHash SDK:\n{failures}");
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

fn emit_capabilities(header: Option<&str>, external: bool) -> Vec<(&'static str, bool)> {
    println!("cargo:rustc-check-cfg=cfg(perfecthash_bundled)");
    if !external {
        println!("cargo:rustc-cfg=perfecthash_bundled");
    }
    // Optional APIs have appeared without changes to the hash ABI. Use
    // the same header decisions for the sys crate, link probe and safe API.
    let declarations = header.unwrap_or_default();
    let capabilities = vec![
        (
            "perfecthash_output32_batch",
            declarations.contains("PhOnlineJitGetOutput32BatchForKeys32(")
                && declarations.contains("PhOnlineJitGetOutput32BatchForKeys64("),
        ),
        (
            "perfecthash_index128",
            declarations.contains("PhOnlineJitIndex128("),
        ),
        (
            "perfecthash_index128_batch",
            declarations.contains("PhOnlineJitIndex128Batch("),
        ),
        (
            "perfecthash_pilot_import",
            declarations.contains("PhOnlineJitImportCompactPilot("),
        ),
        (
            "perfecthash_cpu_affinity",
            declarations.contains("PhOnlineJitGetTableRecommendedCpuAffinity("),
        ),
        (
            "perfecthash_pilot_projection",
            !external
                || (declarations.contains("uint32_t PilotTryLow64:1;")
                    && declarations.contains("uint32_t PilotTryFold:1;")
                    && declarations.contains("PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER")),
        ),
        (
            "perfecthash_pilot_aes",
            declarations.contains("uint32_t PilotAes:1;"),
        ),
        (
            "perfecthash_cache_skew",
            declarations.contains("uint32_t CacheSkew:1;")
                && declarations.contains("uint32_t DisableCacheSkew:1;"),
        ),
        (
            "perfecthash_large_pages",
            declarations.contains("uint32_t LargePages:1;")
                && declarations.contains("uint32_t DisableLargePages:1;"),
        ),
        (
            "perfecthash_fast_range_options",
            declarations.contains("PhOnlineJitSetFastRangeOptions("),
        ),
        (
            "perfecthash_streaming",
            declarations.contains("PhOnlineJitIndex32BatchStreaming("),
        ),
    ];
    for &(name, enabled) in &capabilities {
        println!("cargo:rustc-check-cfg=cfg({name})");
        if header.is_none() || enabled {
            println!("cargo:rustc-cfg={name}");
            println!("cargo::metadata={name}=1");
        }
    }
    capabilities
}

fn main() {
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var_os("DOCS_RS").is_some() {
        // Document every binding, including those gated by SDK header probes.
        emit_capabilities(None, false);
        return;
    }
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target = env::var("TARGET").unwrap();
    assert!(
        matches!(
            (os.as_str(), arch.as_str()),
            ("linux" | "macos", "x86_64" | "aarch64")
        ) || matches!(
            target.as_str(),
            "x86_64-pc-windows-msvc" | "aarch64-pc-windows-msvc"
        ),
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
    if external && os != "windows" {
        println!("cargo:warning=Unix CHM requires an SDK with failure-safe pool initialization. Older C++ pools can abort under thread limits. Use the bundled build if unsure.");
    }
    let (include, dirs) = sdk.unwrap_or_else(|| bundled(&os));
    let header = include.join(HEADER);
    watch(&header);
    let declarations = std::fs::read_to_string(&header)
        .unwrap_or_else(|error| panic!("Cannot read {}: {error}", header.display()));
    let abi = declarations.lines().find_map(|line| {
        let mut words = line.split_whitespace();
        if words.next()? == "#define" && words.next()? == "PH_ONLINE_JIT_HASH_ABI_VERSION" {
            words.next()
        } else {
            None
        }
    });
    assert_eq!(abi, Some("4u"), "PerfectHash SDK requires OnlineJit ABI 4");
    assert!(
        declarations.contains("PhOnlineJitLookupExact32")
            && declarations.contains("PhOnlineJitLookupExact64")
            && declarations.contains("uint32_t DeepPrefetchBatch:1;"),
        "PerfectHash SDK lacks D32 or exact lookup support"
    );
    let capabilities = emit_capabilities(Some(&declarations), external);
    println!(
        "cargo:rustc-env=PERFECTHASH_HEADER_DIR={}",
        include.display()
    );
    println!("cargo:rustc-env=PERFECTHASH_TARGET={target}");
    link(&os, &arch, &dirs, external, &capabilities);
}
