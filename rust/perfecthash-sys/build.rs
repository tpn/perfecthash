// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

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
    !shared(tree) && tree.canonicalize().is_ok_and(|path| !shared(&path))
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
    fn check(&self, out: &Path, deps: Option<&Path>) -> Result<(), String> {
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
            self.check(out, None)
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
        watch_link_inputs(&archives, out, true);
        watch_link_inputs(&last, out, true);
    }
    watch_link_inputs(deps, out, false);
}

fn watch_link_inputs(deps: &Path, out: &Path, previous: bool) {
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
        // Keep previously linked inputs visible across removal and repair.
        // Cargo will reprobe a missing input instead of recursively scanning
        // an arbitrary parent such as a system or package manager prefix.
        if path.starts_with(out) || (!previous && !path.is_file()) || !seen.insert(path.to_owned())
        {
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

// Pin the SDK's simple INPUT(-lname) and GROUP(-lname) forwarders.
// Even SEARCH_DIR at the start of a linker script follows every -L,
// including search paths added by downstream consumers after the probe.
// Leave general-purpose linker programs to the platform linker.
fn forwarder(path: &Path, archive: bool) -> Option<(bool, Vec<String>)> {
    if path.metadata().ok()?.len() > 4096 {
        return None;
    }
    let script = std::fs::read_to_string(path).ok()?;
    let (command, args) = script
        .trim_end_matches(|c: char| c.is_whitespace() || c == ';')
        .split_once('(')?;
    if !matches!(command.trim(), "INPUT" | "GROUP") {
        return None;
    }
    let arg = args.strip_suffix(')')?.trim();
    let group = command.trim() == "GROUP";
    // The linker can fail before writing a dependency report, even on
    // the first discovery. Watch a literal file before trying to link.
    let literal = if let Some(quoted) = arg.strip_prefix('"') {
        quoted.strip_suffix('"')?
    } else if !arg.contains(char::is_whitespace) && !arg.contains([',', '(', ')']) {
        arg
    } else {
        return None;
    };
    if literal.starts_with('/')
        && !literal.starts_with("/*")
        && !literal.contains(['"', '\n', '\r', '\\'])
    {
        let file = Path::new(literal);
        // stage() watches files that exist. Never recursively watch a
        // directory named by a malformed script.
        if !file.exists() {
            watch(file);
        }
        return Some((group, vec![literal.to_owned()]));
    }
    let name = literal.strip_prefix("-l")?;
    if name.is_empty()
        || name.contains(['/', '(', ')', ',', '"'])
        || name.contains(char::is_whitespace)
    {
        return None;
    }
    let files = match name.strip_prefix(':') {
        Some(file) => vec![file.to_owned()],
        // rustc passes -Bstatic for the archive aliases.
        None if archive => vec![format!("lib{name}.a")],
        None => vec![format!("lib{name}.so"), format!("lib{name}.a")],
    };
    Some((group, files))
}

// Give the selected files private names so neither another -L path nor a
// system library with the SDK's usual name can satisfy the probe instead.
// Use these same names for the final consumer link.
fn stage(
    os: &str,
    dir: &Path,
    path: &Path,
    name: &str,
    root: &Path,
    system_runtime: bool,
) -> std::io::Result<bool> {
    watch(path);
    let ext = path.extension().unwrap().to_str().unwrap();
    let prefix = if os == "windows" { "" } else { "lib" };
    let alias = dir.join(format!("{prefix}{name}.{ext}"));
    if os == "linux" {
        // A chain can refer back to the directory containing the
        // original library, even when an intermediate script is in lib.
        let local = path.parent().unwrap();
        let mut input = path.to_owned();
        let mut seen = std::collections::HashSet::new();
        let mut command = "INPUT";
        while let Some((group, names)) = forwarder(&input, ext == "a") {
            // Skip the script itself when it forwards to a same-named
            // library at the root. Only the C++ runtime may forward to
            // system names. Never substitute a Core or Asm from -L.
            seen.insert(input.clone());
            let paths = [local, root]
                .into_iter()
                .flat_map(|base| names.iter().map(move |name| base.join(name)));
            let mut matches = paths.clone().filter(|path| path.is_file()).peekable();
            if matches.peek().is_none() {
                if system_runtime {
                    break;
                }
                // No probe will run for this candidate. Retain watches
                // for missing inputs even in a non-recursive SDK tree.
                for missing in paths.filter(|path| !path.exists()) {
                    watch(&missing);
                }
                return Err(std::io::Error::other(format!(
                    "Missing SDK forwarder input {names:?} in {}",
                    input.display()
                )));
            }
            input = matches
                .find(|path| !seen.contains(path))
                .ok_or_else(|| std::io::Error::other("Cyclic SDK library forwarder"))?;
            watch(&input);
            // Preserve a request to rescan archives inside a nested script.
            if group {
                command = "GROUP";
            }
        }
        let archive = is_archive_and_watch_members(&input)?;
        // A GNU linker script preserves relative thin-archive references
        // and the runtime path for a shared library without a SONAME.
        // SEARCH_DIR is a fallback after the driver's platform paths.
        // It permits nested scripts to resolve INPUT(-lname) without an
        // SDK-wide -L that could shadow system libraries.
        let local = quoted_path(local)?;
        let root = quoted_path(root)?;
        let path = quoted_path(&input)?;
        std::fs::write(
            alias,
            format!("SEARCH_DIR(\"{local}\") SEARCH_DIR(\"{root}\") {command}(\"{path}\")\n"),
        )?;
        Ok(archive)
    } else {
        // Import libraries and Mach-O dylibs contain their runtime names.
        // Copy bytes to avoid inheriting read-only SDK permissions.
        std::fs::write(alias, std::fs::read(path)?)?;
        Ok(false)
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

impl Runtime<'_> {
    fn add(&self, link: &mut Libraries, os: &str, dir: &Path, root: &Path) -> std::io::Result<()> {
        match self {
            Self::Omit => (),
            Self::System(name) => link.libs.push((*name).to_owned()),
            Self::Local(path) => {
                // Pin the runtime without adding the whole SDK to -L.
                let ext = path.extension().unwrap().to_str().unwrap();
                let alias = format!("PerfectHashRustCxx_{ext}");
                stage(os, dir, path, &alias, root, true)?;
                let mode = if ext == "a" {
                    "static:-bundle"
                } else {
                    "dylib"
                };
                link.libs.push(format!("{mode}={alias}"));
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

fn link(os: &str, arch: &str, dirs: &[PathBuf], external: bool) {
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
        if windows {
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
                candidates.push((import, subdir, root));
            }
        }
    }
    // A partial static installation can coexist with a complete shared SDK.
    if !windows {
        candidates.sort_by_key(|(import, _, _)| !import);
    }
    // Repacking a GCC slim-LTO archive into an rlib loses the plugin's
    // symbol index. Let the target linker consume external Unix SDKs intact.
    let kind = if windows { "static" } else { "static:-bundle" };
    let mut failures = String::new();
    for (import, dir, root) in candidates {
        let (filename, name, linkage) = if import {
            (shared, "PerfectHashRustShared", "dylib")
        } else {
            (archive, "PerfectHashRustStatic", kind)
        };
        let core = dir.join(filename);
        let mut companions = Vec::new();
        if import || !windows {
            companions.push(None);
        }
        if !import && arch == "x86_64" {
            companions.extend(asm_dirs(&dir, asm, root).into_iter().map(Some));
        }
        if companions.is_empty() {
            failures.push_str(&format!("{} requires PerfectHashAsm.lib\n", core.display()));
            continue;
        }
        // A Linux .so can be a script forwarding to a static archive.
        // Keep the alias's spelling but try the archive's dependencies.
        let resolved_archive = match stage(os, &stage_dir, &core, name, root, false) {
            Ok(archive) => archive,
            Err(error) => {
                failures.push_str(&format!("{}: {error}\n", core.display()));
                continue;
            }
        };
        if import && resolved_archive && arch == "x86_64" {
            companions.extend(asm_dirs(&dir, asm, root).into_iter().map(Some));
        }
        let import = import && !resolved_archive;
        for companion in companions {
            let mut link = Libraries {
                dirs: vec![stage_dir.clone()],
                libs: vec![format!("{linkage}={name}")],
            };
            if let Some(asm_dir) = &companion {
                let path = asm_dir.join(asm);
                if let Err(error) = stage(os, &stage_dir, &path, "PerfectHashRustAsm", root, false)
                {
                    failures.push_str(&format!("{}: {error}\n", path.display()));
                    continue;
                }
                link.libs.push(format!("{kind}=PerfectHashRustAsm"));
            }
            let requested = runtime.as_deref().filter(|_| !import);
            for runtime in runtimes(os, root, &dir, companion.as_deref(), requested) {
                let mut probe = link.clone();
                if let Err(error) = runtime.add(&mut probe, os, &stage_dir, root) {
                    failures.push_str(&format!(
                        "{} (assembly {companion:?}, runtime {runtime:?}): {error}\n",
                        core.display()
                    ));
                    continue;
                }
                if !import {
                    probe.libs.extend_from_slice(&system);
                }
                let result = probe.check(&out, dependencies.as_deref());
                if let Some(path) = &dependencies {
                    track_probe(&out, (&core, &companion), &runtime, path, result.is_ok());
                }
                match result {
                    Ok(()) => {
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
    if external && os != "windows" {
        println!("cargo:warning=Unix CHM requires an SDK with failure-safe pool initialization. Older C++ pools can abort under thread limits. Use the bundled build if unsure.");
    }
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
