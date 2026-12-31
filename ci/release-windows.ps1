# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

Param(
    [string]$ReleaseVersion = "",
    [string]$BuildProfile = $env:PERFECTHASH_BUILD_PROFILE,
    [string]$Configuration = $env:CONFIG,
    [string]$Generator = $env:CMAKE_GENERATOR,
    [string]$BuildDir = $env:BUILD_DIR,
    [string]$InstallDir = $env:INSTALL_DIR,
    [string]$StageDir = $env:STAGE_DIR,
    [string]$DistDir = $env:DIST_DIR,
    [string]$CudaArchitectures = $env:CMAKE_CUDA_ARCHITECTURES,
    [switch]$UseCuda,
    [switch]$SkipTests,
    [switch]$SmokeTest,
    [switch]$SkipInstall,
    [switch]$SkipPackage,
    [switch]$Clean,
    [switch]$DryRun,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Host @"
Usage: pwsh -File ci/release-windows.ps1 [options]

Options:
  -ReleaseVersion <ver>  Release version (defaults to env/git tag)
  -BuildProfile <name>   Build profile (default: full)
  -Configuration <cfg>   Build config (default: Release)
  -Generator <gen>       CMake generator (default: Ninja Multi-Config)
  -BuildDir <dir>        Build directory
  -InstallDir <dir>      Install directory
  -StageDir <dir>        Staging directory for the package folder
  -DistDir <dir>         Artifact output directory
  -CudaArchitectures <a> CUDA architectures list (defaults to CMAKE_CUDA_ARCHITECTURES)
  -UseCuda               Enable PERFECTHASH_USE_CUDA=ON (or set USE_CUDA/PERFECTHASH_USE_CUDA)
  -SkipTests             Skip ctest
  -SmokeTest             Run PerfectHashCreate from the full-profile ZIP
  -SkipInstall           Skip cmake --install
  -SkipPackage           Skip packaging
  -Clean                 Clean the default build, install and distribution dirs
  -DryRun                Print commands without executing them
"@
    exit 0
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = Resolve-Path (Join-Path $scriptDir "..")

function Invoke-Run {
    param([string[]]$Command)
    if ($DryRun) {
        Write-Host ("+ " + ($Command -join " "))
        return
    }
    & $Command[0] $Command[1..($Command.Length - 1)]
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: $($Command -join ' ')"
    }
}

function Get-DefaultGenerator {
    $help = & cmake --help 2>$null
    if ($help -match "Ninja Multi-Config") {
        return "Ninja Multi-Config"
    }
    if ($help -match "  Ninja") {
        return "Ninja"
    }
    return "Visual Studio 17 2022"
}

function Get-ReleaseVersion {
    param([string]$RootDir)
    if ($env:RELEASE_VERSION) { return $env:RELEASE_VERSION }
    if (Get-Command git -ErrorAction SilentlyContinue) {
        $exactTag = & git -C $RootDir describe --tags --exact-match --match "v[0-9]*" 2>$null
        if ($LASTEXITCODE -eq 0 -and $exactTag) {
            return $exactTag
        }

        $latestTag = & git -C $RootDir describe --tags --abbrev=0 --match "v[0-9]*" 2>$null
        if ($LASTEXITCODE -eq 0 -and $latestTag) {
            return $latestTag
        }
    }

    $fallback = Select-String -Path (Join-Path $RootDir "CMakeLists.txt") `
        -Pattern '^set\(PERFECTHASH_FALLBACK_VERSION "([^"]+)"' |
        Select-Object -First 1
    if ($fallback) {
        return $fallback.Matches[0].Groups[1].Value
    }
    throw "Unable to determine release version (set RELEASE_VERSION)."
}

function Get-PlatformLabel {
    $arch = $env:PROCESSOR_ARCHITECTURE
    switch -Regex ($arch) {
        "AMD64" { $arch = "x86_64" }
        "ARM64" { $arch = "arm64" }
        default { $arch = $arch.ToLower() }
    }
    return "windows-$arch"
}

function Write-Sha256 {
    param([string]$File)
    if ($DryRun) {
        Write-Host "dry-run: would write checksum for $File"
        return
    }
    $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $File
    "$($hash.Hash.ToLower())  $([IO.Path]::GetFileName($File))" |
        Out-File -LiteralPath ("$File.sha256") -Encoding ASCII
}

if (-not $Configuration) { $Configuration = "Release" }
if (-not $Generator) { $Generator = Get-DefaultGenerator }
if (-not $BuildProfile) { $BuildProfile = "full" }
$BuildProfile = $BuildProfile.Trim().ToLowerInvariant()
switch ($BuildProfile) {
    "full" {}
    "online-rawdog-jit" {}
    "online-rawdog-and-llvm-jit" {}
    "online-llvm-jit" {}
    default { throw "Unsupported build profile: $BuildProfile" }
}

$version = if ($PSBoundParameters.ContainsKey("ReleaseVersion")) {
    $ReleaseVersion
} else {
    Get-ReleaseVersion -RootDir $rootDir
}
if ($version -cnotmatch '^v?(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){1,3}(rc(0|[1-9][0-9]*))?\z') {
    throw "Invalid release version: $version"
}
$version = $version.TrimStart("v")
$platform = Get-PlatformLabel
$baseDir = Join-Path $rootDir "out/release/$version/$BuildProfile/$platform"
$packageName = "perfecthash-$version-$BuildProfile-$platform"

if (-not $BuildDir) { $BuildDir = Join-Path $baseDir "build" }
if (-not $InstallDir) { $InstallDir = Join-Path $baseDir "install" }
if (-not $DistDir) { $DistDir = Join-Path $baseDir "dist" }
if (-not $StageDir) {
    if ($PSBoundParameters.ContainsKey("StageDir")) { throw "Empty staging directory" }
    $StageDir = Join-Path $baseDir "stage"
}
$defaults = @()
if ($Clean) {
    if ($BuildDir -eq (Join-Path $baseDir "build")) { $defaults += $BuildDir }
    if (-not $SkipInstall -and $InstallDir -eq (Join-Path $baseDir "install")) { $defaults += $InstallDir }
    if (-not $SkipPackage -and $DistDir -eq (Join-Path $baseDir "dist")) { $defaults += $DistDir }
}
# Decode the validated path with the same encoding Python uses for its pipe.
$oldEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $StageDir = & python -E -X utf8 (Join-Path $scriptDir "release-stage.py") `
        $StageDir $packageName $BuildDir $InstallDir $DistDir @defaults
    if ($LASTEXITCODE -ne 0 -or -not $StageDir) { throw "Invalid release directories" }
} finally {
    [Console]::OutputEncoding = $oldEncoding
}

foreach ($dir in $defaults) {
    if ($DryRun) {
        Write-Host "+ Remove-Item -Recurse -Force -LiteralPath $dir"
    } elseif (Test-Path -LiteralPath $dir) {
        Remove-Item -Recurse -Force -LiteralPath $dir
    }
}

Write-Host "release version: $version"
Write-Host "build profile: $BuildProfile"
Write-Host "platform: $platform"
Write-Host "build dir: $BuildDir"
Write-Host "install dir: $InstallDir"
Write-Host "dist dir: $DistDir"

$enableCuda = $UseCuda.IsPresent -or `
    ($env:USE_CUDA -match '^(1|ON|TRUE|YES)$') -or `
    ($env:PERFECTHASH_USE_CUDA -match '^(1|ON|TRUE|YES)$')
$cudaOption = if ($enableCuda) { "ON" } else { "OFF" }

$cmakeArgs = @("cmake", "-S", $rootDir, "-B", $BuildDir,
    "-G", $Generator,
    "-DCMAKE_INSTALL_PREFIX=$InstallDir",
    "-DCMAKE_BUILD_TYPE=$Configuration",
    "-DPERFECTHASH_VERSION_OVERRIDE=$version",
    "-DPERFECTHASH_BUILD_PROFILE=$BuildProfile",
    "-DPERFECTHASH_USE_CUDA=$cudaOption",
    "-DPERFECTHASH_ENABLE_TESTS=ON",
    "-DBUILD_TESTING=ON")
if ($env:CMAKE_CUDA_COMPILER) {
    $cmakeArgs += "-DCMAKE_CUDA_COMPILER=$($env:CMAKE_CUDA_COMPILER)"
}
if ($env:CUDAToolkit_ROOT) {
    $cmakeArgs += "-DCUDAToolkit_ROOT=$($env:CUDAToolkit_ROOT)"
}
if ($CudaArchitectures) {
    $cmakeArgs += "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures"
}
Invoke-Run $cmakeArgs

Invoke-Run @("cmake", "--build", $BuildDir, "--config", $Configuration, "--parallel")

if (-not $SkipTests) {
    $keys = Join-Path $rootDir "keys\HologramWorld-31016.keys"
    if (-not (Test-Path $keys)) {
        throw "missing keys\HologramWorld-31016.keys for tests"
    }
    $hasCudaDevice = $false
    if ($enableCuda -and -not $DryRun) {
        try {
            & python -E -c "import ctypes, sys;
try:
    d = ctypes.WinDLL('nvcuda.dll')
    c = ctypes.c_int(0)
    ok = d.cuInit(0) == 0 and d.cuDeviceGetCount(ctypes.byref(c)) == 0 and c.value > 0
except OSError:
    ok = False
sys.exit(0 if ok else 1)" 2>$null
            $hasCudaDevice = ($LASTEXITCODE -eq 0)
        } catch {
            $hasCudaDevice = $false
        }
    }
    if ($enableCuda -and -not $DryRun -and -not $hasCudaDevice) {
        Write-Host "no visible CUDA GPU/driver; running non-GPU CTests plus driver-less CUDA plugin/CMake checks"
        Invoke-Run @("ctest", "--test-dir", $BuildDir, "--output-on-failure", "--no-tests=error", "-C", $Configuration, "-LE", "cuda", "--timeout", "300")
        Invoke-Run @("ctest", "--test-dir", $BuildDir, "--output-on-failure", "--no-tests=error", "-C", $Configuration, "-R", "^perfecthash[.]cuda[.](pilot_loader|best-graph-ownership|link64[.]context|cmake[.])", "--timeout", "600")
    } else {
        Invoke-Run @("ctest", "--test-dir", $BuildDir, "--output-on-failure", "--no-tests=error", "-C", $Configuration, "--timeout", "300")
    }
}

if (-not $SkipInstall) {
    Invoke-Run @("cmake", "--install", $BuildDir, "--config", $Configuration)
    if ($enableCuda -and -not $DryRun) {
        $cudaDll = Join-Path $InstallDir "bin\PerfectHashCuda.dll"
        if (-not (Test-Path -LiteralPath $cudaDll)) {
            throw "expected $cudaDll when PERFECTHASH_USE_CUDA=ON"
        }
    }
}

if (-not $SkipPackage) {
    if (Test-Path -LiteralPath $StageDir) {
        if (-not $DryRun) {
            Remove-Item -Recurse -Force -LiteralPath $StageDir
        } else {
            Write-Host "+ Remove-Item -Recurse -Force -LiteralPath $StageDir"
        }
    }
    if (-not $DryRun) {
        New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
    } else {
        Write-Host "+ New-Item -ItemType Directory -Force -Path $StageDir"
    }

    if (-not $DryRun) {
        foreach ($item in Get-ChildItem -LiteralPath $InstallDir -Force) {
            Copy-Item -Recurse -Force -LiteralPath $item.FullName -Destination $StageDir
        }
        foreach ($doc in @("README.md", "LICENSE", "THIRD-PARTY-NOTICES.md")) {
            $src = Join-Path $rootDir $doc
            if (Test-Path $src) {
                Copy-Item -Force $src $StageDir
            }
        }
        New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
    } else {
        Write-Host "+ Copy contents of $InstallDir -> $StageDir"
        Write-Host "+ Copy-Item -Force README.md LICENSE THIRD-PARTY-NOTICES.md -> $StageDir"
        Write-Host "+ New-Item -ItemType Directory -Force -Path $DistDir"
    }

    $zipPath = Join-Path $DistDir "$packageName.zip"
    if (-not $DryRun) {
        if (Test-Path -LiteralPath $zipPath) { Remove-Item -Force -LiteralPath $zipPath }
        Compress-Archive -LiteralPath $StageDir -DestinationPath $zipPath
        if (-not (Test-Path -LiteralPath $zipPath)) {
            throw "expected package archive not found: $zipPath"
        }
        Write-Sha256 -File $zipPath
    } else {
        Write-Host "+ Compress-Archive -LiteralPath $StageDir -DestinationPath $zipPath"
        Write-Host "dry-run: would write checksum for $zipPath"
    }

    if ($SmokeTest -and $BuildProfile -eq "full") {
        $smoke = Join-Path ([IO.Path]::GetTempPath()) ("ph-smoke-" + [IO.Path]::GetRandomFileName())
        if (-not $DryRun) {
            New-Item -ItemType Directory -Path $smoke | Out-Null
        }
        try {
            if (-not $DryRun) {
                Expand-Archive -LiteralPath $zipPath -DestinationPath $smoke
            }
            # Exercise the same solve as perfecthash.fast.cli.create.
            Invoke-Run @("cmake",
                "-DTEST_EXE=$smoke/$packageName/bin/PerfectHashCreate.exe",
                "-DTEST_KEYS=$rootDir/keys/HologramWorld-31016.keys",
                "-DTEST_OUTPUT=$smoke/output",
                "-DTEST_ARGS=Chm01|Mulshrolate4RX|And|1",
                "-DTEST_FLAGS=--NoFileIo|--DisableCsvOutputFile|--MaxSolveTimeInSeconds=10",
                "-P", "$rootDir/tests/run_cli_test.cmake")
        } finally {
            if (-not $DryRun) {
                Remove-Item -Recurse -Force -LiteralPath $smoke
            }
        }
    }
}
