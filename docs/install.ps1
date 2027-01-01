# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
#
# Install the native PerfectHash tools and SDK on Windows with inbox curl.exe.
# Keep variables and helper functions local when run via Invoke-Expression.
& {
    param(
        [string]$Version = $env:PERFECTHASH_VERSION,
        [string]$Prefix = $env:PERFECTHASH_INSTALL_DIR,
        [string]$Arch = $env:PERFECTHASH_ARCH,
        [switch]$DryRun,
        [switch]$Uninstall
    )

    $ErrorActionPreference = 'Stop'
    if ($env:OS -ne 'Windows_NT') { throw 'Use install.sh on Linux or macOS.' }
    if (!$arch) { $arch = $env:PROCESSOR_ARCHITEW6432 }
    if (!$arch) { $arch = $env:PROCESSOR_ARCHITECTURE }
    switch ($arch) {
        { $_ -in 'AMD64', 'x86_64' } { $arch = 'x86_64' }
        { $_ -in 'ARM64', 'arm64' } { $arch = 'arm64' }
        default { throw 'Expected x86_64 or arm64.' }
    }

    $root = Join-Path $env:LOCALAPPDATA 'PerfectHash'
    if (!$Prefix) { $Prefix = $root }
    $bin = $env:PERFECTHASH_BIN_DIR
    if (!$bin) { $bin = Join-Path $root 'bin' }
    $Prefix = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Prefix)
    $bin = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($bin)
    # A custom launcher directory needs the absolute prefix in an ASCII .cmd.
    if ($bin -ne (Join-Path $Prefix 'bin') -and $Prefix -match '[^\x00-\x7f]') {
        throw 'For a non-ASCII install path, set PERFECTHASH_BIN_DIR to the bin directory under the prefix.'
    }
    $base = $env:PERFECTHASH_BASE_URL
    if (!$base) { $base = 'https://github.com/tpn/perfecthash/releases' }
    $base = $base.TrimEnd('/')
    $tools = 'PerfectHashCreate', 'PerfectHashBulkCreate', 'PerfectHashLut6', 'PerfectHashR11'

    function Invoke-ReleaseDownload {
        curl.exe --disable --proto '=https' --proto-redir '=https' -fsS @args
        if ($LASTEXITCODE) {
            if ($arch -eq 'arm64') {
                throw "Download failed (curl exit $LASTEXITCODE). If this release has no windows-arm64 archive at $base, set PERFECTHASH_ARCH=x86_64 (or pass -Arch x86_64) to install the x64 SDK under Windows ARM64 emulation."
            }
            throw "Download failed (curl exit $LASTEXITCODE). Check $base for published assets."
        }
    }

    # Use command files so that launching the actual EXE loads the DLLs
    # beside it, without requiring administrator or symlink privileges.
    function Get-LauncherText($Tool, $Number) {
        $folder = $Prefix.Replace('%', '%%')
        if ($bin -eq (Join-Path $Prefix 'bin')) { $folder = '%~dp0..' }
        return "@rem PerfectHash $Number`r`n@`"$folder\$Number\bin\$Tool.exe`" %*"
    }

    function Get-LauncherVersion($Tool) {
        $file = Join-Path $bin "$Tool.cmd"
        if (Test-Path -LiteralPath $file -PathType Leaf) {
            $text = Get-Content -LiteralPath $file -Raw
            if ($text -match '^@rem PerfectHash ([0-9.rc]+)\r\n' -and
                $text -eq (Get-LauncherText $Tool $Matches[1])) {
                return $Matches[1]
            }
        }
    }

    if (!$Version) {
        if ($Uninstall) {
            $Version = Get-LauncherVersion 'PerfectHashCreate'
            if (!$Version) { throw 'Specify -Version to uninstall.' }
        } else {
            $tag = Invoke-ReleaseDownload -o NUL -w '%{redirect_url}' "$base/latest"
            if ($tag -cnotmatch '/tag/v([0-9]+\.[0-9]+\.[0-9]+)$') {
                throw 'No stable release redirect.'
            }
            $Version = $Matches[1]
        }
    }
    $Version = $Version -creplace '^v', ''
    if ($Version -cnotmatch '^(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){1,3}(rc(0|[1-9][0-9]*))?\z') {
        throw "Invalid version '$Version'."
    }
    $target = Join-Path $Prefix $Version
    $marker = Join-Path $target '.perfecthash-install'
    $name = "perfecthash-$Version-full-windows-$arch"
    $url = "$base/download/v$Version/$name.zip"

    $managed = Test-Path -LiteralPath $marker -PathType Leaf
    if ($managed) {
        $installed = [IO.File]::ReadAllText($marker)
        if ($installed -cne "windows-$arch") {
            throw "Platform mismatch at $target (installed $installed, requested windows-$arch). Use the original -Arch to uninstall or -Prefix for a separate SDK."
        }
    } elseif ($Uninstall) {
        throw "No managed install at $target."
    }

    # Removing a managed SDK also removes any commands or SDKs beneath it.
    function Assert-OutsideSdk($Path) {
        $dir = [IO.DirectoryInfo]::new($Path)
        while ($null -ne $dir) {
            # A junction can hide an SDK above the physical command directory.
            if ($dir.Exists -and $dir.LinkType -in 'Junction', 'SymbolicLink') {
                throw "Choose a separate directory without links. Check $($dir.FullName) and move personal files out of the SDK before uninstalling."
            }
            if ([IO.File]::Exists($dir.FullName)) {
                throw "Not a directory: $($dir.FullName)."
            }
            if ([IO.File]::Exists([IO.Path]::Combine($dir.FullName, '.perfecthash-install'))) {
                throw "Choose a separate directory outside $($dir.FullName). Move personal files out before uninstalling."
            }
            $dir = $dir.Parent
        }
    }
    Assert-OutsideSdk $bin

    if ($Uninstall) {
        # Older installations may already contain another managed version.
        $nested = Get-ChildItem -LiteralPath $target -Force -Recurse -Filter '.perfecthash-install' |
            Where-Object { $_.FullName -ne $marker } | Select-Object -First 1
        if ($nested) { throw "Remove the nested SDK first: $($nested.FullName)." }
        Write-Host "Uninstall $target and its launchers in $bin"
        if ($DryRun) { return }
        foreach ($tool in $tools) {
            if ((Get-LauncherVersion $tool) -eq $Version) {
                Remove-Item -LiteralPath (Join-Path $bin "$tool.cmd")
            }
        }
        Remove-Item -LiteralPath $target -Recurse -Force
        return
    }

    Assert-OutsideSdk $Prefix
    $separator = [IO.Path]::DirectorySeparatorChar
    if ("$bin$separator".StartsWith("$target$separator", [StringComparison]::OrdinalIgnoreCase)) {
        throw "Choose a separate directory for launchers outside $target."
    }
    foreach ($tool in $tools) {
        $file = Join-Path $bin "$tool.cmd"
        if ("$Prefix$separator".StartsWith("$file$separator", [StringComparison]::OrdinalIgnoreCase)) {
            throw "Choose a separate directory for the SDK outside $file."
        }
        if (!$DryRun -and (Test-Path -LiteralPath $file) -and !(Get-LauncherVersion $tool)) {
            throw "Refusing to replace $file."
        }
    }
    Write-Host "Install $url`nSDK: $target`nCommands: $bin"
    if ($DryRun) { return }

    if ($managed) {
        if (!(Test-Path -LiteralPath (Join-Path $target 'bin\PerfectHashCreate.exe') -PathType Leaf)) {
            throw "Incomplete install at $target. Uninstall this version first."
        }
    } else {
        if (Test-Path -LiteralPath $target) { throw "Refusing to replace $target." }
        $stage = Join-Path $Prefix ([IO.Path]::GetRandomFileName())
        [void][IO.Directory]::CreateDirectory($stage)
        try {
            $zip = Join-Path $stage 'archive.zip'
            Invoke-ReleaseDownload -L -o $zip $url
            Invoke-ReleaseDownload -L -o "$zip.sha256" "$url.sha256"
            $checksum = Get-Content -LiteralPath "$zip.sha256" -Raw
            $digest = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
            if ($checksum -notmatch '^([0-9a-f]{64})(\s|$)' -or $Matches[1] -ne $digest) {
                throw "SHA-256 mismatch for $url."
            }

            Expand-Archive -LiteralPath $zip -DestinationPath $stage
            $folders = @(Get-ChildItem -LiteralPath $stage -Directory)
            if ($folders.Count -ne 1 -or
                $folders[0].Name -notin $name, "perfecthash-$Version-windows-$arch" -or
                !(Test-Path -LiteralPath (Join-Path $folders[0].FullName 'bin\PerfectHashCreate.exe') -PathType Leaf)) {
                throw 'Unexpected archive layout.'
            }
            [IO.File]::WriteAllText((Join-Path $folders[0].FullName '.perfecthash-install'), "windows-$arch")
            [IO.Directory]::Move($folders[0].FullName, $target)
        } finally {
            Remove-Item -LiteralPath $stage -Recurse -Force
        }
    }

    [void][IO.Directory]::CreateDirectory($bin)
    foreach ($tool in $tools) {
        $file = Join-Path $bin "$tool.cmd"
        if (Test-Path -LiteralPath (Join-Path $target "bin\$tool.exe") -PathType Leaf) {
            Set-Content -LiteralPath $file -Value (Get-LauncherText $tool $Version) -Encoding Ascii -NoNewline
        } elseif (Test-Path -LiteralPath $file) {
            Remove-Item -LiteralPath $file
        }
    }
    $pyPkg = if ($Version -like '*rc*') { "tpn-perfecthash==$Version" } else { 'tpn-perfecthash' }
    Write-Host "Add $bin to PATH. For the Python ph CLI and Scope Studio, run uv tool install `"$pyPkg`""
} @args
