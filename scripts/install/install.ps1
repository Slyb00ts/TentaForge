# =============================================================================
# File:        install.ps1
# Description: Installs the TentaForge engine (tenta.exe) from GitHub Releases
#              on Windows, for the user who runs it: no administrator rights,
#              nothing outside the prefix and one entry in the user's PATH.
#
# Usage:
#   irm https://raw.githubusercontent.com/Slyb00ts/TentaForge/main/scripts/install/install.ps1 | iex
#   & ([scriptblock]::Create((irm .../install.ps1))) -Version v0.4.0
#
# Layout:
#   <Prefix>\versions\<version>\tenta.exe   the engine, one directory a version
#   <Prefix>\bin\tenta.cmd                  the launcher on PATH (points at the live version)
# Models are downloaded by the engine into its own cache (`tenta models pull`).
# =============================================================================
[CmdletBinding()]
param(
    [string]$Version = "latest",
    [string]$Prefix = (Join-Path $env:LOCALAPPDATA "Programs\TentaForge"),
    [string]$Archive = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Repo = "Slyb00ts/TentaForge"
$Target = "x86_64-pc-windows-msvc"

function Step($text) { Write-Host "==> $text" -ForegroundColor Blue }
function Done($text) { Write-Host "  ok $text" -ForegroundColor Green }
# A refusal is thrown, never `exit`: under `irm | iex` an exit would close the user's terminal.
function Fail($text) { throw "TentaForge install: $text" }

if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne "X64") {
    Fail "The Windows release is x86-64 only."
}

$Temp = Join-Path ([System.IO.Path]::GetTempPath()) ("tentaforge-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $Temp | Out-Null
try {
    $Zip = Join-Path $Temp "tentaforge.zip"
    if ($Archive) {
        Step "Using a local archive: $Archive"
        if (-not (Test-Path "$Archive.sha256")) { Fail "No $Archive.sha256 beside the archive." }
        Copy-Item $Archive $Zip
        $Expected = ((Get-Content "$Archive.sha256" -TotalCount 1) -split '\s+')[0]
    } else {
        if ($Version -eq "latest") {
            Step "Resolving the newest version"
            $Releases = Invoke-RestMethod "https://api.github.com/repos/$Repo/releases?per_page=10"
            if (-not $Releases -or -not $Releases[0].tag_name) { Fail "Could not resolve a version from the GitHub API." }
            $Version = $Releases[0].tag_name
            Done "Version: $Version"
        }
        $Name = "tentaforge-$Version-$Target.zip"
        $Url = "https://github.com/$Repo/releases/download/$Version/$Name"
        Step "Downloading $Name"
        Invoke-WebRequest $Url -OutFile $Zip -UseBasicParsing
        # Into a file: a response that is not text comes back as bytes, never as its words.
        $Sum = Join-Path $Temp "tentaforge.zip.sha256"
        Invoke-WebRequest "$Url.sha256" -OutFile $Sum -UseBasicParsing
        $Expected = ((Get-Content $Sum -TotalCount 1) -split '\s+')[0]
    }
    if (-not $Expected -or $Expected -notmatch '^[0-9A-Fa-f]{64}$') { Fail "The release's checksum file holds no SHA-256." }
    $Actual = (Get-FileHash $Zip -Algorithm SHA256).Hash
    if ($Actual -ne $Expected.ToUpperInvariant()) { Fail "Checksum mismatch." }
    Done "Checksum OK"

    Step "Unpacking"
    Expand-Archive $Zip -DestinationPath $Temp
    $Inner = Get-ChildItem $Temp -Directory -Filter "tentaforge-*" | Select-Object -First 1
    if (-not $Inner -or -not (Test-Path (Join-Path $Inner.FullName "tenta.exe"))) {
        Fail "The archive has an unexpected structure."
    }
    # The version comes from the binary, so a local archive lands under its true name.
    $Reported = & (Join-Path $Inner.FullName "tenta.exe") --version
    $Installed = ($Reported -split '\s+')[1]
    if (-not $Installed) { Fail "The binary does not report a version." }

    $Versions = Join-Path $Prefix "versions"
    $Bin = Join-Path $Prefix "bin"
    New-Item -ItemType Directory -Force -Path $Versions, $Bin | Out-Null
    $Dest = Join-Path $Versions $Installed
    if (Test-Path $Dest) {
        # A running `tenta` keeps its executable locked. Ask before anything is deleted, so a
        # version in use is left whole, and say so instead of a bare access error.
        $Live = Join-Path $Dest "tenta.exe"
        if (Test-Path $Live) {
            try { [System.IO.File]::Open($Live, 'Open', 'ReadWrite', 'None').Dispose() }
            catch { Fail "Version $Installed is in use (is 'tenta serve' running?). Stop it and run the installer again." }
        }
        try { Remove-Item $Dest -Recurse -Force }
        catch { Fail "Could not replace $Dest`: $($_.Exception.Message)" }
    }
    Move-Item $Inner.FullName $Dest
    # A launcher, not a link: a link to a file needs a privilege an ordinary user lacks.
    $Launcher = "@echo off`r`n`"$Dest\tenta.exe`" %*`r`n"
    [System.IO.File]::WriteAllText((Join-Path $Bin "tenta.cmd"), $Launcher, [System.Text.Encoding]::ASCII)
    @{ version = $Installed; target = $Target; prefix = $Prefix } | ConvertTo-Json |
        Set-Content (Join-Path $Prefix "install-receipt.json") -Encoding UTF8
    Done "Installed $Installed in $Dest"

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $UserPath) { $UserPath = "" }
    if (-not (($UserPath -split ';') -contains $Bin)) {
        [Environment]::SetEnvironmentVariable("Path", (($UserPath.TrimEnd(';') + ";" + $Bin).TrimStart(';')), "User")
        Done "Added $Bin to your PATH (open a new terminal)"
    }

    Write-Host ""
    Write-Host "TentaForge $Installed is installed."
    Write-Host ""
    Write-Host "  tenta models list                       what can be downloaded"
    Write-Host "  tenta models pull <id>                  download a model"
    Write-Host "  tenta --model <id or file> serve        serve it on http://127.0.0.1:8080"
    Write-Host "  tenta --help                            how to start a model"
} finally {
    Remove-Item $Temp -Recurse -Force -ErrorAction SilentlyContinue
}
