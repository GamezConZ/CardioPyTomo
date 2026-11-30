<#
.SYNOPSIS
Builds the Windows packages of CardioPyTomo: the per-user installer, the portable zip and SHA256SUMS (Phase 4).

.DESCRIPTION
1. Windows icon (packaging\make_icons.py) and installation of the current source into the build environment.
2. PyInstaller one-folder build (packaging\pyinstaller\cardiopytomo.spec), licenses and bundle check.
3. Smoke tests of the frozen executable: --self-test and, off-screen, --self-test --gui. It is a windowed
   build (no console), so every run writes its report to a file (--report) and the exit code is read from
   the process started with Start-Process. A run that does not end in -SmokeTimeoutSeconds fails: an unhandled
   error of a windowed build shows a dialog that would otherwise wait for a click forever.
4. Portable zip (7-Zip when available), installer (Inno Setup, installer.iss) and SHA256SUMS.

Use the clean build environment (requirements-build.txt), never the development .venv.

.EXAMPLE
python -m venv .venv-build
.venv-build\Scripts\python.exe -m pip install -r requirements-cpu.txt -r requirements-build.txt
packaging\windows\build_windows.ps1 -Iscc (packaging\windows\get_innosetup.ps1)
#>
[CmdletBinding()]
param(
    [string]$Python = "",
    [string]$DistDir = "",
    [string]$WorkDir = "",
    [string]$Iscc = "",
    [int]$SmokeTimeoutSeconds = 900,
    [switch]$SkipPyInstaller
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $Python) { $Python = Join-Path $Root ".venv-build\Scripts\python.exe" }
if (-not $DistDir) { $DistDir = Join-Path $Root "dist" }
if (-not $WorkDir) { $WorkDir = Join-Path $Root "build" }
if (-not (Test-Path $Python)) { throw "Build interpreter not found: $Python (see requirements-build.txt)" }
New-Item -ItemType Directory -Force -Path $DistDir, $WorkDir | Out-Null
$DistDir = (Resolve-Path $DistDir).Path
$WorkDir = (Resolve-Path $WorkDir).Path

$init = Get-Content -Raw (Join-Path $Root "src\cardiopytomo\__init__.py")
$Version = [regex]::Match($init, '__version__ = "([^"]+)"').Groups[1].Value
if (-not $Version) { throw "__version__ not found in src\cardiopytomo\__init__.py" }
$Bundle = Join-Path $DistDir "CardioPyTomo"
$Exe = Join-Path $Bundle "CardioPyTomo.exe"
$Icon = Join-Path $Root "build\icons\cardiopytomo.ico"  # the spec reads it from here
$Zip = Join-Path $DistDir "CardioPyTomo-$Version-win64-portable.zip"
$Setup = Join-Path $DistDir "CardioPyTomo-$Version-win64-setup.exe"

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "==> $Text"
}

function Invoke-Native {
    # Runs a console program and stops on a non-zero exit code.
    param([string]$FilePath, [string[]]$Arguments)
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$FilePath exited with code $LASTEXITCODE" }
}

function Invoke-Frozen {
    # Runs the windowed executable, prints its report and stops unless it exits with code 0 in time.
    param([string[]]$Arguments, [string]$Report, [hashtable]$Environment = @{})
    Remove-Item -Force -ErrorAction SilentlyContinue $Report
    $saved = @{}
    foreach ($name in $Environment.Keys) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $Environment[$name])
    }
    try {
        $process = Start-Process -FilePath $Exe -ArgumentList ($Arguments + @("--report", "`"$Report`"")) -PassThru
        $null = $process.Handle  # keeps the exit code readable after the process ends
        if (-not $process.WaitForExit($SmokeTimeoutSeconds * 1000)) {
            Stop-Process -Id $process.Id -Force
            throw "CardioPyTomo $($Arguments -join ' ') did not finish in $SmokeTimeoutSeconds s"
        }
    }
    finally {
        foreach ($name in $saved.Keys) { [Environment]::SetEnvironmentVariable($name, $saved[$name]) }
    }
    if (Test-Path $Report) { Get-Content $Report | Write-Host } else { Write-Host "(no report was written)" }
    if ($process.ExitCode -ne 0) {
        throw "CardioPyTomo $($Arguments -join ' ') exited with code $($process.ExitCode)"
    }
}

Write-Step "Windows icon"
Invoke-Native $Python @((Join-Path $Root "packaging\make_icons.py"), "--ico", $Icon)

if (-not $SkipPyInstaller) {
    Write-Step "Installing the current source into the build environment"
    Invoke-Native $Python @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-deps",
        "--force-reinstall", $Root)
    Write-Step "PyInstaller one-folder build"
    Invoke-Native $Python @("-m", "PyInstaller", (Join-Path $Root "packaging\pyinstaller\cardiopytomo.spec"),
        "--noconfirm", "--clean", "--distpath", $DistDir, "--workpath", (Join-Path $WorkDir "pyinstaller"))
}
if (-not (Test-Path $Exe)) { throw "No one-folder build in $Bundle" }

Write-Step "Licenses"
Invoke-Native $Python @((Join-Path $Root "packaging\collect_licenses.py"), $Bundle)
Write-Step "Bundle check"
Invoke-Native $Python @((Join-Path $Root "packaging\check_bundle.py"), $Bundle, "--json",
    (Join-Path $WorkDir "bundle-check.json"))

Write-Step "Smoke test of the frozen executable: --self-test"
Invoke-Frozen -Arguments @("--self-test") -Report (Join-Path $WorkDir "self_test_report.txt")
Write-Step "Smoke test of the frozen executable: --self-test --gui (off-screen)"
Invoke-Frozen -Arguments @("--self-test", "--gui") -Report (Join-Path $WorkDir "self_test_gui_report.txt") `
    -Environment @{ QT_QPA_PLATFORM = "offscreen" }

Write-Step "Portable zip"
Remove-Item -Force -ErrorAction SilentlyContinue $Zip
$sevenZip = Get-Command 7z -ErrorAction SilentlyContinue
if (-not $sevenZip -and (Test-Path "$env:ProgramFiles\7-Zip\7z.exe")) { $sevenZip = Get-Command "$env:ProgramFiles\7-Zip\7z.exe" }
if ($sevenZip) {
    Invoke-Native $sevenZip.Source @("a", "-tzip", "-mx=7", "-bso0", "-bsp0", $Zip, $Bundle)
}
else {
    Compress-Archive -Path $Bundle -DestinationPath $Zip -CompressionLevel Optimal
}

Write-Step "Installer (Inno Setup)"
if (-not $Iscc) {
    $candidates = @(
        (Get-Command ISCC.exe -ErrorAction SilentlyContinue | ForEach-Object { $_.Source }),
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    )
    $Iscc = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
}
if (-not $Iscc) { throw "ISCC.exe not found: install Inno Setup 6 or run packaging\windows\get_innosetup.ps1" }
Remove-Item -Force -ErrorAction SilentlyContinue $Setup
Invoke-Native $Iscc @("/Q", "/DAppVersion=$Version", "/DSourceDir=$Bundle", "/DOutputDir=$DistDir",
    "/DIconFile=$Icon", (Join-Path $Root "packaging\windows\installer.iss"))
if (-not (Test-Path $Setup)) { throw "The installer was not created: $Setup" }

Write-Step "Checksums"
$lines = foreach ($file in @($Setup, $Zip)) {
    "{0}  {1}" -f (Get-FileHash -Algorithm SHA256 -Path $file).Hash.ToLowerInvariant(), (Split-Path -Leaf $file)
}
$sums = Join-Path $DistDir "SHA256SUMS"
[IO.File]::WriteAllText($sums, (($lines -join "`n") + "`n"), [Text.UTF8Encoding]::new($false))
Get-Content $sums | Write-Host
foreach ($file in @($Setup, $Zip)) { "{0,8:N0} MB  {1}" -f ((Get-Item $file).Length / 1MB), (Split-Path -Leaf $file) }
