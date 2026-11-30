<#
.SYNOPSIS
Tests the installer for real: silent per-user install, self-test of the installed program, silent uninstall.

.DESCRIPTION
Checks, in order:
1. the installer runs without administrator rights (/CURRENTUSER) and exits with code 0;
2. the program, its Start menu shortcut and its per-user uninstall entry (HKCU) exist;
3. the installed CardioPyTomo.exe passes --self-test (exit code 0, report printed);
4. the uninstaller removes the program, the shortcut and the uninstall entry;
5. the user's data (%LOCALAPPDATA%\CardioPyTomo) is kept, as installer.iss promises.
Inno Setup's uninstaller relaunches itself from a temporary copy and returns at once, so step 4 waits until
the files are gone.

.EXAMPLE
packaging\windows\test_installer.ps1 -Installer dist\CardioPyTomo-0.1.0-win64-setup.exe
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Installer,
    [string]$InstallDir = (Join-Path ([IO.Path]::GetTempPath()) "CardioPyTomo-install-test"),
    [int]$TimeoutSeconds = 900
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$AppId = "{C4FD0567-3C62-40D7-B7B5-F1C2E99F54A0}"  # [Setup] AppId of installer.iss
$UninstallKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\${AppId}_is1"
$Exe = Join-Path $InstallDir "CardioPyTomo.exe"
$Uninstaller = Join-Path $InstallDir "unins000.exe"
$Shortcut = Join-Path ([Environment]::GetFolderPath("Programs")) "CardioPyTomo.lnk"
$Logs = Join-Path ([IO.Path]::GetTempPath()) "CardioPyTomo-install-logs"
$UserData = Join-Path $env:LOCALAPPDATA "CardioPyTomo"
$Marker = Join-Path $UserData "logs\kept-after-uninstall.txt"
New-Item -ItemType Directory -Force -Path $Logs, (Split-Path $Marker) | Out-Null

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "==> $Text"
}

function Invoke-Checked {
    # Starts a program, waits for it (with a timeout) and stops unless it exits with code 0.
    param([string]$FilePath, [string[]]$Arguments)
    $process = Start-Process -FilePath $FilePath -ArgumentList $Arguments -PassThru
    $null = $process.Handle
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        Stop-Process -Id $process.Id -Force
        throw "$FilePath did not finish in $TimeoutSeconds s"
    }
    if ($process.ExitCode -ne 0) { throw "$FilePath exited with code $($process.ExitCode)" }
}

function Assert-True([bool]$Condition, [string]$Message) {
    if (-not $Condition) { throw "Installer test failed: $Message" }
    Write-Host "  ok: $Message"
}

Set-Content -Path $Marker -Value "User data must survive the uninstallation."
if (Test-Path $InstallDir) { Remove-Item -Recurse -Force $InstallDir }

Write-Step "Silent per-user installation"
$installLog = Join-Path $Logs "install.log"
Invoke-Checked (Resolve-Path $Installer).Path @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER",
    "/DIR=`"$InstallDir`"", "/LOG=`"$installLog`"")
Assert-True (Test-Path $Exe) "CardioPyTomo.exe installed in $InstallDir"
Assert-True (Test-Path $Shortcut) "Start menu shortcut for the current user"
Assert-True (Test-Path $UninstallKey) "per-user uninstall entry (no administrator rights needed)"
$entry = Get-ItemProperty $UninstallKey
Write-Host "  installed: $($entry.DisplayName) $($entry.DisplayVersion) by $($entry.Publisher)"

Write-Step "Self-test of the installed program"
$report = Join-Path $Logs "installed_self_test.txt"
Invoke-Checked $Exe @("--self-test", "--report", "`"$report`"")
Get-Content $report | Write-Host

Write-Step "Silent uninstallation"
Invoke-Checked $Uninstaller @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART")
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
while ((Test-Path $Uninstaller) -or (Test-Path $Exe)) {
    if ((Get-Date) -gt $deadline) { throw "The uninstaller did not finish in $TimeoutSeconds s" }
    Start-Sleep -Seconds 2
}
Assert-True (-not (Test-Path (Join-Path $InstallDir "_internal"))) "program files removed"
Assert-True (-not (Test-Path $Shortcut)) "Start menu shortcut removed"
Assert-True (-not (Test-Path $UninstallKey)) "uninstall entry removed"
Assert-True (Test-Path $Marker) "user data in $UserData kept"
Remove-Item -Force $Marker
Write-Host ""
Write-Host "Installer test: PASSED"
