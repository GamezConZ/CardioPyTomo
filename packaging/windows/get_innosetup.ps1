<#
.SYNOPSIS
Installs the pinned Inno Setup compiler (6.7.4) and prints the path of ISCC.exe.

.DESCRIPTION
Downloads innosetup-6.7.4.exe from the official release of jrsoftware/issrc on GitHub, checks its SHA-256 (the
digest GitHub publishes for that asset) and installs it silently into -Destination. The release workflow uses
it so that the installer is always compiled by the same compiler, whatever the runner image provides.
Inno Setup 6 is kept on purpose: installer.iss is written and tested for it.

.EXAMPLE
$iscc = packaging\windows\get_innosetup.ps1 -Destination "$env:RUNNER_TEMP\InnoSetup"
#>
[CmdletBinding()]
param(
    [string]$Destination = (Join-Path ([IO.Path]::GetTempPath()) "InnoSetup-6.7.4")
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Version = "6.7.4"
$Sha256 = "a549929319f9120716677c685535ca4671e4b937b5fdc87e2585f32d8eb30e8c"
$Url = "https://github.com/jrsoftware/issrc/releases/download/is-6_7_4/innosetup-6.7.4.exe"

$iscc = Join-Path $Destination "ISCC.exe"
if (-not (Test-Path $iscc)) {
    $setup = Join-Path ([IO.Path]::GetTempPath()) "innosetup-$Version.exe"
    Invoke-WebRequest -Uri $Url -OutFile $setup -UseBasicParsing
    $actual = (Get-FileHash -Algorithm SHA256 -Path $setup).Hash.ToLowerInvariant()
    if ($actual -ne $Sha256) {
        Remove-Item -Force $setup
        throw "Checksum mismatch for innosetup-$Version.exe: $actual"
    }
    $arguments = @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", "/CURRENTUSER", "/DIR=`"$Destination`"")
    $process = Start-Process -FilePath $setup -ArgumentList $arguments -Wait -PassThru
    if ($process.ExitCode -ne 0) { throw "Inno Setup $Version installation failed (exit code $($process.ExitCode))" }
}
if (-not (Test-Path $iscc)) { throw "ISCC.exe not found in $Destination" }
Write-Output $iscc
