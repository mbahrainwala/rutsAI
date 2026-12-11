<#
.SYNOPSIS
  Builds every rustAI binary (rustai server/CLI and the rai client) in BOTH debug and release.

.EXAMPLE
  .\build.ps1             # debug + release
  .\build.ps1 -Test       # also run unit tests and clippy first
  .\build.ps1 -Clean      # cargo clean first
#>
param(
    [switch]$Test,
    [switch]$Clean
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function Invoke-Step([string]$Title, [string[]]$CargoArgs) {
    Write-Host "==> $Title" -ForegroundColor Cyan
    # cargo reports progress on stderr; judge success by exit code only (PowerShell 5.1 would
    # otherwise turn redirected stderr lines into terminating errors).
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & cargo @CargoArgs
    $ErrorActionPreference = $prev
    if ($LASTEXITCODE -ne 0) { throw "$Title failed (exit $LASTEXITCODE)" }
}

if ($Clean) { Invoke-Step 'cargo clean' @('clean') }
if ($Test) {
    Invoke-Step 'Unit tests' @('test', '--workspace')
    Invoke-Step 'Clippy' @('clippy', '--workspace', '--all-targets', '--', '-D', 'warnings')
}
Invoke-Step 'Debug build'   @('build', '--workspace')
Invoke-Step 'Release build' @('build', '--workspace', '--release')

Write-Host ''
Write-Host 'Built binaries:' -ForegroundColor Green
foreach ($profile in 'debug', 'release') {
    foreach ($bin in 'rustai.exe', 'rai.exe', 'rustaiWinservice.exe') {
        $p = Join-Path $PSScriptRoot "target\$profile\$bin"
        if (Test-Path $p) {
            $f = Get-Item $p
            '  {0,-42} {1,7:N1} MB  {2}' -f "target\$profile\$bin", ($f.Length / 1MB), $f.LastWriteTime
        }
    }
}
