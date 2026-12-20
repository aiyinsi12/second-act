[CmdletBinding()]
param([switch]$AppOnly)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'scripts\runtime.ps1')
Stop-ActFristNativeBackend $PSScriptRoot
if (-not $AppOnly) {
    Push-Location $PSScriptRoot
    try { docker compose stop; if ($LASTEXITCODE -ne 0) { throw 'Dependency container stop failed.' } }
    finally { Pop-Location }
}
Write-Host 'ActFrist stopped; persistent data retained. Desktop Ollama remains available.'
