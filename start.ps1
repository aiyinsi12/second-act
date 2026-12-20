[CmdletBinding()]
param([ValidateRange(0,65535)][int]$Port=0, [switch]$ServicesOnly, [switch]$SkipModelPull, [switch]$Build)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'scripts\runtime.ps1')
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.env'))) { throw 'Run setup.ps1 first.' }
if (-not $Port) {
    $portLine=Get-Content -LiteralPath (Join-Path $PSScriptRoot '.env') | Where-Object { $_ -match '^APP_PORT=' } | Select-Object -Last 1
    $Port=if ($portLine) { [int]($portLine -split '=',2)[1] } else { 8765 }
}
Push-Location $PSScriptRoot
try {
    docker compose config --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Compose configuration invalid.' }
    if (-not $ServicesOnly) {
        Assert-ActFristNativePort $PSScriptRoot $Port
        & (Join-Path $PSScriptRoot 'setup-ollama.ps1') -SkipModelPull:$SkipModelPull
    }
    docker compose up -d --wait --wait-timeout 300 mysql redis etcd minio milvus
    if ($LASTEXITCODE -ne 0) { throw 'Database/vector dependency services failed health checks.' }
    if ($ServicesOnly) { Write-Host 'Five dependency containers are healthy.'; return }
    if ($Build -or -not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'frontend\dist\index.html'))) {
        npm --prefix frontend run build
        if ($LASTEXITCODE -ne 0) { throw 'React build failed; run setup.ps1 to install frontend dependencies.' }
    }
    Start-ActFristNativeBackend $PSScriptRoot $Port
} finally { Pop-Location }
