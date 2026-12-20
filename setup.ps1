[CmdletBinding()]
param([string]$Python='3.12', [string]$ModelsDir=(Join-Path $PSScriptRoot 'models'), [string]$OllamaModelsDir='D:\Work\ollama\models', [string]$LocalModel='qwen3.5:4b', [string]$UvCacheDir=(Join-Path $env:USERPROFILE '.actfrist-uv-cache'), [string]$ModelsLinkDir=(Join-Path $env:USERPROFILE '.actfrist-model-links'), [int]$Port=8765, [switch]$SkipBuild, [switch]$SkipModelPull)
$ErrorActionPreference='Stop'
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ first.' }
if (-not (Test-Path -LiteralPath $ModelsDir -PathType Container)) { throw 'Supply -ModelsDir pointing to the existing BGE/Reranker/BERT weights.' }
. (Join-Path $PSScriptRoot 'scripts\prepare-model-path.ps1')
$compatibleModelsDir=Get-ActFristCompatibleModelsPath $ModelsDir $ModelsLinkDir
$uvCacheDirectory=[IO.Path]::GetFullPath($UvCacheDir)
$uvTemporaryDirectory=Join-Path $uvCacheDirectory 'tmp'
New-Item -ItemType Directory -Path $uvCacheDirectory,$uvTemporaryDirectory -Force | Out-Null
$previousTemp=$env:TEMP; $previousTmp=$env:TMP
$env:TEMP=$uvTemporaryDirectory; $env:TMP=$uvTemporaryDirectory
Push-Location $PSScriptRoot
try {
    if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
        uv --cache-dir $uvCacheDirectory venv .venv --python $Python
        if ($LASTEXITCODE -ne 0) { throw 'uv virtual environment creation failed.' }
    }
    uv --cache-dir $uvCacheDirectory pip sync backend/requirements.windows.lock.txt --python .venv/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --require-hashes --build-constraints backend/build-constraints.txt
    if ($LASTEXITCODE -ne 0) { throw 'uv dependency synchronization failed.' }
    uv --cache-dir $uvCacheDirectory pip check --python .venv/Scripts/python.exe
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment dependency check failed.' }
    & '.venv\Scripts\python.exe' scripts/bootstrap_environment.py --models-dir $compatibleModelsDir --port $Port --ollama-models-dir $OllamaModelsDir --ollama-model $LocalModel
    if ($LASTEXITCODE -ne 0) { throw 'Environment initialization failed.' }
    Write-Host "Retrieval weights path: $compatibleModelsDir (existing .env remains authoritative)."
    & (Join-Path $PSScriptRoot 'setup-ollama.ps1') -ModelsDir $OllamaModelsDir -Model $LocalModel -SkipModelPull:$SkipModelPull
    docker compose config --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Docker dependency configuration failed.' }
    if (-not $SkipBuild) {
        npm --prefix frontend ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
        npm --prefix frontend run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    }
    Write-Host 'uv setup complete. Run .\start.ps1 -SkipModelPull to start ActFrist.'
} finally { Pop-Location; $env:TEMP=$previousTemp; $env:TMP=$previousTmp }
