[CmdletBinding()]
param([string]$ModelsDir, [string]$Model, [switch]$SkipModelPull, [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'

function Get-ActFristPublicSetting([string]$Name, [string]$Fallback) {
    $file = Join-Path $PSScriptRoot '.env'
    if (Test-Path -LiteralPath $file) {
        $line = Get-Content -LiteralPath $file | Where-Object { $_ -match "^$Name=" } | Select-Object -Last 1
        if ($line) { return ($line -split '=', 2)[1].Trim().Trim('"', "'") }
    }
    return $Fallback
}
if (-not $ModelsDir) { $ModelsDir = Get-ActFristPublicSetting 'OLLAMA_MODELS' 'D:\Work\ollama\models' }
if (-not $Model) { $Model = Get-ActFristPublicSetting 'OLLAMA_MODEL' 'qwen3.5:4b' }
$resolvedModelsDirectory = [IO.Path]::GetFullPath($ModelsDir)
$nativeCommand = Get-Command ollama -ErrorAction SilentlyContinue
$nativeExecutable = if ($nativeCommand) { $nativeCommand.Source } else { Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe' }
if (-not (Test-Path -LiteralPath $nativeExecutable -PathType Leaf)) { throw 'Install the Windows desktop application from https://ollama.com/download/windows first.' }
$guiExecutable = Join-Path (Split-Path -Parent $nativeExecutable) 'ollama app.exe'
if (-not (Test-Path -LiteralPath $guiExecutable -PathType Leaf)) { throw 'The Windows desktop Ollama GUI was not found beside its CLI.' }
if (-not $CheckOnly) {
    New-Item -ItemType Directory -Path $resolvedModelsDirectory -Force | Out-Null
    [Environment]::SetEnvironmentVariable('OLLAMA_MODELS', $resolvedModelsDirectory, 'User')
    $env:OLLAMA_MODELS = $resolvedModelsDirectory
}
$version = $null
try { $version = Invoke-RestMethod 'http://127.0.0.1:11434/api/version' -TimeoutSec 3 } catch {}
if (-not $version) {
    if ($CheckOnly) { throw 'Start the Windows desktop Ollama application before checking it.' }
    Start-Process -FilePath $guiExecutable
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        try { $version = Invoke-RestMethod 'http://127.0.0.1:11434/api/version' -TimeoutSec 2; break } catch { Start-Sleep -Milliseconds 500 }
    }
}
if (-not $version) { throw 'Desktop Ollama did not become available at 127.0.0.1:11434.' }
$listeners = @(Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue)
$nativeOwner = @($listeners | ForEach-Object { Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue } | Where-Object { $_.Path -eq $nativeExecutable })
if (-not $nativeOwner) { throw 'Port 11434 is owned by another service; this project requires native Windows Ollama.' }
$logFile = Join-Path $env:LOCALAPPDATA 'Ollama\server.log'
if (-not (Test-Path -LiteralPath $logFile)) { throw 'Desktop server log missing; verify Settings > Model location before downloading.' }
$configuration = Get-Content -LiteralPath $logFile | Where-Object { $_ -match 'OLLAMA_MODELS:' } | Select-Object -Last 1
$match = [regex]::Match($configuration, 'OLLAMA_MODELS:(.*?)\s+OLLAMA_')
$actualDirectory = $match.Groups[1].Value.Replace('\\', '\')
if (-not $actualDirectory -or [IO.Path]::GetFullPath($actualDirectory) -ne $resolvedModelsDirectory) {
    throw "Desktop Ollama still uses '$actualDirectory'. Set Settings > Model location to '$resolvedModelsDirectory', quit the tray application and reopen it; then rerun this script."
}
if (-not $SkipModelPull -and -not $CheckOnly) {
    & $nativeExecutable pull $Model
    if ($LASTEXITCODE -ne 0) { throw 'Native model download failed. Check proxy/DNS/download output; existing learning data is retained.' }
}
$tags = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 10
if (-not @($tags.models | Where-Object { $_.name -eq $Model })) { throw "Native model '$Model' is not installed. Run ollama pull $Model." }
Write-Host "Desktop Ollama $($version.version): $Model; models: $resolvedModelsDirectory"
