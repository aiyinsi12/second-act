$ErrorActionPreference = 'Stop'

function Get-ActFristProcessIdentity([int]$ProcessId) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction SilentlyContinue
    if (-not $process) { return $null }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $commandHash = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes([string]$process.CommandLine))).Replace('-', '') }
    finally { $sha.Dispose() }
    return [pscustomobject]@{ ProcessId=$ProcessId; CreatedAt=$process.CreationDate.ToString('o'); Executable=$process.ExecutablePath; CommandHash=$commandHash }
}

function Test-ActFristIdentityMatch($Current, $Saved) {
    return ($Current -and $Saved -and ([datetime]$Current.CreatedAt).ToUniversalTime().Ticks -eq ([datetime]$Saved.CreatedAt).ToUniversalTime().Ticks -and $Current.Executable -eq $Saved.Executable -and $Current.CommandHash -eq $Saved.CommandHash)
}

function Test-ActFristProcessIdentity($Saved) {
    if (-not $Saved) { return $false }
    return Test-ActFristIdentityMatch (Get-ActFristProcessIdentity ([int]$Saved.ProcessId)) $Saved
}

function Get-ActFristOwnedProcesses($LauncherIdentity) {
    if (-not (Test-ActFristProcessIdentity $LauncherIdentity)) { return @() }
    $owned = @($LauncherIdentity)
    $all = @(Get-CimInstance Win32_Process)
    for ($depth=0; $depth -lt 6; $depth++) {
        $added = @()
        foreach ($process in $all) {
            if (@($owned | Where-Object ProcessId -eq $process.ProcessId).Count) { continue }
            $parent = $owned | Where-Object ProcessId -eq $process.ParentProcessId | Select-Object -First 1
            if ($parent -and (Test-ActFristProcessIdentity $parent) -and
                $process.CreationDate -ge [datetime]$parent.CreatedAt) {
                $identity = Get-ActFristProcessIdentity $process.ProcessId
                if ($identity) { $added += $identity }
            }
        }
        if (-not $added.Count) { break }
        $owned += $added
    }
    return $owned
}

function Stop-ActFristNativeBackend([string]$ProjectRoot) {
    $stateFile = Join-Path $ProjectRoot 'data\server-process.json'
    if (-not (Test-Path -LiteralPath $stateFile)) { return }
    $state = Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json
    if ([IO.Path]::GetFullPath($state.ProjectRoot) -ne [IO.Path]::GetFullPath($ProjectRoot)) { throw 'Backend process record belongs to another project.' }
    foreach ($identity in @($state.Server, $state.Launcher)) {
        if (-not $identity) { continue }
        $current = Get-ActFristProcessIdentity ([int]$identity.ProcessId)
        if (-not $current) { continue }
        if (-not (Test-ActFristIdentityMatch $current $identity)) { throw 'Backend PID was reused or changed; the current owner was preserved.' }
        Stop-Process -Id ([int]$identity.ProcessId) -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $stateFile
}

function Assert-ActFristNativePort([string]$ProjectRoot, [int]$Port) {
    $listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
    if (-not $listeners) { return }
    $stateFile = Join-Path $ProjectRoot 'data\server-process.json'
    if (Test-Path -LiteralPath $stateFile) {
        $state = Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json
        if ([IO.Path]::GetFullPath($state.ProjectRoot) -ne [IO.Path]::GetFullPath($ProjectRoot)) { throw 'Backend process record belongs to another project; that process was preserved.' }
        if ($state.Port -eq $Port -and (Test-ActFristProcessIdentity $state.Server) -and
            @($listeners | Where-Object OwningProcess -eq $state.Server.ProcessId).Count -eq $listeners.Count) {
            return
        }
    }
    throw "Port $Port is occupied by another process. Use start.ps1 -Port <free-port>."
}

function Start-ActFristNativeBackend([string]$ProjectRoot, [int]$Port, [int]$StartupTimeoutSeconds=90) {
    $projectPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run setup.ps1 to create the uv virtual environment.' }
    Assert-ActFristNativePort $ProjectRoot $Port
    $stateFile = Join-Path $ProjectRoot 'data\server-process.json'
    if (Test-Path -LiteralPath $stateFile) {
        $oldState = Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json
        if ([IO.Path]::GetFullPath($oldState.ProjectRoot) -ne [IO.Path]::GetFullPath($ProjectRoot)) { throw 'Backend process record belongs to another project; that process was preserved.' }
        if ($oldState.Port -eq $Port -and (Test-ActFristProcessIdentity $oldState.Server)) {
            $existingHealth = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 5
            if ($existingHealth.app -eq 'ActFrist') { Write-Host "ActFrist already running: http://127.0.0.1:$Port/"; return }
        }
        Stop-ActFristNativeBackend $ProjectRoot
    }
    $logDirectory = Join-Path $ProjectRoot 'data\logs'
    New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
    $savedPythonPath = $env:PYTHONPATH
    $savedTokenizers = $env:TOKENIZERS_PARALLELISM
    $env:PYTHONPATH = Join-Path $ProjectRoot 'backend'
    $env:TOKENIZERS_PARALLELISM = 'false'
    try {
        $launcher = Start-Process -FilePath $projectPython -ArgumentList @('-m','uvicorn','actfrist.main:app','--host','127.0.0.1','--port',"$Port") -WorkingDirectory $ProjectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logDirectory 'server.stdout.log') -RedirectStandardError (Join-Path $logDirectory 'server.stderr.log') -PassThru
    } finally { $env:PYTHONPATH=$savedPythonPath; $env:TOKENIZERS_PARALLELISM=$savedTokenizers }
    $launcherIdentity = Get-ActFristProcessIdentity $launcher.Id
    $observed = @{}
    $started = $false
    $health = $null
    $timer = [Diagnostics.Stopwatch]::StartNew()
    try {
      while ($timer.Elapsed.TotalSeconds -lt $StartupTimeoutSeconds) {
        foreach ($identity in @(Get-ActFristOwnedProcesses $launcherIdentity)) {
            $observed["$($identity.ProcessId):$($identity.CreatedAt)"] = $identity
        }
        try {
            $health = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2
            if ($health.app -eq 'ActFrist') { break }
        } catch { Start-Sleep -Milliseconds 500 }
      }
      if (-not $health -or $health.app -ne 'ActFrist') {
        throw 'Backend startup failed; inspect data/logs/server.stderr.log.'
      }
    $serverProcessId = (Get-NetTCPConnection -LocalPort $Port -State Listen | Select-Object -First 1).OwningProcess
    $cursor = Get-CimInstance Win32_Process -Filter "ProcessId=$serverProcessId"
    $belongsToLauncher = ($serverProcessId -eq $launcher.Id)
    for ($depth=0; -not $belongsToLauncher -and $cursor -and $depth -lt 6; $depth++) {
        $belongsToLauncher = ($cursor.ParentProcessId -eq $launcher.Id)
        if (-not $belongsToLauncher) { $cursor = Get-CimInstance Win32_Process -Filter "ProcessId=$($cursor.ParentProcessId)" -ErrorAction SilentlyContinue }
    }
    if (-not $belongsToLauncher) { throw 'Port owner is not the backend process launched by this script; it was preserved.' }
    $state = [ordered]@{ ProjectRoot=[IO.Path]::GetFullPath($ProjectRoot); Port=$Port; Server=(Get-ActFristProcessIdentity $serverProcessId); Launcher=$launcherIdentity }
    $state | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $stateFile -Encoding utf8
    $started = $true
    Write-Host "ActFrist: http://127.0.0.1:$Port/ (uv .venv, Windows backend)"
    } finally {
        if (-not $started) {
            foreach ($identity in @(Get-ActFristOwnedProcesses $launcherIdentity)) {
                $observed["$($identity.ProcessId):$($identity.CreatedAt)"] = $identity
            }
            foreach ($identity in @($observed.Values | Sort-Object CreatedAt -Descending)) {
                if (Test-ActFristProcessIdentity $identity) {
                    Stop-Process -Id ([int]$identity.ProcessId) -ErrorAction SilentlyContinue
                }
            }
            if (Test-ActFristProcessIdentity $launcherIdentity) {
                Stop-Process -Id $launcher.Id -ErrorAction SilentlyContinue
            }
        }
    }
}
