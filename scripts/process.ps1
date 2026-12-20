$ErrorActionPreference = 'Stop'

function Get-ActFristProcess {
    param([Parameter(Mandatory)] $Metadata)
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $([int]$Metadata.pid)" -ErrorAction SilentlyContinue
    if (-not $process) { return $null }
    $expected = [IO.Path]::GetFullPath([string]$Metadata.executable)
    if (-not $process.ExecutablePath -or -not [string]::Equals($process.ExecutablePath, $expected, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Recorded PID belongs to a different executable. No process was stopped.'
    }
    # PowerShell 7.5+ may deserialize ISO JSON timestamps directly to DateTime.
    $recordedCreated = if ($Metadata.created_at -is [datetime]) {
        $Metadata.created_at.ToUniversalTime()
    } else {
        [datetime]::Parse([string]$Metadata.created_at, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::RoundtripKind).ToUniversalTime()
    }
    if ($process.CreationDate.ToUniversalTime().Ticks -ne $recordedCreated.Ticks) {
        throw 'Recorded PID has been reused. No process was stopped.'
    }
    if (-not $process.CommandLine -or $process.CommandLine -notmatch '(?i)-m\s+uvicorn\s+actfrist\.main:app' -or
        $process.CommandLine -notmatch ('--port\s+' + [regex]::Escape([string]$Metadata.port) + '(?:\s|$)')) {
        throw 'Recorded PID command does not match ActFrist. No process was stopped.'
    }
    return $process
}
