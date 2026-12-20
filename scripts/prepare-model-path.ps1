$ErrorActionPreference = 'Stop'

function Get-ActFristCompatibleModelsPath([string]$ModelsDir, [string]$LinkDirectory=(Join-Path $env:USERPROFILE '.actfrist-model-links')) {
    $source = [IO.Path]::GetFullPath($ModelsDir)
    if (-not (Test-Path -LiteralPath $source -PathType Container)) { throw 'Retrieval model directory does not exist.' }
    if ($source -notmatch '[^\x00-\x7F]' -and $source.Length -lt 180) { return $source }
    $linkRoot = [IO.Path]::GetFullPath($LinkDirectory)
    if ($linkRoot -match '[^\x00-\x7F]' -or $linkRoot.Length -gt 140) { throw 'Supply a short ASCII -ModelsLinkDir for the Windows SentencePiece model path.' }
    $sha=[Security.Cryptography.SHA256]::Create()
    try { $suffix=[BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($source.ToLowerInvariant()))).Replace('-','').Substring(0,16) }
    finally { $sha.Dispose() }
    New-Item -ItemType Directory -Path $linkRoot -Force | Out-Null
    $link=Join-Path $linkRoot $suffix
    if (Test-Path -LiteralPath $link) {
        $existing=Get-Item -LiteralPath $link -Force
        if ($existing.LinkType -ne 'Junction' -or [IO.Path]::GetFullPath([string]$existing.Target) -ne $source) { throw 'Model alias already belongs to a different directory; it was preserved.' }
    } else { New-Item -ItemType Junction -Path $link -Target $source | Out-Null }
    return $link
}
