# Skrip pembuat catatan rilis dari CHANGELOG.md.
param(
    [Parameter(Mandatory = $true)][string]$Version,
    [string]$ChangelogPath = 'CHANGELOG.md',
    [Parameter(Mandatory = $true)][string]$OutputPath,
    [string]$SourceRoot = ''
)

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($SourceRoot)) {
    $root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
} else {
    $root = (Resolve-Path -LiteralPath $SourceRoot).Path
}

$version = $Version -replace '^v', ''
if ($version -notmatch '^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$') {
    throw "Version '$Version' bukan SemVer yang valid."
}

$source = Get-Content -LiteralPath (Join-Path $root 'gotorch.go') -Raw
if ($source -notmatch '(?m)^const Version = "(?<value>[^"]+)"') {
    throw 'gotorch.go tidak memiliki konstanta Version.'
}
$sourceVersion = $Matches['value']
if ($sourceVersion -ne $version) {
    throw "Versi source $sourceVersion tidak cocok dengan tag $version."
}

$changelog = Join-Path $root $ChangelogPath
if (-not (Test-Path -LiteralPath $changelog)) {
    throw "CHANGELOG tidak ditemukan: $changelog"
}

$lines = @(Get-Content -LiteralPath $changelog)
$escaped = [regex]::Escape($version)
$start = -1
for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match ("^##\s+\[?v?" + $escaped + "\b")) {
        $start = $i
        break
    }
}
if ($start -lt 0) {
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '^##\s+Unreleased\b') {
            $start = $i
            break
        }
    }
}
if ($start -lt 0) {
    throw "CHANGELOG tidak memiliki bagian untuk $version atau Unreleased."
}

$notes = New-Object 'System.Collections.Generic.List[string]'
for ($i = $start + 1; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match '^##\s+') {
        break
    }
    $notes.Add($lines[$i])
}
while ($notes.Count -gt 0 -and [string]::IsNullOrWhiteSpace($notes[$notes.Count - 1])) {
    $notes.RemoveAt($notes.Count - 1)
}
if ($notes.Count -eq 0) {
    throw "Bagian changelog untuk $version kosong."
}

$text = ($notes -join "`n") + "`n"
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputPath)
$parent = Split-Path -Parent $output
if ($parent -and -not (Test-Path -LiteralPath $parent)) {
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
}
[System.IO.File]::WriteAllText($output, $text, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "Catatan rilis ditulis ke $output"
