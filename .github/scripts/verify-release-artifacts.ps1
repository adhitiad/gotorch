# Memverifikasi set artifact rilis terhadap manifest.json dan SHA256SUMS-nya.
# Kegagalan apa pun (hash, ukuran, cakupan entri, identitas versi/commit)
# menghentikan dengan exit non-nol dan daftar masalah.
param(
    [Parameter(Mandatory = $true)][string]$ArtifactsDir,
    [switch]$VerifySourceSums,
    [switch]$RequireReleaseNotes
)

$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$dir = (Resolve-Path -LiteralPath $ArtifactsDir).Path
$problems = New-Object 'System.Collections.Generic.List[string]'

function Add-Problem {
    param([string]$Message)
    $problems.Add($Message)
}

function Resolve-ContainedPath {
    param([string]$RelativePath)
    $normalized = $RelativePath.Replace('/', [System.IO.Path]::DirectorySeparatorChar)
    $full = [System.IO.Path]::GetFullPath((Join-Path $dir $normalized))
    $prefix = $dir.TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
    if (-not $full.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        Add-Problem "path escapes artifacts dir: $RelativePath"
        return $null
    }
    return $full
}

function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

$manifestPath = Join-Path $dir 'manifest.json'
$sbomPath = Join-Path $dir 'sbom.spdx.json'
$sumsPath = Join-Path $dir 'SHA256SUMS'
$sourceSumsPath = Join-Path $dir 'SOURCE_SHA256SUMS'
foreach ($required in @($manifestPath, $sbomPath, $sumsPath, $sourceSumsPath)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        Add-Problem "missing required file: $([System.IO.Path]::GetFileName($required))"
    }
}
if ($RequireReleaseNotes) {
    $notesPath = Join-Path $dir 'RELEASE_NOTES.md'
    if (-not (Test-Path -LiteralPath $notesPath -PathType Leaf) -or (Get-Item -LiteralPath $notesPath).Length -eq 0) {
        Add-Problem 'missing or empty RELEASE_NOTES.md'
    }
}
if ($problems.Count -gt 0) {
    $problems | ForEach-Object { Write-Host "PROBLEM: $_" }
    throw "Verifikasi artifact gagal dengan $($problems.Count) masalah."
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($manifest.tag -ne ('v' + $manifest.version)) {
    Add-Problem "manifest tag '$($manifest.tag)' does not match version '$($manifest.version)'"
}
if ($manifest.commit -notmatch '^[0-9a-f]{7,40}$') {
    Add-Problem "manifest commit is not a git hash: $($manifest.commit)"
}
if ([string]::IsNullOrWhiteSpace($manifest.go_version)) {
    Add-Problem 'manifest go_version is empty'
}
$sourceOne = Get-Content -LiteralPath (Join-Path $root 'gotorch.go') -Raw
if ($sourceOne -match '(?m)^const Version = "(?<value>[^"]+)"') {
    if ($Matches['value'] -ne $manifest.version) {
        Add-Problem "manifest version $($manifest.version) != gotorch.Version $($Matches['value'])"
    }
} else {
    Add-Problem 'gotorch.go does not define const Version'
}

# SHA256SUMS: setiap entri harus ada, di dalam dir, dan cocok hash-nya.
$sumEntries = @{}
Get-Content -LiteralPath $sumsPath | ForEach-Object {
    if ($_ -match '^([0-9a-fA-F]{64})  (.+)$') {
        $sumEntries[$Matches[2]] = $Matches[1].ToLowerInvariant()
    } elseif ($_.Trim() -ne '') {
        Add-Problem "malformed SHA256SUMS line: $_"
    }
}
foreach ($entry in $sumEntries.GetEnumerator()) {
    $full = Resolve-ContainedPath $entry.Key
    if ($null -eq $full) { continue }
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        Add-Problem "SHA256SUMS entry missing on disk: $($entry.Key)"
        continue
    }
    if ((Get-Sha256 $full) -ne $entry.Value) {
        Add-Problem "SHA256 mismatch: $($entry.Key)"
    }
}

# Manifest artifacts: tercakup SHA256SUMS, ukuran dan hash cocok.
if (-not $manifest.artifacts -or $manifest.artifacts.Count -eq 0) {
    Add-Problem 'manifest artifacts list is empty'
} else {
    foreach ($artifact in $manifest.artifacts) {
        if (-not $sumEntries.ContainsKey($artifact.path)) {
            Add-Problem "manifest artifact not covered by SHA256SUMS: $($artifact.path)"
        }
        $full = Resolve-ContainedPath $artifact.path
        if ($null -eq $full) { continue }
        if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
            Add-Problem "manifest artifact missing on disk: $($artifact.path)"
            continue
        }
        $item = Get-Item -LiteralPath $full
        if ($item.Length -ne $artifact.bytes) {
            Add-Problem "size mismatch for $($artifact.path): manifest $($artifact.bytes) != disk $($item.Length)"
        }
        if ((Get-Sha256 $full) -ne $artifact.sha256) {
            Add-Problem "manifest sha256 mismatch for $($artifact.path)"
        }
        $expectedPrefix = 'bin/' + ($artifact.target -replace '/', '-') + '/'
        if (-not $artifact.path.StartsWith($expectedPrefix)) {
            Add-Problem "manifest artifact path $($artifact.path) does not start with $expectedPrefix"
        }
    }
}
foreach ($requiredEntry in @('SOURCE_SHA256SUMS', 'sbom.spdx.json')) {
    if (-not $sumEntries.ContainsKey($requiredEntry)) {
        Add-Problem "SHA256SUMS does not cover $requiredEntry"
    }
}

# SBOM: parse, ikat ke commit manifest, dan cocokkan hash manifest.
$sbomText = Get-Content -LiteralPath $sbomPath -Raw
try {
    $sbom = $sbomText | ConvertFrom-Json
    if ($sbom.spdxVersion -ne 'SPDX-2.3') {
        Add-Problem "sbom spdxVersion is '$($sbom.spdxVersion)', want SPDX-2.3"
    }
    if (-not $sbom.packages -or $sbom.packages.Count -eq 0) {
        Add-Problem 'sbom packages list is empty'
    }
    if (-not ([string]$sbom.documentNamespace).Contains('#' + $manifest.commit)) {
        Add-Problem 'sbom documentNamespace does not contain the manifest commit'
    }
} catch {
    Add-Problem "sbom is not valid JSON: $($_.Exception.Message)"
}
if ($manifest.sbom -ne 'sbom.spdx.json') {
    Add-Problem "manifest sbom field is '$($manifest.sbom)', want sbom.spdx.json"
}
if ($manifest.sbom_sha256 -ne (Get-Sha256 $sbomPath)) {
    Add-Problem 'manifest sbom_sha256 does not match sbom.spdx.json'
}

# SOURCE_SHA256SUMS terhadap tree checkout (hanya bila diminta).
if ($VerifySourceSums) {
    $checked = 0
    Get-Content -LiteralPath $sourceSumsPath | ForEach-Object {
        if ($_ -match '^([0-9a-fA-F]{64})  (.+)$') {
            $checked++
            $full = Join-Path $root ($Matches[2].Replace('/', [System.IO.Path]::DirectorySeparatorChar))
            if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
                Add-Problem "source file missing: $($Matches[2])"
            } elseif ((Get-Sha256 $full) -ne $Matches[1].ToLowerInvariant()) {
                Add-Problem "source hash mismatch: $($Matches[2])"
            }
        }
    }
    Write-Host "SOURCE_SHA256SUMS verified against checkout: $checked files"
}

if ($problems.Count -gt 0) {
    $problems | ForEach-Object { Write-Host "PROBLEM: $_" }
    throw "Verifikasi artifact gagal dengan $($problems.Count) masalah."
}

Write-Host "Artifact verifikasi lulus: $($manifest.tag) @ $($manifest.commit), $($sumEntries.Count) entri SHA256SUMS, $($manifest.artifacts.Count) artifact manifest, SBOM terikat commit."
