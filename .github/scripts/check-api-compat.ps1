# Membandingkan permukaan API ter-export antara ref dasar (tag/branch) dan
# tree saat ini dengan mendiff deklarasi `go doc -all` yang dinormalisasi.
# Baris deklarasi yang hilang atau berubah dianggap kandidat breaking change.
# Keluar dengan kode 1 bila ada kandidat breaking tanpa -AllowBreaking.
param(
    [string]$BaseRef = 'v0.2.7',
    [switch]$AllowBreaking,
    [string]$DebugDumpDir = ''
)

$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root

function Normalize-Line {
    param([string]$Line)
    return (($Line -replace '\s+', ' ').Trim())
}

function Get-ApiSurface {
    param([string]$TreeRoot)
    Push-Location -LiteralPath $TreeRoot
    try {
        $packages = @(& go list ./...)
        if ($LASTEXITCODE -ne 0) {
            throw "go list gagal di $TreeRoot"
        }
        $raw = @()
        foreach ($pkgPath in $packages) {
            $docLines = & go doc -all $pkgPath 2>$null
            if ($LASTEXITCODE -ne 0) {
                throw "go doc -all $pkgPath gagal di $TreeRoot"
            }
            $raw += $docLines
        }
    } finally {
        Pop-Location
    }

    $surface = New-Object 'System.Collections.Generic.HashSet[string]'
    $pkg = ''
    $currentType = ''
    $blockKind = ''
    foreach ($line in $raw) {
        if ($line -match '^package\s+(\S+)\s+// import\s') {
            $pkg = $Matches[1]
            $currentType = ''
            $blockKind = ''
            continue
        }
        $trimmed = $line.Trim()
        if ($trimmed -eq '' -or $trimmed.StartsWith('//')) {
            continue
        }
        $indented = $line -match '^\s'
        if (-not $indented) {
            if ($trimmed -eq '}') {
                $currentType = ''
                continue
            }
            if ($trimmed -eq ')') {
                $blockKind = ''
                continue
            }
            if ($line -match '^(func|type|var|const)\b') {
                $decl = Normalize-Line $line
                [void]$surface.Add("$pkg|$decl")
                if ($line -match '^type\s+(\S+)\s+(struct|interface)\s*\{\s*$') {
                    $currentType = $Matches[1]
                } else {
                    $currentType = ''
                }
                if ($line -match '^(var|const)\s*\(\s*$') {
                    $blockKind = $Matches[1]
                } else {
                    $blockKind = ''
                }
                continue
            }
            continue
        }
        if ($currentType -ne '') {
            [void]$surface.Add("$pkg|$currentType|" + (Normalize-Line $line))
            continue
        }
        if ($blockKind -ne '') {
            [void]$surface.Add("$pkg|$blockKind|" + (Normalize-Line $line))
        }
    }
    return $surface
}

$baseCommit = (& git rev-parse "$($BaseRef)^{commit}" 2>$null)
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($baseCommit)) {
    throw "BaseRef '$BaseRef' tidak dapat di-resolve ke commit."
}
$baseCommit = $baseCommit.Trim()

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('gotorch-api-compat-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null
$baseTree = Join-Path $tmpRoot 'base'
try {
    & git worktree add --detach $baseTree $baseCommit | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "git worktree add gagal untuk $baseCommit"
    }

    Write-Host "Mengumpulkan permukaan API base ($BaseRef = $baseCommit) ..."
    $baseSurface = Get-ApiSurface $baseTree
    Write-Host "Mengumpulkan permukaan API tree saat ini ..."
    $currentSurface = Get-ApiSurface $root

    if ($DebugDumpDir -ne '') {
        New-Item -ItemType Directory -Path $DebugDumpDir -Force | Out-Null
        @($baseSurface | Sort-Object) | Set-Content -LiteralPath (Join-Path $DebugDumpDir 'base.txt') -Encoding UTF8
        @($currentSurface | Sort-Object) | Set-Content -LiteralPath (Join-Path $DebugDumpDir 'current.txt') -Encoding UTF8
    }

    $breaking = @($baseSurface | Where-Object { -not $currentSurface.Contains($_) } | Sort-Object)
    $added = @($currentSurface | Where-Object { -not $baseSurface.Contains($_) } | Sort-Object)

    Write-Host ''
    Write-Host "=== Kandidat breaking (hilang/berubah sejak $BaseRef): $($breaking.Count) ==="
    $breaking | ForEach-Object { Write-Host "  - $_" }
    Write-Host "=== Tambahan kompatibel: $($added.Count) ==="
    $added | ForEach-Object { Write-Host "  + $_" }

    if ($breaking.Count -gt 0) {
        if ($AllowBreaking) {
            Write-Host "Kandidat breaking diizinkan secara eksplisit (-AllowBreaking). Tetapkan bump MAJOR (path modul /vN) atau kelas kompatibilitas yang sesuai di catatan rilis."
            exit 0
        }
        Write-Host "BREAKING: kandidat breaking ditemukan. Perbaiki permukaan API, atau rilis sebagai major dengan -AllowBreaking dan entri CHANGELOG/migrasi."
        exit 1
    }
    Write-Host "Tidak ada kandidat breaking sejak $BaseRef."
    exit 0
} finally {
    & git worktree remove --force $baseTree 2>$null | Out-Null
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    & git worktree prune 2>$null | Out-Null
}
