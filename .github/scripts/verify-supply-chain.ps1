# Skrip verifikasi inventaris dependensi, lisensi dan batas impor GoTorch.
param(
    [switch]$AllowDirty
)

$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root

if (-not $AllowDirty) {
    $status = @(& git status --porcelain)
    if ($LASTEXITCODE -ne 0) {
        throw 'git status gagal dijalankan.'
    }
    if ($status.Count -gt 0) {
        throw 'Worktree tidak bersih. Gunakan -AllowDirty hanya untuk verifikasi lokal.'
    }
}

$expected = @(
    [pscustomobject]@{
        Path        = 'github.com/ebitengine/purego'
        Version     = 'v0.11.3'
        License     = 'Apache-2.0'
        LicenseHash = 'b40930bbcf80744c86c46a12bc9da056641d722716c378f5659b9e555ef833e1'
        Markers     = @('Apache License', 'Version 2.0')
    },
    [pscustomobject]@{
        Path        = 'golang.org/x/sys'
        Version     = 'v0.50.0'
        License     = 'BSD-3-Clause'
        LicenseHash = '911f8f5782931320f5b8d1160a76365b83aea6447ee6c04fa6d5591467db9dad'
        Markers     = @('Redistribution and use in source and binary forms', 'Copyright 2009 The Go Authors')
    }
)

$allowedPrefixes = @('github.com/ebitengine/purego', 'golang.org/x/sys')

$goMod = Get-Content -LiteralPath 'go.mod' -Raw
if ($goMod -match '(?m)^\s*(replace|exclude)\b') {
    throw 'go.mod memuat direktif replace atau exclude yang tidak diizinkan.'
}

$expectedDirect = @($expected | ForEach-Object { $_.Path + ' ' + $_.Version } | Sort-Object)
$direct = @(& go list -m -f '{{if and (not .Indirect) .Version}}{{.Path}} {{.Version}}{{end}}' all |
    Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Sort-Object)
if ($LASTEXITCODE -ne 0) {
    throw 'go list -m gagal dijalankan.'
}
if (($direct -join "`n") -ne ($expectedDirect -join "`n")) {
    throw ("Modul langsung tidak sesuai daftar yang disetujui:`n" + ($direct -join "`n"))
}

$sumLines = @(Get-Content -LiteralPath 'go.sum')
foreach ($line in $sumLines) {
    if ([string]::IsNullOrWhiteSpace($line)) {
        continue
    }
    $modulePath = ($line -split ' ', 2)[0]
    $allowed = $false
    foreach ($dep in $expected) {
        if ($modulePath -eq $dep.Path) {
            $allowed = $true
            break
        }
    }
    if (-not $allowed) {
        throw "go.sum memuat modul di luar daftar yang disetujui: $modulePath"
    }
}

function Test-AllowedImport {
    param([string]$ImportPath)
    foreach ($prefix in $allowedPrefixes) {
        if ($ImportPath -eq $prefix -or $ImportPath -like ($prefix + '/*')) {
            return $true
        }
    }
    return $false
}

foreach ($tag in @('', 'gotorch_blas')) {
    if ([string]::IsNullOrWhiteSpace($tag)) {
        $external = @(& go list -deps -f '{{if not .Standard}}{{.ImportPath}}{{end}}' ./...)
    } else {
        $external = @(& go list -tags=$tag -deps -f '{{if not .Standard}}{{.ImportPath}}{{end}}' ./...)
    }
    if ($LASTEXITCODE -ne 0) {
        throw "go list -deps gagal untuk tag '$tag'."
    }
    foreach ($importPath in $external) {
        if ([string]::IsNullOrWhiteSpace($importPath)) {
            continue
        }
        if ($importPath -like 'github.com/adhitiad/gotorch*') {
            continue
        }
        if (-not (Test-AllowedImport -ImportPath $importPath)) {
            throw "Impor non-standar di luar daftar yang disetujui: $importPath"
        }
    }
}

& go mod verify
if ($LASTEXITCODE -ne 0) {
    throw 'go mod verify gagal.'
}

foreach ($dep in $expected) {
    $infoJson = @(& go mod download -json ($dep.Path + '@' + $dep.Version)) -join "`n"
    if ($LASTEXITCODE -ne 0) {
        throw "go mod download gagal untuk $($dep.Path)@$($dep.Version)."
    }
    $info = $infoJson | ConvertFrom-Json
    $moduleLine = $dep.Path + ' ' + $dep.Version + ' ' + $info.Sum
    $moduleModLine = $dep.Path + ' ' + $dep.Version + '/go.mod ' + $info.GoModSum
    if ($sumLines -notcontains $moduleLine) {
        throw "Hash modul tidak ada di go.sum: $moduleLine"
    }
    if ($sumLines -notcontains $moduleModLine) {
        throw "Hash go.mod tidak ada di go.sum: $moduleModLine"
    }

    $licenseFiles = @(Get-ChildItem -LiteralPath $info.Dir -File |
        Where-Object { $_.Name -match '^(LICENSE|LICENCE|COPYING)(\.|$)' } |
        Select-Object -First 1)
    if ($licenseFiles.Count -eq 0) {
        throw "File lisensi tidak ditemukan untuk $($dep.Path)."
    }
    $licenseFile = $licenseFiles[0]
    $licenseHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $licenseFile.FullName).Hash.ToLowerInvariant()
    if ($licenseHash -ne $dep.LicenseHash) {
        throw "Hash lisensi $($dep.Path) tidak sesuai: $licenseHash"
    }
    $licenseText = Get-Content -LiteralPath $licenseFile.FullName -Raw
    foreach ($marker in $dep.Markers) {
        if ($licenseText -notlike ('*' + $marker + '*')) {
            throw "Teks lisensi $($dep.Path) tidak memuat penanda: $marker"
        }
    }
}

Write-Host "Rantai pasok terverifikasi: $($expected.Count) modul langsung, hash go.sum, hash lisensi dan batas impor sesuai."
