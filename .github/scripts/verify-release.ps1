# Skrip verifikasi rilis GoTorch untuk satu target native.
param(
    [string]$GOOS = '',
    [string]$GOARCH = '',
    [switch]$AllowDirty
)

$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root

function Restore-EnvVar {
    param([string]$Name, [string]$Value)
    if ($null -eq $Value) {
        Remove-Item -Path ("Env:" + $Name) -ErrorAction SilentlyContinue
    } else {
        Set-Item -Path ("Env:" + $Name) -Value $Value
    }
}

if (-not $AllowDirty) {
    $status = @(& git status --porcelain)
    if ($LASTEXITCODE -ne 0) {
        throw 'git status gagal dijalankan.'
    }
    if ($status.Count -gt 0) {
        throw 'Worktree tidak bersih. Gunakan -AllowDirty hanya untuk verifikasi lokal.'
    }
}

$goMod = Get-Content -LiteralPath 'go.mod' -Raw
if ($goMod -notmatch '(?m)^go\s+(?<version>\d+\.\d+\.\d+)\s*$') {
    throw 'go.mod tidak memiliki versi Go yang valid.'
}
$expectedGoVersion = 'go' + $Matches['version']
$actualGoVersion = (& go env GOVERSION).Trim()
if ($LASTEXITCODE -ne 0) {
    throw 'go env GOVERSION gagal dijalankan.'
}
if ($actualGoVersion -ne $expectedGoVersion) {
    throw "Versi Go $actualGoVersion tidak cocok dengan go.mod ($expectedGoVersion)."
}

if ([string]::IsNullOrWhiteSpace($GOOS)) {
    $GOOS = (& go env GOOS).Trim()
}
if ([string]::IsNullOrWhiteSpace($GOARCH)) {
    $GOARCH = (& go env GOARCH).Trim()
}
$actualOS = (& go env GOOS).Trim()
$actualArch = (& go env GOARCH).Trim()
if ($actualOS -ne $GOOS -or $actualArch -ne $GOARCH) {
    throw "Target $GOOS/$GOARCH tidak sesuai dengan toolchain $actualOS/$actualArch."
}

$source = Get-Content -LiteralPath 'gotorch.go' -Raw
if ($source -notmatch '(?m)^const Version = "(?<value>[^"]+)"') {
    throw 'gotorch.go tidak memiliki konstanta Version.'
}
$version = $Matches['value']
if ($version -notmatch '^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$') {
    throw "Version '$version' bukan SemVer yang valid."
}

$goFiles = @(Get-ChildItem -LiteralPath $root -Recurse -File -Filter '*.go' |
    Where-Object { $_.FullName -notmatch '([\\/])\.git([\\/])' } |
    ForEach-Object { $_.FullName })
if ($goFiles.Count -gt 0) {
    $unformatted = @(& gofmt -l @goFiles)
    if ($LASTEXITCODE -ne 0) {
        throw 'gofmt gagal dijalankan.'
    }
    if ($unformatted.Count -gt 0) {
        throw ("File Go belum diformat:`n" + ($unformatted -join "`n"))
    }
}

Write-Host "Memverifikasi $GOOS/$GOARCH dengan $actualGoVersion dan versi $version."

& go list ./...
if ($LASTEXITCODE -ne 0) {
    throw 'go list ./... gagal.'
}
& go test ./... -count=1
if ($LASTEXITCODE -ne 0) {
    throw 'go test ./... gagal.'
}
& go vet ./...
if ($LASTEXITCODE -ne 0) {
    throw 'go vet ./... gagal.'
}

# Suite compiler wajib: matriks kompatibilitas terhadap kode, sesi runtime,
# corpus compiled-vs-eager, cache semantik, dan planner.
& go test ./src/compiler/ ./src/compute/ ./src/profiler/ ./src/runtime/ -count=1
if ($LASTEXITCODE -ne 0) {
    throw 'required compiler tests gagal.'
}

. (Join-Path $PSScriptRoot 'verify-supply-chain.ps1') -AllowDirty:$AllowDirty

if ($GOOS -eq 'linux') {
    & go test -race ./... -count=1
    if ($LASTEXITCODE -ne 0) {
        throw 'go test -race ./... gagal.'
    }
} else {
    Write-Host 'Race test dilewati pada target non-Linux; runner Linux menjalankannya.'
}

$tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ('gotorch-release-verify-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempDir | Out-Null
$previousCGO = $env:CGO_ENABLED
$previousGOOS = $env:GOOS
$previousGOARCH = $env:GOARCH
try {
    $env:CGO_ENABLED = '0'
    $env:GOOS = $GOOS
    $env:GOARCH = $GOARCH

    & go build -trimpath ./...
    if ($LASTEXITCODE -ne 0) {
        throw 'go build -trimpath ./... gagal.'
    }

    foreach ($directory in Get-ChildItem -LiteralPath (Join-Path $root 'cmd') -Directory) {
        if (-not (Test-Path -LiteralPath (Join-Path $directory.FullName 'main.go'))) {
            continue
        }
        $extension = if ($GOOS -eq 'windows') { '.exe' } else { '' }
        $binary = Join-Path $tempDir ($directory.Name + '-' + $GOOS + '-' + $GOARCH + $extension)
        & go build -trimpath -buildvcs=false -o $binary ('./cmd/' + $directory.Name)
        if ($LASTEXITCODE -ne 0) {
            throw ("Build cmd/" + $directory.Name + " gagal.")
        }
        if (-not (Test-Path -LiteralPath $binary)) {
            throw ("Binary tidak dibuat: $binary")
        }
    }

    foreach ($example in @('inference', 'training', 'distributed')) {
        & go run ./cmd/examples $example
        if ($LASTEXITCODE -ne 0) {
            throw ("Contoh $example gagal dijalankan.")
        }
    }
} finally {
    Restore-EnvVar 'CGO_ENABLED' $previousCGO
    Restore-EnvVar 'GOOS' $previousGOOS
    Restore-EnvVar 'GOARCH' $previousGOARCH
    if (Test-Path -LiteralPath $tempDir) {
        Remove-Item -LiteralPath $tempDir -Recurse -Force
    }
}

Write-Host "Verifikasi rilis $GOOS/$GOARCH lulus."
