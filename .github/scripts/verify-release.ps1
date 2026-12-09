# Skrip verifikasi rilis GoTorch untuk satu target native.
param(
    [string]$GOOS = '',
    [string]$GOARCH = '',
    [switch]$AllowDirty,
    [switch]$PreflightOnly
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
$goDirective = [regex]::Match($goMod, '(?m)^go\s+(?<version>\d+\.\d+(?:\.\d+)?)\s*$')
if (-not $goDirective.Success) {
    throw 'go.mod tidak memiliki direktif versi Go yang valid.'
}

$requiredGoVersionText = $goDirective.Groups['version'].Value
if (($requiredGoVersionText.Split('.')).Count -eq 2) {
    $requiredGoVersionText += '.0'
}
$requiredGoVersion = [version]::Parse($requiredGoVersionText)

$actualGoVersion = (& go env GOVERSION).Trim()
if ($LASTEXITCODE -ne 0) {
    throw 'go env GOVERSION gagal dijalankan.'
}
$actualGoMatch = [regex]::Match($actualGoVersion, '^go(?<version>\d+\.\d+\.\d+)$')
if (-not $actualGoMatch.Success) {
    throw "Versi toolchain '$actualGoVersion' bukan versi Go final yang didukung untuk verifikasi rilis."
}
$actualGoVersionParsed = [version]::Parse($actualGoMatch.Groups['version'].Value)
if ($actualGoVersionParsed -lt $requiredGoVersion) {
    throw "Toolchain Go $actualGoVersion lebih lama dari minimum go.mod ($requiredGoVersionText)."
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

# VERSION adalah satu-satunya sumber kebenaran (lihat docs/release/VERSIONING.md).
& (Join-Path $PSScriptRoot 'check-version-consistency.ps1') -SourceRoot $root

& (Join-Path $PSScriptRoot 'verify-gofmt.ps1') -Root $root

Write-Host "Memverifikasi preflight $GOOS/$GOARCH dengan $actualGoVersion dan versi $version."
if ($PreflightOnly) {
    Write-Host 'Preflight verifikasi rilis lulus.'
    exit 0
}

Write-Host "Memulai verifikasi rilis penuh $GOOS/$GOARCH."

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
