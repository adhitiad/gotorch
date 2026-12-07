# Skrip pembuat artifact rilis GoTorch beserta checksum SHA-256.
param(
    [Parameter(Mandatory = $true)][string]$OutputDir,
    [string]$Version = '',
    [string]$Commit = '',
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

function Write-LinesUtf8 {
    param([string]$Path, [string[]]$Lines)
    $text = ($Lines -join "`n") + "`n"
    [System.IO.File]::WriteAllText($Path, $text, (New-Object System.Text.UTF8Encoding($false)))
}

if (-not $AllowDirty) {
    $status = @(& git status --porcelain)
    if ($LASTEXITCODE -ne 0) {
        throw 'git status gagal dijalankan.'
    }
    if ($status.Count -gt 0) {
        throw 'Worktree tidak bersih. Gunakan -AllowDirty hanya untuk uji lokal.'
    }
}

$source = Get-Content -LiteralPath 'gotorch.go' -Raw
if ($source -notmatch '(?m)^const Version = "(?<value>[^"]+)"') {
    throw 'gotorch.go tidak memiliki konstanta Version.'
}
$sourceVersion = $Matches['value']
if ([string]::IsNullOrWhiteSpace($Version)) {
    $version = $sourceVersion
} else {
    $version = $Version -replace '^v', ''
}
if ($version -notmatch '^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$') {
    throw "Version '$Version' bukan SemVer yang valid."
}
if ($version -ne $sourceVersion) {
    throw "Versi source $sourceVersion tidak cocok dengan tag $version."
}
$tag = 'v' + $version

if ([string]::IsNullOrWhiteSpace($Commit)) {
    $Commit = (& git rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw 'git rev-parse HEAD gagal dijalankan.'
    }
}
if ($Commit -notmatch '^[0-9a-f]{7,40}$') {
    throw "Commit '$Commit' bukan hash Git yang valid."
}

$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
New-Item -ItemType Directory -Path $output -Force | Out-Null
$goVersion = (& go env GOVERSION).Trim()
if ($LASTEXITCODE -ne 0) {
    throw 'go env GOVERSION gagal dijalankan.'
}

$targets = @(
    [pscustomobject]@{ OS = 'windows'; Arch = 'amd64' },
    [pscustomobject]@{ OS = 'linux'; Arch = 'amd64' },
    [pscustomobject]@{ OS = 'linux'; Arch = 'arm64' }
)

$artifacts = @()
$previousCGO = $env:CGO_ENABLED
$previousGOOS = $env:GOOS
$previousGOARCH = $env:GOARCH
try {
    foreach ($target in $targets) {
        $env:CGO_ENABLED = '0'
        $env:GOOS = $target.OS
        $env:GOARCH = $target.Arch

        $relativeDir = 'bin/' + $target.OS + '-' + $target.Arch
        $targetDir = Join-Path $output ($relativeDir.Replace('/', [System.IO.Path]::DirectorySeparatorChar))
        New-Item -ItemType Directory -Path $targetDir -Force | Out-Null

        foreach ($directory in Get-ChildItem -LiteralPath (Join-Path $root 'cmd') -Directory) {
            if (-not (Test-Path -LiteralPath (Join-Path $directory.FullName 'main.go'))) {
                continue
            }
            $extension = if ($target.OS -eq 'windows') { '.exe' } else { '' }
            $fileName = $directory.Name + $extension
            $binary = Join-Path $targetDir $fileName
            & go build -trimpath -buildvcs=false -o $binary ('./cmd/' + $directory.Name)
            if ($LASTEXITCODE -ne 0) {
                throw ("Build " + $target.OS + "/" + $target.Arch + " untuk cmd/" + $directory.Name + " gagal.")
            }
            if (-not (Test-Path -LiteralPath $binary)) {
                throw ("Binary tidak dibuat: $binary")
            }
            $artifacts += [pscustomobject]@{
                path      = $relativeDir + '/' + $fileName
                target    = $target.OS + '/' + $target.Arch
                component = $directory.Name
                sha256    = (Get-FileHash -Algorithm SHA256 -LiteralPath $binary).Hash.ToLowerInvariant()
                bytes     = (Get-Item -LiteralPath $binary).Length
            }
        }
    }
} finally {
    Restore-EnvVar 'CGO_ENABLED' $previousCGO
    Restore-EnvVar 'GOOS' $previousGOOS
    Restore-EnvVar 'GOARCH' $previousGOARCH
}

if ($artifacts.Count -eq 0) {
    throw 'Tidak ada artifact yang dibuat.'
}

$tracked = @(& git ls-files)
if ($LASTEXITCODE -ne 0) {
    throw 'git ls-files gagal dijalankan.'
}
$sourceLines = @()
foreach ($file in ($tracked | Sort-Object)) {
    $fullPath = Join-Path $root ($file.Replace('/', [System.IO.Path]::DirectorySeparatorChar))
    if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
        continue
    }
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $fullPath).Hash.ToLowerInvariant()
    $sourceLines += $hash + '  ' + $file.Replace('\', '/')
}
if ($sourceLines.Count -eq 0) {
    throw 'Tidak ada file sumber yang dapat di-hash.'
}

$sourceSumsPath = Join-Path $output 'SOURCE_SHA256SUMS'
Write-LinesUtf8 $sourceSumsPath $sourceLines

$sbomPath = Join-Path $output 'sbom.spdx.json'
& (Join-Path $PSScriptRoot 'generate-sbom.ps1') -OutputPath $sbomPath -Version $version -Commit $Commit
if (-not (Test-Path -LiteralPath $sbomPath -PathType Leaf)) {
    throw 'SBOM tidak dibuat.'
}
$sbomHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $sbomPath).Hash.ToLowerInvariant()

$checksumLines = @()
foreach ($artifact in ($artifacts | Sort-Object path)) {
    $checksumLines += $artifact.sha256 + '  ' + $artifact.path
}
$sourceHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $sourceSumsPath).Hash.ToLowerInvariant()
$checksumLines += $sourceHash + '  SOURCE_SHA256SUMS'
$checksumLines += $sbomHash + '  sbom.spdx.json'
$checksumLines = @($checksumLines | Sort-Object { ($_ -split '  ', 2)[1] })
Write-LinesUtf8 (Join-Path $output 'SHA256SUMS') $checksumLines

$manifest = [ordered]@{
    version           = $version
    tag               = $tag
    commit            = $Commit
    go_version        = $goVersion
    generated_utc     = (Get-Date).ToUniversalTime().ToString('o')
    targets           = @($targets | ForEach-Object { $_.OS + '/' + $_.Arch })
    source_checksums  = 'SOURCE_SHA256SUMS'
    checksums         = 'SHA256SUMS'
    sbom              = 'sbom.spdx.json'
    sbom_sha256       = $sbomHash
    artifacts         = @($artifacts | Sort-Object path)
}
$manifestPath = Join-Path $output 'manifest.json'
[System.IO.File]::WriteAllText(
    $manifestPath,
    (($manifest | ConvertTo-Json -Depth 6) + "`n"),
    (New-Object System.Text.UTF8Encoding($false)))

$readme = @'
# Release artifacts

`SHA256SUMS` covers every built command binary, `SOURCE_SHA256SUMS` and `sbom.spdx.json`.
`manifest.json` records the tag, commit, Go version, targets and artifact metadata.
`sbom.spdx.json` is an SPDX inventory of the module graph for this tag; it is metadata, not a signature. Verify integrity with `SHA256SUMS` as below.

Verify the checksums on Linux or macOS with:

```bash
sha256sum -c SHA256SUMS
```

Verify one artifact on Windows with:

```powershell
(Get-FileHash -Algorithm SHA256 .\bin\windows-amd64\gotorch.exe).Hash.ToLowerInvariant()
```

The release workflow builds with `CGO_ENABLED=0`, `-trimpath` and `-buildvcs=false`.
Each binary is named by its command, operating system and architecture.
'@
[System.IO.File]::WriteAllText(
    (Join-Path $output 'README.md'),
    ($readme + "`n"),
    (New-Object System.Text.UTF8Encoding($false)))

Write-Host "Artifact rilis untuk $tag ditulis ke $output"
