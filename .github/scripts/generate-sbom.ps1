# Menghasilkan SBOM SPDX JSON untuk modul GoTorch dari inventaris `go list -m`.
# SBOM adalah inventaris komponen (bukan tanda tangan); integritas artefak
# tetap diverifikasi lewat SHA256SUMS dan manifest.json.
param(
    [Parameter(Mandatory = $true)][string]$OutputPath,
    [string]$Version = '',
    [string]$Commit = ''
)

$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root

function ConvertTo-SpdxId {
    param([string]$Name)
    return 'SPDXRef-Package-' + ($Name -replace '[^A-Za-z0-9.-]', '-')
}

# Lisensi dicatat eksplisit per modul dan harus tetap sinkron dengan
# docs/public/guides/DEPENDENCIES.md; modul tak dikenal menjadi NOASSERTION
# (kegagalan allowlist ditangani verify-supply-chain.ps1, bukan di sini).
$licenseByModule = @{
    'github.com/adhitiad/gotorch' = 'MIT'
    'github.com/ebitengine/purego' = 'Apache-2.0'
    'golang.org/x/sys' = 'BSD-3-Clause'
}

if ([string]::IsNullOrWhiteSpace($Version)) {
    $source = Get-Content -LiteralPath 'gotorch.go' -Raw
    if ($source -notmatch '(?m)^const Version = "(?<value>[^"]+)"') {
        throw 'gotorch.go tidak memiliki konstanta Version.'
    }
    $Version = $Matches['value']
}
$Version = $Version -replace '^v', ''
if ($Version -notmatch '^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$') {
    throw "Version '$Version' bukan SemVer yang valid."
}

if ([string]::IsNullOrWhiteSpace($Commit)) {
    $Commit = (& git rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw 'git rev-parse HEAD gagal dijalankan.'
    }
}
if ($Commit -notmatch '^[0-9a-f]{7,40}$') {
    throw "Commit '$Commit' bukan hash Git yang valid."
}

$lines = @(& go list -m -f '{{.Path}}|{{.Version}}|{{.Sum}}' all)
if ($LASTEXITCODE -ne 0) {
    throw 'go list -m gagal dijalankan.'
}
if ($lines.Count -eq 0) {
    throw 'Inventaris modul kosong.'
}

$mainModule = $lines[0] -split '\|'
$mainPath = $mainModule[0]
$packages = @()
$relationships = @()
$mainId = ConvertTo-SpdxId $mainPath
$packages += [ordered]@{
    name                = $mainPath
    SPDXID              = $mainId
    versionInfo         = $Version
    downloadLocation    = 'https://github.com/adhitiad/gotorch'
    filesAnalyzed       = $false
    licenseConcluded    = $licenseByModule[$mainPath]
    licenseInfoFromFiles = @($licenseByModule[$mainPath])
    externalRefs        = @(@{ referenceCategory = 'PACKAGE-MANAGER'; referenceType = 'purl'; referenceLocator = "pkg:golang/$mainPath@$Version" })
}
$relationships += @{ spdxElementId = 'SPDXRef-DOCUMENT'; relationshipType = 'DESCRIBES'; relatedSpdxElement = $mainId }

foreach ($line in $lines[1..($lines.Count - 1)]) {
    $parts = $line -split '\|'
    $path = $parts[0]
    $modVersion = $parts[1]
    $id = ConvertTo-SpdxId $path
    $license = 'NOASSERTION'
    if ($licenseByModule.ContainsKey($path)) {
        $license = $licenseByModule[$path]
    }
    $packages += [ordered]@{
        name                 = $path
        SPDXID               = $id
        versionInfo          = $modVersion
        downloadLocation     = 'NOASSERTION'
        filesAnalyzed        = $false
        licenseConcluded     = $license
        licenseInfoFromFiles = @($license)
        externalRefs         = @(@{ referenceCategory = 'PACKAGE-MANAGER'; referenceType = 'purl'; referenceLocator = "pkg:golang/$path@$modVersion" })
    }
    $relationships += @{ spdxElementId = $mainId; relationshipType = 'DEPENDS_ON'; relatedSpdxElement = $id }
}

$document = [ordered]@{
    SPDXID            = 'SPDXRef-DOCUMENT'
    spdxVersion       = 'SPDX-2.3'
    name              = "gotorch-$Version"
    documentNamespace = "https://github.com/adhitiad/gotorch/releases/v$Version/sbom.spdx.json#$Commit"
    creationInfo      = [ordered]@{
        created  = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
        creators = @('Tool: gotorch-generate-sbom')
    }
    dataLicense       = 'CC0-1.0'
    packages          = $packages
    relationships     = $relationships
}

$fullPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputPath)
$parent = Split-Path -Parent $fullPath
if ($parent) {
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
}
[System.IO.File]::WriteAllText(
    $fullPath,
    (($document | ConvertTo-Json -Depth 10) + "`n"),
    (New-Object System.Text.UTF8Encoding($false)))

Write-Host "SBOM ditulis ke $fullPath ($($packages.Count) paket)."
