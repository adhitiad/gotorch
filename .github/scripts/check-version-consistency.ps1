# Memvalidasi bahwa file VERSION adalah satu-satunya sumber kebenaran versi
# dan semua cerminannya (gotorch.Version, Makefile, BASE_REF, path modul,
# dan tag yang diminta secara eksplisit) konsisten terhadapnya.
# Lihat docs/release/VERSIONING.md untuk kebijakan lengkapnya.
param(
    [string]$SourceRoot = '',
    [string]$Tag = ''
)

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($SourceRoot)) {
    $root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
} else {
    $root = (Resolve-Path -LiteralPath $SourceRoot).Path
}

$problems = New-Object 'System.Collections.Generic.List[string]'
function Add-Problem {
    param([string]$Message)
    $problems.Add($Message)
}

# SemVer 2.0.0 tanpa build metadata. Build metadata sengaja tidak dipakai
# dalam identitas versi repository ini (lihat VERSIONING.md).
$semVerPattern = '^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-((?:0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*))*))?$'

function Parse-SemVer {
    param([string]$Text)
    if ($Text -notmatch $semVerPattern) {
        return $null
    }
    $pre = @()
    if (-not [string]::IsNullOrWhiteSpace($Matches[4])) {
        $pre = @($Matches[4] -split '\.')
    }
    return @{
        Major = [int64]$Matches[1]
        Minor = [int64]$Matches[2]
        Patch = [int64]$Matches[3]
        Pre   = $pre
        Text  = $Text
    }
}

function Compare-Core {
    param($A, $B)
    foreach ($field in @('Major', 'Minor', 'Patch')) {
        if ($A[$field] -lt $B[$field]) { return -1 }
        if ($A[$field] -gt $B[$field]) { return 1 }
    }
    return 0
}

function Compare-SemVer {
    param($A, $B)
    $core = Compare-Core $A $B
    if ($core -ne 0) { return $core }
    $aPre = @($A.Pre)
    $bPre = @($B.Pre)
    if ($aPre.Count -eq 0 -and $bPre.Count -eq 0) { return 0 }
    if ($aPre.Count -eq 0) { return 1 }
    if ($bPre.Count -eq 0) { return -1 }
    $min = [Math]::Min($aPre.Count, $bPre.Count)
    for ($i = 0; $i -lt $min; $i++) {
        $x = [string]$aPre[$i]
        $y = [string]$bPre[$i]
        if ($x -eq $y) { continue }
        $xNum = $x -match '^[0-9]+$'
        $yNum = $y -match '^[0-9]+$'
        if ($xNum -and $yNum) {
            if ([int64]$x -lt [int64]$y) { return -1 }
            return 1
        }
        if ($xNum) { return -1 }
        if ($yNum) { return 1 }
        $cmp = [string]::CompareOrdinal($x, $y)
        if ($cmp -lt 0) { return -1 }
        return 1
    }
    if ($aPre.Count -eq $bPre.Count) { return 0 }
    if ($aPre.Count -lt $bPre.Count) { return -1 }
    return 1
}

function Test-DevForm {
    param($Parsed)
    return (@($Parsed.Pre).Count -eq 1 -and @($Parsed.Pre)[0] -eq 'dev')
}

# --- VERSION: satu-satunya sumber kebenaran -------------------------------
$versionPath = Join-Path $root 'VERSION'
$versionText = ''
$versionParsed = $null
if (-not (Test-Path -LiteralPath $versionPath)) {
    Add-Problem 'File VERSION tidak ditemukan; VERSION adalah satu-satunya sumber kebenaran versi.'
} else {
    $raw = (Get-Content -LiteralPath $versionPath -Raw)
    $versionText = $raw.Trim()
    if ($versionText -match "`n" -or $versionText -match "`r") {
        Add-Problem 'File VERSION harus berisi tepat satu baris versi.'
    }
    if ($versionText.StartsWith('v')) {
        Add-Problem "Isi VERSION '$versionText' tidak boleh memiliki prefix 'v'; prefix hanya untuk Git tag."
    }
    if ($versionText -match '\+') {
        Add-Problem "Isi VERSION '$versionText' tidak boleh memiliki build metadata; repository ini tidak memakai build metadata dalam identitas versi."
    }
    $versionParsed = Parse-SemVer $versionText
    if ($null -eq $versionParsed) {
        Add-Problem "Isi VERSION '$versionText' bukan SemVer 2.0.0 yang valid (MAJOR.MINOR.PATCH[-prerelease], tanpa nol di depan)."
    }
}

# --- Cerminan di gotorch.go ----------------------------------------------
$sourcePath = Join-Path $root 'gotorch.go'
if (-not (Test-Path -LiteralPath $sourcePath)) {
    Add-Problem 'gotorch.go tidak ditemukan.'
} else {
    $source = Get-Content -LiteralPath $sourcePath -Raw
    if ($source -notmatch '(?m)^const Version = "(?<value>[^"]+)"') {
        Add-Problem 'gotorch.go tidak memiliki konstanta Version.'
    } elseif ($null -ne $versionParsed -and $Matches['value'] -ne $versionText) {
        Add-Problem "gotorch.Version '$($Matches['value'])' tidak sama dengan isi VERSION '$versionText'."
    }
}

# --- Cerminan di Makefile dan BASE_REF ------------------------------------
$makeText = ''
$baseParsed = $null
$makePath = Join-Path $root 'Makefile'
if (-not (Test-Path -LiteralPath $makePath)) {
    Add-Problem 'Makefile tidak ditemukan.'
} else {
    $makeText = Get-Content -LiteralPath $makePath -Raw
    if ($makeText -notmatch '(?m)^VERSION \?= (?<value>\S+)\s*$') {
        Add-Problem 'Makefile tidak memiliki baris VERSION ?= <versi>.'
    } elseif ($null -ne $versionParsed -and $Matches['value'] -ne $versionText) {
        Add-Problem "Makefile VERSION '$($Matches['value'])' tidak sama dengan isi VERSION '$versionText'."
    }
    if ($makeText -notmatch '(?m)^BASE_REF \?= (?<value>\S+)\s*$') {
        Add-Problem 'Makefile tidak memiliki baris BASE_REF ?= <tag>.'
    } else {
        $baseRef = $Matches['value']
        if ($baseRef -notmatch '^v(?<v>.+)$') {
            Add-Problem "BASE_REF '$baseRef' harus berupa tag dengan prefix 'v' (mis. v0.2.6)."
        } else {
            $baseText = $Matches['v']
            if ($baseText -match '\+') {
                Add-Problem "BASE_REF '$baseRef' tidak boleh memiliki build metadata."
            }
            $baseParsed = Parse-SemVer $baseText
            if ($null -eq $baseParsed) {
                Add-Problem "BASE_REF '$baseRef' bukan tag SemVer yang valid."
            } elseif ($null -ne $versionParsed) {
                if ((Compare-Core $baseParsed $versionParsed) -gt 0) {
                    Add-Problem "Inti BASE_REF '$baseRef' lebih besar dari inti VERSION '$versionText'; BASE_REF adalah tag rilis terakhir yang didukung dan tidak boleh melampaui versi sumber."
                }
            }
        }
    }
}

# --- Path modul terhadap major version ------------------------------------
$goModPath = Join-Path $root 'go.mod'
if (-not (Test-Path -LiteralPath $goModPath)) {
    Add-Problem 'go.mod tidak ditemukan.'
} else {
    $goMod = Get-Content -LiteralPath $goModPath -Raw
    if ($goMod -notmatch '(?m)^module (?<path>\S+)\s*$') {
        Add-Problem 'go.mod tidak memiliki direktif module.'
    } elseif ($null -ne $versionParsed) {
        $modulePath = $Matches['path']
        if ($versionParsed.Major -ge 2) {
            $expected = "github.com/adhitiad/gotorch/v$($versionParsed.Major)"
        } else {
            $expected = 'github.com/adhitiad/gotorch'
        }
        if ($modulePath -ne $expected) {
            Add-Problem "Path modul '$modulePath' tidak sesuai untuk major $($versionParsed.Major); yang diharapkan '$expected' (major v0/v1 tanpa suffix, v2 ke atas wajib /vN)."
        }
    }
}

# --- Tag yang diminta (jalur rilis) ---------------------------------------
if (-not [string]::IsNullOrWhiteSpace($Tag)) {
    if ($Tag -notmatch '^v(?<v>.+)$') {
        Add-Problem "Tag '$Tag' harus memiliki prefix 'v'."
    } else {
        $tagText = $Matches['v']
        if ($tagText -match '\+') {
            Add-Problem "Tag '$Tag' tidak boleh memiliki build metadata."
        }
        $tagParsed = Parse-SemVer $tagText
        if ($null -eq $tagParsed) {
            Add-Problem "Tag '$Tag' bukan SemVer yang valid."
        } else {
            if ($null -ne $versionParsed) {
                if (Test-DevForm $versionParsed) {
                    Add-Problem "VERSION '$versionText' masih berbentuk development (-dev) dan tidak boleh ditag; tetapkan bentuk rilis yang tepat pada commit persiapan rilis."
                }
                if ($tagText -ne $versionText) {
                    Add-Problem "Tag '$Tag' tidak sama dengan isi VERSION '$versionText'."
                }
                if ($null -ne $baseParsed -and (Compare-SemVer $tagParsed $baseParsed) -le 0) {
                    Add-Problem "Tag '$Tag' tidak lebih besar dari BASE_REF; nomor versi yang sudah terpublikasi tidak boleh dipakai ulang dan rilis baru harus melebihi rilis terakhir yang didukung."
                }
            }
        }
    }
}

if ($problems.Count -gt 0) {
    Write-Host "Konsistensi versi gagal dengan $($problems.Count) masalah:"
    $problems | ForEach-Object { Write-Host "  - $_" }
    throw "Konsistensi versi gagal; lihat daftar masalah di atas. VERSION adalah satu-satunya sumber kebenaran."
}

$form = 'rilis/prarilis'
if ($null -ne $versionParsed -and (Test-DevForm $versionParsed)) {
    $form = 'development'
}
Write-Host "Konsistensi versi lulus: VERSION=$versionText ($form), BASE_REF terpasang, path modul sesuai major."
if (-not [string]::IsNullOrWhiteSpace($Tag)) {
    Write-Host "Tag '$Tag' valid terhadap VERSION dan urutan SemVer."
}
