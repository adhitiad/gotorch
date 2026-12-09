# Validasi release terpadu: format tag, annotated+signature+trusted signer,
# konsistensi VERSION/gotorch.Version/Makefile/module path, identitas target
# commit (ada, sama dengan SHA ekspektasi workflow, berasal dari branch yang
# diizinkan, tidak berubah selama validasi), dan working tree bersih.
# Kegagalan salah satu pemeriksaan bersifat fail-closed: script melempar
# pengecualian sehingga job workflow berhenti sebelum fase pengujian,
# build, atau publikasi berikutnya. Kebijakan: docs/release/RELEASE_VALIDATION.md.
param(
    [string]$Tag = '',
    [string]$ExpectedSha = '',
    [string]$AllowedBranch = 'main',
    [string]$SourceRoot = '',
    [string]$GitHubOutputFile = ''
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

function Invoke-GitCapture {
    param([string[]]$GitArgs)
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $out = (& git -C $root @GitArgs 2>&1 | Out-String)
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevPref
    if ($null -eq $out) { $out = '' }
    return @{ ExitCode = $code; Text = $out }
}

if ([string]::IsNullOrWhiteSpace($Tag)) {
    $Tag = $env:GITHUB_REF_NAME
}
if ([string]::IsNullOrWhiteSpace($ExpectedSha)) {
    $ExpectedSha = $env:GITHUB_SHA
}

# --- 1. Format tag ---------------------------------------------------------
$tagVersion = ''
$semVerPattern = '^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-((?:0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*))*))?$'
if ([string]::IsNullOrWhiteSpace($Tag)) {
    Add-Problem 'Tag rilis tidak diberikan; teruskan -Tag atau jalankan dari workflow tag.'
} elseif ($Tag -notmatch '^v(?<v>.+)$') {
    Add-Problem "Tag '$Tag' tidak memiliki prefix 'v' yang wajib."
} else {
    $tagVersion = $Matches['v']
    if ($tagVersion -match '\+') {
        Add-Problem "Tag '$Tag' memiliki build metadata; identitas versi repository ini tidak memakai build metadata."
    }
    if ($tagVersion -notmatch $semVerPattern) {
        Add-Problem "Tag '$Tag' bukan SemVer 2.0.0 yang valid."
    }
}

# --- 2. Annotated + signature + trusted signer ----------------------------
try {
    & (Join-Path $PSScriptRoot 'verify-tag-signature.ps1') -Tag $Tag -SourceRoot $root
} catch {
    Add-Problem "Pemeriksaan annotated/signature/trusted signer gagal: $($_.Exception.Message)"
}

# --- 3. VERSION, gotorch.Version, Makefile, module path, urutan -----------
try {
    & (Join-Path $PSScriptRoot 'check-version-consistency.ps1') -SourceRoot $root -Tag $Tag
} catch {
    Add-Problem "Pemeriksaan konsistensi versi gagal: $($_.Exception.Message)"
}

# --- 4. Identitas target commit -------------------------------------------
$resolvedSha = ''
$headSha = ''
if (-not [string]::IsNullOrWhiteSpace($Tag)) {
    $resolve = Invoke-GitCapture @('rev-parse', "refs/tags/$Tag^{commit}")
    if ($resolve.ExitCode -ne 0) {
        Add-Problem "Tag '$Tag' tidak menunjuk ke commit yang tersedia di repository."
    } else {
        $resolvedSha = $resolve.Text.Trim()
        if ($resolvedSha -notmatch '^[0-9a-f]{40}$') {
            Add-Problem "Resolusi tag '$Tag' tidak menghasilkan SHA commit penuh: '$resolvedSha'."
            $resolvedSha = ''
        }
    }

    $headResult = Invoke-GitCapture @('rev-parse', 'HEAD')
    if ($headResult.ExitCode -eq 0) {
        $headSha = $headResult.Text.Trim()
    }

    if ($resolvedSha -ne '') {
        if (-not [string]::IsNullOrWhiteSpace($ExpectedSha)) {
            if ($ExpectedSha -notmatch '^[0-9a-f]{40}$') {
                Add-Problem "ExpectedSha '$ExpectedSha' bukan SHA commit penuh (40 hex)."
            } elseif ($ExpectedSha -ne $resolvedSha) {
                Add-Problem "Target commit tag '$Tag' ($resolvedSha) tidak sama dengan ExpectedSha workflow ($ExpectedSha)."
            }
            if ($headSha -ne $ExpectedSha) {
                Add-Problem "HEAD checkout ($headSha) tidak sama dengan ExpectedSha workflow ($ExpectedSha); source yang dibangun bukan target commit."
            }
        }
        if ($headSha -ne '' -and $headSha -ne $resolvedSha) {
            Add-Problem "HEAD checkout ($headSha) tidak sama dengan commit target tag '$Tag' ($resolvedSha)."
        }

        $exists = Invoke-GitCapture @('cat-file', '-e', "$resolvedSha^{commit}")
        if ($exists.ExitCode -ne 0) {
            Add-Problem "Commit target $resolvedSha tidak tersedia sebagai objek di repository."
        }

        $branchRef = "origin/$AllowedBranch"
        $refCheck = Invoke-GitCapture @('rev-parse', '--verify', '--quiet', $branchRef)
        if ($refCheck.ExitCode -ne 0) {
            $fetch = Invoke-GitCapture @('fetch', '--no-tags', 'origin', $AllowedBranch)
            if ($fetch.ExitCode -ne 0) {
                Add-Problem "Tidak dapat mengambil ref $branchRef untuk memeriksa asal branch commit (fail-closed)."
            }
        }
        $refCheck2 = Invoke-GitCapture @('rev-parse', '--verify', '--quiet', $branchRef)
        if ($refCheck2.ExitCode -eq 0) {
            $ancestor = Invoke-GitCapture @('merge-base', '--is-ancestor', $resolvedSha, $branchRef)
            if ($ancestor.ExitCode -ne 0) {
                Add-Problem "Commit target $resolvedSha tidak berasal dari branch yang diizinkan '$AllowedBranch' (bukan ancestor $branchRef)."
            }
        } elseif ($problems -notcontains "Tidak dapat mengambil ref $branchRef untuk memeriksa asal branch commit (fail-closed).") {
            Add-Problem "Ref $branchRef tidak tersedia langsung maupun setelah fetch; asal branch commit tidak dapat diverifikasi (fail-closed)."
        }
    }
}

# --- 5. Working tree bersih -------------------------------------------------
$status = Invoke-GitCapture @('status', '--porcelain')
if ($status.ExitCode -ne 0) {
    Add-Problem 'git status gagal dijalankan; kebersihan working tree tidak dapat diverifikasi (fail-closed).'
} elseif (-not [string]::IsNullOrWhiteSpace($status.Text.Trim())) {
    $firstLines = (($status.Text.Trim() -split "`n") | Select-Object -First 5) -join '; '
    Add-Problem "Working tree tidak bersih; source yang dibangun dapat berbeda dari target commit. Perubahan: $firstLines"
}

# --- 6. Commit tidak berubah selama validasi --------------------------------
if ($resolvedSha -ne '' -and -not [string]::IsNullOrWhiteSpace($Tag)) {
    $reResolve = Invoke-GitCapture @('rev-parse', "refs/tags/$Tag^{commit}")
    $reHead = Invoke-GitCapture @('rev-parse', 'HEAD')
    if ($reResolve.ExitCode -ne 0 -or $reResolve.Text.Trim() -ne $resolvedSha) {
        Add-Problem 'Target commit tag berubah selama validasi berjalan; validasi dibatalkan (fail-closed).'
    }
    if ($reHead.ExitCode -ne 0 -or $reHead.Text.Trim() -ne $headSha) {
        Add-Problem 'HEAD berubah selama validasi berjalan; validasi dibatalkan (fail-closed).'
    }
}

if ($problems.Count -gt 0) {
    Write-Host "Validasi release gagal dengan $($problems.Count) masalah:"
    $problems | ForEach-Object { Write-Host "  - $_" }
    throw "Validasi release untuk tag '$Tag' gagal; publikasi ditolak. Lihat docs/release/RELEASE_VALIDATION.md."
}

Write-Host "Validasi release lulus: tag=$Tag version=$tagVersion commit=$resolvedSha allowedBranch=$AllowedBranch"

if (-not [string]::IsNullOrWhiteSpace($GitHubOutputFile)) {
    $lines = "commit=$resolvedSha`nversion=$tagVersion`ntag=$Tag`n"
    [System.IO.File]::AppendAllText($GitHubOutputFile, $lines, (New-Object System.Text.UTF8Encoding($false)))
}
