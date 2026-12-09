# Harness uji skenario untuk validate-release-tag.ps1.
# Membuat clone temporer dari repository ini, lalu menjalankan validator
# terhadap tag signed asli (v0.2.5/v0.2.6 apa adanya di clone) dan terhadap
# varian cacat yang dibuat hanya di dalam clone: tanpa signature, lightweight,
# signer tak dikenal, format tag salah, tag != VERSION, konstanta menyimpang,
# module path menyimpang, working tree kotor, ExpectedSha salah, dan commit
# di luar branch yang diizinkan. Clone temporer selalu dihapus sesudahnya;
# tidak ada ref di repository asal yang diubah oleh harness ini.
$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$validator = Join-Path $PSScriptRoot 'validate-release-tag.ps1'
$tmpDir = Join-Path ([IO.Path]::GetTempPath()) ('gotorch-validate-tests-' + [guid]::NewGuid().ToString('N'))
$clone = Join-Path $tmpDir 'clone'
$results = New-Object 'System.Collections.Generic.List[string]'
$failures = 0

function Record-Case {
    param([string]$Name, [bool]$Pass, [string]$Detail)
    if ($Pass) {
        $line = "[PASS] $Name"
    } else {
        $line = "[FAIL] $Name :: $Detail"
    }
    $results.Add($line)
    Write-Host $line
}

function Invoke-Validator {
    param([string]$TagName, [string]$ExpectedSha = '')
    # Subprocess terpisah: output Write-Host dari script dan sub-scriptnya
    # hanya tertangkap lengkap bila validator berjalan sebagai proses
    # PowerShell tersendiri dengan stdout/stderr diredirect ke file.
    $caseLog = Join-Path $tmpDir ('case-' + [guid]::NewGuid().ToString('N') + '.log')
    $argList = @('-NoProfile', '-File', $validator, '-SourceRoot', $clone, '-Tag', $TagName)
    if (-not [string]::IsNullOrWhiteSpace($ExpectedSha)) {
        $argList += @('-ExpectedSha', $ExpectedSha)
    }
    $hostExe = (Get-Process -Id $PID).Path
    $proc = Start-Process -FilePath $hostExe -ArgumentList $argList -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $caseLog -RedirectStandardError "$caseLog.err"
    $text = ''
    if (Test-Path -LiteralPath $caseLog) { $text += (Get-Content -LiteralPath $caseLog -Raw) }
    if (Test-Path -LiteralPath "$caseLog.err") { $text += (Get-Content -LiteralPath "$caseLog.err" -Raw) }
    if ($null -eq $text) { $text = '' }
    return @{ ExitCode = $proc.ExitCode; Text = $text }
}

function Assert-Case {
    param([string]$Name, [bool]$ExpectPass, [string]$TagName, [string]$ExpectedSha = '', [string]$Phrase = '')
    $r = Invoke-Validator -TagName $TagName -ExpectedSha $ExpectedSha
    $ok = $false
    if ($ExpectPass) {
        $ok = ($r.ExitCode -eq 0)
    } else {
        $ok = ($r.ExitCode -ne 0)
        if (-not [string]::IsNullOrWhiteSpace($Phrase)) {
            $ok = $ok -and ($r.Text -match [regex]::Escape($Phrase))
        }
    }
    $detail = "exit=$($r.ExitCode); phrase='$Phrase'"
    Record-Case -Name $Name -Pass $ok -Detail $detail
}

function Delete-TestTag {
    & git -C $clone tag -d v0.2.6 2>$null | Out-Null
}

function Restore-RealTag {
    & git -C $clone tag -d v0.2.6 2>$null | Out-Null
    & git -C $clone fetch --quiet origin '+refs/tags/v0.2.6:refs/tags/v0.2.6' 2>$null | Out-Null
}

try {
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
    & git clone --quiet $root $clone
    if ($LASTEXITCODE -ne 0) { throw 'git clone untuk harness gagal.' }
    & git -C $clone config user.name 'adhitiad' | Out-Null
    & git -C $clone config user.email '68454354+adhitiad@users.noreply.github.com' | Out-Null

    $tagSha = (& git -C $clone rev-parse 'v0.2.6^{commit}').Trim()
    if ([string]::IsNullOrWhiteSpace($tagSha)) { throw 'Tag v0.2.6 tidak ditemukan di clone; harness membutuhkan tag signed asli.' }
    & git -C $clone checkout --quiet $tagSha

    # Skenario lulus: tag signed asli pada commit-nya, tree bersih.
    Assert-Case -Name 'valid signed tag' -ExpectPass $true -TagName 'v0.2.6' -ExpectedSha $tagSha

    # Tanpa signature.
    Delete-TestTag
    & git -C $clone tag -a v0.2.6 -m 'unsigned test' HEAD | Out-Null
    Assert-Case -Name 'unsigned annotated tag' -ExpectPass $false -TagName 'v0.2.6' -ExpectedSha $tagSha -Phrase 'tidak memiliki SSH signature'
    Restore-RealTag

    # Lightweight tag.
    Delete-TestTag
    & git -C $clone tag v0.2.6 HEAD | Out-Null
    Assert-Case -Name 'lightweight tag' -ExpectPass $false -TagName 'v0.2.6' -ExpectedSha $tagSha -Phrase 'bukan annotated tag'
    Restore-RealTag

    # Signer tak dikenal (kunci sekali pakai yang tidak ada di allowed_signers).
    Delete-TestTag
    $rogueKey = Join-Path $tmpDir 'rogue'
    cmd /c "ssh-keygen -q -t ed25519 -f `"$rogueKey`" -C `"rogue-test`" -N `"`"" | Out-Null
    & git -C $clone config gpg.format ssh | Out-Null
    & git -C $clone config user.signingkey "$rogueKey.pub" | Out-Null
    & git -C $clone tag -s -a v0.2.6 -m 'rogue signed test' HEAD | Out-Null
    Assert-Case -Name 'untrusted signer' -ExpectPass $false -TagName 'v0.2.6' -ExpectedSha $tagSha
    & git -C $clone config --unset user.signingkey | Out-Null
    Restore-RealTag

    # Format tag salah: tanpa prefix v, dan nol di depan.
    & git -C $clone tag -a '1.2.3' -m 'no prefix' HEAD | Out-Null
    Assert-Case -Name 'tag without v prefix' -ExpectPass $false -TagName '1.2.3' -Phrase "prefix 'v'"
    & git -C $clone tag -d '1.2.3' | Out-Null
    & git -C $clone tag -a 'v01.2.3' -m 'leading zero' HEAD | Out-Null
    Assert-Case -Name 'tag with leading zero' -ExpectPass $false -TagName 'v01.2.3' -Phrase 'bukan SemVer'
    & git -C $clone tag -d 'v01.2.3' | Out-Null

    # Tag tidak sama dengan VERSION.
    & git -C $clone tag -a 'v0.2.7' -m 'wrong version' HEAD | Out-Null
    Assert-Case -Name 'tag differs from VERSION' -ExpectPass $false -TagName 'v0.2.7' -ExpectedSha $tagSha -Phrase 'tidak sama dengan isi VERSION'
    & git -C $clone tag -d 'v0.2.7' | Out-Null

    # Konstanta gotorch.Version menyimpang dari VERSION.
    $goFile = Join-Path $clone 'gotorch.go'
    (Get-Content -LiteralPath $goFile -Raw) -replace 'const Version = "[^"]+"', 'const Version = "9.9.9"' | Set-Content -LiteralPath $goFile -NoNewline -Encoding UTF8
    Assert-Case -Name 'gotorch.Version mismatch' -ExpectPass $false -TagName 'v0.2.6' -ExpectedSha $tagSha -Phrase "tidak sama dengan isi VERSION"
    & git -C $clone checkout --quiet -- gotorch.go

    # Module path menyimpang dari major VERSION.
    $modFile = Join-Path $clone 'go.mod'
    (Get-Content -LiteralPath $modFile -Raw) -replace '(?m)^module \S+', 'module github.com/adhitiad/gotorch/v9' | Set-Content -LiteralPath $modFile -NoNewline -Encoding UTF8
    Assert-Case -Name 'module path mismatch' -ExpectPass $false -TagName 'v0.2.6' -ExpectedSha $tagSha -Phrase 'tidak sesuai untuk major'
    & git -C $clone checkout --quiet -- go.mod

    # Working tree kotor.
    Set-Content -LiteralPath (Join-Path $clone 'stray.txt') -Value 'stray' -Encoding Ascii
    Assert-Case -Name 'dirty working tree' -ExpectPass $false -TagName 'v0.2.6' -ExpectedSha $tagSha -Phrase 'Working tree tidak bersih'
    Remove-Item -LiteralPath (Join-Path $clone 'stray.txt') -Force

    # ExpectedSha workflow salah.
    Assert-Case -Name 'wrong ExpectedSha' -ExpectPass $false -TagName 'v0.2.6' -ExpectedSha '0000000000000000000000000000000000000000' -Phrase 'tidak sama dengan ExpectedSha'

    # Commit di luar branch yang diizinkan (orphan, bukan ancestor origin/main).
    $tree = (& git -C $clone rev-parse 'HEAD^{tree}').Trim()
    $orphan = (& git -C $clone commit-tree $tree -m 'orphan test commit').Trim()
    Delete-TestTag
    & git -C $clone tag -a v0.2.6 -m 'orphan test' $orphan | Out-Null
    Assert-Case -Name 'commit outside allowed branch' -ExpectPass $false -TagName 'v0.2.6' -ExpectedSha $orphan -Phrase 'branch yang diizinkan'
    Restore-RealTag
} finally {
    if (Test-Path -LiteralPath $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

$failures = @($results | Where-Object { $_ -match '^\[FAIL\]' }).Count
Write-Host "Skenario: $($results.Count) total, $failures gagal."
if ($failures -gt 0) {
    throw "$failures skenario validasi gagal; lihat daftar di atas."
}
Write-Host 'Semua skenario validasi release lulus.'
