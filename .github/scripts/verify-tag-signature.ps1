# Memverifikasi bahwa tag rilis adalah annotated tag yang ditandatangani
# dengan SSH signing oleh kunci yang ada di daftar signer tepercaya
# repository (.github/signing-keys/allowed_signers).
# Kebijakan lengkap: docs/release/TAG_SIGNING.md.
param(
    [string]$Tag = '',
    [string]$SourceRoot = ''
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

$tmpDir = Join-Path ([IO.Path]::GetTempPath()) ('gotorch-tag-verify-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

# Menjalankan proses native dengan output mentah ke file. Tangkapan
# stderr PowerShell biasa memotong baris panjang (fingerprint signer
# ikut terpotong), sehingga redirect file dipakai di sini.
function Invoke-Captured {
    param(
        [string]$FilePath,
        [string[]]$ArgumentList,
        [string]$TagName
    )
    $outFile = Join-Path $tmpDir "$TagName.out"
    $errFile = Join-Path $tmpDir "$TagName.err"
    $proc = Start-Process -FilePath $FilePath -ArgumentList $ArgumentList -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $outFile -RedirectStandardError $errFile
    $stdout = ''
    $stderr = ''
    if (Test-Path -LiteralPath $outFile) { $stdout = Get-Content -LiteralPath $outFile -Raw }
    if (Test-Path -LiteralPath $errFile) { $stderr = Get-Content -LiteralPath $errFile -Raw }
    if ($null -eq $stdout) { $stdout = '' }
    if ($null -eq $stderr) { $stderr = '' }
    return @{ ExitCode = $proc.ExitCode; StdOut = $stdout; StdErr = $stderr }
}

try {
    if ([string]::IsNullOrWhiteSpace($Tag)) {
        $Tag = $env:GITHUB_REF_NAME
    }
    if ([string]::IsNullOrWhiteSpace($Tag)) {
        Add-Problem 'Tag tidak diberikan; teruskan -Tag atau jalankan di workflow tag (GITHUB_REF_NAME).'
    }

    $allowedPath = Join-Path $root '.github/signing-keys/allowed_signers'
    $trustedLines = @()
    if (-not (Test-Path -LiteralPath $allowedPath)) {
        Add-Problem 'File .github/signing-keys/allowed_signers tidak ditemukan; daftar signer tepercaya wajib ada di repository.'
    } else {
        $trustedLines = @(Get-Content -LiteralPath $allowedPath | Where-Object { $_ -match '\S' -and $_ -notmatch '^\s*#' })
        if ($trustedLines.Count -eq 0) {
            Add-Problem 'File allowed_signers tidak berisi signer tepercaya mana pun.'
        }
    }

    # Fingerprint tepercaya diturunkan dari allowed_signers itu sendiri,
    # sehingga tidak ada daftar fingerprint kedua yang dapat tertinggal.
    $trustedFingerprints = New-Object 'System.Collections.Generic.HashSet[string]'
    $sshKeygen = Get-Command ssh-keygen -ErrorAction SilentlyContinue
    if ($null -eq $sshKeygen) {
        Add-Problem 'ssh-keygen tidak ditemukan; verifikasi signature SSH tidak dapat dijalankan (fail-closed).'
    } else {
        $index = 0
        foreach ($line in $trustedLines) {
            $index++
            $tokens = @($line.Trim() -split '\s+')
            $keyIndex = -1
            for ($i = 0; $i -lt $tokens.Count; $i++) {
                if ($tokens[$i] -match '^(ssh-|ecdsa-|sk-)') { $keyIndex = $i; break }
            }
            if ($keyIndex -lt 0 -or ($keyIndex + 1) -ge $tokens.Count) {
                Add-Problem "Baris allowed_signers ke-$index tidak memiliki pasangan keytype+base64 yang dikenali: $line"
                continue
            }
            $pubPath = Join-Path $tmpDir "trusted-$index.pub"
            [System.IO.File]::WriteAllText($pubPath, "$($tokens[$keyIndex]) $($tokens[$keyIndex + 1])`n", (New-Object System.Text.UTF8Encoding($false)))
            $fp = Invoke-Captured -FilePath $sshKeygen.Source -ArgumentList @('-lf', $pubPath) -TagName "fp-$index"
            if ($fp.ExitCode -ne 0 -or $fp.StdOut -notmatch '(SHA256:[A-Za-z0-9+/=]+)') {
                Add-Problem "Gagal menurunkan fingerprint dari baris allowed_signers ke-$index."
                continue
            }
            [void]$trustedFingerprints.Add($Matches[1])
        }
    }

    if (-not [string]::IsNullOrWhiteSpace($Tag)) {
        $typeResult = Invoke-Captured -FilePath 'git' -ArgumentList @('-C', $root, 'cat-file', '-t', "refs/tags/$Tag") -TagName 'type'
        $objectType = $typeResult.StdOut.Trim()

        $bodyResult = Invoke-Captured -FilePath 'git' -ArgumentList @('-C', $root, 'cat-file', '-p', "refs/tags/$Tag") -TagName 'body'

        $env:GIT_CONFIG_COUNT = '1'
        $env:GIT_CONFIG_KEY_0 = 'gpg.ssh.allowedSignersFile'
        $env:GIT_CONFIG_VALUE_0 = $allowedPath
        try {
            $verify = Invoke-Captured -FilePath 'git' -ArgumentList @('-C', $root, 'verify-tag', $Tag) -TagName 'verify'
        } finally {
            Remove-Item Env:GIT_CONFIG_COUNT -ErrorAction SilentlyContinue
            Remove-Item Env:GIT_CONFIG_KEY_0 -ErrorAction SilentlyContinue
            Remove-Item Env:GIT_CONFIG_VALUE_0 -ErrorAction SilentlyContinue
        }
        $verifyOut = $verify.StdOut + $verify.StdErr

        if ($typeResult.ExitCode -ne 0 -or $objectType -ne 'tag') {
            Add-Problem "Tag '$Tag' bukan annotated tag (git cat-file -t mengembalikan '$objectType'); lightweight tag ditolak."
        }
        if ($bodyResult.ExitCode -ne 0) {
            Add-Problem "Objek tag '$Tag' tidak dapat dibaca."
        } elseif ($bodyResult.StdOut -notmatch 'BEGIN SSH SIGNATURE') {
            Add-Problem "Tag '$Tag' tidak memiliki SSH signature; signed annotated tag wajib untuk semua release baru."
        }
        if ($verify.ExitCode -ne 0) {
            $snippet = (($verifyOut -replace '\s+', ' ').Trim())
            if ($snippet.Length -gt 220) { $snippet = $snippet.Substring(0, 220) }
            Add-Problem "Verifikasi signature tag '$Tag' gagal (exit $($verify.ExitCode)): $snippet"
        } elseif ($verifyOut -notmatch 'Good "git" signature') {
            Add-Problem "Output verifikasi tag '$Tag' tidak menyatakan signature baik."
        } else {
            $verifyFp = $null
            if ($verifyOut -match '(SHA256:[A-Za-z0-9+/=]+)') {
                $verifyFp = $Matches[1]
            }
            if ([string]::IsNullOrWhiteSpace($verifyFp)) {
                Add-Problem "Output verifikasi tag '$Tag' tidak memuat fingerprint signer."
            } elseif (-not $trustedFingerprints.Contains($verifyFp)) {
                Add-Problem "Fingerprint signer $verifyFp tidak ada di daftar signer tepercaya (.github/signing-keys/allowed_signers); signer tidak dipercaya."
            }
        }
    }
} finally {
    if (Test-Path -LiteralPath $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if ($problems.Count -gt 0) {
    Write-Host "Verifikasi signature tag gagal dengan $($problems.Count) masalah:"
    $problems | ForEach-Object { Write-Host "  - $_" }
    throw "Verifikasi signature tag '$Tag' gagal; release ditolak (fail-closed). Lihat docs/release/TAG_SIGNING.md."
}

Write-Host "Signature tag '$Tag' valid dan signer tepercaya (fingerprint sesuai allowed_signers)."
