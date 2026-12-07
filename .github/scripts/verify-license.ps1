# Verifikasi kepatuhan lisensi dasar (bukan audit hukum penuh).
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$license = Join-Path $root 'LICENSE'
if (-not (Test-Path $license)) { throw 'LICENSE file missing' }
$text = Get-Content $license -Raw
if ($text -notmatch 'MIT License') { throw 'LICENSE does not contain MIT License marker' }
if ($text -notmatch 'Copyright') { throw 'LICENSE does not contain Copyright marker' }

$goMod = Join-Path $root 'go.mod'
if (-not (Test-Path $goMod)) { throw 'go.mod missing' }
$mod = Get-Content $goMod -Raw
if ($mod -notmatch '(?m)^module\s+github.com/adhitiad/gotorch') { throw 'go.mod module header missing/unexpected' }

# Laporkan dependensi untuk review; repo ini diharapkan minim dependensi.
Push-Location $root
try {
  & go list -m all | Out-Host
  if ($LASTEXITCODE -ne 0) { throw 'go list -m all failed' }
  Write-Host 'License check OK (basic).'
} finally {
  Pop-Location
}