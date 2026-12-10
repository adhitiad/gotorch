<#
.SYNOPSIS
  Pemeriksaan environment T31.1 sebelum run kualifikasi multi-host.
  Read-only: tidak mengubah apa pun, tidak mencetak nilai secret.

.DESCRIPTION
  Memeriksa host lokal (hostname, OS/arch Go, versi Go, SHA, IP
  non-loopback, jam), keterjangkauan TCP endpoint host kedua, guard
  loopback, dan bahwa direktori sertifikat/config berada di LUAR repo.
  Exit 1 bila ada pemeriksaan FAIL.

  Contoh dari repo root:
    .\.github\scripts\multihost-env-check.ps1 `
      -GatewayWorker 10.10.2.94:18741 `
      -FleetController 10.10.2.94:8443 `
      -DistributedPeer 10.10.2.94:29501 `
      -CertDir C:\gotorch-multihost\certs

  -AllowLoopback hanya untuk rehearsal lokal (bukan bukti kualifikasi).
#>
param(
    [string]$GatewayWorker = "",
    [string]$FleetController = "",
    [string]$DistributedPeer = "",
    [string]$CertDir = "",
    [switch]$AllowLoopback
)

$ErrorActionPreference = "Continue"
$script:failures = 0
function Check([bool]$Ok, [string]$Msg) {
    if ($Ok) { Write-Host "[OK]   $Msg" } else { Write-Host "[FAIL] $Msg"; $script:failures++ }
}
function Info([string]$Msg) { Write-Host "[INFO] $Msg" }

$repoRoot = (Get-Item $PSScriptRoot).Parent.Parent.FullName
Info "repo=$repoRoot"
Info "hostname=$env:COMPUTERNAME"

$goVersion = go version 2>$null
Check ($LASTEXITCODE -eq 0) "go terpasang: $goVersion"
if ($LASTEXITCODE -eq 0) {
    $goos = go env GOOS; $goarch = go env GOARCH
    Info "target=$goos/$goarch"
}
$head = git -C $repoRoot rev-parse --short HEAD 2>$null
Check ($LASTEXITCODE -eq 0) "git HEAD terbaca: $head"

$v4 = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "127.*" } | Select-Object -First 1
Check ($null -ne $v4) "antarmuka IPv4 non-loopback: $($v4.IPAddress) ($($v4.InterfaceAlias))"
Info ("waktu lokal=" + (Get-Date -Format o) + " utc=" + (Get-Date).ToUniversalTime().ToString("o"))
$w32 = w32tm /query /status 2>&1
Check ($LASTEXITCODE -eq 0) "Windows Time berjalan (asumsi jam T31.1); bila FAIL, sinkronkan NTP dan catat offset sebelum run"

function Test-TcpEndpoint([string]$Name, [string]$HostPort) {
    if ($HostPort -eq "") {
        Check $false "$Name wajib diberi host:port host kedua"
        return
    }
    $idx = $HostPort.LastIndexOf(":")
    if ($idx -lt 1) { Check $false "$Name bukan format host:port: $HostPort"; return }
    $hostName = $HostPort.Substring(0, $idx)
    $port = 0
    if (-not [int]::TryParse($HostPort.Substring($idx + 1), [ref]$port)) {
        Check $false "$Name port tidak valid: $HostPort"; return
    }
    $isLoop = ($hostName -eq "localhost") -or $hostName.StartsWith("127.") -or ($hostName -eq "::1")
    if ($isLoop -and -not $AllowLoopback) {
        Check $false "$Name loopback ditolak (guard T31.1): $HostPort; gunakan alamat LAN host kedua atau -AllowLoopback untuk rehearsal"
        return
    }
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $client.BeginConnect($hostName, $port, $null, $null)
        $done = $iar.AsyncWaitHandle.WaitOne(5000)
        $ok = $done -and $client.Connected
        Check $ok "$Name terjangkau via TCP: $HostPort"
    } catch {
        Check $false "$Name gagal dihubungi: $HostPort ($($_.Exception.Message))"
    } finally {
        $client.Close()
    }
}
Test-TcpEndpoint "gateway worker" $GatewayWorker
Test-TcpEndpoint "fleet controller" $FleetController
Test-TcpEndpoint "distributed peer" $DistributedPeer

function Test-OutsideRepo([string]$Label, [string]$Path) {
    if ($Path -eq "") { Check $false "$Label wajib diisi dan berada di luar repo"; return }
    $full = [System.IO.Path]::GetFullPath($Path)
    $inside = $full.StartsWith($repoRoot + [System.IO.Path]::DirectorySeparatorChar) -or $full -eq $repoRoot
    Check (-not $inside) "$Label di luar repo: $full"
}
Check ($CertDir -ne "" -and (Test-Path -LiteralPath $CertDir -PathType Container)) "direktori sertifikat ada: $CertDir"
Test-OutsideRepo "direktori sertifikat" $CertDir
# Pindai expiry sertifikat di CertDir (nama + NotAfter saja, tanpa isi
# secret). Berkas yang tidak terparse sebagai sertifikat (umumnya
# private key) dilewati sebagai INFO.
if ($CertDir -ne "" -and (Test-Path -LiteralPath $CertDir -PathType Container)) {
    $certFiles = Get-ChildItem -LiteralPath $CertDir -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -in @(".pem", ".cer", ".crt", ".pfx") }
    if ($certFiles) {
        foreach ($f in $certFiles) {
            try {
                $cert = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2 $f.FullName
                $msg = "$($f.Name) NotAfter=$($cert.NotAfter.ToString('o'))"
                Check ($cert.NotAfter -gt (Get-Date)) "$msg; belum kedaluwarsa"
            } catch {
                Info "$($f.Name) tidak terparse sebagai sertifikat (mungkin private key); dilewati"
            }
        }
    } else {
        Info "tidak ada berkas sertifikat (.pem/.cer/.crt/.pfx) di CertDir untuk dipindai expiry"
    }
}
if ($env:GOTORCH_MM_CONFIG) {
    Check (Test-Path -LiteralPath $env:GOTORCH_MM_CONFIG -PathType Leaf) "GOTORCH_MM_CONFIG ada (nama saja; nilai tidak dicetak)"
    Test-OutsideRepo "GOTORCH_MM_CONFIG" $env:GOTORCH_MM_CONFIG
} else {
    Info "GOTORCH_MM_CONFIG tidak diset (harness collective akan SKIP; wajib untuk run T31.4)"
}
foreach ($name in @("GOTORCH_GATEWAY_WORKER_TOKEN", "FLEET_QUAL_TWOHOST_TOKEN")) {
    $present = [bool](Get-Item -Path "Env:$name" -ErrorAction SilentlyContinue)
    Info "$name terisi=$present (nilai tidak dicetak)"
}

if ($script:failures -gt 0) {
    Write-Host "HASIL: FAIL ($script:failures pemeriksaan). Perbaiki sebelum run kualifikasi; rehearsal loopback bukan bukti."
    exit 1
}
Write-Host "HASIL: OK. Environment siap untuk run pada topologi yang dinyatakan."
exit 0
