<#
.SYNOPSIS
  Menjalankan harness verifikasi gateway multi-host opt-in (T17.6/T17.7).

.DESCRIPTION
  Prasyarat dua host terpisah:
  1. Host worker: go run ./cmd/gateway -worker -path=<model.gguf> -addr=<iworker>:<port> -tls-cert=<cert> -tls-key=<key> -client-ca=<ca>
     (token bearer dari env GOTORCH_GATEWAY_TOKEN di kedua host bila dipakai).
  2. Host gateway (mesin ini): skrip ini dengan -WorkerUrl https://<iworker>:<port>.

  Harness menguji chat, stream, dan embeddings lewat HTTPWorkerExecutor.
  Setelah lolos, lakukan uji node-loss manual: matikan proses worker di
  host worker, jalankan skrip lagi (harus gagal bounded), nyalakan lagi,
  lalu catat bukti (tanggal, OS/Go kedua host, perintah, hasil) sebelum
  mengklaim dukungan multi-host. Catatan: hasil loopback bukan bukti ini.
#>
param(
    [Parameter(Mandatory = $true)][string]$WorkerUrl,
    [string]$Token = "",
    [string]$Platform = "",
    [switch]$AllowLoopback
)

# Guard T31.1: loopback ditolak kecuali -AllowLoopback (rehearsal lokal).
# Client mTLS harness membaca env GOTORCH_GATEWAY_WORKER_TLS_* bila diisi;
# identitas model dari GOTORCH_GATEWAY_WORKER_MODEL_ID/_MODEL_REVISION.
$workerHost = ""
try { $workerHost = ([Uri]$WorkerUrl).Host } catch { $workerHost = "" }
if (-not $AllowLoopback -and $workerHost -match '^(127\.|localhost$|::1$)') {
    Write-Error "URL worker loopback ditolak (guard T31.1): $WorkerUrl. Gunakan -AllowLoopback hanya untuk rehearsal lokal, bukan bukti kualifikasi."
    exit 2
}
if ($AllowLoopback) { $env:GOTORCH_GATEWAY_ALLOW_LOOPBACK = "1" }

$ErrorActionPreference = "Stop"

$env:GOTORCH_GATEWAY_WORKER_URL = $WorkerUrl
if ($Token -ne "") { $env:GOTORCH_GATEWAY_WORKER_TOKEN = $Token }
if ($Platform -ne "") { $env:GOTORCH_GATEWAY_WORKER_PLATFORM = $Platform }

Write-Host "Verifikasi multi-host terhadap $WorkerUrl ..."
& go test ./src/gateway -run TestMultihostWorkerOptIn -count=1 -v
exit $LASTEXITCODE
