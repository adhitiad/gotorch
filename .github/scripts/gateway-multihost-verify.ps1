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
    [string]$Platform = ""
)

$ErrorActionPreference = "Stop"

$env:GOTORCH_GATEWAY_WORKER_URL = $WorkerUrl
if ($Token -ne "") { $env:GOTORCH_GATEWAY_WORKER_TOKEN = $Token }
if ($Platform -ne "") { $env:GOTORCH_GATEWAY_WORKER_PLATFORM = $Platform }

Write-Host "Verifikasi multi-host terhadap $WorkerUrl ..."
& go test ./src/gateway -run TestMultihostWorkerOptIn -count=1 -v
exit $LASTEXITCODE
