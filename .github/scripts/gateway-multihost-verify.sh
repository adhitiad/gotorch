#!/usr/bin/env sh
# Menjalankan harness verifikasi gateway multi-host opt-in (T17.6/T17.7).
#
# Prasyarat dua host terpisah:
#   1. Host worker: go run ./cmd/gateway -worker -path=<model.gguf> \
#        -addr=<ip-worker>:<port> -tls-cert=<cert> -tls-key=<key> -client-ca=<ca>
#      (token bearer dari env GOTORCH_GATEWAY_TOKEN di kedua host bila dipakai).
#   2. Host gateway: sh .github/scripts/gateway-multihost-verify.sh \
#        https://<ip-worker>:<port> [token] [platform-os/arch]
#
# Harness menguji chat, stream, dan embeddings lewat HTTPWorkerExecutor.
# Setelah lolos, lakukan uji node-loss manual: matikan proses worker di
# host worker, jalankan skrip lagi (harus gagal bounded), nyalakan lagi,
# lalu catat bukti (tanggal, OS/Go kedua host, perintah, hasil) sebelum
# mengklaim dukungan multi-host. Hasil loopback bukan bukti ini.
set -eu

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <worker-url> [token] [platform-os/arch]" >&2
  exit 2
fi

export GOTORCH_GATEWAY_WORKER_URL="$1"
if [ "$#" -ge 2 ] && [ -n "$2" ]; then
  export GOTORCH_GATEWAY_WORKER_TOKEN="$2"
fi
if [ "$#" -ge 3 ] && [ -n "$3" ]; then
  export GOTORCH_GATEWAY_WORKER_PLATFORM="$3"
fi

echo "Verifikasi multi-host terhadap $GOTORCH_GATEWAY_WORKER_URL ..."
exec go test ./src/gateway -run TestMultihostWorkerOptIn -count=1 -v
