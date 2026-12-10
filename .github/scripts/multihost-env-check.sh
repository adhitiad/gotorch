#!/usr/bin/env sh
# Pemeriksaan environment T31.1 sebelum run kualifikasi multi-host.
# Read-only: tidak mengubah apa pun, tidak mencetak nilai secret.
#
# Contoh dari repo root:
#   sh .github/scripts/multihost-env-check.sh \
#     --gateway-worker 10.10.2.94:18741 \
#     --fleet-controller 10.10.2.94:8443 \
#     --distributed-peer 10.10.2.94:29501 \
#     --cert-dir /srv/gotorch-multihost/certs
#
# --allow-loopback hanya untuk rehearsal lokal (bukan bukti kualifikasi).
set -u

failures=0
check() { # check <0|1> <pesan>
  if [ "$1" -eq 0 ]; then echo "[OK]   $2"; else echo "[FAIL] $2"; failures=$((failures + 1)); fi
}
info() { echo "[INFO] $1"; }

gateway_worker="" fleet_controller="" distributed_peer="" cert_dir="" allow_loopback=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --gateway-worker) gateway_worker="${2:-}"; shift 2 ;;
    --fleet-controller) fleet_controller="${2:-}"; shift 2 ;;
    --distributed-peer) distributed_peer="${2:-}"; shift 2 ;;
    --cert-dir) cert_dir="${2:-}"; shift 2 ;;
    --allow-loopback) allow_loopback=1; shift ;;
    *) echo "argumen tidak dikenal: $1" >&2; exit 2 ;;
  esac
done

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$script_dir/../.." && pwd)
info "repo=$repo_root"
info "hostname=$(hostname 2>/dev/null || echo '?')"

if command -v go >/dev/null 2>&1; then
  check 0 "go terpasang: $(go version 2>/dev/null)"
  info "target=$(go env GOOS 2>/dev/null)/$(go env GOARCH 2>/dev/null)"
else
  check 1 "go tidak ditemukan di PATH"
fi
if head=$(git -C "$repo_root" rev-parse --short HEAD 2>/dev/null); then
  check 0 "git HEAD terbaca: $head"
else
  check 1 "git HEAD tidak terbaca dari $repo_root"
fi

ipv4=$(hostname -I 2>/dev/null | awk '{print $1}')
[ -n "$ipv4" ]
check $? "antarmuka IPv4 non-loopback terdeteksi: ${ipv4:-tidak ada}"
info "waktu lokal=$(date -Is 2>/dev/null || date) utc=$(date -u -Is 2>/dev/null || date -u)"
if command -v timedatectl >/dev/null 2>&1; then
  sync=$(timedatectl show -p NTPSynchronized --value 2>/dev/null || echo '?')
  info "NTPSynchronized=$sync (catat offset sebelum run; wajib tersinkron untuk uji sertifikat)"
fi

test_tcp() { # test_tcp <label> <host:port>
  label=$1; hostport=$2
  if [ -z "$hostport" ]; then check 1 "$label wajib diberi host:port host kedua"; return; fi
  host=${hostport%:*}; port=${hostport##*:}
  case "$host" in
    localhost|127.*|'::1')
      if [ "$allow_loopback" -ne 1 ]; then
        check 1 "$label loopback ditolak (guard T31.1): $hostport"
        return
      fi
      ;;
  esac
  ok=1
  if command -v nc >/dev/null 2>&1; then
    nc -z -w 5 "$host" "$port" >/dev/null 2>&1 && ok=0
  elif command -v timeout >/dev/null 2>&1 && command -v bash >/dev/null 2>&1; then
    timeout 5 bash -c "exec 3<>/dev/tcp/$host/$port" >/dev/null 2>&1 && ok=0
  else
    info "$label: tidak ada nc/timeout+bash untuk uji TCP; periksa manual"
    return
  fi
  check "$ok" "$label terjangkau via TCP: $hostport"
}
test_tcp "gateway worker" "$gateway_worker"
test_tcp "fleet controller" "$fleet_controller"
test_tcp "distributed peer" "$distributed_peer"

outside_repo() { # outside_repo <label> <path>
  label=$1; p=$2
  if [ -z "$p" ]; then check 1 "$label wajib diisi dan berada di luar repo"; return; fi
  case "$p" in /*) ;; *) p="$PWD/$p" ;; esac
  case "$p" in
    "$repo_root"|"$repo_root"/*) check 1 "$label berada di DALAM repo, wajib di luar repo: $p" ;;
    *) check 0 "$label di luar repo: $p" ;;
  esac
}
if [ -n "$cert_dir" ] && [ -d "$cert_dir" ]; then
  check 0 "direktori sertifikat ada: $cert_dir"
else
  check 1 "direktori sertifikat tidak ada: ${cert_dir:-kosong}"
fi
outside_repo "direktori sertifikat" "$cert_dir"
# Pindai expiry sertifikat di cert_dir (nama + enddate saja).
if [ -n "$cert_dir" ] && [ -d "$cert_dir" ] && command -v openssl >/dev/null 2>&1; then
  for f in "$cert_dir"/*; do
    [ -f "$f" ] || continue
    case "$f" in
      *.pem|*.crt|*.cer)
        enddate=$(openssl x509 -in "$f" -noout -enddate 2>/dev/null | cut -d= -f2- || true)
        if [ -n "$enddate" ]; then
          endepoch=$(date -d "$enddate" +%s 2>/dev/null || echo "")
          nowepoch=$(date +%s)
          if [ -n "$endepoch" ] && [ "$endepoch" -gt "$nowepoch" ]; then
            check 0 "$(basename "$f") NotAfter=$enddate; belum kedaluwarsa"
          elif [ -n "$endepoch" ]; then
            check 1 "$(basename "$f") NotAfter=$enddate; SUDAH KEDALUWARSA"
          else
            info "$(basename "$f") enddate tidak terparse lokal; periksa manual"
          fi
        fi
        ;;
    esac
  done
fi
if [ -n "${GOTORCH_MM_CONFIG:-}" ]; then
  [ -f "$GOTORCH_MM_CONFIG" ]
  check $? "GOTORCH_MM_CONFIG ada (nama saja; nilai tidak dicetak)"
  outside_repo "GOTORCH_MM_CONFIG" "$GOTORCH_MM_CONFIG"
else
  info "GOTORCH_MM_CONFIG tidak diset (harness collective akan SKIP; wajib untuk run T31.4)"
fi
for name in GOTORCH_GATEWAY_WORKER_TOKEN FLEET_QUAL_TWOHOST_TOKEN; do
  eval "val=\${$name:-}"
  if [ -n "$val" ]; then info "$name terisi=true (nilai tidak dicetak)"; else info "$name terisi=false (nilai tidak dicetak)"; fi
done

if [ "$failures" -gt 0 ]; then
  echo "HASIL: FAIL ($failures pemeriksaan). Perbaiki sebelum run kualifikasi; rehearsal loopback bukan bukti."
  exit 1
fi
echo "HASIL: OK. Environment siap untuk run pada topologi yang dinyatakan."
exit 0
