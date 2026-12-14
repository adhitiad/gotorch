# Bukti audit keamanan source-first — run-1

- Tanggal: 2026-11-30
- Profil: `quick`
- Target: `E:/code/gotorch`
- Identitas sumber: working tree pada `main`; audit dimulai setelah commit lokal `3a1961b` dengan pekerjaan P13 belum di-commit, lalu dilanjutkan setelah `main` bergerak ke `7119548`. Bukti path diperiksa ulang terhadap `7119548`.
- Root artefak eksternal: `<external-audit-artifact-root>/run-1` (path absolut lokal sengaja tidak dicantumkan)
- Status akhir run: `incomplete`

## Cakupan

`src/distributed/**`, `src/interop/**`, `src/registry/**`, `src/compiler/**`, `src/cli/**`, `src/extension/**`, `src/data/**`, `src/scheduler/**`, `src/quantization/**`, `src/inference/**`, `cmd/**`, `.github/workflows/**`, `.github/scripts/**`, `go.mod`, `go.sum`.

Audit bersifat source-first dan tidak menghubungi endpoint aplikasi, registri privat, layanan bersama, atau deployment. Permukaan HTTP/browser/cloud/IaaS/agen AI tidak ada di sumber dan tidak ditandai `covered`. Tidak ada findings atau coverage ledger sebelumnya yang kompatibel, sehingga tidak ada konfirmasi same-source yang dibawa.

## Temuan terkonfirmasi

| Fingerprint | Boundary | Bukti utama |
|---|---|---|
| `ci-workflow-dispatch-powershell-command-injection` | `.github/workflows/benchmarks.yml:55` | `${{ github.event.inputs.count }}` disisipkan ke blok `run:` PowerShell sebelum parsing. Payload `3;Write-Output INJECTION_MARKER;` menghasilkan dua statement. |
| `release-tag-powershell-command-injection` | `.github/workflows/release.yml:53` | `${{ github.ref_name }}` disisipkan ke dua perintah pwsh. Payload bebas spasi `v0.1.0-alpha.1";&('Write-Output')'INJECTION_MARKER';#` diterima `git check-ref-format` dan menghasilkan dua statement. |
| `quantization-double-quant-negative-numblocks-panic` | `src/quantization/double_quant.go:261` | `NumBlocks = 0xFFFFFFFFFFFFFFFF` menjadi `-1` dan `make([]uint8, expectedScaleLen)` panic. Harness lokal mencetak `PANIC=runtime error: makeslice: len out of range`. |
| `inference-session-submit-stats-data-race` | `src/inference/session.go:211-212` | `Submit` menulis statistik di bawah `RLock`; race detector lokal dan CI AMD64/ARM64 melaporkan race, dengan `ActiveRequests` negatif. |
| `scheduler-close-from-worker-deadlock` | `src/scheduler/scheduler.go:297-321` | `Close` dari dalam worker menunggu `s.done`, sementara shutdown menunggu worker tersebut. Harness lokal mencetak `DEADLOCK_DETECTED`. |
| `compiler-graph-node-empty-outputs-panic` | `src/compiler/execution.go:147` | `ValidateWithArity` menerima node dengan `Outputs = nil`, lalu `NewExecutionPlan` mengindeks `Outputs[0]`. Harness lokal mencetak `VALIDATE=<nil>` lalu panic indeks. |
| `compiler-run-results-context-cancellation-leak` | `src/compiler/execution.go:364` | Pengiriman hasil ke channel tidak memiliki cabang `ctx.Done()`. Harness lokal mencetak `LEAK_DETECTED` setelah pembatalan. |
| `distributed-heartbeat-wTimestamp-replay` | `src/distributed/worker.go:195,303` | Timestamp wire ditimpa ke `LastSeen`; heartbeat masa depan membuat `CheckStale` mengembalikan daftar kosong. |
| `distributed-failed-rank-retention` | `src/distributed/worker.go:228,133` | `Fail` tidak menghapus `byRank`; registrasi pengganti pada rank yang sama ditolak. |
| `distributed-world-epoch-rollback` | `src/distributed/state.go:250-256` | `SetWorldEpoch` menerima epoch lebih rendah; identity epoch lama yang sebelumnya ditolak menjadi diterima. |
| `distributed-topology-worldsize-overflow` | `src/distributed/topology.go:126,140` | `65536 * 65537` meluap menjadi `65536`; `Validate` tetap `<nil>`. |

Satu kandidat, `distributed-noop-transport-close-race`, ditolak karena `src/distributed/transport.go` tidak pernah menutup channel pesan dan menutup `done` sekali di bawah mutex.

## Masih memerlukan validasi

Tiga lead tetap `needs_validation`:

- `data-tokenizer-assets-unbounded-read`
- `interop-onnx-unbounded-opset-value-info`
- `distributed-collective-result-length-validation`

Mekanisme lokal ketiganya sudah dibuktikan di sandbox OS: alokasi tokenizer proporsional, amplifikasi metadata ONNX, dan panic indeks kolektif. Verdict tetap `needs_validation` karena fakta deployment belum ada: sumber file eksternal, batas memori proses, atau validasi transport nyata. Detail dan hasil sandbox ada di `NEEDS-VALIDATION.md` dan `EVIDENCE.md`.

## Coverage dan critic

Coverage ledger akhir memiliki 24 unit: 5 `covered`, 14 `candidate`, 5 `deferred`, serta nol `blocked`, `planned`, dan `in_progress`. Critic menerima wave-1, meminta sinkronisasi scope, unit candidate tambahan, perbaikan ref registry, dan pencatatan gap deferred. Semua sudah diperbaiki. Setelah race Linux dan harness tambahan, scope serta ledger diperbarui lagi untuk `src/inference/**` dan temuan baru.

## Verifikasi

- `findings.json` berisi 15 record: 11 confirmed, 3 needs validation, 1 rejected.
- `validate-findings.cjs` resmi di WSL: `PASS: 15 findings valid`.
- `validate-coverage-ledger.cjs` resmi di WSL: `PASS: 24 coverage units valid`.
- `gofmt -l .`, `go vet ./...`, dan `go test ./... -count=1` lolos.
- Di Linux AMD64 WSL: `go test ./... -count=1`, `go vet ./...`, `go build ./...`, dan cross-build ARM64 lolos.
- `go test -race ./...` di WSL menemukan race `Session.Submit`; CI publik `46383551746` menunjukkan kegagalan sama pada AMD64 dan ARM64.
- `actionlint 1.7.12` dan PyYAML 6.0.3 lolos untuk enam berkas workflow.
- Harness eksternal mereproduksi delapan defek deterministik tambahan tanpa mengubah source target.
- Sandbox OS final: `bwrap --clearenv --unshare-all --tmpfs /` sebagai user `adit`, environment allowlist, target/toolchain/module cache read-only, scratch writeable, `MemoryMax=4G`/`CPUQuota=100%`/`TasksMax=256`/`TimeoutSec=900s`, exit `0`, `SANDBOX_RUN_COMPLETE`, `TARGET_WRITABLE=no`, `TOOLCHAIN_WRITABLE=no`, route hanya `lo`.
- Tiga harness sandbox: `TOTAL_ALLOC_DELTA=23233656` untuk 200.000 entri tokenizer, `TOTAL_ALLOC_DELTA=19284568` untuk 20.000 value_info ONNX, dan `PANIC=runtime error: index out of range [0] with length 0` pada kolektif.
- `git diff --check` bersih dan `git diff --cached --name-only` kosong.

## Keterbatasan

Upaya sandbox OS pertama dengan `MemoryMax=1G` berakhir OOM setelah 44 menit karena module cache 8,3 GB disalin ke scratch; tidak ada `SANDBOX_RUN_COMPLETE`. Eksekusi final memperbaiki harness dengan module cache read-only, `MemoryMax=4G`, fixture lebih kecil, dan logging ke scratch; exit `0` serta `SANDBOX_RUN_COMPLETE`. Environment allowlist, jaringan loopback saja, target/toolchain read-only, scratch-only, dan route kosong untuk non-loopback terbukti pada eksekusi final. Berkas `memory.max`, `cpu.max`, dan `pids.max` tidak terlihat di dalam namespace cgroup `bwrap` (`0::/`), sehingga batas resource didasarkan pada konfigurasi unit systemd dan OOM 1 GB, bukan pembacaan file cgroup internal. Bukti ini tidak menaikkan status run menjadi lengkap tanpa validasi pemilik.

Validator Linux membuktikan kepatuhan skema, bukan jaminan `O_NOFOLLOW`/`O_NONBLOCK` pada level OS. `release.yml` telah diamati sekali pada run `46386779468` dan gagal di `verify-release.ps1:99` karena race `Session.Submit` yang sudah diremediasi di working tree; `benchmarks.yml` dan `stress.yml` masih belum pernah berjalan (`total_count = 0`). Tiga lead sudah memiliki bukti lokal deterministik dari sandbox dan masih menunggu observasi pemilik/deployment.

## Remediasi pasca-audit

Atas permintaan pemilik, race `Session.Submit` diperbaiki setelah artefak `run-1` dibekukan. Akar masalahnya adalah `Submit` memakai `RLock` saat menulis `stats.RequestsSubmitted` dan `stats.ActiveRequests`, sehingga beberapa submit bersamaan menjadi beberapa writer yang saling menimpa. Perbaikan memakai `Lock` untuk pemeriksaan status dan penambahan statistik, lalu menyalin status ke variabel lokal sebelum melepas kunci pada jalur error di `Stop` dan `Submit`.

Verifikasi remediasi: `go test -race ./src/inference -count=1`, `go test -race ./... -count=1`, dan `go test -race ./src/inference -count=20` lolos dengan Go 1.27.4 di Linux. `go test ./... -count=1`, `go vet ./...`, cross-build Windows AMD64/Linux AMD64/Linux ARM64, serta bench smoke `BenchmarkCPUElementwise` dan `BenchmarkSubmitWait` juga lolos. Artefak findings tidak diregenerasi agar bukti historis `run-1` tetap utuh; catatan hasil sandbox ditambahkan ke `EVIDENCE.md`, `NEEDS-VALIDATION.md`, `findings.json`, dan `REPORT.md`. Status `run-1` tetap `incomplete` karena validasi pemilik/deployment untuk tiga lead belum tersedia dan audit penuh `run-2` belum dijalankan. CI publik belum dijalankan ulang untuk commit remediasi karena tidak ada push.

## Checklist

Checklist ini hanya mencatat status artefak audit, bukan status task kanonik di `docs/internal/planning/TASK.md`.

- [x] Metadata, architecture, coverage ledger, findings, dan tiga laporan dibuat.
- [x] Validator findings resmi lolos di Linux untuk 15 record.
- [x] Validator coverage ledger resmi lolos di Linux untuk 24 unit.
- [x] Critic cakupan dijalankan; scope, unit candidate, ref registry, dan unit deferred diperbaiki.
- [x] Health check `gofmt -l .`, `go vet ./...`, dan `go test ./... -count=1` lolos.
- [x] Race Linux dijalankan lokal dan diamati di CI AMD64/ARM64; kegagalan dicatat sebagai temuan confirmed.
- [x] Native Linux AMD64 dan cross-build ARM64 lolos; validasi actionlint dan PyYAML lolos.
- [x] Bukti internal dan entri off-task ditambahkan sebagai file lokal yang diabaikan Git.
- [x] Source target tidak diubah oleh audit; index kosong; tidak ada commit, tag, atau push.
- [x] Validasi lokal deterministik untuk tiga lead `needs_validation` selesai di sandbox OS. Validasi pemilik/deployment masih terbuka sebelum verdict dinaikkan.
- [x] Audit ulang dengan sandbox OS selesai. Upaya pertama OOM; eksekusi final dengan `MemoryMax=4G` exit `0` dan `SANDBOX_RUN_COMPLETE`. Status run tetap `incomplete` karena validasi pemilik dan audit penuh belum tersedia.
- [ ] Workflow `benchmarks.yml` dan `stress.yml` dijalankan atau diamati oleh pemilik/CI; keduanya masih `total_count = 0`. `release.yml` sudah diamati sekali (`46386779468`, gagal karena race lama).

## State repositori

Audit tidak mengubah source di `src/`, `cmd/`, atau `.github/`. Remediasi pasca-audit berikutnya mengubah `src/inference/session.go` dan masih berupa working tree yang belum di-commit. File bukti internal dan entri off-task bersifat lokal dan diabaikan Git. Tidak ada commit, tag, push, atau perubahan index.
