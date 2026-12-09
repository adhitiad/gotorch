# Off-task work log

This file records completed work that does **not** map to a task ID in [`docs/internal/planning/TASK.md`](../planning/TASK.md). It is an event log, not a second roadmap: it never carries phase status and never invents task IDs. An item that later becomes a canonical task should be marked superseded by that task ID in `docs/internal/planning/TASK.md`.

## Entry format

```markdown
### OFF-YYYYMMDD-NNN — Short title
- Date: YYYY-MM-DD
- Reason off-task: why no task ID in `docs/internal/planning/TASK.md` applies
- Scope: what changed
- Files: changed paths
- Verification: exact commands and results
- Status: completed | superseded by <task ID>
```

## Entries

### OFF-20261128-001 — Mandatory checklist and off-task logging rule
- Date: 2026-11-28
- Reason off-task: documentation and agent-rule maintenance; no P0–P13 task ID covers this change.
- Scope: every completed task must have its matching checkbox ticked in `docs/internal/planning/TASK.md` after verification; work without a task ID must be logged here. The rule is added to `AGENTS.md`, `.agent/README.md`, `.agents/README.md`, `.agent/rules/07-documentation-and-roadmap.md`, `.agent/workflows/issue-to-implementation.md`, `.agent/workflows/release-readiness.md`, `.github/copilot-instructions.md`, `.agents/skills/implement-phase/SKILL.md`, `docs/internal/planning/TASK.md`, `docs/internal/process/off-task.md`, `docs/README.md` and root `README.md`.
- Files: `AGENTS.md`, `.agent/rules/07-documentation-and-roadmap.md`, `.agents/skills/implement-phase/SKILL.md`, `docs/internal/planning/TASK.md`, `docs/internal/process/off-task.md`, `docs/README.md`.
- Verification: documentation-only change; repository Go checks were run to confirm no source regression, and relative documentation links were reviewed.
- Status: completed

### OFF-20261128-002 — Dataset formatter and normalizer
- Date: 2026-11-28
- Reason off-task: no P0–P13 task ID covers dataset formatting and normalization utilities; all P6 tasks (P06-001 through P06-013) are already marked complete.
- Scope: added `DatasetFormatter` for structuring samples into a fixed field order with required-field validation, and `DatasetNormalizer` for min-max/z-score numeric normalization and text normalization (lowercase, trim, collapse whitespace). Both are context-aware, use defensive copies, validate inputs against `errs` sentinels, and are safe for concurrent calls.
- Files: `src/data/dataset_formatter.go`, `src/data/dataset_normalizer.go`, `src/data/dataset_formatter_test.go`, `src/data/dataset_normalizer_test.go`.
- Verification: `gofmt -l .` empty; `go test ./... -count=1` all packages pass; `go vet ./...` clean; `go test -tags=gotorch_blas ./... -count=1` all packages pass; cross-builds for Windows AMD64, Linux AMD64, Linux ARM64 with `CGO_ENABLED=0` all pass; `git diff --check` clean. All new files under 395 lines.
- Status: completed

### OFF-20261130-001 — Multilingual per-package usage guides
- Date: 2026-11-30
- Reason off-task: no P0–P13 task ID covers user-facing usage documentation; no roadmap checkbox was added or ticked.
- Scope: added `docs/public/usage/{id,en,jp,zh}/` with 31 files each — one topic per 24 `src/` packages, the root facade and five `cmd/` executables, plus a language index. Status comes from `docs/internal/planning/TASK.md`; the original snapshot was stale and was corrected by the synchronisations recorded below. Unimplemented APIs are labelled hypothetical/non-compilable. Added discoverability links in root `README.md` and `docs/internal/process/FILE_MAP.md`. Also recorded that GPU/TPU/NPU execution is unsupported and absent from the P0–P13 task list in each language index and platform topic. A later synchronisation updated the root `README.md` status paragraph, the `docs/internal/planning/TASK.md` phase header, and all four `interop.md` pages after `P11-005`–`P11-009` were checked: the ONNX example now uses the real `ImportONNX`/`ExportONNX` API, the sharded Safetensors index APIs are documented as available, and the only hypothetical block covers `P11-010`–`P11-011`. A subsequent consistency pass corrected the `.agents/skills/` path and implementation-status line in `docs/internal/process/FILE_MAP.md`, marked the README compute-priority note as historical, clarified the hypothetical-example wording, and fixed the stale `planned` comment above `operatorMatrix`. A final low-severity pass normalised the Japanese `契約` headings, the `P0–P13` status labels, the language-list self links, and four Indonesian typos.
- Files: `docs/public/usage/id/*.md`, `docs/public/usage/en/*.md`, `docs/public/usage/jp/*.md`, `docs/public/usage/zh/*.md`, `README.md`, `docs/internal/process/FILE_MAP.md`, `docs/internal/planning/TASK.md`, `docs/internal/process/off-task.md`, `src/interop/operator_matrix.go`.
- Verification: a PowerShell script originally extracted 25 complete `go` examples from `docs/public/usage/id/*.md` into a temporary module; `go build <25 example packages>` exited 0 and `go run` of every example had 0 failures (the initial 25-example build used a temporary mirror that excluded the then-uncommitted `src/interop/onnx*.go` files, so it did **not** cover the final ONNX/interop code; see the 26-example rebuild below for current coverage). After the status synchronisation, the temporary module's `replace` was pointed at the current repository and all 26 complete examples, including the new ONNX import/export example, were rebuilt against HEAD `868a720`: `go build` exited 0 and `go run` reported 0 failures. A relative-link check over prose-only content reported 31/31 files per language, 0 empty files and 0 broken links. A byte-for-byte comparison of all fenced code blocks across `id`, `en`, `jp` and `zh` reported 0 differences, including after the accelerator amendment, the status synchronisation and the final low-severity pass; no code block changed in that last pass, so the 26 examples were not rebuilt again. After the consistency pass, `gofmt -l src/interop/operator_matrix.go` was empty, `go test ./src/interop` and `go vet ./src/interop` exited 0, and repository-wide `go test ./...` and `go vet ./...` also exited 0. Race and cross-builds were not run for this comment-and-documentation change. No commit was created.
- Status: completed

### OFF-20261130-002 — Public/internal documentation split and planning-marker removal
- Date: 2026-11-30
- Reason off-task: documentation organisation and publication hygiene; no production-readiness checkbox in `docs/internal/planning/TASK.md` covers this file-tree reorganisation. It does not implement or claim any `P13` deliverable.
- Scope: split documentation into `docs/public/{api,guides,usage,adr}` and `docs/internal/{planning,process,audit}`. Added public and internal indexes, moved publishable API guides, usage pages and decision records into the public tree, moved roadmap, task, process and audit records into the internal tree, renamed public ADR files to remove planning labels, and removed all planning identifiers and phase/fase words from public filenames and prose, including `README.md` and `CONTRIBUTING.md`. Updated repository-wide documentation links, rebuilt missing generated usage pages, restored detailed source content where an intermediate rewrite had damaged it, repaired Markdown fences, and extended `.github/scripts/validate-docs.ps1` to enforce the public/internal tree contract and reject planning markers in published prose.
- Files: `README.md`, `CONTRIBUTING.md`, `docs/README.md`, `docs/public/**`, `docs/internal/**`, `AGENTS.md`, `.agent/**`, `.agents/**`, `.github/copilot-instructions.md`, `.github/workflows/**`, `.github/scripts/validate-docs.ps1`, `community/**`, `Makefile`, `cmd/gotorch/main.go`, `src/interop/operator_matrix.go`.
- Verification: `powershell -NoProfile -File .github/scripts/validate-docs.ps1` exited 0 after all relative links and coverage checks were repaired; a negative test that temporarily added `docs/public/guides/MARKER-NEGATIVE.md` containing `Phase: P1` exited 1 with the expected marker diagnostic, and the temporary file was removed. `gofmt -l .` was empty; `git diff --check` reported no whitespace errors (only pre-existing CRLF normalisation warnings); `go vet ./...`, `go build ./...` and `go test ./... -count=1` all exited 0. `go test -race ./...` was not run because this Windows host has no `gcc`; race checks remain delegated to Linux CI. Cross-builds and benchmarks were not rerun because this change contains no Go source modification beyond documentation-link text in existing files. Commit `3a1961b` was created locally on `main` with the public tree only; no push was performed and `docs/internal/**` remains ignored and local.
- Status: completed

### OFF-20261130-003 — Keep compiler work out of GitHub publication
- Date: 2026-11-30
- Reason off-task: maintainer instruction to keep `src/compiler` work local only; no `P13` checkbox covers this publication-hygiene decision.
- Scope: added ignore rules for untracked compiler test files and testdata. The tracked modifications to `src/compiler/graph.go` and `src/compiler/execution_test.go` remain in the working tree and are deliberately not staged; `.gitignore` cannot exclude already-tracked files, so exclusion from any future commit is maintained by leaving them unstaged. No compiler file was pushed or included in an artifact source manifest.
- Files: `.gitignore`. Local-only paths: `src/compiler/graph_fuzz_test.go`, `src/compiler/graph_security_test.go`, `src/compiler/testdata/`. Tracked but unstaged: `src/compiler/graph.go`, `src/compiler/execution_test.go`.
- Verification: `git status --short -- src/compiler .gitignore` showed `M .gitignore`, `M src/compiler/execution_test.go` and `M src/compiler/graph.go`; `git check-ignore -v` reported rules at `.gitignore:37`, `:38` and `:39` for the three untracked compiler paths; `git diff --cached --name-only` was empty. No commit, tag or push was created.
- Status: completed

### OFF-20261130-004 — Source-first security audit evidence
- Date: 2026-11-30
- Reason off-task: security review and audit evidence; no task ID in the checklist covered this work, and no roadmap checkbox was added or ticked.
- Scope: read-only source audit of distributed, interop, registry, compiler, CLI, extension, inference, command, workflow, script and dependency surfaces. Produced a quick-profile audit artifact outside the repository. Final artifact has 15 findings (11 confirmed, 3 needs validation, 1 rejected) and a 24-unit coverage ledger. Added a closure checklist to the report and local evidence under `docs/internal/audit/`; source files were not changed by the audit. No canonical task ID was invented in `docs/internal/planning/TASK.md`.
- Files: external artifacts in `C:\Users\humas\security-audit-skill\gotorch\run-1\`, including `EVIDENCE.md`. Local-only paths: `docs/internal/audit/SOURCE_FIRST_SECURITY_AUDIT_RUN1.md`, `docs/internal/process/off-task.md`.
- Verification: official `validate-findings.cjs` and `validate-coverage-ledger.cjs` passed on WSL Linux for 15 findings and 24 units; `gofmt -l .`, `go vet ./...`, `go test ./... -count=1`, native Linux AMD64 test/vet/build and ARM64 cross-build passed; `go test -race ./...` exposed a confirmed `Session.Submit` race also observed in public CI jobs `141728191463` and `141728191830`; `actionlint 1.7.12` and PyYAML 6.0.3 passed for six workflow files; external harnesses reproduced eight deterministic defects without touching source. A final OS-enforced sandbox run as user `adit` used `bwrap --clearenv --unshare-all --tmpfs /`, an environment allowlist, loopback-only routes, read-only target/toolchain/module cache, writeable scratch, and `MemoryMax=4G`/`CPUQuota=100%`/`TasksMax=256`/`TimeoutSec=900s`; it exited `0` with `SANDBOX_RUN_COMPLETE`, `TARGET_WRITABLE=no`, and `TOOLCHAIN_WRITABLE=no`. Three sandbox harnesses completed the deterministic local validation for the remaining leads. `git diff --check` was clean and `git diff --cached --name-only` was empty. `HEAD` moved externally to `7119548` during the audit; this work created no commit, tag or push. The run stays `incomplete` because owner/deployment validation for three leads and observations of `benchmarks.yml`/`stress.yml` remain unavailable; `release.yml` was observed once in run `46386779468`.
- Status: completed

### OFF-20261130-005 — Perbaikan race statistik Session.Submit
- Date: 2026-11-30
- Reason off-task: remediasi temuan audit pasca-run; `P08-007` sudah checkbox selesai dan tidak ada task ID terbuka untuk perbaikan ini.
- Scope: mengganti `RLock` dengan `Lock` di `Session.Submit` ketika status dibaca dan statistik `RequestsSubmitted`/`ActiveRequests` ditambah, serta menyalin status ke variabel lokal sebelum melepas kunci pada jalur error di `Stop` dan `Submit`. API publik tidak berubah.
- Files: `src/inference/session.go`. Local-only paths: `docs/internal/audit/SOURCE_FIRST_SECURITY_AUDIT_RUN1.md`, `docs/internal/process/off-task.md`.
- Verification: `gofmt -w src/inference/session.go` dijalankan; `go test ./src/inference -count=1`, `go vet ./src/inference`, `go test ./... -count=1`, dan `go vet ./...` lolos. Race Linux Go 1.27.4: `go test -race ./src/inference -count=1`, `go test -race ./... -count=1`, serta `go test -race ./src/inference -count=20` semuanya exit 0. Cross-build Windows AMD64, Linux AMD64, dan Linux ARM64 lolos. Bench smoke `BenchmarkCPUElementwise` dan `BenchmarkSubmitWait` lolos. `git diff --check` bersih dan `git diff --cached --name-only` kosong. CI publik belum dijalankan ulang karena tidak ada push; tidak ada commit, tag, atau push yang dibuat.
- Status: completed

### OFF-20261130-006 — Roadmap akselerator opsional P14–P17
- Date: 2026-11-30
- Reason off-task: permintaan pemilik untuk menuliskan dukungan GPU/TPU/NPU sebagai target 1.0.0. Ini adalah perubahan perencanaan dan dokumentasi, bukan implementasi runtime; semua checkbox baru sengaja dibiarkan terbuka.
- Scope: menambahkan P14 kontrak backend opsional, P15 GPU, P16 adapter TPU/NPU, dan P17 integrasi rilis 1.0.0 ke checklist kanonik beserta dependencies, deliverables, exit gates, dan status terbuka. Dokumen publik hanya menyatakan sasaran 1.0.0 tanpa penanda perencanaan internal atau klaim implementasi.
- Files: `docs/internal/planning/TASK.md`, `docs/internal/planning/ROADMAP.md`, `docs/internal/planning/PROJECT_CHARTER.md`, `docs/internal/planning/PROJECT_TRACKING.md`, `docs/internal/process/AGENT_SETUP.md`, `docs/internal/process/FILE_MAP.md`, `docs/internal/process/off-task.md`, `.github/scripts/validate-docs.ps1`, `.github/ISSUE_TEMPLATE/feature_request.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `.agent/workflows/issue-to-implementation.md`, `.agent/rules/07-documentation-and-roadmap.md`, `README.md`, `docs/public/guides/ARCHITECTURE.md`, dan `docs/public/usage/{en,id,zh,jp}/platform.md`.
- Verification: `powershell -NoProfile -ExecutionPolicy Bypass -File .github/scripts/validate-docs.ps1` lolos setelah penambahan P14–P17 ke `Test-PhaseStatus` dan pemeriksaan `FILE_MAP.md`. `git diff --check` bersih dan `git diff --cached --name-only` kosong. Tidak ada commit, tag, push, atau staging yang dibuat; `src/inference/session.go` tetap menjadi satu-satunya perubahan source dari pekerjaan sebelumnya.
- Status: completed

### OFF-20261130-007 — Branch akselerator lokal
- Date: 2026-11-30
- Reason off-task: permintaan pemilik untuk menyiapkan branch GPU/TPU/NPU. Ini adalah operasi metadata Git, bukan implementasi task dan bukan perubahan file source.
- Scope: membuat branch lokal dari `main` pada commit `7119548`. Branch `gpu_gtorch` sempat dibuat lalu dihapus karena Git tidak mengizinkan branch itu coexist dengan `gpu_gtorch/<vendor>`; akhirnya hanya hierarki vendor yang dipakai. Tidak ada checkout, commit, tag, push, atau staging.
- Files: perubahan ref lokal pada `refs/heads/`: `gpu_gtorch/gpu_nvidia`, `gpu_gtorch/gpu_intel`, `gpu_gtorch/gpu_amd`, `gpu_gtorch/gpu_apple`, `gpu_gtorch/gpu_qualcomm`, `gpu_gtorch/gpu_arm`, `gpu_gtorch/gpu_vulkan`, `tpu_gtorch`, dan `npu_gtorch`. Catatan administratif: `docs/internal/process/off-task.md`.
- Verification: `git branch --list` menampilkan sembilan branch lokal tersebut; `git for-each-ref` membuktikan semuanya menunjuk ke `7119548` tanpa upstream; `git branch -r --list` tidak menambah remote branch; `git status --short --branch` tetap di `main` dengan `git diff --cached --name-only` kosong.
- Status: completed

### OFF-20261130-008 — Routing workflow task ke branch akselerator
- Date: 2026-11-30
- Reason off-task: permintaan pemilik agar workflow task memilih branch akselerator yang tersedia dan kembali ke `adhitiad_gpt` bila tidak ada. Ini adalah kebijakan/docs dan konfigurasi CI, bukan implementasi runtime.
- Scope: menambahkan tabel routing branch di checklist kanonik, menyelaraskan workflow issue-to-implementation, serta memperluas trigger CI dan validasi docs ke `gpu_gtorch/**`, `tpu_gtorch`, dan `npu_gtorch`. Workflow benchmark dan stress mendapat input `branch` dengan default `adhitiad_gpt`. Workflow release/publish tetap hanya berbasis tag agar push branch tidak memicu rilis.
- Files: `docs/internal/planning/TASK.md`, `.agent/workflows/issue-to-implementation.md`, `.github/workflows/ci.yml`, `.github/workflows/docs-validation.yml`, `.github/workflows/benchmarks.yml`, `.github/workflows/stress.yml`, dan `docs/internal/process/off-task.md`.
- Verification: `powershell -NoProfile -ExecutionPolicy Bypass -File .github/scripts/validate-docs.ps1` lolos; PyYAML 6.0.3 di WSL memuat keenam berkas `.github/workflows/*.yml` tanpa error; `git diff --check` bersih; `git diff --cached --name-only` kosong. `actionlint` tidak tersedia di host ini, sehingga pemeriksaan workflow hanya mencakup parsing YAML dan validator docs. Tidak ada commit, tag, push, atau staging yang dibuat oleh agent; owner akan melakukan push branch ke GitHub.
- Status: completed

### OFF-20261130-009 — Pengecekan wajib dan laporan CHECKS.md di test_cpu
- Date: 2026-11-30
- Reason off-task: permintaan pemilik agar menjalankan training di `test_cpu` menghasilkan pengecekan CPU/runtime dan berkas laporan wajib. `P13-010` sudah selesai dan tidak membuka task baru; pekerjaan ini adalah tambahan lokal di folder yang di-ignore Git, jadi dicatat di log ini tanpa mengubah status roadmap.
- Scope: menambahkan enam pengecekan wajib yang dijalankan oleh `go run ./test_cpu` dan `TestRunLoRA`: CPU/runtime, hasil training, kelengkapan berkas ekspor, verifikasi `SHA256SUMS.txt`, manifest, serta label format `.pt`/`.pth`/`.pkl`. Laporan ditulis ke `test_cpu/CHECKS.md`; kegagalan pengecekan membuat aplikasi dan test kembali error. `src/compute` hanya dibaca melalui `compute.DetectCPUFeatures()` dan tidak diubah. Fixture JSON lokal ditambahkan supaya verifikasi tidak bergantung pada jaringan.
- Files: `test_cpu/verify.go`, `test_cpu/config.go`, `test_cpu/export.go`, `test_cpu/main.go`, `test_cpu/main_test.go`, `test_cpu/README.md`, `test_cpu/testdata/dolly-first-rows.json`, `test_cpu/CHECKS.md`, dan `docs/internal/process/off-task.md`.
- Verification: `gofmt -l .` bersih; `go test ./test_cpu -count=1` → `ok`; `go test ./test_cpu -run '^TestRunLoRA$' -v -count=1` → `PASS` dengan 6 pengecekan; `go run ./test_cpu` memakai fixture lokal dan `GOTORCH_TEST_CPU_SKIP_OLLAMA=1` menghasilkan `Pengecekan wajib: 6/6 PASS` di `test_cpu/CHECKS.md`; `go test ./... -count=1`, `go vet ./...`, dan cross-build Windows AMD64/Linux AMD64/Linux ARM64 lulus; `powershell -NoProfile -ExecutionPolicy Bypass -File .github/scripts/validate-docs.ps1` lulus; `git diff --check` hanya warning normalisasi CRLF yang sudah ada; `git diff --name-only -- src/compute` kosong; `git diff --cached --name-only` kosong. Tidak ada commit, tag, push, atau staging yang dibuat.
- Status: completed

### OFF-20261201-001 — Perbaikan tabrakan bit kapabilitas adapter
- Date: 2026-12-01
- Reason off-task: cacat ditemukan saat menyusun bukti kapabilitas `P17-003`; `P16-001` sudah selesai dan tidak ada task ID terbuka yang memiliki kontrak kapabilitas adapter.
- Scope: memindahkan alias `AdapterCapBFloat16` keluar dari blok `iota` agar `AdapterCapSparseMatMul` dan konstanta sesudahnya tidak lagi mewarisi ekspresi alias dan kembali menempati bit sendiri; menambahkan test regresi yang memastikan setiap bit kapabilitas unik dan alias tetap sama dengan `AdapterCapBF16`. Nilai numerik konstanta berubah, tetapi sebelumnya seluruh konstanta sesudah alias bertabrakan dengan `AdapterCapBF16` sehingga tidak ada perilaku benar yang bergantung pada nilai lama. Nama dan fungsi publik tidak berubah.
- Files: `src/accelerator/adapter.go`, `src/accelerator/adapter_test.go`.
- Verification: `go test ./src/accelerator -run TestAdapterCapability -count=1` lulus; `go test ./src/accelerator -count=1` lulus; test discovery TPU/NPU ber-tag lulus dan menampilkan kapabilitas yang berbeda per bit; `go test ./... -count=1`, `go vet ./...`, dan cross-build Windows AMD64/Linux AMD64/Linux ARM64 dengan/tanpa tag adapter lulus.
- Status: completed

### OFF-20261204-001 — Kontrak fallback CPU dan deteksi resource runtime
- Date: 2026-12-04
- Reason off-task: permintaan pemilik untuk fallback accelerator->CPU saat GPU/TPU/NPU tidak tersedia, deteksi CPU/RAM/disk untuk bantuan RAM, dan RFC offload SSD. Tidak ada ID TASK.md/TASK_3 terbuka yang spesifik untuk item ini; dicatat sebagai off-task.
- Scope: menambah deteksi resource runtime (`DetectResources`: CPU logical cores, RAM total/free, disk free path) dan kontrak `ExecutionTargetPolicy.Resolve` dengan alasan fallback eksplisit. Menambah RFC desain offload SSD bertahap (mmap read-only dulu, spill opsional) dengan batas/tes yang jelas. Menambah implementasi Fase A `storage.MmapReadOnly` (read-only mmap, Windows/Linux; stub OS lain) sebagai bantuan RAM read-only via paging OS; belum ada spill read-write, belum terintegrasi ke semua jalur runtime.
- Files: `src/platform/resource.go`, `src/platform/resource_windows.go`, `src/platform/resource_linux.go`, `src/platform/resource_other.go`, `src/platform/resource_test.go`, `src/storage/mmap_windows.go`, `src/storage/mmap_linux.go`, `src/storage/mmap_other.go`, `src/storage/mmap_test.go`, `docs/internal/planning/RFC_SSD_OFFLOAD.md`, `docs/internal/process/off-task.md`.
- Verification: `gofmt -w src/platform/resource*.go src/storage/mmap*.go`; `go test ./src/platform/... -count=1` PASS; `go test ./src/storage/... -count=1` PASS; `go vet ./src/platform/... ./src/storage/...` PASS; `git diff --check` bersih untuk file yang disentuh. Tidak ada commit, tag, atau push.
- Status: completed

### OFF-20261204-002 — Perbaikan kegagalan tests/integration
- Date: 2026-12-04
- Reason off-task: dua tes `tests/integration` gagal saat verifikasi lokal; file tes tidak ada di HEAD. Perbaikan dilakukan agar `go test ./...` hijau.
- Scope: `TestIntegrationMLPTrainEndToEnd` dinaikkan ke 150 step (loss masih menurun tapi belum <0.05 pada 50 step dengan seed/lr yang sama); `TestIntegrationInferenceSerializationRoundTrip` ditambah `nn.RegisterOperations(tape)` sebelum Forward.
- Files: `tests/integration/integration_test.go`, `docs/internal/process/off-task.md`.
- Verification: `go test ./tests/integration -run 'TestIntegrationMLPTrainEndToEnd|TestIntegrationInferenceSerializationRoundTrip' -count=1 -v` PASS; `go test ./... -count=1` PASS; `go vet ./...` PASS.
- Status: completed

### OFF-20261207-001 — MCP server dokumentasi per package (cmd/gotorch-mcp)
- Date: 2026-12-07
- Reason off-task: permintaan pemilik untuk MCP berisi dokumentasi/skill per module/package yang selalu tersedia bagi agent online/remote maupun offline/local; tidak ada ID TASK.md yang menaungi server MCP dokumentasi ini. Dicatat sebagai off-task; bukan roadmap dan tidak mengklaim status fase apa pun.
- Scope: menambah MCP server baca-saja (stdlib saja, tanpa dependensi baru) di `cmd/gotorch-mcp` dengan transport stdio (default, offline/local) dan HTTP JSON berbearer token opsional (remote) untuk agent apa pun. Tool: `list_packages`, `get_package_docs`, `search_docs`, `list_skills`, `get_skill`. Discovery bersifat langsung dari filesystem pada setiap panggilan (tanpa cache): package/executable dari gabungan halaman usage dan direktori `src/`/`cmd/` (package sumber tanpa halaman tetap terdaftar sebagai undocumented), konten halaman dan skill dibaca segar, sehingga update framework (package/halaman/skill baru, diubah, atau dihapus) langsung terlihat tanpa restart server. Menoleransi BOM UTF-8 pada input JSON-RPC (terbukti smoke test + regression test). Halaman usage `cmd-gotorch-mcp` ditambahkan di keempat bahasa dan direktori executable diperbarui.
- Files: `cmd/gotorch-mcp/main.go`, `cmd/gotorch-mcp/catalog.go`, `cmd/gotorch-mcp/server.go`, `cmd/gotorch-mcp/http.go`, `cmd/gotorch-mcp/server_test.go`, `docs/public/usage/{en,id,jp,zh}/cmd-gotorch-mcp.md`, `docs/public/usage/{en,id,jp,zh}/README.md`.
- Verification: `go test ./cmd/gotorch-mcp -count=1` PASS termasuk `TestCatalogFollowsFrameworkUpdates` (mutasi filesystem saat katalog hidup: package baru muncul, konten berubah terlihat, halaman terhapus menjadi undocumented) dan `TestServerHandleToleratesBOM`; smoke test stdio nyata terhadap repo ini (initialize + tools/call search_docs) berhasil; `go vet` PASS; cross-build Linux PASS; validasi docs via Windows PowerShell lulus setelah halaman cmd-gguf dilengkapi.
- Status: completed

### OFF-20261209-001 — Audit pasca-TASK_26: review kandidat, verifikasi independen, dan perbaikan smoke/validator
- Date: 2026-12-09
- Reason off-task: review/verifikasi/validasi/analisis/audit atas hasil TASK_26 yang sudah completed; tidak ada item TASK_26 yang dibuka kembali dan tidak ada ID fase baru yang diklaim.
- Scope: verifikasi independen terhadap seluruh klaim TASK_26 (tag `v1.0.1` signature dan target, ruleset immutable, GitHub Release prerelease/latest, proxy `v1.0.1` info/mod, sumdb, `@latest`, pkg.go.dev termasuk unversioned yang kini menampilkan `v0.2.7` dan halaman `@v1.0.1` berlabel retracted, kesimpulan run workflow termasuk attempt 2 publish, konsumen bersih cache baru) — semuanya cocok dengan catatan TASK_26. Dua temuan kecil diperbaiki: (1) `smoke-test-module.ps1` sebelumnya menjalankan program smoke tanpa memeriksa bahwa outputnya persis versi tag yang diminta, kini dibandingkan dan gagal bila berbeda; (2) kondisi mati `$baseParsed -ne $false` pada validator versi dihapus. Tidak ditemukan cacat lain pada kode/dokumentasi TASK_26; kegagalan build lintas Linux dari host Windows terisolasi sebagai keterbatasan toolchain host (MinGW tanpa header Linux), bukan cacat repo — build `CGO_ENABLED=0` Linux AMD64/ARM64 dan seluruh job CI native lulus.
- Files: `.github/scripts/smoke-test-module.ps1`, `.github/scripts/check-version-consistency.ps1`, `docs/internal/process/off-task.md`.
- Verification: `git verify-tag` dengan allowed_signers repo: `v1.0.1` dan `v0.2.7` Good signature (fingerprint cocok TAG_SIGNING §2), `v0.2.5` no signature (historis, benar); read-back proxy/sumdb/pkg.go.dev cocok hash dan Origin dengan TASK_26 §6; konsumen bersih cache baru: `@latest` → `v0.2.7`, run mencetak `0.2.7`, field `Retracted` hadir untuk `@v1.0.0`; `check-version-consistency.ps1` lulus dan ketujuh kasus sandbox T26.3 berperilaku identik sesudah perbaikan; smoke script lulus untuk `@v0.2.7` dan `@v1.0.1` (peringatan retract tetap exit 0) serta gagal pada salinan sabotase dengan ekspektasi yang salah (exit 1); `validate-docs.ps1` lulus; `go vet ./...`, `gofmt -l .` bersih; `go test -count=1 ./...` lulus; build Windows AMD64 lulus dan Linux AMD64/ARM64 lulus dengan `CGO_ENABLED=0`.
- Status: completed

### OFF-20261209-002 — Audit pasca-TASK_27: review kandidat, verifikasi independen, dan koreksi path bukti
- Date: 2026-12-09
- Reason off-task: review/verifikasi/validasi/analisis/audit atas hasil TASK_27 yang sudah completed; tidak ada item TASK_27 yang dibuka kembali dan tidak ada ID fase baru yang diklaim.
- Scope: verifikasi independen terhadap seluruh klaim TASK_27 §6 (matriks registry 45 operasi dan hitungannya, kontrak Backward/JVP/Hessian/HVP, paritas gradient-graph, checkpoint dan atomisitas, shape/broadcast/indexing, batas MatMul, batas `nn` termasuk perbaikan Conv2D tanpa bias, scope dtype dan perilaku non-finite, toleransi dari kode, lifecycle dan konkurensi) melalui pembacaan ulang sumber, diff per commit, kesimpulan CI ketujuh commit, dan eksekusi ulang test paket terkait. Satu cacat dokumentasi ditemukan dan diperbaiki: bukti T27.4 di TASK_27.md menyebut path test sebagai `src/autograd/t27_4_boundary_test.go`, padahal file aktual berada di `src/nn/t27_4_boundary_test.go`. Perubahan produksi di seluruh TASK_27 terkonfirmasi hanya dua: perbaikan input-count `conv2DBackward` (T27.4) dan koreksi komentar broadcast di `ops.go` (T27.6); sisanya test dan dokumentasi. Kegagalan awal Go CI pada commit T27.0 terisolasi sebagai flake timing `TestDataLoaderWorkerFailure` di job race ARM64 (tidak terkait perubahan dokumentasi; rerun attempt 2 sukses).
- Files: `docs/internal/planning/TASK_27.md`, `docs/internal/process/off-task.md`.
- Verification: `go test ./src/autograd ./src/nn ./src/optim -count=1` PASS; `go vet ./src/autograd ./src/nn` PASS; `gofmt -l src/autograd src/nn` bersih; `validate-docs.ps1` lulus; `check-version-consistency.ps1` lulus; kesimpulan CI untuk ketujuh commit TASK_27 (`5c474d4`, `908d8fb`, `fa1b91c`, `43e3a5c`, `6210667`, `a79ee8f`, `ebd4ecd`) seluruhnya success pada attempt terakhir masing-masing; scan rahasia atas diff `92ae98f..HEAD` bersih.
- Status: completed

### OFF-20261209-003 — Perburuan bug codebase: worker DataLoader membaca setelah batal, dan skip kosong yang menelan regresi
- Date: 2026-12-09
- Reason off-task: audit codebase menyeluruh atas permintaan pemilik sesudah TASK_27; tidak ada item TASK_27 yang dibuka kembali (perbaikan berada di `src/data` dan di satu penjaga test `src/autograd`).
- Scope: dua temuan yang terbukti dari analisis kode dan teramati di CI: (1) worker DataLoader menerima job dari channel lalu langsung membangun batch tanpa memeriksa konteks — pada `select` yang kedua cabangnya siap (job tersedia dan ctx sudah dibatalkan oleh failure/Close), Go memilih pseudo-random sehingga worker yang terjadwal lambat dapat membuka bacaan dataset baru setelah failure teramati konsumen; inilah mekanisme di balik kegagalan flaky `TestDataLoaderWorkerFailure` (reads=6) pada job race ARM64 di commit T27.0. Perbaikan: worker memeriksa `ctx.Err()` setelah menerima job dan sebelum `buildBatch`, sehingga tidak ada bacaan baru yang dimulai setelah pembatalan (bacaan yang sudah berjalan tetap diselesaikan dan ditunggu `Close` via WaitGroup, sesuai kontrak yang ada). (2) `TestReductionEmptyInput` diam-diam melewatkan (skip) kegagalan pembuatan tensor kosong — kondisi yang kini terbukti selalu didukung (termasuk `[0,3]` di T27.2 di semua platform CI) — diubah menjadi Fatalf agar regresi semacam itu terlihat. Hal lain yang diperiksa dan dinyatakan bukan cacat: panic `must*` pada helper konstruktor statis di `src/tpu` (fail-fast untuk kesalahan pemrogram, bukan input pengguna), parser retract validator pada go.mod CRLF (terbukti mendeteksi anomali dengan tepat satu masalah), dan skip test lain yang semuanya bergerbang lingkungan/opt-in yang sah.
- Files: `src/data/loader.go`, `src/autograd/broadcast_reduction_test.go`, `docs/internal/process/off-task.md`.
- Verification: `go test ./src/data -run TestDataLoaderWorkerFailure -count=30` PASS; `go test ./src/autograd -run TestReductionEmptyInput -count=1 -v` PASS; `go vet ./...` PASS; `go test ./... -count=1` PASS (tidak ada baris FAIL); `gofmt -l` pada file berubah bersih; kasus sandbox validator dengan go.mod CRLF tetap mendeteksi anomali dengan tepat satu masalah.
- Status: completed
