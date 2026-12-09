# Model Artifact Compatibility & Provenance Matrix

> **Status:** Evidence-backed for local registry reference implementation (Windows AMD64 verified in this workspace; Linux AMD64 and Linux ARM64 native execution covered by CI for the committed baseline, with current changes cross-built for all three platforms).

## Scope

Matriks ini mencakup lifecycle artefak model lokal (manifest/registry/import/verify/resolve/lifecycle) yang diimplementasikan di `src/registry`.

## Compatibility matrix

| Area | Status | Evidence | Limits / notes |
|---|---|---|---|
| Model manifest schema v1 parse/validate | Supported (local, legacy read) | `src/registry/model_manifest*.go`, `model_manifest_test.go` | Unknown field ditolak; field wajib divalidasi; ukuran/jumlah dibatasi konstanta. Manifest v1 yang membawa field interchange v2 ditolak eksplisit. |
| Model manifest schema v2 interchange fields | Supported (local) | `model_manifest_interchange.go`, `interchange_test.go` | `tensor_schemas`, `operator_requirements` (domain/opset), tokenizer `vocabulary_digest`/`vocabulary_size`/`special_tokens`, dan `conversion` report; semuanya opsional dan divalidasi struktural sebelum resolusi/impor. |
| Python-produced fixture consumption | Supported (subset) | `src/registry/testdata/polyglot-python/`, `polyglot_fixture_test.go`, `tools/polyglot-python-export/` | Manifest skema 2 + Safetensors float32 dari toolchain Python ter-pin (torch 2.15.0, safetensors 0.8.0, NumPy 2.4.6) divalidasi/di-resolve/diimpor dan dibaca numeriknya oleh Go tanpa runtime Python. |
| Local registry metadata (list/lookup/resolve/publish) | Supported (local) | `local_provider.go`, `local_provider_test.go` | File registry atomik; path root tervalidasi. |
| Local CAS blob store (put/open/verify/has) | Supported (local) | `cas.go`, `cas_test.go`, `local_provider_test.go` | SHA-256 content address; batas ukuran `MaxCASBlobBytes`. |
| Bounded staged local import | Supported (local) | `import.go`, `import_test.go` | Batas file/byte/total; staging + verify sebelum publish; cleanup saat gagal/cancel. |
| Digest verification before activation | Supported (local) | `verification.go`, `verification_test.go` | Fail-closed saat digest mismatch/ukuran/path invalid. |
| Optional signature policy (Ed25519) | Experimental | `verification.go`, `verification_test.go` | Hanya Ed25519; trust root/revocation by policy; tanpa integrasi KMS/HSM. |
| Capability resolution / immutable binding | Supported (local) | `resolve.go`, `resolve_test.go` | Hasil `compatible/unsupported/policy_rejected`; binding menyimpan revisi+manifest hash. |
| Alias/pin/rollback/GC | Supported (local) | `lifecycle.go`, `lifecycle_test.go` | GC butuh daftar `activeRevisions`; belum terhubung otomatis ke mmap/session handles. |
| Remote manifest import end-to-end | Supported (local reference) | `import_remote.go`, `import_remote_test.go` | Downloader blob dipasok aplikasi (`BlobDownloader`, dapat resumable); staging + verifikasi digest + publish atomik sama seperti impor lokal; origin remote tunduk allowlist policy. Hosted registry tidak disediakan. |

## Provenance matrix

| Field / control | Status | Notes |
|---|---|---|
| Digest SHA-256 per artefak | Supported | Wajib untuk verifikasi/aktivasi. |
| License/source/publisher metadata | Supported | Tersimpan di manifest/provenance/entry metadata; source commit adalah source revision. |
| Conversion report (interchange) | Supported | `conversion.tool/source_format/target_format` terisi bila laporan ada; `dropped_fields` wajib melaporkan field yang hilang saat konversi produser agar kehilangan terlihat sebelum aktivasi. |
| Verification result record | Supported | `VerificationResult`/`ProvenanceRecord`. |
| Signature verification | Optional (Ed25519) | Fail-closed bila required. |
| Private key / secret material in manifest metadata | Rejected | Guard metadata sensitif + PEM private key. |
| Origin allowlist for remote source | Supported (policy gate) | Fail-closed jika allowlist kosong saat origin remote diberlakukan. |

## Qualification notes

- Verifikasi lokal yang dijalankan: `go test ./src/registry -count=1`, `go vet ./src/registry/...` (Windows AMD64); fuzz terarah `FuzzParseRegistry` dan `FuzzParseModelManifest` (15 detik masing-masing, ratusan ribu eksekusi, tanpa crash).
- Contoh CLI/API: perintah `registry` pada `cmd/gotorch` (list/verify/export/import, ter-cover `registry_cmd_test.go` dan workflow proses `TestCLIProcessRegistryWorkflow`) dan `Example*` di `src/registry/example_test.go`.
- Cross-build paket registry + CLI untuk Windows AMD64, Linux AMD64, dan Linux ARM64 (`CGO_ENABLED=0`) terverifikasi; eksekusi native Linux adalah gerbang CI untuk commit yang terpush.
- Tidak ada klaim eksekusi model produksi dari keberhasilan registry/verify saja; runtime capability resolver dan test runtime tetap diperlukan.
