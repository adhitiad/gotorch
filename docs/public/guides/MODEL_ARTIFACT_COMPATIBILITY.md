# Model Artifact Compatibility & Provenance Matrix

> **Status:** Evidence-backed for local registry reference implementation (Windows AMD64 verified in this workspace). Linux/ARM64 native qualification remains required before claiming cross-platform parity.

## Scope

Matriks ini mencakup lifecycle artefak model lokal (manifest/registry/import/verify/resolve/lifecycle) yang diimplementasikan di `src/registry`.

## Compatibility matrix

| Area | Status | Evidence | Limits / notes |
|---|---|---|---|
| Model manifest schema v1 parse/validate | Supported (local) | `src/registry/model_manifest*.go`, `model_manifest_test.go` | Unknown field ditolak; field wajib divalidasi; ukuran/jumlah dibatasi konstanta. |
| Local registry metadata (list/lookup/resolve/publish) | Supported (local) | `local_provider.go`, `local_provider_test.go` | File registry atomik; path root tervalidasi. |
| Local CAS blob store (put/open/verify/has) | Supported (local) | `cas.go`, `cas_test.go`, `local_provider_test.go` | SHA-256 content address; batas ukuran `MaxCASBlobBytes`. |
| Bounded staged local import | Supported (local) | `import.go`, `import_test.go` | Batas file/byte/total; staging + verify sebelum publish; cleanup saat gagal/cancel. |
| Digest verification before activation | Supported (local) | `verification.go`, `verification_test.go` | Fail-closed saat digest mismatch/ukuran/path invalid. |
| Optional signature policy (Ed25519) | Experimental | `verification.go`, `verification_test.go` | Hanya Ed25519; trust root/revocation by policy; tanpa integrasi KMS/HSM. |
| Capability resolution / immutable binding | Supported (local) | `resolve.go`, `resolve_test.go` | Hasil `compatible/unsupported/policy_rejected`; binding menyimpan revisi+manifest hash. |
| Alias/pin/rollback/GC | Supported (local) | `lifecycle.go`, `lifecycle_test.go` | GC butuh daftar `activeRevisions`; belum terhubung otomatis ke mmap/session handles. |
| Remote manifest import end-to-end | Unsupported (not wired) | N/A | `hub` punya resumable blob fetch; belum ada flow publish manifest multi-artifact remote end-to-end. |

## Provenance matrix

| Field / control | Status | Notes |
|---|---|---|
| Digest SHA-256 per artefak | Supported | Wajib untuk verifikasi/aktivasi. |
| License/source/publisher metadata | Supported | Tersimpan di manifest/provenance/entry metadata. |
| Verification result record | Supported | `VerificationResult`/`ProvenanceRecord`. |
| Signature verification | Optional (Ed25519) | Fail-closed bila required. |
| Private key / secret material in manifest metadata | Rejected | Guard metadata sensitif + PEM private key. |
| Origin allowlist for remote source | Supported (policy gate) | Fail-closed jika allowlist kosong saat origin remote diberlakukan. |

## Qualification notes

- Verifikasi lokal yang dijalankan: `go test ./src/registry -count=1`, `go vet ./src/registry/...` (Windows AMD64).
- Belum diverifikasi pada Linux AMD64/Linux ARM64 di perubahan ini.
- Tidak ada klaim eksekusi model produksi dari keberhasilan registry/verify saja; runtime capability resolver dan test runtime tetap diperlukan.
