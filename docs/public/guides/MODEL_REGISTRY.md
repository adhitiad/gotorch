# Model Registry (Local-First)

> **Status:** Implemented (local reference provider). Remote providers are optional adapters; no hosted registry is required.

Panduan ini mendokumentasikan kontrak registry artefak model lokal yang tersedia saat ini.

## Cakupan

- Manifest model versioned (`registry.ModelManifest`, schema v2 saat ini; skema v1 tetap dapat dibaca) dengan identity, revision immutable, artifacts, architecture, tokenizer, dtypes, quantization, adapter dependencies, context limits, runtime requirements, license, source/publisher, provenance, dan status dukungan.
- Field interchange skema v2 (semua opsional, hanya sah pada v2): `tensor_schemas` (nama/shape/dtype/layout per tensor), `operator_requirements` (nama/domain/opset per operator), `conversion` (laporan konversi produser termasuk `dropped_fields`), serta `tokenizer.vocabulary_digest`, `tokenizer.vocabulary_size`, dan `tokenizer.special_tokens`. Nama format pada artefak saja tidak menjamin kompatibilitas; dukungan ditentukan loader/resolver untuk subset format, operator, dtype, dan arsitektur yang terdeklarasi.
- Provider lokal (`registry.LocalProvider`) dengan root filesystem aman, registry metadata atomik (`models.json`), dan CAS SHA-256 (`cas/`).
- Verifikasi digest artefak sebelum aktivasi (`VerifyManifestArtifactDigests`, `AuthorizeActivation`) dan policy signature opsional (Ed25519 verifier, trust root, revocation flag).
- Resolusi kapabilitas (`ResolveManifest`/`BindResolvedManifest`) dengan hasil `compatible` / `unsupported` / `policy_rejected`.
- Alias mutable, pin, rollback, dan GC yang mempertahankan revisi aktif/pinned.

## Konfigurasi provider lokal

```go
p, err := registry.NewLocalProvider("/path/to/registry-root", registry.DefaultLimits())
```

Layout root:

```text
<root>/
  models.json      # metadata registry (atomic write)
  pins.json        # pin revision immutable
  cas/sha256/...   # content-addressed blobs
  models/<name>/<revision>/... # artefak hasil import lokal bertahap
```

`DefaultLimits()` membatasi ukuran file registry dan inspeksi. Path import/artefak harus relatif dan aman (tanpa traversal/symlink escape).

## Import, verifikasi, resolve, alias/rollback

- Import lokal bertahap: `LocalProvider.ImportLocalManifest(ctx, srcDir, manifest, policy)`.
  - `ImportPolicy` membatasi `MaxFiles`, `MaxFileBytes`, `MaxTotalBytes`, dan `AllowedOrigins`.
  - Artefak disalin ke staging, digest diverifikasi, lalu dipublish atomik; kegagalan/cancel tidak mengekspos model siap.
  - Manifest yang diimpor ditulis sebagai `registry-manifest.json` di direktori model hasil publikasi dan ditunjuk dari `Entry.Manifest`, sehingga provenance, digest, dan field interchange bertahan setelah import. Nama berkas ini sengaja berbeda dari `model-manifest.json` milik bundle interop.
- Verifikasi metadata/artefak registry: `registry.Verify` / `registry.VerifyAll`.
- Aktivasi/keputusan verifikasi: `AuthorizeActivation` (fail-closed saat signature required/policy invalid).
- Resolusi: `ResolveManifest` / `BindResolvedManifest` (binding immutable, bukan alias mutable). Kebutuhan operator beropset (skema v2) hanya kompatibel bila `RuntimeCapabilities.MaxOperatorOpset` dinyatakan runtime dan tidak lebih kecil dari opset kebutuhan; batas opset yang tidak dinyatakan berarti tidak kompatibel.
- Parsing manifest menolak field tak dikenal pada semua tingkat (`DisallowUnknownFields`) dan versi skema di luar {1, 2}; kegagalan validasi bersifat deterministik dan tidak mempublikasikan apa pun.
- Lifecycle: `SetAlias`/`PromoteAlias`/`RollbackAlias`, `PinRevision`/`UnpinRevision`, `GarbageCollect(ctx, activeRevisions)`.

## Lisensi dan provenance

- Manifest menyimpan `license`, `source.publisher`, `source.url`, `source.commit`, dan `provenance`.
- `NewProvenanceRecord` mencatat publisher/source/retrieved_at/license/digest + hasil verifikasi.
- Jangan menyimpan secret/private key dalam manifest/metadata. Field metadata sensitif (`token`, `secret`, `password`, `credential`, `api_key`, `private_key`) ditolak; signature PEM private key ditolak.

## Keterbatasan operasional

- Local filesystem adalah reference provider. Provider remote/object storage belum diimplementasikan; allowlist origin tersedia untuk gate retrieval remote.
- Download resumable blob ada di `src/hub`; wiring import manifest multi-artifact remote end-to-end belum lengkap.
- Signature verifier bawaan saat ini: Ed25519. Trust root/key rotation/revocation dimodelkan oleh policy; integrasi KMS/HSM eksternal belum ada.
- GC menerima daftar `activeRevisions`; integrasi otomatis dengan handle mmap/sesi runtime masih perlu wiring lebih lanjut.
- Keberhasilan lookup/download/verify digest bukan bukti model executable untuk semua runtime; gunakan resolver kapabilitas dan test yang sesuai.
