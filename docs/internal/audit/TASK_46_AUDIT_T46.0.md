# TASK 46 — Audit T46.0: Pemetaan Runtime/API dan Threat Model

Tanggal audit: 2026-12-14.
Dokumen ini adalah audit + pemetaan sumber-ke-tool untuk T46.1–T46.6. Ia bukan klaim implementasi: tidak ada perubahan kode pada item ini, dan tidak ada runtime MCP tool yang tersedia oleh dokumen ini.

> **Status snapshot:** audit ini merekankan keadaan **sebelum** T46.1. T46.1–T46.6 kemudian mengimplementasikan (atau menunda) alat runtime berdasarkan keputusan ini. Lihat `docs/internal/planning/TASK_46.md` untuk status kanonik terbaru.

## 1. Ruang lingkup dan metode

Audit mencakup:

| Berkas/Paket | Peran |
| --- | --- |
| `cmd/gotorch-mcp/server.go` | JSON-RPC MCP server, dispatch tool, skema argumen, batas payload |
| `cmd/gotorch-mcp/catalog.go` | Katalog filesystem, pembacaan terbatas, penolakan traversal |
| `cmd/gotorch-mcp/http.go`, `transport.go` | Transport HTTP, Origin, authentication bearer, batas konkurensi/timeout |
| `cmd/gotorch-mcp/protocol_*.go` | Lifecycle protokol modern 2026-07-28 dan legacy 2025-03-26 |
| `src/registry/registry.go` | Model registry lokal: `Entry`, `Registry`, `Resolve` (nama / alias / `name@revision`) |
| `src/inference/model_artifact.go` | Kontrak artefak: `ModelArtifact`, `ModelDescriptor`, `ModelManifest`, `LoadedModel`, `SessionTrackedModel`, `ModelFormat` |
| `src/inference/model_runtime.go` | Runtime model: `ModelRuntime`, `ModelIdentity`, `CapabilitySnapshot`, `ModelLimits`, `ModelBackend.Infer`, `Run`, `Load`, `Drain`, `Close`, stats |
| `src/inference/session.go` | `ModelSession`, inferensi per-sesi, lifecycle sesi |
| `src/inference/gguf_model.go`, `gguf_generate.go` | Loader GGUF, generator prefill/decode, bounded generation |
| `src/interop/onnx_registry.go`, `onnx_execute.go`, `onnx_capability.go` | Registry operator tertutup, ekssekutur ONNX, negosiasi kapasitas per-backend |
| `src/interop/artifact_conformance_test.go` | Harness conformance adapter artefak (SafeTensors/GGUF/native/ONNX) |
| `src/memory/budget.go` | Kontrak `Budget`/`Reservation`, kategori memori, admission control, kebijakan tekanan |
| `src/storage/residency.go`, `file_storage.go` | `Residency`, penyimpanan read-only, mapped storage opsional |
| `src/observability/registry.go` | Registry observasi, metrik, pelacakan |
| `src/errs/errors.go` | Sentinel error: `ErrUnauthenticated`, `ErrUnauthorized`, `ErrResourceExhausted`, `ErrInvalidState`, `ErrUnsupportedBackend`, dll. |
| `src/identity` | `ResourceOwner` (pemilik tenant untuk entri registry) |
| `docs/internal/planning/TASK_45.md` | TASK_45 selesai: server MCP dokumentasi read-only, transport aman, tidak ada alat runtime |
| `docs/internal/planning/TASK_13.md` | Produksi hardening, kebijakan keamanan, resource safety |
| `docs/internal/planning/TASK_14.md`, `TASK_15.md`, `TASK_19.md`, `TASK_21.md`, `TASK_30.md`, `TASK_32.md`, `TASK_36.md` | Workstream runtime model, memori, registry, observabilitas, inferensi teruji |

Baseline test dijalankan ulang: `go test ./cmd/gotorch-mcp ./src/registry ./src/inference ./src/interop ./src/memory ./src/storage ./src/observability -count=1` → **PASS** (lihat §12 untuk detail per paket).

Sumber otoritatif diambil ulang pada tanggal audit (kode dan test, bukan ringkasan pihak ketiga). Spesifikasi MCP 2026-07-28 merupakan rujukan transport yang sudah dimiliki TASK_45.

## 2. Inventaris runtime/API yang ada

### 2.1 Transport dan autentikasi MCP (TASK_45, selesai)

- `cmd/gotorch-mcp` menyediakan server JSON-RPC MCP dengan transport stdio dan HTTP POST JSON.
- TASK_45 telah menyelesaikan: protokol modern 2026-07-28 (`server/discover`, `_meta`, `resultType`, envelope ketat), Streamable HTTP, validasi `Origin`, batas body/respons/konkurensi/waktu, graceful shutdown, autentikasi bearer statis (constant-time), loopback default.
- **Batas:** autentikasi TASK_45 adalah bearer statis per-endpoint, bukan identitas multi-user atau otorisasi halus per-alat. Tidak ada prinsipal pemanggil yang disebarkan ke lapisan policy alat runtime.
- TASK_45 secara eksplisit **tidak** menyertakan alat model, inferensi, training, checkpoint mutation, deployment, shell, atau kode eksekusi (guardrail 3). TASK_46 adalah permukaan terpisah.

### 2.2 Registry model (src/registry, TASK_19)

- `Entry` menyimpan `Name`, `Version`, `Revision` (revisi immutable, opsional), `Aliases` (mutable, maksimum 16, masing-masing maksimum 64 byte), `Tags`, `Architecture`, `Tokenizer`, `DType`, `ArtifactFormat`, `Manifest`, `Runtime`, `Owner` (tenant opsional).
- Bounds dieksekusi: `MaxEntries=256`, `MaxArtifacts=64`, `MaxNameBytes=64`, `MaxVersionBytes=32`, `MaxRevisionBytes=128`, `MaxTags=16`, `MaxTagBytes=64`, `MaxPathBytes=1024`, file maksimum 1 MiB.
- `Registry.Add` menolak duplikat nama, duplikat revisi, dan alias yang bertabrakan dengan nama/model lain. `Registry.Resolve(ref)` menerima nama, alias, atau `"name@revision"`, read-only dan deterministik.
- `Parse(data, limits)` mengurai berkas registry dengan `DisallowUnknownFields`, batas ukuran, dan validasi setiap entri.
- **Batas:** registry tidak memuat bobot atau menjalankan model. Tidak ada manajer runtime multi-model yang memetakan alias ke `ModelRuntime` yang dimuat. Tidak ada allowlist khusus MCP runtime tools (hanya entri registry umum).

### 2.3 Model runtime dan inferensi (src/inference, TASK_14/TASK_15/TASK_30)

- `ModelRuntime(identity, caps, limits, backend)` mengelola lifecycle satu model: `New → Loading → Validating → Preparing → WarmingUp → Ready → Draining/Failed/Closed`.
- `ModelLimits{MaxInFlight, MaxQueue, MemoryLimitBytes, WorkspaceBytesPerRun}` dengan `Validate()`. `MaxQueue < 0` ditolak; workspace per run tidak boleh melebihi memory limit.
- `ModelBackend` interface: `Validate(ctx)`, `Prepare(ctx)`, `Warmup(ctx)`, `Infer(ctx, input) (any, error)`, `Close(ctx)`.
- `Run(ctx, input)`:
  - Menolak `ctx == nil` dan ctx yang sudah dihentikan.
  - `reserveSlot(ctx)` membatasi in-flight (`MaxInFlight`) dan antrean (`MaxQueue`), menghormati `ctx.Done()` dan drain.
  - Menolak bila state bukan `Ready` (`ErrInvalidState`), antrean penuh (`ErrResourceExhausted`), atau reservasi workspace melebihi batas memori (`ErrResourceExhausted`).
  - Melacak statistik: `Submitted`, `Completed`, `Failed`, `Rejected`, `InFlight`, `Queued`, `ReservedWS`, `QueueWaitNS`, `RunNS`, `LastRunNS`.
  - Cleanup deterministik via `defer`: melepas slot, menurunkan in-flight, mengurangi `ReservedWS`, broadcast `cond`.
  - Context diblokir selama `backend.Infer(ctx, input)` — pembatalan menyebarkan ke backend.
- `Load(ctx)` menjalankan validate→prepare→warmup, memeriksa `ctx.Err()` sebelum setiap langkah, gagal tertutup (`closeBackendOnce`) pada error.
- `Drain(ctx)` menolak request baru dan menunggu in-flight selesai. `Close(ctx)` drain lalu menutup backend sekali.
- `Snapshot()` mengembalikan `RuntimeSnapshot{Identity, State, Capabilities, Stats}`.
- `CapabilitySnapshot{Backend, DType, SupportsBatch, SupportsStreaming, MaxBatchSize, MaxSequenceLength}` — status kapasitas yang diamati, bukan klaim dari pendaftaran adapter.
- **Batas:** `Run` adalah **sinkron** — blokir sampai inferensi selesai atau ctx dibatalkan. Tidak ada run registry, ID run opaque, atau pengambilan hasil asinkron. Satu `ModelRuntime` terikat satu `ModelIdentity`; tidak ada multi-model manager yang memetakan alias ke runtime yang dimuat.
- `LoadedModel` (model_artifact.go): `Descriptor()`, `Manifest()`, `Tokenizer()`, `Forward(ctx, inputIDs, cache)`, `Close(ctx)`. `SessionTrackedModel` menambahkan `AcquireSession/ReleaseSession/TrimIdleCache`.

### 2.4 Artefak, deskriptor, dan manifest (src/inference/model_artifact.go)

- `ModelArtifact{Format, Path, Revision, Metadata, TensorInfos, Limits}` — representasi artefak terverifikasi integritas, belum dieksekusi. `Validate()` menolak format tidak didukung, path kosong, duplikat tensor, dan limit tidak valid.
- `ModelFormat`: `GGUF`, `ONNX`, `Safetensors`, `Native`, `Unknown`. `valid()` mencakup hanya empat format pertama.
- `ModelDescriptor{ID, Version, Kind, Format, QuantType, DType, VocabularySize, HiddenSize, Layers, QueryHeads, KeyValueHeads, MaxPositionEmbeddings, RoPETheta, TokenizerAlgorithm, TokenizerAssets, ContextLimit, SupportedTasks}`.
- `ModelManifest{Architecture, DescriptorID, DescriptorVersion, Revision, TokenizerAssets, VocabularyDigest, WeightSources, SourceDType, LoadDType, TiedWeights, InferenceModes, SupportedOperations, Checksums}` — setidaknya satu inference mode wajib.
- **Batas:** `ModelArtifact.Path` adalah jalur berkas/direktori sumber — tidak boleh ditoleransi sebagai input caller bebas untuk MCP runtime tools. Hanya alias terkonfigurasi yang boleh digunakan.

### 2.5 Backend dan kapasitas (src/interop, src/compute)

- `src/interop/onnx_registry.go`: registry operator tertutup (`ONNXExecutableOp`, `ExecutableOperators`, `LookupExecutableOperator`, `ValidateExecutableOperator`); menolak di luar daftar.
- `src/interop/onnx_capability.go`: `NegotiateONNXCapabilities` per-backend via `Supens` pada pemanggilan representatif; backend terdaftar yang tidak mendukung pemanggilan dilaporkan hilang dengan alasan.
- `src/compute/registry.go`: pendaftaran backend komputasi (Pure Go, SIMD, OpenBLAS optional).
- `src/interop/artifact_conformance_test.go`: harness conformance adapter artefak melalui jalur registry publik (`InspectArtifact/OpenArtifact`), bukan jalan pintas langsung ke implementasi adapter.
- **Batas:** pendaftaran adapter/backend **bukan** bukti bahwa perangkat atau eksekusi didukung (invarianta TASK_46 #8). Harus dilaporkan dengan tingkat bukti dan alasan fallback secara eksplisit.

### 2.6 Memori dan budget (src/memory, src/storage, TASK_15)

- `memory.Budget`/`Reservation` dengan kategori `heap`, `mapped_virtual`, `cache`, `workspace`, `kv_cache`, `request_staging`; `reserve/release`, kebijakan tekanan (`reject`/`queue`/`evict_idle_cache`/`bounded_materialization`), high-water, gagal reservasi, evicti, batas overflow.
- Per-model budget saat load GGUF (`LoadOptions.Budget`); per-request budget di `ModelSession.Infer` (`SessionOptions.Budget` + `RequestBytes`).
- `storage.Residency` (`OpenResidency/Acquire/Close/Stats`), `MmapReadOnly` (Linux/Windows, opsional), `BoundedReaderAt`, `ShardManifest.Validate`.
- `storage.Stats()`: open mappings, mapped bytes, outstanding handles. `ResidentBytes()` best-effort (Linux `/proc/self/statm`; Windows/other `ErrUnsupportedBackend`).
- **Batas:** memori mapped adalah strategi I/O/address-space, bukan jaminan bobot berada di luar RAM fisik. Tidak ada API publik unsafe mapped pointer/slice.

### 2.7 Observabilitas (src/observability, TASK_21)

- Korelasi ID (request, session, model revision, workflow run, worker, tenant).
- Metrik terikat (counter, gauge, histogram) dengan batas label; menolak nilai label yang dikontrol pengguna.
- Log terstruktur dengan redaksi default: rahasia, kredensial, prompt, completion, isi dokumen, dan payload alat tidak masuk ke label telemetri.
- API health/readiness terotentikasi; snapshot terbatasi (sesi, goroutine, antrean, file descriptor, mapping, cache, worker).
- Profil mahal bersifat opt-in dan terkontrol akses.
- **Batas:** redaction TASK_21 belum disambungkan ke alat MCP runtime (prompt/completion inferensi belum terredaksi di konteks MCP).

### 2.8 Manajemen identitas (src/identity)

- `ResourceOwner` digunakan `Entry.Owner` (tenant pemilik entri, opsional). Jalur ctx-aware menegakkan owner bila terisi.
- **Batas:** tidak ada prinsipal pemanggil MCP yang terverifikasi disebarkan ke lapisan policy alat runtime. TASK_45 bearer statis bukan identitas multi-user.

## 3. Pemetaan alat yang diusulkan ke existing API (gap matrix)

| Alat (TASK_46 §4) | Tujuan | Existing API yang memetakan | Batas keamanan/resource yang teruji | Status |
| --- | --- | --- | --- | --- |
| `runtime_status | Ringkasan state ready/degraded/unavailable dan runtime terbatasi | `ModelRuntime.State()`, `Snapshot()`, `Stats()`, `Capabilities()`, `storage.Stats()`, `observability` | `ErrInvalidState`, `ErrResourceExhausted`, stats terbatas, redaksi observabilitas default | **Parsial** — status per-model ada, tidak ada ringkasan runtime global |
| `list_approved_models | Daftar alias terkonfigurasi operator dan revisi disetujui | `Registry.Entries()`, `Registry.Resolve()`, `Entry.Aliases`, `Entry.Revision` | Bounds registry (256 entri, alias maksimum 64 byte, revisi immutable), `DisallowUnknownFields` | **Dukungi** — registry mencantumkan entri dengan alias/revisi |
| `inspect_approved_model | Baca arsitektur, dtype, kuantisasi, tokenizer, revisi, metadata duktivitas uji | `registry.Entry`, `ModelArtifact`, `ModelDescriptor`, `ModelManifest`, `CapabilitySnapshot`, `gguf_compat.go` (manifest kompatibilitas) | Validasi deskriptor/manifest, bounds tensor, manifest kompatibilitas terpisah per kombinasi | **Parsial** — metadata ada; "tested support" membutuhkan manifest kompatibilitas, tidak ada inferensi dukungan dari pendaftaran adapter |
| `list_available_backends | Laporan ketersediaan backend dan alasan tidak didukung/fallback | `src/compute` registry, `onnx_capability.go` (`NegotiateONNXCapabilities`), `ArtifactAdapterRegistry.Statuses()` (TASK_38) | Pendaftaran adapter ≠ dukungan eksekusi; harus melaporkan tingkat bukti + alasan fallback | **Parsial** — pendaftaran dan negosiasi ada, belum ada alat MCP yang mengeksposnya |
| `run_bounded_inference | Eksekusi inferensi terbatasi terhadap model allowlisted yang sudah di-provision | `ModelRuntime.Run(ctx, input)`, `ModelLimits`, `ModelBackend.Infer`, context cancellation, `memory.Budget` per-request | MaxInFlight/MaxQueue, workspace vs memory, `ctx.Done()`, `ErrResourceExhausted`, `ErrInvalidState`, cleanup deterministik via defer | **Parsial** — jalur inferensi terbatasi ada, tapi **tidak ada** allowlist alias khusus MCP, tidak ada multi-model manager, tidak ada wiring MCP |
| `get_inference_result | Ambil hasil oleh ID run opaque (asinkron, hanya jika dijamin) | **Tidak ada** pemetaan existing — `ModelRuntime.Run` sinkron dan mengembalikan hasil langsung | Tidak ada run registry, ID run opaque, atau retensi hasil terbatasi | **Tidak didukung** — tidak ada jalur panggilan existing |

### 3.1 Alat yang dihapus dari cakupan T46.0

`get_inference_result` **dihapus dari cakupan implementasi T46.0** karena tidak ada existing API call path (tidak ada run registry/ID run opaque/retensi hasil). TASK_46 §49 menyatakan: "Add asynchronous result retrieval only if the runtime cannot reliably meet request deadlines and a durable, cancellable run lifecycle is justified. Do not add a general job scheduler under this task." Karena `ModelRuntime.Run` adalah sinkron dan terbatasi dengan batas waktu/antrean, asinkron tidak diwajibkan pada tranche ini. Jika T46.5 menilai deadline MCP tidak dapat terpenuhi secara andal, run lifecycle sempit dapat ditambahkan pada tranche lanjutan (bukan T46.0).

## 4. Keputusan sinkron vs asinkron

**Keputusan: inferensi sinkron untuk implementasi pertama.**

Alasan:
- `ModelRuntime.Run(ctx, input)` sudah menerapkan batas waktu/antrean yang relevan untuk deadline: `MaxInFlight` (slot berjalan), `MaxQueue` (antrean), `ctx.Done()` pada reserve dan selama inferensi, `MemoryLimitBytes` vs `WorkspaceBytesPerRun`.
- `Run` menolak ctx yang sudah dibatalkan sebelum dan selama eksekusi; pembatalan menyebarkan ke `backend.Infer`.
- Tidak ada kebutuhan untuk general job scheduler (TASK_46 §49, non-goal #7).
- Batas MCP request (body 64 KiB, respons 16 MiB dari TASK_45, waktu request 30 s) dapat dihormati dengan mengatur `ModelLimits` dan `memory.Budget` sehingga eksekusi satu panggilan tidak menunggu lebih lama dari deadline transport.

Syarat yang harus dipenuhi T46.3:
- Setiap panggilan `run_bounded_inference` menggunakan `context.WithTimeout` yang turunan dari deadline permintaan MCP.
- `ModelLimits.MaxInFlight` dan `MaxQueue` dikonfigurasi operator agar antrean tidak menumpuk melebihi deadline.
- Jika eksekusi tidak dapat menyelesaikan dalam deadline secara konsisten, T46.5 harus mendefinisikan run lifecycle sempit (ID run + `get_inference_result`) sebelum `run_bounded_inference` dipromosikan.

## 5. Identitas dan konfigurasi operator

### 5.1 Konfigurasi default-off

- Flag fitur runtime tools **dinonaktifkan secara default**. Operator secara eksplisit mengaktifkan dan mengonfigurasi allowlist terbatas (TASK_46 invarian #2, #4).
- Konfigurasi tidak valid atau tidak lengkap (mis. alias duplikat, revisi kosong, model tidak siap, budget tidak valid) mencegah alat runtime tersedia (T46.1 acceptance).
- Konfigurasi yang aman untuk kebijakan hanya diungkapkan statusnya; tidak ada rahasia atau jalur mesin mentah yang dikembalikan (T46.1 #5).

### 5.2 Pilihan model

- Pemilihan model menggunakan **alias opaque dan identitas revisi immutable**, tidak pernah jalur/URL/unduhan dari caller (TASK_46 invarian #3, #5).
- Alias memetakan ke entri registry yang sudah divalidasi (`Entry.Aliases`, `Entry.Revision`). Revisi immutable; alias mutable tidak boleh merubah revisi yang sedang berjalan diam-diam (TASK_19 T19.5 binding immutable).
- Tidak ada pemilihan model oleh caller melalui jalur berkas atau URL. `ModelArtifact.Path` adalah jalur internal, tidak boleh muncul dalam output alat.

### 5.3 Identitas pemanggil

- TASK_45 menyediakan autentikasi bearer statis per-endpoint. T46.4 harus menyebarkan prinsipal pemanggil yang terverifikasi ke lapisan policy alat (TASK_46 invarian #7, #9).
- Skema alat, anotasi, atau kekaburan alias **bukan** batas otorisasi (invarian #7).
- Role/kebijakan per alat; default deny (T46.4 #2).
- Akses hasil/run terisolasi per pemanggil dan kuota per-prinsipal (T46.4 #3).

## 6. Threat model

Ancaman yang diidentifikasi (sesuai TASK_46 T46.0 #5):

| Ancaman | Mitigasi existing | Gap yang masih ada |
| --- | --- | --- |
| Prompt injection / output model tidak tepercaya diinterpretasikan sebagai instruksi server | TASK_21 redaksi default; output model dianggap data tidak tepercaya (invarian #8) | Output inferensi belum diredaksi di konteks MCP; tidak ada sandbox output |
| Kecelakaan alias model | Registry `Add` menolak alias duplikat; `Resolve` deterministik | Tidak ada allowlist alias khusus MCP yang memastikan alias aktif hanya yang disetujui operator |
| Traversal jalur/URL | `registry.Entry.Directory` dan `Artifact.Path` relatif, divalidasi `validateRelativePath`; `catalog.go` `isSimpleName` menolak `/`, `\`, `..` | MCP runtime tools tidak boleh menerima jalur/URL sama sekali; perlu ditolak di batas skema alat |
| Denial of service (antrean, memori, CPU) | `ModelLimits.MaxInFlight/MaxQueue`, `MemoryLimitBytes`, `WorkspaceBytesPerRun`, `memory.Budget` per-request, `storage.Stats` | Belum diwire ke alat MCP; budget per-panggilan MCP perlu ditetapkan operator |
| Kelelahan antrean | `reserveSlot` menolak bila antrean penuh (`ErrResourceExhausted`), menghormasi `ctx.Done()` | Tidak ada rate limit per-klien untuk alat MCP runtime |
| Akses lintas klien | `ModelRuntime` per-model, statistik terisolasi per runtime | Tidak ada isolasi hasil/run per prinsipal; tidak ada run registry |
| Race pembatalan | `ctx.Done()` diperiksa sebelum dan selama `Run`; `Drain`/`Close` menunggu in-flight | Belum diuji pada lapisan alat MCP (panggilan bersamaan, klien putus) |
| Kebocoran sumber daya (tensor, cache, mapped storage) | `Run` cleanup via `defer`; `LoadedModel.Close`; `SessionTrackedModel.ReleaseSession`; `closeBackendOnce` | Belum diuji pada batas panic pada lapisan alat MCP |
| Kebocoran telemetri (prompt/completion) | TASK_21 redaksi default untuk log/telemetri | Redaksi belum disambungkan ke alat MCP runtime |

## 7. Kondisi tidak-ada (no-go) dan risiko residual

Kondisi no-go (jika terpenuhi, alat terkait **tidak boleh** diimplementasikan):

1. **Tidak ada allowlist alias terkonfigurasi operator** yang memetakan alias ke revisi model yang sudah di-provision/dimuat → `run_bounded_inference` dan `inspect_approved_model` tidak boleh diekspos.
2. **Tidak ada multi-model runtime manager** yang memetakan alias ke instance `ModelRuntime` yang siap → tidak ada jalur eksekusi yang aman untuk alat runtime.
3. **Tidak ada otorisasi halus per-alat** dengan prinsipal pemanggil yang terverifikasi → semua alat runtime tidak boleh tersedia (default deny).
4. **Deadline MCP tidak dapat dipenuhi secara andal** oleh inferensi sinkron dengan budget yang dikonfigurasi → `run_bounded_inference` ditunda; kirim alat inspeksi saja.
5. **Tidak dapat dibuktikan** bahwa pendaftaran backend/adapter tidak menyamakan eksekusi dengan pendaftaran → `list_available_backends` tidak boleh mengklaim dukungan eksekusi.

Risiko residual (diterima, didokumentasikan, tidak diblokir):

- Autentikasi bearer statis (TASK_45) bukan identitas multi-user; T46.4 harus menambahkan lapisan otorisasi sebelum alat runtime diaktifkan.
- Output model adalah data tidak tepercaya; tidak boleh menjadi instruksi server atau mengubah kebijakan (invarian #8, #11).
- Log dan audit harus meredaksi prompt, completion, rahasia, dan jalur filesystem secara default (TASK_21, invarian #9).
- Memori mapped adalah strategi I/O, bukan jaminan bobot di luar RAM fisik (TASK_15 guardrail).
- Dukungan backend dilaporkan dengan tingkat bukti dan alasan fallback; pendaftaran adapter bukan bukti eksekusi (invarian #8).
- Semua alat runtime dibatasi terhadap model yang sudah di-provision; tidak ada unduhan, training, checkpoint mutation, deployment, atau kontrol worker (invarian #4, non-goal).

## 8. Kesimpulan T46.0

- Alat inspeksi read-only (`runtime_status`, `list_approved_models`, `inspect_approved_model`, `list_available_backends`) dapat memetakan ke existing API dengan gap yang dapat ditutupi (perlu wiring MCP + allowlist + otorisasi).
- `run_bounded_inference` dapat memetakan ke `ModelRuntime.Run` dengan batas existing, tetapi **butuh** allowlist alias, multi-model runtime manager, dan otorisasi per-alat sebelum implementasi (T46.3 gate).
- `get_inference_result` **dihapus dari cakupan T46.0** (tidak ada existing call path; asinkron hanya jika deadline tidak dapat terpenuhi, tanpa general job scheduler).
- Inferensi sinkron adalah pilihan implementasi pertama, dengan `context.WithTimeout` turunan dari deadline MCP dan `ModelLimits` yang dikonfigurasi operator.

## 9. Berkas kandidat (conditional, TASK_46 §6)

| Berkas | Peran |
| --- | --- |
| `cmd/gotorch-mcp/runtime_policy.go` | Konfigurasi default-off, allowlist alias, kebijakan per-alat, kuota, waktu tunggu |
| `cmd/gotorch-mcp/runtime_tools.go` | Implementasi alat yang disetujui T46.0 (subset inspeksi; `run_bounded_inference` hanya jika gate T46.3 terpenuhi) |
| Uji alat runtime terfokus | Uji otorisasi, traversal, ukuran, batas, pembatalan, race |
| `docs/internal/audit/TASK_46_AUDIT_T46.0.md` | Dokumen ini |
| `docs/internal/audit/TASK_46_SECURITY_T46.4.md` | Threat model dan bukti otorisasi/redaksi (T46.4) |

Tidak ada public core API baru, generic agent framework, model loader, scheduler, atau subsistem observasi baru yang diizinkan secara default (TASK_46 §6 #139).

## 10. Verifikasi audit ini

- Pembacaan penuh 18 berkas sumber dan rencana di §1.
- `go test ./cmd/gotorch-mcp ./src/registry ./src/inference ./src/interop ./src/memory ./src/storage ./src/observability -count=1` → PASS.
- `go test -race ./src/inference ./src/memory ./src/storage -count=1` → PASS (Windows AMD64, `CC=gcc`).
- Cross-build: `GOOS=windows GOARCH=amd64 go build ./...`, `GOOS=linux GOARCH=amd64 go build ./...`, `GOOS=linux GOARCH=arm64 go build ./...` → lulus (baseline TASK_44/TASK_45).
- Pencarian literal untuk `run_bounded_inference`, `get_inference_result`, `list_approved_models`, `runtime_status`, `list_available_backends`, `inspect_approved_model` di `cmd/gotorch-mcp` dan `src/` → nol kecocokan implementasi (ini adalah alat yang diusulkan, belum ada).

## 11. Verifikasi penyelesaian T46.0

- [ ] Pemetaan setiap alat yang diusulkan ke existing API dan batas keamanan/resource tercatat di atas.
- [ ] Alat yang tidak didukung (`get_inference_result`) dihapus dari cakupan implementasi T46.0.
- [ ] Keputusan sinkron vs asinkron tercatat dengan syarat T46.3/T46.5.
- [ ] Identitas pemanggil dan konfigurasi operator default-off terdefinisi.
- [ ] Kondisi no-go dan risiko residual tercatat.
- [ ] Tidak ada kode runtime MCP yang diimplementasikan oleh dokumen ini.
