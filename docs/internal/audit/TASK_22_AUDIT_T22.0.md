# TASK 22 Audit - Multi-Tenant Governance & Resource Accounting (T22.0)

> **Status:** Audit T22.0 selesai; kontrak identity (T22.0) dan policy engine authz (T22.1) terimplementasi sebagai package baru. Enforcement di boundary yang ada belum di-wire (lihat bagian 6).
> **Date:** 2026-12-08
> **Scope:** audit kontrak client, worker, workflow, document, dan gateway identity yang sudah ada; definisi tipe tenant/principal/service identity/resource owner/request context; spesifikasi propagasi identitas dan trust boundary lokal vs remote.

## 1. Ringkasan eksekutif

- GoTorch belum punya tipe principal terpadu. Yang ada adalah tiga sistem identitas yang terpisah: client gateway (`gateway.ClientIdentity`), worker gateway (`gateway.WorkerIdentity`, hanya ID), dan identitas kerja terdistribusi (`distributed.Identity`). Tidak satu pun membawa tenant plus service identity plus resource owner.
- Tenant hanya hidup di bidang client gateway, dan itu pun sebagai string polos dari aplikasi: `workflow.RunOptions.TenantID`, `ToolPolicy.TenantID`, `rag` document/source/revision `TenantID`, filter retrieval `tenant_id`, `generation.PrefixCacheKey.Tenant`, dan `observability.Correlation.TenantID`. Tidak ada validasi bentuk tenant di workflow/RAG, dan tidak ada jembatan dari identitas terautentikasi gateway ke field-field itu.
- Perilaku tenant kosong tidak konsisten dan mayoritas fail-open: di RAG store tenant kosong adalah wildcard baca dan hapus; di workflow tenant kosong membuat namespace checkpoint bersama dan resume mengadopsi tenant dari state; retrieval tanpa filter mengembalikan semua tenant; prefix cache tanpa tenant adalah bucket bersama "legacy-unscoped"; gateway tanpa konfigurasi auth meloloskan semua request tanpa identitas.
- Semua boundary di registry, inference session/scheduler, memory, scheduler generik, dan storage adalah "memegang nilai Go sama dengan akses penuh". Belum ada owner check di titik mana pun.
- Jalur yang benar adalah memperkenalkan package daun baru `src/identity` (hanya stdlib + `src/errs`) dan `src/authz` di atasnya, lalu me-wire-nya bertahap di boundary pemilik resource pada T22.4. Menaruh tipe di gateway/distributed/observability akan menimbulkan cycle atau menyeret dependensi berat ke package daun.

## 2. Peta kontrak yang ada

### 2.1 Gateway client dan worker

| Kontrak | Lokasi | Catatan |
| --- | --- | --- |
| `ClientIdentity{TenantID, KeyID, Scopes}` | `src/gateway/security.go:43` | Satu-satunya principal terautentikasi di repo. Dihasilkan `StaticClientAuthenticator` (:137) dari hash API key terdaftar; tenant dari key terdaftar, tidak pernah dari body/header. |
| `Scope` (`models:read`, `chat:create`, `embeddings:create`, `diagnostics:read`, `diagnostics:profile`) | `security.go:27` | Ditegakkan per-endpoint oleh `requireScope` (`http.go:151`), tetapi mode tanpa identitas selalu lolos (:153). |
| `ClientKey` + rotasi overlap + expiry | `security.go:77` | Hash SHA-256 tanpa salt; jendela rotasi dan `NotBefore/ExpiresAt` ada. Tidak ada daftar revokasi selain expiry. |
| Auth legacy `AuthToken` | `src/gateway/http.go:128` | Mensintesis identitas `legacy-token` tenantless dengan semua scope. |
| `identityKey{}` di request context | `src/gateway/http.go:85` | Identitas hanya hidup di dalam handler HTTP. `RouteRequest` (`routing.go:262`) tidak membawa tenant/principal; executor worker HTTP tidak meneruskan identitas klien ke worker. |
| `WorkerIdentity{ID}` dan `WorkerAuthenticator` | `src/gateway/descriptor.go:250,279` | Registrasi directory mengikat credential ke WorkerID dan mewajibkan verifier kapabilitas (`workers.go:179`). Lookup/List/Eligible tanpa credential. |
| Token bersama execution plane worker | `src/gateway/worker.go:298` | Satu bearer token untuk semua worker; token kosong berarti endpoint worker tanpa auth. Tidak ada binding token ke WorkerID. |
| `distributed.Identity`, `Message` | `src/distributed/identity.go:36`, `message.go:73` | Identitas run/rank, bukan principal. Di TCP transport, peer ID terautentikasi dibuang dan field identitas pesan dipercaya apa adanya. |

Gap utama gateway: principal mati di tepi handler, state routing bersama tanpa namespace tenant (session affinity, idempotency cache, queue key "default", batcher), dan `/diagnostics` membocorkan inventaris penuh tanpa filter tenant.

### 2.2 Workflow, RAG, dan generation

| Kontrak | Lokasi | Catatan |
| --- | --- | --- |
| `RunOptions.TenantID`, `RunState.TenantID` | `src/workflow/workflow.go:175`, `state.go:54` | String dari pemanggil. Resume menolak mismatch hanya bila keduanya non-kosong (`engine.go:79`); tenant kosong diadopsi dari state (:82). |
| Checkpoint store per tenant+run | `src/workflow/checkpoint.go:109` | Tenant kosong adalah namespace bersama. Integritas checkpoint adalah SHA-256 tanpa kunci: tamper-evident hanya bila penyerang tidak menghitung ulang. |
| `ToolPolicy{TenantID, AllowedTools, AllowedCapabilities, SecretScopes}` | `src/workflow/tool.go:245` | Allowlist deny-by-default nyata (`tool_invoke.go:47`), tetapi tenant hanya ditegakkan untuk tool `TenantScoped` (:68). Policy tidak pernah dibandingkan dengan tenant run. Rate limit tool global, bukan per tenant. |
| `Source/Document/Revision.TenantID`, chunk metadata `tenant_id` | `src/rag/document.go:68,167` | Chunk tidak punya field tenant bertipe; tenant dari map metadata. |
| Filter retrieval `tenant_id` | `src/rag/retrieval.go:43`, `chain.go:188` | Hanya konvensi string; tanpa filter berarti semua tenant. `VectorStore.Upsert` langsung menerima metadata bebas. |
| RAG store reads/deletes | `src/rag/store.go:154,181,202,255` | `tenantID != "" && rev.TenantID != tenantID`: tenant kosong pada argumen adalah wildcard baca dan hapus. `ReindexRevision` publik tidak punya parameter tenant. |
| `PrefixCacheKey.Tenant/PolicyDomain` | `src/generation/prefix_cache_key.go:23` | `Proven()` tidak mewajibkan tenant; konfigurasi default memakai bucket "legacy-unscoped" bersama. Field `Generator.PrefixCacheKey` bahkan tidak dipakai Generator (memakai API unkeyed). |
| `Correlation.TenantID` | `src/observability/correlation.go:59` | Telemetry saja; dokumennya mewajibkan sumber dari batas autentikasi terpercaya, tetapi gateway tidak pernah mengisinya dari identitas. |

### 2.3 Registry, inference, memory, scheduler, storage

| Area | Temuan |
| --- | --- |
| Registry | Tidak ada field owner/tenant di `Entry`/`ModelManifest`/`ResolvedModel`. `Publisher`/`Builder` adalah provenance tampilan, bukan auth. `AuthorizeActivation` memverifikasi digest/signature artefak tanpa principal. Siapa pun yang memegang `*Registry` dapat membaca dan mempublikasikan semua entri. |
| Inference session | `Session` tidak punya ID/owner/tenant; kepemilikan hanya pointer. `RequestMeta.Tenant` adalah string diskriminator batch yang tidak tervalidasi dan tidak dipakai admission. Peta idempotency scheduler global per kunci mentah: tenant lain dapat memutar hasil tenant pertama dengan kunci sama. |
| Memory | `Budget.Reserve`, `Pool`, `Workspace` hanya di-scope kategori/ukuran/nama arena. Release reservasi adalah kepemilikan pointer. |
| Scheduler generik | Satu antrian global FIFO tanpa tenant/class/idempotency. |
| Storage | Ownership murni masa hidup handle (retain/release), tanpa identitas pemegang. |

### 2.4 Error yang ada

`src/errs` tidak punya sentinel auth. Pengecekan tenant yang ada menyalahgunakan `ErrInvalidState` (`workflow/engine.go:80`, `rag/store.go:104`). Precedent lokal: `gateway.ErrClientUnauthorized`, `gateway.ErrWorkerUnauthorized`, `extension.ErrPermissionDenied`. Audit ini menambahkan `ErrUnauthenticated`, `ErrUnauthorized`, dan `ErrTenantMismatch` ke `src/errs` sebagai sentinel bersama.

## 3. Kontrak baru: `src/identity` (T22.0)

Package daun baru, impor hanya stdlib + `src/errs`, sehingga semua package lama dapat mengimpornya tanpa cycle.

| Tipe | Isi dan aturan |
| --- | --- |
| `TenantID` | String bertipe, 1 sampai 128 byte, UTF-8 valid, tanpa spasi tepi dan tanpa karakter kontrol. |
| `PrincipalKind` | `human`, `client`, `service`, `local`. `local` khusus pemanggil in-process tepercaya; tidak pernah dibuat dari input jaringan. |
| `Principal` | Kind, ID, TenantID, Roles, Attributes terbatas, AuthMethod, waktu autentikasi dan expiry opsional. TenantID dan AuthMethod wajib untuk semua kind kecuali `local`. |
| `ServiceIdentity` | ID service, TenantID, WorkerID opsional (sampai 256 byte), roles/atribut, auth method, expiry. `Principal()` mengonversikannya menjadi principal `service`. |
| `ResourceOwner` | TenantID wajib, PrincipalID dan ServiceID opsional. `MatchesPrincipal` menegakkan tenant sama plus pencipta yang cocok bila terdaftar. |
| `RequestContext` | Principal plus RequestID/SessionID korelasi opsional. |
| Propagasi context | `WithPrincipal`, `WithRequestContext`, `PrincipalFromContext`, `RequestContextFromContext`, `RequirePrincipal`, `TenantIDFromContext`. Semua insert tervalidasi; `RequirePrincipal` mengembalikan `ErrUnauthenticated` bila absen atau tidak valid. Pola mengikuti `observability.WithCorrelation`. |
| Batas identifier | Tenant/principal/service 128 byte mengikuti kontrak gateway/inspect/observability; worker/run 256 byte mengikuti `distributed.Identity`. |

## 4. Spesifikasi propagasi dan trust boundary

1. **Mencetak principal hanya di batas terpercaya.** Ada tiga pencetak sah: authenticator yang memverifikasi credential (gateway `ClientIdentity` menjadi `PrincipalClient` dengan `AuthMethod` `api-key`), verifikasi peer/sertifikat (menjadi `PrincipalService` dengan `AuthMethod` `mtls`), dan kode aplikasi in-process yang menyebut dirinya sendiri (menjadi `PrincipalLocal` dengan `AuthMethod` `local`, hanya di dalam proses tepercaya).
2. **Di jaringan, principal berjalan di dalam context operasi, bukan di field request yang dapat ditulis klien.** Adapter HTTP/worker meneruskan principal yang sudah diverifikasi lewat context terstruktur atau header terintegritas dari kanal terautentikasi; tenant header polos dari klien tidak pernah diterima (mempertahankan aturan `gateway/http.go` yang ada).
3. **Resource owner menegakkan ulang.** Setiap operasi terproteksi memanggil `identity.RequirePrincipal(ctx)` lalu evaluasi authz terhadap `ResourceOwner` miliknya sendiri, sebelum membaca data atau mengalokasikan resource mahal. Tenant pada options pemanggil hanya dipakai untuk memilih resource, bukan sebagai bukti hak.
4. **Output model dan isi dokumen bukan sumber identitas.** Tidak ada jalur dari teks keluaran model, hasil retrieval, atau payload tool menuju pembuatan atau perubahan principal, role, atau tenant.
5. **Mode lokal tetap eksplisit.** Embedding library tanpa gateway memakai `PrincipalLocal`. Principal lokal tanpa tenant tidak cocok dengan resource tenant mana pun kecuali policy secara eksplisit mengizinkan lintas tenant (T22.1). Menghapus auth gateway tidak boleh diam-diam berarti principal `local` di jalur jaringan.

## 5. Kontrak baru: `src/authz` (T22.1)

Package evaluasi murni di atas `src/identity`.

- `Action` bertipe `resource:verb` untuk model, artifact, session, inference, document, retrieval, tool, worker, quota, audit, dan policy. `ResourceKind` dan `Resource{Kind, ID, Owner, Attributes}` bertipe; owner wajib punya tenant.
- `Rule{Effect, Actions, PrincipalKinds, Roles, TenantIDs, OwnerPrincipal, PrincipalAttributes, ResourceAttributes, CrossTenant}`. Semantik: rule deny yang cocok selalu menang; selain itu rule allow pertama yang cocok mengizinkan; tanpa rule cocok berarti tolak.
- **Gerbang lintas tenant:** rule tidak pernah cocok bila tenant principal berbeda dari tenant resource owner, kecuali rule menulis `CrossTenant: true` secara eksplisit. Principal lokal tanpa tenant diperlakukan berbeda dari tenant mana pun.
- `Policy{Version, Rules}` wajib berversi positif. `Engine.UpdatePolicy` memvalidasi lalu mengganti snapshot secara atomik dan mengosongkan decision cache.
- Decision cache terbatas (bawaan 4096 entri, TTL 5 menit) dengan kunci hash atas seluruh input keputusan termasuk policy version. `InvalidateTenant` menghapus entri per tenant untuk pencabutan di luar update policy. Engine aman dipakai bersamaan.
- `Decision{Allowed, ReasonCode, PolicyVersion, RuleIndex}` dengan kode alasan stabil untuk audit: `allow`, `explicit_deny`, `no_allow_rule`, `unauthenticated`, `expired`, `invalid_action`, `invalid_resource`. `AuthorizeContext ctx` adalah pola boundary: ambil principal, evaluasi, baru sentuh data.
- Jangkar output-model: tidak ada parameter capability yang dapat diisi pemanggil selain principal itu sendiri, dan atribut resource (metadata owner tepercaya) tidak dapat mengangkat principal menjadi role yang tidak dimilikinya. Diuji eksplisit di `TestModelOutputCannotAddCapabilities`.
- Pemetaan scope gateway ke action (untuk wiring T22.4): `models:read` ke `model:read`, `chat:create` ke `inference:create`, `embeddings:create` ke `inference:create` pada resource session, dan `diagnostics:read` ke `audit:read`. Scope `diagnostics:profile` tidak disamakan dengan action yang ada; action khusus untuk profil diagnostik mahal ditetapkan saat gateway di-wire.

## 6. Yang belum selesai (feed ke T22.2-T22.7)

- **Enforcement wiring belum dilakukan.** Belum ada boundary lama yang memanggil `RequirePrincipal`/`AuthorizeContext`. Acceptance T22.0 ("setiap operasi terproteksi punya principal terautentikasi") dan T22.1 ("penolakan sebelum membaca data") baru terpenuhi pada level kontrak, bukan integrasi. Wiring dilakukan terurutan pada T22.4 (registry, workflow state, RAG store/retrieval, queue/session/cache) dengan file considerations: saat audit dilakukan working tree berisi perubahan observability/gateway yang belum ter-commit, sehingga wiring sengaja tidak disentuh pada increment ini.
- Urutan migrasi yang disarankan: (1) gateway menerbitkan principal konteks dari `ClientIdentity` dan mengisinya ke `Correlation`; (2) RAG store menolak tenant kosong pada operasi terproteksi dan berhenti menerima tenant dari argumen polos sebagai bukti; (3) prefix cache mewajibkan tenant pada `Proven()` dan Generator memakai kunci bertenant; (4) idempotency dan affinity routing dimasukkan namespace tenant/principal; (5) registry memakai `ResourceOwner` untuk artefak milik tenant.
- Credential scoped, rotasi, dan revokasi di luar expiry field adalah T22.5. Kuota adalah T22.2; usage accounting T22.3; audit operations T22.6; adversarial test lintas boundary T22.7.

## 7. Verifikasi

- `go test ./src/identity/... ./src/authz/... ./src/errs/...` hijau, termasuk uji deny-by-default, explicit deny menang, gerbang lintas tenant, role/atribut/owner matching, expiry, update policy dan invalidasi cache, `AuthorizeContext`, jangkar output-model, dan evaluasi konkuren.
- `go vet` pada ketiga package hijau. Race test lokal Windows tidak dapat link (zig cc tidak menemukan library synchronization); race divalidasi CI Linux sesuai AGENTS.md.
- Belum ada klaim enforcement lintas boundary: status publik kedua package adalah Experimental sampai wiring T22.4 selesai.

## 8. Addendum T22.2 - Quotas and resource budgets (`src/quota`)

Package baru `src/quota` menegakkan budget per tenant secara transaksional di atas principal `src/identity`.

### 8.1 Dimensi dan semantik limit

Sembilan dimensi tetap: `requests`, `concurrency`, `tokens`, `queue`, `memory_bytes`, `mapped_bytes`, `kv_cache_bytes`, `documents`, `tool_calls`. Satu `DimensionLimit` dapat menggabungkan tiga mekanisme yang semuanya wajib lolos (AND):

| Mekanisme | Field | Semantik |
| --- | --- | --- |
| Gauge | `MaxInFlight` | Total biaya reservasi aktif; dikembalikan saat `Release` atau lease kedaluwarsa. |
| Window tetap | `WindowLimit` + `Window` | Total biaya per window sejajar epoch; tidak dikembalikan oleh `Release`. Burst window adalah seluruh allowance yang boleh dihabiskan seketika sampai window berikutnya. |
| Token bucket | `RatePerSecond` + `Burst` | Isi ulang berkelanjutan mengikuti pola `gateway.tenantLimiter` yang ada; burst default sama dengan rate (minimum 1). |

`Budget` adalah peta dimensi ke limit per tenant; `Manager` memakai entri eksplisit per tenant atau `Default` terkonfigurasi. Default kosong berarti tanpa batas dan hanya sah sebagai pilihan sadar operator.

### 8.2 Transaksionalitas, retry, dan kegagalan

- Pemeriksaan dan pembebanan semua dimensi terjadi dalam satu kunci `Manager`; penolakan pada satu dimensi membatalkan seluruh reservasi tanpa charge parsial (diuji di `TestAtomicMultiDimension`).
- `Release` idempoten mengembalikan gauge. Lease TTL (bawaan 5 menit, dapat dioverride per reservasi) adalah backstop kegagalan worker/proses: sweep pada `Reserve`/`Usage` berikutnya mengembalikan gauge reservasi kedaluwarsa.
- Idempotency key per tenant: retry mengembalikan core reservasi yang sama tanpa membebankan ulang dimensi window/rate, termasuk sesudah selesai (record dipertahankan selama retensi bawaan 5 menit). Kunci yang sama dengan biaya berbeda ditolak.
- `WithReservation` menjalankan fungsi dengan reservasi terpasang dan selalu melepasnya, termasuk saat fungsi gagal atau konteks dibatalkan.
- Penolakan mengembalikan `*quota.ExceededError` (dimensi, limit, `RetryAfter`, atau `Permanent` bila biaya tidak akan pernah muat seperti melebihi kapasitas burst) yang mendukung `errors.Is` terhadap `quota.ErrQuotaExceeded` dan `errs.ErrResourceExhausted` untuk pemetaan HTTP 429.
- Konteks batal sebelum reservasi tidak membebankan apa pun. Principal tanpa tenant ditolak sebagai unauthenticated.

### 8.3 Operator override

`ReserveOptions.BypassLimits` melewati pemeriksaan tetapi biaya tetap tercatat di `Usage`. Override gagal tertutup (fail-closed) bila Manager tidak memiliki `authz.Engine`, atau bila principal tidak lolos `authz.ActionQuotaOverride` pada resource `ResourceQuota` milik tenantnya sendiri (diuji di `TestOperatorOverrideNeedsAuthz`). Perubahan budget runtime lewat `UpdateBudget`/`UpdateDefaultBudget`; reservasi aktif tetap terbebankan terhadap batas baru.

### 8.4 Pemetaan integrasi

| Sistem lama | Pemetaan kuota | Status |
| --- | --- | --- |
| `memory.Budget` (TASK_15 admission) | `Manager.ReserveMemory` membebankan `memory_bytes` ke kuota tenant lalu mereservasi kategori yang sama di budget global; kegagalan lapis kedua menggulung lapis pertama penuh. Kategori memori (`heap`, `mapped_virtual`, `kv_cache`, dst.) memetakan ke `memory_bytes`/`mapped_bytes`/`kv_cache_bytes` sesuai kategori. | **Terimplementasi dan teruji** (`src/quota/memory.go`, `memory_test.go`): rollback penuh saat budget global menolak, dan kuota menolak sebelum budget global disentuh. |
| `inference.AdmissionConfig` (TASK_20 scheduling) | `MaxActiveRequests` ke `concurrency`, `MaxQueue` ke `queue`, `MaxActiveTokens`/`MaxQueuedTokens` ke `tokens`, `MaxReservedKVBytes` ke `kv_cache_bytes`, `MaxReservedMemoryBytes` ke `memory_bytes`; admission global lama tetap menjadi defense in depth. | Pemetaan terdefinisi di sini. **Call-site wiring belum dilakukan:** titik reservasi yang benar adalah `SubmitRequest` (`src/inference/scheduler.go:282`) dengan pelepasan pada penyelesaian `run()` (:224) dan jalur batal; `RequestMeta.Tenant` saat ini string tak tervalidasi dan peta idempotency scheduler global per kunci mentah, keduanya diperbaiki bersama wiring T22.4. |
| `gateway.TenantQuota` + `tenantLimiter` | `RatePerSecond`/`Burst`/`MaxConcurrent` menjadi `DimensionLimit` pada `requests`/`concurrency`; bucket key `key:<KeyID>` untuk key tenantless tidak boleh diteruskan (tenant wajib dari principal). | Pemetaan terdefinisi; penggantian limiter gateway dilakukan pada wiring T22.4 karena `src/gateway` sedang berisi perubahan yang belum ter-commit. |

### 8.5 Verifikasi T22.2

- `go test ./src/quota/...` hijau termasuk reserve gauge konkuren (tepat 4 sukses dari 32 percobaan pada limit 4), atomisitas multi-dimensi, reset window, refill token bucket, idempotency tanpa double-charge, expiry TTL, konteks batal, dan kedua arah rollback komposisi memori.
- Acceptance dinilai pada level engine dan komposisi memori. Penegakan di scheduler inference dan gateway menunggu wiring T22.4, sehingga bullet integrasi TASK_20 pada T22.2 dan P26-003 di checklist kanonik sengaja belum dicentang.

## 9. Addendum T22.3 - Usage metering and accounting (`src/metering`)

Package baru `src/metering` mendefinisikan usage event berversi dan collector idempoten di atasnya. Package ini sengaja daun (hanya `src/identity` + `src/errs`): `src/observability` yang belum landed bekerja pada metrics snapshot dan log record, bukan event accounting; jembatan ke observability dilakukan pada wiring nanti tanpa menyeret dependensinya ke package accounting.

### 9.1 Bentuk event

`metering.Event{SchemaVersion, EventID, TenantID, PrincipalID, Kind, Value, Unit, Provenance, Source, IntervalStart, IntervalEnd, OccurredAt, ModelID, ResourceID, Attributes}`.

- `SchemaVersion` wajib sama dengan `CurrentSchemaVersion` (1); versi lain ditolak fail-closed.
- `Kind` adalah himpunan tertutup: `input_tokens`, `output_tokens`, `model_time`, `requests`, `storage_bytes`, `memory_bytes`, `mapped_bytes`, `kv_cache_bytes`, `queue_items`, `documents`, `tool_calls`. Satuan melekat pada kind (`tokens`, `ns`, `count`, `bytes`) dan event dengan satuan tidak cocok ditolak.
- `Provenance` wajib salah satu dari `measured` (token hasil tokenizer, durasi wall-clock model), `estimated` (misalnya `CostEstimate` scheduler sebelum request berjalan), `derived` (misalnya total storage dari inventaris revisi). Agregasi selalu memisahkan provenance sehingga estimasi tidak pernah tampil sebagai pengukuran persis.
- `Source` adalah identifier produsen terbatas (huruf kecil, digit, `-_.`, diawali huruf; misalnya `gateway.router`, `inference.scheduler`, `memory.budget`), interval pengukuran wajib dengan panjang maksimum 366 hari, dan atribut terbatas tanpa konten payload atau kredensial. Nilai negatif ditolak.

### 9.2 Idempotensi dan agregasi terbatas

- Dedup berkunci (tenant, EventID). Replay identik persis mengembalikan `Duplicate=true` tanpa menghitung ulang, termasuk pengiriman konkuren event yang sama (diuji: 16 goroutine, tepat satu yang terhitung). ID yang sama dengan isi berbeda ditolak sebagai konflik dan tidak mengubah total.
- Agregat berkunci (tenant, kind, provenance, source, model, bucket) dengan bucket dari `IntervalStart`. Total menjenuhkan (saturating) pada `math.MaxInt64`.
- Retensi event terbatas (`MaxTrackedEvents`, bawaan 16384) dan agregat terbatas (`MaxAggregates`, bawaan 4096) dengan penggusuran FIFO terhadap yang tertua; keduanya terhitung di `Stats`. Konsekuensi yang didokumentasikan: event yang sudah digusur dari jendela dedup dapat terhitung lagi bila dikirim ulang sesudah penggusuran, sehingga produsen wajib mempertahankan event ID di luar jendela retensi atau collector diekspor berkala.

### 9.3 Ekspor tanpa vendor

- `Exporter` interface + `ExporterFunc` + `NopExporter` + `JSONLinesExporter` (ke `io.Writer` milik aplikasi). `Collector.Export` mengirim snapshot event yang dipertahankan; `WriteAggregatesJSONL` menulis agregat deterministik sebagai JSON Lines.
- Tidak ada payment processor, billing vendor, jaringan, atau file yang dibuka paket ini. Penyimpanan persisten adalah tanggung jawab aplikasi melalui exporter.

### 9.4 Status integrasi dan verifikasi

- Produsen event di boundary (gateway menerbitkan token/request, inference menerbitkan model time, quota menerbitkan resource measurements) adalah wiring T22.4 bersama enforcement; T22.3 selesai pada level kontrak, collector, dan ekspor, dan keempat bulletnya dicentang dengan catatan itu.
- `go test ./src/metering/...` hijau: validasi event, pemisahan provenance, dedup dan konflik, bucket, batas retensi dan agregat, konteks batal, ekspor JSON Lines yang dapat diparsing balik, dan dedup konkuren.

## 10. Addendum T22.4 - Cross-layer tenant isolation (enforcement wiring)

Bagian ini mencatat wiring enforcement yang ditunda dari T22.0-T22.3. Prinsip mode yang konsisten di semua boundary: tanpa principal di konteks, pemanggil adalah kode in-process tepercaya (mode lokal library, perilaku lama dipertahankan termasuk tenant kosong); begitu principal terautentikasi hadir dari batas autentikasi, enforcement aktif dan mismatch selalu ditolak fail-closed.

### 10.1 Registry (`src/registry`)

- `Entry.Owner *identity.ResourceOwner` opsional (JSON `owner`, field serialisasi baru yang aditif; berkas lama tanpa owner tetap terbaca; berkas baru yang memuat owner tidak dapat dibaca binary yang lebih lama karena decoder field tertutup).
- `LookupContext`/`ResolveContext`/`EntriesContext` dan `LocalProvider.Lookup/Resolve/List` menegakkan owner: entri berowner hanya terlihat principal dari tenant yang sama (ditambah pencipta yang terdaftar pada owner bila ada); entri tanpa owner adalah model bersama lokal. Penolakan memakai `errs.ErrTenantMismatch` dan dibedakan dari tidak ditemukan.
- `Publish` dengan principal mengisi owner tenant otomatis bila entri belum berowner, dan menolak owner yang tidak cocok dengan principal.
- `LocalProvider.RemoveTenant` (offboarding) menuntut principal tenant itu sendiri atau role admin, menghapus entri milik tenant, dan mempersistensikan penghapusan secara atomik.
- Residu yang disengaja: CAS content-addressed tetap dapat dibuka siapa pun yang mengetahui digest (`ArtifactStore.Open` adalah API store lokal tepercaya); batas tenant adalah lookup registry, bukan digest.

### 10.2 Document store dan retrieval (`src/rag`)

- `Chunks`/`Revisions`/`CurrentRevision`/`DeleteRevision`/`DeleteDocument`/`ReindexDocument` menolak argumen tenant yang tidak sama dengan tenant principal; `PutSource`/`IngestDocument`/`ReindexRevision` menolak resource milik tenant lain. Tenant kosong pada argumen, yang sebelumnya berarti wildcard termasuk hapus, ditolak begitu principal hadir.
- `Retriever.Retrieve` dari principal menyuntikkan filter `tenant_id` milik principal (filter milik tenant lain ditolak sebelum embedding), dan menyaring hit yang metadata `tenant_id`-nya jelas lintas tenant sesudah search/rerank (defense in depth terhadap store yang mengabaikan filter; diuji dengan store yang mengabaikan filter).
- Residu yang disengaja: `VectorStore.Upsert/Search` langsung adalah API store tepercaya internal; penegakan tenant berada di `DocumentStore` dan `Retriever`. Record yang diindeks lewat `IndexTexts` langsung wajib distempel `tenant_id` oleh pemanggil agar filter principal cocok.

### 10.3 Workflow (`src/workflow`)

- `execute` menurunkan tenant dari principal bila hadir: opts tenant yang berbeda ditolak, dan resume tidak lagi mengadopsi tenant dari state untuk principal asing (celah adopsi tertutup pada jalur terautentikasi; mismatch sekarang membungkus `ErrTenantMismatch` sekaligus `ErrInvalidState` agar kompatibel dengan pemeriksaan lama).
- Checkpoint store `Save`/`Load`/`Delete` menegakkan tenant argumen/state terhadap principal; `DeleteTenant` untuk offboarding menuntut principal tenant itu sendiri atau role admin.
- Tool invocation: tenant efektif adalah tenant policy bila terisi, selain itu tenant principal; policy tenant yang bertentangan dengan principal ditolak sebelum handler berjalan. Kunci idempotency hasil tool dan bucket rate-limit tool kini dipartisi per tenant efektif (sebelumnya rate limit global per tool).

### 10.4 Prefix/KV cache (`src/generation`)

- `PrefixCacheKey.Proven()` kini mewajibkan `Tenant` selain revisi/tokenizer/config: kunci tanpa tenant tidak pernah terbukti.
- `Generator` kini benar-benar memakai kunci semanticanya: kunci terbukti memakai `GetLongestWithKey`/`PutWithKey`; kunci yang ditetapkan sebagian (misalnya hanya tenant) tidak pernah jatuh ke bucket legacy bersama dan reuse dilewati fail-safe; kunci nol mempertahankan mode lokal legacy. Sebelumnya field kunci sama sekali tidak dipakai Generator.

### 10.5 Inference scheduler (`src/inference`)

- Kunci idempotency dan peta hasil selesai dinamespacekan per tenant (`meta.Tenant + \x00 + key`); kunci yang sama dari tenant berbeda tidak lagi memutar hasil tenant pertama.
- `AdmissionConfig.Quota` (opsional) mewiring `src/quota` ke `SubmitRequest`: principal wajib ada di konteks, biaya request/concurrency/token/KV/memory dari `CostEstimate` dibebankan atomik saat request diterima dan dilepas di semua jalur penyelesaian `run()`; kegagalan `Push` menggulung reservasi. Admission global lama tetap menjadi defense in depth. Kompatibilitas batch kontinu (`CompatibilityKey`) sudah mempartisi tenant bila keyFn menyalin tenant.

### 10.6 Gateway (`src/gateway`)

- Jembatan principal: `withIdentity` kini juga menyimpan `identity.Principal` setara dari `ClientIdentity` terautentikasi ke konteks request (tenant kosong seperti legacy token tidak menghasilkan principal).
- `RouteRequest.TenantID` diisi handler HTTP dari identitas terautentikasi (tidak pernah dari body/header) dan menamespacekan: kunci afinita sesi (sebelumnya hanya session+model, dapat dibajak antar tenant), kunci idempotency routing, kunci antrean fair (sebelumnya semua `"default"`), dan instance embed batcher (sebelumnya per worker saja).
- Residu yang disengaja: limiter HTTP per tenant yang sudah ada (`tenantLimiter`) tetap menjadi penegak request/concurrency di layer HTTP; penyatuan limiter itu ke `quota.Manager` adalah pekerjaan lanjutan, bukan bagian acceptance isolasi ini. `RouteRequest.TenantID` adalah field pemanggil library tepercaya; batas autentikasinya adalah handler HTTP.

### 10.7 Shared-model residency (definisi)

Model yang sama boleh resident dipakai banyak tenant bila semua syarat berikut terpenuhi: (1) bobot immutable dan read-only selama resident; lookup/resolusi artefak dibatasi owner tenant pada registry; (2) state per-request tidak pernah dibagi: KV/prefix cache berkunci tenant (bagian 10.4), kompatibilitas batch per tenant, hasil/idempotency per tenant (10.5), afinita dan antrean per tenant (10.6); (3) tidak ada jalur di mana output model atau isi dokumen dapat mengubah kunci-kunci tersebut di atas. Handle library in-process (`inference.Session`, pointer `ModelRuntime`, buka CAS per digest) tetap merupakan kapabilitas pemanggil tepercaya dalam satu proses; isolasi remote dicapai karena gateway tidak pernah mengekspos handle mentah lintas tenant.

### 10.8 Offboarding dan revokasi lintas store

| Store | Operasi | Bukti test |
| --- | --- | --- |
| Registry (+ file persisten) | `RemoveTenant` | lintas tenant ditolak, milik sendiri persisten terhapus, tenant lain utuh |
| Document store | `DeleteDocument`/`DeleteRevision` (vektor eksternal adalah tanggung jawab pemanggil, sesuai kontrak store yang ada) | delete lintas tenant ditolak dan dokumen tetap ada |
| Workflow checkpoint | `DeleteTenant` | delete tenant lain ditolak unauthorized, milik sendiri terhapus |
| Quota | `ForgetTenant` | state dan record idempotency tenant hilang, tenant lain utuh |
| Metering | `ForgetTenant` | event dan agregat tenant hilang, tenant lain utuh |
| Authz decision cache | `InvalidateTenant` (T22.1) | entri tenant terhapus dari cache |

### 10.9 Verifikasi T22.4

Negative isolation tests baru di `src/registry/tenant_test.go`, `src/rag/tenant_test.go`, `src/workflow/tenant_test.go`, `src/generation/tenant_test.go`, `src/inference/scheduler_tenant_test.go`, `src/gateway/tenant_test.go`, plus `ForgetTenant` di quota/metering. Seluruh suite package yang disentuh hijau pada verifikasi akhir increment ini (dicatat di laporan perubahan).

## 11. Addendum T22.5 - Credentials and scoped service identity (`src/credential`)

Package baru `src/credential` menyediakan credential-provider interfaces dan provider statis in-memory yang menjadi fondasi scoped service identity.

### 11.1 Bentuk dan scope

- `Credential` adalah metadata terdaftar tanpa secret/hash: ID, tenant, subject, `Kind` (`api-key`, `service`, `tool`), WorkerID khusus service, ToolName khusus tool, `Actions` (`[]authz.Action`), `SecretScopes`, NotBefore/ExpiresAt, dan status revoked. Validasi menolak campuran field yang tidak konsisten per kind.
- `Credential.Principal()` memetakan kind menjadi `identity.Principal` (`client` untuk API key, `service` untuk token service dan secret tool) dengan auth method khusus (`api-key`, `service-token`, `tool-secret`).
- Least-privilege: daftar `Actions` kosong berarti tidak ada action yang diberikan eksplisit; pemeriksaan tool di workflow menolak service credential ber-action yang tidak memuat `tool:invoke`.

### 11.2 Provider lifecycle

- `Provider.Authenticate(ctx, presentedSecret)` adalah satu-satunya interface yang wajib diimplementasikan adapter eksternal (secret manager, database aplikasi); `Manager` menambah `Issue`/`Revoke`/`Rotate`. `ProviderFunc` menyesuaikan fungsi biasa.
- `StaticProvider` menyimpan hanya hash SHA-256, membandingkan konstan-waktu atas semua record (termasuk hash rotasi sebelumnya dalam jendela overlap), dan menolak secara berurutan: tidak cocok, dicabut, belum berlaku, kedaluwarsa, masing-masing membungkus sentinel khusus (`ErrCredentialInvalid`, `ErrCredentialRevoked`, `ErrCredentialNotYetValid`, `ErrCredentialExpired`) sekaligus `errs.ErrUnauthenticated` agar boundary dapat memetakan 401 tanpa membocorkan penyebab ke pemanggil tak tepercaya.
- Rotasi mempertahankan secret lama selama `RotationOverlap` (bawaan satu jam; hasil autentikasi menandainya dengan `ViaPreviousSecret`), lalu menolaknya. Credential yang dicabut atau kedaluwarsa tidak dapat dirotasi. Pencabutan menolak secret berjalan dan secret sebelumnya dalam overlap sekaligus.
- `Issue` menghasilkan secret acak 256-bit yang dikembalikan tepat satu kali; `Register` menerima secret buatan eksternal dengan validasi panjang/karakter.

### 11.3 Higiene secret

- `IssuedCredential` mereduksi secret di `String`/`GoString`/`MarshalJSON` (mengikuti pola `hub.AuthMaterial` yang sudah ada), dan metadata credential tidak pernah memuat secret atau hash.
- Pesan error tidak pernah mengutip secret yang disajikan; diuji eksplisit untuk secret salah, format teks/JSON, dan snapshot `Records`.
- Checkpoint workflow tidak memiliki field credential apa pun (struct `RunState`/`Checkpoint` tidak berubah), sehingga tidak ada jalur secret masuk ke persistensi checkpoint; scope credential tool ditegakkan di `ToolRegistry.Invoke` sebelum handler berjalan (tool harus sama dengan ToolName credential, semua RequiredSecretScopes harus dimiliki credential, tenant credential harus sama dengan tenant efektif).

### 11.4 Residu dan status integrasi

- Gateway `StaticTokenAuthenticator` untuk worker dan `ClientKey` gateway tetap store terpisah yang sudah memiliki rotasi overlap dan expiry untuk client key; adopsi `credential.Provider` oleh gateway (terutama expiry/revocation untuk worker token) adalah pekerjaan wiring lanjutan dan dicatat di sini, bukan diklaim selesai.
- `StaticProvider` in-memory per proses dan tanpa persistensi bawaan; secret manager eksternal mengimplementasikan `Provider`/`Manager` dengan store hash-nya sendiri.

### 11.5 Verifikasi T22.5

`go test ./src/credential/... ./src/workflow/...` hijau: issue/authenticate service dan tool, secret salah/kedaluwarsa/dicabut, batas overlap rotasi, redaksi di semua format, register eksternal, scope tool di workflow (tool lain ditolak, scope hilang ditolak, dalam scope lolos, service tanpa action tool ditolak), dan autentikasi konkuren saat revokasi.

## 12. Addendum T22.6 - Audit and policy operations (`src/audit`)

Package baru `src/audit` adalah audit log terbatas dengan hash chain; pemisahan dari metering disengaja: metering mencatat pengukuran konsumsi (dengan provenance), audit mencatat keputusan dan tindakan (siapa, aksi apa, hasil, dan referensi keputusan).

### 12.1 Emit yang ter-wire

| Sumber | Event | Prakara |
| --- | --- | --- |
| `authz.Engine.Evaluate` | `CategoryAuthorization` (atau `CategoryArtifact`) untuk setiap keputusan termasuk cache hit dan penolakan input, dengan `DecisionRef{PolicyVersion, ReasonCode, RuleIndex}` | Recorder opsional di `EngineOptions`; pemanggil di luar engine tidak berubah |
| `quota.Manager.Reserve` | `CategoryQuota` pada setiap penolakan, dengan dimensi/limit/retry details | Recorder opsional di `Config` |
| `credential.StaticProvider` | `CategoryAdministrative` untuk credential issue/register/rotate/revoke (termasuk per credential pada `RevokeTenant`) | Recorder opsional di `Config` |
| Gateway `AuditSink` | Auth/keputusan HTTP menjadi record berantai melalui `GatewayAuditSink(store)` untuk dikonfigurasi aplikasi pada `ServerConfig.AuditSink` | Adapter di `src/gateway/tenant.go`; gateway tidak diubah perilakunya bila sink tidak dipasang |

`Record` tidak pernah memuat prompt, isi dokumen, output, secret, atau hash secret; `Details` terbatas pada metadata kode/ID.

### 12.2 Retensi, integritas, dan ekspor

- Store mempertahankan maksimal `MaxEvents` record (bawaan 8192) dalam ring FIFO; `Head.AnchorHash` adalah hash record tergusur terakhir sehingga rantai yang dipertahankan tetap terverifikasi penuh dari anchor (`Verify`). `Head{Sequence, Hash}` adalah kepala untuk penjangkaran eksternal: operator menyimpan head terakhir yang diekspor dan membandingkannya pada pemeriksaan berkala untuk mendeteksi pemotongan ekor atau penggantian store utuh, yang tidak dapat dideteksi hash chain saja.
- Integritas bersifat tamper-evident: perubahan isi, penghapusan record tengah, atau perubahan urutan pada record yang dipertahankan terdeteksi `Verify` dengan `ErrIntegrityMismatch` (diuji untuk tamper dan penghapusan tengah). Penandatanganan kriptografis dengan kunci adalah adapter opsional aplikasi, bukan bagian store ini.
- `Export` menulis snapshot JSON Lines dalam urutan sequence; ekspor adalah tanggung jawab aplikasi berkala sebelum penggusuran melebihi jendela retensi. Append idempoten per EventID dalam jendela retensi yang sama bila isi replay identik; EventID yang sama dengan isi berbeda ditolak sebagai konflik (`errs.ErrInvalidArgument`) dan tidak menimpa atau mengembalikan record lama secara diam-diam.
- `RecordDecision` menyanitasi action/resource/actor yang tidak valid agar penolakan input tetap tercatat, dan untuk keputusan lintas tenant memfilekan record pada tenant resource sambil menyimpan tenant aktor di `Details["actor_tenant"]`. `RecordQuotaExceeded` juga hanya menyalin actor ID yang valid sehingga kegagalan validasi aktor tidak menghilangkan event kuota.
- Diagnostics keputusan: `ExplainDecision(DecisionRef)` menghasilkan satu kalimat dari kode alasan tetap dan nomor versi/rule tanpa nilai request/resource/principal mana pun (diuji tidak memuat tenant/resource).

### 12.3 Prosedur tenant deletion (offboarding)

Urutan yang aman (ekspor bukti selalu mendahului penghapusan yang menghancurkan):

1. Ekspor audit (`Store.Export`) dan agregat metering tenant; simpan `audit.Head` sebagai anchor. Keputusan retensi accounting dicatat operator sebelum langkah 6.
2. Cabut semua credential tenant: `credential.Manager.RevokeTenant`.
3. Invalidasi keputusan ter-cache: `authz.Engine.InvalidateTenant`.
4. Hapus resource milik tenant: `registry.LocalProvider.RemoveTenant` (persisten), dokumen RAG per dokumen lewat `DeleteDocument` beserta penghapusan vektor eksternal oleh aplikasi (kontrak store memang tidak menyentuh vector store eksternal), checkpoint workflow lewat `DeleteTenant`.
5. Verifikasi negatif: lookup registry, baca dokumen, dan load checkpoint tenant tersebut gagal untuk principal tenant itu maupun principal lain.
6. Bila keputusan retensi mengharuskan penghapusan jejak accounting: `quota.ForgetTenant` dan `metering.ForgetTenant`. Langkah ini menghancurkan state tenant di kedua package dan tidak dapat dibatalkan; jangan jalankan sebelum langkah 1 selesai.
7. Simpan anchor audit terakhir di luar store sebagai bukti bahwa penghapusan adalah offboarding yang disengaja, bukan kehilangan record.

### 12.4 Incident response (ringkasan runbook)

1. **Deteksi dan bekukan bukti.** Jalankan `Store.Verify` dan bandingkan `Store.Head` dengan anchor ekspor terakhir. Ekspor record yang dipertahankan segera (`Export`) sebelum ada penggusuran atau offboarding; jangan jalankan `ForgetTenant`/`RemoveTenant` apa pun sebelum ekspor selesai.
2. **Mengandung.** Cabut credential tenant terkait (`RevokeTenant`), naikkan versi policy lewat `Engine.UpdatePolicy` (cache keputusan kosong otomatis), dan invalidate cache per tenant (`InvalidateTenant`) untuk pencabutan segera tanpa bump versi.
3. **Rekonstruksi.** Saring `Store.Events` per tenant/kategori/aksi/outcome untuk membangun kronologi; pakai `ExplainDecision` pada `DecisionRef` untuk alasan penolakan tanpa membuka data terproteksi. Aggregat metering dipakai untuk dampak pemakaian, bukan sebagai bukti keputusan.
4. **Rotasi dan bangun ulang.** Rotasikan credential yang selamat (`Rotate`), terbitkan ulang yang dicabut dengan TTL baru, dan pulihkan budget kuota lewat `UpdateBudget`. Semua tindakan administratif di atas sendiri tercatat sebagai audit event `administrative` bila recorder terpasang pada boundary tersebut.
5. **Verifikasi akhir.** `Verify` harus lolos dan `Head` baru dicatat sebagai anchor ekspor berikutnya.

### 12.5 Verifikasi T22.6

`go test ./src/audit/...` hijau (chain dan anchor sesudah eviction, dedup EventID, ekspor JSONL, tamper dan penghapusan tengah terdeteksi, explainability tanpa nilai terproteksi) dan wiring recorder teruji end-to-end di package audit itu sendiri untuk authz, quota, dan credential, ditambah `src/gateway/tenant_test.go` untuk jembatan AuditSink gateway.

## 13. Addendum T22.7 - Abuse, fairness and compliance verification

### 13.1 Adversarial tests yang ditambahkan

- **Noisy neighbor (quota):** tenant-a menghabiskan concurrency+window miliknya sendiri dan ditolak, tenant-b pada saat yang sama tetap mendapat reservasi penuh; lihat `TestNoisyNeighborTenantIsolation` di `src/quota/manager_test.go`.
- **Quota races (konkuren):** 32 goroutine bersaing pada limit concurrency 4 menghasilkan tepat 4 sukses (`TestConcurrentReservationsRespectHardLimit`, sudah ada sejak T22.2, dijalankan ulang sebagai bagian suite T22.7).
- **Retry storms:** 16 goroutine mengirim reservasi dengan idempotency key yang sama secara bersamaan; semua berhasil, window dan gauge terbebankan tepat sekali (`TestRetryStormSameIdempotencyKeyChargedOnce`). Pola yang sama untuk usage event terekam di metering (dedup konkuren 16 pengiriman, tepat satu terhitung) dan untuk gateway idempotency per tenant.
- **Cache isolation konten:** dua tenant menyimpan KV state berbeda untuk prefix token yang identik; masing-masing hanya membaca valuenya sendiri (`TestPrefixCacheSameTokensDifferentTenantContent` di `src/generation/tenant_test.go`), melengkapi uji miss lintas tenant yang sudah ada.
- **Revocation end-to-end:** tool credential yang dicabut tidak dapat lagi diautentikasi untuk membangun konteks invoke (`TestRevokedCredentialCannotInvokeTool` di `src/workflow/tenant_test.go`), melengkapi penolakan provider-level di T22.5.
- **Fuzz:** `FuzzEventJSON` (metering), `FuzzAuditRecordJSON` (audit), dan `FuzzAuthenticateSecret` (credential) memastikan input arbitrary tidak pernah panic, event/record valid selalu dapat dicatat dan diverifikasi rantainya, dan secret yang disajikan tidak pernah lolos selain secret yang diterbitkan serta tidak pernah muncul di teks error. Seed corpus berjalan sebagai unit test biasa; fuzzing berkelanjutan adalah pekerjaan CI terpisah.
- **Fault injection:** TTL lease reservasi yang ditinggalkan goroutine mati disapu dan membebaskan gauge; kegagalan budget memori global menggulung reservasi kuota; record audit yang dirusak atau dihapus dari tengah terdeteksi `Verify`; konteks batal tidak membebankan apa pun.
- **Multi-tenant integration:** `TestT22EndToEndTenantGovernanceScenario` di `src/audit/integration_t22_test.go` menjalankan satu skenario penuh: scoped credential dua tenant, keputusan authz allow/deny lintas tenant, kebisingan kuota satu tenant tidak memengaruhi tenant lain, metering measured+estimated terpisah dan dedup replay, pencabutan tenant, verifikasi rantai audit, dan ekspor bebas secret.

### 13.2 Compliance: accounting/telemetry tidak mengekspos konten

Struktur tipe adalah jaminan utamanya: `metering.Event`, `audit.Event`, `quota.Usage`, dan `credential.Credential` tidak memiliki field untuk prompt, isi dokumen, output tool, atau secret (field `SecretScopes` pada credential menyimpan nama scope, bukan nilai secret). Hal ini dikunci oleh test refleksi `assertNoContentFields` pada integration test di atas, yang menolak nama field persis `prompt`/`secret`/`password`/`content`/`text` dan substring konten pada keempat tipe tersebut. Ditambah redaksi secret di credential (T22.5) dan batasan detail/attributes pada audit/metering, ekspor dari semua jalur tersebut tidak memuat prompt, isi dokumen, atau kredensial; asersi ekspor skenario T22 juga memeriksa secret yang diterbitkan dan sentinel prompt tidak muncul di JSONL audit maupun agregat metering.

### 13.3 Matriks publik

Matriks isolasi dan governance per boundary, semantik budget, provenance accounting, credential, audit, prosedur offboarding, dan keterbatasan/residu sekarang diterbitkan di `docs/public/guides/TENANT_GOVERNANCE.md` dan ditautkan dari halaman usage `identity`.

### 13.4 Verifikasi T22.7

Semua suite package yang disentuh TASK_22 hijau pada verifikasi akhir (identity, authz, quota, metering, credential, audit, registry, rag, workflow, generation, inference, gateway), `go vet` dan `validate-docs` lulus, dan race detector dijalankan CI Linux (linker race lokal Windows tidak tersedia di lingkungan pengembangan ini; build race linux/amd64 terverifikasi).

## 14. Independent review pass (2026-12-09)

Review independen atas implementasi T22 menemukan dan memperbaiki residu berikut. Setiap perbaikan disertai regression test; status T22 tidak berubah karena kontrak publik dan semantik yang didokumentasikan tetap sama, kecuali perilaku yang sebelumnya tidak konsisten dengan kontrak tersebut.

### 14.1 Quota (`src/quota`)

- `Reservation.ExpiresAt` membaca `expiresAt` di bawah kunci Manager sehingga tidak race dengan `Release`/sweep.
- `checkLocked` memeriksa overflow gauge dan counter window bahkan saat `BypassLimits`; biaya yang secara struktural mustahil (`cost > MaxInFlight`/`WindowLimit`) ditandai `Permanent` agar klien tidak retry selamanya. Cabang `releaseCore` yang tidak terjangkau dihapus.
- Pemakaian ulang idempotency key kini juga menolak perubahan opsi bypass, bukan hanya biaya.
- Test: `TestReservationExpiresAtConcurrentRelease`, `TestIdempotencyRejectsChangedBypassOption`, `TestBypassStillRejectsCounterOverflow`, `TestImpossibleCostsArePermanent` di `src/quota/manager_test.go`.

### 14.2 Audit (`src/audit`, `src/gateway`)

- EventID yang sama dengan isi berbeda ditolak sebagai konflik (`errs.ErrInvalidArgument`); replay dengan isi identik tetap idempoten. Sebelumnya konflik diam-diam mengembalikan record lama.
- `RecordDecision` dan `GatewayAuditSink` menyanitasi action/tenant/actor/resource/details yang tidak valid sehingga penolakan input tetap tercatat, bukan hilang karena validasi record.
- `RecordQuotaExceeded` hanya menyalin actor ID yang valid dan tetap mencatat event kuota bila prinsipal tidak lengkap.
- Test: `TestDuplicateEventIDReturnsExisting`, `TestDuplicateEventIDRejectsDifferentContent`, `TestRecordDecisionSanitizesInvalidInput`, `TestGatewayAuditSinkBridgesToStore`.

### 14.3 Credential (`src/credential`)

- `Register` menolak context nil; recorder lifecycle (`Revoke`, `RevokeTenant`, `Rotate`) dipanggil setelah kunci provider dilepas agar implementasi recorder tidak dapat deadlock dengan provider.
- `provider.go` dipecah menjadi `provider.go`, `issued.go`, dan `secrets.go` agar tetap di bawah batas ukuran file.
- Test: `TestRegisterRejectsNilContext`, `TestCredentialLifecycleRecorderRunsOutsideLock`.

### 14.4 Metering (`src/metering`)

- `bucketStart` memakai `time.Time.Truncate(bucket).UTC()` dan kunci agregat menyimpan `time.Time`, sehingga timestamp di luar rentang `UnixNano` tidak overflow atau salah bucket.
- Test: `TestBucketStartHandlesTimesOutsideUnixNanoRange` di `src/metering/bucket_internal_test.go`.

### 14.5 Workflow (`src/workflow`)

- Pemeriksaan `tool.TenantScoped` dijalankan setelah tenant efektif diturunkan dari principal, sehingga tool tenant-scoped menerima principal tenant yang sama (sebelumnya urutan cek menolak principal yang sah).
- Test: `TestTenantScopedToolAcceptsPrincipalTenant` di `src/workflow/tool_test.go`.

### 14.6 Inference scheduler (`src/inference`)

- Tenant efektif request kini diturunkan dari principal terautentikasi: `RequestMeta.Tenant` yang berbeda ditolak (`ErrTenantMismatch`) dan nilai kosong diisi dari principal. Sebelumnya namespace idempotency bergantung pada metadata pemanggil, sehingga dua tenant yang mengirim kunci sama tanpa `meta.Tenant` dapat berbagi hasil selesai atau bergabung ke eksekusi in-flight tenant lain.
- `Stop` melepas reservasi kuota request yang di-drain dan mengirim error stopping ke seluruh waiter idempotency, sehingga kuota tenant tidak tertahan dan kanal duplikat tidak menggantung. Dua jalur gagal `Push` di worker juga melepas reservasi.
- Waiter idempotency in-flight menerima hasil yang sama saat request primer selesai; sebelumnya waiter dapat menggantung.
- Test: `TestSchedulerIdempotencyNamespacedByPrincipalTenant`, `TestSchedulerRejectsDeclaredTenantMismatch`, `TestSchedulerStopReleasesQueuedQuotaAndWaiters`, `TestRequestSchedulerInFlightWaiterReceivesResult`.

### 14.7 Gateway tenant limiter (`src/gateway`)

- Token bucket kini mengisi ulang token juga ketika `Burst` nol dan laju positif (memakai burst turunan dari laju). Sebelumnya bucket terisi awal tetapi tidak pernah refill, sehingga tenant kehabisan kuota permanen setelah burst pertama.
- Test: `TestTenantLimiterDerivedBurstRefills` di `src/gateway/security_test.go`.

### 14.8 Verifikasi review

Focused tests seluruh paket T22, `go test ./...`, `go vet ./...`, `gofmt -l`, `go build ./...`, build lintas platform (windows/amd64, linux/amd64, linux/arm64), dan `validate-docs.ps1` dijalankan ulang setelah perbaikan. `go test -race` tetap menjadi bukti CI Linux karena toolchain race lokal Windows tidak tersedia.
