# TASK 16.0 — Audit Agent Workflow & RAG

**Status audit:** Selesai (audit + definisi use case/trust model/scope; belum ada implementasi engine)
**Tanggal:** 2026-12-07
**Scope:** inventaris kontrak extension, data, tokenizer, embedding, model runtime, distributed task, dan checkpoint yang relevan; definisi use case awal; trust model; scope ingestion dan vector-store adapter.
**Kanonik:** item ini memetakan ke `TASK_16.md` T16.0. Item P20 terdekat adalah P20-001 (workflow graph), yang **belum** dicentang oleh audit ini.

## 1. Ringkasan eksekutif

- Belum ada engine workflow agent, tool registry, RAG ingestion, embedding service, atau vector store di repo. Pencarian `workflow`/`vector` atas `src/` hanya menemukan hal yang tidak terkait (vectorisasi compiler, dsb).
- Primitif yang dapat dipakai sudah ada dan cukup stabil untuk menjadi fondasi: runtime model TASK_14 (`ModelRuntime`/`ModelSession`), tokenizer `data`, registry ekstensi TASK_10, registry operator autograd, budget memori TASK_15, dan pola checkpoint berversi di distributed/training.
- Celah utama yang harus dibangun TASK_16 sepenuhnya baru: graf workflow bertipe, run-state/checkpoint workflow, tool contract + policy, kontrak dokumen/chunk/provenance, embedding interface, exact vector index, retrieval terfilter tenant, perakitan jawaban ter-grounded, dan evaluasi.
- Dependensi TASK_15 yang masih parsial (packed-kernel wiring, budget workspace/KV, evidence native Linux/ARM64) **tidak memblokir** T16.0–T16.3 selama TASK_16 hanya bergantung pada antarmuka yang dibekukan di §3. Gap tersebut dicatat sebagai risiko di §7, bukan blocker serial.

## 2. Inventaris kontrak existing

| Area | API/file saat ini | Yang sudah dijamin | Gap untuk TASK_16 |
|---|---|---|---|
| Extension policy (TASK_10) | `src/extension`: `Extension` (hanya `Descriptor()`), `Descriptor` tervalidasi (nama, versi semver, `APIVersion`, metadata), `Capability` himpunan tertutup (`operator`, `tokenizer`, `backend`, `diagnostics`), `Registry` dengan clone anti-alias | Registrasi tervalidasi; kapabilitas yang tidak dideklarasikan ditolak (`ErrCapabilityNotDeclared`); versi API ditegakkan | Tidak ada kontrak tool: tidak ada skema input/output, timeout, concurrency, idempotency, atau allowlist per-run. `Capability` ekstensi ≠ capability tool; TASK_16.3 harus mendefinisikan kontrak tool sendiri dan boleh memakai pola descriptor/registry ini sebagai preseden |
| Operator registry | `src/autograd` registry operator + `src/compiler` kernel registry (terverifikasi dari lapisan TASK_14/ONNX) | Registrasi tertutup dengan validasi | Bukan registry tool agent; jangan dicampur. Preseden pola saja |
| Tokenizer | `src/data.Tokenizer` (`Encode`/`EncodeBatch`/`Decode` dengan ctx, deterministik untuk konfigurasi sama, aman panggilan bersamaan, `VocabSize`/`SpecialTokens`) + `TokenizerFunc` | Tokenisasi deterministik dan dapat dibatalkan | Token budget workflow (T16.1) dapat memakai `VocabSize`/hasil encode; tidak ada kontrak hitungan token untuk prompt assembly yang terikat provenance |
| Data/dataset | `src/data` memuat kontrak dataset/batch/source dan adapter (mis. CSV, audio) | Ada infrastruktur data umum | Tidak ada kontrak source/document/revision/chunk/provenance untuk RAG, tidak ada content digest, tidak ada lifecycle revisi/deletion/re-index. T16.4 wajib mendefinisikan kontrak baru; reuse API data existing hanya setelah inventaris per-API di T16.4 |
| Model runtime (TASK_14) | `src/inference`: `ModelRuntime` (state machine New/Ready/Draining/Closed/Failed, `Load`/`Run`/`Drain`/`Close`/`Unload`, `ModelBackend` interface, limits, stats), `ModelSession` (`Start`/`Infer`/`Stop`/`Close`), `GGUFGenerator`, loader GGUF eager/lazy (TASK_15) | Lifecycle model/sesi deterministik, cancellation, drain saat close, budget per-request terpasang di sesi, budget per-model saat load | Tidak ada binding workflow↔runtime (node model inference, budget token per-run, pemetaan error model ke error node). Binding adalah milik T16.1 di atas antarmuka ini, bukan perubahan runtime |
| Generation/KV | `src/generation`: `Generator` (forwardFn + sampling), `KVCache`, `CachePolicy` (kapasitas token, evict `reject`/`evict-oldest` dengan syarat `PositionOffset`) | Pembatasan kapasitas token cache dengan error eksplisit sebelum forward | Akuntansi byte KV cache tidak terhubung ke `memory.Budget`; workflow tidak boleh membaca internal KV cache — budget token workflow dihitung dari token, bukan byte KV |
| Embedding | `src/transformer.Embedding` adalah lapisan token embedding di dalam model; tidak ada embedding service/interface untuk retrieval | — | Interface embedding retrieval (model/versi/dimensi + ctx) adalah baru di T16.5; kecocokan dimensi/modell harus gagal sebelum search |
| Distributed checkpoint | `src/distributed.DistributedCheckpoint`/`CheckpointManager` (`Version`, `RunID`, `Epoch`, `WorldSize`, `Rank`, `Batch`) dan `src/autograd` checkpoint | Preseden skema checkpoint berversi + integrity/fuzz tests di domain training | Domainnya training terdistribusi, bukan run-state workflow; skema, identitas run, dan semantik resume agent harus didefinisikan sendiri di T16.2 (boleh meminjam pola versioning + digest, bukan formatnya) |
| Scheduler | `src/scheduler.Policy` (`GoWorkers`, `BLASThreads`) | Penjadwalan komputasi CPU | Bukan penjadwalan workflow/DAG; konkurensi node adalah domain baru T16.1 dengan batasnya sendiri |
| Hub/discovery | `src/hub` (source, fetcher, cache, modelcard, auth) | Discovery/fetch artefak model | Bukan ingestion dokumen RAG; jangan dipakai sebagai jalur dokumen tanpa kontrak provenance T16.4 |
| Memory budget + residency (TASK_15) | `src/memory.Budget` (kategori heap/mapped/cache/workspace/KV/request staging; policy reject/queue/evict/bounded), `src/storage.Residency` + `Stats()`, observabilitas terpadu inference | Admission control nyata di load model dan per-request sesi; antrean bounded; cleanup teruji | Budget workspace/KV internal belum ter-wire; workflow memakai budget level-run sendiri dan tidak bergantung pada akuntansi byte internal tersebut (lihat §7) |
| Error & machine gate | `src/errs` sentinels (`ErrInvalidArgument`, `ErrResourceExhausted`, `ErrStorageReleased`, dsb); `machine.Check` di `TestMain` test binary (aturan repo) | Error terstruktur yang kompatibel `errors.Is/As`; kegagalan deterministik terdeteksi test | Node/workflow errors di T16.1 harus memetakan ke sentinel ini, bukan membuat hierarki error baru yang tidak kompatibel |

## 3. Contract freeze (apa yang boleh dan tidak boleh dipakai TASK_16)

Boleh dipakai sebagai fondasi stabil (perubahan internal di belakang antarmuka ini bukan breaking change untuk TASK_16):

- `inference.ModelRuntime`, `inference.ModelSession`, `inference.LoadedModel`, opsi load/sesi termasuk hook budget (`LoadOptions.Budget`, `SessionOptions.Budget`/`RequestBytes`).
- `data.Tokenizer`.
- `memory.Budget`/`Reservation` dan `storage` (`Residency`, `Stats`, `MmapReadOnly*`, `BoundedReaderAt`) hanya lewat API publik tersebut.
- Pola descriptor/registry dari `src/extension` sebagai preseden desain (bukan dependensi runtime langsung untuk tool).

Dilarang bergantung langsung (internal yang belum stabil / di luar domain):

- Isi `memory.Pool`/`memory.Arena` dan akuntansi byte internal KV cache `generation` — TASK_16 menghitung budget workflow sendiri (steps/tokens/waktu/bytes output) dan tidak membaca byte internal tersebut.
- Kernel packed-quantized dan representasi parameter `nn`/`transformer` — TASK_16 tidak boleh mengasumsikan bobot tetap mapped setelah bind; klaim memori apa pun di contoh harus sesuai jalur yang benar-benar berjalan.
- Format checkpoint distributed/training sebagai format run-state workflow.
- Parser format model apa pun (`interop` GGUF/GGML/ONNX) — orkestrasi tidak memiliki parser.

## 4. Trust model

### 4.1 Aktor dan aset

| Aktor | Tingkat kepercayaan | Catatan |
|---|---|---|
| Developer aplikasi (pemilik kode Go) | Dipercaya | Satu-satunya sumber instruksi sistem/developer dan definisi workflow/tool allowlist |
| End user / tenant | Semi-dipercaya | Input user adalah permintaan, bukan instruksi sistem; dibatasi budget dan scope tenant |
| Penulis dokumen sumber (corpus) | **Tidak dipercaya** | Dokumen dapat berisi prompt injection; konten tidak pernah menjadi instruksi |
| Penyedia tool / output tool | Semi-dipercaya | Output tool adalah data tak tepercaya; tool itu sendiri hanya berjalan bila terdaftar + ter-allowlist + scoped |
| Output model | Tidak dipercaya | Hasil generate wajib validasi aplikasi sebelum dipakai sebagai perintah/data tepercaya |
| Checkpoint/run-state | Tidak dipercaya saat dimuat ulang | File/state dari luar proses diperlakukan sebagai input tak tepercaya: validasi skema/versi/digest sebelum resume |

Aset yang dilindungi: prompt dan instruksi sistem, isi dokumen dan provenance-nya, argumen dan hasil tool, secret/credential, identitas dan isolasi tenant, run-state dan trace, serta anggaran sumber daya (CPU, memori, token, waktu).

### 4.2 Aturan trust yang mengikat semua subtask

1. **Hierarki instruksi satu arah.** Instruksi sistem/developer hanya berasal dari kode aplikasi. Teks dari dokumen retrieval, output tool, input user, dan output model selalu diberi label data dan tidak pernah dipromosikan menjadi instruksi, terlepas dari isinya.
2. **Provenance sebelum konteks.** Chunk hanya boleh masuk prompt assembly bila (a) lolos filter tenant/metadata, (b) tertelusur ke source+revision+span tertentu. Retrieval kosong menghasilkan abstention/sitasi kosong, tidak pernah sitasi karangan.
3. **Tool adalah capability, bukan teks.** Tool hanya dapat dipanggil lewat registry dengan allowlist per-run, skema bertipe tervalidasi sebelum dan sesudah, timeout, batas ukuran hasil, dan scope secret. Argumen tool tidak boleh berisi secret kecuali capability tool secara eksplisit menyatakannya, dan secret tidak pernah masuk prompt/log/trace.
4. **Budget adalah kontrol keamanan.** Setiap run dibatasi steps, model calls, token, waktu, konkurensi, dan output bytes agar loop tak terbatas dari input/hostile dokumen tidak dapat menghabiskan sumber daya. Kegagalan tool/model tidak boleh melewati budget (retry hanya untuk tool yang dinyatakan retry-safe, dengan idempotency key).
5. **State tidak tepercaya saat resume.** Checkpoint workflow wajib berversi dan berdigest; checkpoint yang gagal validasi/versi/digest ditolak, bukan ditebak. Resume tidak boleh menduplikasi side effect yang sudah commit (idempotency key per operasi berside-effect).
6. **Redaksi default.** Prompt, dokumen, argumen tool, token, dan secret diredaksi dari log/trace default; observability hanya membawa ID, ukuran, dan status.
7. **Isolasi tenant end-to-end.** Identitas tenant (disediakan aplikasi) memfilter retrieval dan run-state sebelum konten apa pun diekspos ke konteks model; tidak ada jalur pintas "ambil semua lalu filter di prompt".

### 4.3 Ancaman utama dan mitigasi yang disyaratkan

| Ancaman | Mitigasi wajib (subtask pemilik) |
|---|---|
| Prompt injection lewat dokumen retrieval/tool output | Pelabelan data vs instruksi (T16.6), assembly prompt yang memisahkan konteks tak tepercaya, test fixture injection eksplisit |
| Sitasi palsu / jawaban tanpa bukti | Provenance wajib per chunk; abstention eksplisit saat evidence kosong/tidak relevan (T16.6) |
| Kebocoran lintas tenant | Filter tenant/metadata sebelum konten masuk konteks; isolasi run-state per tenant (T16.2, T16.5, T16.6) |
| Privilege escalation lewat tool | Registry + allowlist per-run + capability scopes + validasi skema dua arah (T16.3) |
| Eksfiltrasi secret lewat argumen tool/log | Secret scope per tool; redaksi default; tidak ada secret di prompt/log/trace (T16.3, T16.7) |
| Replay/tamper checkpoint | Versi + digest + validasi saat load; idempotency key menahan duplikasi side effect (T16.2) |
| Kehabisan sumber daya (loop, token, chunk, hasil tool raksasa) | Budget per-run dan limit eksplisit di setiap batas (T16.1, T16.3, T16.4, T16.5) |
| Dokumen malformed/encoding korup | Limit ukuran/encoding/jumlah sebelum embedding; parser dibatasi dan di-fuzz (T16.4) |
| Ketidakcocokan embedding model/dimensi | Metadata embedding terikat ke index; mismatch gagal sebelum search (T16.5) |

## 5. Use case awal, data flow, threat boundary, dan fixture

Notasi boundary: `TB-n` adalah titik trust boundary yang harus dilewati kontrol pada §4.2. Fixture adalah spesifikasi deterministik untuk test di subtask pemiliknya (bukan file yang dibuat di T16.0).

### UC-1 — Single-agent workflow (model saja, tanpa retrieval/tool eksternal)

Alur data:

```text
Aplikasi (instruksi sistem + definisi workflow)
  -> [TB-1: validasi graph & budget run]
  -> Node model (ModelRuntime/ModelSession)
  -> [TB-2: output model tak tepercaya]
  -> Node validation/response assembly
  -> Aplikasi menerima teks + trace teredaksi
```

- Boundary: TB-1 definisi workflow dari developer (dipercaya, tetap divalidasi graf/budget); TB-2 output model (tidak dipercaya, tidak pernah menjadi perintah).
- Fixture `single_agent`: fake `ModelBackend`/`ModelSession` deterministik (pola fake backend yang sudah ada di test runtime) mengembalikan logits tetap untuk input tetap; assertion: run sukses dalam budget, trace berisi node start/finish tanpa prompt, run kedua dengan input sama menghasilkan output identik.
- Pemilik: T16.1.

### UC-2 — Retrieval-backed answer (RAG dengan sitasi)

```text
Sumber dokumen (tak tepercaya)
  -> [TB-1: ingestion terbatas + digest revisi]
  -> Chunk + provenance (source, revision, span)
  -> Embedding (interface T16.5)
  -> Exact index (filter tenant/metadata)
  -> [TB-2: filter otorisasi sebelum konteks]
  -> Prompt assembly berlabel data + sitasi terstruktur
  -> Node model
  -> [TB-3: output model tak tepercaya]
  -> Validator aplikasi + sitasi ke source span
```

- Boundary: TB-1 dokumen masuk sebagai data tak tepercaya dengan limit; TB-2 tidak ada chunk yang mencapai model tanpa lolos filter tenant; TB-3 jawaban model tidak dipercaya sampai sitasi terverifikasi ke span nyata.
- Fixture `rag_grounded`: corpus Markdown kecil (2 dokumen, 1 revisi adversarial berisi instruksi injection), embedding fake deterministik berdimensi tetap, index exact; assertion: jawaban membawa sitasi ke span yang benar, dokumen injection tidak mengubah instruksi (teks instruksi hanya muncul sebagai kutipan data), retrieval kosong menghasilkan abstention tanpa sitasi.
- Pemilik: T16.4 (ingestion), T16.5 (retrieval), T16.6 (assembly/evaluasi).

### UC-3 — Tool-assisted workflow (tool Go lokal terscope)

```text
Aplikasi (allowlist tool per-run)
  -> [TB-1: policy check pra-invokasi]
  -> Node tool (Go function terdaftar, timeout, batas hasil)
  -> [TB-2: output tool tak tepercaya + validasi skema pasca]
  -> Node model/transform
  -> Aplikasi
```

- Boundary: TB-1 tool hanya yang terdaftar+ter-allowlist+sesuai capability scope; TB-2 hasil tool divalidasi skema dan ukurannya sebelum menyentuh model/state.
- Fixture `tool_scoped`: satu tool fake retry-safe dengan idempotency key dan satu tool tanpa izin; assertion: tool tanpa izin ditolak sebelum invokasi, kegagalan retry-safe diulang dengan key sama (efek terhitung satu), hasil raksasa dipotong/ditolak sesuai batas, kegagalan tool tidak melewati budget run.
- Pemilik: T16.3.

### UC-4 — Resumable multi-step run (checkpoint + resume)

```text
Run step 1..2 (side effect commit dengan idempotency key)
  -> [TB-1: checkpoint ditulis (versi + digest)]
  -> Proses berhenti / instance engine baru
  -> [TB-2: checkpoint tak tepercaya saat dimuat ulang]
  -> Validasi skema/versi/digest -> resume dari step berikutnya
  -> Step berside-effect tidak diulang
```

- Boundary: TB-1 checkpoint adalah aset yang harus berintegritas; TB-2 checkpoint dari luar proses diperlakukan tak tepercaya dan ditolak bila tidak valid.
- Fixture `resumable_run`: workflow 4 step dengan side-effect tool terhitung; hentikan setelah step 2 (simulasi crash via instance baru), resume dari checkpoint, assertion: tool berside-effect total terinvokasi satu kali per key, checkpoint yang dimodifikasi (digest diganti) ditolak, state tenant lain tidak dapat di-resume dari checkpoint tenant ini.
- Pemilik: T16.2.

## 6. Scope ingestion dan vector-store adapter

### 6.1 Ingestion (dimiliki T16.4)

- **Di dalam scope awal:** plain text dan Markdown, dibatasi eksplisit sebelum embedding: ukuran file maksimum, validasi encoding UTF-8, batas jumlah record/halaman (konsep halaman hanya untuk format yang memilikinya), batas jumlah chunk dan panjang konten per chunk, chunking deterministik dengan overlap dan retensi span.
- **Di luar scope awal** (masing-masing butuh parser + limit keamanan sendiri terlebih dahulu): PDF, DOCX, HTML hasil crawl, gambar/audio, arsip terkompresi, dan sumber jaringan yang di-crawl otomatis. Aplikasi boleh memasok teks yang sudah diekstrak sendiri sebagai input adaptor, tetapi ekstraksinya terjadi di luar engine.
- Setiap chunk wajib membawa source ID stabil, revision ID, content digest (sumber dan chunk), dan span yang dapat diverifikasi balik ke teks asal.

### 6.2 Vector store dan embedding (dimiliki T16.5)

- **Di dalam scope awal:** satu implementasi referensi exact search Pure Go (cosine/dot) in-memory dengan validasi dimensi, zero-vector, dan nilai non-finite; kontrak insert/update/delete/filter metadata; urutan hasil deterministik untuk skor seri.
- **Di luar scope awal:** index aproksimasi (mis. HNSW/IVF), vector database eksternal, dan embedding provider remote. Ketiganya hanya boleh masuk sebagai adapter di belakang kontrak yang sama (metadata model/versi/dimensi + cancellation), dengan capability yang dinyatakan eksplisit dan perilaku diuji terpisah — tidak pernah menjadi dependensi inti.
- Ketidakcocokan embedding (model/versi/dimensi berubah) terhadap index harus gagal sebelum search, bukan menghasilkan ranking diam-diam.

### 6.3 Layout paket yang direkomendasikan (keputusan T16.1, belum diimplementasikan)

- `src/workflow`: graf bertipe, engine, run-state/checkpoint, budget run, trace events, tool registry/policy (tool adalah jenis node).
- `src/rag`: kontrak dokumen/chunk/provenance, ingestion terbatas, embedding interface, exact index, retrieval terfilter, perakitan sitasi.
- Contoh runnable untuk aplikasi tinggal di `cmd/examples` yang sudah ada atau `app/<name>` sesuai pola repo; logika bisnis contoh tidak masuk library.

## 7. Risiko dependensi TASK_15 (parsial) dan mitigasinya

| Gap TASK_15 | Dampak ke TASK_16 | Mitigasi di TASK_16 |
|---|---|---|
| Packed-kernel wiring belum ada (`nn`/`transformer` memakai tensor hasil bind) | Tidak ada selama workflow hanya memakai `ModelRuntime`/`ModelSession` | Contract freeze §3; contoh tidak mengklaim bobot tetap mapped |
| Budget belum ter-wire ke Pool/Arena/KV cache internal | Akuntansi byte memori tidak terpadu; budget workflow tetap token/step-based | Budget run dihitung engine T16.1; jangan membaca internal KV/Pool; wiring byte-accurate menjadi pekerjaan TASK_15 lanjutan, bukan prasyarat |
| Lazy bind adalah bind-at-first-use, bukan per-op kernel | Perilaku `Load`/`Forward` terlihat sama dari workflow | Anggap sebagai detail internal loader; fixture workflow memakai fake backend dan satu contoh nyata |
| Evidence native Linux/ARM64 belum ada | Hanya klaim platform yang tertahan | Engine murni Go; bukti platform mengikuti CI, bukan menghentikan pengembangan di Windows AMD64 (platform utama) |

## 8. Keputusan yang harus diambil sebelum pengodean tiap subtask

- **T16.1:** representasi graf (struct Go vs builder), bentuk node type, semantik error node, dan cara budget token dihitung (tokenizer encode vs estimasi) harus diputuskan dan diuji dulu.
- **T16.2:** backend penyimpanan checkpoint (referensi in-memory dulu; file adapter setelahnya), format digest, dan aturan retensi/redaksi default.
- **T16.3:** klasifikasi retry-safe dan bentuk capability scope (string set vs struktur) harus tertutup seperti preseden `extension.Capability`.
- **T16.4:** nilai limit ingestion awal (byte, chunk, overlap) harus ditetapkan dengan test batas, bukan angka sihir di kode.
- **T16.5:** metrik exact awal (cosine vs dot) dan aturan tie-breaking untuk ordering deterministik.

## 9. Acceptance T16.0

- Setiap use case UC-1..UC-4 memiliki alur data (§5), threat boundary (TB per use case + trust model global §4), dan fixture deterministik bernama yang menjadi acceptance test subtask pemiliknya. Terpenuhi.
- Inventaris kontrak existing dengan jaminan dan gap per area (§2) menjadi dasar contract freeze (§3). Terpenuhi.
- Scope ingestion dan vector adapter dinyatakan eksplisit termasuk yang di luar scope (§6). Terpenuhi.
