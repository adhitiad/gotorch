# TASK 16 — Agent Workflow & Retrieval-Augmented Generation Engine

> **Status:** Completed
> **Target branch:** main
> **Target implementation phase:** P20
> **Dependencies:** TASK_6 model/tokenizer workflows; TASK_8 data contracts; TASK_9 inference sessions; TASK_10 extension policy; TASK_13 security; TASK_14 model runtime; TASK_15 memory/residency.

## 1. Objective

Build a Go-native orchestration engine for bounded agent workflows and Retrieval-Augmented Generation (RAG). Applications must be able to compose model calls, retrieval, tools, validation, branching and durable state using explicit Go contracts rather than unbounded prompt loops or provider-specific orchestration.

## 2. Product boundaries

- The engine is a reusable library under src/; application-specific business rules and external integrations stay under app/.
- Model execution goes through TASK_14 ModelRuntime/ModelSession interfaces. Agent orchestration must not own model-format parsers or CPU kernels.
- RAG retrieval is a data-access system: document permissions, tenant scope, source revision and provenance are checked independently of model prompts.
- Tool output and retrieved documents are untrusted data. They must never be treated as system instructions.
- The initial exact in-memory vector index is a correctness/reference implementation. Approximate indexes and external vector databases are optional adapters with separately tested behavior.
- No arbitrary code execution, shell access, unrestricted filesystem access or unrestricted network access is enabled by default.

## 3. Work breakdown

### T16.0 — Agent and RAG requirements audit

- [x] Inventory existing extension, data, tokenizer, embedding, model runtime, distributed task and checkpoint contracts.
- [x] Define initial use cases: single-agent workflow, retrieval-backed answer, tool-assisted workflow and resumable multi-step run.
- [x] Define the trust model for prompts, retrieved documents, tool results, secrets, tenant identity and execution state.
- [x] Set explicit scope for supported ingestion types and vector-store adapters.

**Acceptance:** each use case has a data-flow diagram, threat boundary and test fixture.

**Evidence (2026-12-07):** audit di `docs/internal/planning/TASK_16_AUDIT_T16.0.md` — inventaris per kontrak existing (jaminan saat ini vs gap TASK_16), contract freeze (antarmuka yang boleh dipakai vs internal yang dilarang), use case UC-1..UC-4 masing-masing dengan alur data, trust boundary TB, dan fixture deterministik bernama (`single_agent`, `rag_grounded`, `tool_scoped`, `resumable_run`), trust model global (aktor, aset, tujuh aturan trust, tabel ancaman→mitigasi pemilik subtask), scope ingestion (plain text/Markdown terbatas) dan vector (exact Pure Go; aproksimasi/eksternal di luar scope), pemetaan risiko dependensi TASK_15 parsial, serta keputusan per subtask yang harus diambil sebelum pengodean. Tidak ada perubahan kode pada item ini; P20-001 tetap belum dicentang.

### T16.1 — Typed workflow graph and execution engine

- [x] Define immutable workflow definitions with typed inputs/outputs and versioned node descriptors.
- [x] Implement deterministic DAG validation, dependency ordering, branching, bounded loops and cycle detection.
- [x] Define node types for model inference, retrieval, tool invocation, transform, condition, validation and response assembly.
- [x] Add execution context, run IDs, step IDs, trace events, cancellation and structured errors.
- [x] Enforce per-run budgets for total steps, model calls, tokens, elapsed time, concurrent tasks and output bytes.
- [x] Keep a local in-process fast path; a basic workflow must not require a server or network.

**Acceptance:** a workflow is deterministic under a fixed model/tool result set and cannot exceed configured step or resource budgets.

**Evidence (2026-12-07, Windows AMD64):** paket baru `src/workflow` (`workflow.go` tipe definisi/node/budget/run/trace + adapter `TransformFunc`/`ConditionFunc`/`ResponseHandler`; `validate.go` validasi deterministik, kompatibilitas tipe antar-edge, deteksi siklus, `TopologicalOrder` leksikografis; `engine.go` eksekusi sekuensial/paralel per level dengan semafor konkurensi, branching `When`, `Repeat` terbatas per node, reservasi atomik step/model-call, accounting token dari `ModelResult` dan output bytes, trace events berurutan, `RunError` terstruktur). Loop dibatasi sebagai iterasi `Repeat` per node (bukan back-edge graf); reservasi step/model-call dilakukan atomik sebelum handler berjalan. Tes di `src/workflow/workflow_test.go` lulus, termasuk `-count=3` dan race (`CC=gcc go test -race ./src/workflow -count=1`): validasi (duplikat, siklus, tipe, When, Repeat), urutan topologis persis `[a b c d z]`, branching dua arah, budget steps/model-calls/tokens/output-bytes/elapsed, konkurensi paralel ≤ batas dengan hasil deterministik, error handler terstruktur, dan ctx batal sebelum run. Cross-build `CGO_ENABLED=0 GOOS=linux GOARCH=amd64/arm64 go build ./src/workflow/...` lulus. Binding nyata ke model inference/retrieval/tool (adapter node) adalah milik T16.3/T16.5; checkpoint/resume adalah T16.2.

### T16.2 — Agent state, memory and resumability

- [x] Define run state separately from prompt history, retrieved context and long-term application memory.
- [x] Add typed state transitions and checkpoint schema/versioning.
- [x] Support pause, resume, cancellation and terminal states without duplicating completed side effects.
- [x] Require idempotency keys for retryable side-effecting tool operations.
- [x] Define retention, redaction and deletion rules for conversations, tool arguments and execution traces.
- [x] Enforce per-tenant state isolation when an application supplies tenant identity.

**Acceptance:** interrupted workflows resume from a validated checkpoint without silently repeating a committed side effect.

**Evidence (2026-12-07, Windows AMD64):** `src/workflow/state.go` (`RunState` terpisah dari prompt history/trace/retrieved context/long-term memory aplikasi: state tidak pernah menyimpan workflow input, trace hanya berisi ID/fase; tabel transisi status bertipe `Transition` yang menolak keluar dari status terminal; `EffectRegistry.Do/Has/Commit/Restore` untuk idempotency key) dan `src/workflow/checkpoint.go` (amplop checkpoint skema v1 dengan digest SHA-256 atas state mentah, `UnmarshalCheckpoint` menolak versi tak dikenal dan digest tidak cocok; `MemoryCheckpointStore` dengan kunci tenant+run, retensi histori terbatas, `Delete`, dan salinan defensif). Engine (`engine.go`/`execute.go`) memperoleh `Start`/`Resume`: pause kooperatif di batas node lewat `PauseAfterSteps`, resume melewati node yang sudah tercatat selesai tanpa menjalankan handlernya, counter budget kumulatif dari state, efek tool (`Node.IdempotencyKey`, wajib kind tool) dicatat per iterasi dan iterasi yang key-nya sudah commit dilewati, isolasi tenant ditegakkan saat `Load`/`Resume`/penyimpanan (tenant salah = tidak ditemukan/ditolak), checkpoint terhapus saat run selesai, dan `RunState.Redacted()` membersihkan output/effect key untuk pembagian aman (tidak dapat di-resume). Dibuktikan `src/workflow/workflow_resume_test.go`: pause->resume dengan engine baru tidak mengulang node selesai (termasuk tool), tamper checkpoint dan versi masa depan ditolak, tenant salah ditolak sebelum eksekusi, transisi terminal ditolak, `EffectRegistry.Do` commit tepat sekali, dan budget resume bersifat kumulatif; `go test ./src/workflow -count=1`, race dengan `CC=gcc`, vet, dan cross-build Linux lulus. Scope jaminan resume adalah batas checkpoint antar-node; crash di tengah handler setelah side effect eksternal namun sebelum node selesai berada di luar jaminan ini dan bergantung pada registry efek eksternal yang dipulihkan aplikasi. Bersama budget/cancellation T16.1, item ini memenuhi P20-002.

### T16.3 — Tool registry and policy enforcement

- [x] Define a tool contract with name/version, typed input/output schema, required capabilities, timeout, concurrency limit and idempotency classification.
- [x] Implement registry validation and per-run tool allowlists.
- [x] Add policy checks before invocation and after output; enforce tenant, resource and secret scopes.
- [x] Add per-tool rate limits, retries only for declared retry-safe tools, bounded result size and cancellation.
- [x] Provide safe adapters for Go functions and explicitly approved HTTP integrations.
- [x] Keep executable extensions outside the default trusted boundary; do not claim sandboxing without an actual sandbox.

**Acceptance:** a workflow cannot invoke an unregistered or unauthorized tool, and tool failures cannot bypass run budgets.

**Evidence (2026-12-07, Windows AMD64):** `src/workflow/tool.go`/`tool_invoke.go` (`Tool` dengan nama, versi semver ketat via `extension.ParseVersion`, tipe input/output, capability dan secret scope wajib, timeout, batas konkurensi/hasil, klasifikasi idempotency `none/retry_safe/keyed`, `RetryPolicy` yang ditolak registrasi bila tanpa klasifikasi retry-safe/keyed; `ToolRegistry` dengan validasi, penolakan duplikat nama+versi, lookup versi tertinggi; `ToolPolicy` allowlist per-run dengan default deny — tanpa allowlist tidak ada tool yang boleh jalan), `tool_http.go` (adapter HTTP: hanya https, hanya host allowlist termasuk setiap redirect, badan respons terbatas, cloning client agar kebijakan redirect tidak memutasi client pemanggil), dan adapter engine `ToolHandler`. `Invoke` menegakkan: registrasi, allowlist, subset capability, subset secret scope, tenant wajib untuk tool tenant-scoped, validator input sebelum handler, rate limit per-tool (jendela waktu), semafor konkurensi per-tool yang menghormati ctx, timeout per percobaan, retry hanya pada retry-safe/keyed dengan backoff yang menghormati ctx, validator output + batas ukuran hasil sesudah handler, dan cache hasil keyed per tenant+tool+versi+key (handler tidak jalan ulang untuk key yang sama). Handler berjalan in-process dengan privilese pemanggil — registry dinyatakan sebagai gerbang policy, bukan sandbox, di kode dan docs. Dibuktikan `src/workflow/tool_test.go`: penolakan registrasi invalid/duplikat/retry-tanpa-idempotency, semua jalur penolakan policy sebelum handler jalan (penghitung panggilan tetap), rate limit, batas hasil, retry retry-safe sukses pada percobaan ketiga, cache keyed sekali jalan per kunci, slot konkurensi + timeout ctx, integrasi engine (tool terotorisasi jalan, tanpa allowlist ditolak), dan adapter HTTP TLS allowlist vs host/skema/batas respons ditolak. `go test ./src/workflow -count=1`, race `CC=gcc`, vet, dan cross-build Linux lulus. Retry internal tool tidak menghabiskan step budget engine tambahan per percobaan (node dihitung sekali), tetapi dibatasi `RetryPolicy`, timeout, rate limit, dan elapsed run — dicatat sebagai batasan di docs usage. Item ini memenuhi P20-003.

### T16.4 — RAG ingestion and document lifecycle

- [x] Define source, document, revision, chunk and provenance contracts with stable IDs and content digests.
- [x] Start with bounded plain-text and Markdown ingestion; add other document formats only with separate parsers and security limits.
- [x] Implement deterministic chunking with overlap, metadata retention and traceable source spans.
- [x] Add deduplication, revision handling, deletion and re-index workflows.
- [x] Enforce file-size, encoding, page/record, chunk-count and content-length limits before embedding.

**Acceptance:** every retrieved chunk can be traced to a specific source revision and source span.

**Evidence (2026-12-07, Windows AMD64):** `src/rag/document.go` (`Source`/`Document`/`Revision`/`Chunk`/`Provenance` dengan ID tervalidasi, digest SHA-256 konten dan chunk, ID revisi deterministik document@digest-prefix, span byte yang memenuhi invarian chunk.Text == source[Start:End]; `Ingest` hanya menerima plain text/Markdown UTF-8 valid dengan limit sumber/chunk/jumlah yang ditegakkan sebelum chunk dihasilkan — format lain ditolak `ErrUnsupportedOperation`), `src/rag/chunk.go` (chunking deterministik berbasis rune: jendela byte, preferensi batas whitespace ≥ separuh jendela, overlap terbatas byte dengan kemajuan terjamin, penggabungan chunk terakhir terlalu kecil hanya bila hasil gabung tetap dalam batas), dan `src/rag/store.go` (`DocumentStore` in-memory: source harus terdaftar, ingest kedua atas konten identik ter-dedup ke revisi yang sama, revisi lama tetap terbaca, penunjuk revisi terkini, `DeleteRevision` memulihkan penunjuk terkini ke revisi tersisa terbaru, `DeleteDocument`, isolasi tenant pada semua bacaan, serta `ReindexRevision`/`ReindexDocument` ke `VectorStore` lewat `IndexTexts` — penghapusan vektor eksternal tetap tugas pemanggil dan dinyatakan demikian). Dibuktikan `src/rag/ingest_test.go`: determinisme span/digest/ID pada ingest ulang, semua jalur limit (ukuran, UTF-8, media type, jumlah chunk), lifecycle dedup→revisi-baru→delete dengan isolasi tenant, dan re-index yang membuat chunk dapat dicari lewat `Retriever` dengan provenance revision_id pada hit. `go test ./src/rag -count=1`, race `CC=gcc`, vet, dan cross-build Linux lulus. Item ini memenuhi P20-004; P20-006 tetap menunggu perakitan jawaban T16.6.

### T16.5 — Embedding, vector storage and retrieval

- [x] Define an embedding interface with model/version/dimension metadata and context cancellation.
- [x] Use TASK_14 models for local embeddings where a supported embedding architecture exists; permit optional remote-provider adapters without making them core dependencies.
- [x] Define a vector-store contract for insert, update, delete, metadata filter, exact search and deterministic result ordering.
- [x] Implement an exact Pure Go cosine/dot-product reference index with dimension, zero-vector and non-finite-value validation.
- [x] Add optional approximate-index or external-store adapters only behind capability contracts.
- [x] Implement top-k retrieval, metadata filtering, optional reranking and explicit retrieval budgets.

**Acceptance:** the same corpus/query produces deterministic exact-index results and embedding incompatibilities fail before search.

**Evidence (2026-12-07, Windows AMD64):** paket baru `src/rag` (`embedding.go`: `Embedder` interface dengan `EmbeddingMetadata{Model, Version, Dimension, Metric}`, validasi metadata serta dimensi dan nilai finite pada setiap vektor, `FuncEmbedder` sebagai titik adapter model lokal/remote aplikasi, dan `HashEmbedder` referensi deterministik khusus test/fixture — bukan embedding semantik; `vector.go`: kontrak `VectorStore` + `ExactIndex` Pure Go cosine/dot dengan validasi dimensi-finite-nol-per-metrik pada upsert/query, filter metadata equality, urutan deterministik skor-menurun lalu ID-menaik, `Delete` dengan `ErrVectorNotFound`; `retrieval.go`: `IndexTexts` batch dengan penolakan ID duplikat sebelum embedding, dan `Retriever` yang memeriksa kompatibilitas dimensi/metrik embedder↔store **sebelum** memanggil embedder/search, menegakkan budget retrieval, dan mendukung reranker opsional). Subset arsitektur GGUF loader saat ini hanya decoder-only, sehingga binding embedding lokal TASK_14 belum dikapalkan — titik adapter (`FuncEmbedder`/`Embedder` kustom) adalah jalurnya dan dicatat sebagai batasan, bukan klaim. Tidak ada adapter aproksimasi/eksternal yang dikapalkan; batas kontraknya (`VectorStore` + introspeksi `Dimension()`/`Metric()`) adalah gerbang kapabilitasnya. Dibuktikan `src/rag/rag_test.go` dan `ExampleExactIndex_Search`: ordering deterministik identik untuk corpus/query sama termasuk tie-break ID, semua jalur validasi, filter/update/delete, scan budget, determinisme hash, pipeline IndexTexts→Retrieve dengan filter tenant, rerank, dan inkompatibilitas gagal sebelum embedder/search jalan. `go test ./src/rag -count=1` lulus, race `CC=gcc` lulus, `-count=3` stabil, vet bersih, cross-build Linux lulus. Item ini memenuhi P20-005; P20-006 belum dicentang karena preservasi source-span menanti kontrak chunk T16.4.

### T16.6 — Grounded answer assembly and evaluation

- [x] Preserve chunk IDs, source revisions and character/page spans through prompt assembly.
- [x] Emit structured citations/provenance alongside generated text; never fabricate a source citation when retrieval returned none.
- [x] Add prompt-injection resistance tests using malicious instructions embedded in retrieved documents and tool output.
- [x] Add retrieval quality fixtures for recall@k, precision@k, ranking and duplicate suppression.
- [x] Add answer-grounding checks that distinguish supported statements, unsupported statements and abstentions.
- [x] Keep model output untrusted until application validation succeeds.

**Acceptance:** a RAG response can be audited back to retrieved source spans, and evaluation detects missing or irrelevant evidence.

**Evidence (2026-12-07, Windows AMD64):** `src/rag/chain.go` menambahkan komposisi ala LangChain dengan modifikasi sistem ini: `Runnable`/`Pipe`/`Parallel` (fan-out konkuren terbatas, error deterministik), `PromptTemplate` substitusi ketat tanpa evaluasi ekspresi, parser output teks/JSON dengan kunci wajib, `ConversationMemory` berbatas pesan+byte yang terpisah dari run-state workflow, dan `RAGChain` (retrieve → assembly konteks berlabel data tak tepercaya → model → parse) yang mengembalikan sitasi terstruktur (chunk/document/revision/source + span byte + skor) dan **abstain tanpa memanggil model** bila retrieval kosong. `Chunk.TextRecord()` kini juga membawa `start_byte`/`end_byte` sehingga sitasi tertelusur balik ke span sumber. `src/rag/loaders.go` menambahkan loader direktori terbatas yang deterministik (urut path, tolak symlink, batas file/byte/total) dan ekspor `SplitText`. Dibuktikan `src/rag/chain_test.go` dan `loaders_test.go`: template, memory window, Pipe/Parallel, chain grounded dengan instruksi injection terkurung di seksi konteks berlabel (bukan instruksi sistem), abstention tanpa panggilan model, dan parser JSON yang gagal membuat Run gagal tanpa mengubah memory. Pelengkapan berikutnya: fixture injection via output tool workflow (`TestToolOutputInjectionLabeledAsData`: output tool jahat dibungkus `UntrustedContextBlock` di belakang instruksi sistem, dengan helper yang sama yang kini dipakai `formatContextChunk`), metrik kualitas retrieval (`RecallAtK`/`PrecisionAtK`/`ReciprocalRank`/`DedupHits` di `src/rag/quality.go`) dengan fixture end-to-end deterministik `TestRetrievalQualityFixture` (recall@1=precision@1=MRR=1 untuk query verbatim), pemeriksaan grounding `CheckGrounding` (supported/unsupported/abstained berdasarkan keberadaan klaim dan sitasi — linkage level-jawaban, bukan entailment per klaim yang dinyatakan eksplisit di kode), dan hook validasi aplikasi `RAGChain.ValidateAnswer` yang berjalan setelah parser dan sebelum jawaban dikembalikan/dicatat ke memory (kegagalan validasi menggagalkan Run tanpa mengubah memory). Semua dibuktikan di `src/rag/chain_test.go` dan `src/rag/quality_test.go`; `go test ./src/rag -count=1`, race `CC=gcc`, vet, dan cross-build Linux lulus. Item ini memenuhi P20-007 bersama bukti parsial di atas.

### T16.7 — APIs, examples and observability

- [x] Expose library APIs for workflow definition, validation, run, stream, inspect, pause, resume and cancel.
- [x] Provide runnable Go examples for a tool workflow and a document-grounded RAG workflow.
- [x] Emit safe structured events for node start/finish, model call, retrieval, tool call, budget rejection and terminal state.
- [x] Redact prompts, documents, tool arguments, tokens and secrets from default logs.
- [x] Document local-only use, optional adapters and multi-tenant application responsibilities.

**Acceptance:** fresh Go applications can run the examples without Python services or a mandatory hosted orchestration platform.

**Evidence (2026-12-07, Windows AMD64):** `src/workflow/stream.go` menambahkan `Engine.Stream` (run di background, event diteruskan lewat channel ter-buffer terbatas dengan clamp 64–1024 dan `RunStream.Cancel` yang membatalkan context run; `OnEvent` pemanggil tetap dipanggil), `Definition.Inspect` (urutan topologis + sink + jumlah per kind, setelah validasi), `Run.Inspect` (counter + agregat event per kategori/fase/kind tanpa `Result`), dan `TraceEvent.SafeLogLine` (hanya field struktural dengan `%q`). Engine kini meng-emit event berkategori `node`/`budget`/`terminal`: penolakan budget pra-handler (steps/model-call) dan pasca-handler (tokens/output-bytes) sebagai `budget_exceeded`, event `terminal` untuk completed/failed/cancelled, dan event `paused` di akhir segmen pause (tanpa terminal); field `Kind` membedakan model/retrieval/tool/transform. `TraceEvent` mendapat tag JSON eksplisit. Redaksi dibuktikan `TestTraceEventsRedactPayloads` (prompt, argumen tool, dan output model sebagai rahasia tidak muncul di JSON trace, JSON inspection, maupun safe log line; `Result` tetap tersedia bagi pemanggil) dan `TestChainEventSafeDescriptionRedactsErrorText` untuk `rag.ChainEvent.SafeDescription`. Contoh runnable baru di `cmd/examples`: `workflow` (tool terdaftar lewat registry+policy allowlist yang dijalankan sebagai node, event di-stream, output persis diuji `TestWorkflowExampleOutput`) dan `rag` (ingest terbatas → chunk berspan → index exact → `RAGChain` dengan sitasi dan status grounding; embedder leksikal contoh dipasok lewat `FuncEmbedder` yang sama dengan titik adapter model produksi, dinyatakan eksplisit bukan klaim semantik; test memastikan teks dokumen penuh tidak tercetak). Dokumentasi usage `workflow`/`rag`/`cmd-examples` keempat bahasa kini menyatakan penggunaan lokal murni (tanpa jaringan/hosted service), adapter opsional, dan tanggung jawab aplikasi multi-tenant (autentikasi, penyediaan rahasia, persistensi; engine hanya menegakkan tenant yang dipasok pemanggil). Stream adalah channel antar-goroutine in-process yang wajib dikuras pemanggil atau dibatalkan lewat `Cancel`, dan handler tetap wajib menghormati ctx — bukan transport jaringan. Dibuktikan `src/workflow/stream_test.go` (termasuk cancel stream yang membuka blokade, inspeksi, event budget/paused/terminal) serta `go test ./src/workflow ./src/rag ./cmd/examples -count=1`, race `CC=gcc`, vet, cross-build `CGO_ENABLED=0 GOOS=linux GOARCH=arm64`, dan validator docs lulus. Item ini memenuhi P20-008; bersama preservasi span T16.6 juga memenuhi P20-006 yang tertunda.

## 4. Dependencies and downstream mapping

P20 maps to TASK_16. It consumes TASK_14 model runtime and TASK_15 storage/memory contracts, and it provides workflow/RAG APIs to TASK_17. TASK_16 is not a distributed gateway; the local workflow engine must remain useful on one machine.

## 5. Definition of Done

- [x] Typed, bounded and resumable agent workflows work locally.
- [x] Tools are registered, permission-scoped, timeout-bounded and auditable.
- [x] The RAG pipeline supports versioned sources, chunking, embeddings, exact retrieval and provenance.
- [x] Tenant/source authorization is applied before content is exposed to model context.
- [x] Prompt-injection, malformed-input, resource-limit and cancellation tests pass.
- [x] Examples and evaluation fixtures are reproducible.

**Guardrail:** an agent is a bounded workflow over explicit model and tool capabilities, not an autonomous loop with unrestricted authority.
