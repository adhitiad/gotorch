# TASK_49 T49.9 — Attention and KV-Cache Efficiency (Audit & Plan)

> **Status:** In Progress — audit read-only selesai; optimasi belum dimulai. T49.9 tidak menunggu gate T48.5, tetapi perubahan layout cache tetap tunduk pada aturan profil-sebelum-optimasi (TASK_49 §3 butir 2) dan parity-sebelum-speed (butir T49.9 terakhir).
> **Prioritas:** P0
> **Tanggal:** 2026-12-17
> **Aturan keras:** block allocator **bukan** paged attention. Jangan klaim paged-attention dari `PagedKVBlockTable`/`KVBlockAllocator` saja.

## 1. State saat ini: tiga lapisan KV yang hidup bersamaan

| Lapisan | File kunci | Peran | Status |
|---|---|---|---|
| `transformer.KVState` | `kv_state.go`, `model_kv.go` (`ForwardWithKV`), `attention_kv.go` (`ForwardWithKV`/`forwardCore`) | State inkremental model: per-layer `[batch, kvHeads, seq, headDim]`, transaksional (hanya berubah bila forward penuh berhasil), satu stream per state | Implemented (T30.1) |
| `generation.KVCache` | `kv_cache*.go`, `cache_policy.go` (`CachePolicy`: Capacity, reject/evict-oldest, `Budget`), `prefix_cache*.go` | Cache generasi di atas ForwardFn: kapasitas/budget/eviction + `PositionOffset` untuk evict-oldest | Implemented |
| GGUF incremental + block mode | `src/inference/gguf_kv.go` (`forwardWithKVState`, `stateFromGenerationCache`, `mirrorKVStateToCache`), `gguf_kv_transpose.go`, `generation/kv_block_allocator.go`, `kv_paged_block_table.go` | Loader GGUF: KVState ↔ generation cache; mode blok menyimpan KV tercermin di blok lease-backed (`MaxBlocks` terbatas) | Implemented (T30.2), **tanpa paged kernel** |

Reuse wajib T49.9: ketiga lapisan ini. Tidak ada cache/layout baru di sampingnya.

## 2. Biaya decode saat ini (bukti dari kode)

`forwardCore` (`attention_kv.go:105-115, 143-153`) pada **setiap** langkah decode:

1. `concatCachedKV` → `nn.Concat(ctx, [cached, fresh], 2)` untuk Key **dan** Value, per layer.
2. `ownedValueCopy(keyAll/valueAll)` → salinan owned kedua dari hasil concat.
3. Attention membaca tensor contiguous gabungan penuh `[batch, kvHeads, totalSeq, headDim]`.

Akibat terukur dari bentuk algoritmanya (bukan spekulasi):

| Besaran | Per langkah decode (token ke-s) | Total untuk n token |
|---|---|---|
| Byte tercopy di Concat K+V per layer | O(s · kvHeads · headDim) | O(n² · layers · kvHeads · headDim) |
| Byte tercopy di ownedValueCopy | O(s) lagi per layer | O(n²) kedua |
| Alokasi tensor cache baru | 2 tensor/layer/langkah | 2·layers·n tensor |

Inilah bottleneck struktural decode inkremental yang harus dibuktikan dengan profil (butir 1) sebelum diubah: prefill adalah satu `Forward` penuh, sedangkan decode membayar copying yang tumbuh linear per token. Benchmark yang sudah ada untuk membuktikannya: `BenchmarkDecoderOnlyPrefill`, `BenchmarkDecoderOnlyDecodeFullRecompute` (`model_bench_test.go`), `BenchmarkKVCacheAppendStep/AppendByLength` (`kv_cache_bench*_test.go`), `BenchmarkGGUFForwardWarm`, `BenchmarkChunkedPrefillGGUF`. **Belum ada** benchmark yang memisahkan: proyeksi vs concat vs attention vs copy, pada seq-length bertingkat — itulah pekerjaan pertama T49.9.

### 2.0 Baseline terukur (2026-12-18, host Windows AMD64 Ryzen 5 5600G, Go 1.27.4, count=3)

| Workload | median ns/op | B/op | allocs/op |
|---|---:|---:|---:|
| `BenchmarkDecoderOnlyPrefill/Seq16` | ~88.318.150 | 207.418.888 | 21.049 |
| `BenchmarkDecoderOnlyPrefill/Seq64` | ~188.392.900 | 329.711.400 | 21.357 |
| `BenchmarkDecoderOnlyPrefill/Seq256` | ~706.332.300 | 851.936.856 | 21.348 |
| `BenchmarkDecoderOnlyDecodeFullRecompute` (seq128) | ~338.349.400 | 497.891.288 | 21.481 |

Angka ini menegaskan biaya tumbuh linear terhadap seq dan alokasi per langkah sangat besar.

### 2.0a Profil komponen pprof (2026-12-18)

`go tool pprof -top` pada profil CPU asli:

| Benchmark | Temuan utama |
|---|---|
| Prefill `BenchmarkDecoderOnlyPrefill/Seq64` (5x) | 81,9% `nn.matMulData.func1` (matmul), 4,3% `transpose2D`, 1,7% `attentionProbabilities`; kumulatif `Linear.Forward` 8,9% dan `nn.Attention` 2,2%. Prefill didominasi proyeksi/matmul, bukan attention. |
| Decode `BenchmarkKVCacheAppendStep` (300 ms) | 709,8 µs/op; profil didominasi runtime/GC: `bgsweep` 54,9% kumulatif, lock/unlock ~19–33%, `preemptM` 6,2%, sedangkan `encodeElements`/`decodeElements` tensor hanya ~4–6%. Ini bukti langsung bahwa append/update cache membuang waktu pada allocation churn (mendukung hipotesis A2: Concat + owned copy), bukan pada aritmetika. |
| Langkah decode penuh `BenchmarkGGUFForwardWarm` (818 iterasi) | ~408 µs/op, 201 KB/op, 5.462 allocs/op; pprof: `forwardCore` 44,9% kumulatif, `writeLogicalBytesLocked` 22,4%, `NewTensorWithAllocator` 14,3%, `Metadata.Validate`+`RequiredBytes` ~18%, runtime lock/GC signifikan. Decode didominasi alokasi/penulisan tensor dan attention, bukan satu kernel aritmetika. |
| Profil alokasi decode yang sama (`-memprofile`, alloc_space 262,61 MB) | Pengalokasi terbesar: `shape.Shape.Dims` **25,9% (68 MB)** (salinan defensif per panggilan di loop panas), `storage.HeapAllocator.Allocate` 13,3%, `tensor.NewTensorWithAllocator` kumulatif 39,2%, `Metadata.hasOverlappingElements` 12,6%, `readLogicalBytesLocked` 10,1%, tape/register operasi ~10%. Ini bukti lifecycle-safe bahwa churn terbesar berasal dari salinan metadata dan alokasi tensor, bukan hanya concat KV. |

Kesimpulan A1 sejauh terukur: prefill = matmul-bound; decode cache-update = allocation/GC-bound. Langkah berikutnya (di luar sesi ini) adalah profil satu langkah decode penuh (concat+attention+copy) dan perubahan layout preallocated dengan parity gate sebelum/sesudah.

### 2.0b Cakupan perilaku KV (2026-12-18)

Tes baru di `src/transformer/kv_state_coverage_test.go`, semuanya membandingkan jalur KV dengan full forward (toleransi 1e-5):

| Perilaku | Status |
|---|---|
| Causal mask | Tercakup tes lama (`TestDecoderOnlyModelForwardDeterministicAndCausal`, `TestDecoderBlockContractAndCausality`, `TestMultiHeadAttentionMasksNumerically`) |
| Grouped-query attention | Config tes default adalah GQA (QueryHeads=2, KeyValueHeads=1); parity prefill+decode lulus |
| Multi-head attention | `TestKVMHAHeadsParity` (KeyValueHeads == QueryHeads) lulus |
| Panjang sekuens variabel | `TestKVVariableSequenceLengthsParity` (total 1..6, split 1/half/full) lulus |
| Pertumbuhan cache | `TestKVCacheGrowthParity` (12 langkah token-per-token; `state.Len()` naik tepat 1) lulus |
| Sesi konkuren | `TestKVConcurrentSessionsParity` (3 stream, state terpisah) lulus tanpa race detector; **`-race` tidak dapat dijalankan di host Windows ini** (linker zig tidak menemukan `libsynchronization`) tetapi dijalankan runner Linux CI: `verify-release.ps1` menjalankan `go test -race ./...` pada non-Windows (log Windows CI menyatakan "Race test dilewati pada target non-Linux; runner Linux menjalankannya") dan job Linux hijau pada `52757b1` (run 50080726560) |
| Cancellation | **Tidak berlaku**: `ForwardWithKV` hanya menerima `*nn.Context`, tidak ada hook `context.Context`; state transaksional pada error sudah diuji (`TestKV...` error path) |

Paged-attention kernel tetap **tidak ada**: block allocator/block table hanya metadata/penyimpanan (lihat §2.1). Tidak ada klaim paged-attention dari storage.

### 2.1 Block mode GGUF tidak mengubah biaya ini

Mode blok (T30.2) menyimpan KV tercermin di blok `KVBlockAllocator`, tetapi `mirrorKVStateToCache` tetap mentranspos delta dan jalur attention tetap **mematerialisasi K/V contiguous** untuk `nn.Attention`. Komentar allocator sendiri: *"kernel attention paged per blok belum…"* (`kv_block_allocator.go:36`). `PagedKVBlockTable` (`kv_paged_block_table.go:9`) menyatakan eksplisit: *"metadata paged-block (bukan layout tensor kernel penuh)"* — map logis→fisik + refcount + fork-for-write, tanpa kernel yang membaca per blok.

## 3. Cakupan perilaku yang sudah benar (jangan diregresi)

| Perilaku | Bukti |
|---|---|
| Causal mask dengan offset | `attentionMask(..., startPos)` mengizinkan `keyIndex ≤ startPos+queryIndex` (`attention.go:177-190`) |
| GQA/MQA/MHA satu jalur | `KVHeads` (MHA bila =QueryHeads) di `attention.go:15,42,50` |
| RoPE posisi absolut inkremental | `forwardWithOffset(startPos)` untuk Q/K baru saja (`attention_kv.go:93-102`) |
| Self-attention only di jalur KV | Q/K/V harus variabel sama; padding mask ditolak (`forwardCore:33-38`) |
| Transaksional | Error ⇒ `next=nil`, `prev` tidak berubah; validasi bentuk/dtype/length per forward |
| Paritas inkremental vs full-forward | `TestKVForwardPrefillThenDecodeMatchesFullForward`, `...TokenByToken...`, `...ChunkedPrefill...`, `...LearnedPosition...` (`kv_state_test.go`) |
| Foreign-model rejection | `TestKVStateRejectsForeignModel` |
| Budget KV | `CachePolicy.Budget` kategori `MemoryKVCache`; reservasi lepas saat close/reset/evict |
| Eviction eksplisit | Default reject; evict-oldest wajib kapasitas positif + `PositionOffset` |

## 4. Gap analysis (butir 1–5)

| # | Gap | Bukti kurang | Penutup yang dibenarkan |
|---|---|---|---|
| A1 | Profil prefill vs decode **belum terpisah per komponen** | Yang ada: benchmark ujung-ke-ujung. Belum ada split allocation/cache-update/projection/norm/attention per seq-length | Benchmark profil berjenjang (seq 64..4096): waktu + B/op + allocs per komponen; konfirmasi hipotesis Concat+Copy O(n²) di §2 sebelum mengubah layout |
| A2 | Append/update O(s) per langkah (Concat + owned copy) | `concatCachedKV` + `ownedValueCopy` menggandakan copy | Layout cache preallocated/grow-eksplisit **hanya** untuk subset terdeklarasi (§5), dengan parity bit/tolerance vs jalur concat lama; jalur concat lama tetap sebagai reference/fallback |
| A3 | Paged/block attention **belum ada kernelnya** | Allocator + block table hanya metadata/penyimpanan | Kualifikasikan terpisah: (a) block storage (sudah ada, bukti terpisah), (b) kernel yang membaca per blok via `PagedKVBlockTable` (belum ada). Jangan klaim (b) dari (a) |
| A4 | Cache memory bounded tapi akuntansi belum lengkap di semua jalur | Budget ada di `generation.KVCache`; jalur `transformer.KVState` langsung (tanpa generation layer) tidak melewati Budget | Akuntansi per state/layer yang terlihat (bytes tercatat) untuk subset terdeklarasi; budget enforcement hanya di jalur yang memang melewati `CachePolicy.Budget` |
| A5 | Eviction dari lifecycle KV ke residency cache belum ter-wire | KNOWN_LIMITATIONS: pemicu eviction langsung dari lifecycle KV belum terpasang | Pekerjaan kecil terpisah (T49.11 territory); T49.9 hanya mencatat, tidak memperluas scope |
| A6 | Variable seq length + concurrent sessions belum terprofil | Paritas ada; tidak ada bukti latensi/memori saat banyak sesi bersamaan menumbuhkan cache | Uji beban: N sesi × seq bertingkat, ukur memori per sesi + interferensi; state tetap per-stream (tidak aman dipakai bersama — dokumentasikan, jangan ubah kontrak diam-diam) |
| A7 | Cancellation di tengah langkah | `ctx` ada di Forward; perilaku state saat cancel di tengah concat/forward perlu bukti | Tes: cancel saat decode langkah ke-s ⇒ state transaksional tidak berubah (prev utuh), next nil |

## 5. Subset terdeklarasi untuk bounded attention/KV (butir 3)

Implementasi T49.9 hanya untuk kombinasi berikut; di luar ini jalur lama tetapsebagai reference/fallback eksplisit:

| Dimensi | Nilai subset pertama |
|---|---|
| Arsitektur | Decoder-only existing: llama/mistral/qwen2 (descriptor yang sudah divalidasi `transformer`) |
| Attention | Self-attention kausal + GQA (`KVHeads ≤ QueryHeads`), RoPE existing; padding mask tetap ditolak di jalur KV |
| Dtype | float32/float64 sesuai jalur existing per model (tidak menambah dtype baru) |
| Shape | `[batch, kvHeads, seq, headDim]` existing; batch dari jalur yang sudah mendukung KV inkremental |
| Layout cache | Preallocated dengan grow eksplisit **atau** block-backed baca-per-blok — dipilih **satu** berdasarkan profil A1, bukan keduanya sekaligus |

### 5.1 Urutan kerja yang aman

1. **Profil A1 dulu.** Jika Concat+Copy bukan bottleneck dominan pada seq yang diukur, berhenti di dokumentasi — jangan ubah layout.
2. **Parity harness kunci** (§3 baris paritas) dijalankan sebagai gate sebelum dan sesudah perubahan layout; selisih di luar tolerance terdokumentasi = gagal, bukan "lebih cepat".
3. **Ubah satu jalur:** mulai dari `transformer.KVState` (paling bawah, dipakai semua) — bukan dari GGUF block mode.
4. **Paged kernel (A3b) hanya setelah** block-backed layout terbukti dan profil menunjukkan materialisasi contiguous masih dominan.

## 6. Acceptance checklist (tetap terbuka)

- [ ] Prefill dan decode punya record parity/performance **terpisah** — belum (benchmark ujung-ke-ujung saja).
- [ ] Cache memory bounded dan accounted — sebagian (generation path berbudget; KVState langsung belum).
- [ ] Lifecycle cache/session lolos race, cancellation, close/reuse tests — paritas+close ada; race/cancel pada pertumbuhan cache belum dibuktikan (A6/A7).
- [ ] Logits/token parity terhadap referensi terpin **sebelum** speed diklaim — harness ada untuk full-forward synthetic; belum untuk layout baru (memang belum ada layout baru).

---
## 7. Kernel paged-attention terbatas (A3b) — implementasi 2026-12-18

Kernel paged-attention referensi kini ada dan dikualifikasikan terpisah dari storage blok:

- **Kontrak kernel:** `compute.PagedAttention(ctx, cfg, req)` dengan `PagedAttentionConfig{DType, QueryHeads, KVHead, HeadDim, BlockTokens, Causal}` dan `PagedAttentionRequest{Queries, Blocks, BlockTable, SequenceLength, QueryStart}`. Queries `[batch, queryHeads, queryLen, headDim]` contiguous; setiap blok K/V `[batch, tokens<=BlockTokens, KVHead, HeadDim]` contiguous dan merupakan pinjaman (tidak ditutup/ditulis kernel); `BlockTable` memetakan blok logis ke blok fisik (indirection nyata, bukan akses kontinu).
- **Subset terdeklarasi dan batas:** float32/float64; `QueryHeads <= 64`; `KVHead` membagi `QueryHeads` (GQA/MQA) dan `KVHead <= QueryHeads`; `HeadDim <= 1024`; `batch <= 64`; `queryLen <= 4096`; `BlockTokens <= 4096`; total elemen skor `batch*queryLen*queryHeads*seqLen <= 2^28`; total elemen KV yang didekode `batch*seqLen*kvHead*headDim <= 2^24`. Di luar subset ditolak eksplisit (`ErrInvalidShape`/`ErrUnsupportedDType`/`ErrResourceExhausted`), bukan didekati.
- **Semantik:** softmax max-subtracted; mask causal memakai `QueryStart + q`; akumulasi float64 dengan urutan naik (token lalu head dim), pembulatan akhir ke dtype config; normalisasi non-finit atau <= 0 menghasilkan `ErrInvalidState`. Blok ekor boleh parsial tetapi harus menutupi seluruh posisi logis terpakai.
- **Kualifikasi kernel (terpisah dari storage):** `TestPagedAttentionMatchesContiguousReference` membandingkan terhadap referensi kontigu naive untuk decode GQA f32 (blok ekor parsial), prefill GQA f64, MHA non-causal f32 batch 2, MQA f64 batch 2, dan decode tepat di batas blok, dengan urutan blok fisik diacak. `TestPagedAttentionRejectsInvalidRequests` menolak block table pendek, id di luar rentang/negatif, sequence nol, query start negatif, query causal melewati sequence, queries nil, KV head tidak membagi query head, dtype tak didukung, dan block tokens nol. `TestPagedAttentionCancellation` membuktikan context batal dihormati.
- **Kualifikasi block/paged KV (terpisah, tidak diklaim dari kernel):** `TestBlockAttentionMatchesMaterializedReference` dan `TestBlockAttentionAfterAppend` menjalankan `generation.KVCache.BlockAttention` langsung atas blok ter-lease dari `KVBlockAllocator` (paritas vs referensi kontigu, lease/isi/panjang cache tidak berubah setelah panggilan), sedangkan `TestBlockKVStorageBoundIsSeparateFromKernel` membuktikan batas fisik `MaxBlocks` ditegakkan allocator secara transaksional **sebelum** kernel mana pun dipanggil. `KVCache.Get` tetap satu-satunya jalur materialisasi kontinu.
- **Belum (integrasi):** kernel belum ter-wire ke `transformer.ForwardWithKV`/`LayerKVState` (jalur decode model masih mematerialisasi K/V kontinu) dan belum ada benchmark paged vs kontinu pada seq panjang. `ForwardWithKV` juga belum menerima `context.Context`. Karena itu A3b dinyatakan selesai pada level kernel+cache, bukan pada level runtime decoder.

### 7.1 Benchmark paged vs kontigu (2026-12-18, Windows AMD64, Ryzen 5 5600G, `-benchtime=100ms -count=1`)

Konfigurasi: float64, 8 query head / 2 KV head / headDim 64, blockTokens 16, causal, batch 1, blok fisik berurutan. `contiguous` adalah attention naive atas K/V yang sudah termaterialisasi penuh dengan matematika identik; selisih = biaya indirection blok.

| Workload | Paged | Kontinu | Rasio | B/op paged | allocs/op paged |
|---|---:|---:|---:|---:|---:|
| decode seq=64 | 112,7 µs | 55,0 µs | 2,05× | 283.709 | 31 |
| decode seq=256 | 537,0 µs | 223,1 µs | 2,41× | 1.073.701 | 99 |
| decode seq=1024 | 2,75 ms | 861,5 µs | 3,20× | 4.233.032 | 343 |
| prefill seq=64 | 3,22 ms | 1,81 ms | 1,78× | 1.573.962 | 31 |
| prefill seq=256 | 38,8 ms | 27,9 ms | 1,39× | 6.296.096 | 99 |

Kesimpulan jujur: kernel referensi paged saat ini **lebih lambat** dari jalur kontigu (2–3,2× pada decode) karena lookup blok per token, pembagian `t/BlockTokens`, dan decode blok ke `[]float64`. Ini baseline kebenaran, bukan klaim performa; optimasi berikutnya (cache blok dense, iterasi blok-luar/token-dalam) harus dibandingkan terhadap angka ini dengan gerbang parity yang sama.

---

*T49.9 status: [x] Audit tiga lapisan KV · [x] Identifikasi biaya Concat+Copy O(n²) dari kode · [x] Gap analysis A1–A7 · [x] Subset terdeklarasi & urutan kerja · [ ] Profil komponen prefill/decode · [ ] Perubahan layout (bila profil membenarkan) · [x] Kernel paged-attention terbatas + kualifikasi terpisah (§7) · [ ] Integrasi kernel ke ForwardWithKV · [ ] Race/cancellation/growth tests · [ ] Acceptance terpenuhi*

