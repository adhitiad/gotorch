# Paket `rag`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/rag`

## Ringkasan

`rag` menyediakan sisi retrieval RAG: kontrak embedding dengan metadata
model/versi/dimensi/metrik, vector index exact Pure Go (cosine/dot) dengan
filter metadata dan urutan hasil deterministik, serta `Retriever` yang
meng-embed query, memeriksa kompatibilitas sebelum search, dan menegakkan
budget retrieval eksplisit, dengan reranking opsional.

## Pemakaian

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/rag"
)

func main() {
	idx, err := rag.NewExactIndex(2, rag.MetricCosine)
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	_ = idx.Upsert(ctx, rag.VectorRecord{ID: "a", Vector: []float32{1, 0}})
	_ = idx.Upsert(ctx, rag.VectorRecord{ID: "b", Vector: []float32{0, 1}})
	hits, err := idx.Search(ctx, []float32{1, 0}, rag.SearchOptions{TopK: 1})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%s %.2f\n", hits[0].ID, hits[0].Score) // a 1.00
}
```

Untuk pipeline penuh, implementasikan `rag.Embedder` (atau pakai
`rag.FuncEmbedder`), indeks teks dengan `rag.IndexTexts`, dan query dengan
`rag.Retriever`.

## Kontrak

- `EmbeddingMetadata` (model, versi, dimensi, metrik) divalidasi;
  ketidakcocokan dimensi/metrik terhadap store gagal **sebelum** search.
- `ExactIndex` menolak vektor dimensi salah, non-finite, dan (untuk cosine)
  nol pada upsert maupun query. Metrik dot mengizinkan vektor nol.
- Hasil deterministik: skor menurun, lalu ID record menaik sebagai
  tie-break. `TopK` default 10 bila nol.
- Budget retrieval eksplisit: `MaxTopK` menolak permintaan yang lebih besar
  dan `MaxScanned` menolak himpunan kandidat yang melebihi budget scan
  alih-alih mengembalikan hasil parsial diam-diam.
- `HashEmbedder` hanya embedder referensi deterministik untuk test/fixture;
  bukan model embedding semantik.
- Ingestion (`Ingest`/`DocumentStore`) hanya menerima plain text dan
  Markdown UTF-8 terbatas, menegakkan batas sumber/chunk/jumlah sebelum
  embedding apa pun, dan menghasilkan chunk deterministik yang span dan
  digestnya tertelusur ke revisi sumber tertentu. Re-ingesti konten yang
  identik didedup ke revisi yang sama; penghapusan menghapus revisi dan
  chunk (penghapusan vektor eksternal tetap tugas pemanggil).

- Komposisi: pipeline `Runnable` (`Pipe`/`Parallel`) dan `RAGChain` (retrieve → prompt konteks berlabel → model → parse) dengan sitasi terstruktur, abstensi tanpa bukti, memori percakapan terbatas, dan parser output teks/JSON. Teks hasil retrieval dirakit sebagai data tak tepercaya berlabel, tidak pernah sebagai instruksi.

- Helper kualitas dan grounding: `RecallAtK`/`PrecisionAtK`/`ReciprocalRank`/`DedupHits` untuk fixture retrieval, `CheckGrounding` (supported/unsupported/abstained berdasarkan keberadaan bukti, bukan entailment per klaim), dan validasi aplikasi `RAGChain.ValidateAnswer` yang harus lolos sebelum jawaban dikembalikan atau diingat.

- Contoh runnable ter-grounded dokumen: `go run ./cmd/examples rag` meng-ingest dokumen terbatas, mengindeks chunk-nya, dan menjawab lewat `RAGChain` dengan sitasi terstruktur dan status grounding — sepenuhnya lokal, dengan embedder leksikal contoh yang dipasok lewat titik adapter `Embedder` yang sama yang dipakai embedder model produksi. `ChainEvent.SafeDescription` adalah bentuk event chain yang aman untuk log (hanya tahap, jumlah hit, dan keberadaan error). Event/inspection sisi engine `workflow` juga bebas payload.
- Tanggung jawab multi-tenant: ID tenant dan filter metadata dipasok aplikasi (filter `Retriever` / pemeriksaan tenant `DocumentStore`); library menegakkan scope atas data yang diberikan, tetapi tidak mengautentikasi pengguna atau menyediakan kredensial.

## Batasan

- Hanya ingestion plain text dan Markdown yang dikapalkan; format lain
  memerlukan parser dan batas keamanannya sendiri terlebih dahulu.
  `DocumentStore` adalah penyimpanan referensi in-memory — persistensi
  adalah adapter aplikasi.
- Binding encoder TASK_14 yang didukung belum dikapalkan. Embedder model
  lokal dan provider remote masuk lewat `FuncEmbedder` atau `Embedder`
  kustom milik aplikasi.
- Index aproksimasi atau vector database eksternal belum dikapalkan;
  adapter masa depan mengimplementasikan kontrak `VectorStore` yang sama
  di belakang pemeriksaan kapabilitas.
- Kualitas retrieval sepenuhnya bergantung pada embedder yang dipasok.

## Lihat juga

- [Paket `workflow`](workflow.md)
- [Paket `inference`](inference.md)
- [Paket `data`](data.md)
