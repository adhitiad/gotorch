# Paket `inference`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/inference`

## Ringkasan

`inference` menyediakan lifecycle session untuk melayani permintaan secara konkuren dengan worker pool terbatas. Tersedia `Session` untuk satu permintaan dan `BatchSession` untuk permintaan yang digabungkan oleh `BatchInferFunc`.

## Pemakaian

```go
package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/inference"
)

func main {
	ctx := context.Background

	session, err := inference.NewSession(2, 4, func(ctx context.Context, input any) (any, error) {
 value, ok := input.(int)
 if !ok {
 return nil, errors.New("input bukan int")
 }
 return value * value, nil
	})
	if err != nil {
 panic(err)
	}
	if err := session.Start(ctx); err != nil {
 panic(err)
	}
	defer session.Close

	results, err := session.Submit(ctx, 7)
	if err != nil {
 panic(err)
	}
	result := <-results
	fmt.Println(result.ID, result.Data, result.Err)
	fmt.Println(session.Status, session.IsRunning, session.Stats)

	if err := session.Stop; err != nil {
 panic(err)
	}

	config := inference.DefaultBatchConfig
	if err := config.Validate; err != nil {
 panic(err)
	}
	batch, err := inference.NewBatchSession(config, func(ctx context.Context, requests []inference.BatchRequest) (inference.BatchResult, error) {
 return inference.BatchResult{}, nil
	})
	if err != nil {
 panic(err)
	}
	defer batch.Close
	fmt.Println(batch.Status)
}
```

## Kontrak

- `NewSession(maxWorkers, maxQueue, infer)` menolak jumlah worker atau kapasitas antrean yang tidak valid.
- `Start(ctx)` harus dipanggil sebelum `Submit`; `Stop` dan `Close` bersifat idempoten.
- `Submit` mengembalikan kanal hasil; pemanggil harus membaca kanal atau membatalkan `ctx`.
- `InferFunc` dijalankan pada worker pool tetap. Error dari fungsi dikirim lewat `Result.Err`, bukan panic.
- `BatchSession` menggabungkan beberapa permintaan menjadi satu panggilan `BatchInferFunc` sesuai `BatchConfig`.

## Batasan

- Session tidak memuat model dan tidak melakukan tokenisasi; keduanya menjadi tanggung jawab `infer`/`batchInfer` yang disuntikkan.
- Kanal hasil tidak di-buffer tanpa batas; kapasitasnya mengikuti `maxQueue`.
- Belum ada prioritasi permintaan, timeout per permintaan, atau metrik latensi bawaan.

## Runtime dan perencanaan serving (eksperimental)

`inference` juga menyediakan primitif runtime untuk serving model terbatas:

- `ModelRuntime` mengelola lifecycle `new -> loading -> validating -> preparing -> warming_up -> ready -> draining -> closed`, batas in-flight/antrean, akuntansi workspace, pembatalan, serta snapshot identitas/kapabilitas.
- `TextGenerator` menjalankan generasi token offline di atas `ForwardFn` yang diinjeksi.
- `LoadTextModelBundle` memuat bundle decoder-only GoTorch/Hugging Face yang dideklarasikan secara end-to-end (manifest/config/generation metadata, bobot safetensors ketat, aset tokenizer) dan mengembalikan `TextGenerator` siap pakai. Path bundle saat ini menjalankan forward penuh atas riwayat token (tanpa reuse KV-cache internal transformer) dan menolak `CacheEvictionOldest`; batas cache/konteks tetap diberlakukan.
- `RequestScheduler` menyediakan penerimaan permintaan FIFO terbatas dengan waktu tunggu maksimum dan pembatalan.
- `ResolveServingPlan` memilih `compute.Backend` dari `BackendPolicy` eksplisit, memvalidasi operasi yang tidak didukung, mencatat alasan fallback, dan mengklasifikasikan diagnostik (`cpu_reference`, `cpu_simd`, `cpu_blas`, `gpu_reference`, `real_device`). `gpu_reference` adalah jalur referensi host-memory dan tidak pernah dilaporkan sebagai akselerasi hardware.
- `ArtifactFingerprint` dan `ArtifactCache` menyediakan fingerprint model/shape/backend deterministik dan cache metadata terbatas.

API ini eksperimental: belum memuat bundle model end-to-end, belum mengompilasi artefak eksekusi, dan tidak mengklaim speedup backend atau kuantisasi.

## Lihat juga

- [Paket `generation`](generation.md)
- [Kontrak API serving](../../guides/SERVING_API.md)
- [Paket `training`](training.md)
- [Contoh `cmd/inference`](cmd-inference.md)
