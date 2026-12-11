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

func main() {
	ctx := context.Background()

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
	defer session.Close()

	results, err := session.Submit(ctx, 7)
	if err != nil {
 panic(err)
	}
	result := <-results
	fmt.Println(result.ID, result.Data, result.Err)
	fmt.Println(session.Status, session.IsRunning(), session.Stats)

	if err := session.Stop; err != nil {
 panic(err)
	}

	config := inference.DefaultBatchConfig()
	if err := config.Validate; err != nil {
 panic(err)
	}
	batch, err := inference.NewBatchSession(config, func(ctx context.Context, requests []inference.BatchRequest) (inference.BatchResult, error) {
 return inference.BatchResult{}, nil
	})
	if err != nil {
 panic(err)
	}
	defer batch.Close()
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
- `LoadTextModelBundle` memuat bundle decoder-only GoTorch/Hugging Face yang dideklarasikan secara end-to-end (manifest/config/generation metadata, bobot safetensors ketat, aset tokenizer) dan mengembalikan `TextGenerator` siap pakai. Path bundle memakai forward inkremental berbasis state KV dan mencerminkan state per stream ke `generation.KVCache`; `CacheEvictionOldest` ditolak karena posisi absolut tidak dapat digeser, sedangkan batas cache/konteks tetap diberlakukan.
- `RequestScheduler` menyediakan penerimaan permintaan FIFO terbatas dengan waktu tunggu maksimum dan pembatalan.
- `ResolveServingPlan` memilih `compute.Backend` dari `BackendPolicy` eksplisit, memvalidasi operasi yang tidak didukung, mencatat alasan fallback, dan mengklasifikasikan diagnostik (`cpu_reference`, `cpu_simd`, `cpu_blas`, `gpu_reference`, `real_device`). `gpu_reference` adalah jalur referensi host-memory dan tidak pernah dilaporkan sebagai akselerasi hardware.
- `ArtifactFingerprint` dan `ArtifactCache` menyediakan fingerprint model/shape/backend deterministik dan cache metadata terbatas.

API ini eksperimental: pemuatan bundle dibatasi pada subset interop decoder-only yang dinyatakan, path bundle dieksekusi secara eager tanpa cache compiler, dan tidak ada klaim speedup backend atau kuantisasi.

## Matriks kompatibilitas model (berbasis bukti)

| Capability                                                                                    | Status                          | Evidence / scope                                                                                      | Known limitations                                                    |
| --------------------------------------------------------------------------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| GGUF decoder-only (small F32 fixture, tokenizer bind) load/bind/infer/unload                  | Verified (local, Pure Go)       | `TestT18LoadBindInferUnload`, `TestT18RuntimeLifecycle`, `TestT18NoStaleHandle`                       | Small F32 fixture; not a production/other-architecture claim.        |
| GGUF mapped weights cold/warm + concurrent sessions                                           | Verified (local)                | `TestT18MappedWeightsColdWarm`                                                                        | Local result; not multi-host evidence.                               |
| GGUF cancellation / KV-cache budget                                                           | Verified (local)                | `TestT18Cancellation`, `TestT18KVCacheBudget`                                                         | Budget exercised on small fixture.                                   |
| ONNX QDQ (`QuantizeLinear` -> `DequantizeLinear`, opset 13) parse/validate/execute            | Verified (local, Pure Go)       | `TestT18ONNXParseVerify`, `TestT18ONNXArtifactVerify`, `TestT18ONNXQuantizedOutputQuality` (tol 1e-6) | Limited QDQ subset; not full ONNX coverage.                          |
| Real-world quantized GGUF quality vs reference                                                | Not verified                    | -                                                                                                     | Needs pinned model/fixture + declared tolerance.                     |
| Gateway chat/stream/embed (local in-process)                                                  | Verified (local)                | `TestT18GatewayLocal/Stream/Embed/Concurrency`                                                        | Not multi-node evidence.                                             |
| Gateway fault injection (worker loss/timeout/slow stream/corrupted metadata/queue saturation) | Verified (local)                | `TestT18GatewayWorkerLoss/NetworkPartition/SlowStream/CorruptedMetadata/QueueSaturation`              | Local simulation; real cross-host network partition open.            |
| Gateway loopback multi-process + mTLS                                                         | Verified (loopback)             | `TestMultiprocessGatewayAndWorker`, `TestMultiprocessMTLSWorkerProcess`                               | Loopback is not separate-host evidence.                              |
| Gateway separate-host multi-node                                                              | Not verified                    | Harness: `TestMultihostWorkerOptIn`, `.github/scripts/gateway-multihost-verify.{ps1,sh}`              | Requires second host + separate-host evidence.                       |
| RAG ingest/retrieve/grounded/citation/tenant filter                                           | Verified (local, deterministic) | `TestT18RagIngestRetrieveGrounded`, `TestT18RagTenantFilters`, `TestT18RagStaleRevision`              | Deterministic test embedder; not production embedding quality claim. |
| RAG recall@k/precision@k/ranking                                                              | Verified (pinned corpus)        | `TestT18RAGRecallPrecision`                                                                           | Small pinned corpus; not production RAG benchmark.                   |

Catatan: status per kapabilitas; tidak ada fitur dipromosikan hanya karena interface/mock.

## Lihat juga

- [Paket `generation`](generation.md)
- [Kontrak API serving](../../guides/SERVING_API.md)
- [Paket `training`](training.md)
- [Contoh `cmd/inference`](cmd-inference.md)
