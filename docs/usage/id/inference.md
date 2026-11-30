# Paket `inference`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/inference` · Fase: P8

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
	fmt.Println(session.Status(), session.IsRunning(), session.Stats())

	if err := session.Stop(); err != nil {
		panic(err)
	}

	config := inference.DefaultBatchConfig()
	if err := config.Validate(); err != nil {
		panic(err)
	}
	batch, err := inference.NewBatchSession(config, func(ctx context.Context, requests []inference.BatchRequest) (inference.BatchResult, error) {
		return inference.BatchResult{}, nil
	})
	if err != nil {
		panic(err)
	}
	defer batch.Close()
	fmt.Println(batch.Status())
}
```

## Kontrak

- `NewSession(maxWorkers, maxQueue, infer)` menolak jumlah worker atau kapasitas antrean yang tidak valid.
- `Start(ctx)` harus dipanggil sebelum `Submit`; `Stop()` dan `Close()` bersifat idempoten.
- `Submit` mengembalikan kanal hasil; pemanggil harus membaca kanal atau membatalkan `ctx`.
- `InferFunc` dijalankan pada worker pool tetap. Error dari fungsi dikirim lewat `Result.Err`, bukan panic.
- `BatchSession` menggabungkan beberapa permintaan menjadi satu panggilan `BatchInferFunc` sesuai `BatchConfig`.

## Batasan

- Session tidak memuat model dan tidak melakukan tokenisasi; keduanya menjadi tanggung jawab `infer`/`batchInfer` yang disuntikkan.
- Kanal hasil tidak di-buffer tanpa batas; kapasitasnya mengikuti `maxQueue`.
- Belum ada prioritasi permintaan, timeout per permintaan, atau metrik latensi bawaan.

## Lihat juga

- [Paket `generation`](generation.md)
- [Paket `training`](training.md)
- [Contoh `cmd/inference`](cmd-inference.md)
