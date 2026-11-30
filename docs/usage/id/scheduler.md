# Paket `scheduler`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/scheduler` · Fase: P4

## Ringkasan

Scheduler menjalankan tugas pada worker pool berukuran tetap dengan antrean terbatas. Menyediakan `Submit`, `TrySubmit`, `SubmitWait`, `Future`, dan `ParallelFor` dengan pembatalan serta containment panic.

## Pemakaian

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/scheduler"
)

func main() {
	ctx := context.Background()
	config := scheduler.DefaultConfig()
	config.Workers = 2
	config.Queue = 8

	s, err := scheduler.New(config)
	if err != nil {
		panic(err)
	}
	defer s.Close(ctx)

	future, err := s.Submit(ctx, func(ctx context.Context) error {
		fmt.Println("tugas tunggal")
		return nil
	})
	if err != nil {
		panic(err)
	}
	if err := future.Wait(ctx); err != nil {
		panic(err)
	}

	err = s.ParallelFor(ctx, 10, 2, func(ctx context.Context, start, end int) error {
		fmt.Println("chunk", start, end)
		return nil
	})
	if err != nil {
		panic(err)
	}

	policy := s.Policy(4)
	fmt.Println(s.Workers(), policy.EffectiveBLASThreads(), s.Stats())
}
```

## Kontrak

- Jumlah worker dan kapasitas antrean selalu terbatas; `TrySubmit` mengembalikan `scheduler.ErrQueueFull` alih-alih menunggu.
- `Future.Wait(ctx)` menghormati pembatalan pemanggil. `Close(ctx)` bersifat idempoten dan menghentikan worker.
- Task yang panic dikonversi menjadi `PanicError` dan tidak membunuh worker. Error dari beberapa chunk digabung.
- Submit atau `ParallelFor` dari dalam worker context dijalankan inline untuk mencegah starvasi dan deadlock.
- `Policy` memakai rumus `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))`, selaras dengan `compute.ExecutionPolicy`.

## Batasan

- Tidak ada prioritas task, penjadwalan berbasis deadline per task, atau eksekusi GPU.
- `OnError` adalah hook observasi; jangan memakainya untuk mengubah keputusan eksekusi.

## Lihat juga

- [Paket `compute`](compute.md) · [Paket `memory`](memory.md)
- [Model memori](../../MEMORY_MODEL.md)
