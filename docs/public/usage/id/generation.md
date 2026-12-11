# Paket `generation`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/generation`

## Ringkasan

`generation` menyediakan decoding autoregresif dengan KV cache per layer, sampling (greedy, top-k, top-p, penalty), dan condition penghentian yang dapat digabungkan. Fungsi `forwardFn` disuntikkan oleh pemanggil, sehingga paket ini tidak bergantung pada arsitektur model tertentu.

## Pemakaian

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	ctx := context.Background()
	config := generation.DefaultSamplingConfig()
	config.Temperature = 0.7
	config.TopK = 4
	config.Seed = 7
	if err := config.Validate; err != nil {
 panic(err)
	}

	cache := generation.NewKVCache(2)
	defer cache.Close()

	generator := generation.NewGenerator(
 func(ctx context.Context, inputIDs []int64, c *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
 logits, err := tensor.From([]float32{0.1, 0.6, 0.3}, 1, 3)
 if err != nil {
 return nil, nil, err
 }
 return logits, c, nil
 },
 config,
	)

	stop := generation.CompositeStopCondition(
 generation.StopOnMaxTokens(5),
 generation.StopOnToken(2),
	)
	results, err := generator.Generate(ctx, []int64{0}, stop)
	if err != nil {
 panic(err)
	}
	for _, result := range results {
 fmt.Println(result.TokenID, result.Token, result.LogProb)
	}
	fmt.Println("cache entries:", cache.Len()) // 0 karena forwardFn contoh tidak mengisi cache
}
```

## Kontrak

- `Generate` memanggil `forwardFn` sekali per token; `forwardFn` mengembalikan logits dan cache yang sudah diperbarui.
- `KVCache` menyimpan satu `KVCacheEntry` per layer dan meminjam tensor milik pemanggil; tutup cache dengan `Close` jika tidak dipakai.
- Dengan `NewKVCacheWithBudget`, setiap entry layer yang disimpan mereservasi byte key+value pada `memory.Budget` bersama (`MemoryKVCache`); penggantian, penyusutan eviction, `Reset`, dan `Close` melepas atau mengecilkan reservasi. Budget policy queue ditolak saat konstruksi karena method KV cache tidak memiliki context pemanggil untuk menunggu.
- `Reset` mengosongkan isi cache tanpa menutupnya; cache dapat dipakai ulang untuk prompt baru.
- `Temperature <= 0` berarti greedy decoding. `TopK <= 0` dan `TopP <= 0` berarti nonaktif.
- `StopCondition` dievaluasi setelah setiap token; `CompositeStopCondition` berhenti bila salah satu condition bernilai true.

## Batasan

- `forwardFn` adalah titik integrasi; paket ini tidak mengimplementasikan forward model atau tokenizer.
- Belum ada beam search, speculative decoding, atau streaming token ke writer eksternal.
- Token string hanya tersedia bila `forwardFn`/pemanggil menyediakannya; generator tidak memuat vocabulary.

## Lihat juga

- [Paket `inference`](inference.md)
- [Paket `transformer`](transformer.md)
- [Paket `tensor`](tensor.md)
