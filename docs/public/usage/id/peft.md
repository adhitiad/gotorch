# Paket `peft`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/peft`

## Ringkasan

`peft` menyediakan freeze/unfreeze berbasis nama, enumerasi parameter trainable, LoRA dengan merge/unmerge transaksional, state adapter, serta prototipe IA3, prompt tuning, dan prefix tuning.

## Pemakaian

```go
package main

import (
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/peft"
)

func main() {
	base, err := nn.NewLinear("base", nn.LinearConfig{
 In: 4, Out: 2, DType: dtype.Float32, Bias: true, RNG: nn.NewRNG(42),
	})
	if err != nil {
 panic(err)
	}
	defer base.Close()

	if err := peft.Freeze(base); err != nil {
 panic(err)
	}

	adapter, err := peft.NewAdapter("adapter")
	if err != nil {
 panic(err)
	}
	lora, err := adapter.WrapLinear("lora_fc", base, peft.LoRAConfig{
 Rank: 1, Alpha: 2.0, DType: dtype.Float32, RNG: rand.New(rand.NewSource(7)),
	})
	if err != nil {
 panic(err)
	}

	trainable, err := peft.TrainableParameters(adapter)
	if err != nil {
 panic(err)
	}
	fmt.Println("trainable:", len(trainable), "merged:", lora.IsMerged())

	state, err := adapter.MarshalState()
	if err != nil {
 panic(err)
	}
	fmt.Println("state bytes:", len(state))
}
```

## Kontrak

- `Freeze`/`Unfreeze` menerima pola nama opsional; tanpa pola, berlaku untuk seluruh modul.
- `TrainableParameters` hanya mengembalikan parameter dengan `RequiresGrad == true`.
- `WrapLinear` membungkus `peft.Projector`; base tetap bisa dipakai setelah adapter dilepas/digabung.
- `Merge` dan `Unmerge` transaksional: bobot base tidak berubah bila operasi gagal.
- `MarshalState`/`LoadState` menyimpan parameter adapter, bukan bobot base.
- `SetEnabled(false)` membuat forward mengembalikan output base persis; `SaveAdapterFile`/`LoadAdapterFile` menyimpan adapter secara mandiri dengan manifest berversi (identitas model dasar, target, digest) dan menolak revisi/konfigurasi tak cocok sebelum mutasi apa pun; training model-backed memakai `training.NewLoadedModelRecipeWithAdapter`.

## Batasan

- IA3, prompt tuning, dan prefix tuning adalah prototipe dengan batas kontrak tersendiri; belum setara LoRA dari sisi pengujian produksi.
- Contoh `cmd/lora` tetap menjadi contoh Linear tunggal minimal; jalur model-backed yang terkualifikasi adalah API recipe di atas (query+value attention, jalur float32 llama TASK_32); training QLoRA tidak terintegrasi di sini.

## Lihat juga

- [Context and PEFT decision](../../adr/0004-context-and-peft-boundaries.md)
- [Paket `nn`](nn.md) · [`cmd/lora`](../../../../cmd/lora/main.go)
