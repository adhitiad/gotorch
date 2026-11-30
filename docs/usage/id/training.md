# Paket `training`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/training` · Fase: P8

## Ringkasan

`training` menyediakan loop training/evaluasi, callback dan metrik, gradient clipping, checkpoint dan resume, serta trainer resep SFT, DPO, reward model, dan PPO.

## Pemakaian

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/training"
)

func main() {
	ctx := context.Background()
	config, err := training.NewConfig(2, 0.01)
	if err != nil {
		panic(err)
	}
	metrics := training.NewMetricSet(training.NewLossMetric())

	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 1.0/float64(batchIndex+1) - float64(epoch)*0.01, nil
	}
	loop, err := training.NewTrainLoop(config.Epochs, 4, step, metrics, nil)
	if err != nil {
		panic(err)
	}
	result, err := loop.Run(ctx)
	if err != nil {
		panic(err)
	}
	fmt.Println(result.EpochsCompleted, result.FinalLoss, metrics.Values())

	state := nn.NewStateDict()
	defer state.Close()
	checkpoint := training.NewCheckpoint(1, 10, 0.01, 42, state)
	if err := checkpoint.Validate(); err != nil {
		panic(err)
	}
	data, err := checkpoint.MarshalBinary()
	if err != nil {
		panic(err)
	}
	fmt.Println("checkpoint bytes:", len(data))
}
```

## Kontrak

- `TrainStepFunc` menjalankan satu batch (forward + backward) dan mengembalikan loss; loop bertugas mengagregasi metrik dan memanggil callback.
- `Config.EpochTimeout` membatasi satu epok; nol berarti tanpa batas. Pembatalan dikembalikan sebagai `ctx.Err()`.
- `GradientClipper.Clip(ctx, params)` mengembalikan norma global dan faktor skala.
- Checkpoint dan `SaveResumePoint` menyimpan model, optimizer, scheduler, RNG, dan progres secara atomik. `CleanPartialCheckpoint` membersihkan file parsial.
- `SFTTrainer`, `DPOTrainer`, `RewardTrainer`, dan `PPOTrainer` memakai sample yang sudah di-tokenize (`SFTSample`, `DPOSample`, dll.).

## Batasan

- PPO tidak boleh diiklankan sebagai didukung sebelum tes stabilitasnya lulus; lihat catatan status di `docs/TASK.md`.
- Recipe di `cmd/sft`, `cmd/lora`, dan `cmd/dpo` adalah contoh kecil dengan fixture deterministik, bukan trainer produksi skala penuh.

## Lihat juga

- [Paket `inference`](inference.md) · [Paket `generation`](generation.md)
- [Paket `data`](data.md) · [Contoh `cmd/sft`](cmd-sft.md)
