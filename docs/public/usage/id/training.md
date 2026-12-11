# Paket `training`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/training`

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
	fmt.Println(result.EpochsCompleted, result.FinalLoss, metrics.Values)

	state := nn.NewStateDict()
	defer state.Close()
	checkpoint := training.NewCheckpoint(1, 10, 0.01, 42, state)
	if err := checkpoint.Validate; err != nil {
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
- Siklus hidup trainer: `State()`, `Progress()`, `Reset()`, dan `Close()` pada `Trainer`/`TrainLoop`/`EvalLoop`/`OptimizerTrainer`; status `initialized`/`training`/`evaluating`/`checkpointing`/`completed`/`cancelled`/`failed`/`closed`. Menjalankan ulang setelah status terminal memulai lagi dari epok pertama dengan progres ter-reset; trainer yang sudah ditutup menolak run dengan `errs.ErrInvalidState`.
- `Config.EpochTimeout` membatasi satu epok; nol berarti tanpa batas. Pembatalan dikembalikan sebagai `ctx.Err`.
- `GradientClipper.Clip(ctx, params)` mengembalikan norma global dan faktor skala; ia juga mendukung clipping nilai per elemen dan menolak gradien tak hingga dengan `errs.ErrNonFiniteGradient` sebelum mengubah apa pun.
- `LossScaler` menyediakan dynamic loss scaling dengan semantik skip-step (`WithLossScaler` pada `OptimizerTrainer`; DDP menghubungkannya lewat config `LossScale`). Akumulasi gradien adalah rata-rata eksak (`WithGradientAccumulationSteps`); weighting SFT adalah per-token.
- Resep: `RecipeConfig` mengikat pengaturan optimizer/scheduler/clipping/akumulasi/evaluasi/early-stopping; `MLPRegressor` dan `TransformerRecipe` adalah resep end-to-end deterministik dengan checkpoint/restore state penuh (lihat `go run ./cmd/examples mlp` dan `go run ./cmd/examples transformer`).
- Trainer DPO/reward/PPO adalah kapabilitas gated dengan limitasi terdeklarasi (DPO memakai mean log-prob per token; PPO adalah single-pass on-policy dengan value head terlatih dan KL adaptif; pelatihan reward memakai Bradley–Terry dengan evaluasi held-out). Ketiganya mengekspos `Metrics()`; lihat bagian limitasi.
- Checkpoint (format v3, terverifikasi integritas SHA-256; v1/v2 tetap dapat dibaca) dan `SaveResumePoint` menyimpan model, optimizer, state scheduler, state sampler, RNG, dan progres secara atomik. `RestoreAll` memulihkan semua komponen dengan rollback bila gagal. `CleanPartialCheckpoint` membersihkan file parsial.
- `SFTTrainer`, `DPOTrainer`, `RewardTrainer`, dan `PPOTrainer` memakai sample yang sudah di-tokenize (`SFTSample`, `DPOSample`, dll.).

## Batasan

- Trainer DPO/PPO/reward adalah kapabilitas gated satu-proses: DPO memakai mean log-prob per token (bukan sum klasik); PPO adalah single-pass on-policy tanpa reuse rasio multi-epok. Rollout lingkungan dan skor reward adalah tanggung jawab pemanggil melalui `PPOSample`.
- Recipe di `cmd/sft`, `cmd/lora`, dan `cmd/dpo` adalah contoh kecil dengan fixture deterministik, bukan trainer produksi skala penuh.
- Throughput bergantung pada host: jalankan `go test -run '^$' -bench . -benchmem ./src/training` di host target sebelum keputusan kapasitas (sisi distributed mendokumentasikan overhead terukurnya di `DISTRIBUTED.md`).

## Lihat juga

- [Paket `inference`](inference.md) · [Paket `generation`](generation.md)
- [Paket `data`](data.md) · [Contoh `cmd/sft`](cmd-sft.md)
