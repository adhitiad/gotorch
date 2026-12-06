package training

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/optim"
)

// RecipeConfig adalah konfigurasi terpadu satu resep pelatihan yang dapat
// dipakai ulang: parameter loop, pilihan optimizer/scheduler, kebijakan
// numerik (clipping, akumulasi, loss scaling), dan kebijakan evaluasi /
// early stopping / best-checkpoint. Nilai nol pada sebagian besar field
// berarti "nonaktif" seperti didokumentasikan per field; gunakan
// DefaultRecipeConfig sebagai titik awal lalu timpa field yang perlu.
type RecipeConfig struct {
	// Epochs adalah jumlah epok per panggilan Train. Harus positif.
	Epochs int
	// LearningRate adalah learning rate awal optimizer dan dasar scheduler.
	LearningRate float64
	// Seed adalah seed RNG resep (inisialisasi model dan state RNG yang
	// dicadangkan untuk checkpoint).
	Seed int64
	// BatchSize adalah ukuran batch yang disarankan untuk binding
	// DataLoader resep. Harus positif.
	BatchSize int64
	// Optimizer adalah nama optimizer: "sgd", "adam", atau "adamw".
	Optimizer string
	// Momentum adalah momentum SGD.
	Momentum float64
	// WeightDecay adalah decay SGD (coupled) atau Adam/AdamW sesuai mode.
	WeightDecay float64
	// Nesterov mengaktifkan momentum Nesterov pada SGD (formula
	// terimplementasi di paket optim).
	Nesterov bool
	// Beta1, Beta2, Epsilon adalah parameter Adam; nol berarti default
	// paket optim.
	Beta1   float64
	Beta2   float64
	Epsilon float64
	// Scheduler adalah nama jadwal LR: "", "constant", "exponential",
	// "steplr", "linear", "cosine", atau "warmup". Kosong berarti constant.
	Scheduler string
	// Gamma adalah faktor decay untuk exponential dan steplr.
	Gamma float64
	// StepSize adalah interval langkah untuk steplr.
	StepSize int64
	// TotalSteps adalah total langkah untuk linear dan cosine.
	TotalSteps int64
	// MinimumLR adalah minimum cosine, nilai akhir linear, atau nilai awal
	// warmup, sesuai Scheduler terpilih.
	MinimumLR float64
	// WarmupSteps adalah langkah warmup untuk scheduler warmup.
	WarmupSteps int64
	// GradientClipNorm dan GradientClipValue adalah batas clipping gradien;
	// nol menonaktifkan masing-masing.
	GradientClipNorm  float64
	GradientClipValue float64
	// GradientAccumulationSteps adalah jumlah micro-batch per langkah
	// optimizer. 1 berarti tanpa akumulasi.
	GradientAccumulationSteps int
	// LossScale adalah skala loss awal dynamic loss scaling; 0 berarti
	// tanpa loss scaler.
	LossScale float64
	// LossScaleGrowthInterval adalah jumlah langkah finite sebelum skala
	// digandakan; 0 berarti DefaultLossScaleGrowthInterval.
	LossScaleGrowthInterval int
	// EvalEveryEpochs adalah interval epok evaluasi streaming; 0 berarti
	// tanpa evaluasi berkala.
	EvalEveryEpochs int
	// EarlyStopping adalah kebijakan penghentian dini eksplisit arahnya,
	// atau nil untuk tanpa early stopping.
	EarlyStopping *EarlyStoppingPolicy
	// BestCheckpointPath adalah path file best-checkpoint. Kosong berarti
	// best-checkpoint tidak disimpan. Metrik yang diamati mengikuti
	// EarlyStopping.Metric bila kebijakan ada, selain itu loss epok (atau
	// loss evaluasi bila evaluasi berkala berjalan).
	BestCheckpointPath string
}

// DefaultRecipeConfig mengembalikan konfigurasi resep dengan default yang
// aman untuk fixture kecil deterministik.
func DefaultRecipeConfig() RecipeConfig {
	return RecipeConfig{
		Epochs:                    1,
		LearningRate:              0.01,
		Seed:                      42,
		BatchSize:                 32,
		Optimizer:                 "adam",
		Scheduler:                 "constant",
		GradientAccumulationSteps: 1,
	}
}

func finiteNonNegative(value float64) bool {
	return value >= 0 && !math.IsNaN(value) && !math.IsInf(value, 0)
}

// Validate memeriksa RecipeConfig tanpa efek samping. Batasan parameter
// scheduler yang tidak dipakai mode terpilih diabaikan.
func (c RecipeConfig) Validate() error {
	if c.Epochs <= 0 {
		return fmt.Errorf("%w: recipe epochs must be positive, got %d", errs.ErrInvalidArgument, c.Epochs)
	}
	if c.LearningRate <= 0 || math.IsNaN(c.LearningRate) || math.IsInf(c.LearningRate, 0) {
		return fmt.Errorf("%w: recipe learning rate %g invalid", errs.ErrInvalidArgument, c.LearningRate)
	}
	if c.BatchSize <= 0 {
		return fmt.Errorf("%w: recipe batch size must be positive, got %d", errs.ErrInvalidArgument, c.BatchSize)
	}
	switch c.Optimizer {
	case "sgd":
		if c.Momentum < 0 || c.Momentum >= 1 {
			return fmt.Errorf("%w: sgd momentum %g outside [0,1)", errs.ErrInvalidArgument, c.Momentum)
		}
	case "adam", "adamw":
		if c.Beta1 < 0 || c.Beta1 >= 1 || c.Beta2 < 0 || c.Beta2 >= 1 {
			return fmt.Errorf("%w: adam betas (%g,%g) outside [0,1)", errs.ErrInvalidArgument, c.Beta1, c.Beta2)
		}
		if c.Epsilon < 0 || math.IsNaN(c.Epsilon) || math.IsInf(c.Epsilon, 0) {
			return fmt.Errorf("%w: adam epsilon %g invalid", errs.ErrInvalidArgument, c.Epsilon)
		}
	default:
		return fmt.Errorf("%w: unknown recipe optimizer %q (want sgd, adam, or adamw)", errs.ErrInvalidArgument, c.Optimizer)
	}
	if !finiteNonNegative(c.WeightDecay) {
		return fmt.Errorf("%w: recipe weight decay %g invalid", errs.ErrInvalidArgument, c.WeightDecay)
	}
	switch c.Scheduler {
	case "", "constant":
	case "exponential":
		if c.Gamma <= 0 || c.Gamma >= 1 {
			return fmt.Errorf("%w: exponential gamma %g outside (0,1)", errs.ErrInvalidArgument, c.Gamma)
		}
	case "steplr":
		if c.StepSize <= 0 || c.Gamma <= 0 || c.Gamma >= 1 {
			return fmt.Errorf("%w: invalid steplr parameters", errs.ErrInvalidArgument)
		}
	case "linear", "cosine":
		if c.TotalSteps <= 0 || !finiteNonNegative(c.MinimumLR) || c.MinimumLR > c.LearningRate {
			return fmt.Errorf("%w: invalid %s parameters", errs.ErrInvalidArgument, c.Scheduler)
		}
	case "warmup":
		if c.WarmupSteps <= 0 || !finiteNonNegative(c.MinimumLR) || c.MinimumLR > c.LearningRate {
			return fmt.Errorf("%w: invalid warmup parameters", errs.ErrInvalidArgument)
		}
	default:
		return fmt.Errorf("%w: unknown recipe scheduler %q", errs.ErrInvalidArgument, c.Scheduler)
	}
	if !finiteNonNegative(c.GradientClipNorm) || !finiteNonNegative(c.GradientClipValue) {
		return fmt.Errorf("%w: gradient clip bounds must be finite and non-negative", errs.ErrInvalidArgument)
	}
	if c.GradientAccumulationSteps < 1 {
		return fmt.Errorf("%w: gradient accumulation steps must be positive, got %d", errs.ErrInvalidArgument, c.GradientAccumulationSteps)
	}
	if !finiteNonNegative(c.LossScale) {
		return fmt.Errorf("%w: loss scale %g invalid", errs.ErrInvalidArgument, c.LossScale)
	}
	if c.LossScaleGrowthInterval < 0 {
		return fmt.Errorf("%w: loss scale growth interval %d invalid", errs.ErrInvalidArgument, c.LossScaleGrowthInterval)
	}
	if c.EvalEveryEpochs < 0 {
		return fmt.Errorf("%w: eval every epochs %d invalid", errs.ErrInvalidArgument, c.EvalEveryEpochs)
	}
	if c.EarlyStopping != nil {
		if err := c.EarlyStopping.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// BuildOptimizer membuat optimizer sesuai konfigurasi.
func (c RecipeConfig) BuildOptimizer() (optim.Optimizer, error) {
	switch c.Optimizer {
	case "sgd":
		return optim.NewSGD(optim.SGDConfig{
			LearningRate: c.LearningRate,
			Momentum:     c.Momentum,
			WeightDecay:  c.WeightDecay,
			Nesterov:     c.Nesterov,
		})
	case "adam":
		return optim.NewAdam(optim.AdamConfig{
			LearningRate: c.LearningRate,
			Beta1:        c.Beta1,
			Beta2:        c.Beta2,
			Epsilon:      c.Epsilon,
			WeightDecay:  c.WeightDecay,
			AdamW:        false,
		})
	case "adamw":
		return optim.NewAdam(optim.AdamConfig{
			LearningRate: c.LearningRate,
			Beta1:        c.Beta1,
			Beta2:        c.Beta2,
			Epsilon:      c.Epsilon,
			WeightDecay:  c.WeightDecay,
			AdamW:        true,
		})
	default:
		return nil, fmt.Errorf("%w: unknown recipe optimizer %q (want sgd, adam, or adamw)", errs.ErrInvalidArgument, c.Optimizer)
	}
}

// CollectDPOSamples mengumpulkan DPOSample dari satu lintasan loader yang
// collate-nya menghasilkan field chosen_input_ids/chosen_loss_mask dan
// rejected_input_ids/rejected_loss_mask (misalnya data.DPOCollate). Batas
// prompt diturunkan dari posisi true pertama pada masing-masing mask;
// kedua batas harus sama dan awalan prompt harus identik token per token,
// selain itu error eksplisit dikembalikan (tokenisasi yang menggabungkan
// lintas batas prompt/completion pada salah satu sisi ditolak di sini
// alih-alih diam-diam salah latih).
func CollectDPOSamples(ctx context.Context, loader *data.DataLoader) ([]DPOSample, error) {
	if ctx == nil {
		return nil, context.Canceled
	}
	if loader == nil {
		return nil, fmt.Errorf("%w: nil data loader", errs.ErrInvalidArgument)
	}
	iterator, err := loader.Iterate(ctx)
	if err != nil {
		return nil, err
	}
	defer func() { _ = iterator.Close() }()

	var samples []DPOSample
	for {
		batch, err := iterator.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		for position, sample := range batch.Samples() {
			chosenIDs, err := dpoIDsField(sample, "chosen_input_ids", position)
			if err != nil {
				return nil, err
			}
			chosenMask, err := dpoMaskField(sample, "chosen_loss_mask", position)
			if err != nil {
				return nil, err
			}
			rejectedIDs, err := dpoIDsField(sample, "rejected_input_ids", position)
			if err != nil {
				return nil, err
			}
			rejectedMask, err := dpoMaskField(sample, "rejected_loss_mask", position)
			if err != nil {
				return nil, err
			}
			chosenPromptLen, err := dpoPromptLen(chosenMask, position, "chosen")
			if err != nil {
				return nil, err
			}
			rejectedPromptLen, err := dpoPromptLen(rejectedMask, position, "rejected")
			if err != nil {
				return nil, err
			}
			if chosenPromptLen != rejectedPromptLen {
				return nil, fmt.Errorf("%w: sample %d prompt boundary mismatch chosen=%d rejected=%d", errs.ErrInvalidArgument, position, chosenPromptLen, rejectedPromptLen)
			}
			if chosenPromptLen > len(chosenIDs) || rejectedPromptLen > len(rejectedIDs) {
				return nil, fmt.Errorf("%w: sample %d loss mask longer than ids", errs.ErrInvalidArgument, position)
			}
			for i := 0; i < chosenPromptLen; i++ {
				if chosenIDs[i] != rejectedIDs[i] {
					return nil, fmt.Errorf("%w: sample %d prompt prefix mismatch at position %d", errs.ErrInvalidArgument, position, i)
				}
			}
			samples = append(samples, DPOSample{
				PromptIDs:   append([]int64(nil), chosenIDs[:chosenPromptLen]...),
				ChosenIDs:   append([]int64(nil), chosenIDs[chosenPromptLen:]...),
				RejectedIDs: append([]int64(nil), rejectedIDs[rejectedPromptLen:]...),
			})
		}
	}
	return samples, nil
}

func dpoIDsField(sample data.Sample, name string, position int) ([]int64, error) {
	value, ok := sample.Value(name)
	if !ok {
		return nil, fmt.Errorf("%w: sample %d missing %s field", errs.ErrInvalidArgument, position, name)
	}
	ids, ok := value.([]int64)
	if !ok {
		return nil, fmt.Errorf("%w: sample %d field %s must be []int64", errs.ErrInvalidArgument, position, name)
	}
	return ids, nil
}

func dpoMaskField(sample data.Sample, name string, position int) ([]bool, error) {
	value, ok := sample.Value(name)
	if !ok {
		return nil, fmt.Errorf("%w: sample %d missing %s field", errs.ErrInvalidArgument, position, name)
	}
	mask, ok := value.([]bool)
	if !ok {
		return nil, fmt.Errorf("%w: sample %d field %s must be []bool", errs.ErrInvalidArgument, position, name)
	}
	return mask, nil
}

func dpoPromptLen(mask []bool, position int, side string) (int, error) {
	first := -1
	seenFalseAfterTrue := false
	for i, marked := range mask {
		if marked {
			if seenFalseAfterTrue {
				return 0, fmt.Errorf("%w: sample %d %s loss mask is non-contiguous at position %d", errs.ErrInvalidArgument, position, side, i)
			}
			if first < 0 {
				first = i
			}
		} else if first >= 0 {
			seenFalseAfterTrue = true
		}
	}
	if first < 0 {
		return 0, fmt.Errorf("%w: sample %d %s loss mask has no completion tokens", errs.ErrInvalidArgument, position, side)
	}
	return first, nil
}

// BuildScheduler membuat scheduler sesuai konfigurasi dengan LearningRate
// sebagai dasar. Scheduler hasil selalu optim.StatefulScheduler.
func (c RecipeConfig) BuildScheduler() (optim.Scheduler, error) {
	switch c.Scheduler {
	case "", "constant":
		return optim.ConstantSchedule(c.LearningRate)
	case "exponential":
		return optim.ExponentialSchedule(c.LearningRate, c.Gamma)
	case "steplr":
		return optim.StepLR(c.LearningRate, c.StepSize, c.Gamma)
	case "linear":
		return optim.LinearSchedule(c.LearningRate, c.MinimumLR, c.TotalSteps)
	case "cosine":
		return optim.CosineSchedule(c.LearningRate, c.MinimumLR, c.TotalSteps)
	case "warmup":
		return optim.WarmupSchedule(c.MinimumLR, c.LearningRate, c.WarmupSteps)
	default:
		return nil, fmt.Errorf("%w: unknown recipe scheduler %q", errs.ErrInvalidArgument, c.Scheduler)
	}
}

// CollectSFTSamples mengumpulkan SFTSample dari satu lintasan loader.
// Setiap sampel dataset harus memiliki field "input_ids" dan "target_ids"
// bertipe []int64 (hasil collate loader tidak diubah; binding ini membaca
// sampel per sampel dari batch hasil collate).
func CollectSFTSamples(ctx context.Context, loader *data.DataLoader) ([]SFTSample, error) {
	if ctx == nil {
		return nil, context.Canceled
	}
	if loader == nil {
		return nil, fmt.Errorf("%w: nil data loader", errs.ErrInvalidArgument)
	}
	iterator, err := loader.Iterate(ctx)
	if err != nil {
		return nil, err
	}
	defer func() { _ = iterator.Close() }()

	var samples []SFTSample
	for {
		batch, err := iterator.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		for _, sample := range batch.Samples() {
			inputValue, ok := sample.Value("input_ids")
			if !ok {
				return nil, fmt.Errorf("%w: sample has no input_ids field", errs.ErrInvalidArgument)
			}
			inputIDs, ok := inputValue.([]int64)
			if !ok {
				return nil, fmt.Errorf("%w: input_ids must be []int64", errs.ErrInvalidArgument)
			}
			targetValue, ok := sample.Value("target_ids")
			if !ok {
				return nil, fmt.Errorf("%w: sample has no target_ids field", errs.ErrInvalidArgument)
			}
			targetIDs, ok := targetValue.([]int64)
			if !ok {
				return nil, fmt.Errorf("%w: target_ids must be []int64", errs.ErrInvalidArgument)
			}
			samples = append(samples, SFTSample{
				InputIDs:  append([]int64(nil), inputIDs...),
				TargetIDs: append([]int64(nil), targetIDs...),
			})
		}
	}
	return samples, nil
}
