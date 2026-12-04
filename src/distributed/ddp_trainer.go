// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/training"
)

// DDPConfig adalah konfigurasi untuk DDP trainer.
type DDPConfig struct {
	// Epochs adalah jumlah epoch pelatihan.
	Epochs int
	// LearningRate adalah learning rate awal.
	LearningRate float64
	// GradientClipNorm adalah norma clipping gradien. 0 atau negatif berarti nonaktif.
	GradientClipNorm float64
	// GradientAccumulationSteps adalah jumlah step sebelum optimizer step.
	GradientAccumulationSteps int
	// MaxSeqLength adalah panjang sequence maksimum (untuk model bahasa).
	MaxSeqLength int
	// LossScale adalah skalar loss untuk mencegah underflow gradien.
	LossScale float64
	// Averaging adalah apakah gradien dibagi dengan world size (rata-rata).
	Averaging bool
}

// DefaultDDPConfig mengembalikan konfigurasi default.
func DefaultDDPConfig() DDPConfig {
	return DDPConfig{
		Epochs:                    1,
		LearningRate:              1e-4,
		GradientClipNorm:          0,
		GradientAccumulationSteps: 1,
		MaxSeqLength:              2048,
		LossScale:                 1.0,
		Averaging:                 true,
	}
}

// Validate memeriksa konfigurasi DDP.
func (c DDPConfig) Validate() error {
	if c.Epochs <= 0 {
		return fmt.Errorf("%w: epochs must be positive", errs.ErrInvalidArgument)
	}
	if c.LearningRate <= 0 {
		return fmt.Errorf("%w: learning rate must be positive", errs.ErrInvalidArgument)
	}
	if c.GradientAccumulationSteps <= 0 {
		return fmt.Errorf("%w: gradient accumulation steps must be positive", errs.ErrInvalidArgument)
	}
	if c.MaxSeqLength <= 0 {
		return fmt.Errorf("%w: max sequence length must be positive", errs.ErrInvalidArgument)
	}
	if c.LossScale <= 0 {
		return fmt.Errorf("%w: loss scale must be positive", errs.ErrInvalidArgument)
	}
	return nil
}

// DDPSample adalah satu contoh data untuk DDP training.
type DDPSample struct {
	// InputIDs adalah token IDs dari input.
	InputIDs []int64
	// TargetIDs adalah token IDs dari target (label).
	TargetIDs []int64
	// Target adalah label kelas untuk klasifikasi.
	Target int64
}

// DDPStepFn adalah fungsi langkah pelatihan DDP yang disesuaikan.
// Menerima konteks, model, sample, dan mengembalikan loss.
type DDPStepFn func(ctx context.Context, model nn.Module, sample DDPStepSample) (float64, error)

// DDPStepSample adalah representasi sample untuk langkah pelatihan DDP.
type DDPStepSample struct {
	Input  []int64
	Target []int64
	Label  int64
}

// DDPTrainer adalah trainer data-parallel dengan sinkronisasi gradien
// menggunakan all-reduce. Cocok untuk CPU-first multi-process training.
type DDPTrainer struct {
	config        *DDPConfig
	model         nn.Module
	optimizer     optim.Optimizer
	tape          *autograd.Tape
	ctx           *nn.Context
	stepFn        DDPStepFn
	stepWithRes   DDPStepWithResourcesFn
	resourcesFn   func() (DDPStepResources, error)
	ownsResources bool
	dist          *DistributedSampler
	callback      training.Callback
	numBatches    int64
	accumSteps    int
	accumStep     int
	rank          uint32
	worldSize     uint32
	engine        CollectiveExecutor
	gradSync      *GradientSynchronizer
}

// NewDDPTrainer membuat trainer DDP baru.
func NewDDPTrainer(
	config *DDPConfig,
	model nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	stepFn DDPStepFn,
	dist *DistributedSampler,
	engine CollectiveExecutor,
	callback training.Callback,
) (*DDPTrainer, error) {
	if config == nil {
		return nil, fmt.Errorf("%w: config must not be nil", errs.ErrInvalidArgument)
	}
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if model == nil {
		return nil, fmt.Errorf("%w: model must not be nil", errs.ErrInvalidArgument)
	}
	if optimizer == nil {
		return nil, fmt.Errorf("%w: optimizer must not be nil", errs.ErrInvalidArgument)
	}
	if tape == nil {
		return nil, fmt.Errorf("%w: tape must not be nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: context must not be nil", errs.ErrInvalidArgument)
	}
	if stepFn == nil {
		return nil, fmt.Errorf("%w: step function must not be nil", errs.ErrInvalidArgument)
	}
	if dist == nil {
		return nil, fmt.Errorf("%w: distributed sampler must not be nil", errs.ErrInvalidArgument)
	}
	if callback == nil {
		callback = training.CallbackFunc(func(context.Context, string, ...any) error { return nil })
	}

	worldSize := uint32(dist.WorldSize)
	gradSync, err := NewGradientSynchronizer(engine, worldSize, GradientSyncConfig{
		Averaging:             config.Averaging,
		AllowMissingGradients: true,
		PostScale:             1 / float64(config.GradientAccumulationSteps),
	})
	if err != nil {
		return nil, err
	}

	return &DDPTrainer{
		config:    config,
		model:     model,
		optimizer: optimizer,
		tape:      tape,
		ctx:       ctx,
		stepFn:    stepFn,
		resourcesFn: func() (DDPStepResources, error) {
			return DDPStepResources{Tape: tape, Context: ctx}, nil
		},
		dist:       dist,
		callback:   callback,
		accumSteps: config.GradientAccumulationSteps,
		rank:       uint32(dist.Rank),
		worldSize:  worldSize,
		engine:     engine,
		gradSync:   gradSync,
	}, nil
}

// Train menjalankan loop pelatihan DDP.
func (d *DDPTrainer) Train(ctx context.Context, samples []DDPSample) (*training.TrainResult, error) {
	if d == nil {
		return nil, fmt.Errorf("%w: DDP trainer must not be nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}

	start := time.Now()
	result := &training.TrainResult{}

	if err := d.callback.OnTrainStart(ctx, nil); err != nil {
		return result, err
	}

	for epoch := 1; epoch <= d.config.Epochs; epoch++ {
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		epochStart := time.Now()
		epochResult := &training.EpochResult{Epoch: epoch}

		if err := d.callback.OnEpochStart(ctx, epoch); err != nil {
			return result, err
		}

		var epochLoss float64
		var batchCount int64
		var active *DDPStepResources
		var activeOwned bool

		indices := d.dist.Indices()
		if len(indices) > 0 && len(samples) == 0 {
			result.Error = fmt.Errorf("%w: samples must not be empty when the sampler has data", errs.ErrInvalidArgument)
			break
		}
		for batchIndex, dataIndex := range indices {
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}
			if err := d.callback.OnBatchStart(ctx, epoch, int64(batchIndex)); err != nil {
				if active != nil {
					d.releaseStepResources(*active, activeOwned)
					active = nil
				}
				return result, err
			}

			if active == nil {
				resources, owned, err := d.acquireStepResources()
				if err != nil {
					result.Error = err
					epochResult.Error = err
					break
				}
				active = &resources
				activeOwned = owned
			}

			sample := samples[dataIndex%len(samples)]
			loss, err := d.runStep(ctx, *active, DDPStepSample{
				Input:  sample.InputIDs,
				Target: sample.TargetIDs,
				Label:  sample.Target,
			})
			if err != nil {
				d.releaseStepResources(*active, activeOwned)
				active = nil
				if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), 0, err); cbErr != nil {
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				break
			}

			// Sinkronisasi gradien dan optimizer step terjadi setelah window
			// gradient accumulation selesai.
			if d.config.GradientAccumulationSteps <= 1 || d.accumStep >= d.config.GradientAccumulationSteps-1 {
				if err := d.syncGradientsWith(ctx, active.Context); err != nil {
					d.releaseStepResources(*active, activeOwned)
					active = nil
					if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, err); cbErr != nil {
						return result, cbErr
					}
					result.Error = err
					epochResult.Error = err
					break
				}
				if err := d.optimizer.Step(active.Context, optim.Parameters(d.model)); err != nil {
					d.releaseStepResources(*active, activeOwned)
					active = nil
					if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, err); cbErr != nil {
						return result, cbErr
					}
					result.Error = err
					epochResult.Error = err
					break
				}
				d.releaseStepResources(*active, activeOwned)
				active = nil
				activeOwned = false
			}

			if err := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, nil); err != nil {
				return result, err
			}

			epochLoss += loss
			batchCount++

			d.accumStep++
			if d.config.GradientAccumulationSteps > 1 && d.accumStep >= d.config.GradientAccumulationSteps {
				d.accumStep = 0
			}
		}
		if active != nil {
			d.releaseStepResources(*active, activeOwned)
			active = nil
		}

		if result.Error != nil {
			break
		}

		// Agregasi loss antar worker dengan bobot jumlah batch.
		// Global loss = sum(loss_i) / sum(batchCount_i), bukan rata-rata dari rata-rata lokal.
		aggregatedLoss, aggregatedCount, aggErr := d.aggregateLoss(ctx, epochLoss, batchCount)
		if aggErr != nil {
			result.Error = aggErr
			epochResult.Error = aggErr
			break
		}
		epochLoss = WeightedLoss(aggregatedLoss, aggregatedCount)
		epochResult.Loss = epochLoss
		epochResult.BatchCount = batchCount
		epochResult.Duration = time.Since(epochStart)

		if err := d.callback.OnEpochEnd(ctx, epochResult); err != nil {
			return result, err
		}

		result.EpochsCompleted = epoch
		result.FinalLoss = epochLoss
		result.EpochResults = append(result.EpochResults, *epochResult)
	}

	result.Duration = time.Since(start)

	if cbErr := d.callback.OnTrainEnd(ctx, result); cbErr != nil {
		return result, cbErr
	}

	return result, result.Error
}

// syncGradients melakukan all-reduce gradien dari semua parameter model pada
// Context yang tersimpan di trainer. Dipertahankan untuk loop pelatihan kustom
// yang mengelola Context sendiri.
func (d *DDPTrainer) syncGradients(ctx context.Context) error {
	return d.syncGradientsWith(ctx, d.ctx)
}

// syncGradientsWith melakukan all-reduce gradien autograd dari nn.Context yang
// diberikan, lalu menulis gradien global kembali ke Context tersebut.
func (d *DDPTrainer) syncGradientsWith(ctx context.Context, nnCtx *nn.Context) error {
	if d.gradSync == nil {
		return fmt.Errorf("%w: gradient synchronizer is nil", errs.ErrInvalidArgument)
	}
	if nnCtx == nil {
		return fmt.Errorf("%w: nn context is nil", errs.ErrInvalidArgument)
	}
	return d.gradSync.Sync(ctx, nnCtx, d.model.Parameters())
}

// WeightedLoss menghitung loss rata-rata tertimbang dari total loss dan total count.
// Definisi: global_loss = sum(local_loss_sum_i) / sum(local_batch_count_i).
// Mengembalikan 0 jika totalCount <= 0.
func WeightedLoss(totalLoss float64, totalCount int64) float64 {
	if totalCount <= 0 {
		return 0
	}
	return totalLoss / float64(totalCount)
}

// aggregateLoss mengagregasi loss dan jumlah batch antar worker.
// Mengembalikan (totalLoss, totalBatchCount, error).
// Jika engine nil atau worldSize <= 1, mengembalikan nilai lokal.
func (d *DDPTrainer) aggregateLoss(ctx context.Context, localLoss float64, localCount int64) (float64, int64, error) {
	if d.engine == nil || d.worldSize <= 1 {
		return localLoss, localCount, nil
	}

	// Encode [lossSum, batchCount] sebagai float32 untuk AllReduce.
	payload := []float32{float32(localLoss), float32(localCount)}
	reduced, err := d.engine.AllReduce(ctx, &Tensor{
		Data:  float32sToBytes(payload),
		DType: "float32",
		Shape: []int64{2},
	})
	if err != nil {
		return 0, 0, fmt.Errorf("aggregate loss: %w", err)
	}

	values := bytesToFloat32s(reduced.Data)
	if len(values) < 2 {
		return 0, 0, fmt.Errorf("%w: aggregated loss payload invalid", errs.ErrInvalidState)
	}

	return float64(values[0]), int64(values[1]), nil
}

// SyncParameters sinkronisasi parameter model dari root ke semua worker.
func (d *DDPTrainer) SyncParameters(ctx context.Context, root uint32) error {
	if ctx == nil {
		return fmt.Errorf("%w: context must not be nil", errs.ErrInvalidArgument)
	}
	if d.worldSize <= 1 && d.engine == nil {
		return nil
	}
	if d.engine == nil {
		return fmt.Errorf("%w: collective engine is nil", errs.ErrInvalidArgument)
	}

	layout, err := newParameterLayout(d.model.Parameters())
	if err != nil {
		return err
	}
	payload, err := layout.captureValues()
	if err != nil {
		return err
	}

	result, err := d.engine.Broadcast(ctx, &Tensor{
		Data:  payload,
		DType: layout.dtype.String(),
		Shape: []int64{int64(layout.total)},
	}, root)
	if err != nil {
		return fmt.Errorf("broadcast parameters: %w", err)
	}
	if result == nil || result.DType != layout.dtype.String() || len(result.Data) != len(payload) {
		return fmt.Errorf("%w: parameter broadcast returned an inconsistent payload", errs.ErrInvalidState)
	}
	if err := layout.applyValues(result.Data); err != nil {
		return fmt.Errorf("apply broadcast parameters: %w", err)
	}
	return nil
}

// Rank mengembalikan rank worker saat ini.
func (d *DDPTrainer) Rank() uint32 {
	return d.rank
}

// WorldSize mengembalikan jumlah worker dalam world.
func (d *DDPTrainer) WorldSize() uint32 {
	return d.worldSize
}

// Sampler mengembalikan distributed sampler yang digunakan.
func (d *DDPTrainer) Sampler() *DistributedSampler {
	return d.dist
}

// float32ToBits mengonversi float32 ke uint32 bit representation.
func float32ToBits(f float32) uint32 {
	return math.Float32bits(f)
}

// bitsToFloat32 mengonversi uint32 bit representation kembali ke float32.
func bitsToFloat32(b uint32) float32 {
	return math.Float32frombits(b)
}
