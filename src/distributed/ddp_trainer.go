// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/training"
)

// GradientWeighting menentukan cara gradien rank digabungkan pada
// sinkronisasi: rata-rata dunia (legacy), atau berbobot jumlah sampel/token
// aktual per rank pada window berjalan.
type GradientWeighting int

const (
	// GradientWeightingWorldAverage adalah semantik legacy: hasil all-reduce
	// dibagi world size (bila Averaging aktif) lalu PostScale akumulasi.
	GradientWeightingWorldAverage GradientWeighting = iota
	// GradientWeightingSamples membobotkan gradien tiap rank dengan jumlah
	// sampel window-nya terhadap total sampel semua rank.
	GradientWeightingSamples
	// GradientWeightingTokens membobotkan dengan jumlah token
	// (len(Input)+len(Target) per sampel pada window).
	GradientWeightingTokens
)

// String mengembalikan nama kanonik mode weighting.
func (w GradientWeighting) String() string {
	switch w {
	case GradientWeightingWorldAverage:
		return "world-average"
	case GradientWeightingSamples:
		return "samples"
	case GradientWeightingTokens:
		return "tokens"
	default:
		return "unknown"
	}
}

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
	// LossScale adalah skala loss awal dynamic loss scaling. StepFn yang
	// ingin menskalakan loss sebelum backward mengalikan loss-nya dengan
	// DDPTrainer.LossScaler().Scale(); trainer membagi gradien kembali
	// sebelum sinkronisasi dan melewatkan langkah bila ada gradien tak
	// hingga/NaN (disepakati semua rank).
	LossScale float64
	// LossScaleGrowthInterval adalah jumlah langkah finite beruntun sebelum
	// skala loss digandakan. Nol berarti training.DefaultLossScaleGrowthInterval.
	LossScaleGrowthInterval int
	// Averaging adalah apakah gradien dibagi dengan world size (rata-rata).
	// Hanya berlaku untuk GradientWeightingWorldAverage.
	Averaging bool
	// GradientWeighting menentukan penggabungan gradien antar rank. Nilai
	// nol (GradientWeightingWorldAverage) adalah semantik legacy.
	GradientWeighting GradientWeighting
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
		LossScaleGrowthInterval:   training.DefaultLossScaleGrowthInterval,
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
	if c.LossScale <= 0 || math.IsNaN(c.LossScale) || math.IsInf(c.LossScale, 0) {
		return fmt.Errorf("%w: loss scale must be positive and finite", errs.ErrInvalidArgument)
	}
	if c.LossScaleGrowthInterval < 0 {
		return fmt.Errorf("%w: loss scale growth interval must be non-negative", errs.ErrInvalidArgument)
	}
	switch c.GradientWeighting {
	case GradientWeightingWorldAverage, GradientWeightingSamples, GradientWeightingTokens:
	default:
		return fmt.Errorf("%w: unknown gradient weighting %d", errs.ErrInvalidArgument, int(c.GradientWeighting))
	}
	return nil
}

// synchronizerConfig menerjemahkan konfigurasi DDP ke konfigurasi
// GradientSynchronizer. Mode berbobot mematikan averaging/postscale sinkron
// karena pembobotan dilakukan trainer di sekitar sinkronisasi.
func (c *DDPConfig) synchronizerConfig() GradientSyncConfig {
	if c.GradientWeighting != GradientWeightingWorldAverage {
		return GradientSyncConfig{
			Averaging:             false,
			AllowMissingGradients: true,
			PostScale:             1,
		}
	}
	return GradientSyncConfig{
		Averaging:             c.Averaging,
		AllowMissingGradients: true,
		PostScale:             1 / float64(c.GradientAccumulationSteps),
	}
}

// collectiveIdentity adalah identitas world/rank yang dapat dilaporkan
// engine kolektif konkret untuk pencocokan dengan sampler terdistribusi.
type collectiveIdentity interface {
	WorldSize() uint32
	Rank() uint32
}

// validateDDPIdentity memvalidasi sampler (Verify) dan, bila engine
// melaporkan identitasnya, mencocokkan rank/world engine dengan sampler.
func validateDDPIdentity(dist *DistributedSampler, engine CollectiveExecutor) error {
	if err := dist.Verify(); err != nil {
		return err
	}
	if engine != nil {
		if identity, ok := engine.(collectiveIdentity); ok {
			if identity.WorldSize() != uint32(dist.WorldSize) || identity.Rank() != uint32(dist.Rank) {
				return fmt.Errorf("%w: collective engine identity (rank %d world %d) does not match sampler (rank %d world %d)",
					errs.ErrInvalidDistributedID, identity.Rank(), identity.WorldSize(), dist.Rank, dist.WorldSize)
			}
		}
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
// Menerima konteks, model, sample, dan mengembalikan loss. Bila dynamic
// loss scaling dipakai, stepFn mengalikan loss internalnya dengan
// DDPTrainer.LossScaler().Scale() sebelum backward; trainer membagi
// gradien kembali sebelum sinkronisasi.
type DDPStepFn func(ctx context.Context, model nn.Module, sample DDPStepSample) (float64, error)

// DDPStepSample adalah representasi sample untuk langkah pelatihan DDP.
type DDPStepSample struct {
	Input  []int64
	Target []int64
	Label  int64
}

// DDPTrainer adalah trainer data-parallel dengan sinkronisasi gradien
// menggunakan all-reduce. Cocok untuk CPU-first multi-process training.
//
// Semantik kolektif di trainer ini bersifat fail-fast: operasi kolektif
// tidak di-retry otomatis (nomor urut kolektif membuat retry tanpa
// koordinasi peer tidak aman). Kegagalan transport menggagalkan langkah
// berjalan; pemulihan dilakukan dengan memulai ulang dari checkpoint
// (lihat fault tolerance T7.7).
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
	accumSteps    int
	accumStep     int
	windowWeight  float64
	rank          uint32
	worldSize     uint32
	engine        CollectiveExecutor
	gradSync      *GradientSynchronizer
	scaler        *training.LossScaler
	clipper       *training.GradientClipper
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

	if err := validateDDPIdentity(dist, engine); err != nil {
		return nil, err
	}
	worldSize := uint32(dist.WorldSize)
	gradSync, err := NewGradientSynchronizer(engine, worldSize, config.synchronizerConfig())
	if err != nil {
		return nil, err
	}

	scaler, err := training.NewLossScaler(config.LossScale, config.LossScaleGrowthInterval)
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
		scaler:     scaler,
		clipper:    training.NewGradientClipper(config.GradientClipNorm),
	}, nil
}

// LossScaler mengembalikan dynamic loss scaler trainer (selalu non-nil
// untuk trainer hasil konstruktor). StepFn dapat memakainya untuk
// menskalakan loss sebelum backward.
func (d *DDPTrainer) LossScaler() *training.LossScaler {
	if d == nil {
		return nil
	}
	return d.scaler
}
