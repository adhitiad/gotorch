package distributed

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/training"
)

// DDPStepResources adalah pasangan Tape dan Context yang dipakai untuk satu
// window gradient accumulation. Setiap optimizer step memakai resource baru
// sehingga nilai parameter terbaru ikut terlihat oleh forward berikutnya.
type DDPStepResources struct {
	Tape    *autograd.Tape
	Context *nn.Context
}

// DDPStepWithResourcesFn menjalankan forward dan backward pada resource yang
// disediakan trainer. Fungsi ini tidak boleh memanggil optimizer.Step; trainer
// melakukan sinkronisasi gradien lalu optimizer step setelah window selesai.
type DDPStepWithResourcesFn func(ctx context.Context, resources DDPStepResources, model nn.Module, sample DDPStepSample) (float64, error)

// NewDDPTrainerWithResources membuat trainer DDP yang membuka Tape dan Context
// baru untuk setiap window gradient accumulation. Factory harus mengembalikan
// resource baru yang belum dipakai.
func NewDDPTrainerWithResources(
	config *DDPConfig,
	model nn.Module,
	optimizer optim.Optimizer,
	resources func() (DDPStepResources, error),
	stepFn DDPStepWithResourcesFn,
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
	if resources == nil {
		return nil, fmt.Errorf("%w: step resources factory must not be nil", errs.ErrInvalidArgument)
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
		config:        config,
		model:         model,
		optimizer:     optimizer,
		stepWithRes:   stepFn,
		resourcesFn:   resources,
		ownsResources: true,
		dist:          dist,
		callback:      callback,
		accumSteps:    config.GradientAccumulationSteps,
		rank:          uint32(dist.Rank),
		worldSize:     worldSize,
		engine:        engine,
		gradSync:      gradSync,
		scaler:        scaler,
		clipper:       training.NewGradientClipper(config.GradientClipNorm),
	}, nil
}

func (d *DDPTrainer) acquireStepResources() (DDPStepResources, bool, error) {
	if d.resourcesFn == nil {
		return DDPStepResources{}, false, fmt.Errorf("%w: step resources factory is nil", errs.ErrInvalidArgument)
	}
	resources, err := d.resourcesFn()
	if err != nil {
		return DDPStepResources{}, false, fmt.Errorf("create step resources: %w", err)
	}
	if resources.Tape == nil || resources.Context == nil {
		if d.ownsResources && resources.Tape != nil {
			_ = resources.Tape.Close()
		}
		return DDPStepResources{}, false, fmt.Errorf("%w: step resources need both tape and context", errs.ErrInvalidArgument)
	}
	if resources.Context.Tape != resources.Tape {
		if d.ownsResources {
			_ = resources.Tape.Close()
		}
		return DDPStepResources{}, false, fmt.Errorf("%w: step context is bound to a different tape", errs.ErrInvalidState)
	}
	return resources, d.ownsResources, nil
}

func (d *DDPTrainer) runStep(ctx context.Context, resources DDPStepResources, sample DDPStepSample) (float64, error) {
	if d.stepWithRes != nil {
		return d.stepWithRes(ctx, resources, d.model, sample)
	}
	return d.stepFn(ctx, d.model, sample)
}

func (d *DDPTrainer) releaseStepResources(resources DDPStepResources, owned bool) {
	if owned {
		if resources.Tape != nil {
			_ = resources.Tape.Close()
		}
		return
	}
	if resources.Tape == nil || resources.Context == nil {
		return
	}
	variables := make([]*autograd.Variable, 0, len(d.model.Parameters()))
	for _, named := range d.model.Parameters() {
		variable, err := resources.Context.Variable(named.Parameter)
		if err == nil {
			variables = append(variables, variable)
		}
	}
	if len(variables) > 0 {
		_ = resources.Tape.ZeroGrad(variables...)
	}
}
