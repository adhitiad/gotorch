package distributed

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ddpScalerRig membangun DDPTrainer satu proses (world size 1) dengan satu
// parameter float64 yang gradiennya disuntikkan stepFn secara langsung ke
// context yang sama dengan trainer.
type ddpScalerRig struct {
	tape     *autograd.Tape
	ctx      *nn.Context
	param    *nn.Parameter
	model    nn.Module
	opt      *optim.SGD
	sampler  *DistributedSampler
	config   DDPConfig
	paramPos float64
}

func newDDPScalerRig(t *testing.T) *ddpScalerRig {
	t.Helper()
	tape := autograd.NewTape()
	t.Cleanup(func() { _ = tape.Close() })
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	value, err := tensor.From[float64]([]float64{5}, 1)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", value, true)
	if err != nil {
		value.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	value.Close()
	t.Cleanup(func() { _ = param.Close() })

	model, err := nn.NewModule("m")
	if err != nil {
		t.Fatalf("NewModule: %v", err)
	}
	t.Cleanup(func() { _ = model.Close() })
	if err := model.RegisterParameter("w", param); err != nil {
		t.Fatalf("RegisterParameter: %v", err)
	}

	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	t.Cleanup(func() { _ = opt.Close() })

	sampler, err := NewDistributedSampler(1, 0, 2, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}

	config := DefaultDDPConfig()
	config.LossScale = 2
	config.LossScaleGrowthInterval = 100

	return &ddpScalerRig{tape: tape, ctx: ctx, param: param, model: model, opt: opt, sampler: sampler, config: config, paramPos: 5}
}

func (r *ddpScalerRig) setGrad(t *testing.T, values ...float64) {
	t.Helper()
	variable, err := r.ctx.Variable(r.param)
	if err != nil {
		t.Fatalf("Variable: %v", err)
	}
	grad, err := tensor.From[float64](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor grad: %v", err)
	}
	if err := variable.SetGrad(grad); err != nil {
		grad.Close()
		t.Fatalf("SetGrad: %v", err)
	}
}

func (r *ddpScalerRig) paramValue(t *testing.T) float64 {
	t.Helper()
	values, err := tensor.Read[float64](r.param.Value())
	if err != nil {
		t.Fatalf("Read param: %v", err)
	}
	return values[0]
}

func TestDDPTrainerLossScalerSkipsNonFiniteStep(t *testing.T) {
	rig := newDDPScalerRig(t)
	calls := 0
	stepFn := func(ctx context.Context, model nn.Module, sample DDPStepSample) (float64, error) {
		calls++
		if calls == 1 {
			rig.setGrad(t, math.Inf(1))
		} else {
			rig.setGrad(t, 2)
		}
		return 0.5, nil
	}

	trainer, err := NewDDPTrainer(&rig.config, rig.model, rig.opt, rig.tape, rig.ctx, stepFn, rig.sampler, nil, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainer: %v", err)
	}
	if trainer.LossScaler() == nil || trainer.LossScaler().Scale() != 2 {
		t.Fatalf("skala awal = %v, want 2", trainer.LossScaler())
	}

	if _, err := trainer.Train(context.Background(), []DDPSample{{}, {}}); err != nil {
		t.Fatalf("Train: %v", err)
	}
	if calls != 2 {
		t.Fatalf("stepFn terpanggil %d kali, want 2", calls)
	}
	// Batch pertama (Inf) dilewati; batch kedua melangkah dengan gradien
	// ter-unscale oleh skala yang sudah dikecilkan (2 -> 1): 5 - 2 = 3.
	if got := rig.paramValue(t); got != 3 {
		t.Fatalf("parameter setelah skip+langkah = %g, want 3", got)
	}
	if trainer.LossScaler().Scale() != 1 {
		t.Fatalf("skala setelah backoff = %g, want 1", trainer.LossScaler().Scale())
	}
}

func TestDDPTrainerLossScalerUnscalesFiniteStep(t *testing.T) {
	rig := newDDPScalerRig(t)
	// StepFn meniru loss yang diskalakan: gradien mentah 4 = gradien sejati
	// 2 dikali skala 2. Trainer harus membagi kembali sebelum melangkah.
	stepFn := func(ctx context.Context, model nn.Module, sample DDPStepSample) (float64, error) {
		rig.setGrad(t, 4)
		return 0.5, nil
	}
	// Sampler dua sampel tetapi kita hanya memeriksa satu langkah pertama
	// lewat dua batch identik: total delta = -2 per batch.
	trainer, err := NewDDPTrainer(&rig.config, rig.model, rig.opt, rig.tape, rig.ctx, stepFn, rig.sampler, nil, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainer: %v", err)
	}
	if _, err := trainer.Train(context.Background(), []DDPSample{{}}); err != nil {
		t.Fatalf("Train: %v", err)
	}
	if got := rig.paramValue(t); got != 1 {
		t.Fatalf("parameter setelah dua langkah ter-unscale = %g, want 1 (5 - 2 - 2)", got)
	}
}
