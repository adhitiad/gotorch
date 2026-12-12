// Package training menyediakan loop pelatihan, metrik, optimizer integration,
// checkpoint, dan training khusus untuk P8 (Training & Inference Runtime).
package training

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// mockPPOModel adalah modul sederhana untuk tes PPO dengan satu parameter.
type mockPPOModel struct {
	*nn.ModuleBase
	param *nn.Parameter
}

func newMockPPOModel(t *testing.T) *mockPPOModel {
	return newMockPPOModelNamed(t, "mock_ppo")
}

func newMockPPOModelNamed(t *testing.T, name string) *mockPPOModel {
	base, err := nn.NewModule(name)
	if err != nil {
		t.Fatalf("NewModule: %v", err)
	}
	val, err := tensor.From[float64]([]float64{0.5, -0.5, 1.0}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", val, true)
	if err != nil {
		val.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	val.Close()
	if err := base.RegisterParameter("w", param); err != nil {
		t.Fatalf("RegisterParameter: %v", err)
	}
	return &mockPPOModel{ModuleBase: base, param: param}
}

// PPOForwardFn untuk tes: mengembalikan logits acak dengan shape [1, seq, vocab].
func mockPPOForward(t *testing.T) PPOForwardFn {
	return func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
		if ctx == nil || ctx.Tape == nil {
			return nil, errs.ErrInvalidArgument
		}
		meta, err := inputIDs.Metadata()
		if err != nil {
			return nil, err
		}
		dims := meta.Shape().Dims()
		seqLen := dims[len(dims)-1]
		vocab := int64(8)
		logits := make([]float32, seqLen*vocab)
		for i := range logits {
			logits[i] = float32(rand.Float64()*2 - 1)
		}
		reshaped, err := tensor.NewTensor(dtype.Float32, int64(1), seqLen, vocab)
		if err != nil {
			return nil, err
		}
		if err := tensor.Write(reshaped, logits); err != nil {
			reshaped.Close()
			return nil, err
		}
		return ctx.Tape.NewVariable(reshaped, true)
	}
}

func TestPPOConfigValidate(t *testing.T) {
	c := DefaultPPOConfig()
	if err := c.Validate(); err != nil {
		t.Fatalf("default config valid: %v", err)
	}

	cases := []struct {
		name string
		cfg  PPOConfig
	}{
		{"zero epochs", PPOConfig{Epochs: 0, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10}},
		{"negative lr", PPOConfig{Epochs: 1, LearningRate: -0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10}},
		{"clip epsilon zero", PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0, Beta: 0.1, MaxSeqLength: 10}},
		{"clip epsilon >= 1", PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 1.0, Beta: 0.1, MaxSeqLength: 10}},
		{"negative beta", PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: -0.1, MaxSeqLength: 10}},
		{"zero max seq", PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 0}},
		{"negative value coef", PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10, ValueLossCoef: -1}},
		{"negative entropy coef", PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10, EntropyCoef: -1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.cfg.Validate(); err == nil {
				t.Fatalf("expected validation error for %s", tc.name)
			}
		})
	}
}

func TestNewPPOTrainerValidation(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	policy := newMockPPOModel(t)

	// Nil config.
	if _, err := NewPPOTrainer(nil, policy, opt, tape, ctx, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil config: %v", err)
	}

	// Nil policy model.
	if _, err := NewPPOTrainer(&PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10}, nil, opt, tape, ctx, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil policy model: %v", err)
	}

	// Nil optimizer.
	if _, err := NewPPOTrainer(&PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10}, policy, nil, tape, ctx, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil optimizer: %v", err)
	}

	// Nil tape.
	if _, err := NewPPOTrainer(&PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10}, policy, opt, nil, ctx, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil tape: %v", err)
	}

	// Nil context.
	if _, err := NewPPOTrainer(&PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10}, policy, opt, tape, nil, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context: %v", err)
	}

	// Nil policy fn.
	if _, err := NewPPOTrainer(&PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10}, policy, opt, tape, ctx, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil policy fn: %v", err)
	}

	// Zero numBatches.
	if _, err := NewPPOTrainer(&PPOConfig{Epochs: 1, LearningRate: 0.01, ClipEpsilon: 0.2, Beta: 0.1, MaxSeqLength: 10}, policy, opt, tape, ctx, mockPPOForward(t), nil, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero numBatches: %v", err)
	}
}

func TestPPOTrainBasic(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}

	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}

	policy := newMockPPOModel(t)
	fwd := mockPPOForward(t)

	cfg := DefaultPPOConfig()
	cfg.Epochs = 1
	cfg.LearningRate = 0.01
	cfg.ClipEpsilon = 0.2
	cfg.Beta = 0.1
	cfg.MaxSeqLength = 16
	cfg.GradientAccumulationSteps = 1

	trainer, err := NewPPOTrainer(&cfg, policy, opt, tape, ctx, fwd, nil, 2)
	if err != nil {
		t.Fatalf("NewPPOTrainer: %v", err)
	}

	samples := []PPOSample{
		{PromptIDs: []int64{1, 2}, ResponseIDs: []int64{3, 4}, Reward: 1.0},
		{PromptIDs: []int64{1, 2}, ResponseIDs: []int64{5, 6}, Reward: 0.0},
	}

	result, err := trainer.Train(context.Background(), samples)
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if result.EpochsCompleted != 1 {
		t.Fatalf("EpochsCompleted = %d, want 1", result.EpochsCompleted)
	}
	if len(result.EpochResults) == 0 || result.EpochResults[0].BatchCount != 2 {
		t.Fatalf("BatchCount = %d, want 2", result.EpochResults[0].BatchCount)
	}
	if result.FinalLoss != result.FinalLoss {
		t.Fatalf("FinalLoss = NaN")
	}
}

func TestPPOTrainContextCancellation(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	policy := newMockPPOModel(t)
	fwd := mockPPOForward(t)

	cfg := DefaultPPOConfig()
	cfg.Epochs = 3
	cfg.MaxSeqLength = 16

	trainer, err := NewPPOTrainer(&cfg, policy, opt, tape, ctx, fwd, nil, 2)
	if err != nil {
		t.Fatalf("NewPPOTrainer: %v", err)
	}

	cancelCtx, cancel := context.WithCancel(context.Background())
	cancel()

	samples := []PPOSample{
		{PromptIDs: []int64{1, 2}, ResponseIDs: []int64{3, 4}, Reward: 1.0},
	}

	result, err := trainer.Train(cancelCtx, samples)
	if err == nil {
		t.Fatal("expected context canceled error")
	}
	if result.EpochsCompleted != 0 {
		t.Fatalf("EpochsCompleted = %d, want 0", result.EpochsCompleted)
	}
}

func TestPPOTrainWithRefModel(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	policy := newMockPPOModel(t)
	ref := newMockPPOModel(t)
	fwd := mockPPOForward(t)
	refFwd := mockPPOForward(t)

	cfg := DefaultPPOConfig()
	cfg.Epochs = 1
	cfg.MaxSeqLength = 16

	trainer, err := NewPPOTrainerWithRef(&cfg, policy, ref, opt, tape, ctx, fwd, refFwd, nil, 2)
	if err != nil {
		t.Fatalf("NewPPOTrainerWithRef: %v", err)
	}

	samples := []PPOSample{
		{PromptIDs: []int64{1, 2}, ResponseIDs: []int64{3, 4}, Reward: 1.0},
	}

	result, err := trainer.Train(context.Background(), samples)
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if result.EpochsCompleted != 1 {
		t.Fatalf("EpochsCompleted = %d, want 1", result.EpochsCompleted)
	}
}

func TestPPOTrainWithValueModel(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	policy := newMockPPOModelNamed(t, "mock_ppo_policy")
	value := newMockPPOModelNamed(t, "mock_ppo_value")
	fwd := mockPPOForward(t)
	valueFwd := mockPPOForward(t)

	cfg := DefaultPPOConfig()
	cfg.Epochs = 1
	cfg.ValueLossCoef = 1.0
	cfg.MaxSeqLength = 16

	trainer, err := NewPPOTrainerWithValue(&cfg, policy, value, opt, tape, ctx, fwd, valueFwd, nil, 2)
	if err != nil {
		t.Fatalf("NewPPOTrainerWithValue: %v", err)
	}

	samples := []PPOSample{
		{PromptIDs: []int64{1, 2}, ResponseIDs: []int64{3, 4}, Reward: 1.0},
	}

	result, err := trainer.Train(context.Background(), samples)
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if result.EpochsCompleted != 1 {
		t.Fatalf("EpochsCompleted = %d, want 1", result.EpochsCompleted)
	}
}

func TestGradientClipperPPOIntegration(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, _ := nn.NewContext(tape)

	val, err := tensor.From[float64]([]float64{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", val, true)
	if err != nil {
		val.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	val.Close()

	variable, err := ctx.Variable(param)
	if err != nil {
		t.Fatalf("ctx.Variable: %v", err)
	}
	grad, err := tensor.From[float64]([]float64{3.0, 4.0, 5.0, 12.0}, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	if err := variable.SetGrad(grad); err != nil {
		t.Fatalf("SetGrad: %v", err)
	}

	params := []optim.Param{{Name: "w", Parameter: param}}

	clipper := NewGradientClipper(1.0)
	norm, scale, err := clipper.Clip(ctx, params)
	if err != nil {
		t.Fatalf("Clip: %v", err)
	}
	// Norma = sqrt(9+16+25+144) = sqrt(194) ≈ 13.93, scale = 1/13.93 ≈ 0.0718.
	if norm < 13.0 || norm > 15.0 {
		t.Fatalf("norm = %g, want around 13.93", norm)
	}
	if scale <= 0 {
		t.Fatalf("scale = %g, want positive", scale)
	}
}

func TestComputePPOGrad(t *testing.T) {
	logits := []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8}
	dims := []int64{1, 2, 4} // [batch=1, seq=2, vocab=4]
	ids := []int64{1, 2, 3}  // promptLen=1, target ids = [2, 3]
	grad := computePPOGrad(logits, dims, ids, 1, 1.0, 0, 0)
	if len(grad) != len(logits) {
		t.Fatalf("grad length = %d, want %d", len(grad), len(logits))
	}
}

func TestComputePolicyEntropy(t *testing.T) {
	logits := []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8}
	dims := []int64{1, 2, 4}
	// promptLen=1, idsLen=3: posisi yang dinilai adalah s=0
	// (seqLen=2 membatasi end ke 1), entropi baris pertama.
	entropy := computePolicyEntropy(logits, dims, 1, 3)
	if entropy < 0 {
		t.Fatalf("entropy = %g, want non-negative", entropy)
	}
	if entropy > math.Log(4) {
		t.Fatalf("entropy = %g, want <= log(4)=%g", entropy, math.Log(4))
	}
}
