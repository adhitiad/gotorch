package training

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDPOSConfigValidate menguji validasi konfigurasi DPO.
func TestDPOSConfigValidate(t *testing.T) {
	// Valid
	if err := DefaultDPOSConfig().Validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}

	// Epochs <= 0
	cfg := DefaultDPOSConfig()
	cfg.Epochs = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero epochs should be rejected")
	}

	// LearningRate <= 0
	cfg = DefaultDPOSConfig()
	cfg.LearningRate = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero learning rate should be rejected")
	}

	// Beta <= 0
	cfg = DefaultDPOSConfig()
	cfg.Beta = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero beta should be rejected")
	}

	// MaxSeqLength <= 0
	cfg = DefaultDPOSConfig()
	cfg.MaxSeqLength = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero max seq length should be rejected")
	}

	// GradientAccumulationSteps <= 0
	cfg = DefaultDPOSConfig()
	cfg.GradientAccumulationSteps = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero gradient accumulation steps should be rejected")
	}
}

// TestNewDPOTrainerValidation menguji validasi konstruktor DPOTrainer.
func TestNewDPOTrainerValidation(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}

	policyModel := &sftTestModule{}
	w, err := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	policyModel.weight, _ = nn.NewParameter("weight", w, true)

	refModel := &sftTestModule{}
	w2, err := tensor.From[float32]([]float32{0.5, 0.5}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	refModel.weight, _ = nn.NewParameter("weight", w2, true)

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})

	// Nil config
	if _, err := NewDPOTrainer(nil, policyModel, refModel, opt, tape, ctx, nil, nil, nil, 1); err == nil {
		t.Fatal("nil config should be rejected")
	}

	// Nil policy model
	if _, err := NewDPOTrainer(&DPOSConfig{}, nil, refModel, opt, tape, ctx, nil, nil, nil, 1); err == nil {
		t.Fatal("nil policy model should be rejected")
	}

	// Nil ref model
	if _, err := NewDPOTrainer(&DPOSConfig{}, policyModel, nil, opt, tape, ctx, func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) { return nil, nil }, func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) { return nil, nil }, nil, 1); err == nil {
		t.Fatal("nil ref model should be rejected")
	}

	// Nil optimizer
	if _, err := NewDPOTrainer(&DPOSConfig{}, policyModel, refModel, nil, tape, ctx, func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) { return nil, nil }, func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) { return nil, nil }, nil, 1); err == nil {
		t.Fatal("nil optimizer should be rejected")
	}

	// Nil policy forward function
	if _, err := NewDPOTrainer(&DPOSConfig{}, policyModel, refModel, opt, tape, ctx, nil, func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) { return nil, nil }, nil, 1); err == nil {
		t.Fatal("nil policy forward function should be rejected")
	}

	// Nil ref forward function
	if _, err := NewDPOTrainer(&DPOSConfig{}, policyModel, refModel, opt, tape, ctx, func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) { return nil, nil }, nil, nil, 1); err == nil {
		t.Fatal("nil ref forward function should be rejected")
	}

	// Zero numBatches
	if _, err := NewDPOTrainer(&DPOSConfig{}, policyModel, refModel, opt, tape, ctx, func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) {
		return nil, nil
	}, func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) {
		return nil, nil
	}, nil, 0); err == nil {
		t.Fatal("zero numBatches should be rejected")
	}
}

// TestDPOTrainBasic menguji loop pelatihan DPO dasar.
func TestDPOTrainBasic(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}

	policyModel := &sftTestModule{}
	w, err := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	policyModel.weight, _ = nn.NewParameter("weight", w, true)

	refModel := &sftTestModule{}
	w2, err := tensor.From[float32]([]float32{0.5, 0.5}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	refModel.weight, _ = nn.NewParameter("weight", w2, true)

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})

	makeLogitsFn := func(pattern []float32) func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) {
		return func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
			meta, err := inputIDs.Metadata()
			if err != nil {
				return nil, err
			}
			seqLen := meta.Shape().Dims()[1]
			data := make([]float32, 0, seqLen*int64(len(pattern)))
			for s := int64(0); s < seqLen; s++ {
				data = append(data, pattern...)
			}
			out, err := tensor.NewTensor(dtype.Float32, int64(1), seqLen, int64(len(pattern)))
			if err != nil {
				return nil, err
			}
			if err := tensor.Write(out, data); err != nil {
				_ = out.Close()
				return nil, err
			}
			outVar, err := tape.NewVariable(out, true)
			if err != nil {
				_ = out.Close()
				return nil, err
			}
			return outVar, nil
		}
	}
	forwardFn := makeLogitsFn([]float32{1.0, 0.0, 0.0, 0.0})
	refForwardFn := makeLogitsFn([]float32{0.0, 1.0, 0.0, 0.0})

	trainer, err := NewDPOTrainer(
		&DPOSConfig{Epochs: 1, LearningRate: 0.01, Beta: 0.1, MaxSeqLength: 10, GradientAccumulationSteps: 1},
		policyModel,
		refModel,
		opt,
		tape,
		ctx,
		forwardFn,
		refForwardFn,
		nil,
		1,
	)
	if err != nil {
		t.Fatalf("NewDPOTrainer: %v", err)
	}

	samples := []DPOSample{
		{PromptIDs: []int64{1}, ChosenIDs: []int64{2}, RejectedIDs: []int64{3}},
	}

	result, err := trainer.Train(context.Background(), samples)
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if result.EpochsCompleted != 1 {
		t.Fatalf("EpochsCompleted = %d, want 1", result.EpochsCompleted)
	}
}

// TestDPOTrainerNilReceiver menguji metode dengan receiver nil.
func TestDPOTrainerNilReceiver(t *testing.T) {
	var dt *DPOTrainer
	if _, err := dt.Train(context.Background(), nil); err == nil {
		t.Fatal("nil receiver Train should be rejected")
	}
}

// TestDPOSample menguji struktur DPOSample.
func TestDPOSample(t *testing.T) {
	s := DPOSample{
		PromptIDs:   []int64{1, 2},
		ChosenIDs:   []int64{3, 4},
		RejectedIDs: []int64{5, 6},
	}
	if len(s.PromptIDs) != 2 {
		t.Fatalf("PromptIDs length = %d, want 2", len(s.PromptIDs))
	}
	if len(s.ChosenIDs) != 2 {
		t.Fatalf("ChosenIDs length = %d, want 2", len(s.ChosenIDs))
	}
	if len(s.RejectedIDs) != 2 {
		t.Fatalf("RejectedIDs length = %d, want 2", len(s.RejectedIDs))
	}
}

// TestDPOSConfigDefaults menguji nilai default konfigurasi DPO.
func TestDPOSConfigDefaults(t *testing.T) {
	cfg := DefaultDPOSConfig()
	if cfg.Epochs != 1 {
		t.Fatalf("Epochs = %d, want 1", cfg.Epochs)
	}
	if cfg.LearningRate != 1e-4 {
		t.Fatalf("LearningRate = %g, want 1e-4", cfg.LearningRate)
	}
	if cfg.Beta != 0.1 {
		t.Fatalf("Beta = %g, want 0.1", cfg.Beta)
	}
	if cfg.MaxSeqLength != 2048 {
		t.Fatalf("MaxSeqLength = %d, want 2048", cfg.MaxSeqLength)
	}
	if cfg.GradientAccumulationSteps != 1 {
		t.Fatalf("GradientAccumulationSteps = %d, want 1", cfg.GradientAccumulationSteps)
	}
	if cfg.GradientClipNorm != 0 {
		t.Fatalf("GradientClipNorm = %g, want 0", cfg.GradientClipNorm)
	}
}
