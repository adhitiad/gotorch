package training

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// sftTestModule adalah modul sederhana untuk pengujian SFT.
type sftTestModule struct {
	weight *nn.Parameter
}

var _ nn.Module = (*sftTestModule)(nil)

func (m *sftTestModule) Name() string { return "sftTestModule" }
func (m *sftTestModule) Parameters() []nn.NamedParameter {
	if m.weight == nil {
		return nil
	}
	return []nn.NamedParameter{{Name: "weight", Parameter: m.weight}}
}
func (m *sftTestModule) Buffers() []nn.NamedBuffer { return nil }
func (m *sftTestModule) Train(enabled bool)        {}
func (m *sftTestModule) IsTraining() bool          { return true }
func (m *sftTestModule) Close() error              { return nil }

// TestSFTConfigValidate menguji validasi konfigurasi SFT.
func TestSFTConfigValidate(t *testing.T) {
	// Valid
	if err := DefaultSFTConfig().Validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}

	// Epochs <= 0
	cfg := DefaultSFTConfig()
	cfg.Epochs = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero epochs should be rejected")
	}

	// LearningRate <= 0
	cfg = DefaultSFTConfig()
	cfg.LearningRate = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero learning rate should be rejected")
	}

	// GradientAccumulationSteps <= 0
	cfg = DefaultSFTConfig()
	cfg.GradientAccumulationSteps = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero gradient accumulation steps should be rejected")
	}

	// MaxSeqLength <= 0
	cfg = DefaultSFTConfig()
	cfg.MaxSeqLength = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero max seq length should be rejected")
	}
}

// TestNewSFTTrainerValidation menguji validasi konstruktor SFTTrainer.
func TestNewSFTTrainerValidation(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}

	model := &sftTestModule{}
	w, err := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	model.weight, _ = nn.NewParameter("weight", w, true)

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	_ = optim.Parameters(model)

	// Nil config
	if _, err := NewSFTTrainer(nil, model, opt, tape, ctx, nil, nil, 1); err == nil {
		t.Fatal("nil config should be rejected")
	}

	// Nil model
	if _, err := NewSFTTrainer(&SFTConfig{}, nil, opt, tape, ctx, nil, nil, 1); err == nil {
		t.Fatal("nil model should be rejected")
	}

	// Nil optimizer
	if _, err := NewSFTTrainer(&SFTConfig{}, model, nil, tape, ctx, nil, nil, 1); err == nil {
		t.Fatal("nil optimizer should be rejected")
	}

	// Nil forward function
	if _, err := NewSFTTrainer(&SFTConfig{}, model, opt, tape, ctx, nil, nil, 1); err == nil {
		t.Fatal("nil forward function should be rejected")
	}

	// Zero numBatches
	if _, err := NewSFTTrainer(&SFTConfig{}, model, opt, tape, ctx, func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) {
		return nil, nil
	}, nil, 0); err == nil {
		t.Fatal("zero numBatches should be rejected")
	}
}

// TestSFTTrainBasicDisconnectedForwardRejected menguji loop pelatihan
// SFT dasar sekaligus penolakan T34.2: forward fixture yang terputus dari
// parameter harus ditolak sebelum optimizer step, bukan dilaporkan
// sukses dengan gradien kosong.
func TestSFTTrainBasicDisconnectedForwardRejected(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}

	model := &sftTestModule{}
	w, err := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	model.weight, _ = nn.NewParameter("weight", w, true)

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	_ = optim.Parameters(model)

	forwardFn := func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
		_ = inputIDs

		// Forward fixture terputus: leaf logits [1, seq=4, vocab=8]
		// sekuens sampel, tanpa hubungan ke parameter. Test ini hanya
		// membuktikan plumbing loop; bukti aliran gradien ke parameter
		// ada di test T34.2 (sft_gradient_flow_test.go).
		out, err := tensor.NewTensor(dtype.Float32, int64(1), int64(4), int64(8))
		if err != nil {
			return nil, err
		}
		if err := tensor.Write(out, make([]float32, 32)); err != nil {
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

	trainer, err := NewSFTTrainer(
		&SFTConfig{Epochs: 1, LearningRate: 0.01, MaxSeqLength: 10, GradientAccumulationSteps: 1},
		model,
		opt,
		tape,
		ctx,
		forwardFn,
		nil,
		1,
	)
	if err != nil {
		t.Fatalf("NewSFTTrainer: %v", err)
	}

	samples := []SFTSample{
		{InputIDs: []int64{1, 2}, TargetIDs: []int64{3, 4}},
	}

	result, err := trainer.Train(context.Background(), samples)
	if !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("Train disconnected err=%v result=%+v, want ErrNoGradient", err, result)
	}
}

// TestSFTTrainerNilReceiver menguji metode dengan receiver nil.
func TestSFTTrainerNilReceiver(t *testing.T) {
	var st *SFTTrainer
	if _, err := st.Train(context.Background(), nil); err == nil {
		t.Fatal("nil receiver Train should be rejected")
	}
}

// TestSFTSample menguji struktur SFTSample.
func TestSFTSample(t *testing.T) {
	s := SFTSample{
		InputIDs:  []int64{1, 2, 3},
		TargetIDs: []int64{4, 5},
	}
	if len(s.InputIDs) != 3 {
		t.Fatalf("InputIDs length = %d, want 3", len(s.InputIDs))
	}
	if len(s.TargetIDs) != 2 {
		t.Fatalf("TargetIDs length = %d, want 2", len(s.TargetIDs))
	}
}
