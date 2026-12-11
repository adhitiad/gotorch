package training

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestSFTTrainerExtraParametersValidation mempin kontrak opsi
// parameter ekstra (TASK_35 T35.2): duplikat terhadap model atau
// antar-ekstra ditolak konstruktor, dan himpunan gabungan muncul di
// getParameters dengan parameter model lebih dulu.
func TestSFTTrainerExtraParametersValidation(t *testing.T) {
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
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		t.Fatal(err)
	}
	defer opt.Close()
	forwardFn := SFTForwardFn(func(*nn.Context, *tensor.Tensor) (*autograd.Variable, error) {
		return nil, nil
	})
	cfg := &SFTConfig{Epochs: 1, LearningRate: 0.01, MaxSeqLength: 10, GradientAccumulationSteps: 1}

	extraTensor, err := tensor.From[float32]([]float32{0.5}, 1)
	if err != nil {
		t.Fatal(err)
	}
	extra, err := nn.NewParameter("extra", extraTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	defer extra.Close()

	// Parameter yang sama dengan parameter model ditolak.
	if _, err := NewSFTTrainer(cfg, model, opt, tape, ctx, forwardFn, nil, 1,
		WithExtraTrainableParameters([]optim.Param{{Name: "weight", Parameter: model.weight}})); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("extra = parameter model: %v, want ErrInvalidArgument", err)
	}
	// Nama duplikat antar-ekstra ditolak.
	if _, err := NewSFTTrainer(cfg, model, opt, tape, ctx, forwardFn, nil, 1,
		WithExtraTrainableParameters([]optim.Param{
			{Name: "extra", Parameter: extra},
			{Name: "extra", Parameter: extra},
		})); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("extra duplikat: %v, want ErrInvalidArgument", err)
	}
	// Parameter nil dan nama kosong ditolak.
	if _, err := NewSFTTrainer(cfg, model, opt, tape, ctx, forwardFn, nil, 1,
		WithExtraTrainableParameters([]optim.Param{{Name: "x"}})); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("extra nil: %v, want ErrInvalidArgument", err)
	}
	if _, err := NewSFTTrainer(cfg, model, opt, tape, ctx, forwardFn, nil, 1,
		WithExtraTrainableParameters([]optim.Param{{Name: "", Parameter: extra}})); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("extra tanpa nama: %v, want ErrInvalidArgument", err)
	}

	trainer, err := NewSFTTrainer(cfg, model, opt, tape, ctx, forwardFn, nil, 1,
		WithExtraTrainableParameters([]optim.Param{{Name: "extra", Parameter: extra}}))
	if err != nil {
		t.Fatalf("extra valid ditolak: %v", err)
	}
	params := trainer.getParameters()
	if len(params) != 2 || params[0].Name != "weight" || params[1].Name != "extra" {
		t.Fatalf("getParameters = %+v, want [weight extra]", params)
	}
	if params[1].Parameter != extra {
		t.Fatal("parameter ekstra harus borrowed apa adanya")
	}
}
