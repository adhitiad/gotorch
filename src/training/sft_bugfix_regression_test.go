package training

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Batch dengan left-padding atau attention berlubang harus ditolak:
// hanya padding kanan (1...10...0) yang bermakna untuk SFT kausal.
func TestT34BugLeftPaddedAndHoleBatchesRejected(t *testing.T) {
	ignore := data.LabelIgnoreIndex
	cases := []struct {
		name      string
		attention []int64
	}{
		{"left padding", []int64{0, 1, 1}},
		{"hole", []int64{1, 0, 1}},
	}
	for _, tc := range cases {
		_, err := NewSFTBatch(
			[][]int64{{9, 3, 5}},
			[][]int64{{ignore, ignore, 5}},
			[][]int64{tc.attention},
		)
		if err == nil {
			t.Fatalf("%s: batch diterima, want penolakan", tc.name)
		}
	}
}

func TestT34BugCollectHoleAttentionRejected(t *testing.T) {
	ignore := data.LabelIgnoreIndex
	sample, err := data.NewSample(map[string]any{
		"input_ids": []int64{10, 99, 12, 13},
		// Label pada posisi padding (99) sama dengan input-nya, sehingga
		// tanpa validasi pola attention ia lolos sebagai target pertama.
		"labels":         []int64{ignore, 99, 12, 13},
		"attention_mask": []int64{1, 0, 1, 1},
		"prompt_len":     int64(1),
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = CollectSFTSamples(context.Background(), newLabeledSFTLoader(t, []data.Sample{sample}))
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("hole attention err=%v, want ErrInvalidArgument", err)
	}
}

func TestT34BugEvaluateHoleAttentionRejected(t *testing.T) {
	ignore := data.LabelIgnoreIndex
	sample, err := data.NewSample(map[string]any{
		"input_ids":      []int64{1, 2, 3, 4},
		"labels":         []int64{ignore, ignore, 3, 4},
		"attention_mask": []int64{1, 0, 1, 1},
		"prompt_len":     int64(2),
	})
	if err != nil {
		t.Fatal(err)
	}
	loader := newLabeledSFTLoader(t, []data.Sample{sample})
	cfg, modelCfg := transformerTestConfig(1, 7)
	recipe, err := NewTransformerRecipe(cfg, modelCfg, loader, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = recipe.Close() }()
	if _, err := recipe.Evaluate(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Evaluate hole attention err=%v, want ErrInvalidArgument", err)
	}
}

func TestT34BugTrainPrevalidatesLengths(t *testing.T) {
	model, tape, _ := t34GradientModel(t)
	init := t34SnapshotAll(t, model)
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = opt.Close() }()
	cfg := SFTConfig{Epochs: 1, LearningRate: 0.05, MaxSeqLength: 16, GradientAccumulationSteps: 1}
	trainer := t34StepTrainer(t, model, tape, opt, cfg, 2)
	good := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4}}
	overlong := SFTSample{
		InputIDs:  []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17},
		TargetIDs: []int64{4},
	}
	if _, err := trainer.Train(context.Background(), []SFTSample{good, overlong}); err == nil {
		t.Fatal("sampel overlong diterima")
	}
	if diff := t34MaxParamDiff(t34SnapshotAll(t, model), init); diff != 0 {
		t.Fatalf("parameter berubah sebelum validasi overlong (partial training): diff=%g", diff)
	}
}

func TestT34BugConcurrentTrainRejected(t *testing.T) {
	model, tape, _ := t34GradientModel(t)
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = opt.Close() }()
	release := make(chan struct{})
	started := make(chan struct{})
	var once sync.Once
	callback := CallbackFunc(func(ctx context.Context, hook string, args ...any) error {
		if hook == "OnTrainStart" {
			once.Do(func() { close(started) })
			<-release
		}
		return nil
	})
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	cfg := SFTConfig{Epochs: 1, LearningRate: 0.05, MaxSeqLength: 16, GradientAccumulationSteps: 1}
	realForward := func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
		variable, err := tape.NewVariable(inputIDs, false)
		if err != nil {
			return nil, err
		}
		return model.Forward(ctx, variable, nil)
	}
	realTrainer, err := NewSFTTrainer(&cfg, model, opt, tape, ctx, realForward, callback, 1)
	if err != nil {
		t.Fatal(err)
	}
	sample := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4, 5}}
	firstDone := make(chan error, 1)
	go func() {
		_, err := realTrainer.Train(context.Background(), []SFTSample{sample})
		firstDone <- err
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		close(release)
		t.Fatal("train pertama tidak mencapai OnTrainStart")
	}
	secondDone := make(chan error, 1)
	go func() {
		_, err := realTrainer.Train(context.Background(), []SFTSample{sample})
		secondDone <- err
	}()
	select {
	case err := <-secondDone:
		if !errors.Is(err, errs.ErrInvalidState) {
			close(release)
			t.Fatalf("train konkuren err=%v, want ErrInvalidState", err)
		}
	case <-time.After(5 * time.Second):
		close(release)
		t.Fatal("train konkuren kedua tidak ditolak segera (guard tidak ada)")
	}
	close(release)
	if err := <-firstDone; err != nil {
		t.Fatalf("train pertama: %v", err)
	}
}
