package training

import (
	"context"
	"errors"
	"math"
	"runtime"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func t34GlobalNorm(values map[string][]float32) float64 {
	sum := 0.0
	for _, row := range values {
		for _, v := range row {
			sum += float64(v) * float64(v)
		}
	}
	return math.Sqrt(sum)
}

func TestT34GradientClippingStepNorm(t *testing.T) {
	s1 := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4, 5}}
	model, tape, _ := t34GradientModel(t)
	init := t34SnapshotAll(t, model)
	grads := t34ManualGrads(t, model, tape, s1)
	norm := t34GlobalNorm(grads)
	clip := norm / 2
	const lr = 0.1
	final, _, _ := t34RunTrainerSamples(t, []SFTSample{s1}, 1, 1, lr, clip)
	delta := make(map[string][]float32, len(init))
	for name, initVals := range init {
		row := make([]float32, len(initVals))
		for i, v := range initVals {
			row[i] = final[name][i] - v
		}
		delta[name] = row
	}
	deltaNorm := t34GlobalNorm(delta)
	want := lr * clip
	t.Logf("grad norm=%g clip=%g delta norm=%g want=%g", norm, clip, deltaNorm, want)
	if math.Abs(deltaNorm-want) > 0.02*want {
		t.Fatalf("clip step norm=%g want %g (2%%)", deltaNorm, want)
	}
	if !(deltaNorm < lr*norm) {
		t.Fatal("clipping tidak mengurangi norma langkah")
	}
}

func TestT34FrozenParametersWithAdamClipAccum(t *testing.T) {
	model, tape, _ := t34GradientModel(t)
	frozen := make(map[string]bool)
	for _, named := range model.Parameters() {
		if strings.Contains(named.Name, ".layer0.") {
			if err := named.Parameter.SetRequiresGrad(false); err != nil {
				t.Fatal(err)
			}
			frozen[named.Name] = true
		}
	}
	if len(frozen) == 0 {
		t.Fatal("tidak ada parameter layer0 untuk dibekukan")
	}
	init := t34SnapshotAll(t, model)
	opt, err := optim.NewAdam(optim.AdamConfig{LearningRate: 0.03})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = opt.Close() }()
	cfg := SFTConfig{Epochs: 1, LearningRate: 0.03, MaxSeqLength: 16, GradientAccumulationSteps: 2, GradientClipNorm: 1e9}
	trainer := t34StepTrainer(t, model, tape, opt, cfg, 2)
	s1 := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4, 5}}
	s2 := SFTSample{InputIDs: []int64{3, 2, 1}, TargetIDs: []int64{6}}
	if _, err := trainer.Train(context.Background(), []SFTSample{s1, s2}); err != nil {
		t.Fatalf("Train frozen: %v", err)
	}
	final := t34SnapshotAll(t, model)
	changed := 0
	for name, initVals := range init {
		same := true
		for i := range initVals {
			if final[name][i] != initVals[i] {
				same = false
				break
			}
		}
		if frozen[name] && !same {
			t.Fatalf("parameter beku %s berubah", name)
		}
		if !frozen[name] && !same {
			changed++
		}
	}
	t.Logf("frozen=%d changed trainable=%d", len(frozen), changed)
	if changed == 0 {
		t.Fatal("tidak ada parameter trainable yang berubah")
	}
}

func TestT34ZeroGradClearsAndSecondStepMatchesManual(t *testing.T) {
	s1 := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4, 5}}
	const lr = 0.05
	final, trainer, _ := t34RunTrainerSamples(t, []SFTSample{s1}, 1, 2, lr, 0)
	for _, named := range trainer.model.Parameters() {
		if _, err := trainer.ctx.Gradient(named.Parameter); !errors.Is(err, errs.ErrNoGradient) {
			t.Fatalf("gradien %s tidak dibersihkan setelah step: err=%v", named.Name, err)
		}
	}

	model, tape, _ := t34GradientModel(t)
	init := t34SnapshotAll(t, model)
	g0 := t34ManualGrads(t, model, tape, s1)
	afterFirst := make(map[string][]float32, len(init))
	for name, initVals := range init {
		row := make([]float32, len(initVals))
		for i, v := range initVals {
			row[i] = v - float32(lr*float64(g0[name][i]))
		}
		afterFirst[name] = row
	}
	t34SetAllParams(t, model, afterFirst)
	g1 := t34ManualGrads(t, model, tape, s1)
	expected := make(map[string][]float32, len(init))
	for name, midVals := range afterFirst {
		row := make([]float32, len(midVals))
		for i, v := range midVals {
			row[i] = v - float32(lr*float64(g1[name][i]))
		}
		expected[name] = row
	}
	diff := t34MaxParamDiff(final, expected)
	t.Logf("two-step zero-grad reference maxdiff=%g", diff)
	if diff > 1e-4 {
		t.Fatalf("langkah kedua tidak cocok manual (zero-grad/ordering): diff=%g", diff)
	}
}

func TestT34NonFiniteTrainerStepUnchangedAndRecovers(t *testing.T) {
	model, tape, _ := t34GradientModel(t)
	init := t34SnapshotAll(t, model)
	calls := 0
	disabled := false
	forwardFn := func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
		calls++
		if !disabled && calls >= 2 {
			meta, err := inputIDs.Metadata()
			if err != nil {
				return nil, err
			}
			seq := meta.Shape().Dims()[1]
			values := make([]float32, seq*16)
			for i := range values {
				values[i] = float32(math.NaN())
			}
			out, err := tensor.From[float32](values, 1, seq, 16)
			if err != nil {
				return nil, err
			}
			return tape.NewVariable(out, true)
		}
		variable, err := tape.NewVariable(inputIDs, false)
		if err != nil {
			return nil, err
		}
		return model.Forward(ctx, variable, nil)
	}
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = opt.Close() }()
	cfg := SFTConfig{Epochs: 1, LearningRate: 0.05, MaxSeqLength: 16, GradientAccumulationSteps: 2}
	trainer, err := NewSFTTrainer(&cfg, model, opt, tape, ctx, forwardFn, nil, 2)
	if err != nil {
		t.Fatal(err)
	}
	s1 := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4, 5}}
	s2 := SFTSample{InputIDs: []int64{3, 2, 1}, TargetIDs: []int64{6}}
	if _, err := trainer.Train(context.Background(), []SFTSample{s1, s2}); !errors.Is(err, errs.ErrNonFiniteGradient) {
		t.Fatalf("NaN train err=%v, want ErrNonFiniteGradient", err)
	}
	if diff := t34MaxParamDiff(t34SnapshotAll(t, model), init); diff != 0 {
		t.Fatalf("parameter berubah oleh langkah NaN: diff=%g", diff)
	}
	if trainer.accumStep != 0 || trainer.accumTokens != 0 {
		t.Fatalf("state akumulasi tidak dibuang: step=%d tokens=%d", trainer.accumStep, trainer.accumTokens)
	}
	for _, named := range model.Parameters() {
		if _, err := trainer.ctx.Gradient(named.Parameter); !errors.Is(err, errs.ErrNoGradient) {
			t.Fatalf("gradien parsial %s tidak dibuang setelah kegagalan: %v", named.Name, err)
		}
	}

	disabled = true
	if _, err := trainer.Train(context.Background(), []SFTSample{s1, s2}); err != nil {
		t.Fatalf("Train recovery: %v", err)
	}
	recovered := t34SnapshotAll(t, model)
	reference, _, _ := t34RunTrainerSamples(t, []SFTSample{s1, s2}, 2, 1, 0.05, 0)
	diff := t34MaxParamDiff(recovered, reference)
	t.Logf("recovery vs fresh reference maxdiff=%g", diff)
	if diff > 1e-6 {
		t.Fatalf("recovery tidak bersih: diff=%g", diff)
	}
}

func TestT34StepMemoryRecording(t *testing.T) {
	model, tape, _ := t34GradientModel(t)
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = opt.Close() }()
	cfg := SFTConfig{Epochs: 4, LearningRate: 0.05, MaxSeqLength: 16, GradientAccumulationSteps: 1}
	trainer := t34StepTrainer(t, model, tape, opt, cfg, 1)
	s1 := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4, 5}}

	runtime.GC()
	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	nodesBefore := tape.NodeCount()
	if _, err := trainer.Train(context.Background(), []SFTSample{s1}); err != nil {
		t.Fatal(err)
	}
	var after runtime.MemStats
	runtime.ReadMemStats(&after)
	nodesDelta := tape.NodeCount() - nodesBefore
	allocDelta := after.TotalAlloc - before.TotalAlloc
	mallocDelta := after.Mallocs - before.Mallocs
	t.Logf("4 steps: tape nodes +%d (%d/step), TotalAlloc +%d B (%d B/step), mallocs +%d (%d/step), HeapAlloc delta=%d B",
		nodesDelta, nodesDelta/4, allocDelta, allocDelta/4, mallocDelta, mallocDelta/4, int64(after.HeapAlloc)-int64(before.HeapAlloc))
	if nodesDelta <= 0 {
		t.Fatal("tape NodeCount tidak tumbuh (pengukuran tidak valid)")
	}
	if allocDelta == 0 {
		t.Fatal("TotalAlloc tidak berubah (pengukuran tidak valid)")
	}
}
