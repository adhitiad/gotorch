package training

import (
	"context"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func t34GradientModel(t *testing.T) (*transformer.DecoderOnlyModel, *autograd.Tape, *nn.Context) {
	t.Helper()
	desc, ok := transformer.LookupArchitecture("decoder-only", transformer.ArchitectureVersion)
	if !ok {
		t.Fatal("decoder-only architecture not found")
	}
	model, err := transformer.NewDecoderOnlyModel("lm", desc, transformer.ModelConfig{
		VocabularySize: 16, HiddenDim: 16, Layers: 2, QueryHeads: 2, KeyValueHeads: 1,
		HeadDim: 8, IntermediateDim: 32, MaxSeqLen: 16, DType: dtype.Float32,
		RNG: rand.New(rand.NewSource(7)),
	})
	if err != nil {
		t.Fatal(err)
	}
	tape := autograd.NewTape()
	if err := nn.RegisterOperations(tape); err != nil {
		model.Close()
		tape.Close()
		t.Fatal(err)
	}
	ctx, err := nn.NewContext(tape)
	if err != nil {
		model.Close()
		tape.Close()
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = model.Close() })
	t.Cleanup(func() { _ = tape.Close() })
	return model, tape, ctx
}

func t34ForwardLoss(t *testing.T, model *transformer.DecoderOnlyModel, tape *autograd.Tape, tokens []int64, batch, seq int, paddingMask []int64, labels []int64) (*nn.Context, *autograd.Variable, float64, []float32, []int64) {
	t.Helper()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	inputTensor, err := tensor.From[int64](tokens, int64(batch), int64(seq))
	if err != nil {
		t.Fatal(err)
	}
	inputVar, err := tape.NewVariable(inputTensor, false)
	_ = inputTensor.Close()
	if err != nil {
		t.Fatal(err)
	}
	logitsVar, err := model.Forward(ctx, inputVar, paddingMask)
	if err != nil {
		t.Fatal(err)
	}
	logitsTensor, err := logitsVar.Value()
	if err != nil {
		t.Fatal(err)
	}
	metadata, err := logitsTensor.Metadata()
	if err != nil {
		_ = logitsTensor.Close()
		t.Fatal(err)
	}
	dims := metadata.Shape().Dims()
	values, err := tensor.Read[float32](logitsTensor)
	_ = logitsTensor.Close()
	if err != nil {
		t.Fatal(err)
	}
	loss, grad, _, err := computeCausalCrossEntropyLoss(values, dims, labels)
	if err != nil {
		t.Fatal(err)
	}
	return ctx, logitsVar, loss, grad, dims
}

func t34ParamBySuffix(t *testing.T, model *transformer.DecoderOnlyModel, suffix string) (string, *nn.Parameter) {
	t.Helper()
	for _, named := range model.Parameters() {
		if strings.HasSuffix(named.Name, suffix) {
			return named.Name, named.Parameter
		}
	}
	names := make([]string, 0)
	for _, named := range model.Parameters() {
		names = append(names, named.Name)
	}
	t.Fatalf("parameter %q tidak ditemukan; tersedia %v", suffix, names)
	return "", nil
}

func TestT34GradientFlowThroughDecoder(t *testing.T) {
	model, tape, _ := t34GradientModel(t)
	ignore := data.LabelIgnoreIndex
	tokens := []int64{1, 2, 3, 4, 5, 6, 7, 8, 0, 0}
	paddingMask := []int64{1, 1, 1, 1, 1, 1, 1, 1, 0, 0}
	labels := []int64{ignore, ignore, ignore, 4, 5, ignore, ignore, 8, ignore, ignore}
	ctx, logitsVar, loss, grad, dims := t34ForwardLoss(t, model, tape, tokens, 2, 5, paddingMask, labels)
	if len(dims) != 3 || dims[0] != 2 || dims[1] != 5 || dims[2] != 16 {
		t.Fatalf("logits dims=%v, want [2 5 16]", dims)
	}
	if !(loss > 0) || math.IsNaN(loss) || math.IsInf(loss, 0) {
		t.Fatalf("loss=%g, want finite positive", loss)
	}
	gradTensor, err := tensor.From[float32](grad, dims...)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.BackwardWithGradient(context.Background(), logitsVar, gradTensor); err != nil {
		gradTensor.Close()
		t.Fatal(err)
	}
	gradTensor.Close()
	checked := 0
	for _, named := range model.Parameters() {
		if !named.Parameter.RequiresGrad() {
			t.Fatalf("parameter %s tidak trainable pada fixture", named.Name)
		}
		gradTensor, err := ctx.Gradient(named.Parameter)
		if err != nil {
			t.Fatalf("parameter %s tidak menerima gradien: %v", named.Name, err)
		}
		values, err := tensor.Read[float32](gradTensor)
		_ = gradTensor.Close()
		if err != nil {
			t.Fatal(err)
		}
		norm := 0.0
		for _, v := range values {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("parameter %s gradien non-finite", named.Name)
			}
			norm += math.Abs(float64(v))
		}
		t.Logf("grad %s L1=%g", named.Name, norm)
		if norm == 0 {
			t.Fatalf("parameter %s gradien nol", named.Name)
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("tidak ada parameter terperiksa")
	}
}

func TestT34GradientFiniteDifference(t *testing.T) {
	model, tape, _ := t34GradientModel(t)
	ignore := data.LabelIgnoreIndex
	tokens := []int64{1, 2, 3, 4}
	labels := []int64{ignore, ignore, ignore, 4}
	ctx, logitsVar, _, grad, dims := t34ForwardLoss(t, model, tape, tokens, 1, 4, nil, labels)
	gradTensor, err := tensor.From[float32](grad, dims...)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.BackwardWithGradient(context.Background(), logitsVar, gradTensor); err != nil {
		gradTensor.Close()
		t.Fatal(err)
	}
	gradTensor.Close()

	targets := []struct {
		suffix string
		index  int
	}{
		{".attention.query.weight", 5},
		{".lm_head.linear.weight", 3},
	}
	const eps = 0.01
	for _, target := range targets {
		name, param := t34ParamBySuffix(t, model, target.suffix)
		gradTensor, err := ctx.Gradient(param)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		gradValues, err := tensor.Read[float32](gradTensor)
		_ = gradTensor.Close()
		if err != nil {
			t.Fatal(err)
		}
		analytic := float64(gradValues[target.index])
		originalValues, err := tensor.Read[float32](param.Value())
		if err != nil {
			t.Fatal(err)
		}
		original := float64(originalValues[target.index])
		lossAt := func(delta float64) float64 {
			err := param.Update(func(values []float64) ([]float64, error) {
				values[target.index] = original + delta
				return values, nil
			})
			if err != nil {
				t.Fatal(err)
			}
			_, _, perturbedLoss, _, _ := t34ForwardLoss(t, model, tape, tokens, 1, 4, nil, labels)
			return perturbedLoss
		}
		plus := lossAt(eps)
		minus := lossAt(-eps)
		if err := param.Update(func(values []float64) ([]float64, error) {
			values[target.index] = original
			return values, nil
		}); err != nil {
			t.Fatal(err)
		}
		numeric := (plus - minus) / (2 * eps)
		diff := math.Abs(analytic - numeric)
		tolerance := 5e-3 + 5e-2*math.Max(math.Abs(analytic), math.Abs(numeric))
		t.Logf("%s[%d] analytic=%g numeric=%g diff=%g tol=%g", name, target.index, analytic, numeric, diff, tolerance)
		if diff > tolerance {
			t.Fatalf("%s[%d]: analytic=%g numeric=%g diff=%g > tol %g", name, target.index, analytic, numeric, diff, tolerance)
		}
	}
}

func TestT34PaddingMaskIndependence(t *testing.T) {
	model, tape, _ := t34GradientModel(t)
	ignore := data.LabelIgnoreIndex
	tokens := []int64{1, 2, 3, 4, 5, 6, 7, 8, 0, 0}
	paddingMask := []int64{1, 1, 1, 1, 1, 1, 1, 1, 0, 0}
	labels := []int64{ignore, ignore, ignore, 4, 5, ignore, ignore, 8, ignore, ignore}

	forwardValues := func(batchTokens []int64, batch, seq int, mask []int64) []float32 {
		ctx, err := nn.NewContext(tape)
		if err != nil {
			t.Fatal(err)
		}
		inputTensor, err := tensor.From[int64](batchTokens, int64(batch), int64(seq))
		if err != nil {
			t.Fatal(err)
		}
		inputVar, err := tape.NewVariable(inputTensor, false)
		_ = inputTensor.Close()
		if err != nil {
			t.Fatal(err)
		}
		logitsVar, err := model.Forward(ctx, inputVar, mask)
		if err != nil {
			t.Fatal(err)
		}
		logitsTensor, err := logitsVar.Value()
		if err != nil {
			t.Fatal(err)
		}
		values, err := tensor.Read[float32](logitsTensor)
		_ = logitsTensor.Close()
		if err != nil {
			t.Fatal(err)
		}
		return values
	}

	batched := forwardValues(tokens, 2, 5, paddingMask)
	single0 := forwardValues([]int64{1, 2, 3, 4, 5}, 1, 5, nil)
	single1 := forwardValues([]int64{6, 7, 8}, 1, 3, nil)
	maxDiff := 0.0
	for i := 0; i < 5*16; i++ {
		if d := math.Abs(float64(batched[i] - single0[i])); d > maxDiff {
			maxDiff = d
		}
	}
	for i := 0; i < 3*16; i++ {
		if d := math.Abs(float64(batched[5*16+i] - single1[i])); d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("masked batched vs single max diff=%g", maxDiff)
	if maxDiff > 1e-5 {
		t.Fatalf("padding mask tidak setara single: diff=%g", maxDiff)
	}

	// Attention kausal + padding kanan: posisi nyata tidak dapat melihat
	// posisi pad di masa depan, jadi hasil tanpa mask pun sama pada
	// posisi nyata. Korektness mask dibuktikan oleh kesetaraan masked ==
	// single di atas dan oleh validasi panjang mask berikut.
	unmasked := forwardValues(tokens, 2, 5, nil)
	unmaskedDiff := 0.0
	for i := 0; i < 3*16; i++ {
		if d := math.Abs(float64(unmasked[5*16+i] - single1[i])); d > unmaskedDiff {
			unmaskedDiff = d
		}
	}
	t.Logf("unmasked batched vs single row1 max diff=%g (kausal kanan memang invarian)", unmaskedDiff)
	if unmaskedDiff > 1e-5 {
		t.Fatalf("kausal padding kanan tidak invarian: diff=%g", unmaskedDiff)
	}
	{
		ctx, err := nn.NewContext(tape)
		if err != nil {
			t.Fatal(err)
		}
		inputTensor, err := tensor.From[int64](tokens, 2, 5)
		if err != nil {
			t.Fatal(err)
		}
		inputVar, err := tape.NewVariable(inputTensor, false)
		_ = inputTensor.Close()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := model.Forward(ctx, inputVar, []int64{1, 1, 1}); err == nil {
			t.Fatal("padding mask salah panjang diterima model")
		}
	}

	batchLoss, _, batchTokens, err := computeCausalCrossEntropyLoss(batched, []int64{2, 5, 16}, labels)
	if err != nil {
		t.Fatal(err)
	}
	loss0, _, tokens0, err := computeCausalCrossEntropyLoss(single0, []int64{1, 5, 16}, labels[:5])
	if err != nil {
		t.Fatal(err)
	}
	loss1, _, tokens1, err := computeCausalCrossEntropyLoss(single1, []int64{1, 3, 16}, labels[5:8])
	if err != nil {
		t.Fatal(err)
	}
	weighted := (loss0*float64(tokens0) + loss1*float64(tokens1)) / float64(tokens0+tokens1)
	if batchTokens != tokens0+tokens1 {
		t.Fatalf("tokens batch=%d singles=%d+%d", batchTokens, tokens0, tokens1)
	}
	if diff := math.Abs(batchLoss - weighted); diff > 1e-5 {
		t.Fatalf("batch loss=%g weighted singles=%g diff=%g", batchLoss, weighted, diff)
	}
}
