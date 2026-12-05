package optim

import (
	"context"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestT46GenericOpsOptimizerWorkflow(t *testing.T) {
	layer, err := nn.NewLinear("linear", nn.LinearConfig{
		In:    2,
		Out:   2,
		DType: dtype.Float64,
		RNG:   rand.New(rand.NewSource(7)),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer layer.Close()
	parameters := Parameters(layer)
	before, err := tensor.Read[float64](layer.Weight.Value())
	if err != nil {
		t.Fatal(err)
	}

	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	inputTensor, err := tensor.From([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer inputTensor.Close()
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	projected, err := layer.Forward(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	joined, err := nn.Concat(ctx, []*autograd.Variable{projected, projected}, 1)
	if err != nil {
		t.Fatal(err)
	}
	parts, err := nn.Split(ctx, joined, 1, []int64{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	stacked, err := nn.Stack(ctx, parts, 0)
	if err != nil {
		t.Fatal(err)
	}
	flattened, err := nn.Reshape(ctx, stacked, 2, 4)
	if err != nil {
		t.Fatal(err)
	}
	// Ambil kolom dari hasil reshape sehingga loss kembali ke shape [2,2].
	stackIndex, err := tensor.From([]int64{0, 0, 1, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer stackIndex.Close()
	stackIndexVariable, err := tape.NewVariable(stackIndex, false)
	if err != nil {
		t.Fatal(err)
	}
	selected, err := nn.Gather(ctx, flattened, stackIndexVariable, 1)
	if err != nil {
		t.Fatal(err)
	}
	maskTensor, err := tensor.From([]float64{1, 0, 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer maskTensor.Close()
	mask, err := tape.NewVariable(maskTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	zeroTensor, err := tensor.From([]float64{0, 0, 0, 0}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer zeroTensor.Close()
	zero, err := tape.NewVariable(zeroTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	masked, err := nn.Where(ctx, mask, selected, zero)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(masked)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	optimizer, err := NewSGD(SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	defer optimizer.Close()
	if err := optimizer.Step(ctx, parameters); err != nil {
		t.Fatal(err)
	}
	after, err := tensor.Read[float64](layer.Weight.Value())
	if err != nil {
		t.Fatal(err)
	}
	changed := false
	for i := range before {
		if math.IsNaN(after[i]) || math.IsInf(after[i], 0) {
			t.Fatalf("weight[%d] is not finite after step: %g", i, after[i])
		}
		if before[i] != after[i] {
			changed = true
		}
	}
	if !changed {
		t.Fatal("optimizer step did not update any weight after the generic-op workflow")
	}
}
