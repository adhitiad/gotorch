package nn

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
)

// Cross-entropy harus finite untuk logit ekstrem: loss untuk
// logits [0,-1000] target kelas 1 adalah logsumexp - (-1000) ~ 1000,
// bukan +Inf dari probabilitas yang underflow ke nol.
func TestBughuntCrossEntropyExtremeLogitsFinite(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	if err := RegisterOperations(tape); err != nil {
		t.Fatal(err)
	}
	ctx, err := NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	logits := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{1, 2}, []float64{0, -1000}), true)
	targets := variableOf(t, tape, newIntTensor(t, []int64{1}, []int64{1}), false)

	loss, err := NewCrossEntropyLoss("ce_extreme")
	if err != nil {
		t.Fatal(err)
	}
	defer loss.Close()
	out, err := loss.Forward(ctx, logits, targets)
	if err != nil {
		t.Fatal(err)
	}
	data := mustVariableData(t, out)
	if len(data.values) != 1 {
		t.Fatalf("loss values len=%d, want 1", len(data.values))
	}
	if math.IsInf(data.values[0], 0) || math.IsNaN(data.values[0]) || math.Abs(data.values[0]-1000) > 1e-9 {
		t.Fatalf("loss=%v, want ~1000 finite", data.values[0])
	}
}
