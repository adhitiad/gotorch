package transformer

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi D5-2: forward kedua pada tape yang sama sesudah bobot
// dimutasi in-place harus memakai spec barunya juga pada backward.
// Sebelum fix, nama operasi per-layer membuat backward kedua
// memakai spec Forward pertama yang ter-capture diam-diam.
func TestQuantizedLinearSecondForwardBackwardUsesMutatedWeights(t *testing.T) {
	const inDim, outDim = 6, 4
	linear, err := nn.NewLinear("fc", nn.LinearConfig{In: inDim, Out: outDim, DType: dtype.Float64, Bias: true, RNG: nn.NewRNG(3)})
	if err != nil {
		t.Fatal(err)
	}
	defer linear.Close()
	quantized, err := QuantizeLinear(linear, QuantizedLinearConfig{Format: QuantizedFormatInt8, ComputeDType: dtype.Float64})
	if err != nil {
		t.Fatal(err)
	}
	defer quantized.Close()

	dense, err := quantized.DequantizeWeight()
	if err != nil {
		t.Fatal(err)
	}
	w1, err := tensor.Read[float64](dense)
	_ = dense.Close()
	if err != nil {
		t.Fatal(err)
	}

	tape, ctx := newTestTape(t)
	defer tape.Close()
	ones := make([]float64, inDim)
	for i := range ones {
		ones[i] = 1
	}
	x1 := newVariable(t, tape, newFloatTensor(t, dtype.Float64, []int64{1, inDim}, ones), true)
	if _, err := quantized.Forward(ctx, x1); err != nil {
		t.Fatal(err)
	}

	// Mutasi in-place: gandakan semua skala per baris.
	var scalesTensor *tensor.Tensor
	for _, nb := range quantized.Buffers() {
		if strings.HasSuffix(nb.Name, "weight_scales") {
			scalesTensor = nb.Buffer.Value()
			break
		}
	}
	if scalesTensor == nil {
		t.Fatal("weight_scales buffer not found")
	}
	scales, err := tensor.Read[float32](scalesTensor)
	if err != nil {
		t.Fatal(err)
	}
	doubled := make([]float32, len(scales))
	for i, s := range scales {
		doubled[i] = s * 2
	}
	if err := tensor.Write(scalesTensor, doubled); err != nil {
		t.Fatal(err)
	}

	x2 := newVariable(t, tape, newFloatTensor(t, dtype.Float64, []int64{1, inDim}, ones), true)
	out2, err := quantized.Forward(ctx, x2)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(out2)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	grad, err := x2.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer grad.Close()
	got, err := tensor.Read[float64](grad)
	if err != nil {
		t.Fatal(err)
	}
	// Gradien yang benar dari bobot termutasi (skala x2):
	// dx[j] = 2 * sum_i W1[i,j].
	for j := int64(0); j < inDim; j++ {
		var want float64
		for i := int64(0); i < outDim; i++ {
			want += 2 * w1[i*inDim+j]
		}
		if diff := math.Abs(got[j] - want); diff > 1e-6+1e-6*math.Abs(want) {
			t.Fatalf("grad[%d] = %g, want %g (backward memakai spec basi)", j, got[j], want)
		}
	}
}
