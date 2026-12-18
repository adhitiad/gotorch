package interop

import (
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// TestPackedLMHeadBindingParity membuktikan mekanisme binding packed ke
// LMHead: bobot GPTQ packed dibungkus nn.PackedLinearFromWeight, dipasang
// lewat LMHead.ReplaceLinear, dan forward-nya sama dengan perhitungan dense
// dari bobot dequantized.
func TestPackedLMHeadBindingParity(t *testing.T) {
	const (
		in   = int64(16)
		out  = int64(8)
		bits = 4
		grp  = int64(4)
	)
	packFactor := int64(32 / bits)
	groups := in / grp // 4
	qv := make([]int32, (in/packFactor)*out)
	for i := range qv {
		qv[i] = int32(i*11 + 3)
	}
	qweight, err := tensor.From(qv, in/packFactor, out)
	if err != nil {
		t.Fatal(err)
	}
	defer qweight.Close()
	zr := (groups + packFactor - 1) / packFactor
	zv := make([]int32, zr*out)
	for i := range zv {
		zv[i] = int32(i*5 + 1)
	}
	qzeros, err := tensor.From(zv, zr, out)
	if err != nil {
		t.Fatal(err)
	}
	defer qzeros.Close()
	sv := make([]float32, groups*out)
	for i := range sv {
		sv[i] = float32(i%5+1) * 0.125
	}
	scales, err := tensor.From(sv, groups, out)
	if err != nil {
		t.Fatal(err)
	}
	defer scales.Close()

	cfg := quantization.GPTQConfig{Bits: bits, GroupSize: int(grp)}
	packedWeight, err := quantization.PackGPTQWeight(qweight, qzeros, scales, nil, cfg)
	if err != nil {
		t.Fatalf("PackGPTQWeight: %v", err)
	}
	denseTensor, err := quantization.DequantizeGPTQWeight(qweight, qzeros, scales, nil, cfg)
	if err != nil {
		t.Fatalf("DequantizeGPTQWeight: %v", err)
	}
	defer denseTensor.Close()
	denseValues, err := tensor.Read[float32](denseTensor)
	if err != nil {
		t.Fatal(err)
	}

	head, err := transformer.NewLMHead("head", in, out, dtype.Float32, rand.New(rand.NewSource(1)), nil)
	if err != nil {
		t.Fatalf("NewLMHead: %v", err)
	}
	defer head.Close()
	packedLinear, err := nn.NewPackedLinearFromWeight("linear", packedWeight, false, dtype.Float32)
	if err != nil {
		t.Fatalf("NewPackedLinearFromWeight: %v", err)
	}
	if err := head.ReplaceLinear(packedLinear); err != nil {
		t.Fatalf("ReplaceLinear: %v", err)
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
	xValues := make([]float32, in)
	for i := range xValues {
		xValues[i] = float32(i%5) - 2
	}
	xTensor, err := tensor.From(xValues, 1, 1, in)
	if err != nil {
		t.Fatal(err)
	}
	xVar, err := tape.NewVariable(xTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	outVar, err := head.Forward(ctx, xVar)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	outTensor, err := outVar.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer outTensor.Close()
	got, err := tensor.Read[float32](outTensor)
	if err != nil {
		t.Fatal(err)
	}
	for o := int64(0); o < out; o++ {
		var want float64
		for i := int64(0); i < in; i++ {
			want += float64(denseValues[o*in+i]) * float64(xValues[i])
		}
		if math.Abs(float64(got[o])-want) > 1e-6*math.Max(1, math.Abs(want)) {
			t.Fatalf("out[%d] = %v, want %v", o, got[o], want)
		}
	}
}
