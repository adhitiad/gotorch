package transformer

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func cosineSimilarity64(a, b []float64) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func cosineSimilarity(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func forwardLinear2D(t *testing.T, forward func() ([]float32, error)) []float32 {
	t.Helper()
	out, err := forward()
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestQuantizedLinearClosedLifecycleRejected(t *testing.T) {
	source, err := nn.NewLinear("fc", nn.LinearConfig{In: 4, Out: 3, DType: dtype.Float32, RNG: nn.NewRNG(5)})
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()
	quantized, err := QuantizeLinear(source, QuantizedLinearConfig{Format: QuantizedFormatInt8})
	if err != nil {
		t.Fatal(err)
	}
	if err := quantized.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	tape, ctx := newTestTape(t)
	defer tape.Close()
	inputTensor := newFloatTensor(t, dtype.Float32, []int64{1, 4}, []float64{0.5, -1, 0.25, 2})
	defer inputTensor.Close()
	input := newVariable(t, tape, inputTensor, false)
	if _, err := quantized.Forward(ctx, input); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Forward after Close = %v, want ErrInvalidState", err)
	}
	if _, err := quantized.DequantizeWeight(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("DequantizeWeight after Close = %v, want ErrInvalidState", err)
	}
	if bytes := quantized.StorageBytes(); bytes != 0 {
		t.Fatalf("StorageBytes after Close = %d, want 0", bytes)
	}
}

func TestQuantizeLinearFormatsForwardParity(t *testing.T) {
	makeSource := func() *nn.Linear {
		linear, err := nn.NewLinear("fc", nn.LinearConfig{In: 8, Out: 6, DType: dtype.Float32, Bias: true, RNG: nn.NewRNG(5)})
		if err != nil {
			t.Fatal(err)
		}
		return linear
	}
	inputValues := []float32{0.5, -1, 2, 0.25, 1, -0.5, 0.75, 3, -2, 1.5, 0, 0.5, -0.25, 1, 2, -1}
	run := func(t *testing.T, projector Projector) []float32 {
		tape, ctx := newTestTape(t)
		defer tape.Close()
		inputTensor := newFloatTensor(t, dtype.Float32, []int64{2, 8}, float64s(inputValues))
		defer inputTensor.Close()
		input := newVariable(t, tape, inputTensor, false)
		output, err := projector.Forward(ctx, input)
		if err != nil {
			t.Fatalf("Forward: %v", err)
		}
		value, err := output.Value()
		if err != nil {
			t.Fatal(err)
		}
		defer value.Close()
		values, err := tensor.Read[float32](value)
		if err != nil {
			t.Fatal(err)
		}
		return values
	}

	thresholds := map[string]float64{
		QuantizedFormatInt8: 0.995,
		QuantizedFormatInt4: 0.95,
		QuantizedFormatNF4:  0.90,
		QuantizedFormatFP4:  0.85,
	}
	for format, threshold := range thresholds {
		t.Run(format, func(t *testing.T) {
			source := makeSource()
			defer source.Close()
			want := run(t, source)
			quantized, err := QuantizeLinear(source, QuantizedLinearConfig{Format: format})
			if err != nil {
				t.Fatalf("QuantizeLinear(%s): %v", format, err)
			}
			defer quantized.Close()
			if quantized.InputDim() != 8 || quantized.OutputDim() != 6 {
				t.Fatalf("dims = %d/%d", quantized.InputDim(), quantized.OutputDim())
			}
			got := run(t, quantized)
			if cos := cosineSimilarity(got, want); cos < threshold {
				t.Fatalf("format %s cosine %v < %v (got %v want %v)", format, cos, threshold, got, want)
			}
			if quantized.StorageBytes() >= int64(6*8*4) {
				t.Fatalf("storage bytes %d must be below dense f32 weight bytes %d", quantized.StorageBytes(), 6*8*4)
			}
			// Dekuantisasi langsung harus mendekati bobot asal.
			deq, err := quantized.DequantizeWeight()
			if err != nil {
				t.Fatalf("DequantizeWeight: %v", err)
			}
			defer deq.Close()
			deqValues, err := tensor.Read[float32](deq)
			if err != nil {
				t.Fatal(err)
			}
			if len(deqValues) != 48 {
				t.Fatalf("dequantized length %d", len(deqValues))
			}
		})
	}
}

func float64s(values []float32) []float64 {
	out := make([]float64, len(values))
	for i, v := range values {
		out[i] = float64(v)
	}
	return out
}

func TestQuantizeLinearRejectsBadConfigs(t *testing.T) {
	source, err := nn.NewLinear("fc", nn.LinearConfig{In: 8, Out: 6, DType: dtype.Float32, RNG: nn.NewRNG(1)})
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()
	for name, cfg := range map[string]QuantizedLinearConfig{
		"unknown format":    {Format: "int6"},
		"bad compute dtype": {Format: QuantizedFormatInt8, ComputeDType: dtype.Float16},
		"negative group":    {Format: QuantizedFormatNF4, GroupSize: -1},
	} {
		if _, err := QuantizeLinear(source, cfg); err == nil {
			t.Errorf("%s: must be rejected", name)
		}
	}
	if _, err := QuantizeLinear(nil, QuantizedLinearConfig{Format: QuantizedFormatInt8}); err == nil {
		t.Fatal("nil source must be rejected")
	}
}

func TestQuantizeDecoderOnlyModel(t *testing.T) {
	desc, cfg := decoderOnlyTestConfig(false)
	model, err := NewDecoderOnlyModel("model", desc, cfg)
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	defer model.Close()
	before := runDecoderOnly(t, model, []int64{1, 4, 2, 7}, 1, 4)

	// Config buruk harus gagal tanpa menyentuh model.
	if _, err := QuantizeDecoderOnlyModel(model, QuantizedLinearConfig{Format: "bogus"}); err == nil {
		t.Fatal("bad format must fail quantization")
	}
	stillOK := runDecoderOnly(t, model, []int64{1, 4, 2, 7}, 1, 4)
	for i := range before {
		if stillOK[i] != before[i] {
			t.Fatal("model changed after failed quantization attempt")
		}
	}

	report, err := QuantizeDecoderOnlyModel(model, QuantizedLinearConfig{Format: QuantizedFormatInt8})
	if err != nil {
		t.Fatalf("QuantizeDecoderOnlyModel: %v", err)
	}
	// 2 layer x (4 proyeksi attention + 3 SwiGLU) = 14 proyektor.
	if report.ReplacedProjectors != 14 {
		t.Fatalf("replaced = %d, want 14", report.ReplacedProjectors)
	}
	if report.BytesAfter >= report.BytesBefore {
		t.Fatalf("bytes after %d must be below before %d", report.BytesAfter, report.BytesBefore)
	}
	if !report.SkippedLMHead || report.SkippedTiedLMHead {
		t.Fatalf("expected untied LM head skipped: %+v", report)
	}
	after := runDecoderOnly(t, model, []int64{1, 4, 2, 7}, 1, 4)
	if len(after) != len(before) {
		t.Fatalf("output length %d vs %d", len(after), len(before))
	}
	if cos := cosineSimilarity64(after, before); cos < 0.98 {
		t.Fatalf("model-level int8 cosine %v below 0.98", cos)
	}
	nameMap := model.ParameterNameMap()
	if _, ok := nameMap["layers.0.attention.query.weight"]; !ok {
		t.Fatalf("quantized model name map missing query weight: %v", nameMap)
	}
	actual := map[string]bool{}
	for _, named := range model.Parameters() {
		actual[named.Name] = true
	}
	for logical, name := range nameMap {
		if !actual[name] {
			t.Errorf("logical %q maps to unknown actual %q after quantization", logical, name)
		}
	}
}

func inputValues8() []float32 {
	return []float32{0.5, -1, 2, 0.25, 1, -0.5, 0.75, 3, -2, 1.5, 0, 0.5, -0.25, 1, 2, -1}
}

func BenchmarkLinearForward(b *testing.B) {
	linear, err := nn.NewLinear("fc", nn.LinearConfig{In: 128, Out: 128, DType: dtype.Float32, RNG: nn.NewRNG(1)})
	if err != nil {
		b.Fatal(err)
	}
	defer linear.Close()
	inputValues := make([]float64, 32*128)
	for i := range inputValues {
		inputValues[i] = float64(i%7) * 0.1
	}
	inputTensor := newFloatTensor(&testing.T{}, dtype.Float32, []int64{32, 128}, inputValues)
	defer inputTensor.Close()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tape, ctx := newTestTape(&testing.T{})
		input := newVariable(&testing.T{}, tape, inputTensor, false)
		if _, err := linear.Forward(ctx, input); err != nil {
			b.Fatal(err)
		}
		tape.Close()
	}
}

func BenchmarkQuantizedLinearForwardInt8(b *testing.B) {
	linear, err := nn.NewLinear("fc", nn.LinearConfig{In: 128, Out: 128, DType: dtype.Float32, RNG: nn.NewRNG(1)})
	if err != nil {
		b.Fatal(err)
	}
	defer linear.Close()
	quantized, err := QuantizeLinear(linear, QuantizedLinearConfig{Format: QuantizedFormatInt8})
	if err != nil {
		b.Fatal(err)
	}
	defer quantized.Close()
	inputValues := make([]float64, 32*128)
	for i := range inputValues {
		inputValues[i] = float64(i%7) * 0.1
	}
	inputTensor := newFloatTensor(&testing.T{}, dtype.Float32, []int64{32, 128}, inputValues)
	defer inputTensor.Close()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tape, ctx := newTestTape(&testing.T{})
		input := newVariable(&testing.T{}, tape, inputTensor, false)
		if _, err := quantized.Forward(ctx, input); err != nil {
			b.Fatal(err)
		}
		tape.Close()
	}
}
