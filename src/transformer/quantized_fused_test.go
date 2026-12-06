package transformer

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestQuantizedLinearFusedForwardBackwardMatchesDequantized membuktikan
// jalur fused sama dengan jalur dekuantisasi+matmul lama: forward cocok
// dengan matmul bobot terdekuantisasi (+bias), dan gradien terhadap input
// dari backward kernel transpose fused cocok dengan Σ_i W[i,j] untuk
// loss = sum(output) (dy = satu untuk setiap elemen).
func TestQuantizedLinearFusedForwardBackwardMatchesDequantized(t *testing.T) {
	formats := []string{QuantizedFormatInt8, QuantizedFormatInt4, QuantizedFormatNF4, QuantizedFormatFP4}
	const inDim, outDim, batch = 6, 4, 2
	xValues := make([]float64, batch*inDim)
	for i := range xValues {
		xValues[i] = float64(i%5)*0.5 - 1.0
	}
	for _, format := range formats {
		t.Run(format, func(t *testing.T) {
			linear, err := nn.NewLinear("fc", nn.LinearConfig{In: inDim, Out: outDim, DType: dtype.Float64, Bias: true, RNG: nn.NewRNG(3)})
			if err != nil {
				t.Fatal(err)
			}
			defer linear.Close()
			quantized, err := QuantizeLinear(linear, QuantizedLinearConfig{Format: format, ComputeDType: dtype.Float64})
			if err != nil {
				t.Fatal(err)
			}
			defer quantized.Close()

			denseWeight, err := quantized.DequantizeWeight()
			if err != nil {
				t.Fatal(err)
			}
			weightValues, err := tensor.Read[float64](denseWeight)
			if err != nil {
				t.Fatal(err)
			}
			_ = denseWeight.Close()
			biasValues, err := tensor.Read[float64](linear.Bias.Value())
			if err != nil {
				t.Fatal(err)
			}

			tape, ctx := newTestTape(t)
			defer tape.Close()
			xTensor := newFloatTensor(t, dtype.Float64, []int64{batch, inDim}, xValues)
			defer xTensor.Close()
			x := newVariable(t, tape, xTensor, true)
			output, err := quantized.Forward(ctx, x)
			if err != nil {
				t.Fatalf("fused Forward: %v", err)
			}
			outValue, err := output.Value()
			if err != nil {
				t.Fatal(err)
			}
			got, err := tensor.Read[float64](outValue)
			_ = outValue.Close()
			if err != nil {
				t.Fatal(err)
			}
			// Forward manual: x @ Wᵀ + bias.
			for b := int64(0); b < batch; b++ {
				for i := int64(0); i < outDim; i++ {
					var acc float64
					for j := int64(0); j < inDim; j++ {
						acc += xValues[b*inDim+j] * weightValues[i*inDim+j]
					}
					want := acc + biasValues[i]
					// Toleransi 1e-6 mengakomodasi urutan akumulasi fused
					// (skala diterapkan setelah Σ code·x) vs dekuantisasi
					// f32 per elemen pada jalur referensi.
					if diff := math.Abs(got[b*outDim+i] - want); diff > 1e-6 {
						t.Fatalf("forward[%d,%d] = %v, want %v", b, i, got[b*outDim+i], want)
					}
				}
			}

			loss, err := tape.Sum(output)
			if err != nil {
				t.Fatal(err)
			}
			if err := tape.Backward(context.Background(), loss); err != nil {
				t.Fatalf("Backward: %v", err)
			}
			grad, err := x.Grad()
			if err != nil {
				t.Fatal(err)
			}
			gradValues, err := tensor.Read[float64](grad)
			if err != nil {
				t.Fatal(err)
			}
			// dy = 1 di semua elemen: dx[b,j] = Σ_i W[i,j].
			for b := int64(0); b < batch; b++ {
				for j := int64(0); j < inDim; j++ {
					var want float64
					for i := int64(0); i < outDim; i++ {
						want += weightValues[i*inDim+j]
					}
					if diff := math.Abs(gradValues[b*inDim+j] - want); diff > 1e-6 {
						t.Fatalf("grad[%d,%d] = %v, want %v", b, j, gradValues[b*inDim+j], want)
					}
				}
			}
		})
	}
}

func BenchmarkQuantizedLinearForwardInt8Batch1(b *testing.B) {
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
	inputValues := make([]float64, 128)
	for i := range inputValues {
		inputValues[i] = float64(i%7) * 0.1
	}
	inputTensor := newFloatTensor(&testing.T{}, dtype.Float32, []int64{1, 128}, inputValues)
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

func BenchmarkQuantizedLinearForwardNF4Batch32(b *testing.B) {
	linear, err := nn.NewLinear("fc", nn.LinearConfig{In: 128, Out: 128, DType: dtype.Float32, RNG: nn.NewRNG(1)})
	if err != nil {
		b.Fatal(err)
	}
	defer linear.Close()
	quantized, err := QuantizeLinear(linear, QuantizedLinearConfig{Format: QuantizedFormatNF4})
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
