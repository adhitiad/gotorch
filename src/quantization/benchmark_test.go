package quantization

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func benchQuantizeInt8(b *testing.B, scheme Scheme, numel int64) {
	values := make([]float32, numel)
	for i := int64(0); i < numel; i++ {
		values[i] = float32(i%100 - 50)
	}
	ts, err := tensor.From[float32](values, numel)
	if err != nil {
		b.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     scheme,
		Scales:     []float64{1.0},
		ZeroPoints: []int64{0},
	}
	if scheme == SchemePerChannel {
		params.Scales = make([]float64, numel)
		params.ZeroPoints = make([]int64, numel)
		for i := int64(0); i < numel; i++ {
			params.Scales[i] = 1.0
		}
		params.Axis = 0
	}
	if scheme == SchemePerBlock {
		params.Scales = make([]float64, (numel+63)/64)
		params.ZeroPoints = make([]int64, (numel+63)/64)
		for i := int64(0); i < int64(len(params.Scales)); i++ {
			params.Scales[i] = 1.0
		}
		params.BlockSize = 64
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := QuantizeInt8(ts, params)
		if err != nil {
			b.Fatalf("QuantizeInt8: %v", err)
		}
		out.Close()
	}
}

func BenchmarkQuantizeInt8PerTensor(b *testing.B) {
	benchQuantizeInt8(b, SchemePerTensor, 10000)
}

func BenchmarkQuantizeInt8PerChannel(b *testing.B) {
	benchQuantizeInt8(b, SchemePerChannel, 10000)
}

func BenchmarkQuantizeInt8PerBlock(b *testing.B) {
	benchQuantizeInt8(b, SchemePerBlock, 10000)
}

func benchDequantizeInt8(b *testing.B, scheme Scheme, numel int64) {
	qvalues := make([]int8, numel)
	for i := int64(0); i < numel; i++ {
		qvalues[i] = int8(i%256 - 128)
	}
	ts, err := tensor.NewTensor(dtype.Int8, numel)
	if err != nil {
		b.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(ts, qvalues); err != nil {
		b.Fatalf("Write: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     scheme,
		Scales:     []float64{1.0},
		ZeroPoints: []int64{0},
	}
	if scheme == SchemePerChannel {
		params.Scales = make([]float64, numel)
		params.ZeroPoints = make([]int64, numel)
		for i := int64(0); i < numel; i++ {
			params.Scales[i] = 1.0
		}
		params.Axis = 0
	}
	if scheme == SchemePerBlock {
		params.Scales = make([]float64, (numel+63)/64)
		params.ZeroPoints = make([]int64, (numel+63)/64)
		for i := int64(0); i < int64(len(params.Scales)); i++ {
			params.Scales[i] = 1.0
		}
		params.BlockSize = 64
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := DequantizeInt8(ts, params)
		if err != nil {
			b.Fatalf("DequantizeInt8: %v", err)
		}
		out.Close()
	}
}

func BenchmarkDequantizeInt8PerTensor(b *testing.B) {
	benchDequantizeInt8(b, SchemePerTensor, 10000)
}

func BenchmarkQuantizedMatMul(b *testing.B) {
	M, K, N := int64(64), int64(64), int64(64)
	aValues := make([]int8, M*K)
	bValues := make([]int8, K*N)
	for i := range aValues {
		aValues[i] = int8(i % 10)
	}
	for i := range bValues {
		bValues[i] = int8(i % 10)
	}
	a, err := tensor.NewTensor(dtype.Int8, M, K)
	if err != nil {
		b.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(a, aValues); err != nil {
		b.Fatalf("Write: %v", err)
	}
	defer a.Close()
	bMat, err := tensor.NewTensor(dtype.Int8, K, N)
	if err != nil {
		b.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(bMat, bValues); err != nil {
		b.Fatalf("Write: %v", err)
	}
	defer bMat.Close()

	params := perTensorParams(0.1)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := QuantizedMatMul(a, bMat, params, params)
		if err != nil {
			b.Fatalf("QuantizedMatMul: %v", err)
		}
		out.Close()
	}
}
