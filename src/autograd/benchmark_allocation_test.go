package autograd

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func benchmarkTensor(b *testing.B, shape []int64, fill func(i int) float64) *tensor.Tensor {
	b.Helper()
	total := int64(1)
	for _, d := range shape {
		total *= d
	}
	values := make([]float64, total)
	for i := range values {
		values[i] = fill(i)
	}
	tn, err := tensor.From(values, shape...)
	if err != nil {
		b.Fatal(err)
	}
	return tn
}

func BenchmarkBroadcastBinaryAdd(b *testing.B) {
	left := benchmarkTensor(b, []int64{128, 128}, func(i int) float64 { return 0.5 + float64(i%17)*0.1 })
	defer left.Close()
	right := benchmarkTensor(b, []int64{1, 128}, func(i int) float64 { return 1.2 - float64(i%13)*0.05 })
	defer right.Close()
	op := func(x, y float64) (float64, error) { return x + y, nil }
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := broadcastBinary(left, right, op)
		if err != nil {
			b.Fatal(err)
		}
		_ = out.Close()
	}
}

func BenchmarkReduceGradientTo(b *testing.B) {
	gradient := benchmarkTensor(b, []int64{128, 128}, func(i int) float64 { return 0.25 + float64(i%23)*0.01 })
	defer gradient.Close()
	target := benchmarkTensor(b, []int64{1, 128}, func(i int) float64 { return 0 })
	defer target.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := reduceGradientTo(gradient, target)
		if err != nil {
			b.Fatal(err)
		}
		_ = out.Close()
	}
}
