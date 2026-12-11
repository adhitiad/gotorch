package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func FuzzTensorMetadataShapes(f *testing.F) {
	f.Add(int64(2), int64(3), []byte{1, 2, 3, 4, 5, 6})
	f.Add(int64(0), int64(1), []byte{})
	f.Fuzz(func(t *testing.T, d0, d1 int64, raw []byte) {
		// Bounded shape fuzz: avoid huge allocations.
		if d0 < -2 || d0 > 8 || d1 < -2 || d1 > 8 {
			return
		}
		dims := []int64{}
		if d0 != -2 {
			dims = append(dims, d0)
		}
		if d1 != -2 {
			dims = append(dims, d1)
		}
		numel := int64(1)
		for _, d := range dims {
			if d < 0 {
				return
			}
			numel *= d
			if numel > 64 {
				return
			}
		}
		vals := make([]float64, numel)
		for i := int64(0); i < numel; i++ {
			if int(i) < len(raw) {
				vals[i] = float64(raw[i])
			}
		}
		ten, err := tensor.From(vals, dims...)
		if err != nil {
			return
		}
		defer ten.Close()
		tape := NewTape()
		defer tape.Close()
		v, err := tape.NewVariable(ten, true)
		if err != nil {
			return
		}
		// Exercise reshape/sum where valid
		s, err := tape.Sum(v)
		if err != nil {
			return
		}
		_ = tape.Backward(context.Background(), s)
	})
}
