package sparse

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func FuzzCOOUnmarshalBinary(f *testing.F) {
	coo, err := NewCOO([]int64{2, 3}, []int64{0, 0, 1, 2}, []float64{1.5, -2.5}, dtype.Float64)
	if err != nil {
		f.Fatalf("NewCOO: %v", err)
	}
	seed, err := coo.MarshalBinary()
	if err != nil {
		f.Fatalf("COO MarshalBinary: %v", err)
	}
	f.Add(seed)
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		var decoded COO
		if err := decoded.UnmarshalBinary(data); err != nil {
			return
		}
		if _, err := decoded.MarshalBinary(); err != nil {
			t.Fatalf("COO re-marshal: %v", err)
		}
	})
}

func FuzzCSRUnmarshalBinary(f *testing.F) {
	csr, err := NewCSR([2]int64{2, 3}, []int64{0, 1, 3}, []int64{0, 1, 2}, []float64{1.5, -2.5, 3}, dtype.Float64)
	if err != nil {
		f.Fatalf("NewCSR: %v", err)
	}
	seed, err := csr.MarshalBinary()
	if err != nil {
		f.Fatalf("CSR MarshalBinary: %v", err)
	}
	f.Add(seed)
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		var decoded CSR
		if err := decoded.UnmarshalBinary(data); err != nil {
			return
		}
		if _, err := decoded.MarshalBinary(); err != nil {
			t.Fatalf("CSR re-marshal: %v", err)
		}
	})
}
