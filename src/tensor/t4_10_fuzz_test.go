package tensor

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func FuzzTensorCastRoundtripFloat32Float64(f *testing.F) {
	f.Add([]byte{0, 1, 2, 3, 4, 5, 6, 7})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 8 {
			return
		}
		n := len(data) / 4
		if n == 0 || n > 256 {
			n = 8
		}
		vals := make([]float32, n)
		for i := 0; i < n; i++ {
			vals[i] = float32(int8(data[i])) / 16.0
		}
		src, err := From[float32](vals, int64(n))
		if err != nil {
			t.Fatalf("From: %v", err)
		}
		defer src.Close()
		dst, err := Cast(src, dtype.Float64)
		if err != nil {
			t.Fatalf("Cast f64: %v", err)
		}
		defer dst.Close()
		back, err := Cast(dst, dtype.Float32)
		if err != nil {
			t.Fatalf("Cast back: %v", err)
		}
		defer back.Close()
		got, err := Read[float32](back)
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		for i := range vals {
			if math.Abs(float64(got[i]-vals[i])) > 1e-5 {
				t.Fatalf("mismatch at %d: %v vs %v", i, got[i], vals[i])
			}
		}
	})
}

func FuzzShapeStrideInvariants(f *testing.F) {
	f.Add(int8(2), int8(3), int8(4))
	f.Fuzz(func(t *testing.T, a, b, c int8) {
		dims := []int64{int64(a%6 + 1), int64(b%6 + 1), int64(c%6 + 1)}
		ts, err := NewTensor(dtype.Float32, dims...)
		if err != nil {
			t.Fatalf("NewTensor: %v", err)
		}
		defer ts.Close()
		md, err := ts.Metadata()
		if err != nil {
			t.Fatalf("Metadata: %v", err)
		}
		if len(md.Shape().Dims()) != 3 {
			t.Fatalf("rank=%d", len(md.Shape().Dims()))
		}
		n := dims[0] * dims[1] * dims[2]
		gotN, err := md.Numel()
		if err != nil {
			t.Fatalf("Numel: %v", err)
		}
		if gotN != n {
			t.Fatalf("numel=%d want %d", gotN, n)
		}
		st := md.Strides()
		if len(st) != 3 || st[2] != 1 {
			t.Fatalf("strides=%v", st)
		}
	})
}
