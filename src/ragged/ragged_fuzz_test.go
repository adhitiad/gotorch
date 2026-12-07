package ragged

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func FuzzRaggedUnmarshalBinary(f *testing.F) {
	r, err := FromSlices(dtype.Float32, []int64{2}, [][]float64{{1, 2, 3, 4}, {5, 6}})
	if err != nil {
		f.Fatalf("FromSlices: %v", err)
	}
	seed, err := r.MarshalBinary()
	if err != nil {
		f.Fatalf("MarshalBinary: %v", err)
	}
	f.Add(seed)
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		var decoded Ragged
		if err := decoded.UnmarshalBinary(data); err != nil {
			return
		}
		if err := decoded.Validate(); err != nil {
			t.Fatalf("decoded ragged tidak valid: %v", err)
		}
		if _, err := decoded.MarshalBinary(); err != nil {
			t.Fatalf("re-marshal ragged: %v", err)
		}
	})
}
