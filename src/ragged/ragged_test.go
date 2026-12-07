package ragged

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestRaggedBasic(t *testing.T) {
	r, err := FromSlices(dtype.Float32, []int64{2}, [][]float64{{1, 2, 3, 4}, {5, 6}})
	if err != nil {
		t.Fatal(err)
	}
	if err := r.Validate(); err != nil {
		t.Fatal(err)
	}
	lens, err := r.Lengths()
	if err != nil {
		t.Fatal(err)
	}
	if lens[0] != 2 || lens[1] != 1 {
		t.Fatalf("lengths=%v", lens)
	}
	mask, nseq, maxLen, err := r.Mask()
	if err != nil {
		t.Fatal(err)
	}
	if nseq != 2 || maxLen != 2 {
		t.Fatalf("nseq=%d maxLen=%d", nseq, maxLen)
	}
	wantMask := []float64{1, 1, 1, 0}
	for i := range wantMask {
		if mask[i] != wantMask[i] {
			t.Fatalf("mask=%v", mask)
		}
	}
}

func TestRaggedPaddedAndSerialization(t *testing.T) {
	r, err := FromSlices(dtype.Float64, nil, [][]float64{{1, 2, 3}, {4}})
	if err != nil {
		t.Fatal(err)
	}
	padded, shape, mask, err := r.Padded(0)
	if err != nil {
		t.Fatal(err)
	}
	wantShape := []int64{2, 3}
	for i := range wantShape {
		if shape[i] != wantShape[i] {
			t.Fatalf("shape=%v", shape)
		}
	}
	wantPad := []float64{1, 2, 3, 4, 0, 0}
	for i := range wantPad {
		if padded[i] != wantPad[i] {
			t.Fatalf("padded=%v", padded)
		}
	}
	if mask[4] != 0 || mask[3] != 1 {
		t.Fatalf("mask=%v", mask)
	}

	b, err := r.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	var dec Ragged
	if err := dec.UnmarshalBinary(b); err != nil {
		t.Fatal(err)
	}
	if err := dec.Validate(); err != nil {
		t.Fatal(err)
	}
	if dec.NumSequences() != 2 || dec.Values[3] != 4 {
		t.Fatalf("decoded=%+v", dec)
	}
}

func TestRaggedValidation(t *testing.T) {
	bad := Ragged{DType: dtype.Float32, Offsets: []int64{0, 2}, Values: []float64{1}}
	if err := bad.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}
	_, err := FromSlices(dtype.Float32, []int64{2}, [][]float64{{1, 2, 3}})
	if !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("err=%v", err)
	}
}

func BenchmarkRaggedPaddedVsDense(b *testing.B) {
	seqs := make([][]float64, 32)
	for i := range seqs {
		l := (i%8 + 1) * 4 // variable lengths
		s := make([]float64, l)
		for j := range s {
			s[j] = float64(j)
		}
		seqs[i] = s
	}
	r, err := FromSlices(dtype.Float32, nil, seqs)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("ragged_padded", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			_, _, _, err := r.Padded(0)
			if err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("lengths_mask", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			_, _, _, err := r.Mask()
			if err != nil {
				b.Fatal(err)
			}
		}
	})
}
