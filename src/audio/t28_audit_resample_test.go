package audio

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestResampleLinearOverflowRejected pins the explicit overflow guard: a
// rate ratio that would wrap int64 multiplication must be rejected with
// ErrInvalidShape instead of silently allocating a wrapped/short buffer.
func TestResampleLinearOverflowRejected(t *testing.T) {
	// Waveform batched [2, 3] agar samples=3 kecil; toRate raksasa memicu
	// penjaga samples*toRate sebelum alokasi apa pun.
	wave, err := tensor.From([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer wave.Close()
	const hugeRate = int64(^uint64(0)>>1) / 2
	if _, err := ResampleLinear(wave, 1, hugeRate); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("ResampleLinear overflow = %v, want ErrInvalidShape", err)
	}

	// Rasio wajar tetap bekerja.
	out, err := ResampleLinear(wave, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	meta, err := out.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if dims := meta.Shape().Dims(); len(dims) != 2 || dims[0] != 2 || dims[1] != 2 {
		t.Fatalf("resampled dims=%v want [2 2]", dims)
	}
}
