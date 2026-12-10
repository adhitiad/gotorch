package audio

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Bug hunt: frameSize di atas 2^62 membuat nextPow2 overflow ke 0 dan
// loop selamanya; harus error cepat, bukan hang.
func TestBughuntMagnitudeSpectrogramHugeFrame(t *testing.T) {
	tn, err := tensor.NewTensor(dtype.Float64, 0, 4611686018427387905)
	if err != nil {
		t.Fatal(err)
	}
	defer tn.Close()
	if _, err := MagnitudeSpectrogram(tn, 0); err == nil {
		t.Fatal("huge frame size accepted, want error")
	}
}
