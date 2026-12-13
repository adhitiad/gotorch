package interop

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestT43LossyCastRoundTripClassified membuktikan jalur lossy hanya lewat
// Cast eksplisit dengan toleransi yang dideklarasikan, dan nilai terbaca
// terbukti tidak bit-identik dengan sumbernya.
func TestT43LossyCastRoundTripClassified(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	roundTripCast := func(source *tensor.Tensor, target dtype.DType) *tensor.Tensor {
		cast, err := tensor.Cast(source, target)
		if err != nil {
			t.Fatalf("Cast(%s): %v", target, err)
		}
		path := filepath.Join(t.TempDir(), "lossy.safetensors")
		if err := WriteSafetensorsFile(path, []SafetensorsWriteEntry{{Name: "w", Tensor: cast}}, nil, DefaultSafetensorsLimits()); err != nil {
			cast.Close()
			t.Fatal(err)
		}
		got := t43ReadViaRegistry(t, registry, ArtifactLocator{Path: path}, "w")
		cast.Close()
		return got
	}
	// f64 -> f32: dalam relTol 1e-6 dari sumber, tetapi tidak eksak.
	source64 := mustTensor(t, []float64{1.1, 0.1, 123456.789}, 3)
	defer source64.Close()
	got32 := roundTripCast(source64, dtype.Float32)
	originals := t43NumericValues(t, source64)
	t43RequireTensorValues(t, got32, "float32", []int64{3}, originals, 0, 1e-6)
	if slices.Equal(t43NumericValues(t, got32), originals) {
		t.Fatal("cast f64->f32 ternyata eksak; klasifikasi lossy tidak terbukti")
	}
	got32.Close()
	// f32 -> f16: dalam absTol/relTol 1e-3 dari sumber, tidak eksak.
	source32 := mustTensor(t, []float32{1.1, -0.1}, 2)
	defer source32.Close()
	got16 := roundTripCast(source32, dtype.Float16)
	originals32 := t43NumericValues(t, source32)
	t43RequireTensorValues(t, got16, "float16", []int64{2}, originals32, 1e-3, 1e-3)
	if slices.Equal(t43NumericValues(t, got16), originals32) {
		t.Fatal("cast f32->f16 ternyata eksak; klasifikasi lossy tidak terbukti")
	}
	got16.Close()
	// Presisi integer di atas 2^24 hilang pada f32: fakta lossy dipertahankan.
	sourceInt := mustTensor(t, []float64{16777217}, 1)
	defer sourceInt.Close()
	gotInt := roundTripCast(sourceInt, dtype.Float32)
	if values := t43NumericValues(t, gotInt); len(values) != 1 || values[0] != 16777216 {
		t.Fatalf("cast 16777217 ke f32 = %v, want [16777216]", values)
	}
	gotInt.Close()
}
