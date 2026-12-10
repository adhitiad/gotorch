package training

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/optim"
)

// Norma global dari gradien finite sangat besar tidak boleh overflow
// ke +Inf (yang kemudian menskalakan semua gradien menjadi nol).
func TestBughuntGradientClipNormExtremeScale(t *testing.T) {
	_, ctx, param := policyRig(t, []float64{0, 0})
	setPolicyGrad(t, ctx, param, []float64{1e200, 1e200})
	params := []optim.Param{{Name: "w", Parameter: param}}

	clipper := NewGradientClipper(1.0)
	norm, scale, err := clipper.Clip(ctx, params)
	if err != nil {
		t.Fatal(err)
	}
	wantNorm := 1.4142135623730951e200
	if math.IsInf(norm, 0) || math.IsNaN(norm) || math.Abs(norm/wantNorm-1) > 1e-12 {
		t.Fatalf("norm=%v, want ~%v finite", norm, wantNorm)
	}
	if scale == 0 || math.IsInf(scale, 0) {
		t.Fatalf("scale=%v, want ~%v", scale, 1.0/wantNorm)
	}
	got := readPolicyGrad(t, ctx, param)
	for i, v := range got {
		if math.Abs(v-0.7071067811865476) > 1e-12 {
			t.Fatalf("grad[%d]=%v, want ~0.7071 (terklip ke norma 1)", i, v)
		}
	}
}

// Konfigurasi clipper non-finite (NaN/Inf) harus ditolak dengan error
// saat Clip dipanggil, bukan diam-diam menonaktifkan clipping.
func TestBughuntGradientClipperRejectsNonFiniteConfig(t *testing.T) {
	_, ctx, param := policyRig(t, []float64{0, 0})
	setPolicyGrad(t, ctx, param, []float64{3, 4})
	params := []optim.Param{{Name: "w", Parameter: param}}

	for name, clipper := range map[string]*GradientClipper{
		"NaN norm":       NewGradientClipper(math.NaN()),
		"Inf norm":       NewGradientClipper(math.Inf(1)),
		"NaN value":      NewGradientClipperWithConfig(GradientClipConfig{MaxNorm: 1, MaxValue: math.NaN()}),
		"Inf value only": NewGradientClipperWithConfig(GradientClipConfig{MaxValue: math.Inf(1)}),
	} {
		if _, _, err := clipper.Clip(ctx, params); err == nil {
			t.Fatalf("%s: Clip menerima konfigurasi non-finite tanpa error", name)
		}
	}
	// Gradien tidak berubah oleh penolakan di atas.
	assertPolicyValues(t, "gradien utuh", readPolicyGrad(t, ctx, param), []float64{3, 4})
}
