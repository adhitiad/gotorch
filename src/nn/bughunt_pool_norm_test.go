package nn

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// TestAvgPoolEmptyWindowIsError mempin bug-hunt B6: jendela yang
// sepenuhnya di padding menghasilkan error seperti MaxPool dan
// backward AvgPool, bukan NaN diam-diam dari 0/0.
func TestAvgPoolEmptyWindowIsError(t *testing.T) {
	input := tensorData{
		values: []float64{1, 2, 3, 4},
		dtype:  dtype.Float64,
		dims:   []int64{1, 1, 2, 2},
	}
	// kernel 2x2, stride 2, pad 2: output (0,0) seluruhnya padding.
	if _, err := avgPoolData(input, []int64{2, 2, 2, 2}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("avgPool jendela kosong: %v, want ErrInvalidShape", err)
	}
	// Konfigurasi normal tetap bekerja.
	out, err := avgPoolData(input, []int64{2, 2, 1, 0})
	if err != nil {
		t.Fatalf("avgPool normal: %v", err)
	}
	if len(out.values) != 1 || out.values[0] != 2.5 {
		t.Fatalf("avgPool normal = %v, want [2.5]", out.values)
	}
}

// TestNormAndDropoutRejectNaNConfig mempin bug-hunt B8: NaN lolos
// dari perbandingan rentang klasik (<= 0 / >= 1 selalu false untuk
// NaN) dan harus ditolak eksplisit.
func TestNormAndDropoutRejectNaNConfig(t *testing.T) {
	if _, err := NewDropout("d", DropoutConfig{Probability: math.NaN()}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("dropout NaN: %v, want ErrInvalidArgument", err)
	}
	if _, err := NewDropout("d", DropoutConfig{Probability: math.Inf(1)}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("dropout Inf: %v, want ErrInvalidArgument", err)
	}
	if _, err := NewLayerNorm("ln", LayerNormConfig{Features: 4, Epsilon: math.NaN()}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("layernorm NaN epsilon: %v, want ErrInvalidArgument", err)
	}
	if _, err := NewRMSNorm("rn", RMSNormConfig{Features: 4, Epsilon: math.Inf(1)}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("rmsnorm Inf epsilon: %v, want ErrInvalidArgument", err)
	}
}
