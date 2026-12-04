package quantization

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestDoubleQuantParamsRegressionFixtureV1(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "double_quant_params_v1.bin"))
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	var p DoubleQuantParams
	if err := p.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}
	if p.Version != 1 || p.BlockSize != 4 || p.NumBlocks != 2 {
		t.Fatalf("header mismatch: version=%d block=%d num=%d", p.Version, p.BlockSize, p.NumBlocks)
	}
	if p.ScaleAbsmax != 8 {
		t.Fatalf("ScaleAbsmax=%v want 8", p.ScaleAbsmax)
	}
	wantSQ := []uint8{127, 255}
	wantW := []int8{32, -64, 95, -127, 79, 95, -111, 127}
	if len(p.ScaleQuantized) != len(wantSQ) || len(p.WeightInt8) != len(wantW) {
		t.Fatalf("length mismatch: sq=%d w=%d", len(p.ScaleQuantized), len(p.WeightInt8))
	}
	for i, w := range wantSQ {
		if p.ScaleQuantized[i] != w {
			t.Fatalf("ScaleQuantized[%d]=%d want %d", i, p.ScaleQuantized[i], w)
		}
	}
	for i, w := range wantW {
		if p.WeightInt8[i] != w {
			t.Fatalf("WeightInt8[%d]=%d want %d", i, p.WeightInt8[i], w)
		}
	}

	out, err := DoubleDequantize(&p, 8)
	if err != nil {
		t.Fatalf("DoubleDequantize: %v", err)
	}
	defer out.Close()
	got, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	wantVals := []float32{1.0, -2.0, 3.0, -4.0, 5.0, 6.0, -7.0, 8.0}
	for i, v := range wantVals {
		diff := float64(got[i] - v)
		if diff < 0 {
			diff = -diff
		}
		if diff > 0.02*math_abs(float64(v))+1e-6 {
			t.Fatalf("dequant[%d]=%g want ~%g (diff=%g)", i, got[i], v, diff)
		}
	}
}

// TestDoubleQuantUnmarshalRejectsUnsupportedVersion memastikan UnmarshalBinary
// menolak format versi yang tidak didukung (kebijakan penolakan versi lintas
// versi) daripada menerima data diam-diam.
func TestDoubleQuantUnmarshalRejectsUnsupportedVersion(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()
	params, err := DoubleQuantize(ts, 2)
	if err != nil {
		t.Fatalf("DoubleQuantize: %v", err)
	}
	data, err := params.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}
	// Corrupt version ke 999 (tidak didukung).
	data[0] = 0
	data[1] = 0
	data[2] = 0
	data[3] = 0xE0 // 224

	var p DoubleQuantParams
	if err := p.UnmarshalBinary(data); err == nil {
		t.Fatal("expected error for unsupported version")
	} else if !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("expected ErrUnsupportedSerializationVersion, got %v", err)
	}
}
