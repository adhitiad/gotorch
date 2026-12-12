package quantization

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func nvfp4Tensor(t *testing.T, values []uint8, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

// Fixture tangan NVFP4: out=1, in=32 (2 grup mikro @16).
// packed byte0: codes [1,2] -> 0.5, 1.0; mikro grup0 E4M3 0x38=1.0;
// global 2.0. Elemen 16: code 3 (1.5) dengan mikro grup1 0x40=2.0 -> 6.0.
func TestDequantizeNVFP4WeightGolden(t *testing.T) {
	packed := make([]uint8, 16)
	packed[0] = 0x21
	packed[8] = 0x03 // col16 code3 low nibble
	packedTensor := nvfp4Tensor(t, packed, 1, 16)
	micro := nvfp4Tensor(t, []uint8{0x38, 0x40}, 1, 2)
	out, err := DequantizeNVFP4Weight(packedTensor, micro, 2.0, NVFP4Config{})
	if err != nil {
		t.Fatalf("DequantizeNVFP4Weight: %v", err)
	}
	defer out.Close()
	values, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read out: %v", err)
	}
	if len(values) != 32 {
		t.Fatalf("out len = %d, want 32", len(values))
	}
	if values[0] != 1 || values[1] != 2 {
		t.Fatalf("values[0..1] = %v %v, want 1 2 (0.5*1*2, 1*1*2)", values[0], values[1])
	}
	if values[16] != 6 {
		t.Fatalf("values[16] = %v, want 6 (1.5*2*2)", values[16])
	}
}

func TestDequantizeNVFP4WeightPartialAndRejections(t *testing.T) {
	// Grup parsial: in=20, grup mikro kedua hanya 4 elemen.
	packed := make([]uint8, 10)
	packed[9] = 0x02 // col18 code2=1 (low), col19 code0
	packedTensor := nvfp4Tensor(t, packed, 1, 10)
	micro := nvfp4Tensor(t, []uint8{0x38, 0x38}, 1, 2)
	out, err := DequantizeNVFP4Weight(packedTensor, micro, 1.0, NVFP4Config{InFeatures: 20})
	if err != nil {
		t.Fatalf("partial NVFP4: %v", err)
	}
	defer out.Close()
	values, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read partial: %v", err)
	}
	if len(values) != 20 || values[18] != 1 || values[19] != 0 {
		t.Fatalf("partial values[18]=%v [19]=%v len=%d, want 1 0 20", values[18], values[19], len(values))
	}

	// Mikro NaN mempropagasikan NaN ke grupnya (semantik decode).
	nanMicro := nvfp4Tensor(t, []uint8{0x7F, 0x38}, 1, 2)
	nanPacked := nvfp4Tensor(t, packed, 1, 10)
	nanOut, err := DequantizeNVFP4Weight(nanPacked, nanMicro, 1.0, NVFP4Config{InFeatures: 20})
	if err != nil {
		t.Fatalf("NaN micro decode: %v", err)
	}
	defer nanOut.Close()
	nanValues, err := tensor.Read[float32](nanOut)
	if err != nil {
		t.Fatalf("Read NaN out: %v", err)
	}
	if !math.IsNaN(float64(nanValues[0])) {
		t.Fatalf("values[0] with NaN micro = %v, want NaN", nanValues[0])
	}
	if math.IsNaN(float64(nanValues[18])) {
		t.Fatalf("values[18] in finite group must not be NaN")
	}

	// Global scale negatif/NaN ditolak; bentuk mikro salah ditolak.
	if _, err := DequantizeNVFP4Weight(packedTensor, micro, -1, NVFP4Config{InFeatures: 20}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative global scale error = %v, want ErrInvalidArgument", err)
	}
	wrongMicro := nvfp4Tensor(t, []uint8{0x38}, 1, 1)
	if _, err := DequantizeNVFP4Weight(packedTensor, wrongMicro, 1.0, NVFP4Config{InFeatures: 20}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("wrong micro shape error = %v, want ErrInvalidArgument", err)
	}
}
