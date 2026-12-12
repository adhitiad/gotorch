package quantization

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func mustQuantTensor[T tensor.Element](t *testing.T, values []T, dims ...int64) *tensor.Tensor {
	t.Helper()
	v, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestQuantizedMatMulHugeOutputRejectedBeforeAllocation(t *testing.T) {
	a := mustQuantTensor(t, make([]int8, 2_000_000), 2_000_000, 1)
	defer a.Close()
	b := mustQuantTensor(t, make([]int8, 2_000_000), 1, 2_000_000)
	defer b.Close()
	params := QuantParams{Scheme: SchemePerTensor, Scales: []float64{1}, ZeroPoints: []int64{0}}
	if _, err := QuantizedMatMul(a, b, params, params); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("QuantizedMatMul huge error = %v, want ErrResourceExhausted", err)
	}
	if _, err := QuantizedMatMulBlockwise(a, b, BlockWeightQuantParams{}, BlockWeightQuantParams{}); err == nil {
		t.Fatal("QuantizedMatMulBlockwise huge dims succeeded unexpectedly (params may reject first)")
	}
}

func TestBlockedDequantizeRejectsOverflowingDims(t *testing.T) {
	nf4 := &NF4BlockedTensor{Dims: []int64{math.MaxInt64, 2}, BlockSize: 64}
	if _, err := DequantizeNF4Blocked(nf4); err == nil {
		t.Fatal("NF4 dequantize with overflowing dims succeeded, want error")
	}
	fp4 := &FP4BlockedTensor{Dims: []int64{math.MaxInt64, 2}, BlockSize: 64}
	if _, err := DequantizeFP4Blocked(fp4); err == nil {
		t.Fatal("FP4 dequantize with overflowing dims succeeded, want error")
	}
	neg := &NF4BlockedTensor{Dims: []int64{-3}, BlockSize: 64}
	if _, err := DequantizeNF4Blocked(neg); err == nil {
		t.Fatal("NF4 dequantize with negative dim succeeded, want error")
	}
}

func TestQuantizeRejectsNaNInputs(t *testing.T) {
	params := QuantParams{Scheme: SchemePerTensor, Scales: []float64{1}, ZeroPoints: []int64{0}}
	nanTensor := mustQuantTensor(t, []float32{float32(math.NaN()), 1}, 2)
	defer nanTensor.Close()
	if _, err := QuantizeInt8(nanTensor, params); err == nil {
		t.Fatal("QuantizeInt8(NaN) succeeded, want error")
	}
	if _, err := QuantizeNF4Blocked(nanTensor, 2); err == nil {
		t.Fatal("QuantizeNF4Blocked(NaN) succeeded, want error")
	}
	infTensor := mustQuantTensor(t, []float32{float32(math.Inf(1)), 1}, 2)
	defer infTensor.Close()
	if _, err := QuantizeNF4Blocked(infTensor, 2); err == nil {
		t.Fatal("QuantizeNF4Blocked(+Inf) succeeded, want error")
	}
}

func TestAbsmaxValidationRejectsNaNAndInf(t *testing.T) {
	state := &Optim8State{Format: Optim8StateAbsmax, Absmax: float32(math.NaN()), Values: []int8{1}}
	if err := state.Validate(1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Optim8 NaN absmax error = %v, want ErrInvalidArgument", err)
	}
	state.Absmax = float32(math.Inf(1))
	if err := state.Validate(1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Optim8 +Inf absmax error = %v, want ErrInvalidArgument", err)
	}
	blockState := &Optim8State{Format: Optim8StateBlockwise, BlockSize: 2, BlockAbsmaxes: []float32{float32(math.NaN())}, Values: []int8{1, 2}}
	if err := blockState.Validate(2); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Optim8 block NaN absmax error = %v, want ErrInvalidArgument", err)
	}
	dq := DoubleQuantParams{
		Version:        DoubleQuantVersion,
		BlockSize:      2,
		NumBlocks:      1,
		ScaleAbsmax:    float32(math.Inf(1)),
		ScaleQuantized: []uint8{0},
		WeightInt8:     []int8{0, 1},
	}
	if err := dq.Validate(2); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("DoubleQuant +Inf scale absmax error = %v, want ErrInvalidArgument", err)
	}
}

func TestFusedMatMulRejectsAliasedOutput(t *testing.T) {
	x := []float32{1, 100}
	codes := []byte{1, 0, 0, 1}
	if err := FusedMatMulInt8PerRow(x, 1, 2, 2, codes, []float64{1, 1}, []int64{0, 0}, x); err == nil {
		t.Fatal("FusedMatMulInt8PerRow with aliased output succeeded, want error")
	}
	if err := FusedMatMulInt4PerRow(x, 1, 2, 2, []byte{0x10, 0x01}, []float64{1, 1}, []int64{0, 0}, x); err == nil {
		t.Fatal("FusedMatMulInt4PerRow with aliased output succeeded, want error")
	}
}
