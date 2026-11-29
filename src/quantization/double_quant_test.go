package quantization

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestDoubleQuantVersion(t *testing.T) {
	if DoubleQuantVersion != 1 {
		t.Fatalf("DoubleQuantVersion = %d, want 1", DoubleQuantVersion)
	}
}

func TestDoubleQuantRoundTrip(t *testing.T) {
	values := make([]float32, 100)
	for i := range values {
		values[i] = float32(i%50 - 25) // rentang -25..24
	}
	ts, err := tensor.From[float32](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	blockSize := int64(16)
	params, err := DoubleQuantize(ts, blockSize)
	if err != nil {
		t.Fatalf("DoubleQuantize: %v", err)
	}
	if params.Version != DoubleQuantVersion {
		t.Fatalf("Version = %d, want %d", params.Version, DoubleQuantVersion)
	}
	if params.BlockSize != blockSize {
		t.Fatalf("BlockSize = %d, want %d", params.BlockSize, blockSize)
	}
	expectedBlocks := (int64(len(values)) + blockSize - 1) / blockSize
	if params.NumBlocks != expectedBlocks {
		t.Fatalf("NumBlocks = %d, want %d", params.NumBlocks, expectedBlocks)
	}
	if len(params.WeightInt8) != len(values) {
		t.Fatalf("WeightInt8 length = %d, want %d", len(params.WeightInt8), len(values))
	}
	if len(params.ScaleQuantized) != int(params.NumBlocks) {
		t.Fatalf("ScaleQuantized length = %d, want %d", len(params.ScaleQuantized), params.NumBlocks)
	}

	out, err := DoubleDequantize(params, int64(len(values)))
	if err != nil {
		t.Fatalf("DoubleDequantize: %v", err)
	}
	defer out.Close()
	back, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// Toleransi double quant: 2 level kuantisasi, terima error hingga 20%.
	for i, v := range values {
		relErr := math_abs(float64(back[i]-v)) / math_abs(float64(v))
		if relErr > 0.20 {
			t.Fatalf("values[%d] = %g, dequantized = %g, relErr = %g", i, v, back[i], relErr)
		}
	}
}

func TestDoubleQuantMarshalUnmarshal(t *testing.T) {
	values := []float32{1.0, -2.0, 3.0, -4.0, 5.0}
	ts, err := tensor.From[float32](values, int64(len(values)))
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

	var params2 DoubleQuantParams
	if err := params2.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}
	if params2.Version != params.Version {
		t.Fatalf("Version = %d, want %d", params2.Version, params.Version)
	}
	if params2.BlockSize != params.BlockSize {
		t.Fatalf("BlockSize = %d, want %d", params2.BlockSize, params.BlockSize)
	}
	if params2.NumBlocks != params.NumBlocks {
		t.Fatalf("NumBlocks = %d, want %d", params2.NumBlocks, params.NumBlocks)
	}
	if params2.ScaleAbsmax != params.ScaleAbsmax {
		t.Fatalf("ScaleAbsmax = %g, want %g", params2.ScaleAbsmax, params.ScaleAbsmax)
	}
	if len(params2.ScaleQuantized) != len(params.ScaleQuantized) {
		t.Fatalf("ScaleQuantized length = %d, want %d", len(params2.ScaleQuantized), len(params.ScaleQuantized))
	}
	for i := range params.ScaleQuantized {
		if params2.ScaleQuantized[i] != params.ScaleQuantized[i] {
			t.Fatalf("ScaleQuantized[%d] = %d, want %d", i, params2.ScaleQuantized[i], params.ScaleQuantized[i])
		}
	}
	if len(params2.WeightInt8) != len(params.WeightInt8) {
		t.Fatalf("WeightInt8 length = %d, want %d", len(params2.WeightInt8), len(params.WeightInt8))
	}
	for i := range params.WeightInt8 {
		if params2.WeightInt8[i] != params.WeightInt8[i] {
			t.Fatalf("WeightInt8[%d] = %d, want %d", i, params2.WeightInt8[i], params.WeightInt8[i])
		}
	}

	out, err := DoubleDequantize(&params2, int64(len(values)))
	if err != nil {
		t.Fatalf("DoubleDequantize: %v", err)
	}
	defer out.Close()
	back, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	for i, v := range values {
		relErr := math_abs(float64(back[i]-v)) / math_abs(float64(v))
		if relErr > 0.20 {
			t.Fatalf("back[%d] = %g, want ~%g (relErr=%g)", i, back[i], v, relErr)
		}
	}
}

func TestDoubleQuantParamsValidate(t *testing.T) {
	params := DoubleQuantParams{
		Version:        DoubleQuantVersion,
		BlockSize:      4,
		NumBlocks:      2,
		ScaleAbsmax:    1.0,
		ScaleQuantized: []uint8{100, 200},
		WeightInt8:     []int8{1, 2, 3, 4, 5, 6, 7, 8},
	}
	if err := params.Validate(8); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	// Wrong version.
	params2 := params
	params2.Version = 999
	err := params2.Validate(8)
	if err == nil {
		t.Fatal("expected error for wrong version")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	// Zero block size.
	params3 := params
	params3.BlockSize = 0
	err = params3.Validate(8)
	if err == nil {
		t.Fatal("expected error for zero block size")
	}

	// Wrong num blocks.
	params4 := params
	params4.NumBlocks = 999
	err = params4.Validate(8)
	if err == nil {
		t.Fatal("expected error for wrong num blocks")
	}

	// Wrong scale quantized length.
	params5 := params
	params5.ScaleQuantized = []uint8{100}
	if err := params5.Validate(8); err == nil {
		t.Fatal("expected error for wrong scale quantized length")
	}

	// Wrong weight length.
	params6 := params
	params6.WeightInt8 = []int8{1, 2}
	if err := params6.Validate(8); err == nil {
		t.Fatal("expected error for wrong weight length")
	}

	// Zero scale absmax.
	params7 := params
	params7.ScaleAbsmax = 0
	if err := params7.Validate(8); err == nil {
		t.Fatal("expected error for zero scale absmax")
	}
}

func TestDoubleQuantErrors(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	// Nil tensor.
	if _, err := DoubleQuantize(nil, 4); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	// Zero block size.
	if _, err := DoubleQuantize(ts, 0); err == nil {
		t.Fatal("expected error for zero block size")
	}
	// Wrong dtype.
	intTs, err := tensor.From[int32]([]int32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer intTs.Close()
	if _, err := DoubleQuantize(intTs, 4); err == nil {
		t.Fatal("expected error for int32 tensor")
	}
}

func TestDoubleDequantizeErrors(t *testing.T) {
	// Nil params.
	if _, err := DoubleDequantize(nil, 8); err == nil {
		t.Fatal("expected error for nil params")
	}
	// Invalid params.
	p := DoubleQuantParams{Version: 999}
	if _, err := DoubleDequantize(&p, 8); err == nil {
		t.Fatal("expected error for invalid params")
	}
}
