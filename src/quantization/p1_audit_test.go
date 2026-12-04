package quantization

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestQuantizationErrorPaths(t *testing.T) {
	if _, err := QuantizeNF4Blocked(nil, 64); err == nil {
		t.Fatal("QuantizeNF4Blocked nil: expected error")
	}
	if _, err := QuantizeFP4Blocked(nil, 64); err == nil {
		t.Fatal("QuantizeFP4Blocked nil: expected error")
	}
	if _, err := DequantizeNF4Blocked(nil); err == nil {
		t.Fatal("DequantizeNF4Blocked nil: expected error")
	}
	if _, err := DequantizeFP4Blocked(nil); err == nil {
		t.Fatal("DequantizeFP4Blocked nil: expected error")
	}

	val, err := tensor.From[float64]([]float64{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatalf("From: %v", err)
	}
	defer val.Close()

	if _, err := QuantizeNF4Blocked(val, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("QuantizeNF4Blocked blockSize 0: %v", err)
	}
	if _, err := QuantizeFP4Blocked(val, -1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("QuantizeFP4Blocked blockSize -1: %v", err)
	}

	if _, err := ConvertTensorToFloat16(nil); err == nil {
		t.Fatal("ConvertTensorToFloat16 nil: expected error")
	}
}
