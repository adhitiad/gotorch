package tensor

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestUnmarshalBinaryRejectsActiveTensor(t *testing.T) {
	ten, err := NewTensor(dtype.Float32, 2)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	defer ten.Close()
	if err := ten.UnmarshalBinary([]byte{}); err == nil {
		t.Fatal("expected error for active tensor")
	}
}

func TestCloseIdempotentAndUseAfterClose(t *testing.T) {
	ten, err := NewTensor(dtype.Float32, 2)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := ten.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := ten.Close(); err != nil {
		t.Fatalf("Close second: %v", err)
	}
	if _, err := ten.Metadata(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Metadata after close: %v", err)
	}
	if err := Write(ten, []float32{1, 2}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Write after close: %v", err)
	}
	if _, err := Read[float32](ten); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Read after close: %v", err)
	}
}
