package tensor

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
)

func TestP1AuditNilTensorErrors(t *testing.T) {
	var tn *Tensor
	if _, err := tn.Metadata(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Metadata nil err=%v", err)
	}
	if _, err := tn.Retain(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Retain nil err=%v", err)
	}
	if err := tn.Close(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Close nil err=%v", err)
	}
	if tn.Valid() {
		t.Fatal("nil tensor should not be valid")
	}
	if _, err := tn.ByteOffset(0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("ByteOffset nil err=%v", err)
	}
	if _, err := tn.Slice(0, 0, 1, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Slice nil err=%v", err)
	}
	if _, err := tn.Narrow(0, 0, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Narrow nil err=%v", err)
	}
	if _, err := tn.Select(0, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Select nil err=%v", err)
	}
	if _, err := tn.Reshape(1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Reshape nil err=%v", err)
	}
	if _, err := tn.Transpose(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Transpose nil err=%v", err)
	}
	if _, err := tn.BroadcastTo(1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("BroadcastTo nil err=%v", err)
	}
	if _, err := tn.Copy(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Copy nil err=%v", err)
	}
	if _, err := At[float32](tn, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("At nil err=%v", err)
	}
	if err := Set[float32](tn, 1, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Set nil err=%v", err)
	}
	if _, err := Read[float32](tn); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Read nil err=%v", err)
	}
	if err := Write[float32](tn, []float32{1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Write nil err=%v", err)
	}
}

func TestP1AuditClosedTensorErrors(t *testing.T) {
	tn, err := NewTensor(dtype.Float32, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := tn.Close(); err != nil {
		t.Fatal(err)
	}
	if tn.Valid() {
		t.Fatal("closed tensor should be invalid")
	}
	if err := tn.Close(); err != nil {
		t.Fatalf("Close idempotent err=%v", err)
	}
	if _, err := tn.Metadata(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Metadata closed err=%v", err)
	}
	if _, err := tn.Retain(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Retain closed err=%v", err)
	}
	if _, err := tn.ByteOffset(0, 0); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("ByteOffset closed err=%v", err)
	}
	if _, err := tn.Copy(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Copy closed err=%v", err)
	}
	if _, err := tn.Slice(0, 0, 1, 1); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Slice closed err=%v", err)
	}
	if _, err := Read[float32](tn); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Read closed err=%v", err)
	}
	if err := Write[float32](tn, []float32{1, 2, 3, 4}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Write closed err=%v", err)
	}
}

func TestP1AuditInvalidDTypeAndShape(t *testing.T) {
	if _, err := NewTensor(dtype.Invalid, 1); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("invalid dtype err=%v", err)
	}
	if _, err := NewTensor(dtype.Float32, -1); err == nil {
		t.Fatal("negative dim should fail")
	}
	if _, err := NewTensor(dtype.Float32, math.MaxInt64, 2); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("overflow shape err=%v", err)
	}
}

func TestP1AuditReadWriteTypeMismatch(t *testing.T) {
	tn, err := From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer tn.Close()
	if _, err := Read[float64](tn); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("Read type mismatch err=%v", err)
	}
	if err := Write[int32](tn, []int32{1, 2, 3, 4}); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("Write type mismatch err=%v", err)
	}
	if err := Write[float32](tn, []float32{1, 2, 3}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Write count mismatch err=%v", err)
	}
}

func TestP1AuditIndexBounds(t *testing.T) {
	tn, err := From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer tn.Close()
	if _, err := At[float32](tn, -1, 0); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("negative index err=%v", err)
	}
	if _, err := At[float32](tn, 2, 0); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("OOB index err=%v", err)
	}
	if _, err := At[float32](tn, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("rank mismatch err=%v", err)
	}
	if err := Set[float32](tn, 9, 0, 2); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("Set OOB err=%v", err)
	}
}

func TestP1AuditSliceNarrowSelectBounds(t *testing.T) {
	tn, err := From([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer tn.Close()
	if _, err := tn.Slice(0, -1, 1, 1); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("slice negative start err=%v", err)
	}
	if _, err := tn.Slice(0, 0, 3, 1); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("slice end OOB err=%v", err)
	}
	if _, err := tn.Slice(0, 1, 0, 1); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("slice end<start err=%v", err)
	}
	if _, err := tn.Slice(0, 0, 1, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("slice step 0 err=%v", err)
	}
	if _, err := tn.Slice(2, 0, 1, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("slice bad axis err=%v", err)
	}
	if _, err := tn.Narrow(0, 0, 3); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("narrow length OOB err=%v", err)
	}
	if _, err := tn.Narrow(0, -1, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("narrow negative start err=%v", err)
	}
	if _, err := tn.Select(1, 3); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("select OOB err=%v", err)
	}
	if _, err := tn.Select(-1, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("select bad axis err=%v", err)
	}
}

func TestP1AuditReshapeBroadcastErrors(t *testing.T) {
	tn, err := From([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer tn.Close()
	if _, err := tn.Reshape(4, 2); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("reshape element count err=%v", err)
	}
	tr, err := tn.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	if _, err := tr.Reshape(2, 3); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("reshape non-contig err=%v", err)
	}
	if _, err := tn.BroadcastTo(2, 2); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("broadcast incompatible err=%v", err)
	}
}

func TestP1AuditOverlappingBroadcastWrite(t *testing.T) {
	base, err := From([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	view, err := base.Reshape(3, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer view.Close()
	b, err := view.BroadcastTo(3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	err = Write(b, make([]float32, 6))
	if !errors.Is(err, errs.ErrOverlappingWrite) {
		t.Fatalf("overlapping broadcast write err=%v", err)
	}
	// explicit Set on one logical index tetap didefinisikan
	if err := Set[float32](b, 9, 0, 1); err != nil {
		t.Fatalf("Set on broadcast view: %v", err)
	}
	v, err := At[float32](b, 0, 0)
	if err != nil || v != 9 {
		t.Fatalf("aliased read got (%v,%v)", v, err)
	}
}

func TestP1AuditMetadataValidation(t *testing.T) {
	sh, err := shape.New(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewStridedMetadata(dtype.Float32, sh, []int64{2}); !errors.Is(err, errs.ErrInvalidLayout) {
		t.Fatalf("stride count err=%v", err)
	}
	if _, err := NewStridedMetadata(dtype.Float32, sh, []int64{2, -1}); !errors.Is(err, errs.ErrInvalidLayout) {
		t.Fatalf("negative stride err=%v", err)
	}
	if _, err := NewStridedMetadata(dtype.Invalid, sh, []int64{2, 1}); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("invalid dtype err=%v", err)
	}
}

func TestP1AuditAllocatorValidation(t *testing.T) {
	if _, err := NewTensorWithAllocator(nil, dtype.Float32, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil allocator err=%v", err)
	}
	// allocator yang mengembalikan handle salah ukuran
	bad := badSizeAllocator{size: 1}
	if _, err := NewTensorWithAllocator(bad, dtype.Float32, 2); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("bad allocator size err=%v", err)
	}
}

type badSizeAllocator struct{ size int64 }

func (a badSizeAllocator) Allocate(_ context.Context, _ int64) (storage.Storage, error) {
	return storage.NewHeapAllocator().Allocate(context.Background(), a.size)
}
