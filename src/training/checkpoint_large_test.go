package training

import (
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Regresi kualifikasi SmolLM2 T34.5: entri optimizer di atas batas lama
// 1 GiB (state float64 model 135M) harus dapat di-marshal dan di-parse
// kembali, sementara metadata tetap dibatasi ketat.
func TestCheckpointLargeOptimizerEntryRoundTrip(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	cp := NewCheckpoint(1, 1, 0.01, 7, model)
	cp.Optimizer = make([]byte, (1<<30)+7)
	cp.Optimizer[0] = 0xAB
	cp.Optimizer[len(cp.Optimizer)-1] = 0xCD
	data, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary entri besar: %v", err)
	}
	decoded := &Checkpoint{}
	if err := decoded.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary entri besar: %v", err)
	}
	if len(decoded.Optimizer) != len(cp.Optimizer) {
		t.Fatalf("optimizer len=%d want %d", len(decoded.Optimizer), len(cp.Optimizer))
	}
	if decoded.Optimizer[0] != 0xAB || decoded.Optimizer[len(decoded.Optimizer)-1] != 0xCD {
		t.Fatal("isi entri optimizer besar berubah")
	}
}

func TestCheckpointMetadataEntryBound(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	cp := NewCheckpoint(1, 1, 0.01, 7, model)
	cp.WithMetadata("notes", strings.Repeat("x", maxCheckpointMetadataBytes+1))
	if _, err := cp.MarshalBinary(); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("metadata oversized err=%v, want ErrShapeOverflow", err)
	}
}
