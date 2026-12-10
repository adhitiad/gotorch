package training

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Bug hunt C10: computeCrossEntropyLoss harus mengembalikan error
// (bukan panic index) untuk logits <3 dimensi atau vocabSize 0,
// seperti sibling DPO/PPO.
func TestBughuntComputeCrossEntropyLossBadDims(t *testing.T) {
	if _, _, _, err := computeCrossEntropyLoss([]float32{1, 2, 3}, []int64{1, 3}, []int64{0}, []bool{true}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("2-D logits err=%v, want ErrInvalidArgument", err)
	}
	if _, _, _, err := computeCrossEntropyLoss([]float32{}, []int64{1, 1, 0}, []int64{0}, []bool{true}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero vocab err=%v, want ErrInvalidArgument", err)
	}
}
