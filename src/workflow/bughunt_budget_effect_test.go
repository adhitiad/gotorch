package workflow

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Regresi D2-4: efek idempotensi tidak boleh ter-commit bila run
// kemudian ditolak budget pasca-handler. Retry harus menjalankan
// handler lagi, bukan melewatkannya secara diam-diam dengan
// output nil.
func TestEngineBudgetRejectionDoesNotCommitEffect(t *testing.T) {
	calls := 0
	node := testNode("tool1", NodeTool, nil, TransformFunc(func(in NodeInput) (any, error) {
		calls++
		return strings.Repeat("x", 100), nil
	}))
	node.IdempotencyKey = "charge"
	def := &Definition{Name: "budget-effect", Version: "1", Nodes: []Node{node}}
	registry := NewEffectRegistry()
	effectKey := fmt.Sprintf("%s|%s|%d", "charge", "tool1", 0)

	_, err := NewEngine().Run(context.Background(), def, nil, RunOptions{
		Effects: registry,
		Budget:  Budget{MaxOutputBytes: 10},
	})
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("run1 err = %v, want ErrResourceExhausted", err)
	}
	if calls != 1 {
		t.Fatalf("handler calls after run1 = %d, want 1", calls)
	}
	if registry.Has(effectKey) {
		t.Fatal("effect committed despite budget rejection of the run")
	}

	run2, err := NewEngine().Run(context.Background(), def, nil, RunOptions{
		Effects: registry,
		Budget:  Budget{MaxOutputBytes: 1000},
	})
	if err != nil {
		t.Fatalf("run2: %v", err)
	}
	if calls != 2 {
		t.Fatalf("handler calls after retry = %d, want 2 (handler harus jalan lagi)", calls)
	}
	if run2.Result == nil {
		t.Fatal("run2 result is nil, want output handler")
	}
}
