package compiler

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// TestGraphValidateRejectsNonTopologicalOrder mempin bug-hunt D5:
// graph hasil deserialisasi dengan urutan consumer-sebelum-producer
// (tetap asiklik) harus ditolak Validate karena planner serial
// mengasumsikan urutan insertion sudah topologis.
func TestGraphValidateRejectsNonTopologicalOrder(t *testing.T) {
	g := NewGraph("g")
	v, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatal(err)
	}
	n1, err := g.AddNode(OpAdd, v, v)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpMul, n1.Outputs[0], n1.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if err := g.Validate(); err != nil {
		t.Fatalf("graph topologis harus lolos: %v", err)
	}
	// Balik urutan node (meniru DTO hasil deserialisasi yang
	// disusun ulang): consumer kini sebelum producer.
	g.nodeOrder[0], g.nodeOrder[1] = g.nodeOrder[1], g.nodeOrder[0]
	if err := g.Validate(); !errors.Is(err, errs.ErrInvalidGraph) {
		t.Fatalf("Validate urutan terbalik: %v, want ErrInvalidGraph", err)
	}
}
