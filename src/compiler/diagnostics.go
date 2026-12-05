// Package compiler menyediakan diagnostik terstruktur untuk backend, kernel,
// compiler pass, dan fallback yang dipilih. Diagnostik hanya berisi metadata
// operasi dan identitas backend/pass; tidak pernah memuat nilai tensor/model.
package compiler

import "fmt"

// PassDiagnostic adalah ringkasan data-safe dari satu compiler pass.
type PassDiagnostic struct {
	Pass        string `json:"pass"`
	Applied     bool   `json:"applied"`
	Changed     bool   `json:"changed"`
	NodesBefore int    `json:"nodes_before"`
	NodesAfter  int    `json:"nodes_after"`
	Fallback    bool   `json:"fallback,omitempty"`
	Reason      string `json:"reason,omitempty"`
}

// RunConstantFold menjalankan constant folding dan mengembalikan diagnostik.
func RunConstantFold(g *Graph) (PassDiagnostic, error) {
	diag := PassDiagnostic{Pass: "constant_fold"}
	if g == nil {
		diag.Reason = "nil graph"
		return diag, fmt.Errorf("nil graph")
	}
	diag.Applied = true
	diag.NodesBefore = len(g.Nodes())
	backup := snapshotGraph(g)
	folded, err := constantFold(g)
	diag.NodesAfter = len(g.Nodes())
	diag.Changed = folded > 0
	if err != nil {
		_ = restoreGraph(g, backup)
		diag.NodesAfter = len(g.Nodes())
		diag.Changed = false
		diag.Fallback = true
		diag.Reason = "constant fold failed"
		return diag, err
	}
	if diag.Changed {
		diag.Reason = fmt.Sprintf("folded %d constant operations", folded)
	} else {
		diag.Reason = "no foldable constant operations"
	}
	return diag, nil
}

// RunEliminateDeadCode menjalankan DCE dan mengembalikan diagnostik.
func RunEliminateDeadCode(g *Graph) (PassDiagnostic, error) {
	diag := PassDiagnostic{Pass: "dead_code_elimination"}
	if g == nil {
		diag.Reason = "nil graph"
		return diag, fmt.Errorf("nil graph")
	}
	diag.Applied = true
	diag.NodesBefore = len(g.Nodes())
	err := EliminateDeadCode(g)
	diag.NodesAfter = len(g.Nodes())
	diag.Changed = diag.NodesAfter != diag.NodesBefore
	if err != nil {
		diag.Fallback = true
		diag.Reason = "dead code elimination failed"
		return diag, err
	}
	if diag.Changed {
		diag.Reason = "removed dead nodes"
	} else {
		diag.Reason = "no dead nodes"
	}
	return diag, nil
}

// RunFusion menjalankan fusion pass dan mengembalikan diagnostik.
func RunFusion(g *Graph) (PassDiagnostic, error) {
	diag := PassDiagnostic{Pass: "fusion"}
	if g == nil {
		diag.Reason = "nil graph"
		return diag, fmt.Errorf("nil graph")
	}
	diag.Applied = true
	diag.NodesBefore = len(g.Nodes())
	fused, err := FuseGraph(g)
	diag.NodesAfter = len(g.Nodes())
	diag.Changed = fused > 0
	if err != nil {
		diag.Fallback = true
		diag.Reason = "fusion failed"
		return diag, err
	}
	if diag.Changed {
		diag.Reason = fmt.Sprintf("fused %d node groups", fused)
	} else {
		diag.Reason = "no fusible nodes"
	}
	return diag, nil
}
