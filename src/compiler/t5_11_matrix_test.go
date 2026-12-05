package compiler

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// parseCompatibilityMatrix membaca baris matriks kompatibilitas dari
// COMPILER.md: baris tabel yang sel pertamanya berupa op backticked di dalam
// seksi matriks.
func parseCompatibilityMatrix(t *testing.T) map[string]string {
	t.Helper()
	path := filepath.Join("..", "..", "docs", "public", "guides", "COMPILER.md")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read COMPILER.md: %v", err)
	}
	rows := make(map[string]string)
	inSection := false
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "### Operator and backend compatibility matrix") {
			inSection = true
			continue
		}
		if inSection && strings.HasPrefix(line, "### ") {
			break
		}
		if !inSection {
			continue
		}
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "| `") {
			continue
		}
		end := strings.Index(trimmed[3:], "`")
		if end < 0 {
			continue
		}
		op := trimmed[3 : 3+end]
		rows[op] = trimmed
	}
	return rows
}

// TestCompatibilityMatrixMatchesCode membuktikan acceptance T5.11: matriks
// kompatibilitas publik direproduksi dari kode — himpunan baris sama persis
// dengan RegisteredOps, dan klaim reference/SIMD/BLAS per baris cocok dengan
// coverage matrix compute pada float32/contiguous.
func TestCompatibilityMatrixMatchesCode(t *testing.T) {
	rows := parseCompatibilityMatrix(t)
	registered := RegisteredOps()
	if len(rows) != len(registered) {
		t.Fatalf("matrix rows %d != registered ops %d (rows=%v)", len(rows), len(registered), keysOf(rows))
	}
	coverage := compute.DefaultCPUCoverage()
	for _, op := range registered {
		row, ok := rows[string(op)]
		if !ok {
			t.Fatalf("matrix missing registered op %q", op)
		}
		if isGraphMarkerOp(op) {
			if !strings.Contains(row, "passthrough") {
				t.Errorf("op %q: marker row must state passthrough: %s", op, row)
			}
			continue
		}
		entry, declared := coverage.Lookup(string(op), dtype.Float32, tensor.LayoutContiguous, compute.BackendReference)
		if !declared || entry.Status != compute.CoverageCPUReference {
			t.Fatalf("op %q: expected declared reference coverage for float32/contiguous, got declared=%v status=%v", op, declared, entry.Status)
		}
		if !strings.Contains(row, "reference") {
			t.Errorf("op %q: row must claim reference execution: %s", op, row)
		}
		if _, simdDeclared := coverage.Lookup(string(op), dtype.Float32, tensor.LayoutContiguous, compute.BackendSIMD); simdDeclared {
			if !strings.Contains(row, "SIMD") {
				t.Errorf("op %q: coverage declares SIMD but row does not mention it: %s", op, row)
			}
		} else if strings.Contains(row, "SIMD") {
			t.Errorf("op %q: row claims SIMD without coverage declaration: %s", op, row)
		}
		if _, blasDeclared := coverage.Lookup(string(op), dtype.Float32, tensor.LayoutContiguous, compute.BackendBLAS); blasDeclared {
			if !strings.Contains(row, "BLAS") {
				t.Errorf("op %q: coverage declares BLAS but row does not mention it: %s", op, row)
			}
		} else if strings.Contains(row, "BLAS") {
			t.Errorf("op %q: row claims BLAS without coverage declaration: %s", op, row)
		}
	}
	for op := range rows {
		found := false
		for _, registeredOp := range registered {
			if string(registeredOp) == op {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("matrix row for unregistered op %q", op)
		}
	}
}

func keysOf(rows map[string]string) []string {
	keys := make([]string, 0, len(rows))
	for k := range rows {
		keys = append(keys, k)
	}
	return keys
}

// TestCompatibilityMatrixUnsupportedSurface membuktikan klaim unsupported
// pada matriks: op tak terdaftar dan dtype integer pada op aritmetika gagal
// lowering secara eksplisit (bukan diam-diam dieksekusi).
func TestCompatibilityMatrixUnsupportedSurface(t *testing.T) {
	// Op tak dikenal tidak dapat di-lowering.
	g := NewGraph("t511-unknown")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpType("unknown_op"), in)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if _, err := LowerGraph(g, NewKernelSelector(nil), 1); err == nil {
		t.Fatal("unknown op must fail lowering explicitly")
	}

	// Integer lolos inferensi schema add, tetapi tidak punya coverage kernel
	// CPU sehingga lowering gagal secara eksplisit.
	gi := NewGraph("t511-int-add")
	a, _ := gi.AddValue(dtype.Int32, []int64{2})
	b, _ := gi.AddValue(dtype.Int32, []int64{2})
	add, err := gi.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	if _, err := gi.AddNode(OpOutput, add.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(gi); err != nil {
		t.Fatalf("integer add must pass schema inference: %v", err)
	}
	if _, err := LowerGraph(gi, NewKernelSelector(nil), 1); err == nil {
		t.Fatal("integer add must fail lowering: no CPU kernel coverage (matrix states this)")
	}
}
