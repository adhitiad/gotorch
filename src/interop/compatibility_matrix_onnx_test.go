package interop

import (
	"sort"
	"testing"
)

// TestONNXCompatibilityMatrixMatchesRegistry membuktikan derivasi record ONNX
// dari registry eksekusi tertutup: matriks valid, satu record per operator,
// kunci unik, dan setiap operator registry terwakili tepat sekali tanpa
// menambah klaim L5.
func TestONNXCompatibilityMatrixMatchesRegistry(t *testing.T) {
	m := ONNXCompatibilityMatrix()
	if err := m.Validate(); err != nil {
		t.Fatalf("ONNX compatibility matrix invalid: %v", err)
	}
	ops := ExecutableOperators()
	if len(ops) == 0 {
		t.Fatal("executable registry is empty; test would be vacuous")
	}
	if len(m.Records) != len(ops) {
		t.Fatalf("records=%d, want %d (one per registry op)", len(m.Records), len(ops))
	}
	pending := make(map[string]bool, len(ops))
	for _, op := range ops {
		pending["registry:"+op.ONNXOp] = true
	}
	for _, r := range m.Records {
		if r.Format != ArtifactFormatONNX {
			t.Fatalf("record format=%v, want onnx", r.Format)
		}
		if r.SupportLevel != InteropL4InferenceExecuted {
			t.Fatalf("record %q level=%v, want L4 (no L5 claim)", r.ModelRevision, r.SupportLevel)
		}
		if !pending[r.ModelRevision] {
			t.Fatalf("record %q does not map to a distinct registry operator", r.ModelRevision)
		}
		delete(pending, r.ModelRevision)
	}
	if len(pending) != 0 {
		t.Fatalf("registry ops without records: %v", pending)
	}
}

// TestCompatibilityMatricesCombinedValidate menjaga konsistensi saat semua
// matriks deklaratif digabung: setiap record valid, tidak ada kunci kombinasi
// duplikat antar matriks, dan hasil gabungan lolos Validate.
func TestCompatibilityMatricesCombinedValidate(t *testing.T) {
	var records []CompatibilityRecord
	for name, matrix := range map[string]CompatibilityMatrix{
		"task41": Task41CompatibilityMatrix(),
		"corpus": CorpusCompatibilityMatrix(),
		"onnx":   ONNXCompatibilityMatrix(),
		"gguf":   GGUFCompatibilityMatrix(),
	} {
		if err := matrix.Validate(); err != nil {
			t.Fatalf("%s matrix invalid: %v", name, err)
		}
		records = append(records, matrix.Records...)
	}
	sort.Slice(records, func(i, j int) bool { return records[i].key() < records[j].key() })
	for i := 1; i < len(records); i++ {
		if records[i-1].key() == records[i].key() {
			t.Fatalf("duplicate compatibility key across matrices: %q", records[i-1].key())
		}
	}
	combined := CompatibilityMatrix{SchemaVersion: CompatibilityMatrixSchemaVersion, Records: records}
	if err := combined.Validate(); err != nil {
		t.Fatalf("combined matrix invalid: %v", err)
	}
}
