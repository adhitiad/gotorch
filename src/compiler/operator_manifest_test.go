package compiler

import (
	"encoding/json"
	"testing"
)

// TestOperatorManifestDeterministic membuktikan dua pemanggilan manifest
// menghasilkan byte JSON identik (urutan op terurut, field stabil, tanpa map).
func TestOperatorManifestDeterministic(t *testing.T) {
	first, err := OperatorManifestJSON()
	if err != nil {
		t.Fatalf("OperatorManifestJSON: %v", err)
	}
	second, err := OperatorManifestJSON()
	if err != nil {
		t.Fatalf("OperatorManifestJSON kedua: %v", err)
	}
	if string(first) != string(second) {
		t.Fatal("manifest tidak deterministik antar pemanggilan")
	}
}

// TestOperatorManifestCompleteness membuktikan manifest memuat tepat semua op
// terdaftar (tidak lebih, tidak kurang) dengan ir_version yang benar.
func TestOperatorManifestCompleteness(t *testing.T) {
	manifest := NewOperatorManifest()
	registered := RegisteredOps()
	if len(manifest.Ops) != len(registered) {
		t.Fatalf("manifest ops %d != registered %d", len(manifest.Ops), len(registered))
	}
	if manifest.IRVersion != IRVersion {
		t.Fatalf("ir_version %d != IRVersion %d", manifest.IRVersion, IRVersion)
	}
	for i, op := range registered {
		if manifest.Ops[i].Name != string(op) {
			t.Fatalf("ops[%d] = %q, want %q (urutan harus mengikuti RegisteredOps)", i, manifest.Ops[i].Name, op)
		}
	}
	// JSON round-trip.
	data, err := OperatorManifestJSON()
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var decoded OperatorManifest
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(decoded.Ops) != len(manifest.Ops) {
		t.Fatalf("round-trip ops %d != %d", len(decoded.Ops), len(manifest.Ops))
	}
}

// TestOperatorManifestCoverageSemantics membuktikan klaim coverage manifest
// cocok dengan semantik matriks kompatibilitas (TestCompatibilityMatrixMatchesCode):
// reference dideklarasikan untuk semua op non-marker; SIMD/BLAS hanya pada op
// yang coverage-nya benar-benar dideklarasikan.
func TestOperatorManifestCoverageSemantics(t *testing.T) {
	byName := make(map[string]OperatorManifestEntry)
	for _, entry := range NewOperatorManifest().Ops {
		byName[entry.Name] = entry
	}

	markers := []string{string(OpPlaceholder), string(OpConstant), string(OpOutput)}
	for _, name := range markers {
		entry, ok := byName[name]
		if !ok {
			t.Fatalf("marker %q tidak ada di manifest", name)
		}
		if !entry.Marker || entry.Reference || entry.SIMD || entry.BLAS {
			t.Fatalf("marker %q: marker=%v reference=%v simd=%v blas=%v, semua klaim kernel harus false",
				name, entry.Marker, entry.Reference, entry.SIMD, entry.BLAS)
		}
	}

	cases := []struct {
		name                  string
		reference, simd, blas bool
	}{
		// add: coverage reference + SIMD float32/contiguous terdokumentasi.
		{string(OpAdd), true, true, false},
		// matmul: reference + SIMD + BLAS (satu-satunya keluarga BLAS).
		{string(OpMatMul), true, true, true},
		// fused_sigmoid_mul: hanya reference (tanpa kernel SIMD per-op).
		{string(OpType(FusedSigmoidMul)), true, false, false},
	}
	for _, tc := range cases {
		entry, ok := byName[tc.name]
		if !ok {
			t.Fatalf("op %q tidak ada di manifest", tc.name)
		}
		if entry.Reference != tc.reference || entry.SIMD != tc.simd || entry.BLAS != tc.blas {
			t.Fatalf("op %q coverage = ref:%v simd:%v blas:%v, want ref:%v simd:%v blas:%v",
				tc.name, entry.Reference, entry.SIMD, entry.BLAS, tc.reference, tc.simd, tc.blas)
		}
	}

	// Semua op non-marker punya klaim reference (konsisten dengan matriks).
	for name, entry := range byName {
		if !entry.Marker && !entry.Reference {
			t.Errorf("op non-marker %q tanpa klaim reference float32/contiguous", name)
		}
	}
}

// TestOperatorManifestArity membuktikan arity schema termanifest dengan benar.
func TestOperatorManifestArity(t *testing.T) {
	byName := make(map[string]OperatorManifestEntry)
	for _, entry := range NewOperatorManifest().Ops {
		byName[entry.Name] = entry
	}
	add := byName[string(OpAdd)]
	if add.MinInputs != 2 || add.MaxInputs != 2 || add.MinOutputs != 1 || add.MaxOutputs != 1 {
		t.Fatalf("add arity = in[%d..%d] out[%d..%d], want in[2..2] out[1..1]",
			add.MinInputs, add.MaxInputs, add.MinOutputs, add.MaxOutputs)
	}
	chain := byName[string(OpType(FusedElementwiseChain))]
	if chain.MinInputs != 3 || chain.MaxInputs != 3 {
		t.Fatalf("fused_elementwise_chain arity = in[%d..%d], want in[3..3]", chain.MinInputs, chain.MaxInputs)
	}
}
