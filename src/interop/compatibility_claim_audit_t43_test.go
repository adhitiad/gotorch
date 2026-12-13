package interop

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// t43RequireEvidenceAnchorResolves membuktikan satu jangkar bukti matriks
// menunjuk berkas repo yang ada dan, bila berbentuk path:TestX, fungsi test
// dengan nama persis itu benar-benar ada di berkas tersebut.
func t43RequireEvidenceAnchorResolves(t *testing.T, anchor string) {
	t.Helper()
	path := anchor
	funcName := ""
	if idx := strings.LastIndex(anchor, ":Test"); idx >= 0 {
		path = anchor[:idx]
		funcName = anchor[idx+1:]
	}
	full := filepath.Join(fixtureCorpusRepoRoot(t), filepath.FromSlash(path))
	data, err := os.ReadFile(full)
	if err != nil {
		t.Fatalf("evidence anchor %q: berkas tidak terbaca: %v", anchor, err)
	}
	if funcName != "" && !strings.Contains(string(data), "func "+funcName+"(") {
		t.Fatalf("evidence anchor %q: fungsi %s tidak ada di %s", anchor, funcName, path)
	}
}

// TestT43MatrixEvidenceAnchorsResolve memvalidasi kedua matriks bawaan
// (TASK_41 dan korpus T43.2) dan memastikan setiap jangkar bukti terurai
// ke berkas/fungsi nyata di repo.
func TestT43MatrixEvidenceAnchorsResolve(t *testing.T) {
	for name, matrix := range map[string]CompatibilityMatrix{
		"task41": Task41CompatibilityMatrix(),
		"corpus": CorpusCompatibilityMatrix(),
	} {
		if err := matrix.Validate(); err != nil {
			t.Fatalf("%s matrix invalid: %v", name, err)
		}
		for _, record := range matrix.Records {
			for _, anchor := range record.Evidence {
				t43RequireEvidenceAnchorResolves(t, anchor)
			}
		}
	}
	// Gabungan kedua matriks juga harus valid sebagai satu matriks:
	// kunci kombinasi antar-matriks tidak boleh bertabrakan dan urutan
	// gabungan terurut deterministik.
	combined := CompatibilityMatrix{
		SchemaVersion: CompatibilityMatrixSchemaVersion,
		Records:       append(append([]CompatibilityRecord{}, Task41CompatibilityMatrix().Records...), CorpusCompatibilityMatrix().Records...),
	}
	sort.Slice(combined.Records, func(i, j int) bool { return combined.Records[i].key() < combined.Records[j].key() })
	if err := combined.Validate(); err != nil {
		t.Fatalf("combined matrix invalid: %v", err)
	}
}

// TestT43SupportLevelClaimsBounded adalah audit klaim T43.2: tidak ada
// record matriks bawaan di atas L4, tidak ada klaim L3 mandiri, tokenizer
// Qwen secara eksplisit dinyatakan belum terparitas-ID, dan bukti paritas
// env-gated (SmolLM2/tokenizer) tidak dipakai sebagai jangkar promosi
// matriks mana pun.
func TestT43SupportLevelClaimsBounded(t *testing.T) {
	task41 := Task41CompatibilityMatrix()
	corpusMatrix := CorpusCompatibilityMatrix()
	records := append(append([]CompatibilityRecord{}, task41.Records...), corpusMatrix.Records...)
	evidenceCited := make(map[string]struct{})
	for _, record := range records {
		if record.SupportLevel > InteropL4InferenceExecuted {
			t.Fatalf("record %+v mengklaim level di atas L4 yang tidak dibuktikan", record)
		}
		if record.SupportLevel == InteropL3ModelAssembled {
			t.Fatalf("record %+v mengklaim L3 mandiri; assembly hanya boleh lewat bukti L4 quantized", record)
		}
		for _, anchor := range record.Evidence {
			evidenceCited[anchor] = struct{}{}
		}
		if strings.Contains(record.Tokenizer, "qwen2-tokenizer.json") {
			if record.SupportLevel != InteropL4InferenceExecuted {
				t.Fatalf("record tokenizer Qwen level = %d, want L4", record.SupportLevel)
			}
			if !strings.Contains(record.Tokenizer, "not parity-tested") {
				t.Fatalf("record tokenizer Qwen tidak menyatakan belum terparitas-ID: %q", record.Tokenizer)
			}
		}
		if record.Tokenizer == "n/a-tensor-level" && record.SupportLevel != InteropL2TensorDataLoaded {
			t.Fatalf("record tensor-level level = %d, want L2", record.SupportLevel)
		}
		if record.SupportLevel == InteropL4InferenceExecuted {
			found := false
			for _, anchor := range record.Evidence {
				if strings.HasSuffix(anchor, ":TestPinnedQuantizedAssemblyForwardParity") {
					found = true
				}
			}
			if !found {
				t.Fatalf("record L4 tanpa jangkar assembly parity: %+v", record)
			}
		}
	}
	for _, anchor := range []string{
		"src/data/tokenizer_hf_test.go:TestHuggingFaceByteLevelTokenizerPinnedParity",
		"src/interop/hf_checkpoint_qual_test.go:TestSmolLM2PinnedCheckpointQualification",
	} {
		t43RequireEvidenceAnchorResolves(t, anchor)
		for cited := range evidenceCited {
			if cited == anchor {
				t.Fatalf("bukti env-gated %q dipakai sebagai jangkar matriks; promosi dilarang", anchor)
			}
		}
	}
	// Matriks korpus menjangkau tepat tujuh format terdaftar pada L2 untuk
	// baris generator, ditambah lima baris migrasi TASK_40.
	if len(corpusMatrix.Records) != 12 {
		t.Fatalf("corpus matrix records = %d, want 12 (7 format + 5 migrasi)", len(corpusMatrix.Records))
	}
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	for _, format := range registry.Formats() {
		rng, _ := ArtifactFormatVersionRange(format)
		adapter, err := registry.Lookup(format, rng.Min)
		if err != nil {
			t.Fatal(err)
		}
		if adapter.Capabilities().Trainable {
			t.Fatalf("adapter %s mengklaim Trainable; tidak ada record L7 yang dibuktikan", format)
		}
	}
}
