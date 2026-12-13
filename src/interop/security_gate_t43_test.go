package interop

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestT43SecurityNoPickleInCore memperluas gerbang pickle TASK_11/T43.4 ke
// seluruh core (src/**, bukan hanya paket interop): tidak ada pemanggilan
// gob/pickle/torch.load pada baris kode non-test. Baris daftar penolakan
// ekstensi eksplisit (.pt/.pth/.bin/.pkl/.pickle/.ckpt) dikecualikan sama
// seperti audit yang sudah ada, karena baris itu justru menolak formatnya.
func TestT43SecurityNoPickleInCore(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	srcRoot := filepath.Join(root, "src")
	tokens := []string{
		"encoding/gob", "gob.newdecoder", "gob.newencoder",
		"pickle.load", "pickle.loads", "torch.load", "unpickle", "marshal.loads",
	}
	rejectListTokens := []string{".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt"}
	err := filepath.WalkDir(srcRoot, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".go" || strings.HasSuffix(entry.Name(), "_test.go") {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(root, path)
		for lineNo, line := range strings.Split(string(data), "\n") {
			trimmed := strings.TrimSpace(line)
			if trimmed == "" || strings.HasPrefix(trimmed, "//") {
				continue
			}
			if idx := strings.Index(trimmed, "//"); idx >= 0 {
				trimmed = strings.TrimSpace(trimmed[:idx])
			}
			lower := strings.ToLower(trimmed)
			skip := false
			for _, token := range rejectListTokens {
				if strings.Contains(lower, token) {
					skip = true
					break
				}
			}
			if skip {
				continue
			}
			for _, token := range tokens {
				if strings.Contains(lower, token) {
					t.Fatalf("%s:%d berisi token terlarang %q (batas pickle core T43.4)", filepath.ToSlash(rel), lineNo+1, token)
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// TestT43SecurityFuzzTargetsPresent memastikan target fuzz parser interop
// yang menjadi bukti regresi T43.4 tetap terdaftar (seed corpus dijalankan
// sebagai unit test reguler oleh go test; fuzzing terbatas dijalankan
// eksplisit dan dicatat di audit T43.4).
func TestT43SecurityFuzzTargetsPresent(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	count := 0
	for _, rel := range []string{
		"src/interop/fuzz_test.go",
		"src/interop/quantized_metadata_fuzz_test.go",
	} {
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		count += strings.Count(string(data), "func Fuzz")
	}
	if count < 16 {
		t.Fatalf("fuzz targets interop = %d, want minimal 16", count)
	}
}

// TestT43SecurityCorpusNegativeCoverage memastikan setiap format terdaftar
// mempertahankan fixture positif dan negatif committed di korpus T43.1,
// sehingga regresi corruption/path-traversal/resource selalu teruji di CI
// reguler.
func TestT43SecurityCorpusNegativeCoverage(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	corpus := InteropFixtureCorpus()
	for _, format := range registry.Formats() {
		var accepted, negative bool
		for _, record := range corpus.Fixtures {
			if record.Format != format || record.Availability != FixtureCommitted {
				continue
			}
			if record.Expectation == FixtureExpectedAccepted {
				accepted = true
			}
			if record.Kind != FixtureKindValid {
				negative = true
			}
		}
		if !accepted {
			t.Fatalf("format %s tanpa fixture committed accepted", format)
		}
		if !negative {
			t.Fatalf("format %s tanpa fixture negatif committed", format)
		}
	}
}

// TestT43SecurityLifecyclePromotionFence mengunci gerbang promosi T43.4:
// seluruh adapter bawaan tetap experimental dengan bukti terukur, sehingga
// label supported tidak dapat muncul tanpa perubahan sadar pada gate ini
// dan bukti baru. Sign-off pemilik untuk promosi apa pun tetap di luar
// kewenangan perubahan ini (lihat audit T43.4).
func TestT43SecurityLifecyclePromotionFence(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	for _, status := range registry.Statuses() {
		if err := status.Validate(); err != nil {
			t.Fatalf("status %s invalid: %v", status.Format, err)
		}
		if status.Status != StatusExperimental {
			t.Fatalf("status %s = %v, want experimental (promosi butuh sign-off)", status.Format, status.Status)
		}
		if len(status.Evidence) == 0 {
			t.Fatalf("status %s tanpa bukti", status.Format)
		}
	}
}

// TestT43SecurityDocsGate memeriksa dokumen publik yang menjadi permukaan
// klaim T43.4: keduanya tidak memakai label fully supported, dan memuat
// penunjuk matriks serta batasan writer yang sebenarnya.
func TestT43SecurityDocsGate(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	read := func(rel string) string {
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		return string(data)
	}
	modelInterop := read("docs/public/guides/MODEL_INTEROP.md")
	if strings.Contains(modelInterop, "fully supported") {
		t.Fatal("MODEL_INTEROP memakai label fully supported")
	}
	if !strings.Contains(modelInterop, "CorpusCompatibilityMatrix") {
		t.Fatal("MODEL_INTEROP tidak menautkan CorpusCompatibilityMatrix")
	}
	known := read("docs/public/guides/KNOWN_LIMITATIONS.md")
	if strings.Contains(known, "fully supported") {
		t.Fatal("KNOWN_LIMITATIONS memakai label fully supported")
	}
	if !strings.Contains(known, "no production writer") {
		t.Fatal("KNOWN_LIMITATIONS tidak menyatakan batasan writer NPY/NPZ/GGUF")
	}
}
