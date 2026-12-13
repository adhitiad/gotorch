package interop

import (
	"os"
	"path/filepath"
	"testing"
)

const (
	fixtureCorpusRootRel    = "src/interop/testdata/corpus"
	fixtureCorpusMaxCIPytes = int64(2) << 20
	fixtureCorpusMaxCIFiles = 64
)

// TestInteropFixtureCorpusManifest memvalidasi schema, urutan, dan
// salinan bebas alias untuk sumber kebenaran T43.1.
func TestInteropFixtureCorpusManifest(t *testing.T) {
	corpus := InteropFixtureCorpus()
	if err := corpus.Validate(); err != nil {
		t.Fatalf("InteropFixtureCorpus().Validate: %v", err)
	}
	clone := corpus.Clone()
	clone.Fixtures[0].Files[0].Path = "mutated"
	if corpus.Fixtures[0].Files[0].Path == "mutated" {
		t.Fatal("FixtureCorpus.Clone aliases the original file slice")
	}
	recordClone := corpus.Fixtures[0].Clone()
	recordClone.Files[0].SHA256 = "sha256:mutated"
	if corpus.Fixtures[0].Files[0].SHA256 == "sha256:mutated" {
		t.Fatal("FixtureRecord.Clone aliases the original file slice")
	}
}

// TestInteropFixtureCorpusOnDisk memastikan setiap pin committed benar
// ukuran dan SHA-256-nya, tidak ada berkas yatim di direktori korpus,
// fixture unduhan tidak pernah di-vendor, dan total byte CI terbatas.
func TestInteropFixtureCorpusOnDisk(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	corpus := InteropFixtureCorpus()
	referenced := map[string]struct{}{}
	var committedBytes int64
	committedFiles := 0
	for _, record := range corpus.Fixtures {
		for _, file := range record.Files {
			full := filepath.Join(root, filepath.FromSlash(file.Path))
			if record.Availability == FixtureDownload {
				if _, err := os.Stat(full); err == nil {
					t.Fatalf("download fixture %q is vendored at %s", record.ID, file.Path)
				} else if !os.IsNotExist(err) {
					t.Fatalf("stat download fixture %q: %v", record.ID, err)
				}
				continue
			}
			data, err := os.ReadFile(full)
			if err != nil {
				t.Fatalf("read committed fixture %s: %v", file.Path, err)
			}
			if int64(len(data)) != file.SizeBytes {
				t.Fatalf("fixture %s size = %d, pin says %d", file.Path, len(data), file.SizeBytes)
			}
			if digest := fixtureDigest(data); digest != file.SHA256 {
				t.Fatalf("fixture %s sha256 = %s, pin says %s", file.Path, digest, file.SHA256)
			}
			referenced[file.Path] = struct{}{}
			committedBytes += file.SizeBytes
			committedFiles++
		}
	}
	if committedBytes > fixtureCorpusMaxCIPytes {
		t.Fatalf("committed fixture corpus is %d bytes, CI bound is %d bytes", committedBytes, fixtureCorpusMaxCIPytes)
	}
	if committedFiles > fixtureCorpusMaxCIFiles {
		t.Fatalf("committed fixture corpus has %d files, CI bound is %d", committedFiles, fixtureCorpusMaxCIFiles)
	}

	corpusRoot := filepath.Join(root, filepath.FromSlash(fixtureCorpusRootRel))
	err := filepath.WalkDir(corpusRoot, func(path string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		if rel == FixtureCorpusReadmePath {
			return nil
		}
		if _, ok := referenced[rel]; !ok {
			t.Errorf("orphan fixture file %s is not referenced by any record", rel)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk fixture corpus: %v", err)
	}
}

// TestInteropFixtureCorpusCoverage membuktikan korpus menutup seluruh
// adapter TASK_38 yang terdaftar, setiap kind wajib, dan setiap format
// memiliki minimal satu varian negatif.
func TestInteropFixtureCorpusCoverage(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatalf("NewDefaultArtifactAdapterRegistry: %v", err)
	}
	registered := registry.Formats()
	if len(registered) == 0 {
		t.Fatal("default registry has no adapters")
	}
	corpus := InteropFixtureCorpus()
	committedByFormat := map[ArtifactFormatID]int{}
	negativeByFormat := map[ArtifactFormatID]int{}
	kinds := map[FixtureKind]int{}
	for _, record := range corpus.Fixtures {
		if _, ok := fixtureFormatInList(record.Format, registered); !ok {
			t.Errorf("fixture %q uses format %q that is not registered by the default TASK_38 registry", record.ID, record.Format)
		}
		if record.Availability != FixtureCommitted {
			continue
		}
		committedByFormat[record.Format]++
		if record.Kind != FixtureKindValid {
			negativeByFormat[record.Format]++
		}
		kinds[record.Kind]++
	}
	for _, format := range registered {
		if committedByFormat[format] == 0 {
			t.Errorf("registered adapter format %q has no committed fixture", format)
		}
		if negativeByFormat[format] == 0 {
			t.Errorf("registered adapter format %q has no negative committed fixture", format)
		}
	}
	for _, kind := range []FixtureKind{
		FixtureKindValid, FixtureKindMalformed, FixtureKindAdversarial,
		FixtureKindTruncated, FixtureKindOversized, FixtureKindAmbiguous,
		FixtureKindUnsupported,
	} {
		if kinds[kind] == 0 {
			t.Errorf("fixture kind %q is not represented in the corpus", kind)
		}
	}

	downloads := map[string]FixtureRecord{}
	for _, record := range corpus.Fixtures {
		if record.Availability == FixtureDownload {
			downloads[record.ID] = record
		}
	}
	for _, id := range []string{
		"download/qwen2.5-0.5b-instruct-gptq-int4",
		"download/qwen2.5-0.5b-instruct-awq",
		"download/qwen2.5-0.5b-instruct-exl2",
		"download/qwen2.5-0.5b-instruct-base",
	} {
		record, ok := downloads[id]
		if !ok {
			t.Errorf("required download pin %q is missing", id)
			continue
		}
		if record.License != "Apache-2.0" {
			t.Errorf("download pin %q license = %q, want Apache-2.0", id, record.License)
		}
		if len(record.SourceRevision) != 40 || !isLowercaseHex(record.SourceRevision) {
			t.Errorf("download pin %q revision %q is not an immutable commit", id, record.SourceRevision)
		}
		if record.Expectation != FixtureExpectedNotRun {
			t.Errorf("download pin %q expectation = %q, want not-run", id, record.Expectation)
		}
	}
}

// TestInteropFixtureCorpusReadmeCurrent menjaga tabel provenance tetap
// dihasilkan dari record, bukan diedit manual.
func TestInteropFixtureCorpusReadmeCurrent(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	want := RenderFixtureCorpusReadme(InteropFixtureCorpus())
	got, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(FixtureCorpusReadmePath)))
	if err != nil {
		t.Fatalf("read fixture corpus README: %v", err)
	}
	if string(got) != want {
		t.Fatalf("fixture corpus README is stale; run %s=1 go test ./src/interop -run TestWriteInteropFixtureCorpus", fixtureCorpusUpdateEnv)
	}
}

// TestInteropFixtureCorpusRejections memastikan validasi menolak record
// yang tidak layak menjadi bukti: provenance hilang, digest salah,
// path tidak aman, atau kombinasi availability/expectation yang
// saling bertentangan.
func TestInteropFixtureCorpusRejections(t *testing.T) {
	corpus := InteropFixtureCorpus()
	base := fixtureCorpusRecordByID(t, corpus, "npy/tiny-f32-v1")
	if err := base.Validate(); err != nil {
		t.Fatalf("base fixture record is invalid: %v", err)
	}
	cases := []struct {
		name   string
		mutate func(*FixtureRecord)
	}{
		{"unknown format", func(r *FixtureRecord) { r.Format = "toml" }},
		{"unknown kind", func(r *FixtureRecord) { r.Kind = "flaky" }},
		{"unknown availability", func(r *FixtureRecord) { r.Availability = "cloud" }},
		{"unknown expectation", func(r *FixtureRecord) { r.Expectation = "maybe" }},
		{"empty producer", func(r *FixtureRecord) { r.Producer = "" }},
		{"mutable source revision", func(r *FixtureRecord) { r.SourceRevision = "main" }},
		{"mutable latest revision", func(r *FixtureRecord) { r.SourceRevision = "latest" }},
		{"non spdx license", func(r *FixtureRecord) { r.License = "Apache 2.0" }},
		{"no files", func(r *FixtureRecord) { r.Files = nil }},
		{"entry not among files", func(r *FixtureRecord) { r.Entry = "src/interop/testdata/corpus/npy/missing.npy" }},
		{"zero file size", func(r *FixtureRecord) { r.Files[0].SizeBytes = 0 }},
		{"bad digest", func(r *FixtureRecord) { r.Files[0].SHA256 = "sha256:abc" }},
		{"unsafe file path", func(r *FixtureRecord) { r.Files[0].Path = "src/interop/testdata/../escape.npy" }},
		{"committed not-run", func(r *FixtureRecord) { r.Expectation = FixtureExpectedNotRun }},
		{"valid rejected", func(r *FixtureRecord) { r.Expectation = FixtureExpectedRejectedInspect }},
		{"negative accepted", func(r *FixtureRecord) {
			r.Kind = FixtureKindMalformed
			r.Expectation = FixtureExpectedAccepted
			r.Notes = "would accept malformed input"
		}},
		{"negative without notes", func(r *FixtureRecord) {
			r.Kind = FixtureKindMalformed
			r.Expectation = FixtureExpectedRejectedInspect
			r.Notes = ""
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			record := base.Clone()
			tc.mutate(&record)
			if err := record.Validate(); err == nil {
				t.Fatalf("mutated fixture record validated successfully")
			}
		})
	}

	download := fixtureCorpusRecordByID(t, corpus, "download/qwen2.5-0.5b-instruct-awq")
	committedPath := download.Clone()
	committedPath.Files[0].Path = "src/interop/testdata/corpus/awq/model.safetensors"
	if err := committedPath.Validate(); err == nil {
		t.Fatal("download record with committed path validated successfully")
	}
	missingURL := download.Clone()
	missingURL.SourceURL = ""
	if err := missingURL.Validate(); err == nil {
		t.Fatal("download record without source URL validated successfully")
	}

	if err := (FixtureCorpus{SchemaVersion: 2, Fixtures: corpus.Fixtures}).Validate(); err == nil {
		t.Fatal("fixture corpus with unknown schema version validated successfully")
	}
	empty := FixtureCorpus{SchemaVersion: FixtureCorpusSchemaVersion}
	if err := empty.Validate(); err == nil {
		t.Fatal("empty fixture corpus validated successfully")
	}
	duplicate := corpus.Clone()
	duplicate.Fixtures[1].ID = duplicate.Fixtures[0].ID
	if err := duplicate.Validate(); err == nil {
		t.Fatal("fixture corpus with duplicate ids validated successfully")
	}
	unsorted := corpus.Clone()
	unsorted.Fixtures[0], unsorted.Fixtures[1] = unsorted.Fixtures[1], unsorted.Fixtures[0]
	if err := unsorted.Validate(); err == nil {
		t.Fatal("fixture corpus with unsorted ids validated successfully")
	}
}

// TestInteropFixtureCorpusReturnsIndependentCopies memastikan mutasi pada
// hasil InteropFixtureCorpus (termasuk slice Files di dalamnya) tidak
// merusak state paket untuk pemanggilan berikutnya.
func TestInteropFixtureCorpusReturnsIndependentCopies(t *testing.T) {
	first := InteropFixtureCorpus()
	if len(first.Fixtures) == 0 || len(first.Fixtures[0].Files) == 0 {
		t.Fatal("corpus kosong; tidak ada yang dapat dimutasi untuk pengujian")
	}
	original := first.Fixtures[0].Files[0].SHA256
	first.Fixtures[0].Files[0].SHA256 = "sha256:0000000000000000000000000000000000000000000000000000000000000000"
	first.Fixtures[0].ID = "mutated"
	second := InteropFixtureCorpus()
	if second.Fixtures[0].Files[0].SHA256 != original {
		t.Fatalf("mutasi pemanggil bocor ke state paket: sha256 = %q, want %q", second.Fixtures[0].Files[0].SHA256, original)
	}
	if second.Fixtures[0].ID == "mutated" {
		t.Fatal("mutasi ID pemanggil bocor ke state paket")
	}
}

func fixtureCorpusRecordByID(t *testing.T, corpus FixtureCorpus, id string) FixtureRecord {
	t.Helper()
	for _, record := range corpus.Fixtures {
		if record.ID == id {
			return record
		}
	}
	t.Fatalf("fixture record %q not found", id)
	return FixtureRecord{}
}

func fixtureFormatInList(format ArtifactFormatID, list []ArtifactFormatID) (int, bool) {
	for i, candidate := range list {
		if candidate == format {
			return i, true
		}
	}
	return 0, false
}
