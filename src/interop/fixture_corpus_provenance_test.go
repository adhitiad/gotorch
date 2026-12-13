package interop

import (
	"os"
	"path/filepath"
	"testing"
)

type fixtureConversionProvenance struct {
	recordID        string
	producer        string
	producerVersion string
	license         string
	outputArtifact  string
	outputSize      int64
	outputSHA256    string
}

// TestInteropFixtureCorpusMigrationProvenance membuktikan pin
// migrations/* tidak diketik manual: producer, versi, lisensi, record ID,
// ukuran dan SHA-256 keluaran dicocokkan dengan record konversi TASK_40
// yang ikut terpin pada fixture yang sama.
func TestInteropFixtureCorpusMigrationProvenance(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	corpus := InteropFixtureCorpus()
	limits := DefaultArtifactContractLimits()
	cases := []struct {
		fixtureID  string
		recordPath string
		framework  bool
	}{
		{"migrations/pytorch-state-dict", "src/interop/testdata/pytorch-checkpoint/state_dict.conversion.json", false},
		{"migrations/pytorch-lightning-checkpoint", "src/interop/testdata/pytorch-checkpoint/lightning.conversion.json", false},
		{"migrations/tensorflow-checkpoint", "src/interop/testdata/tensorflow-checkpoint/model.conversion.json", true},
		{"migrations/jax-orbax-checkpoint", "src/interop/testdata/jax-checkpoint/model.conversion.json", true},
		{"migrations/mlx-package", "src/interop/testdata/mlx-checkpoint/model.conversion.json", true},
	}
	for _, tc := range cases {
		t.Run(tc.fixtureID, func(t *testing.T) {
			record := fixtureCorpusRecordByID(t, corpus, tc.fixtureID)
			data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(tc.recordPath)))
			if err != nil {
				t.Fatalf("read conversion record: %v", err)
			}
			provenance := loadFixtureConversionProvenance(t, data, limits, tc.framework)
			if want := "synthetic:" + provenance.recordID; record.SourceRevision != want {
				t.Fatalf("source revision = %q, want %q", record.SourceRevision, want)
			}
			if record.Producer != provenance.producer {
				t.Fatalf("producer = %q, conversion record says %q", record.Producer, provenance.producer)
			}
			if record.ProducerVersion != provenance.producerVersion {
				t.Fatalf("producer version = %q, conversion record says %q", record.ProducerVersion, provenance.producerVersion)
			}
			if record.License != provenance.license {
				t.Fatalf("license = %q, conversion record says %q", record.License, provenance.license)
			}
			if filepath.Dir(record.Entry) != filepath.Dir(tc.recordPath) {
				t.Fatalf("entry %q is not next to conversion record %q", record.Entry, tc.recordPath)
			}
			if filepath.Base(record.Entry) != provenance.outputArtifact {
				t.Fatalf("entry base = %q, conversion output artifact = %q", filepath.Base(record.Entry), provenance.outputArtifact)
			}
			entry := fixtureCorpusFileByPath(t, record, record.Entry)
			if entry.SizeBytes != provenance.outputSize {
				t.Fatalf("entry size = %d, conversion output size = %d", entry.SizeBytes, provenance.outputSize)
			}
			if entry.SHA256 != provenance.outputSHA256 {
				t.Fatalf("entry sha256 = %s, conversion output sha256 = %s", entry.SHA256, provenance.outputSHA256)
			}
			if _, ok := fixtureCorpusFileByPathOK(record, tc.recordPath); !ok {
				t.Fatalf("conversion record %q is not pinned as a fixture file", tc.recordPath)
			}
		})
	}
}

func loadFixtureConversionProvenance(t *testing.T, data []byte, limits ArtifactContractLimits, framework bool) fixtureConversionProvenance {
	t.Helper()
	if framework {
		record, err := ParseFrameworkConversionRecord(data, limits)
		if err != nil {
			t.Fatalf("ParseFrameworkConversionRecord: %v", err)
		}
		return fixtureConversionProvenance{
			recordID: record.RecordID, producer: record.Source.Producer,
			producerVersion: record.Source.ProducerVersion, license: record.Manifest.License,
			outputArtifact: record.Output.Artifact, outputSize: record.Output.SizeBytes,
			outputSHA256: record.Output.SHA256,
		}
	}
	record, err := ParsePyTorchConversionRecord(data, limits)
	if err != nil {
		t.Fatalf("ParsePyTorchConversionRecord: %v", err)
	}
	return fixtureConversionProvenance{
		recordID: record.RecordID, producer: record.Source.Producer,
		producerVersion: record.Source.ProducerVersion, license: record.Manifest.License,
		outputArtifact: record.Output.Artifact, outputSize: record.Output.SizeBytes,
		outputSHA256: record.Output.SHA256,
	}
}

func fixtureCorpusFileByPath(t *testing.T, record FixtureRecord, path string) FixtureFile {
	t.Helper()
	file, ok := fixtureCorpusFileByPathOK(record, path)
	if !ok {
		t.Fatalf("fixture %q does not pin %q", record.ID, path)
	}
	return file
}

func fixtureCorpusFileByPathOK(record FixtureRecord, path string) (FixtureFile, bool) {
	for _, file := range record.Files {
		if file.Path == path {
			return file, true
		}
	}
	return FixtureFile{}, false
}

// TestInteropFixtureCorpusDownloadPinsMatchT41 memastikan pin unduhan
// korpus T43 tidak menyimpang dari pin revisi/SHA-256 yang sudah dipakai
// kualifikasi kuantisasi TASK_41. Keduanya harus menunjuk byte yang sama.
func TestInteropFixtureCorpusDownloadPinsMatchT41(t *testing.T) {
	cases := []struct {
		id       string
		revision string
		cache    string
		sha256   string
	}{
		{"download/qwen2.5-0.5b-instruct-gptq-int4", t41GPTQRevision, "gptq/" + t41GPTQFile, t41GPTQSHA256},
		{"download/qwen2.5-0.5b-instruct-awq", t41AWQRevision, "awq/" + t41AWQFile, t41AWQSHA256},
		{"download/qwen2.5-0.5b-instruct-exl2", t41EXL2Revision, "exl2/" + t41EXL2File, t41EXL2SHA256},
		{"download/qwen2.5-0.5b-instruct-base", t41BaseRevision, "base/" + t41BaseFile, t41BaseSHA256},
	}
	corpus := InteropFixtureCorpus()
	for _, tc := range cases {
		record := fixtureCorpusRecordByID(t, corpus, tc.id)
		if record.SourceRevision != tc.revision {
			t.Errorf("%s revision = %q, T41 pin says %q", tc.id, record.SourceRevision, tc.revision)
		}
		if len(record.Files) != 1 {
			t.Errorf("%s pins %d files, want exactly one", tc.id, len(record.Files))
			continue
		}
		file := record.Files[0]
		if file.Path != tc.cache {
			t.Errorf("%s cache path = %q, want %q", tc.id, file.Path, tc.cache)
		}
		if file.SHA256 != "sha256:"+tc.sha256 {
			t.Errorf("%s sha256 = %s, T41 pin says sha256:%s", tc.id, file.SHA256, tc.sha256)
		}
		if record.Entry != tc.cache {
			t.Errorf("%s entry = %q, want download cache path %q", tc.id, record.Entry, tc.cache)
		}
	}
}
