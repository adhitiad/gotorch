package interop

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"
)

// TestInteropFixtureCorpusAdapterBehavior menjalankan adapter TASK_38
// terhadap berkas entry setiap fixture committed: valid harus
// diinspeksi dan dibuka, negatif harus ditolak pada tahap yang
// tercatat, dan fixture ambigu harus tetap ambigu tanpa override.
func TestInteropFixtureCorpusAdapterBehavior(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatalf("NewDefaultArtifactAdapterRegistry: %v", err)
	}
	corpus := InteropFixtureCorpus()
	limits := DefaultArtifactContractLimits()
	ctx := context.Background()
	for _, record := range corpus.Fixtures {
		if record.Availability != FixtureCommitted {
			continue
		}
		record := record
		t.Run(strings.ReplaceAll(record.ID, "/", "_"), func(t *testing.T) {
			full := filepath.Join(root, filepath.FromSlash(record.Entry))
			if record.Kind == FixtureKindAmbiguous {
				requireFixtureCorpusAmbiguousDetection(t, full, limits)
			}
			locator := ArtifactLocator{Path: full, FormatOverride: fixtureCorpusFormatOverride(record.Format)}
			switch record.Expectation {
			case FixtureExpectedAccepted:
				inspection, err := InspectArtifact(ctx, registry, locator, limits)
				if err != nil {
					t.Fatalf("InspectArtifact accepted fixture: %v", err)
				}
				if inspection.Detection.Format != record.Format {
					t.Fatalf("inspection format = %q, want %q", inspection.Detection.Format, record.Format)
				}
				if len(inspection.Manifest.Files) == 0 {
					t.Fatal("inspection has no artifact files")
				}
				handle, err := OpenArtifact(ctx, registry, locator, limits)
				if err != nil {
					t.Fatalf("OpenArtifact accepted fixture: %v", err)
				}
				exerciseFixtureCorpusHandle(t, ctx, handle)
				if err := handle.Close(); err != nil {
					t.Fatalf("ArtifactHandle.Close: %v", err)
				}
			case FixtureExpectedRejectedInspect:
				_, err := InspectArtifact(ctx, registry, locator, limits)
				if err == nil {
					t.Fatal("InspectArtifact accepted fixture marked rejected-inspect")
				}
				requireValidArtifactErrorDiagnostics(t, err)
			case FixtureExpectedRejectedOpen:
				if _, err := InspectArtifact(ctx, registry, locator, limits); err != nil {
					t.Fatalf("InspectArtifact rejected fixture that should fail only at Open: %v", err)
				}
				_, err := OpenArtifact(ctx, registry, locator, limits)
				if err == nil {
					t.Fatal("OpenArtifact accepted fixture marked rejected-open")
				}
				requireValidArtifactErrorDiagnostics(t, err)
			default:
				t.Fatalf("committed fixture has non-executable expectation %q", record.Expectation)
			}
		})
	}
}

func exerciseFixtureCorpusHandle(t *testing.T, ctx context.Context, handle ArtifactHandle) {
	t.Helper()
	inspection, err := handle.Inspection()
	if err != nil {
		t.Fatalf("ArtifactHandle.Inspection: %v", err)
	}
	if storage, ok := handle.(StorageArtifactHandle); ok {
		if inspection.TensorManifest == nil || len(inspection.TensorManifest.Tensors) == 0 {
			// Native mempublikasikan state tanpa manifest tensor kanonik;
			// kontrak T43.1 hanya menuntut handle dapat dibuka untuk fixture
			// tersebut. Format yang mempublikasikan manifest tetap wajib
			// membaca satu tensor.
			return
		}
		name := inspection.TensorManifest.Tensors[0].Name
		value, err := storage.ReadTensor(ctx, name)
		if err != nil {
			t.Fatalf("ReadTensor(%q): %v", name, err)
		}
		if value == nil {
			t.Fatalf("ReadTensor(%q) returned nil tensor", name)
		}
		if err := value.Close(); err != nil {
			t.Fatalf("close tensor %q: %v", name, err)
		}
	}
	if graph, ok := handle.(GraphArtifactHandle); ok {
		model, err := graph.ReadGraph(ctx)
		if err != nil {
			t.Fatalf("ReadGraph: %v", err)
		}
		if model == nil {
			t.Fatal("ReadGraph returned nil model")
		}
		if err := model.Close(); err != nil {
			t.Fatalf("close graph model: %v", err)
		}
	}
}

func requireFixtureCorpusAmbiguousDetection(t *testing.T, path string, limits ArtifactContractLimits) {
	t.Helper()
	det, err := DetectArtifactFile(path, "", limits)
	if err == nil {
		t.Fatalf("DetectArtifactFile accepted ambiguous fixture as %q", det.Format)
	}
	var diagnosticErr *ArtifactDiagnosticError
	if !errors.As(err, &diagnosticErr) {
		t.Fatalf("ambiguous fixture error %v is not a diagnostic error", err)
	}
	if diagnosticErr.Diagnostic.Code != ArtifactDiagnosticAmbiguousFormat {
		t.Fatalf("ambiguous fixture diagnostic = %q, want %q", diagnosticErr.Diagnostic.Code, ArtifactDiagnosticAmbiguousFormat)
	}
}

// fixtureCorpusFormatOverride mencerminkan kontrak deteksi content-first:
// ONNX tidak punya magic, NPZ adalah zip generik, dan raw manifest adalah
// JSON tanpa penanda konten, sehingga ketiganya memerlukan deklarasi
// pemanggil yang tetap harus dibuktikan adapter.
func fixtureCorpusFormatOverride(format ArtifactFormatID) ArtifactFormatID {
	switch format {
	case ArtifactFormatONNX, ArtifactFormatNPZ, ArtifactFormatRawManifest:
		return format
	default:
		return ""
	}
}

// TestInteropFixtureCorpusIndexedShards membuktikan fixture shard
// terindeks benar-benar dapat diresolusi sebagai checkpoint dua shard,
// bukan sekadar dua berkas SafeTensors yang kebetulan valid.
func TestInteropFixtureCorpusIndexedShards(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	corpus := InteropFixtureCorpus()
	record := fixtureCorpusRecordByID(t, corpus, "safetensors/indexed-shards")
	dir := filepath.Dir(filepath.Join(root, filepath.FromSlash(record.Entry)))
	resolution, err := ResolveCheckpointIndex(dir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("ResolveCheckpointIndex: %v", err)
	}
	if resolution.Layout != CheckpointLayoutSharded {
		t.Fatalf("checkpoint layout = %q, want %q", resolution.Layout, CheckpointLayoutSharded)
	}
	if len(resolution.Shards) != 2 {
		t.Fatalf("checkpoint shards = %d, want 2", len(resolution.Shards))
	}
	if resolution.TotalSizeBytes <= 0 {
		t.Fatalf("checkpoint total size = %d, want positive", resolution.TotalSizeBytes)
	}
}

// TestInteropFixtureCorpusNoNetwork memastikan paket test korpus tidak
// pernah membuka URL: fixture unduhan hanya pin metadata, tidak diunduh
// oleh test ini.
func TestInteropFixtureCorpusNoNetwork(t *testing.T) {
	for _, record := range InteropFixtureCorpus().Fixtures {
		if record.Availability != FixtureDownload {
			continue
		}
		if !strings.HasPrefix(record.SourceURL, "https://") {
			t.Errorf("download pin %q source URL %q is not HTTPS", record.ID, record.SourceURL)
		}
		if strings.Contains(record.Entry, "://") {
			t.Errorf("download pin %q entry %q looks like a URL", record.ID, record.Entry)
		}
	}
}
