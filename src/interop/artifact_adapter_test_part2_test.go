package interop

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestOpenArtifactWithFakeAdapterAndMismatchRollback(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	if err := os.WriteFile(path, artifactTestGGUFHeader(2), 0o600); err != nil {
		t.Fatal(err)
	}
	limits := DefaultArtifactContractLimits()

	registry := NewArtifactAdapterRegistry()
	adapter := &fakeArtifactAdapter{format: ArtifactFormatGGUF, kind: ArtifactKindStorage, min: 2, max: 2, caps: fakeTestCaps(), version: 2}
	if err := registry.Register(adapter); err != nil {
		t.Fatal(err)
	}
	handle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: path}, limits)
	if err != nil {
		t.Fatalf("OpenArtifact with fake GGUF adapter: %v", err)
	}
	insp, err := handle.Inspection()
	if err != nil || insp.Detection.Format != ArtifactFormatGGUF || insp.Detection.Version != 2 {
		t.Fatalf("fake handle inspection = %+v, %v", insp, err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}
	inspected, err := InspectArtifact(context.Background(), registry, ArtifactLocator{Path: path}, limits)
	if err != nil || inspected.Detection.Format != ArtifactFormatGGUF {
		t.Fatalf("InspectArtifact with fake adapter = %+v, %v", inspected, err)
	}

	mismatchRegistry := NewArtifactAdapterRegistry()
	mismatch := &fakeArtifactAdapter{
		format: ArtifactFormatGGUF, kind: ArtifactKindStorage, min: 2, max: 2,
		caps: fakeTestCaps(), version: 2, reportFormat: ArtifactFormatSafetensors,
	}
	if err := mismatchRegistry.Register(mismatch); err != nil {
		t.Fatal(err)
	}
	handle, err = OpenArtifact(context.Background(), mismatchRegistry, ArtifactLocator{Path: path}, limits)
	if handle != nil {
		t.Fatal("mismatched adapter must not publish a handle")
	}
	var diagErr *ArtifactDiagnosticError
	if !errors.As(err, &diagErr) || diagErr.Diagnostic.Code != ArtifactDiagnosticAmbiguousFormat {
		t.Fatalf("mismatch error = %v, want ambiguous_format diagnostic", err)
	}
	if mismatch.lastHandle == nil || !mismatch.lastHandle.closed {
		t.Fatal("mismatched handle must be closed during rollback")
	}
}
