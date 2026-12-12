package interop

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestONNXAdapterConstructorClampsMessageLimit(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.onnx")
	buildONNXConformanceFixture(t, path)
	contract := DefaultArtifactContractLimits()
	contract.MaxTotalBytes = 1 << 20
	adapter, err := NewONNXArtifactAdapter(contract, DefaultONNXLimits())
	if err != nil {
		t.Fatal(err)
	}
	registry := NewArtifactAdapterRegistry()
	if err := registry.Register(adapter); err != nil {
		t.Fatal(err)
	}
	if _, err := InspectArtifact(context.Background(), registry, ArtifactLocator{Path: path, FormatOverride: ArtifactFormatONNX}, adapter.Limits()); err != nil {
		t.Fatalf("Inspect with clamped total budget: %v", err)
	}
}

func TestNativeAdapterConstructorClampsHeaderToFileLimit(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.native")
	state := nativeState(t)
	defer state.Close()
	if err := WriteNativeStateFile(path, state, nil, DefaultNativeLimits()); err != nil {
		t.Fatal(err)
	}
	contract := DefaultArtifactContractLimits()
	contract.MaxTotalBytes = 64
	contract.MaxHeaderBytes = 2048
	adapter, err := NewNativeArtifactAdapter(contract, DefaultNativeLimits())
	if err != nil {
		t.Fatal(err)
	}
	// Limit parser yang ter-Clamp harus konsisten (header <= file), jadi
	// penolakan berupa resource limit ukuran file, bukan error validasi
	// limit internal adapter.
	_, err = adapter.Inspect(context.Background(), ArtifactLocator{Path: path})
	if !IsResourceLimit(err) {
		t.Fatalf("native inspect error = %v, want ResourceLimitError", err)
	}
	if errors.Is(err, errs.ErrInvalidArgument) && !IsResourceLimit(err) {
		t.Fatalf("native inspect error = %v, want resource limit not invalid limits", err)
	}
}

func TestSafetensorsAdapterEnforcesIntersectedParserBudgets(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "meta.safetensors")
	weight := mustTensor(t, []float32{1}, 1)
	defer weight.Close()
	metadata := map[string]string{"k": strings.Repeat("v", 64)}
	if err := WriteSafetensorsFile(path, []SafetensorsWriteEntry{{Name: "w", Tensor: weight}}, metadata, DefaultSafetensorsLimits()); err != nil {
		t.Fatal(err)
	}
	contract := DefaultArtifactContractLimits()
	contract.MaxMetadataBytes = 16
	adapter, err := NewSafetensorsArtifactAdapter(contract, DefaultSafetensorsLimits())
	if err != nil {
		t.Fatal(err)
	}
	if adapter.Limits().MaxMetadataBytes != 16 {
		t.Fatalf("adapter metadata budget = %d, want 16", adapter.Limits().MaxMetadataBytes)
	}
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: path}); !IsResourceLimit(err) {
		t.Fatalf("safetensors inspect over metadata budget error = %v, want ResourceLimitError", err)
	}
}

func TestONNXReadGraphReturnsOwnedDistinctModels(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.onnx")
	buildONNXConformanceFixture(t, path)
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	handle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: path, FormatOverride: ArtifactFormatONNX}, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatal(err)
	}
	graphHandle, ok := handle.(GraphArtifactHandle)
	if !ok {
		t.Fatalf("handle %T does not implement GraphArtifactHandle", handle)
	}
	first, err := graphHandle.ReadGraph(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	second, err := graphHandle.ReadGraph(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if first == second {
		t.Fatal("ReadGraph returned the same model pointer twice, want distinct owned models")
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	if err := second.Close(); err != nil {
		t.Fatal(err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := graphHandle.ReadGraph(context.Background()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("ReadGraph after handle close error = %v, want ErrInvalidState", err)
	}
}

func TestArtifactMissingFileErrorDoesNotLeakPath(t *testing.T) {
	dir := t.TempDir()
	missing := filepath.Join(dir, "missing.gguf")
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	_, err = InspectArtifact(context.Background(), registry, ArtifactLocator{Path: missing}, DefaultArtifactContractLimits())
	if err == nil {
		t.Fatal("missing file inspect succeeded")
	}
	if !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("missing file error = %v, want fs.ErrNotExist", err)
	}
	if strings.Contains(err.Error(), dir) {
		t.Fatalf("missing file error leaks local path: %q", err.Error())
	}
	if _, statErr := os.Stat(missing); !os.IsNotExist(statErr) {
		t.Fatalf("fixture sanity: %v", statErr)
	}
}
