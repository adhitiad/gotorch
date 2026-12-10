package interop

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

type fakeArtifactHandle struct {
	mu     sync.Mutex
	insp   ArtifactInspection
	closed bool
}

func (h *fakeArtifactHandle) Inspection() (ArtifactInspection, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return ArtifactInspection{}, errs.ErrInvalidState
	}
	return h.insp.Clone(), nil
}

func (h *fakeArtifactHandle) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.closed = true
	return nil
}

type fakeArtifactAdapter struct {
	format       ArtifactFormatID
	kind         ArtifactKind
	min, max     int64
	caps         ArtifactCapabilities
	version      int64
	reportFormat ArtifactFormatID
	lastHandle   *fakeArtifactHandle
}

func (a *fakeArtifactAdapter) Format() ArtifactFormatID { return a.format }
func (a *fakeArtifactAdapter) Kind() ArtifactKind       { return a.kind }
func (a *fakeArtifactAdapter) VersionRange() ArtifactVersionRange {
	return ArtifactVersionRange{Min: a.min, Max: a.max}
}
func (a *fakeArtifactAdapter) Capabilities() ArtifactCapabilities { return a.caps }
func (a *fakeArtifactAdapter) inspection() ArtifactInspection {
	version := a.version
	if version == 0 {
		version = a.min
	}
	format := a.reportFormat
	if format == "" {
		format = a.format
	}
	return ArtifactInspection{
		Detection: ArtifactDetection{
			Kind:     a.kind,
			Format:   format,
			Version:  version,
			Evidence: ArtifactEvidenceContent,
		},
		Capabilities: a.caps,
	}
}
func (a *fakeArtifactAdapter) Inspect(_ context.Context, _ ArtifactLocator) (ArtifactInspection, error) {
	return a.inspection(), nil
}
func (a *fakeArtifactAdapter) Open(_ context.Context, _ ArtifactLocator) (ArtifactHandle, error) {
	a.lastHandle = &fakeArtifactHandle{insp: a.inspection()}
	return a.lastHandle, nil
}

func fakeTestCaps() ArtifactCapabilities {
	return ArtifactCapabilities{ArtifactReadable: true, TensorReadable: true, LoadingMode: ArtifactLoadingOnDemand}
}

func TestArtifactAdapterRegistrySelectionAndAtomicRegistration(t *testing.T) {
	registry := NewArtifactAdapterRegistry()
	v2 := &fakeArtifactAdapter{format: ArtifactFormatGGUF, kind: ArtifactKindStorage, min: 2, max: 2, caps: fakeTestCaps(), version: 2}
	v3 := &fakeArtifactAdapter{format: ArtifactFormatGGUF, kind: ArtifactKindStorage, min: 3, max: 3, caps: fakeTestCaps(), version: 3}
	if err := registry.Register(v2); err != nil {
		t.Fatalf("register v2: %v", err)
	}
	if err := registry.Register(v3); err != nil {
		t.Fatalf("register v3: %v", err)
	}
	got, err := registry.Lookup(ArtifactFormatGGUF, 2)
	if err != nil || got != ArtifactAdapter(v2) {
		t.Fatalf("lookup v2 = %v, %v; want v2 adapter", got, err)
	}
	got, err = registry.Lookup(ArtifactFormatGGUF, 3)
	if err != nil || got != ArtifactAdapter(v3) {
		t.Fatalf("lookup v3 = %v, %v; want v3 adapter", got, err)
	}
	overlap := &fakeArtifactAdapter{format: ArtifactFormatGGUF, kind: ArtifactKindStorage, min: 2, max: 3, caps: fakeTestCaps()}
	if err := registry.Register(overlap); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("overlapping register error = %v, want ErrInvalidState", err)
	}
	got, err = registry.Lookup(ArtifactFormatGGUF, 2)
	if err != nil || got != ArtifactAdapter(v2) {
		t.Fatalf("lookup after rejected overlap = %v, %v; registration must be atomic", got, err)
	}
	if _, err := registry.Lookup(ArtifactFormatGGUF, 4); err == nil {
		t.Fatal("lookup of uncovered version must fail")
	} else {
		var diagErr *ArtifactDiagnosticError
		if !errors.As(err, &diagErr) || diagErr.Diagnostic.Code != ArtifactDiagnosticUnsupportedVersion {
			t.Fatalf("uncovered version error = %v, want unsupported_version diagnostic", err)
		}
		if !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
			t.Fatalf("uncovered version error must wrap ErrUnsupportedSerializationVersion, got %v", err)
		}
	}
	if _, err := registry.Lookup(ArtifactFormatSafetensors, 1); err == nil {
		t.Fatal("lookup of unregistered format must fail")
	} else {
		var diagErr *ArtifactDiagnosticError
		if !errors.As(err, &diagErr) || diagErr.Diagnostic.Code != ArtifactDiagnosticNotRegistered {
			t.Fatalf("unregistered format error = %v, want not_registered diagnostic", err)
		}
	}
	if formats := registry.Formats(); len(formats) != 1 || formats[0] != ArtifactFormatGGUF {
		t.Fatalf("Formats() = %v, want [gguf]", formats)
	}
	if _, err := registry.LookupForDetection(ArtifactDetection{Format: ArtifactFormatGGUF, Evidence: ArtifactEvidenceOverride}); err == nil {
		t.Fatal("version-less detection with two candidates must be ambiguous")
	}
}

func TestArtifactAdapterRegistryValidationAndConcurrency(t *testing.T) {
	registry := NewArtifactAdapterRegistry()
	if err := registry.Register(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil register error = %v, want ErrInvalidArgument", err)
	}
	badCaps := &fakeArtifactAdapter{
		format: ArtifactFormatGGUF, kind: ArtifactKindStorage, min: 2, max: 2,
		caps: ArtifactCapabilities{Executable: true, LoadingMode: ArtifactLoadingEager},
	}
	if err := registry.Register(badCaps); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("capability-implication register error = %v, want ErrInvalidArgument", err)
	}
	badKind := &fakeArtifactAdapter{format: ArtifactFormatGGUF, kind: ArtifactKindGraph, min: 2, max: 2, caps: fakeTestCaps()}
	if err := registry.Register(badKind); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("kind mismatch register error = %v, want ErrInvalidArgument", err)
	}
	good := &fakeArtifactAdapter{format: ArtifactFormatGGUF, kind: ArtifactKindStorage, min: 2, max: 2, caps: fakeTestCaps(), version: 2}
	if err := registry.Register(good); err != nil {
		t.Fatalf("register good adapter: %v", err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 25; j++ {
				if _, err := registry.Lookup(ArtifactFormatGGUF, 2); err != nil {
					t.Errorf("concurrent lookup: %v", err)
					return
				}
				_ = registry.Formats()
				_ = registry.Adapters()
			}
		}()
	}
	wg.Wait()
}

func TestArtifactAdapterRegistryConcurrentRegistrationExactlyOneWins(t *testing.T) {
	registry := NewArtifactAdapterRegistry()
	var wg sync.WaitGroup
	successes := make(chan struct{}, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			adapter := &fakeArtifactAdapter{format: ArtifactFormatSafetensors, kind: ArtifactKindStorage, min: 1, max: 1, caps: fakeTestCaps(), version: 1}
			if err := registry.Register(adapter); err == nil {
				successes <- struct{}{}
			}
		}()
	}
	wg.Wait()
	close(successes)
	wins := 0
	for range successes {
		wins++
	}
	if wins != 1 {
		t.Fatalf("concurrent registrations succeeded %d times, want exactly 1 (atomic overlap rejection)", wins)
	}
	if formats := registry.Formats(); len(formats) != 1 || formats[0] != ArtifactFormatSafetensors {
		t.Fatalf("registry formats after concurrent registration = %v", formats)
	}
}

func writeArtifactAdapterSafetensors(t *testing.T, path string) []string {
	t.Helper()
	f32, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer f32.Close()
	f16, err := tensor.From([]tensor.Float16Bits{tensor.Float32ToFloat16Bits(5), tensor.Float32ToFloat16Bits(6)}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer f16.Close()
	entries := []SafetensorsWriteEntry{
		{Name: "a.weight", Tensor: f32},
		{Name: "b.weight", Tensor: f16},
	}
	if err := WriteSafetensorsFile(path, entries, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("write safetensors fixture: %v", err)
	}
	return []string{"a.weight", "b.weight"}
}

func TestSafetensorsArtifactAdapterOpenReadAndLifecycle(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.gguf")
	writeArtifactAdapterSafetensors(t, path)
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	limits := DefaultArtifactContractLimits()
	locator := ArtifactLocator{Path: path}

	insp, err := InspectArtifact(context.Background(), registry, locator, limits)
	if err != nil {
		t.Fatalf("InspectArtifact: %v", err)
	}
	if insp.Detection.Format != ArtifactFormatSafetensors || insp.Detection.Version != 1 || insp.Detection.Size != info.Size() {
		t.Fatalf("inspection detection = %+v, want safetensors v1 size %d", insp.Detection, info.Size())
	}
	if !insp.Capabilities.ArtifactReadable || !insp.Capabilities.TensorReadable || insp.Capabilities.ModelAssemblable || insp.Capabilities.Executable || insp.Capabilities.LoadingMode != ArtifactLoadingEager {
		t.Fatalf("inspection capabilities = %+v, want readable-only eager", insp.Capabilities)
	}
	if insp.TensorManifest == nil || len(insp.TensorManifest.Tensors) != 2 {
		t.Fatalf("inspection tensor manifest = %+v", insp.TensorManifest)
	}
	if insp.TensorManifest.Tensors[0].Name != "a.weight" || insp.TensorManifest.Tensors[0].DType != "float32" || insp.TensorManifest.Tensors[0].ByteSize != 16 {
		t.Fatalf("first inspected tensor = %+v", insp.TensorManifest.Tensors[0])
	}
	if insp.TensorManifest.Tensors[1].Name != "b.weight" || insp.TensorManifest.Tensors[1].DType != "float16" || insp.TensorManifest.Tensors[1].ByteSize != 4 {
		t.Fatalf("second inspected tensor = %+v", insp.TensorManifest.Tensors[1])
	}

	handle, err := OpenArtifact(context.Background(), registry, locator, limits)
	if err != nil {
		t.Fatalf("OpenArtifact: %v", err)
	}
	storageHandle, ok := handle.(StorageArtifactHandle)
	if !ok {
		t.Fatalf("opened handle %T does not implement StorageArtifactHandle", handle)
	}
	value, err := storageHandle.ReadTensor(context.Background(), "a.weight")
	if err != nil {
		t.Fatalf("ReadTensor a.weight: %v", err)
	}
	values, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatalf("read tensor values: %v", err)
	}
	if len(values) != 4 || values[0] != 1 || values[3] != 4 {
		t.Fatalf("tensor values = %v, want [1 2 3 4]", values)
	}
	if err := value.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := storageHandle.ReadTensor(context.Background(), "missing.weight"); !errors.Is(err, errs.ErrMissingWeights) {
		t.Fatalf("missing tensor error = %v, want ErrMissingWeights", err)
	}
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := storageHandle.ReadTensor(cancelled, "a.weight"); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled read error = %v, want context.Canceled", err)
	}
	if err := handle.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := handle.Close(); err != nil {
		t.Fatalf("second Close must be idempotent: %v", err)
	}
	if _, err := storageHandle.ReadTensor(context.Background(), "a.weight"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("read after close error = %v, want ErrInvalidState", err)
	}
	if _, err := handle.Inspection(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("inspection after close error = %v, want ErrInvalidState", err)
	}
}

func TestOpenArtifactCancellationTruncationAndLimits(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	writeArtifactAdapterSafetensors(t, path)
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	limits := DefaultArtifactContractLimits()

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := OpenArtifact(cancelled, registry, ArtifactLocator{Path: path}, limits); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled open error = %v, want context.Canceled", err)
	}

	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, info.Size()-1); err != nil {
		t.Fatal(err)
	}
	if _, err := InspectArtifact(context.Background(), registry, ArtifactLocator{Path: path}, limits); err == nil {
		t.Fatal("truncated safetensors payload must fail inspection")
	} else {
		var diagErr *ArtifactDiagnosticError
		if !errors.As(err, &diagErr) || diagErr.Diagnostic.Code != ArtifactDiagnosticMalformed {
			t.Fatalf("truncated inspection error = %v, want malformed diagnostic", err)
		}
	}

	unknownPath := filepath.Join(dir, "unknown.bin")
	if err := os.WriteFile(unknownPath, []byte("not a known artifact"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: unknownPath}, limits); err == nil {
		t.Fatal("unknown content must fail open")
	}

	validPath := filepath.Join(dir, "valid.safetensors")
	writeArtifactAdapterSafetensors(t, validPath)
	fileLimits := DefaultSafetensorsLimits()
	fileLimits.MaxFileBytes = 64
	fileLimits.MaxHeaderBytes = 64
	tinyContract := limits
	tinyContract.MaxHeaderBytes = 64
	tinyAdapter, err := NewSafetensorsArtifactAdapter(tinyContract, fileLimits)
	if err != nil {
		t.Fatal(err)
	}
	tinyRegistry := NewArtifactAdapterRegistry()
	if err := tinyRegistry.Register(tinyAdapter); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenArtifact(context.Background(), tinyRegistry, ArtifactLocator{Path: validPath}, limits); !IsResourceLimit(err) {
		t.Fatalf("tiny file limit error = %v, want ResourceLimitError", err)
	}
}

func TestArtifactAdapterRegistryNilLookupForDetection(t *testing.T) {
	var registry *ArtifactAdapterRegistry
	if _, err := registry.LookupForDetection(ArtifactDetection{Format: ArtifactFormatONNX, Evidence: ArtifactEvidenceOverride}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil registry version-less lookup error = %v, want ErrInvalidState (not panic)", err)
	}
	if _, err := registry.LookupForDetection(ArtifactDetection{Format: ArtifactFormatGGUF, Version: 3, Evidence: ArtifactEvidenceContent}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil registry versioned lookup error = %v, want ErrInvalidState (not panic)", err)
	}
}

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
