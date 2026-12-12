package interop

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// artifactConformanceCase adalah satu kasus untuk harness conformance
// adapter artefak. Harness ini sengaja memakai jalur registry publik
// (InspectArtifact/OpenArtifact) agar lifecycle yang diuji sama dengan
// lifecycle yang dikonsumsi pemanggil nyata, bukan jalan pintas
// langsung ke implementasi adapter.
type artifactConformanceCase struct {
	Name         string
	Adapter      ArtifactAdapter
	Valid        ArtifactLocator
	Malformed    ArtifactLocator
	WantKind     ArtifactKind
	WantVersion  int64 // Nol berarti versi cukup berada dalam rentang adapter.
	TensorName   string
	VerifyTensor func(t *testing.T, got *tensor.Tensor)
	VerifyGraph  func(t *testing.T, model *ONNXModel)
	Cycles       int
}

func requireValidArtifactDiagnostics(t *testing.T, diagnostics []ArtifactDiagnostic) {
	t.Helper()
	for _, diagnostic := range diagnostics {
		if err := diagnostic.Validate(); err != nil {
			t.Fatalf("inspection diagnostic %+v is invalid: %v", diagnostic, err)
		}
	}
}

func requireValidArtifactErrorDiagnostics(t *testing.T, err error) {
	t.Helper()
	var diagnosticErr *ArtifactDiagnosticError
	if errors.As(err, &diagnosticErr) {
		if validateErr := diagnosticErr.Diagnostic.Validate(); validateErr != nil {
			t.Fatalf("diagnostic error %+v is invalid: %v", diagnosticErr.Diagnostic, validateErr)
		}
	}
}

func assertConformanceInspection(t *testing.T, tc artifactConformanceCase, insp ArtifactInspection) {
	t.Helper()
	adapter := tc.Adapter
	if insp.Detection.Format != adapter.Format() {
		t.Fatalf("inspection format = %q, want %q", insp.Detection.Format, adapter.Format())
	}
	if tc.WantKind != "" && insp.Detection.Kind != tc.WantKind {
		t.Fatalf("inspection kind = %q, want %q", insp.Detection.Kind, tc.WantKind)
	}
	if tc.WantVersion != 0 && insp.Detection.Version != tc.WantVersion {
		t.Fatalf("inspection version = %d, want %d", insp.Detection.Version, tc.WantVersion)
	}
	if tc.WantVersion == 0 && !adapter.VersionRange().Contains(insp.Detection.Version) {
		t.Fatalf("inspection version = %d, want within adapter range %+v", insp.Detection.Version, adapter.VersionRange())
	}
	if insp.Manifest.Format != adapter.Format() {
		t.Fatalf("manifest format = %q, want %q", insp.Manifest.Format, adapter.Format())
	}
	if insp.Manifest.Kind != insp.Detection.Kind {
		t.Fatalf("manifest kind = %q, detection kind = %q", insp.Manifest.Kind, insp.Detection.Kind)
	}
	if insp.Capabilities != adapter.Capabilities() {
		t.Fatalf("inspection capabilities = %+v, want adapter capabilities %+v", insp.Capabilities, adapter.Capabilities())
	}
	requireValidArtifactDiagnostics(t, insp.Diagnostics)
	if insp.TensorManifest != nil {
		if err := insp.TensorManifest.Validate(adapter.Limits()); err != nil {
			t.Fatalf("inspection tensor manifest is invalid under adapter limits: %v", err)
		}
		if insp.Manifest.ArtifactID != insp.TensorManifest.ArtifactID {
			t.Fatalf("manifest artifact ID %q != tensor manifest artifact ID %q", insp.Manifest.ArtifactID, insp.TensorManifest.ArtifactID)
		}
	}
}

func runArtifactAdapterConformance(t *testing.T, tc artifactConformanceCase) {
	t.Helper()
	if tc.Adapter == nil {
		t.Fatal("conformance case requires an adapter")
	}
	cycles := tc.Cycles
	if cycles <= 0 {
		cycles = 3
	}
	registry := NewArtifactAdapterRegistry()
	if err := registry.Register(tc.Adapter); err != nil {
		t.Fatalf("register conformance adapter: %v", err)
	}
	statuses := registry.Statuses()
	if len(statuses) != 1 {
		t.Fatalf("registry Statuses() returned %d entries, want 1", len(statuses))
	}
	status := statuses[0]
	if err := status.Validate(); err != nil {
		t.Fatalf("registry status is invalid: %v", err)
	}
	if status.Format != tc.Adapter.Format() || status.VersionRange != tc.Adapter.VersionRange() ||
		status.Capabilities != tc.Adapter.Capabilities() || status.Limits != tc.Adapter.Limits() {
		t.Fatalf("registry status = %+v, want fields derived from adapter %+v", status, tc.Adapter)
	}
	if len(status.Evidence) == 0 {
		t.Fatalf("registry status for %s has no evidence links", status.Format)
	}

	limits := tc.Adapter.Limits()
	insp, err := InspectArtifact(context.Background(), registry, tc.Valid, limits)
	if err != nil {
		t.Fatalf("InspectArtifact(valid): %v", err)
	}
	assertConformanceInspection(t, tc, insp)

	cancelledCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := InspectArtifact(cancelledCtx, registry, tc.Valid, limits); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled InspectArtifact error = %v, want context.Canceled", err)
	}
	if handle, err := OpenArtifact(cancelledCtx, registry, tc.Valid, limits); handle != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled OpenArtifact handle/error = %v/%v, want nil/context.Canceled", handle, err)
	}

	if tc.Malformed.Path != "" {
		if _, err := InspectArtifact(context.Background(), registry, tc.Malformed, limits); err == nil {
			t.Fatal("InspectArtifact(malformed) succeeded, want error")
		} else {
			requireValidArtifactErrorDiagnostics(t, err)
		}
		if handle, err := OpenArtifact(context.Background(), registry, tc.Malformed, limits); handle != nil || err == nil {
			t.Fatalf("OpenArtifact(malformed) handle/error = %v/%v, want nil/error", handle, err)
		} else {
			requireValidArtifactErrorDiagnostics(t, err)
		}
	}

	for cycle := 0; cycle < cycles; cycle++ {
		handle, err := OpenArtifact(context.Background(), registry, tc.Valid, limits)
		if err != nil {
			t.Fatalf("cycle %d OpenArtifact: %v", cycle, err)
		}
		if handle == nil {
			t.Fatalf("cycle %d OpenArtifact returned nil handle", cycle)
		}
		handleInsp, err := handle.Inspection()
		if err != nil {
			t.Fatalf("cycle %d Inspection: %v", cycle, err)
		}
		assertConformanceInspection(t, tc, handleInsp)
		if handleInsp.Detection.Format != insp.Detection.Format || handleInsp.Detection.Version != insp.Detection.Version ||
			handleInsp.Manifest.ArtifactID != insp.Manifest.ArtifactID {
			t.Fatalf("cycle %d handle inspection does not match InspectArtifact: %+v vs %+v", cycle, handleInsp.Detection, insp.Detection)
		}

		var retained *tensor.Tensor
		var storageHandle StorageArtifactHandle
		if tc.TensorName != "" {
			var ok bool
			storageHandle, ok = handle.(StorageArtifactHandle)
			if !ok {
				t.Fatalf("cycle %d handle %T does not implement StorageArtifactHandle", cycle, handle)
			}
			got, err := storageHandle.ReadTensor(context.Background(), tc.TensorName)
			if err != nil {
				t.Fatalf("cycle %d ReadTensor(%q): %v", cycle, tc.TensorName, err)
			}
			if got == nil {
				t.Fatalf("cycle %d ReadTensor(%q) returned nil tensor", cycle, tc.TensorName)
			}
			if tc.VerifyTensor != nil {
				tc.VerifyTensor(t, got)
			} else if _, err := got.Metadata(); err != nil {
				t.Fatalf("cycle %d tensor metadata: %v", cycle, err)
			}
			if cycle == 0 {
				retained = got
			} else if err := got.Close(); err != nil {
				t.Fatalf("cycle %d close tensor: %v", cycle, err)
			}
			if missing, err := storageHandle.ReadTensor(context.Background(), "definitely.missing.tensor"); missing != nil || !errors.Is(err, errs.ErrMissingWeights) {
				t.Fatalf("cycle %d missing tensor = %v/%v, want nil/ErrMissingWeights", cycle, missing, err)
			}
			readCtx, stop := context.WithCancel(context.Background())
			stop()
			if gotCancelled, err := storageHandle.ReadTensor(readCtx, tc.TensorName); gotCancelled != nil || !errors.Is(err, context.Canceled) {
				t.Fatalf("cycle %d cancelled ReadTensor = %v/%v, want nil/context.Canceled", cycle, gotCancelled, err)
			}
			concurrentErrors := make(chan error, 4)
			var wg sync.WaitGroup
			for i := 0; i < 4; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					value, err := storageHandle.ReadTensor(context.Background(), tc.TensorName)
					if err != nil {
						concurrentErrors <- err
						return
					}
					if value == nil {
						concurrentErrors <- errors.New("concurrent ReadTensor returned nil tensor")
						return
					}
					if err := value.Close(); err != nil {
						concurrentErrors <- err
					}
				}()
			}
			wg.Wait()
			close(concurrentErrors)
			for err := range concurrentErrors {
				t.Fatalf("cycle %d concurrent ReadTensor: %v", cycle, err)
			}
		}

		var graphHandle GraphArtifactHandle
		if tc.VerifyGraph != nil {
			var ok bool
			graphHandle, ok = handle.(GraphArtifactHandle)
			if !ok {
				t.Fatalf("cycle %d handle %T does not implement GraphArtifactHandle", cycle, handle)
			}
			model, err := graphHandle.ReadGraph(context.Background())
			if err != nil {
				t.Fatalf("cycle %d ReadGraph: %v", cycle, err)
			}
			if model == nil {
				t.Fatalf("cycle %d ReadGraph returned nil model", cycle)
			}
			tc.VerifyGraph(t, model)
			if err := model.Close(); err != nil {
				t.Fatalf("cycle %d close owned graph model: %v", cycle, err)
			}
			again, err := graphHandle.ReadGraph(context.Background())
			if err != nil {
				t.Fatalf("cycle %d second ReadGraph: %v", cycle, err)
			}
			if again == nil {
				t.Fatalf("cycle %d second ReadGraph returned nil model", cycle)
			}
			tc.VerifyGraph(t, again)
			if err := again.Close(); err != nil {
				t.Fatalf("cycle %d close second owned graph model: %v", cycle, err)
			}
		}

		if err := handle.Close(); err != nil {
			t.Fatalf("cycle %d first Close: %v", cycle, err)
		}
		if err := handle.Close(); err != nil {
			t.Fatalf("cycle %d second Close must be idempotent: %v", cycle, err)
		}
		if _, err := handle.Inspection(); !errors.Is(err, errs.ErrInvalidState) {
			t.Fatalf("cycle %d Inspection after close error = %v, want ErrInvalidState", cycle, err)
		}
		if storageHandle != nil {
			if got, err := storageHandle.ReadTensor(context.Background(), tc.TensorName); got != nil || !errors.Is(err, errs.ErrInvalidState) {
				t.Fatalf("cycle %d ReadTensor after close = %v/%v, want nil/ErrInvalidState", cycle, got, err)
			}
		}
		if graphHandle != nil {
			if model, err := graphHandle.ReadGraph(context.Background()); model != nil || !errors.Is(err, errs.ErrInvalidState) {
				t.Fatalf("cycle %d ReadGraph after close = %v/%v, want nil/ErrInvalidState", cycle, model, err)
			}
		}
		if retained != nil {
			// Tensor owned tetap sah setelah handle storage ditutup.
			if tc.VerifyTensor != nil {
				tc.VerifyTensor(t, retained)
			}
			if err := retained.Close(); err != nil {
				t.Fatalf("cycle %d close retained tensor: %v", cycle, err)
			}
		}
	}
}

func TestArtifactAdapterStatusNormalizeAndValidate(t *testing.T) {
	registry := NewArtifactAdapterRegistry()
	plain := &fakeArtifactAdapter{format: ArtifactFormatGGUF, kind: ArtifactKindStorage, min: 2, max: 2, caps: fakeTestCaps(), version: 2}
	if err := registry.Register(plain); err != nil {
		t.Fatalf("register plain adapter: %v", err)
	}
	statuses := registry.Statuses()
	if len(statuses) != 1 || statuses[0].Status != StatusExperimental || len(statuses[0].Evidence) == 0 {
		t.Fatalf("plain adapter statuses = %+v, want one experimental status with evidence", statuses)
	}
	if err := statuses[0].Validate(); err != nil {
		t.Fatalf("plain adapter status invalid: %v", err)
	}

	bogus := &bogusStatusArtifactAdapter{fakeArtifactAdapter: &fakeArtifactAdapter{format: ArtifactFormatGGUF, kind: ArtifactKindStorage, min: 3, max: 3, caps: fakeTestCaps(), version: 3}}
	bogusRegistry := NewArtifactAdapterRegistry()
	if err := bogusRegistry.Register(bogus); err != nil {
		t.Fatalf("register bogus-status adapter: %v", err)
	}
	statuses = bogusRegistry.Statuses()
	if len(statuses) != 1 || statuses[0].Format != ArtifactFormatGGUF || statuses[0].VersionRange.Min != 3 || statuses[0].Status != StatusExperimental {
		t.Fatalf("bogus provider status was not normalized: %+v", statuses)
	}

	invalid := statuses[0].Clone()
	invalid.Evidence = []string{"https://example.invalid/evidence"}
	if err := invalid.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("URL evidence error = %v, want ErrInvalidArgument", err)
	}
	invalid = statuses[0].Clone()
	invalid.Status = StatusSupported
	invalid.Evidence = nil
	if err := invalid.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("supported without evidence error = %v, want ErrInvalidArgument", err)
	}
}

type bogusStatusArtifactAdapter struct {
	*fakeArtifactAdapter
}

func (a *bogusStatusArtifactAdapter) AdapterStatus() ArtifactAdapterStatus {
	return ArtifactAdapterStatus{
		Format:       ArtifactFormatNative,
		Kind:         ArtifactKindStorage,
		VersionRange: ArtifactVersionRange{Min: 1, Max: 1},
		Status:       StatusSupported,
	}
}

func TestDefaultArtifactAdapterRegistryStatuses(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	statuses := registry.Statuses()
	wantFormats := []ArtifactFormatID{ArtifactFormatGGUF, ArtifactFormatNative, ArtifactFormatNPY, ArtifactFormatNPZ, ArtifactFormatONNX, ArtifactFormatRawManifest, ArtifactFormatSafetensors}
	if len(statuses) != len(wantFormats) {
		t.Fatalf("default registry statuses = %d, want %d", len(statuses), len(wantFormats))
	}
	for i, format := range wantFormats {
		status := statuses[i]
		if status.Format != format {
			t.Fatalf("status[%d].Format = %q, want %q", i, status.Format, format)
		}
		if err := status.Validate(); err != nil {
			t.Fatalf("status[%d] invalid: %v", i, err)
		}
		known, _ := ArtifactFormatVersionRange(format)
		if status.VersionRange != known {
			t.Fatalf("status[%d].VersionRange = %+v, want known %+v", i, status.VersionRange, known)
		}
		if status.Status != StatusExperimental {
			t.Fatalf("status[%d].Status = %v, want experimental", i, status.Status)
		}
		if len(status.Evidence) == 0 {
			t.Fatalf("status[%d] has no evidence links", i)
		}
		adapter, err := registry.Lookup(format, known.Min)
		if err != nil {
			t.Fatalf("lookup %s: %v", format, err)
		}
		if status.Capabilities != adapter.Capabilities() || status.Limits != adapter.Limits() {
			t.Fatalf("status[%d] capabilities/limits do not match adapter", i)
		}
	}
	if got := registry.Formats(); len(got) != len(wantFormats) {
		t.Fatalf("default registry Formats() = %v, want %v", got, wantFormats)
	}
}
