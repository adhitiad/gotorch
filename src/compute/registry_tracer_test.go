package compute

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

// tracerTestInvocation membangun invocation valid satu output float32
// (memakai testStorage/testBackend dari backend_test.go).
func tracerTestInvocation(t *testing.T) (KernelSpec, Invocation) {
	t.Helper()
	s, err := shape.New(1)
	if err != nil {
		t.Fatal(err)
	}
	m, err := tensor.NewMetadata(dtype.Float32, s)
	if err != nil {
		t.Fatal(err)
	}
	spec := KernelSpec{Operation: "identity", DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := Invocation{Outputs: []Argument{{Metadata: m, Storage: &testStorage{size: 4}}}}
	return spec, call
}

func newTracedRegistry(t *testing.T) (*Registry, *observability.MemoryRecorder) {
	t.Helper()
	recorder, err := observability.NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	reg := NewRegistry()
	reg.Tracer = observability.NewTracer(recorder)
	if err := reg.Register(testBackend{}); err != nil {
		t.Fatal(err)
	}
	return reg, recorder
}

// TestRegistryExecuteRecordsKernelSpan membuktikan Registry.Tracer merekam
// tepat satu span StageKernel yang selesai sukses per Execute.
func TestRegistryExecuteRecordsKernelSpan(t *testing.T) {
	reg, recorder := newTracedRegistry(t)
	spec, call := tracerTestInvocation(t)
	if err := reg.Execute(context.Background(), spec, call); err != nil {
		t.Fatal(err)
	}
	records := recorder.Snapshot()
	if len(records) != 1 {
		t.Fatalf("records=%d want 1 kernel span: %+v", len(records), records)
	}
	rec := records[0]
	if rec.Stage != observability.StageKernel {
		t.Fatalf("stage=%v want kernel", rec.Stage)
	}
	if rec.Phase != observability.PhaseFinish {
		t.Fatalf("phase=%v want finish", rec.Phase)
	}
	if err := rec.Validate(); err != nil {
		t.Fatalf("kernel span record tidak valid: %v", err)
	}
}

// TestRegistryExecutePreferenceRecordsKernelSpan membuktikan jalur
// ExecuteWithBackendPreference juga merekam span kernel.
func TestRegistryExecutePreferenceRecordsKernelSpan(t *testing.T) {
	reg, recorder := newTracedRegistry(t)
	spec, call := tracerTestInvocation(t)
	if err := reg.ExecuteWithBackendPreference(context.Background(), BackendReference, spec, call); err != nil {
		t.Fatal(err)
	}
	records := recorder.Snapshot()
	if len(records) != 1 || records[0].Stage != observability.StageKernel || records[0].Phase != observability.PhaseFinish {
		t.Fatalf("records=%+v want satu kernel span finish", records)
	}
}

// TestRegistryKernelSpanRecordsSelectionError membuktikan kegagalan seleksi
// backend dicatat sebagai span kernel berfase error berkategori.
func TestRegistryKernelSpanRecordsSelectionError(t *testing.T) {
	recorder, err := observability.NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	reg := NewRegistry() // tanpa backend terdaftar
	reg.Tracer = observability.NewTracer(recorder)
	spec, call := tracerTestInvocation(t)
	if err := reg.Execute(context.Background(), spec, call); err == nil {
		t.Fatal("Execute tanpa backend harus gagal")
	}
	records := recorder.Snapshot()
	if len(records) != 1 {
		t.Fatalf("records=%d want 1 kernel span error: %+v", len(records), records)
	}
	if records[0].Stage != observability.StageKernel || records[0].Phase != observability.PhaseError {
		t.Fatalf("record=%+v want kernel/error", records[0])
	}
	if records[0].ErrorCategory == observability.ErrorCategoryNone || records[0].ErrorCategory == "" {
		t.Fatalf("error category kosong pada span error: %+v", records[0])
	}
}

// TestRegistryKernelSpanSkipsCancelledContext membuktikan konteks yang
// sudah batal ditolak sebelum span dimulai (tidak ada record kernel).
func TestRegistryKernelSpanSkipsCancelledContext(t *testing.T) {
	reg, recorder := newTracedRegistry(t)
	spec, call := tracerTestInvocation(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := reg.Execute(ctx, spec, call); err == nil {
		t.Fatal("Execute dengan konteks batal harus gagal")
	}
	if got := len(recorder.Snapshot()); got != 0 {
		t.Fatalf("records=%d want 0 untuk konteks batal sebelum dispatch", got)
	}
}
