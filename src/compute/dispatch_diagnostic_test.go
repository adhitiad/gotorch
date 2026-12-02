package compute

import (
	"context"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func diagArg(t *testing.T, dt dtype.DType, dims ...int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	buf, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = buf.Release() })
	return Argument{Metadata: meta, Storage: buf}
}

func TestRegistryExplainReturnsStructuredDecision(t *testing.T) {
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	a := diagArg(t, dtype.Float32, 4)
	b := diagArg(t, dtype.Float32, 4)
	out := diagArg(t, dtype.Float32, 4)
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}

	decision, err := registry.Explain(spec, call)
	if err != nil {
		t.Fatalf("Explain: %v", err)
	}
	if decision.Selected == "" {
		t.Fatal("decision.Selected kosong")
	}
	if decision.Operation != OpAdd || decision.DType != dtype.Float32 {
		t.Fatalf("decision metadata tidak cocok: %+v", decision)
	}
	if len(decision.Candidates) == 0 {
		t.Fatal("decision.Candidates kosong")
	}
	for _, c := range decision.Candidates {
		if c.Name == "" || c.Reason == "" {
			t.Fatalf("candidate tidak lengkap: %+v", c)
		}
	}
}

func TestRegistryExplainUnsupportedIsDataSafe(t *testing.T) {
	registry := NewRegistry()
	if err := registry.Register(NewReferenceCPUBackend()); err != nil {
		t.Fatalf("Register: %v", err)
	}
	a := diagArg(t, dtype.Float32, 4)
	out := diagArg(t, dtype.Float32, 4)
	spec := KernelSpec{Operation: "unknown-op", DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}

	decision, err := registry.Explain(spec, call)
	if err == nil {
		t.Fatal("expected error")
	}
	if decision.Selected != "" {
		t.Fatalf("unexpected selected backend: %+v", decision)
	}
	msg := err.Error()
	if strings.Contains(msg, "secret") || strings.Contains(msg, "token") || strings.Contains(msg, "password") {
		t.Fatalf("error bocor data sensitif: %v", err)
	}
}
