package interop

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// incapableBackend adalah backend yang terdaftar tetapi tidak mendukung
// invokasi apa pun: negosiasi tidak boleh menyamakannya dengan mampu.
type incapableBackend struct{}

func (incapableBackend) Name() string              { return "incapable" }
func (incapableBackend) Kind() compute.BackendKind { return compute.BackendReference }
func (incapableBackend) Supports(compute.KernelSpec, compute.Invocation) bool {
	return false
}
func (incapableBackend) Execute(context.Context, compute.KernelSpec, compute.Invocation) error {
	return errs.ErrUnsupportedBackend
}

// panickingBackend menguji bahwa Supports yang panic tidak menjatuhkan
// proses negosiasi.
type panickingBackend struct{}

func (panickingBackend) Name() string              { return "panicking" }
func (panickingBackend) Kind() compute.BackendKind { return compute.BackendReference }
func (panickingBackend) Supports(compute.KernelSpec, compute.Invocation) bool {
	panic("boom")
}
func (panickingBackend) Execute(context.Context, compute.KernelSpec, compute.Invocation) error {
	return errs.ErrUnsupportedBackend
}

// capabilityTestModel membangun model terurai:
// x -> Add(w) -> Relu -> QuantizeLinear(scale,zp) -> y_q.
func capabilityTestModel(t *testing.T) *ONNXModel {
	t.Helper()
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2)},
		[][]byte{onnxValueInfo("y_q", 3, 2)},
		[][]byte{
			onnxNode("add", "Add", []string{"x", "w"}, []string{"h"}),
			onnxNode("relu", "Relu", []string{"h"}, []string{"r"}),
			onnxNode("q", "QuantizeLinear", []string{"r", "scale", "zero_point"}, []string{"y_q"}),
		},
		[][]byte{
			onnxRawInitializer("w", []int64{2}, 1, float32Raw(1, 2)),
			onnxRawInitializer("scale", []int64{1}, 1, float32Raw(0.1)),
			onnxRawInitializer("zero_point", []int64{1}, 3, []byte{0}),
		},
	))
	model, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	return model
}

func findCapability(t *testing.T, negotiation ONNXCapabilityNegotiation, name string) ONNXBackendCapability {
	t.Helper()
	for _, cap := range negotiation.Backends {
		if cap.BackendName == name {
			return cap
		}
	}
	t.Fatalf("backend %q not in negotiation %+v", name, negotiation.Backends)
	return ONNXBackendCapability{}
}

func TestNegotiateONNXCapabilitiesDistinguishesRegisteredVsExecutable(t *testing.T) {
	model := capabilityTestModel(t)
	defer model.Close()

	reference := compute.NewReferenceCPUBackend()
	negotiation, err := NegotiateONNXCapabilities(model, []compute.Backend{incapableBackend{}, reference})
	if err != nil {
		t.Fatalf("NegotiateONNXCapabilities: %v", err)
	}
	if len(negotiation.Operators) != 3 {
		t.Fatalf("operators = %v, want 3 unique ops", negotiation.Operators)
	}
	if negotiation.Recommended != reference.Name() {
		t.Fatalf("recommended = %q, want %q", negotiation.Recommended, reference.Name())
	}

	incapable := findCapability(t, negotiation, "incapable")
	if incapable.FullyCapable {
		t.Fatal("incapable backend must not be fully capable")
	}
	// Kernel QDQ executor tidak bergantung backend: QuantizeLinear tetap
	// executable; Add/Relu kernel compute tidak.
	if len(incapable.ExecutableOps) != 1 || incapable.ExecutableOps[0] != "QuantizeLinear" {
		t.Fatalf("incapable executable ops = %v, want [QuantizeLinear]", incapable.ExecutableOps)
	}
	if len(incapable.MissingOps) != 2 {
		t.Fatalf("incapable missing ops = %v, want [Add Relu]", incapable.MissingOps)
	}
	for _, op := range incapable.MissingOps {
		if incapable.MissingReasons[op] == "" {
			t.Fatalf("missing reason for %s is empty", op)
		}
	}

	full := findCapability(t, negotiation, reference.Name())
	if !full.FullyCapable {
		t.Fatalf("reference backend must be fully capable, missing=%v reasons=%v", full.MissingOps, full.MissingReasons)
	}
	if len(full.ExecutableOps) != 3 {
		t.Fatalf("reference executable ops = %v, want 3", full.ExecutableOps)
	}
}

func TestNegotiateONNXCapabilitiesPanickingBackend(t *testing.T) {
	model := capabilityTestModel(t)
	defer model.Close()
	negotiation, err := NegotiateONNXCapabilities(model, []compute.Backend{panickingBackend{}})
	if err != nil {
		t.Fatalf("NegotiateONNXCapabilities: %v", err)
	}
	cap := findCapability(t, negotiation, "panicking")
	if cap.FullyCapable {
		t.Fatal("panicking backend must not be fully capable")
	}
	reason := cap.MissingReasons["Add"]
	if !strings.Contains(reason, "panicked") {
		t.Fatalf("Add missing reason = %q, want panic mention", reason)
	}
	// QDQ tetap executable (kernel executor, bukan backend).
	found := false
	for _, op := range cap.ExecutableOps {
		if op == "QuantizeLinear" {
			found = true
		}
	}
	if !found {
		t.Fatalf("panicking backend executable ops = %v, want QuantizeLinear included", cap.ExecutableOps)
	}
}

func TestNegotiateONNXCapabilitiesWithRegistry(t *testing.T) {
	model := capabilityTestModel(t)
	defer model.Close()
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()

	negotiation, err := NegotiateONNXCapabilitiesWithRegistry(registry, model)
	if err != nil {
		t.Fatalf("NegotiateONNXCapabilitiesWithRegistry: %v", err)
	}
	if negotiation.Recommended == "" {
		t.Fatalf("expected a recommended backend, got %+v", negotiation)
	}
	anyFull := false
	for _, cap := range negotiation.Backends {
		if cap.FullyCapable {
			anyFull = true
		}
	}
	if !anyFull {
		t.Fatal("expected at least one fully capable backend in default registry")
	}
}

func TestNegotiateONNXCapabilitiesCustomDomainAndUnknownShape(t *testing.T) {
	// Domain kustom: tidak pernah executable.
	customModel := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "custom",
		Inputs:    []ONNXValueInfo{{Name: "x", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true}},
		Outputs:   []ONNXValueInfo{{Name: "y", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true}},
		Nodes: []ONNXNode{
			{Name: "n", OpType: "Add", Domain: "custom.domain", Inputs: []string{"x", "x"}, Outputs: []string{"y"}, Attributes: map[string]ONNXAttribute{}},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
	negotiation, err := NegotiateONNXCapabilities(customModel, []compute.Backend{compute.NewReferenceCPUBackend()})
	if err != nil {
		t.Fatalf("Negotiate custom domain: %v", err)
	}
	cap0 := negotiation.Backends[0]
	if cap0.FullyCapable || len(cap0.MissingOps) != 1 {
		t.Fatalf("custom domain capability = %+v, want missing Add", cap0)
	}
	if !strings.Contains(cap0.MissingReasons["Add"], "domain") {
		t.Fatalf("custom domain reason = %q", cap0.MissingReasons["Add"])
	}
	if err := ValidateExecutableGraph(customModel); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("ValidateExecutableGraph custom domain: got %v, want ErrUnsupportedOperation", err)
	}

	// Bentuk/dtype deklarasi tidak diketahui (model manual tanpa registry
	// tipe): operator compute dinyatakan hilang dengan alasan unknown,
	// bukan diam-diam mampu.
	manualModel := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "manual",
		Inputs:    []ONNXValueInfo{{Name: "x", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true}},
		Outputs:   []ONNXValueInfo{{Name: "y", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true}},
		Nodes: []ONNXNode{
			{Name: "n", OpType: "Add", Inputs: []string{"x", "x"}, Outputs: []string{"y"}, Attributes: map[string]ONNXAttribute{}},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
	negotiation2, err := NegotiateONNXCapabilities(manualModel, []compute.Backend{compute.NewReferenceCPUBackend()})
	if err != nil {
		t.Fatalf("Negotiate manual model: %v", err)
	}
	cap1 := negotiation2.Backends[0]
	if cap1.FullyCapable {
		t.Fatal("unknown-shape Add must not be fully capable")
	}
	if !strings.Contains(cap1.MissingReasons["Add"], "unknown") {
		t.Fatalf("unknown-shape reason = %q, want unknown mention", cap1.MissingReasons["Add"])
	}
}

func TestExecutorNegotiateCapabilities(t *testing.T) {
	model := capabilityTestModel(t)
	defer model.Close()
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	negotiation, err := executor.NegotiateCapabilities()
	if err != nil {
		t.Fatalf("NegotiateCapabilities: %v", err)
	}
	if len(negotiation.Backends) != 1 || !negotiation.Backends[0].FullyCapable {
		t.Fatalf("executor negotiation = %+v, want one fully capable backend", negotiation)
	}
	if err := ValidateExecutableGraph(model); err != nil {
		t.Fatalf("ValidateExecutableGraph(parsed QDQ model): %v", err)
	}
}

func TestNegotiateONNXCapabilitiesRejectsInvalid(t *testing.T) {
	model := capabilityTestModel(t)
	defer model.Close()
	if _, err := NegotiateONNXCapabilities(nil, []compute.Backend{compute.NewReferenceCPUBackend()}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil model: got %v, want ErrInvalidArgument", err)
	}
	if _, err := NegotiateONNXCapabilities(model, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("no backends: got %v, want ErrInvalidArgument", err)
	}
	if _, err := NegotiateONNXCapabilitiesWithRegistry(nil, model); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil registry: got %v, want ErrInvalidArgument", err)
	}
}
