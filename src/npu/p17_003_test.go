//go:build gotorch_npu

package npu_test

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/npu"
	"github.com/adhitiad/gotorch/src/platform"
)

// TestNPUAdapterDiscoveryEvidence records the declared discovery contract: one
// explicit registration yields exactly the reference devices declared by the
// support matrix, with no hardware probe.
func TestNPUAdapterDiscoveryEvidence(t *testing.T) {
	registry := new(accelerator.AdapterRegistry)
	if err := registry.Register(npu.NPURegistration()); err != nil {
		t.Fatalf("Register: %v", err)
	}
	options := accelerator.AdapterDiscoveryOptions{
		Runtime:                 platform.Target{OS: "linux", Arch: "amd64"},
		AllowedAdapterBuildTags: []accelerator.AdapterBuildTag{accelerator.AdapterBuildTag("gotorch_npu")},
	}
	result, err := registry.Discover(context.Background(), options)
	if err != nil {
		t.Fatalf("Discover: %v", err)
	}
	if len(result.Adapters) != 1 {
		t.Fatalf("adapters = %d, want 1", len(result.Adapters))
	}
	status := result.Adapters[0]
	if status.Name != "npu-reference" {
		t.Fatalf("adapter name = %q, want npu-reference", status.Name)
	}
	if len(status.Devices) != 2 {
		t.Fatalf("devices = %d, want 2", len(status.Devices))
	}

	wantIDs := []string{"npu:0", "npu:1"}
	for i, wantID := range wantIDs {
		descriptor := status.Devices[i]
		if descriptor.Device.ID != wantID {
			t.Errorf("device %d id = %q, want %q", i, descriptor.Device.ID, wantID)
		}
		if descriptor.RuntimeVersion != "npu-v1" || descriptor.DriverVersion != "ref-1.0" {
			t.Errorf("device %s runtime/driver = %q/%q", wantID, descriptor.RuntimeVersion, descriptor.DriverVersion)
		}
		t.Logf("NPU device=%s runtime=%s driver=%s batch=%d memory_bytes=%d caps=%s",
			descriptor.Device.String(), descriptor.RuntimeVersion, descriptor.DriverVersion,
			descriptor.MaxBatchSize, descriptor.MaxMemoryBytes, descriptor.Capabilities)
	}
}

// TestNPUAdapterPlacementEvidence records compiler placement parity: a declared
// operator/dtype maps to the adapter when a device exists, and every uncovered
// pair falls back to the Pure Go CPU backend.
func TestNPUAdapterPlacementEvidence(t *testing.T) {
	graph := compiler.NewGraph("npu-placement")
	left, err := graph.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue left: %v", err)
	}
	right, err := graph.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue right: %v", err)
	}
	add32, err := graph.AddNode(compiler.OpAdd, left, right)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	add32.Outputs[0].DType = dtype.Float32

	left64, err := graph.AddValue(dtype.Float64, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue left64: %v", err)
	}
	right64, err := graph.AddValue(dtype.Float64, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue right64: %v", err)
	}
	add64, err := graph.AddNode(compiler.OpAdd, left64, right64)
	if err != nil {
		t.Fatalf("AddNode add64: %v", err)
	}
	add64.Outputs[0].DType = dtype.Float64
	if err := graph.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	registration := npu.NPURegistration()
	adapters := []accelerator.AdapterRegistration{registration}
	devices := map[string][]accelerator.Device{
		registration.Name: {{Kind: accelerator.DeviceKindNPU, ID: "npu:0"}},
	}
	policy := compiler.DefaultPlacementPolicy()
	placement, err := compiler.Place(graph, adapters, devices, &policy)
	if err != nil {
		t.Fatalf("Place: %v", err)
	}

	decision, ok := placement.Decision(add32.ID)
	if !ok {
		t.Fatal("missing decision for add/float32")
	}
	if decision.Backend != compiler.PlacementBackendAdapter || decision.Adapter != registration.Name {
		t.Errorf("add/float32 backend = %v adapter = %q, want adapter %q", decision.Backend, decision.Adapter, registration.Name)
	}
	t.Logf("NPU placement op=%s dtype=%s backend=%v adapter=%q device=%s",
		decision.Op, decision.DType, decision.Backend, decision.Adapter, decision.Device.String())

	decision, ok = placement.Decision(add64.ID)
	if !ok {
		t.Fatal("missing decision for add/float64")
	}
	if decision.Backend != compiler.PlacementBackendCPU {
		t.Errorf("add/float64 backend = %v, want CPU fallback", decision.Backend)
	}
	t.Logf("NPU placement op=%s dtype=%s backend=%v reason=%q",
		decision.Op, decision.DType, decision.Backend, decision.Reason)

	noDevices, err := compiler.Place(graph, adapters, nil, &policy)
	if err != nil {
		t.Fatalf("Place without devices: %v", err)
	}
	decision, ok = noDevices.Decision(add32.ID)
	if !ok || decision.Backend != compiler.PlacementBackendCPU {
		t.Fatalf("add/float32 without device = %+v, want CPU fallback", decision)
	}
}

func BenchmarkNPUAdapterDiscover(b *testing.B) {
	adapter := npu.NewNPUAdapter()
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		devices, err := adapter.Discover(ctx)
		if err != nil {
			b.Fatal(err)
		}
		if len(devices) != 2 {
			b.Fatalf("devices = %d, want 2", len(devices))
		}
	}
}

func BenchmarkNPUAdapterRegistration(b *testing.B) {
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		registration := npu.NPURegistration()
		if err := registration.Validate(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkNPUAdapterCoverageLookup(b *testing.B) {
	registration := npu.NPURegistration()
	if registration.Coverage == nil {
		b.Fatal("registration coverage is nil")
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		entry, ok := registration.Coverage.Lookup("conv2d", dtype.Float32)
		if !ok || entry.Status < accelerator.CoverageExperimental {
			b.Fatal("conv2d/float32 coverage is missing")
		}
	}
}

func BenchmarkNPUAdapterRegistryDiscover(b *testing.B) {
	registry := new(accelerator.AdapterRegistry)
	if err := registry.Register(npu.NPURegistration()); err != nil {
		b.Fatal(err)
	}
	options := accelerator.AdapterDiscoveryOptions{
		Runtime:                 platform.Target{OS: "linux", Arch: "amd64"},
		AllowedAdapterBuildTags: []accelerator.AdapterBuildTag{accelerator.AdapterBuildTag("gotorch_npu")},
	}
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result, err := registry.Discover(ctx, options)
		if err != nil {
			b.Fatal(err)
		}
		if len(result.Adapters) != 1 || len(result.Adapters[0].Devices) != 2 {
			b.Fatalf("discovery returned %d adapters", len(result.Adapters))
		}
	}
}
