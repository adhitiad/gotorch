package accelerator

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/platform"
)

func TestAdapterBuildTagValidation(t *testing.T) {
	tests := []struct {
		name    string
		tag     AdapterBuildTag
		wantErr bool
	}{
		{"valid TPU tag", AdapterBuildTag("gotorch_tpu"), false},
		{"valid NPU tag", AdapterBuildTag("gotorch_npu"), false},
		{"valid custom TPU tag", AdapterBuildTag("gotorch_tpu_v2"), false},
		{"invalid no prefix", AdapterBuildTag("tpu"), true},
		{"invalid empty", AdapterBuildTag(""), true},
		{"invalid only prefix", AdapterBuildTag("gotorch_"), true},
		{"invalid space", AdapterBuildTag("gotorch tpu"), true},
		{"invalid control char", AdapterBuildTag("gotorch_tpu\x00"), true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.tag.Validate()
			if tc.wantErr && err == nil {
				t.Fatalf("expected error for tag %q", tc.tag)
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error for tag %q: %v", tc.tag, err)
			}
		})
	}
}

func TestAdapterKind(t *testing.T) {
	if !AdapterKindTPU.Valid() {
		t.Fatal("TPU kind should be valid")
	}
	if !AdapterKindNPU.Valid() {
		t.Fatal("NPU kind should be valid")
	}
	if AdapterKindInvalid.Valid() {
		t.Fatal("Invalid kind should not be valid")
	}
	if AdapterKindTPU.String() != "tpu" {
		t.Fatalf("TPU kind string = %q", AdapterKindTPU.String())
	}
	if AdapterKindNPU.String() != "npu" {
		t.Fatalf("NPU kind string = %q", AdapterKindNPU.String())
	}
}

func TestAdapterCapabilities(t *testing.T) {
	caps, err := NewAdapterCapabilities(AdapterCapFP16, AdapterCapBF16, AdapterCapInt8)
	if err != nil {
		t.Fatalf("NewAdapterCapabilities: %v", err)
	}
	if !caps.Valid() {
		t.Fatal("capabilities should be valid")
	}
	if !caps.Has(AdapterCapFP16) {
		t.Fatal("should have FP16")
	}
	if caps.Has(AdapterCapInt4) {
		t.Fatal("should not have Int4")
	}

	required, _ := NewAdapterCapabilities(AdapterCapFP16)
	if !caps.Contains(required) {
		t.Fatal("should contain FP16")
	}

	tooMany, err := NewAdapterCapabilities(AdapterCapFP16, Capability(1<<31))
	if err == nil {
		t.Fatal("should reject undeclared capability")
	}
	_ = tooMany
}

func TestAdapterCapabilityBitsAreDistinct(t *testing.T) {
	bits := []Capability{
		AdapterCapFP16,
		AdapterCapBF16,
		AdapterCapInt8,
		AdapterCapInt4,
		AdapterCapTensorCore,
		AdapterCapMatrixMultiply,
		AdapterCapConvolution,
		AdapterCapSparseMatMul,
		AdapterCapEmbeddingLookup,
		AdapterCapDynamicShapes,
		AdapterCapQuantizedInt8,
		AdapterCapQuantizedInt4,
		AdapterCapNeuralNetwork,
		AdapterCapVisionAcceleration,
		AdapterCapAudioAcceleration,
	}
	names := []string{
		"fp16", "bf16", "int8", "int4", "tensor-core", "matmul", "conv",
		"sparse-matmul", "embedding-lookup", "dynamic-shapes",
		"quant-int8", "quant-int4", "neural-network", "vision-accel", "audio-accel",
	}
	seen := make(map[Capability]string, len(bits))
	for i, bit := range bits {
		if !AdapterValid(bit) {
			t.Fatalf("capability %s is not valid", names[i])
		}
		if prior, ok := seen[bit]; ok {
			t.Fatalf("capability %s shares bit %d with %s", names[i], bit, prior)
		}
		seen[bit] = names[i]
	}
	if AdapterCapBFloat16 != AdapterCapBF16 {
		t.Fatal("AdapterCapBFloat16 must alias AdapterCapBF16")
	}

	caps, err := NewAdapterCapabilities(AdapterCapSparseMatMul, AdapterCapQuantizedInt8)
	if err != nil {
		t.Fatalf("NewAdapterCapabilities: %v", err)
	}
	if caps.Has(AdapterCapBF16) {
		t.Fatal("sparse-matmul or quant-int8 collides with bf16")
	}
	if got := caps.String(); got != "sparse-matmul,quant-int8" {
		t.Fatalf("capability string = %q, want sparse-matmul,quant-int8", got)
	}
}

func TestAdapterDescriptorValidation(t *testing.T) {
	valid := AdapterDescriptor{
		Device:         Device{Kind: DeviceKindTPU, ID: "tpu:0"},
		Capabilities:   0,
		RuntimeVersion: "tpu-v2",
		DriverVersion:  "1.2.3",
		MaxBatchSize:   128,
		MaxMemoryBytes: 16 << 30,
	}
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid descriptor failed: %v", err)
	}

	invalidCPU := AdapterDescriptor{
		Device:         Device{Kind: DeviceKindCPU, ID: "cpu:0"},
		Capabilities:   0,
		RuntimeVersion: "tpu-v2",
		DriverVersion:  "1.2.3",
		MaxBatchSize:   128,
		MaxMemoryBytes: 16 << 30,
	}
	if err := invalidCPU.Validate(); err == nil {
		t.Fatal("CPU device should be rejected")
	}

	invalidCaps := AdapterDescriptor{
		Device:         Device{Kind: DeviceKindTPU, ID: "tpu:0"},
		Capabilities:   AdapterCapabilities(1 << 31), // undeclared bit
		RuntimeVersion: "tpu-v2",
		DriverVersion:  "1.2.3",
		MaxBatchSize:   128,
		MaxMemoryBytes: 16 << 30,
	}
	if err := invalidCaps.Validate(); err == nil {
		t.Fatal("undeclared capabilities should be rejected")
	}

	negativeBatch := AdapterDescriptor{
		Device:         Device{Kind: DeviceKindTPU, ID: "tpu:0"},
		Capabilities:   0,
		RuntimeVersion: "tpu-v2",
		DriverVersion:  "1.2.3",
		MaxBatchSize:   -1,
		MaxMemoryBytes: 16 << 30,
	}
	if err := negativeBatch.Validate(); err == nil {
		t.Fatal("negative batch size should be rejected")
	}
}

func TestAdapterRegistrationValidation(t *testing.T) {
	provider := &mockAdapterProvider{}
	valid := AdapterRegistration{
		Name:         "test-tpu",
		BuildTag:     AdapterBuildTag("gotorch_tpu_test"),
		Kind:         AdapterKindTPU,
		Targets:      []platform.Target{{OS: "linux", Arch: "amd64"}},
		Provider:     provider,
		Capabilities: 0,
	}
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid registration failed: %v", err)
	}

	invalidKind := valid
	invalidKind.Kind = AdapterKindInvalid
	if err := invalidKind.Validate(); err == nil {
		t.Fatal("invalid kind should be rejected")
	}

	noProvider := valid
	noProvider.Provider = nil
	if err := noProvider.Validate(); err == nil {
		t.Fatal("nil provider should be rejected")
	}

	invalidCaps := valid
	invalidCaps.Capabilities = AdapterCapabilities(1 << 31)
	if err := invalidCaps.Validate(); err == nil {
		t.Fatal("undeclared capabilities should be rejected")
	}

	duplicateTarget := valid
	duplicateTarget.Targets = []platform.Target{platform.Target{OS: "linux", Arch: "amd64"}, platform.Target{OS: "linux", Arch: "amd64"}}
	if err := duplicateTarget.Validate(); err == nil {
		t.Fatal("duplicate targets should be rejected")
	}
}

func TestAdapterRegistry(t *testing.T) {
	registry := &AdapterRegistry{}
	provider1 := &mockAdapterProvider{descriptors: []AdapterDescriptor{
		{Device: Device{Kind: DeviceKindTPU, ID: "tpu:0"}, Capabilities: 0},
	}}
	provider2 := &mockAdapterProvider{descriptors: []AdapterDescriptor{
		{Device: Device{Kind: DeviceKindNPU, ID: "npu:0"}, Capabilities: 0},
	}}

	reg1 := AdapterRegistration{
		Name:         "tpu-v1",
		BuildTag:     AdapterBuildTag("gotorch_tpu_v1"),
		Kind:         AdapterKindTPU,
		Targets:      []platform.Target{platform.Target{OS: "linux", Arch: "amd64"}},
		Provider:     provider1,
		Capabilities: 0,
	}
	reg2 := AdapterRegistration{
		Name:         "npu-v1",
		BuildTag:     AdapterBuildTag("gotorch_npu_v1"),
		Kind:         AdapterKindNPU,
		Targets:      []platform.Target{platform.Target{OS: "linux", Arch: "amd64"}},
		Provider:     provider2,
		Capabilities: 0,
	}

	if err := registry.Register(reg1); err != nil {
		t.Fatalf("register TPU: %v", err)
	}
	if err := registry.Register(reg2); err != nil {
		t.Fatalf("register NPU: %v", err)
	}

	adapters := registry.Adapters()
	if len(adapters) != 2 {
		t.Fatalf("expected 2 adapters, got %d", len(adapters))
	}
	if adapters[0].Name != "tpu-v1" || adapters[1].Name != "npu-v1" {
		t.Fatalf("adapter order not preserved: %v", adapters)
	}

	// Duplicate name should fail
	if err := registry.Register(reg1); err == nil {
		t.Fatal("duplicate registration should fail")
	}
}

func TestAdapterDiscovery(t *testing.T) {
	registry := &AdapterRegistry{}
	provider := &mockAdapterProvider{
		descriptors: []AdapterDescriptor{
			{Device: Device{Kind: DeviceKindTPU, ID: "tpu:0"}, Capabilities: 0, RuntimeVersion: "tpu-v2"},
			{Device: Device{Kind: DeviceKindTPU, ID: "tpu:1"}, Capabilities: 0, RuntimeVersion: "tpu-v2"},
		},
	}
	reg := AdapterRegistration{
		Name:         "test-tpu",
		BuildTag:     AdapterBuildTag("gotorch_tpu_test"),
		Kind:         AdapterKindTPU,
		Targets:      []platform.Target{platform.Target{OS: "linux", Arch: "amd64"}},
		Provider:     provider,
		Capabilities: 0,
	}
	if err := registry.Register(reg); err != nil {
		t.Fatalf("register: %v", err)
	}

	// Discovery with matching build tag
	opts := AdapterDiscoveryOptions{
		Runtime:                 platform.Target{OS: "linux", Arch: "amd64"},
		AllowedAdapterBuildTags: []AdapterBuildTag{AdapterBuildTag("gotorch_tpu_test")},
	}
	result, err := registry.Discover(context.Background(), opts)
	if err != nil {
		t.Fatalf("discover: %v", err)
	}
	if len(result.Adapters) != 1 {
		t.Fatalf("expected 1 adapter, got %d", len(result.Adapters))
	}
	if len(result.Adapters[0].Devices) != 2 {
		t.Fatalf("expected 2 devices, got %d", len(result.Adapters[0].Devices))
	}

	// Discovery without matching build tag should return empty
	opts2 := AdapterDiscoveryOptions{
		Runtime:                 platform.Target{OS: "linux", Arch: "amd64"},
		AllowedAdapterBuildTags: []AdapterBuildTag{AdapterBuildTag("gotorch_other")},
	}
	result2, err := registry.Discover(context.Background(), opts2)
	if err != nil {
		t.Fatalf("discover: %v", err)
	}
	if len(result2.Adapters) != 0 {
		t.Fatalf("expected empty result for non-matching build tag")
	}

	// Discovery with context cancellation
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = registry.Discover(ctx, opts)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestAdapterDiscoveryRuntimeMismatch(t *testing.T) {
	registry := &AdapterRegistry{}
	provider := &mockAdapterProvider{
		descriptors: []AdapterDescriptor{
			{Device: Device{Kind: DeviceKindTPU, ID: "tpu:0"}, Capabilities: 0},
		},
	}
	reg := AdapterRegistration{
		Name:         "test-tpu",
		BuildTag:     AdapterBuildTag("gotorch_tpu_test"),
		Kind:         AdapterKindTPU,
		Targets:      []platform.Target{platform.Target{OS: "linux", Arch: "arm64"}}, // only ARM64
		Provider:     provider,
		Capabilities: 0,
	}
	if err := registry.Register(reg); err != nil {
		t.Fatalf("register: %v", err)
	}

	// Discovery on AMD64 should skip ARM64-only adapter
	opts := AdapterDiscoveryOptions{
		Runtime:                 platform.Target{OS: "linux", Arch: "amd64"},
		AllowedAdapterBuildTags: []AdapterBuildTag{AdapterBuildTag("gotorch_tpu_test")},
	}
	result, err := registry.Discover(context.Background(), opts)
	if err != nil {
		t.Fatalf("discover: %v", err)
	}
	if len(result.Adapters) != 0 {
		t.Fatalf("expected empty result for runtime mismatch")
	}
}

type mockAdapterProvider struct {
	descriptors []AdapterDescriptor
	discoverErr error
}

func (m *mockAdapterProvider) Discover(ctx context.Context) ([]AdapterDescriptor, error) {
	if m.discoverErr != nil {
		return nil, m.discoverErr
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return m.descriptors, nil
}
