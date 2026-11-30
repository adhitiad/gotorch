package accelerator_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

type transferFunc func(context.Context, accelerator.TransferRequest) (accelerator.Receipt, error)

func (f transferFunc) Transfer(ctx context.Context, request accelerator.TransferRequest) (accelerator.Receipt, error) {
	return f(ctx, request)
}

type contractProvider struct {
	calls   int
	devices []accelerator.Descriptor
}

func (p *contractProvider) Discover(context.Context) ([]accelerator.Descriptor, error) {
	p.calls++
	return append([]accelerator.Descriptor(nil), p.devices...), nil
}

func contractHostToDeviceRequest(fallback accelerator.Fallback) accelerator.TransferRequest {
	host := accelerator.BufferDescriptor{
		Placement: accelerator.Placement{
			Device: accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
			Kind:   accelerator.PlacementHost,
		},
		Ownership: accelerator.OwnershipCaller,
		Bytes:     4096,
	}
	device := accelerator.BufferDescriptor{
		Placement: accelerator.Placement{
			Device: accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"},
			Kind:   accelerator.PlacementDevice,
		},
		Ownership: accelerator.OwnershipAdapter,
		Bytes:     4096,
	}
	return accelerator.TransferRequest{
		Kind:        accelerator.HostToDevice,
		Source:      host,
		Destination: device,
		Fallback:    fallback,
	}
}

// TestContractNoAcceleratorPresent runs the full discovery-to-selection path
// with no provider, no allowed build tag, and no hardware probe.
func TestContractNoAcceleratorPresent(t *testing.T) {
	ctx := context.Background()
	var registry accelerator.BackendRegistry
	result, err := registry.Discover(ctx, accelerator.CurrentDiscoveryOptions())
	if err != nil {
		t.Fatal(err)
	}
	if result.Runtime != platform.Current() {
		t.Fatalf("runtime = %s, want %s", result.Runtime, platform.Current())
	}
	if len(result.Backends) != 0 {
		t.Fatalf("discovered %d backends with no opt-in provider", len(result.Backends))
	}

	selector := accelerator.NewSelector()
	for _, backend := range result.Backends {
		for _, descriptor := range backend.Devices {
			if err := selector.Register(descriptor); err != nil {
				t.Fatal(err)
			}
		}
	}
	for _, device := range []accelerator.Device{
		{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"},
		{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
	} {
		_, err := selector.Select(accelerator.Request{Device: device})
		wantError(t, err, errs.ErrUnsupportedBackend)
	}
	if got := selector.Devices(); len(got) != 0 {
		t.Fatalf("selector gained devices %v without registration", got)
	}
}

// TestContractPureGoFallback verifies that an unavailable device produces a
// classified error and that the declared fallback keeps caller-owned host bytes.
func TestContractPureGoFallback(t *testing.T) {
	ctx := context.Background()
	request := contractHostToDeviceRequest(accelerator.FallbackPureGo)
	receipt, err := accelerator.PureGoFallbackReceipt(request)
	if err != nil {
		t.Fatal(err)
	}
	if !receipt.FallbackUsed {
		t.Fatal("fallback receipt did not report FallbackUsed")
	}
	if receipt.Effective != request.Source {
		t.Fatalf("effective buffer %+v, want unchanged source %+v", receipt.Effective, request.Source)
	}
	if receipt.Effective.Placement.Kind != accelerator.PlacementHost ||
		receipt.Effective.Ownership != accelerator.OwnershipCaller {
		t.Fatal("fallback did not retain caller-owned host bytes")
	}

	calls := 0
	unavailable := transferFunc(func(context.Context, accelerator.TransferRequest) (accelerator.Receipt, error) {
		calls++
		return accelerator.Receipt{}, accelerator.NewOperationError(
			accelerator.ErrorClassUnsupportedBackend, "stub",
			accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"},
			"transfer", errs.ErrUnsupportedBackend)
	})
	_, err = accelerator.ExecuteTransfer(ctx, unavailable, request)
	wantError(t, err, errs.ErrUnsupportedBackend)
	if got := accelerator.Classify(err); got != accelerator.ErrorClassUnsupportedBackend {
		t.Fatalf("Classify = %s, want %s", got, accelerator.ErrorClassUnsupportedBackend)
	}
	if calls != 1 {
		t.Fatalf("adapter called %d times, want 1", calls)
	}

	fallbackAdapter := transferFunc(func(context.Context, accelerator.TransferRequest) (accelerator.Receipt, error) {
		return receipt, nil
	})
	got, err := accelerator.ExecuteTransfer(ctx, fallbackAdapter, request)
	if err != nil {
		t.Fatal(err)
	}
	if got != receipt {
		t.Fatalf("receipt = %+v, want %+v", got, receipt)
	}
}

// TestContractFallbackBoundaryCases checks that fallback cannot be inferred,
// forged, or applied outside host-to-device.
func TestContractFallbackBoundaryCases(t *testing.T) {
	request := contractHostToDeviceRequest(accelerator.FallbackPureGo)
	reverse := request
	reverse.Kind = accelerator.DeviceToHost
	reverse.Source, reverse.Destination = reverse.Destination, reverse.Source
	if err := reverse.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("reverse fallback error = %v, want ErrInvalidArgument", err)
	}

	noFallback := contractHostToDeviceRequest(accelerator.FallbackNone)
	if _, err := accelerator.PureGoFallbackReceipt(noFallback); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("implicit fallback error = %v, want ErrUnsupportedOperation", err)
	}
	receipt, err := accelerator.PureGoFallbackReceipt(request)
	if err != nil {
		t.Fatal(err)
	}
	if err := receipt.ValidateFor(noFallback); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("forged fallback error = %v, want ErrUnsupportedOperation", err)
	}

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	called := false
	adapter := transferFunc(func(context.Context, accelerator.TransferRequest) (accelerator.Receipt, error) {
		called = true
		return receipt, nil
	})
	if _, err := accelerator.ExecuteTransfer(canceled, adapter, request); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled transfer error = %v, want context.Canceled", err)
	}
	if called {
		t.Fatal("adapter ran after cancellation")
	}
}

// TestContractMetadataOnlyOperationWithoutDevice proves the operation gate and
// budget work without reserving device memory or creating a buffer.
func TestContractMetadataOnlyOperationWithoutDevice(t *testing.T) {
	policy := accelerator.OperationPolicy{
		Limits:  accelerator.ResourceLimits{MaxBytes: 1 << 20, MaxBuffers: 1, MaxOperations: 1},
		Timeout: time.Second,
	}
	bounded, cancel, err := accelerator.BeginOperation(context.Background(), policy)
	if err != nil {
		t.Fatal(err)
	}
	defer cancel()
	deadline, ok := bounded.Deadline()
	if !ok {
		t.Fatal("bounded context has no deadline")
	}
	if remaining := time.Until(deadline); remaining <= 0 || remaining > 15*time.Minute {
		t.Fatalf("deadline remaining = %s, want (0, 15m]", remaining)
	}

	budget, err := accelerator.NewBudget(policy.Limits)
	if err != nil {
		t.Fatal(err)
	}
	if err := budget.Reserve(accelerator.ResourceRequest{}); err != nil {
		t.Fatal(err)
	}
	if usage := budget.Usage(); usage != (accelerator.ResourceUsage{}) {
		t.Fatalf("metadata-only operation reserved %+v", usage)
	}
}

// TestContractOptInDiscoveryAndSelection runs discovery and selection together
// with a stub provider. It proves that a build tag is a mandatory opt-in and
// that selection stays explicit without probing hardware.
func TestContractOptInDiscoveryAndSelection(t *testing.T) {
	ctx := context.Background()
	runtime := platform.Current()
	device := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	provider := &contractProvider{
		devices: []accelerator.Descriptor{{Device: device}},
	}
	tag := accelerator.BuildTag("gotorch_contract")
	var registry accelerator.BackendRegistry
	if err := registry.Register(accelerator.BackendRegistration{
		Name:     "contract",
		BuildTag: tag,
		Kind:     accelerator.DeviceKindGPU,
		Targets:  []platform.Target{runtime},
		Provider: provider,
	}); err != nil {
		t.Fatal(err)
	}

	blocked, err := registry.Discover(ctx, accelerator.CurrentDiscoveryOptions())
	if err != nil {
		t.Fatal(err)
	}
	if len(blocked.Backends) != 0 || provider.calls != 0 {
		t.Fatalf("discovered %d backends and called provider %d times without opt-in",
			len(blocked.Backends), provider.calls)
	}

	allowed, err := registry.Discover(ctx, accelerator.CurrentDiscoveryOptions(tag))
	if err != nil {
		t.Fatal(err)
	}
	if len(allowed.Backends) != 1 || allowed.Backends[0].BuildTag != tag {
		t.Fatalf("discovered backends = %+v, want one %s backend", allowed.Backends, tag)
	}
	if len(allowed.Backends[0].Devices) != 1 ||
		!allowed.Backends[0].Devices[0].Device.Equal(device) {
		t.Fatalf("discovered devices = %+v, want %s", allowed.Backends[0].Devices, device)
	}
	if provider.calls != 1 {
		t.Fatalf("provider called %d times, want 1", provider.calls)
	}

	selector := accelerator.NewSelector()
	for _, backend := range allowed.Backends {
		for _, descriptor := range backend.Devices {
			if err := selector.Register(descriptor); err != nil {
				t.Fatal(err)
			}
		}
	}
	got, err := selector.Select(accelerator.Request{Device: device})
	if err != nil {
		t.Fatal(err)
	}
	if !got.Device.Equal(device) {
		t.Fatalf("selected device = %s, want %s", got.Device, device)
	}

	required, err := accelerator.NewCapabilities(accelerator.CapabilityTensorCore)
	if err != nil {
		t.Fatal(err)
	}
	_, err = selector.Select(accelerator.Request{Device: device, Required: required})
	wantError(t, err, errs.ErrUnsupportedOperation)
	_, err = selector.Select(accelerator.Request{
		Device: accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
	})
	wantError(t, err, errs.ErrUnsupportedBackend)
}

// TestContractFirstParityVerifiedEntry publishes the P14-007 contract fixture.
// It exercises the matrix and tolerance contract without an accelerator or
// kernel claim.
func TestContractFirstParityVerifiedEntry(t *testing.T) {
	const operator = accelerator.Operator("contract-parity")
	entry := accelerator.CoverageEntry{
		Operator:  operator,
		DType:     dtype.Float64,
		Status:    accelerator.CoverageParityVerified,
		Tolerance: accelerator.Tolerance{},
	}
	if err := entry.Validate(); err != nil {
		t.Fatal(err)
	}
	matrix := accelerator.NewCoverageMatrix()
	if err := matrix.Declare(entry); err != nil {
		t.Fatal(err)
	}
	got, ok := matrix.Lookup(operator, dtype.Float64)
	if !ok {
		t.Fatal("contract parity entry was not found")
	}
	if got.Status != accelerator.CoverageParityVerified || !got.Tolerance.Exact() {
		t.Fatalf("entry = %+v, want parity-verified with exact tolerance", got)
	}

	reference := 0.25
	if !got.Tolerance.Accepts(reference, reference) {
		t.Fatal("exact tolerance rejected identical values")
	}
	if got.Tolerance.Accepts(reference+1, reference) {
		t.Fatal("exact tolerance accepted a mismatch")
	}
}
