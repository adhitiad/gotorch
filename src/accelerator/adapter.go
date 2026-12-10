// Package accelerator defines explicit device, capability, placement, transfer,
// backend-registration, coverage and bounded-operation contracts for optional
// accelerators. It does not allocate storage, move tensor bytes, probe hardware,
// load vendor SDKs, or execute kernels.
package accelerator

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

// AdapterKind identifies the vendor-neutral adapter class for TPU/NPU.
// It extends the device kind with adapter-specific metadata.
type AdapterKind uint8

const (
	AdapterKindInvalid AdapterKind = iota
	AdapterKindTPU
	AdapterKindNPU
)

// Valid reports whether the kind is a supported explicit choice.
func (k AdapterKind) Valid() bool { return k >= AdapterKindTPU && k <= AdapterKindNPU }

func (k AdapterKind) String() string {
	switch k {
	case AdapterKindTPU:
		return "tpu"
	case AdapterKindNPU:
		return "npu"
	default:
		return "invalid"
	}
}

// adapterDeviceKind memetakan AdapterKind ke DeviceKind yang diharapkan
// dari descriptor provider (nilai numerik kedua enum berbeda).
func adapterDeviceKind(k AdapterKind) DeviceKind {
	switch k {
	case AdapterKindTPU:
		return DeviceKindTPU
	case AdapterKindNPU:
		return DeviceKindNPU
	default:
		return DeviceKindInvalid
	}
}

// AdapterBuildTagPrefix is required for TPU/NPU adapter opt-in build tags.
// A vendor package must be compiled with a tag of this form before it can be registered.
const AdapterBuildTagPrefix = "gotorch_"

// AdapterBuildTag names the compile-time opt-in that enables an adapter.
// It is metadata only: this package does not parse or evaluate build files.
type AdapterBuildTag string

// Valid reports whether the tag follows the adapter naming policy.
func (t AdapterBuildTag) Valid() bool {
	return validToken(string(t), maxBuildTagBytes) && len(t) > len(AdapterBuildTagPrefix) &&
		string(t[:len(AdapterBuildTagPrefix)]) == AdapterBuildTagPrefix
}

func (t AdapterBuildTag) String() string { return string(t) }

// Validate returns a contextual error for an invalid build tag.
func (t AdapterBuildTag) Validate() error {
	if !t.Valid() {
		return fmt.Errorf("%w: adapter build tag %q", errs.ErrInvalidArgument, string(t))
	}
	return nil
}

// Adapter capabilities extend base Capabilities with TPU/NPU specific features.
// Each constant owns one distinct bit; aliases are declared outside the iota
// block so later constants keep their own values.
const (
	// Base capabilities (shared with GPU)
	AdapterCapFP16 Capability = 1 << iota
	AdapterCapBF16
	AdapterCapInt8
	AdapterCapInt4
	AdapterCapTensorCore
	AdapterCapMatrixMultiply
	AdapterCapConvolution

	// TPU-specific capabilities
	AdapterCapSparseMatMul
	AdapterCapEmbeddingLookup
	AdapterCapDynamicShapes

	// NPU-specific capabilities
	AdapterCapQuantizedInt8
	AdapterCapQuantizedInt4
	AdapterCapNeuralNetwork
	AdapterCapVisionAcceleration
	AdapterCapAudioAcceleration
)

// AdapterCapBFloat16 is an alias for AdapterCapBF16.
const AdapterCapBFloat16 = AdapterCapBF16

const adapterCapabilityMask = AdapterCapFP16 | AdapterCapBF16 | AdapterCapInt8 |
	AdapterCapInt4 | AdapterCapTensorCore | AdapterCapMatrixMultiply | AdapterCapConvolution |
	AdapterCapSparseMatMul | AdapterCapEmbeddingLookup | AdapterCapDynamicShapes |
	AdapterCapQuantizedInt8 | AdapterCapQuantizedInt4 | AdapterCapNeuralNetwork |
	AdapterCapVisionAcceleration | AdapterCapAudioAcceleration

var adapterCapabilityNames = [...]struct {
	bit  Capability
	name string
}{
	{AdapterCapFP16, "fp16"},
	{AdapterCapBF16, "bf16"},
	{AdapterCapInt8, "int8"},
	{AdapterCapInt4, "int4"},
	{AdapterCapTensorCore, "tensor-core"},
	{AdapterCapMatrixMultiply, "matmul"},
	{AdapterCapConvolution, "conv"},
	{AdapterCapSparseMatMul, "sparse-matmul"},
	{AdapterCapEmbeddingLookup, "embedding-lookup"},
	{AdapterCapDynamicShapes, "dynamic-shapes"},
	{AdapterCapQuantizedInt8, "quant-int8"},
	{AdapterCapQuantizedInt4, "quant-int4"},
	{AdapterCapNeuralNetwork, "neural-network"},
	{AdapterCapVisionAcceleration, "vision-accel"},
	{AdapterCapAudioAcceleration, "audio-accel"},
}

// AdapterValid reports whether exactly one declared adapter capability is set.
func AdapterValid(c Capability) bool { return c != 0 && c&^adapterCapabilityMask == 0 }

// AdapterCapabilities is an immutable-by-value set of declared adapter capability bits.
// Zero is valid and means that the caller requires no additional adapter feature.
type AdapterCapabilities uint32

// Valid rejects undeclared capability bits.
func (c AdapterCapabilities) Valid() bool { return uint32(c)&^uint32(adapterCapabilityMask) == 0 }

// Has reports whether one declared adapter capability is present.
func (c AdapterCapabilities) Has(bit Capability) bool {
	return AdapterValid(bit) && c&AdapterCapabilities(bit) != 0
}

// Contains reports whether every required adapter capability is present.
func (c AdapterCapabilities) Contains(required AdapterCapabilities) bool {
	return required.Valid() && c&required == required
}

func (c AdapterCapabilities) String() string {
	if c == 0 {
		return "none"
	}
	names := make([]string, 0, len(adapterCapabilityNames))
	for _, item := range adapterCapabilityNames {
		if c.Has(item.bit) {
			names = append(names, item.name)
		}
	}
	return joinAdapterCapabilities(names)
}

func joinAdapterCapabilities(names []string) string {
	if len(names) == 0 {
		return "none"
	}
	out := names[0]
	for i := 1; i < len(names); i++ {
		out += "," + names[i]
	}
	return out
}

// NewAdapterCapabilities builds a validated adapter capability set.
func NewAdapterCapabilities(bits ...Capability) (AdapterCapabilities, error) {
	var set AdapterCapabilities
	for _, bit := range bits {
		if !AdapterValid(bit) {
			return 0, fmt.Errorf("%w: adapter capability %d", errs.ErrInvalidArgument, bit)
		}
		set |= AdapterCapabilities(bit)
	}
	return set, nil
}

// AdapterProvider is the interface that TPU/NPU vendor packages implement.
// It is called by the adapter registry during discovery and must not retain
// descriptors or caller state after Discover returns.
type AdapterProvider interface {
	Discover(context.Context) ([]AdapterDescriptor, error)
}

// AdapterRegistration declares one adapter provider and the exact conditions
// under which it may be discovered. It contains no vendor handle.
type AdapterRegistration struct {
	Name         string
	BuildTag     AdapterBuildTag
	Kind         AdapterKind
	Targets      []platform.Target
	Provider     AdapterProvider
	Capabilities AdapterCapabilities
	Coverage     *CoverageMatrix // operator/dtype coverage declared by this adapter; nil means none declared
}

// Validate checks the registration without calling the provider.
func (r AdapterRegistration) Validate() error {
	if !validToken(r.Name, maxBackendNameBytes) {
		return fmt.Errorf("%w: adapter name %q", errs.ErrInvalidArgument, r.Name)
	}
	if err := r.BuildTag.Validate(); err != nil {
		return fmt.Errorf("adapter %s: %w", r.Name, err)
	}
	if !r.Kind.Valid() {
		return fmt.Errorf("%w: adapter %s kind %d", errs.ErrInvalidArgument, r.Name, r.Kind)
	}
	if len(r.Targets) == 0 || len(r.Targets) > maxTargetsPerBackend {
		return fmt.Errorf("%w: adapter %s has %d targets", errs.ErrInvalidArgument, r.Name, len(r.Targets))
	}
	seen := make(map[platform.Target]struct{}, len(r.Targets))
	for _, target := range r.Targets {
		if !target.Supported() {
			return fmt.Errorf("%w: adapter %s target %v", errs.ErrInvalidArgument, r.Name, target)
		}
		if _, ok := seen[target]; ok {
			return fmt.Errorf("%w: adapter %s duplicate target %s", errs.ErrInvalidArgument, r.Name, target)
		}
		seen[target] = struct{}{}
	}
	if isNilValue(r.Provider) {
		return fmt.Errorf("%w: adapter %s provider is required", errs.ErrInvalidArgument, r.Name)
	}
	if !r.Capabilities.Valid() {
		return fmt.Errorf("%w: adapter %s capabilities %d", errs.ErrInvalidArgument, r.Name, r.Capabilities)
	}
	return nil
}

// AdapterDescriptor describes one TPU/NPU device discovered by a provider.
// It contains no vendor handle.
type AdapterDescriptor struct {
	Device         Device
	Capabilities   AdapterCapabilities
	RuntimeVersion string // vendor runtime version (e.g., "tpu-v2", "npu-driver-1.2")
	DriverVersion  string // driver/firmware version
	MaxBatchSize   int64  // maximum supported batch size, 0 = unlimited
	MaxMemoryBytes int64  // device memory in bytes, 0 = unknown
}

// Validate checks the descriptor.
func (d AdapterDescriptor) Validate() error {
	if err := d.Device.Validate(); err != nil {
		return fmt.Errorf("adapter descriptor device: %w", err)
	}
	if d.Device.Kind == DeviceKindCPU {
		return fmt.Errorf("%w: adapter descriptor device cannot be CPU", errs.ErrInvalidArgument)
	}
	if !d.Capabilities.Valid() {
		return fmt.Errorf("%w: adapter descriptor capabilities %d", errs.ErrInvalidArgument, d.Capabilities)
	}
	if d.MaxBatchSize < 0 {
		return fmt.Errorf("%w: adapter descriptor max batch size %d", errs.ErrInvalidArgument, d.MaxBatchSize)
	}
	if d.MaxMemoryBytes < 0 {
		return fmt.Errorf("%w: adapter descriptor max memory %d", errs.ErrInvalidArgument, d.MaxMemoryBytes)
	}
	return nil
}

// AdapterRegistry stores explicit adapter registrations. The zero value is
// ready to use. There is no process-global registry and no init side effect.
type AdapterRegistry struct {
	mu            sync.RWMutex
	registrations []AdapterRegistration
	names         map[string]struct{}
}

// Register adds an adapter registration. Duplicate names are rejected so
// discovery order and provenance stay deterministic.
func (r *AdapterRegistry) Register(registration AdapterRegistration) error {
	if r == nil {
		return errs.ErrInvalidArgument
	}
	if err := registration.Validate(); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.names == nil {
		r.names = make(map[string]struct{})
	}
	if _, ok := r.names[registration.Name]; ok {
		return fmt.Errorf("%w: duplicate adapter %s", errs.ErrInvalidState, registration.Name)
	}
	if len(r.registrations) >= maxBackends {
		return fmt.Errorf("%w: adapter limit %d reached", errs.ErrInvalidState, maxBackends)
	}
	registration.Targets = append([]platform.Target(nil), registration.Targets...)
	r.names[registration.Name] = struct{}{}
	r.registrations = append(r.registrations, registration)
	return nil
}

// Adapters returns registrations in registration order with copied target
// slices, so callers cannot mutate registry state.
func (r *AdapterRegistry) Adapters() []AdapterRegistration {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]AdapterRegistration, len(r.registrations))
	copy(out, r.registrations)
	for index := range out {
		out[index].Targets = append([]platform.Target(nil), r.registrations[index].Targets...)
	}
	return out
}

// AdapterDiscoveryOptions declares the runtime target and build tags the caller
// is allowing for one adapter discovery pass. Both are explicit; no device is selected.
type AdapterDiscoveryOptions struct {
	Runtime                 platform.Target
	AllowedAdapterBuildTags []AdapterBuildTag
}

// CurrentAdapterDiscoveryOptions binds discovery to the process runtime target and
// copies the supplied build-tag allowlist.
func CurrentAdapterDiscoveryOptions(allowed ...AdapterBuildTag) AdapterDiscoveryOptions {
	return AdapterDiscoveryOptions{
		Runtime:                 platform.Current(),
		AllowedAdapterBuildTags: append([]AdapterBuildTag(nil), allowed...),
	}
}

// Validate checks the runtime target and build-tag allowlist.
func (o AdapterDiscoveryOptions) Validate() error {
	if !o.Runtime.Supported() {
		return fmt.Errorf("%w: runtime target %v", errs.ErrInvalidArgument, o.Runtime)
	}
	if len(o.AllowedAdapterBuildTags) > maxAllowedBuildTags {
		return fmt.Errorf("%w: allowed adapter build tag limit %d exceeded", errs.ErrInvalidArgument, maxAllowedBuildTags)
	}
	seen := make(map[AdapterBuildTag]struct{}, len(o.AllowedAdapterBuildTags))
	for _, tag := range o.AllowedAdapterBuildTags {
		if err := tag.Validate(); err != nil {
			return err
		}
		if _, ok := seen[tag]; ok {
			return fmt.Errorf("%w: duplicate allowed adapter build tag %s", errs.ErrInvalidArgument, tag)
		}
		seen[tag] = struct{}{}
	}
	return nil
}

// AdapterBackendStatus reports one discovered adapter and the descriptors it returned.
type AdapterBackendStatus struct {
	Name         string
	BuildTag     AdapterBuildTag
	Kind         AdapterKind
	Capabilities AdapterCapabilities
	Devices      []AdapterDescriptor
}

// AdapterDiscoveryResult is a snapshot for one runtime target. An empty result is
// valid and means that no opted-in adapter was compatible.
type AdapterDiscoveryResult struct {
	Runtime  platform.Target
	Adapters []AdapterBackendStatus
}

// Discover resolves registered adapters for the exact runtime target and
// allowed build tags. Providers are called without the registry lock. Results
// are validated before they are returned; discovery never selects a device.
func (r *AdapterRegistry) Discover(ctx context.Context, options AdapterDiscoveryOptions) (AdapterDiscoveryResult, error) {
	if r == nil || isNilValue(ctx) {
		return AdapterDiscoveryResult{}, fmt.Errorf("%w: registry and context are required", errs.ErrInvalidArgument)
	}
	if err := options.Validate(); err != nil {
		return AdapterDiscoveryResult{}, err
	}
	if err := ctx.Err(); err != nil {
		return AdapterDiscoveryResult{}, err
	}

	r.mu.RLock()
	snapshot := append([]AdapterRegistration(nil), r.registrations...)
	r.mu.RUnlock()

	allowed := make(map[AdapterBuildTag]struct{}, len(options.AllowedAdapterBuildTags))
	for _, tag := range options.AllowedAdapterBuildTags {
		allowed[tag] = struct{}{}
	}
	result := AdapterDiscoveryResult{Runtime: options.Runtime, Adapters: make([]AdapterBackendStatus, 0, len(snapshot))}
	seenDevices := make(map[Device]struct{})
	deviceCount := 0
	for _, registration := range snapshot {
		if _, ok := allowed[registration.BuildTag]; !ok {
			continue
		}
		if !supportsRuntime(registration.Targets, options.Runtime) {
			continue
		}
		if err := ctx.Err(); err != nil {
			return AdapterDiscoveryResult{}, err
		}
		descriptors, err := registration.Provider.Discover(ctx)
		if err != nil {
			return AdapterDiscoveryResult{}, fmt.Errorf("discover adapter %s: %w", registration.Name, err)
		}
		if len(descriptors) > maxDevicesPerBackend {
			return AdapterDiscoveryResult{}, fmt.Errorf("%w: adapter %s returned %d devices",
				errs.ErrInvalidState, registration.Name, len(descriptors))
		}
		status := AdapterBackendStatus{
			Name:         registration.Name,
			BuildTag:     registration.BuildTag,
			Kind:         registration.Kind,
			Capabilities: registration.Capabilities,
			Devices:      make([]AdapterDescriptor, 0, len(descriptors)),
		}
		for _, descriptor := range descriptors {
			if err := descriptor.Validate(); err != nil {
				return AdapterDiscoveryResult{}, fmt.Errorf("adapter %s descriptor: %w", registration.Name, err)
			}
			if descriptor.Device.Kind != adapterDeviceKind(registration.Kind) {
				return AdapterDiscoveryResult{}, fmt.Errorf("%w: adapter %s returned device %s",
					errs.ErrInvalidState, registration.Name, descriptor.Device)
			}
			if _, ok := seenDevices[descriptor.Device]; ok {
				return AdapterDiscoveryResult{}, fmt.Errorf("%w: duplicate device %s", errs.ErrInvalidState, descriptor.Device)
			}
			if deviceCount >= maxDevicesPerResponse {
				return AdapterDiscoveryResult{}, fmt.Errorf("%w: discovery device limit %d reached",
					errs.ErrInvalidState, maxDevicesPerResponse)
			}
			seenDevices[descriptor.Device] = struct{}{}
			deviceCount++
			status.Devices = append(status.Devices, descriptor)
		}
		result.Adapters = append(result.Adapters, status)
	}
	return result, nil
}
