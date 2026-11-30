package accelerator

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

// BuildTagPrefix is required for accelerator opt-in build tags in this package.
// A vendor package must be compiled with a tag of this form before it can be
// registered; discovery never loads or imports a vendor package.
const BuildTagPrefix = "gotorch_"

const (
	maxBackendNameBytes   = 64
	maxBuildTagBytes      = 64
	maxBackends           = 64
	maxTargetsPerBackend  = 16
	maxAllowedBuildTags   = 64
	maxDevicesPerBackend  = 256
	maxDevicesPerResponse = 512
)

// BuildTag names the compile-time opt-in that enables an external backend.
// It is metadata only: this package does not parse or evaluate build files.
type BuildTag string

// Valid reports whether the tag follows the accelerator naming policy.
func (t BuildTag) Valid() bool {
	return validToken(string(t), maxBuildTagBytes) && len(t) > len(BuildTagPrefix) &&
		string(t[:len(BuildTagPrefix)]) == BuildTagPrefix
}

func (t BuildTag) String() string { return string(t) }

// Validate returns a contextual error for an invalid build tag.
func (t BuildTag) Validate() error {
	if !t.Valid() {
		return fmt.Errorf("%w: build tag %q", errs.ErrInvalidArgument, string(t))
	}
	return nil
}

// Provider returns device descriptors for one registered backend. It is
// implemented by opt-in packages outside the core module and must not retain
// descriptors or caller state after Discover returns.
type Provider interface {
	Discover(context.Context) ([]Descriptor, error)
}

// BackendRegistration declares one provider and the exact conditions under
// which it may be discovered. It contains no vendor handle.
type BackendRegistration struct {
	Name     string
	BuildTag BuildTag
	Kind     DeviceKind
	Targets  []platform.Target
	Provider Provider
}

// Validate checks the registration without calling the provider.
func (r BackendRegistration) Validate() error {
	if !validToken(r.Name, maxBackendNameBytes) {
		return fmt.Errorf("%w: backend name %q", errs.ErrInvalidArgument, r.Name)
	}
	if err := r.BuildTag.Validate(); err != nil {
		return fmt.Errorf("backend %s: %w", r.Name, err)
	}
	if !r.Kind.Valid() || r.Kind == DeviceKindCPU {
		return fmt.Errorf("%w: backend %s device kind %d", errs.ErrInvalidArgument, r.Name, r.Kind)
	}
	if len(r.Targets) == 0 || len(r.Targets) > maxTargetsPerBackend {
		return fmt.Errorf("%w: backend %s has %d targets", errs.ErrInvalidArgument, r.Name, len(r.Targets))
	}
	seen := make(map[platform.Target]struct{}, len(r.Targets))
	for _, target := range r.Targets {
		if !target.Supported() {
			return fmt.Errorf("%w: backend %s target %v", errs.ErrInvalidArgument, r.Name, target)
		}
		if _, ok := seen[target]; ok {
			return fmt.Errorf("%w: backend %s duplicate target %s", errs.ErrInvalidArgument, r.Name, target)
		}
		seen[target] = struct{}{}
	}
	if isNilValue(r.Provider) {
		return fmt.Errorf("%w: backend %s provider is required", errs.ErrInvalidArgument, r.Name)
	}
	return nil
}

// BackendRegistry stores explicit backend registrations. The zero value is
// ready to use. There is no process-global registry and no init side effect.
type BackendRegistry struct {
	mu            sync.RWMutex
	registrations []BackendRegistration
	names         map[string]struct{}
}

// Register adds a backend registration. Duplicate names are rejected so
// discovery order and provenance stay deterministic.
func (r *BackendRegistry) Register(registration BackendRegistration) error {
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
		return fmt.Errorf("%w: duplicate backend %s", errs.ErrInvalidState, registration.Name)
	}
	if len(r.registrations) >= maxBackends {
		return fmt.Errorf("%w: backend limit %d reached", errs.ErrInvalidState, maxBackends)
	}
	registration.Targets = append([]platform.Target(nil), registration.Targets...)
	r.names[registration.Name] = struct{}{}
	r.registrations = append(r.registrations, registration)
	return nil
}

// Backends returns registrations in registration order with copied target
// slices, so callers cannot mutate registry state.
func (r *BackendRegistry) Backends() []BackendRegistration {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]BackendRegistration, len(r.registrations))
	copy(out, r.registrations)
	for index := range out {
		out[index].Targets = append([]platform.Target(nil), r.registrations[index].Targets...)
	}
	return out
}

// DiscoveryOptions declares the runtime target and build tags the caller is
// allowing for one discovery pass. Both are explicit; no device is selected.
type DiscoveryOptions struct {
	Runtime          platform.Target
	AllowedBuildTags []BuildTag
}

// CurrentDiscoveryOptions binds discovery to the process runtime target and
// copies the supplied build-tag allowlist.
func CurrentDiscoveryOptions(allowed ...BuildTag) DiscoveryOptions {
	return DiscoveryOptions{
		Runtime:          platform.Current(),
		AllowedBuildTags: append([]BuildTag(nil), allowed...),
	}
}

// Validate checks the runtime target and build-tag allowlist.
func (o DiscoveryOptions) Validate() error {
	if !o.Runtime.Supported() {
		return fmt.Errorf("%w: runtime target %v", errs.ErrInvalidArgument, o.Runtime)
	}
	if len(o.AllowedBuildTags) > maxAllowedBuildTags {
		return fmt.Errorf("%w: allowed build tag limit %d exceeded", errs.ErrInvalidArgument, maxAllowedBuildTags)
	}
	seen := make(map[BuildTag]struct{}, len(o.AllowedBuildTags))
	for _, tag := range o.AllowedBuildTags {
		if err := tag.Validate(); err != nil {
			return err
		}
		if _, ok := seen[tag]; ok {
			return fmt.Errorf("%w: duplicate allowed build tag %s", errs.ErrInvalidArgument, tag)
		}
		seen[tag] = struct{}{}
	}
	return nil
}

// BackendStatus reports one discovered backend and the descriptors it
// returned. It contains no vendor handle.
type BackendStatus struct {
	Name     string
	BuildTag BuildTag
	Kind     DeviceKind
	Devices  []Descriptor
}

// DiscoveryResult is a snapshot for one runtime target. An empty result is
// valid and means that no opted-in backend was compatible.
type DiscoveryResult struct {
	Runtime  platform.Target
	Backends []BackendStatus
}

// Discover resolves registered backends for the exact runtime target and
// allowed build tags. Providers are called without the registry lock. Results
// are validated before they are returned; discovery never selects a device.
func (r *BackendRegistry) Discover(ctx context.Context, options DiscoveryOptions) (DiscoveryResult, error) {
	if r == nil || isNilValue(ctx) {
		return DiscoveryResult{}, fmt.Errorf("%w: registry and context are required", errs.ErrInvalidArgument)
	}
	if err := options.Validate(); err != nil {
		return DiscoveryResult{}, err
	}
	if err := ctx.Err(); err != nil {
		return DiscoveryResult{}, err
	}

	r.mu.RLock()
	snapshot := append([]BackendRegistration(nil), r.registrations...)
	r.mu.RUnlock()

	allowed := make(map[BuildTag]struct{}, len(options.AllowedBuildTags))
	for _, tag := range options.AllowedBuildTags {
		allowed[tag] = struct{}{}
	}
	result := DiscoveryResult{Runtime: options.Runtime, Backends: make([]BackendStatus, 0, len(snapshot))}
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
			return DiscoveryResult{}, err
		}
		descriptors, err := registration.Provider.Discover(ctx)
		if err != nil {
			return DiscoveryResult{}, fmt.Errorf("discover backend %s: %w", registration.Name, err)
		}
		if len(descriptors) > maxDevicesPerBackend {
			return DiscoveryResult{}, fmt.Errorf("%w: backend %s returned %d devices",
				errs.ErrInvalidState, registration.Name, len(descriptors))
		}
		status := BackendStatus{
			Name:     registration.Name,
			BuildTag: registration.BuildTag,
			Kind:     registration.Kind,
			Devices:  make([]Descriptor, 0, len(descriptors)),
		}
		for _, descriptor := range descriptors {
			if err := descriptor.Validate(); err != nil {
				return DiscoveryResult{}, fmt.Errorf("backend %s descriptor: %w", registration.Name, err)
			}
			if descriptor.Device.Kind != registration.Kind {
				return DiscoveryResult{}, fmt.Errorf("%w: backend %s returned device %s",
					errs.ErrInvalidState, registration.Name, descriptor.Device)
			}
			if _, ok := seenDevices[descriptor.Device]; ok {
				return DiscoveryResult{}, fmt.Errorf("%w: duplicate device %s", errs.ErrInvalidState, descriptor.Device)
			}
			if deviceCount >= maxDevicesPerResponse {
				return DiscoveryResult{}, fmt.Errorf("%w: discovery device limit %d reached",
					errs.ErrInvalidState, maxDevicesPerResponse)
			}
			seenDevices[descriptor.Device] = struct{}{}
			deviceCount++
			status.Devices = append(status.Devices, descriptor)
		}
		result.Backends = append(result.Backends, status)
	}
	return result, nil
}

func supportsRuntime(targets []platform.Target, runtime platform.Target) bool {
	for _, target := range targets {
		if target == runtime {
			return true
		}
	}
	return false
}

func validToken(value string, maxBytes int) bool {
	if value == "" || len(value) > maxBytes {
		return false
	}
	for _, r := range value {
		switch {
		case r >= 'a' && r <= 'z':
		case r >= 'A' && r <= 'Z':
		case r >= '0' && r <= '9':
		case r == '_' || r == '-' || r == '.':
		default:
			return false
		}
	}
	return true
}
