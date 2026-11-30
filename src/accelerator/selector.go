package accelerator

import (
	"fmt"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Request selects one explicitly named device and the capabilities it must
// provide. An empty device is invalid; there is no automatic selection.
type Request struct {
	Device   Device
	Required Capabilities
}

// Validate checks the explicit device and the capability mask.
func (r Request) Validate() error {
	if err := r.Device.Validate(); err != nil {
		return fmt.Errorf("request device: %w", err)
	}
	if !r.Required.Valid() {
		return fmt.Errorf("%w: capability mask %d", errs.ErrInvalidArgument, r.Required)
	}
	return nil
}

// Descriptor advertises the capabilities of one explicitly identified device.
// It contains no vendor handle and performs no I/O.
type Descriptor struct {
	Device       Device
	Capabilities Capabilities
}

// Validate checks the descriptor before registration.
func (d Descriptor) Validate() error {
	if err := d.Device.Validate(); err != nil {
		return fmt.Errorf("descriptor device: %w", err)
	}
	if !d.Capabilities.Valid() {
		return fmt.Errorf("%w: capability mask %d", errs.ErrInvalidArgument, d.Capabilities)
	}
	return nil
}

// Selector resolves explicit device requests against registered descriptors.
// The zero value is ready to use. Each instance is independent; no global
// device state is introduced.
type Selector struct {
	mu          sync.RWMutex
	descriptors []Descriptor
}

// NewSelector returns an empty selector.
func NewSelector() *Selector { return &Selector{} }

// Register adds a device descriptor. Duplicate device identities are rejected
// so selection stays deterministic.
func (s *Selector) Register(descriptor Descriptor) error {
	if s == nil {
		return errs.ErrInvalidArgument
	}
	if err := descriptor.Validate(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, existing := range s.descriptors {
		if existing.Device.Equal(descriptor.Device) {
			return fmt.Errorf("%w: duplicate device %s", errs.ErrInvalidState, descriptor.Device)
		}
	}
	s.descriptors = append(s.descriptors, descriptor)
	return nil
}

// Select resolves the exact requested device. It never falls back to CPU or
// to another registered device; callers must request a fallback explicitly.
func (s *Selector) Select(request Request) (Descriptor, error) {
	if s == nil {
		return Descriptor{}, errs.ErrInvalidArgument
	}
	if err := request.Validate(); err != nil {
		return Descriptor{}, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, descriptor := range s.descriptors {
		if !descriptor.Device.Equal(request.Device) {
			continue
		}
		if !descriptor.Capabilities.Contains(request.Required) {
			return Descriptor{}, fmt.Errorf("%w: device %s lacks %s",
				errs.ErrUnsupportedOperation, request.Device, request.Required)
		}
		return descriptor, nil
	}
	return Descriptor{}, fmt.Errorf("%w: device %s is not registered",
		errs.ErrUnsupportedBackend, request.Device)
}

// Devices returns registered devices in a deterministic kind/ID order.
func (s *Selector) Devices() []Device {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	devices := make([]Device, len(s.descriptors))
	for index, descriptor := range s.descriptors {
		devices[index] = descriptor.Device
	}
	sort.Slice(devices, func(i, j int) bool {
		if devices[i].Kind != devices[j].Kind {
			return devices[i].Kind < devices[j].Kind
		}
		return devices[i].ID < devices[j].ID
	})
	return devices
}

// Capabilities returns a snapshot of one device's capabilities.
func (s *Selector) Capabilities(device Device) (Capabilities, bool) {
	if s == nil {
		return 0, false
	}
	if err := device.Validate(); err != nil {
		return 0, false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, descriptor := range s.descriptors {
		if descriptor.Device.Equal(device) {
			return descriptor.Capabilities, true
		}
	}
	return 0, false
}
