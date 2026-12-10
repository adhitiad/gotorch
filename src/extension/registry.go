package extension

import (
	"fmt"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

type entry struct {
	extension  Extension
	descriptor Descriptor
}

// Registry menyimpan ekstensi terdaftar dan hasil validasi deskriptornya.
// Registry tidak memanggil handler ekstensi.
type Registry struct {
	mu      sync.RWMutex
	entries map[string]entry
}

// NewRegistry membuat registry kosong.
func NewRegistry() *Registry {
	return &Registry{entries: make(map[string]entry)}
}

// Register memvalidasi dan menyimpan salinan descriptor ekstensi. Nama
// duplikat dan jumlah ekstensi melebihi batas ditolak.
func (r *Registry) Register(ext Extension) error {
	return r.RegisterWithPolicy(ext, LoadPolicy{})
}

// RegisterWithPolicy memvalidasi descriptor, menerapkan policy permission/license,
// lalu menyimpan ekstensi. Policy kosong menolak permission berbahaya yang
// dideklarasikan.
func (r *Registry) RegisterWithPolicy(ext Extension, policy LoadPolicy) error {
	if r == nil {
		return fmt.Errorf("%w: nil extension registry", errs.ErrInvalidArgument)
	}
	if ext == nil {
		return fmt.Errorf("%w: nil extension", errs.ErrInvalidArgument)
	}
	descriptor, err := safeDescriptor(ext)
	if err != nil {
		return err
	}
	if err := descriptor.Validate(); err != nil {
		return err
	}
	if err := policy.Check(descriptor); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.entries[descriptor.Name]; exists {
		return fmt.Errorf("%w: duplicate extension %q", errs.ErrInvalidArgument, descriptor.Name)
	}
	if len(r.entries) >= MaxExtensions {
		return fmt.Errorf("%w: extension limit %d exceeded", errs.ErrInvalidArgument, MaxExtensions)
	}
	r.entries[descriptor.Name] = entry{extension: ext, descriptor: descriptor}
	return nil
}

// Lookup mengembalikan ekstensi berdasarkan nama yang valid.
func (r *Registry) Lookup(name string) (Extension, bool) {
	if r == nil {
		return nil, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	found, ok := r.entries[name]
	if !ok {
		return nil, false
	}
	return found.extension, true
}

// Resolve mengembalikan ekstensi hanya bila kapabilitas diminta dideklarasikan.
// Konsumen wajib memanggil ini dengan kapabilitas yang mereka konsumsi.
func (r *Registry) Resolve(name string, capability Capability) (Extension, error) {
	if err := capability.Validate(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, fmt.Errorf("%w: nil extension registry", errs.ErrInvalidArgument)
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	found, ok := r.entries[name]
	if !ok {
		return nil, fmt.Errorf("%w: unknown extension %q", errs.ErrUnsupportedOperation, name)
	}
	for _, declared := range found.descriptor.Capabilities {
		if declared == capability {
			return found.extension, nil
		}
	}
	return nil, fmt.Errorf("%w: extension %q does not declare %q", ErrCapabilityNotDeclared, name, capability)
}

// Descriptors mengembalikan salinan descriptor dalam urutan nama terurut.
func (r *Registry) Descriptors() []Descriptor {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.entries))
	for name := range r.entries {
		names = append(names, name)
	}
	sort.Strings(names)
	result := make([]Descriptor, 0, len(names))
	for _, name := range names {
		result = append(result, r.entries[name].descriptor.Clone())
	}
	return result
}

// HasCapability melaporkan apakah ada ekstensi terdaftar untuk kapabilitas itu.
func (r *Registry) HasCapability(capability Capability) bool {
	if err := capability.Validate(); err != nil {
		return false
	}
	if r == nil {
		return false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	for _, found := range r.entries {
		for _, declared := range found.descriptor.Capabilities {
			if declared == capability {
				return true
			}
		}
	}
	return false
}
