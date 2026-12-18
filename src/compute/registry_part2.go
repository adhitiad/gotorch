package compute

import (
	"errors"
	"fmt"
	"reflect"

	"github.com/adhitiad/gotorch/src/errs"
)

// Close prevents new dispatch, drains registry-mediated in-flight
// executions, then closes registered backends in reverse order WITHOUT
// holding the registry lock (backend Close callbacks may safely call back
// into the registry; they receive the closed state). Backends without a
// Close() error method require no additional lifecycle action. It waits
// for each backend's own Close implementation to drain its in-flight
// work. Repeated calls return the first close result without closing
// backends again. Backends must not call Close recursively.
func (r *Registry) Close() error {
	if r == nil {
		return errs.ErrInvalidArgument
	}
	r.closeMu.Lock()
	defer r.closeMu.Unlock()
	r.mu.Lock()
	if r.closed {
		err := r.closeErr
		r.mu.Unlock()
		return err
	}
	r.closed = true
	entries := r.entries
	r.entries = nil
	r.snapshot = nil
	r.names = nil
	r.ensureInflightCondLocked()
	for r.inflight > 0 {
		r.inflightCond.Wait()
	}
	r.mu.Unlock()
	var closeErrors []error
	for i := len(entries) - 1; i >= 0; i-- {
		backend := entries[i].backend
		closer, ok := backend.(interface{ Close() error })
		if !ok {
			continue
		}
		name := backend.Name()
		if err := closer.Close(); err != nil {
			closeErrors = append(closeErrors, fmt.Errorf("close backend %q: %w", name, err))
		}
	}
	r.mu.Lock()
	r.closeErr = errors.Join(closeErrors...)
	closeErr := r.closeErr
	r.mu.Unlock()
	return closeErr
}

// Backends returns registered backend names in selection (precedence) order.
// It returns nil once the registry is closed because Close releases the
// backend references.
func (r *Registry) Backends() []string {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return nil
	}
	names := make([]string, len(r.entries))
	for i, entry := range r.entries {
		names[i] = entry.backend.Name()
	}
	return names
}

func nilInterface(value any) bool {
	if value == nil {
		return true
	}
	v := reflect.ValueOf(value)
	switch v.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return v.IsNil()
	default:
		return false
	}
}
