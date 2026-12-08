package extension

import (
	"context"
	"errors"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// Init menjalankan hook Init operator berurutan berdasarkan registrasi. Bila
// satu hook gagal, hook yang sudah berhasil ditutup terbalik dan state kembali
// ke configuring. Init bersifat idempoten setelah berhasil.
func (r *OperatorRegistry) Init(ctx context.Context) error {
	if r == nil {
		return fmt.Errorf("%w: nil operator registry", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return fmt.Errorf("%w: nil lifecycle context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	r.mu.Lock()
	switch r.state {
	case stateStarted:
		r.mu.Unlock()
		return nil
	case stateConfiguring:
	case stateStarting, stateClosing, stateClosed:
		r.mu.Unlock()
		return fmt.Errorf("%w: operator registry cannot initialize from state %d", errs.ErrInvalidState, r.state)
	}
	r.state = stateStarting
	entries := r.orderedOperatorsLocked()
	r.mu.Unlock()

	initialized := make([]registeredOperator, 0, len(entries))
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return r.failInit(initialized, err)
		}
		hook, ok := entry.operator.(OperatorLifecycle)
		if !ok {
			continue
		}
		if err := callLifecycleHook(ctx, entry.descriptor.Name, "init", hook.Init); err != nil {
			return r.failInit(initialized, err)
		}
		initialized = append(initialized, entry)
	}
	names := make([]string, len(initialized))
	for i, entry := range initialized {
		names[i] = entry.descriptor.Name
	}
	r.mu.Lock()
	r.initialized = names
	r.state = stateStarted
	r.mu.Unlock()
	return nil
}

func (r *OperatorRegistry) failInit(initialized []registeredOperator, cause error) error {
	rollback := closeLifecycleOperators(context.Background(), initialized)
	r.mu.Lock()
	r.state = stateConfiguring
	r.mu.Unlock()
	return errors.Join(cause, rollback)
}

// Close menutup hook lifecycle terbalik dan compute registry privat. Close
// idempoten dan mengembalikan hasil penutupan pertama.
func (r *OperatorRegistry) Close(ctx context.Context) error {
	if r == nil {
		return fmt.Errorf("%w: nil operator registry", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return fmt.Errorf("%w: nil lifecycle context", errs.ErrInvalidArgument)
	}
	r.mu.Lock()
	switch r.state {
	case stateClosed:
		err := r.closeErr
		r.mu.Unlock()
		return err
	case stateClosing, stateStarting:
		r.mu.Unlock()
		return fmt.Errorf("%w: operator registry is busy", errs.ErrInvalidState)
	}
	names := append([]string(nil), r.initialized...)
	r.state = stateClosing
	r.mu.Unlock()

	entries := make([]registeredOperator, 0, len(names))
	for _, name := range names {
		r.mu.RLock()
		entry, ok := r.operators[name]
		r.mu.RUnlock()
		if ok {
			entries = append(entries, entry)
		}
	}
	lifecycleErr := closeLifecycleOperators(ctx, entries)
	computeErr := r.compute.Close()
	joined := errors.Join(lifecycleErr, computeErr)

	r.mu.Lock()
	r.initialized = nil
	r.state = stateClosed
	r.closeErr = joined
	r.mu.Unlock()
	return joined
}

func (r *OperatorRegistry) orderedOperatorsLocked() []registeredOperator {
	entries := make([]registeredOperator, 0, len(r.operators))
	for _, entry := range r.operators {
		entries = append(entries, entry)
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].seq != entries[j].seq {
			return entries[i].seq < entries[j].seq
		}
		return entries[i].descriptor.Name < entries[j].descriptor.Name
	})
	return entries
}

func closeLifecycleOperators(ctx context.Context, entries []registeredOperator) error {
	var closeErrors []error
	for i := len(entries) - 1; i >= 0; i-- {
		hook, ok := entries[i].operator.(OperatorLifecycle)
		if !ok {
			continue
		}
		if err := callLifecycleHook(ctx, entries[i].descriptor.Name, "close", hook.Close); err != nil {
			closeErrors = append(closeErrors, err)
		}
	}
	return errors.Join(closeErrors...)
}

func callLifecycleHook(ctx context.Context, name, phase string, hook func(context.Context) error) (err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			err = fmt.Errorf("%w: operator %q %s panicked: %v", ErrExtensionLifecycle, name, phase, recovered)
		}
	}()
	if err := hook(ctx); err != nil {
		return fmt.Errorf("%w: operator %q %s: %w", ErrExtensionLifecycle, name, phase, err)
	}
	return nil
}
