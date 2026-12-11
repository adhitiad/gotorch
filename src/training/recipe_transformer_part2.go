package training

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/optim"
)

// Restore memulihkan resep dari checkpoint versi 3 di path.
func (r *TransformerRecipe) Restore(path string) error {
	if r == nil {
		return fmt.Errorf("%w: nil transformer recipe", errs.ErrInvalidArgument)
	}
	manager := NewResumeManager(path)
	result, err := manager.Resume()
	if err != nil {
		return err
	}
	if !result.Resumed {
		return fmt.Errorf("%w: no checkpoint at %q", errs.ErrInvalidState, path)
	}
	if err := result.RestoreAll(r.model, r.opt, optim.Parameters(r.model), r.sched, r.sampler); err != nil {
		return err
	}
	r.gen = result.RestoreRNG()
	return nil
}
