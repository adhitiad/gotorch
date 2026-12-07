package registry

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Merge menambahkan semua entry dari other. Duplikat nama ditolak.
func (r *Registry) Merge(other *Registry) error {
	if r == nil || other == nil {
		return fmt.Errorf("%w: nil model registry", errs.ErrInvalidArgument)
	}
	for _, e := range other.Entries() {
		if err := r.Add(e); err != nil {
			return err
		}
	}
	return nil
}

// MergeDedup menambahkan entry dari other; entry dengan nama sama dan ContentID sama dilewati.
// Konflik nama dengan ContentID berbeda ditolak.
func (r *Registry) MergeDedup(other *Registry) (added int, skipped int, err error) {
	if r == nil || other == nil {
		return 0, 0, fmt.Errorf("%w: nil model registry", errs.ErrInvalidArgument)
	}
	for _, e := range other.Entries() {
		existing, ok := r.Lookup(e.Name)
		if !ok {
			if err := r.Add(e); err != nil {
				return added, skipped, err
			}
			added++
			continue
		}
		eid, err := e.ContentID()
		if err != nil {
			return added, skipped, err
		}
		xid, err := existing.ContentID()
		if err != nil {
			return added, skipped, err
		}
		if eid == xid {
			skipped++
			continue
		}
		return added, skipped, fmt.Errorf("%w: conflicting content for model %q", errs.ErrInvalidArgument, e.Name)
	}
	return added, skipped, nil
}
