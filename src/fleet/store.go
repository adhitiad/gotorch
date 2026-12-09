package fleet

import (
	"context"
	"fmt"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// StoreOptions mengontrol penyimpanan in-memory fleet state.
type StoreOptions struct {
	// MaxInstances adalah batas atas jumlah instance teramati yang
	// disimpan. Nol berarti defaultMaxInstances.
	MaxInstances int
}

// Store adalah penyimpanan in-memory desired dan observed state satu
// cluster. Store adalah referensi lokal per-proses: ia membantu pengujian
// dan controller single-host menilai kontraknya, tetapi TIDAK memberi
// persistensi lintas-restart. Durabilitas (penyimpanan file/DB milik
// aplikasi) adalah pekerjaan lapisan atas pada tahap berikutnya.
//
// Store aman untuk pemakaian bersamaan. Semua nilai yang dikembalikan
// adalah salinan dalam: memutasi slice hasil tidak mengubah isi store.
type Store struct {
	mu           sync.RWMutex
	maxInstances int
	hasDesired   bool
	desired      DesiredState
	observed     map[string]ObservedState
}

// NewStore membuat store kosong dengan batas instance tervalidasi.
func NewStore(opts StoreOptions) (*Store, error) {
	limit := opts.MaxInstances
	if limit == 0 {
		limit = defaultMaxInstances
	}
	if limit < 0 || limit > maxStoreInstances {
		return nil, fmt.Errorf("%w: max instances %d outside [1,%d]", errs.ErrInvalidArgument, opts.MaxInstances, maxStoreInstances)
	}
	return &Store{maxInstances: limit, observed: make(map[string]ObservedState)}, nil
}

func checkContext(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	return ctx.Err()
}

func observedKey(clusterID, groupID, instanceID string) string {
	return clusterID + "/" + groupID + "/" + instanceID
}

// PutDesired menyimpan desired state dengan fencing generation:
//
//   - generation lebih kecil dari tersimpan: ditolak ErrStaleState.
//   - generation sama dan isi sama (digest sama): idempoten, sukses
//     tanpa perubahan dan tanpa menaikkan apa pun.
//   - generation sama tetapi isi berbeda: ditolak ErrGenerationConflict
//     (operator/caller harus menerbitkan generation baru).
//   - generation lebih besar: menggantikan desired tersimpan.
//
// Mengembalikan salinan desired state tersimpan (ternormalisasi).
func (s *Store) PutDesired(ctx context.Context, desired DesiredState) (DesiredState, error) {
	if err := checkContext(ctx); err != nil {
		return DesiredState{}, err
	}
	if err := desired.Validate(); err != nil {
		return DesiredState{}, err
	}
	desired = desired.normalized()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.hasDesired {
		if desired.ClusterID != s.desired.ClusterID {
			return DesiredState{}, fmt.Errorf("%w: desired cluster %q does not match stored cluster %q", ErrClusterMismatch, desired.ClusterID, s.desired.ClusterID)
		}
		switch {
		case desired.Generation < s.desired.Generation:
			return DesiredState{}, fmt.Errorf("%w: desired generation %d below stored %d", ErrStaleState, desired.Generation, s.desired.Generation)
		case desired.Generation == s.desired.Generation:
			if desired.Digest() != s.desired.Digest() {
				return DesiredState{}, fmt.Errorf("%w: desired generation %d already stored with different content", ErrGenerationConflict, desired.Generation)
			}
			return cloneDesired(s.desired), nil
		}
	}
	s.desired = cloneDesired(desired)
	s.hasDesired = true
	return cloneDesired(s.desired), nil
}

// ReportObserved mencatat laporan observed state satu instance dengan
// fencing sequence per instance:
//
//   - sequence lebih kecil dari tersimpan: ditolak ErrStaleState
//     (laporan basi atau replay urutan lama).
//   - sequence sama dan isi sama: idempoten, sukses tanpa perubahan.
//   - sequence sama tetapi isi berbeda: ditolak ErrGenerationConflict.
//   - perubahan lifecycle selain yang sama wajib mengikuti
//     CanTransition, selain itu ditolak errs.ErrInvalidState.
//   - instance baru melebihi MaxInstances: ditolak
//     errs.ErrResourceExhausted.
//
// Bila desired state sudah tersimpan, cluster laporan wajib sama.
func (s *Store) ReportObserved(ctx context.Context, observed ObservedState) (ObservedState, error) {
	if err := checkContext(ctx); err != nil {
		return ObservedState{}, err
	}
	if err := observed.Validate(); err != nil {
		return ObservedState{}, err
	}
	observed = observed.normalized()
	key := observedKey(observed.ClusterID, observed.GroupID, observed.InstanceID)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.hasDesired && observed.ClusterID != s.desired.ClusterID {
		return ObservedState{}, fmt.Errorf("%w: observed cluster %q does not match desired cluster %q", ErrClusterMismatch, observed.ClusterID, s.desired.ClusterID)
	}
	existing, exists := s.observed[key]
	if exists {
		switch {
		case observed.Sequence < existing.Sequence:
			return ObservedState{}, fmt.Errorf("%w: instance %q sequence %d below stored %d", ErrStaleState, observed.InstanceID, observed.Sequence, existing.Sequence)
		case observed.Sequence == existing.Sequence:
			if observed.Digest() != existing.Digest() {
				return ObservedState{}, fmt.Errorf("%w: instance %q sequence %d already stored with different content", ErrGenerationConflict, observed.InstanceID, observed.Sequence)
			}
			return cloneObserved(existing), nil
		}
		if !CanTransition(existing.Lifecycle, observed.Lifecycle) {
			return ObservedState{}, fmt.Errorf("%w: instance %q lifecycle %q -> %q not allowed", errs.ErrInvalidState, observed.InstanceID, existing.Lifecycle, observed.Lifecycle)
		}
	} else if len(s.observed) >= s.maxInstances {
		return ObservedState{}, fmt.Errorf("%w: observed instances reach limit %d", errs.ErrResourceExhausted, s.maxInstances)
	}
	s.observed[key] = cloneObserved(observed)
	return cloneObserved(observed), nil
}

// Desired mengembalikan salinan desired state tersimpan, atau false bila
// belum ada desired yang pernah disimpan.
func (s *Store) Desired() (DesiredState, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if !s.hasDesired {
		return DesiredState{}, false
	}
	return cloneDesired(s.desired), true
}

// Observed mengembalikan salinan observed state satu instance.
func (s *Store) Observed(clusterID, groupID, instanceID string) (ObservedState, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	stored, ok := s.observed[observedKey(clusterID, groupID, instanceID)]
	if !ok {
		return ObservedState{}, false
	}
	return cloneObserved(stored), true
}

// ListObserved mengembalikan semua observed state satu cluster terurut
// per group lalu instance. Cluster tanpa laporan menghasilkan slice kosong.
func (s *Store) ListObserved(clusterID string) []ObservedState {
	s.mu.RLock()
	out := make([]ObservedState, 0)
	for _, stored := range s.observed {
		if stored.ClusterID == clusterID {
			out = append(out, cloneObserved(stored))
		}
	}
	s.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool {
		if out[i].GroupID != out[j].GroupID {
			return out[i].GroupID < out[j].GroupID
		}
		return out[i].InstanceID < out[j].InstanceID
	})
	return out
}

// ObservedCount mengembalikan jumlah instance teramati tersimpan.
func (s *Store) ObservedCount() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.observed)
}
