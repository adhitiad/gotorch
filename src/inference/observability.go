package inference

import (
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/storage"
)

// MemoryObservability adalah snapshot observability terpadu dari subsistem
// yang sama (model/sesi inference): statistik storage global proses
// (open mappings, mapped bytes, outstanding handles) digabungkan dengan
// counter budget memori milik model/sesi bila dikonfigurasi.
type MemoryObservability struct {
	Storage storage.StorageStats `json:"storage"`
	Budget  *memory.BudgetStats  `json:"budget,omitempty"`
}

// MemoryObservabilityReporter adalah antarmuka opsional untuk model yang
// dapat melaporkan observability terpadunya sendiri.
type MemoryObservabilityReporter interface {
	Observability() MemoryObservability
}

// ModelObservability mengembalikan observability terpadu untuk model.
// Bila model tidak mengimplementasikan MemoryObservabilityReporter, hanya
// statistik storage global yang dilaporkan (Budget nil).
func ModelObservability(m LoadedModel) MemoryObservability {
	if m == nil {
		return memoryObservability(nil)
	}
	if reporter, ok := m.(MemoryObservabilityReporter); ok {
		return reporter.Observability()
	}
	return memoryObservability(nil)
}

func memoryObservability(budget *memory.Budget) MemoryObservability {
	obs := MemoryObservability{Storage: storage.Stats()}
	if budget != nil {
		stats := budget.Stats()
		obs.Budget = &stats
	}
	return obs
}

// Observability mengembalikan observability terpadu sesi: statistik storage
// global ditambah counter budget per-request sesi bila dikonfigurasi.
func (s *ModelSession) Observability() MemoryObservability {
	if s == nil {
		return memoryObservability(nil)
	}
	s.mu.RLock()
	budget := s.budget
	s.mu.RUnlock()
	return memoryObservability(budget)
}
