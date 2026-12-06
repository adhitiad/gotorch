package training

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// MetricDirection adalah arah perbaikan metrik untuk early stopping dan
// best-checkpoint. Nol bukan arah yang valid: arah harus dipilih eksplisit.
type MetricDirection int

const (
	// MetricMinimize berarti nilai metrik lebih kecil adalah lebih baik.
	MetricMinimize MetricDirection = iota + 1
	// MetricMaximize berarti nilai metrik lebih besar adalah lebih baik.
	MetricMaximize
)

// String mengembalikan nama kanonik arah metrik.
func (d MetricDirection) String() string {
	switch d {
	case MetricMinimize:
		return "minimize"
	case MetricMaximize:
		return "maximize"
	default:
		return "unknown"
	}
}

// EarlyStoppingPolicy mendeskripsikan penghentian dini berbasis metrik
// epok. Metrik yang diamati resep adalah loss evaluasi bila evaluasi
// berkala berjalan, selain itu loss pelatihan epok; nama Metric menyatakan
// kunci metrik yang dimaksud (resep bawaan memakai "loss").
type EarlyStoppingPolicy struct {
	// Metric adalah nama metrik yang diamati. Harus tidak kosong.
	Metric string
	// Direction adalah arah perbaikan. Wajib eksplisit.
	Direction MetricDirection
	// Patience adalah jumlah observasi berturut-turut tanpa perbaikan
	// (melewati MinDelta) sebelum berhenti. Harus positif.
	Patience int
	// MinDelta adalah perbaikan minimum dari nilai terbaik agar dihitung
	// membaik. Nol berarti setiap perbaikan ketat dihitung.
	MinDelta float64
}

// Validate memeriksa kebijakan tanpa efek samping.
func (p EarlyStoppingPolicy) Validate() error {
	if p.Metric == "" {
		return fmt.Errorf("%w: early stopping metric name must not be empty", errs.ErrInvalidArgument)
	}
	if p.Direction != MetricMinimize && p.Direction != MetricMaximize {
		return fmt.Errorf("%w: early stopping direction must be explicit (minimize or maximize)", errs.ErrInvalidArgument)
	}
	if p.Patience <= 0 {
		return fmt.Errorf("%w: early stopping patience must be positive, got %d", errs.ErrInvalidArgument, p.Patience)
	}
	if p.MinDelta < 0 || math.IsNaN(p.MinDelta) || math.IsInf(p.MinDelta, 0) {
		return fmt.Errorf("%w: early stopping min delta %g invalid", errs.ErrInvalidArgument, p.MinDelta)
	}
	return nil
}

func (p EarlyStoppingPolicy) isImprovement(value, best float64) bool {
	switch p.Direction {
	case MetricMaximize:
		return value > best+p.MinDelta
	default:
		return value < best-p.MinDelta
	}
}

// earlyStopper menyimpan status observasi metrik satu run resep.
type earlyStopper struct {
	policy    EarlyStoppingPolicy
	best      float64
	hasBest   bool
	badStreak int
}

func newEarlyStopper(policy EarlyStoppingPolicy) *earlyStopper {
	return &earlyStopper{policy: policy}
}

// observe mencatat satu nilai metrik dan melaporkan apakah ia membaik
// serta apakah pelatihan harus berhenti. Nilai NaN tidak pernah membaik
// dan tidak menetapkan nilai terbaik pertama.
func (s *earlyStopper) observe(value float64) (improved, shouldStop bool) {
	if s == nil {
		return false, false
	}
	if math.IsNaN(value) {
		s.badStreak++
		return false, s.hasBest && s.badStreak >= s.policy.Patience
	}
	if !s.hasBest {
		s.best = value
		s.hasBest = true
		s.badStreak = 0
		return true, false
	}
	if s.policy.isImprovement(value, s.best) {
		s.best = value
		s.badStreak = 0
		return true, false
	}
	s.badStreak++
	return false, s.badStreak >= s.policy.Patience
}
