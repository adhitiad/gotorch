package optim

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Scheduler mengubah learning rate optimizer setelah setiap pemanggilan Step.
type Scheduler interface {
	Step(optimizer Optimizer) error
	LastLearningRate() float64
	Reset() error
}

type baseScheduler struct {
	mu       sync.Mutex
	base     float64
	current  float64
	step     int64
	evaluate func(int64) float64
}

func newBaseScheduler(base float64, evaluate func(int64) float64) (*baseScheduler, error) {
	if !(base > 0) || math.IsInf(base, 0) || evaluate == nil {
		return nil, errs.ErrInvalidArgument
	}
	// Nilai awal adalah evaluate(0), bukan selalu base: untuk semua
	// jadwal bawaan keduanya sama KECUALI warmup yang evaluate(0) =
	// start. Menginisialisasi warmup ke base membuatnya melaporkan
	// (dan menyimpan ke checkpoint) LR puncak sebelum langkah
	// pertama (regresi C6).
	return &baseScheduler{base: base, current: evaluate(0), evaluate: evaluate}, nil
}

func (s *baseScheduler) Step(optimizer Optimizer) error {
	if optimizer == nil {
		return errs.ErrInvalidArgument
	}
	s.mu.Lock()
	if s.step == math.MaxInt64 {
		s.mu.Unlock()
		return fmt.Errorf("%w: scheduler step count overflow", errs.ErrInvalidState)
	}
	previousStep := s.step
	previousCurrent := s.current
	s.step++
	s.current = s.evaluate(s.step)
	value := s.current
	s.mu.Unlock()
	if err := optimizer.SetLearningRate(value); err != nil {
		// Rollback (bug-hunt B5): jadwal yang mencapai nilai yang
		// ditolak optimizer (mis. linear/cosine ke 0) tidak boleh
		// meninggalkan step/current maju permanen; percobaan
		// berikutnya mengevaluasi langkah yang sama.
		s.mu.Lock()
		if s.step == previousStep+1 {
			s.step = previousStep
			s.current = previousCurrent
		}
		s.mu.Unlock()
		return err
	}
	return nil
}

func (s *baseScheduler) LastLearningRate() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.current
}

func (s *baseScheduler) Reset() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.step = 0
	s.current = s.evaluate(0)
	return nil
}

// ConstantSchedule menjaga learning rate tetap.
func ConstantSchedule(base float64) (Scheduler, error) {
	return newBaseScheduler(base, func(int64) float64 { return base })
}

// ExponentialSchedule mengalikan learning rate dengan gamma setiap langkah.
func ExponentialSchedule(base, gamma float64) (Scheduler, error) {
	if !(gamma > 0) || gamma >= 1 || math.IsInf(gamma, 0) {
		return nil, fmt.Errorf("%w: exponential gamma %g outside (0,1)", errs.ErrInvalidArgument, gamma)
	}
	return newBaseScheduler(base, func(step int64) float64 {
		return base * math.Pow(gamma, float64(step))
	})
}

// StepLR menurunkan learning rate dengan faktor gamma setiap stepSize langkah.
func StepLR(base float64, stepSize int64, gamma float64) (Scheduler, error) {
	if stepSize <= 0 || !(gamma > 0) || gamma >= 1 || math.IsInf(gamma, 0) {
		return nil, fmt.Errorf("%w: invalid step schedule", errs.ErrInvalidArgument)
	}
	return newBaseScheduler(base, func(step int64) float64 {
		return base * math.Pow(gamma, math.Floor(float64(step)/float64(stepSize)))
	})
}

// LinearSchedule berubah linier dari base ke end selama totalSteps langkah.
func LinearSchedule(base, end float64, totalSteps int64) (Scheduler, error) {
	if totalSteps <= 0 || !(end >= 0) || end > base || math.IsInf(end, 0) {
		return nil, fmt.Errorf("%w: invalid linear schedule", errs.ErrInvalidArgument)
	}
	return newBaseScheduler(base, func(step int64) float64 {
		fraction := float64(step) / float64(totalSteps)
		if fraction > 1 {
			fraction = 1
		}
		return base + (end-base)*fraction
	})
}

// CosineSchedule mengikuti annealing kosinus hingga minimum yang ditentukan.
func CosineSchedule(base, minimum float64, totalSteps int64) (Scheduler, error) {
	if totalSteps <= 0 || !(minimum >= 0) || minimum > base || math.IsInf(minimum, 0) {
		return nil, fmt.Errorf("%w: invalid cosine schedule", errs.ErrInvalidArgument)
	}
	return newBaseScheduler(base, func(step int64) float64 {
		fraction := float64(step) / float64(totalSteps)
		if fraction > 1 {
			fraction = 1
		}
		return minimum + 0.5*(base-minimum)*(1+math.Cos(math.Pi*fraction))
	})
}

// WarmupSchedule menaikkan learning rate linier dari start ke base selama warmupSteps.
func WarmupSchedule(start, base float64, warmupSteps int64) (Scheduler, error) {
	if warmupSteps <= 0 || !(start >= 0) || start > base || math.IsInf(start, 0) {
		return nil, fmt.Errorf("%w: invalid warmup schedule", errs.ErrInvalidArgument)
	}
	return newBaseScheduler(base, func(step int64) float64 {
		if step >= warmupSteps {
			return base
		}
		fraction := float64(step) / float64(warmupSteps)
		return start + (base-start)*fraction
	})
}

// SchedulerState adalah potret serialisasi satu scheduler: jumlah langkah
// yang sudah diambil, learning rate dasar konstruksi, dan learning rate
// terakhir. Semua jadwal bawaan adalah fungsi murni dari jumlah langkah,
// sehingga memulihkan langkah akan mereproduksi urutan learning rate
// berikutnya secara persis.
type SchedulerState struct {
	// Step adalah jumlah pemanggilan Step yang sudah terjadi.
	Step int64
	// BaseLearningRate adalah learning rate dasar saat konstruksi. Nilai 0
	// berarti tidak diketahui (fallback skalar checkpoint lama) dan
	// pemeriksaan kecocokan dasar dilewati saat restore.
	BaseLearningRate float64
	// CurrentLearningRate adalah learning rate terakhir (LastLearningRate).
	CurrentLearningRate float64
}

// StatefulScheduler adalah Scheduler yang state-nya dapat diserialisasi
// untuk checkpoint/resume. Semua scheduler bawaan paket ini memenuhinya.
type StatefulScheduler interface {
	Scheduler
	MarshalState() ([]byte, error)
	UnmarshalState(data []byte) error
}

var schedulerStateMagic = [4]byte{'G', 'S', 'C', 'H'}

const schedulerStateVersion uint32 = 1

// schedulerStateLen adalah ukuran pasti satu state scheduler terenkode:
// magic(4) + version(4) + step(8) + base(8) + current(8).
const schedulerStateLen = 32

// EncodeSchedulerState menyandikan SchedulerState ke format biner berversi.
func EncodeSchedulerState(state SchedulerState) ([]byte, error) {
	if state.Step < 0 {
		return nil, fmt.Errorf("%w: scheduler step must be non-negative, got %d", errs.ErrInvalidArgument, state.Step)
	}
	if state.BaseLearningRate < 0 || math.IsNaN(state.BaseLearningRate) || math.IsInf(state.BaseLearningRate, 0) {
		return nil, fmt.Errorf("%w: scheduler base learning rate %g invalid", errs.ErrInvalidArgument, state.BaseLearningRate)
	}
	if state.CurrentLearningRate < 0 || math.IsNaN(state.CurrentLearningRate) || math.IsInf(state.CurrentLearningRate, 0) {
		return nil, fmt.Errorf("%w: scheduler current learning rate %g invalid", errs.ErrInvalidArgument, state.CurrentLearningRate)
	}
	buffer := make([]byte, 0, schedulerStateLen)
	buffer = append(buffer, schedulerStateMagic[:]...)
	buffer = appendUint32(buffer, schedulerStateVersion)
	buffer = appendUint64(buffer, uint64(state.Step))
	buffer = appendUint64(buffer, math.Float64bits(state.BaseLearningRate))
	buffer = appendUint64(buffer, math.Float64bits(state.CurrentLearningRate))
	return buffer, nil
}

// DecodeSchedulerState mendekode dan memvalidasi state scheduler terenkode.
func DecodeSchedulerState(data []byte) (SchedulerState, error) {
	if len(data) != schedulerStateLen {
		return SchedulerState{}, fmt.Errorf("%w: scheduler state size %d, want %d", errs.ErrInvalidSerialization, len(data), schedulerStateLen)
	}
	for index, item := range schedulerStateMagic {
		if data[index] != item {
			return SchedulerState{}, fmt.Errorf("%w: invalid scheduler state magic", errs.ErrInvalidSerialization)
		}
	}
	version := binary.LittleEndian.Uint32(data[4:])
	if version != schedulerStateVersion {
		return SchedulerState{}, fmt.Errorf("%w: scheduler state version %d", errs.ErrUnsupportedSerializationVersion, version)
	}
	step := int64(binary.LittleEndian.Uint64(data[8:]))
	base := math.Float64frombits(binary.LittleEndian.Uint64(data[16:]))
	current := math.Float64frombits(binary.LittleEndian.Uint64(data[24:]))
	if step < 0 || base < 0 || math.IsNaN(base) || math.IsInf(base, 0) ||
		current < 0 || math.IsNaN(current) || math.IsInf(current, 0) {
		return SchedulerState{}, fmt.Errorf("%w: scheduler state values out of range", errs.ErrInvalidSerialization)
	}
	return SchedulerState{Step: step, BaseLearningRate: base, CurrentLearningRate: current}, nil
}

var _ StatefulScheduler = (*baseScheduler)(nil)

// MarshalState mengembalikan potret scheduler saat ini sebagai byte.
func (s *baseScheduler) MarshalState() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil scheduler", errs.ErrInvalidArgument)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return EncodeSchedulerState(SchedulerState{
		Step:                s.step,
		BaseLearningRate:    s.base,
		CurrentLearningRate: s.current,
	})
}

// UnmarshalState memulihkan scheduler dari potret terenkode. Seluruh
// validasi dilakukan sebelum mutasi: state korup atau learning rate dasar
// yang tidak cocok dengan konstruksi scheduler meninggalkan scheduler
// tidak berubah.
func (s *baseScheduler) UnmarshalState(data []byte) error {
	if s == nil {
		return fmt.Errorf("%w: nil scheduler", errs.ErrInvalidArgument)
	}
	state, err := DecodeSchedulerState(data)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if state.BaseLearningRate > 0 && state.BaseLearningRate != s.base {
		return fmt.Errorf("%w: scheduler base learning rate %g does not match %g",
			errs.ErrInvalidState, state.BaseLearningRate, s.base)
	}
	s.step = state.Step
	s.current = state.CurrentLearningRate
	return nil
}
