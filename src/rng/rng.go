// Package rng menyediakan generator angka acak deterministik per-komponen
// dengan seed eksplisit. State generator (seed dan jumlah draw) dapat
// diserialisasi untuk checkpoint/restore; tidak ada state RNG global.
package rng

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"

	"github.com/adhitiad/gotorch/src/errs"
)

// State adalah state RNG yang dapat diserialisasi untuk checkpoint/restore.
// State merekam seed dan jumlah draw uint64 yang sudah dikonsumsi.
type State struct {
	Seed      int64
	DrawCount uint64
}

// Generator adalah RNG deterministik per-komponen/per-run.
// Generator tidak menggunakan state global. Instance tidak aman untuk dipakai
// bersamaan tanpa sinkronisasi eksternal; ownership harus eksplisit.
type Generator struct {
	seed  int64
	draws uint64
	rng   *rand.Rand
}

// New membuat generator baru dengan seed eksplisit.
func New(seed int64) *Generator {
	return &Generator{seed: seed, rng: rand.New(rand.NewSource(seed))}
}

// MaxDrawCount adalah batas atas DrawCount yang diterima
// UnmarshalState (bug-hunt D9). FromState melakukan fast-forward
// satu per satu; DrawCount dari byte tak tepercaya sebesar
// MaxUint64 akan membuat rekonstruksi praktis tak berujung.
// Nilai sejajar dengan batas draw checkpoint training.
const MaxDrawCount uint64 = 100_000_000

// FromState merekonstruksi generator dari state terserialisasi.
// Rekonstruksi dilakukan dengan fast-forward draw deterministik.
// State yang berasal dari byte tak tepercaya wajib melewati
// UnmarshalState (yang menegakkan MaxDrawCount); FromState sendiri
// tidak membatasi DrawCount karena tidak memiliki jalur error.
func FromState(state State) *Generator {
	g := New(state.Seed)
	for i := uint64(0); i < state.DrawCount; i++ {
		g.rng.Uint64()
	}
	g.draws = state.DrawCount
	return g
}

// State mengembalikan state saat ini.
func (g *Generator) State() State {
	if g == nil {
		return State{}
	}
	return State{Seed: g.seed, DrawCount: g.draws}
}

// Seed mengembalikan seed konstruktor.
func (g *Generator) Seed() int64 {
	if g == nil {
		return 0
	}
	return g.seed
}

// DrawCount mengembalikan jumlah draw uint64 yang sudah dikonsumsi.
func (g *Generator) DrawCount() uint64 {
	if g == nil {
		return 0
	}
	return g.draws
}

// Uint64 mengembalikan nilai uint64 deterministik dan memajukan state.
func (g *Generator) Uint64() uint64 {
	if g == nil {
		return 0
	}
	g.draws++
	return g.rng.Uint64()
}

// Float64 mengembalikan nilai uniform di [0,1).
func (g *Generator) Float64() float64 {
	v := g.Uint64()
	// 53-bit mantissa seperti praktik umum untuk uniform [0,1).
	return float64(v>>11) * (1.0 / (1 << 53))
}

// NormFloat64 mengembalikan sampel normal standar deterministik (Box-Muller).
func (g *Generator) NormFloat64() float64 {
	u1 := g.Float64()
	u2 := g.Float64()
	if u1 <= 0 {
		u1 = math.SmallestNonzeroFloat64
	}
	return math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
}

// Uniform mengembalikan sampel uniform di [min,max).
func (g *Generator) Uniform(min, max float64) (float64, error) {
	if g == nil {
		return 0, fmt.Errorf("%w: rng nil", errs.ErrInvalidArgument)
	}
	if !(max > min) || math.IsNaN(min) || math.IsNaN(max) || math.IsInf(min, 0) || math.IsInf(max, 0) {
		return 0, fmt.Errorf("%w: invalid uniform bounds", errs.ErrInvalidArgument)
	}
	return min + g.Float64()*(max-min), nil
}

// Normal mengembalikan sampel normal(mean,stddev).
func (g *Generator) Normal(mean, stddev float64) (float64, error) {
	if g == nil {
		return 0, fmt.Errorf("%w: rng nil", errs.ErrInvalidArgument)
	}
	if !(stddev > 0) || math.IsNaN(mean) || math.IsNaN(stddev) || math.IsInf(mean, 0) || math.IsInf(stddev, 0) {
		return 0, fmt.Errorf("%w: invalid normal parameters", errs.ErrInvalidArgument)
	}
	return mean + g.NormFloat64()*stddev, nil
}

// Bernoulli mengembalikan true dengan probabilitas p.
func (g *Generator) Bernoulli(p float64) (bool, error) {
	if g == nil {
		return false, fmt.Errorf("%w: rng nil", errs.ErrInvalidArgument)
	}
	if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 || p > 1 {
		return false, fmt.Errorf("%w: invalid bernoulli probability", errs.ErrInvalidArgument)
	}
	return g.Float64() < p, nil
}

// IntN mengembalikan bilangan bulat uniform di [0,n).
func (g *Generator) IntN(n int) (int, error) {
	if g == nil {
		return 0, fmt.Errorf("%w: rng nil", errs.ErrInvalidArgument)
	}
	if n <= 0 {
		return 0, fmt.Errorf("%w: n must be positive", errs.ErrInvalidArgument)
	}
	return int(g.Uint64() % uint64(n)), nil
}

// Perm mengembalikan permutasi deterministik [0,n).
func (g *Generator) Perm(n int) ([]int, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: rng nil", errs.ErrInvalidArgument)
	}
	if n < 0 {
		return nil, fmt.Errorf("%w: n must be non-negative", errs.ErrInvalidArgument)
	}
	out := make([]int, n)
	for i := range out {
		out[i] = i
	}
	for i := n - 1; i > 0; i-- {
		j, err := g.IntN(i + 1)
		if err != nil {
			return nil, err
		}
		out[i], out[j] = out[j], out[i]
	}
	return out, nil
}

// Shuffle mengacak slice indeks in-place secara deterministik.
func (g *Generator) Shuffle(values []int) error {
	if g == nil {
		return fmt.Errorf("%w: rng nil", errs.ErrInvalidArgument)
	}
	for i := len(values) - 1; i > 0; i-- {
		j, err := g.IntN(i + 1)
		if err != nil {
			return err
		}
		values[i], values[j] = values[j], values[i]
	}
	return nil
}

// MarshalBinary menyandikan state RNG.
func (s State) MarshalBinary() []byte {
	buf := make([]byte, 16)
	binary.LittleEndian.PutUint64(buf[0:8], uint64(s.Seed))
	binary.LittleEndian.PutUint64(buf[8:16], s.DrawCount)
	return buf
}

// UnmarshalState mendekode state RNG.
func UnmarshalState(data []byte) (State, error) {
	if len(data) != 16 {
		return State{}, fmt.Errorf("%w: invalid rng state size", errs.ErrInvalidArgument)
	}
	seed := int64(binary.LittleEndian.Uint64(data[0:8]))
	draws := binary.LittleEndian.Uint64(data[8:16])
	if draws > MaxDrawCount {
		return State{}, fmt.Errorf("%w: rng draw count %d melebihi batas %d", errs.ErrInvalidArgument, draws, MaxDrawCount)
	}
	return State{Seed: seed, DrawCount: draws}, nil
}
