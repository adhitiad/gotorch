package data

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// WeightedSampler menghasilkan urutan epok terdeterministik dari bobot per
// item dengan seed eksplisit. Dua mode:
//
//   - With replacement (NewWeightedReplacementSampler): numSamples draw
//     independen; item berbobot nol tidak pernah terpilih.
//   - Without replacement (NewWeightedPermutationSampler): permutasi
//     seluruh item via kunci Efraimidis–Spirakis u^(1/w) menurun; item
//     berbobot nol memperoleh kunci −Inf dan muncul di akhir urutan.
//
// Urutan dibangun sekali saat konstruksi/SetEpoch (memori O(isi epok));
// Index murni dan aman bersamaan. SetEpoch tidak aman bersamaan dengan
// Index, seperti UnmarshalState.
type WeightedSampler struct {
	weights     []float64
	numSamples  int64
	seed        int64
	epoch       int64
	replacement bool
	order       []int64
}

var _ Sampler = (*WeightedSampler)(nil)
var _ StatefulSampler = (*WeightedSampler)(nil)

func validateWeights(weights []float64) (float64, error) {
	if len(weights) == 0 {
		return 0, fmt.Errorf("%w: weights must not be empty", errs.ErrInvalidArgument)
	}
	var total float64
	positives := 0
	for position, weight := range weights {
		if math.IsNaN(weight) || math.IsInf(weight, 0) {
			return 0, fmt.Errorf("%w: weight at position %d is not finite", errs.ErrInvalidArgument, position)
		}
		if weight < 0 {
			return 0, fmt.Errorf("%w: weight at position %d is negative", errs.ErrInvalidArgument, position)
		}
		total += weight
		if weight > 0 {
			positives++
		}
	}
	if positives == 0 {
		return 0, fmt.Errorf("%w: at least one positive weight is required", errs.ErrInvalidArgument)
	}
	if math.IsInf(total, 0) {
		return 0, fmt.Errorf("%w: weights total overflows float64", errs.ErrInvalidArgument)
	}
	return total, nil
}

func buildWeightedOrder(weights []float64, total float64, numSamples int64, seed int64, replacement bool) []int64 {
	rng := rand.New(rand.NewSource(seed))
	order := make([]int64, 0, numSamples)
	if replacement {
		cumulative := make([]float64, len(weights))
		running := 0.0
		lastPositive := 0
		for i, weight := range weights {
			running += weight
			cumulative[i] = running
			if weight > 0 {
				lastPositive = i
			}
		}
		for draw := int64(0); draw < numSamples; draw++ {
			r := rng.Float64() * total
			idx := sort.Search(len(cumulative), func(i int) bool { return cumulative[i] > r })
			if idx >= len(cumulative) {
				idx = lastPositive
			}
			order = append(order, int64(idx))
		}
		return order
	}
	type keyedItem struct {
		key   float64
		index int
	}
	items := make([]keyedItem, len(weights))
	for i, weight := range weights {
		key := math.Inf(-1)
		if weight > 0 {
			key = math.Pow(rng.Float64(), 1.0/weight)
		}
		items[i] = keyedItem{key: key, index: i}
	}
	sort.SliceStable(items, func(a, b int) bool { return items[a].key > items[b].key })
	for _, item := range items {
		order = append(order, int64(item.index))
	}
	return order
}

// NewWeightedReplacementSampler membentuk sampler dengan penarikan
// independen berbobot sebanyak numSamples per epok.
func NewWeightedReplacementSampler(weights []float64, numSamples int64, seed int64) (*WeightedSampler, error) {
	total, err := validateWeights(weights)
	if err != nil {
		return nil, err
	}
	if numSamples <= 0 {
		return nil, fmt.Errorf("%w: num samples must be positive, got %d", errs.ErrInvalidArgument, numSamples)
	}
	if numSamples > int64(^uint(0)>>1) {
		return nil, fmt.Errorf("%w: num samples %d exceeds int range", errs.ErrShapeOverflow, numSamples)
	}
	copied := append([]float64(nil), weights...)
	return &WeightedSampler{
		weights:     copied,
		numSamples:  numSamples,
		seed:        seed,
		replacement: true,
		order:       buildWeightedOrder(copied, total, numSamples, seed, true),
	}, nil
}

// NewWeightedPermutationSampler membentuk sampler permutasi berbobot tanpa
// pengembalian untuk satu epok penuh atas semua item.
func NewWeightedPermutationSampler(weights []float64, seed int64) (*WeightedSampler, error) {
	total, err := validateWeights(weights)
	if err != nil {
		return nil, err
	}
	copied := append([]float64(nil), weights...)
	return &WeightedSampler{
		weights:     copied,
		numSamples:  int64(len(copied)),
		seed:        seed,
		replacement: false,
		order:       buildWeightedOrder(copied, total, int64(len(copied)), seed, false),
	}, nil
}

// Len mengembalikan jumlah posisi epok. Sampler nil berpanjang nol.
func (s *WeightedSampler) Len() int64 {
	if s == nil {
		return 0
	}
	return s.numSamples
}

// Seed mengembalikan seed dasar (bukan seed efektif epok). Nil mengembalikan nol.
func (s *WeightedSampler) Seed() int64 {
	if s == nil {
		return 0
	}
	return s.seed
}

// Epoch mengembalikan epok yang urutannya sedang dipakai. Nil mengembalikan nol.
func (s *WeightedSampler) Epoch() int64 {
	if s == nil {
		return 0
	}
	return s.epoch
}

// Replacement melaporkan apakah sampler melakukan penarikan dengan pengembalian.
func (s *WeightedSampler) Replacement() bool {
	if s == nil {
		return false
	}
	return s.replacement
}

// SetEpoch mengganti urutan dengan urutan(seed+epoch) secara deterministik.
// Tidak aman bersamaan dengan Index; panggil di antara epok.
func (s *WeightedSampler) SetEpoch(epoch int64) error {
	if s == nil {
		return fmt.Errorf("%w: nil weighted sampler", errs.ErrInvalidState)
	}
	total, err := validateWeights(s.weights)
	if err != nil {
		return err
	}
	s.order = buildWeightedOrder(s.weights, total, s.numSamples, s.seed+epoch, s.replacement)
	s.epoch = epoch
	return nil
}

// Index mengembalikan indeks dataset pada posisi epok tertentu.
func (s *WeightedSampler) Index(ctx context.Context, position int64) (int64, error) {
	if err := checkContext(ctx); err != nil {
		return 0, err
	}
	if s == nil {
		return 0, fmt.Errorf("%w: nil weighted sampler", errs.ErrInvalidState)
	}
	if err := checkPosition(s.numSamples, position, "weighted sampler position"); err != nil {
		return 0, err
	}
	return s.order[position], nil
}

var weightedSamplerMagic = [8]byte{'G', 'W', 'T', 'S', 'M', 'P', 'S', 'T'}

const weightedSamplerVersion uint32 = 1

// MarshalState menyandikan mode, bobot, jumlah sampel, seed, dan epok.
// Bobot disimpan eksplisit agar restore mereproduksi urutan persis tanpa
// bergantung pada konstruksi awal pemanggil selain kecocokan bobot.
func (s *WeightedSampler) MarshalState() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil weighted sampler", errs.ErrInvalidArgument)
	}
	out := make([]byte, 0, 12+8+len(s.weights)*8+24)
	out = append(out, weightedSamplerMagic[:]...)
	var word4 [4]byte
	binary.LittleEndian.PutUint32(word4[:], weightedSamplerVersion)
	out = append(out, word4[:]...)
	mode := byte(0)
	if s.replacement {
		mode = 1
	}
	out = append(out, mode)
	out = binary.AppendUvarint(out, uint64(len(s.weights)))
	var word [8]byte
	for _, weight := range s.weights {
		binary.LittleEndian.PutUint64(word[:], math.Float64bits(weight))
		out = append(out, word[:]...)
	}
	for _, value := range []int64{s.numSamples, s.seed, s.epoch} {
		binary.LittleEndian.PutUint64(word[:], uint64(value))
		out = append(out, word[:]...)
	}
	return out, nil
}

// UnmarshalState memulihkan sampler dari state terenkode. Mode, bobot,
// dan jumlah sampel harus sama dengan sampler penerima; seluruh dekode
// selesai sebelum field apa pun diubah.
func (s *WeightedSampler) UnmarshalState(data []byte) error {
	if s == nil {
		return fmt.Errorf("%w: nil weighted sampler", errs.ErrInvalidArgument)
	}
	const headerLen = 8 + 4 + 1
	if len(data) < headerLen {
		return fmt.Errorf("%w: weighted sampler state size %d too small", errs.ErrInvalidSerialization, len(data))
	}
	for i, b := range weightedSamplerMagic {
		if data[i] != b {
			return fmt.Errorf("%w: invalid weighted sampler state magic", errs.ErrInvalidSerialization)
		}
	}
	if version := binary.LittleEndian.Uint32(data[8:]); version != weightedSamplerVersion {
		return fmt.Errorf("%w: weighted sampler state version %d", errs.ErrUnsupportedSerializationVersion, version)
	}
	replacement := data[12]
	if replacement > 1 {
		return fmt.Errorf("%w: weighted sampler replacement flag %d invalid", errs.ErrInvalidSerialization, replacement)
	}
	offset := headerLen
	count, n := binary.Uvarint(data[offset:])
	if n <= 0 {
		return fmt.Errorf("%w: truncated weighted sampler weights count", errs.ErrInvalidSerialization)
	}
	offset += n
	if count > uint64(len(data)-offset)/8 {
		return fmt.Errorf("%w: weighted sampler weights exceed payload", errs.ErrInvalidSerialization)
	}
	weights := make([]float64, count)
	for i := range weights {
		weights[i] = math.Float64frombits(binary.LittleEndian.Uint64(data[offset : offset+8]))
		offset += 8
	}
	if len(data)-offset != 24 {
		return fmt.Errorf("%w: weighted sampler state trailing size %d, want 24", errs.ErrInvalidSerialization, len(data)-offset)
	}
	numSamples := int64(binary.LittleEndian.Uint64(data[offset:]))
	seed := int64(binary.LittleEndian.Uint64(data[offset+8:]))
	epoch := int64(binary.LittleEndian.Uint64(data[offset+16:]))
	if _, err := validateWeights(weights); err != nil {
		return err
	}
	if uint64(len(s.weights)) != count {
		return fmt.Errorf("%w: weighted sampler weights count %d does not match %d", errs.ErrInvalidState, count, len(s.weights))
	}
	for i := range weights {
		if weights[i] != s.weights[i] {
			return fmt.Errorf("%w: weighted sampler weights differ at position %d", errs.ErrInvalidState, i)
		}
	}
	if numSamples != s.numSamples {
		return fmt.Errorf("%w: weighted sampler num samples %d does not match %d", errs.ErrInvalidState, numSamples, s.numSamples)
	}
	if (replacement == 1) != s.replacement {
		return fmt.Errorf("%w: weighted sampler replacement mode mismatch", errs.ErrInvalidState)
	}
	total, err := validateWeights(weights)
	if err != nil {
		return err
	}
	s.order = buildWeightedOrder(weights, total, numSamples, seed+epoch, s.replacement)
	s.seed = seed
	s.epoch = epoch
	return nil
}
