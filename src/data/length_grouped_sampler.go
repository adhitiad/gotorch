package data

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// LengthGroupedSampler menyusun ulang posisi epok sampler dasar secara
// deterministik berdasarkan panjang sampel: posisi dengan panjang sama
// berurutan, di dalam panjang yang sama urutan posisi asal dipertahankan.
// Dipasangkan dengan Batcher ukuran tetap, batch menjadi homogen panjang
// (bucketing berdasarkan panjang) sehingga padding terbuang minimal
// tanpa mengubah himpunan sampel per epok. Index tetap memetakan ke
// indeks dataset asli lewat sampler dasar, jadi identitas sampel lestari.
//
// lengths[i] adalah panjang sampel pada posisi epok i (output sampler
// dasar pada posisi i), bukan panjang menurut indeks dataset.
type LengthGroupedSampler struct {
	base    Sampler
	lengths []int64
	order   []int64 // order[position] = posisi epok dasar
}

var _ Sampler = (*LengthGroupedSampler)(nil)
var _ StatefulSampler = (*LengthGroupedSampler)(nil)

// NewLengthGroupedSampler membentuk sampler bucketing di atas sampler dasar.
func NewLengthGroupedSampler(base Sampler, lengths []int64) (*LengthGroupedSampler, error) {
	if isNil(base) {
		return nil, fmt.Errorf("%w: nil base sampler", errs.ErrInvalidArgument)
	}
	baseLen := base.Len()
	if baseLen < 0 {
		return nil, fmt.Errorf("%w: base sampler length %d invalid", errs.ErrInvalidState, baseLen)
	}
	if int64(len(lengths)) != baseLen {
		return nil, fmt.Errorf("%w: lengths count %d does not match sampler length %d", errs.ErrInvalidArgument, len(lengths), baseLen)
	}
	for position, length := range lengths {
		if length < 0 {
			return nil, fmt.Errorf("%w: length at position %d is negative: %d", errs.ErrInvalidArgument, position, length)
		}
	}
	grouped := &LengthGroupedSampler{
		base:    base,
		lengths: append([]int64(nil), lengths...),
	}
	grouped.recomputeOrder()
	return grouped, nil
}

func (s *LengthGroupedSampler) recomputeOrder() {
	order := make([]int64, len(s.lengths))
	for i := range order {
		order[i] = int64(i)
	}
	sort.SliceStable(order, func(a, b int) bool {
		return s.lengths[order[a]] < s.lengths[order[b]]
	})
	s.order = order
}

// Len mengembalikan panjang epok sampler dasar. Sampler nil berpanjang nol.
func (s *LengthGroupedSampler) Len() int64 {
	if s == nil {
		return 0
	}
	return s.base.Len()
}

// Index memetakan posisi epok tergrup ke indeks dataset melalui sampler
// dasar pada posisi asal yang bersangkutan.
func (s *LengthGroupedSampler) Index(ctx context.Context, position int64) (int64, error) {
	if err := checkContext(ctx); err != nil {
		return 0, err
	}
	if s == nil {
		return 0, fmt.Errorf("%w: nil length grouped sampler", errs.ErrInvalidState)
	}
	if err := checkPosition(int64(len(s.order)), position, "grouped position"); err != nil {
		return 0, err
	}
	return s.base.Index(ctx, s.order[position])
}

var lengthGroupedMagic = [8]byte{'G', 'L', 'G', 'S', 'M', 'P', 'S', 'T'}

const lengthGroupedVersion uint32 = 1

// MarshalState menyandikan state sampler dasar (bila stateful) dan panjang
// per posisi. Sampler dasar non-stateful menghasilkan
// ErrUnsupportedOperation.
func (s *LengthGroupedSampler) MarshalState() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil length grouped sampler", errs.ErrInvalidState)
	}
	stateful, ok := s.base.(StatefulSampler)
	if !ok {
		return nil, fmt.Errorf("%w: base sampler does not implement StatefulSampler", errs.ErrUnsupportedOperation)
	}
	baseState, err := stateful.MarshalState()
	if err != nil {
		return nil, err
	}
	out := make([]byte, 0, 16+len(baseState)+len(s.lengths)*binary.MaxVarintLen64)
	out = append(out, lengthGroupedMagic[:]...)
	var word [4]byte
	binary.LittleEndian.PutUint32(word[:], lengthGroupedVersion)
	out = append(out, word[:]...)
	out = binary.AppendUvarint(out, uint64(len(baseState)))
	out = append(out, baseState...)
	out = binary.AppendUvarint(out, uint64(len(s.lengths)))
	for _, length := range s.lengths {
		out = binary.AppendUvarint(out, uint64(length))
	}
	return out, nil
}

// UnmarshalState memulihkan urutan tergrup dari state terenkode. Semua
// validasi (struktur, jumlah panjang, state dasar) selesai sebelum
// sampler dasar atau urutan diubah.
func (s *LengthGroupedSampler) UnmarshalState(data []byte) error {
	if s == nil {
		return fmt.Errorf("%w: nil length grouped sampler", errs.ErrInvalidState)
	}
	stateful, ok := s.base.(StatefulSampler)
	if !ok {
		return fmt.Errorf("%w: base sampler does not implement StatefulSampler", errs.ErrUnsupportedOperation)
	}
	const headerLen = 8 + 4
	if len(data) < headerLen {
		return fmt.Errorf("%w: grouped sampler state size %d too small", errs.ErrInvalidSerialization, len(data))
	}
	for i, b := range lengthGroupedMagic {
		if data[i] != b {
			return fmt.Errorf("%w: invalid grouped sampler state magic", errs.ErrInvalidSerialization)
		}
	}
	if version := binary.LittleEndian.Uint32(data[8:]); version != lengthGroupedVersion {
		return fmt.Errorf("%w: grouped sampler state version %d", errs.ErrUnsupportedSerializationVersion, version)
	}
	offset := headerLen
	baseLen, n := binary.Uvarint(data[offset:])
	if n <= 0 {
		return fmt.Errorf("%w: truncated grouped sampler base state length", errs.ErrInvalidSerialization)
	}
	offset += n
	if baseLen > uint64(len(data)-offset) {
		return fmt.Errorf("%w: grouped sampler base state length %d exceeds payload", errs.ErrInvalidSerialization, baseLen)
	}
	baseState := data[offset : offset+int(baseLen)]
	offset += int(baseLen)
	count, n := binary.Uvarint(data[offset:])
	if n <= 0 {
		return fmt.Errorf("%w: truncated grouped sampler lengths count", errs.ErrInvalidSerialization)
	}
	offset += n
	if count != uint64(s.base.Len()) {
		return fmt.Errorf("%w: grouped sampler lengths count %d does not match sampler length %d", errs.ErrInvalidState, count, s.base.Len())
	}
	lengths := make([]int64, count)
	for i := range lengths {
		value, m := binary.Uvarint(data[offset:])
		if m <= 0 {
			return fmt.Errorf("%w: truncated grouped sampler lengths", errs.ErrInvalidSerialization)
		}
		if value > math.MaxInt64 {
			return fmt.Errorf("%w: grouped sampler length %d tidak dapat direpresentasikan sebagai int64", errs.ErrInvalidSerialization, value)
		}
		lengths[i] = int64(value)
		offset += m
	}
	if offset != len(data) {
		return fmt.Errorf("%w: grouped sampler state has %d trailing bytes", errs.ErrInvalidSerialization, len(data)-offset)
	}
	if err := stateful.UnmarshalState(baseState); err != nil {
		return err
	}
	s.lengths = lengths
	s.recomputeOrder()
	return nil
}
