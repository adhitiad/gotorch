package data

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/errs"
)

// Komposisi dataset di file ini bersifat lazy: konstruktor tidak membaca
// sampel (pengecualian FilteredDataset yang memindai indeks induk sekali),
// At mendelegasikan ke dataset anak, dan Close menutup semua anak.
// Semua tipe immutable setelah konstruksi sehingga At aman bersamaan
// sejauh anak-anaknya aman; Close tidak boleh bersamaan dengan At.

func datasetLengths(children []Dataset, kind string) ([]int64, int64, error) {
	if len(children) == 0 {
		return nil, 0, fmt.Errorf("%w: %s requires at least one child dataset", errs.ErrInvalidArgument, kind)
	}
	lengths := make([]int64, len(children))
	var total int64
	for i, child := range children {
		if isNil(child) {
			return nil, 0, fmt.Errorf("%w: %s child %d is nil", errs.ErrInvalidArgument, kind, i)
		}
		length := child.Len()
		if length < 0 {
			return nil, 0, fmt.Errorf("%w: %s child %d length %d invalid", errs.ErrInvalidState, kind, i, length)
		}
		if total > math.MaxInt64-length {
			return nil, 0, fmt.Errorf("%w: %s total length overflows int64", errs.ErrInvalidArgument, kind)
		}
		lengths[i] = length
		total += length
	}
	return lengths, total, nil
}

func closeDatasets(children []Dataset) error {
	var combined error
	for _, child := range children {
		if err := child.Close(); err != nil {
			combined = errors.Join(combined, err)
		}
	}
	return combined
}

func childIdentityParts(children []Dataset) []string {
	parts := make([]string, len(children))
	for i, child := range children {
		parts[i] = DatasetIdentityOf(child).String()
	}
	return parts
}

// ConcatDataset menggabungkan beberapa dataset anak secara berurutan.
// Len adalah jumlah panjang semua anak.
type ConcatDataset struct {
	children []Dataset
	starts   []int64
	total    int64
	identity DatasetIdentity
	closed   atomic.Bool
}

var _ RandomAccessDataset = (*ConcatDataset)(nil)
var _ ShardAwareDataset = (*ConcatDataset)(nil)
var _ IdentifiedDataset = (*ConcatDataset)(nil)

// NewConcatDataset membentuk dataset gabungan. Konstruktor hanya membaca
// Len setiap anak; tidak ada sampel yang dimuat.
func NewConcatDataset(children []Dataset) (*ConcatDataset, error) {
	lengths, total, err := datasetLengths(children, "concat dataset")
	if err != nil {
		return nil, err
	}
	starts := make([]int64, len(children))
	running := int64(0)
	for i, length := range lengths {
		starts[i] = running
		running += length
	}
	copied := append([]Dataset(nil), children...)
	return &ConcatDataset{
		children: copied,
		starts:   starts,
		total:    total,
		identity: DatasetIdentity{Name: "concat", Version: deriveIdentityVersion(childIdentityParts(copied)...)},
	}, nil
}

// Len mengembalikan total panjang semua anak. Dataset nil berpanjang nol.
func (d *ConcatDataset) Len() int64 {
	if d == nil {
		return 0
	}
	return d.total
}

// At membaca sampel dari anak yang memuat posisi tersebut.
func (d *ConcatDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if d == nil {
		return Sample{}, fmt.Errorf("%w: nil concat dataset", errs.ErrInvalidState)
	}
	if d.closed.Load() {
		return Sample{}, fmt.Errorf("%w: concat dataset closed", errs.ErrInvalidState)
	}
	if err := checkPosition(d.total, index, "concat index"); err != nil {
		return Sample{}, err
	}
	child := sort.Search(len(d.starts), func(i int) bool { return d.starts[i] > index }) - 1
	return d.children[child].At(ctx, index-d.starts[child])
}

// Close menutup semua dataset anak. Pemanggilan berulang tidak melakukan apa-apa.
func (d *ConcatDataset) Close() error {
	if d == nil {
		return fmt.Errorf("%w: nil concat dataset", errs.ErrInvalidState)
	}
	if d.closed.Swap(true) {
		return nil
	}
	return closeDatasets(d.children)
}

// NumShards mengembalikan jumlah dataset anak (satu shard per anak).
func (d *ConcatDataset) NumShards() int {
	if d == nil {
		return 0
	}
	return len(d.children)
}

// OpenShard mengembalikan dataset anak pada indeks shard. Shard adalah
// anak itu sendiri (kepemilikan dibagi dengan concat): menutup shard
// menutupnya juga untuk concat.
func (d *ConcatDataset) OpenShard(ctx context.Context, shard int) (Dataset, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if d == nil {
		return nil, fmt.Errorf("%w: nil concat dataset", errs.ErrInvalidState)
	}
	if d.closed.Load() {
		return nil, fmt.Errorf("%w: concat dataset closed", errs.ErrInvalidState)
	}
	if shard < 0 || shard >= len(d.children) {
		return nil, fmt.Errorf("%w: shard %d outside [0,%d)", errs.ErrOutOfBounds, shard, len(d.children))
	}
	return d.children[shard], nil
}

// DatasetIdentity mengembalikan identitas turunan gabungan.
func (d *ConcatDataset) DatasetIdentity() DatasetIdentity {
	if d == nil {
		return DatasetIdentity{}
	}
	return d.identity
}

// SubsetDataset adalah pandangan atas subset posisi induk yang eksplisit
// (duplikat diizinkan). Indeks divalidasi terhadap Len induk saat konstruksi.
type SubsetDataset struct {
	parent   Dataset
	indices  []int64
	identity DatasetIdentity
	closed   atomic.Bool
}

var _ RandomAccessDataset = (*SubsetDataset)(nil)
var _ IdentifiedDataset = (*SubsetDataset)(nil)

// NewSubsetDataset membentuk subset dari indeks posisi induk.
func NewSubsetDataset(parent Dataset, indices []int64) (*SubsetDataset, error) {
	if isNil(parent) {
		return nil, fmt.Errorf("%w: nil parent dataset", errs.ErrInvalidArgument)
	}
	parentLen := parent.Len()
	if parentLen < 0 {
		return nil, fmt.Errorf("%w: parent dataset length %d invalid", errs.ErrInvalidState, parentLen)
	}
	copied := append([]int64(nil), indices...)
	for position, index := range copied {
		if index < 0 || index >= parentLen {
			return nil, fmt.Errorf("%w: subset index at position %d outside [0,%d): %d", errs.ErrInvalidArgument, position, parentLen, index)
		}
	}
	return &SubsetDataset{
		parent:   parent,
		indices:  copied,
		identity: DatasetIdentity{Name: "subset", Version: deriveIdentityVersion(DatasetIdentityOf(parent).String(), fmt.Sprint(copied))},
	}, nil
}

// Len mengembalikan jumlah posisi subset. Dataset nil berpanjang nol.
func (d *SubsetDataset) Len() int64 {
	if d == nil {
		return 0
	}
	return int64(len(d.indices))
}

// At membaca sampel induk pada indeks subset posisi tersebut.
func (d *SubsetDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if d == nil {
		return Sample{}, fmt.Errorf("%w: nil subset dataset", errs.ErrInvalidState)
	}
	if d.closed.Load() {
		return Sample{}, fmt.Errorf("%w: subset dataset closed", errs.ErrInvalidState)
	}
	if err := checkPosition(int64(len(d.indices)), index, "subset index"); err != nil {
		return Sample{}, err
	}
	return d.parent.At(ctx, d.indices[index])
}

// Close menutup dataset induk. Pemanggilan berulang tidak melakukan apa-apa.
func (d *SubsetDataset) Close() error {
	if d == nil {
		return fmt.Errorf("%w: nil subset dataset", errs.ErrInvalidState)
	}
	if d.closed.Swap(true) {
		return nil
	}
	return d.parent.Close()
}

// DatasetIdentity mengembalikan identitas turunan subset.
func (d *SubsetDataset) DatasetIdentity() DatasetIdentity {
	if d == nil {
		return DatasetIdentity{}
	}
	return d.identity
}

// FilterPredicate memutuskan apakah sampel induk pada posisi tertentu
// dipertahankan dalam FilteredDataset.
type FilterPredicate func(ctx context.Context, index int64, sample Sample) (bool, error)

// FilteredDataset adalah pandangan atas posisi induk yang lolos predikat.
// Konstruksi memindai induk tepat satu kali (sampel dibaca satu per satu
// dan hanya indeks yang dipertahankan yang disimpan), sehingga Len stabil
// untuk masa hidupnya.
type FilteredDataset struct {
	parent   Dataset
	kept     []int64
	identity DatasetIdentity
	closed   atomic.Bool
}

var _ RandomAccessDataset = (*FilteredDataset)(nil)
var _ IdentifiedDataset = (*FilteredDataset)(nil)

// NewFilteredDataset memindai induk dengan predikat dan menyimpan indeks
// yang dipertahankan.
func NewFilteredDataset(ctx context.Context, parent Dataset, predicate FilterPredicate) (*FilteredDataset, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if isNil(parent) {
		return nil, fmt.Errorf("%w: nil parent dataset", errs.ErrInvalidArgument)
	}
	if predicate == nil {
		return nil, fmt.Errorf("%w: nil filter predicate", errs.ErrInvalidArgument)
	}
	parentLen := parent.Len()
	if parentLen < 0 {
		return nil, fmt.Errorf("%w: parent dataset length %d invalid", errs.ErrInvalidState, parentLen)
	}
	kept := make([]int64, 0)
	for index := int64(0); index < parentLen; index++ {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		sample, err := parent.At(ctx, index)
		if err != nil {
			return nil, fmt.Errorf("%w: filter scan index %d", err, index)
		}
		keep, err := predicate(ctx, index, sample)
		if err != nil {
			return nil, fmt.Errorf("%w: filter predicate index %d", err, index)
		}
		if keep {
			kept = append(kept, index)
		}
	}
	return &FilteredDataset{
		parent:   parent,
		kept:     kept,
		identity: DatasetIdentity{Name: "filter", Version: deriveIdentityVersion(DatasetIdentityOf(parent).String(), fmt.Sprint(kept))},
	}, nil
}

// Len mengembalikan jumlah posisi yang dipertahankan. Dataset nil berpanjang nol.
func (d *FilteredDataset) Len() int64 {
	if d == nil {
		return 0
	}
	return int64(len(d.kept))
}

// At membaca sampel induk yang dipertahankan pada urutan hasil filter.
func (d *FilteredDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if d == nil {
		return Sample{}, fmt.Errorf("%w: nil filtered dataset", errs.ErrInvalidState)
	}
	if d.closed.Load() {
		return Sample{}, fmt.Errorf("%w: filtered dataset closed", errs.ErrInvalidState)
	}
	if err := checkPosition(int64(len(d.kept)), index, "filtered index"); err != nil {
		return Sample{}, err
	}
	return d.parent.At(ctx, d.kept[index])
}

// Close menutup dataset induk. Pemanggilan berulang tidak melakukan apa-apa.
func (d *FilteredDataset) Close() error {
	if d == nil {
		return fmt.Errorf("%w: nil filtered dataset", errs.ErrInvalidState)
	}
	if d.closed.Swap(true) {
		return nil
	}
	return d.parent.Close()
}

// DatasetIdentity mengembalikan identitas turunan filter.
func (d *FilteredDataset) DatasetIdentity() DatasetIdentity {
	if d == nil {
		return DatasetIdentity{}
	}
	return d.identity
}

// MappedDataset menerapkan Transform pada setiap pembacaan dari induk
// secara lazy: tidak ada sampel yang dimaterialisasi saat konstruksi.
type MappedDataset struct {
	parent    Dataset
	transform Transform
	identity  DatasetIdentity
	closed    atomic.Bool
}

var _ RandomAccessDataset = (*MappedDataset)(nil)
var _ IdentifiedDataset = (*MappedDataset)(nil)

// NewMappedDataset membentuk pandangan tertransformasi atas induk.
func NewMappedDataset(parent Dataset, transform Transform) (*MappedDataset, error) {
	if isNil(parent) {
		return nil, fmt.Errorf("%w: nil parent dataset", errs.ErrInvalidArgument)
	}
	if isNil(transform) {
		return nil, fmt.Errorf("%w: nil transform", errs.ErrInvalidArgument)
	}
	descriptorPart := "unversioned-transform"
	if descriptor, ok := DescriptorOf(transform); ok {
		descriptorPart = descriptor.Name + "@" + fmt.Sprint(descriptor.Version)
	}
	return &MappedDataset{
		parent:    parent,
		transform: transform,
		identity:  DatasetIdentity{Name: "map", Version: deriveIdentityVersion(DatasetIdentityOf(parent).String(), descriptorPart)},
	}, nil
}

// Len mengembalikan panjang induk. Dataset nil berpanjang nol.
func (d *MappedDataset) Len() int64 {
	if d == nil {
		return 0
	}
	return d.parent.Len()
}

// At membaca sampel induk lalu menerapkan transform.
func (d *MappedDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if d == nil {
		return Sample{}, fmt.Errorf("%w: nil mapped dataset", errs.ErrInvalidState)
	}
	if d.closed.Load() {
		return Sample{}, fmt.Errorf("%w: mapped dataset closed", errs.ErrInvalidState)
	}
	sample, err := d.parent.At(ctx, index)
	if err != nil {
		return Sample{}, err
	}
	return d.transform.Apply(ctx, sample)
}

// Close menutup dataset induk. Pemanggilan berulang tidak melakukan apa-apa.
func (d *MappedDataset) Close() error {
	if d == nil {
		return fmt.Errorf("%w: nil mapped dataset", errs.ErrInvalidState)
	}
	if d.closed.Swap(true) {
		return nil
	}
	return d.parent.Close()
}

// DatasetIdentity mengembalikan identitas turunan map.
func (d *MappedDataset) DatasetIdentity() DatasetIdentity {
	if d == nil {
		return DatasetIdentity{}
	}
	return d.identity
}

// InterleaveDataset menyelang-seling anak-anak secara round-robin: satu
// sampel dari setiap anak per putaran sampai anak habis. Konstruksi
// mematerialisasi hanya tabel indeks (anak, offset) per posisi, bukan sampel.
type InterleaveDataset struct {
	children []Dataset
	childOf  []int64
	offsetOf []int64
	identity DatasetIdentity
	closed   atomic.Bool
}

var _ RandomAccessDataset = (*InterleaveDataset)(nil)
var _ IdentifiedDataset = (*InterleaveDataset)(nil)

// NewInterleaveDataset membentuk dataset selang-seling dari anak-anak.
func NewInterleaveDataset(children []Dataset) (*InterleaveDataset, error) {
	lengths, total, err := datasetLengths(children, "interleave dataset")
	if err != nil {
		return nil, err
	}
	copied := append([]Dataset(nil), children...)
	var maxLen int64
	for _, length := range lengths {
		if length > maxLen {
			maxLen = length
		}
	}
	childOf := make([]int64, 0, total)
	offsetOf := make([]int64, 0, total)
	for round := int64(0); round < maxLen; round++ {
		for child, length := range lengths {
			if round < length {
				childOf = append(childOf, int64(child))
				offsetOf = append(offsetOf, round)
			}
		}
	}
	return &InterleaveDataset{
		children: copied,
		childOf:  childOf,
		offsetOf: offsetOf,
		identity: DatasetIdentity{Name: "interleave", Version: deriveIdentityVersion(childIdentityParts(copied)...)},
	}, nil
}

// Len mengembalikan jumlah semua anak. Dataset nil berpanjang nol.
func (d *InterleaveDataset) Len() int64 {
	if d == nil {
		return 0
	}
	return int64(len(d.childOf))
}

// At membaca sampel pada posisi selang-seling tersebut.
func (d *InterleaveDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if d == nil {
		return Sample{}, fmt.Errorf("%w: nil interleave dataset", errs.ErrInvalidState)
	}
	if d.closed.Load() {
		return Sample{}, fmt.Errorf("%w: interleave dataset closed", errs.ErrInvalidState)
	}
	if err := checkPosition(int64(len(d.childOf)), index, "interleave index"); err != nil {
		return Sample{}, err
	}
	child := d.childOf[index]
	return d.children[child].At(ctx, d.offsetOf[index])
}

// Close menutup semua dataset anak. Pemanggilan berulang tidak melakukan apa-apa.
func (d *InterleaveDataset) Close() error {
	if d == nil {
		return fmt.Errorf("%w: nil interleave dataset", errs.ErrInvalidState)
	}
	if d.closed.Swap(true) {
		return nil
	}
	return closeDatasets(d.children)
}

// DatasetIdentity mengembalikan identitas turunan interleave.
func (d *InterleaveDataset) DatasetIdentity() DatasetIdentity {
	if d == nil {
		return DatasetIdentity{}
	}
	return d.identity
}

// RepeatedDataset mengulang seluruh induk sebanyak times kali secara
// berurutan. Durasi ulangan dibatasi oleh konstruktor (times > 0).
type RepeatedDataset struct {
	parent   Dataset
	times    int64
	total    int64
	identity DatasetIdentity
	closed   atomic.Bool
}

var _ RandomAccessDataset = (*RepeatedDataset)(nil)
var _ IdentifiedDataset = (*RepeatedDataset)(nil)

// NewRepeatedDataset membentuk dataset ulangan berbatas.
func NewRepeatedDataset(parent Dataset, times int64) (*RepeatedDataset, error) {
	if isNil(parent) {
		return nil, fmt.Errorf("%w: nil parent dataset", errs.ErrInvalidArgument)
	}
	if times <= 0 {
		return nil, fmt.Errorf("%w: repeat times must be positive, got %d", errs.ErrInvalidArgument, times)
	}
	parentLen := parent.Len()
	if parentLen < 0 {
		return nil, fmt.Errorf("%w: parent dataset length %d invalid", errs.ErrInvalidState, parentLen)
	}
	if parentLen > 0 && times > math.MaxInt64/parentLen {
		return nil, fmt.Errorf("%w: repeated length overflows int64", errs.ErrInvalidArgument)
	}
	return &RepeatedDataset{
		parent:   parent,
		times:    times,
		total:    parentLen * times,
		identity: DatasetIdentity{Name: "repeat", Version: deriveIdentityVersion(DatasetIdentityOf(parent).String(), fmt.Sprintf("x%d", times))},
	}, nil
}

// Len mengembalikan panjang induk dikali jumlah ulangan. Dataset nil berpanjang nol.
func (d *RepeatedDataset) Len() int64 {
	if d == nil {
		return 0
	}
	return d.total
}

// At membaca sampel induk pada posisi modulo panjang induk.
func (d *RepeatedDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if d == nil {
		return Sample{}, fmt.Errorf("%w: nil repeated dataset", errs.ErrInvalidState)
	}
	if d.closed.Load() {
		return Sample{}, fmt.Errorf("%w: repeated dataset closed", errs.ErrInvalidState)
	}
	if err := checkPosition(d.total, index, "repeated index"); err != nil {
		return Sample{}, err
	}
	return d.parent.At(ctx, index%d.parent.Len())
}

// Close menutup dataset induk. Pemanggilan berulang tidak melakukan apa-apa.
func (d *RepeatedDataset) Close() error {
	if d == nil {
		return fmt.Errorf("%w: nil repeated dataset", errs.ErrInvalidState)
	}
	if d.closed.Swap(true) {
		return nil
	}
	return d.parent.Close()
}

// DatasetIdentity mengembalikan identitas turunan repeat.
func (d *RepeatedDataset) DatasetIdentity() DatasetIdentity {
	if d == nil {
		return DatasetIdentity{}
	}
	return d.identity
}
