package data

import (
	"context"
	"fmt"
	"math"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/errs"
)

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
