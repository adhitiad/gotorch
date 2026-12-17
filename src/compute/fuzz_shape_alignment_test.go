package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// FuzzMetadataArithmetic menguji aritmetika shape (produk dimensi dan
// perhitungan byte) terhadap referensi int64 sederhana: shape yang diterima
// harus punya Numel tepat, RequiredBytes = Numel*elemen atau error overflow,
// dan tidak pernah panic.
func FuzzMetadataArithmetic(f *testing.F) {
	f.Add(uint32(2), uint32(3), uint32(4))
	f.Add(uint32(0), uint32(7), uint32(1))
	f.Add(uint32(1<<20), uint32(1<<20), uint32(1<<20))
	f.Add(uint32(math.MaxUint32), uint32(math.MaxUint32), uint32(2))
	f.Fuzz(func(t *testing.T, d0, d1, d2 uint32) {
		dims := []int64{int64(d0), int64(d1), int64(d2)}
		sh, err := shape.New(dims...)
		if err != nil {
			// Ditolak (overflow/negatif): kontrak aman, tidak panic.
			return
		}
		meta, err := tensor.NewMetadata(dtype.Float32, sh)
		if err != nil {
			t.Fatalf("metadata menolak shape valid %v: %v", dims, err)
		}
		numel, err := meta.Numel()
		if err != nil {
			t.Fatalf("Numel error untuk shape valid %v: %v", dims, err)
		}
		want := dims[0] * dims[1] * dims[2] // aman: shape.New sudah menerima produk ini
		if numel != want {
			t.Fatalf("Numel(%v) = %d, want %d", dims, numel, want)
		}
		required, err := meta.RequiredBytes()
		if want > math.MaxInt64/4 {
			if err == nil {
				t.Fatalf("RequiredBytes(%v) = %d, want overflow error", dims, required)
			}
			return
		}
		if err != nil || required != want*4 {
			t.Fatalf("RequiredBytes(%v) = %d, %v; want %d", dims, required, err, want*4)
		}
	})
}

// FuzzArgumentValidation menguji validasi rentang storage: Argument.Validate
// harus menerima tepat ketika offset+span muat, menolak sebaliknya, dan tidak
// pernah panic untuk kombinasi acak.
func FuzzArgumentValidation(f *testing.F) {
	f.Add(uint16(4), uint16(1), uint32(0), uint32(8))
	f.Add(uint16(64), uint16(2), uint32(3), uint32(1))
	f.Fuzz(func(t *testing.T, nSel, dimSel uint16, offsetSel, extraSel uint32) {
		count := int64(nSel%256) + 1
		dims := []int64{count}
		sh, err := shape.New(dims...)
		if err != nil {
			return
		}
		meta, err := tensor.NewMetadata(dtype.Float32, sh)
		if err != nil {
			return
		}
		need, err := meta.RequiredBytes()
		if err != nil {
			return
		}
		extra := int64(extraSel % 64)
		storageSize := need + extra
		backing, err := storage.NewHeapAllocator().Allocate(context.Background(), storageSize)
		if err != nil {
			return
		}
		defer backing.Release()
		offset := int64(offsetSel) % (storageSize + 1)
		arg := Argument{Metadata: meta, Storage: backing, Offset: offset}
		err = arg.Validate()
		want := offset+need <= storageSize
		if (err == nil) != want {
			t.Fatalf("Validate(n=%d offset=%d need=%d size=%d) err=%v, want accept=%v",
				count, offset, need, storageSize, err, want)
		}
	})
}
