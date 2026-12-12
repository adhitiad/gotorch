package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// checkedFloat32Count mengalikan dua dimensi output dengan pemeriksaan
// overflow dan batas backing store kanonik (storage.MaxAllocationBytes)
// sebelum slice output dibuat. Tanpa penjaga ini, amplifikasi m*n dari
// operand kecil dapat memicu panic makeslice/OOM fatal sebelum
// tensor.From/NewTensor sempat menolak ukuran dengan error bersih.
func checkedFloat32Count(a, b int64, op string) (int, error) {
	if a < 0 || b < 0 {
		return 0, fmt.Errorf("%w: %s dimensions must not be negative: %d x %d", errs.ErrInvalidArgument, op, a, b)
	}
	const maxElems = storage.MaxAllocationBytes / 4
	if a > 0 && b > maxElems/a {
		return 0, fmt.Errorf("%w: %s output %d x %d elements exceeds limit %d", errs.ErrResourceExhausted, op, a, b, maxElems)
	}
	return int(a * b), nil
}

// checkedBlockedNumel menghitung produk dimensi tensor blocked dengan
// pemeriksaan dimensi negatif dan overflow, untuk struct publik hasil
// deserialisasi yang Dims-nya dikendalikan produser.
func checkedBlockedNumel(dims []int64) (int64, error) {
	numel := int64(1)
	for _, d := range dims {
		if d < 0 {
			return 0, fmt.Errorf("%w: blocked tensor dimension must not be negative, got %d", errs.ErrInvalidArgument, d)
		}
		if d == 0 {
			numel = 0
			continue
		}
		if numel != 0 && d > math.MaxInt64/numel {
			return 0, fmt.Errorf("%w: blocked tensor element count overflows int64", errs.ErrShapeOverflow)
		}
		numel *= d
	}
	return numel, nil
}

// blockedCeilBlocks menghitung ceil(numel/blockSize) tanpa overflow
// penjumlahan pada numel yang mendekati MaxInt64.
func blockedCeilBlocks(numel, blockSize int64) int64 {
	if numel <= 0 || blockSize <= 0 {
		return 0
	}
	return (numel-1)/blockSize + 1
}

// saturatingBlockedNumel adalah Numel() publik yang tidak pernah wrap
// negatif: overflow dijenuhkan ke MaxInt64 dan dimensi negatif menjadi
// 0, sehingga pemeriksaan panjang di pemanggil gagal aman. Jalur decode
// tetap memakai checkedBlockedNumel untuk error eksplisit.
func saturatingBlockedNumel(dims []int64) int64 {
	numel := int64(1)
	for _, d := range dims {
		if d < 0 {
			return 0
		}
		if d == 0 {
			numel = 0
			continue
		}
		if numel != 0 && d > math.MaxInt64/numel {
			return math.MaxInt64
		}
		numel *= d
	}
	return numel
}
