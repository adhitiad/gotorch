package interop

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

// decodeTypedPayload mendekode payload mentah satu tensor sesuai dtype,
// byte order, dan bentuk yang dinyatakan produser, menjadi tensor owned
// pemanggil (wajib ditutup pemanggil). Tidak ada konversi dtype diam-diam:
// dtype hasil persis dtype payload. Bila fortran true, urutan elemen
// berkas adalah kolom-mayor (dimensi 0 tercepat) dan nilai disusun ulang
// ke tensor logis C-contiguous dengan bentuk yang sama.
//
// Payload harus berukuran tepat numel*ukuran-elemen; overflow ukuran dan
// bentuk tidak valid ditolak sebelum alokasi hasil.
func decodeTypedPayload(target dtype.DType, order binary.ByteOrder, dims []int64, payload []byte, fortran bool) (*tensor.Tensor, error) {
	if order == nil {
		return nil, fmt.Errorf("%w: tensor payload byte order is required", errs.ErrInvalidArgument)
	}
	meta, err := shape.New(dims...)
	if err != nil {
		return nil, err
	}
	numel, err := meta.Numel()
	if err != nil {
		return nil, err
	}
	want, err := checkedSafetensorsBytes(numel, target)
	if err != nil {
		return nil, err
	}
	if int64(len(payload)) != want {
		return nil, fmt.Errorf("%w: tensor payload is %d bytes, want %d", errs.ErrInvalidSerialization, len(payload), want)
	}
	switch target {
	case dtype.Bool:
		values := make([]bool, numel)
		for i := range values {
			b := payload[i]
			if b > 1 {
				return nil, fmt.Errorf("%w: bool payload byte %d at element %d is invalid", errs.ErrInvalidSerialization, b, i)
			}
			values[i] = b == 1
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Int8:
		values := make([]int8, numel)
		for i := range values {
			values[i] = int8(payload[i])
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Uint8:
		values := make([]uint8, numel)
		copy(values, payload)
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Int16:
		values := make([]int16, numel)
		for i := range values {
			values[i] = int16(order.Uint16(payload[i*2:]))
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Uint16:
		values := make([]uint16, numel)
		for i := range values {
			values[i] = order.Uint16(payload[i*2:])
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Int32:
		values := make([]int32, numel)
		for i := range values {
			values[i] = int32(order.Uint32(payload[i*4:]))
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Uint32:
		values := make([]uint32, numel)
		for i := range values {
			values[i] = order.Uint32(payload[i*4:])
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Int64:
		values := make([]int64, numel)
		for i := range values {
			values[i] = int64(order.Uint64(payload[i*8:]))
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Uint64:
		values := make([]uint64, numel)
		for i := range values {
			values[i] = order.Uint64(payload[i*8:])
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Float16:
		values := make([]tensor.Float16Bits, numel)
		for i := range values {
			values[i] = tensor.Float16Bits(order.Uint16(payload[i*2:]))
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.BFloat16:
		values := make([]tensor.BFloat16Bits, numel)
		for i := range values {
			values[i] = tensor.BFloat16Bits(order.Uint16(payload[i*2:]))
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Float32:
		values := make([]float32, numel)
		for i := range values {
			values[i] = math.Float32frombits(order.Uint32(payload[i*4:]))
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Float64:
		values := make([]float64, numel)
		for i := range values {
			values[i] = math.Float64frombits(order.Uint64(payload[i*8:]))
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Complex64:
		values := make([]complex64, numel)
		for i := range values {
			off := i * 8
			values[i] = complex(
				math.Float32frombits(order.Uint32(payload[off:])),
				math.Float32frombits(order.Uint32(payload[off+4:])),
			)
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	case dtype.Complex128:
		values := make([]complex128, numel)
		for i := range values {
			off := i * 16
			values[i] = complex(
				math.Float64frombits(order.Uint64(payload[off:])),
				math.Float64frombits(order.Uint64(payload[off+8:])),
			)
		}
		return tensor.From(reorderFortranValues(values, dims, fortran), dims...)
	default:
		return nil, fmt.Errorf("%w: tensor payload dtype %s is not in the supported subset", errs.ErrUnsupportedDType, target)
	}
}

// reorderFortranValues menyusun ulang nilai berurutan-berkas Fortran
// (indeks 0 tercepat) menjadi urutan logis C (indeks terakhir tercepat)
// untuk bentuk yang sama. Rank <= 1 dan bentuk kosong tidak berubah.
func reorderFortranValues[T any](fileOrder []T, dims []int64, fortran bool) []T {
	if !fortran || len(dims) <= 1 {
		return fileOrder
	}
	strides := fortranStrides(dims)
	logical := make([]T, len(fileOrder))
	coords := make([]int64, len(dims))
	for flat := range logical {
		rem := int64(flat)
		for axis := len(dims) - 1; axis >= 0; axis-- {
			if dims[axis] == 0 {
				coords[axis] = 0
				continue
			}
			coords[axis] = rem % dims[axis]
			rem /= dims[axis]
		}
		var fileIndex int64
		for axis := range dims {
			fileIndex += coords[axis] * strides[axis]
		}
		logical[flat] = fileOrder[fileIndex]
	}
	return logical
}

// fortranStrides menghitung stride elemen urutan Fortran (dimensi 0
// tercepat) untuk bentuk yang sudah tervalidasi tidak negatif. Produk
// parsial tidak overflow karena numel bentuk sudah diperiksa pemanggil.
func fortranStrides(dims []int64) []int64 {
	strides := make([]int64, len(dims))
	var next int64 = 1
	for axis := range dims {
		strides[axis] = next
		next *= dims[axis]
	}
	return strides
}
