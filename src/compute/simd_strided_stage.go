//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// Staging strided tanpa alokasi per elemen: metadata (dims/strides) disalin
// sekali di luar loop, lalu elemen dibaca/ditulis lewat span storage pinjaman
// (bila tersedia) atau ReadAt/WriteAt dengan buffer tetap. Ini menggantikan
// readFloat/writeFloat per elemen yang menyalin metadata setiap panggilan.

func stageStridedFloat32(arg Argument, count int64, dst []float32) error {
	dims := arg.Metadata.Shape().Dims()
	strides := arg.Metadata.Strides()
	coords := make([]int64, len(dims))
	spanLen, err := arg.Metadata.RequiredBytes()
	if err != nil {
		return err
	}
	span, direct := directSpan(arg, spanLen)
	var raw [4]byte
	for i := int64(0); i < count; i++ {
		if err := linearToCoords(dims, i, coords); err != nil {
			return err
		}
		off := elementOffset(strides, coords) * 4
		if direct {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(span[off:]))
			continue
		}
		n, err := arg.Storage.ReadAt(raw[:], arg.Offset+off)
		if err != nil {
			return fmt.Errorf("SIMD input read: %w", err)
		}
		if n != len(raw) {
			return errs.ErrInvalidState
		}
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[:]))
	}
	return nil
}

func stageStridedFloat64(arg Argument, count int64, dst []float64) error {
	dims := arg.Metadata.Shape().Dims()
	strides := arg.Metadata.Strides()
	coords := make([]int64, len(dims))
	spanLen, err := arg.Metadata.RequiredBytes()
	if err != nil {
		return err
	}
	span, direct := directSpan(arg, spanLen)
	var raw [8]byte
	for i := int64(0); i < count; i++ {
		if err := linearToCoords(dims, i, coords); err != nil {
			return err
		}
		off := elementOffset(strides, coords) * 8
		if direct {
			dst[i] = math.Float64frombits(binary.LittleEndian.Uint64(span[off:]))
			continue
		}
		n, err := arg.Storage.ReadAt(raw[:], arg.Offset+off)
		if err != nil {
			return fmt.Errorf("SIMD input read: %w", err)
		}
		if n != len(raw) {
			return errs.ErrInvalidState
		}
		dst[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[:]))
	}
	return nil
}

func storeStridedFloat32(arg Argument, count int64, src []float32) error {
	dims := arg.Metadata.Shape().Dims()
	strides := arg.Metadata.Strides()
	coords := make([]int64, len(dims))
	spanLen, err := arg.Metadata.RequiredBytes()
	if err != nil {
		return err
	}
	span, direct := directSpan(arg, spanLen)
	var raw [4]byte
	for i := int64(0); i < count; i++ {
		if err := linearToCoords(dims, i, coords); err != nil {
			return err
		}
		off := elementOffset(strides, coords) * 4
		binary.LittleEndian.PutUint32(raw[:], math.Float32bits(src[i]))
		if direct {
			copy(span[off:off+4], raw[:])
			continue
		}
		n, err := arg.Storage.WriteAt(raw[:], arg.Offset+off)
		if err != nil {
			return fmt.Errorf("SIMD output write: %w", err)
		}
		if n != len(raw) {
			return errs.ErrInvalidState
		}
	}
	return nil
}

func storeStridedFloat64(arg Argument, count int64, src []float64) error {
	dims := arg.Metadata.Shape().Dims()
	strides := arg.Metadata.Strides()
	coords := make([]int64, len(dims))
	spanLen, err := arg.Metadata.RequiredBytes()
	if err != nil {
		return err
	}
	span, direct := directSpan(arg, spanLen)
	var raw [8]byte
	for i := int64(0); i < count; i++ {
		if err := linearToCoords(dims, i, coords); err != nil {
			return err
		}
		off := elementOffset(strides, coords) * 8
		binary.LittleEndian.PutUint64(raw[:], math.Float64bits(src[i]))
		if direct {
			copy(span[off:off+8], raw[:])
			continue
		}
		n, err := arg.Storage.WriteAt(raw[:], arg.Offset+off)
		if err != nil {
			return fmt.Errorf("SIMD output write: %w", err)
		}
		if n != len(raw) {
			return errs.ErrInvalidState
		}
	}
	return nil
}
