package nn

import (
	"encoding/binary"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// validateTensorCompatible memeriksa bahwa source dapat disalin ke target:
// keduanya tidak nil, dtype dan bentuk sama, dan dtype didukung penyalinan.
// Daftar dtype yang didukung harus selaras dengan switch pada assignTensor.
func validateTensorCompatible(target, source *tensor.Tensor) error {
	if target == nil || source == nil {
		return errs.ErrInvalidArgument
	}
	targetMeta, err := target.Metadata()
	if err != nil {
		return err
	}
	sourceMeta, err := source.Metadata()
	if err != nil {
		return err
	}
	if targetMeta.DType() != sourceMeta.DType() || !targetMeta.Shape().Equal(sourceMeta.Shape()) {
		return errs.ErrGradientShapeMismatch
	}
	switch targetMeta.DType() {
	case dtype.Bool, dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
		dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64,
		dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64,
		dtype.Complex64, dtype.Complex128:
		return nil
	default:
		return errs.ErrUnsupportedDType
	}
}

func assignTensor(target, source *tensor.Tensor) error {
	if err := validateTensorCompatible(target, source); err != nil {
		return err
	}
	targetMeta, err := target.Metadata()
	if err != nil {
		return err
	}
	switch targetMeta.DType() {
	case dtype.Bool:
		return copyTyped[bool](target, source)
	case dtype.Int8:
		return copyTyped[int8](target, source)
	case dtype.Int16:
		return copyTyped[int16](target, source)
	case dtype.Int32:
		return copyTyped[int32](target, source)
	case dtype.Int64:
		return copyTyped[int64](target, source)
	case dtype.Uint8:
		return copyTyped[uint8](target, source)
	case dtype.Uint16:
		return copyTyped[uint16](target, source)
	case dtype.Uint32:
		return copyTyped[uint32](target, source)
	case dtype.Uint64:
		return copyTyped[uint64](target, source)
	case dtype.Float16:
		return copyTyped[tensor.Float16Bits](target, source)
	case dtype.BFloat16:
		return copyTyped[tensor.BFloat16Bits](target, source)
	case dtype.Float32:
		return copyTyped[float32](target, source)
	case dtype.Float64:
		return copyTyped[float64](target, source)
	case dtype.Complex64:
		return copyTyped[complex64](target, source)
	case dtype.Complex128:
		return copyTyped[complex128](target, source)
	default:
		return errs.ErrUnsupportedDType
	}
}

func copyTyped[T tensor.Element](target, source *tensor.Tensor) error {
	values, err := tensor.Read[T](source)
	if err != nil {
		return err
	}
	return tensor.Write(target, values)
}

// readTypedValues membaca seluruh nilai tensor sesuai dtype-nya
// untuk snapshot rollback LoadStateDict.
func readTypedValues(t *tensor.Tensor) (any, error) {
	metadata, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	switch metadata.DType() {
	case dtype.Bool:
		return tensor.Read[bool](t)
	case dtype.Int8:
		return tensor.Read[int8](t)
	case dtype.Int16:
		return tensor.Read[int16](t)
	case dtype.Int32:
		return tensor.Read[int32](t)
	case dtype.Int64:
		return tensor.Read[int64](t)
	case dtype.Uint8:
		return tensor.Read[uint8](t)
	case dtype.Uint16:
		return tensor.Read[uint16](t)
	case dtype.Uint32:
		return tensor.Read[uint32](t)
	case dtype.Uint64:
		return tensor.Read[uint64](t)
	case dtype.Float16:
		return tensor.Read[tensor.Float16Bits](t)
	case dtype.BFloat16:
		return tensor.Read[tensor.BFloat16Bits](t)
	case dtype.Float32:
		return tensor.Read[float32](t)
	case dtype.Float64:
		return tensor.Read[float64](t)
	case dtype.Complex64:
		return tensor.Read[complex64](t)
	case dtype.Complex128:
		return tensor.Read[complex128](t)
	default:
		return nil, errs.ErrUnsupportedDType
	}
}

// writeTypedValues menulis kembali nilai snapshot dari
// readTypedValues ke target (rollback LoadStateDict).
func writeTypedValues(t *tensor.Tensor, values any) error {
	switch v := values.(type) {
	case []bool:
		return tensor.Write(t, v)
	case []int8:
		return tensor.Write(t, v)
	case []int16:
		return tensor.Write(t, v)
	case []int32:
		return tensor.Write(t, v)
	case []int64:
		return tensor.Write(t, v)
	case []uint8:
		return tensor.Write(t, v)
	case []uint16:
		return tensor.Write(t, v)
	case []uint32:
		return tensor.Write(t, v)
	case []uint64:
		return tensor.Write(t, v)
	case []tensor.Float16Bits:
		return tensor.Write(t, v)
	case []tensor.BFloat16Bits:
		return tensor.Write(t, v)
	case []float32:
		return tensor.Write(t, v)
	case []float64:
		return tensor.Write(t, v)
	case []complex64:
		return tensor.Write(t, v)
	case []complex128:
		return tensor.Write(t, v)
	default:
		return errs.ErrInvalidState
	}
}

func appendUint32(buffer []byte, value uint32) []byte {
	var encoded [4]byte
	binary.LittleEndian.PutUint32(encoded[:], value)
	return append(buffer, encoded[:]...)
}

func appendUint64(buffer []byte, value uint64) []byte {
	var encoded [8]byte
	binary.LittleEndian.PutUint64(encoded[:], value)
	return append(buffer, encoded[:]...)
}
