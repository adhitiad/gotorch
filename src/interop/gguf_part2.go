package interop

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// Alignment mengembalikan alignment data tensor yang berlaku.
func (f *GGUFFile) Alignment() uint32 {
	if f == nil {
		return 0
	}
	return f.alignment
}

// MetadataKeys mengembalikan kunci metadata secara terurut.
func (f *GGUFFile) MetadataKeys() []string {
	if f == nil {
		return nil
	}
	keys := make([]string, 0, len(f.metadata))
	for key := range f.metadata {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}

// Metadata mengembalikan salinan nilai metadata dan status keberadaannya.
func (f *GGUFFile) Metadata(key string) (GGUFValue, bool) {
	if f == nil {
		return GGUFValue{}, false
	}
	value, ok := f.metadata[key]
	if !ok {
		return GGUFValue{}, false
	}
	return value.clone(), true
}

// TensorNames mengembalikan nama tensor secara terurut.
func (f *GGUFFile) TensorNames() []string {
	if f == nil {
		return nil
	}
	names := make([]string, 0, len(f.tensors))
	for name := range f.tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// Size mengembalikan ukuran byte sumber GGUF, atau 0 bila tidak tersedia.
func (f *GGUFFile) Size() int64 {
	if f == nil || f.source == nil {
		return 0
	}
	size := f.source.Size()
	if size < 0 {
		return 0
	}
	return size
}

// Tensor mengembalikan deskriptor tensor dan status keberadaannya.
func (f *GGUFFile) Tensor(name string) (GGUFTensorInfo, bool) {
	if f == nil {
		return GGUFTensorInfo{}, false
	}
	info, ok := f.tensors[name]
	if !ok {
		return GGUFTensorInfo{}, false
	}
	info.Dimensions = append([]uint64(nil), info.Dimensions...)
	return info, true
}

// TensorBytes membaca wilayah byte mentah satu tensor dari sumber.
func (f *GGUFFile) TensorBytes(name string) ([]byte, error) {
	if f == nil || f.source == nil {
		return nil, fmt.Errorf("%w: nil GGUF file", errs.ErrInvalidArgument)
	}
	info, ok := f.tensors[name]
	if !ok {
		return nil, fmt.Errorf("%w: GGUF tensor %q", errs.ErrInvalidArgument, name)
	}
	data := make([]byte, info.ByteSize)
	if _, err := f.source.ReadAt(data, info.AbsoluteOffset); err != nil {
		return nil, fmt.Errorf("read GGUF tensor %q: %w", name, err)
	}
	return data, nil
}

// MappedTensorBytes mengembalikan view byte tensor tanpa salinan bila sumber
// mendukung pemetaan read-only (mis. mmap). View hanya valid selama file/source
// masih hidup dan tidak boleh dimutasi. Bila sumber tidak menyediakan view
// mapped yang aman, fungsi mengembalikan (nil, false, nil).
func (f *GGUFFile) MappedTensorBytes(name string) ([]byte, bool, error) {
	if f == nil || f.source == nil {
		return nil, false, fmt.Errorf("%w: nil GGUF file", errs.ErrInvalidArgument)
	}
	info, ok := f.tensors[name]
	if !ok {
		return nil, false, fmt.Errorf("%w: GGUF tensor %q", errs.ErrInvalidArgument, name)
	}
	mapped, ok := f.source.(interface{ Bytes() []byte })
	if !ok {
		return nil, false, nil
	}
	view := mapped.Bytes()
	if info.AbsoluteOffset < 0 || info.ByteSize < 0 {
		return nil, false, fmt.Errorf("%w: GGUF tensor %q has invalid range", errs.ErrInvalidArgument, name)
	}
	end := info.AbsoluteOffset + info.ByteSize
	if end < info.AbsoluteOffset || end > int64(len(view)) {
		return nil, false, fmt.Errorf("%w: GGUF tensor %q mapped range out of bounds", errs.ErrOutOfBounds, name)
	}
	return view[info.AbsoluteOffset:end], true, nil
}

// ReadTensorRow membaca satu baris tensor rank-2 (baris sepanjang
// Dimensions[0] elemen, dalam format packed apa adanya) ke dst tanpa
// menyalin seluruh tensor. dst harus berukuran minimal byte satu baris.
func (f *GGUFFile) ReadTensorRow(name string, row int64, dst []byte) error {
	if f == nil || f.source == nil {
		return fmt.Errorf("%w: nil GGUF file", errs.ErrInvalidArgument)
	}
	info, ok := f.tensors[name]
	if !ok {
		return fmt.Errorf("%w: GGUF tensor %q", errs.ErrInvalidArgument, name)
	}
	if len(info.Dimensions) != 2 {
		return fmt.Errorf("%w: GGUF tensor %q rank %d is not rank-2", errs.ErrInvalidArgument, name, len(info.Dimensions))
	}
	inSize := int64(info.Dimensions[0])
	outSize := int64(info.Dimensions[1])
	if row < 0 || row >= outSize {
		return fmt.Errorf("%w: GGUF tensor %q row %d out of range [0,%d)", errs.ErrOutOfBounds, name, row, outSize)
	}
	rowBytes, err := GGMLTensorBytes(info.Type, inSize)
	if err != nil {
		return err
	}
	if int64(len(dst)) < rowBytes {
		return fmt.Errorf("%w: GGUF tensor %q row buffer %d bytes, want at least %d", errs.ErrInvalidArgument, name, len(dst), rowBytes)
	}
	if rowBytes > 0 && row > (int64(^uint64(0)>>1))/rowBytes {
		return fmt.Errorf("%w: GGUF tensor %q row offset overflow", errs.ErrShapeOverflow, name)
	}
	offset := info.AbsoluteOffset + row*rowBytes
	n, err := f.source.ReadAt(dst[:rowBytes], offset)
	if err != nil {
		return fmt.Errorf("read GGUF tensor %q row %d: %w", name, row, err)
	}
	if int64(n) != rowBytes {
		return fmt.Errorf("%w: GGUF tensor %q row %d short read %d/%d", io.ErrUnexpectedEOF, name, row, n, rowBytes)
	}
	return nil
}

// TensorFloat32 mendekode satu tensor subset awal menjadi nilai float32.
func (f *GGUFFile) TensorFloat32(name string) ([]float32, error) {
	info, ok := f.Tensor(name)
	if !ok {
		return nil, fmt.Errorf("%w: GGUF tensor %q", errs.ErrInvalidArgument, name)
	}
	data, err := f.TensorBytes(name)
	if err != nil {
		return nil, err
	}
	return DequantizeGGMLTensor(info.Type, data, info.Elements)
}

// Close melepaskan sumber yang dimiliki parser file. Sumber yang diberikan
// pemanggil melalui ParseGGUF tidak ditutup oleh Close. Close aman
// dipanggil konkuren: tepat satu pemanggil menutup sumber dan menerima
// errornya; pemanggil lain menerima nil.
func (f *GGUFFile) Close() error {
	if f == nil {
		return nil
	}
	f.closeMu.Lock()
	closer := f.closer
	f.closer = nil
	f.closeMu.Unlock()
	if closer == nil {
		return nil
	}
	return closer.Close()
}

func ggufNumericUint64(value GGUFValue) (uint64, bool) {
	switch value.Type {
	case GGUFValueUint8, GGUFValueUint16, GGUFValueUint32, GGUFValueUint64:
		return value.UInt64, true
	case GGUFValueInt8, GGUFValueInt16, GGUFValueInt32, GGUFValueInt64:
		if value.Int64 < 0 {
			return 0, false
		}
		return uint64(value.Int64), true
	default:
		return 0, false
	}
}

func ggufAlignUp(value, alignment int64) (int64, bool) {
	if alignment <= 0 {
		return 0, true
	}
	remainder := value % alignment
	if remainder == 0 {
		return value, false
	}
	add := alignment - remainder
	if value > math.MaxInt64-add {
		return 0, true
	}
	return value + add, false
}

func ggufCheckedElements(dims []uint64, maxElements int64) (int64, error) {
	elements := int64(1)
	for _, dim := range dims {
		if dim == 0 {
			return 0, nil
		}
		if dim > uint64(maxElements) {
			return 0, &ResourceLimitError{Limit: "gguf_tensor_elements", Actual: saturatingInt64(dim), Allowed: maxElements}
		}
		d := int64(dim)
		if elements > maxElements/d {
			return 0, &ResourceLimitError{Limit: "gguf_tensor_elements", Actual: -1, Allowed: maxElements}
		}
		elements *= d
	}
	if len(dims) == 0 {
		return 1, nil
	}
	return elements, nil
}

type ggufCursor struct {
	source GGUFSource
	pos    int64
	size   int64
}

func (c *ggufCursor) readBytes(n int64) ([]byte, error) {
	if n < 0 || n > c.size-c.pos {
		return nil, fmt.Errorf("%w: GGUF data is truncated", errs.ErrInvalidSerialization)
	}
	data := make([]byte, n)
	if _, err := c.source.ReadAt(data, c.pos); err != nil {
		return nil, fmt.Errorf("%w: GGUF read at %d: %v", errs.ErrInvalidSerialization, c.pos, err)
	}
	c.pos += n
	return data, nil
}

func (c *ggufCursor) readUint32() (uint32, error) {
	data, err := c.readBytes(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(data), nil
}

func (c *ggufCursor) readUint64() (uint64, error) {
	data, err := c.readBytes(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(data), nil
}

func (c *ggufCursor) readUint64Count(label string, max int64) (int64, error) {
	value, err := c.readUint64()
	if err != nil {
		return 0, err
	}
	if value > uint64(max) {
		return 0, &ResourceLimitError{Limit: label, Actual: saturatingInt64(value), Allowed: max}
	}
	return int64(value), nil
}

func (c *ggufCursor) readString(limits GGUFLimits) (string, error) {
	length, err := c.readUint64()
	if err != nil {
		return "", err
	}
	if length > uint64(limits.MaxStringBytes) {
		return "", &ResourceLimitError{Limit: "gguf_string_bytes", Actual: saturatingInt64(length), Allowed: int64(limits.MaxStringBytes)}
	}
	data, err := c.readBytes(int64(length))
	if err != nil {
		return "", err
	}
	return string(data), nil
}

func (c *ggufCursor) readTensorDimensions(limits GGUFLimits) ([]uint64, error) {
	count, err := c.readUint32()
	if err != nil {
		return nil, err
	}
	if int64(count) > int64(limits.MaxDims) {
		return nil, &ResourceLimitError{Limit: "gguf_tensor_dims", Actual: int64(count), Allowed: int64(limits.MaxDims)}
	}
	dims := make([]uint64, count)
	for i := range dims {
		dims[i], err = c.readUint64()
		if err != nil {
			return nil, err
		}
	}
	return dims, nil
}

func (c *ggufCursor) readMetadataValue(limits GGUFLimits) (GGUFValue, error) {
	typeValue, err := c.readUint32()
	if err != nil {
		return GGUFValue{}, err
	}
	kind := GGUFValueType(typeValue)
	if !kind.valid() {
		return GGUFValue{}, fmt.Errorf("%w: GGUF metadata type %d is invalid", errs.ErrInvalidSerialization, typeValue)
	}
	if kind == GGUFValueArray {
		return c.readMetadataArray(limits)
	}
	return c.readMetadataScalar(kind, limits)
}

func (c *ggufCursor) readMetadataArray(limits GGUFLimits) (GGUFValue, error) {
	elementTypeValue, err := c.readUint32()
	if err != nil {
		return GGUFValue{}, err
	}
	elementKind := GGUFValueType(elementTypeValue)
	if !elementKind.valid() || elementKind == GGUFValueArray {
		return GGUFValue{}, fmt.Errorf("%w: GGUF array element type %d is invalid", errs.ErrInvalidSerialization, elementTypeValue)
	}
	count, err := c.readUint64Count("gguf_array_elements", limits.MaxArrayElements)
	if err != nil {
		return GGUFValue{}, err
	}
	if minElemBytes := ggufMinScalarBytes(elementKind); minElemBytes > 0 && count > (c.size-c.pos)/minElemBytes {
		return GGUFValue{}, fmt.Errorf("%w: GGUF array is truncated", errs.ErrInvalidSerialization)
	}
	values := make([]GGUFValue, count)
	for i := range values {
		values[i], err = c.readMetadataScalar(elementKind, limits)
		if err != nil {
			return GGUFValue{}, err
		}
	}
	return GGUFValue{Type: GGUFValueArray, Array: values}, nil
}
