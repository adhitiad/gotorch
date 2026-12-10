package interop

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// GGUFLimits membatasi semua alokasi saat mengurai file GGUF yang tidak
// dipercaya. Parser hanya menerima subset versi yang dideklarasikan di
// bawah; tipe tensor di luar registry GGML awal ditolak secara eksplisit.
type GGUFLimits struct {
	MaxFileBytes      int64  `json:"max_file_bytes"`
	MaxMetadataCount  int    `json:"max_metadata_count"`
	MaxTensors        int    `json:"max_tensors"`
	MaxStringBytes    int    `json:"max_string_bytes"`
	MaxArrayElements  int64  `json:"max_array_elements"`
	MaxDims           int    `json:"max_dims"`
	MaxTensorElements int64  `json:"max_tensor_elements"`
	MaxAlignment      uint32 `json:"max_alignment"`
}

// DefaultGGUFLimits mengembalikan batas konservatif untuk file lokal.
//
// MaxTensorElements sengaja besar (1<<31): batas parser ini hanya
// memeriksa metadata, sedangkan payload tensor selalu divalidasi terhadap
// rentang byte file (MaxFileBytes) dengan aritmetika bebas overflow.
// Embedding checkpoint nyata melampaui 1<<26 (mis. vocab 151936 x hidden
// 896 = 136M elemen pada Qwen2.5-0.5B), dan alokasi materialisasi nyata
// dibatasi budget loader, bukan batas parser ini.
func DefaultGGUFLimits() GGUFLimits {
	return GGUFLimits{
		MaxFileBytes:      1 << 30,
		MaxMetadataCount:  4096,
		MaxTensors:        10000,
		MaxStringBytes:    1 << 16,
		MaxArrayElements:  1 << 20,
		MaxDims:           4,
		MaxTensorElements: 1 << 31,
		MaxAlignment:      4096,
	}
}

// Validate memeriksa bahwa semua batas GGUF positif dan konsisten.
func (l GGUFLimits) Validate() error {
	if l.MaxFileBytes <= 0 || l.MaxArrayElements <= 0 || l.MaxTensorElements <= 0 {
		return fmt.Errorf("%w: GGUF size limits must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxMetadataCount <= 0 || l.MaxTensors <= 0 || l.MaxStringBytes <= 0 || l.MaxDims <= 0 {
		return fmt.Errorf("%w: GGUF count limits must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxAlignment == 0 || l.MaxAlignment&(l.MaxAlignment-1) != 0 {
		return fmt.Errorf("%w: GGUF max alignment must be a power of two", errs.ErrInvalidArgument)
	}
	return nil
}

// GGUFSource adalah sumber yang dapat dibaca acak dengan ukuran yang
// diketahui (misalnya *io.SectionReader atau *bytes.Reader).
type GGUFSource interface {
	io.ReaderAt
	Size() int64
}

// GGUFValueType mengidentifikasi tipe nilai metadata GGUF versi 2/3.
type GGUFValueType uint32

const (
	GGUFValueUint8   GGUFValueType = 0
	GGUFValueInt8    GGUFValueType = 1
	GGUFValueUint16  GGUFValueType = 2
	GGUFValueInt16   GGUFValueType = 3
	GGUFValueUint32  GGUFValueType = 4
	GGUFValueInt32   GGUFValueType = 5
	GGUFValueFloat32 GGUFValueType = 6
	GGUFValueBool    GGUFValueType = 7
	GGUFValueString  GGUFValueType = 8
	GGUFValueArray   GGUFValueType = 9
	GGUFValueUint64  GGUFValueType = 10
	GGUFValueInt64   GGUFValueType = 11
	GGUFValueFloat64 GGUFValueType = 12
)

// String mengembalikan nama kanonik tipe nilai metadata.
func (t GGUFValueType) String() string {
	switch t {
	case GGUFValueUint8:
		return "uint8"
	case GGUFValueInt8:
		return "int8"
	case GGUFValueUint16:
		return "uint16"
	case GGUFValueInt16:
		return "int16"
	case GGUFValueUint32:
		return "uint32"
	case GGUFValueInt32:
		return "int32"
	case GGUFValueFloat32:
		return "float32"
	case GGUFValueBool:
		return "bool"
	case GGUFValueString:
		return "string"
	case GGUFValueArray:
		return "array"
	case GGUFValueUint64:
		return "uint64"
	case GGUFValueInt64:
		return "int64"
	case GGUFValueFloat64:
		return "float64"
	default:
		return fmt.Sprintf("gguf_value_type(%d)", uint32(t))
	}
}

func (t GGUFValueType) valid() bool {
	return t >= GGUFValueUint8 && t <= GGUFValueFloat64
}

// GGUFValue adalah satu nilai metadata yang sudah didekode dan divalidasi.
type GGUFValue struct {
	Type    GGUFValueType `json:"type"`
	Bool    bool          `json:"bool,omitempty"`
	UInt64  uint64        `json:"uint64,omitempty"`
	Int64   int64         `json:"int64,omitempty"`
	Float64 float64       `json:"float64,omitempty"`
	String  string        `json:"string,omitempty"`
	Array   []GGUFValue   `json:"array,omitempty"`
}

func (v GGUFValue) clone() GGUFValue {
	if v.Array != nil {
		copied := make([]GGUFValue, len(v.Array))
		for i, elem := range v.Array {
			copied[i] = elem.clone()
		}
		v.Array = copied
	}
	return v
}

// GGUFTensorInfo mendeskripsikan satu wilayah tensor dalam file GGUF.
// Dimensions adalah dimensi mentah seperti tersimpan dalam file (urutan
// GGUF, sumbu tercepat pertama); Elements adalah produk seluruh dimensi.
type GGUFTensorInfo struct {
	Name           string   `json:"name"`
	Dimensions     []uint64 `json:"dimensions"`
	Type           GGMLType `json:"type"`
	Offset         uint64   `json:"offset"`
	AbsoluteOffset int64    `json:"absolute_offset"`
	Elements       int64    `json:"elements"`
	ByteSize       int64    `json:"byte_size"`
}

// GGUFFile adalah hasil baca GGUF yang sudah tervalidasi. Parser tidak
// menyalin seluruh payload bobot; wilayah tensor dibaca sesuai permintaan
// melalui sumber ReaderAt yang diberikan pemanggil.
type GGUFFile struct {
	version   uint32
	alignment uint32
	metadata  map[string]GGUFValue
	tensors   map[string]GGUFTensorInfo
	source    GGUFSource
	closer    io.Closer
	limits    GGUFLimits
}

const (
	ggufMinVersion    = 2
	ggufMaxVersion    = 3
	ggufDefaultAlign  = 32
	ggufAlignmentKey  = "general.alignment"
	ggufSplitCountKey = "general.split.count"
)

// ParseGGUF mengurai header, metadata, dan deskriptor tensor GGUF versi 2/3
// dari sumber yang diberikan. File terpecah (split count != 1) dan tipe
// tensor di luar registry subset awal ditolak secara eksplisit.
func ParseGGUF(source GGUFSource, limits GGUFLimits) (*GGUFFile, error) {
	if source == nil {
		return nil, fmt.Errorf("%w: nil GGUF source", errs.ErrInvalidArgument)
	}
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	size := source.Size()
	if size < 0 {
		return nil, fmt.Errorf("%w: GGUF source size is negative", errs.ErrInvalidArgument)
	}
	if size > limits.MaxFileBytes {
		return nil, &ResourceLimitError{Limit: "gguf_file_bytes", Actual: size, Allowed: limits.MaxFileBytes}
	}
	cursor := &ggufCursor{source: source, size: size}
	magic, err := cursor.readBytes(4)
	if err != nil {
		return nil, err
	}
	if string(magic) != "GGUF" {
		return nil, fmt.Errorf("%w: GGUF magic is invalid", errs.ErrInvalidSerialization)
	}
	version, err := cursor.readUint32()
	if err != nil {
		return nil, err
	}
	if version < ggufMinVersion || version > ggufMaxVersion {
		return nil, fmt.Errorf("%w: GGUF version %d is outside supported range [%d,%d]", errs.ErrUnsupportedSerializationVersion, version, ggufMinVersion, ggufMaxVersion)
	}
	tensorCount, err := cursor.readUint64Count("gguf_tensor_count", int64(limits.MaxTensors))
	if err != nil {
		return nil, err
	}
	metadataCount, err := cursor.readUint64Count("gguf_metadata_count", int64(limits.MaxMetadataCount))
	if err != nil {
		return nil, err
	}
	metadata := make(map[string]GGUFValue, metadataCount)
	for i := int64(0); i < metadataCount; i++ {
		key, err := cursor.readString(limits)
		if err != nil {
			return nil, err
		}
		if _, duplicate := metadata[key]; duplicate {
			return nil, fmt.Errorf("%w: duplicate GGUF metadata key %q", errs.ErrInvalidSerialization, key)
		}
		value, err := cursor.readMetadataValue(limits)
		if err != nil {
			return nil, err
		}
		metadata[key] = value
	}

	alignment := uint32(ggufDefaultAlign)
	if raw, ok := metadata[ggufAlignmentKey]; ok {
		if raw.Type != GGUFValueUint32 {
			return nil, fmt.Errorf("%w: GGUF %s must be uint32", errs.ErrInvalidSerialization, ggufAlignmentKey)
		}
		alignment = uint32(raw.UInt64)
		if alignment == 0 || alignment&(alignment-1) != 0 || alignment > limits.MaxAlignment {
			return nil, fmt.Errorf("%w: GGUF alignment %d is invalid", errs.ErrInvalidArgument, alignment)
		}
	}
	if raw, ok := metadata[ggufSplitCountKey]; ok {
		splitCount, valid := ggufNumericUint64(raw)
		if !valid || splitCount != 1 {
			return nil, fmt.Errorf("%w: split GGUF artifacts are unsupported", errs.ErrUnsupportedOperation)
		}
	}

	type pendingTensor struct {
		info GGUFTensorInfo
	}
	pending := make([]pendingTensor, 0, tensorCount)
	tensors := make(map[string]GGUFTensorInfo, tensorCount)
	for i := int64(0); i < tensorCount; i++ {
		name, err := cursor.readString(limits)
		if err != nil {
			return nil, err
		}
		if _, duplicate := tensors[name]; duplicate {
			return nil, fmt.Errorf("%w: duplicate GGUF tensor %q", errs.ErrInvalidSerialization, name)
		}
		dims, err := cursor.readTensorDimensions(limits)
		if err != nil {
			return nil, err
		}
		elements, err := ggufCheckedElements(dims, limits.MaxTensorElements)
		if err != nil {
			return nil, err
		}
		typeValue, err := cursor.readUint32()
		if err != nil {
			return nil, err
		}
		quantity := GGMLType(typeValue)
		byteSize, err := GGMLTensorBytes(quantity, elements)
		if err != nil {
			return nil, fmt.Errorf("tensor %q: %w", name, err)
		}
		offset, err := cursor.readUint64()
		if err != nil {
			return nil, err
		}
		info := GGUFTensorInfo{
			Name: name, Dimensions: dims, Type: quantity,
			Offset: offset, Elements: elements, ByteSize: byteSize,
		}
		pending = append(pending, pendingTensor{info: info})
		tensors[name] = info
	}

	dataStart, overflow := ggufAlignUp(cursor.pos, int64(alignment))
	if overflow || dataStart > size {
		return nil, fmt.Errorf("%w: GGUF tensor data section exceeds file size", errs.ErrInvalidSerialization)
	}
	for i := range pending {
		info := &pending[i].info
		if info.Offset%uint64(alignment) != 0 {
			return nil, fmt.Errorf("%w: GGUF tensor %q offset %d is not aligned to %d", errs.ErrInvalidSerialization, info.Name, info.Offset, alignment)
		}
		if info.Offset > uint64(math.MaxInt64)-uint64(dataStart) {
			return nil, fmt.Errorf("%w: GGUF tensor %q offset overflows", errs.ErrShapeOverflow, info.Name)
		}
		info.AbsoluteOffset = dataStart + int64(info.Offset)
		if info.AbsoluteOffset > size || info.ByteSize > size-info.AbsoluteOffset {
			return nil, fmt.Errorf("%w: GGUF tensor %q range exceeds file size", errs.ErrInvalidSerialization, info.Name)
		}
		tensors[info.Name] = *info
	}
	ordered := make([]GGUFTensorInfo, 0, len(pending))
	for _, item := range pending {
		ordered = append(ordered, item.info)
	}
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].AbsoluteOffset < ordered[j].AbsoluteOffset })
	for i := 1; i < len(ordered); i++ {
		previousEnd := ordered[i-1].AbsoluteOffset + ordered[i-1].ByteSize
		if ordered[i].AbsoluteOffset < previousEnd {
			return nil, fmt.Errorf("%w: GGUF tensors %q and %q overlap", errs.ErrInvalidSerialization, ordered[i-1].Name, ordered[i].Name)
		}
	}

	return &GGUFFile{
		version: version, alignment: alignment,
		metadata: metadata, tensors: tensors,
		source: source, limits: limits,
	}, nil
}

// ParseGGUFFile membuka file GGUF dari path dan mengurainya dengan batas
// yang diberikan. File yang dibuka dimiliki oleh GGUFFile yang dihasilkan
// dan harus ditutup melalui Close.
func ParseGGUFFile(path string, limits GGUFLimits) (*GGUFFile, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open GGUF file: %w", err)
	}
	info, err := file.Stat()
	if err != nil {
		_ = file.Close()
		return nil, fmt.Errorf("stat GGUF file: %w", err)
	}
	if info.Size() > limits.MaxFileBytes {
		_ = file.Close()
		return nil, &ResourceLimitError{Limit: "gguf_file_bytes", Actual: info.Size(), Allowed: limits.MaxFileBytes}
	}
	parsed, err := ParseGGUF(io.NewSectionReader(file, 0, info.Size()), limits)
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	parsed.closer = file
	return parsed, nil
}

// Version mengembalikan versi file GGUF.
func (f *GGUFFile) Version() uint32 {
	if f == nil {
		return 0
	}
	return f.version
}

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
// pemanggil melalui ParseGGUF tidak ditutup oleh Close.
func (f *GGUFFile) Close() error {
	if f == nil || f.closer == nil {
		return nil
	}
	err := f.closer.Close()
	f.closer = nil
	return err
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

func ggufMinScalarBytes(kind GGUFValueType) int64 {
	switch kind {
	case GGUFValueUint8, GGUFValueInt8, GGUFValueBool:
		return 1
	case GGUFValueUint16, GGUFValueInt16:
		return 2
	case GGUFValueUint32, GGUFValueInt32, GGUFValueFloat32:
		return 4
	case GGUFValueUint64, GGUFValueInt64, GGUFValueFloat64, GGUFValueString:
		return 8
	default:
		return 0
	}
}

func (c *ggufCursor) readMetadataScalar(kind GGUFValueType, limits GGUFLimits) (GGUFValue, error) {
	switch kind {
	case GGUFValueUint8:
		data, err := c.readBytes(1)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, UInt64: uint64(data[0])}, nil
	case GGUFValueInt8:
		data, err := c.readBytes(1)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Int64: int64(int8(data[0]))}, nil
	case GGUFValueUint16:
		data, err := c.readBytes(2)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, UInt64: uint64(binary.LittleEndian.Uint16(data))}, nil
	case GGUFValueInt16:
		data, err := c.readBytes(2)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Int64: int64(int16(binary.LittleEndian.Uint16(data)))}, nil
	case GGUFValueUint32:
		value, err := c.readUint32()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, UInt64: uint64(value)}, nil
	case GGUFValueInt32:
		value, err := c.readUint32()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Int64: int64(int32(value))}, nil
	case GGUFValueFloat32:
		value, err := c.readUint32()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Float64: float64(math.Float32frombits(value))}, nil
	case GGUFValueBool:
		data, err := c.readBytes(1)
		if err != nil {
			return GGUFValue{}, err
		}
		if data[0] > 1 {
			return GGUFValue{}, fmt.Errorf("%w: GGUF bool metadata byte %d is invalid", errs.ErrInvalidSerialization, data[0])
		}
		return GGUFValue{Type: kind, Bool: data[0] != 0}, nil
	case GGUFValueString:
		text, err := c.readString(limits)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, String: text}, nil
	case GGUFValueUint64:
		value, err := c.readUint64()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, UInt64: value}, nil
	case GGUFValueInt64:
		value, err := c.readUint64()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Int64: int64(value)}, nil
	case GGUFValueFloat64:
		value, err := c.readUint64()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Float64: math.Float64frombits(value)}, nil
	default:
		return GGUFValue{}, fmt.Errorf("%w: GGUF metadata type %d is invalid", errs.ErrInvalidSerialization, uint32(kind))
	}
}
