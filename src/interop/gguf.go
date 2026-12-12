package interop

import (
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"sync"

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
	// closeMu melindungi swap closer di Close agar Close konkuren aman
	// (tepat satu pemenang menutup sumber; yang lain melihat nil).
	closeMu sync.Mutex
	limits  GGUFLimits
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
	if _, err := statRegularFile(path); err != nil {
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
