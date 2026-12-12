package interop

import (
	"fmt"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

const (
	safetensorsHeaderPrefixBytes = 8
	safetensorsMetadataKey       = "__metadata__"
	maxSafetensorsInt64          = int64(^uint64(0) >> 1)
)

// SafetensorsLimits membatasi semua alokasi saat membaca atau menulis file.
// MaxMetadataBytes membatasi jumlah byte kunci+nilai metadata yang
// dimaterialisasi; MaxDimension membatasi setiap dimensi shape sebelum
// elemen dihitung.
type SafetensorsLimits struct {
	MaxFileBytes     int64 `json:"max_file_bytes"`
	MaxHeaderBytes   int64 `json:"max_header_bytes"`
	MaxTensors       int   `json:"max_tensors"`
	MaxShapeRank     int   `json:"max_shape_rank"`
	MaxDimension     int64 `json:"max_dimension"`
	MaxElements      int64 `json:"max_elements"`
	MaxStringBytes   int   `json:"max_string_bytes"`
	MaxMetadataBytes int64 `json:"max_metadata_bytes"`
}

// DefaultSafetensorsLimits mengembalikan batas konservatif untuk file lokal.
func DefaultSafetensorsLimits() SafetensorsLimits {
	return SafetensorsLimits{
		MaxFileBytes:     1 << 30,
		MaxHeaderBytes:   1 << 20,
		MaxTensors:       4096,
		MaxShapeRank:     8,
		MaxDimension:     1 << 40,
		MaxElements:      1 << 26,
		MaxStringBytes:   4096,
		MaxMetadataBytes: 64 << 10,
	}
}

// Validate memeriksa bahwa semua batas positif dan saling konsisten.
func (l SafetensorsLimits) Validate() error {
	if l.MaxFileBytes <= 0 || l.MaxHeaderBytes <= 0 || l.MaxDimension <= 0 || l.MaxElements <= 0 || l.MaxMetadataBytes <= 0 {
		return fmt.Errorf("%w: safetensors size limits must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxTensors <= 0 || l.MaxShapeRank <= 0 || l.MaxStringBytes <= 0 {
		return fmt.Errorf("%w: safetensors count limits must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxHeaderBytes > l.MaxFileBytes {
		return fmt.Errorf("%w: header limit must not exceed file limit", errs.ErrInvalidArgument)
	}
	return nil
}

// SafetensorsTensor mendeskripsikan satu tensor dalam file Safetensors.
type SafetensorsTensor struct {
	Name  string      `json:"name"`
	DType dtype.DType `json:"dtype"`
	Shape shape.Shape `json:"shape"`
}

// Validate memeriksa nama, dtype, dan bentuk tensor.
func (t SafetensorsTensor) Validate() error {
	if err := validateSafetensorsName(t.Name); err != nil {
		return err
	}
	if !t.DType.Valid() {
		return fmt.Errorf("%w: tensor %q has invalid dtype", errs.ErrUnsupportedDType, t.Name)
	}
	return nil
}

// SafetensorsFile adalah hasil baca yang sudah tervalidasi. Data disimpan salinan
// sendiri dan tidak mengarah ke buffer input.
type SafetensorsFile struct {
	limits   SafetensorsLimits
	tensors  map[string]SafetensorsTensor
	offsets  map[string][2]int64
	data     []byte
	metadata map[string]string
}

func validateSafetensorsName(name string) error {
	if name == "" || name == safetensorsMetadataKey {
		return fmt.Errorf("%w: invalid safetensors name %q", errs.ErrInvalidArgument, name)
	}
	if !utf8.ValidString(name) {
		return fmt.Errorf("%w: safetensors name is not valid UTF-8", errs.ErrInvalidArgument)
	}
	for _, r := range name {
		if unicode.IsControl(r) {
			return fmt.Errorf("%w: safetensors name contains a control character", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func validateSafetensorsString(value string, limit int) error {
	if !utf8.ValidString(value) {
		return fmt.Errorf("%w: safetensors string is not valid UTF-8", errs.ErrInvalidArgument)
	}
	if len(value) > limit {
		return &ResourceLimitError{Limit: "safetensors_string_bytes", Actual: int64(len(value)), Allowed: int64(limit)}
	}
	for _, r := range value {
		if unicode.IsControl(r) {
			return fmt.Errorf("%w: safetensors string contains a control character", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func safetensorsToken(value dtype.DType) (string, bool) {
	for _, entry := range DTypes() {
		if entry.Format == FormatSafetensors && entry.DType == value && entry.Status != StatusUnsupported {
			return entry.Name, true
		}
	}
	return "", false
}

func safetensorsDType(token string) (dtype.DType, bool) {
	entry, ok := LookupDType(FormatSafetensors, token)
	if !ok || entry.Status == StatusUnsupported || !entry.DType.Valid() {
		return dtype.Invalid, false
	}
	return entry.DType, true
}

func checkedSafetensorsBytes(elements int64, value dtype.DType) (int64, error) {
	elementBytes, err := value.Size()
	if err != nil {
		return 0, err
	}
	if elements < 0 {
		return 0, fmt.Errorf("%w: negative element count", errs.ErrInvalidArgument)
	}
	if elements > maxSafetensorsInt64/elementBytes {
		return 0, fmt.Errorf("%w: safetensors byte count overflows", errs.ErrShapeOverflow)
	}
	return elements * elementBytes, nil
}
