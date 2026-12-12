package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// DTypeMapping memetakan nama dtype dalam satu format ke dtype GoTorch.
type DTypeMapping struct {
	Format     Format        `json:"format"`
	Name       string        `json:"name"`
	DType      dtype.DType   `json:"dtype"`
	Status     SupportStatus `json:"status"`
	Conversion string        `json:"conversion"`
}

// Validate memeriksa satu entri dtype.
func (m DTypeMapping) Validate() error {
	if err := m.Format.Validate(); err != nil {
		return err
	}
	if m.Name == "" {
		return fmt.Errorf("%w: dtype name is required", errs.ErrInvalidArgument)
	}
	if err := m.Status.Validate(); err != nil {
		return fmt.Errorf("%s %s status: %w", m.Format, m.Name, err)
	}
	if !m.DType.Valid() && m.Status != StatusUnsupported {
		return fmt.Errorf("%w: %s %s has no GoTorch dtype", errs.ErrUnsupportedDType, m.Format, m.Name)
	}
	return nil
}

var dtypeMatrix = []DTypeMapping{
	// ONNX TensorProto names. Complex types are deliberately rejected;
	// FP8 types are admitted as uint8 storage (T41.6, no generic FP8 dtype).
	{Format: FormatONNX, Name: "FLOAT", DType: dtype.Float32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "DOUBLE", DType: dtype.Float64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "FLOAT16", DType: dtype.Float16, Status: StatusExperimental, Conversion: "raw bits preserved; compute conversion later"},
	{Format: FormatONNX, Name: "BFLOAT16", DType: dtype.BFloat16, Status: StatusExperimental, Conversion: "raw bits preserved; compute conversion later"},
	{Format: FormatONNX, Name: "BOOL", DType: dtype.Bool, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "INT8", DType: dtype.Int8, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "UINT8", DType: dtype.Uint8, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "INT16", DType: dtype.Int16, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "UINT16", DType: dtype.Uint16, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "INT32", DType: dtype.Int32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "UINT32", DType: dtype.Uint32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "INT64", DType: dtype.Int64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "UINT64", DType: dtype.Uint64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatONNX, Name: "COMPLEX64", DType: dtype.Complex64, Status: StatusUnsupported, Conversion: "no compute path"},
	{Format: FormatONNX, Name: "COMPLEX128", DType: dtype.Complex128, Status: StatusUnsupported, Conversion: "no compute path"},
	{Format: FormatONNX, Name: "STRING", Status: StatusUnsupported, Conversion: "no tensor dtype"},
	{Format: FormatONNX, Name: "FLOAT8E4M3FN", DType: dtype.Uint8, Status: StatusExperimental, Conversion: "stored as uint8 bytes; decode via quantization FP8E4M3FN format (no generic FP8 dtype)"},
	{Format: FormatONNX, Name: "FLOAT8E5M2", DType: dtype.Uint8, Status: StatusExperimental, Conversion: "stored as uint8 bytes; decode via quantization FP8E5M2 format (no generic FP8 dtype)"},

	// Safetensors dtype tokens.
	{Format: FormatSafetensors, Name: "BOOL", DType: dtype.Bool, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "U8", DType: dtype.Uint8, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "I8", DType: dtype.Int8, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "I16", DType: dtype.Int16, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "U16", DType: dtype.Uint16, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "I32", DType: dtype.Int32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "U32", DType: dtype.Uint32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "I64", DType: dtype.Int64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "U64", DType: dtype.Uint64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "F16", DType: dtype.Float16, Status: StatusExperimental, Conversion: "expand to float32 for compute"},
	{Format: FormatSafetensors, Name: "BF16", DType: dtype.BFloat16, Status: StatusExperimental, Conversion: "expand to float32 for compute"},
	{Format: FormatSafetensors, Name: "F32", DType: dtype.Float32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "F64", DType: dtype.Float64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatSafetensors, Name: "F8_E4M3", DType: dtype.Uint8, Status: StatusExperimental, Conversion: "stored as uint8 bytes; decode via quantization FP8E4M3FN format (no generic FP8 dtype)"},
	{Format: FormatSafetensors, Name: "F8_E5M2", DType: dtype.Uint8, Status: StatusExperimental, Conversion: "stored as uint8 bytes; decode via quantization FP8E5M2 format (no generic FP8 dtype)"},

	// Native format dtype names follow dtype.DType.String() and are wrapped by the versioned P11-003 container.
	{Format: FormatNative, Name: "bool", DType: dtype.Bool, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "int8", DType: dtype.Int8, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "int16", DType: dtype.Int16, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "int32", DType: dtype.Int32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "int64", DType: dtype.Int64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "uint8", DType: dtype.Uint8, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "uint16", DType: dtype.Uint16, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "uint32", DType: dtype.Uint32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "uint64", DType: dtype.Uint64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "float16", DType: dtype.Float16, Status: StatusExperimental, Conversion: "direct bits"},
	{Format: FormatNative, Name: "bfloat16", DType: dtype.BFloat16, Status: StatusExperimental, Conversion: "direct bits"},
	{Format: FormatNative, Name: "float32", DType: dtype.Float32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "float64", DType: dtype.Float64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatNative, Name: "complex64", DType: dtype.Complex64, Status: StatusUnsupported, Conversion: "no interop path"},
	{Format: FormatNative, Name: "complex128", DType: dtype.Complex128, Status: StatusUnsupported, Conversion: "no interop path"},

	// Hugging Face config dtype tokens. "auto" is resolved from weights, not a tensor dtype.
	{Format: FormatHuggingFace, Name: "float16", DType: dtype.Float16, Status: StatusExperimental, Conversion: "expand to float32 for compute"},
	{Format: FormatHuggingFace, Name: "bfloat16", DType: dtype.BFloat16, Status: StatusExperimental, Conversion: "expand to float32 for compute"},
	{Format: FormatHuggingFace, Name: "float32", DType: dtype.Float32, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatHuggingFace, Name: "float64", DType: dtype.Float64, Status: StatusExperimental, Conversion: "direct"},
	{Format: FormatHuggingFace, Name: "auto", Status: StatusUnsupported, Conversion: "resolve from weight dtype first"},
}

// DTypes mengembalikan salinan entri dtype.
func DTypes() []DTypeMapping {
	result := make([]DTypeMapping, len(dtypeMatrix))
	copy(result, dtypeMatrix)
	return result
}

// LookupDType mencari entri berdasarkan format dan nama dtype.
func LookupDType(format Format, name string) (DTypeMapping, bool) {
	for _, entry := range dtypeMatrix {
		if entry.Format == format && entry.Name == name {
			return entry, true
		}
	}
	return DTypeMapping{}, false
}

// ValidateDType memeriksa apakah nama dtype dikenal dan tidak ditolak untuk format.
func ValidateDType(format Format, name string) error {
	if err := format.Validate(); err != nil {
		return err
	}
	entry, ok := LookupDType(format, name)
	if !ok {
		return fmt.Errorf("%w: %s dtype %q", errs.ErrUnsupportedDType, format, name)
	}
	if entry.Status == StatusUnsupported {
		return fmt.Errorf("%w: %s dtype %q is explicitly unsupported", errs.ErrUnsupportedDType, format, name)
	}
	return nil
}

func validateDTypeMatrix() error {
	if len(dtypeMatrix) == 0 {
		return fmt.Errorf("%w: dtype matrix is empty", errs.ErrInvalidState)
	}
	seen := make(map[[2]string]struct{}, len(dtypeMatrix))
	for i, entry := range dtypeMatrix {
		if err := entry.Validate(); err != nil {
			return fmt.Errorf("entry %d: %w", i, err)
		}
		key := [2]string{string(entry.Format), entry.Name}
		if _, ok := seen[key]; ok {
			return fmt.Errorf("%w: duplicate %s dtype %q", errs.ErrInvalidArgument, entry.Format, entry.Name)
		}
		seen[key] = struct{}{}
	}
	return nil
}
