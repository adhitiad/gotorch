package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// CanonicalTensor adalah metadata kanonik satu tensor artefak: nama
// (identitas kanoniknya), shape, dtype token kanonik huruf kecil,
// layout/stride bila dinyatakan, byte-order, encoding penyimpanan,
// berkas sumber, rentang byte mutlak di dalam berkas itu, identitas
// alias opsional untuk tied/shared storage, dan kuantisasi per-tensor
// opsional yang menimpa kuantisasi level model. Pengecualian encoding
// "zip-entry" (NPZ): rentang byte adalah offset virtual di arsip
// terdekompresi (konkatenasi entri .npy dalam urutan nama tensor),
// karena entri terkompresi tidak memiliki rentang fisik yang stabil
// di dalam berkas zip.
type CanonicalTensor struct {
	Name            string                `json:"name"`
	Shape           []int64               `json:"shape"`
	DType           string                `json:"dtype"`
	Layout          string                `json:"layout,omitempty"`
	Strides         []int64               `json:"strides,omitempty"`
	ByteOrder       string                `json:"byte_order,omitempty"`
	StorageEncoding string                `json:"storage_encoding,omitempty"`
	File            string                `json:"file"`
	ByteOffset      int64                 `json:"byte_offset"`
	ByteSize        int64                 `json:"byte_size"`
	AliasID         string                `json:"alias_id,omitempty"`
	Quantization    *ArtifactQuantization `json:"quantization,omitempty"`
}

func (t CanonicalTensor) clone() CanonicalTensor {
	result := t
	result.Shape = append([]int64(nil), t.Shape...)
	result.Strides = append([]int64(nil), t.Strides...)
	if t.Quantization != nil {
		copyValue := *t.Quantization
		result.Quantization = &copyValue
	}
	return result
}

func canonicalArtifactDTypeSize(token string) (int64, bool) {
	for _, value := range []dtype.DType{
		dtype.Bool, dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
		dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64,
		dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64,
		dtype.Complex64, dtype.Complex128,
	} {
		if value.String() == token {
			size, err := value.Size()
			return size, err == nil
		}
	}
	return 0, false
}

func canonicalArtifactCheckedNumel(shape []int64) (int64, error) {
	numel := int64(1)
	for _, dim := range shape {
		if dim < 0 {
			return 0, fmt.Errorf("%w: canonical tensor shape dimension must not be negative", errs.ErrInvalidArgument)
		}
		if dim > 0 && numel > maxSafetensorsInt64/dim {
			return 0, fmt.Errorf("%w: canonical tensor element count overflows", errs.ErrShapeOverflow)
		}
		numel *= dim
	}
	return numel, nil
}

func canonicalArtifactQuantSignature(q *ArtifactQuantization) string {
	if q == nil {
		return ""
	}
	return fmt.Sprintf("%s|%d|%d|%s|%s", q.Encoding, q.Bits, q.GroupSize, q.WeightDType, q.ComputeDType)
}

func (t CanonicalTensor) validate(limits ArtifactContractLimits, filesByName map[string]ArtifactFile, modelQuant *ArtifactQuantization) error {
	if err := validateArtifactContractString(t.Name, limits.MaxStringBytes, "canonical tensor name", false); err != nil {
		return err
	}
	if err := validateSafetensorsIndexWeightName(t.Name, SafetensorsIndexLimits{MaxStringBytes: limits.MaxStringBytes}); err != nil {
		return err
	}
	if len(t.Shape) > limits.MaxRank {
		return &ResourceLimitError{Limit: "artifact_tensor_rank", Actual: int64(len(t.Shape)), Allowed: int64(limits.MaxRank)}
	}
	for _, dim := range t.Shape {
		if dim > limits.MaxDimension {
			return &ResourceLimitError{Limit: "artifact_tensor_dimension", Actual: dim, Allowed: limits.MaxDimension}
		}
	}
	numel, err := canonicalArtifactCheckedNumel(t.Shape)
	if err != nil {
		return fmt.Errorf("canonical tensor %q: %w", t.Name, err)
	}
	if numel > limits.MaxElements {
		return &ResourceLimitError{Limit: "artifact_tensor_elements", Actual: numel, Allowed: limits.MaxElements}
	}
	if err := validateArtifactToken(t.DType, limits.MaxStringBytes, "canonical tensor dtype"); err != nil {
		return err
	}
	switch t.Layout {
	case "", "contiguous", "strided":
	default:
		return fmt.Errorf("%w: canonical tensor %q layout %q is not supported", errs.ErrInvalidArgument, t.Name, t.Layout)
	}
	if len(t.Strides) > 0 {
		if len(t.Strides) != len(t.Shape) {
			return fmt.Errorf("%w: canonical tensor %q strides rank does not match shape rank", errs.ErrInvalidArgument, t.Name)
		}
		for _, stride := range t.Strides {
			if stride < 0 {
				return fmt.Errorf("%w: canonical tensor %q stride must not be negative", errs.ErrInvalidArgument, t.Name)
			}
		}
		if t.Layout == "contiguous" && numel > 0 && len(t.Shape) > 0 {
			expected := make([]int64, len(t.Shape))
			expected[len(expected)-1] = 1
			for i := len(t.Shape) - 2; i >= 0; i-- {
				if t.Shape[i+1] > 0 && expected[i+1] > maxSafetensorsInt64/t.Shape[i+1] {
					return fmt.Errorf("%w: canonical tensor %q contiguous strides overflow", errs.ErrShapeOverflow, t.Name)
				}
				expected[i] = expected[i+1] * t.Shape[i+1]
			}
			for i := range expected {
				if expected[i] != t.Strides[i] {
					return fmt.Errorf("%w: canonical tensor %q contiguous strides do not match shape", errs.ErrInvalidArgument, t.Name)
				}
			}
		}
	}
	switch t.ByteOrder {
	case "", "little", "big":
	default:
		return fmt.Errorf("%w: canonical tensor %q byte_order %q is not supported", errs.ErrInvalidArgument, t.Name, t.ByteOrder)
	}
	switch t.StorageEncoding {
	case "", "raw", "ggml-block", "packed", "zip-entry":
	default:
		return fmt.Errorf("%w: canonical tensor %q storage_encoding %q is not supported", errs.ErrInvalidArgument, t.Name, t.StorageEncoding)
	}
	if err := validateArtifactContractString(t.File, limits.MaxStringBytes, "canonical tensor file", false); err != nil {
		return err
	}
	if err := validateShardFileName(t.File); err != nil {
		return err
	}
	file, ok := filesByName[t.File]
	if !ok {
		return fmt.Errorf("%w: canonical tensor %q file %q is not declared in files", errs.ErrInvalidArgument, t.Name, t.File)
	}
	if t.ByteOffset < 0 || t.ByteSize < 0 {
		return fmt.Errorf("%w: canonical tensor %q byte range must not be negative", errs.ErrInvalidArgument, t.Name)
	}
	end, err := checkedArtifactAdd(t.ByteOffset, t.ByteSize)
	if err != nil {
		return fmt.Errorf("canonical tensor %q: %w", t.Name, err)
	}
	// Encoding zip-entry memakai offset virtual di arsip
	// terdekompresi (lihat dokumentasi CanonicalTensor), bukan rentang
	// fisik di berkas zip terkompresi; containment fisiknya tidak
	// berlaku dan digantikan penjaga budget dekompresi di level
	// manifest. Semua encoding lain wajib berada di dalam berkas fisik.
	if t.StorageEncoding != "zip-entry" && end > file.SizeBytes {
		return fmt.Errorf("%w: canonical tensor %q byte range ends at %d beyond file %q size %d", errs.ErrOutOfBounds, t.Name, end, t.File, file.SizeBytes)
	}
	if t.AliasID != "" {
		if err := validateArtifactToken(t.AliasID, limits.MaxStringBytes, "canonical tensor alias_id"); err != nil {
			return err
		}
	}
	effectiveQuant := t.Quantization
	if effectiveQuant == nil {
		effectiveQuant = modelQuant
	}
	if t.Quantization != nil {
		if err := t.Quantization.Validate(limits); err != nil {
			return err
		}
	}
	if effectiveQuant == nil && t.StorageEncoding != "ggml-block" && t.StorageEncoding != "packed" && t.StorageEncoding != "zip-entry" {
		elementSize, known := canonicalArtifactDTypeSize(t.DType)
		if !known {
			return fmt.Errorf("%w: canonical tensor %q dtype %q is not a known fixed-width token", errs.ErrUnsupportedDType, t.Name, t.DType)
		}
		if numel > 0 && elementSize > maxSafetensorsInt64/numel {
			return fmt.Errorf("%w: canonical tensor %q byte size overflows", errs.ErrShapeOverflow, t.Name)
		}
		if want := numel * elementSize; t.ByteSize != want {
			return fmt.Errorf("%w: canonical tensor %q declares %d bytes, want %d", errs.ErrInvalidArgument, t.Name, t.ByteSize, want)
		}
	}
	return nil
}

func canonicalTensorAliasSignature(t CanonicalTensor) string {
	return fmt.Sprintf("%s|%d|%d|%v|%s|%s|%s|%s", t.File, t.ByteOffset, t.ByteSize, t.Shape, t.DType, t.ByteOrder, t.StorageEncoding, canonicalArtifactQuantSignature(t.Quantization))
}

func canonicalTensorsOverlap(a CanonicalTensor, b CanonicalTensor) bool {
	if a.File != b.File || a.ByteSize == 0 || b.ByteSize == 0 {
		return false
	}
	return a.ByteOffset < b.ByteOffset+b.ByteSize && b.ByteOffset < a.ByteOffset+a.ByteSize
}
