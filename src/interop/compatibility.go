// Package interop mendefinisikan kontrak kompatibilitas model-format versi 2.
// Paket ini mendeklarasikan batas dukungan dan menyediakan pembaca/penulis
// terikat untuk Safetensors, kontainer native, import/ekspor ONNX dan parser
// metadata Hugging Face yang terikat.
package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// CompatibilityMatrixVersion adalah versi matriks yang diterbitkan paket ini.
const CompatibilityMatrixVersion uint32 = 2

// Format mengidentifikasi format model atau metadata yang dijelaskan matriks.
type Format string

const (
	FormatONNX        Format = "onnx"
	FormatSafetensors Format = "safetensors"
	FormatNative      Format = "native"
	FormatHuggingFace Format = "huggingface"
)

// String mengembalikan nama kanonik format.
func (f Format) String() string { return string(f) }

// Validate memeriksa apakah format dikenal.
func (f Format) Validate() error {
	switch f {
	case FormatONNX, FormatSafetensors, FormatNative, FormatHuggingFace:
		return nil
	default:
		return fmt.Errorf("%w: unknown model format %q", errs.ErrInvalidArgument, f)
	}
}

// SupportStatus menjelaskan status dukungan satu entri matriks.
type SupportStatus uint8

const (
	// StatusPlanned berarti entri adalah target yang akan diimplementasikan.
	StatusPlanned SupportStatus = iota + 1
	// StatusExperimental berarti implementasi ada tetapi belum stabil.
	StatusExperimental
	// StatusSupported berarti implementasi tervalidasi oleh tes phase terkait.
	StatusSupported
	// StatusUnsupported berarti entri sengaja ditolak.
	StatusUnsupported
)

// String mengembalikan nama kanonik status.
func (s SupportStatus) String() string {
	switch s {
	case StatusPlanned:
		return "planned"
	case StatusExperimental:
		return "experimental"
	case StatusSupported:
		return "supported"
	case StatusUnsupported:
		return "unsupported"
	default:
		return fmt.Sprintf("support_status(%d)", uint8(s))
	}
}

// Validate memeriksa apakah status dikenal.
func (s SupportStatus) Validate() error {
	switch s {
	case StatusPlanned, StatusExperimental, StatusSupported, StatusUnsupported:
		return nil
	default:
		return fmt.Errorf("%w: unknown support status %d", errs.ErrInvalidArgument, uint8(s))
	}
}

// MatrixSummary merangkum isi matriks untuk manifest atau diagnostik.
type MatrixSummary struct {
	Version       uint32 `json:"version"`
	Operators     int    `json:"operators"`
	DTypes        int    `json:"dtypes"`
	Architectures int    `json:"architectures"`
}

// Summary mengembalikan ringkasan matriks aktif.
func Summary() MatrixSummary {
	return MatrixSummary{
		Version:       CompatibilityMatrixVersion,
		Operators:     len(operatorMatrix),
		DTypes:        len(dtypeMatrix),
		Architectures: len(huggingFaceArchitectureMatrix),
	}
}

// ValidateMatrix memeriksa konsistensi seluruh matriks.
func ValidateMatrix() error {
	if err := validateOperatorMatrix(); err != nil {
		return fmt.Errorf("operator matrix: %w", err)
	}
	if err := validateExecutableRegistry(); err != nil {
		return fmt.Errorf("executable registry: %w", err)
	}
	if err := validateDTypeMatrix(); err != nil {
		return fmt.Errorf("dtype matrix: %w", err)
	}
	if err := validateHuggingFaceArchitectureMatrix(); err != nil {
		return fmt.Errorf("hugging face architecture matrix: %w", err)
	}
	return nil
}
