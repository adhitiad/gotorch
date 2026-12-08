// Package extension menyediakan kontrak penemuan ekstensi yang aman. Ekstensi
// adalah kode yang dikompilasi bersama biner dan mendaftar secara eksplisit;
// paket ini tidak memuat pustaka dinamis, tidak menjalankan skrip dan tidak
// mengizinkan ekstensi menimpa jalur validasi inti.
package extension

import "errors"

const (
	// APIVersion adalah versi kontrak descriptor yang diterima biner ini.
	APIVersion = 1

	// MaxNameBytes membatasi panjang nama ekstensi.
	MaxNameBytes = 64
	// MaxVersionBytes membatasi panjang versi ekstensi.
	MaxVersionBytes = 32
	// MaxDescriptionBytes membatasi panjang deskripsi.
	MaxDescriptionBytes = 256
	// MaxCapabilities membatasi jumlah kapabilitas per ekstensi.
	MaxCapabilities = 8
	// MaxMetadataEntries membatasi jumlah pasangan metadata.
	MaxMetadataEntries = 16
	// MaxMetadataKeyBytes membatasi panjang kunci metadata.
	MaxMetadataKeyBytes = 64
	// MaxMetadataValueBytes membatasi panjang nilai metadata.
	MaxMetadataValueBytes = 256
	// MaxExtensions membatasi jumlah ekstensi terdaftar.
	MaxExtensions = 128
)

var (
	// ErrIncompatibleAPI menandakan versi API descriptor tidak cocok.
	ErrIncompatibleAPI = errors.New("gotorch: incompatible extension API version")
	// ErrCapabilityNotDeclared menandakan kapabilitas tidak dideklarasikan.
	ErrCapabilityNotDeclared = errors.New("gotorch: extension capability not declared")
	// ErrPermissionDenied menandakan permission extension ditolak policy.
	ErrPermissionDenied = errors.New("gotorch: extension permission denied")
	// ErrLicenseDenied menandakan lisensi extension/dependency ditolak policy.
	ErrLicenseDenied = errors.New("gotorch: extension license denied")
)

// Capability adalah kemampuan yang dideklarasikan sebuah ekstensi.
type Capability string

const (
	// CapabilityOperator menandakan penyumbang operator kompatibilitas.
	CapabilityOperator Capability = "operator"
	// CapabilityTokenizer menandakan penyumbang aset tokenizer.
	CapabilityTokenizer Capability = "tokenizer"
	// CapabilityBackend menandakan penyumbang backend komputasi.
	CapabilityBackend Capability = "backend"
	// CapabilityDiagnostics menandakan penyumbang informasi diagnostics.
	CapabilityDiagnostics Capability = "diagnostics"
)

// Validate memeriksa apakah kapabilitas termasuk himpunan tertutup.
func (c Capability) Validate() error {
	switch c {
	case CapabilityOperator, CapabilityTokenizer, CapabilityBackend, CapabilityDiagnostics:
		return nil
	default:
		return fmtInvalidArgument("unknown extension capability %q", c)
	}
}

// Extension adalah kontrak minimal yang harus dipenuhi sebuah ekstensi.
// Descriptor dipanggil sekali saat registrasi; hasilnya disalin registry.
type Extension interface {
	Descriptor() Descriptor
}
