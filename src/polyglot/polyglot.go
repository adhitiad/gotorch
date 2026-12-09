// Package polyglot mendefinisikan kebijakan tanggung jawab bahasa dan
// negosiasi adapter untuk interoperabilitas eksternal GoTorch.
//
// Paket ini adalah paket leaf: ia hanya bergantung pada src/errs dan
// pustaka standar, sehingga paket registry, gateway, dan fleet dapat
// memakainya tanpa siklus import. Paket ini tidak menjalankan proses,
// tidak membuka transport, dan tidak mendefinisikan protokol payload
// tensor; ketiganya milik subtask protokol berikutnya. Yang didefinisikan
// di sini adalah matriks tanggung jawab Go/Python/Rust yang berversi,
// level integrasi yang tertutup, dan negosiasi kapabilitas yang
// gagal-tertutup dengan fallback eksplisit.
package polyglot

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// ContractVersion adalah versi matriks tanggung jawab yang diterbitkan
// paket ini. Perubahan klasifikasi area atau level harus menaikkan versi
// ini dan direview sebagai perubahan kompatibilitas.
const ContractVersion = 1

// ProtocolVersion adalah versi protokol negosiasi adapter yang didukung
// implementasi Negotiate pada rilis kontrak ini.
const ProtocolVersion = 1

// Batas eksplisit untuk semua string dan daftar yang masuk dari adapter
// eksternal. Nilai yang melampaui batas ditolak sebelum dipakai.
const (
	// MaxAreaBytes membatasi panjang nama area tanggung jawab.
	MaxAreaBytes = 64
	// MaxResponsibilityBytes membatasi panjang satu pernyataan tanggung jawab.
	MaxResponsibilityBytes = 512
	// MaxAdapterIDBytes membatasi panjang identitas adapter.
	MaxAdapterIDBytes = 64
	// MaxOperationNameBytes membatasi panjang nama operasi.
	MaxOperationNameBytes = 128
	// MaxImplementationVersionBytes membatasi panjang versi implementasi.
	MaxImplementationVersionBytes = 32
	// MaxOperations membatasi jumlah operasi dalam satu advertisement.
	MaxOperations = 256
	// MaxRequiredOperations membatasi jumlah operasi wajib host.
	MaxRequiredOperations = 256
	// MaxProtocolVersions membatasi jumlah versi protokol yang didukung host.
	MaxProtocolVersions = 16
	// MaxAdvertisements membatasi jumlah advertisement dalam satu discovery.
	MaxAdvertisements = 256
	// MaxResponsibilityAreas membatasi jumlah area dalam satu matriks.
	MaxResponsibilityAreas = 64
)

// Language mengidentifikasi bahasa pihak dalam kontrak polyglot.
type Language string

const (
	// LanguageGo adalah core GoTorch yang ditulis dalam Go.
	LanguageGo Language = "go"
	// LanguagePython adalah tooling Python eksternal (riset, training, export).
	LanguagePython Language = "python"
	// LanguageRust adalah adapter compute Rust opsional.
	LanguageRust Language = "rust"
)

// String mengembalikan nama kanonik bahasa.
func (l Language) String() string { return string(l) }

// Validate memeriksa apakah bahasa dikenal.
func (l Language) Validate() error {
	switch l {
	case LanguageGo, LanguagePython, LanguageRust:
		return nil
	default:
		return fmt.Errorf("%w: unknown language %q", errs.ErrInvalidArgument, string(l))
	}
}

// IntegrationLevel menyatakan tingkat ketergantungan kontrak pada satu
// integrasi bahasa. Level ini adalah sumbu kebutuhan (apakah core
// bergantung padanya), dan berbeda dari status kematangan dukungan
// interop.SupportStatus.
//
//   - Required: jalur yang didukung tidak berfungsi tanpanya; untuk
//     bahasa eksternal, level ini dilarang oleh matriks tanggung jawab.
//   - Optional: berguna dan didukung bila hadir, tetapi core berjalan
//     penuh tanpanya.
//   - Experimental: kontrak ada tetapi belum stabil; boleh berubah.
//   - Unsupported: sengaja ditolak dan harus gagal secara eksplisit.
type IntegrationLevel string

const (
	// IntegrationRequired menandai ketergantungan wajib.
	IntegrationRequired IntegrationLevel = "required"
	// IntegrationOptional menandai integrasi yang boleh tidak ada.
	IntegrationOptional IntegrationLevel = "optional"
	// IntegrationExperimental menandai integrasi yang belum stabil.
	IntegrationExperimental IntegrationLevel = "experimental"
	// IntegrationUnsupported menandai integrasi yang sengaja ditolak.
	IntegrationUnsupported IntegrationLevel = "unsupported"
)

// String mengembalikan nama kanonik level integrasi.
func (l IntegrationLevel) String() string { return string(l) }

// Validate memeriksa apakah level integrasi dikenal.
func (l IntegrationLevel) Validate() error {
	switch l {
	case IntegrationRequired, IntegrationOptional, IntegrationExperimental, IntegrationUnsupported:
		return nil
	default:
		return fmt.Errorf("%w: unknown integration level %q", errs.ErrInvalidArgument, string(l))
	}
}

// FallbackMode menyatakan apa yang dilakukan host ketika adapter tidak
// tersedia atau negosiasi gagal. Mode selalu dinyatakan eksplisit pada
// hasil negosiasi; tidak ada fallback diam-diam.
type FallbackMode string

const (
	// FallbackPureGo berarti host melanjutkan dengan kernel Pure Go
	// reference untuk operasi yang bersangkutan.
	FallbackPureGo FallbackMode = "pure_go"
	// FallbackFailClosed berarti operasi tidak tersedia dan permintaan
	// pada operasi itu gagal dengan error eksplisit.
	FallbackFailClosed FallbackMode = "fail_closed"
)

// String mengembalikan nama kanonik mode fallback.
func (m FallbackMode) String() string { return string(m) }

// Validate memeriksa apakah mode fallback dikenal.
func (m FallbackMode) Validate() error {
	switch m {
	case FallbackPureGo, FallbackFailClosed:
		return nil
	default:
		return fmt.Errorf("%w: unknown fallback mode %q", errs.ErrInvalidArgument, string(m))
	}
}

func validToken(s string, maxLen int) bool {
	if s == "" || len(s) > maxLen {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		ok := c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-'
		if !ok {
			return false
		}
	}
	return true
}

// validVersionString memeriksa versi implementasi numerik bertitik
// seperti "1", "1.2", atau "1.2.0". Bentuk lain ditolak agar perbandingan
// versi oleh konsumen tidak bergantung pada parsing bebas.
func validVersionString(s string) bool {
	if s == "" || len(s) > MaxImplementationVersionBytes {
		return false
	}
	parts := strings.Split(s, ".")
	if len(parts) == 0 || len(parts) > 4 {
		return false
	}
	for _, part := range parts {
		if part == "" || len(part) > 6 {
			return false
		}
		for i := 0; i < len(part); i++ {
			if part[i] < '0' || part[i] > '9' {
				return false
			}
		}
	}
	return true
}

func strictlyAscendingStrings(values []string) bool {
	for i := 1; i < len(values); i++ {
		if values[i-1] >= values[i] {
			return false
		}
	}
	return true
}
