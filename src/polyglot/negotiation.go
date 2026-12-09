package polyglot

import (
	"context"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// OperationCapability adalah satu operasi yang diiklankan adapter
// eksternal beserta level integrasinya. Nama operasi adalah token
// yang stabil dan dibandingkan persis (case-sensitive).
type OperationCapability struct {
	// Name adalah nama operasi, misalnya "matmul.f32".
	Name string
	// Level adalah Optional atau Experimental. Adapter eksternal tidak
	// boleh mengiklankan operasi sebagai Required atau Unsupported.
	Level IntegrationLevel
}

// Validate memeriksa satu kapabilitas operasi.
func (op OperationCapability) Validate() error {
	if !validToken(op.Name, MaxOperationNameBytes) {
		return fmt.Errorf("%w: invalid operation name %q", errs.ErrInvalidArgument, op.Name)
	}
	switch op.Level {
	case IntegrationOptional, IntegrationExperimental:
		return nil
	default:
		return fmt.Errorf("%w: operation %q level must be optional or experimental, got %q", errs.ErrInvalidArgument, op.Name, string(op.Level))
	}
}

// Advertisement adalah iklan kapabilitas satu adapter eksternal.
// Advertisement adalah data tak tepercaya: isinya divalidasi penuh
// sebelum dipakai, dan kegagalan validasi menghasilkan hasil
// negosiasi incompatible, bukan kepercayaan apa pun.
type Advertisement struct {
	// AdapterID adalah identitas stabil adapter (token berbatas).
	AdapterID string
	// Language adalah bahasa implementasi adapter. Go ditolak oleh
	// negosiasi: jalur Go core tidak dinegosiasikan sebagai adapter
	// eksternal dan memakai kontrak backend/worker yang ada.
	Language Language
	// ProtocolVersion adalah versi protokol adapter yang diiklankan.
	ProtocolVersion int
	// ImplementationVersion adalah versi implementasi numerik bertitik,
	// misalnya "1.2.0".
	ImplementationVersion string
	// Operations adalah operasi yang diiklankan, terurut menaik ketat
	// berdasarkan nama agar dua iklan yang sama selalu dibandingkan
	// secara deterministik. Jumlahnya 1..MaxOperations.
	Operations []OperationCapability
}

// Validate memeriksa advertisement secara struktural.
func (a Advertisement) Validate() error {
	if !validToken(a.AdapterID, MaxAdapterIDBytes) {
		return fmt.Errorf("%w: invalid adapter id %q", errs.ErrInvalidArgument, a.AdapterID)
	}
	if err := a.Language.Validate(); err != nil {
		return err
	}
	if a.Language == LanguageGo {
		return fmt.Errorf("%w: go core is not an external adapter language", errs.ErrInvalidArgument)
	}
	if a.ProtocolVersion < 1 {
		return fmt.Errorf("%w: protocol version must be >= 1", errs.ErrInvalidArgument)
	}
	if !validVersionString(a.ImplementationVersion) {
		return fmt.Errorf("%w: invalid implementation version %q", errs.ErrInvalidArgument, a.ImplementationVersion)
	}
	if len(a.Operations) == 0 {
		return fmt.Errorf("%w: advertisement must declare at least one operation", errs.ErrInvalidArgument)
	}
	if len(a.Operations) > MaxOperations {
		return fmt.Errorf("%w: advertisement exceeds %d operations", errs.ErrResourceExhausted, MaxOperations)
	}
	for i, op := range a.Operations {
		if err := op.Validate(); err != nil {
			return fmt.Errorf("operation %d: %w", i, err)
		}
		if i > 0 && a.Operations[i-1].Name >= op.Name {
			return fmt.Errorf("%w: operations must be sorted ascending and unique", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// Clone mengembalikan salinan bebas alias dari advertisement.
func (a Advertisement) Clone() Advertisement {
	a.Operations = append([]OperationCapability(nil), a.Operations...)
	return a
}

// HostRequirements adalah kebutuhan host untuk satu negosiasi. Host
// adalah konfigurasi lokal tepercaya: bukan daftar yang kosong maupun
// tidak terurut. Daftar ProtocolVersions yang kosong adalah kesalahan
// konfigurasi dan ditolak (gagal-tertutup), bukan berarti semua versi
// diterima.
type HostRequirements struct {
	// ProtocolVersions adalah versi protokol yang didukung host,
	// terurut menaik ketat, 1..MaxProtocolVersions entri.
	ProtocolVersions []int
	// RequiredOperations adalah operasi yang wajib dilayani adapter
	// agar negosiasi kompatibel. Boleh kosong: negosiasi yang kompatibel
	// kemudian hanya menyatakan kesesuaian versi dan bahasa.
	// Nama terurut menaik ketat, paling banyak MaxRequiredOperations.
	RequiredOperations []string
	// AllowExperimental menyatakan apakah operasi berlevel Experimental
	// boleh memenuhi RequiredOperations. Nilai false adalah default aman.
	AllowExperimental bool
	// Fallback adalah mode yang dinyatakan host pada setiap hasil,
	// termasuk hasil kompatibel (dipakai bila adapter nanti gagal).
	Fallback FallbackMode
}

// Validate memeriksa kebutuhan host.
func (h HostRequirements) Validate() error {
	if len(h.ProtocolVersions) == 0 {
		return fmt.Errorf("%w: host must declare at least one supported protocol version", errs.ErrInvalidArgument)
	}
	if len(h.ProtocolVersions) > MaxProtocolVersions {
		return fmt.Errorf("%w: host protocol versions exceed %d", errs.ErrResourceExhausted, MaxProtocolVersions)
	}
	for i, version := range h.ProtocolVersions {
		if version < 1 {
			return fmt.Errorf("%w: protocol version must be >= 1", errs.ErrInvalidArgument)
		}
		if i > 0 && h.ProtocolVersions[i-1] >= version {
			return fmt.Errorf("%w: protocol versions must be sorted ascending and unique", errs.ErrInvalidArgument)
		}
	}
	if len(h.RequiredOperations) > MaxRequiredOperations {
		return fmt.Errorf("%w: required operations exceed %d", errs.ErrResourceExhausted, MaxRequiredOperations)
	}
	for _, name := range h.RequiredOperations {
		if !validToken(name, MaxOperationNameBytes) {
			return fmt.Errorf("%w: invalid required operation %q", errs.ErrInvalidArgument, name)
		}
	}
	if !strictlyAscendingStrings(h.RequiredOperations) {
		return fmt.Errorf("%w: required operations must be sorted ascending and unique", errs.ErrInvalidArgument)
	}
	return h.Fallback.Validate()
}

// Clone mengembalikan salinan bebas alias dari kebutuhan host.
func (h HostRequirements) Clone() HostRequirements {
	h.ProtocolVersions = append([]int(nil), h.ProtocolVersions...)
	h.RequiredOperations = append([]string(nil), h.RequiredOperations...)
	return h
}

// NegotiationStatus adalah hasil negosiasi satu adapter.
type NegotiationStatus string

const (
	// NegotiationCompatible berarti adapter boleh dipakai untuk operasi
	// yang dinegosiasikan pada ProtocolVersion hasil.
	NegotiationCompatible NegotiationStatus = "compatible"
	// NegotiationIncompatible berarti adapter tidak boleh dipakai;
	// host wajib menerapkan Fallback hasil.
	NegotiationIncompatible NegotiationStatus = "incompatible"
)

// String mengembalikan nama kanonik status negosiasi.
func (s NegotiationStatus) String() string { return string(s) }

// Validate memeriksa apakah status negosiasi dikenal.
func (s NegotiationStatus) Validate() error {
	switch s {
	case NegotiationCompatible, NegotiationIncompatible:
		return nil
	default:
		return fmt.Errorf("%w: unknown negotiation status %q", errs.ErrInvalidArgument, string(s))
	}
}

// Kode alasan negosiasi. Himpunan tertutup dan stabil untuk otomasi;
// rincian bebas masuk ke NegotiationResult.Details.
const (
	// ReasonInvalidAdvertisement menandai advertisement yang gagal
	// validasi struktural.
	ReasonInvalidAdvertisement = "invalid-advertisement"
	// ReasonUnsupportedLanguage menandai bahasa di luar python/rust
	// untuk adapter eksternal (termasuk go).
	ReasonUnsupportedLanguage = "unsupported-language"
	// ReasonProtocolVersionMismatch menandai versi protokol adapter
	// yang tidak didukung host.
	ReasonProtocolVersionMismatch = "protocol-version-mismatch"
	// ReasonMissingOperation menandai operasi wajib yang tidak
	// diiklankan adapter; nama operasinya ada di Details.
	ReasonMissingOperation = "missing-operation"
	// ReasonExperimentalNotAllowed menandai operasi wajib yang hanya
	// tersedia sebagai Experimental sementara host tidak mengizinkannya;
	// nama operasinya ada di Details.
	ReasonExperimentalNotAllowed = "experimental-operation-not-allowed"
	// ReasonDuplicateAdapterID menandai advertisement kedua dengan
	// AdapterID yang sama dalam satu discovery.
	ReasonDuplicateAdapterID = "duplicate-adapter-id"
)

// NegotiationResult adalah keputusan negosiasi untuk satu adapter.
// Status, Reasons, dan Fallback selalu terisi eksplisit: konsumen
// tidak pernah perlu menebak perilaku untuk adapter yang tidak lolos.
type NegotiationResult struct {
	// Status adalah compatible atau incompatible.
	Status NegotiationStatus
	// AdapterID adalah identitas adapter dari advertisement. Kosong
	// bila AdapterID advertisement tidak valid (tidak pernah diteruskan
	// mentah-mentah dari data tak tepercaya).
	AdapterID string
	// ProtocolVersion adalah versi yang disepakati; hanya terisi pada
	// status compatible, selain itu 0.
	ProtocolVersion int
	// Reasons adalah kode alasan tertutup, terurut unik. Kosong pada
	// hasil compatible.
	Reasons []string
	// Details adalah rincian bebas yang berbatas (nama operasi yang
	// hilang/ditolak, teks validasi). Tidak boleh dipakai sebagai
	// kunci keputusan programatik.
	Details []string
	// Fallback adalah mode host yang wajib diterapkan bila adapter
	// tidak kompatibel atau gagal kemudian.
	Fallback FallbackMode
}

// Negotiate menilai satu advertisement terhadap kebutuhan host.
//
// HostRequirements yang tidak valid adalah kesalahan konfigurasi lokal
// dan dikembalikan sebagai error. Advertisement adalah data tak
// tepercaya: advertisement yang tidak valid menghasilkan hasil
// incompatible dengan Reasons, bukan error — discovery dapat menilai
// banyak adapter tanpa satu iklan rusak menghentikan yang lain.
func Negotiate(adv Advertisement, host HostRequirements) (NegotiationResult, error) {
	if err := host.Validate(); err != nil {
		return NegotiationResult{}, fmt.Errorf("host requirements: %w", err)
	}
	result := NegotiationResult{Fallback: host.Fallback}
	if validToken(adv.AdapterID, MaxAdapterIDBytes) {
		result.AdapterID = adv.AdapterID
	}
	reasons := map[string]struct{}{}
	addReason := func(code string) { reasons[code] = struct{}{} }

	if adv.Language == LanguageGo || adv.Language.Validate() != nil {
		addReason(ReasonUnsupportedLanguage)
	} else if err := adv.Validate(); err != nil {
		addReason(ReasonInvalidAdvertisement)
		result.Details = append(result.Details, err.Error())
	} else {
		supported := false
		for _, version := range host.ProtocolVersions {
			if adv.ProtocolVersion == version {
				supported = true
				break
			}
		}
		if !supported {
			addReason(ReasonProtocolVersionMismatch)
		}
		levels := make(map[string]IntegrationLevel, len(adv.Operations))
		for _, op := range adv.Operations {
			levels[op.Name] = op.Level
		}
		for _, required := range host.RequiredOperations {
			level, ok := levels[required]
			if !ok {
				addReason(ReasonMissingOperation)
				result.Details = append(result.Details, required)
				continue
			}
			if level == IntegrationExperimental && !host.AllowExperimental {
				addReason(ReasonExperimentalNotAllowed)
				result.Details = append(result.Details, required)
			}
		}
	}

	if len(reasons) > 0 {
		result.Status = NegotiationIncompatible
		for code := range reasons {
			result.Reasons = append(result.Reasons, code)
		}
		sort.Strings(result.Reasons)
		sort.Strings(result.Details)
		return result, nil
	}
	result.Status = NegotiationCompatible
	result.ProtocolVersion = adv.ProtocolVersion
	return result, nil
}

// AdvertisementSource memasok advertisement adapter yang ditemukan
// host. Implementasi adalah wiring aplikasi (konfigurasi lokal,
// direktori worker, registrasi file); paket ini tidak mendefinisikan
// sumber mana pun yang membaca lingkungan atau jaringan.
type AdvertisementSource interface {
	Advertisements(ctx context.Context) ([]Advertisement, error)
}
