package identity

import (
	"fmt"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// PrincipalKind membedakan asal principal. Kind menentukan aturan
// validasi tenant dan bagaimana policy boleh memperlakukannya.
type PrincipalKind string

const (
	// PrincipalHuman adalah pengguna akhir manusia yang terautentikasi
	// oleh aplikasi pemiliknya.
	PrincipalHuman PrincipalKind = "human"
	// PrincipalClient adalah klien API yang terautentikasi oleh
	// credential (misalnya API key gateway).
	PrincipalClient PrincipalKind = "client"
	// PrincipalService adalah identitas workload/service (worker, tool
	// executor, komponen internal yang memanggil atas nama tenant).
	PrincipalService PrincipalKind = "service"
	// PrincipalLocal adalah pemanggil tepercaya in-process: kode
	// aplikasi yang menanamkan library dan menyebut dirinya sendiri.
	// Kind ini tidak pernah boleh dibuat dari input jaringan.
	PrincipalLocal PrincipalKind = "local"
)

// Validate memeriksa principal kind dikenal.
func (k PrincipalKind) Validate() error {
	switch k {
	case PrincipalHuman, PrincipalClient, PrincipalService, PrincipalLocal:
		return nil
	default:
		return fmt.Errorf("%w: unknown principal kind", errs.ErrInvalidArgument)
	}
}

// AuthMethod mencatat bagaimana principal terautentikasi di batas
// terpercayanya. Nilai ini provenance, bukan rahasia.
type AuthMethod string

const (
	// AuthAPIKey berarti principal berasal dari credential API key
	// yang diverifikasi authenticator.
	AuthAPIKey AuthMethod = "api-key"
	// AuthMTLS berarti principal berasal dari sertifikat klien yang
	// diverifikasi TLS.
	AuthMTLS AuthMethod = "mtls"
	// AuthLocal berarti principal dibuat kode in-process tepercaya.
	AuthLocal AuthMethod = "local"
	// AuthServiceToken berarti principal berasal dari token service
	// scoped yang diverifikasi credential provider (T22.5).
	AuthServiceToken AuthMethod = "service-token"
	// AuthToolSecret berarti principal berasal dari secret tool
	// scoped yang diverifikasi credential provider (T22.5).
	AuthToolSecret AuthMethod = "tool-secret"
)

// Validate memeriksa auth method: kosong ditolak di sini (pemanggil
// memutuskan apakah kosong boleh), selain itu 1 sampai 64 byte dengan
// karakter huruf kecil, digit, dan - _ . saja.
func (m AuthMethod) Validate() error {
	if len(m) == 0 || len(m) > maxAuthMethodBytes {
		return fmt.Errorf(errInvalidIDTemplate, errs.ErrInvalidArgument, "auth method", maxAuthMethodBytes)
	}
	for _, r := range m {
		if unicode.IsControl(r) || r == ' ' {
			return fmt.Errorf("%w: auth method contains a control or space character", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// Principal adalah identitas yang sudah terautentikasi dari satu
// pemanggil. Nilai nol tidak valid untuk operasi terproteksi mana pun.
//
// TenantID wajib untuk semua kind kecuali PrincipalLocal. Principal
// lokal boleh tanpa tenant (operator in-process tanpa scope tenant);
// policy harus memperlakukan tenant kosong itu sebagai tidak cocok
// dengan resource tenant mana pun kecuali rule secara eksplisit
// mengizinkan lintas tenant.
type Principal struct {
	Kind            PrincipalKind
	ID              string
	TenantID        TenantID
	Roles           []Role
	Attributes      map[string]string
	AuthMethod      AuthMethod
	AuthenticatedAt time.Time
	ExpiresAt       time.Time
}

// Validate memeriksa kelengkapan dan bentuk principal.
func (p Principal) Validate() error {
	if err := p.Kind.Validate(); err != nil {
		return err
	}
	if err := ValidateID(p.ID, "principal ID", MaxIDBytes); err != nil {
		return err
	}
	if p.Kind != PrincipalLocal {
		if err := p.TenantID.Validate(); err != nil {
			return err
		}
		if err := p.AuthMethod.Validate(); err != nil {
			return err
		}
	} else {
		if !p.TenantID.IsZero() {
			if err := p.TenantID.Validate(); err != nil {
				return err
			}
		}
		if p.AuthMethod != "" {
			if err := p.AuthMethod.Validate(); err != nil {
				return err
			}
		}
	}
	if err := validateRoles(p.Roles); err != nil {
		return err
	}
	if err := validateAttributes(p.Attributes); err != nil {
		return err
	}
	if !p.AuthenticatedAt.IsZero() && !p.ExpiresAt.IsZero() && !p.ExpiresAt.After(p.AuthenticatedAt) {
		return fmt.Errorf("%w: principal expiry must be after authentication time", errs.ErrInvalidArgument)
	}
	return nil
}

// IsZero melaporkan principal nol (tidak ada identitas).
func (p Principal) IsZero() bool {
	return p.Kind == "" && p.ID == "" && p.TenantID.IsZero()
}

// Expired melaporkan principal melewati ExpiresAt menurut jam yang
// diberikan. ExpiresAt nol berarti tidak ada batas kedaluwarsa yang
// dinyatakan principal ini; pencabutan credential adalah tanggung
// jawab provider di T22.5, bukan bentuk nilai ini.
func (p Principal) Expired(now time.Time) bool {
	return !p.ExpiresAt.IsZero() && !now.Before(p.ExpiresAt)
}

// HasRole melaporkan principal memiliki role tertentu.
func (p Principal) HasRole(role Role) bool {
	for _, r := range p.Roles {
		if r == role {
			return true
		}
	}
	return false
}

// Attribute mengembalikan satu atribut principal. Atribut hanya boleh
// diisi batas autentikasi; tidak pernah dari output model.
func (p Principal) Attribute(key string) (string, bool) {
	v, ok := p.Attributes[key]
	return v, ok
}

// Clone mengembalikan salinan dalam principal agar mutasi slice/map
// pemanggil tidak mengubah nilai yang sudah diterbitkan.
func (p Principal) Clone() Principal {
	out := p
	if p.Roles != nil {
		out.Roles = append([]Role(nil), p.Roles...)
	}
	if p.Attributes != nil {
		out.Attributes = make(map[string]string, len(p.Attributes))
		for k, v := range p.Attributes {
			out.Attributes[k] = v
		}
	}
	return out
}

// ServiceIdentity adalah identitas workload milik satu tenant: worker,
// executor tool, atau layanan internal yang bertindak untuk satu
// tenant. Konversikan ke Principal lewat Principal sebelum dipakai
// untuk otorisasi. Bentuk ini tidak membawa rahasia apa pun.
type ServiceIdentity struct {
	ID         string
	TenantID   TenantID
	WorkerID   string
	Roles      []Role
	Attributes map[string]string
	AuthMethod AuthMethod
	ExpiresAt  time.Time
}

// Validate memeriksa service identity: tenant wajib, ID service dan
// worker (bila ada) valid, role/atribut terbatas.
func (s ServiceIdentity) Validate() error {
	if err := ValidateID(s.ID, "service ID", MaxIDBytes); err != nil {
		return err
	}
	if err := s.TenantID.Validate(); err != nil {
		return err
	}
	if s.WorkerID != "" {
		if err := ValidateID(s.WorkerID, "worker ID", MaxExtendedIDBytes); err != nil {
			return err
		}
	}
	if err := s.AuthMethod.Validate(); err != nil {
		return err
	}
	if err := validateRoles(s.Roles); err != nil {
		return err
	}
	return validateAttributes(s.Attributes)
}

// Principal mengonversi service identity menjadi Principal berperiksa
// PrincipalService. Pemanggil wajib memanggil Validate lebih dulu;
// konversi dari nilai tidak valid menghasilkan principal tidak valid.
func (s ServiceIdentity) Principal() Principal {
	return Principal{
		Kind:       PrincipalService,
		ID:         s.ID,
		TenantID:   s.TenantID,
		Roles:      append([]Role(nil), s.Roles...),
		Attributes: cloneAttributes(s.Attributes),
		AuthMethod: s.AuthMethod,
		ExpiresAt:  s.ExpiresAt,
	}
}

// ResourceOwner mencatat tenant dan pencipta pemilik satu resource.
// TenantID wajib: resource tanpa tenant yang jelas tidak boleh
// dilayani operasi terproteksi.
type ResourceOwner struct {
	TenantID    TenantID `json:"tenant_id"`
	PrincipalID string   `json:"principal_id,omitempty"`
	ServiceID   string   `json:"service_id,omitempty"`
}

// Validate memeriksa resource owner.
func (o ResourceOwner) Validate() error {
	if err := o.TenantID.Validate(); err != nil {
		return err
	}
	if o.PrincipalID != "" {
		if err := ValidateID(o.PrincipalID, "owner principal ID", MaxIDBytes); err != nil {
			return err
		}
	}
	if o.ServiceID != "" {
		if err := ValidateID(o.ServiceID, "owner service ID", MaxIDBytes); err != nil {
			return err
		}
	}
	return nil
}

// IsZero melaporkan owner kosong.
func (o ResourceOwner) IsZero() bool { return o == ResourceOwner{} }

// MatchesPrincipal melaporkan principal boleh diperlakukan sebagai
// pemilik resource ini: tenant sama, dan owner principal/service
// yang terdaftar (bila ada) cocok dengan principal.
func (o ResourceOwner) MatchesPrincipal(p Principal) bool {
	if o.TenantID.IsZero() || p.TenantID != o.TenantID {
		return false
	}
	if o.PrincipalID != "" && o.PrincipalID != p.ID {
		return false
	}
	if o.ServiceID != "" && (p.Kind != PrincipalService || o.ServiceID != p.ID) {
		return false
	}
	return true
}

func validateRoles(roles []Role) error {
	if len(roles) > MaxRoles {
		return fmt.Errorf("%w: role count exceeds %d", errs.ErrInvalidArgument, MaxRoles)
	}
	seen := make(map[Role]struct{}, len(roles))
	for _, role := range roles {
		if err := role.Validate(); err != nil {
			return err
		}
		if _, dup := seen[role]; dup {
			return fmt.Errorf("%w: duplicate role", errs.ErrInvalidArgument)
		}
		seen[role] = struct{}{}
	}
	return nil
}

func validateAttributes(attrs map[string]string) error {
	if len(attrs) > MaxAttributes {
		return fmt.Errorf("%w: attribute count exceeds %d", errs.ErrInvalidArgument, MaxAttributes)
	}
	for key, value := range attrs {
		if err := ValidateID(key, "attribute name", 64); err != nil {
			return err
		}
		if len(value) > MaxAttributeValueBytes {
			return fmt.Errorf("%w: attribute value exceeds %d bytes", errs.ErrInvalidArgument, MaxAttributeValueBytes)
		}
		if !utf8.ValidString(value) {
			return fmt.Errorf("%w: attribute value is not valid UTF-8", errs.ErrInvalidArgument)
		}
		for _, r := range value {
			if unicode.IsControl(r) {
				return fmt.Errorf("%w: attribute value contains a control character", errs.ErrInvalidArgument)
			}
		}
	}
	return nil
}

func cloneAttributes(attrs map[string]string) map[string]string {
	if attrs == nil {
		return nil
	}
	out := make(map[string]string, len(attrs))
	for k, v := range attrs {
		out[k] = v
	}
	return out
}
