// Package identity mendefinisikan kontrak identitas terpercaya untuk
// multi-tenant governance (T22.0/P26-001): tenant, principal, service
// identity, resource owner, dan konteks request.
//
// Nilai dari paket ini hanya boleh dibuat oleh batas autentikasi
// terpercaya: authenticator gateway/worker, credential provider, atau
// kode aplikasi in-process yang menyebut dirinya sendiri. Nilai tidak
// pernah boleh dibuat dari request body, header yang belum
// terautentikasi, isi dokumen, atau output model. Paket ini tidak
// melakukan autentikasi apa pun; paket ini hanya mendefinisikan bentuk
// identitas yang sudah terautentikasi dan cara membawanya lewat
// context.Context ke resource owner yang menegakkan otorisasi.
package identity

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas ukuran identifier identitas. Tenant, principal, dan service
// mengikuti kontrak 128 byte yang sudah dipakai gateway/inspect/
// observability; worker/run terdistribusi tetap 256 byte mengikuti
// distributed.Identity.
const (
	MaxIDBytes             = 128
	MaxExtendedIDBytes     = 256
	MaxRoles               = 32
	MaxAttributes          = 32
	MaxAttributeValueBytes = 256
)

const (
	maxAuthMethodBytes   = 64
	errInvalidIDTemplate = "%w: %s must be between 1 and %d bytes"
)

// TenantID mengidentifikasi satu tenant. Nilai kosong tidak valid untuk
// tenant mana pun; principal lokal tanpa tenant adalah pengecualian
// eksplisit yang hanya sah untuk PrincipalLocal.
type TenantID string

// String mengembalikan tenant ID apa adanya.
func (t TenantID) String() string { return string(t) }

// IsZero melaporkan tenant kosong.
func (t TenantID) IsZero() bool { return t == "" }

// Validate memeriksa tenant ID: 1 sampai MaxIDBytes byte, UTF-8 valid,
// tanpa spasi awal/akhir, dan tanpa karakter kontrol.
func (t TenantID) Validate() error {
	return ValidateID(string(t), "tenant ID", MaxIDBytes)
}

// ValidateID memeriksa satu identifier identitas terhadap batas yang
// diberikan: panjang 1..maxBytes byte, UTF-8 valid, tanpa spasi
// awal/akhir, dan tanpa karakter kontrol. Field tidak pernah dikutip
// nilainya di dalam error; hanya nama field dan batasnya.
func ValidateID(value, field string, maxBytes int) error {
	if len(value) == 0 || len(value) > maxBytes {
		return fmt.Errorf(errInvalidIDTemplate, errs.ErrInvalidArgument, field, maxBytes)
	}
	if !utf8.ValidString(value) {
		return fmt.Errorf("%w: %s is not valid UTF-8", errs.ErrInvalidArgument, field)
	}
	if strings.TrimSpace(value) != value {
		return fmt.Errorf("%w: %s has leading or trailing space", errs.ErrInvalidArgument, field)
	}
	for _, r := range value {
		if unicode.IsControl(r) {
			return fmt.Errorf("%w: %s contains a control character", errs.ErrInvalidArgument, field)
		}
	}
	return nil
}

// Role adalah nama peran yang diberikan ke principal oleh batas
// autentikasi. Peran buatan sendiri diizinkan selama memenuhi format
// identifier; peran umum disediakan sebagai konstanta.
type Role string

const (
	// RoleReader adalah peran baca umum untuk resource tenant sendiri.
	RoleReader Role = "reader"
	// RoleOperator adalah peran operasional tenant (load, kontrol
	// worker, override kuota yang diizinkan policy).
	RoleOperator Role = "operator"
	// RoleAdmin adalah peran administrasi tenant.
	RoleAdmin Role = "admin"
)

// Validate memeriksa role: 1 sampai MaxIDBytes byte dan lolos
// ValidateID.
func (r Role) Validate() error {
	return ValidateID(string(r), "role", MaxIDBytes)
}
