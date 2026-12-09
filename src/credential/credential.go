// Package credential mendefinisikan credential scoped dan
// credential provider untuk multi-tenant governance
// (T22.5/P26-006): API key klien, token service/worker, dan secret
// tool dengan rotasi, kedaluwarsa, dan pencabutan.
//
// Secret hanya pernah ada sesaat pada saat penerbitan dan
// penyajian. Provider menyimpan hash, bukan secret; metadata
// credential yang keluar dari provider tidak pernah memuat secret
// maupun hash. Manager secret eksternal adalah adapter opsional di
// belakang interface Provider, bukan dependensi inti.
package credential

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// Sentinel kegagalan credential. Semua kegagalan autentikasi juga
// membungkus errs.ErrUnauthenticated agar boundary dapat
// memetakannya ke penolakan 401 tanpa membedakan penyebabnya ke
// pemanggil tak tepercaya.
var (
	// ErrCredentialInvalid berarti secret tidak cocok dengan
	// credential terdaftar mana pun.
	ErrCredentialInvalid = errors.New("gotorch: credential invalid")
	// ErrCredentialExpired berarti credential melewati ExpiresAt.
	ErrCredentialExpired = errors.New("gotorch: credential expired")
	// ErrCredentialRevoked berarti credential telah dicabut.
	ErrCredentialRevoked = errors.New("gotorch: credential revoked")
	// ErrCredentialNotYetValid berarti credential belum mencapai
	// NotBefore.
	ErrCredentialNotYetValid = errors.New("gotorch: credential not yet valid")
)

const (
	maxIDBytes              = 128
	maxWorkerIDBytes        = 256
	maxToolNameBytes        = 128
	maxActionsPerCredential = 64
	maxSecretScopes         = 32
	maxSecretScopeBytes     = 128
	minSecretBytes          = 16
	maxSecretBytes          = 256
	defaultRotationOverlap  = time.Hour
	secretBytes             = 32
	credentialIDRandomBytes = 8
)

// Kind adalah kelas credential dan bentuk principal yang dihasilkannya.
type Kind string

const (
	// KindAPIKey adalah credential klien API; principal-nya
	// PrincipalClient.
	KindAPIKey Kind = "api-key"
	// KindService adalah token workload/service/worker;
	// principal-nya PrincipalService.
	KindService Kind = "service"
	// KindTool adalah secret scoped satu tool; principal-nya
	// PrincipalService dengan subject operator tool.
	KindTool Kind = "tool"
)

// Validate memeriksa kind dikenal.
func (k Kind) Validate() error {
	switch k {
	case KindAPIKey, KindService, KindTool:
		return nil
	default:
		return fmt.Errorf("%w: unknown credential kind", errs.ErrInvalidArgument)
	}
}

// Credential adalah metadata credential terdaftar. Struct ini tidak
// pernah memuat secret atau hash dan aman untuk dicatat serta
// diserialisasi.
type Credential struct {
	ID           string            `json:"id"`
	TenantID     identity.TenantID `json:"tenant_id"`
	SubjectID    string            `json:"subject_id"`
	Kind         Kind              `json:"kind"`
	WorkerID     string            `json:"worker_id,omitempty"`
	ToolName     string            `json:"tool_name,omitempty"`
	Actions      []authz.Action    `json:"actions,omitempty"`
	SecretScopes []string          `json:"secret_scopes,omitempty"`
	NotBefore    time.Time         `json:"not_before,omitempty"`
	ExpiresAt    time.Time         `json:"expires_at,omitempty"`
	Revoked      bool              `json:"revoked,omitempty"`
}

// Validate memeriksa metadata credential: tenant dan subject wajib,
// field khusus kind konsisten, dan scope terbatas tanpa duplikat.
func (c Credential) Validate() error {
	if err := identity.ValidateID(c.ID, "credential ID", maxIDBytes); err != nil {
		return err
	}
	if err := c.TenantID.Validate(); err != nil {
		return err
	}
	if err := identity.ValidateID(c.SubjectID, "credential subject ID", maxIDBytes); err != nil {
		return err
	}
	if err := c.Kind.Validate(); err != nil {
		return err
	}
	switch c.Kind {
	case KindService:
		if c.WorkerID != "" {
			if err := identity.ValidateID(c.WorkerID, "worker ID", maxWorkerIDBytes); err != nil {
				return err
			}
		}
		if c.ToolName != "" {
			return fmt.Errorf("%w: service credential must not name a tool", errs.ErrInvalidArgument)
		}
	case KindTool:
		if err := identity.ValidateID(c.ToolName, "tool name", maxToolNameBytes); err != nil {
			return err
		}
		if c.WorkerID != "" {
			return fmt.Errorf("%w: tool credential must not name a worker", errs.ErrInvalidArgument)
		}
	case KindAPIKey:
		if c.WorkerID != "" || c.ToolName != "" {
			return fmt.Errorf("%w: API key credential must not name a worker or tool", errs.ErrInvalidArgument)
		}
	}
	if len(c.Actions) > maxActionsPerCredential {
		return fmt.Errorf("%w: credential action count exceeds %d", errs.ErrInvalidArgument, maxActionsPerCredential)
	}
	seenAction := make(map[authz.Action]struct{}, len(c.Actions))
	for _, action := range c.Actions {
		if err := action.Validate(); err != nil {
			return err
		}
		if _, dup := seenAction[action]; dup {
			return fmt.Errorf("%w: duplicate credential action", errs.ErrInvalidArgument)
		}
		seenAction[action] = struct{}{}
	}
	if len(c.SecretScopes) > maxSecretScopes {
		return fmt.Errorf("%w: credential secret scope count exceeds %d", errs.ErrInvalidArgument, maxSecretScopes)
	}
	seenScope := make(map[string]struct{}, len(c.SecretScopes))
	for _, scope := range c.SecretScopes {
		if err := validateScope(scope); err != nil {
			return err
		}
		if _, dup := seenScope[scope]; dup {
			return fmt.Errorf("%w: duplicate credential secret scope", errs.ErrInvalidArgument)
		}
		seenScope[scope] = struct{}{}
	}
	if !c.NotBefore.IsZero() && !c.ExpiresAt.IsZero() && !c.ExpiresAt.After(c.NotBefore) {
		return fmt.Errorf("%w: credential expiry must be after its start", errs.ErrInvalidArgument)
	}
	return nil
}

// Clone mengembalikan salinan metadata credential.
func (c Credential) Clone() Credential {
	out := c
	out.Actions = append([]authz.Action(nil), c.Actions...)
	out.SecretScopes = append([]string(nil), c.SecretScopes...)
	return out
}

// AllowsAction melaporkan action termasuk scope credential ini.
// Daftar action kosong berarti tidak ada action yang diberikan
// secara eksplisit oleh credential ini (least-privilege default).
func (c Credential) AllowsAction(action authz.Action) bool {
	for _, allowed := range c.Actions {
		if allowed == action {
			return true
		}
	}
	return false
}

// HasSecretScope melaporkan scope rahasia tool termasuk dalam
// credential ini.
func (c Credential) HasSecretScope(scope string) bool {
	for _, allowed := range c.SecretScopes {
		if allowed == scope {
			return true
		}
	}
	return false
}

// Expired melaporkan credential melewati ExpiresAt menurut jam yang
// diberikan. Nol berarti tanpa kedaluwarsa yang dinyatakan.
func (c Credential) Expired(now time.Time) bool {
	return !c.ExpiresAt.IsZero() && !now.Before(c.ExpiresAt)
}

// NotYetValid melaporkan credential belum mencapai NotBefore.
func (c Credential) NotYetValid(now time.Time) bool {
	return !c.NotBefore.IsZero() && now.Before(c.NotBefore)
}

// Principal membangun identity.Principal yang sesuai dengan
// credential ini. Hasilnya wajib divalidasi pemanggil bila
// credential berasal dari provider eksternal yang tidak tepercaya.
func (c Credential) Principal() identity.Principal {
	kind := identity.PrincipalClient
	method := identity.AuthAPIKey
	switch c.Kind {
	case KindService:
		kind = identity.PrincipalService
		method = identity.AuthServiceToken
	case KindTool:
		kind = identity.PrincipalService
		method = identity.AuthToolSecret
	}
	p := identity.Principal{
		Kind:       kind,
		ID:         c.SubjectID,
		TenantID:   c.TenantID,
		AuthMethod: method,
		ExpiresAt:  c.ExpiresAt,
	}
	attrs := make(map[string]string, 2)
	if c.WorkerID != "" {
		attrs["worker_id"] = c.WorkerID
	}
	if c.ToolName != "" {
		attrs["tool"] = c.ToolName
	}
	if len(attrs) > 0 {
		p.Attributes = attrs
	}
	return p
}

// Authenticated adalah hasil autentikasi yang berhasil: principal
// untuk konteks dan metadata credential asalnya.
type Authenticated struct {
	Principal         identity.Principal
	Credential        Credential
	ViaPreviousSecret bool
}

// Validate memeriksa principal dan credential konsisten satu sama
// lain (tenant dan subject sama).
func (a Authenticated) Validate() error {
	if err := a.Principal.Validate(); err != nil {
		return err
	}
	if err := a.Credential.Validate(); err != nil {
		return err
	}
	if a.Principal.TenantID != a.Credential.TenantID || a.Principal.ID != a.Credential.SubjectID {
		return fmt.Errorf("%w: authenticated principal does not match credential", errs.ErrInvalidArgument)
	}
	return nil
}

func validateScope(scope string) error {
	if len(scope) == 0 || len(scope) > maxSecretScopeBytes {
		return fmt.Errorf("%w: credential secret scope must be between 1 and %d bytes", errs.ErrInvalidArgument, maxSecretScopeBytes)
	}
	for _, r := range scope {
		if r < 0x21 || r == 0x7f {
			return fmt.Errorf("%w: credential secret scope contains control or space characters", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func validateSecret(secret string) error {
	if len(secret) < minSecretBytes || len(secret) > maxSecretBytes {
		return fmt.Errorf("%w: credential secret length must be between %d and %d bytes", errs.ErrInvalidArgument, minSecretBytes, maxSecretBytes)
	}
	if strings.TrimSpace(secret) != secret {
		return fmt.Errorf("%w: credential secret contains surrounding whitespace", errs.ErrInvalidArgument)
	}
	for _, r := range secret {
		if r < 0x21 || r == 0x7f {
			return fmt.Errorf("%w: credential secret contains control or space characters", errs.ErrInvalidArgument)
		}
	}
	return nil
}
