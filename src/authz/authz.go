// Package authz mendefinisikan evaluasi policy otorisasi terpadu
// untuk multi-tenant governance (T22.1/P26-002): action dan resource
// bertipe, rule role- dan atribut-based dengan semantik
// deny-by-default, policy berversi, decision cache terbatas dengan
// invalidasi eksplisit, dan jangkar agar output model tidak dapat
// menambah capability.
//
// Paket ini hanya mengevaluasi policy. Paket ini tidak membuka
// jaringan, tidak membaca file, dan tidak menetapkan principal:
// principal selalu datang dari src/identity dan hanya boleh dibuat
// oleh batas autentikasi terpercaya. Atribut resource adalah metadata
// dari resource owner, tidak pernah dari output model atau tool.
package authz

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

const (
	maxTokenBytes         = 64
	maxResourceIDBytes    = 256
	maxAttributeValueByte = identity.MaxAttributeValueBytes
)

// Action adalah operasi bertipe pada satu kelas resource, berbentuk
// "resource:verb" dengan huruf kecil, digit, dan - _ . saja.
type Action string

const (
	ActionModelRead       Action = "model:read"
	ActionModelLoad       Action = "model:load"
	ActionModelUnload     Action = "model:unload"
	ActionArtifactRead    Action = "artifact:read"
	ActionArtifactPublish Action = "artifact:publish"
	ActionArtifactDelete  Action = "artifact:delete"
	ActionSessionCreate   Action = "session:create"
	ActionSessionDelete   Action = "session:delete"
	ActionInferenceCreate Action = "inference:create"
	ActionDocumentRead    Action = "document:read"
	ActionDocumentWrite   Action = "document:write"
	ActionDocumentDelete  Action = "document:delete"
	ActionRetrievalRead   Action = "retrieval:read"
	ActionToolInvoke      Action = "tool:invoke"
	ActionWorkerRegister  Action = "worker:register"
	ActionWorkerControl   Action = "worker:control"
	ActionQuotaOverride   Action = "quota:override"
	ActionAuditRead       Action = "audit:read"
	ActionPolicyRead      Action = "policy:read"
	ActionPolicyUpdate    Action = "policy:update"
)

// Validate memeriksa format action: tepat satu ":" dengan kedua sisi
// tidak kosong, total tidak lebih dari 64 byte.
func (a Action) Validate() error {
	s := string(a)
	if len(s) == 0 || len(s) > maxTokenBytes {
		return fmt.Errorf("%w: action must be between 1 and %d bytes", errs.ErrInvalidArgument, maxTokenBytes)
	}
	resource, verb, found := strings.Cut(s, ":")
	if !found || resource == "" || verb == "" || strings.Contains(verb, ":") {
		return fmt.Errorf("%w: action must have form resource:verb", errs.ErrInvalidArgument)
	}
	if !validToken(resource) || !validToken(verb) {
		return fmt.Errorf("%w: action contains invalid characters", errs.ErrInvalidArgument)
	}
	return nil
}

// ResourceKind adalah kelas resource yang dilindungi policy.
type ResourceKind string

const (
	ResourceModel    ResourceKind = "model"
	ResourceArtifact ResourceKind = "artifact"
	ResourceSession  ResourceKind = "session"
	ResourceDocument ResourceKind = "document"
	ResourceTool     ResourceKind = "tool"
	ResourceWorker   ResourceKind = "worker"
	ResourceTenant   ResourceKind = "tenant"
	ResourceQuota    ResourceKind = "quota"
	ResourceAudit    ResourceKind = "audit"
	ResourcePolicy   ResourceKind = "policy"
)

// Validate memeriksa format resource kind: 1 sampai 64 byte token
// huruf kecil yang sama dengan sisi action.
func (k ResourceKind) Validate() error {
	if len(k) == 0 || len(k) > maxTokenBytes || !validToken(string(k)) {
		return fmt.Errorf("%w: invalid resource kind", errs.ErrInvalidArgument)
	}
	return nil
}

// AllActions mengembalikan seluruh action bawaan yang dikenal paket
// ini dalam urutan tetap.
func AllActions() []Action {
	return []Action{
		ActionModelRead, ActionModelLoad, ActionModelUnload,
		ActionArtifactRead, ActionArtifactPublish, ActionArtifactDelete,
		ActionSessionCreate, ActionSessionDelete, ActionInferenceCreate,
		ActionDocumentRead, ActionDocumentWrite, ActionDocumentDelete,
		ActionRetrievalRead, ActionToolInvoke,
		ActionWorkerRegister, ActionWorkerControl,
		ActionQuotaOverride, ActionAuditRead,
		ActionPolicyRead, ActionPolicyUpdate,
	}
}

// Resource adalah resource yang hendak diakses. Owner adalah
// resource owner dari src/identity; tenant owner wajib agar scope
// selalu jelas. Attributes adalah metadata tepercaya dari resource
// owner, bukan klaim pemanggil atau output model.
type Resource struct {
	Kind       ResourceKind
	ID         string
	Owner      identity.ResourceOwner
	Attributes map[string]string
}

// Validate memeriksa resource: kind valid, ID 1 sampai 256 byte,
// owner valid dengan tenant wajib, atribut terbatas.
func (r Resource) Validate() error {
	if err := r.Kind.Validate(); err != nil {
		return err
	}
	if err := identity.ValidateID(r.ID, "resource ID", maxResourceIDBytes); err != nil {
		return err
	}
	if err := r.Owner.Validate(); err != nil {
		return err
	}
	return validateAttributes(r.Attributes)
}

// Effect adalah keputusan satu rule bila cocok.
type Effect string

const (
	// EffectAllow mengizinkan operasi bila rule cocok dan tidak ada
	// rule deny yang cocok.
	EffectAllow Effect = "allow"
	// EffectDeny menolak operasi bila rule cocok, dan selalu
	// mengalahkan allow.
	EffectDeny Effect = "deny"
)

// Validate memeriksa effect dikenal.
func (e Effect) Validate() error {
	if e != EffectAllow && e != EffectDeny {
		return fmt.Errorf("%w: unknown policy effect", errs.ErrInvalidArgument)
	}
	return nil
}

func validToken(s string) bool {
	for _, r := range s {
		ok := r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '-' || r == '_' || r == '.'
		if !ok {
			return false
		}
	}
	return len(s) > 0
}
