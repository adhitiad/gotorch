package authz

import (
	"fmt"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

const (
	maxRules          = 512
	maxActionsPerRule = 64
	maxKindsPerRule   = 16
	maxTenantsPerRule = 32
)

// Rule adalah satu pernyataan policy. Dimensi kosong di PrincipalKinds,
// Roles, TenantIDs, dan ResourceKinds berarti "semua" untuk dimensi
// itu, kecuali gerbang lintas tenant di bawah.
//
// Gerbang lintas tenant: rule tidak pernah cocok untuk principal yang
// tenantnya berbeda dari tenant resource owner, kecuali rule secara
// eksplisit menetapkan CrossTenant true. Hal yang sama berlaku untuk
// principal lokal tanpa tenant: ia berbeda dari tenant mana pun.
type Rule struct {
	Effect              Effect
	Actions             []Action
	ResourceKinds       []ResourceKind
	PrincipalKinds      []identity.PrincipalKind
	Roles               []identity.Role
	TenantIDs           []identity.TenantID
	OwnerPrincipal      bool
	PrincipalAttributes map[string]string
	ResourceAttributes  map[string]string
	CrossTenant         bool
}

// Validate memeriksa rule: effect dikenal, sedikitnya satu action,
// semua daftar terbatas dan tanpa duplikat, atribut terbatas.
func (r Rule) Validate() error {
	if err := r.Effect.Validate(); err != nil {
		return err
	}
	if len(r.Actions) == 0 {
		return fmt.Errorf("%w: rule needs at least one action", errs.ErrInvalidArgument)
	}
	if len(r.Actions) > maxActionsPerRule {
		return fmt.Errorf("%w: rule action count exceeds %d", errs.ErrInvalidArgument, maxActionsPerRule)
	}
	seenAction := make(map[Action]struct{}, len(r.Actions))
	for _, a := range r.Actions {
		if err := a.Validate(); err != nil {
			return err
		}
		if _, dup := seenAction[a]; dup {
			return fmt.Errorf("%w: duplicate action in rule", errs.ErrInvalidArgument)
		}
		seenAction[a] = struct{}{}
	}
	if len(r.ResourceKinds) > maxKindsPerRule {
		return fmt.Errorf("%w: rule resource kind count exceeds %d", errs.ErrInvalidArgument, maxKindsPerRule)
	}
	seenKind := make(map[ResourceKind]struct{}, len(r.ResourceKinds))
	for _, k := range r.ResourceKinds {
		if err := k.Validate(); err != nil {
			return err
		}
		if _, dup := seenKind[k]; dup {
			return fmt.Errorf("%w: duplicate resource kind in rule", errs.ErrInvalidArgument)
		}
		seenKind[k] = struct{}{}
	}
	if len(r.PrincipalKinds) > 8 {
		return fmt.Errorf("%w: rule principal kind count exceeds 8", errs.ErrInvalidArgument)
	}
	for _, k := range r.PrincipalKinds {
		if err := k.Validate(); err != nil {
			return err
		}
	}
	if len(r.Roles) > identity.MaxRoles {
		return fmt.Errorf("%w: rule role count exceeds %d", errs.ErrInvalidArgument, identity.MaxRoles)
	}
	seenRole := make(map[identity.Role]struct{}, len(r.Roles))
	for _, role := range r.Roles {
		if err := role.Validate(); err != nil {
			return err
		}
		if _, dup := seenRole[role]; dup {
			return fmt.Errorf("%w: duplicate role in rule", errs.ErrInvalidArgument)
		}
		seenRole[role] = struct{}{}
	}
	if len(r.TenantIDs) > maxTenantsPerRule {
		return fmt.Errorf("%w: rule tenant count exceeds %d", errs.ErrInvalidArgument, maxTenantsPerRule)
	}
	for _, t := range r.TenantIDs {
		if err := t.Validate(); err != nil {
			return err
		}
	}
	if err := validateAttributes(r.PrincipalAttributes); err != nil {
		return err
	}
	return validateAttributes(r.ResourceAttributes)
}

// matches melaporkan rule cocok dengan principal, action, dan resource
// yang sudah tervalidasi.
func (r Rule) matches(p identity.Principal, a Action, res Resource) bool {
	if !containsAction(r.Actions, a) {
		return false
	}
	if len(r.ResourceKinds) > 0 && !containsKind(r.ResourceKinds, res.Kind) {
		return false
	}
	if len(r.PrincipalKinds) > 0 && !containsPrincipalKind(r.PrincipalKinds, p.Kind) {
		return false
	}
	if p.TenantID != res.Owner.TenantID && !r.CrossTenant {
		return false
	}
	if len(r.TenantIDs) > 0 && !containsTenant(r.TenantIDs, p.TenantID) {
		return false
	}
	if len(r.Roles) > 0 && !hasAnyRole(p, r.Roles) {
		return false
	}
	if r.OwnerPrincipal && (res.Owner.PrincipalID == "" || res.Owner.PrincipalID != p.ID) {
		return false
	}
	for key, want := range r.PrincipalAttributes {
		got, ok := p.Attributes[key]
		if !ok || got != want {
			return false
		}
	}
	for key, want := range r.ResourceAttributes {
		got, ok := res.Attributes[key]
		if !ok || got != want {
			return false
		}
	}
	return true
}

// Policy adalah snapshot policy berversi. Version wajib positif dan
// harus naik setiap kali rule berubah; Engine menolak version yang
// tidak valid dan mengosongkan decision cache pada setiap update sah.
type Policy struct {
	Version int64
	Rules   []Rule
}

// Validate memeriksa policy: version positif, jumlah rule terbatas,
// setiap rule valid.
func (p Policy) Validate() error {
	if p.Version < 1 {
		return fmt.Errorf("%w: policy version must be positive", errs.ErrInvalidArgument)
	}
	if len(p.Rules) > maxRules {
		return fmt.Errorf("%w: policy rule count exceeds %d", errs.ErrInvalidArgument, maxRules)
	}
	for i := range p.Rules {
		if err := p.Rules[i].Validate(); err != nil {
			return err
		}
	}
	return nil
}

// Clone mengembalikan salinan dalam policy.
func (p Policy) Clone() Policy {
	out := Policy{Version: p.Version}
	if p.Rules != nil {
		out.Rules = make([]Rule, len(p.Rules))
		for i, rule := range p.Rules {
			out.Rules[i] = cloneRule(rule)
		}
	}
	return out
}

func cloneRule(r Rule) Rule {
	out := r
	out.Actions = append([]Action(nil), r.Actions...)
	out.ResourceKinds = append([]ResourceKind(nil), r.ResourceKinds...)
	out.PrincipalKinds = append([]identity.PrincipalKind(nil), r.PrincipalKinds...)
	out.Roles = append([]identity.Role(nil), r.Roles...)
	out.TenantIDs = append([]identity.TenantID(nil), r.TenantIDs...)
	out.PrincipalAttributes = cloneAttributes(r.PrincipalAttributes)
	out.ResourceAttributes = cloneAttributes(r.ResourceAttributes)
	return out
}

// Kode alasan keputusan. Nilai distabilkan untuk audit dan metrik;
// tidak pernah memuat prompt, isi dokumen, atau secret.
const (
	ReasonAllow           = "allow"
	ReasonExplicitDeny    = "explicit_deny"
	ReasonNoAllowRule     = "no_allow_rule"
	ReasonUnauthenticated = "unauthenticated"
	ReasonExpired         = "expired"
	ReasonInvalidAction   = "invalid_action"
	ReasonInvalidResource = "invalid_resource"
)

// Decision adalah hasil satu evaluasi policy.
type Decision struct {
	Allowed       bool
	ReasonCode    string
	PolicyVersion int64
	RuleIndex     int
}

// Err mengembalikan error untuk keputusan tolak: ErrUnauthenticated
// untuk principal tidak valid atau kedaluwarsa, ErrUnauthorized untuk
// penolakan policy. Keputusan izinkan menghasilkan nil.
func (d Decision) Err() error {
	if d.Allowed {
		return nil
	}
	if d.ReasonCode == ReasonUnauthenticated || d.ReasonCode == ReasonExpired {
		return fmt.Errorf("%w: %s", errs.ErrUnauthenticated, d.ReasonCode)
	}
	return fmt.Errorf("%w: %s", errs.ErrUnauthorized, d.ReasonCode)
}

func validateAttributes(attrs map[string]string) error {
	if len(attrs) > identity.MaxAttributes {
		return fmt.Errorf("%w: attribute count exceeds %d", errs.ErrInvalidArgument, identity.MaxAttributes)
	}
	for key, value := range attrs {
		if err := identity.ValidateID(key, "attribute name", 64); err != nil {
			return err
		}
		if len(value) > maxAttributeValueByte {
			return fmt.Errorf("%w: attribute value exceeds %d bytes", errs.ErrInvalidArgument, maxAttributeValueByte)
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

func containsAction(list []Action, a Action) bool {
	for _, x := range list {
		if x == a {
			return true
		}
	}
	return false
}

func containsKind(list []ResourceKind, k ResourceKind) bool {
	for _, x := range list {
		if x == k {
			return true
		}
	}
	return false
}

func containsPrincipalKind(list []identity.PrincipalKind, k identity.PrincipalKind) bool {
	for _, x := range list {
		if x == k {
			return true
		}
	}
	return false
}

func containsTenant(list []identity.TenantID, t identity.TenantID) bool {
	for _, x := range list {
		if x == t {
			return true
		}
	}
	return false
}

func hasAnyRole(p identity.Principal, roles []identity.Role) bool {
	for _, role := range roles {
		if p.HasRole(role) {
			return true
		}
	}
	return false
}
