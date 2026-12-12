package audit

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/quota"
)

// actionInvalidDecision adalah action audit pengganti ketika engine
// menolak action pemanggil karena formatnya tidak valid. Nilai asli
// tidak pernah disimpan karena tidak lolos validasi record.
const actionInvalidDecision authz.Action = "policy:invalid_action"

// RecordDecision implements authz.DecisionRecorder. Keputusan
// dicatat sebagai event authorization (atau artifact untuk
// resource artifact) dengan DecisionRef untuk diagnostics. Nilai
// action/resource/actor yang tidak valid disanitasi ke bentuk
// aman sehingga penolakan input tetap tercatat, bukan hilang.
func (s *Store) RecordDecision(principal identity.Principal, action authz.Action, resource authz.Resource, decision authz.Decision) {
	category := CategoryAuthorization
	if resource.Kind == authz.ResourceArtifact {
		category = CategoryArtifact
	}
	outcome := OutcomeDenied
	if decision.Allowed {
		outcome = OutcomeAllowed
	}
	tenant := resource.Owner.TenantID
	if tenant.Validate() != nil {
		tenant = principal.TenantID
		if tenant.Validate() != nil {
			tenant = ""
		}
	}
	actionOut := action
	if actionOut.Validate() != nil {
		actionOut = actionInvalidDecision
	}
	resourceKind := resource.Kind
	if resourceKind.Validate() != nil {
		resourceKind = ""
	}
	resourceID := resource.ID
	if resourceID != "" && identity.ValidateID(resourceID, "resource ID", maxResourceIDBytes) != nil {
		resourceID = ""
	}
	rec := Record{
		TenantID:     tenant,
		Category:     category,
		Action:       actionOut,
		Outcome:      outcome,
		ResourceKind: resourceKind,
		ResourceID:   resourceID,
	}
	if err := principal.Kind.Validate(); err == nil {
		rec.ActorKind = principal.Kind
	}
	if identity.ValidateID(principal.ID, "actor ID", maxActorIDBytes) == nil {
		rec.ActorID = principal.ID
	}
	// Untuk penolakan lintas tenant, record diatribusikan ke tenant
	// resource; tenant aktor disimpan sebagai detail agar penolakan
	// tetap dapat dicari dari sisi aktor.
	if principal.TenantID.Validate() == nil && principal.TenantID != tenant {
		rec.Details = map[string]string{"actor_tenant": string(principal.TenantID)}
	}
	ref := &DecisionRef{
		PolicyVersion: decision.PolicyVersion,
		ReasonCode:    decision.ReasonCode,
		RuleIndex:     decision.RuleIndex,
	}
	if ref.Validate() == nil {
		rec.Decision = ref
	}
	_, _, _ = s.Append(context.Background(), rec)
}

// RecordQuotaExceeded implements quota.ExceededRecorder.
func (s *Store) RecordQuotaExceeded(ctx context.Context, tenant identity.TenantID, dim quota.Dimension, limit int64, retryAfter time.Duration, permanent bool) {
	details := map[string]string{
		"dimension":      string(dim),
		"limit":          fmt.Sprint(limit),
		"permanent":      fmt.Sprint(permanent),
		"retry_after_ms": fmt.Sprint(retryAfter.Milliseconds()),
	}
	rec := Record{
		TenantID: tenant, Category: CategoryQuota, Action: "quota:exceeded",
		Outcome: OutcomeDenied, ResourceKind: authz.ResourceQuota, ResourceID: string(tenant), Details: details,
	}
	if p, ok := identity.PrincipalFromContext(ctx); ok {
		if p.Kind.Validate() == nil {
			rec.ActorKind = p.Kind
		}
		if identity.ValidateID(p.ID, "actor ID", maxActorIDBytes) == nil {
			rec.ActorID = p.ID
		}
	}
	_, _, _ = s.Append(ctx, rec)
}

// RecordCredentialEvent implements credential.EventRecorder.
func (s *Store) RecordCredentialEvent(ctx context.Context, action authz.Action, cred credential.Credential) {
	rec := Record{
		TenantID:     cred.TenantID,
		Category:     CategoryAdministrative,
		Action:       action,
		Outcome:      OutcomeSuccess,
		ResourceKind: authz.ResourceKind("credential"),
		ResourceID:   cred.ID,
		Details: map[string]string{
			"subject": cred.SubjectID,
			"kind":    string(cred.Kind),
		},
	}
	if cred.WorkerID != "" {
		rec.Details["worker_id"] = cred.WorkerID
	}
	if cred.ToolName != "" {
		rec.Details["tool"] = cred.ToolName
	}
	if p, ok := identity.PrincipalFromContext(ctx); ok && p.Kind.Validate() == nil {
		rec.ActorKind = p.Kind
		if identity.ValidateID(p.ID, "actor ID", maxActorIDBytes) == nil {
			rec.ActorID = p.ID
		}
	}
	_, _, _ = s.Append(ctx, rec)
}

// RecordAdmin mencatat satu tindakan administratif eksplisit oleh
// actor terhadap tenant target.
func (s *Store) RecordAdmin(ctx context.Context, actor identity.Principal, action authz.Action, tenant identity.TenantID, resourceKind authz.ResourceKind, resourceID string, details map[string]string) (Event, error) {
	rec := Record{
		TenantID:     tenant,
		Category:     CategoryAdministrative,
		Action:       action,
		Outcome:      OutcomeSuccess,
		ResourceKind: resourceKind,
		ResourceID:   resourceID,
		Details:      details,
	}
	if err := actor.Kind.Validate(); err == nil {
		rec.ActorKind = actor.Kind
	}
	rec.ActorID = actor.ID
	ev, _, err := s.Append(ctx, rec)
	return ev, err
}
