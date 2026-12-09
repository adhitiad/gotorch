package gateway

import (
	"context"
	"net/http"
	"strings"

	"github.com/adhitiad/gotorch/src/audit"
	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/identity"
)

// principalFromClient membangun identity.Principal dari identitas
// klien terautentikasi gateway (jembatan T22.0). Tenant dan key ID
// wajib ada; tanpa keduanya tidak ada principal yang valid dan
// jalur ClientIdentity lama tetap dipakai apa adanya.
func principalFromClient(id ClientIdentity) (identity.Principal, bool) {
	if id.TenantID == "" || id.KeyID == "" {
		return identity.Principal{}, false
	}
	scopes := make([]string, len(id.Scopes))
	for i, scope := range id.Scopes {
		scopes[i] = string(scope)
	}
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         id.KeyID,
		TenantID:   identity.TenantID(id.TenantID),
		Attributes: map[string]string{"scopes": strings.Join(scopes, ",")},
		AuthMethod: identity.AuthAPIKey,
	}
	if err := p.Validate(); err != nil {
		return identity.Principal{}, false
	}
	return p, true
}

// withClientIdentity menyimpan ClientIdentity dan, bila dapat
// dibangun, identity.Principal yang setara ke konteks request.
// Tenant routing selalu berasal dari identitas terautentikasi ini,
// tidak pernah dari body atau header klien.
func withClientIdentity(ctx context.Context, id ClientIdentity) context.Context {
	ctx = context.WithValue(ctx, identityKey{}, id)
	if p, ok := principalFromClient(id); ok {
		if withPrincipal, err := identity.WithPrincipal(ctx, p); err == nil {
			ctx = withPrincipal
		}
	}
	return ctx
}

// GatewayAuditSink mengadaptasi gateway AuditSink yang sudah ada
// ke audit.Store (T22.6): setiap event gateway menjadi audit
// record berantai-hash dengan tenant, actor key, action, dan
// outcome yang sama. Action gateway bertipe titik (misalnya
// "auth.failed") dipetakan ke bentuk action authz "resource:verb".
func GatewayAuditSink(store *audit.Store) AuditSink {
	if store == nil {
		return func(AuditEvent) {}
	}
	return func(ev AuditEvent) {
		category := audit.CategoryAuthorization
		if strings.HasPrefix(ev.Action, "auth.") || ev.Action == "auth.failed" {
			category = audit.CategoryAuthentication
		}
		outcome := audit.OutcomeFailure
		switch ev.Outcome {
		case "ok":
			outcome = audit.OutcomeSuccess
		case "denied":
			outcome = audit.OutcomeDenied
		}
		action := authz.Action(strings.ReplaceAll(ev.Action, ".", ":"))
		if !strings.Contains(string(action), ":") {
			action = authz.Action(string(action) + ":event")
		}
		if action.Validate() != nil {
			action = "gateway:event"
		}
		tenant := identity.TenantID(ev.TenantID)
		if tenant.Validate() != nil {
			tenant = ""
		}
		rec := audit.Record{
			Timestamp: ev.Time,
			TenantID:  tenant,
			Category:  category,
			Action:    action,
			Outcome:   outcome,
		}
		if ev.KeyID != "" && identity.ValidateID(ev.KeyID, "actor ID", identity.MaxIDBytes) == nil {
			rec.ActorKind = identity.PrincipalClient
			rec.ActorID = ev.KeyID
		}
		if ev.ModelID != "" && identity.ValidateID(ev.ModelID, "model ID", identity.MaxExtendedIDBytes) == nil {
			rec.ResourceKind = authz.ResourceModel
			rec.ResourceID = ev.ModelID
		}
		details := map[string]string{}
		if ev.RequestID != "" && identity.ValidateID(ev.RequestID, "request ID", identity.MaxIDBytes) == nil {
			details["request_id"] = ev.RequestID
		}
		if ev.WorkerID != "" && identity.ValidateID(ev.WorkerID, "worker ID", identity.MaxExtendedIDBytes) == nil {
			details["worker_id"] = ev.WorkerID
		}
		if len(details) > 0 {
			rec.Details = details
		}
		_, _, _ = store.Append(context.Background(), rec)
	}
}

// requestTenantID mengembalikan tenant terautentikasi dari konteks
// request HTTP, atau "" pada mode lokal tanpa autentikasi.
func requestTenantID(r *http.Request) string {
	id, _ := identityFrom(r)
	return id.TenantID
}
