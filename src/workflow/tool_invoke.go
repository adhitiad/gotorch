package workflow

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/observability"
)

// Invoke menegakkan policy lalu menjalankan handler tool dengan timeout,
// batas konkurensi, retry sesuai klasifikasi idempotency, dan batas ukuran
// hasil. Handler berjalan in-process; registry bukan sandbox.
func (r *ToolRegistry) Invoke(ctx context.Context, policy ToolPolicy, call ToolCall) (result any, err error) {
	if r == nil {
		return nil, errs.ErrInvalidArgument
	}
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r.Tracer != nil {
		var span *observability.Span
		ctx, span = r.Tracer.Start(ctx, observability.StageToolExecution)
		defer func() { span.EndWithCategory(err, toolSpanCategory(err)) }()
	}
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	tool, err := r.Lookup(call.Name, call.Version)
	if err != nil {
		return nil, err
	}
	allowed := false
	for _, name := range policy.AllowedTools {
		if name == tool.Name {
			allowed = true
			break
		}
	}
	if !allowed {
		return nil, fmt.Errorf("%w: tool %q not in run allowlist", ErrToolNotAllowed, tool.Name)
	}
	grantedCaps := make(map[ToolCapability]bool, len(policy.AllowedCapabilities))
	for _, cap := range policy.AllowedCapabilities {
		grantedCaps[cap] = true
	}
	for _, req := range tool.RequiredCapabilities {
		if !grantedCaps[req] {
			return nil, fmt.Errorf("%w: tool %s requires capability %q", ErrToolPolicyDenied, toolKey(tool.Name, tool.Version), req)
		}
	}
	grantedScopes := make(map[string]bool, len(policy.SecretScopes))
	for _, scope := range policy.SecretScopes {
		grantedScopes[scope] = true
	}
	for _, req := range tool.RequiredSecretScopes {
		if !grantedScopes[req] {
			return nil, fmt.Errorf("%w: tool %s requires secret scope %q", ErrToolPolicyDenied, toolKey(tool.Name, tool.Version), req)
		}
	}
	effectiveTenant := policy.TenantID
	if tenant, present, terr := workflowTenantScope(ctx); terr != nil {
		return nil, terr
	} else if present {
		if effectiveTenant == "" {
			effectiveTenant = string(tenant)
		} else if effectiveTenant != string(tenant) {
			return nil, fmt.Errorf("%w: tool policy tenant does not match authenticated principal", errs.ErrTenantMismatch)
		}
	}
	// Tenant efektif boleh berasal dari policy atau dari principal
	// terautentikasi; keduanya memenuhi syarat tool tenant-scoped.
	if tool.TenantScoped && !nonEmptyTrimmed(effectiveTenant) {
		return nil, fmt.Errorf("%w: tool %s requires tenant scope", ErrToolPolicyDenied, toolKey(tool.Name, tool.Version))
	}
	if auth, ok := credential.AuthenticatedFromContext(ctx); ok {
		cred := auth.Credential
		if effectiveTenant != "" && string(cred.TenantID) != effectiveTenant {
			return nil, fmt.Errorf("%w: credential tenant does not match tool tenant", errs.ErrTenantMismatch)
		}
		if cred.Kind == credential.KindTool {
			if cred.ToolName != tool.Name {
				return nil, fmt.Errorf("%w: tool credential is scoped to another tool", ErrToolPolicyDenied)
			}
			for _, req := range tool.RequiredSecretScopes {
				if !cred.HasSecretScope(req) {
					return nil, fmt.Errorf("%w: tool credential lacks required secret scope", ErrToolPolicyDenied)
				}
			}
		}
		if cred.Kind == credential.KindService && len(cred.Actions) > 0 && !cred.AllowsAction(authz.ActionToolInvoke) {
			return nil, fmt.Errorf("%w: service credential lacks tool invocation scope", ErrToolPolicyDenied)
		}
	}
	if tool.ValidateInput != nil {
		if err := tool.ValidateInput(call.Input); err != nil {
			return nil, fmt.Errorf("%w: tool %s input validation: %w", errs.ErrInvalidArgument, toolKey(tool.Name, tool.Version), err)
		}
	}

	idempotency := tool.Idempotency.normalized()
	computedKey := ""
	var inflight *toolInflightCall
	if idempotency == IdempotencyKeyed {
		if !nonEmptyTrimmed(call.IdempotencyKey) {
			return nil, fmt.Errorf("%w: tool %s requires an idempotency key", errs.ErrInvalidArgument, toolKey(tool.Name, tool.Version))
		}
		computedKey = strings.Join([]string{effectiveTenant, tool.Name, tool.Version, call.IdempotencyKey}, "|")
		r.mu.Lock()
		if cached, ok := r.results[computedKey]; ok {
			r.mu.Unlock()
			return cached, nil
		}
		if r.inflight == nil {
			r.inflight = map[string]*toolInflightCall{}
		}
		if existing, ok := r.inflight[computedKey]; ok {
			// Duplikat konkuren: tunggu pemimpin selesai dan berbagi
			// hasilnya; jangan eksekusi handler kedua kalinya.
			r.mu.Unlock()
			select {
			case <-existing.done:
				if existing.err != nil {
					return nil, existing.err
				}
				return existing.result, nil
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		inflight = &toolInflightCall{done: make(chan struct{})}
		r.inflight[computedKey] = inflight
		r.mu.Unlock()
	}

	execute := func() (any, error) {

		r.mu.Lock()
		if err := r.checkRateLocked(&tool, effectiveTenant, time.Now()); err != nil {
			r.mu.Unlock()
			return nil, err
		}
		var sem chan struct{}
		if tool.MaxConcurrent > 0 {
			sem = r.sems[toolKey(tool.Name, tool.Version)]
		}
		r.mu.Unlock()

		if sem != nil {
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}

		attempts := tool.Retry.attempts()
		var lastErr error
		for attempt := 1; attempt <= attempts; attempt++ {
			attemptCtx := ctx
			cancel := context.CancelFunc(nil)
			if tool.Timeout > 0 {
				attemptCtx, cancel = context.WithTimeout(ctx, tool.Timeout)
			}
			attemptCall := call
			attemptCall.Version = tool.Version
			attemptCall.TenantID = effectiveTenant
			attemptCall.Attempt = attempt
			out, handlerErr := tool.Handler(attemptCtx, attemptCall)
			if cancel != nil {
				cancel()
			}
			if handlerErr == nil {
				if tool.ValidateOutput != nil {
					if verr := tool.ValidateOutput(out); verr != nil {
						return nil, fmt.Errorf("%w: tool %s output validation: %w", errs.ErrInvalidArgument, toolKey(tool.Name, tool.Version), verr)
					}
				}
				if tool.MaxResultBytes > 0 {
					if size := estimateOutputBytes(out); size > tool.MaxResultBytes {
						return nil, fmt.Errorf("%w: tool %s result %d bytes exceeds limit %d", errs.ErrResourceExhausted, toolKey(tool.Name, tool.Version), size, tool.MaxResultBytes)
					}
				}
				return out, nil
			}
			lastErr = handlerErr
			if attempt < attempts {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				if tool.Retry != nil && tool.Retry.Backoff > 0 {
					select {
					case <-ctx.Done():
						return nil, ctx.Err()
					case <-time.After(tool.Retry.Backoff):
					}
				}
			}
		}
		return nil, fmt.Errorf("tool %s failed after %d attempt(s): %w", toolKey(tool.Name, tool.Version), attempts, lastErr)
	}

	if inflight != nil {
		// Handler panic tidak boleh meracuni entri inflight selamanya:
		// bersihkan entri dan bangunkan penunggu dengan error, lalu
		// panic diteruskan ke pemanggil (yang boleh me-recover).
		defer func() {
			if p := recover(); p != nil {
				r.mu.Lock()
				if r.inflight[computedKey] == inflight {
					inflight.err = fmt.Errorf("%w: tool handler panic: %v", errs.ErrInvalidState, p)
					delete(r.inflight, computedKey)
					close(inflight.done)
				}
				r.mu.Unlock()
				panic(p)
			}
		}()
	}

	out, err := execute()
	if inflight != nil {
		r.mu.Lock()
		if err == nil {
			if r.results == nil {
				r.results = map[string]any{}
			}
			if _, exists := r.results[computedKey]; !exists {
				r.resultsOrder = append(r.resultsOrder, computedKey)
			}
			r.results[computedKey] = out
			for len(r.results) > maxToolIdempotentResults && len(r.resultsOrder) > 0 {
				oldest := r.resultsOrder[0]
				r.resultsOrder = r.resultsOrder[1:]
				delete(r.results, oldest)
			}
			inflight.result = out
		} else {
			inflight.err = err
		}
		delete(r.inflight, computedKey)
		close(inflight.done)
		r.mu.Unlock()
		if err == nil {
			r.effects.Commit(computedKey)
		}
	}
	return out, err
}

// toolSpanCategory memetakan sentinel khas workflow ke taksonomi
// observability tertutup. None berarti turunkan dari Classify inti.
func toolSpanCategory(err error) observability.ErrorCategory {
	switch {
	case err == nil:
		return observability.ErrorCategoryNone
	case errors.Is(err, ErrToolNotAllowed), errors.Is(err, ErrToolPolicyDenied):
		return observability.ErrorCategoryUnauthorized
	case errors.Is(err, ErrToolNotRegistered):
		return observability.ErrorCategoryNotFound
	case errors.Is(err, ErrToolRateLimited):
		return observability.ErrorCategoryResourceExhausted
	default:
		return observability.ErrorCategoryNone
	}
}

// ToolHandler menyesuaikan registry+policy menjadi NodeFunc untuk node
// tool. Input node tunggal diteruskan langsung; banyak input diteruskan
// sebagai map. Kunci idempotency dasar digabung dengan nomor iterasi node.
func ToolHandler(registry *ToolRegistry, policy ToolPolicy, name, version, idempotencyBase string) NodeFunc {
	return func(ctx context.Context, in NodeInput) (any, error) {
		var input any = in.WorkflowInput
		switch len(in.Inputs) {
		case 1:
			for _, v := range in.Inputs {
				input = v
			}
		case 0:
		default:
			input = in.Inputs
		}
		key := idempotencyBase
		if key != "" {
			key = fmt.Sprintf("%s#%d", key, in.Iteration)
		}
		return registry.Invoke(ctx, policy, ToolCall{
			Name:           name,
			Version:        version,
			Input:          input,
			IdempotencyKey: key,
		})
	}
}

// Tools mengembalikan salinan semua tool terurut nama lalu versi naik.
func (r *ToolRegistry) Tools() []Tool {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	names := make([]string, 0, len(r.tools))
	for name := range r.tools {
		names = append(names, name)
	}
	sort.Strings(names)
	var out []Tool
	for _, name := range names {
		for _, tool := range r.tools[name] {
			out = append(out, tool.clone())
		}
	}
	return out
}

func (r *ToolRegistry) checkRateLocked(tool *Tool, tenantID string, now time.Time) error {
	if tool.RateLimit == nil || tool.RateLimit.MaxCalls <= 0 {
		return nil
	}
	// Bucket rate dipartisi per tenant efektif agar satu tenant
	// yang berisik tidak menghabiskan jatah tenant lain (T22.4).
	key := tenantID + "\x00" + toolKey(tool.Name, tool.Version)
	cutoff := now.Add(-tool.RateLimit.Window)
	log := r.callLog[key]
	kept := log[:0]
	for _, ts := range log {
		if ts.After(cutoff) {
			kept = append(kept, ts)
		}
	}
	r.callLog[key] = kept
	if len(kept) >= tool.RateLimit.MaxCalls {
		return fmt.Errorf("%w: %w: tool %s rate limit %d/%s exceeded", ErrToolRateLimited, errs.ErrResourceExhausted, key, tool.RateLimit.MaxCalls, tool.RateLimit.Window)
	}
	r.callLog[key] = append(kept, now)
	return nil
}
