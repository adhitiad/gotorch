package workflow

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Invoke menegakkan policy lalu menjalankan handler tool dengan timeout,
// batas konkurensi, retry sesuai klasifikasi idempotency, dan batas ukuran
// hasil. Handler berjalan in-process; registry bukan sandbox.
func (r *ToolRegistry) Invoke(ctx context.Context, policy ToolPolicy, call ToolCall) (any, error) {
	if r == nil {
		return nil, errs.ErrInvalidArgument
	}
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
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
	if tool.TenantScoped && !nonEmptyTrimmed(policy.TenantID) {
		return nil, fmt.Errorf("%w: tool %s requires tenant scope", ErrToolPolicyDenied, toolKey(tool.Name, tool.Version))
	}
	if tool.ValidateInput != nil {
		if err := tool.ValidateInput(call.Input); err != nil {
			return nil, fmt.Errorf("%w: tool %s input validation: %w", errs.ErrInvalidArgument, toolKey(tool.Name, tool.Version), err)
		}
	}

	idempotency := tool.Idempotency.normalized()
	computedKey := ""
	if idempotency == IdempotencyKeyed {
		if !nonEmptyTrimmed(call.IdempotencyKey) {
			return nil, fmt.Errorf("%w: tool %s requires an idempotency key", errs.ErrInvalidArgument, toolKey(tool.Name, tool.Version))
		}
		computedKey = strings.Join([]string{policy.TenantID, tool.Name, tool.Version, call.IdempotencyKey}, "|")
		r.mu.Lock()
		cached, ok := r.results[computedKey]
		r.mu.Unlock()
		if ok {
			return cached, nil
		}
	}

	r.mu.Lock()
	if err := r.checkRateLocked(&tool, time.Now()); err != nil {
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
		attemptCall.TenantID = policy.TenantID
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
			if idempotency == IdempotencyKeyed {
				r.mu.Lock()
				r.results[computedKey] = out
				r.mu.Unlock()
				r.effects.Commit(computedKey)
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

func (r *ToolRegistry) checkRateLocked(tool *Tool, now time.Time) error {
	if tool.RateLimit == nil || tool.RateLimit.MaxCalls <= 0 {
		return nil
	}
	key := toolKey(tool.Name, tool.Version)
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
