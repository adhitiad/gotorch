package workflow

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

func validTool(handler ToolFunc) Tool {
	return Tool{
		Name: "echo", Version: "1.2.3", InputType: "text", OutputType: "text",
		Handler: handler,
	}
}

func echoHandler(calls *int) ToolFunc {
	return func(ctx context.Context, call ToolCall) (any, error) {
		*calls++
		return call.Input, nil
	}
}

func TestToolRegistryValidation(t *testing.T) {
	registry := NewToolRegistry()
	calls := 0
	tool := validTool(echoHandler(&calls))
	if err := registry.Register(tool); err != nil {
		t.Fatalf("Register: %v", err)
	}
	if err := registry.Register(tool); err == nil {
		t.Fatal("duplicate name+version harus ditolak")
	}
	got, err := registry.Lookup("echo", "")
	if err != nil || got.Version != "1.2.3" {
		t.Fatalf("Lookup latest = %+v, %v", got, err)
	}
	if _, err := registry.Lookup("missing", ""); !errors.Is(err, ErrToolNotRegistered) {
		t.Fatalf("Lookup missing err=%v want ErrToolNotRegistered", err)
	}

	v2 := validTool(echoHandler(&calls))
	v2.Version = "2.0.0"
	if err := registry.Register(v2); err != nil {
		t.Fatal(err)
	}
	got, _ = registry.Lookup("echo", "")
	if got.Version != "2.0.0" {
		t.Fatalf("latest version=%s want 2.0.0", got.Version)
	}

	bad := validTool(echoHandler(&calls))
	bad.Retry = &RetryPolicy{MaxAttempts: 3} // tanpa idempotency retry-safe/keyed
	if err := registry.Register(bad); err == nil {
		t.Fatal("retry tanpa idempotency harus ditolak")
	}
	bad = validTool(nil)
	if err := registry.Register(bad); err == nil {
		t.Fatal("handler nil harus ditolak")
	}
	bad = validTool(echoHandler(&calls))
	bad.Version = "v2"
	if err := registry.Register(bad); err == nil {
		t.Fatal("versi tidak semver harus ditolak")
	}
	bad = validTool(echoHandler(&calls))
	bad.RequiredCapabilities = []ToolCapability{"Bad Cap!"}
	if err := registry.Register(bad); err == nil {
		t.Fatal("capability invalid harus ditolak")
	}
}

func TestToolInvokePolicyChecks(t *testing.T) {
	calls := 0
	registry := NewToolRegistry()
	tool := validTool(echoHandler(&calls))
	tool.RequiredCapabilities = []ToolCapability{"network:weather"}
	tool.RequiredSecretScopes = []string{"weather-api"}
	tool.TenantScoped = true
	if err := registry.Register(tool); err != nil {
		t.Fatal(err)
	}
	basePolicy := ToolPolicy{
		TenantID: "tenant-a", AllowedTools: []string{"echo"},
		AllowedCapabilities: []ToolCapability{"network:weather"},
		SecretScopes:        []string{"weather-api"},
	}
	out, err := registry.Invoke(context.Background(), basePolicy, ToolCall{Name: "echo", Input: "hi"})
	if err != nil || out != "hi" {
		t.Fatalf("Invoke allowed out=%v err=%v", out, err)
	}

	denied := []struct {
		name   string
		policy ToolPolicy
	}{
		{"tidak di allowlist", ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"other"}, AllowedCapabilities: basePolicy.AllowedCapabilities, SecretScopes: basePolicy.SecretScopes}},
		{"capability kurang", ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"echo"}, SecretScopes: basePolicy.SecretScopes}},
		{"secret scope kurang", ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"echo"}, AllowedCapabilities: basePolicy.AllowedCapabilities}},
		{"tenant kosong", ToolPolicy{AllowedTools: []string{"echo"}, AllowedCapabilities: basePolicy.AllowedCapabilities, SecretScopes: basePolicy.SecretScopes}},
	}
	for _, tc := range denied {
		t.Run(tc.name, func(t *testing.T) {
			before := calls
			if _, err := registry.Invoke(context.Background(), tc.policy, ToolCall{Name: "echo", Input: "x"}); err == nil {
				t.Fatal("expected policy denial")
			}
			if calls != before {
				t.Fatalf("handler jalan %d kali padahal ditolak", calls-before)
			}
		})
	}
	if _, err := registry.Invoke(context.Background(), basePolicy, ToolCall{Name: "ghost", Input: "x"}); !errors.Is(err, ErrToolNotRegistered) {
		t.Fatalf("unregistered err=%v want ErrToolNotRegistered", err)
	}
}

func TestTenantScopedToolAcceptsPrincipalTenant(t *testing.T) {
	calls := 0
	registry := NewToolRegistry()
	tool := validTool(echoHandler(&calls))
	tool.TenantScoped = true
	if err := registry.Register(tool); err != nil {
		t.Fatal(err)
	}
	principal := identity.Principal{
		Kind: identity.PrincipalClient, ID: "key-1",
		TenantID: "tenant-a", AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(context.Background(), principal)
	if err != nil {
		t.Fatal(err)
	}
	out, err := registry.Invoke(ctx, ToolPolicy{AllowedTools: []string{"echo"}}, ToolCall{Name: "echo", Input: "hi"})
	if err != nil || out != "hi" {
		t.Fatalf("tenant dari principal harus memenuhi syarat tool: out=%v err=%v", out, err)
	}
	if _, err := registry.Invoke(context.Background(), ToolPolicy{AllowedTools: []string{"echo"}}, ToolCall{Name: "echo"}); !errors.Is(err, ErrToolPolicyDenied) {
		t.Fatalf("tanpa tenant sama sekali err=%v, ingin ErrToolPolicyDenied", err)
	}
}

func TestToolRateLimitAndOutputBounds(t *testing.T) {
	calls := 0
	registry := NewToolRegistry()
	tool := validTool(echoHandler(&calls))
	tool.RateLimit = &RateLimit{MaxCalls: 2, Window: time.Minute}
	tool.MaxResultBytes = 2048
	if err := registry.Register(tool); err != nil {
		t.Fatal(err)
	}
	policy := ToolPolicy{AllowedTools: []string{"echo"}}
	for i := 0; i < 2; i++ {
		if _, err := registry.Invoke(context.Background(), policy, ToolCall{Name: "echo", Input: "x"}); err != nil {
			t.Fatalf("Invoke %d: %v", i, err)
		}
	}
	if _, err := registry.Invoke(context.Background(), policy, ToolCall{Name: "echo", Input: "x"}); !errors.Is(err, ErrToolRateLimited) {
		t.Fatalf("third invoke err=%v want ErrToolRateLimited", err)
	}

	registry2 := NewToolRegistry()
	big := validTool(func(ctx context.Context, call ToolCall) (any, error) {
		return strings.Repeat("x", 100), nil
	})
	big.Name = "big"
	big.MaxResultBytes = 10
	big.ValidateOutput = func(v any) error { return nil }
	if err := registry2.Register(big); err != nil {
		t.Fatal(err)
	}
	_, err := registry2.Invoke(context.Background(), ToolPolicy{AllowedTools: []string{"big"}}, ToolCall{Name: "big"})
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("output bound err=%v want ErrResourceExhausted", err)
	}
}

func TestToolRetryOnlyWhenDeclared(t *testing.T) {
	attempts := 0
	registry := NewToolRegistry()
	tool := validTool(func(ctx context.Context, call ToolCall) (any, error) {
		attempts++
		if attempts < 3 {
			return nil, errors.New("flaky")
		}
		return "ok", nil
	})
	tool.Name = "flaky"
	tool.Idempotency = IdempotencyRetrySafe
	tool.Retry = &RetryPolicy{MaxAttempts: 3, Backoff: time.Millisecond}
	if err := registry.Register(tool); err != nil {
		t.Fatal(err)
	}
	out, err := registry.Invoke(context.Background(), ToolPolicy{AllowedTools: []string{"flaky"}}, ToolCall{Name: "flaky"})
	if err != nil || out != "ok" || attempts != 3 {
		t.Fatalf("retry-safe out=%v err=%v attempts=%d want ok/nil/3", out, err, attempts)
	}
}

func TestToolKeyedIdempotencyCachesResult(t *testing.T) {
	calls := 0
	registry := NewToolRegistry()
	tool := validTool(echoHandler(&calls))
	tool.Name = "pay"
	tool.Idempotency = IdempotencyKeyed
	if err := registry.Register(tool); err != nil {
		t.Fatal(err)
	}
	policy := ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"pay"}}
	call := ToolCall{Name: "pay", Input: "amount", IdempotencyKey: "order-1"}
	for i := 0; i < 2; i++ {
		out, err := registry.Invoke(context.Background(), policy, call)
		if err != nil || out != "amount" {
			t.Fatalf("Invoke %d out=%v err=%v", i, out, err)
		}
	}
	if calls != 1 {
		t.Fatalf("handler calls=%d want 1 (keyed cache)", calls)
	}
	call.IdempotencyKey = "order-2"
	if _, err := registry.Invoke(context.Background(), policy, call); err != nil {
		t.Fatal(err)
	}
	if calls != 2 {
		t.Fatalf("handler calls=%d want 2 (key berbeda)", calls)
	}
	if _, err := registry.Invoke(context.Background(), policy, ToolCall{Name: "pay", Input: "x"}); err == nil {
		t.Fatal("keyed tanpa kunci harus ditolak")
	}
}

func TestToolConcurrencyLimitAndTimeout(t *testing.T) {
	release := make(chan struct{})
	entered := make(chan struct{}, 1)
	registry := NewToolRegistry()
	tool := validTool(func(ctx context.Context, call ToolCall) (any, error) {
		select {
		case entered <- struct{}{}:
		default:
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-release:
			return "done", nil
		}
	})
	tool.Name = "slow"
	tool.MaxConcurrent = 1
	tool.Timeout = 5 * time.Second
	if err := registry.Register(tool); err != nil {
		t.Fatal(err)
	}
	policy := ToolPolicy{AllowedTools: []string{"slow"}}
	done := make(chan error, 1)
	go func() {
		_, err := registry.Invoke(context.Background(), policy, ToolCall{Name: "slow"})
		done <- err
	}()
	<-entered
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := registry.Invoke(ctx, policy, ToolCall{Name: "slow"}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("second invoke err=%v want DeadlineExceeded (concurrency slot)", err)
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatalf("first invoke: %v", err)
	}
}

func TestToolHandlerEngineIntegration(t *testing.T) {
	calls := 0
	registry := NewToolRegistry()
	tool := validTool(echoHandler(&calls))
	tool.Name = "shout"
	if err := registry.Register(tool); err != nil {
		t.Fatal(err)
	}
	def := &Definition{
		Name: "toolwf", Version: "1",
		Nodes: []Node{
			testNode("call", NodeTool, nil, ToolHandler(registry, ToolPolicy{AllowedTools: []string{"shout"}}, "shout", "", "")),
		},
	}
	run, err := NewEngine().Run(context.Background(), def, "hello", RunOptions{})
	if err != nil {
		t.Fatalf("Run allowed: %v", err)
	}
	if run.Result != "hello" || calls != 1 {
		t.Fatalf("result=%v calls=%d", run.Result, calls)
	}

	deniedDef := &Definition{
		Name: "toolwf", Version: "1",
		Nodes: []Node{
			testNode("call", NodeTool, nil, ToolHandler(registry, ToolPolicy{}, "shout", "", "")),
		},
	}
	if _, err := NewEngine().Run(context.Background(), deniedDef, "hello", RunOptions{}); !errors.Is(err, ErrToolNotAllowed) {
		t.Fatalf("Run denied err=%v want ErrToolNotAllowed", err)
	}
	if calls != 1 {
		t.Fatalf("handler calls=%d want tetap 1", calls)
	}
}

func TestHTTPToolHandlerAllowlistAndBounds(t *testing.T) {
	var hits int
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		_, _ = w.Write([]byte("ok-body"))
	}))
	defer server.Close()
	host := strings.TrimPrefix(server.URL, "https://")

	handler, err := HTTPToolHandler(server.Client(), http.MethodGet, server.URL+"/x", nil, []string{host}, 0)
	if err != nil {
		t.Fatalf("HTTPToolHandler: %v", err)
	}
	out, err := handler(context.Background(), ToolCall{Input: nil})
	if err != nil || out != "ok-body" {
		t.Fatalf("handler out=%v err=%v", out, err)
	}
	if _, err := HTTPToolHandler(server.Client(), http.MethodGet, server.URL+"/x", nil, []string{"example.com"}, 0); err == nil {
		t.Fatal("host tidak di-allowlist harus ditolak di konstruktor")
	}
	if _, err := HTTPToolHandler(server.Client(), http.MethodGet, "http://"+host+"/x", nil, []string{host}, 0); err == nil {
		t.Fatal("skema http harus ditolak (https wajib)")
	}

	small, err := HTTPToolHandler(server.Client(), http.MethodGet, server.URL+"/x", nil, []string{host}, 3)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := small(context.Background(), ToolCall{}); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("response bound err=%v want ErrResourceExhausted", err)
	}
}
