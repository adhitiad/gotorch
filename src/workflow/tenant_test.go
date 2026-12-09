package workflow

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

func workflowTenantCtx(t *testing.T, tenant string) context.Context {
	t.Helper()
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   identity.TenantID(tenant),
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		t.Fatalf("WithPrincipal: %v", err)
	}
	return ctx
}

func TestResumeRejectsForeignPrincipal(t *testing.T) {
	def := buildChainWorkflow(map[string]int{})
	_, state, err := NewEngine().Start(context.Background(), def, "input", RunOptions{
		TenantID: "tenant-a", PauseAfterSteps: 1,
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	if _, _, err := NewEngine().Resume(workflowTenantCtx(t, "tenant-b"), def, "input", state, RunOptions{}); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Resume principal asing err=%v, ingin ErrTenantMismatch", err)
	}
	if _, _, err := NewEngine().Resume(workflowTenantCtx(t, "tenant-a"), def, "input", state, RunOptions{}); err != nil {
		t.Fatalf("Resume pemilik harus boleh: %v", err)
	}
}

func TestExecuteRejectsOptsTenantMismatchWithPrincipal(t *testing.T) {
	def := buildChainWorkflow(map[string]int{})
	_, _, err := NewEngine().Start(workflowTenantCtx(t, "tenant-a"), def, "input", RunOptions{TenantID: "tenant-b"})
	if !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Start opts tenant salah err=%v, ingin ErrTenantMismatch", err)
	}
}

func TestCheckpointStorePrincipalIsolationAndOffboarding(t *testing.T) {
	def := buildChainWorkflow(map[string]int{})
	store := NewMemoryCheckpointStore(4)
	ctxA := workflowTenantCtx(t, "tenant-a")
	ctxB := workflowTenantCtx(t, "tenant-b")
	_, state, err := NewEngine().Start(context.Background(), def, "input", RunOptions{
		TenantID: "tenant-a", PauseAfterSteps: 1, CheckpointStore: store,
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	cp, err := state.Checkpoint()
	if err != nil {
		t.Fatalf("Checkpoint: %v", err)
	}
	runID := state.RunID

	if err := store.Save(ctxB, cp); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Save tenant lain err=%v, ingin ErrTenantMismatch", err)
	}
	if _, err := store.Load(ctxB, "tenant-a", runID); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Load tenant lain err=%v, ingin ErrTenantMismatch", err)
	}
	if _, err := store.Load(ctxA, "tenant-a", runID); err != nil {
		t.Fatalf("Load pemilik harus boleh: %v", err)
	}
	if _, err := store.DeleteTenant(ctxB, identity.TenantID("tenant-a")); !errors.Is(err, errs.ErrUnauthorized) {
		t.Fatalf("DeleteTenant tenant lain err=%v, ingin ErrUnauthorized", err)
	}
	removed, err := store.DeleteTenant(ctxA, identity.TenantID("tenant-a"))
	if err != nil || removed < 1 {
		t.Fatalf("DeleteTenant pemilik: removed=%d err=%v", removed, err)
	}
	if _, err := store.Load(ctxA, "tenant-a", runID); !errors.Is(err, ErrCheckpointNotFound) {
		t.Fatalf("checkpoint harus hilang sesudah offboarding: %v", err)
	}
}

func TestToolInvokePrincipalTenantEnforced(t *testing.T) {
	calls := 0
	registry := NewToolRegistry()
	if err := registry.Register(validTool(echoHandler(&calls))); err != nil {
		t.Fatalf("Register: %v", err)
	}
	policyA := ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"echo"}}
	if _, err := registry.Invoke(workflowTenantCtx(t, "tenant-b"), policyA, ToolCall{Name: "echo", Input: "x"}); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Invoke principal asing err=%v, ingin ErrTenantMismatch", err)
	}
	if calls != 0 {
		t.Fatal("handler tidak boleh berjalan untuk principal asing")
	}
	out, err := registry.Invoke(workflowTenantCtx(t, "tenant-a"), policyA, ToolCall{Name: "echo", Input: "x"})
	if err != nil || out != "x" || calls != 1 {
		t.Fatalf("Invoke pemilik: out=%v err=%v calls=%d", out, err, calls)
	}
}

func TestToolRateLimitPartitionedByTenant(t *testing.T) {
	calls := 0
	tool := validTool(echoHandler(&calls))
	tool.RateLimit = &RateLimit{MaxCalls: 1, Window: time.Minute}
	registry := NewToolRegistry()
	if err := registry.Register(tool); err != nil {
		t.Fatalf("Register: %v", err)
	}
	policyA := ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"echo"}}
	policyB := ToolPolicy{TenantID: "tenant-b", AllowedTools: []string{"echo"}}
	ctxA := workflowTenantCtx(t, "tenant-a")
	ctxB := workflowTenantCtx(t, "tenant-b")
	call := ToolCall{Name: "echo", Input: "x"}

	if _, err := registry.Invoke(ctxA, policyA, call); err != nil {
		t.Fatalf("Invoke A pertama: %v", err)
	}
	if _, err := registry.Invoke(ctxA, policyA, call); !errors.Is(err, ErrToolRateLimited) {
		t.Fatalf("Invoke A kedua err=%v, ingin ErrToolRateLimited", err)
	}
	if _, err := registry.Invoke(ctxB, policyB, call); err != nil {
		t.Fatalf("Invoke B tidak boleh kena limit tenant A: %v", err)
	}
}

func credentialCtx(t *testing.T, req credential.IssueRequest) context.Context {
	t.Helper()
	provider, err := credential.NewStaticProvider(credential.Config{})
	if err != nil {
		t.Fatalf("NewStaticProvider: %v", err)
	}
	issued, err := provider.Issue(context.Background(), req)
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}
	auth, err := provider.Authenticate(context.Background(), issued.Secret())
	if err != nil {
		t.Fatalf("Authenticate: %v", err)
	}
	ctx, err := credential.WithPrincipalContext(context.Background(), auth)
	if err != nil {
		t.Fatalf("WithPrincipalContext: %v", err)
	}
	return ctx
}

func TestToolInvokeRejectsOutOfScopeCredentials(t *testing.T) {
	calls := 0
	tool := validTool(echoHandler(&calls))
	tool.RequiredSecretScopes = []string{"echo:run"}
	registry := NewToolRegistry()
	if err := registry.Register(tool); err != nil {
		t.Fatalf("Register: %v", err)
	}
	policy := ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"echo"}, SecretScopes: []string{"echo:run"}}
	call := ToolCall{Name: "echo", Input: "x"}

	wrongToolCtx := credentialCtx(t, credential.IssueRequest{
		TenantID: "tenant-a", SubjectID: "pay-op", Kind: credential.KindTool,
		ToolName: "pay", SecretScopes: []string{"echo:run"}, TTL: time.Hour,
	})
	if _, err := registry.Invoke(wrongToolCtx, policy, call); !errors.Is(err, ErrToolPolicyDenied) {
		t.Fatalf("tool credential tool lain err=%v, ingin ErrToolPolicyDenied", err)
	}

	missingScopeCtx := credentialCtx(t, credential.IssueRequest{
		TenantID: "tenant-a", SubjectID: "echo-op", Kind: credential.KindTool, ToolName: "echo", TTL: time.Hour,
	})
	if _, err := registry.Invoke(missingScopeCtx, policy, call); !errors.Is(err, ErrToolPolicyDenied) {
		t.Fatalf("tool credential tanpa scope err=%v, ingin ErrToolPolicyDenied", err)
	}
	if calls != 0 {
		t.Fatal("handler tidak boleh berjalan untuk credential di luar scope")
	}

	okCtx := credentialCtx(t, credential.IssueRequest{
		TenantID: "tenant-a", SubjectID: "echo-op", Kind: credential.KindTool,
		ToolName: "echo", SecretScopes: []string{"echo:run"}, TTL: time.Hour,
	})
	out, err := registry.Invoke(okCtx, policy, call)
	if err != nil || out != "x" || calls != 1 {
		t.Fatalf("credential tool dalam scope harus boleh: out=%v err=%v calls=%d", out, err, calls)
	}

	serviceNoScopeCtx := credentialCtx(t, credential.IssueRequest{
		TenantID: "tenant-a", SubjectID: "svc", Kind: credential.KindService, WorkerID: "w-1",
		Actions: []authz.Action{authz.ActionModelLoad}, TTL: time.Hour,
	})
	if _, err := registry.Invoke(serviceNoScopeCtx, policy, call); !errors.Is(err, ErrToolPolicyDenied) {
		t.Fatalf("service credential tanpa action tool err=%v, ingin ErrToolPolicyDenied", err)
	}
}

func TestRevokedCredentialCannotInvokeTool(t *testing.T) {
	calls := 0
	tool := validTool(echoHandler(&calls))
	registry := NewToolRegistry()
	if err := registry.Register(tool); err != nil {
		t.Fatalf("Register: %v", err)
	}
	policy := ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"echo"}}
	call := ToolCall{Name: "echo", Input: "x"}

	provider, err := credential.NewStaticProvider(credential.Config{})
	if err != nil {
		t.Fatalf("NewStaticProvider: %v", err)
	}
	issued, err := provider.Issue(context.Background(), credential.IssueRequest{
		TenantID: "tenant-a", SubjectID: "echo-op", Kind: credential.KindTool, ToolName: "echo", TTL: time.Hour,
	})
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}
	auth, err := provider.Authenticate(context.Background(), issued.Secret())
	if err != nil {
		t.Fatalf("Authenticate: %v", err)
	}
	ctx, err := credential.WithPrincipalContext(context.Background(), auth)
	if err != nil {
		t.Fatalf("WithPrincipalContext: %v", err)
	}
	if _, err := registry.Invoke(ctx, policy, call); err != nil {
		t.Fatalf("Invoke sebelum revoke: %v", err)
	}
	if calls != 1 {
		t.Fatalf("calls=%d want 1", calls)
	}

	if err := provider.Revoke(context.Background(), issued.Credential.ID); err != nil {
		t.Fatalf("Revoke: %v", err)
	}
	if _, err := provider.Authenticate(context.Background(), issued.Secret()); !errors.Is(err, credential.ErrCredentialRevoked) {
		t.Fatalf("Authenticate sesudah revoke err=%v, ingin ErrCredentialRevoked", err)
	}
	if calls != 1 {
		t.Fatal("handler tidak boleh berjalan lagi sesudah pencabutan")
	}
}
