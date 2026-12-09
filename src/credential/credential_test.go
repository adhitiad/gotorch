package credential_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/machine"
)

func TestMain(m *testing.M) {
	if err := machine.Check(); err != nil {
		fmt.Fprintln(os.Stderr, "machine check failed:", err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

func newProvider(t *testing.T, clock *fakeClock) *credential.StaticProvider {
	t.Helper()
	p, err := credential.NewStaticProvider(credential.Config{Now: clock.Now, RotationOverlap: time.Hour})
	if err != nil {
		t.Fatalf("NewStaticProvider: %v", err)
	}
	return p
}

func serviceIssue() credential.IssueRequest {
	return credential.IssueRequest{
		TenantID:  "tenant-a",
		SubjectID: "worker-svc",
		Kind:      credential.KindService,
		WorkerID:  "worker-1",
		Actions:   []authz.Action{authz.ActionToolInvoke},
		TTL:       time.Hour,
	}
}

func TestIssueAndAuthenticateService(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	p := newProvider(t, clock)
	issued, err := p.Issue(context.Background(), serviceIssue())
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}
	if issued.Secret() == "" {
		t.Fatal("secret hasil issue tidak boleh kosong")
	}
	auth, err := p.Authenticate(context.Background(), issued.Secret())
	if err != nil {
		t.Fatalf("Authenticate: %v", err)
	}
	if auth.Principal.Kind != identity.PrincipalService || auth.Principal.ID != "worker-svc" || auth.Principal.TenantID != "tenant-a" {
		t.Fatalf("principal salah: %+v", auth.Principal)
	}
	if auth.Principal.AuthMethod != identity.AuthServiceToken {
		t.Fatalf("auth method=%q", auth.Principal.AuthMethod)
	}
	if v, _ := auth.Principal.Attribute("worker_id"); v != "worker-1" {
		t.Fatalf("atribut worker_id=%q", v)
	}
	if !auth.Credential.AllowsAction(authz.ActionToolInvoke) || auth.Credential.AllowsAction(authz.ActionModelLoad) {
		t.Fatal("scope action credential salah")
	}
	if auth.ViaPreviousSecret {
		t.Fatal("secret pertama bukan via previous")
	}
}

func TestWrongExpiredRevokedCredentialsRejected(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	p := newProvider(t, clock)
	issued, err := p.Issue(context.Background(), serviceIssue())
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}

	wrong := "wrong-secret-value-123456"
	if _, err := p.Authenticate(context.Background(), wrong); !errors.Is(err, credential.ErrCredentialInvalid) || !errors.Is(err, errs.ErrUnauthenticated) {
		t.Fatalf("wrong secret err=%v", err)
	} else if strings.Contains(err.Error(), wrong) {
		t.Fatal("error tidak boleh memuat secret yang disajikan")
	}

	clock.Advance(2 * time.Hour)
	if _, err := p.Authenticate(context.Background(), issued.Secret()); !errors.Is(err, credential.ErrCredentialExpired) {
		t.Fatalf("expired err=%v, ingin ErrCredentialExpired", err)
	}
	if _, err := p.Rotate(context.Background(), issued.Credential.ID); !errors.Is(err, credential.ErrCredentialExpired) {
		t.Fatalf("rotate expired err=%v, ingin ErrCredentialExpired", err)
	}
}

func TestRevokeBlocksCurrentAndPreviousSecrets(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	p := newProvider(t, clock)
	issued, err := p.Issue(context.Background(), serviceIssue())
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}
	rotated, err := p.Rotate(context.Background(), issued.Credential.ID)
	if err != nil {
		t.Fatalf("Rotate: %v", err)
	}
	if err := p.Revoke(context.Background(), issued.Credential.ID); err != nil {
		t.Fatalf("Revoke: %v", err)
	}
	for name, secret := range map[string]string{"current": rotated.Secret(), "previous": issued.Secret()} {
		if _, err := p.Authenticate(context.Background(), secret); !errors.Is(err, credential.ErrCredentialRevoked) {
			t.Fatalf("%s secret sesudah revoke err=%v, ingin ErrCredentialRevoked", name, err)
		}
	}
	if _, err := p.Rotate(context.Background(), issued.Credential.ID); !errors.Is(err, credential.ErrCredentialRevoked) {
		t.Fatalf("rotate revoked err=%v, ingin ErrCredentialRevoked", err)
	}
}

func TestRotationOverlapWindow(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	p := newProvider(t, clock)
	issued, err := p.Issue(context.Background(), serviceIssue())
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}
	rotated, err := p.Rotate(context.Background(), issued.Credential.ID)
	if err != nil {
		t.Fatalf("Rotate: %v", err)
	}
	if rotated.Secret() == issued.Secret() {
		t.Fatal("secret hasil rotasi harus berbeda")
	}
	auth, err := p.Authenticate(context.Background(), issued.Secret())
	if err != nil || !auth.ViaPreviousSecret {
		t.Fatalf("secret lama dalam overlap harus valid via previous: auth=%+v err=%v", auth, err)
	}
	clock.Advance(2 * time.Hour)
	// Credential asli kedaluwarsa pada TTL 1 jam; rotate hanya
	// berlaku dalam overlap dari waktu rotasi, jadi pakai
	// credential tanpa expiry untuk batas overlap itu sendiri di
	// bawah.
	if _, err := p.Authenticate(context.Background(), issued.Secret()); err == nil {
		t.Fatal("sesudah overlap dan expiry, secret lama harus ditolak")
	}
}

func TestRotationOverlapExpiryBoundary(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	p := newProvider(t, clock)
	req := serviceIssue()
	req.TTL = 0
	issued, err := p.Issue(context.Background(), req)
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}
	rotated, err := p.Rotate(context.Background(), issued.Credential.ID)
	if err != nil {
		t.Fatalf("Rotate: %v", err)
	}
	clock.Advance(time.Hour + time.Second)
	if _, err := p.Authenticate(context.Background(), issued.Secret()); !errors.Is(err, credential.ErrCredentialInvalid) {
		t.Fatalf("secret lama sesudah overlap err=%v, ingin ErrCredentialInvalid", err)
	}
	if _, err := p.Authenticate(context.Background(), rotated.Secret()); err != nil {
		t.Fatalf("secret baru harus tetap valid sesudah overlap: %v", err)
	}
}

func TestSecretRedactionEverywhere(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	p := newProvider(t, clock)
	issued, err := p.Issue(context.Background(), serviceIssue())
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}
	secret := issued.Secret()
	for name, rendered := range map[string]string{
		"String":      issued.String(),
		"GoString":    issued.GoString(),
		"Sprintf %v":  fmt.Sprintf("%v", issued),
		"Sprintf %#v": fmt.Sprintf("%#v", issued),
	} {
		if strings.Contains(rendered, secret) {
			t.Fatalf("%s membocorkan secret: %s", name, rendered)
		}
	}
	data, err := json.Marshal(issued)
	if err != nil {
		t.Fatalf("Marshal issued: %v", err)
	}
	if strings.Contains(string(data), secret) {
		t.Fatal("JSON issued credential membocorkan secret")
	}
	auth, err := p.Authenticate(context.Background(), secret)
	if err != nil {
		t.Fatalf("Authenticate: %v", err)
	}
	data, err = json.Marshal(auth.Credential)
	if err != nil {
		t.Fatalf("Marshal credential: %v", err)
	}
	if strings.Contains(string(data), secret) {
		t.Fatal("JSON credential metadata membocorkan secret")
	}
	for _, rec := range p.Records() {
		data, _ := json.Marshal(rec)
		if strings.Contains(string(data), secret) {
			t.Fatal("Records snapshot membocorkan secret")
		}
	}
}

func TestRegisterExternalSecretAndValidation(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	p := newProvider(t, clock)
	meta := credential.Credential{
		ID: "cred-ext-1", TenantID: "tenant-a", SubjectID: "key-1", Kind: credential.KindAPIKey,
		ExpiresAt: clock.Now().Add(time.Hour),
	}
	if err := p.Register(context.Background(), meta, "short"); err == nil {
		t.Fatal("secret terlalu pendek harus ditolak")
	}
	if err := p.Register(context.Background(), meta, "valid-external-secret-123"); err != nil {
		t.Fatalf("Register: %v", err)
	}
	auth, err := p.Authenticate(context.Background(), "valid-external-secret-123")
	if err != nil {
		t.Fatalf("Authenticate external: %v", err)
	}
	if auth.Principal.Kind != identity.PrincipalClient {
		t.Fatalf("kind principal salah: %+v", auth.Principal)
	}
	if err := p.Register(context.Background(), meta, "another-valid-secret-456"); err == nil {
		t.Fatal("ID duplikat harus ditolak")
	}
}

func TestToolCredentialScopes(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	p := newProvider(t, clock)
	issued, err := p.Issue(context.Background(), credential.IssueRequest{
		TenantID: "tenant-a", SubjectID: "pay-operator", Kind: credential.KindTool,
		ToolName: "pay", SecretScopes: []string{"pay:charge"}, TTL: time.Hour,
	})
	if err != nil {
		t.Fatalf("Issue tool: %v", err)
	}
	auth, err := p.Authenticate(context.Background(), issued.Secret())
	if err != nil {
		t.Fatalf("Authenticate tool: %v", err)
	}
	if !auth.Credential.HasSecretScope("pay:charge") || auth.Credential.HasSecretScope("pay:refund") {
		t.Fatal("scope rahasia tool salah")
	}
	if v, _ := auth.Principal.Attribute("tool"); v != "pay" {
		t.Fatalf("atribut tool=%q", v)
	}

	bad := credential.Credential{ID: "x", TenantID: "tenant-a", SubjectID: "s", Kind: credential.KindTool, WorkerID: "w-1"}
	if err := bad.Validate(); err == nil {
		t.Fatal("tool credential dengan WorkerID harus ditolak")
	}
}

func TestContextHelpersAndConcurrentRevoke(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	p := newProvider(t, clock)
	issued, err := p.Issue(context.Background(), serviceIssue())
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}
	auth, err := p.Authenticate(context.Background(), issued.Secret())
	if err != nil {
		t.Fatalf("Authenticate: %v", err)
	}
	ctx, err := credential.WithPrincipalContext(context.Background(), auth)
	if err != nil {
		t.Fatalf("WithPrincipalContext: %v", err)
	}
	if got, ok := credential.AuthenticatedFromContext(ctx); !ok || got.Credential.ID != auth.Credential.ID {
		t.Fatal("AuthenticatedFromContext gagal roundtrip")
	}
	if _, err := identity.RequirePrincipal(ctx); err != nil {
		t.Fatalf("principal konteks: %v", err)
	}
	if _, err := credential.RequireAuthenticated(context.Background()); !errors.Is(err, errs.ErrUnauthenticated) {
		t.Fatalf("RequireAuthenticated kosong err=%v", err)
	}

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = p.Authenticate(context.Background(), issued.Secret())
		}()
	}
	wg.Wait()
	if err := p.Revoke(context.Background(), issued.Credential.ID); err != nil {
		t.Fatalf("Revoke: %v", err)
	}
	if _, err := p.Authenticate(context.Background(), issued.Secret()); !errors.Is(err, credential.ErrCredentialRevoked) {
		t.Fatalf("sesudah revoke err=%v", err)
	}
}

type providerReadRecorder struct {
	p       *credential.StaticProvider
	mu      sync.Mutex
	actions []authz.Action
}

func (r *providerReadRecorder) RecordCredentialEvent(_ context.Context, action authz.Action, _ credential.Credential) {
	r.mu.Lock()
	r.actions = append(r.actions, action)
	r.mu.Unlock()
	// Recorder nyata boleh membaca state provider; panggilan ini
	// akan deadlock bila provider memanggil recorder di bawah kuncinya.
	_ = r.p.Records()
}

func TestRegisterRejectsNilContext(t *testing.T) {
	p := newProvider(t, &fakeClock{now: time.Unix(3600, 0).UTC()})
	meta := credential.Credential{
		ID: "cred-nil-ctx", TenantID: "tenant-a", SubjectID: "key-1",
		Kind: credential.KindAPIKey,
	}
	if err := p.Register(nil, meta, "valid-external-secret-123"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Register nil context err=%v, ingin ErrInvalidArgument", err)
	}
}

func TestCredentialLifecycleRecorderRunsOutsideLock(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0).UTC()}
	rec := &providerReadRecorder{}
	p, err := credential.NewStaticProvider(credential.Config{Now: clock.Now, Recorder: rec})
	if err != nil {
		t.Fatal(err)
	}
	rec.p = p
	meta := credential.Credential{
		ID: "cred-rec-1", TenantID: "tenant-a", SubjectID: "key-1",
		Kind: credential.KindAPIKey,
	}
	done := make(chan error, 1)
	go func() {
		if err := p.Register(context.Background(), meta, "valid-external-secret-123"); err != nil {
			done <- err
			return
		}
		if _, err := p.Rotate(context.Background(), meta.ID); err != nil {
			done <- err
			return
		}
		if err := p.Revoke(context.Background(), meta.ID); err != nil {
			done <- err
			return
		}
		_, err := p.RevokeTenant(context.Background(), "tenant-a")
		done <- err
	}()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("lifecycle credential: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("recorder dipanggil di bawah lock provider (deadlock)")
	}
	rec.mu.Lock()
	actions := append([]authz.Action(nil), rec.actions...)
	rec.mu.Unlock()
	want := []authz.Action{
		credential.ActionCredentialRegister,
		credential.ActionCredentialRotate,
		credential.ActionCredentialRevoke,
	}
	if len(actions) != len(want) {
		t.Fatalf("actions=%v, ingin %v", actions, want)
	}
	for i := range want {
		if actions[i] != want[i] {
			t.Fatalf("actions=%v, ingin %v", actions, want)
		}
	}
}
