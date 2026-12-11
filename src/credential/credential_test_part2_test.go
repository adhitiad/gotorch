package credential_test

import (
	"context"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
)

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
