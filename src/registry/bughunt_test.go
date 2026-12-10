package registry

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

func bughuntEntry(name, tenant string) Entry {
	sum := sha256.Sum256([]byte("config"))
	return Entry{
		Name:        name,
		Version:     "1.2.3",
		Directory:   "model",
		Description: "bughunt",
		Artifacts:   []Artifact{{Path: "config.json", Digest: hex.EncodeToString(sum[:])}},
		Owner:       &identity.ResourceOwner{TenantID: identity.TenantID(tenant)},
	}
}

func bughuntTenantCtx(t *testing.T, tenant string) context.Context {
	t.Helper()
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   identity.TenantID(tenant),
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		t.Fatal(err)
	}
	return ctx
}

// Bug hunt E4: SetAlias/Promote/Rollback tidak boleh memindahkan alias
// milik tenant lain; principal tenant-a tidak dapat menyentuh model
// tenant-b (target maupun pemegang alias saat ini).
func TestBughuntSetAliasTenantAuthorization(t *testing.T) {
	provider, err := NewLocalProvider(t.TempDir(), DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	if err := provider.Publish(context.Background(), bughuntEntry("model-a", "tenant-a")); err != nil {
		t.Fatal(err)
	}
	if err := provider.Publish(context.Background(), bughuntEntry("model-b", "tenant-b")); err != nil {
		t.Fatal(err)
	}
	ctxA := bughuntTenantCtx(t, "tenant-a")

	if err := provider.SetAlias(ctxA, "stable", "model-a"); err != nil {
		t.Fatalf("own model alias must succeed: %v", err)
	}
	if err := provider.SetAlias(ctxA, "stable", "model-b"); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("alias to other tenant model err=%v, want ErrTenantMismatch", err)
	}
	if err := provider.RollbackAlias(ctxA, "stable", "model-b"); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("rollback alias to other tenant model err=%v, want ErrTenantMismatch", err)
	}
	// Mode lokal tepercaya tanpa principal tetap bekerja.
	if err := provider.SetAlias(context.Background(), "stable", "model-b"); err != nil {
		t.Fatalf("no-principal alias must keep working: %v", err)
	}
}

type bughuntBlockingReader struct {
	release chan struct{}
}

func (r *bughuntBlockingReader) Read(p []byte) (int, error) {
	<-r.release
	return 0, io.EOF
}

// Bug hunt E2: Put yang terblokir pada reader yang lambat tidak boleh
// menahan mutex provider; operasi lain harus tetap berjalan dan
// cancellation reader harus menghentikan Put.
func TestBughuntArtifactPutDoesNotHoldProviderLock(t *testing.T) {
	provider, err := NewLocalProvider(t.TempDir(), DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	store := &localArtifactStore{p: provider}
	reader := &bughuntBlockingReader{release: make(chan struct{})}
	putDone := make(chan error, 1)
	go func() {
		_, _, err := store.Put(context.Background(), reader)
		putDone <- err
	}()
	time.Sleep(100 * time.Millisecond) // Put kini di tengah copy

	publishDone := make(chan error, 1)
	go func() {
		publishDone <- provider.Publish(context.Background(), bughuntEntry("model-x", "tenant-a"))
	}()
	select {
	case err := <-publishDone:
		if err != nil {
			t.Fatalf("Publish during blocked Put: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Publish blocked: artifact Put holds provider lock across CAS copy")
	}
	close(reader.release)
	if err := <-putDone; err != nil {
		t.Fatalf("Put after reader release: %v", err)
	}
}

// Bug hunt E3: GC tidak boleh menghapus direktori final import yang
// sudah di-rename tetapi Publish-nya belum selesai (pending import).
func TestBughuntGCSkipsPendingImport(t *testing.T) {
	root := t.TempDir()
	provider, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, "models", "m1", "r1")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}

	provider.markPendingImport("models/m1/r1")
	res, err := provider.GarbageCollect(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Deleted) != 0 {
		t.Fatalf("pending import dir GC-deleted: %v", res.Deleted)
	}
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Fatalf("pending import dir missing: %v", err)
	}

	provider.clearPendingImport("models/m1/r1")
	res, err = provider.GarbageCollect(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Deleted) != 1 {
		t.Fatalf("unreferenced dir not GC-deleted after pending cleared: %+v", res)
	}
}
