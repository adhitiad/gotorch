package gateway

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/distributed"
	"github.com/adhitiad/gotorch/src/errs"
)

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
	c.now = c.now.Add(d)
	c.mu.Unlock()
}

func goodDescriptor(workerID string) CapabilityDescriptor {
	return CapabilityDescriptor{
		SchemaVersion: CapabilitySchemaVersion,
		WorkerID:      workerID,
		ModelID:       "demo-model",
		ModelRevision: "rev-1",
		Architecture:  "llama",
		Tokenizer:     "gguf-bound",
		Quantization:  "q8_0",
		Operators:     []string{"softmax", "matmul"},
		ContextLimit:  4096,
		Platform:      "windows/amd64",
		MemoryBytes:   1 << 30,
		MaxConcurrent: 4,
		Tasks:         []Task{TaskEmbeddings, TaskChat},
	}
}

func newTestDirectory(t *testing.T, clock *fakeClock) *Directory {
	t.Helper()
	auth := StaticTokenAuthenticator{Tokens: map[string]WorkerIdentity{
		"tok-w1": {ID: "worker-1"},
		"tok-w2": {ID: "worker-2"},
	}}
	verify := VerifierFunc(func(_ context.Context, d CapabilityDescriptor) error {
		if d.ModelRevision != "rev-1" {
			return fmt.Errorf("revision tidak dikenal")
		}
		return nil
	})
	dir, err := NewDirectory(verify, auth, DirectoryOptions{LeaseTTL: 10 * time.Second, Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	return dir
}

func eligibleIDs(t *testing.T, dir *Directory, q EligibilityQuery) []string {
	t.Helper()
	got, err := dir.Eligible(context.Background(), q)
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]string, len(got))
	for i, d := range got {
		ids[i] = d.WorkerID
	}
	return ids
}

func TestDirectoryReadyGateSeparateFromLiveness(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	dir := newTestDirectory(t, clock)
	ctx := context.Background()

	view, err := dir.Register(ctx, "tok-w1", goodDescriptor("worker-1"))
	if err != nil {
		t.Fatal(err)
	}
	if view.State != ModelLoading || view.Expired {
		t.Fatalf("view=%+v want loading segar", view)
	}
	// Operators/tasks tersimpan ternormalisasi terurut.
	if len(view.Descriptor.Operators) != 2 || view.Descriptor.Operators[0] != "matmul" {
		t.Fatalf("operators=%v want terurut", view.Descriptor.Operators)
	}
	if len(view.Descriptor.Tasks) != 2 || view.Descriptor.Tasks[0] != TaskChat {
		t.Fatalf("tasks=%v want terurut", view.Descriptor.Tasks)
	}
	// Lease segar saja tidak cukup: state loading belum eligible.
	if got := eligibleIDs(t, dir, EligibilityQuery{ModelID: "demo-model", Task: TaskChat}); len(got) != 0 {
		t.Fatalf("eligible saat loading=%v", got)
	}
	if err := dir.MarkReady(ctx, "tok-w1", "worker-1", "demo-model"); err != nil {
		t.Fatal(err)
	}
	got := eligibleIDs(t, dir, EligibilityQuery{ModelID: "demo-model", Task: TaskChat})
	if len(got) != 1 || got[0] != "worker-1" {
		t.Fatalf("eligible=%v", got)
	}
	// Draining langsung tidak eligible lagi.
	if err := dir.BeginDrain(ctx, "tok-w1", "worker-1", "demo-model"); err != nil {
		t.Fatal(err)
	}
	if got := eligibleIDs(t, dir, EligibilityQuery{ModelID: "demo-model", Task: TaskChat}); len(got) != 0 {
		t.Fatalf("eligible saat draining=%v", got)
	}
	// Transisi dari draining ke ready ditolak.
	if err := dir.MarkReady(ctx, "tok-w1", "worker-1", "demo-model"); err == nil {
		t.Fatal("ready dari draining harus ditolak")
	}
}

func TestDirectoryLeaseHeartbeatExpiryAndSweep(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	dir := newTestDirectory(t, clock)
	ctx := context.Background()
	if _, err := dir.Register(ctx, "tok-w1", goodDescriptor("worker-1")); err != nil {
		t.Fatal(err)
	}
	if err := dir.MarkReady(ctx, "tok-w1", "worker-1", "demo-model"); err != nil {
		t.Fatal(err)
	}
	// Heartbeat tepat sebelum expiry memperpanjang lease.
	clock.Advance(9 * time.Second)
	if err := dir.Heartbeat(ctx, "tok-w1", "worker-1", "demo-model"); err != nil {
		t.Fatal(err)
	}
	clock.Advance(9 * time.Second) // 18s total: lewat expiry awal, dalam expiry baru
	if got := eligibleIDs(t, dir, EligibilityQuery{ModelID: "demo-model", Task: TaskChat}); len(got) != 1 {
		t.Fatalf("eligible setelah heartbeat=%v", got)
	}
	// Lewati lease yang diperbarui: stale, tidak eligible walau ready.
	clock.Advance(2 * time.Second)
	if got := eligibleIDs(t, dir, EligibilityQuery{ModelID: "demo-model", Task: TaskChat}); len(got) != 0 {
		t.Fatalf("eligible saat stale=%v", got)
	}
	if err := dir.Heartbeat(ctx, "tok-w1", "worker-1", "demo-model"); !errors.Is(err, ErrWorkerNotRegistered) {
		t.Fatalf("heartbeat stale err=%v want not registered", err)
	}
	// Registrasi ulang memulihkan (state loading lagi).
	if _, err := dir.Register(ctx, "tok-w1", goodDescriptor("worker-1")); err != nil {
		t.Fatal(err)
	}
	clock.Advance(11 * time.Second)
	if removed := dir.SweepExpired(); removed != 1 {
		t.Fatalf("sweep=%d want 1", removed)
	}
	if _, ok := dir.Lookup("worker-1", "demo-model"); ok {
		t.Fatal("record stale harus tersapu")
	}
}

func TestDirectoryRejectsUnverifiableAndUnauthenticated(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	dir := newTestDirectory(t, clock)
	ctx := context.Background()

	badRev := goodDescriptor("worker-1")
	badRev.ModelRevision = "rev jahat"
	// Revisi tanpa spasi yang ditolak verifier (bukan validator).
	badRev.ModelRevision = "rev-2"
	if _, err := dir.Register(ctx, "tok-w1", badRev); !errors.Is(err, ErrCapabilityRejected) {
		t.Fatalf("err=%v want capability rejected", err)
	}
	if len(dir.List()) != 0 {
		t.Fatalf("registrasi tertolak tidak boleh tersimpan: %+v", dir.List())
	}
	// Kredensial salah.
	if _, err := dir.Register(ctx, "tok-salah", goodDescriptor("worker-1")); !errors.Is(err, ErrWorkerUnauthorized) {
		t.Fatalf("err=%v want unauthorized", err)
	}
	// Kredensial benar untuk worker lain: mismatch identitas.
	if _, err := dir.Register(ctx, "tok-w2", goodDescriptor("worker-1")); !errors.Is(err, ErrWorkerUnauthorized) {
		t.Fatalf("err=%v want unauthorized mismatch", err)
	}
	// Descriptor tidak valid (skema masa depan).
	future := goodDescriptor("worker-1")
	future.SchemaVersion = 99
	if _, err := dir.Register(ctx, "tok-w1", future); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v want invalid argument", err)
	}
	// Verifier wajib ada.
	if _, err := NewDirectory(nil, nil, DirectoryOptions{}); err == nil {
		t.Fatal("directory tanpa verifier harus ditolak")
	}
	// Mode lokal tanpa authenticator: register tetap butuh verifier.
	local, err := NewDirectory(PinnedRevisionVerifier{Revisions: map[string]string{"demo-model": "rev-1"}}, nil, DirectoryOptions{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := local.Register(ctx, "", goodDescriptor("worker-9")); err != nil {
		t.Fatalf("mode lokal register: %v", err)
	}
}

func TestDirectoryDescriptorValidationTable(t *testing.T) {
	base := goodDescriptor("worker-1")
	cases := []struct {
		name   string
		mutate func(*CapabilityDescriptor)
	}{
		{"skema nol", func(d *CapabilityDescriptor) { d.SchemaVersion = 0 }},
		{"worker kosong", func(d *CapabilityDescriptor) { d.WorkerID = "" }},
		{"model kosong", func(d *CapabilityDescriptor) { d.ModelID = "" }},
		{"revisi kosong", func(d *CapabilityDescriptor) { d.ModelRevision = "" }},
		{"arsitektur buruk", func(d *CapabilityDescriptor) { d.Architecture = "LLAMA!" }},
		{"tokenizer kosong", func(d *CapabilityDescriptor) { d.Tokenizer = "" }},
		{"kuantisasi buruk", func(d *CapabilityDescriptor) { d.Quantization = "Q8 0" }},
		{"operator duplikat", func(d *CapabilityDescriptor) { d.Operators = []string{"matmul", "matmul"} }},
		{"konteks nol", func(d *CapabilityDescriptor) { d.ContextLimit = 0 }},
		{"platform tanpa slash", func(d *CapabilityDescriptor) { d.Platform = "windows" }},
		{"platform huruf besar", func(d *CapabilityDescriptor) { d.Platform = "Windows/AMD64" }},
		{"memori nol", func(d *CapabilityDescriptor) { d.MemoryBytes = 0 }},
		{"konkurensi nol", func(d *CapabilityDescriptor) { d.MaxConcurrent = 0 }},
		{"tasks kosong", func(d *CapabilityDescriptor) { d.Tasks = nil }},
		{"task tak dikenal", func(d *CapabilityDescriptor) { d.Tasks = []Task{"vision"} }},
		{"task duplikat", func(d *CapabilityDescriptor) { d.Tasks = []Task{TaskChat, TaskChat} }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := base
			d.Operators = append([]string(nil), base.Operators...)
			d.Tasks = append([]Task(nil), base.Tasks...)
			tc.mutate(&d)
			if err := d.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("validate err=%v want invalid argument", err)
			}
		})
	}
	if err := base.Validate(); err != nil {
		t.Fatalf("descriptor dasar harus valid: %v", err)
	}
}

func TestDirectoryEligibilityFilteringAndOrder(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	dir := newTestDirectory(t, clock)
	ctx := context.Background()
	registerReady := func(token, worker string, mutate func(*CapabilityDescriptor)) {
		d := goodDescriptor(worker)
		if mutate != nil {
			mutate(&d)
		}
		if _, err := dir.Register(ctx, token, d); err != nil {
			t.Fatal(err)
		}
		if err := dir.MarkReady(ctx, token, worker, "demo-model"); err != nil {
			t.Fatal(err)
		}
	}
	registerReady("tok-w2", "worker-2", nil)
	registerReady("tok-w1", "worker-1", func(d *CapabilityDescriptor) {
		d.Platform = "linux/arm64"
		d.MemoryBytes = 1 << 28
		d.ContextLimit = 2048
		d.Operators = []string{"matmul"}
	})

	q := EligibilityQuery{ModelID: "demo-model", Task: TaskChat}
	if got := eligibleIDs(t, dir, q); len(got) != 2 || got[0] != "worker-1" || got[1] != "worker-2" {
		t.Fatalf("order=%v want [worker-1 worker-2]", got)
	}
	q.Platform = "windows/amd64"
	if got := eligibleIDs(t, dir, q); len(got) != 1 || got[0] != "worker-2" {
		t.Fatalf("platform filter=%v", got)
	}
	q = EligibilityQuery{ModelID: "demo-model", Task: TaskEmbeddings, MinMemoryBytes: 1 << 29}
	if got := eligibleIDs(t, dir, q); len(got) != 1 || got[0] != "worker-2" {
		t.Fatalf("memory filter=%v", got)
	}
	q = EligibilityQuery{ModelID: "demo-model", Task: TaskChat, RequiredOperator: []string{"softmax"}}
	if got := eligibleIDs(t, dir, q); len(got) != 1 || got[0] != "worker-2" {
		t.Fatalf("operator filter=%v", got)
	}
	q = EligibilityQuery{ModelID: "model-lain", Task: TaskChat}
	if got := eligibleIDs(t, dir, q); len(got) != 0 {
		t.Fatalf("model lain eligible=%v", got)
	}
}

func TestDirectoryMarkReadyReverifies(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	var calls atomic.Int64
	flaky := VerifierFunc(func(_ context.Context, _ CapabilityDescriptor) error {
		if calls.Add(1) == 1 {
			return nil // registrasi lolos
		}
		return errors.New("bukti kedaluwarsa") // ready gagal verifikasi ulang
	})
	dir, err := NewDirectory(flaky, nil, DirectoryOptions{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if _, err := dir.Register(ctx, "", goodDescriptor("worker-1")); err != nil {
		t.Fatal(err)
	}
	if err := dir.MarkReady(ctx, "", "worker-1", "demo-model"); !errors.Is(err, ErrCapabilityRejected) {
		t.Fatalf("markready err=%v want capability rejected", err)
	}
	view, _ := dir.Lookup("worker-1", "demo-model")
	if view.State != ModelLoading {
		t.Fatalf("state=%q want tetap loading setelah verifikasi gagal", view.State)
	}
}

func TestDescriptorDigestAndDistributedIdentity(t *testing.T) {
	a := goodDescriptor("worker-1")
	b := goodDescriptor("worker-1")
	b.Operators = []string{"matmul", "softmax"}
	b.Tasks = []Task{TaskChat, TaskEmbeddings}
	if a.Digest() != b.Digest() {
		t.Fatal("digest harus sama untuk isi sama berbeda urutan")
	}
	b.ModelRevision = "rev-2"
	if a.Digest() == b.Digest() {
		t.Fatal("digest harus berubah bila revisi berubah")
	}
	id, err := WorkerIdentityFromDistributed(distributed.Identity{RunID: "run-1", WorkerID: "worker-1", Rank: 0, WorldSize: 1, Epoch: 1})
	if err != nil || id.ID != "worker-1" {
		t.Fatalf("identity=%+v err=%v", id, err)
	}
	if _, err := WorkerIdentityFromDistributed(distributed.Identity{RunID: "r", WorkerID: "w", Rank: 1, WorldSize: 1}); err == nil {
		t.Fatal("identity distributed tidak valid harus ditolak")
	}
	// Authenticator distributed Noop (lokal) memetakan peerAddr.
	auth := DistributedPeerAuthenticator{Inner: distributed.NoopAuthenticator{}}
	got, err := auth.Authenticate(context.Background(), "w1")
	if err != nil {
		// NoopAuthenticator mengembalikan peerAddr apa adanya sebagai WorkerID;
		// "w1" valid charset sehingga harus lolos.
		t.Fatalf("noop auth: %v", err)
	}
	if got.ID != "w1" {
		t.Fatalf("identity=%+v", got)
	}
}

func TestPinnedRevisionVerifier(t *testing.T) {
	v := PinnedRevisionVerifier{Revisions: map[string]string{"demo-model": "rev-1"}}
	ctx := context.Background()
	if err := v.Verify(ctx, goodDescriptor("worker-1")); err != nil {
		t.Fatal(err)
	}
	bad := goodDescriptor("worker-1")
	bad.ModelRevision = "rev-9"
	if err := v.Verify(ctx, bad); !errors.Is(err, ErrCapabilityRejected) {
		t.Fatalf("err=%v want rejected", err)
	}
}

func TestDirectoryConcurrentHeartbeatAndEligible(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	dir := newTestDirectory(t, clock)
	ctx := context.Background()
	if _, err := dir.Register(ctx, "tok-w1", goodDescriptor("worker-1")); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				_ = dir.Heartbeat(ctx, "tok-w1", "worker-1", "demo-model")
				_, _ = dir.Eligible(ctx, EligibilityQuery{ModelID: "demo-model", Task: TaskChat})
				_ = dir.List()
			}
		}()
	}
	wg.Wait()
}
