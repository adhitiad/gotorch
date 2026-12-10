package fleet_test

import (
	"context"
	"crypto/ed25519"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/registry"
)

type deploymentAuditCollector struct {
	mu     sync.Mutex
	events []fleet.DeploymentAuditEvent
}

func (c *deploymentAuditCollector) sink(e fleet.DeploymentAuditEvent) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.events = append(c.events, e)
}

func (c *deploymentAuditCollector) has(action, outcome string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, e := range c.events {
		if e.Action == action && e.Outcome == outcome {
			return true
		}
	}
	return false
}

type deploymentFixture struct {
	service *fleet.DeploymentService
	store   *fleet.Store
	clock   *fakeClock
	priv    ed25519.PrivateKey
	audit   *deploymentAuditCollector
}

func newDeploymentFixture(t *testing.T, modify func(pub ed25519.PublicKey, opts *fleet.DeploymentOptions)) *deploymentFixture {
	t.Helper()
	ctx := context.Background()
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	pub, priv := deploymentKeys(t)
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.PutDesired(ctx, validDesired()); err != nil {
		t.Fatal(err)
	}
	source, err := fleet.NewMapManifestSource([]*registry.ModelManifest{validManifest()})
	if err != nil {
		t.Fatal(err)
	}
	collector := &deploymentAuditCollector{}
	opts := fleet.DeploymentOptions{
		Manifests: source,
		Verifier:  trustVerifier(pub),
		Now:       clock.Now,
		AuditSink: collector.sink,
	}
	if modify != nil {
		modify(pub, &opts)
	}
	service, err := fleet.NewDeploymentService(store, opts)
	if err != nil {
		t.Fatal(err)
	}
	return &deploymentFixture{service: service, store: store, clock: clock, priv: priv, audit: collector}
}

func (f *deploymentFixture) signedManifest(t *testing.T, mutate func(*fleet.DeploymentManifest)) fleet.DeploymentManifest {
	t.Helper()
	manifest := validDeploymentManifest()
	if mutate != nil {
		mutate(&manifest)
	}
	if err := fleet.SignDeploymentManifest(&manifest, "ops-key-1", f.priv); err != nil {
		t.Fatal(err)
	}
	return manifest
}

func (f *deploymentFixture) preflightReports() fleet.PreflightInput {
	return fleet.PreflightInput{Reports: []fleet.CapabilityReport{validReport(f.clock.Now())}}
}

// Bug hunt: desired state baru yang menghilangkan grup deployment
// tidak boleh membuat status Ready (dan latch KnownGood) hanya karena
// replicas default 0. Scale-to-zero yang eksplisit (grup ada,
// Replicas=0) tetap ready; grup yang absen berarti expected tidak
// diketahui dan status harus tetap pending.
func TestDeploymentStatusWithoutDesiredGroupNotReady(t *testing.T) {
	ctx := context.Background()
	f := newDeploymentFixture(t, nil)
	manifest := f.signedManifest(t, nil)
	if _, err := f.service.Apply(ctx, manifest, f.preflightReports()); err != nil {
		t.Fatal(err)
	}
	view, err := f.service.Status(ctx, "cluster-a", "inference")
	if err != nil {
		t.Fatal(err)
	}
	if view.State == fleet.DeploymentReady || view.Record.KnownGood {
		t.Fatalf("sebelum desired change harus pending: %+v", view)
	}

	desiredNow, ok := f.store.Desired()
	if !ok {
		t.Fatal("desired hilang")
	}
	next := fleet.DesiredState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		Generation:    desiredNow.Generation + 1,
		Groups: []fleet.DesiredGroup{
			{GroupID: "other", Replicas: 1, Revision: validRevision()},
		},
	}
	if _, err := f.store.PutDesired(ctx, next); err != nil {
		t.Fatal(err)
	}
	view, err = f.service.Status(ctx, "cluster-a", "inference")
	if err != nil {
		t.Fatal(err)
	}
	if view.State == fleet.DeploymentReady {
		t.Fatalf("grup absen dari desired dilaporkan Ready: %+v", view)
	}
	if view.Record.KnownGood {
		t.Fatal("KnownGood ter-latch tanpa validasi worker apa pun")
	}
}

func TestApplyDeploymentTransactionalSuccess(t *testing.T) {
	ctx := context.Background()
	f := newDeploymentFixture(t, nil)
	manifest := f.signedManifest(t, nil)
	record, err := f.service.Apply(ctx, manifest, f.preflightReports())
	if err != nil {
		t.Fatal(err)
	}
	if record.Generation != 4 || record.SignatureState != "verified" || record.ManifestID != "deploy-1" {
		t.Fatalf("record salah: %+v", record)
	}
	desired, ok := f.store.Desired()
	if !ok || desired.Generation != 4 {
		t.Fatalf("desired sesudah apply: %+v ok=%v", desired, ok)
	}
	if !desired.Groups[0].Revision.Equal(manifest.Revision) {
		t.Fatalf("desired revision tidak sama manifest:\n%+v\n%+v", desired.Groups[0].Revision, manifest.Revision)
	}
	if desired.Groups[0].Replicas != 2 {
		t.Fatal("apply deployment tidak boleh mengubah replicas")
	}
	if !f.audit.has("fleet.deploy.apply", "ok") {
		t.Fatal("audit apply ok tidak terekam")
	}
}

func TestApplyUnsignedRejectedUnlessExplicitlyAllowed(t *testing.T) {
	ctx := context.Background()
	f := newDeploymentFixture(t, nil)
	if _, err := f.service.Apply(ctx, validDeploymentManifest(), f.preflightReports()); !errors.Is(err, fleet.ErrInvalidDeploymentSignature) {
		t.Fatalf("unsigned default: err = %v", err)
	}
	desired, _ := f.store.Desired()
	if desired.Generation != 3 {
		t.Fatalf("desired berubah oleh apply yang ditolak: gen %d", desired.Generation)
	}

	local := newDeploymentFixture(t, func(_ ed25519.PublicKey, opts *fleet.DeploymentOptions) {
		opts.Verifier = nil
		opts.AllowUnsigned = true
	})
	record, err := local.service.Apply(ctx, validDeploymentManifest(), local.preflightReports())
	if err != nil {
		t.Fatal(err)
	}
	if record.SignatureState != "unsigned" {
		t.Fatalf("signature state lokal: %+v", record)
	}
}

func TestApplyPreflightFailuresLeaveDesiredUnchanged(t *testing.T) {
	ctx := context.Background()
	cases := map[string]struct {
		mutateManifest func(*fleet.DeploymentManifest)
		mutateReport   func(*fleet.CapabilityReport)
	}{
		"platform mismatch": {
			mutateReport: func(r *fleet.CapabilityReport) { r.Platform = "windows/amd64" },
		},
		"runtime terlalu tua": {
			mutateReport: func(r *fleet.CapabilityReport) { r.RuntimeVersion = "0.9.0" },
		},
		"memori kurang": {
			mutateReport: func(r *fleet.CapabilityReport) { r.MemoryBytes = 1 << 28 },
		},
		"konteks kurang": {
			mutateReport: func(r *fleet.CapabilityReport) { r.ContextLimit = 1024 },
		},
		"model tak dikenal registry": {
			mutateManifest: func(m *fleet.DeploymentManifest) {
				m.Revision.Models[0].Revision = "rev-zzz"
			},
		},
		"api tak didukung": {
			mutateManifest: func(m *fleet.DeploymentManifest) { m.APIVersion = 2 },
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			f := newDeploymentFixture(t, nil)
			manifest := f.signedManifest(t, tc.mutateManifest)
			input := f.preflightReports()
			if tc.mutateReport != nil {
				tc.mutateReport(&input.Reports[0])
			}
			_, err := f.service.Apply(ctx, manifest, input)
			if !errors.Is(err, fleet.ErrPreflightFailed) {
				t.Fatalf("err = %v, ingin ErrPreflightFailed", err)
			}
			desired, _ := f.store.Desired()
			if desired.Generation != 3 || !desired.Groups[0].Revision.Equal(validRevision()) {
				t.Fatalf("desired berubah oleh preflight gagal: %+v", desired)
			}
			if got := f.service.History("cluster-a", "inference"); len(got) != 0 {
				t.Fatalf("history harus kosong, got %d record", len(got))
			}
			if !f.audit.has("fleet.deploy.apply", "denied") {
				t.Fatal("audit denied tidak terekam")
			}
		})
	}
}

func TestApplyUnknownGroupDenied(t *testing.T) {
	ctx := context.Background()
	f := newDeploymentFixture(t, nil)
	manifest := f.signedManifest(t, func(m *fleet.DeploymentManifest) { m.GroupID = "batch" })
	if _, err := f.service.Apply(ctx, manifest, f.preflightReports()); !errors.Is(err, errs.ErrUnauthorized) {
		t.Fatalf("group tak dikenal: err = %v", err)
	}
}

func TestPartialUpdateNotReadyUntilAllWorkersReport(t *testing.T) {
	ctx := context.Background()
	f := newDeploymentFixture(t, nil)
	manifest := f.signedManifest(t, nil)
	record, err := f.service.Apply(ctx, manifest, f.preflightReports())
	if err != nil {
		t.Fatal(err)
	}

	// Satu worker melaporkan revisi baru pada generation yang benar.
	view, err := f.service.ReportWorkerRevision(ctx, "cluster-a", "inference", "worker-1", manifest.Revision, record.Generation)
	if err != nil {
		t.Fatal(err)
	}
	if view.State != fleet.DeploymentPending || len(view.MatchedInstances) != 1 {
		t.Fatalf("satu dari dua worker tidak boleh ready: %+v", view)
	}

	// Worker kedua melaporkan revisi baru tetapi generation lama: tetap lagging.
	view, err = f.service.ReportWorkerRevision(ctx, "cluster-a", "inference", "worker-2", manifest.Revision, record.Generation-1)
	if err != nil {
		t.Fatal(err)
	}
	if view.State != fleet.DeploymentPending || len(view.LaggingInstances) != 1 {
		t.Fatalf("generation basi tidak boleh ready: %+v", view)
	}

	// Generation benar melengkapi update.
	view, err = f.service.ReportWorkerRevision(ctx, "cluster-a", "inference", "worker-2", manifest.Revision, record.Generation)
	if err != nil {
		t.Fatal(err)
	}
	if view.State != fleet.DeploymentReady || len(view.MatchedInstances) != 2 || len(view.LaggingInstances) != 0 {
		t.Fatalf("semua worker melaporkan harus ready: %+v", view)
	}
	if !view.Record.KnownGood {
		t.Fatal("deployment ready harus terpasang known-good")
	}
	status, err := f.service.Status(ctx, "cluster-a", "inference")
	if err != nil {
		t.Fatal(err)
	}
	if status.State != fleet.DeploymentReady || !status.Record.KnownGood {
		t.Fatalf("Status menyimpang: %+v", status)
	}
}

func TestRollbackToPreviousKnownGood(t *testing.T) {
	ctx := context.Background()
	f := newDeploymentFixture(t, nil)

	first := f.signedManifest(t, nil)
	firstRecord, err := f.service.Apply(ctx, first, f.preflightReports())
	if err != nil {
		t.Fatal(err)
	}
	for _, instance := range []string{"worker-1", "worker-2"} {
		if _, err := f.service.ReportWorkerRevision(ctx, "cluster-a", "inference", instance, first.Revision, firstRecord.Generation); err != nil {
			t.Fatal(err)
		}
	}

	second := f.signedManifest(t, func(m *fleet.DeploymentManifest) {
		m.ManifestID = "deploy-2"
		m.Revision.BinaryVersion = "v1.3.1"
		m.Revision.ConfigRevision = "cfg-9"
	})
	secondRecord, err := f.service.Apply(ctx, second, f.preflightReports())
	if err != nil {
		t.Fatal(err)
	}
	history := f.service.History("cluster-a", "inference")
	if len(history) != 2 || !history[0].Superseded || !history[0].KnownGood {
		t.Fatalf("history salah: %+v", history)
	}

	rolled, err := f.service.Rollback(ctx, "cluster-a", "inference")
	if err != nil {
		t.Fatal(err)
	}
	if rolled.ManifestID != "deploy-1" || rolled.RolledBackFrom != "deploy-2" || rolled.Generation != secondRecord.Generation+1 {
		t.Fatalf("record rollback salah: %+v", rolled)
	}
	desired, _ := f.store.Desired()
	if !desired.Groups[0].Revision.Equal(first.Revision) {
		t.Fatalf("desired sesudah rollback harus revisi known-good: %+v", desired.Groups[0].Revision)
	}
	if !f.audit.has("fleet.deploy.rollback", "ok") {
		t.Fatal("audit rollback ok tidak terekam")
	}
}

func TestRollbackWithoutKnownGoodFails(t *testing.T) {
	ctx := context.Background()
	f := newDeploymentFixture(t, nil)
	manifest := f.signedManifest(t, nil)
	if _, err := f.service.Apply(ctx, manifest, f.preflightReports()); err != nil {
		t.Fatal(err)
	}
	// Belum ada worker melaporkan: belum ada known-good.
	if _, err := f.service.Rollback(ctx, "cluster-a", "inference"); !errors.Is(err, fleet.ErrNoKnownGoodDeployment) {
		t.Fatalf("rollback tanpa known-good: err = %v", err)
	}
	desired, _ := f.store.Desired()
	if desired.Generation != 4 {
		t.Fatalf("desired berubah oleh rollback gagal: gen %d", desired.Generation)
	}
	if _, err := f.service.Rollback(ctx, "cluster-a", "batch"); !errors.Is(err, fleet.ErrDeploymentNotFound) {
		t.Fatalf("rollback grup tak ada: err = %v", err)
	}
}
