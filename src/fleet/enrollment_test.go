package fleet_test

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/identity"
)

type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

type auditCollector struct {
	mu     sync.Mutex
	events []fleet.EnrollmentAuditEvent
}

func (c *auditCollector) sink(e fleet.EnrollmentAuditEvent) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.events = append(c.events, e)
}

func (c *auditCollector) has(action, outcome string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, e := range c.events {
		if e.Action == action && e.Outcome == outcome {
			return true
		}
	}
	return false
}

type enrollmentFixture struct {
	provider *credential.StaticProvider
	store    *fleet.Store
	service  *fleet.EnrollmentService
	clock    *fakeClock
	audit    *auditCollector
}

func newEnrollmentFixture(t *testing.T) *enrollmentFixture {
	t.Helper()
	ctx := context.Background()
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	provider, err := credential.NewStaticProvider(credential.Config{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.PutDesired(ctx, validDesired()); err != nil {
		t.Fatal(err)
	}
	collector := &auditCollector{}
	service, err := fleet.NewEnrollmentService(provider, store, fleet.EnrollmentOptions{
		TrustDomains: map[string]identity.TenantID{"prod.example": "tenant-a"},
		WorkerTTL:    time.Hour,
		Now:          clock.Now,
		AuditSink:    collector.sink,
	})
	if err != nil {
		t.Fatal(err)
	}
	return &enrollmentFixture{provider: provider, store: store, service: service, clock: clock, audit: collector}
}

func (f *enrollmentFixture) issueBootstrap(t *testing.T, workerID, tenant string, actions ...authz.Action) credential.IssuedCredential {
	t.Helper()
	issued, err := f.provider.Issue(context.Background(), credential.IssueRequest{
		TenantID:  identity.TenantID(tenant),
		SubjectID: workerID,
		Kind:      credential.KindService,
		WorkerID:  workerID,
		Actions:   actions,
		TTL:       24 * time.Hour,
	})
	if err != nil {
		t.Fatal(err)
	}
	return issued
}

func validBootstrapConfig() fleet.BootstrapConfig {
	return fleet.BootstrapConfig{
		SchemaVersion:      fleet.BootstrapSchemaVersion,
		ClusterID:          "cluster-a",
		GroupID:            "inference",
		InstanceID:         "worker-1",
		TrustDomain:        "prod.example",
		ExpectedGeneration: 3,
	}
}

func TestEnrollHappyPathAndAuthenticateWorker(t *testing.T) {
	ctx := context.Background()
	f := newEnrollmentFixture(t)
	bootstrap := f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll)

	result, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-1", bootstrap.Secret())
	if err != nil {
		t.Fatal(err)
	}
	if result.AlreadyEnrolled {
		t.Fatal("enrollment pertama tidak boleh AlreadyEnrolled")
	}
	if result.Issued.Secret() == "" {
		t.Fatal("enrollment baru wajib mengeluarkan secret worker")
	}
	record := result.Record
	if record.InstanceID != "worker-1" || record.GroupID != "inference" ||
		record.TrustDomain != "prod.example" || record.TenantID != "tenant-a" ||
		record.Generation != 3 || record.CredentialID == "" || record.ExpiresAt.IsZero() {
		t.Fatalf("record tidak lengkap: %+v", record)
	}
	// Record tidak boleh memuat secret dalam serialisasi apa pun.
	raw, _ := json.Marshal(record)
	if strings.Contains(string(raw), result.Issued.Secret()) || strings.Contains(string(raw), bootstrap.Secret()) {
		t.Fatal("record enrollment membocorkan secret")
	}
	binding, err := f.service.AuthenticateWorker(ctx, result.Issued.Secret())
	if err != nil {
		t.Fatal(err)
	}
	if binding.InstanceID != "worker-1" || binding.ClusterID != "cluster-a" ||
		binding.TenantID != "tenant-a" || binding.CredentialID != record.CredentialID {
		t.Fatalf("binding salah: %+v", binding)
	}
	if !f.audit.has("fleet.enroll", "ok") {
		t.Fatal("audit enroll ok tidak terekam")
	}
	if got := f.service.EnrollmentCount(); got != 1 {
		t.Fatalf("EnrollmentCount = %d, ingin 1", got)
	}
}

func TestEnrollRejectsUnauthorizedAndUnpermitted(t *testing.T) {
	ctx := context.Background()
	cases := map[string]struct {
		mutateConfig func(*fleet.BootstrapConfig)
		prepare      func(f *enrollmentFixture) string
		wantErr      error
	}{
		"secret salah": {
			prepare: func(f *enrollmentFixture) string { return "bukan-secret-bootstrap-yang-valid" },
			wantErr: fleet.ErrEnrollmentDenied,
		},
		"binding worker lain": {
			prepare: func(f *enrollmentFixture) string {
				return f.issueBootstrap(t, "worker-2", "tenant-a", fleet.ActionFleetEnroll).Secret()
			},
			wantErr: fleet.ErrEnrollmentDenied,
		},
		"tanpa action enroll": {
			prepare: func(f *enrollmentFixture) string {
				return f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetReport).Secret()
			},
			wantErr: fleet.ErrEnrollmentDenied,
		},
		"tenant mismatch": {
			prepare: func(f *enrollmentFixture) string {
				return f.issueBootstrap(t, "worker-1", "tenant-b", fleet.ActionFleetEnroll).Secret()
			},
			wantErr: fleet.ErrEnrollmentDenied,
		},
		"trust domain tak dikenal": {
			mutateConfig: func(c *fleet.BootstrapConfig) { c.TrustDomain = "dev.example" },
			prepare: func(f *enrollmentFixture) string {
				return f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll).Secret()
			},
			wantErr: fleet.ErrEnrollmentDenied,
		},
		"group tidak diizinkan": {
			mutateConfig: func(c *fleet.BootstrapConfig) { c.GroupID = "batch" },
			prepare: func(f *enrollmentFixture) string {
				return f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll).Secret()
			},
			wantErr: errs.ErrUnauthorized,
		},
		"cluster mismatch": {
			mutateConfig: func(c *fleet.BootstrapConfig) { c.ClusterID = "cluster-b" },
			prepare: func(f *enrollmentFixture) string {
				return f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll).Secret()
			},
			wantErr: fleet.ErrClusterMismatch,
		},
		"generation basi": {
			mutateConfig: func(c *fleet.BootstrapConfig) { c.ExpectedGeneration = 2 },
			prepare: func(f *enrollmentFixture) string {
				return f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll).Secret()
			},
			wantErr: fleet.ErrStaleState,
		},
		"secret bootstrap hasil rotasi": {
			prepare: func(f *enrollmentFixture) string {
				issued := f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll)
				if _, err := f.provider.Rotate(ctx, issued.Credential.ID); err != nil {
					t.Fatal(err)
				}
				return issued.Secret() // secret lama, kini ViaPreviousSecret
			},
			wantErr: fleet.ErrEnrollmentDenied,
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			f := newEnrollmentFixture(t)
			config := validBootstrapConfig()
			if tc.mutateConfig != nil {
				tc.mutateConfig(&config)
			}
			secret := tc.prepare(f)
			_, err := f.service.Enroll(ctx, config, "req-1", secret)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("err = %v, ingin chain %v", err, tc.wantErr)
			}
			if got := f.service.EnrollmentCount(); got != 0 {
				t.Fatalf("enrollment gagal tidak boleh tercatat, count = %d", got)
			}
			if !f.audit.has("fleet.enroll", "denied") {
				t.Fatal("penolakan enrollment wajib terekam audit denied")
			}
		})
	}
}

func TestEnrollmentServiceValidation(t *testing.T) {
	f := newEnrollmentFixture(t)
	if _, err := fleet.NewEnrollmentService(nil, f.store, fleet.EnrollmentOptions{
		TrustDomains: map[string]identity.TenantID{"prod.example": "tenant-a"},
	}); err == nil {
		t.Fatal("manager nil harus ditolak")
	}
	if _, err := fleet.NewEnrollmentService(f.provider, nil, fleet.EnrollmentOptions{
		TrustDomains: map[string]identity.TenantID{"prod.example": "tenant-a"},
	}); err == nil {
		t.Fatal("desired source nil harus ditolak")
	}
	if _, err := fleet.NewEnrollmentService(f.provider, f.store, fleet.EnrollmentOptions{}); err == nil {
		t.Fatal("trust domains kosong harus ditolak")
	}
	if _, err := fleet.NewEnrollmentService(f.provider, f.store, fleet.EnrollmentOptions{
		TrustDomains: map[string]identity.TenantID{"prod.example": "tenant-a"},
		WorkerTTL:    90 * 24 * time.Hour,
	}); err == nil {
		t.Fatal("TTL melebihi maksimum harus ditolak")
	}
}
