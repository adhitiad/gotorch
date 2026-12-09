package fleet_test

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/registry"
)

func validManifest() *registry.ModelManifest {
	return &registry.ModelManifest{
		SchemaVersion: registry.ModelManifestSchemaVersion,
		Model:         registry.ModelIdentity{Name: "chat-model", Family: "llama"},
		Revision:      "rev-a",
		Artifacts: []registry.ManifestTensorFile{{
			Name: "weights", Path: "model.safetensors",
			Digest: "sha256:" + strings.Repeat("a", 64), Size: 16, Format: "safetensors", Role: "weights",
		}},
		Architecture: registry.ManifestArchitecture{Name: "llama", Variant: "3"},
		Tokenizer:    registry.ManifestTokenizer{Type: "bpe", Config: "tokenizer.json", Files: []string{"tokenizer.json"}, Required: true},
		DTypes:       []string{"fp16"},
		Quantization: []registry.ManifestQuantization{{Method: "q4_0", Bits: 4, Group: 32, Weight: "int4", Compute: "fp16"}},
		Context:      registry.ManifestContextLimits{MaxContextTokens: 8192, MaxBatchTokens: 4096, MaxBatchSize: 8},
		Runtime:      registry.ManifestRuntimeRequirements{MinRuntimeVersion: "1.0.0", RequiredOps: []string{"matmul"}, RequiredFeatures: []string{"cpu"}},
		License:      "apache-2.0",
		Status:       registry.ManifestStatusSupported,
	}
}

func capabilityFixture(t *testing.T) (*fleet.CapabilityReconciler, *fakeClock) {
	t.Helper()
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	source, err := fleet.NewMapManifestSource([]*registry.ModelManifest{validManifest()})
	if err != nil {
		t.Fatal(err)
	}
	reconciler, err := fleet.NewCapabilityReconciler(source, fleet.CapabilityOptions{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	return reconciler, clock
}

func validReport(at time.Time) fleet.CapabilityReport {
	return fleet.CapabilityReport{
		SchemaVersion:  fleet.SchemaVersion,
		ClusterID:      "cluster-a",
		GroupID:        "inference",
		InstanceID:     "worker-1",
		ModelID:        "chat-model",
		ModelRevision:  "rev-a",
		RuntimeVersion: "1.2.0",
		Architecture:   "llama",
		Tokenizer:      "bpe",
		Quantization:   "q4_0",
		DTypes:         []string{"fp16"},
		Operators:      []string{"matmul"},
		Features:       []string{"cpu"},
		ContextLimit:   8192,
		Platform:       "linux/amd64",
		MemoryBytes:    1 << 30,
		MaxConcurrent:  4,
		ReportedAt:     at,
	}
}

func validReadiness(at time.Time) fleet.ReadinessSnapshot {
	return fleet.ReadinessSnapshot{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		GroupID:       "inference",
		InstanceID:    "worker-1",
		Process:       fleet.ProcessAlive,
		Worker:        fleet.ReadinessReady,
		Models: []fleet.ModelReadiness{
			{ModelID: "chat-model", Revision: "rev-a", State: fleet.ModelReadinessReady},
		},
		ObservedAt: at,
	}
}

func TestReconcileCompatibleAndEligible(t *testing.T) {
	ctx := context.Background()
	reconciler, clock := capabilityFixture(t)
	verdict, err := reconciler.Reconcile(ctx, validReport(clock.Now()), validReadiness(clock.Now()))
	if err != nil {
		t.Fatal(err)
	}
	if verdict.Status != fleet.StatusCompatible || !verdict.Eligible || verdict.Quarantine || len(verdict.Reasons) != 0 {
		t.Fatalf("verdict salah: %+v", verdict)
	}
}

func TestReadinessDimensionsGateEligibilitySeparately(t *testing.T) {
	ctx := context.Background()
	cases := map[string]struct {
		mutate func(*fleet.ReadinessSnapshot)
		code   string
	}{
		"proses mati": {
			mutate: func(s *fleet.ReadinessSnapshot) { s.Process = fleet.ProcessDead },
			code:   fleet.ReasonProcessNotAlive,
		},
		"proses tak diketahui": {
			mutate: func(s *fleet.ReadinessSnapshot) { s.Process = fleet.ProcessUnknown },
			code:   fleet.ReasonProcessNotAlive,
		},
		"worker belum siap": {
			mutate: func(s *fleet.ReadinessSnapshot) { s.Worker = fleet.ReadinessNotReady },
			code:   fleet.ReasonWorkerNotReady,
		},
		"sedang draining": {
			mutate: func(s *fleet.ReadinessSnapshot) { s.Draining = true },
			code:   fleet.ReasonDraining,
		},
		"model loading": {
			mutate: func(s *fleet.ReadinessSnapshot) { s.Models[0].State = fleet.ModelReadinessLoading },
			code:   fleet.ReasonModelNotReady,
		},
		"model unloaded": {
			mutate: func(s *fleet.ReadinessSnapshot) { s.Models[0].State = fleet.ModelReadinessUnloaded },
			code:   fleet.ReasonModelNotReady,
		},
		"revisi model lain": {
			mutate: func(s *fleet.ReadinessSnapshot) { s.Models[0].Revision = "rev-old" },
			code:   fleet.ReasonModelNotReady,
		},
		"tanpa entri model": {
			mutate: func(s *fleet.ReadinessSnapshot) { s.Models = nil },
			code:   fleet.ReasonModelNotReady,
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			reconciler, clock := capabilityFixture(t)
			readiness := validReadiness(clock.Now())
			tc.mutate(&readiness)
			verdict, err := reconciler.Reconcile(ctx, validReport(clock.Now()), readiness)
			if err != nil {
				t.Fatal(err)
			}
			if verdict.Eligible || verdict.Quarantine {
				t.Fatalf("harus tidak eligible dan tidak karantina: %+v", verdict)
			}
			if verdict.Status != fleet.StatusCompatible {
				t.Fatalf("capability tetap compatible, status = %q", verdict.Status)
			}
			found := false
			for _, reason := range verdict.Reasons {
				if reason == tc.code {
					found = true
				}
			}
			if !found {
				t.Fatalf("kode %q tidak ada di reasons %v", tc.code, verdict.Reasons)
			}
		})
	}
}

func TestReconcileStaleReportAndReadiness(t *testing.T) {
	ctx := context.Background()
	reconciler, clock := capabilityFixture(t)
	now := clock.Now()

	staleReport := validReport(now.Add(-2 * time.Minute))
	verdict, err := reconciler.Reconcile(ctx, staleReport, validReadiness(now))
	if err != nil {
		t.Fatal(err)
	}
	if verdict.Status != fleet.StatusStale || verdict.Eligible || verdict.Quarantine {
		t.Fatalf("report basi: %+v", verdict)
	}
	found := false
	for _, reason := range verdict.Reasons {
		if reason == fleet.ReasonStaleReport {
			found = true
		}
	}
	if !found {
		t.Fatalf("kode stale tidak ada: %v", verdict.Reasons)
	}

	futureReport := validReport(now.Add(2 * time.Minute))
	verdict, err = reconciler.Reconcile(ctx, futureReport, validReadiness(now))
	if err != nil {
		t.Fatal(err)
	}
	if verdict.Status != fleet.StatusStale {
		t.Fatalf("report masa depan (skew) harus stale: %+v", verdict)
	}

	staleReadiness := validReadiness(now.Add(-2 * time.Minute))
	verdict, err = reconciler.Reconcile(ctx, validReport(now), staleReadiness)
	if err != nil {
		t.Fatal(err)
	}
	if verdict.Status != fleet.StatusStale || verdict.Quarantine {
		t.Fatalf("readiness basi: %+v", verdict)
	}
}

func TestReconcileIncompatibleQuarantines(t *testing.T) {
	ctx := context.Background()
	cases := map[string]struct {
		mutateReport func(*fleet.CapabilityReport)
		code         string
	}{
		"arsitektur lain": {
			mutateReport: func(r *fleet.CapabilityReport) { r.Architecture = "mistral" },
			code:         fleet.ReasonManifestIncompatible,
		},
		"tokenizer lain": {
			mutateReport: func(r *fleet.CapabilityReport) { r.Tokenizer = "sentencepiece" },
			code:         fleet.ReasonManifestIncompatible,
		},
		"kuantisasi tak dideklarasikan": {
			mutateReport: func(r *fleet.CapabilityReport) { r.Quantization = "q8_0" },
			code:         fleet.ReasonManifestIncompatible,
		},
		"operator wajib hilang": {
			mutateReport: func(r *fleet.CapabilityReport) { r.Operators = nil },
			code:         fleet.ReasonManifestIncompatible,
		},
		"fitur wajib hilang": {
			mutateReport: func(r *fleet.CapabilityReport) { r.Features = []string{"other"} },
			code:         fleet.ReasonManifestIncompatible,
		},
		"dtype tak cocok": {
			mutateReport: func(r *fleet.CapabilityReport) { r.DTypes = []string{"int8"} },
			code:         fleet.ReasonManifestIncompatible,
		},
		"konteks terlalu kecil": {
			mutateReport: func(r *fleet.CapabilityReport) { r.ContextLimit = 1024 },
			code:         fleet.ReasonManifestIncompatible,
		},
		"runtime terlalu tua": {
			mutateReport: func(r *fleet.CapabilityReport) { r.RuntimeVersion = "0.9.0" },
			code:         fleet.ReasonManifestIncompatible,
		},
		"revisi tak dikenal": {
			mutateReport: func(r *fleet.CapabilityReport) { r.ModelRevision = "rev-zzz" },
			code:         fleet.ReasonUnknownRevision,
		},
		"tanpa dtype": {
			mutateReport: func(r *fleet.CapabilityReport) { r.DTypes = nil },
			code:         fleet.ReasonInvalidReport,
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			reconciler, clock := capabilityFixture(t)
			report := validReport(clock.Now())
			tc.mutateReport(&report)
			verdict, err := reconciler.Reconcile(ctx, report, validReadiness(clock.Now()))
			if err != nil {
				t.Fatal(err)
			}
			if verdict.Status != fleet.StatusIncompatible || !verdict.Quarantine || verdict.Eligible {
				t.Fatalf("harus incompatible+quarantine: %+v", verdict)
			}
			found := false
			for _, reason := range verdict.Reasons {
				if reason == tc.code {
					found = true
				}
			}
			if !found {
				t.Fatalf("kode %q tidak ada di %v", tc.code, verdict.Reasons)
			}
		})
	}
}

func TestReconcileIdentityMismatchQuarantines(t *testing.T) {
	ctx := context.Background()
	reconciler, clock := capabilityFixture(t)
	readiness := validReadiness(clock.Now())
	readiness.InstanceID = "worker-2"
	verdict, err := reconciler.Reconcile(ctx, validReport(clock.Now()), readiness)
	if err != nil {
		t.Fatal(err)
	}
	if verdict.Status != fleet.StatusIncompatible || !verdict.Quarantine {
		t.Fatalf("mismatch harus karantina: %+v", verdict)
	}
	found := false
	for _, reason := range verdict.Reasons {
		if reason == fleet.ReasonIdentityMismatch {
			found = true
		}
	}
	if !found {
		t.Fatalf("kode identity-mismatch tidak ada: %v", verdict.Reasons)
	}
	// Reconcile murni tidak mencatat ke ledger.
	if reconciler.Ledger().Active("cluster-a", "inference", "worker-1") {
		t.Fatal("Reconcile tidak boleh memutasi ledger karantina")
	}
}

func TestReconcileManifestSourceErrorPropagates(t *testing.T) {
	ctx := context.Background()
	_, clock := capabilityFixture(t)
	now := clock.Now()
	failing := fleet.ManifestSourceFunc(func(context.Context, string, string) (*registry.ModelManifest, bool, error) {
		return nil, false, errors.New("registry down")
	})
	reconciler, err := fleet.NewCapabilityReconciler(failing, fleet.CapabilityOptions{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := reconciler.Reconcile(ctx, validReport(now), validReadiness(now)); err == nil {
		t.Fatal("error sumber manifest harus diteruskan sebagai error")
	}
	if _, err := reconciler.Reconcile(ctx, validReport(now), validReadiness(now)); errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("error infrastruktur tidak boleh menjadi invalid argument")
	}
}

func TestRuntimeVersionFormatValidation(t *testing.T) {
	now := time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)
	for _, bad := range []string{"v1.2.0", "1.2.3.4", "1.x.0", "latest", "1..2"} {
		report := validReport(now)
		report.RuntimeVersion = bad
		if err := report.Validate(); err == nil {
			t.Fatalf("runtime version %q harus ditolak (semantik banding versi titik numerik)", bad)
		}
	}
	for _, good := range []string{"1", "1.2", "1.2.0", "0.9.0"} {
		report := validReport(now)
		report.RuntimeVersion = good
		if err := report.Validate(); err != nil {
			t.Fatalf("runtime version %q harus diterima: %v", good, err)
		}
	}
	manifest := validDeploymentManifest()
	manifest.MinRuntimeVersion = "v1.0.0"
	if err := manifest.Validate(); err == nil {
		t.Fatal("min runtime version berprefix-v harus ditolak konsisten")
	}
}

func TestMapManifestSourceValidation(t *testing.T) {
	if _, err := fleet.NewMapManifestSource([]*registry.ModelManifest{validManifest(), validManifest()}); err == nil {
		t.Fatal("manifest duplikat harus ditolak")
	}
	broken := validManifest()
	broken.Revision = ""
	if _, err := fleet.NewMapManifestSource([]*registry.ModelManifest{broken}); err == nil {
		t.Fatal("manifest tak valid harus ditolak")
	}
	source, err := fleet.NewMapManifestSource([]*registry.ModelManifest{validManifest()})
	if err != nil {
		t.Fatal(err)
	}
	foundManifest, found, err := source.Manifest(context.Background(), "chat-model", "rev-a")
	if err != nil || !found || foundManifest == nil {
		t.Fatalf("lookup: found=%v err=%v", found, err)
	}
	foundManifest.Model.Name = "mutated"
	again, _, _ := source.Manifest(context.Background(), "chat-model", "rev-a")
	if again.Model.Name != "chat-model" {
		t.Fatal("MapManifestSource harus mengembalikan salinan")
	}
	if _, found, _ := source.Manifest(context.Background(), "chat-model", "rev-zzz"); found {
		t.Fatal("revisi tak dikenal harus found=false")
	}
}
