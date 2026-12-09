package fleet

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/registry"
)

// Kode alasan verdict/placement. Kode adalah himpunan tertutup yang
// stabil untuk otomasi; teks penjelasan bebas masuk ke Details verdict.
const (
	ReasonInvalidReport        = "invalid-report"
	ReasonInvalidReadiness     = "invalid-readiness"
	ReasonIdentityMismatch     = "identity-mismatch"
	ReasonStaleReport          = "stale-report"
	ReasonStaleReadiness       = "stale-readiness"
	ReasonUnknownRevision      = "unknown-revision"
	ReasonManifestIncompatible = "manifest-incompatible"
	ReasonProcessNotAlive      = "process-not-alive"
	ReasonWorkerNotReady       = "worker-not-ready"
	ReasonModelNotReady        = "model-not-ready"
	ReasonDraining             = "draining"
	ReasonQuarantined          = "quarantined"
	ReasonMissingReadiness     = "missing-readiness"
	ReasonQueryMismatch        = "query-mismatch"
	ReasonPolicyDenied         = "policy-denied"
)

const (
	maxCapabilityDTypes    = 16
	maxCapabilityOperators = 256
	maxCapabilityFeatures  = 64
	maxClockSkew           = time.Minute
	defaultMaxReportAge    = 30 * time.Second
	maxReportAgeLimit      = time.Hour
)

// CompatibilityStatus adalah hasil rekonsiliasi capability satu worker.
type CompatibilityStatus string

const (
	StatusCompatible   CompatibilityStatus = "compatible"
	StatusIncompatible CompatibilityStatus = "incompatible"
	StatusStale        CompatibilityStatus = "stale"
)

// Validate memeriksa status kompatibilitas adalah nilai tertutup.
func (s CompatibilityStatus) Validate() error {
	switch s {
	case StatusCompatible, StatusIncompatible, StatusStale:
		return nil
	default:
		return fmt.Errorf("%w: unknown compatibility status %q", errs.ErrInvalidArgument, s)
	}
}

// CapabilityVerdict adalah keputusan rekonsiliasi untuk satu report.
//
// Status menyatakan kompatibilitas capability terhadap manifest:
// compatible, incompatible, atau stale. Eligible adalah keputusan
// routing yang sebenarnya: true hanya bila capability compatible DAN
// tidak ada alasan apa pun (readiness, draining, karantina, stale).
// Worker dengan capability compatible tetapi model masih loading
// memiliki Status compatible dan Eligible false.
// Quarantine menandai verdict yang memicu karantina (report korup,
// identitas tak cocok, revisi tak dikenal, atau tak kompatibel dengan
// manifest). Stale dan gerbang readiness TIDAK memicu karantina.
type CapabilityVerdict struct {
	SchemaVersion int                 `json:"schema_version"`
	ClusterID     string              `json:"cluster_id"`
	GroupID       string              `json:"group_id"`
	InstanceID    string              `json:"instance_id"`
	ModelID       string              `json:"model_id"`
	ModelRevision string              `json:"model_revision"`
	Status        CompatibilityStatus `json:"status"`
	Eligible      bool                `json:"eligible"`
	Quarantine    bool                `json:"quarantine"`
	Reasons       []string            `json:"reasons,omitempty"`
	Details       []string            `json:"details,omitempty"`
	EvaluatedAt   time.Time           `json:"evaluated_at"`
}

// ManifestSource memasok manifest model immutable berdasarkan
// (modelID, revision) persis. Implementasi mengembalikan salinan yang
// aman dari mutasi pemanggil. false berarti revisi tidak dikenal.
type ManifestSource interface {
	Manifest(ctx context.Context, modelID, revision string) (*registry.ModelManifest, bool, error)
}

// ManifestSourceFunc menyesuaikan fungsi biasa menjadi ManifestSource.
type ManifestSourceFunc func(ctx context.Context, modelID, revision string) (*registry.ModelManifest, bool, error)

// Manifest memanggil fungsi yang dibungkus.
func (f ManifestSourceFunc) Manifest(ctx context.Context, modelID, revision string) (*registry.ModelManifest, bool, error) {
	if f == nil {
		return nil, false, fmt.Errorf("%w: manifest source function is nil", errs.ErrInvalidArgument)
	}
	return f(ctx, modelID, revision)
}

// MapManifestSource adalah ManifestSource in-memory dari daftar
// manifest yang sudah tervalidasi. Ini adalah referensi lokal untuk
// controller/test; sumber berbasis registry durable (mis. memuat
// manifest lewat registry/bundle lalu mengisi peta ini, atau
// implementasi langsung ManifestSource di atas LocalProvider) adalah
// wiring aplikasi.
type MapManifestSource struct {
	manifests map[string]*registry.ModelManifest
}

// NewMapManifestSource membuat sumber dari manifest tervalidasi.
// Duplikat (model, revisi) dan manifest tak valid ditolak.
func NewMapManifestSource(manifests []*registry.ModelManifest) (*MapManifestSource, error) {
	if len(manifests) > maxObservedInPlan {
		return nil, fmt.Errorf("%w: manifests %d exceeds limit %d", errs.ErrResourceExhausted, len(manifests), maxObservedInPlan)
	}
	source := &MapManifestSource{manifests: make(map[string]*registry.ModelManifest, len(manifests))}
	for _, manifest := range manifests {
		if manifest == nil {
			return nil, fmt.Errorf("%w: nil model manifest", errs.ErrInvalidArgument)
		}
		if err := manifest.Validate(); err != nil {
			return nil, err
		}
		key := manifest.Model.Name + "\x00" + manifest.Revision
		if _, dup := source.manifests[key]; dup {
			return nil, fmt.Errorf("%w: duplicate manifest %q@%q", errs.ErrInvalidArgument, manifest.Model.Name, manifest.Revision)
		}
		clone := manifest.Clone()
		source.manifests[key] = &clone
	}
	return source, nil
}

// Manifest mengembalikan salinan manifest untuk (modelID, revision) persis.
func (s *MapManifestSource) Manifest(ctx context.Context, modelID, revision string) (*registry.ModelManifest, bool, error) {
	if err := checkContext(ctx); err != nil {
		return nil, false, err
	}
	if s == nil {
		return nil, false, fmt.Errorf("%w: nil manifest source", errs.ErrInvalidArgument)
	}
	manifest, ok := s.manifests[modelID+"\x00"+revision]
	if !ok {
		return nil, false, nil
	}
	clone := manifest.Clone()
	return &clone, true, nil
}

// CapabilityOptions mengontrol CapabilityReconciler.
type CapabilityOptions struct {
	// MaxReportAge adalah umur maksimum report yang masih dianggap
	// segar. Nol berarti 30 detik; maksimum 1 jam.
	MaxReportAge time.Duration
	// MaxReadinessAge adalah umur maksimum snapshot readiness.
	// Nol berarti mengikuti MaxReportAge.
	MaxReadinessAge time.Duration
	// Now adalah jam layanan (default time.Now).
	Now func() time.Time
	// Ledger adalah ledger karantina yang dipakai. Nil berarti
	// ledger in-memory baru dengan jam yang sama.
	Ledger *QuarantineLedger
	// Policy adalah kebijakan placement opsional (autz/quota milik
	// aplikasi). Nil berarti tanpa kebijakan tambahan pada lapisan ini.
	Policy PlacementPolicy
}

// CapabilityReconciler merekonsiliasi capability report + readiness
// snapshot terhadap manifest registry immutable. Reconcile bersifat
// murni terhadap input (selain jam dan pembacaan ledger); mutasi
// ledger hanya lewat ReconcileAndRecord dan EligibleWorkers.
type CapabilityReconciler struct {
	source          ManifestSource
	ledger          *QuarantineLedger
	maxReportAge    time.Duration
	maxReadinessAge time.Duration
	now             func() time.Time
	policy          PlacementPolicy
}

// NewCapabilityReconciler membuat reconciler tervalidasi.
func NewCapabilityReconciler(source ManifestSource, opts CapabilityOptions) (*CapabilityReconciler, error) {
	if source == nil {
		return nil, fmt.Errorf("%w: manifest source is required", errs.ErrInvalidArgument)
	}
	reportAge := opts.MaxReportAge
	if reportAge == 0 {
		reportAge = defaultMaxReportAge
	}
	if reportAge < 0 || reportAge > maxReportAgeLimit {
		return nil, fmt.Errorf("%w: max report age %v outside (0,%v]", errs.ErrInvalidArgument, opts.MaxReportAge, maxReportAgeLimit)
	}
	readinessAge := opts.MaxReadinessAge
	if readinessAge == 0 {
		readinessAge = reportAge
	}
	if readinessAge < 0 || readinessAge > maxReportAgeLimit {
		return nil, fmt.Errorf("%w: max readiness age %v outside (0,%v]", errs.ErrInvalidArgument, opts.MaxReadinessAge, maxReportAgeLimit)
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	ledger := opts.Ledger
	if ledger == nil {
		ledger = NewQuarantineLedger(now)
	}
	return &CapabilityReconciler{
		source: source, ledger: ledger,
		maxReportAge: reportAge, maxReadinessAge: readinessAge,
		now: now, policy: opts.Policy,
	}, nil
}

// Ledger mengembalikan ledger karantina reconciler.
func (r *CapabilityReconciler) Ledger() *QuarantineLedger {
	return r.ledger
}

func isStale(at, now time.Time, maxAge time.Duration) bool {
	if at.After(now.Add(maxClockSkew)) {
		return true
	}
	return now.Sub(at) > maxAge
}

func addReason(verdict *CapabilityVerdict, code string) {
	if !containsString(verdict.Reasons, code) {
		verdict.Reasons = append(verdict.Reasons, code)
	}
}

// Reconcile mengevaluasi satu pasangan (report, readiness) dan
// mengembalikan verdict. Error hanya untuk kegagalan infrastruktur
// (context, sumber manifest); semua kegagalan yang attributable ke
// worker (korup, basi, tak kompatibel, belum siap) adalah verdict
// dengan Eligible=false, bukan error.
func (r *CapabilityReconciler) Reconcile(ctx context.Context, report CapabilityReport, readiness ReadinessSnapshot) (CapabilityVerdict, error) {
	if err := checkContext(ctx); err != nil {
		return CapabilityVerdict{}, err
	}
	now := r.now()
	verdict := CapabilityVerdict{
		SchemaVersion: SchemaVersion,
		ClusterID:     report.ClusterID,
		GroupID:       report.GroupID,
		InstanceID:    report.InstanceID,
		ModelID:       report.ModelID,
		ModelRevision: report.ModelRevision,
		EvaluatedAt:   now,
	}
	if err := report.Validate(); err != nil {
		verdict.Status = StatusIncompatible
		verdict.Quarantine = true
		addReason(&verdict, ReasonInvalidReport)
		verdict.Details = append(verdict.Details, err.Error())
		return verdict, nil
	}
	if err := readiness.Validate(); err != nil {
		verdict.Status = StatusIncompatible
		verdict.Quarantine = true
		addReason(&verdict, ReasonInvalidReadiness)
		verdict.Details = append(verdict.Details, err.Error())
		return verdict, nil
	}
	report = report.normalized()
	if readiness.ClusterID != report.ClusterID || readiness.GroupID != report.GroupID || readiness.InstanceID != report.InstanceID {
		verdict.Status = StatusIncompatible
		verdict.Quarantine = true
		addReason(&verdict, ReasonIdentityMismatch)
		return verdict, nil
	}

	incompatible := false
	stale := false
	if r.ledger.Active(report.ClusterID, report.GroupID, report.InstanceID) {
		addReason(&verdict, ReasonQuarantined)
	}
	if isStale(report.ReportedAt, now, r.maxReportAge) {
		addReason(&verdict, ReasonStaleReport)
		stale = true
	}
	if isStale(readiness.ObservedAt, now, r.maxReadinessAge) {
		addReason(&verdict, ReasonStaleReadiness)
		stale = true
	}

	manifest, found, err := r.source.Manifest(ctx, report.ModelID, report.ModelRevision)
	if err != nil {
		return CapabilityVerdict{}, err
	}
	if !found || manifest == nil || manifest.Model.Name != report.ModelID || manifest.Revision != report.ModelRevision {
		incompatible = true
		addReason(&verdict, ReasonUnknownRevision)
	} else {
		if len(manifest.Quantization) > 0 {
			declared := make([]string, 0, len(manifest.Quantization))
			for _, q := range manifest.Quantization {
				declared = append(declared, q.Method)
			}
			if report.Quantization == "" || !containsString(declared, report.Quantization) {
				incompatible = true
				addReason(&verdict, ReasonManifestIncompatible)
				verdict.Details = append(verdict.Details, fmt.Sprintf("quantization %q is not declared by manifest", report.Quantization))
			}
		}
		for _, op := range manifest.Runtime.RequiredOps {
			if !containsString(report.Operators, op) {
				incompatible = true
				addReason(&verdict, ReasonManifestIncompatible)
				verdict.Details = append(verdict.Details, fmt.Sprintf("required op %q not reported", op))
			}
		}
		for _, requirement := range manifest.OperatorRequirements {
			if !containsString(report.Operators, requirement.Name) {
				incompatible = true
				addReason(&verdict, ReasonManifestIncompatible)
				verdict.Details = append(verdict.Details, fmt.Sprintf("required operator %q not reported", requirement.Name))
			}
		}
		for _, feature := range manifest.Runtime.RequiredFeatures {
			if !containsString(report.Features, feature) {
				incompatible = true
				addReason(&verdict, ReasonManifestIncompatible)
				verdict.Details = append(verdict.Details, fmt.Sprintf("required feature %q not reported", feature))
			}
		}
		// ResolveManifest dibatasi pada dimensi yang semantiknya sama:
		// status, arsitektur, tokenizer, dtype, konteks, versi runtime.
		// Kuantisasi/operator/fitur dinilai fleet di atas secara eksplisit
		// karena ResolveManifest melewatkan pemeriksaan itu bila daftar
		// capabilities kosong (permisif), dan menuntut SEMUA metode
		// kuantisasi manifest hadir bila diisi.
		caps := registry.RuntimeCapabilities{
			RuntimeVersion:   report.RuntimeVersion,
			Architectures:    []string{report.Architecture},
			TokenizerTypes:   []string{report.Tokenizer},
			DTypes:           report.DTypes,
			MaxContextTokens: report.ContextLimit,
		}
		resolution, err := registry.ResolveManifest(manifest, caps)
		if err != nil {
			return CapabilityVerdict{}, err
		}
		if resolution.Status != registry.ResolutionCompatible {
			incompatible = true
			addReason(&verdict, ReasonManifestIncompatible)
			verdict.Details = append(verdict.Details, resolution.Reasons...)
		}
	}

	_, gateReasons := readiness.EligibleFor(report.ModelID, report.ModelRevision)
	for _, code := range gateReasons {
		addReason(&verdict, code)
	}

	switch {
	case incompatible:
		verdict.Status = StatusIncompatible
		verdict.Quarantine = true
	case stale:
		verdict.Status = StatusStale
	default:
		verdict.Status = StatusCompatible
	}
	verdict.Eligible = len(verdict.Reasons) == 0
	return verdict, nil
}

// ReconcileAndRecord mengevaluasi seperti Reconcile dan, bila verdict
// meminta karantina, mencatatnya ke ledger. Karantina aktif dari
// episode sebelumnya tidak pernah dicabut oleh fungsi ini.
func (r *CapabilityReconciler) ReconcileAndRecord(ctx context.Context, report CapabilityReport, readiness ReadinessSnapshot) (CapabilityVerdict, error) {
	verdict, err := r.Reconcile(ctx, report, readiness)
	if err != nil {
		return CapabilityVerdict{}, err
	}
	if verdict.Quarantine {
		r.ledger.RecordVerdict(verdict)
	}
	return verdict, nil
}
