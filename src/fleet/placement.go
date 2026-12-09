package fleet

import (
	"context"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// PlacementPolicy adalah kebijakan placement tambahan milik aplikasi
// (mis. authz/quota tenant pada TASK_22). Reconciler hanya menanyakannya
// untuk worker yang sudah eligible menurut capability+readiness;
// penolakan policy mengecualikan worker dari placement tanpa
// mengkarantinanya. Error policy membatalkan query placement: policy
// yang gagal tidak pernah ditafsirkan sebagai izin diam-diam.
type PlacementPolicy interface {
	AllowsPlacement(ctx context.Context, verdict CapabilityVerdict) (bool, error)
}

// PlacementPolicyFunc menyesuaikan fungsi biasa menjadi PlacementPolicy.
type PlacementPolicyFunc func(ctx context.Context, verdict CapabilityVerdict) (bool, error)

// AllowsPlacement memanggil fungsi yang dibungkus.
func (f PlacementPolicyFunc) AllowsPlacement(ctx context.Context, verdict CapabilityVerdict) (bool, error) {
	if f == nil {
		return false, fmt.Errorf("%w: placement policy function is nil", errs.ErrInvalidArgument)
	}
	return f(ctx, verdict)
}

// PlacementQuery mendefinisikan syarat minimum pemilihan worker.
// ModelID wajib. Revision, Platform, dan Quantization kosong berarti
// "apa pun"; minimum nol berarti tanpa minimum.
type PlacementQuery struct {
	ModelID           string   `json:"model_id"`
	ModelRevision     string   `json:"model_revision,omitempty"`
	Platform          string   `json:"platform,omitempty"`
	MinContextLimit   int      `json:"min_context_limit,omitempty"`
	MinMemoryBytes    int64    `json:"min_memory_bytes,omitempty"`
	Quantization      string   `json:"quantization,omitempty"`
	RequiredOperators []string `json:"required_operators,omitempty"`
	RequiredDTypes    []string `json:"required_dtypes,omitempty"`
}

// Validate memeriksa query placement.
func (q PlacementQuery) Validate() error {
	if !validID(q.ModelID) {
		return fmt.Errorf("%w: invalid query model id %q", errs.ErrInvalidArgument, q.ModelID)
	}
	if q.ModelRevision != "" && !validRevisionToken(q.ModelRevision) {
		return fmt.Errorf("%w: invalid query model revision %q", errs.ErrInvalidArgument, q.ModelRevision)
	}
	if q.Platform != "" && !validPlatformString(q.Platform) {
		return fmt.Errorf("%w: invalid query platform %q", errs.ErrInvalidArgument, q.Platform)
	}
	if q.MinContextLimit < 0 {
		return fmt.Errorf("%w: query min context limit must be non-negative", errs.ErrInvalidArgument)
	}
	if q.MinMemoryBytes < 0 {
		return fmt.Errorf("%w: query min memory bytes must be non-negative", errs.ErrInvalidArgument)
	}
	if q.Quantization != "" && !validCapabilityToken(q.Quantization, 64) {
		return fmt.Errorf("%w: invalid query quantization %q", errs.ErrInvalidArgument, q.Quantization)
	}
	if err := validateTokenList(q.RequiredOperators, 128, maxCapabilityOperators, "required operator"); err != nil {
		return err
	}
	if err := validateTokenList(q.RequiredDTypes, 32, maxCapabilityDTypes, "required dtype"); err != nil {
		return err
	}
	return nil
}

// matches melaporkan apakah report memenuhi syarat query selain
// eligibility capability/readiness.
func (q PlacementQuery) matches(report CapabilityReport) bool {
	if report.ModelID != q.ModelID {
		return false
	}
	if q.ModelRevision != "" && report.ModelRevision != q.ModelRevision {
		return false
	}
	if q.Platform != "" && report.Platform != q.Platform {
		return false
	}
	if report.ContextLimit < q.MinContextLimit || report.MemoryBytes < q.MinMemoryBytes {
		return false
	}
	if q.Quantization != "" && report.Quantization != q.Quantization {
		return false
	}
	for _, op := range q.RequiredOperators {
		if !containsString(report.Operators, op) {
			return false
		}
	}
	for _, dt := range q.RequiredDTypes {
		if !containsString(report.DTypes, dt) {
			return false
		}
	}
	return true
}

// PlacementCandidate adalah worker yang eligible untuk menerima
// pekerjaan baru menurut verdict, query, dan policy. Report dan
// Verdict adalah salinan yang aman dari mutasi pemanggil.
type PlacementCandidate struct {
	ClusterID  string            `json:"cluster_id"`
	GroupID    string            `json:"group_id"`
	InstanceID string            `json:"instance_id"`
	Report     CapabilityReport  `json:"report"`
	Verdict    CapabilityVerdict `json:"verdict"`
}

// IneligibleWorker adalah worker yang disaring keluar placement beserta
// alasan kodenya. Quarantine mencerminkan verdict dan berarti worker
// juga telah dicatat ke ledger karantina oleh EligibleWorkers.
type IneligibleWorker struct {
	ClusterID  string   `json:"cluster_id"`
	GroupID    string   `json:"group_id"`
	InstanceID string   `json:"instance_id"`
	ModelID    string   `json:"model_id"`
	Reasons    []string `json:"reasons"`
	Quarantine bool     `json:"quarantine"`
}

// EligibleWorkers mengevaluasi semua report terhadap pasangan
// readiness-nya, manifest registry, query, dan policy, lalu
// mengembalikan kandidat placement dan daftar yang tersaring beserta
// alasannya. Urutan hasil deterministik per (cluster, group, instance).
//
// Worker tanpa readiness snapshot tersaring dengan ReasonMissingReadiness
// tanpa karantina: ketiadaan bukti kesiapan bukan bukti korupsi.
// Worker dengan verdict karantina dicatat ke ledger sebagai efek
// penemuan placement. Error hanya untuk input yang cacat secara
// struktural (duplikat instance, query tak valid, batas terlampaui)
// atau kegagalan policy/sumber manifest.
func (r *CapabilityReconciler) EligibleWorkers(ctx context.Context, reports []CapabilityReport, readiness []ReadinessSnapshot, query PlacementQuery) ([]PlacementCandidate, []IneligibleWorker, error) {
	if err := checkContext(ctx); err != nil {
		return nil, nil, err
	}
	if err := query.Validate(); err != nil {
		return nil, nil, err
	}
	if len(reports) > maxObservedInPlan || len(readiness) > maxObservedInPlan {
		return nil, nil, fmt.Errorf("%w: reports/readiness exceed limit %d", errs.ErrResourceExhausted, maxObservedInPlan)
	}
	readinessByInstance := make(map[string]ReadinessSnapshot, len(readiness))
	for _, snapshot := range readiness {
		key := enrollmentKey(snapshot.ClusterID, snapshot.GroupID, snapshot.InstanceID)
		if _, dup := readinessByInstance[key]; dup {
			return nil, nil, fmt.Errorf("%w: duplicate readiness for instance %q", errs.ErrInvalidArgument, key)
		}
		readinessByInstance[key] = snapshot
	}
	seenReports := make(map[string]struct{}, len(reports))
	for _, report := range reports {
		key := enrollmentKey(report.ClusterID, report.GroupID, report.InstanceID)
		if _, dup := seenReports[key]; dup {
			return nil, nil, fmt.Errorf("%w: duplicate capability report for instance %q", errs.ErrInvalidArgument, key)
		}
		seenReports[key] = struct{}{}
	}
	sortedReports := append([]CapabilityReport(nil), reports...)
	sort.Slice(sortedReports, func(i, j int) bool {
		ki := enrollmentKey(sortedReports[i].ClusterID, sortedReports[i].GroupID, sortedReports[i].InstanceID)
		kj := enrollmentKey(sortedReports[j].ClusterID, sortedReports[j].GroupID, sortedReports[j].InstanceID)
		return ki < kj
	})

	candidates := make([]PlacementCandidate, 0)
	ineligible := make([]IneligibleWorker, 0)
	for _, report := range sortedReports {
		key := enrollmentKey(report.ClusterID, report.GroupID, report.InstanceID)
		snapshot, hasSnapshot := readinessByInstance[key]
		if !hasSnapshot {
			ineligible = append(ineligible, IneligibleWorker{
				ClusterID: report.ClusterID, GroupID: report.GroupID, InstanceID: report.InstanceID,
				ModelID: report.ModelID, Reasons: []string{ReasonMissingReadiness},
			})
			continue
		}
		verdict, err := r.ReconcileAndRecord(ctx, report, snapshot)
		if err != nil {
			return nil, nil, err
		}
		reasons := append([]string(nil), verdict.Reasons...)
		if !query.matches(report.normalized()) {
			if !containsString(reasons, ReasonQueryMismatch) {
				reasons = append(reasons, ReasonQueryMismatch)
			}
		}
		if len(reasons) > 0 {
			ineligible = append(ineligible, IneligibleWorker{
				ClusterID: report.ClusterID, GroupID: report.GroupID, InstanceID: report.InstanceID,
				ModelID: report.ModelID, Reasons: reasons, Quarantine: verdict.Quarantine,
			})
			continue
		}
		if r.policy != nil {
			allowed, err := r.policy.AllowsPlacement(ctx, verdict)
			if err != nil {
				return nil, nil, err
			}
			if !allowed {
				ineligible = append(ineligible, IneligibleWorker{
					ClusterID: report.ClusterID, GroupID: report.GroupID, InstanceID: report.InstanceID,
					ModelID: report.ModelID, Reasons: []string{ReasonPolicyDenied},
				})
				continue
			}
		}
		candidates = append(candidates, PlacementCandidate{
			ClusterID: report.ClusterID, GroupID: report.GroupID, InstanceID: report.InstanceID,
			Report: cloneCapability(report.normalized()), Verdict: verdict,
		})
	}
	return candidates, ineligible, nil
}
