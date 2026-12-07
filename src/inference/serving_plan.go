package inference

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

// ServingPlanRequest mendeskripsikan model, bentuk tensor, operasi, format
// bobot, dan preferensi backend yang dipakai untuk menyusun rencana serving.
// Layer ini tidak mengeksekusi kernel; ia hanya memvalidasi policy dan memilih
// backend yang tersedia secara eksplisit.
type ServingPlanRequest struct {
	Identity     ModelIdentity
	Shapes       [][]int64
	Operations   []string
	WeightFormat string
	Policy       BackendPolicy
	Candidates   []compute.Backend
}

// ServingPlan adalah hasil resolusi yang dapat diaudit: backend terpilih,
// alasan fallback, kelas diagnostik, dan fingerprint artefak.
type ServingPlan struct {
	Identity     ModelIdentity
	Backend      compute.Backend
	Decision     BackendDecision
	WeightFormat string
	Operations   []string
	Fingerprint  string
}

func normalizeWeightFormat(format string) (string, error) {
	format = strings.ToLower(strings.TrimSpace(format))
	if format == "" {
		format = "f32"
	}
	if len(format) > 32 {
		return "", fmt.Errorf("%w: weight format is too long", errs.ErrInvalidArgument)
	}
	for _, r := range format {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '_', r == '.', r == '-':
		default:
			return "", fmt.Errorf("%w: weight format %q contains invalid character", errs.ErrInvalidArgument, format)
		}
	}
	return format, nil
}

func validatePlanShapes(shapes [][]int64) error {
	for i, shape := range shapes {
		for j, dim := range shape {
			if dim < 0 {
				return fmt.Errorf("%w: shape %d dim %d is negative", errs.ErrInvalidArgument, i, j)
			}
		}
	}
	return nil
}

// normalizeOperations membersihkan nama operasi, membuang duplikat
// case-insensitive, dan mengurutkannya agar fingerprint deterministik.
func normalizeOperations(ops []string) ([]string, error) {
	out := make([]string, 0, len(ops))
	seen := make(map[string]struct{}, len(ops))
	for _, op := range ops {
		op = strings.TrimSpace(op)
		if op == "" {
			return nil, fmt.Errorf("%w: empty operation name", errs.ErrInvalidArgument)
		}
		key := strings.ToLower(op)
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, op)
	}
	sort.Slice(out, func(i, j int) bool {
		return strings.ToLower(out[i]) < strings.ToLower(out[j])
	})
	return out, nil
}

// ResolveServingPlan memvalidasi operasi terhadap policy, memilih backend, dan
// membangun fingerprint model/shape/backend/format bobot. Tidak ada klaim
// akselerasi: backend yang dipilih hanyalah implementasi yang tersedia.
func ResolveServingPlan(req ServingPlanRequest) (ServingPlan, error) {
	if err := req.Identity.Validate(); err != nil {
		return ServingPlan{}, err
	}
	if err := validatePlanShapes(req.Shapes); err != nil {
		return ServingPlan{}, err
	}
	format, err := normalizeWeightFormat(req.WeightFormat)
	if err != nil {
		return ServingPlan{}, err
	}
	ops, err := normalizeOperations(req.Operations)
	if err != nil {
		return ServingPlan{}, err
	}
	for _, op := range ops {
		if err := req.Policy.CheckOperation(op); err != nil {
			return ServingPlan{}, err
		}
	}
	backend, decision, err := ResolveBackend(req.Policy, req.Candidates)
	if err != nil {
		return ServingPlan{}, err
	}
	extras := []string{
		"weight_format=" + format,
		"ops=" + strings.Join(ops, ","),
	}
	return ServingPlan{
		Identity:     req.Identity,
		Backend:      backend,
		Decision:     decision,
		WeightFormat: format,
		Operations:   ops,
		Fingerprint:  ArtifactFingerprint(req.Identity, req.Shapes, decision.Selected, extras...),
	}, nil
}

// ServingPlanCacheKey membangun kunci cache dari permintaan sebelum backend
// dipilih, sehingga cache tidak bergantung pada hasil resolusi.
func ServingPlanCacheKey(req ServingPlanRequest) (string, error) {
	if err := req.Identity.Validate(); err != nil {
		return "", err
	}
	if err := validatePlanShapes(req.Shapes); err != nil {
		return "", err
	}
	format, err := normalizeWeightFormat(req.WeightFormat)
	if err != nil {
		return "", err
	}
	ops, err := normalizeOperations(req.Operations)
	if err != nil {
		return "", err
	}
	unsupported := make([]string, len(req.Policy.UnsupportedOps))
	for i, op := range req.Policy.UnsupportedOps {
		unsupported[i] = strings.ToLower(strings.TrimSpace(op))
	}
	sort.Strings(unsupported)
	var candidates strings.Builder
	for _, c := range req.Candidates {
		if c == nil {
			candidates.WriteString("|nil")
			continue
		}
		fmt.Fprintf(&candidates, "|%d:%s", c.Kind(), c.Name())
	}
	preferred := req.Policy.Preferred
	if preferred == compute.BackendInvalid {
		preferred = compute.BackendReference
	}
	extras := []string{
		"weight_format=" + format,
		"ops=" + strings.Join(ops, ","),
		"preferred=" + strconv.Itoa(int(preferred)),
		"allow_fallback=" + strconv.FormatBool(req.Policy.AllowFallback),
		"unsupported=" + strings.Join(unsupported, ","),
		"candidates=" + candidates.String(),
	}
	return ArtifactFingerprint(req.Identity, req.Shapes, compute.BackendInvalid, extras...), nil
}

// ServingPlanCache menyimpan rencana serving yang sudah diresolusi. Cache tidak
// menyimpan tensor atau parameter model; handle backend tetap dimiliki pemanggil
// dan harus hidup selama rencana dipakai.
type ServingPlanCache struct {
	cache *ArtifactCache
}

// NewServingPlanCache membuat cache rencana serving dengan batas entri.
func NewServingPlanCache(maxEntries int) (*ServingPlanCache, error) {
	cache, err := NewArtifactCache(maxEntries)
	if err != nil {
		return nil, err
	}
	return &ServingPlanCache{cache: cache}, nil
}

// cloneServingPlan menyalin slice yang dapat dimutasi pemanggil agar cache
// tidak ikut berubah.
func cloneServingPlan(plan ServingPlan) ServingPlan {
	plan.Operations = append([]string(nil), plan.Operations...)
	return plan
}

// Resolve mengembalikan rencana dari cache atau menyusun lalu menyimpannya.
func (c *ServingPlanCache) Resolve(req ServingPlanRequest) (ServingPlan, error) {
	key, err := ServingPlanCacheKey(req)
	if err != nil {
		return ServingPlan{}, err
	}
	if c != nil && c.cache != nil {
		if v, ok := c.cache.Get(key); ok {
			if plan, ok := v.(ServingPlan); ok {
				return cloneServingPlan(plan), nil
			}
		}
	}
	plan, err := ResolveServingPlan(req)
	if err != nil {
		return ServingPlan{}, err
	}
	if c != nil && c.cache != nil {
		c.cache.Put(key, cloneServingPlan(plan))
	}
	return plan, nil
}

// Stats mengembalikan snapshot statistik cache.
func (c *ServingPlanCache) Stats() ArtifactCacheStats {
	if c == nil {
		return ArtifactCacheStats{}
	}
	return c.cache.Stats()
}
