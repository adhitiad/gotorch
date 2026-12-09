package fleet

import (
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// CapabilityReport adalah advertisement kapabilitas yang dilaporkan
// worker untuk satu model: apa yang sebenarnya dapat dijalankannya
// sekarang (runtime, arsitektur, tokenizer, kuantisasi, dtype,
// operator, fitur, batas konteks/memori/konkurensi, platform).
//
// Report adalah klaim worker dan diperlakukan sebagai input tak
// tepercaya sampai direkonsiliasi terhadap manifest registry immutable
// oleh CapabilityReconciler. Report yang tidak valid, basi, atau tidak
// kompatibel tidak pernah menjadi kandidat placement.
//
// Catatan jujur terhadap gateway descriptor yang ada: descriptor
// gateway saat ini tidak membawa DTypes/RuntimeVersion/Features.
// Adapter wiring wajib mengisinya dari introspeksi runtime worker
// (registry.RuntimeCapabilities adalah bentuk sumbernya); tanpa itu
// report gagal validasi secara fail-closed, bukan lolos permisif.
type CapabilityReport struct {
	SchemaVersion  int       `json:"schema_version"`
	ClusterID      string    `json:"cluster_id"`
	GroupID        string    `json:"group_id"`
	InstanceID     string    `json:"instance_id"`
	ModelID        string    `json:"model_id"`
	ModelRevision  string    `json:"model_revision"`
	RuntimeVersion string    `json:"runtime_version"`
	Architecture   string    `json:"architecture"`
	Tokenizer      string    `json:"tokenizer"`
	Quantization   string    `json:"quantization,omitempty"`
	DTypes         []string  `json:"dtypes"`
	Operators      []string  `json:"operators,omitempty"`
	Features       []string  `json:"features,omitempty"`
	ContextLimit   int       `json:"context_limit"`
	Platform       string    `json:"platform"`
	MemoryBytes    int64     `json:"memory_bytes"`
	MaxConcurrent  int       `json:"max_concurrent"`
	ReportedAt     time.Time `json:"reported_at"`
}

func validCapabilityToken(s string, maxLen int) bool {
	if s == "" || len(s) > maxLen {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
			c == '.' || c == '_' || c == '-' || c == '+'
		if !ok {
			return false
		}
	}
	return true
}

func validPlatformString(s string) bool {
	parts := strings.Split(s, "/")
	if len(parts) != 2 {
		return false
	}
	return validID(parts[0]) && validID(parts[1])
}

func validateTokenList(list []string, maxLen, maxCount int, field string) error {
	if len(list) > maxCount {
		return fmt.Errorf("%w: %s count %d exceeds limit %d", errs.ErrInvalidArgument, field, len(list), maxCount)
	}
	seen := make(map[string]struct{}, len(list))
	for _, item := range list {
		if !validCapabilityToken(item, maxLen) {
			return fmt.Errorf("%w: invalid %s %q", errs.ErrInvalidArgument, field, item)
		}
		if _, dup := seen[item]; dup {
			return fmt.Errorf("%w: duplicate %s %q", errs.ErrInvalidArgument, field, item)
		}
		seen[item] = struct{}{}
	}
	return nil
}

// Validate memeriksa invarian capability report. DTypes wajib tidak
// kosong: tanpa daftar dtype eksplisit, pemeriksaan kompatibilitas
// registry akan lolos secara permisif, dan fleet menolak lubang itu.
func (r CapabilityReport) Validate() error {
	if r.SchemaVersion != SchemaVersion {
		return fmt.Errorf("%w: unsupported capability schema version %d", errs.ErrUnsupportedSerializationVersion, r.SchemaVersion)
	}
	if !validID(r.ClusterID) {
		return fmt.Errorf("%w: invalid cluster id %q", errs.ErrInvalidArgument, r.ClusterID)
	}
	if !validID(r.GroupID) {
		return fmt.Errorf("%w: invalid group id %q", errs.ErrInvalidArgument, r.GroupID)
	}
	if !validID(r.InstanceID) {
		return fmt.Errorf("%w: invalid instance id %q", errs.ErrInvalidArgument, r.InstanceID)
	}
	if !validID(r.ModelID) {
		return fmt.Errorf("%w: invalid model id %q", errs.ErrInvalidArgument, r.ModelID)
	}
	if !validRevisionToken(r.ModelRevision) {
		return fmt.Errorf("%w: invalid model revision %q", errs.ErrInvalidArgument, r.ModelRevision)
	}
	if !validDottedVersion(r.RuntimeVersion) {
		return fmt.Errorf("%w: invalid runtime version %q (expected dotted numeric version)", errs.ErrInvalidArgument, r.RuntimeVersion)
	}
	if !validCapabilityToken(r.Architecture, 64) {
		return fmt.Errorf("%w: invalid architecture %q", errs.ErrInvalidArgument, r.Architecture)
	}
	if !validCapabilityToken(r.Tokenizer, 128) {
		return fmt.Errorf("%w: invalid tokenizer %q", errs.ErrInvalidArgument, r.Tokenizer)
	}
	if r.Quantization != "" && !validCapabilityToken(r.Quantization, 64) {
		return fmt.Errorf("%w: invalid quantization %q", errs.ErrInvalidArgument, r.Quantization)
	}
	if len(r.DTypes) == 0 {
		return fmt.Errorf("%w: dtypes must not be empty", errs.ErrInvalidArgument)
	}
	if err := validateTokenList(r.DTypes, 32, maxCapabilityDTypes, "dtype"); err != nil {
		return err
	}
	if err := validateTokenList(r.Operators, 128, maxCapabilityOperators, "operator"); err != nil {
		return err
	}
	if err := validateTokenList(r.Features, 64, maxCapabilityFeatures, "feature"); err != nil {
		return err
	}
	if r.ContextLimit < 1 {
		return fmt.Errorf("%w: context limit must be positive", errs.ErrInvalidArgument)
	}
	if !validPlatformString(r.Platform) {
		return fmt.Errorf("%w: platform %q must have form os/arch", errs.ErrInvalidArgument, r.Platform)
	}
	if r.MemoryBytes < 1 {
		return fmt.Errorf("%w: memory bytes must be positive", errs.ErrInvalidArgument)
	}
	if r.MaxConcurrent < 1 {
		return fmt.Errorf("%w: max concurrent must be positive", errs.ErrInvalidArgument)
	}
	if r.ReportedAt.IsZero() {
		return fmt.Errorf("%w: reported_at must be set", errs.ErrInvalidArgument)
	}
	return nil
}

func (r CapabilityReport) normalized() CapabilityReport {
	out := r
	out.DTypes = sortedCopy(r.DTypes)
	out.Operators = sortedCopy(r.Operators)
	out.Features = sortedCopy(r.Features)
	return out
}

func sortedCopy(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	out := append([]string(nil), in...)
	sort.Strings(out)
	return out
}

func cloneCapability(r CapabilityReport) CapabilityReport {
	out := r
	out.DTypes = append([]string(nil), r.DTypes...)
	out.Operators = append([]string(nil), r.Operators...)
	out.Features = append([]string(nil), r.Features...)
	return out
}

func containsString(list []string, want string) bool {
	for _, item := range list {
		if item == want {
			return true
		}
	}
	return false
}
