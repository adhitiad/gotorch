package inference

import "fmt"

// CompatibilityKey mengidentifikasi konfigurasi eksekusi yang boleh berbagi batch.
type CompatibilityKey struct {
	ModelRevision string
	Tokenizer     string
	Adapter       string
	DType         string
	Quantization  string
	MaxContext    int
	SamplingKey   string
	Tenant        string
	PolicyDomain  string
}

func (k CompatibilityKey) String() string {
	return fmt.Sprintf("rev=%s|tok=%s|adp=%s|dtype=%s|q=%s|ctx=%d|samp=%s|tenant=%s|policy=%s",
		k.ModelRevision, k.Tokenizer, k.Adapter, k.DType, k.Quantization, k.MaxContext, k.SamplingKey, k.Tenant, k.PolicyDomain)
}

// CompatibleForBatch melaporkan apakah dua request boleh berbagi batch/stateful resource.
func CompatibleForBatch(a, b CompatibilityKey) bool {
	return a == b
}
