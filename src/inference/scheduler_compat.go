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

// BatchGroup mengelompokkan request berdasarkan compatibility key.
type BatchGroup struct {
	Key      CompatibilityKey
	Requests []*scheduledRequest
}

func GroupCompatible(requests []*scheduledRequest, keyFn func(RequestMeta) CompatibilityKey) []BatchGroup {
	order := []CompatibilityKey{}
	index := map[string]int{}
	groups := []BatchGroup{}
	for _, req := range requests {
		if req == nil {
			continue
		}
		k := keyFn(req.meta)
		id := k.String()
		if i, ok := index[id]; ok {
			groups[i].Requests = append(groups[i].Requests, req)
			continue
		}
		index[id] = len(groups)
		order = append(order, k)
		groups = append(groups, BatchGroup{Key: k, Requests: []*scheduledRequest{req}})
	}
	_ = order
	return groups
}
