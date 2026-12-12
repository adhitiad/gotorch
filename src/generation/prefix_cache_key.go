package generation

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// PrefixCacheKey adalah identitas semantik untuk reuse prefix/KV cache.
// Reuse hanya boleh dilakukan bila kunci terbukti sama persis.
type PrefixCacheKey struct {
	ModelRevision   string
	Tokenizer       string
	Adapter         string
	DType           string
	Quantization    string
	PositionConfig  string
	AttentionConfig string
	Tenant          string
	PolicyDomain    string
}

func (k PrefixCacheKey) normalized() PrefixCacheKey {
	k.ModelRevision = strings.TrimSpace(k.ModelRevision)
	k.Tokenizer = strings.TrimSpace(k.Tokenizer)
	k.Adapter = strings.TrimSpace(k.Adapter)
	k.DType = strings.TrimSpace(k.DType)
	k.Quantization = strings.TrimSpace(k.Quantization)
	k.PositionConfig = strings.TrimSpace(k.PositionConfig)
	k.AttentionConfig = strings.TrimSpace(k.AttentionConfig)
	k.Tenant = strings.TrimSpace(k.Tenant)
	k.PolicyDomain = strings.TrimSpace(k.PolicyDomain)
	return k
}

// Proven melaporkan apakah identitas semantik cukup terbukti untuk reuse.
// Model revision, tokenizer, dan konfigurasi posisi/attention wajib karena
// memengaruhi makna token dan layout KV state. Tenant juga wajib (T22.4):
// kunci tanpa tenant adalah bucket bersama lintas tenant dan tidak
// pernah boleh dipakai untuk reuse.
func (k PrefixCacheKey) Proven() bool {
	k = k.normalized()
	return k.ModelRevision != "" && k.Tokenizer != "" && k.PositionConfig != "" && k.AttentionConfig != "" && k.Tenant != ""
}

// IsZero melaporkan kunci belum ditetapkan sama sekali (mode lokal
// legacy tanpa semantic key).
func (k PrefixCacheKey) IsZero() bool {
	return k.normalized() == PrefixCacheKey{}
}

func (k PrefixCacheKey) String() string {
	k = k.normalized()
	// Setiap nilai di-quote Go-syntax (strconv.Quote): encoding
	// lama field=value digabung "|" tidak injektif — nilai yang
	// mengandung "|" dan "=" dapat bertabrakan antar field dan
	// berbagi KV cache antar identitas terbukti berbeda (D3-2).
	parts := []string{
		"model=" + strconv.Quote(k.ModelRevision),
		"tokenizer=" + strconv.Quote(k.Tokenizer),
		"adapter=" + strconv.Quote(k.Adapter),
		"dtype=" + strconv.Quote(k.DType),
		"quant=" + strconv.Quote(k.Quantization),
		"pos=" + strconv.Quote(k.PositionConfig),
		"attn=" + strconv.Quote(k.AttentionConfig),
		"tenant=" + strconv.Quote(k.Tenant),
		"policy=" + strconv.Quote(k.PolicyDomain),
	}
	return strings.Join(parts, "|")
}

func validatePrefixCacheKey(k PrefixCacheKey) error {
	if !k.Proven() {
		return fmt.Errorf("%w: prefix cache key is not proven (model revision, tokenizer, position, attention, tenant required)", errs.ErrInvalidArgument)
	}
	return nil
}
