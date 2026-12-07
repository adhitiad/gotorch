package inference

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/errs"
)

// CompiledGraphCache menyimpan artefak compiler.CompiledGraph yang sudah
// diturunkan, diindeks oleh fingerprint model/shape/backend. Cache ini
// in-memory, bounded, dan hanya menyimpan metadata/plan kompilasi; tidak ada
// tensor, bobot, atau data runtime yang disalin. Artefak yang dikembalikan
// harus diperlakukan read-only oleh pemanggil.
type CompiledGraphCache struct {
	cache *ArtifactCache
}

// NewCompiledGraphCache membuat cache artefak kompilasi dengan batas entri.
func NewCompiledGraphCache(maxEntries int) (*CompiledGraphCache, error) {
	cache, err := NewArtifactCache(maxEntries)
	if err != nil {
		return nil, err
	}
	return &CompiledGraphCache{cache: cache}, nil
}

// Get mengembalikan artefak kompilasi untuk fingerprint. Bool false berarti miss.
func (c *CompiledGraphCache) Get(fingerprint string) (*compiler.CompiledGraph, bool) {
	if c == nil || c.cache == nil || fingerprint == "" {
		return nil, false
	}
	v, ok := c.cache.Get(fingerprint)
	if !ok {
		return nil, false
	}
	graph, ok := v.(*compiler.CompiledGraph)
	if !ok || graph == nil {
		return nil, false
	}
	copy := *graph
	return &copy, true
}

// Put menyimpan artefak kompilasi untuk fingerprint.
func (c *CompiledGraphCache) Put(fingerprint string, graph *compiler.CompiledGraph) error {
	if c == nil || c.cache == nil {
		return fmt.Errorf("%w: nil compiled graph cache", errs.ErrInvalidArgument)
	}
	if fingerprint == "" {
		return fmt.Errorf("%w: empty artifact fingerprint", errs.ErrInvalidArgument)
	}
	if graph == nil {
		return fmt.Errorf("%w: nil compiled graph", errs.ErrInvalidArgument)
	}
	copy := *graph
	c.cache.Put(fingerprint, &copy)
	return nil
}

// Stats mengembalikan snapshot statistik cache.
func (c *CompiledGraphCache) Stats() ArtifactCacheStats {
	if c == nil || c.cache == nil {
		return ArtifactCacheStats{}
	}
	return c.cache.Stats()
}
