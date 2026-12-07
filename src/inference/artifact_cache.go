package inference

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

// ArtifactFingerprint membangun identitas deterministik untuk artefak runtime
// berdasarkan model, bentuk tensor, backend, dan penanda tambahan.
func ArtifactFingerprint(identity ModelIdentity, shapes [][]int64, backend compute.BackendKind, extras ...string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "model=%q|version=%q|revision=%q|backend=%d", identity.ModelID, identity.Version, identity.Revision, backend)
	for _, shape := range shapes {
		b.WriteString("|shape=")
		for i, dim := range shape {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(strconv.FormatInt(dim, 10))
		}
	}
	sorted := append([]string(nil), extras...)
	sort.Strings(sorted)
	for _, extra := range sorted {
		fmt.Fprintf(&b, "|extra=%q", extra)
	}
	sum := sha256.Sum256([]byte(b.String()))
	return "sha256:" + hex.EncodeToString(sum[:])
}

// ArtifactCacheStats adalah snapshot statistik cache artefak.
type ArtifactCacheStats struct {
	Entries int
	Hits    int64
	Misses  int64
	Puts    int64
	Evicted int64
}

// ArtifactCache adalah cache bounded untuk artefak terkompilasi/plan runtime.
// Cache tidak menyimpan tensor atau parameter model.
type ArtifactCache struct {
	mu      sync.Mutex
	max     int
	entries map[string]any
	order   []string
	hits    int64
	misses  int64
	puts    int64
	evicted int64
}

// NewArtifactCache membuat cache dengan batas jumlah entri.
func NewArtifactCache(maxEntries int) (*ArtifactCache, error) {
	if maxEntries < 1 {
		return nil, fmt.Errorf("%w: maxEntries must be positive", errs.ErrInvalidArgument)
	}
	return &ArtifactCache{max: maxEntries, entries: make(map[string]any, maxEntries)}, nil
}

// Get mengambil artefak; ok=false bila tidak ada.
func (c *ArtifactCache) Get(key string) (any, bool) {
	if c == nil {
		return nil, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	v, ok := c.entries[key]
	if ok {
		c.hits++
		return v, true
	}
	c.misses++
	return nil, false
}

// Put menyimpan artefak dan mengeviksi entri tertua bila melebihi batas.
func (c *ArtifactCache) Put(key string, value any) {
	if c == nil || c.max < 1 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.entries[key]; exists {
		c.entries[key] = value
		c.puts++
		return
	}
	if len(c.entries) >= c.max {
		oldest := c.order[0]
		c.order = c.order[1:]
		delete(c.entries, oldest)
		c.evicted++
	}
	c.entries[key] = value
	c.order = append(c.order, key)
	c.puts++
}

// Stats mengembalikan snapshot statistik.
func (c *ArtifactCache) Stats() ArtifactCacheStats {
	if c == nil {
		return ArtifactCacheStats{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return ArtifactCacheStats{Entries: len(c.entries), Hits: c.hits, Misses: c.misses, Puts: c.puts, Evicted: c.evicted}
}
