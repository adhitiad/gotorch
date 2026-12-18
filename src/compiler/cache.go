// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements compile cache: caching compiled execution plans
// keyed by graph identity, shape, dtype, layout, backend capabilities, and
// compile options, with invalidation and memory limits.
//
// The cache does not retain tensor data or model parameters. Keys are
// structural metadata only.

package compiler

import (
	"fmt"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// CompileCacheKey identifies a compiled plan. Two graphs produce the same key
// only when their structure, input/output shapes, dtypes, layouts, backend
// capabilities, and compile options all match.
type CompileCacheKey struct {
	GraphID        GraphID
	IRVersion      int
	NodeCount      int
	ValueCount     int
	InputDTypes    []dtype.DType
	InputShapes    [][]int64
	OutputDTypes   []dtype.DType
	OutputShapes   [][]int64
	Layout         tensor.Layout
	BackendKinds   []compute.BackendKind
	BackendNames   []string
	CompileOptions []string
	MaxWorkers     int
	// Field semantik (diisi CacheKeyForGraph/PutForGraph). Bila Fingerprint
	// kosong, key memakai format warisan berbasis GraphID di atas.
	Fingerprint      string
	CompilerVersion  int
	PassFingerprint  string
	PrecisionPolicy  string
	ConstantDigest   string
	Devices          []string
	KernelIdentities []string
}

// CompileCacheKeyString renders the key as a deterministic string for map
// lookup. It contains no tensor data. Semantic keys (Fingerprint set) use
// the semantic format and deliberately omit GraphID so structurally equal
// graphs can share a remapped plan; legacy keys keep the GraphID format.
func (k CompileCacheKey) CompileCacheKeyString() string {
	var b strings.Builder
	if k.Fingerprint != "" {
		fmt.Fprintf(&b, "fp=%s|ir=%d|compiler=%d|passes=%s|precision=%s|const=%s|layout=%v|workers=%d",
			k.Fingerprint, k.IRVersion, k.CompilerVersion, k.PassFingerprint, k.PrecisionPolicy, k.ConstantDigest, k.Layout, k.MaxWorkers)
		for _, dev := range k.Devices {
			fmt.Fprintf(&b, "|dev=%s", dev)
		}
		for _, id := range k.KernelIdentities {
			fmt.Fprintf(&b, "|kernel=%s", id)
		}
		for _, bk := range k.BackendKinds {
			fmt.Fprintf(&b, "|bk=%v", bk)
		}
		for _, opt := range k.CompileOptions {
			fmt.Fprintf(&b, "|opt=%s", opt)
		}
		return b.String()
	}
	fmt.Fprintf(&b, "graph=%d|ir=%d|nodes=%d|values=%d|layout=%v|workers=%d",
		k.GraphID, k.IRVersion, k.NodeCount, k.ValueCount, k.Layout, k.MaxWorkers)
	for _, dt := range k.InputDTypes {
		fmt.Fprintf(&b, "|inDT=%v", dt)
	}
	for _, sh := range k.InputShapes {
		fmt.Fprintf(&b, "|inSH=%v", sh)
	}
	for _, dt := range k.OutputDTypes {
		fmt.Fprintf(&b, "|outDT=%v", dt)
	}
	for _, sh := range k.OutputShapes {
		fmt.Fprintf(&b, "|outSH=%v", sh)
	}
	for _, bk := range k.BackendKinds {
		fmt.Fprintf(&b, "|bk=%v", bk)
	}
	for _, name := range k.BackendNames {
		fmt.Fprintf(&b, "|name=%s", name)
	}
	for _, opt := range k.CompileOptions {
		fmt.Fprintf(&b, "|opt=%s", opt)
	}
	return b.String()
}

// CompileCacheStats adalah snapshot accounting cache yang dapat diamati.
// Hits/Misses menghitung lookup Get/GetForGraph; Evictions menghitung entri
// yang dibuang oleh eviksi deterministik (bukan invalidate eksplisit).
type CompileCacheStats struct {
	Entries      int
	CurrentBytes int64
	MaxBytes     int64
	MaxEntries   int
	Hits         int64
	Misses       int64
	Evictions    int64
	Puts         int64
}

// CompileCache caches compiled execution plans. The cache is safe for
// concurrent use. It does not retain tensor data or model parameters.
type CompileCache struct {
	mu           sync.RWMutex
	entries      map[string]*compileCacheEntry
	maxBytes     int64
	maxEntries   int
	currentBytes int64
	nextSeq      int64
	hits         atomic.Int64
	misses       atomic.Int64
	evictions    atomic.Int64
	puts         atomic.Int64
}

type compileCacheEntry struct {
	key       CompileCacheKey
	plan      *ExecutionPlan
	sizeBytes int64
	seq       int64
	// canonicalValues/nodeOrder memungkinkan remap plan semantik ke graph
	// lain dengan fingerprint sama. Nil pada entri yang disimpan via Put.
	canonicalValues []ValueID
	nodeOrder       []NodeID
}

// DefaultCompileCacheMaxBytes dan DefaultCompileCacheMaxEntries adalah batas
// default untuk cache yang dibuat tanpa batas eksplisit (0 atau negatif).
const (
	DefaultCompileCacheMaxBytes   int64 = 64 << 20
	DefaultCompileCacheMaxEntries       = 1024
)

// NewCompileCache creates a bounded cache with the given maximum byte size.
// A non-positive value uses the documented defaults
// (DefaultCompileCacheMaxBytes, DefaultCompileCacheMaxEntries) so a zero value
// never means accidental unbounded retention. Use NewUnboundedCompileCache for
// an explicit unbounded cache (tests/opt-in only).
//
// Migrasi: sebelumnya 0 berarti tanpa batas. Pemanggil yang memang membutuhkan
// tak terbatas harus memakai NewUnboundedCompileCache secara eksplisit.
func NewCompileCache(maxBytes int64) *CompileCache {
	if maxBytes <= 0 {
		return NewCompileCacheWithLimits(DefaultCompileCacheMaxBytes, DefaultCompileCacheMaxEntries)
	}
	return NewCompileCacheWithLimits(maxBytes, 0)
}

// NewUnboundedCompileCache adalah opt-in eksplisit untuk cache tanpa batas.
// Jalur produksi harus memakai NewCompileCache berbatas.
func NewUnboundedCompileCache() *CompileCache {
	return NewCompileCacheWithLimits(0, 0)
}

// NewCompileCacheWithLimits creates a cache bounded by both estimated bytes
// and entry count. Zero maxBytes means no byte limit; zero or negative
// maxEntries means no entry-count limit.
func NewCompileCacheWithLimits(maxBytes int64, maxEntries int) *CompileCache {
	if maxBytes < 0 {
		maxBytes = 0
	}
	if maxEntries < 0 {
		maxEntries = 0
	}
	return &CompileCache{
		entries:    make(map[string]*compileCacheEntry),
		maxBytes:   maxBytes,
		maxEntries: maxEntries,
	}
}

// Get returns the cached plan for the key, or nil if not found.
func (c *CompileCache) Get(key CompileCacheKey) *ExecutionPlan {
	if c == nil {
		return nil
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	e, ok := c.entries[key.CompileCacheKeyString()]
	if !ok {
		c.misses.Add(1)
		return nil
	}
	c.hits.Add(1)
	return e.plan
}

// estimatePlanBytes adalah estimasi ukuran plan yang deterministik untuk
// accounting cache (bukan ukuran heap Go yang sebenarnya).
func estimatePlanBytes(plan *ExecutionPlan) int64 {
	var size int64
	for _, s := range plan.Steps() {
		size += int64(len(s.Inputs)+len(s.Outputs)+len(s.Dependencies)+len(s.Dependents)+len(s.Metadata.Shape)+len(s.Metadata.Strides)) * 8
	}
	return size
}

// Put stores a plan in the cache, evicting oldest entries if needed to stay
// within the byte and/or entry-count limits. Returns false if the plan was
// not stored (e.g. its estimated size alone exceeds maxBytes).
func (c *CompileCache) Put(key CompileCacheKey, plan *ExecutionPlan) bool {
	return c.putEntry(key, plan, nil, nil)
}

func (c *CompileCache) putEntry(key CompileCacheKey, plan *ExecutionPlan, canonicalValues []ValueID, nodeOrder []NodeID) bool {
	if c == nil {
		return false
	}
	if plan == nil {
		return false
	}
	size := estimatePlanBytes(plan)
	if c.maxBytes > 0 && size > c.maxBytes {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	keyString := key.CompileCacheKeyString()
	if existing, ok := c.entries[keyString]; ok {
		c.currentBytes -= existing.sizeBytes
		delete(c.entries, keyString)
	}
	// Evict oldest (smallest sequence) entries deterministically until the
	// new entry fits both limits. Zero limits mean unlimited.
	for len(c.entries) > 0 && ((c.maxBytes > 0 && c.currentBytes+size > c.maxBytes) ||
		(c.maxEntries > 0 && len(c.entries) >= c.maxEntries)) {
		c.evictOldestLocked()
	}
	c.entries[keyString] = &compileCacheEntry{
		key:             key,
		plan:            plan,
		sizeBytes:       size,
		seq:             c.nextSeq,
		canonicalValues: append([]ValueID(nil), canonicalValues...),
		nodeOrder:       append([]NodeID(nil), nodeOrder...),
	}
	c.nextSeq++
	c.currentBytes += size
	c.puts.Add(1)
	return true
}

// Stats returns a snapshot of cache accounting and hit/miss/eviction counts.
func (c *CompileCache) Stats() CompileCacheStats {
	if c == nil {
		return CompileCacheStats{}
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return CompileCacheStats{
		Entries:      len(c.entries),
		CurrentBytes: c.currentBytes,
		MaxBytes:     c.maxBytes,
		MaxEntries:   c.maxEntries,
		Hits:         c.hits.Load(),
		Misses:       c.misses.Load(),
		Evictions:    c.evictions.Load(),
		Puts:         c.puts.Load(),
	}
}

// Invalidate removes the entry for the given key.
func (c *CompileCache) Invalidate(key CompileCacheKey) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	keyString := key.CompileCacheKeyString()
	if e, ok := c.entries[keyString]; ok {
		c.currentBytes -= e.sizeBytes
		delete(c.entries, keyString)
	}
}

// InvalidateGraph removes all cached entries for a graph ID.
func (c *CompileCache) InvalidateGraph(graphID GraphID) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, e := range c.entries {
		if e.key.GraphID == graphID {
			c.currentBytes -= e.sizeBytes
			delete(c.entries, k)
		}
	}
}

// Clear removes all cached entries.
func (c *CompileCache) Clear() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = make(map[string]*compileCacheEntry)
	c.currentBytes = 0
}

// Len returns the number of cached entries.
func (c *CompileCache) Len() int {
	if c == nil {
		return 0
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.entries)
}

// InvalidateFingerprint removes all entries stored for one semantic graph
// fingerprint, regardless of which graph instance produced them.
func (c *CompileCache) InvalidateFingerprint(fingerprint string) {
	if c == nil || fingerprint == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, e := range c.entries {
		if e.key.Fingerprint == fingerprint {
			c.currentBytes -= e.sizeBytes
			delete(c.entries, k)
		}
	}
}

// InvalidateBackend removes all entries whose key lists the given backend
// kind, for use when a backend or its library version changes.
func (c *CompileCache) InvalidateBackend(kind compute.BackendKind) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, e := range c.entries {
		for _, bk := range e.key.BackendKinds {
			if bk == kind {
				c.currentBytes -= e.sizeBytes
				delete(c.entries, k)
				break
			}
		}
	}
}

// evictOldestLocked removes the entry with the smallest insertion sequence
// (deterministic FIFO). Caller must hold the write lock.
func (c *CompileCache) evictOldestLocked() {
	var oldestKey string
	var oldestSeq int64
	first := true
	for key, e := range c.entries {
		if first || e.seq < oldestSeq {
			first = false
			oldestKey = key
			oldestSeq = e.seq
		}
	}
	if first {
		return
	}
	c.currentBytes -= c.entries[oldestKey].sizeBytes
	delete(c.entries, oldestKey)
	c.evictions.Add(1)
}
