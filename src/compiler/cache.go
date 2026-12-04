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
}

// CompileCacheKeyString renders the key as a deterministic string for map
// lookup. It contains no tensor data.
func (k CompileCacheKey) CompileCacheKeyString() string {
	var b strings.Builder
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

// CompileCache caches compiled execution plans. The cache is safe for
// concurrent use. It does not retain tensor data or model parameters.
type CompileCache struct {
	mu           sync.RWMutex
	entries      map[string]*compileCacheEntry
	maxBytes     int64
	currentBytes int64
}

type compileCacheEntry struct {
	key       CompileCacheKey
	plan      *ExecutionPlan
	sizeBytes int64
}

// NewCompileCache creates a cache with the given maximum byte size. Zero means
// no limit.
func NewCompileCache(maxBytes int64) *CompileCache {
	return &CompileCache{
		entries:  make(map[string]*compileCacheEntry),
		maxBytes: maxBytes,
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
		return nil
	}
	return e.plan
}

// Put stores a plan in the cache, evicting entries if needed to stay within
// maxBytes. Returns false if the plan was not stored (e.g. exceeds maxBytes).
func (c *CompileCache) Put(key CompileCacheKey, plan *ExecutionPlan) bool {
	if c == nil {
		return false
	}
	if plan == nil {
		return false
	}
	size := int64(0)
	for _, s := range plan.Steps() {
		size += int64(len(s.Inputs)+len(s.Outputs)) * 8 // rough estimate
	}
	if c.maxBytes > 0 && size > c.maxBytes {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	keyString := key.CompileCacheKeyString()
	if existing, ok := c.entries[keyString]; ok {
		c.currentBytes -= existing.sizeBytes
	}
	// Evict entries to make room. Zero maxBytes means no limit.
	for c.maxBytes > 0 && c.currentBytes+size > c.maxBytes && len(c.entries) > 0 {
		c.evictOne()
	}
	c.entries[keyString] = &compileCacheEntry{
		key:       key,
		plan:      plan,
		sizeBytes: size,
	}
	c.currentBytes += size
	return true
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

// evictOne removes the first entry (simple FIFO eviction). Caller must hold
// the write lock.
func (c *CompileCache) evictOne() {
	for key, e := range c.entries {
		delete(c.entries, key)
		c.currentBytes -= e.sizeBytes
		return
	}
}
