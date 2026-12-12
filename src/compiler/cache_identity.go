package compiler

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// CompilerVersion adalah versi perilaku compiler yang memengaruhi isi plan
// (selain IRVersion dan versi pass). Bump setiap perubahan yang dapat
// menghasilkan plan berbeda untuk graph yang sama; cache lama tidak akan
// pernah cocok karena versi ini bagian dari identitas semantik.
const CompilerVersion = 1

// PrecisionPolicy menyatakan kebijakan presisi yang dipakai menyusun plan.
type PrecisionPolicy string

const (
	// PrecisionExact berarti tidak ada konversi presisi campuran: dtype
	// graph dipertahankan apa adanya di seluruh plan.
	PrecisionExact PrecisionPolicy = "exact"
)

// CompileCacheOptions mengontrol komponen identitas cache semantik.
type CompileCacheOptions struct {
	// PrecisionPolicy kosong berarti PrecisionExact.
	PrecisionPolicy PrecisionPolicy
	// CompileOptions adalah label opsi kompilasi bebas yang ikut menjadi
	// bagian identitas (diurutkan dan dideduplikasi oleh builder).
	CompileOptions []string
	// BackendPreference adalah urutan preferensi backend yang dipakai
	// menyusun BackendKinds identitas. Kosong berarti
	// DefaultBackendPreference di kedua sisi Put/Get.
	BackendPreference []compute.BackendKind
	// MaxWorkers adalah batas worker plan yang menjadi bagian identitas.
	// Nilai di bawah 1 dinormalisasi ke 1. Nilai yang sama wajib dipakai
	// pada PutForGraph dan GetForGraph (LowerGraphCached mengisinya dari
	// argumen maxWorkers).
	MaxWorkers int
	// IncludeConstants menyertakan digest nilai konstanta dalam identitas
	// (constant specialization). Default false: payload konstanta dan data
	// input dinamis tidak pernah menjadi bagian identitas.
	IncludeConstants bool
}

func passPipelineFingerprint() string {
	metas := RegisteredPasses()
	parts := make([]string, 0, len(metas))
	for _, meta := range metas {
		parts = append(parts, fmt.Sprintf("%s@%d", meta.Name, meta.Version))
	}
	sum := sha256.Sum256([]byte(strings.Join(parts, ";")))
	return hex.EncodeToString(sum[:])
}

func semanticDevices(g *Graph) []string {
	seen := make(map[string]bool)
	var devices []string
	for _, v := range g.Values() {
		if v == nil {
			continue
		}
		key := v.Device.String()
		if !seen[key] {
			seen[key] = true
			devices = append(devices, key)
		}
	}
	sort.Strings(devices)
	return devices
}

// kernelIdentityStrings meringkas identitas kernel yang memengaruhi isi
// plan. Komponen ini wajib dapat diturunkan identik dari kedua sisi
// PutForGraph dan GetForGraph, jadi ia hanya boleh bergantung pada registry
// (bila diberikan) atau pada preferensi backend opsi — tidak pernah pada
// instance plan (GetForGraph tidak memiliki plan).
func kernelIdentityStrings(registry *compute.Registry, kinds []compute.BackendKind) []string {
	if registry != nil {
		kernels := registry.Kernels()
		out := make([]string, 0, len(kernels))
		for _, k := range kernels {
			out = append(out, fmt.Sprintf("%s@%d:p%d:k%d", k.Name, k.Version, k.Precedence, int(k.Backend)))
		}
		return out
	}
	seen := make(map[string]bool)
	var out []string
	for _, kind := range kinds {
		label := backendCapabilityLabel(kind)
		if !seen[label] {
			seen[label] = true
			out = append(out, label)
		}
	}
	sort.Strings(out)
	return out
}

// constantDigest menghitung digest payload konstanta dalam urutan
// kanonik (indeks first-use), bukan raw ValueID, sehingga graf yang sama
// secara semantik menghasilkan digest yang sama.
func constantDigest(g *Graph) string {
	h := sha256.New()
	_, reverse := canonicalValueIDs(g)
	for index, id := range reverse {
		data, ok := g.constantValues[id]
		if !ok {
			continue
		}
		fmt.Fprintf(h, "%d:%d:", index, len(data))
		for _, f := range data {
			_ = binary.Write(h, binary.LittleEndian, math.Float64bits(f))
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func normalizeCacheWorkers(workers int) int {
	if workers < 1 {
		return 1
	}
	return workers
}

func uniqueSortedStrings(in []string) []string {
	seen := make(map[string]bool, len(in))
	out := make([]string, 0, len(in))
	for _, s := range in {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	sort.Strings(out)
	return out
}

func uniqueBackendKinds(in []compute.BackendKind) []compute.BackendKind {
	seen := make(map[compute.BackendKind]bool, len(in))
	out := make([]compute.BackendKind, 0, len(in))
	for _, k := range in {
		if k.Valid() && !seen[k] {
			seen[k] = true
			out = append(out, k)
		}
	}
	return out
}

func buildSemanticCacheKey(g *Graph, opts CompileCacheOptions, registry *compute.Registry, backendKinds []compute.BackendKind, maxWorkers int) (CompileCacheKey, error) {
	// Fingerprint dihitung dari clone yang sudah terinferensi: output node
	// sebelum inferensi masih dtype Invalid/shape nil, sedangkan setelah
	// LowerGraph output tersebut terisi. Tanpa normalisasi ini sisi Get
	// (graf belum di-lowering) tidak pernah cocok dengan sisi Put (graf
	// sudah terinferensi). Bila inferensi clone gagal, jatuh ke graf asli.
	keyGraph := g
	if clone, err := g.Clone(); err == nil {
		if err := AssignInferredOutputs(clone); err == nil {
			keyGraph = clone
		}
	}
	fingerprint, err := keyGraph.Fingerprint()
	if err != nil {
		return CompileCacheKey{}, err
	}
	precision := opts.PrecisionPolicy
	if precision == "" {
		precision = PrecisionExact
	}
	key := CompileCacheKey{
		GraphID:          g.GraphID(),
		IRVersion:        IRVersion,
		NodeCount:        g.Len(),
		ValueCount:       g.ValueLen(),
		Layout:           tensor.LayoutContiguous,
		BackendKinds:     uniqueBackendKinds(backendKinds),
		CompileOptions:   uniqueSortedStrings(opts.CompileOptions),
		MaxWorkers:       normalizeCacheWorkers(maxWorkers),
		Fingerprint:      fingerprint,
		CompilerVersion:  CompilerVersion,
		PassFingerprint:  passPipelineFingerprint(),
		PrecisionPolicy:  string(precision),
		Devices:          semanticDevices(g),
		KernelIdentities: kernelIdentityStrings(registry, backendKinds),
	}
	if opts.IncludeConstants {
		key.ConstantDigest = constantDigest(g)
	}
	return key, nil
}

// CacheKeyForGraph membangun identitas cache semantik untuk satu graph.
// Fingerprint graf tidak mencakup payload konstanta atau data input
// dinamis; sertakan konstanta hanya lewat opsi IncludeConstants.
//
// Identitas hanya diturunkan dari graf, opsi, dan registry — parameter plan
// diterima untuk kemudahan pemanggil tetapi sengaja tidak memengaruhi
// identitas, karena GetForGraph tidak memiliki plan dan kedua sisi harus
// menghasilkan key yang persis sama. Karena itu pemanggil wajib memakai
// CompileCacheOptions (BackendPreference dan MaxWorkers) yang sama pada
// PutForGraph dan GetForGraph. LowerGraphCached melakukan ini secara
// internal.
func CacheKeyForGraph(g *Graph, plan *ExecutionPlan, opts CompileCacheOptions, registry *compute.Registry) (CompileCacheKey, error) {
	if g == nil {
		return CompileCacheKey{}, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	_ = plan
	kinds := opts.BackendPreference
	if len(kinds) == 0 {
		kinds = DefaultBackendPreference()
	}
	return buildSemanticCacheKey(g, opts, registry, kinds, opts.MaxWorkers)
}

func buildSemanticKey(g *Graph, opts CompileCacheOptions, registry *compute.Registry, kinds []compute.BackendKind, workers int) (CompileCacheKey, error) {
	return buildSemanticCacheKey(g, opts, registry, kinds, workers)
}

// PutForGraph menyimpan plan di bawah identitas semantik graph asal,
// termasuk data kanonik yang dibutuhkan untuk remapping ke graph lain
// yang fingerprint-nya sama. stored=false bila tidak muat dalam batas cache.
func (c *CompileCache) PutForGraph(g *Graph, plan *ExecutionPlan, opts CompileCacheOptions, registry *compute.Registry) (CompileCacheKey, bool, error) {
	if c == nil {
		return CompileCacheKey{}, false, fmt.Errorf("%w: nil compile cache", errs.ErrInvalidArgument)
	}
	if g == nil || plan == nil {
		return CompileCacheKey{}, false, fmt.Errorf("%w: graph and plan are required", errs.ErrInvalidArgument)
	}
	if plan.GraphID() != g.GraphID() {
		return CompileCacheKey{}, false, fmt.Errorf("%w: plan graph %d does not match graph %d", errs.ErrInvalidArgument, plan.GraphID(), g.GraphID())
	}
	key, err := CacheKeyForGraph(g, plan, opts, registry)
	if err != nil {
		return CompileCacheKey{}, false, err
	}
	canonical, reverse := canonicalValueIDs(g)
	steps := plan.Steps()
	nodes := g.Nodes()
	// Remapping posisional hanya benar bila step plan berada dalam urutan
	// node graf yang sama (invarian plan hasil LowerGraph). Plan manual
	// dengan urutan lain ditolak di sini agar tidak pernah menyimpan entri
	// yang tidak dapat di-remap dengan benar pada GetForGraph.
	if len(steps) != len(nodes) {
		return CompileCacheKey{}, false, fmt.Errorf("%w: plan steps %d do not match graph nodes %d", errs.ErrInvalidArgument, len(steps), len(nodes))
	}
	nodeOrder := make([]NodeID, len(steps))
	for i, step := range steps {
		if step.ID != nodes[i].ID {
			return CompileCacheKey{}, false, fmt.Errorf("%w: plan step %d node %d does not match graph node %d at position %d", errs.ErrInvalidArgument, i, step.ID, nodes[i].ID, i)
		}
		for _, inID := range step.Inputs {
			if _, ok := canonical[inID]; !ok {
				return CompileCacheKey{}, false, fmt.Errorf("%w: plan step %d references non-canonical input value %d", errs.ErrInvalidArgument, step.ID, inID)
			}
		}
		for _, outID := range step.Outputs {
			if _, ok := canonical[outID]; !ok {
				return CompileCacheKey{}, false, fmt.Errorf("%w: plan step %d references non-canonical output value %d", errs.ErrInvalidArgument, step.ID, outID)
			}
		}
		nodeOrder[i] = step.ID
	}
	stored := c.putEntry(key, plan, reverse, nodeOrder)
	return key, stored, nil
}

// GetForGraph mencari plan berdasarkan identitas semantik graph dan
// mengembalikan salinan yang ter-remap ke ID graph ini. Plan hasil remap
// memiliki GraphID graph target dan binding value yang benar untuk graph
// target, meskipun graph asal dibangun dengan assignment ID berbeda.
func (c *CompileCache) GetForGraph(g *Graph, opts CompileCacheOptions, registry *compute.Registry) (*ExecutionPlan, bool, error) {
	if c == nil {
		return nil, false, fmt.Errorf("%w: nil compile cache", errs.ErrInvalidArgument)
	}
	if g == nil {
		return nil, false, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	kinds := opts.BackendPreference
	if len(kinds) == 0 {
		kinds = DefaultBackendPreference()
	}
	key, err := buildSemanticKey(g, opts, registry, kinds, opts.MaxWorkers)
	if err != nil {
		return nil, false, err
	}
	c.mu.RLock()
	entry, ok := c.entries[key.CompileCacheKeyString()]
	c.mu.RUnlock()
	if !ok || entry == nil || entry.canonicalValues == nil {
		c.misses.Add(1)
		return nil, false, nil
	}
	remapped, err := remapPlanToGraph(entry, g)
	if err != nil {
		c.misses.Add(1)
		return nil, false, err
	}
	c.hits.Add(1)
	return remapped, true, nil
}

// LowerGraphCached adalah jalur lowering sadar-cache: hit mengembalikan
// plan yang ter-remap ke graph ini tanpa menyusun ulang; miss menyusun via
// LowerGraph lalu menyimpan plan di bawah identitas semantik. Cache nil
// berarti perilaku LowerGraph biasa. Registry (boleh nil) hanya dipakai
// untuk komponen identitas kernel; eksekusi tetap lewat registry executor
// yang dipilih pemanggil di tempat lain.
func LowerGraphCached(g *Graph, selector *KernelSelector, maxWorkers int, cache *CompileCache, registry *compute.Registry, opts CompileCacheOptions) (*ExecutionPlan, error) {
	plan, _, err := lowerGraphCached(g, selector, maxWorkers, cache, registry, opts)
	return plan, err
}

// lowerGraphCached adalah inti LowerGraphCached yang juga melaporkan hit
// cache secara akurat (untuk atribusi profil sesi di bawah konkurensi).
// Pada hit, graf target diinferensi sebelum kembali agar postcondition-nya
// sama dengan LowerGraph: graf pemanggil selalu terinferensi penuh, yang
// juga disyaratkan penyusun memory plan berikutnya.
func lowerGraphCached(g *Graph, selector *KernelSelector, maxWorkers int, cache *CompileCache, registry *compute.Registry, opts CompileCacheOptions) (*ExecutionPlan, bool, error) {
	if g == nil {
		return nil, false, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if cache == nil {
		plan, err := LowerGraph(g, selector, maxWorkers)
		return plan, false, err
	}
	sel := selector
	if sel == nil {
		sel = NewKernelSelector(nil)
	}
	opts2 := opts
	// Selector adalah otoritas lowering: identitas cache SELALU
	// diturunkan darinya bila preferensinya terdefinisi. Backend-
	// Preference opsi yang konflik dulu hanya mengisi identitas
	// (bukan lowering), sehingga plan backend lain tersimpan/
	// disajikan di bawah kunci yang salah (regresi D5-5).
	if len(sel.preference) > 0 {
		opts2.BackendPreference = append([]compute.BackendKind(nil), sel.preference...)
	}
	if opts2.MaxWorkers == 0 {
		opts2.MaxWorkers = maxWorkers
	}
	if plan, found, err := cache.GetForGraph(g, opts2, registry); err != nil {
		return nil, false, err
	} else if found {
		if err := AssignInferredOutputs(g); err != nil {
			return nil, true, err
		}
		return plan, true, nil
	}
	plan, err := LowerGraph(g, sel, maxWorkers)
	if err != nil {
		return nil, false, err
	}
	if _, _, err := cache.PutForGraph(g, plan, opts2, registry); err != nil {
		return nil, false, err
	}
	return plan, false, nil
}
