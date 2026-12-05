package compiler

import (
	"fmt"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// PassGroup mengelompokkan pass untuk seleksi pipeline dan preset debug.
type PassGroup string

const (
	// PassGroupAnalysis adalah pass analisis murni (tidak mengubah struktur).
	PassGroupAnalysis PassGroup = "analysis"
	// PassGroupSimplification adalah pass penyederhanaan/eliminasi.
	PassGroupSimplification PassGroup = "simplification"
	// PassGroupLayout adalah pass penjadwalan layout.
	PassGroupLayout PassGroup = "layout"
	// PassGroupFusion adalah pass fusion.
	PassGroupFusion PassGroup = "fusion"
)

// Valid melaporkan apakah group terdaftar.
func (g PassGroup) Valid() bool {
	switch g {
	case PassGroupAnalysis, PassGroupSimplification, PassGroupLayout, PassGroupFusion:
		return true
	default:
		return false
	}
}

func (g PassGroup) String() string { return string(g) }

// AnalysisID menamai analisis graph yang dibutuhkan atau diinvalidasi pass.
type AnalysisID string

const (
	AnalysisOperatorSchema AnalysisID = "operator_schema"
	AnalysisShapeDtype     AnalysisID = "shape_dtype"
	AnalysisConstantValues AnalysisID = "constant_values"
	AnalysisLiveness       AnalysisID = "liveness"
	AnalysisLayoutOrder    AnalysisID = "layout_order"
	AnalysisFusionLegality AnalysisID = "fusion_legality"
)

// Preset pipeline untuk debugging dan pengujian diferensial.
const (
	PassPresetDefault      = "default"
	PassPresetAnalysisOnly = "analysis-only"
	PassPresetNoFusion     = "no-fusion"
	PassPresetReference    = "reference"
)

// PassMetadata mendeskripsikan kontrak satu pass. Metadata adalah data-safe:
// hanya berisi nama, versi, grup, dan deskripsi aturan, bukan data tensor.
type PassMetadata struct {
	Name                string
	Version             int
	Group               PassGroup
	Preconditions       []string
	Postconditions      []string
	Invariants          []string
	RequiredAnalyses    []AnalysisID
	InvalidatedAnalyses []AnalysisID
	// RunsBefore/RunsAfter adalah batasan urutan terhadap pass lain.
	RunsBefore []string
	RunsAfter  []string
}

// Validate memeriksa kelengkapan dan kewajaran metadata pass.
func (m PassMetadata) Validate() error {
	if !validPassToken(m.Name) {
		return fmt.Errorf("%w: pass name %q is invalid", errs.ErrInvalidArgument, m.Name)
	}
	if m.Version < 1 {
		return fmt.Errorf("%w: pass %s version %d must be >= 1", errs.ErrInvalidArgument, m.Name, m.Version)
	}
	if !m.Group.Valid() {
		return fmt.Errorf("%w: pass %s group %q is invalid", errs.ErrInvalidArgument, m.Name, string(m.Group))
	}
	if err := validateMetadataTexts("preconditions", m.Preconditions); err != nil {
		return fmt.Errorf("%w: pass %s: %v", errs.ErrInvalidArgument, m.Name, err)
	}
	if err := validateMetadataTexts("postconditions", m.Postconditions); err != nil {
		return fmt.Errorf("%w: pass %s: %v", errs.ErrInvalidArgument, m.Name, err)
	}
	if err := validateMetadataTexts("invariants", m.Invariants); err != nil {
		return fmt.Errorf("%w: pass %s: %v", errs.ErrInvalidArgument, m.Name, err)
	}
	if err := validateAnalysisList("required analyses", m.RequiredAnalyses); err != nil {
		return fmt.Errorf("%w: pass %s: %v", errs.ErrInvalidArgument, m.Name, err)
	}
	if err := validateAnalysisList("invalidated analyses", m.InvalidatedAnalyses); err != nil {
		return fmt.Errorf("%w: pass %s: %v", errs.ErrInvalidArgument, m.Name, err)
	}
	if err := validatePassNameList("runs-before", m.RunsBefore); err != nil {
		return fmt.Errorf("%w: pass %s: %v", errs.ErrInvalidArgument, m.Name, err)
	}
	if err := validatePassNameList("runs-after", m.RunsAfter); err != nil {
		return fmt.Errorf("%w: pass %s: %v", errs.ErrInvalidArgument, m.Name, err)
	}
	before := make(map[string]bool, len(m.RunsBefore))
	for _, name := range m.RunsBefore {
		if name == m.Name {
			return fmt.Errorf("%w: pass %s cannot run before itself", errs.ErrInvalidArgument, m.Name)
		}
		before[name] = true
	}
	for _, name := range m.RunsAfter {
		if name == m.Name {
			return fmt.Errorf("%w: pass %s cannot run after itself", errs.ErrInvalidArgument, m.Name)
		}
		if before[name] {
			return fmt.Errorf("%w: pass %s has contradictory order constraint for %s", errs.ErrInvalidArgument, m.Name, name)
		}
	}
	return nil
}

func validPassToken(s string) bool {
	if s == "" || len(s) > 64 {
		return false
	}
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r == '-' {
			continue
		}
		return false
	}
	return true
}

func validateMetadataTexts(field string, values []string) error {
	if len(values) == 0 {
		return fmt.Errorf("%s must not be empty", field)
	}
	seen := make(map[string]bool, len(values))
	for _, value := range values {
		if strings.TrimSpace(value) == "" || strings.TrimSpace(value) != value {
			return fmt.Errorf("%s entries must be non-empty without surrounding whitespace", field)
		}
		if seen[value] {
			return fmt.Errorf("%s contains duplicate entry %q", field, value)
		}
		seen[value] = true
	}
	return nil
}

func validateAnalysisList(field string, values []AnalysisID) error {
	seen := make(map[AnalysisID]bool, len(values))
	for _, value := range values {
		if !validPassToken(string(value)) {
			return fmt.Errorf("%s entry %q is invalid", field, string(value))
		}
		if seen[value] {
			return fmt.Errorf("%s contains duplicate entry %q", field, string(value))
		}
		seen[value] = true
	}
	return nil
}

func validatePassNameList(field string, values []string) error {
	seen := make(map[string]bool, len(values))
	for _, value := range values {
		if !validPassToken(value) {
			return fmt.Errorf("%s entry %q is invalid", field, value)
		}
		if seen[value] {
			return fmt.Errorf("%s contains duplicate entry %q", field, value)
		}
		seen[value] = true
	}
	return nil
}

func clonePassMetadata(meta PassMetadata) PassMetadata {
	out := meta
	out.Preconditions = append([]string(nil), meta.Preconditions...)
	out.Postconditions = append([]string(nil), meta.Postconditions...)
	out.Invariants = append([]string(nil), meta.Invariants...)
	out.RequiredAnalyses = append([]AnalysisID(nil), meta.RequiredAnalyses...)
	out.InvalidatedAnalyses = append([]AnalysisID(nil), meta.InvalidatedAnalyses...)
	out.RunsBefore = append([]string(nil), meta.RunsBefore...)
	out.RunsAfter = append([]string(nil), meta.RunsAfter...)
	return out
}

type registeredPass struct {
	meta PassMetadata
	pass Pass
}

// PassRegistry menyimpan pass terdaftar dengan metadata dan batasan urutan.
// Zero value siap dipakai; pendaftaran dan resolusi aman dipakai konkuren.
type PassRegistry struct {
	mu     sync.RWMutex
	order  []string
	byName map[string]registeredPass
}

// NewPassRegistry membuat registry pass kosong.
func NewPassRegistry() *PassRegistry {
	return &PassRegistry{byName: make(map[string]registeredPass)}
}

// Register menambahkan satu pass dengan metadata. Nama pass dan metadata
// harus sama; nama duplikat ditolak agar resolusi deterministik.
func (r *PassRegistry) Register(meta PassMetadata, pass Pass) error {
	if r == nil {
		return fmt.Errorf("%w: nil pass registry", errs.ErrInvalidArgument)
	}
	if pass == nil {
		return fmt.Errorf("%w: nil pass for %s", errs.ErrInvalidArgument, meta.Name)
	}
	if err := meta.Validate(); err != nil {
		return err
	}
	if pass.Name() != meta.Name {
		return fmt.Errorf("%w: pass name %q does not match metadata name %q", errs.ErrInvalidArgument, pass.Name(), meta.Name)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.byName == nil {
		r.byName = make(map[string]registeredPass)
	}
	if _, exists := r.byName[meta.Name]; exists {
		return fmt.Errorf("%w: duplicate pass %s", errs.ErrInvalidState, meta.Name)
	}
	r.byName[meta.Name] = registeredPass{meta: clonePassMetadata(meta), pass: pass}
	r.order = append(r.order, meta.Name)
	return nil
}

// Lookup mengembalikan salinan metadata pass terdaftar.
func (r *PassRegistry) Lookup(name string) (PassMetadata, bool) {
	if r == nil {
		return PassMetadata{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	entry, ok := r.byName[name]
	if !ok {
		return PassMetadata{}, false
	}
	return clonePassMetadata(entry.meta), true
}

// Names mengembalikan nama pass dalam urutan pendaftaran.
func (r *PassRegistry) Names() []string {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return append([]string(nil), r.order...)
}

// NamesByGroup mengembalikan nama pass dalam satu grup, dalam urutan pendaftaran.
func (r *PassRegistry) NamesByGroup(group PassGroup) []string {
	if r == nil || !group.Valid() {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []string
	for _, name := range r.order {
		if r.byName[name].meta.Group == group {
			out = append(out, name)
		}
	}
	return out
}

// ResolveNames menyusun nama pass terpilih secara topologis berdasarkan
// batasan urutan metadata. Tie-breaker memakai urutan pendaftaran sehingga
// hasil deterministik untuk input yang sama.
func (r *PassRegistry) ResolveNames(names []string) ([]string, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil pass registry", errs.ErrInvalidArgument)
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	selected := make(map[string]bool, len(names))
	for _, name := range names {
		if _, ok := r.byName[name]; !ok {
			return nil, fmt.Errorf("%w: unknown pass %q", errs.ErrInvalidArgument, name)
		}
		if selected[name] {
			return nil, fmt.Errorf("%w: duplicate pass %q in pipeline", errs.ErrInvalidArgument, name)
		}
		selected[name] = true
	}
	indegree := make(map[string]int, len(selected))
	adjacency := make(map[string][]string, len(selected))
	for name := range selected {
		indegree[name] = 0
	}
	addEdge := func(from, to string) {
		for _, existing := range adjacency[from] {
			if existing == to {
				return
			}
		}
		adjacency[from] = append(adjacency[from], to)
		indegree[to]++
	}
	for _, name := range r.order {
		if !selected[name] {
			continue
		}
		meta := r.byName[name].meta
		for _, target := range meta.RunsBefore {
			if _, registered := r.byName[target]; !registered {
				return nil, fmt.Errorf("%w: pass %s runs before unknown pass %q", errs.ErrInvalidArgument, name, target)
			}
			if selected[target] {
				addEdge(name, target)
			}
		}
		for _, target := range meta.RunsAfter {
			if _, registered := r.byName[target]; !registered {
				return nil, fmt.Errorf("%w: pass %s runs after unknown pass %q", errs.ErrInvalidArgument, name, target)
			}
			if selected[target] {
				addEdge(target, name)
			}
		}
	}
	ordered := make([]string, 0, len(selected))
	done := make(map[string]bool, len(selected))
	for len(ordered) < len(selected) {
		chosen := ""
		for _, name := range r.order {
			if selected[name] && !done[name] && indegree[name] == 0 {
				chosen = name
				break
			}
		}
		if chosen == "" {
			remaining := make([]string, 0)
			for _, name := range r.order {
				if selected[name] && !done[name] {
					remaining = append(remaining, name)
				}
			}
			return nil, fmt.Errorf("%w: pass ordering constraints contain a cycle involving %v", errs.ErrInvalidState, remaining)
		}
		done[chosen] = true
		ordered = append(ordered, chosen)
		for _, next := range adjacency[chosen] {
			indegree[next]--
		}
	}
	return ordered, nil
}

// Resolve mengembalikan pass dalam urutan hasil ResolveNames.
func (r *PassRegistry) Resolve(names []string) ([]Pass, error) {
	ordered, err := r.ResolveNames(names)
	if err != nil {
		return nil, err
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	passes := make([]Pass, 0, len(ordered))
	for _, name := range ordered {
		passes = append(passes, r.byName[name].pass)
	}
	return passes, nil
}

// ResolveMetadata mengembalikan metadata dalam urutan hasil ResolveNames.
func (r *PassRegistry) ResolveMetadata(names []string) ([]PassMetadata, error) {
	ordered, err := r.ResolveNames(names)
	if err != nil {
		return nil, err
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	metas := make([]PassMetadata, 0, len(ordered))
	for _, name := range ordered {
		metas = append(metas, clonePassMetadata(r.byName[name].meta))
	}
	return metas, nil
}
