package workflow

import (
	"fmt"
	"sort"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/extension"
)

// Register memvalidasi dan mendaftarkan tool. Duplikat nama+versi ditolak.
func (r *ToolRegistry) Register(tool Tool) error {
	if err := tool.Validate(); err != nil {
		return err
	}
	version, _ := extension.ParseVersion(tool.Version)
	tool.Version = version.String()
	tool.Idempotency = tool.Idempotency.normalized()
	if r == nil {
		return errs.ErrInvalidArgument
	}
	clone := tool.clone()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.tools == nil {
		r.tools = map[string][]*Tool{}
	}
	if r.sems == nil {
		r.sems = map[string]chan struct{}{}
	}
	if r.callLog == nil {
		r.callLog = map[string][]time.Time{}
	}
	if r.effects == nil {
		r.effects = NewEffectRegistry()
	}
	if r.results == nil {
		r.results = map[string]any{}
	}
	for _, existing := range r.tools[tool.Name] {
		if existing.Version == tool.Version {
			return fmt.Errorf("%w: tool %s already registered", errs.ErrInvalidArgument, toolKey(tool.Name, tool.Version))
		}
	}
	r.tools[tool.Name] = append(r.tools[tool.Name], &clone)
	sort.Slice(r.tools[tool.Name], func(i, j int) bool {
		vi, _ := extension.ParseVersion(r.tools[tool.Name][i].Version)
		vj, _ := extension.ParseVersion(r.tools[tool.Name][j].Version)
		return compareVersions(vi, vj) < 0
	})
	if clone.MaxConcurrent > 0 {
		r.sems[toolKey(clone.Name, clone.Version)] = make(chan struct{}, clone.MaxConcurrent)
	}
	return nil
}

// Lookup mengembalikan salinan tool. Version kosong memilih versi tertinggi.
func (r *ToolRegistry) Lookup(name, version string) (Tool, error) {
	if r == nil {
		return Tool{}, errs.ErrInvalidArgument
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	versions := r.tools[name]
	if len(versions) == 0 {
		return Tool{}, fmt.Errorf("%w: tool %q", ErrToolNotRegistered, name)
	}
	if version == "" {
		return versions[len(versions)-1].clone(), nil
	}
	parsed, err := extension.ParseVersion(version)
	if err != nil {
		return Tool{}, err
	}
	for _, tool := range versions {
		if tool.Version == parsed.String() {
			return tool.clone(), nil
		}
	}
	return Tool{}, fmt.Errorf("%w: tool %s", ErrToolNotRegistered, toolKey(name, parsed.String()))
}
