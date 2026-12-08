package extension

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// DependencyResolution adalah hasil validasi graph dependensi lokal.
type DependencyResolution struct {
	Order []string `json:"order"`
}

// ResolveDependencies memvalidasi dependensi antar extension descriptor.
// Resolver ini lokal dan deterministik: tidak ada download/network.
func ResolveDependencies(descriptors []Descriptor) (DependencyResolution, error) {
	byName := map[string]Descriptor{}
	for _, d := range descriptors {
		d = d.Clone()
		if err := d.Validate(); err != nil {
			return DependencyResolution{}, err
		}
		if _, exists := byName[d.Name]; exists {
			return DependencyResolution{}, fmt.Errorf("%w: duplicate extension descriptor %q", errs.ErrInvalidArgument, d.Name)
		}
		byName[d.Name] = d
	}
	// validate dependency references
	edges := map[string][]string{}
	indeg := map[string]int{}
	for name := range byName {
		edges[name] = nil
		indeg[name] = 0
	}
	for _, d := range byName {
		seen := map[string]struct{}{}
		for _, dep := range d.Dependencies {
			if dep.Name == d.Name {
				return DependencyResolution{}, fmt.Errorf("%w: extension %q depends on itself", errs.ErrInvalidArgument, d.Name)
			}
			target, ok := byName[dep.Name]
			if !ok {
				return DependencyResolution{}, fmt.Errorf("%w: extension %q requires missing dependency %q", errs.ErrInvalidArgument, d.Name, dep.Name)
			}
			if target.Version != dep.Version {
				return DependencyResolution{}, fmt.Errorf("%w: extension %q requires %s@%s but found %s", errs.ErrInvalidArgument, d.Name, dep.Name, dep.Version, target.Version)
			}
			if dep.License != "" && target.License != "" && dep.License != target.License {
				return DependencyResolution{}, fmt.Errorf("%w: extension %q dependency %q license mismatch (%s vs %s)", errs.ErrInvalidArgument, d.Name, dep.Name, dep.License, target.License)
			}
			if _, ok := seen[dep.Name]; ok {
				continue
			}
			seen[dep.Name] = struct{}{}
			edges[dep.Name] = append(edges[dep.Name], d.Name)
			indeg[d.Name]++
		}
	}
	// Kahn topo sort with deterministic lexical choice.
	ready := make([]string, 0, len(byName))
	for name, n := range indeg {
		if n == 0 {
			ready = append(ready, name)
		}
	}
	sort.Strings(ready)
	order := make([]string, 0, len(byName))
	for len(ready) > 0 {
		name := ready[0]
		ready = ready[1:]
		order = append(order, name)
		deps := append([]string(nil), edges[name]...)
		sort.Strings(deps)
		for _, next := range deps {
			indeg[next]--
			if indeg[next] == 0 {
				ready = append(ready, next)
				sort.Strings(ready)
			}
		}
	}
	if len(order) != len(byName) {
		return DependencyResolution{}, fmt.Errorf("%w: extension dependency cycle detected", errs.ErrInvalidArgument)
	}
	return DependencyResolution{Order: order}, nil
}
