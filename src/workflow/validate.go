package workflow

import (
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Validate memeriksa definisi workflow: identitas, node unik, kind tertutup,
// handler terisi, dependensi ada dan tidak rangkap, kompatibilitas tipe antar
// edge, gating When, Repeat terbatas, dan ketiadaan siklus. Urutan
// pemeriksaan deterministik (sesuai urutan node dalam definisi).
func (d *Definition) Validate() error {
	if d == nil {
		return fmt.Errorf("%w: nil workflow definition", errs.ErrInvalidArgument)
	}
	if !nonEmptyTrimmed(d.Name) {
		return fmt.Errorf("%w: workflow name is required", errs.ErrInvalidArgument)
	}
	if !nonEmptyTrimmed(d.Version) {
		return fmt.Errorf("%w: workflow version is required", errs.ErrInvalidArgument)
	}
	if len(d.Nodes) == 0 {
		return fmt.Errorf("%w: workflow %q must have at least one node", errs.ErrInvalidArgument, d.Name)
	}
	byID := make(map[string]*Node, len(d.Nodes))
	for i := range d.Nodes {
		node := &d.Nodes[i]
		if !nonEmptyTrimmed(node.ID) {
			return fmt.Errorf("%w: workflow node id is required", errs.ErrInvalidArgument)
		}
		if _, dup := byID[node.ID]; dup {
			return fmt.Errorf("%w: duplicate workflow node id %q", errs.ErrInvalidArgument, node.ID)
		}
		byID[node.ID] = node
		if err := node.Kind.Validate(); err != nil {
			return fmt.Errorf("node %q: %w", node.ID, err)
		}
		if !nonEmptyTrimmed(node.Version) {
			return fmt.Errorf("%w: node %q version is required", errs.ErrInvalidArgument, node.ID)
		}
		if node.Handler == nil {
			return fmt.Errorf("%w: node %q handler is required", errs.ErrInvalidArgument, node.ID)
		}
		if node.Repeat != nil && node.Repeat.Count < 1 {
			return fmt.Errorf("%w: node %q repeat count must be at least 1", errs.ErrInvalidArgument, node.ID)
		}
		if node.IdempotencyKey != "" && node.Kind != NodeTool {
			return fmt.Errorf("%w: node %q idempotency key requires tool kind", errs.ErrInvalidArgument, node.ID)
		}
		seenDeps := make(map[string]struct{}, len(node.DependsOn))
		for _, dep := range node.DependsOn {
			if !nonEmptyTrimmed(dep) {
				return fmt.Errorf("%w: node %q has empty dependency", errs.ErrInvalidArgument, node.ID)
			}
			if dep == node.ID {
				return fmt.Errorf("%w: node %q depends on itself", errs.ErrInvalidArgument, node.ID)
			}
			if _, dup := seenDeps[dep]; dup {
				return fmt.Errorf("%w: node %q has duplicate dependency %q", errs.ErrInvalidArgument, node.ID, dep)
			}
			seenDeps[dep] = struct{}{}
		}
		if node.When != "" {
			cond, ok := byID[node.When]
			_ = cond
			// Keberadaan dan keanggotaan dependensi diperiksa setelah
			// semua node terkumpul pada pemeriksaan kedua di bawah.
			_ = ok
			if node.WhenValue == nil {
				return fmt.Errorf("%w: node %q When requires WhenValue", errs.ErrInvalidArgument, node.ID)
			}
		}
	}
	// Pemeriksaan kedua: dependensi ada, kompatibilitas tipe, dan gating.
	for i := range d.Nodes {
		node := &d.Nodes[i]
		for _, dep := range node.DependsOn {
			producer, ok := byID[dep]
			if !ok {
				return fmt.Errorf("%w: node %q depends on unknown node %q", errs.ErrInvalidArgument, node.ID, dep)
			}
			if producer.OutputType != "" && node.InputType != "" && producer.OutputType != node.InputType {
				return fmt.Errorf("%w: node %q input type %q does not match dependency %q output type %q",
					errs.ErrInvalidArgument, node.ID, node.InputType, dep, producer.OutputType)
			}
		}
		if node.When != "" {
			cond, ok := byID[node.When]
			if !ok {
				return fmt.Errorf("%w: node %q When references unknown node %q", errs.ErrInvalidArgument, node.ID, node.When)
			}
			if cond.Kind != NodeCondition {
				return fmt.Errorf("%w: node %q When node %q is not a condition", errs.ErrInvalidArgument, node.ID, node.When)
			}
			found := false
			for _, dep := range node.DependsOn {
				if dep == node.When {
					found = true
					break
				}
			}
			if !found {
				return fmt.Errorf("%w: node %q When node %q must be listed in DependsOn", errs.ErrInvalidArgument, node.ID, node.When)
			}
			if cond.OutputType != "" && cond.OutputType != "bool" {
				return fmt.Errorf("%w: condition node %q output type %q must be bool", errs.ErrInvalidArgument, node.When, cond.OutputType)
			}
		}
	}
	if _, err := TopologicalOrder(d); err != nil {
		return err
	}
	return nil
}

// TopologicalOrder mengembalikan urutan eksekusi deterministik: pada setiap
// langkah, ID node terkecil (leksikografis) di antara node yang dependensinya
// sudah terpenuhi dipilih lebih dulu. Siklus dilaporkan sebagai error.
func TopologicalOrder(d *Definition) ([]string, error) {
	if d == nil {
		return nil, fmt.Errorf("%w: nil workflow definition", errs.ErrInvalidArgument)
	}
	byID := make(map[string]*Node, len(d.Nodes))
	for i := range d.Nodes {
		node := &d.Nodes[i]
		if _, dup := byID[node.ID]; dup {
			return nil, fmt.Errorf("%w: duplicate workflow node id %q", errs.ErrInvalidArgument, node.ID)
		}
		byID[node.ID] = node
	}
	indegree := make(map[string]int, len(d.Nodes))
	dependents := make(map[string][]string, len(d.Nodes))
	for i := range d.Nodes {
		node := &d.Nodes[i]
		indegree[node.ID] = len(node.DependsOn)
		for _, dep := range node.DependsOn {
			if _, ok := byID[dep]; !ok {
				return nil, fmt.Errorf("%w: node %q depends on unknown node %q", errs.ErrInvalidArgument, node.ID, dep)
			}
			dependents[dep] = append(dependents[dep], node.ID)
		}
	}
	ready := make([]string, 0, len(d.Nodes))
	for id, deg := range indegree {
		if deg == 0 {
			ready = append(ready, id)
		}
	}
	sort.Strings(ready)
	order := make([]string, 0, len(d.Nodes))
	for len(ready) > 0 {
		id := ready[0]
		ready = ready[1:]
		order = append(order, id)
		next := dependents[id]
		sort.Strings(next)
		for _, dependent := range next {
			indegree[dependent]--
			if indegree[dependent] == 0 {
				ready = append(ready, dependent)
			}
		}
		sort.Strings(ready)
	}
	if len(order) != len(d.Nodes) {
		remaining := make([]string, 0)
		for id, deg := range indegree {
			if deg > 0 {
				remaining = append(remaining, id)
			}
		}
		sort.Strings(remaining)
		return nil, fmt.Errorf("%w: workflow %q has a dependency cycle involving %s", errs.ErrInvalidArgument, d.Name, strings.Join(remaining, ", "))
	}
	return order, nil
}

// levels mengelompokkan node berdasarkan kedalaman dependensi terpanjang
// untuk eksekusi paralel. Urutan di dalam satu level mengikuti urutan
// topologis yang deterministik.
func (d *Definition) levels(order []string) [][]*Node {
	byID := make(map[string]*Node, len(d.Nodes))
	for i := range d.Nodes {
		byID[d.Nodes[i].ID] = &d.Nodes[i]
	}
	depth := make(map[string]int, len(d.Nodes))
	maxDepth := 0
	for _, id := range order {
		node := byID[id]
		dpth := 0
		for _, dep := range node.DependsOn {
			if candidate := depth[dep] + 1; candidate > dpth {
				dpth = candidate
			}
		}
		depth[id] = dpth
		if dpth > maxDepth {
			maxDepth = dpth
		}
	}
	levels := make([][]*Node, maxDepth+1)
	for _, id := range order {
		lvl := depth[id]
		levels[lvl] = append(levels[lvl], byID[id])
	}
	return levels
}
