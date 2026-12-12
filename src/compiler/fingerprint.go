package compiler

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Dump returns a deterministic, human-readable graph dump for debugging.
// Constant tensor payloads are never included: a constant is reported only as
// present, with its element count.
func (g *Graph) Dump() string {
	if g == nil {
		return "<nil graph>"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "graph %d %q ir=%d nodes=%d values=%d\n", g.graphID, g.name, g.irVersion, len(g.nodes), len(g.values))
	for _, v := range g.Values() {
		if v == nil {
			continue
		}
		kind, _ := g.ValueKind(v.ID)
		producer := NodeID(0)
		if v.From != nil {
			producer = v.From.ID
		}
		_, constant := g.constantValues[v.ID]
		fmt.Fprintf(&b, "value %d kind=%s dtype=%v shape=%v layout=%v device=%s alias=%t constant=%t producer=%d\n",
			v.ID, kind, v.DType, v.Shape, v.EffectiveLayout(), v.Device, v.AliasConstraint, constant, producer)
	}
	for _, n := range g.Nodes() {
		if n == nil {
			continue
		}
		fmt.Fprintf(&b, "node %d op=%s inputs=%v outputs=%v attrs=%s side_effect=%t\n",
			n.ID, n.Op, valueIDList(n.Inputs), valueIDList(n.Outputs), dumpAttrs(n.Attrs), nodeHasSideEffect(n))
	}
	return b.String()
}

// Fingerprint returns a deterministic structural fingerprint of the graph.
// Value and node IDs are canonicalized by first use, so two graphs with the
// same structure but different identity assignment produce the same digest.
// Constant tensor payloads are excluded; only their presence is hashed.
//
// The fingerprint covers the ordered graph, not an isomorphism-invariant
// canonical form: reordering independent nodes changes the digest.
func (g *Graph) Fingerprint() (string, error) {
	if g == nil {
		return "", fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.ValidateWithArity(); err != nil {
		return "", err
	}
	canonical, reverse := canonicalValueIDs(g)
	var b strings.Builder
	fmt.Fprintf(&b, "gotorch-compiler-ir:%d\n", g.irVersion)
	for i, n := range g.Nodes() {
		if n == nil {
			return "", fmt.Errorf("%w: nil node in order", errs.ErrInvalidGraph)
		}
		attrs, err := canonicalAttrs(n.Attrs)
		if err != nil {
			return "", fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}
		fmt.Fprintf(&b, "node %d op=%s inputs=%s outputs=%s attrs=%s\n",
			i, n.Op, canonicalIDs(n.Inputs, canonical), canonicalIDs(n.Outputs, canonical), attrs)
	}
	for index, id := range reverse {
		v := g.values[id]
		if v == nil {
			return "", fmt.Errorf("%w: canonical value %d references unknown value %d", errs.ErrInvalidGraph, index, id)
		}
		kind, err := g.ValueKind(id)
		if err != nil {
			return "", err
		}
		_, constant := g.constantValues[id]
		fmt.Fprintf(&b, "value %d dtype=%v shape=%v layout=%v device=%s alias=%t constant=%t kind=%s\n",
			index, v.DType, v.Shape, v.EffectiveLayout(), v.Device, v.AliasConstraint, constant, kind)
	}
	sum := sha256.Sum256([]byte(b.String()))
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// canonicalValueIDs assigns dense canonical indices to values by first use:
// node inputs first, then node outputs, in node order. Unused values receive no
// index and do not affect the fingerprint.
func canonicalValueIDs(g *Graph) (map[ValueID]int, []ValueID) {
	canonical := make(map[ValueID]int)
	var reverse []ValueID
	assign := func(id ValueID) {
		if _, ok := canonical[id]; ok {
			return
		}
		canonical[id] = len(reverse)
		reverse = append(reverse, id)
	}
	for _, n := range g.Nodes() {
		if n == nil {
			continue
		}
		for _, in := range n.Inputs {
			if in != nil {
				assign(in.ID)
			}
		}
		for _, out := range n.Outputs {
			if out != nil {
				assign(out.ID)
			}
		}
	}
	return canonical, reverse
}

func canonicalIDs(values []*Value, canonical map[ValueID]int) string {
	ids := make([]string, 0, len(values))
	for _, v := range values {
		if v == nil {
			ids = append(ids, "nil")
			continue
		}
		index, ok := canonical[v.ID]
		if !ok {
			ids = append(ids, "unassigned")
			continue
		}
		ids = append(ids, strconv.Itoa(index))
	}
	return "[" + strings.Join(ids, ",") + "]"
}

func canonicalAttrs(attrs map[string]any) (string, error) {
	if len(attrs) == 0 {
		return "{}", nil
	}
	keys := make([]string, 0, len(attrs))
	for key := range attrs {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, key := range keys {
		rendered, err := canonicalAttrValue(key, attrs[key])
		if err != nil {
			return "", err
		}
		parts = append(parts, strconv.Quote(key)+"="+rendered)
	}
	return "{" + strings.Join(parts, ";") + "}", nil
}

func canonicalAttrValue(name string, value any) (string, error) {
	if name == constantValueKey {
		data, ok := value.([]float64)
		if !ok {
			return "", fmt.Errorf("attribute %q must be []float64", name)
		}
		return fmt.Sprintf("const(len=%d)", len(data)), nil
	}
	switch v := value.(type) {
	case bool:
		return "bool:" + strconv.FormatBool(v), nil
	case string:
		return "string:" + strconv.Quote(v), nil
	case int:
		return "int:" + strconv.Itoa(v), nil
	case int8:
		return "int8:" + strconv.FormatInt(int64(v), 10), nil
	case int16:
		return "int16:" + strconv.FormatInt(int64(v), 10), nil
	case int32:
		return "int32:" + strconv.FormatInt(int64(v), 10), nil
	case int64:
		return "int64:" + strconv.FormatInt(v, 10), nil
	case uint:
		return "uint:" + strconv.FormatUint(uint64(v), 10), nil
	case uint32:
		return "uint32:" + strconv.FormatUint(uint64(v), 10), nil
	case uint64:
		return "uint64:" + strconv.FormatUint(v, 10), nil
	case float32:
		return "float32:" + strconv.FormatFloat(float64(v), 'g', -1, 32), nil
	case float64:
		return "float64:" + strconv.FormatFloat(v, 'g', -1, 64), nil
	case []OpType:
		ops := make([]string, len(v))
		for i, op := range v {
			ops[i] = string(op)
		}
		return "ops:[" + strings.Join(ops, ",") + "]", nil
	case []float64:
		parts := make([]string, len(v))
		for i, f := range v {
			parts[i] = strconv.FormatFloat(f, 'g', -1, 64)
		}
		return "floats:[" + strings.Join(parts, ",") + "]", nil
	case []string:
		parts := make([]string, len(v))
		for i, s := range v {
			parts[i] = strconv.Quote(s)
		}
		return "strings:[" + strings.Join(parts, ",") + "]", nil
	case []int:
		parts := make([]string, len(v))
		for i, n := range v {
			parts[i] = strconv.Itoa(n)
		}
		return "ints:[" + strings.Join(parts, ",") + "]", nil
	default:
		return "", fmt.Errorf("attribute %q has non-deterministic or unsupported type %T", name, value)
	}
}

func dumpAttrs(attrs map[string]any) string {
	if len(attrs) == 0 {
		return "{}"
	}
	keys := make([]string, 0, len(attrs))
	for key := range attrs {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, key := range keys {
		rendered, err := canonicalAttrValue(key, attrs[key])
		if err != nil {
			rendered = fmt.Sprintf("<%T>", attrs[key])
		}
		parts = append(parts, strconv.Quote(key)+"="+rendered)
	}
	return "{" + strings.Join(parts, ";") + "}"
}

func valueIDList(values []*Value) []ValueID {
	ids := make([]ValueID, 0, len(values))
	for _, v := range values {
		if v != nil {
			ids = append(ids, v.ID)
		}
	}
	return ids
}
