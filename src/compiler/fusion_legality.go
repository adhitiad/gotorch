package compiler

import (
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// FusionCheck adalah hasil satu pemeriksaan legalitas fusion. Reason hanya
// diisi untuk pemeriksaan yang gagal dan tidak pernah memuat data tensor.
type FusionCheck struct {
	Name   string
	Passed bool
	Reason string
}

// FusionLegalityReport merangkum semua pemeriksaan legalitas satu pasangan
// node. Legal hanya true jika setiap pemeriksaan lulus.
type FusionLegalityReport struct {
	Legal     bool
	PatternID string
	Checks    []FusionCheck
}

// FailedReasons mengembalikan alasan semua pemeriksaan yang gagal.
func (r FusionLegalityReport) FailedReasons() []string {
	reasons := make([]string, 0)
	for _, check := range r.Checks {
		if !check.Passed && check.Reason != "" {
			reasons = append(reasons, check.Name+": "+check.Reason)
		}
	}
	return reasons
}

// CheckFusionLegality mengevaluasi legalitas fusion satu pasangan node
// terhadap registry bawaan.
func CheckFusionLegality(g *Graph, n1, n2 *Node) FusionLegalityReport {
	return checkFusionLegality(g, n1, n2, defaultFusionPatternRegistry())
}

// CheckFusionLegalityWithRegistry mengevaluasi legalitas terhadap registry
// pola yang diberikan. Registry nil berarti registry bawaan.
func CheckFusionLegalityWithRegistry(g *Graph, n1, n2 *Node, reg *FusionPatternRegistry) FusionLegalityReport {
	if reg == nil {
		reg = defaultFusionPatternRegistry()
	}
	return checkFusionLegality(g, n1, n2, reg)
}

// fusionLayoutOf mengembalikan layout efektif value: layout nol berarti
// contiguous sesuai kontrak IR, layout valid lain ditolak pemeriksaan.
func fusionLayoutOf(v *Value) tensor.Layout {
	if v == nil {
		return tensor.LayoutContiguous
	}
	return v.EffectiveLayout()
}

// fusionBatchBroadcastable melaporkan apakah dua deretan dimensi batch
// broadcast-compatible menurut aturan right-aligned (sama atau salah satu 1).
func fusionBatchBroadcastable(a, b []int64) bool {
	n := len(a)
	if len(b) > n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		da, db := int64(1), int64(1)
		if i >= n-len(a) {
			da = a[i-(n-len(a))]
		}
		if i >= n-len(b) {
			db = b[i-(n-len(b))]
		}
		if da != db && da != 1 && db != 1 {
			return false
		}
	}
	return true
}

// fusionMatMulOutputShape menghitung shape output matmul batched dari
// shape kedua input yang diketahui (minimal rank-2).
func fusionMatMulOutputShape(a, b []int64) []int64 {
	batchA := a[:len(a)-2]
	batchB := b[:len(b)-2]
	n := len(batchA)
	if len(batchB) > n {
		n = len(batchB)
	}
	out := make([]int64, 0, n+2)
	for i := 0; i < n; i++ {
		da, db := int64(1), int64(1)
		if i >= n-len(batchA) {
			da = batchA[i-(n-len(batchA))]
		}
		if i >= n-len(batchB) {
			db = batchB[i-(n-len(batchB))]
		}
		if da > db {
			out = append(out, da)
		} else {
			out = append(out, db)
		}
	}
	return append(out, a[len(a)-2], b[len(b)-1])
}

func fusionEqualShape(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func fusionExternalInputs(n1, n2 *Node, internalID ValueID) []*Value {
	out := make([]*Value, 0, len(n1.Inputs)+len(n2.Inputs))
	out = append(out, n1.Inputs...)
	for _, in := range n2.Inputs {
		if in != nil && in.ID == internalID {
			continue
		}
		out = append(out, in)
	}
	return out
}

func firstKnownDType(values []*Value) dtype.DType {
	for _, v := range values {
		if v != nil && v.DType != dtype.Invalid {
			return v.DType
		}
	}
	return dtype.Invalid
}

func checkFusionLegality(g *Graph, n1, n2 *Node, reg *FusionPatternRegistry) FusionLegalityReport {
	report := FusionLegalityReport{Legal: true}
	add := func(name string, passed bool, reason string) {
		report.Checks = append(report.Checks, FusionCheck{Name: name, Passed: passed, Reason: reason})
		if !passed {
			report.Legal = false
		}
	}
	if g == nil || n1 == nil || n2 == nil || g.nodes[n1.ID] != n1 || g.nodes[n2.ID] != n2 ||
		len(n1.Outputs) != 1 || n1.Outputs[0] == nil || len(n2.Inputs) == 0 || len(n2.Outputs) != 1 || n2.Outputs[0] == nil {
		add("structure", false, "nodes must belong to the graph with one output and non-empty inputs")
		return report
	}
	add("structure", true, "")
	pattern, patternFound := reg.LookupByPair(n1.Op, n2.Op)
	if patternFound {
		report.PatternID = pattern.ID
	}
	add("pattern", patternFound, fmt.Sprintf("no fusion pattern for %s + %s", n1.Op, n2.Op))

	internal := n1.Outputs[0]
	external := fusionExternalInputs(n1, n2, internal.ID)

	// Fan-out: nilai internal hanya boleh dikonsumsi oleh n2, tepat sekali.
	consumerCount := 0
	otherConsumer := false
	for _, consumer := range g.Nodes() {
		if consumer == nil {
			continue
		}
		for _, in := range consumer.Inputs {
			if in != nil && in.ID == internal.ID {
				consumerCount++
				if consumer.ID != n2.ID {
					otherConsumer = true
				}
			}
		}
	}
	add("fan_out", consumerCount == 1 && !otherConsumer, "internal value must have exactly one consumer (the second node)")

	add("side_effects", !nodeHasSideEffect(n1) && !nodeHasSideEffect(n2), "side-effect nodes must not be fused")
	add("mutation", !g.mutableValues[internal.ID], "mutable-state internal value must not be eliminated by fusion")
	add("aliasing", !internal.AliasConstraint, "alias-constrained internal value must not be eliminated by fusion")

	// Dtype: input eksternal dan nilai internal yang dtype-nya diketahui
	// harus konsisten; ketidakcocokan pada input pembawa internal ditolak.
	dtypePassed, dtypeReason := true, ""
	for _, in := range n2.Inputs {
		if in != nil && in.ID == internal.ID && in.DType != dtype.Invalid && internal.DType != dtype.Invalid && in.DType != internal.DType {
			dtypePassed, dtypeReason = false, "carried input dtype differs from producer output dtype"
		}
	}
	knownDTypes := make(map[dtype.DType]bool)
	for _, v := range append(append([]*Value(nil), external...), internal) {
		if v != nil && v.DType != dtype.Invalid {
			knownDTypes[v.DType] = true
		}
	}
	if len(knownDTypes) > 1 {
		dtypePassed, dtypeReason = false, "known input dtypes differ"
	}
	add("dtype", dtypePassed, dtypeReason)

	// Shape: hanya dapat dibatalkan oleh metadata yang diketahui.
	shapePassed, shapeReason := true, ""
	if !patternFound {
		shapePassed, shapeReason = false, "no pattern shape rule"
	} else {
		switch pattern.ShapeRule {
		case FusionShapeElementwise:
			// Input eksternal dan internal harus broadcast-compatible
			// (right-aligned, sama seperti inferensi elementwise dan
			// kernel fused compute): bentuk identik hanyalah kasus khusus.
			// Inilah yang membuat bias rank-1 pada hasil matmul dapat
			// difusi dengan aktivasi berikutnya.
			var want []int64
			haveWant := false
			for _, v := range append(append([]*Value(nil), external...), internal) {
				if v == nil || v.Shape == nil {
					continue
				}
				if !haveWant {
					want = append([]int64{}, v.Shape...)
					haveWant = true
					continue
				}
				merged, err := broadcastIRShape(want, v.Shape)
				if err != nil {
					shapePassed, shapeReason = false, "known input shapes are not broadcast-compatible"
					break
				}
				want = merged
			}
		case FusionShapeMatMulRank2:
			// Matmul batched didukung kernel fused (paritas batched
			// teruji di compute), jadi rule ini menegakkan kontrak
			// matmul umum: kedua input minimal rank-2, dimensi dalam
			// cocok, dimensi batch broadcast-compatible (right-aligned),
			// dan output diketahui harus sama persis dengan hasil
			// inferensi matmul. Ketidaktahuan metadata tidak menggagalkan.
			if len(n1.Inputs) >= 2 {
				a, b := n1.Inputs[0], n1.Inputs[1]
				aKnown := a != nil && a.Shape != nil
				bKnown := b != nil && b.Shape != nil
				if aKnown && len(a.Shape) < 2 {
					shapePassed, shapeReason = false, "matmul first input must have rank at least 2"
				}
				if bKnown && len(b.Shape) < 2 {
					shapePassed, shapeReason = false, "matmul second input must have rank at least 2"
				}
				if aKnown && bKnown && len(a.Shape) >= 2 && len(b.Shape) >= 2 {
					if a.Shape[len(a.Shape)-1] != b.Shape[len(b.Shape)-2] {
						shapePassed, shapeReason = false, "matmul inner dimensions differ"
					}
					batchA := a.Shape[:len(a.Shape)-2]
					batchB := b.Shape[:len(b.Shape)-2]
					if !fusionBatchBroadcastable(batchA, batchB) {
						shapePassed, shapeReason = false, "matmul batch dimensions are not broadcast-compatible"
					}
					if out := n2.Outputs[0]; out != nil && out.Shape != nil && shapePassed {
						want := fusionMatMulOutputShape(a.Shape, b.Shape)
						if !fusionEqualShape(out.Shape, want) {
							shapePassed, shapeReason = false, "matmul fusion output shape inconsistent with inputs"
						}
					}
				}
				if out := n2.Outputs[0]; out != nil && out.Shape != nil && len(out.Shape) < 2 {
					shapePassed, shapeReason = false, "matmul fusion output must have rank at least 2"
				}
			}
		case FusionShapePassthrough:
		}
	}
	add("shape", shapePassed, shapeReason)

	// Layout: kontrak IR saat ini hanya contiguous.
	layoutPassed := true
	for _, v := range append(append([]*Value(nil), external...), internal, n2.Outputs[0]) {
		if fusionLayoutOf(v) != tensor.LayoutContiguous {
			layoutPassed = false
		}
	}
	add("layout", layoutPassed, "only contiguous layout is supported by the IR contract")

	// Synchronization: tidak boleh melintasi boundary reduksi/transpose/sync.
	boundaryKind := pattern.Kind == FusionKindReduction || pattern.Kind == FusionKindTranspose || pattern.Kind == FusionKindSync
	syncPassed := !IsFusionBoundary(n1.Op) && !IsFusionBoundary(n2.Op) && !boundaryKind
	add("synchronization", syncPassed, "fusion must not cross a reduction, transpose, or synchronization boundary")

	// Backend capability: setiap op pada dekomposisi pola harus didukung
	// selector referensi untuk dtype/device perwakilan pasangan ini.
	backendPassed, backendReason := true, ""
	if !patternFound {
		backendPassed, backendReason = false, "no pattern decomposition"
	} else {
		if _, ok := LookupOpSchema(pattern.FusedOp); !ok {
			backendPassed, backendReason = false, "fused op is not registered"
		}
		representative := firstKnownDType(append(append([]*Value(nil), external...), n2.Outputs[0]))
		if representative == dtype.Invalid {
			representative = dtype.Float32
		}
		selector := NewKernelSelector(nil)
		spec := compute.KernelSpec{Operation: string(pattern.DecomposesTo[0]), DType: representative, Layout: tensor.LayoutContiguous}
		for _, op := range pattern.DecomposesTo {
			spec.Operation = string(op)
			if !selector.supports(compute.BackendReference, spec, n2.Outputs[0].Device, nil, nil, false) {
				backendPassed, backendReason = false, fmt.Sprintf("reference backend does not support decomposed op %s", op)
			}
		}
	}
	add("backend_capability", backendPassed, backendReason)
	return report
}

// FusionGroup adalah deskripsi satu-satunya kelompok node yang akan (atau
// sudah seharusnya) menjadi satu node fusion: batas (input/output eksternal),
// node internal, dan nilai internal yang hilang saat fusion terjadi.
type FusionGroup struct {
	PatternID      string
	FusedOp        OpType
	Kind           FusionKind
	Nodes          []NodeID
	InternalValues []ValueID
	Inputs         []ValueID
	Outputs        []ValueID
	Dependencies   []NodeID
	Consumers      []NodeID
	DType          dtype.DType
	Layout         tensor.Layout
	Device         accelerator.Device
	SideEffects    bool
}

// DescribeFusionGroup membangun deskriptor grup untuk satu pasangan node
// legal terhadap registry bawaan.
func DescribeFusionGroup(g *Graph, n1, n2 *Node) (*FusionGroup, error) {
	return DescribeFusionGroupWithRegistry(g, n1, n2, defaultFusionPatternRegistry())
}

// DescribeFusionGroupWithRegistry membangun deskriptor grup terhadap
// registry pola yang diberikan. Registry nil berarti registry bawaan.
func DescribeFusionGroupWithRegistry(g *Graph, n1, n2 *Node, reg *FusionPatternRegistry) (*FusionGroup, error) {
	if reg == nil {
		reg = defaultFusionPatternRegistry()
	}
	report := checkFusionLegality(g, n1, n2, reg)
	if !report.Legal {
		var n1ID, n2ID NodeID
		var n1Op, n2Op OpType
		if n1 != nil {
			n1ID, n1Op = n1.ID, n1.Op
		}
		if n2 != nil {
			n2ID, n2Op = n2.ID, n2.Op
		}
		return nil, fmt.Errorf("%w: cannot describe fusion group for node %d (%s) -> node %d (%s): %s",
			errs.ErrInvalidArgument, n1ID, n1Op, n2ID, n2Op, strings.Join(report.FailedReasons(), "; "))
	}
	pattern, _ := reg.LookupByPair(n1.Op, n2.Op)
	internal := n1.Outputs[0]
	externalRaw := fusionExternalInputs(n1, n2, internal.ID)

	seenInput := make(map[ValueID]bool)
	inputs := make([]ValueID, 0, len(externalRaw))
	var dependencies []NodeID
	seenDep := make(map[NodeID]bool)
	for _, in := range externalRaw {
		if in == nil || seenInput[in.ID] {
			continue
		}
		seenInput[in.ID] = true
		inputs = append(inputs, in.ID)
		if in.From != nil && in.From.ID != n1.ID && in.From.ID != n2.ID && !seenDep[in.From.ID] {
			seenDep[in.From.ID] = true
			dependencies = append(dependencies, in.From.ID)
		}
	}
	outputIDs := make([]ValueID, 0, len(n2.Outputs))
	outputSet := make(map[ValueID]bool, len(n2.Outputs))
	for _, out := range n2.Outputs {
		outputIDs = append(outputIDs, out.ID)
		outputSet[out.ID] = true
	}
	var consumers []NodeID
	seenConsumer := make(map[NodeID]bool)
	for _, consumer := range g.Nodes() {
		if consumer == nil || consumer.ID == n1.ID || consumer.ID == n2.ID || seenConsumer[consumer.ID] {
			continue
		}
		for _, in := range consumer.Inputs {
			if in != nil && outputSet[in.ID] {
				seenConsumer[consumer.ID] = true
				consumers = append(consumers, consumer.ID)
				break
			}
		}
	}
	groupDType := firstKnownDType(append(append([]*Value(nil), n2.Outputs...), externalRaw...))
	if groupDType == dtype.Invalid {
		groupDType = internal.DType
	}
	return &FusionGroup{
		PatternID:      pattern.ID,
		FusedOp:        pattern.FusedOp,
		Kind:           pattern.Kind,
		Nodes:          []NodeID{n1.ID, n2.ID},
		InternalValues: []ValueID{internal.ID},
		Inputs:         inputs,
		Outputs:        outputIDs,
		Dependencies:   dependencies,
		Consumers:      consumers,
		DType:          groupDType,
		Layout:         tensor.LayoutContiguous,
		Device:         n2.Outputs[0].Device,
		SideEffects:    nodeHasSideEffect(n1) || nodeHasSideEffect(n2),
	}, nil
}

// FusionGroups mengembalikan deskriptor semua pasangan legal dalam graph
// terhadap registry bawaan, diurutkan prioritas pola lalu urutan node graph
// (konsisten dengan urutan seleksi FuseGraph).
func FusionGroups(g *Graph) []*FusionGroup {
	if g == nil {
		return nil
	}
	var groups []*FusionGroup
	for _, n1 := range g.Nodes() {
		for _, n2 := range g.Nodes() {
			if n1 == nil || n2 == nil || n1.ID == n2.ID {
				continue
			}
			if group, err := DescribeFusionGroup(g, n1, n2); err == nil {
				groups = append(groups, group)
			}
		}
	}
	reg := defaultFusionPatternRegistry()
	index := make(map[NodeID]int, len(g.nodeOrder))
	for i, id := range g.nodeOrder {
		index[id] = i
	}
	priorityOf := func(group *FusionGroup) int {
		pattern, ok := reg.Lookup(group.PatternID)
		if !ok {
			return FusionPriorityUnspecified
		}
		return pattern.Priority
	}
	sort.SliceStable(groups, func(i, j int) bool {
		if priorityOf(groups[i]) != priorityOf(groups[j]) {
			return priorityOf(groups[i]) < priorityOf(groups[j])
		}
		return index[groups[i].Nodes[0]] < index[groups[j].Nodes[0]]
	})
	return groups
}
