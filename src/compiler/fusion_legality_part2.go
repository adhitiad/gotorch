package compiler

import (
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
