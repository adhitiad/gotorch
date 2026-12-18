package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

func remapPlanToGraph(entry *compileCacheEntry, g *Graph) (*ExecutionPlan, error) {
	_, targetReverse := canonicalValueIDs(g)
	if len(entry.canonicalValues) != len(targetReverse) {
		return nil, fmt.Errorf("%w: cached plan canonical value count %d does not match graph %d", errs.ErrInvalidArgument, len(entry.canonicalValues), len(targetReverse))
	}
	valueRemap := make(map[ValueID]ValueID, len(entry.canonicalValues))
	for i, src := range entry.canonicalValues {
		valueRemap[src] = targetReverse[i]
	}
	targetNodes := g.Nodes()
	if len(entry.nodeOrder) != len(targetNodes) || len(entry.plan.steps) != len(targetNodes) {
		return nil, fmt.Errorf("%w: cached plan node count does not match graph", errs.ErrInvalidArgument)
	}
	nodeRemap := make(map[NodeID]NodeID, len(entry.nodeOrder))
	for i, src := range entry.nodeOrder {
		nodeRemap[src] = targetNodes[i].ID
	}
	remapValue := func(id ValueID) (ValueID, error) {
		target, ok := valueRemap[id]
		if !ok {
			return 0, fmt.Errorf("%w: cached plan references unknown canonical value %d", errs.ErrInvalidArgument, id)
		}
		return target, nil
	}
	remapNode := func(id NodeID) (NodeID, error) {
		target, ok := nodeRemap[id]
		if !ok {
			return 0, fmt.Errorf("%w: cached plan references unknown canonical node %d", errs.ErrInvalidArgument, id)
		}
		return target, nil
	}
	newSteps := make([]ExecutionStep, 0, len(entry.plan.steps))
	for _, step := range entry.plan.steps {
		copied := step
		copied.Kernel = cloneKernelSpec(step.Kernel)
		copied.Metadata = cloneKernelMetadata(step.Metadata)
		copied.Inputs = make([]ValueID, 0, len(step.Inputs))
		for _, inID := range step.Inputs {
			target, err := remapValue(inID)
			if err != nil {
				return nil, err
			}
			copied.Inputs = append(copied.Inputs, target)
		}
		copied.Outputs = make([]ValueID, 0, len(step.Outputs))
		for _, outID := range step.Outputs {
			target, err := remapValue(outID)
			if err != nil {
				return nil, err
			}
			copied.Outputs = append(copied.Outputs, target)
		}
		copied.Dependencies = make([]NodeID, 0, len(step.Dependencies))
		for _, depID := range step.Dependencies {
			target, err := remapNode(depID)
			if err != nil {
				return nil, err
			}
			copied.Dependencies = append(copied.Dependencies, target)
		}
		copied.Dependents = make([]NodeID, 0, len(step.Dependents))
		for _, depID := range step.Dependents {
			target, err := remapNode(depID)
			if err != nil {
				return nil, err
			}
			copied.Dependents = append(copied.Dependents, target)
		}
		if copied.ID != 0 {
			target, err := remapNode(step.ID)
			if err != nil {
				return nil, err
			}
			copied.ID = target
		}
		newSteps = append(newSteps, copied)
	}
	newValues := make(map[ValueID]*ValueInfo, len(entry.plan.values))
	for id, info := range entry.plan.values {
		if info == nil {
			continue
		}
		targetID, err := remapValue(id)
		if err != nil {
			return nil, err
		}
		cp := *info
		cp.ID = targetID
		cp.Shape = copyShapePreservingNil(info.Shape)
		if mapped, ok := nodeRemap[info.Producer]; ok {
			cp.Producer = mapped
		}
		cp.Consumers = make([]NodeID, 0, len(info.Consumers))
		for _, consumer := range info.Consumers {
			if mapped, ok := nodeRemap[consumer]; ok {
				cp.Consumers = append(cp.Consumers, mapped)
			}
		}
		newValues[targetID] = &cp
	}
	// Specialization key tidak memuat GraphID dan hanya bergantung pada
	// fingerprint graf, versi, preferensi backend, dan batas worker — semuanya
	// identik untuk entri cache yang di-remap — sehingga nilainya disalin apa adanya.
	return &ExecutionPlan{
		graphID:           g.GraphID(),
		steps:             newSteps,
		values:            newValues,
		maxWorkers:        entry.plan.maxWorkers,
		backendPreference: append([]compute.BackendKind(nil), entry.plan.backendPreference...),
		specializationKey: entry.plan.specializationKey,
	}, nil
}
