// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements graph placement: mapping each graph node to an
// adapter backend or CPU fallback based on declared operator coverage.
package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// PlacementBackend identifies where a graph node will execute.
type PlacementBackend uint8

const (
	PlacementBackendCPU PlacementBackend = iota
	PlacementBackendAdapter
)

// PlacementDecision records where one graph node executes and why.
type PlacementDecision struct {
	NodeID  NodeID
	Op      OpType
	DType   dtype.DType
	Backend PlacementBackend
	Adapter string // adapter name when Backend == PlacementAdapter, empty otherwise
	Device  accelerator.Device
	Reason  string // human-readable placement rationale
}

// GraphPlacement holds placement decisions for all nodes in a graph.
type GraphPlacement struct {
	decisions []PlacementDecision
	index     map[NodeID]PlacementDecision
}

// NewGraphPlacement returns an empty placement.
func NewGraphPlacement() *GraphPlacement {
	return &GraphPlacement{index: make(map[NodeID]PlacementDecision)}
}

// Decisions returns all placement decisions in node ID order.
func (p *GraphPlacement) Decisions() []PlacementDecision {
	out := make([]PlacementDecision, 0, len(p.decisions))
	out = append(out, p.decisions...)
	return out
}

// Decision returns the placement decision for the given node ID, or false if
// no decision exists.
func (p *GraphPlacement) Decision(id NodeID) (PlacementDecision, bool) {
	d, ok := p.index[id]
	return d, ok
}

// adapterSupportsOperation reports whether the adapter's coverage matrix
// declares the given operator/dtype at or above the minimum status.
func adapterSupportsOperation(matrix *accelerator.CoverageMatrix, op accelerator.Operator, dt dtype.DType, minStatus accelerator.CoverageStatus) bool {
	if matrix == nil {
		return false
	}
	entry, ok := matrix.Lookup(op, dt)
	if !ok {
		return false
	}
	return entry.Status >= minStatus
}

// Place maps each graph node to an adapter backend or CPU fallback.
// It iterates adapters in registration order and selects the first adapter
// whose coverage matrix declares the node's operation/dtype at or above
// CoverageExperimental. Nodes with no supporting adapter fall back to CPU
// (PlacementBackendCPU). The graph must be validated before calling Place.
//
// adapterDevices maps adapter name to its discovered devices (from
// AdapterRegistry.Discover). If an adapter has no devices listed, CPU fallback
// is used even if coverage declares support.
func Place(g *Graph, adapters []accelerator.AdapterRegistration, adapterDevices map[string][]accelerator.Device) (*GraphPlacement, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.ValidateWithArity(); err != nil {
		return nil, err
	}

	placement := NewGraphPlacement()
	minStatus := accelerator.CoverageExperimental

	nodes := g.Nodes()
	for _, n := range nodes {
		out := n.Outputs[0]
		op := accelerator.Operator(n.Op)
		dt := out.DType

		// Skip placeholder and output markers — they have no compute.
		if op == accelerator.Operator("placeholder") || op == accelerator.Operator("output") {
			d := PlacementDecision{
				NodeID:  n.ID,
				Op:      n.Op,
				DType:   dt,
				Backend: PlacementBackendCPU,
				Device:  accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
				Reason:  "marker operation: no compute",
			}
			placement.Add(d)
			placement.ApplyValue(n, d)
			continue
		}

		// Try each adapter in registration order.
		placed := false
		for _, reg := range adapters {
			if !adapterSupportsOperation(reg.Coverage, op, dt, minStatus) {
				continue
			}
			devices, ok := adapterDevices[reg.Name]
			if !ok || len(devices) == 0 {
				continue // adapter supports op but has no discovered device
			}
			d := PlacementDecision{
				NodeID:  n.ID,
				Op:      n.Op,
				DType:   dt,
				Backend: PlacementBackendAdapter,
				Adapter: reg.Name,
				Device:  devices[0], // use first discovered device
				Reason:  fmt.Sprintf("adapter %s supports %s/%s at %s", reg.Name, op, dt, minStatus),
			}
			placement.Add(d)
			placement.ApplyValue(n, d)
			placed = true
			break
		}

		if !placed {
			d := PlacementDecision{
				NodeID:  n.ID,
				Op:      n.Op,
				DType:   dt,
				Backend: PlacementBackendCPU,
				Device:  accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
				Reason:  fmt.Sprintf("no adapter supports %s/%s at %s: CPU fallback", op, dt, minStatus),
			}
			placement.Add(d)
			placement.ApplyValue(n, d)
		}
	}

	return placement, nil
}

// Add records one placement decision.
func (p *GraphPlacement) Add(d PlacementDecision) {
	p.decisions = append(p.decisions, d)
	p.index[d.NodeID] = d
}

// ApplyValue sets the Device field on all output values of the given node
// based on the placement decision.
func (p *GraphPlacement) ApplyValue(n *Node, d PlacementDecision) {
	for _, out := range n.Outputs {
		out.Device = d.Device
	}
}

// ApplyToExecutionPlan updates each execution step's kernel dtype/layout based
// on the placement decision. Steps placed on CPU get BackendReference; steps
// placed on an adapter keep their existing backend but use the device dtype.
// This is called after NewExecutionPlan to override backend selection.
func (p *GraphPlacement) ApplyToExecutionPlan(plan *ExecutionPlan) error {
	if plan == nil {
		return fmt.Errorf("%w: nil plan", errs.ErrInvalidArgument)
	}
	steps := plan.Steps()
	for i := range steps {
		step := &steps[i]
		d, ok := p.Decision(step.ID)
		if !ok {
			continue
		}
		step.Kernel.DType = d.DType
		step.Kernel.Layout = tensor.LayoutContiguous
		if d.Backend == PlacementBackendCPU {
			step.Backend = compute.BackendReference
		}
	}
	return nil
}
