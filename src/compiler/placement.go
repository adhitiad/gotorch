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

// PlacementFallbackPolicy defines when CPU fallback is allowed.
type PlacementFallbackPolicy uint8

const (
	// PlacementFallbackNever means no fallback: if no adapter supports the op,
	// placement returns an error.
	PlacementFallbackNever PlacementFallbackPolicy = iota
	// PlacementFallbackAllowed means CPU fallback is permitted when no adapter
	// supports the op.
	PlacementFallbackAllowed
	// PlacementFallbackRequired means fallback must be explicitly requested;
	// otherwise placement returns an error.
	PlacementFallbackRequired
)

// PlacementPolicy controls how Place assigns nodes to backends.
type PlacementPolicy struct {
	// Fallback controls CPU fallback behavior.
	Fallback PlacementFallbackPolicy
	// MinCoverageStatus is the minimum coverage status required to place on an
	// adapter. CoverageReference is never treated as a physical accelerator.
	MinCoverageStatus accelerator.CoverageStatus
	// RequireDevice means an adapter with no discovered devices cannot be used.
	RequireDevice bool
}

// DefaultPlacementPolicy returns the default placement policy: fallback allowed,
// minimum coverage experimental, device required.
func DefaultPlacementPolicy() PlacementPolicy {
	return PlacementPolicy{
		Fallback:          PlacementFallbackAllowed,
		MinCoverageStatus: accelerator.CoverageExperimental,
		RequireDevice:     true,
	}
}

// PlacementDecision records where one graph node executes and why.
type PlacementDecision struct {
	NodeID  NodeID
	Op      OpType
	DType   dtype.DType
	Layout  tensor.Layout
	Shape   []int64
	Numel   int64
	Backend PlacementBackend
	Adapter string // adapter name when Backend == PlacementAdapter, empty otherwise
	Device  accelerator.Device
	Reason  string // human-readable placement rationale
}

// DispatchDiagnostic is a data-safe summary of one scheduling/dispatch
// decision. It contains only operation metadata and backend identities,
// never tensor values or model parameters.
type DispatchDiagnostic struct {
	NodeID     NodeID
	Op         OpType
	DType      dtype.DType
	Layout     tensor.Layout
	Selected   string // selected backend/adapter name
	Kind       compute.BackendKind
	Fallback   bool
	Reason     string
	Candidates []string // considered backend/adapter names
	Rejected   []string // rejected backend/adapter names
}

// GraphPlacement holds placement decisions for all nodes in a graph.
type GraphPlacement struct {
	decisions   []PlacementDecision
	index       map[NodeID]PlacementDecision
	diagnostics []DispatchDiagnostic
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

// Diagnostics returns all dispatch diagnostics in node ID order.
func (p *GraphPlacement) Diagnostics() []DispatchDiagnostic {
	out := make([]DispatchDiagnostic, 0, len(p.diagnostics))
	out = append(out, p.diagnostics...)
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
//
// Placement policy:
//   - CoverageReference is never treated as a physical accelerator; only
//     CoverageExperimental and CoverageParityVerified qualify for adapter
//     placement.
//   - If no adapter qualifies and fallback is allowed, the node is placed on
//     CPU (PlacementBackendCPU) with BackendReference.
//   - If fallback is never allowed and no adapter qualifies, Place returns an
//     error.
//   - If fallback is required but not explicitly requested, Place returns an
//     error when no adapter qualifies.
//
// adapterDevices maps adapter name to its discovered devices (from
// AdapterRegistry.Discover). If an adapter has no devices listed and
// RequireDevice is true, CPU fallback is used even if coverage declares support.
//
// The graph must be validated before calling Place.
func Place(g *Graph, adapters []accelerator.AdapterRegistration, adapterDevices map[string][]accelerator.Device, policy *PlacementPolicy) (*GraphPlacement, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.ValidateWithArity(); err != nil {
		return nil, err
	}
	if policy == nil {
		p := DefaultPlacementPolicy()
		policy = &p
	}

	placement := NewGraphPlacement()

	// ApplyValue ditunda sampai seluruh loop berhasil: menulis Device per
	// node selama loop akan memutasi graph pemanggil secara parsial bila
	// node berikutnya gagal ditempatkan dan Place mengembalikan error.
	type pendingApply struct {
		node     *Node
		decision PlacementDecision
	}
	var pending []pendingApply

	nodes := g.Nodes()
	for _, n := range nodes {
		out := n.Outputs[0]
		op := accelerator.Operator(n.Op)
		dt := out.DType

		numel := int64(1)
		for _, d := range out.Shape {
			numel *= d
		}

		d := PlacementDecision{
			NodeID:  n.ID,
			Op:      n.Op,
			DType:   dt,
			Layout:  tensor.LayoutContiguous,
			Shape:   append([]int64(nil), out.Shape...),
			Numel:   numel,
			Backend: PlacementBackendCPU,
			Device:  accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
		}

		// Skip placeholder and output markers — they have no compute.
		if op == accelerator.Operator("placeholder") || op == accelerator.Operator("output") {
			d.Reason = "marker operation: no compute"
			placement.Add(d)
			placement.AddDiagnostic(n.ID, n.Op, dt, tensor.LayoutContiguous, "", compute.BackendReference, false, d.Reason, nil, nil)
			pending = append(pending, pendingApply{node: n, decision: d})
			continue
		}

		// Try each adapter in registration order.
		placed := false
		var candidates, rejected []string
		for _, reg := range adapters {
			candidates = append(candidates, reg.Name)
			if !adapterSupportsOperation(reg.Coverage, op, dt, policy.MinCoverageStatus) {
				rejected = append(rejected, reg.Name+": coverage below "+policy.MinCoverageStatus.String())
				continue
			}
			// CoverageReference is never a physical accelerator.
			if entry, ok := reg.Coverage.Lookup(op, dt); ok && entry.Status == accelerator.CoverageReference {
				rejected = append(rejected, reg.Name+": reference coverage is not a physical accelerator")
				continue
			}
			devices, ok := adapterDevices[reg.Name]
			if !ok || len(devices) == 0 {
				if policy.RequireDevice {
					rejected = append(rejected, reg.Name+": no discovered device")
					continue
				}
			}
			selectedDevice := accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}
			if len(devices) > 0 {
				selectedDevice = devices[0]
			}
			d.Backend = PlacementBackendAdapter
			d.Adapter = reg.Name
			d.Device = selectedDevice
			d.Reason = fmt.Sprintf("adapter %s supports %s/%s at %s", reg.Name, op, dt, policy.MinCoverageStatus.String())
			placement.Add(d)
			placement.AddDiagnostic(n.ID, n.Op, dt, tensor.LayoutContiguous, reg.Name, compute.BackendInvalid, false, d.Reason, candidates, nil)
			pending = append(pending, pendingApply{node: n, decision: d})
			placed = true
			break
		}

		if !placed {
			if policy.Fallback == PlacementFallbackNever {
				return nil, fmt.Errorf("%w: no adapter supports %s/%s at %s and fallback is disabled", errs.ErrUnsupportedBackend, op, dt, policy.MinCoverageStatus.String())
			}
			if policy.Fallback == PlacementFallbackRequired {
				return nil, fmt.Errorf("%w: no adapter supports %s/%s at %s and explicit fallback is required", errs.ErrUnsupportedBackend, op, dt, policy.MinCoverageStatus.String())
			}
			// PlacementFallbackAllowed: CPU fallback.
			d.Backend = PlacementBackendCPU
			d.Adapter = ""
			d.Device = accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}
			d.Reason = fmt.Sprintf("no adapter supports %s/%s at %s: CPU fallback", op, dt, policy.MinCoverageStatus.String())
			placement.Add(d)
			placement.AddDiagnostic(n.ID, n.Op, dt, tensor.LayoutContiguous, "", compute.BackendReference, true, d.Reason, candidates, rejected)
			pending = append(pending, pendingApply{node: n, decision: d})
		}
	}

	for _, apply := range pending {
		placement.ApplyValue(apply.node, apply.decision)
	}
	return placement, nil
}

// Add records one placement decision.
func (p *GraphPlacement) Add(d PlacementDecision) {
	p.decisions = append(p.decisions, d)
	p.index[d.NodeID] = d
}

// AddDiagnostic records one dispatch diagnostic.
func (p *GraphPlacement) AddDiagnostic(nodeID NodeID, op OpType, dt dtype.DType, layout tensor.Layout, selected string, kind compute.BackendKind, fallback bool, reason string, candidates, rejected []string) {
	p.diagnostics = append(p.diagnostics, DispatchDiagnostic{
		NodeID:     nodeID,
		Op:         op,
		DType:      dt,
		Layout:     layout,
		Selected:   selected,
		Kind:       kind,
		Fallback:   fallback,
		Reason:     reason,
		Candidates: append([]string(nil), candidates...),
		Rejected:   append([]string(nil), rejected...),
	})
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
	// Mutasi plan.steps langsung (paket sama): plan.Steps() mengembalikan
	// salinan defensif sehingga menulis ke sana tidak berpengaruh.
	for i := range plan.steps {
		step := &plan.steps[i]
		d, ok := p.Decision(step.ID)
		if !ok {
			continue
		}
		step.Kernel.DType = d.DType
		step.Kernel.Layout = d.Layout
		if d.Backend == PlacementBackendCPU {
			step.Backend = compute.BackendReference
		}
	}
	return nil
}
