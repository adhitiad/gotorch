// Package autograd provides tape-based automatic differentiation for GoTorch tensors.
package autograd

import (
	"context"

	"github.com/adhitiad/gotorch/src/tensor"
)

// BackwardFunc computes vector-Jacobian products for one operation.
//
// gradOutput, inputs, and output are independent snapshots owned by the caller
// for the duration of the callback. The callback must not close them. It must
// return one newly owned gradient Tensor per input; nil is allowed only for
// inputs that are not differentiable. The engine validates and releases every
// returned Tensor after accumulation.
type BackwardFunc func(
	ctx context.Context,
	gradOutput *tensor.Tensor,
	inputs []*tensor.Tensor,
	output *tensor.Tensor,
) ([]*tensor.Tensor, error)

// ForwardFunc computes a Jacobian-vector product for one operation.
//
// tangents has the same length/order as inputs. A nil entry means that the
// corresponding input has no tangent. The returned Tensor is newly owned by
// the engine. Callback inputs, tangents, and output are read-only snapshots.
type ForwardFunc func(
	ctx context.Context,
	inputs []*tensor.Tensor,
	tangents []*tensor.Tensor,
	output *tensor.Tensor,
) (*tensor.Tensor, error)

// RecomputeFunc recomputes the forward output of one operation from its input
// values. It is used by activation checkpointing: when a node is checkpointed,
// its stored output value is discarded and recomputed from inputs during
// backward. inputs are read-only snapshots owned by the caller for the
// duration of the callback. The returned Tensor is newly owned.
type RecomputeFunc func(
	ctx context.Context,
	inputs []*tensor.Tensor,
) (*tensor.Tensor, error)

// GraphForwardFunc replays one operation on a gradient tape. inputs are
// Variables on g and the result must also belong to g. It is required by
// BackwardGraph for every non-leaf node in the differentiated region so that
// intermediate values stay connected to the primal leaves; operations without
// it are rejected with errs.ErrUnsupportedOperation.
type GraphForwardFunc func(
	g *Tape,
	inputs []*Variable,
) (*Variable, error)

// GraphBackwardFunc computes the VJP of one operation as differentiable
// operations on a gradient tape. gradOutput and inputs are Variables on g; the
// returned Variables must also belong to g. The rule must be written in terms
// of the primal inputs (not the primal output), so differentiating the returned
// gradient with respect to the inputs is exact. It is used by BackwardGraph,
// Hessian and HessianVectorProduct; operations without it are rejected with
// errs.ErrUnsupportedOperation.
type GraphBackwardFunc func(
	g *Tape,
	gradOutput *Variable,
	inputs []*Variable,
) ([]*Variable, error)

// Operation defines the differentiation rules registered under a stable name on
// one Tape. Registration is local to that Tape; there is no global mutable registry.
//
// Contract:
//   - Name: stable, non-empty, trimmed identifier. Duplicate names are rejected.
//   - Backward: required. Receives (ctx, gradOutput, inputs, output) snapshots and
//     must return exactly one gradient Tensor per input, in input order. Return nil
//     only for an input that is not differentiable. Returned tensors transfer
//     ownership to the engine; engine validates shape/dtype and closes them.
//   - Forward: optional. Required only when JVP traverses the node. Receives
//     (ctx, inputs, tangents, output); tangents[i] may be nil. Must return a newly
//     owned tangent tensor matching output signature.
//   - Recompute: optional. When set and node is checkpointed, backward recomputes
//     output from input snapshots instead of using stored forward output.
//   - Callbacks must not close/mutate snapshots, must not retain them after return,
//     and should honor ctx cancellation.
//   - Errors are wrapped with operation name; invalid callback results fail backward/JVP.
type Operation struct {
	Name          string
	Backward      BackwardFunc
	Forward       ForwardFunc
	Recompute     RecomputeFunc
	GraphForward  GraphForwardFunc
	GraphBackward GraphBackwardFunc
}
