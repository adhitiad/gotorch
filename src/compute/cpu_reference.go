package compute

import (
	"context"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

const (
	OpAdd      = "add"
	OpSub      = "sub"
	OpMul      = "mul"
	OpDiv      = "div"
	OpNeg      = "neg"
	OpExp      = "exp"
	OpLog      = "log"
	OpReLU     = "relu"
	OpAbs      = "abs"
	OpSqrt     = "sqrt"
	OpSigmoid  = "sigmoid"
	OpTanh     = "tanh"
	OpGt       = "gt"
	OpLt       = "lt"
	OpEq       = "eq"
	OpMax      = "max"
	OpMin      = "min"
	OpSum      = "sum"
	OpMean     = "mean"
	OpSumAxes  = "sum_axes"
	OpMeanAxes = "mean_axes"
	OpMatMul   = "matmul"
	OpConcat   = "concat"
	OpStack    = "stack"
	OpSplit    = "split"
	OpWhere    = "where"
	OpGather   = "gather"
	OpScatter  = "scatter"
)

// ReferenceCPUBackend is the mandatory Pure Go scalar reference implementation.
// It supports float16/bfloat16/float32/float64, strided inputs and contiguous
// outputs. Float16/BFloat16 dibaca ke float64, dioperasikan, lalu dibulatkan
// round-to-nearest-even ke dtype storage satu kali per elemen output.
// Workers mengontrol parallel execution elementwise/matmul; 0 atau 1 berarti serial.
type ReferenceCPUBackend struct {
	workers int
}

func NewReferenceCPUBackend() *ReferenceCPUBackend { return &ReferenceCPUBackend{workers: 1} }

// NewReferenceCPUBackendWithWorkers membuat backend reference dengan batas worker paralel.
// workers < 1 dinormalisasi menjadi 1. Nilai tidak memutasi GOMAXPROCS global.
func NewReferenceCPUBackendWithWorkers(workers int) *ReferenceCPUBackend {
	if workers < 1 {
		workers = 1
	}
	return &ReferenceCPUBackend{workers: workers}
}

// NewReferenceCPUBackendWithPolicy membuat backend reference dengan anggaran worker dari ExecutionPolicy.
func NewReferenceCPUBackendWithPolicy(policy ExecutionPolicy) (*ReferenceCPUBackend, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	return &ReferenceCPUBackend{workers: policy.GoWorkers}, nil
}

func (*ReferenceCPUBackend) Name() string      { return "purego-reference" }
func (*ReferenceCPUBackend) Kind() BackendKind { return BackendReference }

// referenceDType melaporkan dtype numerik yang didukung backend reference.
func referenceDType(dt dtype.DType) bool {
	switch dt {
	case dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64:
		return true
	default:
		return false
	}
}

func (*ReferenceCPUBackend) Supports(spec KernelSpec, call Invocation) bool {
	if !referenceDType(spec.DType) || spec.Layout != tensor.LayoutContiguous {
		return false
	}
	if spec.Operation == OpSplit {
		if len(call.Inputs) != 1 || len(call.Outputs) < 1 {
			return false
		}
	} else if len(call.Outputs) != 1 {
		return false
	}
	out := call.Outputs[0].Metadata
	if out.DType() != spec.DType || out.Layout() != tensor.LayoutContiguous {
		return false
	}
	if spec.Operation == OpGather || spec.Operation == OpScatter {
		// validated in op-specific checks
	} else {
		for _, in := range call.Inputs {
			if in.Metadata.DType() != spec.DType {
				return false
			}
		}
	}
	switch spec.Operation {
	case OpAdd, OpSub, OpMul, OpDiv, OpGt, OpLt, OpEq, OpMax, OpMin:
		if len(call.Inputs) != 2 {
			return false
		}
		outShape, ok := broadcastShapeDims(call.Inputs[0].Metadata.Shape().Dims(), call.Inputs[1].Metadata.Shape().Dims())
		return ok && equalDims(outShape, out.Shape().Dims())
	case OpNeg, OpExp, OpLog, OpReLU, OpAbs, OpSqrt, OpSigmoid, OpTanh:
		return len(call.Inputs) == 1 && sameShape(call.Inputs[0].Metadata, out)
	case OpSum, OpMean:
		return len(call.Inputs) == 1 && out.Shape().Rank() == 0
	case OpSumAxes, OpMeanAxes:
		if len(call.Inputs) != 1 || out.Layout() != tensor.LayoutContiguous {
			return false
		}
		outShape, ok := reduceAxesShape(call.Inputs[0].Metadata.Shape().Dims(), spec.Axes, spec.KeepDims)
		return ok && equalDims(outShape, out.Shape().Dims())
	case OpMatMul:
		if len(call.Inputs) != 2 || call.Inputs[0].Metadata.Shape().Rank() != 2 || call.Inputs[1].Metadata.Shape().Rank() != 2 || out.Shape().Rank() != 2 {
			return false
		}
		a, b, c := call.Inputs[0].Metadata.Shape().Dims(), call.Inputs[1].Metadata.Shape().Dims(), out.Shape().Dims()
		return a[1] == b[0] && c[0] == a[0] && c[1] == b[1]
	case OpConcat:
		return concatShapeOK(spec, call, call.Outputs[0])
	case OpStack:
		return stackShapeOK(spec, call, call.Outputs[0])
	case OpSplit:
		return splitShapeOK(spec, call)
	case OpWhere:
		return len(call.Inputs) == 3 && sameShape(call.Inputs[0].Metadata, out) && sameShape(call.Inputs[1].Metadata, out) && sameShape(call.Inputs[2].Metadata, out)
	case OpGather:
		return gatherShapeOK(spec, call, call.Outputs[0])
	case OpScatter:
		return scatterShapeOK(spec, call, call.Outputs[0])
	default:
		return false
	}
}

func (b *ReferenceCPUBackend) Execute(ctx context.Context, spec KernelSpec, call Invocation) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !b.Supports(spec, call) {
		return errs.ErrUnsupportedBackend
	}
	if spec.Operation == OpSplit {
		return b.executeSplit(ctx, spec, call)
	}
	out := call.Outputs[0]
	count, err := out.Metadata.Numel()
	if err != nil {
		return err
	}
	switch spec.Operation {
	case OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpExp, OpLog, OpReLU, OpAbs, OpSqrt, OpSigmoid, OpTanh, OpGt, OpLt, OpEq, OpMax, OpMin:
		return b.executeElementwise(ctx, spec, call, out, count)
	case OpSum, OpMean:
		return b.executeReduction(ctx, spec, call, out)
	case OpSumAxes, OpMeanAxes:
		return b.executeReduceAxes(ctx, spec, call, out)
	case OpMatMul:
		return b.executeMatMul(ctx, spec, call, out)
	case OpConcat:
		return b.executeConcat(ctx, spec, call, out)
	case OpStack:
		return b.executeStack(ctx, spec, call, out)
	case OpWhere:
		return b.executeWhere(ctx, spec, call, out, count)
	case OpGather:
		return b.executeGather(ctx, spec, call, out)
	case OpScatter:
		return b.executeScatter(ctx, spec, call, out)
	default:
		return errs.ErrUnsupportedOperation
	}
}
