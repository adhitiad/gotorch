package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// OpSchema mendeskripsikan kontrak operator compiler yang diketahui.
type OpSchema struct {
	Op                OpType
	MinInputs         int
	MaxInputs         int
	MinOutputs        int
	MaxOutputs        int
	SupportedDTypes   []dtype.DType // kosong = semua dtype tensor valid yang memenuhi aturan op
	SameInputDType    bool
	SameOutputDTypeAs int // index input, -1 jika tidak dipaksakan
	Attrs             map[string]string
	Infer             func(*Node) (*InferenceResult, error)
	Validate          func(*Node) error
}

var opRegistry = map[OpType]OpSchema{}

func init() {
	registerOpSchema(OpSchema{
		Op: OpPlaceholder, MinInputs: 0, MaxInputs: 0, MinOutputs: 1, MaxOutputs: 1,
		SameOutputDTypeAs: -1,
		Attrs:             map[string]string{AttrSideEffect: "bool"},
		Infer:             inferPlaceholderConstant,
		Validate:          validatePlaceholderConstant,
	})
	registerOpSchema(OpSchema{
		Op: OpConstant, MinInputs: 0, MaxInputs: 0, MinOutputs: 1, MaxOutputs: 1,
		SameOutputDTypeAs: -1,
		Attrs:             map[string]string{AttrSideEffect: "bool"},
		Infer:             inferPlaceholderConstant,
		Validate:          validatePlaceholderConstant,
	})
	registerOpSchema(OpSchema{
		Op: OpAdd, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	registerOpSchema(OpSchema{
		Op: OpMul, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	registerOpSchema(OpSchema{
		Op: OpMatMul, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferMatMul,
		Validate: validateMatMulOp,
	})
	registerOpSchema(OpSchema{
		Op: OpRelu, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SameInputDType: false, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferPassThrough,
		Validate: validateUnaryPassthroughOp,
	})
	registerOpSchema(OpSchema{
		Op: OpOutput, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SameInputDType: false, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferOutput,
		Validate: validateOutputOp,
	})
	// Fused add+relu is elementwise: relu(a+b) has the same dtype/shape as a
	// and b. Fused matmul+relu follows matmul shape rules instead.
	registerOpSchema(OpSchema{
		Op: OpType(FusedAddRelu), MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", "fused_ops": "[]OpType"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	registerOpSchema(OpSchema{
		Op: OpType(FusedMatMulRelu), MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", "fused_ops": "[]OpType"},
		Infer:    inferMatMul,
		Validate: validateMatMulOp,
	})
	// Fused ops with 3 inputs: op1(a, b) then op2(result, c).
	// Fused node inputs are op1's inputs plus op2's extra input (e.g.
	// fused_add_add: (a+b)+c has inputs a, b, c).
	for _, op := range []OpType{
		OpType(FusedAddAdd), OpType(FusedMulAdd), OpType(FusedMulMul),
		OpType(FusedElementwiseChain),
	} {
		registerOpSchema(OpSchema{
			Op: op, MinInputs: 3, MaxInputs: 3, MinOutputs: 1, MaxOutputs: 1,
			SameInputDType: true, SameOutputDTypeAs: 0,
			Attrs:    map[string]string{AttrSideEffect: "bool", "fused_ops": "[]OpType"},
			Infer:    inferElementwise,
			Validate: validateElementwiseOp,
		})
	}
}

func registerOpSchema(schema OpSchema) {
	if schema.Attrs == nil {
		schema.Attrs = map[string]string{}
	}
	if schema.SameOutputDTypeAs == 0 && schema.MaxInputs == 0 && schema.Op != OpOutput {
		schema.SameOutputDTypeAs = -1
	}
	opRegistry[schema.Op] = schema
}

// LookupOpSchema mengembalikan schema operator jika terdaftar.
func LookupOpSchema(op OpType) (OpSchema, bool) {
	s, ok := opRegistry[op]
	if !ok {
		return OpSchema{}, false
	}
	out := s
	if s.SupportedDTypes != nil {
		out.SupportedDTypes = append([]dtype.DType(nil), s.SupportedDTypes...)
	}
	if s.Attrs != nil {
		out.Attrs = make(map[string]string, len(s.Attrs))
		for k, v := range s.Attrs {
			out.Attrs[k] = v
		}
	}
	return out, true
}

// RegisteredOps mengembalikan daftar operator compiler yang terdaftar.
func RegisteredOps() []OpType {
	ops := make([]OpType, 0, len(opRegistry))
	for op := range opRegistry {
		ops = append(ops, op)
	}
	sortOpTypes(ops)
	return ops
}

func sortOpTypes(ops []OpType) {
	for i := 0; i < len(ops); i++ {
		for j := i + 1; j < len(ops); j++ {
			if ops[j] < ops[i] {
				ops[i], ops[j] = ops[j], ops[i]
			}
		}
	}
}

func inferPlaceholderConstant(n *Node) (*InferenceResult, error) {
	if len(n.Outputs) != 1 {
		return nil, fmt.Errorf("%w: node %d (%s) expects 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	out := n.Outputs[0]
	if out.DType == dtype.Invalid || out.Shape == nil {
		return nil, fmt.Errorf("%w: node %d (%s) output dtype/shape must be set", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	return &InferenceResult{DType: out.DType, Shape: append([]int64(nil), out.Shape...)}, nil
}

func inferOutput(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 1 {
		return nil, fmt.Errorf("%w: node %d output expects 1 input, got %d", errs.ErrInvalidArgument, n.ID, len(n.Inputs))
	}
	in := n.Inputs[0]
	if in.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	if in.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	return &InferenceResult{DType: in.DType, Shape: append([]int64(nil), in.Shape...)}, nil
}

// ValidateOperatorContract memvalidasi kontrak operator yang diketahui.
func ValidateOperatorContract(n *Node) error {
	return validateNodeContract(n)
}
