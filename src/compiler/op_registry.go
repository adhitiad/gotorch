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
	// Deterministic menyatakan operator menghasilkan output yang sama untuk
	// input dan state yang sama. Pass optimasi hanya boleh menduplikasi/
	// mengeliminasi operator deterministik.
	Deterministic bool
	// AliasesInput menyatakan output operator memakai storage input pertama
	// (passthrough). Output seperti ini wajib AliasConstraint agar tidak
	// dipakai ulang allocator compiler.
	AliasesInput bool
	Infer        func(*Node) (*InferenceResult, error)
	Validate     func(*Node) error
}

var opRegistry = map[OpType]OpSchema{}

// numericIRDTypes adalah dtype yang mendukung aritmetika numerik IR (termasuk
// complex). Bool bukan dtype aritmetika.
var numericIRDTypes = []dtype.DType{
	dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
	dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64,
	dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64,
	dtype.Complex64, dtype.Complex128,
}

// realIRDTypes adalah dtype numerik real (tanpa complex) untuk operasi yang
// membutuhkan ordering, seperti relu.
var realIRDTypes = []dtype.DType{
	dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
	dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64,
	dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64,
}

// floatIRDTypes adalah dtype float yang didukung kernel reference untuk
// reduksi, transpose, reshape, conv, dan softmax.
var floatIRDTypes = []dtype.DType{dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64}

func init() {
	// Semua operator yang terdaftar saat ini deterministik. Operator
	// non-deterministik harus didaftarkan langsung lewat registerOpSchema.
	register := func(schema OpSchema) {
		schema.Deterministic = true
		registerOpSchema(schema)
	}
	register(OpSchema{
		Op: OpPlaceholder, MinInputs: 0, MaxInputs: 0, MinOutputs: 1, MaxOutputs: 1,
		SameOutputDTypeAs: -1,
		Attrs:             map[string]string{AttrSideEffect: "bool"},
		Infer:             inferPlaceholderConstant,
		Validate:          validatePlaceholderConstant,
	})
	register(OpSchema{
		Op: OpConstant, MinInputs: 0, MaxInputs: 0, MinOutputs: 1, MaxOutputs: 1,
		SameOutputDTypeAs: -1,
		Attrs:             map[string]string{AttrSideEffect: "bool", constantValueKey: "[]float64"},
		Infer:             inferPlaceholderConstant,
		Validate:          validatePlaceholderConstant,
	})
	register(OpSchema{
		Op: OpAdd, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: numericIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	register(OpSchema{
		Op: OpSub, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: numericIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	register(OpSchema{
		Op: OpMul, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: numericIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	register(OpSchema{
		Op: OpDiv, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: numericIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	register(OpSchema{
		Op: OpMatMul, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: numericIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferMatMul,
		Validate: validateMatMulOp,
	})
	register(OpSchema{
		Op: OpRelu, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: realIRDTypes, SameInputDType: false, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferPassThrough,
		Validate: validateUnaryPassthroughOp,
	})
	register(OpSchema{
		Op: OpSqrt, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: realIRDTypes, SameInputDType: false, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferPassThrough,
		Validate: validateUnaryPassthroughOp,
	})
	for _, unary := range []OpType{OpSigmoid, OpTanh, OpExp, OpLog} {
		register(OpSchema{
			Op: unary, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
			SupportedDTypes: floatIRDTypes, SameInputDType: false, SameOutputDTypeAs: 0,
			Attrs:    map[string]string{AttrSideEffect: "bool"},
			Infer:    inferPassThrough,
			Validate: validateUnaryPassthroughOp,
		})
	}
	register(OpSchema{
		Op: OpOutput, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SameInputDType: false, SameOutputDTypeAs: 0,
		AliasesInput: true,
		Attrs:        map[string]string{AttrSideEffect: "bool"},
		Infer:        inferOutput,
		Validate:     validateOutputOp,
	})
	register(OpSchema{
		Op: OpSum, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferScalarReduction,
		Validate: validateScalarReductionOp,
	})
	register(OpSchema{
		Op: OpMean, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool"},
		Infer:    inferScalarReduction,
		Validate: validateScalarReductionOp,
	})
	register(OpSchema{
		Op: OpSumAxes, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", AttrAxes: "[]int", AttrKeepDims: "bool"},
		Infer:    inferAxesReduction,
		Validate: validateAxesReductionOp,
	})
	register(OpSchema{
		Op: OpMeanAxes, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", AttrAxes: "[]int", AttrKeepDims: "bool"},
		Infer:    inferAxesReduction,
		Validate: validateAxesReductionOp,
	})
	register(OpSchema{
		Op: OpTranspose, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", AttrPerm: "[]int"},
		Infer:    inferTranspose,
		Validate: validateTransposeOp,
	})
	register(OpSchema{
		Op: OpReshape, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", AttrShape: "[]int"},
		Infer:    inferReshape,
		Validate: validateReshapeOp,
	})
	register(OpSchema{
		Op: OpConv2D, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", AttrStride: "[]int", AttrPadding: "[]int", AttrDilation: "[]int", AttrGroups: "int"},
		Infer:    inferConv2D,
		Validate: validateConv2DOp,
	})
	register(OpSchema{
		Op: OpSoftmax, MinInputs: 1, MaxInputs: 1, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", AttrAxis: "int"},
		Infer:    inferSoftmax,
		Validate: validateSoftmaxOp,
	})
	register(OpSchema{
		Op: OpGather, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes:   []dtype.DType{dtype.Float32, dtype.Float64, dtype.Int64},
		SameInputDType:    false,
		SameOutputDTypeAs: 0,
		Attrs:             map[string]string{AttrSideEffect: "bool"},
		Infer:             inferGather,
		Validate:          validateGatherOp,
	})
	register(OpSchema{
		Op: OpConcat, MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes:   floatIRDTypes,
		SameInputDType:    true,
		SameOutputDTypeAs: 0,
		Attrs:             map[string]string{AttrSideEffect: "bool", AttrAxis: "int"},
		Infer:             inferConcat,
		Validate:          validateConcatOp,
	})
	register(OpSchema{
		Op: OpLayerNorm, MinInputs: 3, MaxInputs: 3, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes:   floatIRDTypes,
		SameInputDType:    true,
		SameOutputDTypeAs: 0,
		Attrs:             map[string]string{AttrSideEffect: "bool", AttrEpsilon: "float64"},
		Infer:             inferLayerNorm,
		Validate:          validateLayerNormOp,
	})
	// Fused add+relu is elementwise: relu(a+b) has the same dtype/shape as a
	// and b. Fused matmul+relu follows matmul shape rules instead.
	register(OpSchema{
		Op: OpType(FusedAddRelu), MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: realIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", "fused_ops": "[]OpType"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	register(OpSchema{
		Op: OpType(FusedAddSigmoid), MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", "fused_ops": "[]OpType"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	// Fused sigmoid gating (SiLU/Swish): sigmoid(a) * b is elementwise with
	// the broadcast shape of a and b; sigmoid restricts dtypes to float.
	register(OpSchema{
		Op: OpType(FusedSigmoidMul), MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", "fused_ops": "[]OpType"},
		Infer:    inferElementwise,
		Validate: validateElementwiseOp,
	})
	register(OpSchema{
		Op: OpType(FusedMatMulRelu), MinInputs: 2, MaxInputs: 2, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: realIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", "fused_ops": "[]OpType"},
		Infer:    inferMatMul,
		Validate: validateMatMulOp,
	})
	register(OpSchema{
		Op: OpType(FusedLayerNormMatMul), MinInputs: 4, MaxInputs: 4, MinOutputs: 1, MaxOutputs: 1,
		SupportedDTypes: floatIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
		Attrs:    map[string]string{AttrSideEffect: "bool", "fused_ops": "[]OpType", AttrEpsilon: "float64"},
		Infer:    inferFusedLayerNormMatMul,
		Validate: validateFusedLayerNormMatMulOp,
	})
	// Fused ops with 3 inputs: op1(a, b) then op2(result, c).
	// Fused node inputs are op1's inputs plus op2's extra input (e.g.
	// fused_add_add: (a+b)+c has inputs a, b, c).
	for _, op := range []OpType{
		OpType(FusedAddAdd), OpType(FusedMulAdd), OpType(FusedMulMul),
		OpType(FusedElementwiseChain),
	} {
		register(OpSchema{
			Op: op, MinInputs: 3, MaxInputs: 3, MinOutputs: 1, MaxOutputs: 1,
			SupportedDTypes: numericIRDTypes, SameInputDType: true, SameOutputDTypeAs: 0,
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
	return &InferenceResult{DType: out.DType, Shape: copyShapePreservingNil(out.Shape)}, nil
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
	return &InferenceResult{DType: in.DType, Shape: copyShapePreservingNil(in.Shape)}, nil
}

// ValidateOperatorContract memvalidasi kontrak operator yang diketahui.
func ValidateOperatorContract(n *Node) error {
	return validateNodeContract(n)
}
