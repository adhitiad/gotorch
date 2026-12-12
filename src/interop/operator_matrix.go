package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// OpsetOpen menandakan rentang opset tanpa batas atas.
const OpsetOpen int64 = 0

// OperatorMapping memetakan satu operator ONNX ke operasi GoTorch.
// Status menggambarkan implementasi pemetaan format, bukan ketersediaan op GoTorch.
type OperatorMapping struct {
	ONNXOp    string        `json:"onnx_op"`
	MinOpset  int64         `json:"min_opset"`
	MaxOpset  int64         `json:"max_opset"`
	GoTorchOp string        `json:"gotorch_op"`
	Status    SupportStatus `json:"status"`
	DTypes    []dtype.DType `json:"dtypes"`
	Notes     string        `json:"notes,omitempty"`
}

// SupportsOpset melaporkan apakah opset berada dalam rentang entri.
func (m OperatorMapping) SupportsOpset(opset int64) bool {
	return opset >= m.MinOpset && (m.MaxOpset == OpsetOpen || opset <= m.MaxOpset)
}

// SupportsDType melaporkan apakah dtype termasuk dalam entri.
func (m OperatorMapping) SupportsDType(value dtype.DType) bool {
	for _, supported := range m.DTypes {
		if supported == value {
			return true
		}
	}
	return false
}

// Validate memeriksa satu entri operator.
func (m OperatorMapping) Validate() error {
	if m.ONNXOp == "" {
		return fmt.Errorf("%w: ONNX operator name is required", errs.ErrInvalidArgument)
	}
	if m.MinOpset <= 0 {
		return fmt.Errorf("%w: %s minimum opset must be positive", errs.ErrInvalidArgument, m.ONNXOp)
	}
	if m.MaxOpset != OpsetOpen && m.MaxOpset < m.MinOpset {
		return fmt.Errorf("%w: %s opset range is inverted", errs.ErrInvalidArgument, m.ONNXOp)
	}
	if m.GoTorchOp == "" {
		return fmt.Errorf("%w: GoTorch operation for %s is required", errs.ErrInvalidArgument, m.ONNXOp)
	}
	if err := m.Status.Validate(); err != nil {
		return fmt.Errorf("%s status: %w", m.ONNXOp, err)
	}
	if len(m.DTypes) == 0 {
		return fmt.Errorf("%w: %s has no declared dtypes", errs.ErrInvalidArgument, m.ONNXOp)
	}
	seen := make(map[dtype.DType]struct{}, len(m.DTypes))
	for _, value := range m.DTypes {
		if !value.Valid() {
			return fmt.Errorf("%w: %s declares invalid dtype", errs.ErrUnsupportedDType, m.ONNXOp)
		}
		if _, ok := seen[value]; ok {
			return fmt.Errorf("%w: %s repeats dtype %s", errs.ErrInvalidArgument, m.ONNXOp, value)
		}
		seen[value] = struct{}{}
	}
	return nil
}

func cloneOperator(m OperatorMapping) OperatorMapping {
	m.DTypes = append([]dtype.DType(nil), m.DTypes...)
	return m
}

var floatDTypes = []dtype.DType{dtype.Float32, dtype.Float64}
var quantizedDTypes = []dtype.DType{dtype.Int8, dtype.Uint8}

// operatorMatrix adalah satu-satunya sumber kebenaran untuk operator ONNX yang
// menjadi target P11-004 dan P11-005. Entri berstatus StatusExperimental dan
// telah dilengkapi tes parity importer/exporter; status ini menunjukkan cakupan
// pemetaan, bukan jaminan paritas numerik penuh untuk setiap dtype dan opset.
var operatorMatrix = []OperatorMapping{
	{ONNXOp: "Add", MinOpset: 7, MaxOpset: OpsetOpen, GoTorchOp: compute.OpAdd, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Sub", MinOpset: 7, MaxOpset: OpsetOpen, GoTorchOp: compute.OpSub, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Mul", MinOpset: 7, MaxOpset: OpsetOpen, GoTorchOp: compute.OpMul, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Div", MinOpset: 7, MaxOpset: OpsetOpen, GoTorchOp: compute.OpDiv, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Neg", MinOpset: 6, MaxOpset: OpsetOpen, GoTorchOp: compute.OpNeg, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Exp", MinOpset: 6, MaxOpset: OpsetOpen, GoTorchOp: compute.OpExp, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Log", MinOpset: 6, MaxOpset: OpsetOpen, GoTorchOp: compute.OpLog, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Relu", MinOpset: 6, MaxOpset: OpsetOpen, GoTorchOp: nn.OpReLU, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Sigmoid", MinOpset: 6, MaxOpset: OpsetOpen, GoTorchOp: nn.OpSigmoid, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Tanh", MinOpset: 6, MaxOpset: OpsetOpen, GoTorchOp: nn.OpTanh, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "ReduceSum", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: compute.OpSum, Status: StatusExperimental, DTypes: floatDTypes, Notes: "axes must be a constant input"},
	{ONNXOp: "ReduceMean", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: compute.OpMean, Status: StatusExperimental, DTypes: floatDTypes, Notes: "axes must be a constant input"},
	{ONNXOp: "Max", MinOpset: 8, MaxOpset: OpsetOpen, GoTorchOp: compute.OpMax, Status: StatusExperimental, DTypes: floatDTypes, Notes: "element-wise maximum of two inputs in this subset"},
	{ONNXOp: "Min", MinOpset: 8, MaxOpset: OpsetOpen, GoTorchOp: compute.OpMin, Status: StatusExperimental, DTypes: floatDTypes, Notes: "element-wise minimum of two inputs in this subset"},
	{ONNXOp: "ReduceMax", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: "onnx.reduce_max", Status: StatusExperimental, DTypes: floatDTypes, Notes: "axes must be a constant input; executor kernel"},
	{ONNXOp: "ReduceMin", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: "onnx.reduce_min", Status: StatusExperimental, DTypes: floatDTypes, Notes: "axes must be a constant input; executor kernel"},
	{ONNXOp: "MatMul", MinOpset: 9, MaxOpset: OpsetOpen, GoTorchOp: compute.OpMatMul, Status: StatusExperimental, DTypes: floatDTypes, Notes: "rank-2 inputs only"},
	{ONNXOp: "Gemm", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: nn.OpLinear, Status: StatusExperimental, DTypes: floatDTypes, Notes: "rank-2 inputs; transA must be false; transB and bias require explicit validation"},
	{ONNXOp: "Reshape", MinOpset: 13, MaxOpset: OpsetOpen, GoTorchOp: nn.OpReshape, Status: StatusExperimental, DTypes: floatDTypes, Notes: "allowzero=true is unsupported"},
	{ONNXOp: "Transpose", MinOpset: 13, MaxOpset: OpsetOpen, GoTorchOp: nn.OpTranspose, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Softmax", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: nn.OpSoftmax, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "LogSoftmax", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: nn.OpLogSoftmax, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Concat", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: nn.OpConcatTime, Status: StatusExperimental, DTypes: floatDTypes, Notes: "time axis only"},
	{ONNXOp: "Conv", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: nn.OpConv2D, Status: StatusExperimental, DTypes: floatDTypes, Notes: "2D spatial inputs only"},
	{ONNXOp: "MaxPool", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: nn.OpMaxPool2D, Status: StatusExperimental, DTypes: floatDTypes, Notes: "2D spatial inputs only"},
	{ONNXOp: "AveragePool", MinOpset: 11, MaxOpset: OpsetOpen, GoTorchOp: nn.OpAvgPool2D, Status: StatusExperimental, DTypes: floatDTypes, Notes: "2D spatial inputs only; count_include_pad is unsupported"},
	{ONNXOp: "LayerNorm", MinOpset: 17, MaxOpset: OpsetOpen, GoTorchOp: nn.OpLayerNorm, Status: StatusExperimental, DTypes: floatDTypes},
	{ONNXOp: "Gelu", MinOpset: 20, MaxOpset: OpsetOpen, GoTorchOp: nn.OpGELU, Status: StatusExperimental, DTypes: floatDTypes, Notes: "approximate=none only"},
}

var knownGoTorchOps = map[string]struct{}{
	compute.OpAdd: {}, compute.OpSub: {}, compute.OpMul: {}, compute.OpDiv: {},
	compute.OpNeg: {}, compute.OpExp: {}, compute.OpLog: {},
	compute.OpSum: {}, compute.OpMean: {}, compute.OpMatMul: {},
	compute.OpMax: {}, compute.OpMin: {}, "onnx.reduce_max": {}, "onnx.reduce_min": {},
	nn.OpReLU: {}, nn.OpSigmoid: {}, nn.OpTanh: {}, nn.OpGELU: {},
	nn.OpSoftmax: {}, nn.OpLogSoftmax: {}, nn.OpReshape: {}, nn.OpTranspose: {},
	nn.OpConcatTime: {}, nn.OpConv2D: {}, nn.OpMaxPool2D: {}, nn.OpAvgPool2D: {},
	nn.OpLayerNorm: {}, nn.OpLinear: {},
}

// Operators mengembalikan salinan entri operator sehingga pemanggil tidak dapat
// mengubah matriks global.
func Operators() []OperatorMapping {
	result := make([]OperatorMapping, len(operatorMatrix))
	for i, entry := range operatorMatrix {
		result[i] = cloneOperator(entry)
	}
	return result
}

// LookupOperator mencari entri berdasarkan nama dan opset ONNX.
func LookupOperator(name string, opset int64) (OperatorMapping, bool) {
	for _, entry := range operatorMatrix {
		if entry.ONNXOp == name && entry.SupportsOpset(opset) {
			return cloneOperator(entry), true
		}
	}
	return OperatorMapping{}, false
}

// ValidateOperator memeriksa apakah kombinasi operator, opset dan dtype tercantum
// dalam matriks. Status planned masih diterima karena fungsi ini memvalidasi
// deklarasi, bukan ketersediaan implementasi format.
func ValidateOperator(name string, opset int64, value dtype.DType) error {
	entry, ok := LookupOperator(name, opset)
	if !ok {
		return fmt.Errorf("%w: ONNX operator %q at opset %d", errs.ErrUnsupportedOperation, name, opset)
	}
	if entry.Status == StatusUnsupported {
		return fmt.Errorf("%w: ONNX operator %q is explicitly unsupported", errs.ErrUnsupportedOperation, name)
	}
	if !entry.SupportsDType(value) {
		return fmt.Errorf("%w: ONNX operator %q with dtype %s", errs.ErrUnsupportedDType, name, value)
	}
	return nil
}

func validateOperatorMatrix() error {
	if len(operatorMatrix) == 0 {
		return fmt.Errorf("%w: operator matrix is empty", errs.ErrInvalidState)
	}
	seen := make(map[string]struct{}, len(operatorMatrix))
	for i, entry := range operatorMatrix {
		if err := entry.Validate(); err != nil {
			return fmt.Errorf("entry %d: %w", i, err)
		}
		if _, ok := seen[entry.ONNXOp]; ok {
			return fmt.Errorf("%w: duplicate ONNX operator %q", errs.ErrInvalidArgument, entry.ONNXOp)
		}
		seen[entry.ONNXOp] = struct{}{}
		if _, ok := knownGoTorchOps[entry.GoTorchOp]; !ok {
			return fmt.Errorf("%w: unknown GoTorch operation %q for %q", errs.ErrInvalidState, entry.GoTorchOp, entry.ONNXOp)
		}
	}
	return nil
}
