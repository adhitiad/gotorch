// Package interop menyediakan registry operator ONNX yang dapat dieksekusi
// secara tertutup untuk TASK_14 (P18). Registry ini adalah satu-satunya
// sumber kebenaran untuk eksekusi graf: domain, rentang opset, himpunan
// atribut yang diizinkan, dtype input/output, aturan bentuk, dan kernel
// yang dieksekusi per operator. Operator di luar registry ditolak secara
// eksplisit oleh ONNXExecutor; tidak ada fallback diam-diam.
package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Nama kernel internal untuk operator yang dieksekusi khusus oleh executor
// (QDQ dan QOperator), bukan melalui compute.Run generik.
const (
	onnxKernelQuantizeLinear        = "onnx.quantize_linear"
	onnxKernelDequantizeLinear      = "onnx.dequantize_linear"
	onnxKernelDynamicQuantizeLinear = "onnx.dynamic_quantize_linear"
	onnxKernelMatMulInteger         = "onnx.matmul_integer"
	onnxKernelQLinearAdd            = "onnx.qlinear_add"
)

// ONNXKernelKind mengklasifikasikan cara executor menjalankan satu operator.
type ONNXKernelKind uint8

const (
	// ONNXKernelCompute menjalankan operator melalui backend compute.
	ONNXKernelCompute ONNXKernelKind = iota + 1
	// ONNXKernelQDQQuantize menjalankan QuantizeLinear secara khusus.
	ONNXKernelQDQQuantize
	// ONNXKernelQDQDequantize menjalankan DequantizeLinear secara khusus.
	ONNXKernelQDQDequantize
	// ONNXKernelQOperator menjalankan QOperator (MatMulInteger, QLinearAdd,
	// DynamicQuantizeLinear) secara khusus dalam Go murni.
	ONNXKernelQOperator
	// ONNXKernelExecutorOp menjalankan operator khusus di dalam executor
	// interop (mis. Gemm, LogSoftmax pada tranche T42.1) tanpa kernel
	// compute backend. Seperti QOperator, jenis ini backend-independen
	// pada negosiasi kapabilitas.
	ONNXKernelExecutorOp
)

// String mengembalikan nama kanonik jenis kernel.
func (k ONNXKernelKind) String() string {
	switch k {
	case ONNXKernelCompute:
		return "compute"
	case ONNXKernelQDQQuantize:
		return "qdq_quantize"
	case ONNXKernelQDQDequantize:
		return "qdq_dequantize"
	case ONNXKernelQOperator:
		return "qoperator"
	case ONNXKernelExecutorOp:
		return "executor"
	default:
		return fmt.Sprintf("onnx_kernel_kind(%d)", uint8(k))
	}
}

// Validate memeriksa jenis kernel dikenal.
func (k ONNXKernelKind) Validate() error {
	switch k {
	case ONNXKernelCompute, ONNXKernelQDQQuantize, ONNXKernelQDQDequantize, ONNXKernelQOperator, ONNXKernelExecutorOp:
		return nil
	default:
		return fmt.Errorf("%w: unknown ONNX kernel kind %d", errs.ErrInvalidArgument, uint8(k))
	}
}

// ONNXShapeRule mengklasifikasikan aturan bentuk output operator.
type ONNXShapeRule uint8

const (
	// ONNXShapeBroadcast: output = broadcast semua input (elemen-wise).
	ONNXShapeBroadcast ONNXShapeRule = iota + 1
	// ONNXShapePreserve: output memiliki bentuk sama dengan input pertama.
	ONNXShapePreserve
	// ONNXShapeMatMulRank2: [M,K] x [K,N] -> [M,N].
	ONNXShapeMatMulRank2
	// ONNXShapeReduceAxes: output mereduksi sumbu yang disebutkan.
	ONNXShapeReduceAxes
	// ONNXShapeDynamicQuantize: output pertama mempertahankan bentuk input;
	// output skala dan titik nol adalah skalar.
	ONNXShapeDynamicQuantize
	// ONNXShapeMatMulInteger: [M,K] x [K,N] -> [M,N] int32.
	ONNXShapeMatMulInteger
	// ONNXShapeQLinearAddBroadcast: output = broadcast input A dan B.
	ONNXShapeQLinearAddBroadcast
	// ONNXShapeMatMul: matmul rank>=2 dengan broadcast dimensi batch:
	// [batch..., M, K] x [batch..., K, N] -> [batch..., M, N].
	ONNXShapeMatMul
	// ONNXShapeTranspose: output adalah permutasi dimensi input menurut
	// atribut perm (default terbalik).
	ONNXShapeTranspose
	// ONNXShapeReshape: output berjumlah elemen sama dengan input dengan
	// bentuk dari tensor shape int64 pada posisi input kedua.
	ONNXShapeReshape
	// ONNXShapeConcat: output adalah penggabungan input-input sepanjang
	// atribut axis (dimensi lain harus sama).
	ONNXShapeConcat
	// ONNXShapeConv: output konvolusi 2D NCHW dari atribut
	// kernel/padding/stride/dilation/group.
	ONNXShapeConv
)

// String mengembalikan nama kanonik aturan bentuk.
func (r ONNXShapeRule) String() string {
	switch r {
	case ONNXShapeBroadcast:
		return "broadcast"
	case ONNXShapePreserve:
		return "preserve"
	case ONNXShapeMatMulRank2:
		return "matmul_rank2"
	case ONNXShapeReduceAxes:
		return "reduce_axes"
	case ONNXShapeDynamicQuantize:
		return "dynamic_quantize"
	case ONNXShapeMatMulInteger:
		return "matmul_integer"
	case ONNXShapeQLinearAddBroadcast:
		return "qlinear_add_broadcast"
	case ONNXShapeMatMul:
		return "matmul"
	case ONNXShapeTranspose:
		return "transpose"
	case ONNXShapeReshape:
		return "reshape"
	case ONNXShapeConcat:
		return "concat"
	case ONNXShapeConv:
		return "conv"
	default:
		return fmt.Sprintf("onnx_shape_rule(%d)", uint8(r))
	}
}

// Validate memeriksa aturan bentuk dikenal.
func (r ONNXShapeRule) Validate() error {
	switch r {
	case ONNXShapeBroadcast, ONNXShapePreserve, ONNXShapeMatMulRank2, ONNXShapeReduceAxes,
		ONNXShapeDynamicQuantize, ONNXShapeMatMulInteger, ONNXShapeQLinearAddBroadcast, ONNXShapeMatMul,
		ONNXShapeTranspose, ONNXShapeReshape, ONNXShapeConcat, ONNXShapeConv:
		return nil
	default:
		return fmt.Errorf("%w: unknown ONNX shape rule %d", errs.ErrInvalidArgument, uint8(r))
	}
}

// ONNXExecutableOp adalah satu entri registry eksekusi tertutup.
type ONNXExecutableOp struct {
	ONNXOp            string         `json:"onnx_op"`
	Domain            string         `json:"domain"`
	MinOpset          int64          `json:"min_opset"`
	MaxOpset          int64          `json:"max_opset"`
	InputDTypes       []dtype.DType  `json:"input_dtypes"`
	OutputDTypes      []dtype.DType  `json:"output_dtypes"`
	AllowedAttributes []string       `json:"allowed_attributes,omitempty"`
	ShapeRule         ONNXShapeRule  `json:"shape_rule"`
	KernelKind        ONNXKernelKind `json:"kernel_kind"`
	ComputeOp         string         `json:"compute_op,omitempty"`
	KernelName        string         `json:"kernel_name,omitempty"`
	Notes             string         `json:"notes,omitempty"`
}

// SupportsOpset melaporkan apakah opset berada dalam rentang entri.
func (op ONNXExecutableOp) SupportsOpset(opset int64) bool {
	return opset >= op.MinOpset && (op.MaxOpset == OpsetOpen || opset <= op.MaxOpset)
}

// SupportsInputDType melaporkan apakah dtype termasuk dalam dtype input.
func (op ONNXExecutableOp) SupportsInputDType(value dtype.DType) bool {
	for _, supported := range op.InputDTypes {
		if supported == value {
			return true
		}
	}
	return false
}

// AllowsAttribute melaporkan apakah nama atribut diizinkan untuk operator.
func (op ONNXExecutableOp) AllowsAttribute(name string) bool {
	for _, allowed := range op.AllowedAttributes {
		if allowed == name {
			return true
		}
	}
	return false
}

func cloneExecutableOp(op ONNXExecutableOp) ONNXExecutableOp {
	op.InputDTypes = append([]dtype.DType(nil), op.InputDTypes...)
	op.OutputDTypes = append([]dtype.DType(nil), op.OutputDTypes...)
	op.AllowedAttributes = append([]string(nil), op.AllowedAttributes...)
	return op
}

// Validate memeriksa satu entri registry.
func (op ONNXExecutableOp) Validate() error {
	if op.ONNXOp == "" {
		return fmt.Errorf("%w: ONNX executable operator name is required", errs.ErrInvalidArgument)
	}
	if op.Domain != onnxDefaultDomain {
		return fmt.Errorf("%w: ONNX executable operator %q domain %q is not the default domain", errs.ErrInvalidArgument, op.ONNXOp, op.Domain)
	}
	if op.MinOpset <= 0 {
		return fmt.Errorf("%w: %s minimum opset must be positive", errs.ErrInvalidArgument, op.ONNXOp)
	}
	if op.MaxOpset != OpsetOpen && op.MaxOpset < op.MinOpset {
		return fmt.Errorf("%w: %s opset range is inverted", errs.ErrInvalidArgument, op.ONNXOp)
	}
	if err := op.KernelKind.Validate(); err != nil {
		return fmt.Errorf("%s kernel kind: %w", op.ONNXOp, err)
	}
	if err := op.ShapeRule.Validate(); err != nil {
		return fmt.Errorf("%s shape rule: %w", op.ONNXOp, err)
	}
	if len(op.InputDTypes) == 0 || len(op.OutputDTypes) == 0 {
		return fmt.Errorf("%w: %s declares no input/output dtypes", errs.ErrInvalidArgument, op.ONNXOp)
	}
	for _, value := range op.InputDTypes {
		if !value.Valid() {
			return fmt.Errorf("%w: %s declares invalid input dtype", errs.ErrUnsupportedDType, op.ONNXOp)
		}
	}
	for _, value := range op.OutputDTypes {
		if !value.Valid() {
			return fmt.Errorf("%w: %s declares invalid output dtype", errs.ErrUnsupportedDType, op.ONNXOp)
		}
	}
	seenAttrs := make(map[string]struct{}, len(op.AllowedAttributes))
	for _, name := range op.AllowedAttributes {
		if _, duplicate := seenAttrs[name]; duplicate {
			return fmt.Errorf("%w: %s repeats allowed attribute %q", errs.ErrInvalidArgument, op.ONNXOp, name)
		}
		seenAttrs[name] = struct{}{}
	}
	if op.KernelKind == ONNXKernelCompute && op.ComputeOp == "" {
		return fmt.Errorf("%w: %s compute kernel requires a compute operation", errs.ErrInvalidArgument, op.ONNXOp)
	}
	if op.KernelKind != ONNXKernelCompute && op.KernelName == "" {
		return fmt.Errorf("%w: %s special kernel requires a kernel name", errs.ErrInvalidArgument, op.ONNXOp)
	}
	return nil
}

var onnxExecutableRegistry = []ONNXExecutableOp{
	// Operasi elemen-wise float melalui backend compute.
	{ONNXOp: "Add", Domain: "", MinOpset: 7, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapeBroadcast, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpAdd},
	{ONNXOp: "Sub", Domain: "", MinOpset: 7, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapeBroadcast, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpSub},
	{ONNXOp: "Mul", Domain: "", MinOpset: 7, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapeBroadcast, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpMul},
	{ONNXOp: "Div", Domain: "", MinOpset: 7, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapeBroadcast, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpDiv},
	{ONNXOp: "Neg", Domain: "", MinOpset: 6, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpNeg},
	{ONNXOp: "Exp", Domain: "", MinOpset: 6, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpExp},
	{ONNXOp: "Log", Domain: "", MinOpset: 6, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpLog},
	{ONNXOp: "Relu", Domain: "", MinOpset: 6, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpReLU, Notes: "eksekusi inferensi memakai kernel compute relu, bukan op autograd nn.relu"},
	{ONNXOp: "Sigmoid", Domain: "", MinOpset: 6, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpSigmoid, Notes: "eksekusi inferensi memakai kernel compute sigmoid"},
	{ONNXOp: "Tanh", Domain: "", MinOpset: 6, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpTanh, Notes: "eksekusi inferensi memakai kernel compute tanh"},
	{ONNXOp: "ReduceSum", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"axes", "keepdims", "noop_with_empty_axes"}, ShapeRule: ONNXShapeReduceAxes, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpSumAxes, Notes: "axes dari input konstan int64 atau atribut axes; keepdims default 0"},
	{ONNXOp: "ReduceMean", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"axes", "keepdims", "noop_with_empty_axes"}, ShapeRule: ONNXShapeReduceAxes, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpMeanAxes, Notes: "axes dari input konstan int64 atau atribut axes; keepdims default 0"},
	{ONNXOp: "Max", Domain: "", MinOpset: 8, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapeBroadcast, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpMax, Notes: "maksimum elemen-wise; subset ini menerima tepat dua input"},
	{ONNXOp: "Min", Domain: "", MinOpset: 8, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapeBroadcast, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpMin, Notes: "minimum elemen-wise; subset ini menerima tepat dua input"},
	{ONNXOp: "ReduceMax", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"axes", "keepdims", "noop_with_empty_axes"}, ShapeRule: ONNXShapeReduceAxes, KernelKind: ONNXKernelExecutorOp, KernelName: "onnx.reduce_max", Notes: "reduksi maksimum atas axes konstan; kernel executor"},
	{ONNXOp: "ReduceMin", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"axes", "keepdims", "noop_with_empty_axes"}, ShapeRule: ONNXShapeReduceAxes, KernelKind: ONNXKernelExecutorOp, KernelName: "onnx.reduce_min", Notes: "reduksi minimum atas axes konstan; kernel executor"},
	{ONNXOp: "MatMul", Domain: "", MinOpset: 9, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, ShapeRule: ONNXShapeMatMul, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpMatMul, Notes: "matmul rank>=2 dengan broadcast batch"},
	// Jalur QDQ.
	{ONNXOp: "QuantizeLinear", Domain: "", MinOpset: 13, MaxOpset: OpsetOpen, InputDTypes: []dtype.DType{dtype.Float32}, OutputDTypes: quantizedDTypes, AllowedAttributes: []string{"axis"}, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelQDQQuantize, KernelName: onnxKernelQuantizeLinear, Notes: "skala skalar atau per-channel sepanjang axis; saturasi ke rentang dtype output"},
	{ONNXOp: "DequantizeLinear", Domain: "", MinOpset: 13, MaxOpset: OpsetOpen, InputDTypes: quantizedDTypes, OutputDTypes: []dtype.DType{dtype.Float32}, AllowedAttributes: []string{"axis"}, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelQDQDequantize, KernelName: onnxKernelDequantizeLinear, Notes: "skala skalar atau per-channel sepanjang axis"},
	// QOperator yang dipilih (setelah perilaku QDQ ditetapkan).
	{ONNXOp: "DynamicQuantizeLinear", Domain: "", MinOpset: 10, MaxOpset: OpsetOpen, InputDTypes: []dtype.DType{dtype.Float32}, OutputDTypes: []dtype.DType{dtype.Uint8, dtype.Float32}, ShapeRule: ONNXShapeDynamicQuantize, KernelKind: ONNXKernelQOperator, KernelName: onnxKernelDynamicQuantizeLinear, Notes: "kuantisasi per-tensor uint8; output skala float32 skalar dan titik nol uint8 skalar"},
	{ONNXOp: "MatMulInteger", Domain: "", MinOpset: 10, MaxOpset: OpsetOpen, InputDTypes: []dtype.DType{dtype.Int8}, OutputDTypes: []dtype.DType{dtype.Int32}, ShapeRule: ONNXShapeMatMulInteger, KernelKind: ONNXKernelQOperator, KernelName: onnxKernelMatMulInteger, Notes: "input rank-2 int8 dengan titik nol skalar opsional; akumulasi int64 diperiksa terhadap rentang int32"},
	{ONNXOp: "QLinearAdd", Domain: "", MinOpset: 10, MaxOpset: OpsetOpen, InputDTypes: quantizedDTypes, OutputDTypes: quantizedDTypes, ShapeRule: ONNXShapeQLinearAddBroadcast, KernelKind: ONNXKernelQOperator, KernelName: onnxKernelQLinearAdd, Notes: "penjumlahan terkuantisasi dengan skala skalar dan titik nol skalar opsional"},
	// Tranche T42.1: operator yang sebelumnya parse-only kini executable.
	// Gemm dan LogSoftmax berjalan sebagai kernel executor; Transpose,
	// Reshape, dan Softmax berjalan melalui kernel compute backend.
	{ONNXOp: "Gemm", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"alpha", "beta", "transA", "transB"}, ShapeRule: ONNXShapeMatMulRank2, KernelKind: ONNXKernelExecutorOp, KernelName: "onnx.gemm", Notes: "rank-2; transA harus 0; alpha/beta float; C broadcast ke [M,N]"},
	{ONNXOp: "Reshape", Domain: "", MinOpset: 13, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"allowzero"}, ShapeRule: ONNXShapeReshape, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpReshape, Notes: "shape dari input int64; allowzero harus 0/absen (0 menyalin dimensi input)"},
	{ONNXOp: "Transpose", Domain: "", MinOpset: 13, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"perm"}, ShapeRule: ONNXShapeTranspose, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpTranspose, Notes: "perm opsional; default membalik urutan sumbu"},
	{ONNXOp: "Softmax", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"axis"}, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpSoftmax, Notes: "axis default -1; stabil numerik di kernel backend"},
	{ONNXOp: "LogSoftmax", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"axis"}, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelExecutorOp, KernelName: "onnx.log_softmax", Notes: "axis default -1; stabil numerik (log-sum-exp)"},
	// Tranche T42.1 kedua: sisa operator matriks kompatibilitas menjadi
	// executable. Concat/Conv melalui kernel compute backend; pool,
	// LayerNorm, dan Gelu sebagai kernel executor.
	{ONNXOp: "Concat", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"axis"}, ShapeRule: ONNXShapeConcat, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpConcat, Notes: "axis wajib; sumbu lain harus sama antar input"},
	{ONNXOp: "Conv", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"auto_pad", "dilations", "group", "kernel_shape", "pads", "strides"}, ShapeRule: ONNXShapeConv, KernelKind: ONNXKernelCompute, ComputeOp: compute.OpConv2D, Notes: "2D NCHW; pads harus simetris per dimensi spasial; auto_pad harus NOTSET; bias opsional ditambah executor setelah kernel"},
	{ONNXOp: "MaxPool", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"ceil_mode", "dilations", "kernel_shape", "pads", "storage_order", "strides"}, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelExecutorOp, KernelName: "onnx.max_pool", Notes: "2D; storage_order harus 0; kernel_shape wajib"},
	{ONNXOp: "AveragePool", Domain: "", MinOpset: 11, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"ceil_mode", "count_include_pad", "dilations", "kernel_shape", "pads", "strides"}, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelExecutorOp, KernelName: "onnx.average_pool", Notes: "2D; count_include_pad harus 0; kernel_shape wajib"},
	{ONNXOp: "LayerNorm", Domain: "", MinOpset: 17, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"axis", "epsilon", "stash_type"}, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelExecutorOp, KernelName: "onnx.layer_norm", Notes: "normalisasi atas axis..akhir (default -1); scale wajib, B opsional; epsilon float default 1e-5; stash_type hanya 1"},
	{ONNXOp: "Gelu", Domain: "", MinOpset: 20, MaxOpset: OpsetOpen, InputDTypes: floatDTypes, OutputDTypes: floatDTypes, AllowedAttributes: []string{"approximate"}, ShapeRule: ONNXShapePreserve, KernelKind: ONNXKernelExecutorOp, KernelName: "onnx.gelu", Notes: "approximate=none saja (erf eksak); varian tanh tidak didukung"},
}

var knownComputeKernelOps = map[string]struct{}{
	compute.OpAdd: {}, compute.OpSub: {}, compute.OpMul: {}, compute.OpDiv: {},
	compute.OpNeg: {}, compute.OpExp: {}, compute.OpLog: {},
	compute.OpReLU: {}, compute.OpSigmoid: {}, compute.OpTanh: {},
	compute.OpSumAxes: {}, compute.OpMeanAxes: {}, compute.OpMatMul: {},
	compute.OpMax: {}, compute.OpMin: {},
	compute.OpTranspose: {}, compute.OpReshape: {}, compute.OpSoftmax: {},
	compute.OpConcat: {}, compute.OpConv2D: {},
}

// ExecutableOperators mengembalikan salinan entri registry eksekusi sehingga
// pemanggil tidak dapat mengubah registry global.
func ExecutableOperators() []ONNXExecutableOp {
	result := make([]ONNXExecutableOp, len(onnxExecutableRegistry))
	for i, entry := range onnxExecutableRegistry {
		result[i] = cloneExecutableOp(entry)
	}
	return result
}

// LookupExecutableOperator mencari entri registry berdasarkan domain, nama
// operator, dan opset. Domain non-default selalu tidak ditemukan (tertutup).
func LookupExecutableOperator(domain, name string, opset int64) (ONNXExecutableOp, bool) {
	if domain != onnxDefaultDomain {
		return ONNXExecutableOp{}, false
	}
	for _, entry := range onnxExecutableRegistry {
		if entry.ONNXOp == name && entry.SupportsOpset(opset) {
			return cloneExecutableOp(entry), true
		}
	}
	return ONNXExecutableOp{}, false
}

// ValidateExecutableOperator memvalidasi kombinasi domain, operator, opset,
// dan dtype input pertama terhadap registry tertutup.
func ValidateExecutableOperator(domain, name string, opset int64, value dtype.DType) error {
	entry, ok := LookupExecutableOperator(domain, name, opset)
	if !ok {
		if domain != onnxDefaultDomain {
			return fmt.Errorf("%w: ONNX domain %q is not executable", errs.ErrUnsupportedOperation, domain)
		}
		return fmt.Errorf("%w: ONNX operator %q at opset %d is not in the closed executable registry", errs.ErrUnsupportedOperation, name, opset)
	}
	if !entry.SupportsInputDType(value) {
		return fmt.Errorf("%w: ONNX operator %q with input dtype %s", errs.ErrUnsupportedDType, name, value)
	}
	return nil
}

func validateExecutableRegistry() error {
	if len(onnxExecutableRegistry) == 0 {
		return fmt.Errorf("%w: executable operator registry is empty", errs.ErrInvalidState)
	}
	seen := make(map[string]struct{}, len(onnxExecutableRegistry))
	for i, entry := range onnxExecutableRegistry {
		if err := entry.Validate(); err != nil {
			return fmt.Errorf("entry %d: %w", i, err)
		}
		key := entry.Domain + "\x00" + entry.ONNXOp
		if _, duplicate := seen[key]; duplicate {
			return fmt.Errorf("%w: duplicate executable ONNX operator %q", errs.ErrInvalidState, entry.ONNXOp)
		}
		seen[key] = struct{}{}
		if entry.KernelKind == ONNXKernelCompute {
			if _, ok := knownComputeKernelOps[entry.ComputeOp]; !ok {
				return fmt.Errorf("%w: unknown compute kernel %q for %q", errs.ErrInvalidState, entry.ComputeOp, entry.ONNXOp)
			}
		}
	}
	return nil
}
