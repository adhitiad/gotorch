package interop

import (
	"context"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ONNXLoweringOptions mengontrol RunCompiledONNX.
type ONNXLoweringOptions struct {
	// AllowExecutorFallback mengizinkan fallback eksplisit ke
	// ONNXExecutor ketika lowering gagal karena operator di luar subset
	// compiler. Tanpa opsi ini kegagalan lowering adalah error akhir.
	// Fallback selalu dilaporkan pada ONNXLoweringReport.
	AllowExecutorFallback bool
	// FallbackBackend adalah backend untuk ONNXExecutor pada jalur
	// fallback. Nil berarti backend referensi Pure Go internal.
	FallbackBackend compute.Backend
	// Registry adalah registry compute untuk sesi compiler. Nil berarti
	// registry CPU default milik sesi (dibuat dan ditutup sesi).
	Registry *compute.Registry
}

// ONNXLoweringReport mencatat hasil lowering yang deterministik: operator
// yang terlowering, operator yang tidak terdukung subset compiler, dan
// apakah fallback executor dipakai beserta alasannya.
type ONNXLoweringReport struct {
	LoweredOps     []string          `json:"lowered_ops"`
	UnsupportedOps []string          `json:"unsupported_ops"`
	FallbackUsed   bool              `json:"fallback_used"`
	FallbackReason string            `json:"fallback_reason,omitempty"`
	NodeMapping    map[string]string `json:"node_mapping,omitempty"`
	ValueMapping   map[string]int64  `json:"value_mapping,omitempty"`
	// OutputIDs memetakan nama output graf ONNX ke ValueID nilai output
	// node OpOutput compiler (kunci hasil Session.Run).
	OutputIDs map[string]int64 `json:"output_ids,omitempty"`
}

// LowerONNXModel menurunkan graf ONNX yang sudah tervalidasi ke IR compiler
// kanonik (src/compiler) tanpa mengeksekusi apa pun. Pemetaan deterministik:
// input graf menjadi placeholder sesuai urutan deklarasi, initializer
// float menjadi konstanta graph (snapshot nilai), dan setiap node ONNX
// menurunkan satu node compiler — kecuali dekomposisi Gemm/LogSoftmax/Neg
// yang menurunkan rangkaian node terdokumentasi di onnx_lowering_ops.go.
// Operator di luar subset compiler (QDQ/QOperator, pool, LayerNorm, Gelu)
// atau bentuk dinamis menghasilkan error ErrUnsupportedOperation sebelum
// graf apa pun dieksekusi, dengan daftar UnsupportedOps terurut pada report.
func LowerONNXModel(model *ONNXModel) (*compiler.Graph, *ONNXLoweringReport, error) {
	report := &ONNXLoweringReport{
		NodeMapping:  make(map[string]string),
		ValueMapping: make(map[string]int64),
		OutputIDs:    make(map[string]int64),
	}
	if model == nil {
		return nil, report, fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	opset, ok := model.Opset(onnxDefaultDomain)
	if !ok {
		return nil, report, fmt.Errorf("%w: ONNX graph has no default-domain opset import", errs.ErrInvalidSerialization)
	}
	// Prescan: kumpulkan operator yang tidak dapat dilower sebelum
	// membangun graf apa pun (diagnostik deterministik, gagal di muka).
	unsupported := map[string]struct{}{}
	for _, node := range model.NodesCopy() {
		if node.OpType == "Identity" {
			continue
		}
		if _, ok := LookupExecutableOperator(node.Domain, node.OpType, opset); !ok {
			unsupported[node.OpType] = struct{}{}
			continue
		}
		if !onnxOpLowerable(node.OpType) {
			unsupported[node.OpType] = struct{}{}
		}
	}
	if len(unsupported) > 0 {
		for op := range unsupported {
			report.UnsupportedOps = append(report.UnsupportedOps, op)
		}
		sort.Strings(report.UnsupportedOps)
		return nil, report, fmt.Errorf("%w: ONNX operators not supported by compiler lowering: %v (set AllowExecutorFallback to run via ONNXExecutor)", errs.ErrUnsupportedOperation, report.UnsupportedOps)
	}

	lowerer := &onnxLowerer{
		model:   model,
		opset:   opset,
		graph:   compiler.NewGraph(model.Name),
		values:  make(map[string]*compiler.Value),
		report:  report,
		initial: make(map[string]*tensor.Tensor),
	}
	defer lowerer.closeInitializers()
	// Placeholder input dalam urutan deklarasi (deterministik).
	for _, info := range model.InputsCopy() {
		if err := lowerer.addPlaceholder(info); err != nil {
			return nil, report, err
		}
	}
	for _, node := range model.NodesCopy() {
		if err := lowerer.lowerNode(&node); err != nil {
			return nil, report, err
		}
	}
	// Marker output eksplisit: Session.Run hanya mengembalikan nilai
	// output node OpOutput, jadi setiap output graf dibungkus satu node.
	for _, info := range model.OutputsCopy() {
		source, ok := lowerer.values[info.Name]
		if !ok || source == nil {
			return nil, report, fmt.Errorf("%w: ONNX graph output %q is not produced by any node", errs.ErrInvalidState, info.Name)
		}
		outNode, err := lowerer.graph.AddNode(compiler.OpOutput, source)
		if err != nil {
			return nil, report, err
		}
		report.OutputIDs[info.Name] = int64(outNode.Outputs[0].ID)
	}
	if err := lowerer.graph.Validate(); err != nil {
		return nil, report, fmt.Errorf("lowered compiler graph: %w", err)
	}
	sort.Strings(report.LoweredOps)
	return lowerer.graph, report, nil
}

func onnxOpLowerable(op string) bool {
	switch op {
	case "Add", "Sub", "Mul", "Div", "Neg", "Exp", "Log", "Relu", "Sigmoid", "Tanh",
		"MatMul", "ReduceSum", "ReduceMean", "Transpose", "Reshape", "Softmax",
		"LogSoftmax", "Gemm", "Concat", "Conv":
		return true
	default:
		return false
	}
}

// RunCompiledONNX mengeksekusi model ONNX lewat IR compiler: menurunkan
// graf, mengompilasi sesi, dan menjalankan placeholder input dari inputs
// (kunci nama input graf ONNX). Output yang dikembalikan dimiliki pemanggil
// (wajib ditutup); tensor input adalah borrowed dan tidak pernah ditutup
// fungsi ini. Bila lowering gagal dan AllowExecutorFallback false, error
// dikembalikan sebelum eksekusi apa pun. Bila fallback diizinkan, model
// dijalankan lewat ONNXExecutor dan report mencatat FallbackUsed beserta
// alasannya — fallback tidak pernah diam-diam.
func RunCompiledONNX(ctx context.Context, model *ONNXModel, inputs map[string]*tensor.Tensor, opts ONNXLoweringOptions) (map[string]*tensor.Tensor, *ONNXLoweringReport, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	graph, report, err := LowerONNXModel(model)
	if err != nil {
		if !opts.AllowExecutorFallback {
			return nil, report, err
		}
		report.FallbackUsed = true
		report.FallbackReason = err.Error()
		backend := opts.FallbackBackend
		if backend == nil {
			backend = compute.NewReferenceCPUBackend()
		}
		executor, execErr := NewONNXExecutor(model, backend)
		if execErr != nil {
			return nil, report, execErr
		}
		defer executor.Close()
		outputs, runErr := executor.Run(ctx, inputs)
		if runErr != nil {
			return nil, report, runErr
		}
		return outputs, report, nil
	}

	// Periksa semua input graf tersedia sebelum kompilasi/eksekusi.
	runInputs := make(map[compiler.ValueID]any)
	for _, info := range model.InputsCopy() {
		id, ok := report.ValueMapping[info.Name]
		if !ok {
			return nil, report, fmt.Errorf("%w: lowered graph has no placeholder for input %q", errs.ErrInvalidState, info.Name)
		}
		value, present := inputs[info.Name]
		if !present || value == nil {
			return nil, report, fmt.Errorf("%w: missing required input %q", errs.ErrInvalidArgument, info.Name)
		}
		runInputs[compiler.ValueID(id)] = value
	}

	session := compiler.NewSession(compiler.SessionConfig{Registry: opts.Registry})
	if err := session.Start(ctx); err != nil {
		return nil, report, err
	}
	defer session.Close()
	compiled, err := session.Compile(ctx, graph)
	if err != nil {
		return nil, report, fmt.Errorf("compile lowered ONNX graph: %w", err)
	}
	rawOutputs, _, err := session.Run(ctx, compiled, runInputs)
	if err != nil {
		return nil, report, err
	}

	outputs := make(map[string]*tensor.Tensor)
	claimed := make(map[compiler.ValueID]bool)
	for _, info := range model.OutputsCopy() {
		id, ok := report.OutputIDs[info.Name]
		if !ok {
			closeLoweredOutputs(rawOutputs, claimed)
			return nil, report, fmt.Errorf("%w: lowered graph has no output marker for %q", errs.ErrInvalidState, info.Name)
		}
		valueID := compiler.ValueID(id)
		value, present := rawOutputs[valueID]
		if !present || value == nil {
			closeLoweredOutputs(rawOutputs, claimed)
			return nil, report, fmt.Errorf("%w: compiled graph produced no output for %q", errs.ErrInvalidState, info.Name)
		}
		outputs[info.Name] = value
		claimed[valueID] = true
	}
	closeLoweredOutputs(rawOutputs, claimed)
	return outputs, report, nil
}

func closeLoweredOutputs(outputs map[compiler.ValueID]*tensor.Tensor, claimed map[compiler.ValueID]bool) {
	for id, value := range outputs {
		if !claimed[id] {
			_ = value.Close()
		}
	}
}
