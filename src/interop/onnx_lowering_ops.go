package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Lowering per-operator ONNX -> IR compiler (T42.4). Setiap fungsi lower*
// hanya membangun graf; tidak ada eksekusi di berkas ini. Bentuk output
// dihitung dari dimensi terdeklarasi pada waktu lowering sehingga plan
// compiler selalu memiliki bentuk statis.

type onnxLowerer struct {
	model   *ONNXModel
	opset   int64
	graph   *compiler.Graph
	values  map[string]*compiler.Value
	report  *ONNXLoweringReport
	initial map[string]*tensor.Tensor
}

func (l *onnxLowerer) closeInitializers() {
	for _, value := range l.initial {
		_ = value.Close()
	}
}

func (l *onnxLowerer) initializer(name string) (*tensor.Tensor, bool) {
	if cached, ok := l.initial[name]; ok {
		return cached, true
	}
	value, err := l.model.Initializer(name)
	if err != nil {
		return nil, false
	}
	l.initial[name] = value
	return value, true
}

func (l *onnxLowerer) addPlaceholder(info ONNXValueInfo) error {
	if info.DType != dtype.Float32 && info.DType != dtype.Float64 {
		return fmt.Errorf("%w: ONNX input %q dtype %s not supported by compiler lowering (float32/float64 only)", errs.ErrUnsupportedOperation, info.Name, info.DType)
	}
	if !info.ShapeKnown {
		return fmt.Errorf("%w: ONNX input %q has no declared static shape for compiler lowering", errs.ErrUnsupportedOperation, info.Name)
	}
	for _, dim := range info.Shape {
		if dim < 0 {
			return fmt.Errorf("%w: ONNX input %q has dynamic dimension %d for compiler lowering", errs.ErrUnsupportedOperation, info.Name, dim)
		}
	}
	value, err := l.graph.AddValue(info.DType, info.Shape)
	if err != nil {
		return err
	}
	l.values[info.Name] = value
	l.report.ValueMapping[info.Name] = int64(value.ID)
	return nil
}

// loweringFloat64Values membaca tensor float/F16/BF16 sebagai []float64
// beserta dtype aslinya.
func loweringFloat64Values(t *tensor.Tensor) ([]float64, dtype.DType, error) {
	metadata, err := t.Metadata()
	if err != nil {
		return nil, dtype.Invalid, err
	}
	switch metadata.DType() {
	case dtype.Float32:
		raw, err := tensor.Read[float32](t)
		if err != nil {
			return nil, dtype.Invalid, err
		}
		values := make([]float64, len(raw))
		for i, v := range raw {
			values[i] = float64(v)
		}
		return values, dtype.Float32, nil
	case dtype.Float64:
		values, err := tensor.Read[float64](t)
		if err != nil {
			return nil, dtype.Invalid, err
		}
		return values, dtype.Float64, nil
	case dtype.Float16, dtype.BFloat16:
		converted, err := quantization.ConvertTensorToFloat32(t)
		if err != nil {
			return nil, dtype.Invalid, err
		}
		defer converted.Close()
		raw, err := tensor.Read[float32](converted)
		if err != nil {
			return nil, dtype.Invalid, err
		}
		values := make([]float64, len(raw))
		for i, v := range raw {
			values[i] = float64(v)
		}
		return values, metadata.DType(), nil
	default:
		return nil, dtype.Invalid, fmt.Errorf("%w: dtype %s cannot be a compiler constant (float32/float64/float16/bfloat16 only)", errs.ErrUnsupportedDType, metadata.DType())
	}
}

func (l *onnxLowerer) addConstantWithShape(dt dtype.DType, dims []int64, values []float64) (*compiler.Value, error) {
	node, err := l.graph.AddNode(compiler.OpConstant)
	if err != nil {
		return nil, err
	}
	out := node.Outputs[0]
	out.DType = dt
	out.Shape = append([]int64(nil), dims...)
	if err := l.graph.SetConstantValue(out.ID, values); err != nil {
		return nil, err
	}
	return out, nil
}

func (l *onnxLowerer) scalarConstant(dt dtype.DType, value float64) (*compiler.Value, error) {
	return l.addConstantWithShape(dt, []int64{1}, []float64{value})
}

func (l *onnxLowerer) constantForInitializer(name string) (*compiler.Value, error) {
	if existing, ok := l.values[name]; ok {
		return existing, nil
	}
	init, present := l.initializer(name)
	if !present {
		return nil, fmt.Errorf("%w: ONNX value %q is neither a graph input nor an initializer", errs.ErrInvalidArgument, name)
	}
	values, dt, err := loweringFloat64Values(init)
	if err != nil {
		return nil, err
	}
	metadata, err := init.Metadata()
	if err != nil {
		return nil, err
	}
	out, err := l.addConstantWithShape(dt, metadata.Shape().Dims(), values)
	if err != nil {
		return nil, err
	}
	l.values[name] = out
	l.report.ValueMapping[name] = int64(out.ID)
	return out, nil
}

func (l *onnxLowerer) resolveInput(name string) (*compiler.Value, error) {
	if value, ok := l.values[name]; ok {
		return value, nil
	}
	if _, isInit := l.initializer(name); isInit {
		return l.constantForInitializer(name)
	}
	return nil, fmt.Errorf("%w: ONNX value %q is not produced by an earlier node or declared input", errs.ErrInvalidArgument, name)
}

func (l *onnxLowerer) newOutput(node ONNXNode, op compiler.OpType, attrs compiler.NodeAttrs, inputs []*compiler.Value, dt dtype.DType, dims []int64) (*compiler.Value, error) {
	compiled, err := l.graph.AddNodeWithAttrs(op, attrs, inputs...)
	if err != nil {
		return nil, err
	}
	out := compiled.Outputs[0]
	out.DType = dt
	out.Shape = append([]int64(nil), dims...)
	key := node.Name
	if key == "" {
		key = fmt.Sprintf("node-%d", compiled.ID)
	}
	l.report.NodeMapping[key] = fmt.Sprint(int64(compiled.ID))
	for _, name := range node.Outputs {
		l.values[name] = out
		l.report.ValueMapping[name] = int64(out.ID)
	}
	return out, nil
}

func (l *onnxLowerer) lowerNode(node *ONNXNode) error {
	l.report.LoweredOps = append(l.report.LoweredOps, node.OpType)
	var err error
	switch node.OpType {
	case "Identity":
		err = l.lowerIdentity(node)
	case "Add", "Sub", "Mul", "Div":
		err = l.lowerBinary(node)
	case "Neg":
		err = l.lowerNeg(node)
	case "Exp", "Log", "Relu", "Sigmoid", "Tanh":
		err = l.lowerUnary(node)
	case "MatMul":
		err = l.lowerMatMul(node)
	case "ReduceSum", "ReduceMean":
		err = l.lowerReduce(node)
	case "Transpose":
		err = l.lowerTranspose(node)
	case "Reshape":
		err = l.lowerReshape(node)
	case "Softmax":
		err = l.lowerSoftmax(node, false)
	case "LogSoftmax":
		err = l.lowerSoftmax(node, true)
	case "Gemm":
		err = l.lowerGemm(node)
	case "Concat":
		err = l.lowerConcat(node)
	case "Conv":
		err = l.lowerConv(node)
	default:
		err = fmt.Errorf("%w: operator %q has no compiler lowering", errs.ErrUnsupportedOperation, node.OpType)
	}
	if err != nil {
		return fmt.Errorf("node %q (%s): %w", node.Name, node.OpType, err)
	}
	return nil
}

func (l *onnxLowerer) resolveInputs(node *ONNXNode) ([]*compiler.Value, error) {
	values := make([]*compiler.Value, len(node.Inputs))
	for i, name := range node.Inputs {
		if name == "" {
			continue
		}
		value, err := l.resolveInput(name)
		if err != nil {
			return nil, err
		}
		values[i] = value
	}
	return values, nil
}

func (l *onnxLowerer) lowerIdentity(node *ONNXNode) error {
	if len(node.Inputs) != 1 || len(node.Outputs) != 1 {
		return fmt.Errorf("%w: Identity membutuhkan tepat satu input dan output", errs.ErrInvalidArgument)
	}
	source, err := l.resolveInput(node.Inputs[0])
	if err != nil {
		return err
	}
	l.values[node.Outputs[0]] = source
	l.report.ValueMapping[node.Outputs[0]] = int64(source.ID)
	return nil
}

func lowerBroadcastDims(a, b []int64) ([]int64, error) {
	sa, err := shape.New(a...)
	if err != nil {
		return nil, err
	}
	sb, err := shape.New(b...)
	if err != nil {
		return nil, err
	}
	out, err := tensor.BroadcastShapes(sa, sb)
	if err != nil {
		return nil, err
	}
	return out.Dims(), nil
}

func (l *onnxLowerer) lowerBinary(node *ONNXNode) error {
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 2 || inputs[0] == nil || inputs[1] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan dua input", errs.ErrInvalidArgument, node.OpType)
	}
	if inputs[0].DType != inputs[1].DType {
		return fmt.Errorf("%w: operator %q input dtypes %s dan %s tidak cocok", errs.ErrUnsupportedDType, node.OpType, inputs[0].DType, inputs[1].DType)
	}
	outDims, err := lowerBroadcastDims(inputs[0].Shape, inputs[1].Shape)
	if err != nil {
		return err
	}
	op := compiler.OpType(node.OpType)
	switch node.OpType {
	case "Add":
		op = compiler.OpAdd
	case "Sub":
		op = compiler.OpSub
	case "Mul":
		op = compiler.OpMul
	case "Div":
		op = compiler.OpDiv
	}
	_, err = l.newOutput(*node, op, nil, inputs, inputs[0].DType, outDims)
	return err
}

func (l *onnxLowerer) lowerNeg(node *ONNXNode) error {
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 1 || inputs[0] == nil {
		return fmt.Errorf("%w: Neg membutuhkan satu input", errs.ErrInvalidArgument)
	}
	negOne, err := l.scalarConstant(inputs[0].DType, -1)
	if err != nil {
		return err
	}
	_, err = l.newOutput(*node, compiler.OpMul, nil, []*compiler.Value{inputs[0], negOne}, inputs[0].DType, inputs[0].Shape)
	return err
}

func (l *onnxLowerer) lowerUnary(node *ONNXNode) error {
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 1 || inputs[0] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan satu input", errs.ErrInvalidArgument, node.OpType)
	}
	var op compiler.OpType
	switch node.OpType {
	case "Exp":
		op = compiler.OpExp
	case "Log":
		op = compiler.OpLog
	case "Relu":
		op = compiler.OpRelu
	case "Sigmoid":
		op = compiler.OpSigmoid
	case "Tanh":
		op = compiler.OpTanh
	}
	_, err = l.newOutput(*node, op, nil, inputs, inputs[0].DType, inputs[0].Shape)
	return err
}

func (l *onnxLowerer) lowerMatMul(node *ONNXNode) error {
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 2 || inputs[0] == nil || inputs[1] == nil {
		return fmt.Errorf("%w: MatMul membutuhkan dua input", errs.ErrInvalidArgument)
	}
	if inputs[0].DType != inputs[1].DType {
		return fmt.Errorf("%w: MatMul input dtypes %s dan %s tidak cocok", errs.ErrUnsupportedDType, inputs[0].DType, inputs[1].DType)
	}
	outDims, err := matMulBroadcastDims(inputs[0].Shape, inputs[1].Shape)
	if err != nil {
		return err
	}
	_, err = l.newOutput(*node, compiler.OpMatMul, nil, inputs, inputs[0].DType, outDims)
	return err
}
