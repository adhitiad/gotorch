package interop

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Dispatch dan translasi operator StableHLO subset T42.3 ke ONNX.
// Operasi di luar subset gagal eksplisit dengan nama operator sebelum
// eksekusi apa pun terjadi (konversi mendahului eksekusi).

func (c *shConverter) convertOp(cur *shCursor, scope *shScope, resultSSA string, opName string, depth int) error {
	switch opName {
	case "call":
		return c.convertCall(cur, scope, resultSSA, depth)
	case "stablehlo.constant":
		return c.convertShConstant(cur, scope, resultSSA)
	case "stablehlo.add", "stablehlo.subtract", "stablehlo.multiply", "stablehlo.divide", "stablehlo.maximum", "stablehlo.minimum":
		return c.convertShBinary(cur, scope, resultSSA, opName)
	case "stablehlo.exponential", "stablehlo.log", "stablehlo.tanh", "stablehlo.sqrt", "stablehlo.negate":
		return c.convertShUnary(cur, scope, resultSSA, opName)
	case "stablehlo.dot_general":
		return c.convertShDotGeneral(cur, scope, resultSSA)
	case "stablehlo.broadcast_in_dim":
		return c.convertShBroadcast(cur, scope, resultSSA)
	case "stablehlo.reshape":
		return c.convertShReshape(cur, scope, resultSSA)
	case "stablehlo.transpose":
		return c.convertShTranspose(cur, scope, resultSSA)
	case "stablehlo.concatenate":
		return c.convertShConcat(cur, scope, resultSSA)
	case "stablehlo.reduce":
		return c.convertShReduce(cur, scope, resultSSA)
	case "stablehlo.convolution":
		return c.convertShConvolution(cur, scope, resultSSA)
	case "stablehlo.reduce_window":
		return c.convertShReduceWindow(cur, scope, resultSSA)
	default:
		return fmt.Errorf("%w: StableHLO operator %q is outside the T42.3 subset", errs.ErrUnsupportedOperation, opName)
	}
}

func (c *shConverter) convertShConstant(cur *shCursor, scope *shScope, resultSSA string) error {
	nums, hexText, isHex, err := parseDenseValues(cur)
	if err != nil {
		return err
	}
	if err := cur.expectPunct(":"); err != nil {
		return err
	}
	typ, err := parseShType(cur)
	if err != nil {
		return err
	}
	value, err := buildShConstantTensor(typ, nums, hexText, isHex, c.limits)
	if err != nil {
		return err
	}
	name := c.valName(scope, resultSSA)
	c.constOwned = append(c.constOwned, value)
	if err := c.model.SetInitializer(name, value); err != nil {
		return err
	}
	c.consts[name] = value
	if len(typ.Dims) == 0 {
		if meta, merr := value.Metadata(); merr == nil {
			switch meta.DType() {
			case dtype.Float32:
				if vals, rerr := tensor.Read[float32](value); rerr == nil && len(vals) == 1 {
					c.scalarVal[name] = float64(vals[0])
				}
			case dtype.Float64:
				if vals, rerr := tensor.Read[float64](value); rerr == nil && len(vals) == 1 {
					c.scalarVal[name] = vals[0]
				}
			}
		}
	}
	return c.recordType(name, typ)
}

var shBinaryONNX = map[string]string{
	"stablehlo.add":      "Add",
	"stablehlo.subtract": "Sub",
	"stablehlo.multiply": "Mul",
	"stablehlo.divide":   "Div",
	"stablehlo.maximum":  "Max",
	"stablehlo.minimum":  "Min",
}

func (c *shConverter) convertShBinary(cur *shCursor, scope *shScope, resultSSA string, opName string) error {
	operands, err := parseShValueOperands(cur)
	if err != nil {
		return err
	}
	if len(operands) != 2 {
		return fmt.Errorf("%w: StableHLO %s membutuhkan dua operand, dapat %d", errs.ErrInvalidArgument, opName, len(operands))
	}
	_, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	resultName := c.valName(scope, resultSSA)
	if err := c.emit(shBinaryONNX[opName], []string{c.valName(scope, operands[0]), c.valName(scope, operands[1])}, nil, resultName); err != nil {
		return err
	}
	return c.recordType(resultName, outType)
}

var shUnaryONNX = map[string]string{
	"stablehlo.exponential": "Exp",
	"stablehlo.log":         "Log",
	"stablehlo.tanh":        "Tanh",
	"stablehlo.sqrt":        "Sqrt",
	"stablehlo.negate":      "Neg",
}

func (c *shConverter) convertShUnary(cur *shCursor, scope *shScope, resultSSA string, opName string) error {
	operands, err := parseShValueOperands(cur)
	if err != nil {
		return err
	}
	if len(operands) != 1 {
		return fmt.Errorf("%w: StableHLO %s membutuhkan satu operand, dapat %d", errs.ErrInvalidArgument, opName, len(operands))
	}
	_, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	resultName := c.valName(scope, resultSSA)
	if err := c.emit(shUnaryONNX[opName], []string{c.valName(scope, operands[0])}, nil, resultName); err != nil {
		return err
	}
	return c.recordType(resultName, outType)
}

func equalShDims(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func permIsIdentity(perm []int64) bool {
	for i, p := range perm {
		if p != int64(i) {
			return false
		}
	}
	return true
}

// emitShTranspose memancarkan node Transpose bila perm non-identitas;
// bila identitas, nilai operand dialiaskan ke outName tanpa node.
func (c *shConverter) emitShTranspose(operandName string, perm []int64, outName string, outType shType) (string, error) {
	if permIsIdentity(perm) {
		if outName != operandName {
			c.valueAlias[outName] = operandName
		}
		if err := c.recordType(outName, outType); err != nil {
			return "", err
		}
		return operandName, nil
	}
	attrs := map[string]ONNXAttribute{"perm": {Name: "perm", Kind: ONNXAttributeInts, Ints: append([]int64(nil), perm...)}}
	if err := c.emit("Transpose", []string{operandName}, attrs, outName); err != nil {
		return "", err
	}
	if err := c.recordType(outName, outType); err != nil {
		return "", err
	}
	return outName, nil
}

func (c *shConverter) convertShTranspose(cur *shCursor, scope *shScope, resultSSA string) error {
	operands, err := parseShValueOperands(cur)
	if err != nil {
		return err
	}
	if len(operands) != 1 {
		return fmt.Errorf("%w: StableHLO transpose membutuhkan satu operand", errs.ErrInvalidArgument)
	}
	var perm []int64
	if cur.acceptWord("dims") {
		if err := cur.expectPunct("="); err != nil {
			return err
		}
		perm, err = parseShIntList(cur)
		if err != nil {
			return err
		}
	}
	_, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	if perm == nil {
		rank := len(outType.Dims)
		perm = make([]int64, rank)
		for i := range perm {
			perm[i] = int64(rank - 1 - i)
		}
	}
	resultName := c.valName(scope, resultSSA)
	_, err = c.emitShTranspose(c.valName(scope, operands[0]), perm, resultName, outType)
	return err
}

func (c *shConverter) convertShConcat(cur *shCursor, scope *shScope, resultSSA string) error {
	operands, err := parseShValueOperands(cur)
	if err != nil {
		return err
	}
	if len(operands) == 0 {
		return fmt.Errorf("%w: StableHLO concatenate membutuhkan sekurang-kurangnya satu operand", errs.ErrInvalidArgument)
	}
	if err := cur.expectWord("dim"); err != nil {
		return err
	}
	if err := cur.expectPunct("="); err != nil {
		return err
	}
	axisTok := cur.next()
	if axisTok.kind != shNumber {
		return shInvalid(axisTok, "expected concatenate dim integer, got %s", axisTok.describe())
	}
	axis, err := parseShInt(axisTok.text)
	if err != nil {
		return shInvalid(axisTok, "malformed concatenate dim %q", axisTok.text)
	}
	inTypes, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	rank := int64(len(outType.Dims))
	if rank == 0 {
		return fmt.Errorf("%w: StableHLO concatenate pada skalar tidak valid", errs.ErrInvalidArgument)
	}
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return fmt.Errorf("%w: StableHLO concatenate dim %d di luar rank %d", errs.ErrInvalidArgument, axis, rank)
	}
	_ = inTypes
	inputs := make([]string, len(operands))
	for i, op := range operands {
		inputs[i] = c.valName(scope, op)
	}
	resultName := c.valName(scope, resultSSA)
	attrs := map[string]ONNXAttribute{"axis": {Name: "axis", Kind: ONNXAttributeInt, Int: axis}}
	if err := c.emit("Concat", inputs, attrs, resultName); err != nil {
		return err
	}
	return c.recordType(resultName, outType)
}

func (c *shConverter) convertShReduce(cur *shCursor, scope *shScope, resultSSA string) error {
	if err := cur.expectPunct("("); err != nil {
		return err
	}
	dataTok := cur.next()
	if dataTok.kind != shValue {
		return shInvalid(dataTok, "expected reduce data value, got %s", dataTok.describe())
	}
	if err := cur.expectWord("init"); err != nil {
		return err
	}
	if err := cur.expectPunct(":"); err != nil {
		return err
	}
	initTok := cur.next()
	if initTok.kind != shValue {
		return shInvalid(initTok, "expected reduce init value, got %s", initTok.describe())
	}
	if err := cur.expectPunct(")"); err != nil {
		return err
	}
	if err := cur.expectWord("applies"); err != nil {
		return err
	}
	reducerTok := cur.next()
	if reducerTok.kind != shWord {
		return shInvalid(reducerTok, "expected reducer op name, got %s", reducerTok.describe())
	}
	if err := cur.expectWord("across"); err != nil {
		return err
	}
	if err := cur.expectWord("dimensions"); err != nil {
		return err
	}
	if err := cur.expectPunct("="); err != nil {
		return err
	}
	dims, err := parseShIntList(cur)
	if err != nil {
		return err
	}
	inTypes, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	var onnxOp string
	var wantInit float64
	var wantDesc string
	switch reducerTok.text {
	case "stablehlo.add":
		onnxOp, wantInit, wantDesc = "ReduceSum", 0, "0"
	case "stablehlo.maximum":
		onnxOp, wantInit, wantDesc = "ReduceMax", math.Inf(-1), "-inf"
	case "stablehlo.minimum":
		onnxOp, wantInit, wantDesc = "ReduceMin", math.Inf(1), "+inf"
	default:
		return fmt.Errorf("%w: StableHLO reduce applies %s is outside the subset", errs.ErrUnsupportedOperation, reducerTok.text)
	}
	initName := c.valName(scope, initTok.text)
	initVal, isScalar := c.scalarVal[initName]
	if !isScalar {
		return fmt.Errorf("%w: StableHLO reduce init must be a float scalar constant", errs.ErrUnsupportedOperation)
	}
	initOK := initVal == wantInit || (math.IsInf(wantInit, -1) && math.IsInf(initVal, -1)) || (math.IsInf(wantInit, 1) && math.IsInf(initVal, 1))
	if !initOK {
		return fmt.Errorf("%w: StableHLO reduce %s requires scalar init %s, got %v", errs.ErrUnsupportedOperation, reducerTok.text, wantDesc, initVal)
	}
	if len(inTypes) != 2 {
		return fmt.Errorf("%w: StableHLO reduce signature must have data and scalar types", errs.ErrInvalidArgument)
	}
	dataDT, err := inTypes[0].dtype()
	if err != nil {
		return err
	}
	if dataDT != dtype.Float32 && dataDT != dtype.Float64 {
		return fmt.Errorf("%w: StableHLO reduce on dtype %s is outside the float subset", errs.ErrUnsupportedOperation, dataDT)
	}
	axesName, err := c.makeInt64Const(dims, int64(len(dims)))
	if err != nil {
		return err
	}
	resultName := c.valName(scope, resultSSA)
	if err := c.emit(onnxOp, []string{c.valName(scope, dataTok.text), axesName}, nil, resultName); err != nil {
		return err
	}
	return c.recordType(resultName, outType)
}
