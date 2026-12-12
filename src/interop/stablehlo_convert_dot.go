package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

func parseShDimsPair(c *shCursor) ([]int64, []int64, error) {
	lhs, err := parseShIntList(c)
	if err != nil {
		return nil, nil, err
	}
	if err := c.expectWord("x"); err != nil {
		return nil, nil, err
	}
	rhs, err := parseShIntList(c)
	if err != nil {
		return nil, nil, err
	}
	return lhs, rhs, nil
}

func (c *shConverter) convertShDotGeneral(cur *shCursor, scope *shScope, resultSSA string) error {
	operands, err := parseShValueOperands(cur)
	if err != nil {
		return err
	}
	if len(operands) != 2 {
		return fmt.Errorf("%w: StableHLO dot_general membutuhkan dua operand, dapat %d", errs.ErrInvalidArgument, len(operands))
	}
	var contractingL, contractingR, batchingL, batchingR []int64
	for {
		cur.acceptPunct(",")
		if cur.peek().kind != shWord {
			break
		}
		switch cur.peek().text {
		case "contracting_dims":
			cur.next()
			if err := cur.expectPunct("="); err != nil {
				return err
			}
			contractingL, contractingR, err = parseShDimsPair(cur)
			if err != nil {
				return err
			}
		case "batching_dims":
			cur.next()
			if err := cur.expectPunct("="); err != nil {
				return err
			}
			batchingL, batchingR, err = parseShDimsPair(cur)
			if err != nil {
				return err
			}
		case "precision":
			cur.next()
			if err := cur.expectPunct("="); err != nil {
				return err
			}
			if err := cur.skipGroup("[", "]"); err != nil {
				return err
			}
		default:
			return fmt.Errorf("%w: StableHLO dot_general attribute %q is outside the subset", errs.ErrUnsupportedOperation, cur.peek().text)
		}
	}
	inTypes, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	if len(inTypes) != 2 || inTypes[0].Dynamic || inTypes[1].Dynamic {
		return fmt.Errorf("%w: StableHLO dot_general membutuhkan dua tipe statis", errs.ErrUnsupportedOperation)
	}
	aDims, bDims := inTypes[0].Dims, inTypes[1].Dims
	k := len(batchingL)
	if len(batchingL) != len(batchingR) || len(contractingL) != len(contractingR) || len(contractingL) == 0 {
		return fmt.Errorf("%w: StableHLO dot_general dimension numbers are malformed", errs.ErrInvalidArgument)
	}
	for i := 0; i < k; i++ {
		if batchingL[i] != int64(i) || batchingR[i] != int64(i) {
			return fmt.Errorf("%w: StableHLO dot_general batching dims %v x %v must be the leading identity prefix in this subset", errs.ErrUnsupportedOperation, batchingL, batchingR)
		}
		if aDims[i] != bDims[i] && aDims[i] != 1 && bDims[i] != 1 {
			return fmt.Errorf("%w: StableHLO dot_general batch dims %v and %v are incompatible", errs.ErrInvalidArgument, aDims, bDims)
		}
	}
	if len(aDims) < k+len(contractingL) || len(bDims) < k+len(contractingR) {
		return fmt.Errorf("%w: StableHLO dot_general contracting dims exceed operand ranks", errs.ErrInvalidArgument)
	}
	for j, cl := range contractingL {
		wantL := int64(len(aDims) - len(contractingL) + j)
		wantR := int64(k + j)
		if cl != wantL || contractingR[j] != wantR {
			return fmt.Errorf("%w: StableHLO dot_general contracting dims %v x %v must be the trailing/leading matrix dims in this subset", errs.ErrUnsupportedOperation, contractingL, contractingR)
		}
		if aDims[cl] != bDims[contractingR[j]] {
			return fmt.Errorf("%w: StableHLO dot_general contracting sizes differ (%v vs %v)", errs.ErrInvalidArgument, aDims, bDims)
		}
	}
	freeL := len(aDims) - k - len(contractingL)
	freeR := len(bDims) - k - len(contractingR)
	if freeL != 1 || freeR != 1 {
		return fmt.Errorf("%w: StableHLO dot_general subset requires exactly one free dimension per operand (got %d and %d)", errs.ErrUnsupportedOperation, freeL, freeR)
	}
	resultName := c.valName(scope, resultSSA)
	if err := c.emit("MatMul", []string{c.valName(scope, operands[0]), c.valName(scope, operands[1])}, nil, resultName); err != nil {
		return err
	}
	return c.recordType(resultName, outType)
}

func (c *shConverter) convertShBroadcast(cur *shCursor, scope *shScope, resultSSA string) error {
	operands, err := parseShValueOperands(cur)
	if err != nil {
		return err
	}
	if len(operands) != 1 {
		return fmt.Errorf("%w: StableHLO broadcast_in_dim membutuhkan satu operand", errs.ErrInvalidArgument)
	}
	if err := cur.expectWord("dims"); err != nil {
		return err
	}
	if err := cur.expectPunct("="); err != nil {
		return err
	}
	dimsAt, err := parseShIntList(cur)
	if err != nil {
		return err
	}
	inTypes, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	if len(inTypes) != 1 || inTypes[0].Dynamic || outType.Dynamic {
		return fmt.Errorf("%w: StableHLO broadcast_in_dim membutuhkan tipe statis", errs.ErrUnsupportedOperation)
	}
	inDims := inTypes[0].Dims
	outDims := outType.Dims
	if len(dimsAt) != len(inDims) {
		return fmt.Errorf("%w: StableHLO broadcast_in_dim dims %v do not match operand rank %d", errs.ErrInvalidArgument, dimsAt, len(inDims))
	}
	interShape := make([]int64, len(outDims))
	for i := range interShape {
		interShape[i] = 1
	}
	seen := make(map[int64]bool)
	for pos, at := range dimsAt {
		if at < 0 || at >= int64(len(outDims)) || seen[at] {
			return fmt.Errorf("%w: StableHLO broadcast_in_dim dims %v are invalid for result shape %v", errs.ErrInvalidArgument, dimsAt, outDims)
		}
		seen[at] = true
		interShape[at] = inDims[pos]
	}
	resultName := c.valName(scope, resultSSA)
	operandName := c.valName(scope, operands[0])
	identity := len(dimsAt) == len(outDims)
	if identity {
		for i, at := range dimsAt {
			if at != int64(i) {
				identity = false
				break
			}
		}
	}
	if identity && equalShDims(interShape, inDims) && equalShDims(outDims, inDims) {
		c.valueAlias[resultName] = operandName
		return c.recordType(resultName, outType)
	}
	curName := operandName
	if !equalShDims(interShape, inDims) {
		shapeName, err := c.makeInt64Const(interShape, int64(len(interShape)))
		if err != nil {
			return err
		}
		bcName := c.fresh(resultName + "__bc")
		if err := c.emit("Reshape", []string{curName, shapeName}, nil, bcName); err != nil {
			return err
		}
		if err := c.recordType(bcName, shType{Dims: interShape, Elem: inTypes[0].Elem}); err != nil {
			return err
		}
		curName = bcName
	}
	dt, err := inTypes[0].dtype()
	if err != nil {
		return err
	}
	onesName, err := c.makeOnes(dt, outDims)
	if err != nil {
		return err
	}
	if err := c.recordType(onesName, shType{Dims: outDims, Elem: inTypes[0].Elem}); err != nil {
		return err
	}
	if err := c.emit("Mul", []string{curName, onesName}, nil, resultName); err != nil {
		return err
	}
	return c.recordType(resultName, outType)
}

func (c *shConverter) convertShReshape(cur *shCursor, scope *shScope, resultSSA string) error {
	operands, err := parseShValueOperands(cur)
	if err != nil {
		return err
	}
	if len(operands) != 1 {
		return fmt.Errorf("%w: StableHLO reshape membutuhkan satu operand", errs.ErrInvalidArgument)
	}
	_, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	if outType.Dynamic {
		return fmt.Errorf("%w: StableHLO reshape dengan bentuk hasil dinamis tidak didukung", errs.ErrUnsupportedOperation)
	}
	shapeName, err := c.makeInt64Const(outType.Dims, int64(len(outType.Dims)))
	if err != nil {
		return err
	}
	resultName := c.valName(scope, resultSSA)
	if err := c.emit("Reshape", []string{c.valName(scope, operands[0]), shapeName}, nil, resultName); err != nil {
		return err
	}
	return c.recordType(resultName, outType)
}
