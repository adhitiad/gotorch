package interop

import (
	"fmt"
	"math"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

func collectShArrayInts(c *shCursor) ([]int64, error) {
	if err := c.expectWord("array"); err != nil {
		return nil, err
	}
	if err := c.expectPunct("<"); err != nil {
		return nil, err
	}
	var out []int64
	for {
		tok := c.next()
		if tok.isPunct(">") {
			return out, nil
		}
		if tok.kind == shEOF {
			return nil, shInvalid(tok, "unterminated array attribute")
		}
		if tok.kind == shNumber {
			v, err := parseShInt(tok.text)
			if err != nil {
				return nil, shInvalid(tok, "malformed array integer %q", tok.text)
			}
			out = append(out, v)
		}
	}
}

func (c *shConverter) convertShReduceWindow(cur *shCursor, scope *shScope, resultSSA string) error {
	if err := cur.expectPunct("("); err != nil {
		return err
	}
	dataTok := cur.next()
	if dataTok.kind != shValue {
		return shInvalid(dataTok, "expected reduce_window data value, got %s", dataTok.describe())
	}
	if err := cur.expectPunct(","); err != nil {
		return err
	}
	initTok := cur.next()
	if initTok.kind != shValue {
		return shInvalid(initTok, "expected reduce_window init value, got %s", initTok.describe())
	}
	if err := cur.expectPunct(")"); err != nil {
		return err
	}
	if err := cur.expectPunct("<"); err != nil {
		return err
	}
	props, err := cur.collectGroup("{", "}")
	if err != nil {
		return err
	}
	if err := cur.expectPunct(">"); err != nil {
		return err
	}
	// Props diurai dengan kursor kedua atas irisan token grup.
	pc := &shCursor{toks: props}
	var windowDims, windowStrides, windowDilations, baseDilations, padding []int64
	for pc.peek().kind != shEOF {
		pc.acceptPunct(",")
		if pc.peek().kind == shEOF {
			break
		}
		keyTok := pc.next()
		if keyTok.kind != shWord {
			return shInvalid(keyTok, "expected reduce_window property, got %s", keyTok.describe())
		}
		if err := pc.expectPunct("="); err != nil {
			return err
		}
		switch keyTok.text {
		case "window_dimensions":
			windowDims, err = collectShArrayInts(pc)
		case "window_strides":
			windowStrides, err = collectShArrayInts(pc)
		case "window_dilations":
			windowDilations, err = collectShArrayInts(pc)
		case "base_dilations":
			baseDilations, err = collectShArrayInts(pc)
		case "padding":
			var nums []string
			nums, _, _, err = parseDenseValues(pc)
			if err == nil {
				if err = pc.expectPunct(":"); err == nil {
					var ptype shType
					ptype, err = parseShType(pc)
					if err == nil {
						expected := int64(1)
						overflow := false
						for _, d := range ptype.Dims {
							if d < 0 {
								overflow = true
								break
							}
							expected *= d
						}
						if overflow {
							return fmt.Errorf("%w: StableHLO reduce_window padding type is dynamic", errs.ErrUnsupportedOperation)
						}
						if int64(len(nums)) == 1 && expected > 1 {
							for int64(len(nums)) < expected {
								nums = append(nums, nums[0])
							}
						}
						padding = make([]int64, len(nums))
						for i, s := range nums {
							padding[i], err = parseShInt(s)
							if err != nil {
								return shInvalid(keyTok, "malformed padding integer %q", s)
							}
						}
						if int64(len(padding)) != expected {
							return fmt.Errorf("%w: StableHLO reduce_window padding has %d values, want %d", errs.ErrInvalidArgument, len(padding), expected)
						}
					}
				}
			}
		default:
			return fmt.Errorf("%w: StableHLO reduce_window property %q is outside the subset", errs.ErrUnsupportedOperation, keyTok.text)
		}
		if err != nil {
			return err
		}
	}
	if err := cur.expectPunct("("); err != nil {
		return err
	}
	region, err := cur.collectGroup("{", "}")
	if err != nil {
		return err
	}
	if err := cur.expectPunct(")"); err != nil {
		return err
	}
	inTypes, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	// Reducer: tepat satu op assignment stablehlo.* di dalam region.
	reducer := ""
	assignments := 0
	for i := 0; i+2 < len(region); i++ {
		if region[i].kind == shValue && region[i+1].isPunct("=") && region[i+2].kind == shWord && strings.HasPrefix(region[i+2].text, "stablehlo.") {
			assignments++
			if reducer == "" {
				reducer = region[i+2].text
			}
		}
	}
	if assignments != 1 || reducer != "stablehlo.maximum" {
		return fmt.Errorf("%w: StableHLO reduce_window reducer %q (assignments %d) is outside the MaxPool subset", errs.ErrUnsupportedOperation, reducer, assignments)
	}
	initName := c.valName(scope, initTok.text)
	initVal, isScalar := c.scalarVal[initName]
	if !isScalar || !math.IsInf(initVal, -1) {
		return fmt.Errorf("%w: StableHLO reduce_window MaxPool subset requires scalar -inf init constant", errs.ErrUnsupportedOperation)
	}
	if len(inTypes) != 2 || len(inTypes[0].Dims) != 4 || inTypes[0].Dynamic || outType.Dynamic {
		return fmt.Errorf("%w: StableHLO reduce_window subset requires rank-4 static tensors", errs.ErrUnsupportedOperation)
	}
	if len(windowDims) != 4 || len(windowStrides) != 4 {
		return fmt.Errorf("%w: StableHLO reduce_window window dims/strides must be rank-4, got %v/%v", errs.ErrUnsupportedOperation, windowDims, windowStrides)
	}
	if windowDims[0] != 1 || windowDims[3] != 1 || windowStrides[0] != 1 || windowStrides[3] != 1 {
		return fmt.Errorf("%w: StableHLO reduce_window subset pools only the spatial dims of NHWC rank-4, got window %v strides %v", errs.ErrUnsupportedOperation, windowDims, windowStrides)
	}
	if len(windowDilations) == 0 {
		windowDilations = []int64{1, 1, 1, 1}
	}
	if len(baseDilations) == 0 {
		baseDilations = []int64{1, 1, 1, 1}
	}
	for _, d := range baseDilations {
		if d != 1 {
			return fmt.Errorf("%w: StableHLO reduce_window base_dilations %v are outside the subset", errs.ErrUnsupportedOperation, baseDilations)
		}
	}
	if len(windowDilations) != 4 || windowDilations[0] != 1 || windowDilations[3] != 1 {
		return fmt.Errorf("%w: StableHLO reduce_window window_dilations %v are outside the subset", errs.ErrUnsupportedOperation, windowDilations)
	}
	if len(padding) != 8 {
		return fmt.Errorf("%w: StableHLO reduce_window padding must have 8 values for rank 4, got %v", errs.ErrUnsupportedOperation, padding)
	}
	resultName := c.valName(scope, resultSSA)
	dataName := c.valName(scope, dataTok.text)
	inDims := inTypes[0].Dims
	nchwIn, err := c.emitShTranspose(dataName, []int64{0, 3, 1, 2}, c.fresh(resultName+"__in"),
		shType{Dims: []int64{inDims[0], inDims[3], inDims[1], inDims[2]}, Elem: inTypes[0].Elem})
	if err != nil {
		return err
	}
	// emitShTranspose dapat mengembalikan operand asli bila identitas;
	// untuk permutasi NHWC->NCHW rank-4 ia selalu bukan identitas.
	poolName := c.fresh(resultName + "__pool")
	attrs := map[string]ONNXAttribute{
		"kernel_shape": {Name: "kernel_shape", Kind: ONNXAttributeInts, Ints: []int64{windowDims[1], windowDims[2]}},
		"strides":      {Name: "strides", Kind: ONNXAttributeInts, Ints: []int64{windowStrides[1], windowStrides[2]}},
		"dilations":    {Name: "dilations", Kind: ONNXAttributeInts, Ints: []int64{windowDilations[1], windowDilations[2]}},
		"pads":         {Name: "pads", Kind: ONNXAttributeInts, Ints: []int64{padding[2], padding[4], padding[3], padding[5]}},
	}
	if err := c.emit("MaxPool", []string{nchwIn}, attrs, poolName); err != nil {
		return err
	}
	poolType := shType{Dims: []int64{outType.Dims[0], outType.Dims[3], outType.Dims[1], outType.Dims[2]}, Elem: outType.Elem}
	if err := c.recordType(poolName, poolType); err != nil {
		return err
	}
	_, err = c.emitShTranspose(poolName, []int64{0, 2, 3, 1}, resultName, outType)
	return err
}
