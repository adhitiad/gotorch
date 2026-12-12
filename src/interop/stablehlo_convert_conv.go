package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Translasi convolution StableHLO ke ONNX memakai dim_numbers
// eksplisit untuk menurunkan permutasi layout ke NCHW.

func parseShLabels(c *shCursor) ([]string, error) {
	if err := c.expectPunct("["); err != nil {
		return nil, err
	}
	var labels []string
	for {
		if c.acceptPunct("]") {
			return labels, nil
		}
		tok := c.next()
		if tok.kind == shWord || tok.kind == shNumber {
			labels = append(labels, tok.text)
			c.acceptPunct(",")
			continue
		}
		return nil, shInvalid(tok, "expected dimension label, got %s", tok.describe())
	}
}

func shLabelPos(labels []string, want string) int {
	for i, l := range labels {
		if l == want {
			return i
		}
	}
	return -1
}

func permuteShDims(dims []int64, perm []int64) []int64 {
	out := make([]int64, len(perm))
	for i, p := range perm {
		out[i] = dims[p]
	}
	return out
}

type shWindow struct {
	strides   []int64
	pads      [][2]int64
	lhsDilate []int64
	rhsDilate []int64
	reverse   []bool
}

func parseShWindowGroup(group []shTok) (shWindow, error) {
	var w shWindow
	w.strides = []int64{1, 1}
	w.lhsDilate = []int64{1, 1}
	w.rhsDilate = []int64{1, 1}
	c := &shCursor{toks: group}
	for c.peek().kind != shEOF {
		keyTok := c.next()
		if keyTok.kind != shWord {
			return w, shInvalid(keyTok, "expected window key, got %s", keyTok.describe())
		}
		if err := c.expectPunct("="); err != nil {
			return w, err
		}
		switch keyTok.text {
		case "stride":
			vals, err := parseShIntList(c)
			if err != nil {
				return w, err
			}
			w.strides = vals
		case "lhs_dilate":
			vals, err := parseShIntList(c)
			if err != nil {
				return w, err
			}
			w.lhsDilate = vals
		case "rhs_dilate":
			vals, err := parseShIntList(c)
			if err != nil {
				return w, err
			}
			w.rhsDilate = vals
		case "pad":
			if err := c.expectPunct("["); err != nil {
				return w, err
			}
			for !c.acceptPunct("]") {
				if err := c.expectPunct("["); err != nil {
					return w, err
				}
				loTok := c.next()
				if loTok.kind != shNumber {
					return w, shInvalid(loTok, "expected pad begin integer, got %s", loTok.describe())
				}
				c.acceptPunct(",")
				hiTok := c.next()
				if hiTok.kind != shNumber {
					return w, shInvalid(hiTok, "expected pad end integer, got %s", hiTok.describe())
				}
				c.acceptPunct("]")
				lo, err1 := parseShInt(loTok.text)
				hi, err2 := parseShInt(hiTok.text)
				if err1 != nil || err2 != nil {
					return w, shInvalid(loTok, "malformed pad values")
				}
				w.pads = append(w.pads, [2]int64{lo, hi})
				c.acceptPunct(",")
			}
		case "reverse":
			if err := c.expectPunct("["); err != nil {
				return w, err
			}
			for !c.acceptPunct("]") {
				tok := c.next()
				w.reverse = append(w.reverse, tok.isWord("true"))
				c.acceptPunct(",")
			}
		default:
			return w, fmt.Errorf("%w: StableHLO convolution window key %q is outside the subset", errs.ErrUnsupportedOperation, keyTok.text)
		}
		c.acceptPunct(",")
	}
	return w, nil
}

func shGroupCount(props []shTok, key string) int64 {
	for i := 0; i+2 < len(props); i++ {
		if props[i].isWord(key) && props[i+1].isPunct("=") && props[i+2].kind == shNumber {
			v, err := parseShInt(props[i+2].text)
			if err == nil {
				return v
			}
		}
	}
	return 1
}

func (c *shConverter) convertShConvolution(cur *shCursor, scope *shScope, resultSSA string) error {
	if err := cur.expectPunct("("); err != nil {
		return err
	}
	aTok := cur.next()
	if aTok.kind != shValue {
		return shInvalid(aTok, "expected convolution input value, got %s", aTok.describe())
	}
	if err := cur.expectPunct(","); err != nil {
		return err
	}
	bTok := cur.next()
	if bTok.kind != shValue {
		return shInvalid(bTok, "expected convolution kernel value, got %s", bTok.describe())
	}
	if err := cur.expectPunct(")"); err != nil {
		return err
	}
	var inLabels, kerLabels, outLabels []string
	var window shWindow
	haveWindow := false
	for {
		cur.acceptPunct(",")
		if cur.peek().kind != shWord {
			break
		}
		switch cur.peek().text {
		case "dim_numbers":
			cur.next()
			if err := cur.expectPunct("="); err != nil {
				return err
			}
			var err error
			inLabels, err = parseShLabels(cur)
			if err != nil {
				return err
			}
			if err := cur.expectWord("x"); err != nil {
				return err
			}
			kerLabels, err = parseShLabels(cur)
			if err != nil {
				return err
			}
			if cur.next().kind != shArrow {
				return shInvalid(cur.peek(), "expected '->' in convolution dim_numbers")
			}
			outLabels, err = parseShLabels(cur)
			if err != nil {
				return err
			}
		case "window":
			cur.next()
			if err := cur.expectPunct("="); err != nil {
				return err
			}
			group, err := cur.collectGroup("{", "}")
			if err != nil {
				return err
			}
			window, err = parseShWindowGroup(group)
			if err != nil {
				return err
			}
			haveWindow = true
		default:
			return fmt.Errorf("%w: StableHLO convolution attribute %q is outside the subset", errs.ErrUnsupportedOperation, cur.peek().text)
		}
	}
	batchGroup, featureGroup := int64(1), int64(1)
	if cur.peek().isPunct("{") {
		props, err := cur.collectGroup("{", "}")
		if err != nil {
			return err
		}
		batchGroup = shGroupCount(props, "batch_group_count")
		featureGroup = shGroupCount(props, "feature_group_count")
	}
	inTypes, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	if len(inLabels) != 4 || len(kerLabels) != 4 || len(outLabels) != 4 {
		return fmt.Errorf("%w: StableHLO convolution subset requires 2D dimension numbers (rank 4), got %v x %v -> %v", errs.ErrUnsupportedOperation, inLabels, kerLabels, outLabels)
	}
	if batchGroup != 1 || featureGroup != 1 {
		return fmt.Errorf("%w: StableHLO convolution groups batch=%d feature=%d are outside the subset", errs.ErrUnsupportedOperation, batchGroup, featureGroup)
	}
	if !haveWindow {
		window = shWindow{strides: []int64{1, 1}, lhsDilate: []int64{1, 1}, rhsDilate: []int64{1, 1}}
	}
	for _, d := range window.lhsDilate {
		if d != 1 {
			return fmt.Errorf("%w: StableHLO convolution lhs_dilate %v is outside the subset", errs.ErrUnsupportedOperation, window.lhsDilate)
		}
	}
	for _, r := range window.reverse {
		if r {
			return fmt.Errorf("%w: StableHLO transposed convolution (reverse) is outside the subset", errs.ErrUnsupportedOperation)
		}
	}
	if len(window.strides) != 2 || len(window.rhsDilate) != 2 || len(window.pads) != 2 {
		return fmt.Errorf("%w: StableHLO convolution window must have 2 spatial dims (strides %v, dilations %v, pads %v)", errs.ErrUnsupportedOperation, window.strides, window.rhsDilate, window.pads)
	}
	pads := []int64{window.pads[0][0], window.pads[1][0], window.pads[0][1], window.pads[1][1]}
	if pads[0] != pads[2] || pads[1] != pads[3] {
		return fmt.Errorf("%w: StableHLO convolution asymmetric SAME padding %v is outside the subset (executor conv pads must be symmetric)", errs.ErrUnsupportedOperation, window.pads)
	}
	if len(inTypes) != 2 || inTypes[0].Dynamic || inTypes[1].Dynamic || outType.Dynamic {
		return fmt.Errorf("%w: StableHLO convolution membutuhkan tipe statis", errs.ErrUnsupportedOperation)
	}
	inPerm := []int64{int64(shLabelPos(inLabels, "b")), int64(shLabelPos(inLabels, "f")), int64(shLabelPos(inLabels, "0")), int64(shLabelPos(inLabels, "1"))}
	kerPerm := []int64{int64(shLabelPos(kerLabels, "o")), int64(shLabelPos(kerLabels, "i")), int64(shLabelPos(kerLabels, "0")), int64(shLabelPos(kerLabels, "1"))}
	for _, p := range append(append([]int64{}, inPerm...), kerPerm...) {
		if p < 0 {
			return fmt.Errorf("%w: StableHLO convolution dimension numbers %v x %v are malformed", errs.ErrInvalidArgument, inLabels, kerLabels)
		}
	}
	nchwOrder := []string{"b", "f", "0", "1"}
	outPerm := make([]int64, 4)
	for i, l := range outLabels {
		idx := shLabelPos(nchwOrder, l)
		if idx < 0 {
			return fmt.Errorf("%w: StableHLO convolution output label %q is malformed", errs.ErrInvalidArgument, l)
		}
		outPerm[i] = int64(idx)
	}
	resultName := c.valName(scope, resultSSA)
	aName := c.valName(scope, aTok.text)
	bName := c.valName(scope, bTok.text)

	inName := aName
	{
		transposed, err := c.emitShTranspose(aName, inPerm, c.fresh(aName+"__nchw"), shType{Dims: permuteShDims(inTypes[0].Dims, inPerm), Elem: inTypes[0].Elem})
		if err != nil {
			return err
		}
		inName = transposed
	}
	kerName := bName
	if !permIsIdentity(kerPerm) {
		kerOutType := shType{Dims: permuteShDims(inTypes[1].Dims, kerPerm), Elem: inTypes[1].Elem}
		if constTensor, isConst := c.consts[bName]; isConst {
			permInts := make([]int, 4)
			for i, p := range kerPerm {
				permInts[i] = int(p)
			}
			permuted, err := permuteFloatTensor(constTensor, permInts)
			if err == nil {
				c.constOwned = append(c.constOwned, permuted)
				permName := c.fresh(bName + "__nchw")
				if serr := c.model.SetInitializer(permName, permuted); serr != nil {
					return serr
				}
				if rerr := c.recordType(permName, kerOutType); rerr != nil {
					return rerr
				}
				kerName = permName
			} else {
				transposed, terr := c.emitShTranspose(bName, kerPerm, c.fresh(bName+"__nchw"), kerOutType)
				if terr != nil {
					return terr
				}
				kerName = transposed
			}
		} else {
			transposed, terr := c.emitShTranspose(bName, kerPerm, c.fresh(bName+"__nchw"), kerOutType)
			if terr != nil {
				return terr
			}
			kerName = transposed
		}
	}
	attrs := map[string]ONNXAttribute{
		"pads":      {Name: "pads", Kind: ONNXAttributeInts, Ints: pads},
		"strides":   {Name: "strides", Kind: ONNXAttributeInts, Ints: window.strides},
		"dilations": {Name: "dilations", Kind: ONNXAttributeInts, Ints: window.rhsDilate},
	}
	convOutName := resultName
	if !permIsIdentity(outPerm) {
		convOutName = c.fresh(resultName + "__nchw")
	}
	if err := c.emit("Conv", []string{inName, kerName}, attrs, convOutName); err != nil {
		return err
	}
	nchwOutDims := make([]int64, 4)
	for i, l := range nchwOrder {
		nchwOutDims[i] = outType.Dims[shLabelPos(outLabels, l)]
	}
	if err := c.recordType(convOutName, shType{Dims: nchwOutDims, Elem: outType.Elem}); err != nil {
		return err
	}
	if !permIsIdentity(outPerm) {
		_, err := c.emitShTranspose(convOutName, outPerm, resultName, outType)
		return err
	}
	return c.recordType(resultName, outType)
}
