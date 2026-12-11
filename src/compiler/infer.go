// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements dtype/shape inference and error diagnostics.
package compiler

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// InferenceResult holds the inferred dtype and shape for a node output.
type InferenceResult struct {
	DType dtype.DType
	Shape []int64
}

// copyShapePreservingNil menyalin shape sambil mempertahankan perbedaan
// antara nil (belum diketahui) dan slice kosong non-nil (rank-0). Pola
// append(nil, ...) akan mengubah rank-0 menjadi nil.
func copyShapePreservingNil(shape []int64) []int64 {
	if shape == nil {
		return nil
	}
	out := make([]int64, len(shape))
	copy(out, shape)
	return out
}

// InferNodeOutput infers the output dtype/shape for a node based on its op
// type and input values. It returns an error if the inputs are incompatible
// or the op is unknown. This is a pure function: it does not mutate the graph.
func InferNodeOutput(n *Node) (*InferenceResult, error) {
	if n == nil {
		return nil, fmt.Errorf("%w: nil node", errs.ErrInvalidArgument)
	}
	schema, ok := LookupOpSchema(n.Op)
	if !ok || schema.Infer == nil {
		return nil, fmt.Errorf("%w: node %d has unknown op %q", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	return schema.Infer(n)
}

// inferElementwise infers output for elementwise ops: every input must have
// the same dtype, and shapes must be broadcast-compatible (right-aligned;
// dimensions are equal or one of them is 1). The output shape is the
// broadcast result. This rule also applies to fused elementwise chains such
// as fused_add_relu and fused_add_add: their inputs are the original
// elementwise operands. It matches the TASK_4 compute contract for binary
// elementwise kernels, which accept broadcast-compatible inputs and require
// the broadcast shape as output.
func inferElementwise(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) < 2 {
		return nil, fmt.Errorf("%w: node %d op %q expects at least 2 inputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	a := n.Inputs[0]
	if a.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, a.ID)
	}
	if a.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, a.ID)
	}
	result := copyShapePreservingNil(a.Shape)
	for i := 1; i < len(n.Inputs); i++ {
		b := n.Inputs[i]
		if b.DType == dtype.Invalid {
			return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, b.ID)
		}
		if b.Shape == nil {
			return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, b.ID)
		}
		if a.DType != b.DType {
			return nil, fmt.Errorf("%w: node %d op %q input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
		}
		broadcast, err := broadcastIRShape(result, b.Shape)
		if err != nil {
			return nil, fmt.Errorf("%w: node %d op %q input %d: %v", errs.ErrInvalidArgument, n.ID, n.Op, i, err)
		}
		result = broadcast
	}
	return &InferenceResult{
		DType: a.DType,
		Shape: result,
	}, nil
}

// broadcastIRShape computes the right-aligned broadcast of two shapes.
// Dimensions must be equal or one must be 1; missing leading dimensions
// count as 1. The result is overflow-checked before it is returned.
func broadcastIRShape(a, b []int64) ([]int64, error) {
	n := len(a)
	if len(b) > n {
		n = len(b)
	}
	reversed := make([]int64, 0, n)
	for i := 0; i < n; i++ {
		da := int64(1)
		if i < len(a) {
			da = a[len(a)-1-i]
		}
		db := int64(1)
		if i < len(b) {
			db = b[len(b)-1-i]
		}
		switch {
		case da == db:
			reversed = append(reversed, da)
		case da == 1:
			reversed = append(reversed, db)
		case db == 1:
			reversed = append(reversed, da)
		default:
			return nil, fmt.Errorf("input shape mismatch: %v is not broadcast-compatible with %v", a, b)
		}
	}
	out := make([]int64, n)
	for i := 0; i < n; i++ {
		out[i] = reversed[n-1-i]
	}
	if _, err := valueNumel(out); err != nil {
		return nil, fmt.Errorf("broadcast shape %v overflows element count: %v", out, err)
	}
	return out, nil
}

// inferMatMul infers output for (batched) matmul: input A (..., M, K),
// input B (..., K, N) with broadcast-compatible batch dimensions, output
// (broadcastBatch..., M, N). Rank-2 is the unbatched special case.
func inferMatMul(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 2 {
		return nil, fmt.Errorf("%w: node %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	a, b := n.Inputs[0], n.Inputs[1]
	if a.DType == dtype.Invalid || b.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d/%d has unknown dtype", errs.ErrInvalidArgument, n.ID, a.ID, b.ID)
	}
	if a.DType != b.DType {
		return nil, fmt.Errorf("%w: node %d op %q input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
	}
	if len(a.Shape) < 2 || len(b.Shape) < 2 {
		return nil, fmt.Errorf("%w: node %d op %q requires rank>=2 inputs, got %d and %d", errs.ErrInvalidArgument, n.ID, n.Op, len(a.Shape), len(b.Shape))
	}
	kA := a.Shape[len(a.Shape)-1]
	kB := b.Shape[len(b.Shape)-2]
	if kA != kB {
		return nil, fmt.Errorf("%w: node %d op %q inner dimension mismatch: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, kA, kB)
	}
	batch, err := broadcastIRShape(a.Shape[:len(a.Shape)-2], b.Shape[:len(b.Shape)-2])
	if err != nil {
		return nil, fmt.Errorf("%w: node %d op %q batch dimensions: %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	out := make([]int64, 0, len(batch)+2)
	out = append(out, batch...)
	out = append(out, a.Shape[len(a.Shape)-2], b.Shape[len(b.Shape)-1])
	if _, err := valueNumel(out); err != nil {
		return nil, err
	}
	return &InferenceResult{
		DType: a.DType,
		Shape: out,
	}, nil
}

// inferPassThrough infers output for relu: output matches input dtype/shape.
func inferPassThrough(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 1 {
		return nil, fmt.Errorf("%w: node %d op %q expects 1 input, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	in := n.Inputs[0]
	if in.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	if in.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	return &InferenceResult{
		DType: in.DType,
		Shape: copyShapePreservingNil(in.Shape),
	}, nil
}

// inferScalarReduction infers sum/mean over all elements: rank-0 output.
func inferScalarReduction(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 1 {
		return nil, fmt.Errorf("%w: node %d op %q expects 1 input, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	in := n.Inputs[0]
	if in.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	if in.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	return &InferenceResult{DType: in.DType, Shape: []int64{}}, nil
}

// axesReductionShape computes the output shape of an axes reduction.
// Empty axes reduces all dimensions; negative axes count from the end.
func axesReductionShape(inShape []int64, axes []int, keepDims bool) ([]int64, error) {
	rank := len(inShape)
	reduced := make([]bool, rank)
	if len(axes) == 0 {
		for i := range reduced {
			reduced[i] = true
		}
	} else {
		for _, axis := range axes {
			normalized := axis
			if normalized < 0 {
				normalized += rank
			}
			if normalized < 0 || normalized >= rank {
				return nil, fmt.Errorf("reduction axis %d out of range for rank %d", axis, rank)
			}
			if reduced[normalized] {
				return nil, fmt.Errorf("reduction axis %d duplicated", axis)
			}
			reduced[normalized] = true
		}
	}
	out := make([]int64, 0, rank)
	for i, dim := range inShape {
		if reduced[i] {
			if keepDims {
				out = append(out, 1)
			}
			continue
		}
		out = append(out, dim)
	}
	return out, nil
}

// inferAxesReduction infers sum_axes/mean_axes output from axes/keep_dims attrs.
func inferAxesReduction(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 1 {
		return nil, fmt.Errorf("%w: node %d op %q expects 1 input, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	in := n.Inputs[0]
	if in.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	if in.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	axes, _, err := nodeAttrIntSlice(n, AttrAxes)
	if err != nil {
		return nil, fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	keepDims, _, err := nodeAttrBool(n, AttrKeepDims)
	if err != nil {
		return nil, fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	out, err := axesReductionShape(in.Shape, axes, keepDims)
	if err != nil {
		return nil, fmt.Errorf("%w: node %d op %q: %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	return &InferenceResult{DType: in.DType, Shape: out}, nil
}

func transposeShape(inShape []int64, perm []int) ([]int64, error) {
	if len(perm) != len(inShape) {
		return nil, fmt.Errorf("transpose perm %v has length %d for rank %d", perm, len(perm), len(inShape))
	}
	seen := make([]bool, len(inShape))
	out := make([]int64, len(inShape))
	for pos, axis := range perm {
		if axis < 0 || axis >= len(inShape) || seen[axis] {
			return nil, fmt.Errorf("transpose perm %v is not a valid permutation for rank %d", perm, len(inShape))
		}
		seen[axis] = true
		out[pos] = inShape[axis]
	}
	return out, nil
}

// inferTranspose infers output for transpose from the required perm attr.
func inferTranspose(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 1 {
		return nil, fmt.Errorf("%w: node %d op %q expects 1 input, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	in := n.Inputs[0]
	if in.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	if in.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	perm, present, err := nodeAttrIntSlice(n, AttrPerm)
	if err != nil {
		return nil, fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	if !present {
		return nil, fmt.Errorf("%w: node %d op %q requires attr %q", errs.ErrInvalidArgument, n.ID, n.Op, AttrPerm)
	}
	out, err := transposeShape(in.Shape, perm)
	if err != nil {
		return nil, fmt.Errorf("%w: node %d op %q: %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	return &InferenceResult{DType: in.DType, Shape: out}, nil
}

// inferReshape infers output for reshape from the required exact target
// shape attr. Negative dimensions (including -1 inference) are rejected;
// the target element count must equal the input element count.
func inferReshape(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 1 {
		return nil, fmt.Errorf("%w: node %d op %q expects 1 input, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	in := n.Inputs[0]
	if in.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	if in.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	targetInts, present, err := nodeAttrIntSlice(n, AttrShape)
	if err != nil {
		return nil, fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	if !present {
		return nil, fmt.Errorf("%w: node %d op %q requires attr %q", errs.ErrInvalidArgument, n.ID, n.Op, AttrShape)
	}
	target := make([]int64, len(targetInts))
	for i, d := range targetInts {
		if d < 0 {
			return nil, fmt.Errorf("%w: node %d op %q reshape target must not contain negative dimensions (got %d at %d)", errs.ErrInvalidArgument, n.ID, n.Op, d, i)
		}
		target[i] = int64(d)
	}
	want, err := valueNumel(in.Shape)
	if err != nil {
		return nil, err
	}
	got, err := valueNumel(target)
	if err != nil {
		return nil, err
	}
	if got != want {
		return nil, fmt.Errorf("%w: node %d op %q reshape %v (%d elements) does not match input %v (%d elements)", errs.ErrInvalidArgument, n.ID, n.Op, target, got, in.Shape, want)
	}
	return &InferenceResult{DType: in.DType, Shape: target}, nil
}

type convNodeParams struct {
	stride   [2]int64
	padding  [2]int64
	dilation [2]int64
	groups   int64
}

func convParamsFromNode(n *Node) (convNodeParams, error) {
	params := convNodeParams{stride: [2]int64{1, 1}, padding: [2]int64{0, 0}, dilation: [2]int64{1, 1}, groups: 1}
	pair := func(name string, min int64) ([2]int64, error) {
		values, present, err := nodeAttrIntSlice(n, name)
		if err != nil {
			return [2]int64{}, err
		}
		if !present {
			switch name {
			case AttrStride:
				return params.stride, nil
			case AttrPadding:
				return params.padding, nil
			default:
				return params.dilation, nil
			}
		}
		if len(values) != 2 {
			return [2]int64{}, fmt.Errorf("attr %q must have length 2, got %d", name, len(values))
		}
		if int64(values[0]) < min || int64(values[1]) < min {
			return [2]int64{}, fmt.Errorf("attr %q values must be >= %d", name, min)
		}
		return [2]int64{int64(values[0]), int64(values[1])}, nil
	}
	var err error
	if params.stride, err = pair(AttrStride, 1); err != nil {
		return params, err
	}
	if params.padding, err = pair(AttrPadding, 0); err != nil {
		return params, err
	}
	if params.dilation, err = pair(AttrDilation, 1); err != nil {
		return params, err
	}
	if groups, present, err := nodeAttrInt(n, AttrGroups); err != nil {
		return params, err
	} else if present {
		if groups < 1 {
			return params, fmt.Errorf("attr %q must be >= 1, got %d", AttrGroups, groups)
		}
		params.groups = int64(groups)
	}
	return params, nil
}

func convOutSizeIR(inSize, kernelSize, stride, padding, dilation int64) int64 {
	if padding > math.MaxInt64/2 {
		return 0
	}
	if dilation > 0 && kernelSize > 1 && kernelSize-1 > math.MaxInt64/dilation {
		return 0
	}
	effective := inSize + 2*padding - dilation*(kernelSize-1)
	if effective < 1 {
		return 0
	}
	return (effective-1)/stride + 1
}

func convOutputShape(xShape, wShape []int64, params convNodeParams) ([]int64, error) {
	if len(xShape) != 4 || len(wShape) != 4 {
		return nil, fmt.Errorf("conv2d requires rank-4 input and weight, got %d and %d", len(xShape), len(wShape))
	}
	if params.groups < 1 || xShape[1]%params.groups != 0 {
		return nil, fmt.Errorf("conv2d groups %d does not divide input channels %d", params.groups, xShape[1])
	}
	if xShape[1] != wShape[1]*params.groups {
		return nil, fmt.Errorf("conv2d input channels %d != weight channels %d x groups %d", xShape[1], wShape[1], params.groups)
	}
	outH := convOutSizeIR(xShape[2], wShape[2], params.stride[0], params.padding[0], params.dilation[0])
	outW := convOutSizeIR(xShape[3], wShape[3], params.stride[1], params.padding[1], params.dilation[1])
	if outH < 1 || outW < 1 {
		return nil, fmt.Errorf("conv2d kernel does not fit padded input")
	}
	return []int64{xShape[0], wShape[0], outH, outW}, nil
}

// inferConv2D infers NCHW conv2d output shape from stride/padding/dilation/groups attrs.
func inferConv2D(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 2 {
		return nil, fmt.Errorf("%w: node %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	x, w := n.Inputs[0], n.Inputs[1]
	if x.DType == dtype.Invalid || w.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d/%d has unknown dtype", errs.ErrInvalidArgument, n.ID, x.ID, w.ID)
	}
	if x.DType != w.DType {
		return nil, fmt.Errorf("%w: node %d op %q input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, x.DType, w.DType)
	}
	if x.Shape == nil || w.Shape == nil {
		return nil, fmt.Errorf("%w: node %d op %q input has unknown shape", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	params, err := convParamsFromNode(n)
	if err != nil {
		return nil, fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	out, err := convOutputShape(x.Shape, w.Shape, params)
	if err != nil {
		return nil, fmt.Errorf("%w: node %d op %q: %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	if _, err := valueNumel(out); err != nil {
		return nil, err
	}
	return &InferenceResult{DType: x.DType, Shape: out}, nil
}

// inferSoftmax infers softmax output: same dtype/shape as input, with an
// optional axis attr validated against the known rank.
func inferSoftmax(n *Node) (*InferenceResult, error) {
	res, err := inferPassThrough(n)
	if err != nil {
		return nil, err
	}
	axis, present, err := nodeAttrInt(n, AttrAxis)
	if err != nil {
		return nil, fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	if present {
		rank := len(res.Shape)
		normalized := axis
		if normalized < 0 {
			normalized += rank
		}
		if normalized < 0 || normalized >= rank {
			return nil, fmt.Errorf("%w: node %d op %q axis %d out of range for rank %d", errs.ErrInvalidArgument, n.ID, n.Op, axis, rank)
		}
	}
	return res, nil
}

// inferGather infers embedding-style row lookup: input 0 is a rank-2
// float32/float64 table [vocab, dim], input 1 is int64 indices of any
// rank, and the output shape is indices shape followed by the table's
// row dimension, with the table dtype.
func inferGather(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 2 {
		return nil, fmt.Errorf("%w: node %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	table := n.Inputs[0]
	indices := n.Inputs[1]
	if table.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, table.ID)
	}
	if table.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, table.ID)
	}
	if indices.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, indices.ID)
	}
	if indices.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, indices.ID)
	}
	if table.DType != dtype.Float32 && table.DType != dtype.Float64 {
		return nil, fmt.Errorf("%w: node %d op %q table dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, n.ID, n.Op, table.DType)
	}
	if indices.DType != dtype.Int64 {
		return nil, fmt.Errorf("%w: node %d op %q indices dtype %s, want int64", errs.ErrUnsupportedDType, n.ID, n.Op, indices.DType)
	}
	if len(table.Shape) != 2 {
		return nil, fmt.Errorf("%w: node %d op %q table rank %d, want 2", errs.ErrInvalidShape, n.ID, n.Op, len(table.Shape))
	}
	out := make([]int64, 0, len(indices.Shape)+1)
	out = append(out, indices.Shape...)
	out = append(out, table.Shape[1])
	numel := int64(1)
	for _, dim := range out {
		if dim < 0 {
			return nil, fmt.Errorf("%w: node %d op %q has negative output dimension %d", errs.ErrInvalidArgument, n.ID, n.Op, dim)
		}
		if dim > 0 && numel > math.MaxInt64/dim {
			return nil, fmt.Errorf("%w: node %d op %q output element count overflows", errs.ErrShapeOverflow, n.ID, n.Op)
		}
		numel *= dim
	}
	return &InferenceResult{DType: table.DType, Shape: out}, nil
}

func validateGatherOp(n *Node) error {
	_, err := inferGather(n)
	return err
}

// concatAxis menormalisasi attr axis terhadap rank dan memeriksa
// rentangnya. Axis negatif dihitung dari akhir, sama seperti kontrak
// compute normalizeAxis.
func concatAxis(n *Node, rank int) (int, error) {
	axis, present, err := nodeAttrInt(n, AttrAxis)
	if err != nil {
		return 0, fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	if !present {
		return 0, fmt.Errorf("%w: node %d op %q requires attr %q", errs.ErrInvalidArgument, n.ID, n.Op, AttrAxis)
	}
	normalized := axis
	if normalized < 0 {
		normalized += rank
	}
	if normalized < 0 || normalized >= rank {
		return 0, fmt.Errorf("%w: node %d op %q axis %d out of range for rank %d", errs.ErrInvalidArgument, n.ID, n.Op, axis, rank)
	}
	return normalized, nil
}

// concatOutputShape menghitung shape hasil concat dua input yang
// shape-nya diketahui: rank dan semua dimensi selain axis harus sama,
// dimensi axis dijumlahkan dengan pemeriksaan overflow.
func concatOutputShape(n *Node, aShape, bShape []int64) ([]int64, error) {
	if len(aShape) != len(bShape) {
		return nil, fmt.Errorf("%w: node %d op %q input rank mismatch: %d vs %d", errs.ErrInvalidShape, n.ID, n.Op, len(aShape), len(bShape))
	}
	axis, err := concatAxis(n, len(aShape))
	if err != nil {
		return nil, err
	}
	out := make([]int64, len(aShape))
	copy(out, aShape)
	for dim := range aShape {
		if dim == axis {
			continue
		}
		if aShape[dim] != bShape[dim] {
			return nil, fmt.Errorf("%w: node %d op %q dimension %d mismatch: %d vs %d (only axis %d may differ)", errs.ErrInvalidShape, n.ID, n.Op, dim, aShape[dim], bShape[dim], axis)
		}
	}
	if aShape[axis] > 0 && bShape[axis] > math.MaxInt64-aShape[axis] {
		return nil, fmt.Errorf("%w: node %d op %q concat axis dimension overflows", errs.ErrShapeOverflow, n.ID, n.Op)
	}
	out[axis] = aShape[axis] + bShape[axis]
	if _, err := valueNumel(out); err != nil {
		return nil, fmt.Errorf("%w: node %d op %q: %v", errs.ErrShapeOverflow, n.ID, n.Op, err)
	}
	return out, nil
}

// inferConcat infers two-input concatenation along the required axis attr:
// both inputs must share dtype and rank, all dimensions except the axis
// must match, and the axis dimension is summed.
func inferConcat(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 2 {
		return nil, fmt.Errorf("%w: node %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	a, b := n.Inputs[0], n.Inputs[1]
	if a.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, a.ID)
	}
	if b.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, b.ID)
	}
	if a.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, a.ID)
	}
	if b.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, b.ID)
	}
	if a.DType != b.DType {
		return nil, fmt.Errorf("%w: node %d op %q input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
	}
	out, err := concatOutputShape(n, a.Shape, b.Shape)
	if err != nil {
		return nil, err
	}
	return &InferenceResult{DType: a.DType, Shape: out}, nil
}

func validateConcatOp(n *Node) error {
	if len(n.Inputs) != 2 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 2 inputs and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	a, b, out := n.Inputs[0], n.Inputs[1], n.Outputs[0]
	if knownDType(a.DType) && knownDType(b.DType) && a.DType != b.DType {
		return fmt.Errorf("%w: node %d (%s) input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
	}
	if knownDType(out.DType) && knownDType(a.DType) && out.DType != a.DType {
		return fmt.Errorf("%w: node %d (%s) output dtype mismatch: got %v want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, a.DType)
	}
	if !knownShape(a.Shape) || !knownShape(b.Shape) {
		// Rank belum diketahui: rentang axis divalidasi penuh pada
		// inferensi; hanya kehadiran/tipe attr yang ditegakkan di sini.
		_, present, attrErr := nodeAttrInt(n, AttrAxis)
		if attrErr != nil {
			return fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, attrErr)
		}
		if !present {
			return fmt.Errorf("%w: node %d op %q requires attr %q", errs.ErrInvalidArgument, n.ID, n.Op, AttrAxis)
		}
		return nil
	}
	want, err := concatOutputShape(n, a.Shape, b.Shape)
	if err != nil {
		return err
	}
	if knownShape(out.Shape) {
		if len(out.Shape) != len(want) {
			return fmt.Errorf("%w: node %d (%s) output rank mismatch: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, len(out.Shape), len(want))
		}
		for i := range want {
			if out.Shape[i] != want[i] {
				return fmt.Errorf("%w: node %d (%s) output shape mismatch at dim %d: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, i, out.Shape[i], want[i])
			}
		}
	}
	return nil
}

// InferGraph infers the dtype/shape of every node output without mutating g.
// It validates structural/arity contracts, runs inference against a private
// clone, then validates the fully inferred clone with ValidateSemantics. The
// returned map is keyed by the original value IDs. On any error the caller's
// graph is left untouched; use AssignInferredOutputs to commit the result.
func InferGraph(g *Graph) (map[ValueID]*InferenceResult, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.ValidateWithArity(); err != nil {
		return nil, err
	}
	work, err := g.Clone()
	if err != nil {
		return nil, fmt.Errorf("%w: clone graph for inference: %w", errs.ErrInvalidArgument, err)
	}
	results, err := inferGraphInPlace(work)
	if err != nil {
		return nil, err
	}
	if err := work.ValidateSemantics(); err != nil {
		return nil, err
	}
	return results, nil
}

// inferGraphInPlace walks a private graph clone in insertion order and writes
// inferred metadata onto its outputs. Insertion order is topological because
// AddNode only accepts already-registered input values.
func inferGraphInPlace(g *Graph) (map[ValueID]*InferenceResult, error) {
	results := make(map[ValueID]*InferenceResult, g.ValueLen())
	for _, n := range g.Nodes() {
		res, err := InferNodeOutput(n)
		if err != nil {
			return nil, fmt.Errorf("%w: node %d (%s): %w", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}
		for _, out := range n.Outputs {
			out.DType = res.DType
			out.Shape = copyShapePreservingNil(res.Shape)
			results[out.ID] = &InferenceResult{
				DType: res.DType,
				Shape: copyShapePreservingNil(res.Shape),
			}
		}
	}
	return results, nil
}

// AssignInferredOutputs runs InferGraph and commits the inferred dtype/shape
// onto each node's output values. The commit is atomic: inference and semantic
// validation complete before any output metadata is written, so a failed call
// leaves the graph unchanged.
func AssignInferredOutputs(g *Graph) error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	results, err := InferGraph(g)
	if err != nil {
		return err
	}
	// Verify coverage before mutating anything; this cannot fail for a graph
	// that passed inference, but keeps the commit all-or-nothing.
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			if _, ok := results[out.ID]; !ok {
				return fmt.Errorf("%w: node %d output %d has no inference result", errs.ErrInvalidArgument, n.ID, out.ID)
			}
		}
	}
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			res := results[out.ID]
			out.DType = res.DType
			out.Shape = copyShapePreservingNil(res.Shape)
		}
	}
	return nil
}
