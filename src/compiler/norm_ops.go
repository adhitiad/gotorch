package compiler

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// layerNormEpsilon membaca dan memvalidasi attr epsilon normalisasi: wajib
// ada, bertipe float64, positif, dan finite. Nilai tidak valid ditolak
// sebelum graph dapat dieksekusi.
func layerNormEpsilon(n *Node) (float64, error) {
	if n == nil {
		return 0, fmt.Errorf("%w: nil node", errs.ErrInvalidArgument)
	}
	raw, present := n.Attrs[AttrEpsilon]
	if !present {
		return 0, fmt.Errorf("%w: node %d (%s) requires attr %q", errs.ErrInvalidArgument, n.ID, n.Op, AttrEpsilon)
	}
	epsilon, ok := raw.(float64)
	if !ok {
		return 0, fmt.Errorf("%w: node %d (%s) attr %q must be float64, got %T", errs.ErrInvalidArgument, n.ID, n.Op, AttrEpsilon, raw)
	}
	if math.IsNaN(epsilon) || math.IsInf(epsilon, 0) || epsilon <= 0 {
		return 0, fmt.Errorf("%w: node %d (%s) attr %q=%g must be positive and finite", errs.ErrInvalidArgument, n.ID, n.Op, AttrEpsilon, epsilon)
	}
	return epsilon, nil
}

// normShapeEqual membandingkan dua shape metametadata apa adanya.
func normShapeEqual(a, b []int64) bool {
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

// checkNormParamsShape memeriksa gamma/beta rank-1 dengan panjang sama
// dengan fitur terakhir x bila shape keduanya diketahui.
func checkNormParamsShape(n *Node, features int64, params ...*Value) error {
	for i, param := range params {
		if param == nil || !knownShape(param.Shape) {
			continue
		}
		if len(param.Shape) != 1 || param.Shape[0] != features {
			return fmt.Errorf("%w: node %d (%s) parameter %d shape %v, want rank-1 [%d]", errs.ErrInvalidArgument, n.ID, n.Op, i+1, param.Shape, features)
		}
	}
	return nil
}

// inferLayerNorm menginfer layer_norm(x, gamma, beta): dtype x, shape x.
func inferLayerNorm(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 3 {
		return nil, fmt.Errorf("%w: node %d op %q expects 3 inputs (x, gamma, beta), got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	x, gamma, beta := n.Inputs[0], n.Inputs[1], n.Inputs[2]
	if x == nil || gamma == nil || beta == nil {
		return nil, fmt.Errorf("%w: node %d op %q has nil input", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	if x.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, x.ID)
	}
	for i, param := range []*Value{gamma, beta} {
		if param.DType != dtype.Invalid && param.DType != x.DType {
			return nil, fmt.Errorf("%w: node %d op %q parameter %d dtype %v differs from input dtype %v", errs.ErrInvalidArgument, n.ID, n.Op, i+1, param.DType, x.DType)
		}
	}
	if x.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, x.ID)
	}
	if len(x.Shape) == 0 {
		return nil, fmt.Errorf("%w: node %d op %q requires rank >= 1 input", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	if err := checkNormParamsShape(n, x.Shape[len(x.Shape)-1], gamma, beta); err != nil {
		return nil, err
	}
	return &InferenceResult{DType: x.DType, Shape: copyShapePreservingNil(x.Shape)}, nil
}

// validateLayerNormOp memvalidasi kontrak layer_norm: 3 input x/gamma/beta,
// 1 output, gamma/beta rank-1 sepanjang fitur terakhir x, dtype sama, output
// berbentuk x, dan epsilon positif finite.
func validateLayerNormOp(n *Node) error {
	if len(n.Inputs) != 3 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 3 inputs and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	x, gamma, beta, out := n.Inputs[0], n.Inputs[1], n.Inputs[2], n.Outputs[0]
	if x == nil || gamma == nil || beta == nil || out == nil {
		return fmt.Errorf("%w: node %d (%s) has nil input or output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	for i, param := range []*Value{gamma, beta} {
		if knownDType(x.DType) && knownDType(param.DType) && param.DType != x.DType {
			return fmt.Errorf("%w: node %d (%s) parameter %d dtype %v differs from input dtype %v", errs.ErrInvalidArgument, n.ID, n.Op, i+1, param.DType, x.DType)
		}
	}
	if knownDType(out.DType) && knownDType(x.DType) && out.DType != x.DType {
		return fmt.Errorf("%w: node %d (%s) output dtype %v differs from input dtype %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, x.DType)
	}
	if knownShape(x.Shape) {
		if len(x.Shape) == 0 {
			return fmt.Errorf("%w: node %d (%s) requires rank >= 1 input", errs.ErrInvalidArgument, n.ID, n.Op)
		}
		if err := checkNormParamsShape(n, x.Shape[len(x.Shape)-1], gamma, beta); err != nil {
			return err
		}
		if knownShape(out.Shape) && !normShapeEqual(out.Shape, x.Shape) {
			return fmt.Errorf("%w: node %d (%s) output shape %v differs from input shape %v", errs.ErrInvalidArgument, n.ID, n.Op, out.Shape, x.Shape)
		}
	}
	_, err := layerNormEpsilon(n)
	return err
}

// inferFusedLayerNormMatMul menginfer fused_layer_norm_matmul(x, gamma, beta, w):
// normalisasi atas fitur terakhir x lalu matmul dengan w rank-2.
func inferFusedLayerNormMatMul(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 4 {
		return nil, fmt.Errorf("%w: node %d op %q expects 4 inputs (x, gamma, beta, weight), got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	x, gamma, beta, w := n.Inputs[0], n.Inputs[1], n.Inputs[2], n.Inputs[3]
	if x == nil || gamma == nil || beta == nil || w == nil {
		return nil, fmt.Errorf("%w: node %d op %q has nil input", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	if x.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, x.ID)
	}
	for i, param := range []*Value{gamma, beta, w} {
		if param.DType != dtype.Invalid && param.DType != x.DType {
			return nil, fmt.Errorf("%w: node %d op %q input %d dtype %v differs from input 0 dtype %v", errs.ErrInvalidArgument, n.ID, n.Op, i+1, param.DType, x.DType)
		}
	}
	if x.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, x.ID)
	}
	if len(x.Shape) < 2 {
		return nil, fmt.Errorf("%w: node %d op %q requires rank >= 2 input, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(x.Shape))
	}
	if w.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, w.ID)
	}
	if len(w.Shape) != 2 {
		return nil, fmt.Errorf("%w: node %d op %q requires rank-2 weight, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(w.Shape))
	}
	features := x.Shape[len(x.Shape)-1]
	if w.Shape[0] != features {
		return nil, fmt.Errorf("%w: node %d op %q weight first dimension %d differs from features %d", errs.ErrInvalidArgument, n.ID, n.Op, w.Shape[0], features)
	}
	if err := checkNormParamsShape(n, features, gamma, beta); err != nil {
		return nil, err
	}
	out := make([]int64, 0, len(x.Shape))
	out = append(out, x.Shape[:len(x.Shape)-1]...)
	out = append(out, w.Shape[1])
	return &InferenceResult{DType: x.DType, Shape: out}, nil
}

// validateFusedLayerNormMatMulOp memvalidasi kontrak fused_layer_norm_matmul:
// 4 input x/gamma/beta/weight, 1 output, x dan weight rank-2, fitur cocok,
// output [baris, keluar], dtype sama, dan epsilon positif finite.
func validateFusedLayerNormMatMulOp(n *Node) error {
	if len(n.Inputs) != 4 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 4 inputs and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	x, gamma, beta, w, out := n.Inputs[0], n.Inputs[1], n.Inputs[2], n.Inputs[3], n.Outputs[0]
	if x == nil || gamma == nil || beta == nil || w == nil || out == nil {
		return fmt.Errorf("%w: node %d (%s) has nil input or output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	for i, param := range []*Value{gamma, beta, w} {
		if knownDType(x.DType) && knownDType(param.DType) && param.DType != x.DType {
			return fmt.Errorf("%w: node %d (%s) input %d dtype %v differs from input 0 dtype %v", errs.ErrInvalidArgument, n.ID, n.Op, i+1, param.DType, x.DType)
		}
	}
	if knownDType(out.DType) && knownDType(x.DType) && out.DType != x.DType {
		return fmt.Errorf("%w: node %d (%s) output dtype %v differs from input 0 dtype %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, x.DType)
	}
	if knownShape(x.Shape) && len(x.Shape) != 2 {
		return fmt.Errorf("%w: node %d (%s) requires rank-2 input, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(x.Shape))
	}
	if knownShape(w.Shape) && len(w.Shape) != 2 {
		return fmt.Errorf("%w: node %d (%s) requires rank-2 weight, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(w.Shape))
	}
	if knownShape(x.Shape) {
		features := x.Shape[1]
		if err := checkNormParamsShape(n, features, gamma, beta); err != nil {
			return err
		}
		if knownShape(w.Shape) && w.Shape[0] != features {
			return fmt.Errorf("%w: node %d (%s) weight first dimension %d differs from features %d", errs.ErrInvalidArgument, n.ID, n.Op, w.Shape[0], features)
		}
		if knownShape(w.Shape) && knownShape(out.Shape) {
			want := []int64{x.Shape[0], w.Shape[1]}
			if !normShapeEqual(out.Shape, want) {
				return fmt.Errorf("%w: node %d (%s) output shape %v, want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.Shape, want)
			}
		}
	}
	_, err := layerNormEpsilon(n)
	return err
}
