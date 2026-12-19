package compiler

// fusedNodeAttrs membangun atribut node hasil fusion: daftar op asal plus
// atribut semantik yang harus diwarisi agar hasil fused identik dengan
// dekomposisinya. Saat ini pola layer_norm+matmul membawa epsilon numerik
// dari node layer_norm pertama.
func fusedNodeAttrs(fused OpType, n1, n2 *Node) map[string]any {
	attrs := map[string]any{"fused_ops": []OpType{n1.Op, n2.Op}}
	if fused == OpType(FusedLayerNormMatMul) {
		if epsilon, ok := n1.Attrs[AttrEpsilon]; ok {
			attrs[AttrEpsilon] = epsilon
		}
	}
	return attrs
}

// checkLayerNormMatMulShape menegakkan kontrak shape pola layer_norm+matmul:
// layer_norm(x, gamma, beta) dengan x rank-2 [baris, fitur], gamma/beta rank-1
// [fitur], lalu matmul(normed, bobot) dengan bobot rank-2 [fitur, keluar].
// Metadata yang belum diketahui tidak menggagalkan pemeriksaan; kontrak
// lengkap tetap divalidasi schema saat inference/validasi IR.
func checkLayerNormMatMulShape(n1, n2 *Node) (bool, string) {
	if n1 == nil || n2 == nil || len(n1.Inputs) != 3 || len(n2.Inputs) != 2 || len(n1.Outputs) != 1 {
		return false, "layer_norm+matmul requires 3 layer_norm inputs, 2 matmul inputs, and one layer_norm output"
	}
	x, gamma, beta := n1.Inputs[0], n1.Inputs[1], n1.Inputs[2]
	w := n2.Inputs[1]
	// Nilai internal harus menjadi input pertama matmul; kernel fused
	// menghitung normed @ bobot, bukan bobot @ normed.
	if n2.Inputs[0] == nil || n2.Inputs[0].ID != n1.Outputs[0].ID {
		return false, "layer_norm output must be the first matmul input"
	}
	if x != nil && x.Shape != nil && len(x.Shape) != 2 {
		return false, "layer_norm+matmul fusion is restricted to rank-2 input"
	}
	if w != nil && w.Shape != nil && len(w.Shape) != 2 {
		return false, "layer_norm+matmul fusion is restricted to rank-2 weight"
	}
	if x == nil || x.Shape == nil || w == nil || w.Shape == nil {
		return true, ""
	}
	features := x.Shape[1]
	if gamma != nil && gamma.Shape != nil && (len(gamma.Shape) != 1 || gamma.Shape[0] != features) {
		return false, "layer_norm gamma must be rank-1 [features]"
	}
	if beta != nil && beta.Shape != nil && (len(beta.Shape) != 1 || beta.Shape[0] != features) {
		return false, "layer_norm beta must be rank-1 [features]"
	}
	if w.Shape[0] != features {
		return false, "matmul weight first dimension must equal layer_norm features"
	}
	if out := n2.Outputs[0]; out != nil && out.Shape != nil {
		want := []int64{x.Shape[0], w.Shape[1]}
		if !fusionEqualShape(out.Shape, want) {
			return false, "fusion output shape is inconsistent with layer_norm+matmul inputs"
		}
	}
	return true, ""
}
