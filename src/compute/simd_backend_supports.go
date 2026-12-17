//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func (b *simdCPUBackend) SupportsReason(spec KernelSpec, call Invocation) (bool, string) {
	if spec.DType != dtype.Float32 && spec.DType != dtype.Float64 {
		return false, "dtype " + spec.DType.String() + " unsupported"
	}
	if len(call.Outputs) != 1 {
		return false, "exactly one output required"
	}
	binary := simdBinaryOp(spec.Operation)
	unary := simdUnaryOp(spec.Operation)
	reduction := simdReductionOp(spec.Operation)
	matmul := simdMatMulOp(spec.Operation)
	fusedAddRelu := simdFusedAddReluOp(spec.Operation)
	fusedAddSigmoid := simdFusedAddSigmoidOp(spec.Operation)
	fusedBinary := fusedAddRelu || fusedAddSigmoid
	fusedArith := simdFusedArithOp(spec.Operation)
	conv := spec.Operation == OpConv2D
	if !binary && !unary && !reduction && !matmul && !fusedBinary && !fusedArith && !conv {
		return false, "op " + spec.Operation + " not supported by SIMD"
	}
	if fusedBinary && len(call.Inputs) != 2 {
		return false, "fused binary op requires two inputs"
	}
	if fusedArith && len(call.Inputs) != 3 {
		return false, "fused arithmetic requires three inputs"
	}
	if binary && len(call.Inputs) != 2 {
		return false, "binary op requires two inputs"
	}
	if matmul && len(call.Inputs) != 2 && len(call.Inputs) != 3 {
		return false, "matmul requires two or three inputs"
	}
	if (unary || reduction) && len(call.Inputs) != 1 {
		return false, "unary/reduction op requires one input"
	}
	out := call.Outputs[0].Metadata
	if out.DType() != spec.DType || out.Layout() != tensor.LayoutContiguous {
		return false, "output dtype/layout mismatch"
	}
	inputLayoutsStrided := false
	for _, in := range call.Inputs {
		if in.Metadata.Layout() != tensor.LayoutContiguous {
			inputLayoutsStrided = true
		}
	}
	if inputLayoutsStrided {
		// Strided input layout supported for elementwise binary/unary and
		// reduction via staging buffer: elements are read individually,
		// computed in a contiguous SIMD buffer, then written back with the
		// original stride (for elementwise) or as a scalar (for reduction).
		if binary || unary {
			for _, in := range call.Inputs {
				if in.Metadata.DType() != spec.DType {
					return false, "input dtype mismatch"
				}
				if !sameShape(in.Metadata, out) {
					return false, "input shape mismatch"
				}
			}
			count, err := out.Numel()
			if err != nil || count < simdMinElements {
				return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
			}
			return true, "strided layout via staging buffer"
		}
		if reduction {
			in := call.Inputs[0].Metadata
			if in.DType() != spec.DType {
				return false, "input dtype mismatch"
			}
			outNumel, err := out.Numel()
			if err != nil || outNumel != 1 {
				return false, "reduction output must be scalar"
			}
			count, err := in.Numel()
			if err != nil || count < simdMinElements {
				return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
			}
			return true, "strided layout via staging buffer"
		}
		if fusedBinary {
			// Fused biner strided: input di-stage ke buffer kontigu lalu
			// kernel fused SIMD dijalankan; output tetap kontigu.
			for _, in := range call.Inputs {
				if in.Metadata.DType() != spec.DType || !sameShape(in.Metadata, out) {
					return false, "input dtype/shape mismatch"
				}
			}
			count, err := out.Numel()
			if err != nil || count < simdMinElements {
				return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
			}
			return true, "strided fused op via staging buffer"
		}
		// Matmul strided ditangani cabang matmul di bawah (staging).
		if !matmul {
			return false, "strided layout unsupported for this op"
		}
	}
	if fusedBinary {
		// Cakupan sempit T49.1 butir 2: hanya input kontigu berbentuk sama
		// dengan output. Broadcast dan strided tetap pada reference secara
		// eksplisit (ditolak di atas untuk strided, di sini untuk broadcast).
		if spec.Layout != tensor.LayoutContiguous {
			return false, "fused binary op requires contiguous layout"
		}
		// Reference fused menolak output yang alias input; SIMD menolak di
		// Supports agar semantik yang teramati tidak berubah oleh backend
		// terpilih (dispatch jatuh ke reference, yang kemudian error).
		if outputAliasesAnyInput(call.Outputs[0], call.Inputs) {
			return false, "aliased output unsupported; use separate output storage"
		}
		for _, in := range call.Inputs {
			if in.Metadata.DType() != spec.DType ||
				in.Metadata.Layout() != tensor.LayoutContiguous ||
				!sameShape(in.Metadata, out) {
				return false, "fused binary op requires contiguous same-shape inputs"
			}
		}
		count, err := out.Numel()
		if err != nil || count < simdMinElements {
			return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
		}
		return true, "supported"
	}
	if fusedArith {
		// Cakupan sempit yang sama dengan fused_add_relu: kontigu, same-shape,
		// tanpa broadcast/strided, dan output tidak alias input.
		if spec.Layout != tensor.LayoutContiguous {
			return false, "fused arithmetic requires contiguous layout"
		}
		if outputAliasesAnyInput(call.Outputs[0], call.Inputs) {
			return false, "aliased output unsupported; use separate output storage"
		}
		for _, in := range call.Inputs {
			if in.Metadata.DType() != spec.DType ||
				in.Metadata.Layout() != tensor.LayoutContiguous ||
				!sameShape(in.Metadata, out) {
				return false, "fused arithmetic requires contiguous same-shape inputs"
			}
		}
		count, err := out.Numel()
		if err != nil || count < simdMinElements {
			return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
		}
		return true, "supported"
	}
	if reduction {
		outNumel, err := out.Numel()
		if err != nil || outNumel != 1 {
			return false, "reduction output must be scalar"
		}
		in := call.Inputs[0].Metadata
		if in.DType() != spec.DType || in.Layout() != tensor.LayoutContiguous {
			return false, "input dtype/layout mismatch"
		}
		count, err := in.Numel()
		if err != nil || count < simdMinElements {
			return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
		}
		return true, "supported"
	}
	if matmul {
		a, b := call.Inputs[0].Metadata, call.Inputs[1].Metadata
		if a.Shape().Rank() == 3 || b.Shape().Rank() == 3 || out.Shape().Rank() == 3 {
			// Batched matmul sederhana [B,m,k] x [B,k,n] -> [B,m,n]:
			// batch sama (tanpa broadcast), dua input, kontigu, dtype sama.
			if a.Shape().Rank() != 3 || b.Shape().Rank() != 3 || out.Shape().Rank() != 3 || len(call.Inputs) != 2 {
				return false, "batched matmul requires rank-3 operands and two inputs"
			}
			if a.DType() != spec.DType || b.DType() != spec.DType ||
				a.Layout() != tensor.LayoutContiguous || b.Layout() != tensor.LayoutContiguous {
				return false, "batched matmul requires matching contiguous dtype"
			}
			ad, bd, od := a.Shape().Dims(), b.Shape().Dims(), out.Shape().Dims()
			if ad[0] != bd[0] || od[0] != ad[0] || ad[2] != bd[1] || od[1] != ad[1] || od[2] != bd[2] {
				return false, "batched matmul dimension mismatch"
			}
			count, err := out.Numel()
			if err != nil || count < simdMinElements {
				return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
			}
			return true, "supported"
		}
		if a.Shape().Rank() != 2 || b.Shape().Rank() != 2 || out.Shape().Rank() != 2 {
			return false, "matmul requires rank-2 operands"
		}
		ad, bd, od := a.Shape().Dims(), b.Shape().Dims(), out.Shape().Dims()
		if ad[1] != bd[0] || od[0] != ad[0] || od[1] != bd[1] {
			return false, "matmul dimension mismatch"
		}
		count, err := out.Numel()
		if err != nil || count < simdMinElements {
			return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
		}
		// Pola transposed-B (T48.4 lanjutan): B berupa view
		// tertranspos dari storage contiguous [n,k]; bentuk tiga
		// input membawa bias rank-1 contiguous. Hanya pada
		// arsitektur dengan kernel transposed SIMD; selain itu
		// pola ini diserahkan ke backend referensi.
		if simdTransposedMatMulAvailable {
			if _, _, _, transposed := transposedBDims(call.Inputs[0], call.Inputs[1], call.Outputs[0]); transposed {
				if a.DType() != spec.DType || b.DType() != spec.DType {
					return false, "dtype mismatch"
				}
				// Ambang kerja: overhead dispatch SIMD kalah pada
				// dot-product pendek (terukur pada 64×64), menang
				// jelas pada k=576 (proyeksi atensi dan FFN).
				// Syarat gabungan MAC ≥262K dan k ≥128 mengembalikan
				// bentuk kecil ke kernel referensi.
				if float64(ad[0])*float64(ad[1])*float64(bd[1]) < 262144 || ad[1] < 128 {
					return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
				}
				if len(call.Inputs) == 3 {
					bias := call.Inputs[2].Metadata
					biasDims := bias.Shape().Dims()
					if len(biasDims) != 1 || biasDims[0] != bd[1] ||
						bias.DType() != spec.DType ||
						bias.Layout() != tensor.LayoutContiguous {
						return false, "bias dimension/dtype/layout mismatch"
					}
				}
				return true, "supported"
			}
		}
		if len(call.Inputs) != 2 && len(call.Inputs) != 3 {
			return false, "matmul requires two or three inputs"
		}
		if a.DType() != spec.DType || b.DType() != spec.DType {
			return false, "input dtype mismatch"
		}
		if len(call.Inputs) == 3 {
			// Bias rank-1 [n] ditambahkan setelah matmul (lihat
			// executeMatMulWithBias): kontigu, dtype sama, panjang n.
			bias := call.Inputs[2].Metadata
			biasDims := bias.Shape().Dims()
			if len(biasDims) != 1 || biasDims[0] != bd[1] ||
				bias.DType() != spec.DType ||
				bias.Layout() != tensor.LayoutContiguous {
				return false, "bias dimension/dtype/layout mismatch"
			}
			return true, "matmul with rank-1 bias via SIMD"
		}
		// Input strided (non-transposed) didukung via staging buffer ke
		// buffer kontigu sebelum kernel matmul kontigu dijalankan.
		if a.Layout() != tensor.LayoutContiguous || b.Layout() != tensor.LayoutContiguous {
			return true, "strided matmul via staging buffer"
		}
		return true, "supported"
	}
	if spec.Operation == OpConv2D {
		// Profil dukungan pertama yang terbatas (T49.3): NCHW kontigu,
		// f32/f64, stride (1,1) dan dilation (1,1); padding dan groups bebas.
		// Mode lain (strided/dilated) tetap pada reference secara eksplisit.
		if spec.Layout != tensor.LayoutContiguous {
			return false, "conv2d requires contiguous layout"
		}
		if len(call.Inputs) != 2 || len(call.Outputs) != 1 {
			return false, "conv2d requires two inputs and one output"
		}
		for _, arg := range []Argument{call.Inputs[0], call.Inputs[1], call.Outputs[0]} {
			if arg.Metadata.DType() != spec.DType || arg.Metadata.Layout() != tensor.LayoutContiguous {
				return false, "conv2d requires contiguous matching dtype"
			}
		}
		params, ok := normalizeConvParams(spec)
		if !ok {
			return false, "conv2d parameters invalid"
		}
		if params.stride != [2]int64{1, 1} || params.dilation != [2]int64{1, 1} {
			return false, "conv2d SIMD supports stride (1,1) and dilation (1,1) only"
		}
		if outputAliasesAnyInput(call.Outputs[0], call.Inputs) {
			return false, "aliased conv2d output unsupported"
		}
		if !conv2DShapeOK(spec, call, out.Shape().Dims()) {
			return false, "conv2d shape mismatch"
		}
		count, err := out.Numel()
		if err != nil || count < simdMinElements {
			return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
		}
		return true, "supported"
	}
	for _, in := range call.Inputs {
		if in.Metadata.DType() != spec.DType ||
			in.Metadata.Layout() != tensor.LayoutContiguous ||
			!sameShape(in.Metadata, out) {
			return false, "input dtype/layout/shape mismatch"
		}
	}
	count, err := out.Numel()
	if err != nil || count < simdMinElements {
		return false, fmt.Sprintf("below simdMinElements threshold (%d)", simdMinElements)
	}
	return true, "supported"
}

// Supports melaporkan apakah backend SIMD mendukung invokasi. Ini mendelegasi
// ke SupportsReason sehingga keduanya tidak pernah menyimpang.
