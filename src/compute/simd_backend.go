//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

const simdMinElements = 32

type simdCPUBackend struct {
	workers int
}

func (*simdCPUBackend) Name() string      { return "archsimd-cpu" }
func (*simdCPUBackend) Kind() BackendKind { return BackendSIMD }

func NewSIMDCPUBackend() Backend {
	features := DetectCPUFeatures()
	switch features.Architecture {
	case "amd64":
		if features.Initialized && features.AVX2 {
			return &simdCPUBackend{workers: 1}
		}
	case "arm64":
		if features.Initialized && features.ASIMD {
			return &simdCPUBackend{workers: 1}
		}
	}
	return nil
}

// NewSIMDCPUBackendWithWorkers membuat backend SIMD dengan batas worker paralel.
// Mengembalikan nil jika SIMD tidak tersedia pada CPU/build saat ini.
func NewSIMDCPUBackendWithWorkers(workers int) Backend {
	if workers < 1 {
		workers = 1
	}
	backend := NewSIMDCPUBackend()
	if backend == nil {
		return nil
	}
	if b, ok := backend.(*simdCPUBackend); ok {
		b.workers = workers
	}
	return backend
}

// SIMDAvailable melaporkan apakah backend SIMD tersedia pada runtime ini
// (build tag goexperiment.simd, arsitektur amd64/arm64, dan fitur CPU
// AVX2/ASIMD terdeteksi) tanpa memicu eksekusi kernel. Mengembalikan false
// bila SIMD tidak di-kompilasi atau CPU tidak mendukung instruksi dasar.
func SIMDAvailable() bool {
	return NewSIMDCPUBackend() != nil
}

func simdBinaryOp(op string) bool {
	return op == OpAdd || op == OpSub || op == OpMul || op == OpDiv
}

func simdUnaryOp(op string) bool {
	return op == OpNeg || op == OpReLU || op == OpExp || op == OpLog
}

func simdReductionOp(op string) bool {
	return op == OpSum || op == OpMean
}

func simdMatMulOp(op string) bool {
	return op == OpMatMul
}

// simdFusedAddReluOp menandai pola fused relu(a+b) yang punya kernel SIMD
// satu lintasan (T49.1 butir 2). Pola fused lain yang belum punya kernel
// tetap pada reference.
func simdFusedAddReluOp(op string) bool {
	return op == OpFusedAddRelu
}

// simdFusedAddSigmoidOp menandai pola fused sigmoid(a+b) yang punya kernel
// SIMD satu lintasan (T49.1 butir 2).
func simdFusedAddSigmoidOp(op string) bool {
	return op == OpFusedAddSigmoid
}

// simdFusedArithOp menandai pola fused aritmetika tiga input yang punya
// kernel SIMD satu lintasan (T49.1 butir 2).
func simdFusedArithOp(op string) bool {
	switch op {
	case OpFusedAddAdd, OpFusedMulAdd, OpFusedMulMul, OpFusedElementwiseChain:
		return true
	default:
		return false
	}
}

// SupportsReason melaporkan apakah backend SIMD mendukung invokasi dan,
// bila tidak, alasan deskriptifnya (mis. "below simdMinElements threshold (32)",
// "strided layout unsupported", "dtype float16 unsupported"). Reason ini
// digunakan oleh Registry untuk mengisi DispatchCandidate.Reason dan
// DispatchDecision.FallbackReason tanpa mengubah antarmuka Backend.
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
func (b *simdCPUBackend) Supports(spec KernelSpec, call Invocation) bool {
	supported, _ := b.SupportsReason(spec, call)
	return supported
}

func (backend *simdCPUBackend) Execute(ctx context.Context, spec KernelSpec, call Invocation) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !backend.Supports(spec, call) {
		return errs.ErrUnsupportedBackend
	}
	if simdReductionOp(spec.Operation) {
		count, err := call.Inputs[0].Metadata.Numel()
		if err != nil {
			return err
		}
		if count < simdMinElements {
			return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
		}
		// Strided input layout: read elements individually via readFloat
		// (which honors stride), compute in contiguous SIMD buffer, write
		// scalar result back with output stride.
		if call.Inputs[0].Metadata.Layout() != tensor.LayoutContiguous {
			if spec.DType == dtype.Float32 {
				return executeStridedReductionFloat32(ctx, spec, call)
			}
			return executeStridedReductionFloat64(ctx, spec, call)
		}
		if spec.DType == dtype.Float32 {
			a, err := readSIMDFloat32(call.Inputs[0], count)
			if err != nil {
				return err
			}
			sum, err := simdReduceSumFloat32(ctx, a)
			if err != nil {
				return err
			}
			if spec.Operation == OpMean {
				sum /= float32(len(a))
			}
			return writeSIMDFloat32(call.Outputs[0], []float32{sum})
		}
		a, err := readSIMDFloat64(call.Inputs[0], count)
		if err != nil {
			return err
		}
		sum, err := simdReduceSumFloat64(ctx, a)
		if err != nil {
			return err
		}
		if spec.Operation == OpMean {
			sum /= float64(len(a))
		}
		return writeSIMDFloat64(call.Outputs[0], []float64{sum})
	}
	if simdMatMulOp(spec.Operation) {
		if call.Inputs[0].Metadata.Shape().Rank() == 3 {
			return executeBatchedMatMul(ctx, spec, call)
		}
		m, k, n := call.Inputs[0].Metadata.Shape().Dims()[0], call.Inputs[0].Metadata.Shape().Dims()[1], call.Inputs[1].Metadata.Shape().Dims()[1]
		outCount, err := call.Outputs[0].Metadata.Numel()
		if err != nil {
			return err
		}
		if outCount < simdMinElements {
			return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
		}
		// Pola transposed-B: kernel dot-product SIMD atas storage
		// di balik view (baris [n,k] contiguous), bias opsional
		// sebagai input ketiga.
		if simdTransposedMatMulAvailable {
			if _, _, _, transposed := transposedBDims(call.Inputs[0], call.Inputs[1], call.Outputs[0]); transposed {
				return backend.executeMatMulTransposed(ctx, spec, call, m, k, n)
			}
		}
		// Tiga input non-transposed: matmul + bias rank-1 (kontigu atau strided).
		if len(call.Inputs) == 3 {
			return executeMatMulWithBias(ctx, spec, call, m, k, n)
		}
		// Input strided non-transposed: staging ke buffer kontigu lalu kernel
		// matmul kontigu (bukan jalur generik per elemen reference).
		if call.Inputs[0].Metadata.Layout() != tensor.LayoutContiguous ||
			call.Inputs[1].Metadata.Layout() != tensor.LayoutContiguous {
			return executeMatMulStrided(ctx, spec, call, m, k, n)
		}
		if spec.DType == dtype.Float32 {
			a, err := readSIMDFloat32(call.Inputs[0], m*k)
			if err != nil {
				return err
			}
			bb, err := readSIMDFloat32(call.Inputs[1], k*n)
			if err != nil {
				return err
			}
			// Direct-output untuk matmul (TASK_48 T48.2): hindari alokasi dst+copy
			// saat span output contiguous dapat dipinjam dan tidak overlap input.
			if outView, ok := float32DirectView(call.Outputs[0], m*n); ok && !storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) && !storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
				return backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
					return simdMatMulFloat32(ctx, outView, a, bb, rowStart, rowEnd, m, k, n)
				})
			}
			dst := make([]float32, int(m*n))
			if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
				return simdMatMulFloat32(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
			}); err != nil {
				return err
			}
			return writeSIMDFloat32(call.Outputs[0], dst)
		}
		a, err := readSIMDFloat64(call.Inputs[0], m*k)
		if err != nil {
			return err
		}
		bb, err := readSIMDFloat64(call.Inputs[1], k*n)
		if err != nil {
			return err
		}
		if outView, ok := float64DirectView(call.Outputs[0], m*n); ok && !storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) && !storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
			return backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
				return simdMatMulFloat64(ctx, outView, a, bb, rowStart, rowEnd, m, k, n)
			})
		}
		dst := make([]float64, int(m*n))
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulFloat64(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
		}); err != nil {
			return err
		}
		return writeSIMDFloat64(call.Outputs[0], dst)
	}
	if simdFusedAddReluOp(spec.Operation) {
		if spec.DType == dtype.Float32 {
			return executeFusedAddReluFloat32(ctx, spec, call)
		}
		return executeFusedAddReluFloat64(ctx, spec, call)
	}
	if spec.Operation == OpConv2D {
		return executeConv2DSIMD(ctx, spec, call)
	}
	if simdFusedAddSigmoidOp(spec.Operation) {
		if spec.DType == dtype.Float32 {
			return executeFusedAddSigmoidFloat32(ctx, spec, call)
		}
		return executeFusedAddSigmoidFloat64(ctx, spec, call)
	}
	if simdFusedArithOp(spec.Operation) {
		if spec.DType == dtype.Float32 {
			return executeFusedArithFloat32(ctx, spec, call)
		}
		return executeFusedArithFloat64(ctx, spec, call)
	}
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	// Strided input layout: baca elemen secara individu, komputasi di buffer
	// kontigu, lalu tulis kembali dengan stride asli.
	inputLayoutsStrided := false
	for _, in := range call.Inputs {
		if in.Metadata.Layout() != tensor.LayoutContiguous {
			inputLayoutsStrided = true
		}
	}
	if inputLayoutsStrided {
		if spec.DType == dtype.Float32 {
			return executeStridedElementwiseFloat32(ctx, spec, call)
		}
		return executeStridedElementwiseFloat64(ctx, spec, call)
	}
	if spec.DType == dtype.Float32 {
		a, err := readSIMDFloat32(call.Inputs[0], count)
		if err != nil {
			return err
		}
		// Jalur langsung ke output (TASK_48 T48.1): bila span output dapat
		// dipinjam sebagai view bertipe dan tidak overlap dengan input, kernel
		// menulis langsung ke sana sehingga alokasi dst + copy balik hilang.
		// Overlap storage (termasuk in-place identik) memakai jalur dst+copy
		// lama karena readSIMDFloat32 dapat mengembalikan borrowed view ke
		// storage yang sama; menulis output sambil membaca view input yang
		// overlap parsial akan korup.
		if outView, ok := float32DirectView(call.Outputs[0], count); ok {
			outOverlapsInput := storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage)
			if !outOverlapsInput {
				if simdUnaryOp(spec.Operation) {
					return backend.parallelFor(ctx, count, func(start, end int64) error {
						return simdUnaryFloat32(ctx, outView[start:end], a[start:end], spec.Operation)
					})
				}
				bb, err := readSIMDFloat32(call.Inputs[1], count)
				if err != nil {
					return err
				}
				if !storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
					return backend.parallelFor(ctx, count, func(start, end int64) error {
						return simdBinaryFloat32(ctx, outView[start:end], a[start:end], bb[start:end], spec.Operation)
					})
				}
			}
		}
		dst := make([]float32, int(count))
		if simdUnaryOp(spec.Operation) {
			if err := backend.parallelFor(ctx, count, func(start, end int64) error {
				return simdUnaryFloat32(ctx, dst[start:end], a[start:end], spec.Operation)
			}); err != nil {
				return err
			}
		} else {
			bb, err := readSIMDFloat32(call.Inputs[1], count)
			if err != nil {
				return err
			}
			if err := backend.parallelFor(ctx, count, func(start, end int64) error {
				return simdBinaryFloat32(ctx, dst[start:end], a[start:end], bb[start:end], spec.Operation)
			}); err != nil {
				return err
			}
		}
		return writeSIMDFloat32(call.Outputs[0], dst)
	}
	a, err := readSIMDFloat64(call.Inputs[0], count)
	if err != nil {
		return err
	}
	// Jalur langsung ke output float64 (TASK_48 T48.1); lihat komentar pada
	// cabang float32 untuk kontrak aliasing dan pembatalan.
	if outView, ok := float64DirectView(call.Outputs[0], count); ok {
		outOverlapsInput := storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage)
		if !outOverlapsInput {
			if simdUnaryOp(spec.Operation) {
				return backend.parallelFor(ctx, count, func(start, end int64) error {
					return simdUnaryFloat64(ctx, outView[start:end], a[start:end], spec.Operation)
				})
			}
			bb, err := readSIMDFloat64(call.Inputs[1], count)
			if err != nil {
				return err
			}
			if !storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
				return backend.parallelFor(ctx, count, func(start, end int64) error {
					return simdBinaryFloat64(ctx, outView[start:end], a[start:end], bb[start:end], spec.Operation)
				})
			}
		}
	}
	dst := make([]float64, int(count))
	if simdUnaryOp(spec.Operation) {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			return simdUnaryFloat64(ctx, dst[start:end], a[start:end], spec.Operation)
		}); err != nil {
			return err
		}
	} else {
		bb, err := readSIMDFloat64(call.Inputs[1], count)
		if err != nil {
			return err
		}
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			return simdBinaryFloat64(ctx, dst[start:end], a[start:end], bb[start:end], spec.Operation)
		}); err != nil {
			return err
		}
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeMatMulTransposed menjalankan matmul B tertranspos pada
// kernel SIMD per arsitektur. Storage B dibaca sebagai contiguous
// [n,k] di balik view (jumlah elemen sama) sehingga tidak ada
// materialisasi transpos. Bias, bila ada, adalah input ketiga
// rank-1 contiguous dan dibaca lewat jalur decode yang sama.
func (backend *simdCPUBackend) executeMatMulTransposed(ctx context.Context, spec KernelSpec, call Invocation, m, k, n int64) error {
	overlapBias := len(call.Inputs) == 3 && storagesOverlap(call.Outputs[0].Storage, call.Inputs[2].Storage)
	if spec.DType == dtype.Float32 {
		a, err := readSIMDFloat32(call.Inputs[0], m*k)
		if err != nil {
			return err
		}
		bb, err := readSIMDFloat32(call.Inputs[1], k*n)
		if err != nil {
			return err
		}
		var bias []float32
		if len(call.Inputs) == 3 {
			bias, err = readSIMDFloat32(call.Inputs[2], n)
			if err != nil {
				return err
			}
		}
		if outView, ok := float32DirectView(call.Outputs[0], m*n); ok && !overlapBias &&
			!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
			!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
			return backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
				return simdMatMulTransposedPackedFloat32(ctx, outView, a, bb, bias, rowStart, rowEnd, k, n)
			})
		}
		dst := make([]float32, int(m*n))
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulTransposedPackedFloat32(ctx, dst, a, bb, bias, rowStart, rowEnd, k, n)
		}); err != nil {
			return err
		}
		return writeSIMDFloat32(call.Outputs[0], dst)
	}
	a, err := readSIMDFloat64(call.Inputs[0], m*k)
	if err != nil {
		return err
	}
	bb, err := readSIMDFloat64(call.Inputs[1], k*n)
	if err != nil {
		return err
	}
	var bias []float64
	if len(call.Inputs) == 3 {
		bias, err = readSIMDFloat64(call.Inputs[2], n)
		if err != nil {
			return err
		}
	}
	if outView, ok := float64DirectView(call.Outputs[0], m*n); ok && !overlapBias &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
		return backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulTransposedPackedFloat64(ctx, outView, a, bb, bias, rowStart, rowEnd, k, n)
		})
	}
	dst := make([]float64, int(m*n))
	if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
		return simdMatMulTransposedPackedFloat64(ctx, dst, a, bb, bias, rowStart, rowEnd, k, n)
	}); err != nil {
		return err
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

func simdByteSize(count, width int64) (int, error) {
	if count < 0 || width <= 0 || count > int64(int(^uint(0)>>1))/width {
		return 0, errs.ErrShapeOverflow
	}
	return int(count * width), nil
}

func readSIMDBytes(arg Argument, count, width int64) ([]byte, error) {
	size, err := simdByteSize(count, width)
	if err != nil {
		return nil, err
	}
	if err := storageRange(arg, int64(size)); err != nil {
		return nil, err
	}
	if size == 0 {
		return []byte{}, nil
	}
	// Fast-path langsung: kembalikan slice pinjaman; semua pemakai SIMD
	// mendecode segera dalam panggilan Execute yang sama.
	if span, direct := directSpan(arg, int64(size)); direct {
		return span, nil
	}
	buf := make([]byte, size)
	n, err := arg.Storage.ReadAt(buf, arg.Offset)
	if err != nil {
		return nil, fmt.Errorf("SIMD input read: %w", err)
	}
	if n != size {
		return nil, errs.ErrInvalidState
	}
	return buf, nil
}

func storageRange(arg Argument, length int64) error {
	if arg.Offset < 0 || length < 0 || arg.Offset > arg.Storage.Size() || length > arg.Storage.Size()-arg.Offset {
		return errs.ErrOutOfBounds
	}
	return nil
}

func readSIMDFloat32(arg Argument, count int64) ([]float32, error) {
	// Jalur view bertipe (T44.2): bila storage dapat dipinjam langsung,
	// kernel membaca view tersebut selama Execute sinkron ini tanpa alokasi
	// dan tanpa loop decode per elemen. Pemanggil harus memastikan output
	// tidak menimpa input yang belum dibaca (jalur direct-output elementwise
	// hanya aktif saat output tidak overlap input; jalur dst memakai buffer
	// terpisah lalu menulis output setelah komputasi). Kegagalan view
	// (tak sejajar, bukan DirectAccess, host big-endian) jatuh ke decode.
	if view, ok := float32DirectView(arg, count); ok {
		return view, nil
	}
	raw, err := readSIMDBytes(arg, count, 4)
	if err != nil {
		return nil, err
	}
	values := make([]float32, int(count))
	for i := range values {
		values[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return values, nil
}

func readSIMDFloat64(arg Argument, count int64) ([]float64, error) {
	// Pasangan float64 dari jalur view bertipe di readSIMDFloat32 (T44.2).
	if view, ok := float64DirectView(arg, count); ok {
		return view, nil
	}
	raw, err := readSIMDBytes(arg, count, 8)
	if err != nil {
		return nil, err
	}
	values := make([]float64, int(count))
	for i := range values {
		values[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	return values, nil
}

func writeSIMDBytes(arg Argument, raw []byte) error {
	if err := storageRange(arg, int64(len(raw))); err != nil {
		return err
	}
	// Fast-path langsung: salin ke slice pinjaman output (perhitungan SIMD
	// sudah selesai pada buffer hasilnya sendiri sebelum titik ini).
	if span, direct := directSpan(arg, int64(len(raw))); direct {
		copy(span, raw)
		return nil
	}
	n, err := arg.Storage.WriteAt(raw, arg.Offset)
	if err != nil {
		return fmt.Errorf("SIMD output write: %w", err)
	}
	if n != len(raw) {
		return errs.ErrInvalidState
	}
	return nil
}

// executeStridedElementwiseFloat32 menjalankan elemenwise binary/unary pada
// input dengan layout strided. Elemen dibaca secara individu melalui
// readFloat (yang menghormati stride), komputasi dilakukan di buffer
// kontigu dengan kernel SIMD, lalu hasil ditulis kembali melalui writeFloat.
// Ini memungkinkan SIMD untuk memproses input strided tanpa mengubah
// semantik output.
func executeStridedElementwiseFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	backend := &simdCPUBackend{}
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	// Baca semua elemen input strided ke buffer kontigu float32 dengan staging
	// tanpa alokasi per elemen (metadata disalin sekali di dalam helper).
	a := make([]float32, count)
	if err := stageStridedFloat32(call.Inputs[0], count, a); err != nil {
		return err
	}
	var bb []float32
	if simdBinaryOp(spec.Operation) {
		bb = make([]float32, count)
		if err := stageStridedFloat32(call.Inputs[1], count, bb); err != nil {
			return err
		}
	}
	dst := make([]float32, count)
	if simdUnaryOp(spec.Operation) {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdUnaryFloat32(ctx, dst[s:e], a[s:e], spec.Operation)
		}); err != nil {
			return err
		}
	} else {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdBinaryFloat32(ctx, dst[s:e], a[s:e], bb[s:e], spec.Operation)
		}); err != nil {
			return err
		}
	}
	// Tulis hasil kembali dengan stride asli (staging tanpa alokasi per elemen).
	return storeStridedFloat32(call.Outputs[0], count, dst)
}

// executeStridedElementwiseFloat64 adalah pasangan float64 dari
// executeStridedElementwiseFloat32.
func executeStridedElementwiseFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	backend := &simdCPUBackend{}
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	a := make([]float64, count)
	if err := stageStridedFloat64(call.Inputs[0], count, a); err != nil {
		return err
	}
	var bb []float64
	if simdBinaryOp(spec.Operation) {
		bb = make([]float64, count)
		if err := stageStridedFloat64(call.Inputs[1], count, bb); err != nil {
			return err
		}
	}
	dst := make([]float64, count)
	if simdUnaryOp(spec.Operation) {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdUnaryFloat64(ctx, dst[s:e], a[s:e], spec.Operation)
		}); err != nil {
			return err
		}
	} else {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdBinaryFloat64(ctx, dst[s:e], a[s:e], bb[s:e], spec.Operation)
		}); err != nil {
			return err
		}
	}
	return storeStridedFloat64(call.Outputs[0], count, dst)
}

// executeStridedReductionFloat32 menjalankan reduksi sum/mean pada input
// dengan layout strided. Elemen dibaca via staging tanpa alokasi per elemen,
// komputasi dilakukan di buffer kontigu float32 dengan kernel SIMD, lalu
// hasil skalar ditulis kembali melalui writeFloat.
func executeStridedReductionFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	count, err := call.Inputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	a := make([]float32, count)
	if err := stageStridedFloat32(call.Inputs[0], count, a); err != nil {
		return err
	}
	sum, err := simdReduceSumFloat32(ctx, a)
	if err != nil {
		return err
	}
	if spec.Operation == OpMean {
		sum /= float32(len(a))
	}
	if err := writeFloat(call.Outputs[0], 0, dtype.Float32, float64(sum)); err != nil {
		return err
	}
	return nil
}

// executeMatMulStrided menjalankan matmul rank-2 dengan input strided:
// input di-stage ke buffer kontigu (tanpa alokasi per elemen) lalu kernel
// matmul SIMD kontigu yang sama dipakai. Output tetap kontigu.
func executeMatMulStrided(ctx context.Context, spec KernelSpec, call Invocation, m, k, n int64) error {
	backend := &simdCPUBackend{}
	if spec.DType == dtype.Float32 {
		a := make([]float32, m*k)
		if err := stageStridedFloat32(call.Inputs[0], m*k, a); err != nil {
			return err
		}
		bb := make([]float32, k*n)
		if err := stageStridedFloat32(call.Inputs[1], k*n, bb); err != nil {
			return err
		}
		dst := make([]float32, int(m*n))
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulFloat32(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
		}); err != nil {
			return err
		}
		return writeSIMDFloat32(call.Outputs[0], dst)
	}
	a := make([]float64, m*k)
	if err := stageStridedFloat64(call.Inputs[0], m*k, a); err != nil {
		return err
	}
	bb := make([]float64, k*n)
	if err := stageStridedFloat64(call.Inputs[1], k*n, bb); err != nil {
		return err
	}
	dst := make([]float64, int(m*n))
	if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
		return simdMatMulFloat64(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
	}); err != nil {
		return err
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// readMatMulOperandFloat32 membaca operand matmul ke buffer float32 kontigu:
// langsung dari storage kontigu, atau staging dari layout strided.
func readMatMulOperandFloat32(arg Argument, count int64) ([]float32, error) {
	if arg.Metadata.Layout() == tensor.LayoutContiguous {
		return readSIMDFloat32(arg, count)
	}
	buf := make([]float32, count)
	if err := stageStridedFloat32(arg, count, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

// readMatMulOperandFloat64 adalah pasangan float64 dari
// readMatMulOperandFloat32.
func readMatMulOperandFloat64(arg Argument, count int64) ([]float64, error) {
	if arg.Metadata.Layout() == tensor.LayoutContiguous {
		return readSIMDFloat64(arg, count)
	}
	buf := make([]float64, count)
	if err := stageStridedFloat64(arg, count, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

// executeMatMulWithBias menjalankan matmul rank-2 dua operand (kontigu atau
// strided via staging) lalu menambahkan bias rank-1 [n] per kolom. Untuk
// float64 hasil identik dengan reference (akumulasi float64 + bias float64);
// untuk float32 matmul dibulatkan ke float32 sebelum bias ditambahkan,
// selisih paling besar ~1 ulp terhadap reference yang membulatkan sekali
// (dalam toleransi matmul terdokumentasi).
func executeMatMulWithBias(ctx context.Context, spec KernelSpec, call Invocation, m, k, n int64) error {
	backend := &simdCPUBackend{}
	if spec.DType == dtype.Float32 {
		a, err := readMatMulOperandFloat32(call.Inputs[0], m*k)
		if err != nil {
			return err
		}
		bb, err := readMatMulOperandFloat32(call.Inputs[1], k*n)
		if err != nil {
			return err
		}
		bias, err := readSIMDFloat32(call.Inputs[2], n)
		if err != nil {
			return err
		}
		dst := make([]float32, int(m*n))
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulFloat32(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
		}); err != nil {
			return err
		}
		for i := int64(0); i < m; i++ {
			row := dst[i*n : (i+1)*n]
			for j := range row {
				row[j] += bias[j]
			}
		}
		return writeSIMDFloat32(call.Outputs[0], dst)
	}
	a, err := readMatMulOperandFloat64(call.Inputs[0], m*k)
	if err != nil {
		return err
	}
	bb, err := readMatMulOperandFloat64(call.Inputs[1], k*n)
	if err != nil {
		return err
	}
	bias, err := readSIMDFloat64(call.Inputs[2], n)
	if err != nil {
		return err
	}
	dst := make([]float64, int(m*n))
	if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
		return simdMatMulFloat64(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
	}); err != nil {
		return err
	}
	for i := int64(0); i < m; i++ {
		row := dst[i*n : (i+1)*n]
		for j := range row {
			row[j] += bias[j]
		}
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeBatchedMatMul menjalankan matmul rank-3 sederhana per batch dengan
// kernel matmul SIMD yang sama: [B,m,k] x [B,k,n] -> [B,m,n], batch sama
// (tanpa broadcast), kontigu. Hasil dihitung ke buffer dst lalu ditulis sekali.
func executeBatchedMatMul(ctx context.Context, spec KernelSpec, call Invocation) error {
	ad := call.Inputs[0].Metadata.Shape().Dims()
	bd := call.Inputs[1].Metadata.Shape().Dims()
	batch, m, k, n := ad[0], ad[1], ad[2], bd[2]
	backend := &simdCPUBackend{}
	if spec.DType == dtype.Float32 {
		a, err := readSIMDFloat32(call.Inputs[0], batch*m*k)
		if err != nil {
			return err
		}
		bb, err := readSIMDFloat32(call.Inputs[1], batch*k*n)
		if err != nil {
			return err
		}
		dst := make([]float32, int(batch*m*n))
		for bi := int64(0); bi < batch; bi++ {
			aOff, bOff, oOff := bi*m*k, bi*k*n, bi*m*n
			if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
				return simdMatMulFloat32(ctx, dst[oOff:oOff+m*n], a[aOff:aOff+m*k], bb[bOff:bOff+k*n], rowStart, rowEnd, m, k, n)
			}); err != nil {
				return err
			}
		}
		return writeSIMDFloat32(call.Outputs[0], dst)
	}
	a, err := readSIMDFloat64(call.Inputs[0], batch*m*k)
	if err != nil {
		return err
	}
	bb, err := readSIMDFloat64(call.Inputs[1], batch*k*n)
	if err != nil {
		return err
	}
	dst := make([]float64, int(batch*m*n))
	for bi := int64(0); bi < batch; bi++ {
		aOff, bOff, oOff := bi*m*k, bi*k*n, bi*m*n
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulFloat64(ctx, dst[oOff:oOff+m*n], a[aOff:aOff+m*k], bb[bOff:bOff+k*n], rowStart, rowEnd, m, k, n)
		}); err != nil {
			return err
		}
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeFusedBinaryFloat32 menjalankan pola fused biner (relu(a+b) atau
// sigmoid(a+b)) kontigu dalam satu lintasan SIMD tanpa tensor intermediate.
// Penulisan langsung ke view output hanya bila output tidak overlap dengan
// kedua input; bila overlap, hasil dihitung ke buffer dst lalu ditulis
// setelah semua pembacaan selesai.
func executeFusedBinaryFloat32(ctx context.Context, spec KernelSpec, call Invocation, kernel func(context.Context, []float32, []float32, []float32) error) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	a, err := readSIMDFloat32(call.Inputs[0], count)
	if err != nil {
		return err
	}
	bb, err := readSIMDFloat32(call.Inputs[1], count)
	if err != nil {
		return err
	}
	backend := &simdCPUBackend{}
	if outView, ok := float32DirectView(call.Outputs[0], count); ok &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
		return backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return kernel(ctx, outView[s:e], a[s:e], bb[s:e])
		})
	}
	dst := make([]float32, int(count))
	if err := backend.parallelFor(ctx, count, func(start, end int64) error {
		s, e := int(start), int(end)
		return kernel(ctx, dst[s:e], a[s:e], bb[s:e])
	}); err != nil {
		return err
	}
	return writeSIMDFloat32(call.Outputs[0], dst)
}

// executeFusedBinaryFloat64 adalah pasangan float64 dari
// executeFusedBinaryFloat32.
func executeFusedBinaryFloat64(ctx context.Context, spec KernelSpec, call Invocation, kernel func(context.Context, []float64, []float64, []float64) error) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	a, err := readSIMDFloat64(call.Inputs[0], count)
	if err != nil {
		return err
	}
	bb, err := readSIMDFloat64(call.Inputs[1], count)
	if err != nil {
		return err
	}
	backend := &simdCPUBackend{}
	if outView, ok := float64DirectView(call.Outputs[0], count); ok &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
		return backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return kernel(ctx, outView[s:e], a[s:e], bb[s:e])
		})
	}
	dst := make([]float64, int(count))
	if err := backend.parallelFor(ctx, count, func(start, end int64) error {
		s, e := int(start), int(end)
		return kernel(ctx, dst[s:e], a[s:e], bb[s:e])
	}); err != nil {
		return err
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeFusedAddReluFloat32 menjalankan fused_add_relu float32 kontigu.
func executeFusedAddReluFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	return executeFusedBinaryFloat32(ctx, spec, call, simdFusedAddReluFloat32)
}

// executeFusedAddReluFloat64 adalah pasangan float64 dari
// executeFusedAddReluFloat32.
func executeFusedAddReluFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	return executeFusedBinaryFloat64(ctx, spec, call, simdFusedAddReluFloat64)
}

// executeFusedAddSigmoidFloat32 menjalankan fused_add_sigmoid float32 kontigu.
func executeFusedAddSigmoidFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	return executeFusedBinaryFloat32(ctx, spec, call, simdFusedAddSigmoidFloat32)
}

// executeFusedAddSigmoidFloat64 adalah pasangan float64 dari
// executeFusedAddSigmoidFloat32.
func executeFusedAddSigmoidFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	return executeFusedBinaryFloat64(ctx, spec, call, simdFusedAddSigmoidFloat64)
}

// executeFusedArithFloat32 menjalankan pola fused aritmetika tiga input
// (add_add, mul_add, mul_mul, elementwise_chain) dalam satu lintasan SIMD.
// Penulisan langsung ke view output hanya bila output tidak overlap dengan
// ketiga input; bila overlap, hasil dihitung ke buffer dst lalu ditulis.
func executeFusedArithFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	a, err := readSIMDFloat32(call.Inputs[0], count)
	if err != nil {
		return err
	}
	bb, err := readSIMDFloat32(call.Inputs[1], count)
	if err != nil {
		return err
	}
	cc, err := readSIMDFloat32(call.Inputs[2], count)
	if err != nil {
		return err
	}
	backend := &simdCPUBackend{}
	if outView, ok := float32DirectView(call.Outputs[0], count); ok &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[2].Storage) {
		return backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdFusedArithFloat32(ctx, outView[s:e], a[s:e], bb[s:e], cc[s:e], spec.Operation)
		})
	}
	dst := make([]float32, int(count))
	if err := backend.parallelFor(ctx, count, func(start, end int64) error {
		s, e := int(start), int(end)
		return simdFusedArithFloat32(ctx, dst[s:e], a[s:e], bb[s:e], cc[s:e], spec.Operation)
	}); err != nil {
		return err
	}
	return writeSIMDFloat32(call.Outputs[0], dst)
}

// executeFusedArithFloat64 adalah pasangan float64 dari
// executeFusedArithFloat32.
func executeFusedArithFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	a, err := readSIMDFloat64(call.Inputs[0], count)
	if err != nil {
		return err
	}
	bb, err := readSIMDFloat64(call.Inputs[1], count)
	if err != nil {
		return err
	}
	cc, err := readSIMDFloat64(call.Inputs[2], count)
	if err != nil {
		return err
	}
	backend := &simdCPUBackend{}
	if outView, ok := float64DirectView(call.Outputs[0], count); ok &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[2].Storage) {
		return backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdFusedArithFloat64(ctx, outView[s:e], a[s:e], bb[s:e], cc[s:e], spec.Operation)
		})
	}
	dst := make([]float64, int(count))
	if err := backend.parallelFor(ctx, count, func(start, end int64) error {
		s, e := int(start), int(end)
		return simdFusedArithFloat64(ctx, dst[s:e], a[s:e], bb[s:e], cc[s:e], spec.Operation)
	}); err != nil {
		return err
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeConv2DSIMD menjalankan conv2d pada subset terdeklarasi (NCHW
// kontigu, f32/f64, stride (1,1), dilation (1,1), padding/groups bebas).
// Input dibaca sebagai slice kontigu lalu kernel SIMD per arsitektur mengisi
// output; mode di luar subset sudah ditolak Supports.
func executeConv2DSIMD(ctx context.Context, spec KernelSpec, call Invocation) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	params, ok := normalizeConvParams(spec)
	if !ok {
		return errs.ErrInvalidArgument
	}
	xDims := call.Inputs[0].Metadata.Shape().Dims()
	wDims := call.Inputs[1].Metadata.Shape().Dims()
	outDims := call.Outputs[0].Metadata.Shape().Dims()
	xCount, err := call.Inputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	wCount, err := call.Inputs[1].Metadata.Numel()
	if err != nil {
		return err
	}
	pad := [2]int64{params.padding[0], params.padding[1]}
	if spec.DType == dtype.Float32 {
		x, err := readSIMDFloat32(call.Inputs[0], xCount)
		if err != nil {
			return err
		}
		w, err := readSIMDFloat32(call.Inputs[1], wCount)
		if err != nil {
			return err
		}
		out := make([]float32, count)
		if err := simdConv2DFloat32(ctx, x, w, out, xDims, wDims, outDims, pad, params.groups); err != nil {
			return err
		}
		return writeSIMDFloat32(call.Outputs[0], out)
	}
	x, err := readSIMDFloat64(call.Inputs[0], xCount)
	if err != nil {
		return err
	}
	w, err := readSIMDFloat64(call.Inputs[1], wCount)
	if err != nil {
		return err
	}
	out := make([]float64, count)
	if err := simdConv2DFloat64(ctx, x, w, out, xDims, wDims, outDims, pad, params.groups); err != nil {
		return err
	}
	return writeSIMDFloat64(call.Outputs[0], out)
}

// executeStridedReductionFloat64 adalah pasangan float64 dari
// executeStridedReductionFloat32.
func executeStridedReductionFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	count, err := call.Inputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	a := make([]float64, count)
	if err := stageStridedFloat64(call.Inputs[0], count, a); err != nil {
		return err
	}
	sum, err := simdReduceSumFloat64(ctx, a)
	if err != nil {
		return err
	}
	if spec.Operation == OpMean {
		sum /= float64(len(a))
	}
	if err := writeFloat(call.Outputs[0], 0, dtype.Float64, sum); err != nil {
		return err
	}
	return nil
}
