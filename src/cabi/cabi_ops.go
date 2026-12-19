package cabi

import (
	"context"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// refBackend adalah backend referensi Pure Go untuk operasi v2: portable,
// deterministik, dan aman untuk panggilan Execute konkuren (kontrak compute).
// Satu instance per proses; setiap panggilan Compute.Run independen.
var refBackend = compute.NewReferenceCPUBackend()

// tensorArgument membangun compute.Argument dari tensor (pola storage
// dipinjam, identik dengan CPUExecutor compiler).
func tensorArgument(t *tensor.Tensor) (compute.Argument, int32) {
	meta, err := t.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return compute.Argument{}, CodeInternal
	}
	st, offset, err := t.Storage()
	if err != nil {
		SetLastError("tensor storage: %v", err)
		return compute.Argument{}, CodeInternal
	}
	if st == nil {
		SetLastError("nil tensor storage")
		return compute.Argument{}, CodeInternal
	}
	return compute.Argument{Metadata: meta, Storage: st, Offset: offset}, CodeOK
}

// runOp memvalidasi input/output dan mengeksekusi satu kernel pada backend
// referensi. Tensor output dialokasikan pemanggil fungsi ini; kepemilikan
// handle-nya pindah ke pemanggil akhir (caller C wajib free).
func runOp(op string, dt dtype.DType, inTensors []*tensor.Tensor, outTensor *tensor.Tensor) int32 {
	inArgs := make([]compute.Argument, 0, len(inTensors))
	for _, t := range inTensors {
		arg, code := tensorArgument(t)
		if code != CodeOK {
			return code
		}
		inArgs = append(inArgs, arg)
	}
	outArg, code := tensorArgument(outTensor)
	if code != CodeOK {
		return code
	}
	spec := compute.KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
	call := compute.Invocation{Inputs: inArgs, Outputs: []compute.Argument{outArg}}
	if err := compute.Run(context.Background(), refBackend, spec, call); err != nil {
		SetLastError("kernel %s: %v", op, err)
		return CodeBackend
	}
	return CodeOK
}

// broadcastShape menghitung shape hasil broadcast untuk dua shape
// kanan-rata sesuai kontrak compute: setiap dimensi hasil adalah max, dan
// pasangan yang tidak kompatibel (keduanya != 1 dan berbeda) ditolak.
func broadcastShape(a, b []int64) ([]int64, bool) {
	rank := len(a)
	if len(b) > rank {
		rank = len(b)
	}
	out := make([]int64, rank)
	for i := 0; i < rank; i++ {
		var ai, bi int64 = 1, 1
		if off := rank - len(a); i >= off {
			ai = a[i-off]
		}
		if off := rank - len(b); i >= off {
			bi = b[i-off]
		}
		switch {
		case ai == bi:
			out[i] = ai
		case ai == 1:
			out[i] = bi
		case bi == 1:
			out[i] = ai
		default:
			return nil, false
		}
	}
	return out, true
}

// outShapeWithinLimit memeriksa numel shape keluaran terhadap batas
// MaxTensorElements dengan aritmetika aman-overflow. Shape yang Diturunkan
// (hasil broadcast / matmul) tidak melewati validateShape input C secara
// langsung, sehingga batasnya ditegakkan di sini sebelum alokasi apa pun
// (ADR-0025 keputusan 7: input tak tepercaya divalidasi sebelum alokasi).
// Dimensi input cabi dijamin <= 2^28, jadi product*d tidak pernah overflow
// int64 sebelum pemeriksaan batas.
func outShapeWithinLimit(shape []int64) bool {
	product := int64(1)
	for _, d := range shape {
		if d < 1 {
			return false
		}
		product *= d
		if product > MaxTensorElements {
			return false
		}
	}
	return product >= 1
}

// binaryOp mengeksekusi operasi elementwise biner. Shape mengikuti kontrak
// broadcast v2 (shape identik adalah kasus khusus yang kompatibel). Input
// tidak dimodifikasi; tensor hasil adalah alokasi baru yang terdaftar di
// tabel handle dan wajib dibebaskan pemanggil.
func binaryOp(op string, dt dtype.DType, ah, bh uint64) (uint64, int32) {
	clearLastError()
	ta, code := requireTensor(ah, dt)
	if code != CodeOK {
		return 0, code
	}
	tb, code := requireTensor(bh, dt)
	if code != CodeOK {
		return 0, code
	}
	metaA, err := ta.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return 0, CodeInternal
	}
	metaB, err := tb.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return 0, CodeInternal
	}
	var outShape []int64
	if metaA.Shape().Equal(metaB.Shape()) {
		outShape = metaA.Shape().Dims()
	} else {
		shapes, ok := broadcastShape(metaA.Shape().Dims(), metaB.Shape().Dims())
		if !ok {
			SetLastError("shape mismatch for %s: %s vs %s (not broadcastable)", op, metaA.Shape(), metaB.Shape())
			return 0, CodeShapeMismatch
		}
		outShape = shapes
	}
	// Shape keluaran broadcast adalah shape turunan: tegakkan batas elemen
	// sebelum alokasi (bug-hunt 2026-12-20, BUG-1).
	if !outShapeWithinLimit(outShape) {
		SetLastError("broadcast output for %s exceeds element limit %d: %s vs %s", op, MaxTensorElements, metaA.Shape(), metaB.Shape())
		return 0, CodeSizeLimit
	}
	out, err := tensor.NewTensor(dt, outShape...)
	if err != nil {
		SetLastError("allocate output: %v", err)
		return 0, CodeInternal
	}
	if code := runOp(op, dt, []*tensor.Tensor{ta, tb}, out); code != CodeOK {
		_ = out.Close()
		return 0, code
	}
	return handles.add(out), CodeOK
}

// unaryOp mengeksekusi operasi elementwise satu-input (shape tidak berubah).
func unaryOp(op string, dt dtype.DType, ah uint64) (uint64, int32) {
	clearLastError()
	ta, code := requireTensor(ah, dt)
	if code != CodeOK {
		return 0, code
	}
	meta, err := ta.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return 0, CodeInternal
	}
	out, err := tensor.NewTensor(dt, meta.Shape().Dims()...)
	if err != nil {
		SetLastError("allocate output: %v", err)
		return 0, CodeInternal
	}
	if code := runOp(op, dt, []*tensor.Tensor{ta}, out); code != CodeOK {
		_ = out.Close()
		return 0, code
	}
	return handles.add(out), CodeOK
}

// matMulOp mengalikan dua tensor rank-2 [M,K] x [K,N] menjadi [M,N]
// (matmul tidak menerima broadcasting).
func matMulOp(dt dtype.DType, ah, bh uint64) (uint64, int32) {
	clearLastError()
	ta, code := requireTensor(ah, dt)
	if code != CodeOK {
		return 0, code
	}
	tb, code := requireTensor(bh, dt)
	if code != CodeOK {
		return 0, code
	}
	metaA, err := ta.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return 0, CodeInternal
	}
	metaB, err := tb.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return 0, CodeInternal
	}
	dimsA, dimsB := metaA.Shape().Dims(), metaB.Shape().Dims()
	if len(dimsA) != 2 || len(dimsB) != 2 {
		SetLastError("matmul requires rank-2 tensors, got rank %d and %d", len(dimsA), len(dimsB))
		return 0, CodeInvalidArg
	}
	if dimsA[1] != dimsB[0] {
		SetLastError("matmul inner dimension mismatch: %d vs %d", dimsA[1], dimsB[0])
		return 0, CodeShapeMismatch
	}
	// Shape keluaran matmul adalah shape turunan: tegakkan batas elemen
	// sebelum alokasi (bug-hunt 2026-12-20, BUG-1).
	outShape := []int64{dimsA[0], dimsB[1]}
	if !outShapeWithinLimit(outShape) {
		SetLastError("matmul output exceeds element limit %d: [%d %d] x [%d %d]", MaxTensorElements, dimsA[0], dimsA[1], dimsB[0], dimsB[1])
		return 0, CodeSizeLimit
	}
	out, err := tensor.NewTensor(dt, outShape...)
	if err != nil {
		SetLastError("allocate output: %v", err)
		return 0, CodeInternal
	}
	if code := runOp(compute.OpMatMul, dt, []*tensor.Tensor{ta, tb}, out); code != CodeOK {
		_ = out.Close()
		return 0, code
	}
	return handles.add(out), CodeOK
}

// Operasi elementwise float32 (shapebroadcast identik).
func AddF32(a, b uint64) (uint64, int32)    { return binaryOp(compute.OpAdd, dtype.Float32, a, b) }
func SubF32(a, b uint64) (uint64, int32)    { return binaryOp(compute.OpSub, dtype.Float32, a, b) }
func MulF32(a, b uint64) (uint64, int32)    { return binaryOp(compute.OpMul, dtype.Float32, a, b) }
func DivF32(a, b uint64) (uint64, int32)    { return binaryOp(compute.OpDiv, dtype.Float32, a, b) }
func ReluF32(a uint64) (uint64, int32)      { return unaryOp(compute.OpReLU, dtype.Float32, a) }
func SigmoidF32(a uint64) (uint64, int32)   { return unaryOp(compute.OpSigmoid, dtype.Float32, a) }
func TanhF32(a uint64) (uint64, int32)      { return unaryOp(compute.OpTanh, dtype.Float32, a) }
func MatMulF32(a, b uint64) (uint64, int32) { return matMulOp(dtype.Float32, a, b) }

// Operasi elementwise float64 (shape broadcast identik).
func AddF64(a, b uint64) (uint64, int32)    { return binaryOp(compute.OpAdd, dtype.Float64, a, b) }
func SubF64(a, b uint64) (uint64, int32)    { return binaryOp(compute.OpSub, dtype.Float64, a, b) }
func MulF64(a, b uint64) (uint64, int32)    { return binaryOp(compute.OpMul, dtype.Float64, a, b) }
func DivF64(a, b uint64) (uint64, int32)    { return binaryOp(compute.OpDiv, dtype.Float64, a, b) }
func ReluF64(a uint64) (uint64, int32)      { return unaryOp(compute.OpReLU, dtype.Float64, a) }
func SigmoidF64(a uint64) (uint64, int32)   { return unaryOp(compute.OpSigmoid, dtype.Float64, a) }
func TanhF64(a uint64) (uint64, int32)      { return unaryOp(compute.OpTanh, dtype.Float64, a) }
func MatMulF64(a, b uint64) (uint64, int32) { return matMulOp(dtype.Float64, a, b) }
