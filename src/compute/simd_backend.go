//go:build goexperiment.simd && (amd64 || arm64)

package compute

import "context"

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

// runElementwise menjalankan kernel elemenwise SIMD secara serial berapa pun
// workers backend. Profil T49.5 (add f32 n=65536) menunjukkan kernel ini
// bandwidth-bound: workers=1 ~26.772 ns, workers=2 ~35.131 ns, workers=4
// ~35.524 ns. Membagi kerja hanya menambah overhead sinkronisasi, jadi
// oversubscription dicegah di sini; matmul/reduction/conv tetap memakai
// parallelFor karena terukur berskala.
func (b *simdCPUBackend) runElementwise(ctx context.Context, total int64, fn func(int64, int64) error) error {
	if total <= 0 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return fn(0, total)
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
func (b *simdCPUBackend) Supports(spec KernelSpec, call Invocation) bool {
	supported, _ := b.SupportsReason(spec, call)
	return supported
}
