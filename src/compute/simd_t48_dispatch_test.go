//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// t48DeclaredSIMDOps adalah daftar op yang boleh dideklarasikan sebagai
// coverage SIMD aktif. Daftar ini sengaja eksplisit: pelebaran di luar
// daftar harus disertai bukti diferensial dan dispatch seperti T48.2.
func t48DeclaredSIMDOps() map[string]bool {
	return map[string]bool{
		OpAdd: true, OpSub: true, OpMul: true, OpDiv: true,
		OpNeg: true, OpReLU: true, OpExp: true, OpLog: true,
		OpSum: true, OpMean: true, OpMatMul: true, OpFusedAddRelu: true,
		OpFusedAddSigmoid: true, OpConv2D: true,
		OpFusedAddAdd: true, OpFusedMulAdd: true, OpFusedMulMul: true, OpFusedElementwiseChain: true,
	}
}

func t48SIMDRegistry(t *testing.T, backend Backend) (*Registry, Backend) {
	t.Helper()
	registry := NewRegistry()
	if err := registry.RegisterKernel(KernelIdentity{
		Name: backend.Name(), Version: 1, Backend: backend.Kind(), Precedence: KernelPrecedenceSIMD,
	}, backend); err != nil {
		t.Fatalf("register SIMD: %v", err)
	}
	reference := NewReferenceCPUBackend()
	if err := registry.RegisterKernel(KernelIdentity{
		Name: reference.Name(), Version: 1, Backend: reference.Kind(), Precedence: KernelPrecedenceReference,
	}, reference); err != nil {
		t.Fatalf("register reference: %v", err)
	}
	t.Cleanup(func() { _ = registry.Close() })
	return registry, reference
}

func t48ConcreteCall(t *testing.T, op string, dt dtype.DType) (KernelSpec, Invocation) {
	t.Helper()
	spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
	dims := []int64{64}
	switch op {
	case OpSum, OpMean:
		in := t442OffsetArg(t, dt, dims, t442Pattern(64, 1), 0)
		return spec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{outputArgDT(t, dt)}}
	case OpMatMul:
		a := t442OffsetArg(t, dt, []int64{8, 8}, t442Pattern(64, 1), 0)
		b := t442OffsetArg(t, dt, []int64{8, 8}, t442Pattern(64, 2), 0)
		out := outputArgDT(t, dt, 8, 8)
		return spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}
	case OpConv2D:
		x := t442OffsetArg(t, dt, []int64{1, 2, 8, 8}, t442Pattern(128, 1), 0)
		w := t442OffsetArg(t, dt, []int64{3, 2, 3, 3}, t442Pattern(54, 2), 0)
		out := outputArgDT(t, dt, 1, 3, 6, 6)
		return spec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{out}}
	case OpFusedAddAdd, OpFusedMulAdd, OpFusedMulMul, OpFusedElementwiseChain:
		a := t442OffsetArg(t, dt, dims, t442Pattern(64, 1), 0)
		b := t442OffsetArg(t, dt, dims, t442Pattern(64, 2), 0)
		c := t442OffsetArg(t, dt, dims, t442Pattern(64, 3), 0)
		out := outputArgDT(t, dt, 64)
		return spec, Invocation{Inputs: []Argument{a, b, c}, Outputs: []Argument{out}}
	case OpAdd, OpSub, OpMul, OpDiv, OpMax, OpMin, OpFusedAddRelu, OpFusedAddSigmoid:
		a := t442OffsetArg(t, dt, dims, t442Pattern(64, 1), 0)
		b := t442OffsetArg(t, dt, dims, t442Pattern(64, 2), 0)
		out := outputArgDT(t, dt, 64)
		return spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}
	default:
		in := t442OffsetArg(t, dt, dims, t442Pattern(64, 1), 0)
		out := outputArgDT(t, dt, 64)
		return spec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}
	}
}

// TestT48SIMDCoverageMatchesRegistrySelection membuktikan rekonsiliasi
// eksplisit T44.1 §2: setiap entri coverage SIMD punya pemanggilan konkret
// yang diterima backend, dipilih registry, dan dilaporkan Explain tanpa
// fallback; op yang tidak dideklarasikan ditolak Supports. Bentuk kecil
// (di bawah ambang) harus jatuh ke reference dengan Fallback=true.
func TestT48SIMDCoverageMatchesRegistrySelection(t *testing.T) {
	backend := t442SIMDBackend(t)
	registry, reference := t48SIMDRegistry(t, backend)
	declared := t48DeclaredSIMDOps()
	coverage := DefaultCPUCoverage()

	seen := make(map[string]int)
	for _, entry := range coverage.Entries() {
		if entry.Backend != BackendSIMD {
			continue
		}
		if !declared[entry.Operation] ||
			(entry.DType != dtype.Float32 && entry.DType != dtype.Float64) ||
			entry.Layout != tensor.LayoutContiguous {
			t.Fatalf("SIMD coverage tak terduga: %+v", entry)
		}
		seen[entry.Operation]++
	}
	for op := range declared {
		if seen[op] != 2 {
			t.Fatalf("coverage SIMD untuk %q = %d entri, ingin 2 (float32/float64)", op, seen[op])
		}
	}

	undeclared := []string{
		OpAbs, OpSqrt, OpSigmoid, OpTanh, OpGt, OpLt, OpEq, OpMax, OpMin,
		OpSumAxes, OpMeanAxes, OpConcat, OpStack, OpSplit, OpWhere,
		OpGather, OpScatter, OpTranspose, OpReshape, OpSoftmax,
	}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for op := range declared {
			spec, call := t48ConcreteCall(t, op, dt)
			if !backend.Supports(spec, call) {
				t.Fatalf("backend SIMD menolak op terdeklarasi %s/%s", op, dt)
			}
			decision, err := registry.Explain(spec, call)
			if err != nil {
				t.Fatalf("Explain %s/%s: %v", op, dt, err)
			}
			if decision.Kind != BackendSIMD || decision.Selected != backend.Name() || decision.Fallback {
				t.Fatalf("Explain %s/%s = %+v, ingin SIMD tanpa fallback", op, dt, decision)
			}
		}
		for _, op := range undeclared {
			if _, ok := coverage.Lookup(op, dt, tensor.LayoutContiguous, BackendSIMD); ok {
				t.Fatalf("op tak terdaftar %s/%s punya coverage SIMD", op, dt)
			}
			spec, call := t48ConcreteCall(t, op, dt)
			if backend.Supports(spec, call) {
				t.Fatalf("Supports SIMD menerima op tak terdeklarasi %s/%s", op, dt)
			}
		}
	}

	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpReLU, OpSum, OpMean} {
			dims := []int64{31}
			out := outputArgDT(t, dt, 31)
			if op == OpSum || op == OpMean {
				out = outputArgDT(t, dt)
			}
			in := t442OffsetArg(t, dt, dims, t442Pattern(31, 1), 0)
			spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}
			if backend.Supports(spec, call) {
				t.Fatalf("Supports %s/%s menerima ukuran 31", op, dt)
			}
			decision, err := registry.Explain(spec, call)
			if err != nil {
				t.Fatalf("Explain fallback %s/%s: %v", op, dt, err)
			}
			if decision.Kind != BackendReference || decision.Selected != reference.Name() || !decision.Fallback {
				t.Fatalf("fallback %s/%s = %+v, ingin reference dengan Fallback=true", op, dt, decision)
			}
		}
	}
}
