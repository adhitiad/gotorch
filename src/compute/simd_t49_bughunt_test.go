package compute

import (
	"context"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// bughunt49SimdMinElements mencerminkan ambang SIMD compute (simdMinElements);
// didefinisikan lokal karena file tes ini tidak bertag goexperiment.simd.
const bughunt49SimdMinElements = 32

// tensorStridedMeta membuat metadata 1-D strided n elemen.
func tensorStridedMeta(dt dtype.DType, n, stride int64) (tensor.Metadata, error) {
	dims, err := shape.New(n)
	if err != nil {
		return tensor.Metadata{}, err
	}
	return tensor.NewStridedMetadata(dt, dims, []int64{stride})
}

// bughunt49RandomVals mengisi nilai deterministik dari seed.
func bughunt49RandomVals(rng *rand.Rand, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = rng.Float64()*4 - 2
	}
	return out
}

// TestBughunt49ConvSIMDProperty membandingkan conv2d SIMD dengan reference
// pada grid bentuk/padding/groups acak deterministik (stride/dilation 1,
// NCHW kontigu). Melewati bentuk di bawah ambang SIMD.
func TestBughunt49ConvSIMDProperty(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	rng := rand.New(rand.NewSource(0x49C0))
	ran := 0
	for trial := 0; trial < 40; trial++ {
		n := int64(1 + rng.Intn(2))
		xC := int64(1 + rng.Intn(4))
		xH := int64(1 + rng.Intn(9))
		xW := int64(1 + rng.Intn(9))
		outC := int64(1 + rng.Intn(4))
		kh := int64(1 + rng.Intn(3))
		kw := int64(1 + rng.Intn(3))
		groups := int64(1)
		if xC%2 == 0 && outC%2 == 0 && rng.Intn(2) == 0 {
			groups = 2
		}
		wC := xC / groups
		padH := rng.Intn(2)
		padW := rng.Intn(2)
		outH := xH + 2*int64(padH) - kh + 1
		outW := xW + 2*int64(padW) - kw + 1
		if outH < 1 || outW < 1 {
			continue
		}
		if n*outC*outH*outW < bughunt49SimdMinElements {
			continue
		}
		dt := dtype.Float32
		if trial%2 == 0 {
			dt = dtype.Float64
		}
		x := fusedTestArg(t, dt, []int64{n, xC, xH, xW}, bughunt49RandomVals(rng, int(n*xC*xH*xW)))
		w := fusedTestArg(t, dt, []int64{outC, wC, kh, kw}, bughunt49RandomVals(rng, int(outC*wC*kh*kw)))
		spec := KernelSpec{
			Operation: OpConv2D, DType: dt, Layout: tensor.LayoutContiguous,
			Stride: []int{1, 1}, Padding: []int{padH, padW},
		}
		if groups > 1 {
			spec.Groups = int(groups)
		}
		outDims := []int64{n, outC, outH, outW}
		simdOut := fusedTestOut(t, dt, outDims)
		refOut := fusedTestOut(t, dt, outDims)
		if !backend.Supports(spec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{simdOut}}) {
			t.Fatalf("trial %d: SIMD menolak bentuk terdeklarasi %v pad=(%d,%d) groups=%d", trial, outDims, padH, padW, groups)
		}
		if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{simdOut}}); err != nil {
			t.Fatalf("trial %d: simd conv: %v", trial, err)
		}
		if err := Run(context.Background(), ref, spec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{refOut}}); err != nil {
			t.Fatalf("trial %d: ref conv: %v", trial, err)
		}
		tol, _ := DefaultTolerance(OpConv2D, dt)
		got := t284ReadAll(t, simdOut, dt)
		want := t284ReadAll(t, refOut, dt)
		for i := range want {
			if !tol.Close(got[i], want[i]) {
				t.Fatalf("trial %d dt=%s idx=%d: simd=%g ref=%g tol=%+v dims x=%v w=%v out=%v pad=(%d,%d) groups=%d",
					trial, dt, i, got[i], want[i], tol, []int64{n, xC, xH, xW}, []int64{outC, wC, kh, kw}, outDims, padH, padW, groups)
			}
		}
		ran++
	}
	if ran < 10 {
		t.Fatalf("hanya %d trial tereksekusi; tes properti tidak cukup menutup grid", ran)
	}
}

// TestBughunt49StridedMatMulProperty membandingkan matmul SIMD dengan input
// strided (staging) terhadap reference pada bentuk/stride acak deterministik.
func TestBughunt49StridedMatMulProperty(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	rng := rand.New(rand.NewSource(0x49A7))
	for trial := 0; trial < 20; trial++ {
		m := int64(2 + rng.Intn(12))
		k := int64(2 + rng.Intn(12))
		n := int64(2 + rng.Intn(12))
		if m*n < bughunt49SimdMinElements {
			continue
		}
		dt := dtype.Float32
		if trial%2 == 0 {
			dt = dtype.Float64
		}
		// A strided [m,k] stride {2k,2}; B kontigu [k,n].
		aVals := bughunt49RandomVals(rng, int(m*k))
		bVals := bughunt49RandomVals(rng, int(k*n))
		a := strided2DArg(t, dt, m, k, []int64{2 * k, 2}, aVals)
		bb := fusedTestArg(t, dt, []int64{k, n}, bVals)
		simdOut := fusedTestOut(t, dt, []int64{m, n})
		refOut := fusedTestOut(t, dt, []int64{m, n})
		spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
		if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{simdOut}}); err != nil {
			t.Fatalf("trial %d: simd matmul: %v", trial, err)
		}
		if err := Run(context.Background(), ref, spec, Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{refOut}}); err != nil {
			t.Fatalf("trial %d: ref matmul: %v", trial, err)
		}
		tol, _ := DefaultTolerance(OpMatMul, dt)
		got := t284ReadAll(t, simdOut, dt)
		want := t284ReadAll(t, refOut, dt)
		for i := range want {
			if !tol.Close(got[i], want[i]) {
				t.Fatalf("trial %d dt=%s m=%d k=%d n=%d idx=%d: simd=%g ref=%g", trial, dt, m, k, n, i, got[i], want[i])
			}
		}
	}
}

// TestBughunt49StridedStorageOffset memastikan staging striden menghormati
// offset storage non-nol (regresi potensial pada directSpan relatif offset).
func TestBughunt49StridedStorageOffset(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	dt := dtype.Float64
	n := int64(64)
	const offsetElems, stride = int64(3), int64(2)
	vals := make([]float64, n)
	for i := range vals {
		vals[i] = math.Sin(float64(i)*0.1) * 2
	}
	stridedMeta, err := tensorStridedMeta(dt, n, stride)
	if err != nil {
		t.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), (offsetElems+(n-1)*stride+1)*8)
	if err != nil {
		t.Fatal(err)
	}
	defer backing.Release()
	for i := int64(0); i < n; i++ {
		if err := writeFloatAtArg(backing, offsetElems+i*stride, dt, vals[i]); err != nil {
			t.Fatal(err)
		}
	}
	src := Argument{Metadata: stridedMeta, Storage: backing, Offset: offsetElems * 8}
	outSimd := fusedTestOut(t, dt, []int64{n})
	outRef := fusedTestOut(t, dt, []int64{n})
	spec := KernelSpec{Operation: OpReLU, DType: dt, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{src}, Outputs: []Argument{outSimd}}); err != nil {
		t.Fatalf("simd relu: %v", err)
	}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: []Argument{src}, Outputs: []Argument{outRef}}); err != nil {
		t.Fatalf("ref relu: %v", err)
	}
	got := t284ReadAll(t, outSimd, dt)
	want := t284ReadAll(t, outRef, dt)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("idx=%d: simd=%g ref=%g", i, got[i], want[i])
		}
	}
}
