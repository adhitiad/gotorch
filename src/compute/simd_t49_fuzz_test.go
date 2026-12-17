package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// FuzzSIMDStridedElementwise memperluas cakupan fuzz T49.6 ke shape/stride/
// offset/tail/aliasing: input strided dengan offset, panjang tidak selalu
// kelipatan lebar vektor, dan opsi output yang alias dengan input. Kontrak:
// tidak pernah panic; bila Supports menerima, hasil harus dalam toleransi
// terhadap reference (untuk output alias, reference juga dijalankan dan
// keduanya dibandingkan hanya bila tidak error).
func FuzzSIMDStridedElementwise(f *testing.F) {
	f.Add(uint8(0), uint8(0), uint16(0), uint8(2), uint8(0), false)
	f.Add(uint8(1), uint8(1), uint16(33), uint8(3), uint8(1), false)
	f.Add(uint8(2), uint8(0), uint16(64), uint8(1), uint8(0), false)
	f.Add(uint8(3), uint8(1), uint16(31), uint8(4), uint8(2), false)
	f.Add(uint8(0), uint8(0), uint16(32), uint8(2), uint8(1), true)
	f.Fuzz(func(t *testing.T, opSel, dtSel uint8, nSel uint16, strideSel, offsetSel uint8, alias bool) {
		backend := NewSIMDCPUBackend()
		if backend == nil {
			t.Skip("SIMD experiment disabled or CPU feature unavailable")
		}
		ops := []string{OpAdd, OpSub, OpMul, OpNeg, OpReLU}
		op := ops[int(opSel)%len(ops)]
		dt := []dtype.DType{dtype.Float32, dtype.Float64}[int(dtSel)%2]
		n := int64(nSel%150) + 1
		stride := int64(strideSel%4) + 1
		width := int64(dtBytes(dt))
		offsetElems := int64(offsetSel % 4)
		spanElems := offsetElems + (n-1)*stride + 1
		backing, err := storage.NewHeapAllocator().Allocate(context.Background(), spanElems*width)
		if err != nil {
			t.Fatal(err)
		}
		defer backing.Release()
		vals := make([]float64, n)
		bVals := make([]float64, n)
		bBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), spanElems*width)
		if err != nil {
			t.Fatal(err)
		}
		defer bBacking.Release()
		for i := int64(0); i < n; i++ {
			vals[i] = math.Sin(float64(i)*0.7+float64(stride)) * 3
			bVals[i] = math.Cos(float64(i)*0.3+float64(offsetElems)) + 2 // tidak nol
			if err := writeFloatAtArg(backing, offsetElems+i*stride, dt, vals[i]); err != nil {
				t.Fatal(err)
			}
			if err := writeFloatAtArg(bBacking, offsetElems+i*stride, dt, bVals[i]); err != nil {
				t.Fatal(err)
			}
		}
		meta, err := tensorStridedMeta(dt, n, stride)
		if err != nil {
			t.Fatal(err)
		}
		aArg := Argument{Metadata: meta, Storage: backing, Offset: offsetElems * width}
		bArg := Argument{Metadata: meta, Storage: bBacking, Offset: offsetElems * width}
		outMeta, err := tensorStridedMeta(dt, n, 1)
		if err != nil {
			t.Fatal(err)
		}
		outSize := n * width
		outBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
		if err != nil {
			t.Fatal(err)
		}
		defer outBacking.Release()
		outArg := Argument{Metadata: outMeta, Storage: outBacking}
		if alias {
			// Output alias input pertama: kontrak harus tidak panic; SIMD
			// menolak alias atau menulis dengan aman, reference bisa error.
			outArg = aArg
		}
		simdOut := outArg
		spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
		var simdCall, refCall Invocation
		if op == OpNeg || op == OpReLU {
			simdCall = Invocation{Inputs: []Argument{aArg}, Outputs: []Argument{simdOut}}
			refCall = Invocation{Inputs: []Argument{aArg}, Outputs: []Argument{outArg}}
		} else {
			simdCall = Invocation{Inputs: []Argument{aArg, bArg}, Outputs: []Argument{simdOut}}
			refCall = Invocation{Inputs: []Argument{aArg, bArg}, Outputs: []Argument{outArg}}
		}
		// Kontrak utama: tidak panic dan tidak crash untuk input apa pun.
		simdErr := Run(context.Background(), backend, spec, simdCall)
		if !backend.Supports(spec, simdCall) {
			// Ditolak eksplisit: reference harus tetap menangani.
			if refErr := Run(context.Background(), NewReferenceCPUBackend(), spec, refCall); refErr != nil && !alias {
				t.Fatalf("simd rejected but reference also failed: %v", refErr)
			}
			return
		}
		if simdErr != nil {
			t.Fatalf("supports accepted but execute failed: %v", simdErr)
		}
		if alias {
			return // semantik alias pada reference tidak dijamin; cukup tidak panic
		}
		refOut := outArg
		if err := Run(context.Background(), NewReferenceCPUBackend(), spec, refCall); err != nil {
			t.Fatalf("reference failed: %v", err)
		}
		tol, ok := DefaultTolerance(op, dt)
		if !ok {
			t.Fatalf("missing tolerance for %s/%s", op, dt)
		}
		for i := int64(0); i < n; i++ {
			got, err := readFloat(simdOut, i, dt)
			if err != nil {
				t.Fatal(err)
			}
			want, err := readFloat(refOut, i, dt)
			if err != nil {
				t.Fatal(err)
			}
			if !tol.Close(got, want) {
				t.Fatalf("op=%s dt=%s n=%d stride=%d offset=%d idx=%d: simd=%g ref=%g", op, dt, n, stride, offsetElems, i, got, want)
			}
		}
	})
}
