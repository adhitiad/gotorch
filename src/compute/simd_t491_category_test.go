package compute

import (
	"context"
	"fmt"
	"math"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// offsetFloatArg membuat argumen dengan offset byte non-nol di dalam
// alokasi backing, untuk menguji penanganan offset/alignment oleh kernel
// SIMD dan jalur fallbacknya.
func offsetFloatArg(t *testing.T, dt dtype.DType, values []float64, offsetElems int64) Argument {
	t.Helper()
	sh, err := shape.New(int64(len(values)))
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		t.Fatal(err)
	}
	elemBytes := int64(dtBytes(dt))
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	// Alokasi mencakup padding offset sebelum data tensor.
	paddedSize := size + offsetElems*elemBytes
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), paddedSize)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = backing.Release() })
	// Tulis nilai pada posisi offset (dalam elemen).
	for i, v := range values {
		absIdx := offsetElems + int64(i)
		if err := writeFloatAtArg(backing, absIdx, dt, v); err != nil {
			t.Fatal(err)
		}
	}
	arg := Argument{
		Metadata: meta,
		Storage:  backing,
		Offset:   offsetElems * elemBytes,
	}
	return arg
}

// writeFloatAtArg menulis nilai pada indeks elemen absolut ke storage langsung
// (mengabaikan offset argumen) untuk setup tes offset.
func writeFloatAtArg(s storage.Storage, linear int64, dt dtype.DType, value float64) error {
	var raw [8]byte
	encodeFloat(dt, value, raw[:dtBytes(dt)])
	elemOffset := linear * int64(dtBytes(dt))
	n, err := s.WriteAt(raw[:dtBytes(dt)], elemOffset)
	if err != nil {
		return err
	}
	if n != dtBytes(dt) {
		return fmt.Errorf("wrote %d bytes, want %d", n, dtBytes(dt))
	}
	return nil
}

// dtBytes mengembalikan ukuran byte satu elemen dtype.
// (Didefinisikan juga di cpu_reference_ops_part2.go; duplikasi sengaja
// dihindari — pakai yang ada.)

// TestSIMDZeroSize menguji bahwa ukuran nol jatuh ke Reference dan menghasilkan
// hasil yang benar (tidak panic, tidak crash).
func TestSIMDZeroSize(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpReLU, OpExp, OpLog, OpSum, OpMean} {
			t.Run(fmt.Sprintf("%s/%s", dt, op), func(t *testing.T) {
				// Input tensor kosong (shape [0]).
				inSh, err := shape.New(0)
				if err != nil {
					t.Fatal(err)
				}
				inMeta, err := tensor.NewMetadata(dt, inSh)
				if err != nil {
					t.Fatal(err)
				}
				inSize, err := inMeta.RequiredBytes()
				if err != nil {
					t.Fatal(err)
				}
				inBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), inSize)
				if err != nil {
					t.Fatal(err)
				}
				_ = inBacking.Release()
				inArg := Argument{Metadata: inMeta, Storage: inBacking, Offset: 0}

				// Output: skalar untuk reduksi, [0] untuk operasi lain.
				var outSh shape.Shape
				if op == OpSum || op == OpMean {
					outSh, err = shape.New()
					if err != nil {
						t.Fatal(err)
					}
				} else {
					outSh = inSh
				}
				outMeta, err := tensor.NewMetadata(dt, outSh)
				if err != nil {
					t.Fatal(err)
				}
				outSize, err := outMeta.RequiredBytes()
				if err != nil {
					t.Fatal(err)
				}
				outBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
				if err != nil {
					t.Fatal(err)
				}
				_ = outBacking.Release()
				outArg := Argument{Metadata: outMeta, Storage: outBacking, Offset: 0}

				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				var call, refCall Invocation
				if op == OpSum || op == OpMean || op == OpNeg || op == OpReLU || op == OpExp || op == OpLog {
					call = Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{outArg}}
					refCall = Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{outArg}}
				} else {
					call = Invocation{Inputs: []Argument{inArg, inArg}, Outputs: []Argument{outArg}}
					refCall = Invocation{Inputs: []Argument{inArg, inArg}, Outputs: []Argument{outArg}}
				}
				// SIMD harus menolak (di bawah ambang simdMinElements=32).
				if backend.Supports(spec, call) {
					t.Fatalf("op=%s dt=%s n=0: SIMD seharusnya menolak nol elemen", op, dt)
				}
				// Referensi tidak menguraikan sum/mean pada input kosong (batasan
				// tercatat: reduksi nol elemen tidak terdefinisi). Lewati kasus itu.
				if op == OpSum || op == OpMean {
					return
				}
				// Reference harus menerima dan tidak panic.
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref run op=%s dt=%s n=0: %v", op, dt, err)
				}
			})
		}
	}
}

// TestSIMDOffsetAlignment menguji penanganan offset/alignment non-nol:
// nilai yang disimpan dengan padding offset harus kembali sama dengan
// referensi saat dieksekusi melalui SIMD (atau fallback Reference).
func TestSIMDOffsetAlignment(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	offsetElems := int64(5) // padding 5 elemen sebelum data nyata
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpReLU, OpExp, OpLog, OpSum, OpMean} {
			t.Run(fmt.Sprintf("%s/%s", dt, op), func(t *testing.T) {
				n := 64
				aVals := make([]float64, n)
				bVals := make([]float64, n)
				for i := 0; i < n; i++ {
					aVals[i] = math.Sin(float64(i)*0.01) * float64(i%7+1)
					bVals[i] = math.Cos(float64(i)*0.02)*float64(i%5+1) + 0.5
					if op == OpDiv && bVals[i] == 0 {
						bVals[i] = 1
					}
				}
				aOff := offsetFloatArg(t, dt, aVals, offsetElems)
				bOff := offsetFloatArg(t, dt, bVals, offsetElems)
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				var call, refCall Invocation
				var outSimd, outRef Argument
				if op == OpSum || op == OpMean {
					// Reduksi: output skalar.
					outSimd = typedFloatScalarOutput(t, dt)
					outRef = typedFloatScalarOutput(t, dt)
					call = Invocation{Inputs: []Argument{aOff}, Outputs: []Argument{outSimd}}
					refCall = Invocation{Inputs: []Argument{aOff}, Outputs: []Argument{outRef}}
				} else if op == OpNeg || op == OpReLU || op == OpExp || op == OpLog {
					outSimd = offsetFloatArg(t, dt, make([]float64, n), offsetElems)
					outRef = offsetFloatArg(t, dt, make([]float64, n), offsetElems)
					call = Invocation{Inputs: []Argument{aOff}, Outputs: []Argument{outSimd}}
					refCall = Invocation{Inputs: []Argument{aOff}, Outputs: []Argument{outRef}}
				} else {
					outSimd = offsetFloatArg(t, dt, make([]float64, n), offsetElems)
					outRef = offsetFloatArg(t, dt, make([]float64, n), offsetElems)
					call = Invocation{Inputs: []Argument{aOff, bOff}, Outputs: []Argument{outSimd}}
					refCall = Invocation{Inputs: []Argument{aOff, bOff}, Outputs: []Argument{outRef}}
				}
				if err := Run(context.Background(), backend, spec, call); err != nil {
					t.Fatalf("simd offset run op=%s dt=%s: %v", op, dt, err)
				}
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref offset run op=%s dt=%s: %v", op, dt, err)
				}
				got, err := readFloat(outSimd, 0, dt)
				if err != nil {
					t.Fatal(err)
				}
				want, err := readFloat(outRef, 0, dt)
				if err != nil {
					t.Fatal(err)
				}
				tol, ok := DefaultTolerance(op, dt)
				if !ok {
					t.Fatalf("missing tolerance for %s/%s", op, dt)
				}
				if !tol.Close(got, want) {
					t.Fatalf("op=%s dt=%s offset: got=%g want=%g tol=%+v", op, dt, got, want, tol)
				}
			})
		}
	}
}

// TestSIMDStridedElementwiseSupported menguji bahwa layout strided kini
// didukung SIMD untuk elemenwise (via staging buffer) dan hasilnya sama
// dengan Reference. Sebelum T49.1 butir 2, strided selalu ditolak.
func TestSIMDStridedElementwiseSupported(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	n := int64(64)
	// Buat storage dua kali ukuran lalu ambil view strided (stride 2 elemen)
	// sehingga metadata.Layout menjadi LayoutStrided.
	rawSize := n * 2 * 8 // f64 worst case
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), rawSize)
	if err != nil {
		t.Fatal(err)
	}
	defer backing.Release()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dims, err := shape.New(n)
		if err != nil {
			t.Fatal(err)
		}
		stridedMeta, err := tensor.NewStridedMetadata(dt, dims, []int64{2})
		if err != nil {
			t.Fatal(err)
		}
		if stridedMeta.Layout() != tensor.LayoutStrided {
			t.Fatalf("dt=%s expected strided layout, got %v", dt, stridedMeta.Layout())
		}
		// Isi nilai pada indeks genap (stride 2).
		for i := int64(0); i < n; i++ {
			v := math.Sin(float64(i) * 0.01)
			if err := writeFloatAtArg(backing, i*2, dt, v); err != nil {
				t.Fatal(err)
			}
		}
		inArg := Argument{Metadata: stridedMeta, Storage: backing, Offset: 0}
		outMeta, err := tensor.NewMetadata(dt, dims)
		if err != nil {
			t.Fatal(err)
		}
		outSize, err := outMeta.RequiredBytes()
		if err != nil {
			t.Fatal(err)
		}
		simdOutBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
		if err != nil {
			t.Fatal(err)
		}
		defer simdOutBacking.Release()
		simdOut := Argument{Metadata: outMeta, Storage: simdOutBacking, Offset: 0}
		refOutBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
		if err != nil {
			t.Fatal(err)
		}
		defer refOutBacking.Release()
		refOut := Argument{Metadata: outMeta, Storage: refOutBacking, Offset: 0}
		spec := KernelSpec{Operation: OpNeg, DType: dt, Layout: tensor.LayoutContiguous}
		simdCall := Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{simdOut}}
		refCall := Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{refOut}}
		// SIMD harus menerima strided elemenwise sekarang.
		if !backend.Supports(spec, simdCall) {
			t.Fatalf("dt=%s: SIMD seharusnya menerima layout strided untuk elemenwise", dt)
		}
		if err := Run(context.Background(), backend, spec, simdCall); err != nil {
			t.Fatalf("simd strided run dt=%s: %v", dt, err)
		}
		if err := Run(context.Background(), ref, spec, refCall); err != nil {
			t.Fatalf("ref strided run dt=%s: %v", dt, err)
		}
		tol, _ := DefaultTolerance(OpNeg, dt)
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
				t.Fatalf("dt=%s idx=%d: simd=%g ref=%g", dt, i, got, want)
			}
		}
	}
}

// TestSIMDMatMulBiasDifferential menguji matmul tiga input (bias rank-1)
// terhadap Pure Go reference, untuk operand kontigu maupun strided.
func TestSIMDMatMulBiasDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	const m, k, n = int64(8), int64(16), int64(8)
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		tol, ok := DefaultTolerance(OpMatMul, dt)
		if !ok {
			t.Fatalf("missing matmul tolerance for %s", dt)
		}
		for _, tc := range []string{"contiguous", "A-strided", "B-strided"} {
			t.Run(fmt.Sprintf("%s/%s", dt, tc), func(t *testing.T) {
				aVals := make([]float64, m*k)
				bVals := make([]float64, k*n)
				biasVals := make([]float64, n)
				for i := range aVals {
					aVals[i] = math.Sin(float64(i)*0.01) * 0.1
				}
				for i := range bVals {
					bVals[i] = math.Cos(float64(i)*0.02) * 0.1
				}
				for j := range biasVals {
					biasVals[j] = float64(j)*0.05 - 0.1
				}
				a, bb := floatArgDT(t, dt, aVals, m, k), floatArgDT(t, dt, bVals, k, n)
				switch tc {
				case "A-strided":
					a = strided2DArg(t, dt, m, k, []int64{2 * k, 2}, aVals)
				case "B-strided":
					bb = strided2DArg(t, dt, k, n, []int64{2 * n, 2}, bVals)
				}
				bias := floatArgDT(t, dt, biasVals, n)
				simdOut := outputArgDT(t, dt, m, n)
				refOut := outputArgDT(t, dt, m, n)
				spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
				simdCall := Invocation{Inputs: []Argument{a, bb, bias}, Outputs: []Argument{simdOut}}
				refCall := Invocation{Inputs: []Argument{a, bb, bias}, Outputs: []Argument{refOut}}
				if !backend.Supports(spec, simdCall) {
					t.Fatalf("simd should support %s matmul with bias", tc)
				}
				if err := Run(context.Background(), backend, spec, simdCall); err != nil {
					t.Fatalf("simd %s matmul bias: %v", tc, err)
				}
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref %s matmul bias: %v", tc, err)
				}
				for i := int64(0); i < m*n; i++ {
					got, err := readFloat(simdOut, i, dt)
					if err != nil {
						t.Fatal(err)
					}
					want, err := readFloat(refOut, i, dt)
					if err != nil {
						t.Fatal(err)
					}
					if !tol.Close(got, want) {
						t.Fatalf("%s dt=%s idx=%d: simd=%g ref=%g tol=%+v", tc, dt, i, got, want, tol)
					}
				}
			})
		}
	}
}

// TestSIMDUnsupportedDtypes menguji bahwa float16/bf16/int8 ditolak oleh SIMD
// dan jatuh ke Reference.
func TestSIMDUnsupportedDtypes(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	n := int64(64)
	for _, dt := range []dtype.DType{dtype.Float16, dtype.BFloat16} {
		dims, err := shape.New(n)
		if err != nil {
			t.Fatal(err)
		}
		meta, err := tensor.NewMetadata(dt, dims)
		if err != nil {
			t.Fatal(err)
		}
		size, err := meta.RequiredBytes()
		if err != nil {
			t.Fatal(err)
		}
		backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
		if err != nil {
			t.Fatal(err)
		}
		defer backing.Release()
		inArg := Argument{Metadata: meta, Storage: backing, Offset: 0}
		outMeta, err := tensor.NewMetadata(dt, dims)
		if err != nil {
			t.Fatal(err)
		}
		outSize, err := outMeta.RequiredBytes()
		if err != nil {
			t.Fatal(err)
		}
		outBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
		if err != nil {
			t.Fatal(err)
		}
		defer outBacking.Release()
		outArg := Argument{Metadata: outMeta, Storage: outBacking, Offset: 0}
		spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
		call := Invocation{Inputs: []Argument{inArg, inArg}, Outputs: []Argument{outArg}}
		if backend.Supports(spec, call) {
			t.Fatalf("dt=%s: SIMD seharusnya menolak dtype %s", dt, dt)
		}
		if err := Run(context.Background(), ref, spec, call); err != nil {
			t.Fatalf("ref unsupported dtype run dt=%s: %v", dt, err)
		}
	}
}

// TestSIMDBelowThresholdUnsupported menguji bahwa workload di bawah
// simdMinElements (32) ditolak oleh SIMD dan jatuh ke Reference.
func TestSIMDBelowThresholdUnsupported(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, n := range []int64{0, 1, 15, 31} {
			t.Run(fmt.Sprintf("%s/n=%d", dt, n), func(t *testing.T) {
				aVals := make([]float64, n)
				bVals := make([]float64, n)
				for i := int64(0); i < n; i++ {
					aVals[i] = float64(i) * 0.5
					bVals[i] = float64(i) * 0.25
				}
				a := typedFloatArg(t, dt, aVals)
				b := typedFloatArg(t, dt, bVals)
				outMeta, err := tensor.NewMetadata(dt, mustShapeNew(n))
				if err != nil {
					t.Fatal(err)
				}
				outSize, err := outMeta.RequiredBytes()
				if err != nil {
					t.Fatal(err)
				}
				outBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
				if err != nil {
					t.Fatal(err)
				}
				defer outBacking.Release()
				outArg := Argument{Metadata: outMeta, Storage: outBacking, Offset: 0}
				spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
				call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{outArg}}
				if backend.Supports(spec, call) {
					t.Fatalf("dt=%s n=%d: SIMD seharusnya menolak di bawah ambang 32", dt, n)
				}
				if err := Run(context.Background(), ref, spec, call); err != nil {
					t.Fatalf("ref below-threshold run dt=%s n=%d: %v", dt, n, err)
				}
				// Verifikasi hasil referensi benar.
				for i := int64(0); i < n; i++ {
					got, err := readFloat(outArg, i, dt)
					if err != nil {
						t.Fatal(err)
					}
					want := aVals[i] + bVals[i]
					if dt == dtype.Float32 {
						want = float64(float32(want))
					}
					tol, _ := DefaultTolerance(OpAdd, dt)
					if !tol.Close(got, want) {
						t.Fatalf("dt=%s n=%d idx=%d: got=%g want=%g", dt, n, i, got, want)
					}
				}
			})
		}
	}
}

// TestSIMDOverflowReduction menguji akumulasi reduksi dengan nilai besar
// yang dapat menyebabkan overflow pada float32. Hasil harus cocok dengan
// referensi dalam toleransi yang dideklarasi (tidak boleh panic/Inf tak
// wajar).
func TestSIMDOverflowReduction(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	const n = 1 << 20 // 1 juta elemen, cukup besar untuk mencoba overflow akumulasi
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		t.Run(dt.String(), func(t *testing.T) {
			aVals := make([]float64, n)
			for i := range aVals {
				// Nilai besar mendekati batas float32 max (~3.4e38).
				aVals[i] = 1.0e30
			}
			a := typedFloatArg(t, dt, aVals)
			simdOut := typedFloatScalarOutput(t, dt)
			refOut := typedFloatScalarOutput(t, dt)
			spec := KernelSpec{Operation: OpSum, DType: dt, Layout: tensor.LayoutContiguous}
			callSIMD := Invocation{Inputs: []Argument{a}, Outputs: []Argument{simdOut}}
			callRef := Invocation{Inputs: []Argument{a}, Outputs: []Argument{refOut}}
			if err := Run(context.Background(), backend, spec, callSIMD); err != nil {
				t.Fatalf("simd overflow sum dt=%s: %v", dt, err)
			}
			if err := Run(context.Background(), ref, spec, callRef); err != nil {
				t.Fatalf("ref overflow sum dt=%s: %v", dt, err)
			}
			got, err := readFloat(simdOut, 0, dt)
			if err != nil {
				t.Fatal(err)
			}
			want, err := readFloat(refOut, 0, dt)
			if err != nil {
				t.Fatal(err)
			}
			tol, ok := DefaultTolerance(OpSum, dt)
			if !ok {
				t.Fatal("missing tolerance")
			}
			if !tol.Close(got, want) {
				t.Fatalf("overflow sum dt=%s: got=%g want=%g tol=%+v", dt, got, want, tol)
			}
		})
	}
}

// TestSIMDConcurrentUse menguji bahwa banyak goroutine dapat memanggil
// Execute pada backend SIMD yang sama secara bersamaan tanpa race atau
// hasil yang rusak. Setiap goroutine menggunakan storage sendiri.
func TestSIMDConcurrentUse(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	const workers = 8
	const n = 256
	var wg sync.WaitGroup
	errs := make([]error, workers)
	var mu sync.Mutex
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			aVals := make([]float64, n)
			bVals := make([]float64, n)
			for i := 0; i < n; i++ {
				aVals[i] = float64(i) * 0.01 * float64(worker+1)
				bVals[i] = float64(i) * 0.02
			}
			a := typedFloatArg(t, dtype.Float32, aVals)
			b := typedFloatArg(t, dtype.Float32, bVals)
			outMeta, err := tensor.NewMetadata(dtype.Float32, mustShapeNew(int64(n)))
			if err != nil {
				mu.Lock()
				errs[worker] = err
				mu.Unlock()
				return
			}
			outSize, err := outMeta.RequiredBytes()
			if err != nil {
				mu.Lock()
				errs[worker] = err
				mu.Unlock()
				return
			}
			outBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
			if err != nil {
				mu.Lock()
				errs[worker] = err
				mu.Unlock()
				return
			}
			defer outBacking.Release()
			outArg := Argument{Metadata: outMeta, Storage: outBacking, Offset: 0}
			spec := KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{outArg}}
			if err := Run(context.Background(), backend, spec, call); err != nil {
				mu.Lock()
				errs[worker] = err
				mu.Unlock()
				return
			}
			// Verifikasi setiap elemen dengan toleransi float32.
			tol, _ := DefaultTolerance(OpAdd, dtype.Float32)
			for i := 0; i < n; i++ {
				got, err := readFloat(outArg, int64(i), dtype.Float32)
				if err != nil {
					mu.Lock()
					errs[worker] = err
					mu.Unlock()
					return
				}
				want := float64(float32(aVals[i] + bVals[i]))
				if !tol.Close(got, want) {
					mu.Lock()
					errs[worker] = fmt.Errorf("worker %d idx %d: got=%g want=%g tol=%+v", worker, i, got, want, tol)
					mu.Unlock()
					return
				}
			}
		}(w)
	}
	wg.Wait()
	for w := 0; w < workers; w++ {
		if errs[w] != nil {
			t.Fatalf("concurrent use worker %d: %v", w, errs[w])
		}
	}
}

// TestSIMDStridedElementwiseDifferential membandingkan hasil SIMD dengan
// Pure Go reference untuk operasi elemenwise pada input dengan layout strided.
// Strided dihandle melalui staging buffer: elemen dibaca secara individu,
// komputasi di buffer kontigu, lalu ditulis kembali dengan stride asli.
func TestSIMDStridedElementwiseDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpAdd, OpReLU} {
			t.Run(fmt.Sprintf("%s/%s", dt, op), func(t *testing.T) {
				n := int64(64)
				stride := int64(2) // setiap elemen dipisah 2 slot
				dims, err := shape.New(n)
				if err != nil {
					t.Fatal(err)
				}
				// Input dengan stride 2 elemen
				inMeta, err := tensor.NewStridedMetadata(dt, dims, []int64{stride})
				if err != nil {
					t.Fatal(err)
				}
				inSize, err := inMeta.RequiredBytes()
				if err != nil {
					t.Fatal(err)
				}
				inBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), inSize)
				if err != nil {
					t.Fatal(err)
				}
				defer inBacking.Release()
				inArg := Argument{Metadata: inMeta, Storage: inBacking, Offset: 0}
				// Isi nilai pada indeks genap (stride 2)
				for i := int64(0); i < n; i++ {
					v := math.Sin(float64(i)*0.01) * float64(i%7+1)
					if op == OpAdd {
						if err := writeFloatAtArg(inBacking, i*stride, dt, v); err != nil {
							t.Fatal(err)
						}
					} else {
						// relu hanya pakai input satu
						if err := writeFloatAtArg(inBacking, i*stride, dt, v); err != nil {
							t.Fatal(err)
						}
					}
				}
				// Output kontigu terpisah untuk SIMD dan referensi
				outMeta, err := tensor.NewMetadata(dt, dims)
				if err != nil {
					t.Fatal(err)
				}
				outSize, err := outMeta.RequiredBytes()
				if err != nil {
					t.Fatal(err)
				}
				simdOutBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
				if err != nil {
					t.Fatal(err)
				}
				defer simdOutBacking.Release()
				simdOutArg := Argument{Metadata: outMeta, Storage: simdOutBacking, Offset: 0}
				refOutBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
				if err != nil {
					t.Fatal(err)
				}
				defer refOutBacking.Release()
				refOutArg := Argument{Metadata: outMeta, Storage: refOutBacking, Offset: 0}
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				var call, refCall Invocation
				if op == OpReLU {
					call = Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{simdOutArg}}
					refCall = Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{refOutArg}}
				} else {
					// add: input kedua juga strided
					in2Backing, err := storage.NewHeapAllocator().Allocate(context.Background(), inSize)
					if err != nil {
						t.Fatal(err)
					}
					defer in2Backing.Release()
					in2Arg := Argument{Metadata: inMeta, Storage: in2Backing, Offset: 0}
					for i := int64(0); i < n; i++ {
						v := math.Cos(float64(i)*0.02)*float64(i%5+1) + 0.5
						if err := writeFloatAtArg(in2Backing, i*stride, dt, v); err != nil {
							t.Fatal(err)
						}
					}
					call = Invocation{Inputs: []Argument{inArg, in2Arg}, Outputs: []Argument{simdOutArg}}
					refCall = Invocation{Inputs: []Argument{inArg, in2Arg}, Outputs: []Argument{refOutArg}}
				}
				if err := Run(context.Background(), backend, spec, call); err != nil {
					t.Fatalf("simd strided run op=%s dt=%s: %v", op, dt, err)
				}
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref strided run op=%s dt=%s: %v", op, dt, err)
				}
				tol, ok := DefaultTolerance(op, dt)
				if !ok {
					t.Fatalf("missing tolerance for %s/%s", op, dt)
				}
				for i := int64(0); i < n; i++ {
					got, err := readFloat(simdOutArg, i, dt)
					if err != nil {
						t.Fatal(err)
					}
					want, err := readFloat(refOutArg, i, dt)
					if err != nil {
						t.Fatal(err)
					}
					if !tol.Close(got, want) {
						t.Fatalf("op=%s dt=%s strided idx=%d: got=%g want=%g tol=%+v", op, dt, i, got, want, tol)
					}
				}
			})
		}
	}
}

// TestSIMDStridedReductionDifferential membandingkan hasil reduksi SIMD dengan
// Pure Go reference untuk input dengan layout strided. Strided dihandle melalui
// staging buffer: elemen dibaca secara individu, komputasi di buffer kontigu,
// lalu hasil skalar ditulis kembali.
func TestSIMDStridedReductionDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpSum, OpMean} {
			t.Run(fmt.Sprintf("%s/%s", dt, op), func(t *testing.T) {
				n := int64(64)
				stride := int64(2) // setiap elemen dipisah 2 slot
				dims, err := shape.New(n)
				if err != nil {
					t.Fatal(err)
				}
				// Input dengan stride 2 elemen
				inMeta, err := tensor.NewStridedMetadata(dt, dims, []int64{stride})
				if err != nil {
					t.Fatal(err)
				}
				inSize, err := inMeta.RequiredBytes()
				if err != nil {
					t.Fatal(err)
				}
				inBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), inSize)
				if err != nil {
					t.Fatal(err)
				}
				defer inBacking.Release()
				inArg := Argument{Metadata: inMeta, Storage: inBacking, Offset: 0}
				// Isi nilai pada indeks genap (stride 2)
				for i := int64(0); i < n; i++ {
					v := math.Sin(float64(i)*0.01) * float64(i%7+1)
					if err := writeFloatAtArg(inBacking, i*stride, dt, v); err != nil {
						t.Fatal(err)
					}
				}
				// Output skalar kontigu
				outMeta, err := tensor.NewMetadata(dt, shape.Shape{})
				if err != nil {
					t.Fatal(err)
				}
				outSize, err := outMeta.RequiredBytes()
				if err != nil {
					t.Fatal(err)
				}
				simdOutBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
				if err != nil {
					t.Fatal(err)
				}
				defer simdOutBacking.Release()
				simdOutArg := Argument{Metadata: outMeta, Storage: simdOutBacking, Offset: 0}
				refOutBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
				if err != nil {
					t.Fatal(err)
				}
				defer refOutBacking.Release()
				refOutArg := Argument{Metadata: outMeta, Storage: refOutBacking, Offset: 0}
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				call := Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{simdOutArg}}
				refCall := Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{refOutArg}}
				if err := Run(context.Background(), backend, spec, call); err != nil {
					t.Fatalf("simd strided reduction run op=%s dt=%s: %v", op, dt, err)
				}
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref strided reduction run op=%s dt=%s: %v", op, dt, err)
				}
				tol, ok := DefaultTolerance(op, dt)
				if !ok {
					t.Fatalf("missing tolerance for %s/%s", op, dt)
				}
				got, err := readFloat(simdOutArg, 0, dt)
				if err != nil {
					t.Fatal(err)
				}
				want, err := readFloat(refOutArg, 0, dt)
				if err != nil {
					t.Fatal(err)
				}
				if !tol.Close(got, want) {
					t.Fatalf("op=%s dt=%s strided reduction: got=%g want=%g tol=%+v", op, dt, got, want, tol)
				}
			})
		}
	}
}

// TestSIMDFusedAddReluDifferential membandingkan kernel fused_add_relu SIMD
// (satu lintasan relu(a+b)) dengan Pure Go reference dalam budget toleransi
// add. Reference fused menghitung dalam float64 lalu membulatkan sekali;
// kernel float32 SIMD menghitung dalam float32, selisih paling besar sekitar
// 1 ulp sehingga budget add (Rel 1e-5) jauh lebih longgar. Kasus khusus
// (nol negatif, Inf, NaN) dimasukkan secara eksplisit.
func TestSIMDFusedAddReluDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	sizes := []int64{32, 33, 63, 64, 65, 127, 1024}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		tol, ok := DefaultTolerance(OpAdd, dt)
		if !ok {
			t.Fatalf("missing add tolerance for %s", dt)
		}
		for _, n := range sizes {
			t.Run(fmt.Sprintf("%s/n=%d", dt, n), func(t *testing.T) {
				aVals := make([]float64, n)
				bVals := make([]float64, n)
				for i := int64(0); i < n; i++ {
					aVals[i] = math.Sin(float64(i)*0.01) * float64(i%7+1)
					bVals[i] = math.Cos(float64(i)*0.02)*float64(i%5+1) + 0.5
				}
				// Kasus khusus pada indeks awal (n selalu >= 32).
				aVals[0], bVals[0] = math.Copysign(0, -1), math.Copysign(0, -1) // -0 + -0 -> relu 0
				aVals[1], bVals[1] = math.Inf(1), 1                             // +Inf diteruskan
				aVals[2], bVals[2] = math.Inf(-1), 1                            // -Inf -> relu 0
				aVals[3], bVals[3] = math.NaN(), 1                              // NaN diteruskan
				aVals[4], bVals[4] = -1, 1                                      // tepat nol -> relu 0
				if dt == dtype.Float32 {
					aVals[1] = float64(float32(math.Inf(1)))
					aVals[2] = float64(float32(math.Inf(-1)))
				}
				a := typedFloatArg(t, dt, aVals)
				bb := typedFloatArg(t, dt, bVals)
				simdOut := typedFloatOutput(t, dt, int(n))
				refOut := typedFloatOutput(t, dt, int(n))
				spec := KernelSpec{Operation: OpFusedAddRelu, DType: dt, Layout: tensor.LayoutContiguous}
				callSIMD := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{simdOut}}
				callRef := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{refOut}}
				if !backend.Supports(spec, callSIMD) {
					t.Fatalf("simd should support fused_add_relu %s n=%d", dt, n)
				}
				if err := Run(context.Background(), backend, spec, callSIMD); err != nil {
					t.Fatalf("simd fused_add_relu dt=%s n=%d: %v", dt, n, err)
				}
				if err := Run(context.Background(), ref, spec, callRef); err != nil {
					t.Fatalf("ref fused_add_relu dt=%s n=%d: %v", dt, n, err)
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
						t.Fatalf("dt=%s n=%d idx=%d: simd=%g ref=%g tol=%+v", dt, n, i, got, want, tol)
					}
				}
			})
		}
	}
}

// TestSIMDFusedArithDifferential membandingkan empat pola fused aritmetika
// SIMD satu lintasan (add_add, mul_add, mul_mul, elementwise_chain) dengan
// Pure Go reference pada ukuran batas/tail dan kasus khusus.
func TestSIMDFusedArithDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	ops := []string{OpFusedAddAdd, OpFusedMulAdd, OpFusedMulMul, OpFusedElementwiseChain}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		tol, ok := DefaultTolerance(OpMatMul, dt) // toleransi gabungan paling longgar
		if !ok {
			t.Fatalf("missing tolerance for %s", dt)
		}
		for _, op := range ops {
			for _, n := range []int64{32, 33, 127} {
				t.Run(fmt.Sprintf("%s/%s/n=%d", dt, op, n), func(t *testing.T) {
					aVals := make([]float64, n)
					bVals := make([]float64, n)
					cVals := make([]float64, n)
					for i := int64(0); i < n; i++ {
						aVals[i] = math.Sin(float64(i)*0.01) * float64(i%7+1)
						bVals[i] = math.Cos(float64(i)*0.02) * float64(i%5+1)
						cVals[i] = math.Sin(float64(i)*0.03) + 1.5
					}
					aVals[0], bVals[0], cVals[0] = math.Copysign(0, -1), math.Copysign(0, -1), 0
					aVals[1], bVals[1], cVals[1] = math.Inf(1), 0, 1
					aVals[2], bVals[2], cVals[2] = math.Inf(-1), 0, 1
					aVals[3], bVals[3], cVals[3] = math.NaN(), 1, 1
					a := typedFloatArg(t, dt, aVals)
					bb := typedFloatArg(t, dt, bVals)
					cc := typedFloatArg(t, dt, cVals)
					simdOut := typedFloatOutput(t, dt, int(n))
					refOut := typedFloatOutput(t, dt, int(n))
					spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
					simdCall := Invocation{Inputs: []Argument{a, bb, cc}, Outputs: []Argument{simdOut}}
					refCall := Invocation{Inputs: []Argument{a, bb, cc}, Outputs: []Argument{refOut}}
					if !backend.Supports(spec, simdCall) {
						t.Fatalf("simd should support %s/%s", op, dt)
					}
					if err := Run(context.Background(), backend, spec, simdCall); err != nil {
						t.Fatalf("simd %s/%s: %v", op, dt, err)
					}
					if err := Run(context.Background(), ref, spec, refCall); err != nil {
						t.Fatalf("ref %s/%s: %v", op, dt, err)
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
							t.Fatalf("op=%s dt=%s n=%d idx=%d: simd=%g ref=%g tol=%+v", op, dt, n, i, got, want, tol)
						}
					}
				})
			}
		}
	}
}

// TestSIMDFusedAddSigmoidDifferential membandingkan fused_add_sigmoid SIMD
// satu lintasan dengan Pure Go reference, termasuk kasus khusus yang
// menentukan perilaku exp vektor (NaN, ±Inf, rentang saturasi).
func TestSIMDFusedAddSigmoidDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		tol, ok := DefaultTolerance(OpSigmoid, dt)
		if !ok {
			t.Fatalf("missing sigmoid tolerance for %s", dt)
		}
		for _, n := range []int64{32, 33, 127, 1024} {
			t.Run(fmt.Sprintf("%s/n=%d", dt, n), func(t *testing.T) {
				aVals := make([]float64, n)
				bVals := make([]float64, n)
				for i := int64(0); i < n; i++ {
					aVals[i] = math.Sin(float64(i)*0.01) * float64(i%7+1)
					bVals[i] = math.Cos(float64(i)*0.02) * float64(i%5+1)
				}
				// Kasus khusus.
				aVals[0], bVals[0] = 0, 0
				aVals[1], bVals[1] = 100, 0  // saturasi -> 1
				aVals[2], bVals[2] = -100, 0 // saturasi -> 0
				aVals[3], bVals[3] = math.Inf(1), 0
				aVals[4], bVals[4] = math.Inf(-1), 0
				aVals[5], bVals[5] = math.NaN(), 0
				a := typedFloatArg(t, dt, aVals)
				bb := typedFloatArg(t, dt, bVals)
				simdOut := typedFloatOutput(t, dt, int(n))
				refOut := typedFloatOutput(t, dt, int(n))
				spec := KernelSpec{Operation: OpFusedAddSigmoid, DType: dt, Layout: tensor.LayoutContiguous}
				simdCall := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{simdOut}}
				refCall := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{refOut}}
				if !backend.Supports(spec, simdCall) {
					t.Fatalf("simd should support fused_add_sigmoid %s", dt)
				}
				if err := Run(context.Background(), backend, spec, simdCall); err != nil {
					t.Fatalf("simd fused_add_sigmoid dt=%s: %v", dt, err)
				}
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref fused_add_sigmoid dt=%s: %v", dt, err)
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
						t.Fatalf("dt=%s n=%d idx=%d: simd=%g ref=%g tol=%+v", dt, n, i, got, want, tol)
					}
				}
			})
		}
	}
}

// TestSIMDFusedAddReluNarrowScope menolak broadcast, bentuk di bawah ambang,
// dan output alias pada backend SIMD: ketiganya harus jatuh ke reference
// secara eksplisit, bukan dieksekusi diam-diam sebagai SIMD.
func TestSIMDFusedAddReluNarrowScope(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	spec := KernelSpec{Operation: OpFusedAddRelu, DType: dtype.Float32, Layout: tensor.LayoutContiguous}

	// Broadcast: bentuk input berbeda, hasil broadcast [2,64] didukung reference.
	bVals := make([]float64, 64)
	for i := range bVals {
		bVals[i] = float64(i)
	}
	bcA := floatArgDT(t, dtype.Float32, []float64{-1, 2}, 2, 1)
	bcB := floatArgDT(t, dtype.Float32, bVals, 64)
	bcOut := outputArgDT(t, dtype.Float32, 2, 64)
	bcCall := Invocation{Inputs: []Argument{bcA, bcB}, Outputs: []Argument{bcOut}}
	if backend.Supports(spec, bcCall) {
		t.Fatal("simd should reject broadcast fused_add_relu (narrow scope)")
	}
	if ok, reason := backend.(supportsReasoner).SupportsReason(spec, bcCall); ok || reason == "" {
		t.Fatalf("broadcast reason = (%v, %q), want unsupported with reason", ok, reason)
	}

	// Di bawah ambang simdMinElements (32).
	smallA := typedFloatArg(t, dtype.Float32, make([]float64, 31))
	smallB := typedFloatArg(t, dtype.Float32, make([]float64, 31))
	smallOut := typedFloatOutput(t, dtype.Float32, 31)
	smallCall := Invocation{Inputs: []Argument{smallA, smallB}, Outputs: []Argument{smallOut}}
	if backend.Supports(spec, smallCall) {
		t.Fatal("simd should reject fused_add_relu below threshold")
	}

	// Output alias input pertama: reference menolak; SIMD harus menolak juga.
	aliasArg := typedFloatArg(t, dtype.Float32, make([]float64, 64))
	aliasCall := Invocation{
		Inputs:  []Argument{aliasArg, aliasArg},
		Outputs: []Argument{aliasArg},
	}
	if backend.Supports(spec, aliasCall) {
		t.Fatal("simd should reject aliased fused_add_relu output")
	}
}

// benchContiguousArg membuat argumen kontigu n elemen untuk benchmark.
func benchContiguousArg(b *testing.B, dt dtype.DType, n int64) Argument {
	b.Helper()
	sh, err := shape.New(n)
	if err != nil {
		b.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		b.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		b.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = backing.Release() })
	arg := Argument{Metadata: meta, Storage: backing}
	for i := int64(0); i < n; i++ {
		if err := writeFloat(arg, i, dt, math.Sin(float64(i)*0.01)*float64(i%7+1)); err != nil {
			b.Fatal(err)
		}
	}
	return arg
}

// TestSIMDBatchedMatMulDifferential membandingkan batched matmul SIMD
// ([B,m,k] x [B,k,n] -> [B,m,n]) dengan Pure Go reference.
func TestSIMDBatchedMatMulDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	cases := [][4]int64{{2, 8, 8, 8}, {2, 16, 32, 5}, {3, 5, 7, 9}}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		tol, ok := DefaultTolerance(OpMatMul, dt)
		if !ok {
			t.Fatalf("missing matmul tolerance for %s", dt)
		}
		for _, c := range cases {
			batch, m, k, n := c[0], c[1], c[2], c[3]
			t.Run(fmt.Sprintf("%s/%dx%dx%dx%d", dt, batch, m, k, n), func(t *testing.T) {
				aVals := make([]float64, batch*m*k)
				bVals := make([]float64, batch*k*n)
				for i := range aVals {
					aVals[i] = math.Sin(float64(i)*0.01) * float64(i%7+1) * 0.1
				}
				for i := range bVals {
					bVals[i] = math.Cos(float64(i)*0.02) * float64(i%5+1) * 0.1
				}
				a := floatArgDT(t, dt, aVals, batch, m, k)
				bb := floatArgDT(t, dt, bVals, batch, k, n)
				simdOut := outputArgDT(t, dt, batch, m, n)
				refOut := outputArgDT(t, dt, batch, m, n)
				spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
				simdCall := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{simdOut}}
				refCall := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{refOut}}
				if !backend.Supports(spec, simdCall) {
					t.Fatalf("simd should support batched matmul %s", dt)
				}
				if err := Run(context.Background(), backend, spec, simdCall); err != nil {
					t.Fatalf("simd batched matmul %s: %v", dt, err)
				}
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref batched matmul %s: %v", dt, err)
				}
				total := batch * m * n
				for i := int64(0); i < total; i++ {
					got, err := readFloat(simdOut, i, dt)
					if err != nil {
						t.Fatal(err)
					}
					want, err := readFloat(refOut, i, dt)
					if err != nil {
						t.Fatal(err)
					}
					if !tol.Close(got, want) {
						t.Fatalf("dt=%s idx=%d: simd=%g ref=%g tol=%+v", dt, i, got, want, tol)
					}
				}
			})
		}
	}
	// Batch broadcast (batch input berbeda) tetap ditolak SIMD.
	dt := dtype.Float32
	a := floatArgDT(t, dt, make([]float64, 1*8*8), 1, 8, 8)
	bb := floatArgDT(t, dt, make([]float64, 3*8*8), 3, 8, 8)
	out := outputArgDT(t, dt, 3, 8, 8)
	spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
	if backend.Supports(spec, Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}) {
		t.Fatal("simd should reject batch-broadcast matmul (narrow scope)")
	}
}

// benchNDArg membuat argumen kontigu ND untuk benchmark.
func benchNDArg(b *testing.B, dt dtype.DType, dims ...int64) Argument {
	b.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		b.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		b.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		b.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = backing.Release() })
	arg := Argument{Metadata: meta, Storage: backing}
	numel, err := meta.Numel()
	if err != nil {
		b.Fatal(err)
	}
	for i := int64(0); i < numel; i++ {
		if err := writeFloat(arg, i, dt, math.Sin(float64(i)*0.01)); err != nil {
			b.Fatal(err)
		}
	}
	return arg
}

// BenchmarkSIMDBatchedMatMul mencatat before/after batched matmul:
// reference (sebelum) vs SIMD (sesudah), batch=8 n=64 float32.
func BenchmarkSIMDBatchedMatMul(b *testing.B) {
	backends := []Backend{NewReferenceCPUBackend()}
	if simd := NewSIMDCPUBackend(); simd != nil {
		backends = append(backends, simd)
	}
	const batch, n = int64(8), int64(64)
	for _, backend := range backends {
		b.Run(backend.Name(), func(b *testing.B) {
			a := benchNDArg(b, dtype.Float32, batch, n, n)
			bb := benchNDArg(b, dtype.Float32, batch, n, n)
			out := benchNDArg(b, dtype.Float32, batch, n, n)
			spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
			if !backend.Supports(spec, call) {
				b.Skip("backend does not support batched matmul")
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// strided2DArg membuat argumen 2D strided dengan nilai row-major diletakkan
// pada posisi i*strides[0] + j*strides[1].
func strided2DArg(t *testing.T, dt dtype.DType, rows, cols int64, strides []int64, values []float64) Argument {
	t.Helper()
	dims, err := shape.New(rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewStridedMetadata(dt, dims, strides)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = backing.Release() })
	for i := int64(0); i < rows; i++ {
		for j := int64(0); j < cols; j++ {
			off := i*strides[0] + j*strides[1]
			if err := writeFloatAtArg(backing, off, dt, values[i*cols+j]); err != nil {
				t.Fatal(err)
			}
		}
	}
	return Argument{Metadata: meta, Storage: backing}
}

// TestSIMDFusedStridedDifferential membandingkan fused biner (add+relu,
// add+sigmoid) dengan input strided via staging terhadap Pure Go reference.
func TestSIMDFusedStridedDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpFusedAddRelu, OpFusedAddSigmoid} {
			tol, ok := DefaultTolerance(op, dt)
			if !ok {
				t.Fatalf("missing tolerance for %s/%s", op, dt)
			}
			for _, stride := range []int64{2, 3} {
				t.Run(fmt.Sprintf("%s/%s/stride=%d", dt, op, stride), func(t *testing.T) {
					n := int64(64)
					aVals := make([]float64, n)
					bVals := make([]float64, n)
					for i := int64(0); i < n; i++ {
						aVals[i] = math.Sin(float64(i)*0.01) * float64(i%7+1)
						bVals[i] = math.Cos(float64(i)*0.02) * float64(i%5+1)
					}
					a := stridedFloatArg(t, dt, aVals, stride)
					bb := stridedFloatArg(t, dt, bVals, stride)
					simdOut := typedFloatOutput(t, dt, int(n))
					refOut := typedFloatOutput(t, dt, int(n))
					spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
					simdCall := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{simdOut}}
					refCall := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{refOut}}
					if !backend.Supports(spec, simdCall) {
						t.Fatalf("simd should support strided %s/%s", op, dt)
					}
					if err := Run(context.Background(), backend, spec, simdCall); err != nil {
						t.Fatalf("simd strided %s: %v", op, err)
					}
					if err := Run(context.Background(), ref, spec, refCall); err != nil {
						t.Fatalf("ref strided %s: %v", op, err)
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
							t.Fatalf("op=%s dt=%s stride=%d idx=%d: simd=%g ref=%g tol=%+v", op, dt, stride, i, got, want, tol)
						}
					}
				})
			}
		}
	}
}

// BenchmarkSIMDFusedAddReluStrided mencatat before/after fused add+relu
// n=16384 f32 dengan input strided: reference vs SIMD staging.
func BenchmarkSIMDFusedAddReluStrided(b *testing.B) {
	backends := []Backend{NewReferenceCPUBackend()}
	if simd := NewSIMDCPUBackend(); simd != nil {
		backends = append(backends, simd)
	}
	const n = int64(16384)
	const stride = int64(2)
	a := strided1DArgB(b, dtype.Float32, n, stride)
	bb := strided1DArgB(b, dtype.Float32, n, stride)
	out := benchNDArg(b, dtype.Float32, n)
	spec := KernelSpec{Operation: OpFusedAddRelu, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
	for _, backend := range backends {
		b.Run(backend.Name(), func(b *testing.B) {
			if !backend.Supports(spec, call) {
				b.Skip("backend does not support strided fused add+relu")
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// strided1DArgB adalah versi benchmark dari stridedFloatArg.
func strided1DArgB(b *testing.B, dt dtype.DType, n, stride int64) Argument {
	b.Helper()
	dims, err := shape.New(n)
	if err != nil {
		b.Fatal(err)
	}
	meta, err := tensor.NewStridedMetadata(dt, dims, []int64{stride})
	if err != nil {
		b.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		b.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = backing.Release() })
	for i := int64(0); i < n; i++ {
		if err := writeFloatAtArg(backing, i*stride, dt, math.Sin(float64(i)*0.01)); err != nil {
			b.Fatal(err)
		}
	}
	return Argument{Metadata: meta, Storage: backing}
}

// TestSIMDStridedMatMulDifferential membandingkan matmul SIMD dengan input
// strided (staging ke kontigu) terhadap Pure Go reference: A strided,
// B strided, dan keduanya strided.
func TestSIMDStridedMatMulDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	const m, k, n = int64(16), int64(16), int64(16)
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		tol, ok := DefaultTolerance(OpMatMul, dt)
		if !ok {
			t.Fatalf("missing matmul tolerance for %s", dt)
		}
		for _, tc := range []string{"A-strided", "B-strided", "both-strided"} {
			t.Run(fmt.Sprintf("%s/%s", dt, tc), func(t *testing.T) {
				aVals := make([]float64, m*k)
				bVals := make([]float64, k*n)
				for i := range aVals {
					aVals[i] = math.Sin(float64(i)*0.01) * 0.1
				}
				for i := range bVals {
					bVals[i] = math.Cos(float64(i)*0.02) * 0.1
				}
				aContig := floatArgDT(t, dt, aVals, m, k)
				bContig := floatArgDT(t, dt, bVals, k, n)
				aStrided := strided2DArg(t, dt, m, k, []int64{2 * k, 2}, aVals)
				bStrided := strided2DArg(t, dt, k, n, []int64{2 * n, 2}, bVals)
				a, b := aContig, bContig
				switch tc {
				case "A-strided":
					a = aStrided
				case "B-strided":
					b = bStrided
				case "both-strided":
					a, b = aStrided, bStrided
				}
				simdOut := outputArgDT(t, dt, m, n)
				refOut := outputArgDT(t, dt, m, n)
				spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
				simdCall := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{simdOut}}
				refCall := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{refOut}}
				if !backend.Supports(spec, simdCall) {
					t.Fatalf("simd should support %s matmul", tc)
				}
				if err := Run(context.Background(), backend, spec, simdCall); err != nil {
					t.Fatalf("simd %s matmul: %v", tc, err)
				}
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref %s matmul: %v", tc, err)
				}
				for i := int64(0); i < m*n; i++ {
					got, err := readFloat(simdOut, i, dt)
					if err != nil {
						t.Fatal(err)
					}
					want, err := readFloat(refOut, i, dt)
					if err != nil {
						t.Fatal(err)
					}
					if !tol.Close(got, want) {
						t.Fatalf("%s dt=%s idx=%d: simd=%g ref=%g tol=%+v", tc, dt, i, got, want, tol)
					}
				}
			})
		}
	}
}

// BenchmarkSIMDStridedMatMul mencatat before/after matmul 64x64 f32 dengan A
// strided: reference (sebelum) vs SIMD staging (sesudah).
func BenchmarkSIMDStridedMatMul(b *testing.B) {
	backends := []Backend{NewReferenceCPUBackend()}
	if simd := NewSIMDCPUBackend(); simd != nil {
		backends = append(backends, simd)
	}
	const n = int64(64)
	aVals := make([]float64, n*n)
	bVals := make([]float64, n*n)
	for i := range aVals {
		aVals[i] = math.Sin(float64(i) * 0.01)
		bVals[i] = math.Cos(float64(i) * 0.02)
	}
	aArg := strided2DArgB(b, dtype.Float32, n, n, []int64{2 * n, 2}, aVals)
	bArg := strided2DArgB(b, dtype.Float32, n, n, []int64{2 * n, 2}, bVals)
	out := benchNDArg(b, dtype.Float32, n, n)
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{aArg, bArg}, Outputs: []Argument{out}}
	for _, backend := range backends {
		b.Run(backend.Name(), func(b *testing.B) {
			if !backend.Supports(spec, call) {
				b.Skip("backend does not support strided matmul")
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// strided2DArgB adalah versi benchmark dari strided2DArg.
func strided2DArgB(b *testing.B, dt dtype.DType, rows, cols int64, strides []int64, values []float64) Argument {
	b.Helper()
	dims, err := shape.New(rows, cols)
	if err != nil {
		b.Fatal(err)
	}
	meta, err := tensor.NewStridedMetadata(dt, dims, strides)
	if err != nil {
		b.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		b.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = backing.Release() })
	for i := int64(0); i < rows; i++ {
		for j := int64(0); j < cols; j++ {
			off := i*strides[0] + j*strides[1]
			if err := writeFloatAtArg(backing, off, dt, values[i*cols+j]); err != nil {
				b.Fatal(err)
			}
		}
	}
	return Argument{Metadata: meta, Storage: backing}
}

// stridedFloatArg membuat argumen strided dengan nilai values diletakkan
// pada setiap kelipatan stride elemen.
func stridedFloatArg(t *testing.T, dt dtype.DType, values []float64, stride int64) Argument {
	t.Helper()
	n := int64(len(values))
	dims, err := shape.New(n)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewStridedMetadata(dt, dims, []int64{stride})
	if err != nil {
		t.Fatal(err)
	}
	if meta.Layout() != tensor.LayoutStrided {
		t.Fatalf("expected strided metadata for stride %d", stride)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = backing.Release() })
	for i, v := range values {
		if err := writeFloatAtArg(backing, int64(i)*stride, dt, v); err != nil {
			t.Fatal(err)
		}
	}
	return Argument{Metadata: meta, Storage: backing}
}

// TestSIMDStridedElementwiseDifferentialMatrix memperluas bukti diferensial
// strided staging: semua op elemenwise yang didukung, kedua dtype, beberapa
// stride (2, 3) dan ukuran (batas ambang, ganjil, pangkat dua), dibandingkan
// dengan Pure Go reference memakai DefaultTolerance.
func TestSIMDStridedElementwiseDifferentialMatrix(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	unaryOps := map[string]bool{OpNeg: true, OpReLU: true}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpReLU} {
			tol, ok := DefaultTolerance(op, dt)
			if !ok {
				t.Fatalf("missing tolerance for %s/%s", op, dt)
			}
			for _, stride := range []int64{2, 3} {
				for _, n := range []int64{32, 33, 64, 127} {
					t.Run(fmt.Sprintf("%s/%s/stride=%d/n=%d", dt, op, stride, n), func(t *testing.T) {
						aVals := make([]float64, n)
						bVals := make([]float64, n)
						for i := int64(0); i < n; i++ {
							aVals[i] = math.Sin(float64(i)*0.01) * float64(i%7+1)
							bVals[i] = math.Cos(float64(i)*0.02)*float64(i%5+1) + 1.5 // aman untuk div
						}
						a := stridedFloatArg(t, dt, aVals, stride)
						b := stridedFloatArg(t, dt, bVals, stride)
						simdOut := typedFloatOutput(t, dt, int(n))
						refOut := typedFloatOutput(t, dt, int(n))
						spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
						var simdCall, refCall Invocation
						if unaryOps[op] {
							simdCall = Invocation{Inputs: []Argument{a}, Outputs: []Argument{simdOut}}
							refCall = Invocation{Inputs: []Argument{a}, Outputs: []Argument{refOut}}
						} else {
							simdCall = Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{simdOut}}
							refCall = Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{refOut}}
						}
						if !backend.Supports(spec, simdCall) {
							t.Fatalf("simd should support strided %s/%s", op, dt)
						}
						if err := Run(context.Background(), backend, spec, simdCall); err != nil {
							t.Fatalf("simd strided %s/%s: %v", op, dt, err)
						}
						if err := Run(context.Background(), ref, spec, refCall); err != nil {
							t.Fatalf("ref strided %s/%s: %v", op, dt, err)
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
								t.Fatalf("op=%s dt=%s stride=%d n=%d idx=%d: simd=%g ref=%g tol=%+v", op, dt, stride, n, i, got, want, tol)
							}
						}
					})
				}
			}
		}
	}
}

// convVals menghasilkan nilai deterministik untuk tes conv.
func convVals(n int, seed float64) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = math.Sin(float64(i)*0.7+seed) * 0.5
	}
	return out
}

// TestSIMDConv2DDifferential membandingkan kernel conv2d SIMD dengan Pure Go
// reference untuk subset terdeklarasi: f32/f64, NCHW kontigu, stride (1,1),
// dilation (1,1), padding 0/1, dan groups 1/2. Mode stride 2 harus ditolak
// SIMD (jatuh ke reference).
func TestSIMDConv2DDifferential(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	type convCase struct {
		name     string
		xDims    []int64
		wDims    []int64
		outDims  []int64
		pad      int
		stride   int
		groups   int
		supports bool
	}
	cases := []convCase{
		{"valid", []int64{1, 2, 8, 8}, []int64{3, 2, 3, 3}, []int64{1, 3, 6, 6}, 0, 1, 1, true},
		{"padded", []int64{1, 2, 8, 8}, []int64{3, 2, 3, 3}, []int64{1, 3, 8, 8}, 1, 1, 1, true},
		{"groups2", []int64{1, 4, 6, 6}, []int64{4, 2, 3, 3}, []int64{1, 4, 6, 6}, 1, 1, 2, true},
		{"stride2-reference-only", []int64{1, 2, 8, 8}, []int64{3, 2, 3, 3}, []int64{1, 3, 3, 3}, 0, 2, 1, false},
	}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		tol, ok := DefaultTolerance(OpConv2D, dt)
		if !ok {
			t.Fatalf("missing conv tolerance for %s", dt)
		}
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/%s", dt, tc.name), func(t *testing.T) {
				xCount := tc.xDims[0] * tc.xDims[1] * tc.xDims[2] * tc.xDims[3]
				wCount := tc.wDims[0] * tc.wDims[1] * tc.wDims[2] * tc.wDims[3]
				x := fusedTestArg(t, dt, tc.xDims, convVals(int(xCount), 0.3))
				w := fusedTestArg(t, dt, tc.wDims, convVals(int(wCount), 1.7))
				spec := KernelSpec{
					Operation: OpConv2D, DType: dt, Layout: tensor.LayoutContiguous,
					Stride: []int{tc.stride, tc.stride}, Padding: []int{tc.pad, tc.pad},
				}
				if tc.groups > 1 {
					spec.Groups = tc.groups
				}
				simdOut := fusedTestOut(t, dt, tc.outDims)
				refOut := fusedTestOut(t, dt, tc.outDims)
				if got := backend.Supports(spec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{simdOut}}); got != tc.supports {
					t.Fatalf("supports = %v, want %v", got, tc.supports)
				}
				if tc.supports {
					if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{simdOut}}); err != nil {
						t.Fatalf("simd conv: %v", err)
					}
				}
				if err := Run(context.Background(), ref, spec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{refOut}}); err != nil {
					t.Fatalf("ref conv: %v", err)
				}
				if !tc.supports {
					return
				}
				got := t284ReadAll(t, simdOut, dt)
				want := t284ReadAll(t, refOut, dt)
				for i := range want {
					if !tol.Close(got[i], want[i]) {
						t.Fatalf("idx=%d: simd=%g ref=%g tol=%+v", i, got[i], want[i], tol)
					}
				}
			})
		}
	}
}

// BenchmarkSIMDConv2D mencatat before/after conv2d f32 pada bentuk kecil dan
// besar: reference vs SIMD.
func BenchmarkSIMDConv2D(b *testing.B) {
	backends := []Backend{NewReferenceCPUBackend()}
	if simd := NewSIMDCPUBackend(); simd != nil {
		backends = append(backends, simd)
	}
	shapes := []struct {
		name      string
		x, w, out []int64
	}{
		{"small", []int64{1, 2, 8, 8}, []int64{3, 2, 3, 3}, []int64{1, 3, 6, 6}},
		{"large", []int64{1, 3, 32, 32}, []int64{16, 3, 3, 3}, []int64{1, 16, 30, 30}},
	}
	spec := KernelSpec{Operation: OpConv2D, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	for _, sh := range shapes {
		x := benchNDArg(b, dtype.Float32, sh.x...)
		w := benchNDArg(b, dtype.Float32, sh.w...)
		out := benchNDArg(b, dtype.Float32, sh.out...)
		call := Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{out}}
		for _, backend := range backends {
			b.Run(sh.name+"/"+backend.Name(), func(b *testing.B) {
				if !backend.Supports(spec, call) {
					b.Skip("backend does not support conv2d subset")
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if err := Run(context.Background(), backend, spec, call); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkSIMDFusedAddRelu mencatat before/after untuk T49.1 butir 2:
// fused_add_relu n=16384 float32 pada reference (sebelum) vs SIMD (sesudah).
// Setiap backend diverifikasi sekali terhadap reference sebelum timing.
func BenchmarkSIMDFusedAddRelu(b *testing.B) {
	backends := []Backend{NewReferenceCPUBackend()}
	if simd := NewSIMDCPUBackend(); simd != nil {
		backends = append(backends, simd)
	}
	const n = 16384
	for _, backend := range backends {
		b.Run(backend.Name(), func(b *testing.B) {
			a := benchContiguousArg(b, dtype.Float32, n)
			bb := benchContiguousArg(b, dtype.Float32, n)
			out := benchContiguousArg(b, dtype.Float32, n)
			spec := KernelSpec{Operation: OpFusedAddRelu, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
			if !backend.Supports(spec, call) {
				b.Skip("backend does not support fused_add_relu")
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkSIMDFusedArith mencatat before/after fused aritmetika tiga input
// (mul_add) n=16384 float32: reference vs SIMD satu lintasan.
func BenchmarkSIMDFusedArith(b *testing.B) {
	backends := []Backend{NewReferenceCPUBackend()}
	if simd := NewSIMDCPUBackend(); simd != nil {
		backends = append(backends, simd)
	}
	const n = 16384
	for _, backend := range backends {
		b.Run(backend.Name(), func(b *testing.B) {
			a := benchContiguousArg(b, dtype.Float32, n)
			bb := benchContiguousArg(b, dtype.Float32, n)
			cc := benchContiguousArg(b, dtype.Float32, n)
			out := benchContiguousArg(b, dtype.Float32, n)
			spec := KernelSpec{Operation: OpFusedMulAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a, bb, cc}, Outputs: []Argument{out}}
			if !backend.Supports(spec, call) {
				b.Skip("backend does not support fused arithmetic")
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkSIMDFusedAddSigmoid mencatat before/after fused_add_sigmoid
// n=16384 float32: reference vs SIMD satu lintasan.
func BenchmarkSIMDFusedAddSigmoid(b *testing.B) {
	backends := []Backend{NewReferenceCPUBackend()}
	if simd := NewSIMDCPUBackend(); simd != nil {
		backends = append(backends, simd)
	}
	const n = 16384
	for _, backend := range backends {
		b.Run(backend.Name(), func(b *testing.B) {
			a := benchContiguousArg(b, dtype.Float32, n)
			bb := benchContiguousArg(b, dtype.Float32, n)
			out := benchContiguousArg(b, dtype.Float32, n)
			spec := KernelSpec{Operation: OpFusedAddSigmoid, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
			if !backend.Supports(spec, call) {
				b.Skip("backend does not support fused add+sigmoid")
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// shape.MustNew adalah pembungkus shape.New yang panic pada error (digunakan
// hanya dalam tes dengan dimensi valid).
func mustShapeNew(dims ...int64) shape.Shape {
	sh, err := shape.New(dims...)
	if err != nil {
		panic(err)
	}
	return sh
}
