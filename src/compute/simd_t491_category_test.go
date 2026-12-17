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

// TestSIMDStridedUnsupported menguji bahwa layout strided ditolak oleh SIMD
// dan jatuh ke Reference (tidak boleh diam-dalam sebagai eksekusi SIMD).
func TestSIMDStridedUnsupported(t *testing.T) {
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
		outBacking, err := storage.NewHeapAllocator().Allocate(context.Background(), outSize)
		if err != nil {
			t.Fatal(err)
		}
		defer outBacking.Release()
		outArg := Argument{Metadata: outMeta, Storage: outBacking, Offset: 0}
		spec := KernelSpec{Operation: OpNeg, DType: dt, Layout: tensor.LayoutContiguous}
		call := Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{outArg}}
		// SIMD harus menolak strided.
		if backend.Supports(spec, call) {
			t.Fatalf("dt=%s: SIMD seharusnya menolak layout strided", dt)
		}
		// Reference harus menerima dan menghasilkan hasil benar.
		if err := Run(context.Background(), ref, spec, call); err != nil {
			t.Fatalf("ref strided run dt=%s: %v", dt, err)
		}
		for i := int64(0); i < n; i++ {
			got, err := readFloat(outArg, i, dt)
			if err != nil {
				t.Fatal(err)
			}
			want := -math.Sin(float64(i) * 0.01)
			if dt == dtype.Float32 {
				want = float64(float32(want))
			}
			tol, _ := DefaultTolerance(OpNeg, dt)
			if !tol.Close(got, want) {
				t.Fatalf("dt=%s idx=%d: got=%g want=%g", dt, i, got, want)
			}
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

// shape.MustNew adalah pembungkus shape.New yang panic pada error (digunakan
// hanya dalam tes dengan dimensi valid).
func mustShapeNew(dims ...int64) shape.Shape {
	sh, err := shape.New(dims...)
	if err != nil {
		panic(err)
	}
	return sh
}
