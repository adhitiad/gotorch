//go:build goexperiment.simd && amd64 && amd64

package compute

import (
	"context"
	"math"
	"simd/archsimd"
)

func simdExpFloat64x4(x archsimd.Float64x4) archsimd.Float64x4 {
	const (
		ln2Hi = 6.93147180369123816490e-01
		ln2Lo = 1.90821492927058770002e-10
		log2e = 1.44269504088896338700e+00
		expHi = 709.782712893384
		expLo = -745.1332191019411
		c1    = 1.0
		c2    = 1.0 / 2.0
		c3    = 1.0 / 6.0
		c4    = 1.0 / 24.0
		c5    = 1.0 / 120.0
		c6    = 1.0 / 720.0
		c7    = 1.0 / 5040.0
		c8    = 1.0 / 40320.0
		c9    = 1.0 / 362880.0
		c10   = 1.0 / 3628800.0
		c11   = 1.0 / 39916800.0
	)
	xc := x.Max(archsimd.BroadcastFloat64x4(expLo)).Min(archsimd.BroadcastFloat64x4(expHi))
	n := xc.Mul(archsimd.BroadcastFloat64x4(log2e)).Round()
	r := xc.Sub(n.Mul(archsimd.BroadcastFloat64x4(ln2Hi))).Sub(n.Mul(archsimd.BroadcastFloat64x4(ln2Lo)))
	poly := archsimd.BroadcastFloat64x4(c11)
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c10))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c9))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c8))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c7))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c6))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c5))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c4))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c3))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c2))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c1))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat64x4(c1))
	// Clamp n ke rentang exponent float64 normal [-1022,1023] dan kalikan
	// faktor koreksi 2^(n-clamped) (juga normal untuk rentang xc ini,
	// diff hanya -53..1): dua kali perkalian menghasilkan subnormal yang
	// benar untuk x < -709.4, alih-alih bit -Inf dari (n+1023) negatif
	// (bug hunt CP-3). Dalam rentang normal diff=0 dan koreksi tepat 1.0,
	// sehingga hasil bit-identik dengan konstruksi lama. Clamp dilakukan
	// di domain float (n sudah integral dari Round) karena Min/Max
	// Int64x4 dapat mengemisi instruksi di luar AVX2 (SIGILL di host AVX2).
	clampedF := n.Max(archsimd.BroadcastFloat64x4(-1022)).Min(archsimd.BroadcastFloat64x4(1023))
	ni := clampedF.ConvertToInt32().ExtendToInt64()
	expBits := ni.Add(archsimd.BroadcastInt64x4(1023)).ShiftAllLeft(52)
	twoN := expBits.AsFloat64x4()
	diff := n.Sub(clampedF).ConvertToInt32().ExtendToInt64()
	corrBits := diff.Add(archsimd.BroadcastInt64x4(1023)).ShiftAllLeft(52)
	y := poly.Mul(twoN).Mul(corrBits.AsFloat64x4())
	y = archsimd.BroadcastFloat64x4(0).Merge(y, x.Less(archsimd.BroadcastFloat64x4(expLo)))
	posInf := archsimd.BroadcastFloat64x4(math.Inf(1))
	y = posInf.Merge(y, x.Greater(archsimd.BroadcastFloat64x4(expHi)))
	y = x.Merge(y, x.IsNaN())
	return y
}

func simdLogFloat64x4(x archsimd.Float64x4) archsimd.Float64x4 {
	const (
		ln2Hi = 6.93147180369123816490e-01
		ln2Lo = 1.90821492927058770002e-10
		lg1   = 6.666666666666735130e-01
		lg2   = 3.999999999940941908e-01
		lg3   = 2.857142874366239149e-01
		lg4   = 2.222219843214978396e-01
		lg5   = 1.818357216161805012e-01
		lg6   = 1.531383769920937332e-01
		lg7   = 1.479819860511658591e-01
	)
	ix := x.AsUint64x4()
	ei := ix.ShiftAllRight(52).And(archsimd.BroadcastUint64x4(0x7FF))
	ei64 := ei.AsInt64x4().Sub(archsimd.BroadcastInt64x4(1023))
	var eiArr [4]int64
	var eArr [4]float64
	ei64.Store(eiArr[:])
	for i := range eiArr {
		eArr[i] = float64(eiArr[i])
	}
	e := archsimd.LoadFloat64x4(eArr[:])
	mant := ix.And(archsimd.BroadcastUint64x4(0x000FFFFFFFFFFFFF)).Or(archsimd.BroadcastUint64x4(0x3FF0000000000000)).AsFloat64x4()
	sqrt2 := archsimd.BroadcastFloat64x4(1.4142135623730951)
	gtSqrt2 := mant.Greater(sqrt2)
	mant = mant.Mul(archsimd.BroadcastFloat64x4(0.5)).Merge(mant, gtSqrt2)
	e = e.Add(archsimd.BroadcastFloat64x4(1)).Merge(e, gtSqrt2)

	f := mant.Sub(archsimd.BroadcastFloat64x4(1))
	s := f.Div(f.Add(archsimd.BroadcastFloat64x4(2)))
	z := s.Mul(s)
	w := z.Mul(z)
	// higher degree for float64 tolerance
	t1 := w.Mul(archsimd.BroadcastFloat64x4(lg2).Add(w.Mul(archsimd.BroadcastFloat64x4(lg4).Add(w.Mul(archsimd.BroadcastFloat64x4(lg6))))))
	t2 := z.Mul(archsimd.BroadcastFloat64x4(lg1).Add(w.Mul(archsimd.BroadcastFloat64x4(lg3).Add(w.Mul(archsimd.BroadcastFloat64x4(lg5).Add(w.Mul(archsimd.BroadcastFloat64x4(lg7))))))))
	r := t1.Add(t2)
	hfsq := archsimd.BroadcastFloat64x4(0.5).Mul(f).Mul(f)
	y := e.Mul(archsimd.BroadcastFloat64x4(ln2Hi))
	y = y.Add(f.Sub(hfsq.Sub(s.Mul(hfsq.Add(r)))).Add(e.Mul(archsimd.BroadcastFloat64x4(ln2Lo))))

	negInf := archsimd.BroadcastFloat64x4(math.Inf(-1))
	posInf := archsimd.BroadcastFloat64x4(math.Inf(1))
	nan := archsimd.BroadcastFloat64x4(math.NaN())
	zero := archsimd.BroadcastFloat64x4(0)
	y = negInf.Merge(y, x.Equal(zero))
	y = nan.Merge(y, x.Less(zero))
	y = posInf.Merge(y, x.Equal(posInf))
	y = x.Merge(y, x.IsNaN())
	return y
}

func simdMatMulFloat32(ctx context.Context, dst, a, b []float32, rowStart, rowEnd, _, kDim, nDim int64) error {
	const lanes = 8
	n := int(nDim)
	kN := int(kDim)
	// Akumulasi dalam float64 (scratch per baris, dipakai ulang
	// antar baris dalam panggilan ini) lalu konversi sekali ke
	// float32 di akhir baris: sama dengan referensi Pure Go.
	// Akumulator float32 lama overflow ke Inf untuk suku-suku
	// besar yang akhirnya saling meniadakan (regresi numerik A3).
	scratch := make([]float64, n)
	for row := rowStart; row < rowEnd; row++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		base := int(row * nDim)
		acc := dst[base : base+n]
		for i := range scratch {
			scratch[i] = 0
		}
		aBase := int(row * kDim)
		for kk := 0; kk < kN; kk++ {
			// Dua Float64x4 (rendah/tinggi) per blok float32x8:
			// Float64x8 membutuhkan instruksi di luar AVX2.
			aVal := archsimd.BroadcastFloat64x4(float64(a[aBase+kk]))
			bBase := kk * n
			col := 0
			for ; col+lanes <= n; col += lanes {
				bV := archsimd.LoadFloat32x8(b[bBase+col:])
				loAcc := archsimd.LoadFloat64x4(scratch[col : col+4])
				aVal.Mul(bV.GetLo().ConvertToFloat64()).Add(loAcc).Store(scratch[col : col+4])
				hiAcc := archsimd.LoadFloat64x4(scratch[col+4 : col+8])
				aVal.Mul(bV.GetHi().ConvertToFloat64()).Add(hiAcc).Store(scratch[col+4 : col+8])
			}
			av := float64(a[aBase+kk])
			for ; col < n; col++ {
				scratch[col] += av * float64(b[bBase+col])
			}
		}
		for i, v := range scratch {
			acc[i] = float32(v)
		}
	}
	return nil
}

// simdTransposedMatMulAvailable menandai dukungan kernel matmul
// transposed-B SIMD pada arsitektur ini (amd64); arm64 tetap pada
// kernel referensi scalar untuk pola yang sama.
const simdTransposedMatMulAvailable = true

// simdMatMulTransposedFloat32 menghitung dst = a @ bᵀ dengan b
// sebagai storage contiguous [n, k] (baris j adalah kolom logis ke-j
// dari operand kanan). Bentuk ini adalah pola bobot Linear [out, in]
// yang dibaca sebagai view tertranspos tanpa salinan.
//
// Kernel ini memakai bentuk dot-product per elemen output: empat
// akumulator parsial float64 untuk kelas k mod 4 (vektor Float64x4),
// dijumlahkan akhir sebagai ((p0+p1)+(p2+p3)) lalu ekor skalar
// menaik. Urutan jumlah ini deterministik untuk binari yang sama
// tetapi **tidak** bit-identical terhadap akumulasi sekuensial
// referensi; selisihnya hanya pengurutan ulang jumlah float64
// (kelas presisi sama, di dalam toleransi DefaultTolerance matmul,
// dan jauh lebih akurat terhadap nilai eksak daripada akumulasi
// float32). Jalur referensi scalar tetap menjadi oracle
// bit-identical dan fallback untuk semua bentuk lain.
// bias boleh nil; bila terisi panjangnya n dan ditambah dalam
// float64 sebelum pembulatan akhir.
func simdMatMulTransposedFloat32(ctx context.Context, dst, a, b, bias []float32, rowStart, rowEnd, kDim, nDim int64) error {
	kN := int(kDim)
	for row := rowStart; row < rowEnd; row++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		aRow := a[row*kDim : (row+1)*kDim]
		outRow := dst[row*nDim : (row+1)*nDim]
		for j := int64(0); j < nDim; j++ {
			bRow := b[j*kDim : (j+1)*kDim]
			var acc archsimd.Float64x4
			kk := 0
			for ; kk+8 <= kN; kk += 8 {
				aV := archsimd.LoadFloat32x8(aRow[kk:])
				bV := archsimd.LoadFloat32x8(bRow[kk:])
				acc = aV.GetLo().ConvertToFloat64().MulAdd(bV.GetLo().ConvertToFloat64(), acc)
				acc = aV.GetHi().ConvertToFloat64().MulAdd(bV.GetHi().ConvertToFloat64(), acc)
			}
			var tmp [4]float64
			acc.Store(tmp[:])
			total := (tmp[0] + tmp[1]) + (tmp[2] + tmp[3])
			for ; kk < kN; kk++ {
				total += float64(aRow[kk]) * float64(bRow[kk])
			}
			if bias != nil {
				total += float64(bias[j])
			}
			outRow[j] = float32(total)
		}
	}
	return nil
}

// simdMatMulTransposedFloat64 adalah pasangan float64 dari
// simdMatMulTransposedFloat32; kontrak urutan jumlah dan bias sama.
func simdMatMulTransposedFloat64(ctx context.Context, dst, a, b, bias []float64, rowStart, rowEnd, kDim, nDim int64) error {
	kN := int(kDim)
	for row := rowStart; row < rowEnd; row++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		aRow := a[row*kDim : (row+1)*kDim]
		outRow := dst[row*nDim : (row+1)*nDim]
		for j := int64(0); j < nDim; j++ {
			bRow := b[j*kDim : (j+1)*kDim]
			var acc archsimd.Float64x4
			kk := 0
			for ; kk+4 <= kN; kk += 4 {
				acc = archsimd.LoadFloat64x4(aRow[kk:]).MulAdd(archsimd.LoadFloat64x4(bRow[kk:]), acc)
			}
			var tmp [4]float64
			acc.Store(tmp[:])
			total := (tmp[0] + tmp[1]) + (tmp[2] + tmp[3])
			for ; kk < kN; kk++ {
				total += aRow[kk] * bRow[kk]
			}
			if bias != nil {
				total += bias[j]
			}
			outRow[j] = total
		}
	}
	return nil
}

func simdMatMulFloat64(ctx context.Context, dst, a, b []float64, rowStart, rowEnd, _, kDim, nDim int64) error {
	const lanes = 4
	n := int(nDim)
	kN := int(kDim)
	for row := rowStart; row < rowEnd; row++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		base := int(row * nDim)
		acc := dst[base : base+n]
		for i := range acc {
			acc[i] = 0
		}
		aBase := int(row * kDim)
		for kk := 0; kk < kN; kk++ {
			aVal := archsimd.BroadcastFloat64x4(a[aBase+kk])
			bBase := kk * n
			col := 0
			for ; col+lanes <= n; col += lanes {
				accV := archsimd.LoadFloat64x4(acc[col:])
				bV := archsimd.LoadFloat64x4(b[bBase+col:])
				aVal.Mul(bV).Add(accV).Store(acc[col:])
			}
			av := a[aBase+kk]
			for ; col < n; col++ {
				acc[col] += av * b[bBase+col]
			}
		}
	}
	return nil
}
