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
// Kernel ini memakai bentuk dot-product per elemen output.
// Varian float32 memakai delapan akumulator parsial float32
// (kelas k mod 8) yang digabung dalam float64 di akhir — kelas
// presisi float32, diukur terhadap referensi eksak dan terhadap
// error SGEMM kompetitor pada data identik (lihat audit T48.4);
// bukan bit-identical terhadap referensi scalar. Varian float64
// tetap memakai empat parsial float64. Jalur referensi scalar
// tetap menjadi oracle bit-identical dan fallback untuk semua
// bentuk lain. bias boleh nil; bila terisi panjangnya n dan
// ditambah dalam float64 sebelum pembulatan akhir.
// Varian lane float32 untuk kernel transposed float32: delapan
// akumulator parsial float32 (kelas k mod 8) digabung dalam float64
// sebagai ((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7)), lalu ekor skalar
// menaik dalam float64, lalu bias. Kelas akurasinya adalah kelas
// float32 (setara SGEMM kompetitor), bukan kelas float64 kernel
// scalar; keputusan pemakaiannya di jalur registry diukur terhadap
// error kompetitor pada data identik (lihat audit T48.4/T48.5).
// Akumulator dipisah per kolom (empat rantai independen) seperti
// versi float64.
func simdTransposedDotFinish32(acc archsimd.Float32x8, aRow, bRow []float32, kk int, bias float64, hasBias bool) float64 {
	var tmp [8]float32
	acc.Store(tmp[:])
	total := (float64(tmp[0]) + float64(tmp[1])) + (float64(tmp[2]) + float64(tmp[3])) +
		((float64(tmp[4]) + float64(tmp[5])) + (float64(tmp[6]) + float64(tmp[7])))
	for ; kk < len(aRow); kk++ {
		total += float64(aRow[kk]) * float64(bRow[kk])
	}
	if hasBias {
		total += bias
	}
	return total
}

func simdMatMulTransposedFloat32(ctx context.Context, dst, a, b, bias []float32, rowStart, rowEnd, kDim, nDim int64) error {
	kN := int(kDim)
	hasBias := bias != nil
	biasAt := func(c int64) float64 {
		if hasBias {
			return float64(bias[c])
		}
		return 0
	}
	for row := rowStart; row < rowEnd; row++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		aRow := a[row*kDim : (row+1)*kDim]
		outRow := dst[row*nDim : (row+1)*nDim]
		// Delapan kolom output sekaligus dengan delapan rantai
		// akumulator independen: latensi MulAdd tidak lagi
		// mendominasi dan vektor A dipakai ulang delapan kali.
		// Loop dalam mengonsumsi slice (aS/bS dipotong per langkah)
		// sehingga tidak ada indeks kk/bounds-check per iterasi.
		// Urutan jumlah per elemen output tidak berubah.
		var j int64
		for ; j+8 <= nDim; j += 8 {
			b0 := b[j*kDim : (j+1)*kDim]
			b1 := b[(j+1)*kDim : (j+2)*kDim]
			b2 := b[(j+2)*kDim : (j+3)*kDim]
			b3 := b[(j+3)*kDim : (j+4)*kDim]
			b4 := b[(j+4)*kDim : (j+5)*kDim]
			b5 := b[(j+5)*kDim : (j+6)*kDim]
			b6 := b[(j+6)*kDim : (j+7)*kDim]
			b7 := b[(j+7)*kDim : (j+8)*kDim]
			var acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 archsimd.Float32x8
			aS, b0s, b1s, b2s, b3s := aRow, b0, b1, b2, b3
			b4s, b5s, b6s, b7s := b4, b5, b6, b7
			for len(aS) >= 8 {
				aV := archsimd.LoadFloat32x8(aS[:8])
				acc0 = aV.MulAdd(archsimd.LoadFloat32x8(b0s[:8]), acc0)
				acc1 = aV.MulAdd(archsimd.LoadFloat32x8(b1s[:8]), acc1)
				acc2 = aV.MulAdd(archsimd.LoadFloat32x8(b2s[:8]), acc2)
				acc3 = aV.MulAdd(archsimd.LoadFloat32x8(b3s[:8]), acc3)
				acc4 = aV.MulAdd(archsimd.LoadFloat32x8(b4s[:8]), acc4)
				acc5 = aV.MulAdd(archsimd.LoadFloat32x8(b5s[:8]), acc5)
				acc6 = aV.MulAdd(archsimd.LoadFloat32x8(b6s[:8]), acc6)
				acc7 = aV.MulAdd(archsimd.LoadFloat32x8(b7s[:8]), acc7)
				aS, b0s, b1s, b2s, b3s = aS[8:], b0s[8:], b1s[8:], b2s[8:], b3s[8:]
				b4s, b5s, b6s, b7s = b4s[8:], b5s[8:], b6s[8:], b7s[8:]
			}
			kk := kN - len(aS)
			outRow[j] = float32(simdTransposedDotFinish32(acc0, aRow, b0, kk, biasAt(j), hasBias))
			outRow[j+1] = float32(simdTransposedDotFinish32(acc1, aRow, b1, kk, biasAt(j+1), hasBias))
			outRow[j+2] = float32(simdTransposedDotFinish32(acc2, aRow, b2, kk, biasAt(j+2), hasBias))
			outRow[j+3] = float32(simdTransposedDotFinish32(acc3, aRow, b3, kk, biasAt(j+3), hasBias))
			outRow[j+4] = float32(simdTransposedDotFinish32(acc4, aRow, b4, kk, biasAt(j+4), hasBias))
			outRow[j+5] = float32(simdTransposedDotFinish32(acc5, aRow, b5, kk, biasAt(j+5), hasBias))
			outRow[j+6] = float32(simdTransposedDotFinish32(acc6, aRow, b6, kk, biasAt(j+6), hasBias))
			outRow[j+7] = float32(simdTransposedDotFinish32(acc7, aRow, b7, kk, biasAt(j+7), hasBias))
		}
		for ; j+4 <= nDim; j += 4 {
			b0 := b[j*kDim : (j+1)*kDim]
			b1 := b[(j+1)*kDim : (j+2)*kDim]
			b2 := b[(j+2)*kDim : (j+3)*kDim]
			b3 := b[(j+3)*kDim : (j+4)*kDim]
			var acc0, acc1, acc2, acc3 archsimd.Float32x8
			aS, b0s, b1s, b2s, b3s := aRow, b0, b1, b2, b3
			for len(aS) >= 8 {
				aV := archsimd.LoadFloat32x8(aS[:8])
				acc0 = aV.MulAdd(archsimd.LoadFloat32x8(b0s[:8]), acc0)
				acc1 = aV.MulAdd(archsimd.LoadFloat32x8(b1s[:8]), acc1)
				acc2 = aV.MulAdd(archsimd.LoadFloat32x8(b2s[:8]), acc2)
				acc3 = aV.MulAdd(archsimd.LoadFloat32x8(b3s[:8]), acc3)
				aS, b0s, b1s, b2s, b3s = aS[8:], b0s[8:], b1s[8:], b2s[8:], b3s[8:]
			}
			kk := kN - len(aS)
			outRow[j] = float32(simdTransposedDotFinish32(acc0, aRow, b0, kk, biasAt(j), hasBias))
			outRow[j+1] = float32(simdTransposedDotFinish32(acc1, aRow, b1, kk, biasAt(j+1), hasBias))
			outRow[j+2] = float32(simdTransposedDotFinish32(acc2, aRow, b2, kk, biasAt(j+2), hasBias))
			outRow[j+3] = float32(simdTransposedDotFinish32(acc3, aRow, b3, kk, biasAt(j+3), hasBias))
		}
		for ; j < nDim; j++ {
			bRow := b[j*kDim : (j+1)*kDim]
			var acc archsimd.Float32x8
			aS, bS := aRow, bRow
			for len(aS) >= 8 {
				acc = archsimd.LoadFloat32x8(aS[:8]).MulAdd(archsimd.LoadFloat32x8(bS[:8]), acc)
				aS, bS = aS[8:], bS[8:]
			}
			kk := kN - len(aS)
			outRow[j] = float32(simdTransposedDotFinish32(acc, aRow, bRow, kk, biasAt(j), hasBias))
		}
	}
	return nil
}

// simdMatMulTransposedFloat64 adalah pasangan float64 dari
// simdMatMulTransposedFloat32; kontrak urutan jumlah dan bias sama.
func simdTransposedDotFinish64(acc archsimd.Float64x4, aRow, bRow []float64, kk int, bias float64, hasBias bool) float64 {
	var tmp [4]float64
	acc.Store(tmp[:])
	total := (tmp[0] + tmp[1]) + (tmp[2] + tmp[3])
	for ; kk < len(aRow); kk++ {
		total += aRow[kk] * bRow[kk]
	}
	if hasBias {
		total += bias
	}
	return total
}

func simdMatMulTransposedFloat64(ctx context.Context, dst, a, b, bias []float64, rowStart, rowEnd, kDim, nDim int64) error {
	kN := int(kDim)
	hasBias := bias != nil
	for row := rowStart; row < rowEnd; row++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		aRow := a[row*kDim : (row+1)*kDim]
		outRow := dst[row*nDim : (row+1)*nDim]
		// Empat kolom sekaligus, empat rantai akumulator
		// independen (alasan sama seperti versi float32).
		var j int64
		for ; j+4 <= nDim; j += 4 {
			b0 := b[j*kDim : (j+1)*kDim]
			b1 := b[(j+1)*kDim : (j+2)*kDim]
			b2 := b[(j+2)*kDim : (j+3)*kDim]
			b3 := b[(j+3)*kDim : (j+4)*kDim]
			var acc0, acc1, acc2, acc3 archsimd.Float64x4
			kk := 0
			for ; kk+4 <= kN; kk += 4 {
				aV := archsimd.LoadFloat64x4(aRow[kk:])
				acc0 = aV.MulAdd(archsimd.LoadFloat64x4(b0[kk:]), acc0)
				acc1 = aV.MulAdd(archsimd.LoadFloat64x4(b1[kk:]), acc1)
				acc2 = aV.MulAdd(archsimd.LoadFloat64x4(b2[kk:]), acc2)
				acc3 = aV.MulAdd(archsimd.LoadFloat64x4(b3[kk:]), acc3)
			}
			biasAt := func(c int64) float64 {
				if hasBias {
					return bias[c]
				}
				return 0
			}
			outRow[j] = simdTransposedDotFinish64(acc0, aRow, b0, kk, biasAt(j), hasBias)
			outRow[j+1] = simdTransposedDotFinish64(acc1, aRow, b1, kk, biasAt(j+1), hasBias)
			outRow[j+2] = simdTransposedDotFinish64(acc2, aRow, b2, kk, biasAt(j+2), hasBias)
			outRow[j+3] = simdTransposedDotFinish64(acc3, aRow, b3, kk, biasAt(j+3), hasBias)
		}
		for ; j < nDim; j++ {
			bRow := b[j*kDim : (j+1)*kDim]
			var acc archsimd.Float64x4
			kk := 0
			for ; kk+4 <= kN; kk += 4 {
				acc = archsimd.LoadFloat64x4(aRow[kk:]).MulAdd(archsimd.LoadFloat64x4(bRow[kk:]), acc)
			}
			biasVal := float64(0)
			if hasBias {
				biasVal = bias[j]
			}
			outRow[j] = simdTransposedDotFinish64(acc, aRow, bRow, kk, biasVal, hasBias)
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
