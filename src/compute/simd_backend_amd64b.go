//go:build goexperiment.simd && amd64 && amd64

package compute

import (
	"context"

	"simd/archsimd"
)

// simdMatMulTransposedPackedFloat32 menghitung dst = a @ bᵀ dengan b sebagai
// storage contiguous [n, k] di balik view tertranspos (baris j adalah kolom
// logis ke-j dari operand kanan). Bias opsional (panjang n) ditambah dalam
// float64 sebelum pembulatan akhir.
//
// Diproses 16 kolom output per iterasi dengan 16 akumulator bernama (acc0..acc15),
// sehingga setiap elemen A dipakai ulang 16 kali sebelum dibuang. Baris B diakses
// berurutan dalam memori sehingga ramah cache. Akumulasi float32 dalam 16 rantai
// independen, digabung dalam float64 di akhir baris (kelas presisi float32,
// setara SGEMM kompetitor; bukan bit-identical referensi scalar).
//
// hasBias=true ketika bias != nil. ctx dicek per baris output.
func simdMatMulTransposedPackedFloat32(ctx context.Context, dst, a, b, bias []float32, rowStart, rowEnd, kDim, nDim int64) error {
	const cols = 16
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

		var j int64
		for ; j+cols <= nDim; j += cols {
			var b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 []float32
			b0 = b[(int(j)+0)*kN : (int(j)+0)*kN + kN]
			b1 = b[(int(j)+1)*kN : (int(j)+1)*kN + kN]
			b2 = b[(int(j)+2)*kN : (int(j)+2)*kN + kN]
			b3 = b[(int(j)+3)*kN : (int(j)+3)*kN + kN]
			b4 = b[(int(j)+4)*kN : (int(j)+4)*kN + kN]
			b5 = b[(int(j)+5)*kN : (int(j)+5)*kN + kN]
			b6 = b[(int(j)+6)*kN : (int(j)+6)*kN + kN]
			b7 = b[(int(j)+7)*kN : (int(j)+7)*kN + kN]
			b8 = b[(int(j)+8)*kN : (int(j)+8)*kN + kN]
			b9 = b[(int(j)+9)*kN : (int(j)+9)*kN + kN]
			b10 = b[(int(j)+10)*kN : (int(j)+10)*kN + kN]
			b11 = b[(int(j)+11)*kN : (int(j)+11)*kN + kN]
			b12 = b[(int(j)+12)*kN : (int(j)+12)*kN + kN]
			b13 = b[(int(j)+13)*kN : (int(j)+13)*kN + kN]
			b14 = b[(int(j)+14)*kN : (int(j)+14)*kN + kN]
			b15 = b[(int(j)+15)*kN : (int(j)+15)*kN + kN]

			var acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, acc8, acc9, acc10, acc11, acc12, acc13, acc14, acc15 archsimd.Float32x8

			aS := aRow
			b0s, b1s, b2s, b3s, b4s, b5s, b6s, b7s := b0, b1, b2, b3, b4, b5, b6, b7
			b8s, b9s, b10s, b11s, b12s, b13s, b14s, b15s := b8, b9, b10, b11, b12, b13, b14, b15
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
				acc8 = aV.MulAdd(archsimd.LoadFloat32x8(b8s[:8]), acc8)
				acc9 = aV.MulAdd(archsimd.LoadFloat32x8(b9s[:8]), acc9)
				acc10 = aV.MulAdd(archsimd.LoadFloat32x8(b10s[:8]), acc10)
				acc11 = aV.MulAdd(archsimd.LoadFloat32x8(b11s[:8]), acc11)
				acc12 = aV.MulAdd(archsimd.LoadFloat32x8(b12s[:8]), acc12)
				acc13 = aV.MulAdd(archsimd.LoadFloat32x8(b13s[:8]), acc13)
				acc14 = aV.MulAdd(archsimd.LoadFloat32x8(b14s[:8]), acc14)
				acc15 = aV.MulAdd(archsimd.LoadFloat32x8(b15s[:8]), acc15)
				aS = aS[8:]
				b0s, b1s, b2s, b3s = b0s[8:], b1s[8:], b2s[8:], b3s[8:]
				b4s, b5s, b6s, b7s = b4s[8:], b5s[8:], b6s[8:], b7s[8:]
				b8s, b9s, b10s, b11s = b8s[8:], b9s[8:], b10s[8:], b11s[8:]
				b12s, b13s, b14s, b15s = b12s[8:], b13s[8:], b14s[8:], b15s[8:]
			}

			kk := kN - len(aS)
			outRow[j+0] = float32(simdTransposedDotFinish32(acc0, aRow, b0, kk, biasAt(j+0), hasBias))
			outRow[j+1] = float32(simdTransposedDotFinish32(acc1, aRow, b1, kk, biasAt(j+1), hasBias))
			outRow[j+2] = float32(simdTransposedDotFinish32(acc2, aRow, b2, kk, biasAt(j+2), hasBias))
			outRow[j+3] = float32(simdTransposedDotFinish32(acc3, aRow, b3, kk, biasAt(j+3), hasBias))
			outRow[j+4] = float32(simdTransposedDotFinish32(acc4, aRow, b4, kk, biasAt(j+4), hasBias))
			outRow[j+5] = float32(simdTransposedDotFinish32(acc5, aRow, b5, kk, biasAt(j+5), hasBias))
			outRow[j+6] = float32(simdTransposedDotFinish32(acc6, aRow, b6, kk, biasAt(j+6), hasBias))
			outRow[j+7] = float32(simdTransposedDotFinish32(acc7, aRow, b7, kk, biasAt(j+7), hasBias))
			outRow[j+8] = float32(simdTransposedDotFinish32(acc8, aRow, b8, kk, biasAt(j+8), hasBias))
			outRow[j+9] = float32(simdTransposedDotFinish32(acc9, aRow, b9, kk, biasAt(j+9), hasBias))
			outRow[j+10] = float32(simdTransposedDotFinish32(acc10, aRow, b10, kk, biasAt(j+10), hasBias))
			outRow[j+11] = float32(simdTransposedDotFinish32(acc11, aRow, b11, kk, biasAt(j+11), hasBias))
			outRow[j+12] = float32(simdTransposedDotFinish32(acc12, aRow, b12, kk, biasAt(j+12), hasBias))
			outRow[j+13] = float32(simdTransposedDotFinish32(acc13, aRow, b13, kk, biasAt(j+13), hasBias))
			outRow[j+14] = float32(simdTransposedDotFinish32(acc14, aRow, b14, kk, biasAt(j+14), hasBias))
			outRow[j+15] = float32(simdTransposedDotFinish32(acc15, aRow, b15, kk, biasAt(j+15), hasBias))
		}
		// Tail kolom (kurang dari 16) dipakai dot-product skalar.
		for ; j < nDim; j++ {
			bRow := b[j*kDim : (j+1)*kDim]
			accf := float64(0)
			kk := 0
			for ; kk+4 <= kN; kk += 4 {
				accf += float64(aRow[kk])*float64(bRow[kk]) +
					float64(aRow[kk+1])*float64(bRow[kk+1]) +
					float64(aRow[kk+2])*float64(bRow[kk+2]) +
					float64(aRow[kk+3])*float64(bRow[kk+3])
			}
			for ; kk < kN; kk++ {
				accf += float64(aRow[kk]) * float64(bRow[kk])
			}
			if hasBias {
				accf += biasAt(j)
			}
			outRow[j] = float32(accf)
		}
	}
	return nil
}

// simdMatMulTransposedPackedFloat32x32 adalah varian 32 akumulator untuk
// bentuk lebar (n >= 4096) yang mencoba memaksimalkan reuse A per muatan B.
// Register pressure lebih tinggi; dipilih hanya saat n cukup besar.
func simdMatMulTransposedPackedFloat32x32(ctx context.Context, dst, a, b, bias []float32, rowStart, rowEnd, kDim, nDim int64) error {
	const cols = 32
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

		var j int64
		for ; j+cols <= nDim; j += cols {
			var b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 []float32
			var b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, b31 []float32
			b0 = b[(int(j)+0)*kN : (int(j)+0)*kN + kN]
			b1 = b[(int(j)+1)*kN : (int(j)+1)*kN + kN]
			b2 = b[(int(j)+2)*kN : (int(j)+2)*kN + kN]
			b3 = b[(int(j)+3)*kN : (int(j)+3)*kN + kN]
			b4 = b[(int(j)+4)*kN : (int(j)+4)*kN + kN]
			b5 = b[(int(j)+5)*kN : (int(j)+5)*kN + kN]
			b6 = b[(int(j)+6)*kN : (int(j)+6)*kN + kN]
			b7 = b[(int(j)+7)*kN : (int(j)+7)*kN + kN]
			b8 = b[(int(j)+8)*kN : (int(j)+8)*kN + kN]
			b9 = b[(int(j)+9)*kN : (int(j)+9)*kN + kN]
			b10 = b[(int(j)+10)*kN : (int(j)+10)*kN + kN]
			b11 = b[(int(j)+11)*kN : (int(j)+11)*kN + kN]
			b12 = b[(int(j)+12)*kN : (int(j)+12)*kN + kN]
			b13 = b[(int(j)+13)*kN : (int(j)+13)*kN + kN]
			b14 = b[(int(j)+14)*kN : (int(j)+14)*kN + kN]
			b15 = b[(int(j)+15)*kN : (int(j)+15)*kN + kN]
			b16 = b[(int(j)+16)*kN : (int(j)+16)*kN + kN]
			b17 = b[(int(j)+17)*kN : (int(j)+17)*kN + kN]
			b18 = b[(int(j)+18)*kN : (int(j)+18)*kN + kN]
			b19 = b[(int(j)+19)*kN : (int(j)+19)*kN + kN]
			b20 = b[(int(j)+20)*kN : (int(j)+20)*kN + kN]
			b21 = b[(int(j)+21)*kN : (int(j)+21)*kN + kN]
			b22 = b[(int(j)+22)*kN : (int(j)+22)*kN + kN]
			b23 = b[(int(j)+23)*kN : (int(j)+23)*kN + kN]
			b24 = b[(int(j)+24)*kN : (int(j)+24)*kN + kN]
			b25 = b[(int(j)+25)*kN : (int(j)+25)*kN + kN]
			b26 = b[(int(j)+26)*kN : (int(j)+26)*kN + kN]
			b27 = b[(int(j)+27)*kN : (int(j)+27)*kN + kN]
			b28 = b[(int(j)+28)*kN : (int(j)+28)*kN + kN]
			b29 = b[(int(j)+29)*kN : (int(j)+29)*kN + kN]
			b30 = b[(int(j)+30)*kN : (int(j)+30)*kN + kN]
			b31 = b[(int(j)+31)*kN : (int(j)+31)*kN + kN]

			var acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, acc8, acc9, acc10, acc11, acc12, acc13, acc14, acc15 archsimd.Float32x8
			var acc16, acc17, acc18, acc19, acc20, acc21, acc22, acc23, acc24, acc25, acc26, acc27, acc28, acc29, acc30, acc31 archsimd.Float32x8

			aS := aRow
			b0s, b1s, b2s, b3s, b4s, b5s, b6s, b7s := b0, b1, b2, b3, b4, b5, b6, b7
			b8s, b9s, b10s, b11s, b12s, b13s, b14s, b15s := b8, b9, b10, b11, b12, b13, b14, b15
			b16s, b17s, b18s, b19s, b20s, b21s, b22s, b23s := b16, b17, b18, b19, b20, b21, b22, b23
			b24s, b25s, b26s, b27s, b28s, b29s, b30s, b31s := b24, b25, b26, b27, b28, b29, b30, b31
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
				acc8 = aV.MulAdd(archsimd.LoadFloat32x8(b8s[:8]), acc8)
				acc9 = aV.MulAdd(archsimd.LoadFloat32x8(b9s[:8]), acc9)
				acc10 = aV.MulAdd(archsimd.LoadFloat32x8(b10s[:8]), acc10)
				acc11 = aV.MulAdd(archsimd.LoadFloat32x8(b11s[:8]), acc11)
				acc12 = aV.MulAdd(archsimd.LoadFloat32x8(b12s[:8]), acc12)
				acc13 = aV.MulAdd(archsimd.LoadFloat32x8(b13s[:8]), acc13)
				acc14 = aV.MulAdd(archsimd.LoadFloat32x8(b14s[:8]), acc14)
				acc15 = aV.MulAdd(archsimd.LoadFloat32x8(b15s[:8]), acc15)
				acc16 = aV.MulAdd(archsimd.LoadFloat32x8(b16s[:8]), acc16)
				acc17 = aV.MulAdd(archsimd.LoadFloat32x8(b17s[:8]), acc17)
				acc18 = aV.MulAdd(archsimd.LoadFloat32x8(b18s[:8]), acc18)
				acc19 = aV.MulAdd(archsimd.LoadFloat32x8(b19s[:8]), acc19)
				acc20 = aV.MulAdd(archsimd.LoadFloat32x8(b20s[:8]), acc20)
				acc21 = aV.MulAdd(archsimd.LoadFloat32x8(b21s[:8]), acc21)
				acc22 = aV.MulAdd(archsimd.LoadFloat32x8(b22s[:8]), acc22)
				acc23 = aV.MulAdd(archsimd.LoadFloat32x8(b23s[:8]), acc23)
				acc24 = aV.MulAdd(archsimd.LoadFloat32x8(b24s[:8]), acc24)
				acc25 = aV.MulAdd(archsimd.LoadFloat32x8(b25s[:8]), acc25)
				acc26 = aV.MulAdd(archsimd.LoadFloat32x8(b26s[:8]), acc26)
				acc27 = aV.MulAdd(archsimd.LoadFloat32x8(b27s[:8]), acc27)
				acc28 = aV.MulAdd(archsimd.LoadFloat32x8(b28s[:8]), acc28)
				acc29 = aV.MulAdd(archsimd.LoadFloat32x8(b29s[:8]), acc29)
				acc30 = aV.MulAdd(archsimd.LoadFloat32x8(b30s[:8]), acc30)
				acc31 = aV.MulAdd(archsimd.LoadFloat32x8(b31s[:8]), acc31)
				aS = aS[8:]
				b0s, b1s, b2s, b3s = b0s[8:], b1s[8:], b2s[8:], b3s[8:]
				b4s, b5s, b6s, b7s = b4s[8:], b5s[8:], b6s[8:], b7s[8:]
				b8s, b9s, b10s, b11s = b8s[8:], b9s[8:], b10s[8:], b11s[8:]
				b12s, b13s, b14s, b15s = b12s[8:], b13s[8:], b14s[8:], b15s[8:]
				b16s, b17s, b18s, b19s = b16s[8:], b17s[8:], b18s[8:], b19s[8:]
				b20s, b21s, b22s, b23s = b20s[8:], b21s[8:], b22s[8:], b23s[8:]
				b24s, b25s, b26s, b27s = b24s[8:], b25s[8:], b26s[8:], b27s[8:]
				b28s, b29s, b30s, b31s = b28s[8:], b29s[8:], b30s[8:], b31s[8:]
			}

			kk := kN - len(aS)
			outRow[j+0] = float32(simdTransposedDotFinish32(acc0, aRow, b0, kk, biasAt(j+0), hasBias))
			outRow[j+1] = float32(simdTransposedDotFinish32(acc1, aRow, b1, kk, biasAt(j+1), hasBias))
			outRow[j+2] = float32(simdTransposedDotFinish32(acc2, aRow, b2, kk, biasAt(j+2), hasBias))
			outRow[j+3] = float32(simdTransposedDotFinish32(acc3, aRow, b3, kk, biasAt(j+3), hasBias))
			outRow[j+4] = float32(simdTransposedDotFinish32(acc4, aRow, b4, kk, biasAt(j+4), hasBias))
			outRow[j+5] = float32(simdTransposedDotFinish32(acc5, aRow, b5, kk, biasAt(j+5), hasBias))
			outRow[j+6] = float32(simdTransposedDotFinish32(acc6, aRow, b6, kk, biasAt(j+6), hasBias))
			outRow[j+7] = float32(simdTransposedDotFinish32(acc7, aRow, b7, kk, biasAt(j+7), hasBias))
			outRow[j+8] = float32(simdTransposedDotFinish32(acc8, aRow, b8, kk, biasAt(j+8), hasBias))
			outRow[j+9] = float32(simdTransposedDotFinish32(acc9, aRow, b9, kk, biasAt(j+9), hasBias))
			outRow[j+10] = float32(simdTransposedDotFinish32(acc10, aRow, b10, kk, biasAt(j+10), hasBias))
			outRow[j+11] = float32(simdTransposedDotFinish32(acc11, aRow, b11, kk, biasAt(j+11), hasBias))
			outRow[j+12] = float32(simdTransposedDotFinish32(acc12, aRow, b12, kk, biasAt(j+12), hasBias))
			outRow[j+13] = float32(simdTransposedDotFinish32(acc13, aRow, b13, kk, biasAt(j+13), hasBias))
			outRow[j+14] = float32(simdTransposedDotFinish32(acc14, aRow, b14, kk, biasAt(j+14), hasBias))
			outRow[j+15] = float32(simdTransposedDotFinish32(acc15, aRow, b15, kk, biasAt(j+15), hasBias))
			outRow[j+16] = float32(simdTransposedDotFinish32(acc16, aRow, b16, kk, biasAt(j+16), hasBias))
			outRow[j+17] = float32(simdTransposedDotFinish32(acc17, aRow, b17, kk, biasAt(j+17), hasBias))
			outRow[j+18] = float32(simdTransposedDotFinish32(acc18, aRow, b18, kk, biasAt(j+18), hasBias))
			outRow[j+19] = float32(simdTransposedDotFinish32(acc19, aRow, b19, kk, biasAt(j+19), hasBias))
			outRow[j+20] = float32(simdTransposedDotFinish32(acc20, aRow, b20, kk, biasAt(j+20), hasBias))
			outRow[j+21] = float32(simdTransposedDotFinish32(acc21, aRow, b21, kk, biasAt(j+21), hasBias))
			outRow[j+22] = float32(simdTransposedDotFinish32(acc22, aRow, b22, kk, biasAt(j+22), hasBias))
			outRow[j+23] = float32(simdTransposedDotFinish32(acc23, aRow, b23, kk, biasAt(j+23), hasBias))
			outRow[j+24] = float32(simdTransposedDotFinish32(acc24, aRow, b24, kk, biasAt(j+24), hasBias))
			outRow[j+25] = float32(simdTransposedDotFinish32(acc25, aRow, b25, kk, biasAt(j+25), hasBias))
			outRow[j+26] = float32(simdTransposedDotFinish32(acc26, aRow, b26, kk, biasAt(j+26), hasBias))
			outRow[j+27] = float32(simdTransposedDotFinish32(acc27, aRow, b27, kk, biasAt(j+27), hasBias))
			outRow[j+28] = float32(simdTransposedDotFinish32(acc28, aRow, b28, kk, biasAt(j+28), hasBias))
			outRow[j+29] = float32(simdTransposedDotFinish32(acc29, aRow, b29, kk, biasAt(j+29), hasBias))
			outRow[j+30] = float32(simdTransposedDotFinish32(acc30, aRow, b30, kk, biasAt(j+30), hasBias))
			outRow[j+31] = float32(simdTransposedDotFinish32(acc31, aRow, b31, kk, biasAt(j+31), hasBias))
		}
		for ; j < nDim; j++ {
			bRow := b[j*kDim : (j+1)*kDim]
			accf := float64(0)
			kk := 0
			for ; kk+4 <= kN; kk += 4 {
				accf += float64(aRow[kk])*float64(bRow[kk]) +
					float64(aRow[kk+1])*float64(bRow[kk+1]) +
					float64(aRow[kk+2])*float64(bRow[kk+2]) +
					float64(aRow[kk+3])*float64(bRow[kk+3])
			}
			for ; kk < kN; kk++ {
				accf += float64(aRow[kk]) * float64(bRow[kk])
			}
			if hasBias {
				accf += biasAt(j)
			}
			outRow[j] = float32(accf)
		}
	}
	return nil
}

// simdMatMulTransposedPackedFloat64 adalah pasangan float64 dari
// simdMatMulTransposedPackedFloat32; 8 kolom output per iterasi dengan
// 8 akumulator Float64x4 bernama. Akumulasi float64, digabung dalam
// float64 di akhir baris (kelas presisi float64).
func simdMatMulTransposedPackedFloat64(ctx context.Context, dst, a, b, bias []float64, rowStart, rowEnd, kDim, nDim int64) error {
	const cols = 8
	kN := int(kDim)
	hasBias := bias != nil
	biasAt := func(c int64) float64 {
		if hasBias {
			return bias[c]
		}
		return 0
	}

	for row := rowStart; row < rowEnd; row++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		aRow := a[row*kDim : (row+1)*kDim]
		outRow := dst[row*nDim : (row+1)*nDim]

		var j int64
		for ; j+cols <= nDim; j += cols {
			var b0, b1, b2, b3, b4, b5, b6, b7 []float64
			b0 = b[(int(j)+0)*kN : (int(j)+0)*kN + kN]
			b1 = b[(int(j)+1)*kN : (int(j)+1)*kN + kN]
			b2 = b[(int(j)+2)*kN : (int(j)+2)*kN + kN]
			b3 = b[(int(j)+3)*kN : (int(j)+3)*kN + kN]
			b4 = b[(int(j)+4)*kN : (int(j)+4)*kN + kN]
			b5 = b[(int(j)+5)*kN : (int(j)+5)*kN + kN]
			b6 = b[(int(j)+6)*kN : (int(j)+6)*kN + kN]
			b7 = b[(int(j)+7)*kN : (int(j)+7)*kN + kN]

			var acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 archsimd.Float64x4

			aS := aRow
			b0s, b1s, b2s, b3s, b4s, b5s, b6s, b7s := b0, b1, b2, b3, b4, b5, b6, b7
			for len(aS) >= 4 {
				aV := archsimd.LoadFloat64x4(aS[:4])
				acc0 = aV.MulAdd(archsimd.LoadFloat64x4(b0s[:4]), acc0)
				acc1 = aV.MulAdd(archsimd.LoadFloat64x4(b1s[:4]), acc1)
				acc2 = aV.MulAdd(archsimd.LoadFloat64x4(b2s[:4]), acc2)
				acc3 = aV.MulAdd(archsimd.LoadFloat64x4(b3s[:4]), acc3)
				acc4 = aV.MulAdd(archsimd.LoadFloat64x4(b4s[:4]), acc4)
				acc5 = aV.MulAdd(archsimd.LoadFloat64x4(b5s[:4]), acc5)
				acc6 = aV.MulAdd(archsimd.LoadFloat64x4(b6s[:4]), acc6)
				acc7 = aV.MulAdd(archsimd.LoadFloat64x4(b7s[:4]), acc7)
				aS = aS[4:]
				b0s, b1s, b2s, b3s = b0s[4:], b1s[4:], b2s[4:], b3s[4:]
				b4s, b5s, b6s, b7s = b4s[4:], b5s[4:], b6s[4:], b7s[4:]
			}

			kk := kN - len(aS)
			outRow[j+0] = simdTransposedDotFinish64(acc0, aRow, b0, kk, biasAt(j+0), hasBias)
			outRow[j+1] = simdTransposedDotFinish64(acc1, aRow, b1, kk, biasAt(j+1), hasBias)
			outRow[j+2] = simdTransposedDotFinish64(acc2, aRow, b2, kk, biasAt(j+2), hasBias)
			outRow[j+3] = simdTransposedDotFinish64(acc3, aRow, b3, kk, biasAt(j+3), hasBias)
			outRow[j+4] = simdTransposedDotFinish64(acc4, aRow, b4, kk, biasAt(j+4), hasBias)
			outRow[j+5] = simdTransposedDotFinish64(acc5, aRow, b5, kk, biasAt(j+5), hasBias)
			outRow[j+6] = simdTransposedDotFinish64(acc6, aRow, b6, kk, biasAt(j+6), hasBias)
			outRow[j+7] = simdTransposedDotFinish64(acc7, aRow, b7, kk, biasAt(j+7), hasBias)
		}
		for ; j < nDim; j++ {
			bRow := b[j*kDim : (j+1)*kDim]
			accf := float64(0)
			kk := 0
			for ; kk+4 <= kN; kk += 4 {
				accf += aRow[kk]*bRow[kk] +
					aRow[kk+1]*bRow[kk+1] +
					aRow[kk+2]*bRow[kk+2] +
					aRow[kk+3]*bRow[kk+3]
			}
			for ; kk < kN; kk++ {
				accf += aRow[kk] * bRow[kk]
			}
			if hasBias {
				accf += biasAt(j)
			}
			outRow[j] = accf
		}
	}
	return nil
}
