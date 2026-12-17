//go:build goexperiment.simd && amd64

package compute

import (
	"context"
	"math"

	"simd/archsimd"
)

// simdBinaryFloat32 mengeksekusi operasi biner float32 dengan dispatch
// operasi yang diangkat keluar loop utama dan blok utama di-unroll 4 vektor
// per iterasi (TASK_48 T48.1; profil T44.2 menunjukkan switch string per
// vektor dan loop satu vektor mendominasi kernel-only). Operasi tak dikenal
// mempertahankan semantik lama: blok vektor menulis nol, ekor skalar tidak
// menulis apa pun.
func simdBinaryFloat32(ctx context.Context, dst, a, b []float32, operation string) error {
	const lanes = 8
	code := -1
	switch operation {
	case OpAdd:
		code = 0
	case OpSub:
		code = 1
	case OpMul:
		code = 2
	case OpDiv:
		code = 3
	}
	n := len(dst)
	i := 0
	// Unroll eksplisit tanpa loop-j dicoba pada T48.2 dan direvert:
	// median kernel-only add tidak membaik material (>=10% tidak
	// tercapai; kernel bandwidth-bound pada jalur archsimd).
	for ; i+4*lanes <= n; i += 4 * lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		for j := 0; j < 4; j++ {
			off := i + j*lanes
			x, y := archsimd.LoadFloat32x8(a[off:]), archsimd.LoadFloat32x8(b[off:])
			var z archsimd.Float32x8
			switch code {
			case 0:
				z = x.Add(y)
			case 1:
				z = x.Sub(y)
			case 2:
				z = x.Mul(y)
			case 3:
				z = x.Div(y)
			}
			z.Store(dst[off:])
		}
	}
	for ; i+lanes <= n; i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x, y := archsimd.LoadFloat32x8(a[i:]), archsimd.LoadFloat32x8(b[i:])
		var z archsimd.Float32x8
		switch code {
		case 0:
			z = x.Add(y)
		case 1:
			z = x.Sub(y)
		case 2:
			z = x.Mul(y)
		case 3:
			z = x.Div(y)
		}
		z.Store(dst[i:])
	}
	for ; i < n; i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		switch code {
		case 0:
			dst[i] = a[i] + b[i]
		case 1:
			dst[i] = a[i] - b[i]
		case 2:
			dst[i] = a[i] * b[i]
		case 3:
			dst[i] = a[i] / b[i]
		}
	}
	return ctx.Err()
}

// simdBinaryFloat64 adalah pasangan float64 dari simdBinaryFloat32 (T48.1):
// kode operasi integer diangkat keluar loop dan blok utama di-unroll 4 vektor.
func simdBinaryFloat64(ctx context.Context, dst, a, b []float64, operation string) error {
	const lanes = 4
	code := -1
	switch operation {
	case OpAdd:
		code = 0
	case OpSub:
		code = 1
	case OpMul:
		code = 2
	case OpDiv:
		code = 3
	}
	n := len(dst)
	i := 0
	for ; i+4*lanes <= n; i += 4 * lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		for j := 0; j < 4; j++ {
			off := i + j*lanes
			x, y := archsimd.LoadFloat64x4(a[off:]), archsimd.LoadFloat64x4(b[off:])
			var z archsimd.Float64x4
			switch code {
			case 0:
				z = x.Add(y)
			case 1:
				z = x.Sub(y)
			case 2:
				z = x.Mul(y)
			case 3:
				z = x.Div(y)
			}
			z.Store(dst[off:])
		}
	}
	for ; i+lanes <= n; i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x, y := archsimd.LoadFloat64x4(a[i:]), archsimd.LoadFloat64x4(b[i:])
		var z archsimd.Float64x4
		switch code {
		case 0:
			z = x.Add(y)
		case 1:
			z = x.Sub(y)
		case 2:
			z = x.Mul(y)
		case 3:
			z = x.Div(y)
		}
		z.Store(dst[i:])
	}
	for ; i < n; i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		switch code {
		case 0:
			dst[i] = a[i] + b[i]
		case 1:
			dst[i] = a[i] - b[i]
		case 2:
			dst[i] = a[i] * b[i]
		case 3:
			dst[i] = a[i] / b[i]
		}
	}
	return ctx.Err()
}

// simdUnaryFloat32 menjalankan operasi uner float32 dengan loop khusus per
// operasi (TASK_48 T48.1): dispatch string dan broadcast nol per iterasi pada
// implementasi lama terukur mendominasi profil kernel relu. Operasi tak
// dikenal mempertahankan semantik lama (blok vektor nol, ekor tidak menulis).
func simdUnaryFloat32(ctx context.Context, dst, a []float32, operation string) error {
	const lanes = 8
	i := 0
	switch operation {
	case OpNeg:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			z := archsimd.LoadFloat32x8(a[i:]).Neg()
			z.Store(dst[i:])
		}
	case OpReLU:
		zero := archsimd.BroadcastFloat32x8(0)
		// Unroll 4 vektor dicoba pada T48.2 dan direvert: median
		// kernel-only tidak membaik (bandwidth-bound, bukan ILP).
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			x := archsimd.LoadFloat32x8(a[i:])
			z := x.Max(zero)
			z = x.Merge(z, x.IsNaN())
			z.Store(dst[i:])
		}
	case OpExp:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			z := simdExpFloat32x8(archsimd.LoadFloat32x8(a[i:]))
			z.Store(dst[i:])
		}
	case OpLog:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if hasSubnormalFloat32Block(a[i : i+lanes]) {
				for j := 0; j < lanes; j++ {
					dst[i+j] = float32(math.Log(float64(a[i+j])))
				}
				continue
			}
			z := simdLogFloat32x8(archsimd.LoadFloat32x8(a[i:]))
			z.Store(dst[i:])
		}
	default:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			var z archsimd.Float32x8
			z.Store(dst[i:])
		}
	}
	for ; i < len(dst); i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		switch operation {
		case OpNeg:
			dst[i] = -a[i]
		case OpReLU:
			if math.IsNaN(float64(a[i])) || a[i] > 0 {
				dst[i] = a[i]
			} else {
				dst[i] = 0
			}
		case OpExp:
			dst[i] = float32(math.Exp(float64(a[i])))
		case OpLog:
			dst[i] = float32(math.Log(float64(a[i])))
		}
	}
	return ctx.Err()
}

// simdUnaryFloat64 adalah pasangan float64 dari simdUnaryFloat32 (T48.1):
// loop khusus per operasi dengan broadcast nol relu yang di-hoist.
func simdUnaryFloat64(ctx context.Context, dst, a []float64, operation string) error {
	const lanes = 4
	i := 0
	switch operation {
	case OpNeg:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			z := archsimd.LoadFloat64x4(a[i:]).Neg()
			z.Store(dst[i:])
		}
	case OpReLU:
		zero := archsimd.BroadcastFloat64x4(0)
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			x := archsimd.LoadFloat64x4(a[i:])
			z := x.Max(zero)
			z = x.Merge(z, x.IsNaN())
			z.Store(dst[i:])
		}
	case OpExp:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			z := simdExpFloat64x4(archsimd.LoadFloat64x4(a[i:]))
			z.Store(dst[i:])
		}
	case OpLog:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if hasSubnormalFloat64Block(a[i : i+lanes]) {
				for j := 0; j < lanes; j++ {
					dst[i+j] = math.Log(a[i+j])
				}
				continue
			}
			z := simdLogFloat64x4(archsimd.LoadFloat64x4(a[i:]))
			z.Store(dst[i:])
		}
	default:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			var z archsimd.Float64x4
			z.Store(dst[i:])
		}
	}
	for ; i < len(dst); i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		switch operation {
		case OpNeg:
			dst[i] = -a[i]
		case OpReLU:
			if math.IsNaN(a[i]) || a[i] > 0 {
				dst[i] = a[i]
			} else {
				dst[i] = 0
			}
		case OpExp:
			dst[i] = math.Exp(a[i])
		case OpLog:
			dst[i] = math.Log(a[i])
		}
	}
	return ctx.Err()
}

// simdFusedAddReluFloat32 menjalankan relu(a+b) float32 dalam satu lintasan
// (T49.1 butir 2): jumlah dan relu diterapkan pada register vektor yang sama
// tanpa tensor intermediate. NaN dipertahankan seperti reference
// (Max lalu Merge dengan mask IsNaN atas jumlah). Ekor skalar memakai
// semantik yang sama.
func simdFusedAddReluFloat32(ctx context.Context, dst, a, b []float32) error {
	const lanes = 8
	zero := archsimd.BroadcastFloat32x8(0)
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		s := archsimd.LoadFloat32x8(a[i:]).Add(archsimd.LoadFloat32x8(b[i:]))
		z := s.Max(zero)
		z = s.Merge(z, s.IsNaN())
		z.Store(dst[i:])
	}
	for ; i < len(dst); i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		v := a[i] + b[i]
		if math.IsNaN(float64(v)) || v > 0 {
			dst[i] = v
		} else {
			dst[i] = 0
		}
	}
	return ctx.Err()
}

// simdFusedAddSigmoidFloat32 menjalankan sigmoid(a+b) dalam satu lintasan:
// exp vektor dari -(a+b), lalu 1/(1+exp). Kasus khusus (NaN, ±Inf) mengikuti
// perilaku exp vektor yang sudah diuji.
func simdFusedAddSigmoidFloat32(ctx context.Context, dst, a, b []float32) error {
	const lanes = 8
	one := archsimd.BroadcastFloat32x8(1)
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		s := archsimd.LoadFloat32x8(a[i:]).Add(archsimd.LoadFloat32x8(b[i:]))
		e := simdExpFloat32x8(s.Neg())
		z := one.Div(one.Add(e))
		z.Store(dst[i:])
	}
	for ; i < len(dst); i++ {
		dst[i] = float32(1 / (1 + math.Exp(-(float64(a[i]) + float64(b[i])))))
	}
	return ctx.Err()
}

// simdFusedAddSigmoidFloat64 adalah pasangan float64 dari
// simdFusedAddSigmoidFloat32.
func simdFusedAddSigmoidFloat64(ctx context.Context, dst, a, b []float64) error {
	const lanes = 4
	one := archsimd.BroadcastFloat64x4(1)
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		s := archsimd.LoadFloat64x4(a[i:]).Add(archsimd.LoadFloat64x4(b[i:]))
		e := simdExpFloat64x4(s.Neg())
		z := one.Div(one.Add(e))
		z.Store(dst[i:])
	}
	for ; i < len(dst); i++ {
		dst[i] = 1 / (1 + math.Exp(-(a[i] + b[i])))
	}
	return ctx.Err()
}

// simdFusedArithFloat32 menjalankan pola fused aritmetika tiga input
// (add_add, mul_add, mul_mul, elementwise_chain) dalam satu lintasan. Kode
// operasi diangkat keluar loop; semantik skalar sama dengan reference.
func simdFusedArithFloat32(ctx context.Context, dst, a, b, c []float32, operation string) error {
	const lanes = 8
	code := -1
	switch operation {
	case OpFusedAddAdd:
		code = 0
	case OpFusedMulAdd:
		code = 1
	case OpFusedMulMul:
		code = 2
	case OpFusedElementwiseChain:
		code = 3
	}
	n := len(dst)
	i := 0
	for ; i+lanes <= n; i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x := archsimd.LoadFloat32x8(a[i:])
		y := archsimd.LoadFloat32x8(b[i:])
		w := archsimd.LoadFloat32x8(c[i:])
		var z archsimd.Float32x8
		switch code {
		case 0:
			z = x.Add(y).Add(w)
		case 1:
			z = x.Mul(y).Add(w)
		case 2:
			z = x.Mul(y).Mul(w)
		case 3:
			z = x.Add(y).Mul(w)
		}
		z.Store(dst[i:])
	}
	for ; i < n; i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		switch code {
		case 0:
			dst[i] = a[i] + b[i] + c[i]
		case 1:
			dst[i] = a[i]*b[i] + c[i]
		case 2:
			dst[i] = a[i] * b[i] * c[i]
		case 3:
			dst[i] = (a[i] + b[i]) * c[i]
		}
	}
	return ctx.Err()
}

// simdFusedArithFloat64 adalah pasangan float64 dari simdFusedArithFloat32.
func simdFusedArithFloat64(ctx context.Context, dst, a, b, c []float64, operation string) error {
	const lanes = 4
	code := -1
	switch operation {
	case OpFusedAddAdd:
		code = 0
	case OpFusedMulAdd:
		code = 1
	case OpFusedMulMul:
		code = 2
	case OpFusedElementwiseChain:
		code = 3
	}
	n := len(dst)
	i := 0
	for ; i+lanes <= n; i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x := archsimd.LoadFloat64x4(a[i:])
		y := archsimd.LoadFloat64x4(b[i:])
		w := archsimd.LoadFloat64x4(c[i:])
		var z archsimd.Float64x4
		switch code {
		case 0:
			z = x.Add(y).Add(w)
		case 1:
			z = x.Mul(y).Add(w)
		case 2:
			z = x.Mul(y).Mul(w)
		case 3:
			z = x.Add(y).Mul(w)
		}
		z.Store(dst[i:])
	}
	for ; i < n; i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		switch code {
		case 0:
			dst[i] = a[i] + b[i] + c[i]
		case 1:
			dst[i] = a[i]*b[i] + c[i]
		case 2:
			dst[i] = a[i] * b[i] * c[i]
		case 3:
			dst[i] = (a[i] + b[i]) * c[i]
		}
	}
	return ctx.Err()
}

// simdFusedAddReluFloat64 adalah pasangan float64 dari
// simdFusedAddReluFloat32.
func simdFusedAddReluFloat64(ctx context.Context, dst, a, b []float64) error {
	const lanes = 4
	zero := archsimd.BroadcastFloat64x4(0)
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		s := archsimd.LoadFloat64x4(a[i:]).Add(archsimd.LoadFloat64x4(b[i:]))
		z := s.Max(zero)
		z = s.Merge(z, s.IsNaN())
		z.Store(dst[i:])
	}
	for ; i < len(dst); i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		v := a[i] + b[i]
		if math.IsNaN(v) || v > 0 {
			dst[i] = v
		} else {
			dst[i] = 0
		}
	}
	return ctx.Err()
}

func simdReduceSumFloat32(ctx context.Context, a []float32) (float32, error) {
	const lanes = 8
	// Akumulator lane dilebarkan ke float64 sebelum penjumlahan:
	// parsial float32 dapat overflow ke Inf pada data adversarial
	// yang jumlah float64-nya finite (regresi numerik A3), sedangkan
	// referensi Pure Go mengakumulasi float32 dalam float64.
	// Setiap blok float32x8 dilebarkan sebagai dua Float64x4
	// (rendah/tinggi); Float64x8 membutuhkan instruksi di luar
	// AVX2 dan dapat fault pada CPU ber-AVX2 saja.
	//
	// Empat pasangan akumulator independen (lo/hi x 4 blok) mematahkan
	// rantai latensi penjumlahan tunggal (TASK_48 T48.2): jumlah akhir
	// tetap reassosiasi float64 yang deterministik per build (urutan
	// horizontal tetap di akhir), toleransi diferensial terhadap
	// referensi sekuensial sama seperti versi satu akumulator.
	var accLo0, accHi0, accLo1, accHi1 archsimd.Float64x4
	var accLo2, accHi2, accLo3, accHi3 archsimd.Float64x4
	i := 0
	for ; i+4*lanes <= len(a); i += 4 * lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		v0 := archsimd.LoadFloat32x8(a[i:])
		accLo0 = accLo0.Add(v0.GetLo().ConvertToFloat64())
		accHi0 = accHi0.Add(v0.GetHi().ConvertToFloat64())
		v1 := archsimd.LoadFloat32x8(a[i+lanes:])
		accLo1 = accLo1.Add(v1.GetLo().ConvertToFloat64())
		accHi1 = accHi1.Add(v1.GetHi().ConvertToFloat64())
		v2 := archsimd.LoadFloat32x8(a[i+2*lanes:])
		accLo2 = accLo2.Add(v2.GetLo().ConvertToFloat64())
		accHi2 = accHi2.Add(v2.GetHi().ConvertToFloat64())
		v3 := archsimd.LoadFloat32x8(a[i+3*lanes:])
		accLo3 = accLo3.Add(v3.GetLo().ConvertToFloat64())
		accHi3 = accHi3.Add(v3.GetHi().ConvertToFloat64())
	}
	for ; i+lanes <= len(a); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		v := archsimd.LoadFloat32x8(a[i:])
		accLo0 = accLo0.Add(v.GetLo().ConvertToFloat64())
		accHi0 = accHi0.Add(v.GetHi().ConvertToFloat64())
	}
	var sum float64
	for _, acc := range [...]archsimd.Float64x4{accLo0, accHi0, accLo1, accHi1, accLo2, accHi2, accLo3, accHi3} {
		var tmp [4]float64
		acc.Store(tmp[:])
		for _, v := range tmp {
			sum += v
		}
	}
	for ; i < len(a); i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		sum += float64(a[i])
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	return float32(sum), nil
}

func simdReduceSumFloat64(ctx context.Context, a []float64) (float64, error) {
	const lanes = 4
	// Satu akumulator dipertahankan: varian multi-akumulator T48.2
	// terukur lebih lambat pada Zen3 (register pressure), lihat
	// audit TASK_48_SUM_T48.2.
	var acc archsimd.Float64x4
	i := 0
	for ; i+lanes <= len(a); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		acc = acc.Add(archsimd.LoadFloat64x4(a[i:]))
	}
	var tmp [4]float64
	acc.Store(tmp[:])
	var sum float64
	for _, v := range tmp {
		sum += v
	}
	for ; i < len(a); i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		sum += a[i]
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	return sum, nil
}

// hasSubnormalFloat32Block melaporkan apakah blok memuat subnormal
// (field eksponen nol dengan fraksi nonzero). SimdLog memperlakukan
// mantisa subnormal seolah normal [1,2), sehingga blok semacam itu
// ditangani jalur skalar math.Log yang benar.
func hasSubnormalFloat32Block(values []float32) bool {
	for _, v := range values {
		bits := math.Float32bits(v)
		if bits&0x7f800000 == 0 && bits&0x007fffff != 0 {
			return true
		}
	}
	return false
}

func hasSubnormalFloat64Block(values []float64) bool {
	for _, v := range values {
		bits := math.Float64bits(v)
		if bits&0x7ff0000000000000 == 0 && bits&0x000fffffffffffff != 0 {
			return true
		}
	}
	return false
}

func simdExpFloat32x8(x archsimd.Float32x8) archsimd.Float32x8 {
	const (
		ln2Hi = float32(0.693359375)
		ln2Lo = float32(-2.12194440e-4)
		log2e = float32(1.44269504088896341)
		expHi = float32(88.72283935503306)   // ln(max float32)
		expLo = float32(-103.97207779511332) // ln(2^-150): di bawah ini exp membulat ke 0
		c1    = float32(1.0)
		c2    = float32(0.5)
		c3    = float32(1.0 / 6.0)
		c4    = float32(1.0 / 24.0)
		c5    = float32(1.0 / 120.0)
		c6    = float32(1.0 / 720.0)
	)
	// Clamp for polynomial stability; special cases handled below.
	xc := x.Max(archsimd.BroadcastFloat32x8(expLo)).Min(archsimd.BroadcastFloat32x8(expHi))
	n := xc.Mul(archsimd.BroadcastFloat32x8(log2e)).Round()
	r := xc.Sub(n.Mul(archsimd.BroadcastFloat32x8(ln2Hi))).Sub(n.Mul(archsimd.BroadcastFloat32x8(ln2Lo)))
	// Taylor 6: exp(r) ≈ 1 + r*(1 + r*(1/2 + r*(1/6 + r*(1/24 + r*(1/120 + r/720)))))
	p := n.Mul(archsimd.BroadcastFloat32x8(float32(0))) // zero vector
	_ = p
	poly := archsimd.BroadcastFloat32x8(c6)
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat32x8(c5))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat32x8(c4))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat32x8(c3))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat32x8(c2))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat32x8(c1))
	poly = poly.Mul(r).Add(archsimd.BroadcastFloat32x8(c1))
	// 2^n via exponent bits: (n+127) << 23. n di luar [-126,127] tidak
	// dapat direpresentasikan sebagai float32 normal: clamp n ke rentang
	// itu dan kalikan faktor koreksi 2^(n-clamped) yang juga normal
	// (diff hanya -2..1 untuk rentang xc ini), sehingga hasil subnormal
	// dan batas atas tetap benar alih-alih bit Inf/negatif (bug hunt CP-3).
	// Clamp dilakukan di domain float (n sudah integral dari Round)
	// karena Min/Max Int64x4 dapat mengemisi instruksi di luar AVX2.
	clampedF := n.Max(archsimd.BroadcastFloat32x8(-126)).Min(archsimd.BroadcastFloat32x8(127))
	ni := clampedF.ConvertToInt32()
	expBits := ni.Add(archsimd.BroadcastInt32x8(127)).ShiftAllLeft(23)
	twoN := expBits.AsFloat32x8()
	diff := n.Sub(clampedF).ConvertToInt32()
	corrBits := diff.Add(archsimd.BroadcastInt32x8(127)).ShiftAllLeft(23)
	y := poly.Mul(twoN).Mul(corrBits.AsFloat32x8())
	// Handle specials: NaN stays NaN, x>expHi -> +Inf, x<expLo -> 0
	y = archsimd.BroadcastFloat32x8(0).Merge(y, x.Less(archsimd.BroadcastFloat32x8(expLo)))
	posInf := archsimd.BroadcastFloat32x8(float32(math.Inf(1)))
	y = posInf.Merge(y, x.Greater(archsimd.BroadcastFloat32x8(expHi)))
	y = x.Merge(y, x.IsNaN())
	return y
}

func simdLogFloat32x8(x archsimd.Float32x8) archsimd.Float32x8 {
	const (
		ln2Hi = float32(0.6931381225595478)
		ln2Lo = float32(9.058000614518777e-6)
		lg1   = float32(0.66666662693)
		lg2   = float32(0.40000972104)
		lg3   = float32(0.28499728441)
		lg4   = float32(0.24279078841)
	)
	ix := x.AsUint32x8()
	// exponent: e = ((ix>>23)&0xFF) - 127
	ei := ix.ShiftAllRight(23).And(archsimd.BroadcastUint32x8(0xFF))
	e := ei.AsInt32x8().Sub(archsimd.BroadcastInt32x8(127)).ConvertToFloat32()
	// mantissa in [1,2)
	mant := ix.And(archsimd.BroadcastUint32x8(0x007FFFFF)).Or(archsimd.BroadcastUint32x8(0x3F800000)).AsFloat32x8()
	// if mant >= sqrt(2), mant/=2, e+=1
	sqrt2 := archsimd.BroadcastFloat32x8(1.4142135381698608)
	gtSqrt2 := mant.Greater(sqrt2)
	mantAdj := mant.Mul(archsimd.BroadcastFloat32x8(0.5))
	mant = mantAdj.Merge(mant, gtSqrt2)
	e = e.Add(archsimd.BroadcastFloat32x8(1)).Merge(e, gtSqrt2)

	f := mant.Sub(archsimd.BroadcastFloat32x8(1))
	s := f.Div(f.Add(archsimd.BroadcastFloat32x8(2)))
	z := s.Mul(s)
	w := z.Mul(z)
	t1 := w.Mul(archsimd.BroadcastFloat32x8(lg2).Add(w.Mul(archsimd.BroadcastFloat32x8(lg4))))
	t2 := z.Mul(archsimd.BroadcastFloat32x8(lg1).Add(w.Mul(archsimd.BroadcastFloat32x8(lg3))))
	r := t1.Add(t2)
	hfsq := archsimd.BroadcastFloat32x8(0.5).Mul(f).Mul(f)
	y := e.Mul(archsimd.BroadcastFloat32x8(ln2Hi))
	y = y.Add(f.Sub(hfsq.Sub(s.Mul(hfsq.Add(r)))).Add(e.Mul(archsimd.BroadcastFloat32x8(ln2Lo))))

	// specials
	negInf := archsimd.BroadcastFloat32x8(float32(math.Inf(-1)))
	posInf := archsimd.BroadcastFloat32x8(float32(math.Inf(1)))
	nan := archsimd.BroadcastFloat32x8(float32(math.NaN()))
	zero := archsimd.BroadcastFloat32x8(0)
	y = negInf.Merge(y, x.Equal(zero))   // log(0) = -Inf
	y = nan.Merge(y, x.Less(zero))       // log(x<0) = NaN
	y = posInf.Merge(y, x.Equal(posInf)) // log(+Inf) = +Inf
	y = x.Merge(y, x.IsNaN())            // NaN passthrough
	return y
}
