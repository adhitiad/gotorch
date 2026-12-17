//go:build goexperiment.simd && arm64

package compute

import (
	"context"
	"math"

	"simd/archsimd"

	"github.com/adhitiad/gotorch/src/errs"
)

// simdBinaryFloat32 mengeksekusi operasi biner float32 dengan dispatch
// operasi yang diangkat keluar loop utama dan blok utama di-unroll 4 vektor
// per iterasi (TASK_48 T48.1, cerminan dari jalur amd64). Operasi tak dikenal
// mempertahankan semantik lama: blok vektor menulis nol, ekor skalar tidak
// menulis apa pun.
func simdBinaryFloat32(ctx context.Context, dst, a, b []float32, operation string) error {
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
			x, y := archsimd.LoadFloat32x4(a[off:]), archsimd.LoadFloat32x4(b[off:])
			var z archsimd.Float32x4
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
		x, y := archsimd.LoadFloat32x4(a[i:]), archsimd.LoadFloat32x4(b[i:])
		var z archsimd.Float32x4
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
	for ; i < len(dst); i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		switch operation {
		case OpAdd:
			dst[i] = a[i] + b[i]
		case OpSub:
			dst[i] = a[i] - b[i]
		case OpMul:
			dst[i] = a[i] * b[i]
		case OpDiv:
			dst[i] = a[i] / b[i]
		}
	}
	return ctx.Err()
}

// simdBinaryFloat64 adalah pasangan float64 dari simdBinaryFloat32 (T48.1).
func simdBinaryFloat64(ctx context.Context, dst, a, b []float64, operation string) error {
	const lanes = 2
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
			x, y := archsimd.LoadFloat64x2(a[off:]), archsimd.LoadFloat64x2(b[off:])
			var z archsimd.Float64x2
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
		x, y := archsimd.LoadFloat64x2(a[i:]), archsimd.LoadFloat64x2(b[i:])
		var z archsimd.Float64x2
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
	for ; i < len(dst); i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		switch operation {
		case OpAdd:
			dst[i] = a[i] + b[i]
		case OpSub:
			dst[i] = a[i] - b[i]
		case OpMul:
			dst[i] = a[i] * b[i]
		case OpDiv:
			dst[i] = a[i] / b[i]
		}
	}
	return ctx.Err()
}

// simdUnaryFloat32 menjalankan operasi uner float32 dengan loop khusus per
// operasi (TASK_48 T48.1, cerminan amd64): broadcast nol relu di-hoist keluar
// loop dan dispatch string per iterasi dihilangkan. Exp/log tetap memakai
// fallback scalar-lane yang sama seperti sebelumnya.
func simdUnaryFloat32(ctx context.Context, dst, a []float32, operation string) error {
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
			z := archsimd.LoadFloat32x4(a[i:]).Neg()
			z.Store(dst[i:])
		}
	case OpReLU:
		zero := archsimd.BroadcastFloat32x4(0)
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			x := archsimd.LoadFloat32x4(a[i:])
			z := x.Max(zero)
			z = x.IfElse(x.NotEqual(x), z)
			z.Store(dst[i:])
		}
	case OpExp:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			// ARM64 archsimd: fallback scalar-lane untuk exp (bitcast/shift API terbatas).
			var xv [4]float32
			archsimd.LoadFloat32x4(a[i:]).Store(xv[:])
			for j := range xv {
				xv[j] = float32(math.Exp(float64(xv[j])))
			}
			archsimd.LoadFloat32x4(xv[:]).Store(dst[i:])
		}
	case OpLog:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			// ARM64 archsimd: fallback scalar-lane untuk log (bitcast/shift API terbatas).
			var xv [4]float32
			archsimd.LoadFloat32x4(a[i:]).Store(xv[:])
			for j := range xv {
				xv[j] = float32(math.Log(float64(xv[j])))
			}
			archsimd.LoadFloat32x4(xv[:]).Store(dst[i:])
		}
	default:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			var z archsimd.Float32x4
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

// simdUnaryFloat64 adalah pasangan float64 dari simdUnaryFloat32 (T48.1).
func simdUnaryFloat64(ctx context.Context, dst, a []float64, operation string) error {
	const lanes = 2
	i := 0
	switch operation {
	case OpNeg:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			z := archsimd.LoadFloat64x2(a[i:]).Neg()
			z.Store(dst[i:])
		}
	case OpReLU:
		zero := archsimd.BroadcastFloat64x2(0)
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			x := archsimd.LoadFloat64x2(a[i:])
			z := x.Max(zero)
			z = x.IfElse(x.NotEqual(x), z)
			z.Store(dst[i:])
		}
	case OpExp:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			var xv [2]float64
			archsimd.LoadFloat64x2(a[i:]).Store(xv[:])
			for j := range xv {
				xv[j] = math.Exp(xv[j])
			}
			archsimd.LoadFloat64x2(xv[:]).Store(dst[i:])
		}
	case OpLog:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			var xv [2]float64
			archsimd.LoadFloat64x2(a[i:]).Store(xv[:])
			for j := range xv {
				xv[j] = math.Log(xv[j])
			}
			archsimd.LoadFloat64x2(xv[:]).Store(dst[i:])
		}
	default:
		for ; i+lanes <= len(dst); i += lanes {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			var z archsimd.Float64x2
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
// (cerminan amd64): jumlah dan relu diterapkan pada register vektor yang
// sama tanpa tensor intermediate. NaN dipertahankan seperti reference
// (IfElse dengan NotEqual, pola yang sama dengan relu di simdUnaryFloat32).
func simdFusedAddReluFloat32(ctx context.Context, dst, a, b []float32) error {
	const lanes = 4
	zero := archsimd.BroadcastFloat32x4(0)
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		s := archsimd.LoadFloat32x4(a[i:]).Add(archsimd.LoadFloat32x4(b[i:]))
		z := s.Max(zero)
		z = s.IfElse(s.NotEqual(s), z)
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

// simdFusedAddSigmoidFloat32 menjalankan sigmoid(a+b) dalam satu lintasan
// (cerminan amd64). ARM64 archsimd belum menyediakan exp vektor, jadi exp
// dihitung scalar-lane seperti jalur unary exp NEON yang ada.
func simdFusedAddSigmoidFloat32(ctx context.Context, dst, a, b []float32) error {
	const lanes = 4
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		s := archsimd.LoadFloat32x4(a[i:]).Add(archsimd.LoadFloat32x4(b[i:]))
		var xv [4]float32
		s.Store(xv[:])
		for j := range xv {
			xv[j] = float32(1 / (1 + math.Exp(-float64(xv[j]))))
		}
		archsimd.LoadFloat32x4(xv[:]).Store(dst[i:])
	}
	for ; i < len(dst); i++ {
		dst[i] = float32(1 / (1 + math.Exp(-(float64(a[i]) + float64(b[i])))))
	}
	return ctx.Err()
}

// simdFusedAddSigmoidFloat64 adalah pasangan float64 dari
// simdFusedAddSigmoidFloat32.
func simdFusedAddSigmoidFloat64(ctx context.Context, dst, a, b []float64) error {
	const lanes = 2
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		s := archsimd.LoadFloat64x2(a[i:]).Add(archsimd.LoadFloat64x2(b[i:]))
		var xv [2]float64
		s.Store(xv[:])
		for j := range xv {
			xv[j] = 1 / (1 + math.Exp(-xv[j]))
		}
		archsimd.LoadFloat64x2(xv[:]).Store(dst[i:])
	}
	for ; i < len(dst); i++ {
		dst[i] = 1 / (1 + math.Exp(-(a[i] + b[i])))
	}
	return ctx.Err()
}

// simdFusedArithFloat32 menjalankan pola fused aritmetika tiga input
// (cerminan amd64) dalam satu lintasan dengan lebar NEON.
func simdFusedArithFloat32(ctx context.Context, dst, a, b, c []float32, operation string) error {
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
		x := archsimd.LoadFloat32x4(a[i:])
		y := archsimd.LoadFloat32x4(b[i:])
		w := archsimd.LoadFloat32x4(c[i:])
		var z archsimd.Float32x4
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
	const lanes = 2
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
		x := archsimd.LoadFloat64x2(a[i:])
		y := archsimd.LoadFloat64x2(b[i:])
		w := archsimd.LoadFloat64x2(c[i:])
		var z archsimd.Float64x2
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
	const lanes = 2
	zero := archsimd.BroadcastFloat64x2(0)
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		s := archsimd.LoadFloat64x2(a[i:]).Add(archsimd.LoadFloat64x2(b[i:]))
		z := s.Max(zero)
		z = s.IfElse(s.NotEqual(s), z)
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
	const lanes = 4
	// Akumulator lane dilebarkan ke float64 (NEON: dua akumulator
	// Float64x2 untuk separuh rendah/tinggi tiap blok float32)
	// sebelum penjumlahan; parsial float32 dapat overflow pada
	// data adversarial yang jumlah float64-nya finite (A3).
	// Empat pasangan akumulator independen (T48.2) mematahkan rantai
	// latensi tunggal; reassosiasi float64 akhir tetap deterministik.
	var accLo0, accHi0, accLo1, accHi1 archsimd.Float64x2
	var accLo2, accHi2, accLo3, accHi3 archsimd.Float64x2
	i := 0
	for ; i+4*lanes <= len(a); i += 4 * lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		v0 := archsimd.LoadFloat32x4(a[i:])
		accLo0 = accLo0.Add(v0.ConvertLo2ToFloat64())
		accHi0 = accHi0.Add(v0.HiToLo().ConvertLo2ToFloat64())
		v1 := archsimd.LoadFloat32x4(a[i+lanes:])
		accLo1 = accLo1.Add(v1.ConvertLo2ToFloat64())
		accHi1 = accHi1.Add(v1.HiToLo().ConvertLo2ToFloat64())
		v2 := archsimd.LoadFloat32x4(a[i+2*lanes:])
		accLo2 = accLo2.Add(v2.ConvertLo2ToFloat64())
		accHi2 = accHi2.Add(v2.HiToLo().ConvertLo2ToFloat64())
		v3 := archsimd.LoadFloat32x4(a[i+3*lanes:])
		accLo3 = accLo3.Add(v3.ConvertLo2ToFloat64())
		accHi3 = accHi3.Add(v3.HiToLo().ConvertLo2ToFloat64())
	}
	for ; i+lanes <= len(a); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		v := archsimd.LoadFloat32x4(a[i:])
		accLo0 = accLo0.Add(v.ConvertLo2ToFloat64())
		accHi0 = accHi0.Add(v.HiToLo().ConvertLo2ToFloat64())
	}
	var sum float64
	for _, acc := range [...]archsimd.Float64x2{accLo0, accHi0, accLo1, accHi1, accLo2, accHi2, accLo3, accHi3} {
		var tmp [2]float64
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
	const lanes = 2
	// Satu akumulator dipertahankan, konsisten dengan amd64: varian
	// multi-akumulator terukur lebih lambat pada Zen3 (T48.2, audit
	// TASK_48_SUM_T48.2).
	var acc archsimd.Float64x2
	i := 0
	for ; i+lanes <= len(a); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		acc = acc.Add(archsimd.LoadFloat64x2(a[i:]))
	}
	var tmp [2]float64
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

func simdMatMulFloat32(ctx context.Context, dst, a, b []float32, rowStart, rowEnd, _, kDim, nDim int64) error {
	const lanes = 4
	n := int(nDim)
	kN := int(kDim)
	// Akumulasi dalam float64 (scratch per baris dipakai ulang
	// antar baris) lalu konversi sekali ke float32 di akhir baris,
	// sama dengan referensi Pure Go (regresi numerik A3). Blok
	// float32x4 dilebarkan menjadi dua Float64x2 (rendah/tinggi).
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
			aVal := archsimd.BroadcastFloat64x2(float64(a[aBase+kk]))
			bBase := kk * n
			col := 0
			for ; col+lanes <= n; col += lanes {
				bV := archsimd.LoadFloat32x4(b[bBase+col:])
				loAcc := archsimd.LoadFloat64x2(scratch[col : col+2])
				aVal.Mul(bV.ConvertLo2ToFloat64()).Add(loAcc).Store(scratch[col : col+2])
				hiAcc := archsimd.LoadFloat64x2(scratch[col+2 : col+4])
				aVal.Mul(bV.HiToLo().ConvertLo2ToFloat64()).Add(hiAcc).Store(scratch[col+2 : col+4])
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

func simdMatMulFloat64(ctx context.Context, dst, a, b []float64, rowStart, rowEnd, _, kDim, nDim int64) error {
	const lanes = 2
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
			aVal := archsimd.BroadcastFloat64x2(a[aBase+kk])
			bBase := kk * n
			col := 0
			for ; col+lanes <= n; col += lanes {
				accV := archsimd.LoadFloat64x2(acc[col:])
				bV := archsimd.LoadFloat64x2(b[bBase+col:])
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

// simdTransposedMatMulAvailable menandai dukungan kernel matmul
// transposed-B SIMD pada arsitektur ini: arm64 belum memiliki
// kernelnya, sehingga pola transposed tetap memakai kernel
// referensi scalar (fallback jujur, bukan diam-diam).
const simdTransposedMatMulAvailable = false

func simdMatMulTransposedFloat32(_ context.Context, _, _, _, _ []float32, _, _, _, _ int64) error {
	return errs.ErrUnsupportedBackend
}

func simdMatMulTransposedFloat64(_ context.Context, _, _, _, _ []float64, _, _, _, _ int64) error {
	return errs.ErrUnsupportedBackend
}

// Stub kernel packed-GEMV untuk arm64: fungsi ada agar build SIMD
// arm64 terkompilasi, tetapi tidak pernah terpilih karena
// simdTransposedMatMulAvailable=false di arsitektur ini.
func simdMatMulTransposedPackedFloat32(_ context.Context, _, _, _, _ []float32, _, _, _, _ int64) error {
	return errs.ErrUnsupportedBackend
}

func simdMatMulTransposedPackedFloat64(_ context.Context, _, _, _, _ []float64, _, _, _, _ int64) error {
	return errs.ErrUnsupportedBackend
}
