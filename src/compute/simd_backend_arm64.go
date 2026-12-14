//go:build goexperiment.simd && arm64

package compute

import (
	"context"
	"math"

	"simd/archsimd"
)

func simdBinaryFloat32(ctx context.Context, dst, a, b []float32, operation string) error {
	const lanes = 4
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x, y := archsimd.LoadFloat32x4(a[i:]), archsimd.LoadFloat32x4(b[i:])
		var z archsimd.Float32x4
		switch operation {
		case OpAdd:
			z = x.Add(y)
		case OpSub:
			z = x.Sub(y)
		case OpMul:
			z = x.Mul(y)
		case OpDiv:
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

func simdBinaryFloat64(ctx context.Context, dst, a, b []float64, operation string) error {
	const lanes = 2
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x, y := archsimd.LoadFloat64x2(a[i:]), archsimd.LoadFloat64x2(b[i:])
		var z archsimd.Float64x2
		switch operation {
		case OpAdd:
			z = x.Add(y)
		case OpSub:
			z = x.Sub(y)
		case OpMul:
			z = x.Mul(y)
		case OpDiv:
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

func simdUnaryFloat32(ctx context.Context, dst, a []float32, operation string) error {
	const lanes = 4
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x := archsimd.LoadFloat32x4(a[i:])
		var z archsimd.Float32x4
		switch operation {
		case OpNeg:
			z = x.Neg()
		case OpReLU:
			z = x.Max(archsimd.BroadcastFloat32x4(0))
			z = x.IfElse(x.NotEqual(x), z)
		case OpExp, OpLog:
			// ARM64 archsimd: fallback scalar-lane untuk exp/log (bitcast/shift API terbatas).
			var xv [4]float32
			x.Store(xv[:])
			for j := range xv {
				if operation == OpExp {
					xv[j] = float32(math.Exp(float64(xv[j])))
				} else {
					xv[j] = float32(math.Log(float64(xv[j])))
				}
			}
			z = archsimd.LoadFloat32x4(xv[:])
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

func simdUnaryFloat64(ctx context.Context, dst, a []float64, operation string) error {
	const lanes = 2
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x := archsimd.LoadFloat64x2(a[i:])
		var z archsimd.Float64x2
		switch operation {
		case OpNeg:
			z = x.Neg()
		case OpReLU:
			z = x.Max(archsimd.BroadcastFloat64x2(0))
			z = x.IfElse(x.NotEqual(x), z)
		case OpExp, OpLog:
			var xv [2]float64
			x.Store(xv[:])
			for j := range xv {
				if operation == OpExp {
					xv[j] = math.Exp(xv[j])
				} else {
					xv[j] = math.Log(xv[j])
				}
			}
			z = archsimd.LoadFloat64x2(xv[:])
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
func simdReduceSumFloat32(ctx context.Context, a []float32) (float32, error) {
	const lanes = 4
	// Akumulator lane dilebarkan ke float64 (NEON: dua akumulator
	// Float64x2 untuk separuh rendah/tinggi tiap blok float32)
	// sebelum penjumlahan; parsial float32 dapat overflow pada
	// data adversarial yang jumlah float64-nya finite (A3).
	var accLo, accHi archsimd.Float64x2
	i := 0
	for ; i+lanes <= len(a); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		v := archsimd.LoadFloat32x4(a[i:])
		accLo = accLo.Add(v.ConvertLo2ToFloat64())
		accHi = accHi.Add(v.HiToLo().ConvertLo2ToFloat64())
	}
	var tmpLo, tmpHi [2]float64
	accLo.Store(tmpLo[:])
	accHi.Store(tmpHi[:])
	var sum float64
	for _, v := range tmpLo {
		sum += v
	}
	for _, v := range tmpHi {
		sum += v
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
