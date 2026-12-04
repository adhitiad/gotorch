//go:build goexperiment.simd && amd64

package compute

import (
	"context"
	"math"

	"simd/archsimd"
)

func simdBinaryFloat32(ctx context.Context, dst, a, b []float32, operation string) error {
	const lanes = 8
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x, y := archsimd.LoadFloat32x8(a[i:]), archsimd.LoadFloat32x8(b[i:])
		var z archsimd.Float32x8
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
	const lanes = 4
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x, y := archsimd.LoadFloat64x4(a[i:]), archsimd.LoadFloat64x4(b[i:])
		var z archsimd.Float64x4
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
	const lanes = 8
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x := archsimd.LoadFloat32x8(a[i:])
		var z archsimd.Float32x8
		switch operation {
		case OpNeg:
			z = x.Neg()
		case OpReLU:
			z = x.Max(archsimd.BroadcastFloat32x8(0))
			z = x.Merge(z, x.IsNaN())
		case OpExp:
			z = simdExpFloat32x8(x)
		case OpLog:
			z = simdLogFloat32x8(x)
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
	const lanes = 4
	i := 0
	for ; i+lanes <= len(dst); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		x := archsimd.LoadFloat64x4(a[i:])
		var z archsimd.Float64x4
		switch operation {
		case OpNeg:
			z = x.Neg()
		case OpReLU:
			z = x.Max(archsimd.BroadcastFloat64x4(0))
			z = x.Merge(z, x.IsNaN())
		case OpExp:
			z = simdExpFloat64x4(x)
		case OpLog:
			z = simdLogFloat64x4(x)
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
	const lanes = 8
	var acc archsimd.Float32x8
	i := 0
	for ; i+lanes <= len(a); i += lanes {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		acc = acc.Add(archsimd.LoadFloat32x8(a[i:]))
	}
	var tmp [8]float32
	acc.Store(tmp[:])
	var sum float64
	for _, v := range tmp {
		sum += float64(v)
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

func simdExpFloat32x8(x archsimd.Float32x8) archsimd.Float32x8 {
	const (
		ln2Hi = float32(0.693359375)
		ln2Lo = float32(-2.12194440e-4)
		log2e = float32(1.44269504088896341)
		expHi = float32(88.3762626647949)
		expLo = float32(-88.3762626647949)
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
	// 2^n via exponent bits: (n+127) << 23
	ni := n.ConvertToInt32()
	expBits := ni.Add(archsimd.BroadcastInt32x8(127)).ShiftAllLeft(23)
	twoN := expBits.AsFloat32x8()
	y := poly.Mul(twoN)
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
	ni := n.ConvertToInt32().ExtendToInt64()
	expBits := ni.Add(archsimd.BroadcastInt64x4(1023)).ShiftAllLeft(52)
	twoN := expBits.AsFloat64x4()
	y := poly.Mul(twoN)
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
			aVal := archsimd.BroadcastFloat32x8(a[aBase+kk])
			bBase := kk * n
			col := 0
			for ; col+lanes <= n; col += lanes {
				accV := archsimd.LoadFloat32x8(acc[col:])
				bV := archsimd.LoadFloat32x8(b[bBase+col:])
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
