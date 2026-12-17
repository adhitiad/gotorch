package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDotInt8ScalarExtremeValues memastikan dot product skalar exact untuk
// nilai ekstrem int8 (produk -128*-128 = 16384 tidak overflow int64).
func TestDotInt8ScalarExtremeValues(t *testing.T) {
	a := []int8{-128, 127, -128, 127}
	b := []int8{-128, 127, 127, -128}
	want := int64(16384 + 16129 - 16256 - 16256)
	if got := dotInt8Scalar(a, b); got != want {
		t.Fatalf("dotInt8Scalar = %d, want %d", got, want)
	}
	if got := dotInt8Scalar(nil, nil); got != 0 {
		t.Fatalf("empty dot = %d, want 0", got)
	}
}

// quantizedMatMulFloatReference adalah algoritma lama (akumulasi float64 per
// elemen) yang dipakai sebagai referensi independen untuk parity kernel baru.
func quantizedMatMulFloatReference(aVals, bVals []int8, M, K, N int64, scalesA []float64, zpsA []int64, scalesB []float64, zpsB []int64) []float32 {
	out := make([]float32, M*N)
	for i := int64(0); i < M; i++ {
		for j := int64(0); j < N; j++ {
			var acc float64
			for k := int64(0); k < K; k++ {
				qa := float64(aVals[i*K+k]) - float64(zpsA[i])
				qb := float64(bVals[k*N+j]) - float64(zpsB[j])
				acc += qa * qb
			}
			out[i*N+j] = scaledScaleProductFloat32(acc, scalesA[i], scalesB[j])
		}
	}
	return out
}

func int8Tensor(t *testing.T, rows, cols int64, vals []int8) *tensor.Tensor {
	t.Helper()
	tt, err := tensor.NewTensor(dtype.Int8, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	if err := tensor.Write(tt, vals); err != nil {
		tt.Close()
		t.Fatal(err)
	}
	t.Cleanup(func() { tt.Close() })
	return tt
}

// TestQuantizedMatMulIntegerParity membandingkan kernel integer baru dengan
// algoritma float64 lama untuk per_tensor dan per_channel, berbagai K
// (termasuk non-kelipatan 16 dan tail), nilai ekstrem, serta zero point
// nonzero.
func TestQuantizedMatMulIntegerParity(t *testing.T) {
	const M, N = int64(3), int64(5)
	for _, scheme := range []Scheme{SchemePerTensor, SchemePerChannel} {
		for _, K := range []int64{1, 15, 16, 17, 31, 64, 127, 1024} {
			t.Run(scheme.String()+"/K="+itoa(K), func(t *testing.T) {
				aVals := make([]int8, M*K)
				bVals := make([]int8, K*N)
				for i := range aVals {
					aVals[i] = int8((i*37)%256 - 128)
				}
				for i := range bVals {
					bVals[i] = int8((i*91)%256 - 128)
				}
				a := int8Tensor(t, M, K, aVals)
				bb := int8Tensor(t, K, N, bVals)

				paramsA, paramsB := QuantParams{}, QuantParams{}
				scalesA := make([]float64, M)
				zpsA := make([]int64, M)
				scalesB := make([]float64, N)
				zpsB := make([]int64, N)
				for i := int64(0); i < M; i++ {
					scalesA[i] = 0.01 + float64(i)*0.02
					zpsA[i] = int64(i) - 7 // termasuk negatif
				}
				for j := int64(0); j < N; j++ {
					scalesB[j] = 0.03 + float64(j)*0.01
					zpsB[j] = 100 - int64(j) // termasuk di luar rentang int8
				}
				if scheme == SchemePerTensor {
					paramsA = perTensorParams(scalesA[0])
					paramsA.ZeroPoints[0] = zpsA[0]
					paramsB = perTensorParams(scalesB[0])
					paramsB.ZeroPoints[0] = zpsB[0]
					for i := range zpsA {
						zpsA[i] = paramsA.ZeroPoints[0]
						scalesA[i] = paramsA.Scales[0]
					}
					for j := range zpsB {
						zpsB[j] = paramsB.ZeroPoints[0]
						scalesB[j] = paramsB.Scales[0]
					}
				} else {
					paramsA = QuantParams{Scheme: SchemePerChannel, Scales: scalesA, ZeroPoints: zpsA}
					paramsB = QuantParams{Scheme: SchemePerChannel, Scales: scalesB, ZeroPoints: zpsB}
				}

				out, err := QuantizedMatMul(a, bb, paramsA, paramsB)
				if err != nil {
					t.Fatalf("QuantizedMatMul: %v", err)
				}
				defer out.Close()
				got, err := tensor.Read[float32](out)
				if err != nil {
					t.Fatal(err)
				}
				want := quantizedMatMulFloatReference(aVals, bVals, M, K, N, scalesA, zpsA, scalesB, zpsB)
				for i := range want {
					// Kedua jalur exact integer di dalam 2^53; toleransi kecil
					// hanya untuk pembulatan float64 pada skala ekstrem.
					diff := math.Abs(float64(got[i]) - float64(want[i]))
					limit := 1e-6 * math.Max(1, math.Abs(float64(want[i])))
					if diff > limit {
						t.Fatalf("idx=%d got=%g want=%g diff=%g", i, got[i], want[i], diff)
					}
				}
			})
		}
	}
}

// itoa menghindari import strconv hanya untuk nama subtes.
func itoa(v int64) string {
	if v == 0 {
		return "0"
	}
	var digits [20]byte
	pos := len(digits)
	neg := v < 0
	if neg {
		v = -v
	}
	for v > 0 {
		pos--
		digits[pos] = byte('0' + v%10)
		v /= 10
	}
	if neg {
		pos--
		digits[pos] = '-'
	}
	return string(digits[pos:])
}
