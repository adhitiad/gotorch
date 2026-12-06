package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

const (
	fusedTestIn  = 5
	fusedTestOut = 3
	fusedTestB   = 2
)

func fusedTestWeight(t *testing.T) []float32 {
	t.Helper()
	values := make([]float32, fusedTestOut*fusedTestIn)
	for i := range values {
		values[i] = float32((i*37)%11) - 5.0
		values[i] *= 0.37
	}
	return values
}

func fusedTestX() []float32 {
	x := make([]float32, fusedTestB*fusedTestIn)
	for i := range x {
		x[i] = float32(i)*0.5 - 2.0
	}
	return x
}

func fusedTestDY() []float32 {
	dy := make([]float32, fusedTestB*fusedTestOut)
	for i := range dy {
		dy[i] = float32(i)*0.25 - 1.0
	}
	return dy
}

func naiveMatMulF32(x []float32, batch, inDim, outDim int64, w []float32) []float32 {
	out := make([]float32, batch*outDim)
	for b := int64(0); b < batch; b++ {
		for i := int64(0); i < outDim; i++ {
			var acc float64
			for j := int64(0); j < inDim; j++ {
				acc += float64(w[i*inDim+j]) * float64(x[b*inDim+j])
			}
			out[b*outDim+i] = float32(acc)
		}
	}
	return out
}

func naiveTransposeF32(dy []float32, batch, inDim, outDim int64, w []float32) []float32 {
	dx := make([]float32, batch*inDim)
	for b := int64(0); b < batch; b++ {
		for j := int64(0); j < inDim; j++ {
			var acc float64
			for i := int64(0); i < outDim; i++ {
				acc += float64(dy[b*outDim+i]) * float64(w[i*inDim+j])
			}
			dx[b*inDim+j] = float32(acc)
		}
	}
	return dx
}

func assertFusedClose(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: lengths %d vs %d", label, len(got), len(want))
	}
	for i := range want {
		if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-4 {
			t.Fatalf("%s[%d]: got %v want %v", label, i, got[i], want[i])
		}
	}
}

func readDenseF32(t *testing.T, tt *tensor.Tensor) []float32 {
	t.Helper()
	defer tt.Close()
	values, err := tensor.Read[float32](tt)
	if err != nil {
		t.Fatal(err)
	}
	return values
}

func codesAsBytes(t *testing.T, tt *tensor.Tensor) []byte {
	t.Helper()
	defer tt.Close()
	meta, err := tt.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	switch meta.DType() {
	case dtype.Uint8:
		u, err := tensor.Read[uint8](tt)
		if err != nil {
			t.Fatal(err)
		}
		return u
	case dtype.Int8:
		v, err := tensor.Read[int8](tt)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]byte, len(v))
		for i, x := range v {
			out[i] = byte(x)
		}
		return out
	default:
		t.Fatalf("unexpected codes dtype %s", meta.DType())
		return nil
	}
}

func perRowParams(values []float32, outDim, inDim int64, qmax float64) (scales []float64, zps []int64) {
	scales = make([]float64, outDim)
	zps = make([]int64, outDim)
	for row := int64(0); row < outDim; row++ {
		maxAbs := 0.0
		for col := int64(0); col < inDim; col++ {
			if v := math.Abs(float64(values[row*inDim+col])); v > maxAbs {
				maxAbs = v
			}
		}
		if maxAbs == 0 {
			scales[row] = 1
		} else {
			scales[row] = maxAbs / qmax
		}
	}
	return scales, zps
}

func TestFusedInt8MatchesDequantized(t *testing.T) {
	weight := fusedTestWeight(t)
	weightTensor, err := tensor.From(weight, fusedTestOut, fusedTestIn)
	if err != nil {
		t.Fatal(err)
	}
	defer weightTensor.Close()
	scales, zps := perRowParams(weight, fusedTestOut, fusedTestIn, 127)
	params := QuantParams{Scheme: SchemePerChannel, Axis: 0, Scales: scales, ZeroPoints: zps, Signedness: SignednessSigned, Rounding: RoundingNearest}
	codesTensor, err := QuantizeInt8(weightTensor, params)
	if err != nil {
		t.Fatal(err)
	}
	codesForDense, err := codesTensor.Copy()
	if err != nil {
		t.Fatal(err)
	}
	defer codesForDense.Close()
	codes := codesAsBytes(t, codesTensor)
	denseTensor, err := DequantizeInt8(codesForDense, params)
	if err != nil {
		t.Fatal(err)
	}
	dense := readDenseF32(t, denseTensor)

	x := fusedTestX()
	got := make([]float32, fusedTestB*fusedTestOut)
	if err := FusedMatMulInt8PerRow(x, fusedTestB, fusedTestIn, fusedTestOut, codes, scales, zps, got); err != nil {
		t.Fatal(err)
	}
	assertFusedClose(t, "int8 forward", got, naiveMatMulF32(x, fusedTestB, fusedTestIn, fusedTestOut, dense))

	dy := fusedTestDY()
	dx := make([]float32, fusedTestB*fusedTestIn)
	if err := FusedMatMulInt8PerRowTranspose(dy, fusedTestB, fusedTestIn, fusedTestOut, codes, scales, zps, dx); err != nil {
		t.Fatal(err)
	}
	assertFusedClose(t, "int8 transpose", dx, naiveTransposeF32(dy, fusedTestB, fusedTestIn, fusedTestOut, dense))

	// Instansiasi float64 juga valid.
	x64 := make([]float64, len(x))
	for i, v := range x {
		x64[i] = float64(v)
	}
	out64 := make([]float64, fusedTestB*fusedTestOut)
	if err := FusedMatMulInt8PerRow(x64, fusedTestB, fusedTestIn, fusedTestOut, codes, scales, zps, out64); err != nil {
		t.Fatal(err)
	}
	for i := range out64 {
		if diff := math.Abs(out64[i] - float64(got[i])); diff > 1e-5 {
			t.Fatalf("f64 int8 fused mismatch at %d: %v vs %v", i, out64[i], got[i])
		}
	}
}

func TestFusedInt4MatchesDequantized(t *testing.T) {
	weight := fusedTestWeight(t)
	weightTensor, err := tensor.From(weight, fusedTestOut, fusedTestIn)
	if err != nil {
		t.Fatal(err)
	}
	defer weightTensor.Close()
	scales, zps := perRowParams(weight, fusedTestOut, fusedTestIn, 7)
	params := QuantParams{Scheme: SchemePerChannel, Axis: 0, Scales: scales, ZeroPoints: zps, Signedness: SignednessSigned, Rounding: RoundingNearest}
	codesTensor, err := QuantizeInt4(weightTensor, params)
	if err != nil {
		t.Fatal(err)
	}
	codes := codesAsBytes(t, codesTensor)
	// Dense manual mengikuti semantik unpack transformer: ((nibble-8) - zp) * scale.
	dense := make([]float32, fusedTestOut*fusedTestIn)
	for idx := range dense {
		row := int64(idx) / fusedTestIn
		q := int64CodeValueForTest(codes, int64(idx))
		dense[idx] = float32((float64(q) - float64(zps[row])) * scales[row])
	}
	x := fusedTestX()
	got := make([]float32, fusedTestB*fusedTestOut)
	if err := FusedMatMulInt4PerRow(x, fusedTestB, fusedTestIn, fusedTestOut, codes, scales, zps, got); err != nil {
		t.Fatal(err)
	}
	assertFusedClose(t, "int4 forward", got, naiveMatMulF32(x, fusedTestB, fusedTestIn, fusedTestOut, dense))
	dy := fusedTestDY()
	dx := make([]float32, fusedTestB*fusedTestIn)
	if err := FusedMatMulInt4PerRowTranspose(dy, fusedTestB, fusedTestIn, fusedTestOut, codes, scales, zps, dx); err != nil {
		t.Fatal(err)
	}
	assertFusedClose(t, "int4 transpose", dx, naiveTransposeF32(dy, fusedTestB, fusedTestIn, fusedTestOut, dense))
}

func int64CodeValueForTest(packed []byte, idx int64) int64 {
	b := packed[idx/2]
	if idx%2 == 0 {
		return int64(b>>4) - 8
	}
	return int64(b&0x0F) - 8
}

func TestFusedBlockedMatchesDequantized(t *testing.T) {
	weight := fusedTestWeight(t)
	weightTensor, err := tensor.From(weight, fusedTestOut, fusedTestIn)
	if err != nil {
		t.Fatal(err)
	}
	defer weightTensor.Close()
	const blockSize = int64(4)
	x := fusedTestX()
	dy := fusedTestDY()
	wantLen := fusedTestB * fusedTestOut
	wantDxLen := fusedTestB * fusedTestIn

	nf4, err := QuantizeNF4Blocked(weightTensor, blockSize)
	if err != nil {
		t.Fatal(err)
	}
	denseTensor, err := DequantizeNF4Blocked(nf4)
	if err != nil {
		t.Fatal(err)
	}
	dense := readDenseF32(t, denseTensor)
	got := make([]float32, wantLen)
	if err := FusedMatMulNF4Blocked(x, fusedTestB, fusedTestIn, fusedTestOut, nf4.Packed, nf4.Absmaxes, blockSize, got); err != nil {
		t.Fatal(err)
	}
	assertFusedClose(t, "nf4 forward", got, naiveMatMulF32(x, fusedTestB, fusedTestIn, fusedTestOut, dense))
	dx := make([]float32, wantDxLen)
	if err := FusedMatMulNF4BlockedTranspose(dy, fusedTestB, fusedTestIn, fusedTestOut, nf4.Packed, nf4.Absmaxes, blockSize, dx); err != nil {
		t.Fatal(err)
	}
	assertFusedClose(t, "nf4 transpose", dx, naiveTransposeF32(dy, fusedTestB, fusedTestIn, fusedTestOut, dense))

	fp4, err := QuantizeFP4Blocked(weightTensor, blockSize)
	if err != nil {
		t.Fatal(err)
	}
	denseTensor2, err := DequantizeFP4Blocked(fp4)
	if err != nil {
		t.Fatal(err)
	}
	dense2 := readDenseF32(t, denseTensor2)
	got2 := make([]float32, wantLen)
	if err := FusedMatMulFP4Blocked(x, fusedTestB, fusedTestIn, fusedTestOut, fp4.Packed, fp4.Absmaxes, blockSize, got2); err != nil {
		t.Fatal(err)
	}
	assertFusedClose(t, "fp4 forward", got2, naiveMatMulF32(x, fusedTestB, fusedTestIn, fusedTestOut, dense2))
	dx2 := make([]float32, wantDxLen)
	if err := FusedMatMulFP4BlockedTranspose(dy, fusedTestB, fusedTestIn, fusedTestOut, fp4.Packed, fp4.Absmaxes, blockSize, dx2); err != nil {
		t.Fatal(err)
	}
	assertFusedClose(t, "fp4 transpose", dx2, naiveTransposeF32(dy, fusedTestB, fusedTestIn, fusedTestOut, dense2))
}

func TestFusedKernelValidation(t *testing.T) {
	x := fusedTestX()
	out := make([]float32, fusedTestB*fusedTestOut)
	if err := FusedMatMulInt8PerRow(x, fusedTestB, fusedTestIn, fusedTestOut, []byte{1, 2}, []float64{1, 1, 1}, []int64{0, 0, 0}, out); err == nil {
		t.Fatal("short codes must be rejected")
	}
	if err := FusedMatMulNF4Blocked(x, fusedTestB, fusedTestIn, fusedTestOut, []byte{1}, []float32{1}, 0, out); err == nil {
		t.Fatal("zero block size must be rejected")
	}
	good := make([]byte, fusedTestIn*fusedTestOut)
	if err := FusedMatMulInt8PerRow(x, fusedTestB, fusedTestIn, fusedTestOut, good, []float64{1, 1}, []int64{0, 0, 0}, out); err == nil {
		t.Fatal("short scales must be rejected")
	}
}
