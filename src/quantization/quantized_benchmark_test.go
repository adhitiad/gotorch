package quantization

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Benchmark decode T41.5 pada bentuk representatif checkpoint terpin
// Qwen2.5-0.5B (hidden 896, intermediate 4864). Tensor sintetik deterministik
// dibangun di luar timer; yang diukur adalah dekuantisasi Pure Go.

func benchGPTQ896(b *testing.B) (qweight, qzeros, scales *tensor.Tensor) {
	b.Helper()
	word8 := benchWord8888()
	qweight = benchTensor2D(b, word8, 112, 896)
	word7 := benchWord7777()
	qzeros = benchTensor2D(b, word7, 7, 112)
	scales = benchF16Tensor(b, 0x3800, 7, 896)
	return qweight, qzeros, scales
}

func benchTensor2D(b *testing.B, word int32, rows, cols int64) *tensor.Tensor {
	b.Helper()
	value, err := tensor.From(makeFilledInt32(word, rows*cols), rows, cols)
	if err != nil {
		b.Fatalf("tensor.From: %v", err)
	}
	return value
}

func makeFilledInt32(word int32, n int64) []int32 {
	values := make([]int32, n)
	for i := range values {
		values[i] = word
	}
	return values
}

func benchF16Tensor(b *testing.B, bits tensor.Float16Bits, rows, cols int64) *tensor.Tensor {
	b.Helper()
	values := make([]tensor.Float16Bits, rows*cols)
	for i := range values {
		values[i] = bits
	}
	value, err := tensor.From(values, rows, cols)
	if err != nil {
		b.Fatalf("tensor.From f16: %v", err)
	}
	return value
}

func benchWord8888() int32    { var w uint32 = 0x88888888; return int32(w) }
func benchWord7777() int32    { var w uint32 = 0x77777777; return int32(w) }
func benchWordPattern() int32 { var w uint32 = 0x74185296; return int32(w) }

func BenchmarkDequantizeGPTQ896(b *testing.B) {
	qweight, qzeros, scales := benchGPTQ896(b)
	defer qweight.Close()
	defer qzeros.Close()
	defer scales.Close()
	cfg := GPTQConfig{Bits: 4, GroupSize: 128, QzerosPackedAlongOutput: true}
	b.SetBytes(896 * 896 * 4)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := DequantizeGPTQWeight(qweight, qzeros, scales, nil, cfg)
		if err != nil {
			b.Fatalf("DequantizeGPTQWeight: %v", err)
		}
		out.Close()
		samplePeak()
	}
	reportPeak()
	b.ReportMetric(896*896/2, "packed-bits")
}

func BenchmarkDequantizeGPTQGate4864(b *testing.B) {
	word8 := benchWord8888()
	qweight := benchTensor2D(b, word8, 112, 4864)
	defer qweight.Close()
	qzeros := benchTensor2D(b, benchWord7777(), 7, 608)
	defer qzeros.Close()
	scales := benchF16Tensor(b, 0x3800, 7, 4864)
	defer scales.Close()
	cfg := GPTQConfig{Bits: 4, GroupSize: 128, QzerosPackedAlongOutput: true}
	b.SetBytes(4864 * 896 * 4)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := DequantizeGPTQWeight(qweight, qzeros, scales, nil, cfg)
		if err != nil {
			b.Fatalf("DequantizeGPTQWeight gate: %v", err)
		}
		out.Close()
		samplePeak()
	}
	reportPeak()
}

func BenchmarkDequantizeAWQ896(b *testing.B) {
	word8 := benchWord8888()
	qweight := benchTensor2D(b, word8, 896, 112)
	defer qweight.Close()
	qzeros := benchTensor2D(b, word8, 7, 112)
	defer qzeros.Close()
	scales := benchF16Tensor(b, 0x3800, 7, 896)
	defer scales.Close()
	cfg := AWQConfig{Bits: 4, GroupSize: 128, Packing: "gemm"}
	b.SetBytes(896 * 896 * 4)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := DequantizeAWQWeight(qweight, qzeros, scales, cfg)
		if err != nil {
			b.Fatalf("DequantizeAWQWeight: %v", err)
		}
		out.Close()
		samplePeak()
	}
	reportPeak()
}

func BenchmarkDequantizeEXL2896(b *testing.B) {
	// 7 grup × 128 baris @5bit = 140 packed rows, out 896.
	qweight := benchTensor2D(b, benchWordPattern(), 140, 896)
	defer qweight.Close()
	qscale := benchTensor2D(b, 0, 7, 112)
	defer qscale.Close()
	maxValues := make([]tensor.Float16Bits, 7)
	for i := range maxValues {
		maxValues[i] = 0x4000
	}
	qscaleMax, err := tensor.From(maxValues, 7)
	if err != nil {
		b.Fatalf("tensor.From q_scale_max: %v", err)
	}
	defer qscaleMax.Close()
	groupValues := make([]int16, 0, 14)
	for g := int64(0); g < 7; g++ {
		groupValues = append(groupValues, 5, int16(g*20))
	}
	qgroups, err := tensor.From(groupValues, 14)
	if err != nil {
		b.Fatalf("tensor.From q_groups: %v", err)
	}
	defer qgroups.Close()
	invValues := make([]int32, 896)
	for i := range invValues {
		invValues[i] = int32(i)
	}
	qinvperm, err := tensor.From(invValues, 896)
	if err != nil {
		b.Fatalf("tensor.From q_invperm: %v", err)
	}
	defer qinvperm.Close()
	cfg := EXL2Config{GroupSizes: []int64{128, 128, 128, 128, 128, 128, 128}, OutFeatures: 896}
	b.SetBytes(896 * 896 * 4)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := DequantizeEXL2Weight(qweight, qscale, qscaleMax, qgroups, qinvperm, cfg)
		if err != nil {
			b.Fatalf("DequantizeEXL2Weight: %v", err)
		}
		out.Close()
		samplePeak()
	}
	reportPeak()
}
