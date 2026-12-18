package quantization

import (
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// TestAWQPackedMatVecMatchesDequantized membandingkan GEMV packed AWQ dengan
// dequantize-lalu-matvec untuk bits 2/4/8, beberapa group size, dan lane
// interleave 4-bit.
func TestAWQPackedMatVecMatchesDequantized(t *testing.T) {
	variants := 0
	for _, bits := range []int{2, 4, 8} {
		packFactor := int64(32 / bits)
		in, out := int64(8), packFactor*2
		for _, group := range []int{4, -1} {
			t.Run(fmt.Sprintf("bits=%d/group=%d", bits, group), func(t *testing.T) {
				qVals := make([]int32, in*(out/packFactor))
				for i := range qVals {
					qVals[i] = int32(i*13 + 5)
				}
				qweight := gptqTestTensor(t, qVals, in, out/packFactor)
				defer qweight.Close()
				groups := in / int64(group)
				if group == -1 {
					groups = 1
				}
				zVals := make([]int32, groups*(out/packFactor))
				for i := range zVals {
					zVals[i] = int32(i*7 + 1)
				}
				qzeros := gptqTestTensor(t, zVals, groups, out/packFactor)
				defer qzeros.Close()
				scaleVals := make([]float32, groups*out)
				for i := range scaleVals {
					scaleVals[i] = float32(i%5+1) * 0.0625
				}
				scales := gptqTestTensor(t, scaleVals, groups, out)
				defer scales.Close()
				cfg := AWQConfig{Bits: bits, GroupSize: group}

				dense, err := DequantizeAWQWeight(qweight, qzeros, scales, cfg)
				if err != nil {
					t.Fatalf("DequantizeAWQWeight: %v", err)
				}
				defer dense.Close()
				packed, err := PackAWQWeight(qweight, qzeros, scales, cfg)
				if err != nil {
					t.Fatalf("PackAWQWeight: %v", err)
				}
				if packed.InFeatures() != in || packed.OutFeatures() != out {
					t.Fatalf("packed dims = %d/%d, want %d/%d", packed.InFeatures(), packed.OutFeatures(), in, out)
				}
				x := make([]float32, in)
				for i := range x {
					x[i] = float32(i%5) - 2
				}
				got := make([]float32, out)
				if err := packed.MatVec(x, got); err != nil {
					t.Fatalf("MatVec: %v", err)
				}
				want := denseMatVecReference(t, dense, x)
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("idx=%d packed=%v dequantized=%v", i, got[i], want[i])
					}
				}
				if packed.PackedBytes() >= packed.DenseBytes() {
					t.Fatalf("packed bytes %d not smaller than dense %d", packed.PackedBytes(), packed.DenseBytes())
				}
				variants++
			})
		}
	}
	if variants == 0 {
		t.Fatal("no variants exercised")
	}
}

// TestAWQPackedRejectsOutsideSubset memastikan packing GEMV/marlin dan bits
// tak didukung ditolak lewat jalur packed dengan error yang sama.
func TestAWQPackedRejectsOutsideSubset(t *testing.T) {
	qweight := gptqTestTensor(t, make([]int32, 8*2), 8, 2)
	defer qweight.Close()
	qzeros := gptqTestTensor(t, make([]int32, 2*2), 2, 2)
	defer qzeros.Close()
	scales := gptqTestTensor(t, make([]float32, 2*16), 2, 16)
	defer scales.Close()
	for _, packing := range []string{"gemv", "gemv-fast", "marlin"} {
		if _, err := PackAWQWeight(qweight, qzeros, scales, AWQConfig{Bits: 4, GroupSize: 4, Packing: packing}); err == nil {
			t.Fatalf("packing %q should be rejected", packing)
		}
	}
	if _, err := PackAWQWeight(qweight, qzeros, scales, AWQConfig{Bits: 3, GroupSize: 4}); err == nil {
		t.Fatal("bits=3 should be rejected")
	}
	if _, err := PackAWQWeight(qweight, qzeros, scales, AWQConfig{Bits: 4, GroupSize: 3}); err == nil {
		t.Fatal("group size not dividing input should be rejected")
	}
	badZeros := gptqTestTensor(t, make([]int32, 1), 1, 1)
	defer badZeros.Close()
	if _, err := PackAWQWeight(qweight, badZeros, scales, AWQConfig{Bits: 4, GroupSize: 4}); err == nil {
		t.Fatal("wrong qzeros shape should be rejected")
	}
	badScales := gptqTestTensor(t, make([]float32, 4), 2, 2)
	defer badScales.Close()
	if _, err := PackAWQWeight(qweight, qzeros, badScales, AWQConfig{Bits: 4, GroupSize: 4}); err == nil {
		t.Fatal("wrong scales shape should be rejected")
	}
}

// BenchmarkAWQPackedMatVec membandingkan GEMV packed AWQ dengan GEMV dense
// (setelah dequantize), plus metrik memori.
func BenchmarkAWQPackedMatVec(b *testing.B) {
	const in, out, bits, groupSize = int64(1024), int64(1024), 4, 128
	packFactor := int64(32 / bits)
	groups := in / groupSize
	qVals := make([]int32, in*(out/packFactor))
	for i := range qVals {
		qVals[i] = int32(i*13 + 7)
	}
	qw, err := tensor.From(qVals, in, out/packFactor)
	if err != nil {
		b.Fatal(err)
	}
	defer qw.Close()
	zVals := make([]int32, groups*(out/packFactor))
	for i := range zVals {
		zVals[i] = int32(i%15 + 1)
	}
	zz, err := tensor.From(zVals, groups, out/packFactor)
	if err != nil {
		b.Fatal(err)
	}
	defer zz.Close()
	scaleVals := make([]float32, groups*out)
	for i := range scaleVals {
		scaleVals[i] = float32(i%9+1) * 0.01
	}
	sc, err := tensor.From(scaleVals, groups, out)
	if err != nil {
		b.Fatal(err)
	}
	defer sc.Close()
	cfg := AWQConfig{Bits: bits, GroupSize: groupSize}
	packed, err := PackAWQWeight(qw, zz, sc, cfg)
	if err != nil {
		b.Fatal(err)
	}
	dense, err := DequantizeAWQWeight(qw, zz, sc, cfg)
	if err != nil {
		b.Fatal(err)
	}
	defer dense.Close()
	denseVals, err := tensor.Read[float32](dense)
	if err != nil {
		b.Fatal(err)
	}
	x := make([]float32, in)
	for i := range x {
		x[i] = float32(i%7) - 3
	}
	y := make([]float32, out)

	b.Run("packed-gemv", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if err := packed.MatVec(x, y); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("dense-f32-gemv", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			for col := int64(0); col < out; col++ {
				var acc float64
				for row := int64(0); row < in; row++ {
					acc += float64(denseVals[col*in+row]) * float64(x[row])
				}
				y[col] = float32(acc)
			}
		}
	})
	b.ReportMetric(float64(packed.PackedBytes()), "packed-bytes")
	b.ReportMetric(float64(packed.DenseBytes()), "dense-bytes")
}
