package quantization

import (
	"fmt"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// exl2PackedFixture membangun checkpoint EXL2 sintetik yang valid untuk
// in/out tertentu (groupSize membagi in).
func exl2PackedFixture(t *testing.T, in, out, groupSize int64, bits uint16) (qweight, qscale, qscaleMax, qgroups, qinvperm *tensor.Tensor, cfg EXL2Config) {
	t.Helper()
	groups := in / groupSize
	paddedOut := (out + 31) / 32 * 32
	var packed []int32
	logicalScales := make([][]int32, groups)
	for g := int64(0); g < groups; g++ {
		rows := make([][]uint16, groupSize)
		for r := range rows {
			rows[r] = make([]uint16, paddedOut)
			for c := range rows[r] {
				rows[r][c] = uint16((int(g) + r + c) % (1 << bits))
			}
		}
		packed = append(packed, packEXL2Segment(rows, uint(bits))...)
		logicalScales[g] = make([]int32, paddedOut)
		for c := range logicalScales[g] {
			logicalScales[g][c] = int32(1 + (int(g)+c)%16)
		}
	}
	packedRows := int64(len(packed)) / paddedOut
	qweight = exl2TestTensor(t, packed, packedRows, paddedOut)
	qscale = exl2TestTensor(t, exl2QScalePacked(logicalScales), groups, paddedOut/8)
	maxVals := make([]tensor.Float16Bits, groups)
	for g := range maxVals {
		maxVals[g] = tensor.Float16Bits(Float32ToFloat16(0.5 + float32(g)*0.1))
	}
	qscaleMax = exl2TestTensor(t, maxVals, groups)
	packedRowsPerGroup := (groupSize*int64(bits) + 31) / 32
	qg := make([]int16, 2*groups)
	for g := int64(0); g < groups; g++ {
		qg[2*g] = int16(bits)
		qg[2*g+1] = int16(int64(g) * packedRowsPerGroup)
	}
	qgroups = exl2TestTensor(t, qg, 2*groups)
	inv := make([]int32, in)
	for i := range inv {
		inv[i] = int32(i)
	}
	for i := int64(0); i+2 < in; i += 3 {
		inv[i], inv[i+1], inv[i+2] = int32(i+1), int32(i+2), int32(i)
	}
	qinvperm = exl2TestTensor(t, inv, in)
	cfg = EXL2Config{GroupSizes: make([]int64, groups), OutFeatures: out}
	for g := range cfg.GroupSizes {
		cfg.GroupSizes[g] = groupSize
	}
	return
}

// TestEXL2PackedMatVecMatchesDequantized membandingkan GEMV packed EXL2 dengan
// dequantize-lalu-matvec dalam toleransi terdokumentasi (urutan penjumlahan
// packed mengikuti grup/baris terpermutasi, bukan urutan baris asli).
func TestEXL2PackedMatVecMatchesDequantized(t *testing.T) {
	for _, bits := range []uint16{3, 4, 6} {
		t.Run(fmt.Sprintf("bits=%d", bits), func(t *testing.T) {
			qw, qs, qm, qg, qi, cfg := exl2PackedFixture(t, 64, 32, 16, bits)
			defer qw.Close()
			defer qs.Close()
			defer qm.Close()
			defer qg.Close()
			defer qi.Close()
			dense, err := DequantizeEXL2Weight(qw, qs, qm, qg, qi, cfg)
			if err != nil {
				t.Fatalf("DequantizeEXL2Weight: %v", err)
			}
			defer dense.Close()
			packed, err := PackEXL2Weight(qw, qs, qm, qg, qi, cfg)
			if err != nil {
				t.Fatalf("PackEXL2Weight: %v", err)
			}
			if packed.InFeatures() != 64 || packed.OutFeatures() != 32 {
				t.Fatalf("packed dims = %d/%d, want 64/32", packed.InFeatures(), packed.OutFeatures())
			}
			x := make([]float32, 64)
			for i := range x {
				x[i] = float32(i%7) - 3
			}
			got := make([]float32, 32)
			if err := packed.MatVec(x, got); err != nil {
				t.Fatalf("MatVec: %v", err)
			}
			want := denseMatVecReference(t, dense, x)
			for i := range want {
				diff := math.Abs(float64(got[i]) - float64(want[i]))
				limit := 1e-5 * math.Max(1, math.Abs(float64(want[i])))
				if diff > limit {
					t.Fatalf("idx=%d packed=%v dequantized=%v diff=%g", i, got[i], want[i], diff)
				}
			}
		})
	}
}

// BenchmarkEXL2PackedMatVec membandingkan GEMV packed EXL2 dengan GEMV dense.
func BenchmarkEXL2PackedMatVec(b *testing.B) {
	const in, out, groupSize, bits = int64(256), int64(64), int64(32), uint16(4)
	groups := in / groupSize
	paddedOut := out // sudah kelipatan 32
	var packed []int32
	logicalScales := make([][]int32, groups)
	for g := int64(0); g < groups; g++ {
		rows := make([][]uint16, groupSize)
		for r := range rows {
			rows[r] = make([]uint16, paddedOut)
			for c := range rows[r] {
				rows[r][c] = uint16((int(g) + r + c) % (1 << bits))
			}
		}
		packed = append(packed, packEXL2Segment(rows, uint(bits))...)
		logicalScales[g] = make([]int32, paddedOut)
		for c := range logicalScales[g] {
			logicalScales[g][c] = int32(1 + (int(g)+c)%16)
		}
	}
	packedRows := int64(len(packed)) / paddedOut
	qw, err := tensor.From(packed, packedRows, paddedOut)
	if err != nil {
		b.Fatal(err)
	}
	defer qw.Close()
	qs, err := tensor.From(exl2QScalePacked(logicalScales), groups, paddedOut/8)
	if err != nil {
		b.Fatal(err)
	}
	defer qs.Close()
	maxVals := make([]tensor.Float16Bits, groups)
	for g := range maxVals {
		maxVals[g] = tensor.Float16Bits(Float32ToFloat16(0.5))
	}
	qm, err := tensor.From(maxVals, groups)
	if err != nil {
		b.Fatal(err)
	}
	defer qm.Close()
	packedRowsPerGroup := (groupSize*int64(bits) + 31) / 32
	qgVals := make([]int16, 2*groups)
	for g := int64(0); g < groups; g++ {
		qgVals[2*g] = int16(bits)
		qgVals[2*g+1] = int16(int64(g) * packedRowsPerGroup)
	}
	qg, err := tensor.From(qgVals, 2*groups)
	if err != nil {
		b.Fatal(err)
	}
	defer qg.Close()
	inv := make([]int32, in)
	for i := range inv {
		inv[i] = int32(i)
	}
	qi, err := tensor.From(inv, in)
	if err != nil {
		b.Fatal(err)
	}
	defer qi.Close()
	cfg := EXL2Config{GroupSizes: make([]int64, groups), OutFeatures: out}
	for g := range cfg.GroupSizes {
		cfg.GroupSizes[g] = groupSize
	}
	packedW, err := PackEXL2Weight(qw, qs, qm, qg, qi, cfg)
	if err != nil {
		b.Fatal(err)
	}
	dense, err := DequantizeEXL2Weight(qw, qs, qm, qg, qi, cfg)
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
			if err := packedW.MatVec(x, y); err != nil {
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
	b.ReportMetric(float64(packedW.PackedBytes()), "packed-bytes")
	b.ReportMetric(float64(packedW.DenseBytes()), "dense-bytes")
}
