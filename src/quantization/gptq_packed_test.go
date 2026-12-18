package quantization

import (
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// gptqPackedFixture membuat bobot GPTQ sintetik untuk variasi varian yang
// dideklarasikan. in = 2*packFactor sehingga qweight selalu [2, out].
func gptqPackedFixture(t *testing.T, bits, groupSize int, descAct, zeroAlongOut, symmetric bool) (qweight, qzeros, scales, gidx *tensor.Tensor, cfg GPTQConfig, in, out int64) {
	t.Helper()
	packFactor := int64(32 / bits)
	in, out = packFactor*2, int64(16)
	groups := in / int64(groupSize)
	if groupSize == -1 {
		groups = 1
	}
	qVals := make([]int32, 2*out)
	for i := range qVals {
		qVals[i] = int32(i*7 + 3)
	}
	qweight = gptqTestTensor(t, qVals, 2, out)
	if !symmetric {
		if zeroAlongOut {
			zVals := make([]int32, groups*(out/packFactor))
			for i := range zVals {
				zVals[i] = int32(i*5 + 1)
			}
			qzeros = gptqTestTensor(t, zVals, groups, out/packFactor)
		} else {
			rows := (groups + packFactor - 1) / packFactor
			zVals := make([]int32, rows*out)
			for i := range zVals {
				zVals[i] = int32(i*5 + 1)
			}
			qzeros = gptqTestTensor(t, zVals, rows, out)
		}
	}
	scaleVals := make([]float32, groups*out)
	for i := range scaleVals {
		scaleVals[i] = float32(i%7+1) * 0.125
	}
	scales = gptqTestTensor(t, scaleVals, groups, out)
	if descAct {
		gVals := make([]int32, in)
		for i := range gVals {
			gVals[i] = int32((i * 3) % int(groups))
		}
		gidx = gptqTestTensor(t, gVals, in)
	}
	cfg = GPTQConfig{Bits: bits, GroupSize: groupSize, DescAct: descAct, QzerosPackedAlongOutput: zeroAlongOut}
	return qweight, qzeros, scales, gidx, cfg, in, out
}

// denseMatVecReference menghitung y = W x dari bobot dense [out,in] dengan
// akumulasi float64 (semantik matmul reference).
func denseMatVecReference(t *testing.T, w *tensor.Tensor, x []float32) []float32 {
	t.Helper()
	meta, err := w.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	dims := meta.Shape().Dims()
	wv, err := tensor.Read[float32](w)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, dims[0])
	for col := int64(0); col < dims[0]; col++ {
		var acc float64
		for row := int64(0); row < dims[1]; row++ {
			acc += float64(wv[col*dims[1]+row]) * float64(x[row])
		}
		out[col] = float32(acc)
	}
	return out
}

// TestGPTQPackedMatVecMatchesDequantized membandingkan GEMV packed dengan
// dequantize-lalu-matvec untuk semua varian yang dideklarasikan.
func TestGPTQPackedMatVecMatchesDequantized(t *testing.T) {
	variants := 0
	for _, bits := range []int{2, 4, 8} {
		for _, group := range []int{4, -1} {
			for _, desc := range []bool{false, true} {
				for _, zeroAlongOut := range []bool{false, true} {
					for _, symmetric := range []bool{false, true} {
						if symmetric && zeroAlongOut {
							continue
						}
						name := fmt.Sprintf("bits=%d/group=%d/desc=%v/zout=%v/sym=%v", bits, group, desc, zeroAlongOut, symmetric)
						t.Run(name, func(t *testing.T) {
							qweight, qzeros, scales, gidx, cfg, in, out := gptqPackedFixture(t, bits, group, desc, zeroAlongOut, symmetric)
							defer qweight.Close()
							if qzeros != nil {
								defer qzeros.Close()
							}
							if scales != nil {
								defer scales.Close()
							}
							if gidx != nil {
								defer gidx.Close()
							}
							dense, err := DequantizeGPTQWeight(qweight, qzeros, scales, gidx, cfg)
							if err != nil {
								t.Fatalf("DequantizeGPTQWeight: %v", err)
							}
							defer dense.Close()
							packed, err := PackGPTQWeight(qweight, qzeros, scales, gidx, cfg)
							if err != nil {
								t.Fatalf("PackGPTQWeight: %v", err)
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
			}
		}
	}
	if variants == 0 {
		t.Fatal("no variants exercised")
	}
}

// TestGPTQPackedRejectsOutsideSubset memastikan jalur packed menolak varian di
// luar subset dengan error yang sama seperti dequantizer.
func TestGPTQPackedRejectsOutsideSubset(t *testing.T) {
	qweight, qzeros, scales, _, cfg, _, _ := gptqPackedFixture(t, 4, 4, false, false, false)
	defer qweight.Close()
	defer qzeros.Close()
	defer scales.Close()

	badBits := cfg
	badBits.Bits = 3
	if _, err := PackGPTQWeight(qweight, qzeros, scales, nil, badBits); err == nil {
		t.Fatal("bits=3 should be rejected")
	}
	badGroup := cfg
	badGroup.GroupSize = 3 // tidak membagi in
	if _, err := PackGPTQWeight(qweight, qzeros, scales, nil, badGroup); err == nil {
		t.Fatal("group size not dividing input should be rejected")
	}
	sparse := cfg
	sparse.Sparse = true
	if _, err := PackGPTQWeight(qweight, qzeros, scales, nil, sparse); err == nil {
		t.Fatal("sparse variant should be rejected")
	}
}

// TestGPTQPackedRejectsMalformedVariants memastikan jalur packed menolak
// kombinasi metadata yang salah (bukan menebak): g_idx tanpa desc_act,
// desc_act tanpa g_idx, bentuk qzeros/skala salah, dan rank qweight salah.
// Penolakan ditentukan dari tensor dan config eksplisit; tidak ada nama file
// atau ekstensi yang dibaca API ini.
func TestGPTQPackedRejectsMalformedVariants(t *testing.T) {
	qweight, qzeros, scales, gidx, cfg, _, _ := gptqPackedFixture(t, 4, 4, true, false, false)
	defer qweight.Close()
	defer qzeros.Close()
	defer scales.Close()
	defer gidx.Close()

	if _, err := PackGPTQWeight(qweight, qzeros, scales, nil, cfg); err == nil {
		t.Fatal("desc_act=true without g_idx should be rejected")
	}
	noDesc := cfg
	noDesc.DescAct = false
	if _, err := PackGPTQWeight(qweight, qzeros, scales, gidx, noDesc); err == nil {
		t.Fatal("g_idx present with desc_act=false should be rejected")
	}
	badZeros := gptqTestTensor(t, []int32{0, 1}, 1, 2)
	defer badZeros.Close()
	if _, err := PackGPTQWeight(qweight, badZeros, scales, gidx, cfg); err == nil {
		t.Fatal("wrong qzeros shape should be rejected")
	}
	badScales := gptqTestTensor(t, []float32{1, 2}, 1, 2)
	defer badScales.Close()
	if _, err := PackGPTQWeight(qweight, qzeros, badScales, gidx, cfg); err == nil {
		t.Fatal("wrong scales shape should be rejected")
	}
	badRank := gptqTestTensor(t, []int32{1, 2, 3, 4}, 4)
	defer badRank.Close()
	if _, err := PackGPTQWeight(badRank, qzeros, scales, gidx, cfg); err == nil {
		t.Fatal("rank-1 qweight should be rejected")
	}
}

// BenchmarkGPTQPackedMatVec membandingkan GEMV packed dengan GEMV dense
// (setelah dequantize) pada bentuk yang sama, plus metrik memori.
func BenchmarkGPTQPackedMatVec(b *testing.B) {
	const in, out, bits, groupSize = int64(1024), int64(1024), 4, 128
	packFactor := int64(32 / bits)
	groups := in / groupSize
	qVals := make([]int32, (in/packFactor)*out)
	for i := range qVals {
		qVals[i] = int32(i*13 + 7)
	}
	qw, err := tensor.From(qVals, in/packFactor, out)
	if err != nil {
		b.Fatal(err)
	}
	defer qw.Close()
	scaleVals := make([]float32, groups*out)
	for i := range scaleVals {
		scaleVals[i] = float32(i%9+1) * 0.01
	}
	sc, err := tensor.From(scaleVals, groups, out)
	if err != nil {
		b.Fatal(err)
	}
	defer sc.Close()
	cfg := GPTQConfig{Bits: bits, GroupSize: groupSize}
	packed, err := PackGPTQWeight(qw, nil, sc, nil, cfg)
	if err != nil {
		b.Fatal(err)
	}
	dense, err := DequantizeGPTQWeight(qw, nil, sc, nil, cfg)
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

	b.Run("load-pack", func(b *testing.B) {
		// Waktu load/pack terpisah dari decode (tensor dibaca ulang per iterasi).
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := PackGPTQWeight(qw, nil, sc, nil, cfg); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("packed-gemv", func(b *testing.B) {
		b.ReportAllocs()
		// Bytes dibaca per panggilan = ukuran data packed yang disentuh.
		b.SetBytes(packed.PackedBytes())
		for i := 0; i < b.N; i++ {
			if err := packed.MatVec(x, y); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.N)/b.Elapsed().Seconds(), "matvec/s")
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
