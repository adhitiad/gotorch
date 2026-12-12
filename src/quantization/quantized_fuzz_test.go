package quantization

import (
	"hash/fnv"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Fuzz suite terbatas T41.5 untuk decoder GPTQ/AWQ/EXL2: input fuzz
// diturunkan menjadi tensor kecil deterministik (ukuran dibatasi daftar
// kecil, nilai dari PRNG xorshift ter-seed dari data fuzz). Kontrak yang
// diuji: tidak pernah panic; sukses berarti bentuk output benar dan semua
// nilai finite (scales yang dihasilkan fuzz selalu finite positif).

type fuzzRNG struct{ state uint64 }

func newFuzzRNG(data []byte) *fuzzRNG {
	h := fnv.New64a()
	_, _ = h.Write(data)
	seed := h.Sum64()
	if seed == 0 {
		seed = 0x9E3779B97F4A7C15
	}
	return &fuzzRNG{state: seed}
}

func (r *fuzzRNG) next() uint64 {
	r.state ^= r.state << 13
	r.state ^= r.state >> 7
	r.state ^= r.state << 17
	return r.state
}

func (r *fuzzRNG) intn(n int) int {
	if n <= 0 {
		return 0
	}
	return int(r.next() % uint64(n))
}

func (r *fuzzRNG) pickInt64(choices []int64) int64 {
	return choices[r.intn(len(choices))]
}

func fuzzInt32Tensor(t *testing.T, rng *fuzzRNG, dims ...int64) *tensor.Tensor {
	t.Helper()
	n := int64(1)
	for _, d := range dims {
		n *= d
	}
	values := make([]int32, n)
	for i := range values {
		values[i] = int32(rng.next())
	}
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From fuzz int32: %v", err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

func fuzzScalesTensor(t *testing.T, rng *fuzzRNG, dims ...int64) *tensor.Tensor {
	t.Helper()
	n := int64(1)
	for _, d := range dims {
		n *= d
	}
	if rng.intn(2) == 0 {
		values := make([]float32, n)
		for i := range values {
			values[i] = float32(rng.intn(1000)+1) / 1000.0
		}
		value, err := tensor.From(values, dims...)
		if err != nil {
			t.Fatalf("tensor.From fuzz scales f32: %v", err)
		}
		t.Cleanup(func() { _ = value.Close() })
		return value
	}
	// F16 langsung dari bits nilai kecil 1/16..1.
	bits := make([]tensor.Float16Bits, n)
	for i := range bits {
		bits[i] = Float32ToFloat16(float32(rng.intn(16)+1) / 16.0)
	}
	value, err := tensor.From(bits, dims...)
	if err != nil {
		t.Fatalf("tensor.From fuzz scales f16: %v", err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

func fuzzCheckFiniteOutput(t *testing.T, out *tensor.Tensor, wantDims ...int64) {
	t.Helper()
	metadata, err := out.Metadata()
	if err != nil {
		t.Fatalf("output Metadata: %v", err)
	}
	dims := metadata.Shape().Dims()
	if len(dims) != len(wantDims) {
		t.Fatalf("output dims %v, want %v", dims, wantDims)
	}
	for i := range dims {
		if dims[i] != wantDims[i] {
			t.Fatalf("output dims %v, want %v", dims, wantDims)
		}
	}
	values, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("output Read: %v", err)
	}
	for i, v := range values {
		f := float64(v)
		if f != f || f > 1e30 || f < -1e30 {
			t.Fatalf("output value %d not finite/bounded: %v", i, v)
		}
	}
}

// FuzzDequantizeGPTQAWQEXL2 memvalidasi ketiga decoder terhadap tensor
// kecil acak-terbatas, termasuk konfigurasi yang sengaja tidak valid.
func FuzzDequantizeGPTQAWQEXL2(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4})
	f.Add([]byte{0xFF, 0x00, 0x7F, 0x80, 42})
	f.Add([]byte("gptq-awq-exl2-seed"))
	f.Fuzz(func(t *testing.T, data []byte) {
		rng := newFuzzRNG(data)
		fuzzGPTQ(t, rng)
		fuzzAWQ(t, rng)
		fuzzEXL2(t, rng)
	})
}

func fuzzGPTQ(t *testing.T, rng *fuzzRNG) {
	bits := []int{2, 4, 8}[rng.intn(3)]
	pf := int64(32 / bits)
	inFeatures := rng.pickInt64([]int64{8, 16, 32, 64})
	outFeatures := rng.pickInt64([]int64{8, 16, 32})
	groupSize := int(rng.pickInt64([]int64{8, 16, 32}))
	if int64(groupSize) > inFeatures {
		groupSize = int(inFeatures)
	}
	groups := inFeatures / int64(groupSize)
	qweight := fuzzInt32Tensor(t, rng, inFeatures/pf, outFeatures)
	scales := fuzzScalesTensor(t, rng, groups, outFeatures)
	var qzeros *tensor.Tensor
	outputPacked := rng.intn(2) == 0
	if outputPacked {
		if outFeatures%pf == 0 {
			qzeros = fuzzInt32Tensor(t, rng, groups, outFeatures/pf)
		}
	} else if rng.intn(2) == 0 {
		qzeros = fuzzInt32Tensor(t, rng, (groups+pf-1)/pf, outFeatures)
	}
	var gidx *tensor.Tensor
	descAct := rng.intn(2) == 0
	if descAct {
		values := make([]int32, inFeatures)
		for i := range values {
			if rng.intn(8) == 0 {
				values[i] = int32(rng.intn(int(groups) + 2)) // kadang di luar rentang
			} else {
				values[i] = int32(i / int(groupSize))
			}
		}
		gidx = mustFuzzTensor(t, values, inFeatures)
	}
	cfg := GPTQConfig{Bits: bits, GroupSize: groupSize, DescAct: descAct, QzerosPackedAlongOutput: outputPacked}
	out, err := DequantizeGPTQWeight(qweight, qzeros, scales, gidx, cfg)
	if err != nil {
		return
	}
	defer out.Close()
	fuzzCheckFiniteOutput(t, out, outFeatures, inFeatures)
}

func fuzzAWQ(t *testing.T, rng *fuzzRNG) {
	bits := []int{2, 4, 8}[rng.intn(3)]
	pf := int64(32 / bits)
	inFeatures := rng.pickInt64([]int64{8, 16, 32, 64})
	outFeatures := rng.pickInt64([]int64{8, 16, 32})
	if outFeatures%pf != 0 {
		outFeatures = pf * ((outFeatures + pf - 1) / pf)
	}
	groupSize := int(rng.pickInt64([]int64{8, 16, 32}))
	if int64(groupSize) > inFeatures {
		groupSize = int(inFeatures)
	}
	groups := inFeatures / int64(groupSize)
	qweight := fuzzInt32Tensor(t, rng, inFeatures, outFeatures/pf)
	qzeros := fuzzInt32Tensor(t, rng, groups, outFeatures/pf)
	scales := fuzzScalesTensor(t, rng, groups, outFeatures)
	packing := []string{"", "gemm", "GEMM", "gemv", "marlin"}[rng.intn(5)]
	out, err := DequantizeAWQWeight(qweight, qzeros, scales, AWQConfig{Bits: bits, GroupSize: groupSize, Packing: packing})
	if err != nil {
		return
	}
	defer out.Close()
	fuzzCheckFiniteOutput(t, out, outFeatures, inFeatures)
}

func fuzzEXL2(t *testing.T, rng *fuzzRNG) {
	outFeatures := rng.pickInt64([]int64{32, 64})
	numGroups := 1 + rng.intn(3)
	groupSizes := make([]int64, numGroups)
	bitsChoices := []int64{2, 3, 4, 5, 6, 8, 7}
	qgroups := make([]int16, 0, 2*numGroups)
	var inFeatures int64
	var packedRows int64
	for g := 0; g < numGroups; g++ {
		size := rng.pickInt64([]int64{16, 20, 32})
		groupSizes[g] = size
		bits := bitsChoices[rng.intn(len(bitsChoices))]
		if rng.intn(10) == 0 {
			bits = 7 // varian tak didukung harus ditolak, bukan panic
		}
		qgroups = append(qgroups, int16(bits), int16(packedRows))
		packedRows += (size*bits + 31) / 32
		inFeatures += size
	}
	if packedRows == 0 {
		return
	}
	qweight := fuzzInt32Tensor(t, rng, packedRows, outFeatures)
	qscale := fuzzInt32Tensor(t, rng, int64(numGroups), outFeatures/8)
	// q_scale_max F16 finite positif kecil lewat bits dari nilai 0.5..2.
	maxBits := make([]tensor.Float16Bits, numGroups)
	for i := range maxBits {
		maxBits[i] = Float32ToFloat16(float32(rng.intn(4)+1) / 2)
	}
	qscaleMax, err := tensor.From(maxBits, int64(numGroups))
	if err != nil {
		t.Fatalf("tensor.From fuzz exl2 max: %v", err)
	}
	defer qscaleMax.Close()
	qgroupsTensor := mustFuzzTensor(t, qgroups, int64(len(qgroups)))
	invperm := make([]int32, inFeatures)
	for i := range invperm {
		invperm[i] = int32(i)
	}
	// Kadang rusak permutasinya (duplikat) — decoder harus menolak.
	if rng.intn(6) == 0 && inFeatures > 1 {
		invperm[1] = invperm[0]
	}
	qinvperm := mustFuzzTensor(t, invperm, inFeatures)
	out, err := DequantizeEXL2Weight(qweight, qscale, qscaleMax, qgroupsTensor, qinvperm,
		EXL2Config{GroupSizes: groupSizes, OutFeatures: outFeatures})
	if err != nil {
		return
	}
	defer out.Close()
	fuzzCheckFiniteOutput(t, out, outFeatures, inFeatures)
}

// FuzzDequantizeFP8MXFP4NVFP4 memvalidasi decoder T41.6 terhadap tensor
// uint8 kecil arbitrer: tidak pernah panic; sukses berarti bentuk benar.
func FuzzDequantizeFP8MXFP4NVFP4(f *testing.F) {
	f.Add([]byte{0x38, 0x7E, 0x80, 0x01})
	f.Add([]byte("fp8-mxfp4-nvfp4"))
	f.Fuzz(func(t *testing.T, data []byte) {
		rng := newFuzzRNG(data)
		// FP8: payload arbitrer 8 byte dalam tensor [2,4].
		raw := make([]uint8, 8)
		for i := range raw {
			raw[i] = byte(rng.next())
		}
		packed := mustFuzzTensor(t, raw, 2, 4)
		for _, format := range []FP8Format{FP8E4M3FN, FP8E5M2, FP8Format(99)} {
			out, err := DequantizeFP8Weight(packed, 1.5, format)
			if err != nil {
				continue
			}
			metadata, err := out.Metadata()
			if err != nil {
				t.Fatalf("fp8 out metadata: %v", err)
			}
			dims := metadata.Shape().Dims()
			if len(dims) != 2 || dims[0] != 2 || dims[1] != 4 {
				t.Fatalf("fp8 out dims %v, want [2 4]", dims)
			}
			_ = out.Close()
		}
		// MXFP4/NVFP4: bentuk kecil konsisten, skala arbitrer termasuk 0xFF.
		packedMX := make([]uint8, 2*20)
		for i := range packedMX {
			packedMX[i] = byte(rng.next())
		}
		if rng.intn(4) == 0 {
			packedMX[0] = 0xFF
		}
		packedTensor := mustFuzzTensor(t, packedMX, 2, 20)
		scalesMX := mustFuzzTensor(t, []uint8{byte(rng.next()), byte(rng.next()), byte(rng.next()), byte(rng.next())}, 2, 2)
		if out, err := DequantizeMXFP4Weight(packedTensor, scalesMX, MXFP4Config{InFeatures: 40}); err == nil {
			if metadata, merr := out.Metadata(); merr != nil || len(metadata.Shape().Dims()) != 2 || metadata.Shape().Dims()[1] != 40 {
				t.Fatalf("mxfp4 out shape wrong: %v %v", metadata.Shape().Dims(), merr)
			}
			_ = out.Close()
		}
		micro := mustFuzzTensor(t, []uint8{byte(rng.next()), byte(rng.next()), byte(rng.next()), byte(rng.next()), byte(rng.next()), byte(rng.next())}, 2, 3)
		if out, err := DequantizeNVFP4Weight(packedTensor, micro, 0.5, NVFP4Config{InFeatures: 40}); err == nil {
			_ = out.Close()
		}
	})
}

func mustFuzzTensor[T tensor.Element](t *testing.T, values []T, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From fuzz: %v", err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}
