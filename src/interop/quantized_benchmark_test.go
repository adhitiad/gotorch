package interop

import (
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Benchmark load/validasi/matmul T41.5 pada jalur interop terkuantisasi.

func benchWord8888() int32    { var w uint32 = 0x88888888; return int32(w) }
func benchWord7777() int32    { var w uint32 = 0x77777777; return int32(w) }
func benchWordPattern() int32 { var w uint32 = 0x74185296; return int32(w) }

func BenchmarkParsePinnedQuantizationConfigs(b *testing.B) {
	limits := DefaultHuggingFaceLimits()
	inputs := [][]byte{
		[]byte(pinnedGPTQQuantConfig),
		[]byte(pinnedAWQQuantConfig),
		[]byte(pinnedEXL2QuantConfig),
	}
	b.SetBytes(int64(len(pinnedGPTQQuantConfig) + len(pinnedAWQQuantConfig) + len(pinnedEXL2QuantConfig)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for _, input := range inputs {
			if _, err := ParseHuggingFaceQuantizationConfig(input, limits); err != nil {
				b.Fatalf("ParseHuggingFaceQuantizationConfig: %v", err)
			}
		}
	}
}

func benchGPTQGateMap(b *testing.B) (map[string]*tensor.Tensor, GPTQLinearMetadata) {
	b.Helper()
	const inDim, outDim = 896, 4864
	pf := int64(8)
	groups := int64(7)
	word8 := benchWord8888()
	word7 := benchWord7777()
	qweightVals := make([]int32, (inDim/pf)*outDim)
	for i := range qweightVals {
		qweightVals[i] = word8
	}
	qzerosVals := make([]int32, groups*(outDim/pf))
	for i := range qzerosVals {
		qzerosVals[i] = word7
	}
	scalesVals := make([]tensor.Float16Bits, groups*outDim)
	for i := range scalesVals {
		scalesVals[i] = 0x3800
	}
	gidxVals := make([]int32, inDim)
	for i := range gidxVals {
		gidxVals[i] = int32(i / 128)
	}
	qweight, err := tensor.From(qweightVals, inDim/pf, outDim)
	if err != nil {
		b.Fatalf("qweight: %v", err)
	}
	qzeros, err := tensor.From(qzerosVals, groups, outDim/pf)
	if err != nil {
		b.Fatalf("qzeros: %v", err)
	}
	scales, err := tensor.From(scalesVals, groups, outDim)
	if err != nil {
		b.Fatalf("scales: %v", err)
	}
	gidx, err := tensor.From(gidxVals, inDim)
	if err != nil {
		b.Fatalf("gidx: %v", err)
	}
	b.Cleanup(func() {
		_ = qweight.Close()
		_ = qzeros.Close()
		_ = scales.Close()
		_ = gidx.Close()
	})
	prefix := "model.layers.0.mlp.gate_proj"
	tensors := map[string]*tensor.Tensor{
		prefix + ".qweight": qweight,
		prefix + ".qzeros":  qzeros,
		prefix + ".scales":  scales,
		prefix + ".g_idx":   gidx,
	}
	meta, err := NewGPTQLinearMetadata(4, 128, true, false, true)
	if err != nil {
		b.Fatalf("metadata: %v", err)
	}
	return tensors, meta
}

func BenchmarkValidateQuantizedTensorSets(b *testing.B) {
	tensors, meta := benchGPTQGateMap(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := ValidateGPTQLinearTensors(meta, tensors, "model.layers.0.mlp.gate_proj"); err != nil {
			b.Fatalf("ValidateGPTQLinearTensors: %v", err)
		}
	}
}

// BenchmarkLoadQuantizedSafetensorsSynthetic mengukur baca file
// SafeTensors terkuantisasi sintetik (header + payload tensor qweight)
// di luar dekuantisasi: jalur load storage yang dipakai assembly.
func BenchmarkLoadQuantizedSafetensorsSynthetic(b *testing.B) {
	dir := b.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	qweightVals := make([]int32, 112*896)
	for i := range qweightVals {
		qweightVals[i] = benchWord8888()
	}
	qweight, err := tensor.From(qweightVals, 112, 896)
	if err != nil {
		b.Fatalf("tensor.From: %v", err)
	}
	defer qweight.Close()
	if err := WriteSafetensorsFile(path, []SafetensorsWriteEntry{
		{Name: "model.layers.0.self_attn.q_proj.qweight", Tensor: qweight},
	}, nil, DefaultSafetensorsLimits()); err != nil {
		b.Fatalf("WriteSafetensorsFile: %v", err)
	}
	b.SetBytes(int64(len(qweightVals) * 4))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		parsed, err := ReadSafetensorsFile(path, t41Limits())
		if err != nil {
			b.Fatalf("ReadSafetensorsFile: %v", err)
		}
		value, err := parsed.Tensor("model.layers.0.self_attn.q_proj.qweight")
		if err != nil {
			b.Fatalf("Tensor: %v", err)
		}
		_ = value.Close()
	}
}

// BenchmarkQuantizedGPTQDecodeLinearForward mengukur jalur eksekusi
// assembly saat ini secara representatif: satu Linear hasil dekode GPTQ
// 896×896 dijalankan lewat nn.Linear (tape + forward) per iterasi.
func BenchmarkQuantizedGPTQDecodeLinearForward(b *testing.B) {
	const inDim, outDim = 896, 896
	word8 := benchWord8888()
	qweightVals := make([]int32, (inDim/8)*outDim)
	for i := range qweightVals {
		qweightVals[i] = word8
	}
	qweight, err := tensor.From(qweightVals, inDim/8, outDim)
	if err != nil {
		b.Fatalf("qweight: %v", err)
	}
	defer qweight.Close()
	qzerosVals := make([]int32, 7*112)
	for i := range qzerosVals {
		qzerosVals[i] = benchWord7777()
	}
	qzeros, err := tensor.From(qzerosVals, 7, 112)
	if err != nil {
		b.Fatalf("qzeros: %v", err)
	}
	defer qzeros.Close()
	scalesVals := make([]tensor.Float16Bits, 7*outDim)
	for i := range scalesVals {
		scalesVals[i] = 0x3800
	}
	scales, err := tensor.From(scalesVals, 7, outDim)
	if err != nil {
		b.Fatalf("scales: %v", err)
	}
	defer scales.Close()
	dense, err := quantization.DequantizeGPTQWeight(qweight, qzeros, scales, nil, quantization.GPTQConfig{Bits: 4, GroupSize: 128, QzerosPackedAlongOutput: true})
	if err != nil {
		b.Fatalf("decode setup: %v", err)
	}
	defer dense.Close()

	linear, err := nn.NewLinear("linear", nn.LinearConfig{In: inDim, Out: outDim, DType: dtype.Float32, Bias: false})
	if err != nil {
		b.Fatalf("NewLinear: %v", err)
	}
	defer linear.Close()
	state := nn.NewStateDict()
	defer state.Close()
	if err := state.Put("linear.weight", dense); err != nil {
		b.Fatalf("state Put: %v", err)
	}
	if err := nn.LoadStateDict(linear, state); err != nil {
		b.Fatalf("LoadStateDict: %v", err)
	}
	inputVals := make([]float32, inDim)
	for i := range inputVals {
		inputVals[i] = 0.01
	}
	input, err := tensor.From(inputVals, 1, inDim)
	if err != nil {
		b.Fatalf("input: %v", err)
	}
	defer input.Close()

	tape, err := nn.NewTape()
	if err != nil {
		b.Fatalf("NewTape: %v", err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		b.Fatalf("NewContext: %v", err)
	}
	b.SetBytes(inDim * outDim * 4)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		variable, err := tape.NewVariable(input, false)
		if err != nil {
			b.Fatalf("NewVariable: %v", err)
		}
		output, err := linear.Forward(ctx, variable)
		if err != nil {
			b.Fatalf("Forward: %v", err)
		}
		value, err := output.Value()
		if err != nil {
			b.Fatalf("Value: %v", err)
		}
		_ = value.Close()
	}
}
