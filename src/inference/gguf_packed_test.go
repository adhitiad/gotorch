package inference

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

// patternVals menghasilkan nilai float yang merupakan kelipatan persis
// 1/16 dalam [-0.5, 0.4375] sehingga representasi Q4_0 dengan skala 1/16
// kehilangan nol.
func patternVals(seed, n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(((seed*31+i*7)%8)-8) * 0.0625
	}
	return out
}

func f32Bytes(vals []float32) []byte {
	out := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

// q4BytesForRows mengemas baris-baris nilai (panjang tiap baris kelipatan
// 32) menjadi byte Q4_0: blok 18 byte = f16 scale 1/16 (0x2C00) + 16 byte
// nibble (rendah dulu untuk elemen 0..15, tinggi untuk 16..31).
func q4BytesForRows(rows [][]float32) []byte {
	var out []byte
	for _, row := range rows {
		if len(row)%32 != 0 {
			panic("row length must be multiple of 32")
		}
		for start := 0; start < len(row); start += 32 {
			block := make([]byte, 18)
			binary.LittleEndian.PutUint16(block[0:2], 0x2C00)
			for i := 0; i < 16; i++ {
				lo := clampNibble(row[start+i])
				hi := clampNibble(row[start+i+16])
				block[2+i] = byte(lo | hi<<4)
			}
			out = append(out, block...)
		}
	}
	return out
}

func clampNibble(v float32) int {
	n := int(math.Round(float64(v)*16)) + 8
	if n < 0 {
		return 0
	}
	if n > 15 {
		return 15
	}
	return n
}

func q4Rows(outDim, inDim, seed int) [][]float32 {
	rows := make([][]float32, outDim)
	for r := range rows {
		rows[r] = patternVals(seed+r, inDim)
	}
	return rows
}

const (
	packedVocab  = 16
	packedHidden = 32
	packedInter  = 64
)

// buildPackedFixture membangun GGUF sintetis dengan proyeksi Q4_0.
// qwen2Style=true memakai kunci metadata qwen2.* plus bias q/k/v.
// Dimensi tensor ditulis dalam urutan logis seperti builder sintetis lama.
func buildPackedFixture(t *testing.T, qwen2Style bool) []byte {
	t.Helper()
	b := newGGUFBuilder()
	metaU32 := func(key string, v uint32) {
		b.addMetadata(key, interop.GGUFValueUint32, func() { b.writeU32(v) })
	}
	if qwen2Style {
		b.addMetadata("general.architecture", interop.GGUFValueString, func() { b.writeString("qwen2") })
		metaU32("qwen2.vocab_size", packedVocab)
		metaU32("qwen2.embedding_length", packedHidden)
		metaU32("qwen2.block_count", 1)
		metaU32("qwen2.attention.head_count", 4)
		metaU32("qwen2.attention.head_count_kv", 2)
		metaU32("qwen2.context_length", 64)
		metaU32("qwen2.feed_forward_length", packedInter)
		b.addMetadata("qwen2.rope.freq_base", interop.GGUFValueFloat32, func() { b.writeF32(10000) })
	} else {
		b.addMetadata("general.architecture", interop.GGUFValueString, func() { b.writeString("llama") })
		metaU32("llama.vocab_size", packedVocab)
		metaU32("llama.embedding_length", packedHidden)
		metaU32("llama.block_count", 1)
		metaU32("llama.attention.head_count", 4)
		metaU32("llama.attention.head_count_kv", 2)
		metaU32("llama.context_length", 64)
		metaU32("llama.feed_forward_length", packedInter)
		b.addMetadata("llama.rope.theta", interop.GGUFValueFloat32, func() { b.writeF32(10000) })
	}
	metaU32("general.alignment", 32)
	b.addMetadata("tokenizer.ggml.model", interop.GGUFValueString, func() { b.writeString("gpt2") })

	b.addTensor("token_embd.weight", []uint64{packedVocab, packedHidden}, interop.GGMLTypeQ4_0, q4BytesForRows(q4Rows(packedVocab, packedHidden, 3)))
	b.addTensor("output_norm.weight", []uint64{packedHidden}, interop.GGMLTypeF32, f32Bytes(patternVals(4, packedHidden)))
	b.addTensor("output.weight", []uint64{packedVocab, packedHidden}, interop.GGMLTypeF32, f32Bytes(patternVals(5, packedVocab*packedHidden)))
	b.addTensor("blk.0.attn_norm.weight", []uint64{packedHidden}, interop.GGMLTypeF32, f32Bytes(patternVals(6, packedHidden)))
	b.addTensor("blk.0.attn_q.weight", []uint64{32, 32}, interop.GGMLTypeQ4_0, q4BytesForRows(q4Rows(32, 32, 11)))
	if qwen2Style {
		b.addTensor("blk.0.attn_q.bias", []uint64{32}, interop.GGMLTypeF32, f32Bytes(patternVals(12, 32)))
	}
	b.addTensor("blk.0.attn_k.weight", []uint64{16, 32}, interop.GGMLTypeQ4_0, q4BytesForRows(q4Rows(16, 32, 13)))
	if qwen2Style {
		b.addTensor("blk.0.attn_k.bias", []uint64{16}, interop.GGMLTypeF32, f32Bytes(patternVals(14, 16)))
	}
	b.addTensor("blk.0.attn_v.weight", []uint64{16, 32}, interop.GGMLTypeQ4_0, q4BytesForRows(q4Rows(16, 32, 15)))
	if qwen2Style {
		b.addTensor("blk.0.attn_v.bias", []uint64{16}, interop.GGMLTypeF32, f32Bytes(patternVals(16, 16)))
	}
	b.addTensor("blk.0.attn_output.weight", []uint64{32, 32}, interop.GGMLTypeQ4_0, q4BytesForRows(q4Rows(32, 32, 17)))
	b.addTensor("blk.0.ffn_norm.weight", []uint64{packedHidden}, interop.GGMLTypeF32, f32Bytes(patternVals(18, packedHidden)))
	b.addTensor("blk.0.ffn_gate.weight", []uint64{packedInter, packedHidden}, interop.GGMLTypeQ4_0, q4BytesForRows(q4Rows(packedInter, packedHidden, 19)))
	b.addTensor("blk.0.ffn_up.weight", []uint64{packedInter, packedHidden}, interop.GGMLTypeQ4_0, q4BytesForRows(q4Rows(packedInter, packedHidden, 21)))
	b.addTensor("blk.0.ffn_down.weight", []uint64{packedHidden, packedInter}, interop.GGMLTypeQ4_0, q4BytesForRows(q4Rows(packedHidden, packedInter, 23)))
	return b.build()
}

func packedParityGenerators(t *testing.T, data []byte) (denseGen, packedGen *GGUFGenerator) {
	t.Helper()
	newGen := func(packed bool) *GGUFGenerator {
		model, cleanup := loadModelFromBytes(t, data, LoadOptions{DType: "F32", PackedWeights: packed})
		t.Cleanup(cleanup)
		gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
			Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 8, MaxTotalTokens: 64},
			Sampling: defaultSampling(),
		})
		if err != nil {
			t.Fatalf("NewGGUFGenerator packed=%v: %v", packed, err)
		}
		t.Cleanup(func() { _ = gen.Close() })
		return gen
	}
	return newGen(false), newGen(true)
}

func assertPackedLogitsClose(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values, want %d", label, len(got), len(want))
	}
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		limit := 1e-4 + 1e-4*math.Abs(float64(want[i]))
		if math.IsNaN(diff) || diff > limit {
			t.Fatalf("%s[%d]: got %g, want %g (diff %g)", label, i, got[i], want[i], diff)
		}
	}
}

func checkPackedParity(t *testing.T, qwen2Style bool) {
	t.Helper()
	data := buildPackedFixture(t, qwen2Style)
	denseGen, packedGen := packedParityGenerators(t, data)
	ctx := context.Background()
	prompt := []int64{1, 2, 3}

	denseResult, err := denseGen.GenerateIDs(ctx, prompt)
	if err != nil {
		t.Fatalf("dense GenerateIDs: %v", err)
	}
	packedResult, err := packedGen.GenerateIDs(ctx, prompt)
	if err != nil {
		t.Fatalf("packed GenerateIDs: %v", err)
	}
	if len(packedResult.GeneratedIDs) != len(denseResult.GeneratedIDs) {
		t.Fatalf("packed tokens %v, dense %v", packedResult.GeneratedIDs, denseResult.GeneratedIDs)
	}
	for i := range denseResult.GeneratedIDs {
		if packedResult.GeneratedIDs[i] != denseResult.GeneratedIDs[i] {
			t.Fatalf("token %d packed %d vs dense %d (packed %v dense %v)", i, packedResult.GeneratedIDs[i], denseResult.GeneratedIDs[i], packedResult.GeneratedIDs, denseResult.GeneratedIDs)
		}
	}

	// Logits baris terakhir harus dekat (akumulasi f32 packed vs f64 dense).
	lastRow := func(gen *GGUFGenerator) []float32 {
		shape, _, err := gen.model.Forward(ctx, prompt, nil)
		if err != nil {
			t.Fatalf("Forward: %v", err)
		}
		logits := shape.(*tensor.Tensor)
		defer logits.Close()
		return lastLogitsRow(t, logits)
	}
	assertPackedLogitsClose(t, "packed vs dense last-row logits", lastRow(packedGen), lastRow(denseGen))
}

func TestGGUFPackedMatchesDenseLlama(t *testing.T) {
	checkPackedParity(t, false)
}

func TestGGUFPackedMatchesDenseQwen2Bias(t *testing.T) {
	checkPackedParity(t, true)
}

func TestGGUFPackedLazyRejected(t *testing.T) {
	data := buildPackedFixture(t, false)
	dir := t.TempDir()
	path := filepath.Join(dir, "packed.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: info.Type.String()})
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32", PackedWeights: true, Materialization: MaterializeLazy})
	if err != nil {
		t.Fatal(err)
	}
	model, err := loader.Load(context.Background())
	if err == nil {
		_ = model.Close(context.Background())
		t.Fatal("packed+lazy must be rejected explicitly")
	}
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("packed+lazy error = %v, want ErrUnsupportedOperation", err)
	}
}

// TestGGUFDirectMatchesDense memverifikasi jalur DirectLinear
// (registry compute) pada fixture F32 minimal: token greedy identik
// dengan jalur dense default dan logits dekat.
func TestGGUFDirectMatchesDense(t *testing.T) {
	data := buildMinimalGGUF(t)
	ctx := context.Background()
	prompt := []int64{1, 2, 3}

	newGen := func(opts LoadOptions) *GGUFGenerator {
		model, cleanup := loadModelFromBytes(t, data, opts)
		t.Cleanup(cleanup)
		gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
			Limits:       TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 64},
			Sampling:     defaultSampling(),
			MaxNewTokens: 4,
		})
		if err != nil {
			t.Fatalf("NewGGUFGenerator: %v", err)
		}
		t.Cleanup(func() { _ = gen.Close() })
		return gen
	}

	denseGen := newGen(LoadOptions{DType: "F32"})
	directGen := newGen(LoadOptions{DType: "F32", DirectWeights: true})

	denseResult, err := denseGen.GenerateIDs(ctx, prompt)
	if err != nil {
		t.Fatalf("dense GenerateIDs: %v", err)
	}
	directResult, err := directGen.GenerateIDs(ctx, prompt)
	if err != nil {
		t.Fatalf("direct GenerateIDs: %v", err)
	}
	if len(directResult.GeneratedIDs) != len(denseResult.GeneratedIDs) {
		t.Fatalf("direct tokens %v, dense %v", directResult.GeneratedIDs, denseResult.GeneratedIDs)
	}
	for i := range denseResult.GeneratedIDs {
		if directResult.GeneratedIDs[i] != denseResult.GeneratedIDs[i] {
			t.Fatalf("token %d direct %d vs dense %d", i, directResult.GeneratedIDs[i], denseResult.GeneratedIDs[i])
		}
	}

	lastRow := func(gen *GGUFGenerator) []float32 {
		shape, _, err := gen.model.Forward(ctx, prompt, nil)
		if err != nil {
			t.Fatalf("Forward: %v", err)
		}
		logits := shape.(*tensor.Tensor)
		defer logits.Close()
		return lastLogitsRow(t, logits)
	}
	assertPackedLogitsClose(t, "direct vs dense last-row logits", lastRow(directGen), lastRow(denseGen))
}
