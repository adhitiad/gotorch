package inference

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
)

// buildQwen2StyleGGUF membangun fixture GGUF bergaya file Qwen2 nyata
// (ditemukan saat kualifikasi T30.4): kunci metadata berprefix qwen2.*
// (bukan llama.*), rope.freq_base (bukan rope.theta), vocab_size absen
// (diturunkan dari dimensi embedding), tensor bias attn_q/k/v, dan
// dimensi tensor dalam urutan GGUF [hidden, ...] (terbalik dari urutan
// logis [out, in]).
func buildQwen2StyleGGUF(t *testing.T) []byte {
	t.Helper()
	b := newGGUFBuilder()
	const (
		vocab  = 8
		hidden = 4
		inter  = 16
		qDim   = 4 // q_heads(2) * head_dim(2)
		kvDim  = 2 // kv_heads(1) * head_dim(2)
	)
	metaU32 := func(key string, v uint32) {
		b.addMetadata(key, interop.GGUFValueUint32, func() { b.writeU32(v) })
	}
	b.addMetadata("general.architecture", interop.GGUFValueString, func() { b.writeString("qwen2") })
	// vocab_size sengaja absen: loader harus menurunkan dari embedding.
	metaU32("qwen2.embedding_length", hidden)
	metaU32("qwen2.block_count", 1)
	metaU32("qwen2.attention.head_count", 2)
	metaU32("qwen2.attention.head_count_kv", 1)
	metaU32("qwen2.context_length", 64)
	metaU32("qwen2.feed_forward_length", inter)
	metaU32("general.alignment", 32)
	b.addMetadata("qwen2.rope.freq_base", interop.GGUFValueFloat32, func() { b.writeF32(10000) })
	b.addMetadata("tokenizer.ggml.model", interop.GGUFValueString, func() { b.writeString("gpt2") })

	fill := func(elems int, pattern byte) []byte {
		data := make([]byte, elems*4)
		for i := range data {
			data[i] = pattern
		}
		return data
	}
	// Urutan GGUF: dims[0] = dimensi kontinu (hidden untuk matriks [out,in]).
	b.addTensor("token_embd.weight", []uint64{hidden, vocab}, interop.GGMLTypeF32, fill(hidden*vocab, 0x33))
	b.addTensor("output_norm.weight", []uint64{hidden}, interop.GGMLTypeF32, fill(hidden, 0x44))
	b.addTensor("output.weight", []uint64{hidden, vocab}, interop.GGMLTypeF32, fill(hidden*vocab, 0x55))
	b.addTensor("blk.0.attn_norm.weight", []uint64{hidden}, interop.GGMLTypeF32, fill(hidden, 0x11))
	b.addTensor("blk.0.attn_q.weight", []uint64{hidden, qDim}, interop.GGMLTypeF32, fill(hidden*qDim, 0x22))
	b.addTensor("blk.0.attn_q.bias", []uint64{qDim}, interop.GGMLTypeF32, fill(qDim, 0x23))
	b.addTensor("blk.0.attn_k.weight", []uint64{hidden, kvDim}, interop.GGMLTypeF32, fill(hidden*kvDim, 0x24))
	b.addTensor("blk.0.attn_k.bias", []uint64{kvDim}, interop.GGMLTypeF32, fill(kvDim, 0x25))
	b.addTensor("blk.0.attn_v.weight", []uint64{hidden, kvDim}, interop.GGMLTypeF32, fill(hidden*kvDim, 0x26))
	b.addTensor("blk.0.attn_v.bias", []uint64{kvDim}, interop.GGMLTypeF32, fill(kvDim, 0x27))
	b.addTensor("blk.0.attn_output.weight", []uint64{qDim, hidden}, interop.GGMLTypeF32, fill(qDim*hidden, 0x28))
	b.addTensor("blk.0.ffn_norm.weight", []uint64{hidden}, interop.GGMLTypeF32, fill(hidden, 0x29))
	b.addTensor("blk.0.ffn_gate.weight", []uint64{hidden, inter}, interop.GGMLTypeF32, fill(hidden*inter, 0x2a))
	b.addTensor("blk.0.ffn_up.weight", []uint64{hidden, inter}, interop.GGMLTypeF32, fill(hidden*inter, 0x2b))
	b.addTensor("blk.0.ffn_down.weight", []uint64{inter, hidden}, interop.GGMLTypeF32, fill(inter*hidden, 0x2c))
	return b.build()
}

func TestGGUFLoaderQwen2StyleFile(t *testing.T) {
	data := buildQwen2StyleGGUF(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "qwen2style.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write fixture: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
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
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: "none"})
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load qwen2-style file: %v", err)
	}
	defer model.Close(context.Background())

	desc := model.Descriptor()
	if desc.VocabularySize != 8 || desc.HiddenSize != 4 || desc.Layers != 1 || desc.QueryHeads != 2 || desc.KeyValueHeads != 1 {
		t.Fatalf("descriptor = %+v, want vocab8 hidden4 layers1 q2 kv1 (arch-prefixed metadata + vocab fallback)", desc)
	}
	if desc.RoPETheta != 10000 {
		t.Fatalf("rope theta = %v, want 10000 from qwen2.rope.freq_base", desc.RoPETheta)
	}

	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 3, MaxTotalTokens: 32},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	defer gen.Close()
	result, err := gen.GenerateIDs(context.Background(), []int64{1, 2, 3})
	if err != nil {
		t.Fatalf("GenerateIDs: %v", err)
	}
	if len(result.GeneratedIDs) != 3 {
		t.Fatalf("generated %d tokens, want 3", len(result.GeneratedIDs))
	}
}
