package inference

import (
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
)

// buildBF16StyleGGUF adalah fixture bergaya qwen2 dengan ffn_down
// bertipe BF16 (TASK_39 T39.1): 256 elemen bernilai float32 4.0
// (bit BF16 0x4080). SATU-satunya tipe yang semula tidak terdekode di
// file ini adalah BF16.
func buildBF16StyleGGUF(t *testing.T) []byte {
	t.Helper()
	b := newGGUFBuilder()
	const (
		vocab  = 8
		hidden = 4
		inter  = 64
		qDim   = 4
		kvDim  = 2
	)
	metaU32 := func(key string, v uint32) {
		b.addMetadata(key, interop.GGUFValueUint32, func() { b.writeU32(v) })
	}
	b.addMetadata("general.architecture", interop.GGUFValueString, func() { b.writeString("qwen2") })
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
	bf16Payload := make([]byte, inter*hidden*2)
	for i := 0; i < inter*hidden; i++ {
		binary.LittleEndian.PutUint16(bf16Payload[i*2:], 0x4080) // bf16(4.0)
	}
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
	b.addTensor("blk.0.ffn_down.weight", []uint64{inter, hidden}, interop.GGMLTypeBF16, bf16Payload)
	return b.build()
}

// TestGGUFLoadBF16ReferenceForward membuktikan file dengan tensor
// BF16 dimuat dan dieksekusi lewat jalur dense (dekode referensi
// TASK_39 menjadi float32). BF16 tidak menjadi target packed/compute:
// dengan PackedWeights pun proyektor tetap dense *nn.Linear.
func TestGGUFLoadBF16ReferenceForward(t *testing.T) {
	data := buildBF16StyleGGUF(t)
	path := filepath.Join(t.TempDir(), "bf16style.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()
	down, err := file.TensorFloat32("blk.0.ffn_down.weight")
	if err != nil {
		t.Fatalf("TensorFloat32 BF16: %v", err)
	}
	for i, v := range down {
		if v != 4.0 {
			t.Fatalf("ffn_down[%d] = %v, want 4.0", i, v)
		}
	}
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

	loadAndGenerate := func(opts LoadOptions) []int64 {
		fresh, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
		if err != nil {
			t.Fatal(err)
		}
		defer fresh.Close()
		loader, err := NewGGUFModelLoader(art, fresh, opts)
		if err != nil {
			t.Fatal(err)
		}
		model, err := loader.Load(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		defer model.Close(context.Background())
		if proj := q6KDownProjector(t, model); proj != nil {
			if _, dense := proj.(*nn.Linear); !dense {
				t.Fatalf("BF16 projector = %T, want dense *nn.Linear (BF16 is storage decoding only, not a packed/compute target)", proj)
			}
		}
		gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
			Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 3, MaxTotalTokens: 32},
			Sampling: defaultSampling(),
		})
		if err != nil {
			t.Fatal(err)
		}
		defer gen.Close()
		result, err := gen.GenerateIDs(context.Background(), []int64{1, 2, 3})
		if err != nil {
			t.Fatal(err)
		}
		return result.GeneratedIDs
	}

	denseIDs := loadAndGenerate(LoadOptions{DType: "F32"})
	if len(denseIDs) != 3 {
		t.Fatalf("dense generated %d tokens, want 3", len(denseIDs))
	}
	packedOptInIDs := loadAndGenerate(LoadOptions{DType: "F32", PackedWeights: true})
	if len(packedOptInIDs) != 3 {
		t.Fatalf("packed-opt-in generated %d tokens, want 3", len(packedOptInIDs))
	}
	for i := range denseIDs {
		if denseIDs[i] != packedOptInIDs[i] {
			t.Fatalf("token[%d] dense=%d packed-opt-in=%d, want identical (BF16 stays on dense reference path)", i, denseIDs[i], packedOptInIDs[i])
		}
	}
}
