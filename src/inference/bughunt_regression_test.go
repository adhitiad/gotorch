package inference

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
)

// buildBughuntGGUF membangun GGUF satu layer bergaya Qwen2 dengan
// block_count dan context_length yang dapat dipilih penguji.
func buildBughuntGGUF(t *testing.T, blockCount, contextLen uint32) []byte {
	t.Helper()
	b := newGGUFBuilder()
	const (
		vocab  = 8
		hidden = 4
		inter  = 16
		qDim   = 4
		kvDim  = 2
	)
	metaU32 := func(key string, v uint32) {
		b.addMetadata(key, interop.GGUFValueUint32, func() { b.writeU32(v) })
	}
	b.addMetadata("general.architecture", interop.GGUFValueString, func() { b.writeString("qwen2") })
	metaU32("qwen2.embedding_length", hidden)
	metaU32("qwen2.block_count", blockCount)
	metaU32("qwen2.attention.head_count", 2)
	metaU32("qwen2.attention.head_count_kv", 1)
	metaU32("qwen2.context_length", contextLen)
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

func loadBughuntGGUF(t *testing.T, data []byte) error {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "bughunt.gguf")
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
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: "none"})
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatal(err)
	}
	model, err := loader.Load(context.Background())
	if err == nil {
		model.Close(context.Background())
	}
	return err
}

// block_count raksasa harus ditolak sebelum daftar nama tensor
// sejumlah 9x layer dibangun.
func TestBughuntGGUFHugeBlockCountRejected(t *testing.T) {
	if err := loadBughuntGGUF(t, buildBughuntGGUF(t, 20000000, 64)); err == nil {
		t.Fatal("Load dengan block_count 20 juta diterima")
	}
}

// context_length raksasa harus ditolak budget elemen RoPE sebelum
// konstruksi model mengalokasikan tabel.
func TestBughuntGGUFHugeContextRejected(t *testing.T) {
	if err := loadBughuntGGUF(t, buildBughuntGGUF(t, 1, 4000000000)); err == nil {
		t.Fatal("Load dengan context_length 4e9 diterima")
	}
}

// Helper publik GGUFTensorNamesForArch juga harus menolak jumlah
// layer yang tidak teralokasi.
func TestBughuntGGUFTensorNamesHugeLayersRejected(t *testing.T) {
	if _, err := GGUFTensorNamesForArch("llama", 20000000); err == nil {
		t.Fatal("GGUFTensorNamesForArch dengan 20 juta layer diterima")
	}
}
