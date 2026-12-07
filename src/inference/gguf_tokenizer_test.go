package inference

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// buildGGUFWithTokenizer membangun GGUF minimal satu lapis dengan metadata
// tokenizer yang dapat dikonfigurasi untuk tes binding.
func buildGGUFWithTokenizer(t *testing.T, vocabSize int64, modelType string, tokens, merges []string, specials map[string]int64) []byte {
	t.Helper()
	b := newGGUFBuilder()
	b.addMetadata("general.architecture", interop.GGUFValueString, func() { b.writeString("llama") })
	b.addMetadata("llama.vocab_size", interop.GGUFValueUint32, func() { b.writeU32(uint32(vocabSize)) })
	b.addMetadata("llama.embedding_length", interop.GGUFValueUint32, func() { b.writeU32(4) })
	b.addMetadata("llama.block_count", interop.GGUFValueUint32, func() { b.writeU32(1) })
	b.addMetadata("llama.attention.head_count", interop.GGUFValueUint32, func() { b.writeU32(2) })
	b.addMetadata("llama.attention.head_count_kv", interop.GGUFValueUint32, func() { b.writeU32(2) })
	b.addMetadata("llama.context_length", interop.GGUFValueUint32, func() { b.writeU32(64) })
	b.addMetadata("llama.rope.theta", interop.GGUFValueFloat32, func() { b.writeF32(10000) })
	b.addMetadata("general.alignment", interop.GGUFValueUint32, func() { b.writeU32(32) })
	b.addMetadata("tokenizer.ggml.model", interop.GGUFValueString, func() { b.writeString(modelType) })
	b.addMetadata("tokenizer.ggml.tokens", interop.GGUFValueArray, func() {
		b.writeU32(uint32(interop.GGUFValueString))
		b.writeU64(uint64(len(tokens)))
		for _, tok := range tokens {
			b.writeString(tok)
		}
	})
	if merges != nil {
		b.addMetadata("tokenizer.ggml.merges", interop.GGUFValueArray, func() {
			b.writeU32(uint32(interop.GGUFValueString))
			b.writeU64(uint64(len(merges)))
			for _, m := range merges {
				b.writeString(m)
			}
		})
	}
	for key, id := range specials {
		key, id := key, id
		b.addMetadata(key, interop.GGUFValueUint32, func() { b.writeU32(uint32(id)) })
	}

	fill := func(n int, v byte) []byte {
		data := make([]byte, n)
		for i := range data {
			data[i] = v
		}
		return data
	}
	v := uint64(vocabSize)
	b.addTensor("token_embd.weight", []uint64{v, 4}, interop.GGMLTypeF32, fill(int(v)*4*4, 0x33))
	b.addTensor("output_norm.weight", []uint64{4}, interop.GGMLTypeF32, fill(16, 0x11))
	b.addTensor("output.weight", []uint64{v, 4}, interop.GGMLTypeF32, fill(int(v)*4*4, 0x22))
	b.addTensor("blk.0.attn_norm.weight", []uint64{4}, interop.GGMLTypeF32, fill(16, 0x11))
	b.addTensor("blk.0.attn_q.weight", []uint64{4, 4}, interop.GGMLTypeF32, fill(64, 0x44))
	b.addTensor("blk.0.attn_k.weight", []uint64{4, 4}, interop.GGMLTypeF32, fill(64, 0x55))
	b.addTensor("blk.0.attn_v.weight", []uint64{4, 4}, interop.GGMLTypeF32, fill(64, 0x66))
	b.addTensor("blk.0.attn_output.weight", []uint64{4, 4}, interop.GGMLTypeF32, fill(64, 0x77))
	b.addTensor("blk.0.ffn_norm.weight", []uint64{4}, interop.GGMLTypeF32, fill(16, 0x11))
	b.addTensor("blk.0.ffn_gate.weight", []uint64{16, 4}, interop.GGMLTypeF32, fill(16*4*4, 0x88))
	b.addTensor("blk.0.ffn_down.weight", []uint64{4, 16}, interop.GGMLTypeF32, fill(4*16*4, 0x99))
	b.addTensor("blk.0.ffn_up.weight", []uint64{16, 4}, interop.GGMLTypeF32, fill(16*4*4, 0xAA))
	return b.build()
}

func loadGGUFWithTokenizer(t *testing.T, data []byte) LoadedModel {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write GGUF: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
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
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: "none"})
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	return model
}

func TestGGUFTokenizerGPT2ByteBPE(t *testing.T) {
	table := ggufBytesToUnicodeTable()
	tokens := []string{"<|endoftext|>"}
	for b := 0; b < 256; b++ {
		tokens = append(tokens, string(table[b]))
	}
	tokens = append(tokens, "he", "hel", "hell", "hello")
	merges := []string{"h e", "he l", "hel l", "hell o"}
	data := buildGGUFWithTokenizer(t, int64(len(tokens)), "gpt2", tokens, merges, map[string]int64{
		"tokenizer.ggml.eos_token_id": 0,
	})
	model := loadGGUFWithTokenizer(t, data)
	defer model.Close(context.Background())

	tok := model.Tokenizer()
	if tok == nil {
		t.Fatal("expected bound tokenizer, got nil")
	}
	if tok.VocabSize() != int64(len(tokens)) {
		t.Fatalf("vocab size = %d, want %d", tok.VocabSize(), len(tokens))
	}
	if tok.SpecialTokens()["eos_token"] != 0 {
		t.Fatalf("eos special = %v", tok.SpecialTokens())
	}
	if _, hasPad := tok.SpecialTokens()["pad_token"]; hasPad {
		t.Fatal("pad_token must not be registered when metadata is absent")
	}
	helloID := tok.ID("hello")
	if helloID < 0 {
		t.Fatal("hello token not in vocab")
	}
	enc, err := tok.Encode(context.Background(), "hello")
	if err != nil {
		t.Fatalf("Encode hello: %v", err)
	}
	if !reflect.DeepEqual(enc.IDs(), []int64{helloID}) {
		t.Fatalf("encode hello = %v, want [%d]", enc.IDs(), helloID)
	}

	encSpecial, err := tok.Encode(context.Background(), "<|endoftext|>hello")
	if err != nil {
		t.Fatalf("Encode special: %v", err)
	}
	if !reflect.DeepEqual(encSpecial.IDs(), []int64{0, helloID}) {
		t.Fatalf("encode with special = %v, want [0 %d]", encSpecial.IDs(), helloID)
	}
	if mask := encSpecial.SpecialTokensMask(); len(mask) != 2 || !mask[0] || mask[1] {
		t.Fatalf("special mask = %v, want [true false]", mask)
	}
	decoded, err := tok.Decode(context.Background(), []int64{helloID})
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if decoded != "hello" {
		t.Fatalf("decode = %q, want hello", decoded)
	}
	// Lengkapi representasi: encode "hello world" harus round-trip persis.
	round := mustEncodeRoundTrip(t, tok, "hello world")
	if round != "hello world" {
		t.Fatalf("round trip = %q, want %q", round, "hello world")
	}
}

func TestGGUFTokenizerSPMLlama(t *testing.T) {
	tokens := []string{
		"<unk>", "<s>", "</s>", "▁", "h", "e", "l", "o", "w", "r", "d",
		"he", "hel", "hell", "hello", "▁hello", "<0xC3>", "<0xA9>",
	}
	merges := []string{"h e", "he l", "hel l", "hell o", "▁ hello"}
	data := buildGGUFWithTokenizer(t, int64(len(tokens)), "llama", tokens, merges, map[string]int64{
		"tokenizer.ggml.bos_token_id":     1,
		"tokenizer.ggml.eos_token_id":     2,
		"tokenizer.ggml.unknown_token_id": 0,
	})
	model := loadGGUFWithTokenizer(t, data)
	defer model.Close(context.Background())

	tok := model.Tokenizer()
	if tok == nil {
		t.Fatal("expected bound SPM tokenizer, got nil")
	}
	specials := tok.SpecialTokens()
	if specials["bos_token"] != 1 || specials["eos_token"] != 2 || specials["unk_token"] != 0 {
		t.Fatalf("specials = %v", specials)
	}
	if _, hasPad := specials["pad_token"]; hasPad {
		t.Fatalf("pad_token must be absent without metadata, got %v", specials)
	}
	enc, err := tok.Encode(context.Background(), "hello")
	if err != nil {
		t.Fatalf("Encode hello: %v", err)
	}
	if !reflect.DeepEqual(enc.IDs(), []int64{15}) {
		t.Fatalf("encode hello = %v, want [15] (▁hello)", enc.IDs())
	}
	if round := mustEncodeRoundTrip(t, tok, "hello world"); round != "hello world" {
		t.Fatalf("round trip = %q, want %q", round, "hello world")
	}
	// Byte fallback: é (U+00E9) tidak ada sebagai token, byte UTF-8-nya ada.
	encFB, err := tok.Encode(context.Background(), "héllo")
	if err != nil {
		t.Fatalf("Encode fallback: %v", err)
	}
	foundC3, foundA9 := false, false
	for _, id := range encFB.IDs() {
		if id == 16 {
			foundC3 = true
		}
		if id == 17 {
			foundA9 = true
		}
	}
	if !foundC3 || !foundA9 {
		t.Fatalf("byte fallback ids missing in %v, want <0xC3>=16 and <0xA9>=17 present", encFB.IDs())
	}
	if round := mustEncodeRoundTrip(t, tok, "héllo"); round != "héllo" {
		t.Fatalf("fallback round trip = %q, want %q", round, "héllo")
	}
}

func mustEncodeRoundTrip(t *testing.T, tok data.Tokenizer, text string) string {
	t.Helper()
	enc, err := tok.Encode(context.Background(), text)
	if err != nil {
		t.Fatalf("Encode %q: %v", text, err)
	}
	decoded, err := tok.Decode(context.Background(), enc.IDs())
	if err != nil {
		t.Fatalf("Decode %q: %v", text, err)
	}
	return decoded
}

func TestGGUFTokenizerRejectsInconsistentMetadata(t *testing.T) {
	cases := []struct {
		name     string
		vocab    int64
		model    string
		tokens   []string
		merges   []string
		wantErr  error
		contains string
	}{
		{
			name: "duplicate token", vocab: 3, model: "llama",
			tokens: []string{"<unk>", "a", "a"}, merges: nil,
			wantErr: errs.ErrUnsupportedTokenizer, contains: "duplicate",
		},
		{
			name: "malformed merge", vocab: 4, model: "llama",
			tokens: []string{"<unk>", "a", "b", "ab"}, merges: []string{"noseparator"},
			wantErr: errs.ErrUnsupportedTokenizer, contains: "malformed",
		},
		{
			name: "merge token missing", vocab: 3, model: "llama",
			tokens: []string{"<unk>", "a", "b"}, merges: []string{"a b"},
			wantErr: errs.ErrUnsupportedTokenizer, contains: "not in vocabulary",
		},
		{
			name: "tokens exceed vocab size", vocab: 3, model: "llama",
			tokens: []string{"<unk>", "a", "b", "c", "d"}, merges: nil,
			wantErr: errs.ErrIncompatibleTokenizer, contains: "vocabulary size",
		},
		{
			name: "unsupported tokenizer model", vocab: 2, model: "unigram",
			tokens: []string{"<unk>", "a"}, merges: nil,
			wantErr: errs.ErrUnsupportedTokenizer, contains: "not supported",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := buildGGUFWithTokenizer(t, tc.vocab, tc.model, tc.tokens, tc.merges, nil)
			defer func() {
				if recovered := recover(); recovered != nil {
					t.Fatalf("load panicked: %v", recovered)
				}
			}()
			loadModel := func() (LoadedModel, error) {
				path := filepath.Join(t.TempDir(), "model.gguf")
				if err := os.WriteFile(path, data, 0o600); err != nil {
					t.Fatalf("write GGUF: %v", err)
				}
				file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
				if err != nil {
					t.Fatalf("ParseGGUFFile: %v", err)
				}
				defer file.Close()
				tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
				for _, name := range file.TensorNames() {
					info, _ := file.Tensor(name)
					dims := make([]int64, len(info.Dimensions))
					for i, d := range info.Dimensions {
						dims[i] = int64(d)
					}
					tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: "none"})
				}
				art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
				loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
				if err != nil {
					return nil, err
				}
				return loader.Load(context.Background())
			}
			_, err := loadModel()
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("load error = %v, want %v", err, tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.contains) {
				t.Fatalf("load error = %q, want substring %q", err.Error(), tc.contains)
			}
		})
	}
}

func TestGGUFGeneratorUsesBoundTokenizer(t *testing.T) {
	tokens := []string{
		"<unk>", "<s>", "</s>", "▁", "h", "e", "l", "o", "w", "r", "d",
		"he", "hel", "hell", "hello", "▁hello",
	}
	merges := []string{"h e", "he l", "hel l", "hell o", "▁ hello"}
	data := buildGGUFWithTokenizer(t, int64(len(tokens)), "llama", tokens, merges, map[string]int64{
		"tokenizer.ggml.bos_token_id":     1,
		"tokenizer.ggml.eos_token_id":     2,
		"tokenizer.ggml.unknown_token_id": 0,
	})
	model := loadGGUFWithTokenizer(t, data)
	defer model.Close(context.Background())

	gen, err := NewGGUFGenerator(model, model.Tokenizer(), GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 2, MaxTotalTokens: 64},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	result, err := gen.Generate(context.Background(), "hello")
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if !reflect.DeepEqual(result.PromptTokenIDs, []int64{15}) {
		t.Fatalf("prompt token ids = %v, want [15] from bound tokenizer", result.PromptTokenIDs)
	}
	if len(result.GeneratedIDs) == 0 {
		t.Fatal("expected generated tokens")
	}
}

// TestGGUFTokenizerEmptySpecialAndNilReceiver adalah regresi untuk dua
// kegagalan review: token spesial kosong tidak boleh membuat split berputar
// tanpa maju, dan receiver nil harus error bukan panic.
func TestGGUFTokenizerEmptySpecialAndNilReceiver(t *testing.T) {
	tok, err := newGGUFTokenizer(ggufTokenizerSPM,
		[]string{"", "▁", "a"},
		nil,
		map[string]int64{"bos_token": 0, "unk_token": 0},
	)
	if err != nil {
		t.Fatalf("newGGUFTokenizer: %v", err)
	}
	enc, err := tok.Encode(context.Background(), "a")
	if err != nil {
		t.Fatalf("Encode with empty special token: %v", err)
	}
	if len(enc.IDs()) == 0 {
		t.Fatal("expected at least one token id")
	}

	var nilTok *ggufTokenizer
	if _, err := nilTok.Encode(context.Background(), "a"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil Encode: got %v, want ErrInvalidState", err)
	}
	if _, err := nilTok.Decode(context.Background(), []int64{0}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil Decode: got %v, want ErrInvalidState", err)
	}
}

// TestMetadataStringArrayStrictRejectsNonString adalah regresi untuk
// pembacaan array metadata yang sebelumnya membuang elemen non-string
// diam-diam sehingga indeks token bergeser.
func TestMetadataStringArrayStrictRejectsNonString(t *testing.T) {
	b := newGGUFBuilder()
	b.addMetadata("tokenizer.ggml.tokens", interop.GGUFValueArray, func() {
		b.writeU32(uint32(interop.GGUFValueUint32))
		b.writeU64(1)
		b.writeU32(7)
	})
	data := b.build()
	path := filepath.Join(t.TempDir(), "bad-tokens.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write GGUF: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	if _, _, err := loader.metadataStringArrayStrict(ggufKeyTokenList); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("strict string array: got %v, want ErrInvalidSerialization", err)
	}
}
