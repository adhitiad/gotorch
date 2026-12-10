package inference

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
)

// Kualifikasi checkpoint nyata T30.4 (env-gated, tidak berjalan di CI
// standar): fixture adalah berkas GGUF asli yang diunduh terpisah dan
// diverifikasi checksum-nya.
//
// Fixture terpin (diisi saat kualifikasi dijalankan):
//   - Repo: Qwen/Qwen2.5-0.5B-Instruct-GGUF @ 9217f5db79a29953eb74d5343926648285ec7e67
//   - File: qwen2.5-0.5b-instruct-q4_0.gguf (Apache-2.0)
//   - URL: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_0.gguf
//
// Jalankan dengan:
//
//	GOTORCH_GGUF_QUAL_PATH=<path.gguf> go test ./src/inference/ -run TestGGUFRealCheckpointQualification -v -count=1 -timeout 30m
const qualCheckpointSHA256 = "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"

type qualPrompt struct {
	prompt   string
	contains string
	golden   string // output referensi runtime terpin (ollama/llama.cpp), greedy
}

var qualPrompts = []qualPrompt{
	// golden = continuation greedy runtime referensi terpin (Ollama
	// 0.40.15/llama.cpp, template raw-completion, temperature 0,
	// seed 42, num_predict 12) dikurangi prefix prompt dari responsnya.
	// Toleransi paritas terdeklarasi: token pertama sama dengan referensi
	// pada minimal 3 dari 4 prompt (drift akumulasi lintas kernel Q4_0
	// terukur memutar argmax pada token dekat-tie sesudahnya; lihat
	// audit §10/§15). Kualitas dinilai dari contains pada semua prompt.
	{prompt: "The capital of France is", contains: "paris", golden: " Paris."},
	{prompt: "Water is made of hydrogen and", contains: "oxygen", golden: " oxygen. This is a fundamental"},
	{prompt: "2 + 2 =", contains: "4", golden: " 4"},
	{prompt: "The first president of the United States was", contains: "washington", golden: " George Washington."},
}

func sha256FileHex(t *testing.T, path string) string {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open checkpoint: %v", err)
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		t.Fatalf("hash checkpoint: %v", err)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func TestGGUFRealCheckpointQualification(t *testing.T) {
	path := os.Getenv("GOTORCH_GGUF_QUAL_PATH")
	if path == "" {
		t.Skip("GOTORCH_GGUF_QUAL_PATH is not set; real-checkpoint qualification is opt-in (T30.4)")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("checkpoint not available at %s: %v", path, err)
	}
	if got := sha256FileHex(t, path); got != qualCheckpointSHA256 {
		t.Fatalf("checkpoint SHA256 = %s, want pinned %s (provenance drift)", got, qualCheckpointSHA256)
	}

	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()

	// Tipe tensor yang benar-benar ada pada checkpoint; semua wajib masuk
	// subset terdekode (T30.4: catat format yang dieksekusi, jangan klaim
	// sisanya). K-quant/IQ pada fixture ini berarti kualifikasi gagal di sini.
	decodable := map[string]bool{
		"F32": true, "F16": true, "Q4_0": true, "Q4_1": true,
		"Q5_0": true, "Q5_1": true, "Q8_0": true, "Q8_1": true,
	}
	seenTypes := map[string]bool{}
	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		typeName := info.Type.String()
		seenTypes[typeName] = true
		if !decodable[typeName] {
			t.Fatalf("tensor %q has undecodable type %s for T30.4 fixture", name, typeName)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: typeName})
	}
	typeList := make([]string, 0, len(seenTypes))
	for typeName := range seenTypes {
		typeList = append(typeList, typeName)
	}
	sort.Strings(typeList)
	t.Logf("QUAL checkpoint tensors=%d types=%v", len(tensorInfos), typeList)

	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loadOpts := LoadOptions{DType: "F32"}
	if os.Getenv("GOTORCH_GGUF_PACKED") != "" {
		loadOpts.PackedWeights = true
		t.Logf("QUAL packed=true")
	}
	loader, err := NewGGUFModelLoader(art, file, loadOpts)
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close(context.Background())
	if model.Tokenizer() == nil {
		t.Fatal("loaded real checkpoint must bind a tokenizer")
	}
	desc := model.Descriptor()
	t.Logf("QUAL descriptor id=%s kind=%s vocab=%d hidden=%d layers=%d ctx=%d", desc.ID, desc.Kind, desc.VocabularySize, desc.HiddenSize, desc.Layers, descContextLimit(desc))

	runPass := func(label string, alloc *generation.KVBlockAllocator) (map[string]string, map[string]string) {
		gen, err := NewGGUFGenerator(model, model.Tokenizer(), GGUFGeneratorOptions{
			Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 512, MaxNewTokens: 16, MaxTotalTokens: 2048},
			Sampling:       defaultSampling(),
			MaxNewTokens:   12,
			BlockAllocator: alloc,
		})
		if err != nil {
			t.Fatalf("%s NewGGUFGenerator: %v", label, err)
		}
		defer gen.Close()
		outputs := map[string]string{}
		firstTokens := map[string]string{}
		for _, qp := range qualPrompts {
			res, err := gen.Generate(context.Background(), qp.prompt)
			if err != nil {
				t.Fatalf("%s generate %q: %v", label, qp.prompt, err)
			}
			t.Logf("QUAL %s prompt=%q output=%q tokens=%v", label, qp.prompt, res.Text, res.GeneratedIDs)
			if !strings.Contains(strings.ToLower(res.Text), qp.contains) {
				t.Fatalf("%s prompt %q: output %q does not contain %q (quality check)", label, qp.prompt, res.Text, qp.contains)
			}
			outputs[qp.prompt] = res.Text
			if len(res.GeneratedIDs) > 0 {
				if decoded, derr := model.Tokenizer().Decode(context.Background(), res.GeneratedIDs[:1]); derr == nil {
					firstTokens[qp.prompt] = decoded
				}
			}
		}
		return outputs, firstTokens
	}

	legacyOutputs, legacyFirsts := runPass("legacy", nil)

	alloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 16, MaxBlocks: 8192}, nil)
	defer alloc.Close()
	blockOutputs, _ := runPass("block", alloc)
	for prompt, want := range legacyOutputs {
		if blockOutputs[prompt] != want {
			t.Fatalf("block-mode output for %q differs from legacy: block=%q legacy=%q", prompt, blockOutputs[prompt], want)
		}
	}

	// Paritas dengan runtime referensi terpin (golden greedy dari ollama)
	// dalam toleransi terdeklarasi: token pertama sama pada minimal 3
	// dari 4 prompt. Kesetaraan awalan penuh lintas kernel Q4_0 tidak
	// disyaratkan: akumulasi packed/f64 GoTorch vs kernel llama.cpp
	// terukur memutar argmax pada token dekat-tie (dense dan packed
	// GoTorch identik satu sama lain; lihat audit §10).
	matches := 0
	for _, qp := range qualPrompts {
		first := legacyFirsts[qp.prompt]
		match := first != "" && strings.HasPrefix(qp.golden, first)
		if match {
			matches++
		}
		t.Logf("QUAL parity prompt=%q first_token=%q match=%v got=%q golden=%q", qp.prompt, first, match, legacyOutputs[qp.prompt], qp.golden)
	}
	if matches < 3 {
		t.Fatalf("first-token agreement %d/4, want >=3 (declared tolerance)", matches)
	}
}

// TestGGUFRealCheckpointStageTiming mengukur fase-fase checkpoint nyata
// satu per satu (parse, load/bind, tokenize+prefill+1 decode token, close)
// dengan log per tahap, untuk lokalisasi biaya runtime nyata (T30.4/T30.5).
// Env-gated sama seperti kualifikasi penuh; maxNew=1 menjaga waktu jalan
// tetap terukur bahkan pada jalur eager Pure Go.
func TestGGUFRealCheckpointStageTiming(t *testing.T) {
	path := os.Getenv("GOTORCH_GGUF_QUAL_PATH")
	if path == "" {
		t.Skip("GOTORCH_GGUF_QUAL_PATH is not set")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("checkpoint not available: %v", err)
	}
	ctx := context.Background()

	start := time.Now()
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	t.Logf("STAGE parse=%s", time.Since(start))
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
	loadOpts := LoadOptions{DType: "F32"}
	if os.Getenv("GOTORCH_GGUF_PACKED") != "" {
		loadOpts.PackedWeights = true
		t.Logf("STAGE packed=true")
	}
	loader, err := NewGGUFModelLoader(art, file, loadOpts)
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	loadStart := time.Now()
	model, err := loader.Load(ctx)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	t.Logf("STAGE load_bind=%s", time.Since(loadStart))

	gen, err := NewGGUFGenerator(model, model.Tokenizer(), GGUFGeneratorOptions{
		Limits:       TextLimits{MaxBatchSize: 1, MaxPromptTokens: 512, MaxNewTokens: 4, MaxTotalTokens: 2048},
		Sampling:     defaultSampling(),
		MaxNewTokens: 1,
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	genStart := time.Now()
	res, err := gen.Generate(ctx, "The capital of France is")
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	t.Logf("STAGE tokenize_prefill_decode1=%s output=%q ids=%v", time.Since(genStart), res.Text, res.GeneratedIDs)
	_ = gen.Close()

	closeStart := time.Now()
	if err := model.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	t.Logf("STAGE close=%s", time.Since(closeStart))
}
