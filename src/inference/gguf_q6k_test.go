package inference

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// q6KUniformBlock membangun satu blok Q6_K seragam yang terhitung tangan:
// semua kode = 40 sehingga (40-32)=8, semua skala sub-blok = 1, dan
// d = 0.5 (bit 0x3800), sehingga seluruh 256 nilai hasil dekode = 4.0.
//
// Susunan byte per rumus pemaketan Q6_K: byte ql menampung nibble rendah
// satu posisi dan nibble tinggi posisi lain (0x88), byte qh menampung
// dua bit tertinggi empat posisi (0xAA).
func q6KUniformBlock() []byte {
	block := make([]byte, 210)
	for i := 0; i < 128; i++ {
		block[i] = 0x88
	}
	for i := 128; i < 192; i++ {
		block[i] = 0xAA
	}
	for i := 192; i < 208; i++ {
		block[i] = 0x01
	}
	binary.LittleEndian.PutUint16(block[208:210], 0x3800)
	return block
}

func q6KDownPayload(blocks int) []byte {
	uniform := q6KUniformBlock()
	out := make([]byte, 0, blocks*210)
	for i := 0; i < blocks; i++ {
		out = append(out, uniform...)
	}
	return out
}

// buildQ6KStyleGGUFInter adalah fixture bergaya qwen2 (mengikuti
// buildQwen2StyleGGUF) dengan ffn_down bertipe Q6_K sebanyak downBlocks
// blok seragam, sehingga satu-satunya tipe yang semula tidak terdekode di
// file ini adalah Q6_K. Total elemen ffn_down harus downBlocks*256 dengan
// hidden=4, jadi inter harus downBlocks*64.
func buildQ6KStyleGGUFInter(t *testing.T, inter, downBlocks int) []byte {
	t.Helper()
	b := newGGUFBuilder()
	const (
		vocab  = 8
		hidden = 4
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
	metaU32("qwen2.feed_forward_length", uint32(inter))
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
	b.addTensor("blk.0.ffn_gate.weight", []uint64{hidden, uint64(inter)}, interop.GGMLTypeF32, fill(hidden*inter, 0x2a))
	b.addTensor("blk.0.ffn_up.weight", []uint64{hidden, uint64(inter)}, interop.GGMLTypeF32, fill(hidden*inter, 0x2b))
	b.addTensor("blk.0.ffn_down.weight", []uint64{uint64(inter), hidden}, interop.GGMLTypeQ6_K, q6KDownPayload(downBlocks))
	return b.build()
}

func buildQ6KStyleGGUF(t *testing.T) []byte {
	t.Helper()
	return buildQ6KStyleGGUFInter(t, 64, 1)
}

// writeQ6KFixture menulis fixture ke direktori temp test dan mengembalikan
// path serta artefak model yang dibangun dari parser yang sama.
func writeQ6KFixture(t *testing.T, inter, downBlocks int) (string, *ModelArtifact) {
	t.Helper()
	data := buildQ6KStyleGGUFInter(t, inter, downBlocks)
	path := filepath.Join(t.TempDir(), "q6kstyle.gguf")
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
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: info.Type.String()})
	}
	return path, &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
}

func loadQ6KFixture(t *testing.T, inter, downBlocks int, opts LoadOptions) LoadedModel {
	t.Helper()
	path, art := writeQ6KFixture(t, inter, downBlocks)
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	loader, err := NewGGUFModelLoader(art, file, opts)
	if err != nil {
		_ = file.Close()
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		_ = file.Close()
		t.Fatalf("Load: %v", err)
	}
	return model
}

func q6KDownProjector(t *testing.T, model LoadedModel) transformer.Projector {
	t.Helper()
	gm, ok := model.(*ggufLoadedModel)
	if !ok {
		t.Fatalf("model concrete type %T, want *ggufLoadedModel", model)
	}
	swi, ok := gm.model.Blocks[0].FeedForwardModule.(*transformer.SwiGLU)
	if !ok {
		t.Fatalf("feed-forward type %T, want *transformer.SwiGLU", gm.model.Blocks[0].FeedForwardModule)
	}
	return swi.Down
}

func generateOnModel(t *testing.T, model LoadedModel, ctx context.Context) []int64 {
	t.Helper()
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 3, MaxTotalTokens: 32},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	defer gen.Close()
	result, err := gen.GenerateIDs(ctx, []int64{1, 2, 3})
	if err != nil {
		t.Fatalf("GenerateIDs: %v", err)
	}
	return result.GeneratedIDs
}

func idsEqual(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestGGUFLoadQ6KReferenceForward membuktikan file dengan tensor Q6_K kini
// dapat dimuat dan dieksekusi lewat jalur dense (dekuantisasi referensi
// T36.1). Ini bukti level executable pada manifest; eksekusi packed
// langsung adalah pekerjaan T36.2, bukan dibuktikan di sini.
func TestGGUFLoadQ6KReferenceForward(t *testing.T) {
	data := buildQ6KStyleGGUF(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "q6kstyle.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write fixture: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()

	down, err := file.TensorFloat32("blk.0.ffn_down.weight")
	if err != nil {
		t.Fatalf("TensorFloat32 Q6_K: %v", err)
	}
	if len(down) != 256 {
		t.Fatalf("ffn_down terdekode %d nilai want 256", len(down))
	}
	for i, v := range down {
		if v != 4.0 {
			t.Fatalf("ffn_down[%d] = %v want 4.0 (blok seragam)", i, v)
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
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load file Q6_K: %v", err)
	}
	defer model.Close(context.Background())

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

// TestGGUFLoadQ6KPackedWeightsMatchesDense membuktikan binding packed
// langsung (T36.2): dengan PackedWeights, proyeksi Q6_K terikat sebagai
// nn.PackedLinear bertipe Q6_K yang memegang byte packed mentah (bukan
// parameter F32), dan hasil generate identik dengan jalur dense pada
// fixture yang sama. Backend yang terpilih dapat diperiksa pemanggil
// lewat tipe modul proyektor dan PackedType().
func TestGGUFLoadQ6KPackedWeightsMatchesDense(t *testing.T) {
	// inter=256: panjang baris ffn_down (256) habis dibagi blok Q6_K,
	// sedangkan fixture inter=64 pada uji referensi T36.1 hanya sah untuk
	// dekode datar dan dengan benar tidak eligible untuk binding packed.
	dense := loadQ6KFixture(t, 256, 4, LoadOptions{DType: "F32"})
	defer dense.Close(context.Background())
	if _, ok := q6KDownProjector(t, dense).(*nn.Linear); !ok {
		t.Fatalf("dense down projector = %T, want *nn.Linear", q6KDownProjector(t, dense))
	}
	denseIDs := generateOnModel(t, dense, context.Background())

	packed := loadQ6KFixture(t, 256, 4, LoadOptions{DType: "F32", PackedWeights: true})
	defer packed.Close(context.Background())
	proj, ok := q6KDownProjector(t, packed).(*nn.PackedLinear)
	if !ok {
		t.Fatalf("packed down projector = %T, want *nn.PackedLinear", q6KDownProjector(t, packed))
	}
	if proj.PackedType() != compute.PackedGGMLQ6_K {
		t.Fatalf("PackedType = %v want Q6_K", proj.PackedType())
	}
	packedBytes := proj.PackedBytes()
	wantPacked := q6KDownPayload(4)
	if len(packedBytes) != len(wantPacked) {
		t.Fatalf("packed bytes %d want %d (blok mentah, tanpa salinan F32)", len(packedBytes), len(wantPacked))
	}
	for i := range wantPacked {
		if packedBytes[i] != wantPacked[i] {
			t.Fatalf("packed byte %d berbeda dari blok sumber", i)
		}
	}

	packedIDs := generateOnModel(t, packed, context.Background())
	if !idsEqual(packedIDs, denseIDs) {
		t.Fatalf("packed IDs %v != dense IDs %v", packedIDs, denseIDs)
	}
	// Eksekusi berulang pada model packed yang sama tetap identik.
	again := generateOnModel(t, packed, context.Background())
	if !idsEqual(again, packedIDs) {
		t.Fatalf("generate ulang %v != %v", again, packedIDs)
	}
}

// TestGGUFQ6KPackedRowFallbackDense: tensor Q6_K yang panjang barisnya
// tidak habis dibagi 256 (di sini 128, total tetap kelipatan 256) tidak
// boleh diikat packed dan tidak boleh menggagalkan load; ia jatuh ke
// jalur dense eksplisit.
func TestGGUFQ6KPackedRowFallbackDense(t *testing.T) {
	model := loadQ6KFixture(t, 128, 2, LoadOptions{DType: "F32", PackedWeights: true})
	defer model.Close(context.Background())
	if _, ok := q6KDownProjector(t, model).(*nn.Linear); !ok {
		t.Fatalf("down projector = %T, want *nn.Linear (fallback dense)", q6KDownProjector(t, model))
	}
	ids := generateOnModel(t, model, context.Background())
	if len(ids) != 3 {
		t.Fatalf("generated %d tokens, want 3", len(ids))
	}
}

// TestGGUFQ6KPackedConcurrentCancelReuse membuktikan satu model packed
// Q6_K melayani generate konkuren dengan hasil sama seperti sekuensial,
// dan konteks yang sudah dibatalkan menghasilkan error (pembatalan
// dihormati pada batas langkah generate; kernel packed sendiri tidak
// menerima context pada kontraknya, sama seperti enam tipe lama).
func TestGGUFQ6KPackedConcurrentCancelReuse(t *testing.T) {
	model := loadQ6KFixture(t, 256, 4, LoadOptions{DType: "F32", PackedWeights: true})
	defer model.Close(context.Background())
	if _, ok := q6KDownProjector(t, model).(*nn.PackedLinear); !ok {
		t.Fatalf("down projector = %T, want *nn.PackedLinear", q6KDownProjector(t, model))
	}

	seq := generateOnModel(t, model, context.Background())

	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 3, MaxTotalTokens: 32},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	defer gen.Close()

	const workers = 4
	results := make([][]int64, workers)
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(slot int) {
			defer wg.Done()
			res, err := gen.GenerateIDs(context.Background(), []int64{1, 2, 3})
			if err != nil {
				errs[slot] = err
				return
			}
			results[slot] = res.GeneratedIDs
		}(w)
	}
	wg.Wait()
	for w := 0; w < workers; w++ {
		if errs[w] != nil {
			t.Fatalf("worker %d: %v", w, errs[w])
		}
		if !idsEqual(results[w], seq) {
			t.Fatalf("worker %d IDs %v != sekuensial %v", w, results[w], seq)
		}
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := gen.GenerateIDs(ctx, []int64{1, 2, 3}); err == nil {
		t.Fatal("GenerateIDs dengan konteks terbatal harus gagal")
	}
	// Generator/model yang sehat tetap dapat dipakai setelah cancel di atas
	// (sesi yang gagal tidak merusak sesi lain pada generator yang sama
	// untuk panggilan berikutnya yang tidak dibatalkan adalah perilaku
	// generator eksisting; di sini cukup buktikan tidak panic dan model
	// masih dapat ditutup bersih oleh defer).
}

// TestGGUFTensorSourcePackedQ6K membuktikan jalur sumber-tensor memakai
// decoder packed yang sama semantiknya: MatVecPackedFloat32 melaporkan
// usedPacked=true untuk Q6_K dan hasilnya persis dot manual atas nilai
// TensorFloat32 (jalur referensi interop).
func TestGGUFTensorSourcePackedQ6K(t *testing.T) {
	path, _ := writeQ6KFixture(t, 256, 4)
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()
	info, ok := file.Tensor("blk.0.ffn_down.weight")
	if !ok {
		t.Fatal("tensor ffn_down tidak ditemukan")
	}
	dims := make([]int64, len(info.Dimensions))
	for i, d := range info.Dimensions {
		dims[i] = int64(d)
	}
	src, err := NewGGUFTensorSource(file, TensorInfo{
		Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: info.Type.String(),
	})
	if err != nil {
		t.Fatalf("NewGGUFTensorSource: %v", err)
	}
	input := make([]float32, 256)
	var wantSum float64
	for i := range input {
		input[i] = float32((i%9)-4) * 0.5
		wantSum += float64(input[i]) * 4.0 // semua nilai dekode = 4.0
	}
	out, usedPacked, err := src.MatVecPackedFloat32(context.Background(), input)
	if err != nil {
		t.Fatalf("MatVecPackedFloat32 Q6_K: %v", err)
	}
	if !usedPacked {
		t.Fatal("MatVecPackedFloat32 harus memakai jalur packed untuk Q6_K")
	}
	if len(out) != 4 {
		t.Fatalf("output %d nilai want 4", len(out))
	}
	for i, v := range out {
		if v != float32(wantSum) {
			t.Fatalf("baris %d: got %v want %v", i, v, float32(wantSum))
		}
	}
}

// TestPackedLinearQ6KMatchesInteropReference adalah diferensial
// lintas-paket sejati untuk jalur packed T36.2: nn.PackedLinear (compute)
// vs dekuantisasi penuh interop atas payload Q6_K acak ber-seed.
// Toleransi terdeklarasi: |selisih| <= 1e-9 (akumulasi float64 sekuensial
// yang sama; hasil aktual persis 0).
func TestPackedLinearQ6KMatchesInteropReference(t *testing.T) {
	rng := rand.New(rand.NewSource(4242))
	makeRow := func() []byte {
		block := make([]byte, 210)
		if _, err := rng.Read(block); err != nil {
			t.Fatalf("rng: %v", err)
		}
		binary.LittleEndian.PutUint16(block[208:210], 0x3800) // d=0.5
		return block
	}
	payload := append(makeRow(), makeRow()...)
	reference, err := interop.DequantizeGGMLTensor(interop.GGMLTypeQ6_K, payload, 512)
	if err != nil {
		t.Fatal(err)
	}
	layer, err := nn.NewPackedLinear("packedq6k", nn.PackedLinearConfig{
		In: 256, Out: 2, Type: compute.PackedGGMLQ6_K, Packed: payload, DType: dtype.Float64,
	})
	if err != nil {
		t.Fatalf("NewPackedLinear Q6_K: %v", err)
	}
	defer layer.Close()

	inputValues := make([]float64, 256)
	for i := range inputValues {
		inputValues[i] = float64(i%9-4) * 0.25
	}
	inputTensor, err := tensor.From(inputValues, 1, 256)
	if err != nil {
		t.Fatal(err)
	}
	tape := autograd.NewTape()
	defer tape.Close()
	nnCtx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		t.Fatal(err)
	}
	inputVar, err := tape.NewVariable(inputTensor, false)
	_ = inputTensor.Close()
	if err != nil {
		t.Fatal(err)
	}
	outVar, err := layer.Forward(nnCtx, inputVar)
	if err != nil {
		t.Fatalf("PackedLinear Q6_K Forward: %v", err)
	}
	outTensor, err := outVar.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer outTensor.Close()
	got, err := tensor.Read[float64](outTensor)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("output len=%d want 2", len(got))
	}
	for row := 0; row < 2; row++ {
		var want float64
		for i := 0; i < 256; i++ {
			want += inputValues[i] * float64(reference[row*256+i])
		}
		if diff := math.Abs(got[row] - want); diff > 1e-9 {
			t.Fatalf("row %d got=%v want=%v diff=%v", row, got[row], want, diff)
		}
	}
}

// TestPackedEmbeddingQ6K: lookup embedding packed Q6_K mengembalikan
// baris terdekode yang benar untuk dua token (blok seragam = 4.0).
func TestPackedEmbeddingQ6K(t *testing.T) {
	payload := append(q6KUniformBlock(), q6KUniformBlock()...)
	emb, err := nn.NewPackedEmbedding("embedding", nn.PackedEmbeddingConfig{
		Vocab: 2, Dim: 256, Type: compute.PackedGGMLQ6_K, Packed: payload, DType: dtype.Float64,
	})
	if err != nil {
		t.Fatalf("NewPackedEmbedding Q6_K: %v", err)
	}
	defer emb.Close()

	tokensTensor, err := tensor.From([]int64{1, 0}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	tape := autograd.NewTape()
	defer tape.Close()
	nnCtx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		t.Fatal(err)
	}
	tokensVar, err := tape.NewVariable(tokensTensor, false)
	_ = tokensTensor.Close()
	if err != nil {
		t.Fatal(err)
	}
	outVar, err := emb.Forward(nnCtx, tokensVar)
	if err != nil {
		t.Fatalf("PackedEmbedding Q6_K Forward: %v", err)
	}
	outTensor, err := outVar.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer outTensor.Close()
	got, err := tensor.Read[float64](outTensor)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 512 {
		t.Fatalf("output len=%d want 512", len(got))
	}
	for i, v := range got {
		if v != 4.0 {
			t.Fatalf("posisi %d: got %v want 4.0", i, v)
		}
	}
}

// t36Q6KCheckpointSHA256 adalah pin fixture terpilih T36.0 §5.4
// (qwen2.5-0.5b-instruct-q6_k.gguf @9217f5db, Apache-2.0).
const t36Q6KCheckpointSHA256 = "2f82233630c349ccf6b8daccf48f9a7865713d9f08a2eadfa456cebe9b97c7f5"

// TestGGUFRealQ6KPackedBindSmoke adalah smoke env-gated pada checkpoint
// Q6_K nyata terpin: seluruh tipe tensor harus subset {F32,Q8_0,Q6_K},
// load dengan PackedWeights harus mengikat proyeksi Q6_K sebagai
// PackedLinear Q6_K, dan satu langkah generate harus berhasil. Kualifikasi
// penuh (timing terpisah, golden runtime independen, benchmark) adalah
// pekerjaan T36.4; tes ini hanya membuktikan binding binernya bekerja
// pada berkas nyata. Jalankan dengan:
//
//	GOTORCH_T36_Q6K_PATH=<path> go test ./src/inference/ -run TestGGUFRealQ6KPackedBindSmoke -v -count=1 -timeout 30m
func TestGGUFRealQ6KPackedBindSmoke(t *testing.T) {
	path := os.Getenv("GOTORCH_T36_Q6K_PATH")
	if path == "" {
		t.Skip("GOTORCH_T36_Q6K_PATH is not set; real Q6_K packed smoke is opt-in (T36.2)")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("checkpoint not available at %s: %v", path, err)
	}
	if got := sha256FileHex(t, path); got != t36Q6KCheckpointSHA256 {
		t.Fatalf("checkpoint SHA256 = %s want pinned %s", got, t36Q6KCheckpointSHA256)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()
	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	q6kTensors := 0
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		switch info.Type.String() {
		case "F32", "Q8_0", "Q6_K":
		default:
			t.Fatalf("tensor %q bertipe tak terduga %s pada fixture Q6_K", name, info.Type.String())
		}
		if info.Type == interop.GGMLTypeQ6_K {
			q6kTensors++
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: info.Type.String()})
	}
	if q6kTensors != 24 {
		t.Fatalf("tensor Q6_K = %d want 24 (sensus T36.0)", q6kTensors)
	}
	realArt := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(realArt, file, LoadOptions{DType: "F32", PackedWeights: true})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load packed Q6_K nyata: %v", err)
	}
	defer model.Close(context.Background())
	if model.Tokenizer() == nil {
		t.Fatal("checkpoint nyata harus mengikat tokenizer")
	}
	gm := model.(*ggufLoadedModel)
	packedDowns := 0
	for i, block := range gm.model.Blocks {
		swi, ok := block.FeedForwardModule.(*transformer.SwiGLU)
		if !ok {
			t.Fatalf("block %d feed-forward %T", i, block.FeedForwardModule)
		}
		if pl, ok := swi.Down.(*nn.PackedLinear); ok && pl.PackedType() == compute.PackedGGMLQ6_K {
			packedDowns++
		}
	}
	if packedDowns != q6kTensors {
		t.Fatalf("ffn_down packed Q6_K terikat %d want %d (semua tensor Q6_K)", packedDowns, q6kTensors)
	}
	ids := generateOnModel(t, model, context.Background())
	if len(ids) == 0 {
		t.Fatal("generate pada checkpoint nyata menghasilkan nol token")
	}
	t.Logf("Q6KSMOKE packedDowns=%d generatedIDs=%v", packedDowns, ids)
}

// sumPackedProjectorBytes menjumlahkan byte packed resident semua
// PackedLinear yang terikat pada proyektor blok model (q/k/v/output dan
// ffn gate/up/down), beserta ekuivalen F32-nya (elemen*4). LM head tied
// tidak memiliki proyektor terpisah dan tidak dihitung; head untied tidak
// terekspos untuk traversal sehingga juga tidak dihitung (fixture uji
// T36 memakai head tied).
func sumPackedProjectorBytes(model LoadedModel) (packed int64, count int, denseEquiv int64) {
	gm, ok := model.(*ggufLoadedModel)
	if !ok {
		return 0, 0, 0
	}
	add := func(p transformer.Projector) {
		if pl, ok := p.(*nn.PackedLinear); ok {
			packed += int64(len(pl.PackedBytes()))
			count++
			denseEquiv += pl.InputDim() * pl.OutputDim() * 4
		}
	}
	for _, block := range gm.model.Blocks {
		if block.Attention != nil {
			add(block.Attention.Query)
			add(block.Attention.Key)
			add(block.Attention.Value)
			add(block.Attention.Output)
		}
		if swi, ok := block.FeedForwardModule.(*transformer.SwiGLU); ok {
			add(swi.Gate)
			add(swi.Up)
			add(swi.Down)
		}
	}
	return packed, count, denseEquiv
}

// TestPackedQ6KSpecialValuesMatchInterop: nilai khusus skala super-blok
// (Inf/-Inf/NaN/-0/subnormal/maks finite) harus identik kelasnya antara
// decoder compute (jalur packed) dan decoder referensi interop.
// Toleransi terdeklarasi T36.3: bitwise untuk finite, sama-sama-NaN untuk
// NaN (payload/sign tidak diasertakan).
func TestPackedQ6KSpecialValuesMatchInterop(t *testing.T) {
	rng := rand.New(rand.NewSource(999))
	dSpecial := []uint16{0x7C00, 0xFC00, 0x7E00, 0x8000, 0x0001, 0x03FF, 0x7BFF, 0x3800}
	eq := func(a, b float32) bool {
		if math.IsNaN(float64(a)) || math.IsNaN(float64(b)) {
			return math.IsNaN(float64(a)) && math.IsNaN(float64(b))
		}
		return math.Float32bits(a) == math.Float32bits(b)
	}
	for iter := 0; iter < 48; iter++ {
		block := make([]byte, 210)
		if _, err := rng.Read(block); err != nil {
			t.Fatalf("rng: %v", err)
		}
		dBits := dSpecial[iter%len(dSpecial)]
		binary.LittleEndian.PutUint16(block[208:210], dBits)
		want, err := interop.DequantizeGGMLTensor(interop.GGMLTypeQ6_K, block, 256)
		if err != nil {
			t.Fatalf("iter %d interop: %v", iter, err)
		}
		got, err := compute.DecodePackedRow(compute.PackedGGMLQ6_K, block, 256)
		if err != nil {
			t.Fatalf("iter %d compute: %v", iter, err)
		}
		for i := range want {
			if !eq(got[i], want[i]) {
				t.Fatalf("iter %d dBits=%#x posisi %d: packed %v referensi %v", iter, dBits, i, got[i], want[i])
			}
		}
	}
}

// buildQ6KMalformedGGUF membangun berkas minimal untuk uji penolakan
// metadata T36.3 (parser saja, bukan model lengkap).
func buildQ6KMalformedGGUF(t *testing.T, name string, dims []uint64, typ interop.GGMLType, payload []byte) []byte {
	t.Helper()
	b := newGGUFBuilder()
	b.addMetadata("general.architecture", interop.GGUFValueString, func() { b.writeString("qwen2") })
	b.addMetadata("general.alignment", interop.GGUFValueUint32, func() { b.writeU32(32) })
	b.addTensor(name, dims, typ, payload)
	return b.build()
}

// TestGGUFQ6KMalformedMetadataRejected: metadata Q6_K yang elemennya
// bukan kelipatan 256 dan tipe tak dikenal harus ditolak parser dengan
// konteks nama tensor; berkas valid yang terpotong juga ditolak.
func TestGGUFQ6KMalformedMetadataRejected(t *testing.T) {
	writeTmp := func(name string, data []byte) string {
		path := filepath.Join(t.TempDir(), name)
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
		return path
	}

	badElems := buildQ6KMalformedGGUF(t, "bad.weight", []uint64{100, 4}, interop.GGMLTypeQ6_K, make([]byte, 420))
	_, err := interop.ParseGGUFFile(writeTmp("bad_elems.gguf", badElems), interop.DefaultGGUFLimits())
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("elemen bukan kelipatan 256: err = %v want ErrInvalidArgument", err)
	}

	unknown := buildQ6KMalformedGGUF(t, "mystery.weight", []uint64{4}, interop.GGMLType(99), make([]byte, 16))
	if _, err := interop.ParseGGUFFile(writeTmp("unknown.gguf", unknown), interop.DefaultGGUFLimits()); err == nil {
		t.Fatal("tipe tak dikenal harus ditolak parser")
	} else {
		t.Logf("unknown type err = %v", err)
	}

	valid := buildQ6KStyleGGUF(t)
	truncated := valid[:len(valid)-16]
	if _, err := interop.ParseGGUFFile(writeTmp("truncated.gguf", truncated), interop.DefaultGGUFLimits()); err == nil {
		t.Fatal("berkas terpotong harus ditolak parser")
	} else {
		t.Logf("truncated err = %v", err)
	}
}

// TestGGUFQ6KPackedResidentAccounting (sintetis, selalu jalan):
// resident packed proyektor terikat tepat sama dengan byte payload sumber
// dan lebih kecil dari ekuivalen F32-nya.
func TestGGUFQ6KPackedResidentAccounting(t *testing.T) {
	packedModel := loadQ6KFixture(t, 256, 4, LoadOptions{DType: "F32", PackedWeights: true})
	defer packedModel.Close(context.Background())
	packedBytes, count, denseEquiv := sumPackedProjectorBytes(packedModel)
	if count != 1 {
		t.Fatalf("packed projector count=%d want 1 (hanya ffn_down Q6_K)", count)
	}
	if packedBytes != 840 {
		t.Fatalf("packed resident=%d want 840 (4 blok x 210)", packedBytes)
	}
	if denseEquiv != 4096 {
		t.Fatalf("ekuivalen F32=%d want 4096 (1024 elemen x 4)", denseEquiv)
	}
	if packedBytes >= denseEquiv {
		t.Fatalf("packed %d harus < ekuivalen F32 %d", packedBytes, denseEquiv)
	}

	denseModel := loadQ6KFixture(t, 256, 4, LoadOptions{DType: "F32"})
	defer denseModel.Close(context.Background())
	if _, c, _ := sumPackedProjectorBytes(denseModel); c != 0 {
		t.Fatalf("dense model packed count=%d want 0", c)
	}
}

// TestGGUFRealQ6KMemoryMeasurement adalah pengukuran env-gated T36.3 pada
// checkpoint nyata terpin: ia mencatat (t.Logf) payload per tipe dari
// parser, resident packed terikat, ekuivalen F32 aritmetik, RSS delta
// best-effort (storage.ResidentBytes), heap, dan alokasi per request
// generate. Ia hanya mengassertkan hubungan deterministik (jumlah
// resident, ketimpangan terhadap ekuivalen F32); angka RSS/alokasi
// bersifat observasional dan dicatat di audit T36.3.
func TestGGUFRealQ6KMemoryMeasurement(t *testing.T) {
	path := os.Getenv("GOTORCH_T36_Q6K_PATH")
	if path == "" {
		t.Skip("GOTORCH_T36_Q6K_PATH is not set; real Q6_K memory measurement is opt-in (T36.3)")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("checkpoint not available at %s: %v", path, err)
	}
	if got := sha256FileHex(t, path); got != t36Q6KCheckpointSHA256 {
		t.Fatalf("checkpoint SHA256 = %s want pinned %s", got, t36Q6KCheckpointSHA256)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()
	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	payloadByType := map[string]int64{}
	elemsByType := map[string]int64{}
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		tn := info.Type.String()
		payloadByType[tn] += info.ByteSize
		elemsByType[tn] += info.Elements
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: tn})
	}

	runtime.GC()
	rssBefore, rssBeforeErr := storage.ResidentBytes()
	var msBefore runtime.MemStats
	runtime.ReadMemStats(&msBefore)

	loader, err := NewGGUFModelLoader(&ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}, file,
		LoadOptions{DType: "F32", PackedWeights: true})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load packed nyata: %v", err)
	}
	defer model.Close(context.Background())

	runtime.GC()
	rssAfter, rssAfterErr := storage.ResidentBytes()
	var msAfter runtime.MemStats
	runtime.ReadMemStats(&msAfter)

	packedBytes, count, denseEquiv := sumPackedProjectorBytes(model)
	if count == 0 {
		t.Fatal("tidak ada proyektor packed terikat pada model nyata")
	}
	// Seluruh tensor Q6_K pada file ini adalah ffn_down yang terikat packed,
	// jadi resident packed sekurang-kurangnya payload Q6_K file.
	if packedBytes < payloadByType["Q6_K"] {
		t.Fatalf("packed resident %d < payload Q6_K file %d", packedBytes, payloadByType["Q6_K"])
	}
	if packedBytes >= denseEquiv {
		t.Fatalf("packed resident %d harus < ekuivalen F32 %d", packedBytes, denseEquiv)
	}

	// Byte parameter dense yang benar-benar terikat (embedding tied dst):
	// jumlah elemen * 4 (dtype target F32 pada load ini).
	gm := model.(*ggufLoadedModel)
	var denseParamBytes int64
	for _, named := range gm.model.Parameters() {
		v := named.Parameter.Value()
		if v == nil {
			continue
		}
		meta, err := v.Metadata()
		if err != nil {
			continue
		}
		n := int64(1)
		for _, d := range meta.Shape().Dims() {
			n *= d
		}
		denseParamBytes += n * 4
	}
	t.Logf("MEMQ6K denseParamBytes=%d", denseParamBytes)

	// Request pertama adalah warmup (konstruksi generator, jalur lazy);
	// pengukuran alokasi request steady-state memakai request kedua.
	_ = generateOnModel(t, model, context.Background())
	runtime.GC()
	var msReqBefore runtime.MemStats
	runtime.ReadMemStats(&msReqBefore)
	ids := generateOnModel(t, model, context.Background())
	var msReqAfter runtime.MemStats
	runtime.ReadMemStats(&msReqAfter)

	rssDelta := int64(-1)
	if rssBeforeErr == nil && rssAfterErr == nil {
		rssDelta = rssAfter - rssBefore
	}
	t.Logf("MEMQ6K fileBytes=%d payloadByType=%v elemsByType=%v", mustStatSize(t, path), payloadByType, elemsByType)
	t.Logf("MEMQ6K packedProjectors=%d packedResidentBytes=%d denseF32EquivBytes=%d", count, packedBytes, denseEquiv)
	t.Logf("MEMQ6K rssBefore=%d rssAfterLoad=%d rssDelta=%d rssErr=(%v,%v)", rssBefore, rssAfter, rssDelta, rssBeforeErr, rssAfterErr)
	t.Logf("MEMQ6K heapAllocAfterLoad=%d sysAfterLoad=%d totalAllocDeltaLoad=%d mallocsDeltaLoad=%d",
		msAfter.HeapAlloc, msAfter.Sys, msAfter.TotalAlloc-msBefore.TotalAlloc, msAfter.Mallocs-msBefore.Mallocs)
	nTok := uint64(len(ids))
	if nTok == 0 {
		nTok = 1
	}
	t.Logf("MEMQ6K request generatedIDs=%v totalAllocDeltaRequest=%d perTokenAlloc=%d mallocsDeltaRequest=%d",
		ids, msReqAfter.TotalAlloc-msReqBefore.TotalAlloc,
		(msReqAfter.TotalAlloc-msReqBefore.TotalAlloc)/nTok, msReqAfter.Mallocs-msReqBefore.Mallocs)
}

func mustStatSize(t *testing.T, path string) int64 {
	t.Helper()
	st, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat: %v", err)
	}
	return st.Size()
}

// TestGGUFLoadQ6KBudgetPacked membuktikan admission budget pada load
// packed Q6_K: budget kecil menolak dengan ErrMemoryLimit dan reservasi
// kembali bersih; budget cukup ter-reserve (mapped = ukuran file) dan
// terlepas saat Close.
func TestGGUFLoadQ6KBudgetPacked(t *testing.T) {
	path, art := writeQ6KFixture(t, 256, 4)
	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	tight, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          8,
		MappedVirtualBytes: 1 << 30,
	}})
	if err != nil {
		t.Fatal(err)
	}
	_, err = LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(),
		LoadOptions{DType: "F32", PackedWeights: true, Budget: tight}, true)
	if !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("load budget kecil err=%v want ErrMemoryLimit", err)
	}
	if usage := tight.Stats().Usage; usage.HeapBytes != 0 || usage.MappedVirtualBytes != 0 {
		t.Fatalf("budget setelah load gagal tidak bersih: %+v", usage)
	}

	// Budget mapped kecil juga menolak load packed sebelum binding selesai,
	// dan reservasi heap yang sempat diambil kembali nol.
	mappedTight, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          1 << 30,
		MappedVirtualBytes: 8,
	}})
	if err != nil {
		t.Fatal(err)
	}
	_, err = LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(),
		LoadOptions{DType: "F32", PackedWeights: true, Budget: mappedTight}, true)
	if !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("load mapped kecil err=%v want ErrMemoryLimit", err)
	}
	if usage := mappedTight.Stats().Usage; usage.HeapBytes != 0 || usage.MappedVirtualBytes != 0 {
		t.Fatalf("budget mapped setelah load gagal tidak bersih: %+v", usage)
	}

	ample, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          1 << 30,
		MappedVirtualBytes: 1 << 30,
	}})
	if err != nil {
		t.Fatal(err)
	}
	model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(),
		LoadOptions{DType: "F32", PackedWeights: true, Budget: ample}, true)
	if err != nil {
		t.Fatalf("load packed Q6_K budget cukup: %v", err)
	}
	usage := ample.Stats().Usage
	if usage.MappedVirtualBytes != st.Size() {
		t.Fatalf("mapped usage=%d want ukuran file %d", usage.MappedVirtualBytes, st.Size())
	}
	if usage.HeapBytes <= 0 {
		t.Fatalf("heap usage=%d want > 0", usage.HeapBytes)
	}
	if _, ok := q6KDownProjector(t, model).(*nn.PackedLinear); !ok {
		t.Fatalf("down projector = %T, want *nn.PackedLinear pada load budget", q6KDownProjector(t, model))
	}
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if usage := ample.Stats().Usage; usage.HeapBytes != 0 || usage.MappedVirtualBytes != 0 {
		t.Fatalf("budget setelah Close tidak bersih: %+v", usage)
	}
}
