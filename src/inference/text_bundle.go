package inference

import (
	"context"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// TextBundleOptions mengontrol pemuatan bundle model teks deklaratif.
type TextBundleOptions struct {
	// TokenizerAlgorithm wajib diisi dan dipilih eksplisit, misalnya
	// data.TokenizerAlgorithmByte atau data.TokenizerAlgorithmBPE. Tidak ada
	// fallback diam-diam antaralgoritme.
	TokenizerAlgorithm string
	// Limits membatasi batch, prompt, dan token baru. Nilai nol memakai
	// default TextLimits; plan Hugging Face dapat menimpa batas token.
	Limits TextLimits
	// Sampling menimpa sampling dari generation_config.json bila non-nil.
	Sampling *generation.SamplingConfig
	// MaxNewTokens menimpa batas token baru dari plan bila positif.
	MaxNewTokens int
	// Quantize mengaktifkan kuantisasi weight-only post-load pada proyektor
	// Linear decoder-only (attention/FFN). Nil berarti tidak ada kuantisasi.
	// Ini adalah kuantisasi in-memory setelah bobot float dimuat; bukan
	// pemuatan artefak terkuantisasi terpisah.
	Quantize *transformer.QuantizedLinearConfig
	// Tracer, bila diisi, merekam span model.load untuk pemuatan bundle
	// dan diteruskan ke TextGenerator untuk span tokenize/prefill/decode.
	Tracer *observability.Tracer
}

// TextModelBundle adalah model teks yang sudah dimuat beserta generator siap
// pakai. Generator memakai forward penuh atas riwayat token; jalur ini belum
// memakai KV cache internal transformer, sehingga biaya per langkah tumbuh
// terhadap panjang sequence. Batas konteks berasal dari
// max_position_embeddings (dan CachePolicy.Capacity bila lebih kecil).
// CachePolicy dengan evict-oldest ditolak karena posisi absolut tidak dapat
// digeser pada forward penuh.
type TextModelBundle struct {
	Generator    *TextGenerator
	Plan         interop.HuggingFacePlan
	Manifest     interop.ModelLoadManifest
	Quantization *transformer.QuantizationReport

	model *transformer.DecoderOnlyModel
}

// Close melepas bobot model. Close berulang aman; bundle tidak boleh dipakai
// setelah Close.
func (b *TextModelBundle) Close() error {
	if b == nil || b.model == nil {
		return nil
	}
	model := b.model
	b.model = nil
	return model.Close()
}

// LoadTextModelBundle memuat bundle yang ditulis interop.ExportDecoderOnlyModel
// secara end-to-end: manifest dan plan divalidasi, bobot dimuat ketat, tokenizer
// dibentuk dari aset bundle, dan TextGenerator dikonfigurasi dari
// generation_config.json (sampling, EOS, batas token).
//
// Bundle dengan adapter LoRA ditolak oleh jalur ini karena tidak ada opsi
// injeksi adapter; gunakan interop.LoadModelBundle secara langsung.
func LoadTextModelBundle(ctx context.Context, dir string, opts TextBundleOptions) (bundle *TextModelBundle, err error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if opts.Tracer != nil {
		var span *observability.Span
		ctx, span = opts.Tracer.Start(ctx, observability.StageModelLoad)
		defer func() { span.End(err) }()
	}
	if strings.TrimSpace(dir) == "" {
		return nil, fmt.Errorf("%w: empty model bundle directory", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(opts.TokenizerAlgorithm) == "" {
		return nil, fmt.Errorf("%w: tokenizer algorithm is required", errs.ErrInvalidArgument)
	}
	manifest, plan, err := interop.ReadModelBundlePlan(dir)
	if err != nil {
		return nil, err
	}
	if !declaresInferenceMode(manifest.InferenceModes, "forward") {
		return nil, fmt.Errorf("%w: bundle does not declare forward inference mode", errs.ErrUnsupportedOperation)
	}
	tokenizerConfig, err := data.FromDirectory(dir)
	if err != nil {
		return nil, err
	}
	if opts.TokenizerAlgorithm != data.TokenizerAlgorithmByte && tokenizerConfig.VocabSize() == 0 {
		return nil, fmt.Errorf("%w: bundle has no tokenizer vocabulary", errs.ErrInvalidArgument)
	}
	tokenizer, err := data.NewTokenizerFromConfig(tokenizerConfig, opts.TokenizerAlgorithm)
	if err != nil {
		return nil, err
	}
	model, _, loadedManifest, err := interop.LoadModelBundle(ctx, dir, nil)
	if err != nil {
		return nil, err
	}
	var quantReport *transformer.QuantizationReport
	if opts.Quantize != nil {
		quantReport, err = transformer.QuantizeDecoderOnlyModel(model, *opts.Quantize)
		if err != nil {
			_ = model.Close()
			return nil, err
		}
	}
	forward := &bundleForward{model: model, maxPositions: plan.MaxPositionEmbeddings}
	generator := &TextGenerator{
		Tokenizer: tokenizer,
		ForwardFn: forward.forward,
		Limits:    opts.Limits,
		Tracer:    opts.Tracer,
	}
	if err := generator.ApplyHuggingFacePlan(plan); err != nil {
		_ = model.Close()
		return nil, err
	}
	if opts.MaxNewTokens > 0 {
		generator.Limits.MaxNewTokens = opts.MaxNewTokens
	}
	if opts.Sampling != nil {
		generator.Sampling = *opts.Sampling
	}
	if len(generator.StopTokenIDs) == 0 {
		if id := tokenizerConfig.SpecialTokenID("eos_token"); id >= 0 {
			generator.StopTokenIDs = []int64{id}
		}
	}
	return &TextModelBundle{
		Generator:    generator,
		Plan:         *plan.Clone(),
		Manifest:     *loadedManifest,
		Quantization: quantReport,
		model:        model,
	}, nil
}

func declaresInferenceMode(modes []string, want string) bool {
	for _, mode := range modes {
		if mode == want {
			return true
		}
	}
	return false
}

// bundleForward menjalankan forward penuh atas riwayat token. Cache yang
// diberikan generation.Generator dipakai untuk batas konteks dan deteksi
// stream baru; tidak ada state KV yang disimpan di sini. Karena posisi
// absolut selalu dihitung ulang dari awal riwayat, kebijakan evict-oldest
// ditolak alih-alih menghasilkan posisi yang salah.
type bundleForward struct {
	model        *transformer.DecoderOnlyModel
	maxPositions int
	cache        *generation.KVCache
	history      []int64
}

func (f *bundleForward) forward(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
	if cache != f.cache {
		f.cache = cache
		f.history = f.history[:0]
	}
	if cache != nil {
		policy := cache.Policy()
		if policy.Eviction == generation.CacheEvictionOldest {
			return nil, nil, fmt.Errorf("%w: full-sequence bundle forward cannot honor evict-oldest cache policy", errs.ErrUnsupportedOperation)
		}
		limit := f.maxPositions
		if policy.Capacity > 0 && (limit <= 0 || policy.Capacity < int64(limit)) {
			limit = int(policy.Capacity)
		}
		total := int64(len(f.history)) + int64(len(inputIDs))
		if limit > 0 && total > int64(limit) {
			return nil, nil, fmt.Errorf("%w: token history %d exceeds context limit %d", errs.ErrResourceExhausted, total, limit)
		}
	}
	f.history = append(f.history, inputIDs...)
	return forwardBundleModel(ctx, f.model, f.history)
}

func forwardBundleModel(ctx context.Context, model *transformer.DecoderOnlyModel, history []int64) (*tensor.Tensor, *generation.KVCache, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if len(history) == 0 {
		return nil, nil, fmt.Errorf("%w: empty token history", errs.ErrInvalidArgument)
	}
	tape := autograd.NewTape()
	defer tape.Close()
	nnContext, err := nn.NewContext(tape)
	if err != nil {
		return nil, nil, err
	}
	if err := nn.RegisterOperations(tape); err != nil {
		return nil, nil, err
	}
	tokens, err := tensor.From(history, 1, int64(len(history)))
	if err != nil {
		return nil, nil, err
	}
	input, err := tape.NewVariable(tokens, false)
	_ = tokens.Close()
	if err != nil {
		return nil, nil, err
	}
	out, err := model.Forward(nnContext, input, nil)
	if err != nil {
		return nil, nil, err
	}
	value, err := out.Value()
	if err != nil {
		return nil, nil, err
	}
	retained, err := value.Retain()
	if err != nil {
		return nil, nil, err
	}
	return retained, nil, nil
}
